import io
import logging
import warnings
from pathlib import Path
from typing import Optional

import soundfile as sf
import torch
from styletts2_inference.models import StyleTTS2

from src.core.config import get_settings
from src.t2s.components.style_extractor import StyleExtractor
from src.t2s.components.text_processor import TextProcessor
from src.t2s.components.voice_manager import VoiceManager

# Suppress warnings from dependencies
# These are known issues in ipa-uk/ukrainian-word-stress packages
warnings.filterwarnings("ignore", category=SyntaxWarning, module=".*word_tokenizer.*")
warnings.filterwarnings("ignore", message=".*TypedStorage is deprecated.*", category=UserWarning)

logger = logging.getLogger(__name__)


class TTSService:
    """Text-to-speech service using StyleTTS2 Ukrainian multispeaker model."""

    def __init__(self, voices_dir: Optional[str] = None, settings: Optional[object] = None) -> None:
        """
        Initialize the TTS service and load the model.

        Args:
            voices_dir: Directory containing voice style files (.pt). 
                       If None, uses default from settings.
            settings: Settings instance. If None, uses get_settings().
        """
        self._settings = settings or get_settings()
        self._model: Optional[StyleTTS2] = None
        self._style: Optional[torch.Tensor] = None
        
        # Get device from settings
        device_str = self._settings.get_device()
        self._device = torch.device(device_str)
        
        # Set up voices directory
        if voices_dir is None:
            voices_dir = str(self._settings.get_voices_dir())
        voices_dir_path = Path(voices_dir)
        
        # Initialize components
        self._text_processor = TextProcessor()
        self._voice_manager = VoiceManager(voices_dir_path, self._device)
        self._style_extractor: Optional[StyleExtractor] = None
        
        logger.info("Initializing TTS service on device: %s", self._device)
        logger.info("Voices directory: %s", voices_dir_path)
        logger.info("Loaded %d voices", len(self._voice_manager.list_available_voices()))

    def _load_model(self) -> None:
        """Load the model if not already loaded."""
        if self._model is None:
            model_id = self._settings.tts.hf_model_id
            logger.info("Loading model: %s", model_id)
            try:
                self._model = StyleTTS2(hf_path=model_id, device=str(self._device))
                logger.info("Model loaded successfully")
            except Exception as e:
                logger.error("Failed to load model: %s", e)
                raise

    def _load_style(self, style_path: Optional[str] = None, reset: bool = False) -> None:
        """
        Load style file for voice.

        Args:
            style_path: Path to style file (.pt). If None, uses default style.
            reset: If True, reset the current style even if one is already loaded.
        """
        if self._style is None or reset:
            if style_path:
                try:
                    # weights_only=False is safe here as these are trusted style files
                    self._style = torch.load(style_path, map_location=self._device, weights_only=False)
                    logger.info("Style loaded from: %s", style_path)
                except Exception as e:
                    logger.warning("Failed to load style from %s: %s", style_path, e)
                    self._style = None
            else:
                # Use default style (you may need to download a default style file)
                if reset:
                    self._style = None
                logger.warning("No style file provided, model will use default style")

    def synthesize(
        self,
        text: str,
        voice_name: Optional[str] = None,
        speed: float = 1.0,
        style_path: Optional[str] = None,
        speaker_id: int = 0,  # Deprecated, kept for backward compatibility  # noqa: ARG002
    ) -> tuple[bytes, int, float]:
        """
        Synthesize speech from text.

        Args:
            text: Text to convert to speech
            voice_name: Name of the voice to use (from loaded voices dictionary).
                       Takes precedence over style_path if both are provided.
            speed: Speech speed multiplier (0.7-1.3)
            style_path: Path to style file (.pt) for voice selection (fallback if voice_name not found)
            speaker_id: Deprecated - use voice_name instead

        Returns:
            Tuple of (audio_data, sample_rate, duration)
        """
        self._load_model()

        if self._model is None:
            raise RuntimeError("Model not loaded")

        # Determine which style to use
        style_tensor = None
        
        # Priority: voice_name > style_path > default
        if voice_name:
            style_tensor = self._voice_manager.get_voice(voice_name)
            if style_tensor is not None:
                logger.info("Using voice: %s", voice_name)
        elif style_path:
            # Load from file path
            try:
                # weights_only=False is safe here as these are trusted style files
                style_tensor = torch.load(style_path, map_location=self._device, weights_only=False)
                logger.info("Using style from: %s", style_path)
            except Exception as e:
                logger.warning("Failed to load style from %s: %s", style_path, e)
        
        if style_tensor is None:
            # If no style provided, raise an error to prompt user to select a voice
            available_voices = self._voice_manager.list_available_voices()
            raise ValueError(
                f"No voice selected. Available voices: {available_voices}. "
                "Please provide a voice_name parameter."
            )

        try:
            # Split text into parts (matches original app.py)
            text_parts = self._text_processor.split_to_parts(text)
            result_wav = []

            # Process each part
            for part in text_parts:
                part = part.strip()
                if not part:
                    continue

                # Preprocess text (includes IPA conversion and stress marking)
                processed_text = self._text_processor.preprocess_text(part)
                
                # Skip if IPA conversion returned empty
                if not processed_text:
                    continue

                # Tokenize IPA text
                tokens = self._model.tokenizer.encode(processed_text)

                # Generate speech for this part
                with torch.no_grad():
                    wav = self._model(
                        tokens,
                        speed=speed,
                        s_prev=style_tensor,
                    )
                    result_wav.append(wav)

            if not result_wav:
                raise ValueError("No audio generated. Check text preprocessing.")

            # Concatenate all parts (matches original app.py)
            if len(result_wav) > 1:
                audio_tensor = torch.concatenate(result_wav)
            else:
                audio_tensor = result_wav[0]

            # Convert to numpy array
            if isinstance(audio_tensor, torch.Tensor):
                audio = audio_tensor.cpu().numpy()
            else:
                audio = audio_tensor

            # Ensure audio is 1D
            if len(audio.shape) > 1:
                audio = audio.squeeze()

            # Get sample rate from settings
            sample_rate = self._settings.tts.sample_rate

            # Calculate duration
            duration = len(audio) / sample_rate

            # Convert to WAV format
            buffer = io.BytesIO()
            sf.write(buffer, audio, sample_rate, format="WAV")
            audio_data = buffer.getvalue()

            return audio_data, sample_rate, duration

        except Exception as e:
            logger.error("Error during synthesis: %s", e)
            raise

    def _get_style_extractor(self) -> StyleExtractor:
        """Get or create the style extractor instance."""
        if self._style_extractor is None:
            self._load_model()
            if self._model is None:
                raise RuntimeError("Model not loaded")
            self._style_extractor = StyleExtractor(
                self._model, self._device, self._settings.tts.sample_rate
            )
        return self._style_extractor

    def extract_style_from_audio(
        self, audio_path: str, sample_rate: Optional[int] = None
    ) -> torch.Tensor:
        """
        Extract style embedding from a reference audio file.

        Args:
            audio_path: Path to reference audio file (WAV, MP3, etc.)
            sample_rate: Target sample rate. If None, uses default from settings.

        Returns:
            Style tensor that can be used for synthesis
        """
        self._load_model()
        extractor = self._get_style_extractor()
        return extractor.extract_style_from_audio(audio_path, sample_rate)

    def save_style(self, style: torch.Tensor, output_path: str) -> None:
        """
        Save a style tensor to a file.

        Args:
            style: Style tensor to save
            output_path: Path where to save the style file (.pt)
        """
        self._load_model()
        extractor = self._get_style_extractor()
        extractor.save_style(style, output_path)

    def extract_and_save_style(
        self, audio_path: str, output_path: str, sample_rate: Optional[int] = None
    ) -> torch.Tensor:
        """
        Extract style from audio and save it to a file.

        Args:
            audio_path: Path to reference audio file
            output_path: Path where to save the style file (.pt)
            sample_rate: Target sample rate. If None, uses default from settings.

        Returns:
            Extracted style tensor
        """
        self._load_model()
        extractor = self._get_style_extractor()
        return extractor.extract_and_save_style(audio_path, output_path, sample_rate)

    def download_voice_from_hf(
        self, repo_id: str, voice_filename: str, voice_name: Optional[str] = None
    ) -> Path:
        """
        Download a voice style file from HuggingFace.

        Args:
            repo_id: HuggingFace repository ID (e.g., 'patriotyk/styletts2-ukrainian')
            voice_filename: Name of the voice file in the repo (e.g., 'filatov.pt')
            voice_name: Optional name to save the voice as. If None, uses voice_filename.

        Returns:
            Path to the downloaded voice file
        """
        return self._voice_manager.download_voice_from_hf(repo_id, voice_filename, voice_name)

    def list_available_voices(self) -> list[str]:
        """
        List all available voice names from the loaded voices dictionary.

        Returns:
            List of voice names (sorted)
        """
        return self._voice_manager.list_available_voices()
    
    def get_voices_dict(self) -> dict[str, torch.Tensor]:
        """
        Get the dictionary of all loaded voices.

        Returns:
            Dictionary mapping voice names to style tensors
        """
        return self._voice_manager.get_voices_dict()

    def get_voice_path(self, voice_name: str) -> Optional[Path]:
        """
        Get the full path to a voice style file.

        Args:
            voice_name: Name of the voice (with or without .pt extension)

        Returns:
            Path to the voice file, or None if not found
        """
        return self._voice_manager.get_voice_path(voice_name)

    def load_voice(self, voice_name: str) -> bool:
        """
        Load a voice style by name from the voices directory.

        Args:
            voice_name: Name of the voice (with or without .pt extension)

        Returns:
            True if voice was loaded successfully, False otherwise
        """
        style_tensor = self._voice_manager.get_voice(voice_name)
        if style_tensor is not None:
            self._style = style_tensor
            logger.info("Voice '%s' loaded successfully", voice_name)
            return True
        else:
            logger.warning("Voice '%s' not found in voices dictionary", voice_name)
            return False

    def synthesize_with_voice(
        self,
        text: str,
        voice_name: Optional[str] = None,
        speed: float = 1.0,
    ) -> tuple[bytes, int, float]:
        """
        Synthesize speech with a specific voice by name.
        
        This is a convenience method that calls synthesize() with voice_name.

        Args:
            text: Text to convert to speech
            voice_name: Name of the voice to use (from loaded voices). 
                       If None, raises an error.
            speed: Speech speed multiplier (0.7-1.3)

        Returns:
            Tuple of (audio_data, sample_rate, duration)
        """
        return self.synthesize(text=text, voice_name=voice_name, speed=speed)

    def is_loaded(self) -> bool:
        """Check if the model is loaded."""
        return self._model is not None
