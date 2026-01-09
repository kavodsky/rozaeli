import io
import glob
import logging
import os
import re
import warnings
from pathlib import Path
from typing import Optional
from unicodedata import normalize

import numpy as np
import soundfile as sf
import torch
from huggingface_hub import hf_hub_download
from ipa_uk import ipa
from styletts2_inference.models import StyleTTS2
from ukrainian_word_stress import Stressifier, StressSymbol

from core.config import get_settings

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
        
        # Initialize stress marker (same as original app.py)
        self._stressify = Stressifier()
        
        # Set up voices directory
        if voices_dir is None:
            voices_dir = str(self._settings.get_voices_dir())
        self._voices_dir = Path(voices_dir)
        
        # Load all voices into a dictionary
        self._voices: dict[str, torch.Tensor] = {}
        self._load_voices()
        
        logger.info("Initializing TTS service on device: %s", self._device)
        logger.info("Voices directory: %s", self._voices_dir)
        logger.info("Loaded %d voices", len(self._voices))

    def _load_voices(self) -> None:
        """Load all voice style files from the voices directory into a dictionary."""
        if not self._voices_dir.exists():
            logger.warning("Voices directory does not exist: %s", self._voices_dir)
            logger.warning("Absolute path: %s", self._voices_dir.resolve())
            return

        # Find all .pt files in the voices directory
        voice_files = glob.glob(os.path.join(str(self._voices_dir), "*.pt"))
        logger.info("Found %d .pt files in voices directory", len(voice_files))
        
        if not voice_files:
            logger.warning("No .pt files found in: %s", self._voices_dir)
            logger.warning("Directory contents: %s", list(self._voices_dir.iterdir())[:10] if self._voices_dir.exists() else "N/A")
        
        for voice_path in sorted(voice_files):
            try:
                # Get voice name (filename without extension)
                voice_name = Path(voice_path).stem
                # Load the style tensor
                # weights_only=False is safe here as these are trusted voice files from the repository
                style = torch.load(voice_path, map_location=self._device, weights_only=False)
                self._voices[voice_name] = style
                logger.debug("Loaded voice: %s", voice_name)
            except Exception as e:
                logger.warning("Failed to load voice from %s: %s", voice_path, e)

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

    def _split_to_parts(self, text: str) -> list[str]:
        """
        Split text into parts by sentence boundaries.
        
        Matches the original app.py implementation.

        Args:
            text: Input text

        Returns:
            List of text parts
        """
        split_symbols = '.?!:'
        parts = ['']
        index = 0
        for s in text:
            parts[index] += s
            if s in split_symbols and len(parts[index]) > 150:
                index += 1
                parts.append('')
        return parts

    def _preprocess_text(self, text: str) -> str:
        """
        Preprocess text for TTS synthesis.
        
        Matches the original app.py implementation:
        1. Remove quotes
        2. Replace + with stress symbol
        3. Normalize unicode
        4. Normalize dashes
        5. Convert to IPA with stress marking

        Args:
            text: Input text

        Returns:
            Preprocessed IPA text
        """
        # Remove quotes
        text = text.replace('"', '')
        # Replace + with stress symbol (for manual stress marking)
        text = text.replace('+', StressSymbol.CombiningAcuteAccent)
        # Normalize unicode
        text = normalize('NFKC', text)
        # Normalize dashes
        text = re.sub(r'[᠆‐‑‒–—―⁻₋−⸺⸻]', '-', text)
        text = re.sub(r' - ', ': ', text)
        # Convert to IPA with stress marking
        ipa_text = ipa(self._stressify(text))
        return ipa_text

    def synthesize(
        self,
        text: str,
        voice_name: Optional[str] = None,
        speed: float = 1.0,
        style_path: Optional[str] = None,
        speaker_id: int = 0,  # Deprecated, kept for backward compatibility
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
        if voice_name and voice_name in self._voices:
            style_tensor = self._voices[voice_name]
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
            available_voices = list(self._voices.keys())
            raise ValueError(
                f"No voice selected. Available voices: {available_voices}. "
                "Please provide a voice_name parameter."
            )

        try:
            # Split text into parts (matches original app.py)
            text_parts = self._split_to_parts(text)
            result_wav = []

            # Process each part
            for part in text_parts:
                part = part.strip()
                if not part:
                    continue

                # Preprocess text (includes IPA conversion and stress marking)
                processed_text = self._preprocess_text(part)
                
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
        if sample_rate is None:
            sample_rate = self._settings.tts.sample_rate
            
        self._load_model()

        if self._model is None:
            raise RuntimeError("Model not loaded")

        try:
            # Load audio file
            audio, sr = sf.read(audio_path)
            logger.info("Loaded reference audio from %s (sample rate: %d Hz)", audio_path, sr)

            # Convert to mono if stereo
            if len(audio.shape) > 1:
                audio = np.mean(audio, axis=1)

            # Resample if necessary
            if sr != sample_rate:
                import librosa

                audio = librosa.resample(audio, orig_sr=sr, target_sr=sample_rate)
                logger.info("Resampled audio from %d Hz to %d Hz", sr, sample_rate)

            # Convert to torch tensor
            audio_tensor = torch.from_numpy(audio).float().to(self._device)

            # Extract style using the model
            # StyleTTS2 models typically have a method to extract style from audio
            # The exact method name may vary, so we'll try common patterns
            with torch.no_grad():
                if hasattr(self._model, "extract_style"):
                    style = self._model.extract_style(audio_tensor)
                elif hasattr(self._model, "get_style"):
                    style = self._model.get_style(audio_tensor)
                elif hasattr(self._model, "style_encoder"):
                    # If the model has a style encoder, use it directly
                    style = self._model.style_encoder(audio_tensor.unsqueeze(0))
                    if isinstance(style, torch.Tensor) and len(style.shape) > 1:
                        style = style.squeeze(0)
                else:
                    # Fallback: try to call the model with the audio to extract style
                    # This is a common pattern in StyleTTS2 implementations
                    raise NotImplementedError(
                        "Style extraction method not found. "
                        "The model may need a specific method to extract styles from audio."
                    )

            # Ensure style is on the correct device and has the right shape
            if isinstance(style, torch.Tensor):
                style = style.to(self._device)
                # Ensure it's 2D: (1, style_dim)
                if len(style.shape) == 1:
                    style = style.unsqueeze(0)
                elif len(style.shape) > 2:
                    style = style.squeeze()

            logger.info("Style extracted successfully (shape: %s)", style.shape)
            return style

        except Exception as e:
            logger.error("Error extracting style from audio: %s", e)
            raise

    def save_style(self, style: torch.Tensor, output_path: str) -> None:
        """
        Save a style tensor to a file.

        Args:
            style: Style tensor to save
            output_path: Path where to save the style file (.pt)
        """
        try:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)

            # Move style to CPU before saving
            style_cpu = style.cpu() if isinstance(style, torch.Tensor) else style
            torch.save(style_cpu, output_path)
            logger.info("Style saved to: %s", output_path)

        except Exception as e:
            logger.error("Error saving style: %s", e)
            raise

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
        style = self.extract_style_from_audio(audio_path, sample_rate)
        self.save_style(style, output_path)
        return style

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
        try:
            # Determine save name
            if voice_name is None:
                voice_name = Path(voice_filename).stem

            # Download from HuggingFace
            logger.info(
                "Downloading voice '%s' from %s/%s",
                voice_name,
                repo_id,
                voice_filename,
            )
            downloaded_path = hf_hub_download(
                repo_id=repo_id,
                filename=voice_filename,
                local_dir=str(self._voices_dir),
                local_dir_use_symlinks=False,
            )

            # Rename if needed
            downloaded_path = Path(downloaded_path)
            target_path = self._voices_dir / f"{voice_name}.pt"
            if downloaded_path != target_path:
                downloaded_path.rename(target_path)
                logger.info("Voice saved as: %s", target_path)
            else:
                logger.info("Voice downloaded to: %s", target_path)

            return target_path

        except Exception as e:
            logger.error("Error downloading voice from HuggingFace: %s", e)
            raise

    def list_available_voices(self) -> list[str]:
        """
        List all available voice names from the loaded voices dictionary.

        Returns:
            List of voice names (sorted)
        """
        return sorted(self._voices.keys())
    
    def get_voices_dict(self) -> dict[str, torch.Tensor]:
        """
        Get the dictionary of all loaded voices.

        Returns:
            Dictionary mapping voice names to style tensors
        """
        return self._voices.copy()

    def get_voice_path(self, voice_name: str) -> Optional[Path]:
        """
        Get the full path to a voice style file.

        Args:
            voice_name: Name of the voice (with or without .pt extension)

        Returns:
            Path to the voice file, or None if not found
        """
        voice_name = voice_name.replace(".pt", "")
        voice_path = self._voices_dir / f"{voice_name}.pt"
        if voice_path.exists():
            return voice_path
        return None

    def load_voice(self, voice_name: str) -> bool:
        """
        Load a voice style by name from the voices directory.

        Args:
            voice_name: Name of the voice (with or without .pt extension)

        Returns:
            True if voice was loaded successfully, False otherwise
        """
        if voice_name in self._voices:
            self._style = self._voices[voice_name]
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
