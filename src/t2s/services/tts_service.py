import io
import logging
import re
from typing import Optional
from unicodedata import normalize

import soundfile as sf
import torch
from styletts2_inference.models import StyleTTS2

logger = logging.getLogger(__name__)


class TTSService:
    """Text-to-speech service using StyleTTS2 Ukrainian multispeaker model."""

    MODEL_ID = "patriotyk/styletts2_ukrainian_multispeaker"

    def __init__(self) -> None:
        """Initialize the TTS service and load the model."""
        self._model: Optional[StyleTTS2] = None
        self._style: Optional[torch.Tensor] = None
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info("Initializing TTS service on device: %s", self._device)

    def _load_model(self) -> None:
        """Load the model if not already loaded."""
        if self._model is None:
            logger.info("Loading model: %s", self.MODEL_ID)
            try:
                self._model = StyleTTS2(hf_path=self.MODEL_ID, device=str(self._device))
                logger.info("Model loaded successfully")
            except Exception as e:
                logger.error("Failed to load model: %s", e)
                raise

    def _load_style(self, style_path: Optional[str] = None) -> None:
        """
        Load style file for voice.

        Args:
            style_path: Path to style file (.pt). If None, uses default style.
        """
        if self._style is None:
            if style_path:
                try:
                    self._style = torch.load(style_path, map_location=self._device)
                    logger.info("Style loaded from: %s", style_path)
                except Exception as e:
                    logger.warning("Failed to load style from %s: %s", style_path, e)
                    self._style = None
            else:
                # Use default style (you may need to download a default style file)
                logger.warning("No style file provided, model will use default style")

    def _preprocess_text(self, text: str) -> str:
        """
        Preprocess text for TTS synthesis.

        Args:
            text: Input text

        Returns:
            Preprocessed text
        """
        # Basic preprocessing similar to the HuggingFace Space
        # Remove quotes
        text = text.replace('"', '')
        # Normalize unicode
        text = normalize('NFKC', text)
        # Normalize dashes
        text = re.sub(r'[᠆‐‑‒–—―⁻₋−⸺⸻]', '-', text)
        text = re.sub(r' - ', ': ', text)
        return text

    def synthesize(
        self,
        text: str,
        speaker_id: int = 0,
        speed: float = 1.0,
        style_path: Optional[str] = None,
    ) -> tuple[bytes, int, float]:
        """
        Synthesize speech from text.

        Args:
            text: Text to convert to speech
            speaker_id: Speaker ID for multispeaker model (currently not used, use style_path instead)
            speed: Speech speed multiplier (0.7-1.3)
            style_path: Path to style file (.pt) for voice selection

        Returns:
            Tuple of (audio_data, sample_rate, duration)
        """
        self._load_model()

        if self._model is None:
            raise RuntimeError("Model not loaded")

        # Load style if provided
        self._load_style(style_path)

        try:
            # Preprocess text
            processed_text = self._preprocess_text(text)

            # Tokenize text
            # Note: The model expects IPA (International Phonetic Alphabet) input
            # For now, we'll use the text directly, but you may need IPA conversion
            # See the HuggingFace Space for full preprocessing with ipa-uk and stress marking
            tokens = self._model.tokenizer.encode(processed_text)

            # Use default style tensor if no style is loaded
            # The model expects a tensor of shape (1, 256) as default
            s_prev = self._style if self._style is not None else torch.zeros(1, 256)

            # Generate speech
            with torch.no_grad():
                wav = self._model(
                    tokens,
                    speed=speed,
                    s_prev=s_prev,
                )

            # Convert to numpy array
            if isinstance(wav, torch.Tensor):
                audio = wav.cpu().numpy()
            else:
                audio = wav

            # Ensure audio is 1D
            if len(audio.shape) > 1:
                audio = audio.squeeze()

            # StyleTTS2 typically uses 24000 Hz sample rate
            sample_rate = 24000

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

    def is_loaded(self) -> bool:
        """Check if the model is loaded."""
        return self._model is not None
