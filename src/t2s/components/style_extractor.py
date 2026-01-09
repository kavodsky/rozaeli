"""Style extraction utilities for extracting voice styles from audio."""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf
import torch

logger = logging.getLogger(__name__)


class StyleExtractor:
    """Handles extraction of style embeddings from audio files."""

    def __init__(self, model, device: torch.device, sample_rate: int) -> None:
        """
        Initialize the style extractor.

        Args:
            model: StyleTTS2 model instance
            device: Device to run extraction on
            sample_rate: Target sample rate for audio processing
        """
        self._model = model
        self._device = device
        self._sample_rate = sample_rate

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
            sample_rate = self._sample_rate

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
