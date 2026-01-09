"""Voice management utilities for loading and managing voice styles."""

import glob
import logging
import os
from pathlib import Path
from typing import Optional

import torch
from huggingface_hub import hf_hub_download

logger = logging.getLogger(__name__)


class VoiceManager:
    """Manages loading and accessing voice style files."""

    def __init__(self, voices_dir: Path, device: torch.device) -> None:
        """
        Initialize the voice manager.

        Args:
            voices_dir: Directory containing voice style files (.pt)
            device: Device to load voices onto
        """
        self._voices_dir = voices_dir
        self._device = device
        self._voices: dict[str, torch.Tensor] = {}
        self._load_voices()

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
            logger.warning(
                "Directory contents: %s",
                list(self._voices_dir.iterdir())[:10] if self._voices_dir.exists() else "N/A"
            )
        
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

    def get_voice(self, voice_name: str) -> Optional[torch.Tensor]:
        """
        Get a voice style tensor by name.

        Args:
            voice_name: Name of the voice

        Returns:
            Style tensor if found, None otherwise
        """
        return self._voices.get(voice_name)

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

            # Reload voices to include the new one
            self._load_voices()

            return target_path

        except Exception as e:
            logger.error("Error downloading voice from HuggingFace: %s", e)
            raise
