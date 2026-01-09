"""Application configuration using Pydantic settings."""

from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class TTSSettings(BaseSettings):
    """TTS-specific configuration settings."""

    model_config = SettingsConfigDict(protected_namespaces=("settings_",))

    hf_model_id: str = Field(
        default="patriotyk/styletts2_ukrainian_multispeaker",
        description="HuggingFace model ID for StyleTTS2",
        alias="model_id",
    )
    sample_rate: int = Field(
        default=24000,
        description="Audio sample rate in Hz",
        ge=8000,
        le=48000,
    )
    voices_dir: Optional[str] = Field(
        default=None,
        description="Directory containing voice style files (.pt). If None, uses default location.",
    )
    device: Optional[str] = Field(
        default=None,
        description="Device to use (cuda/cpu). If None, auto-detects based on availability.",
    )
    min_speed: float = Field(
        default=0.7,
        description="Minimum speech speed multiplier",
        ge=0.5,
        le=1.0,
    )
    max_speed: float = Field(
        default=1.3,
        description="Maximum speech speed multiplier",
        ge=1.0,
        le=2.0,
    )
    default_speed: float = Field(
        default=1.0,
        description="Default speech speed multiplier",
        ge=0.7,
        le=1.3,
    )


class Settings(BaseSettings):
    """Application-wide settings."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        case_sensitive=False,
        extra="ignore",
    )

    # TTS Configuration
    tts: TTSSettings = Field(default_factory=TTSSettings)

    # Application settings
    app_name: str = Field(default="rosaeli", description="Application name")
    debug: bool = Field(default=False, description="Debug mode")
    log_level: str = Field(
        default="INFO",
        description="Logging level",
        pattern="^(DEBUG|INFO|WARNING|ERROR|CRITICAL)$",
    )

    def get_voices_dir(self) -> Path:
        """
        Get the voices directory path.

        Returns:
            Path to the voices directory
        """
        if self.tts.voices_dir:
            return Path(self.tts.voices_dir)

        # Default to voices folder in t2s package
        # This assumes config.py is in src/core/
        core_dir = Path(__file__).parent
        t2s_dir = core_dir.parent / "t2s"
        return t2s_dir / "voices"

    def get_device(self) -> str:
        """
        Get the device to use for model inference.

        Returns:
            Device string ('cuda' or 'cpu')
        """
        if self.tts.device:
            return self.tts.device

        # Auto-detect device
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"


@lru_cache()
def get_settings() -> Settings:
    """
    Get cached application settings.

    Returns:
        Settings instance (cached)
    """
    return Settings()

