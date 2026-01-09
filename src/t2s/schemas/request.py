from pydantic import BaseModel, Field, field_validator

from src.core.config import get_settings


class TTSRequest(BaseModel):
    """Request schema for text-to-speech conversion."""

    text: str = Field(..., description="Text to convert to speech", min_length=1)
    voice_name: str | None = Field(
        default=None,
        description="Name of the voice to use (from available voices). Takes precedence over style_path.",
    )
    speed: float = Field(
        default=None,
        description="Speech speed multiplier. If None, uses default from settings.",
    )
    style_path: str | None = Field(
        default=None,
        description="Path to style file (.pt) for voice selection (fallback if voice_name not found)",
    )
    speaker_id: int = Field(
        default=0,
        description="Deprecated - use voice_name instead",
        ge=0,
    )

    @field_validator("speed")
    @classmethod
    def validate_speed(cls, v: float | None) -> float:
        """Validate speed value against settings."""
        if v is None:
            settings = get_settings()
            return settings.tts.default_speed
        
        settings = get_settings()
        min_speed = settings.tts.min_speed
        max_speed = settings.tts.max_speed
        
        if v < min_speed or v > max_speed:
            raise ValueError(
                f"Speed must be between {min_speed} and {max_speed}, got {v}"
            )
        return v

