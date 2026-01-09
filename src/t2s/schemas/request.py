from pydantic import BaseModel, Field


class TTSRequest(BaseModel):
    """Request schema for text-to-speech conversion."""

    text: str = Field(..., description="Text to convert to speech", min_length=1)
    speaker_id: int = Field(
        default=0,
        description="Speaker ID for multispeaker model (deprecated, use style_path instead)",
        ge=0,
    )
    speed: float = Field(
        default=1.0,
        description="Speech speed multiplier",
        ge=0.7,
        le=1.3,
    )
    style_path: str | None = Field(
        default=None,
        description="Path to style file (.pt) for voice selection",
    )

