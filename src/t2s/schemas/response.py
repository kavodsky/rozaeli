from pydantic import BaseModel, Field


class TTSResponse(BaseModel):
    """Response schema for text-to-speech conversion."""

    audio_data: bytes = Field(..., description="Audio data in WAV format")
    sample_rate: int = Field(..., description="Sample rate of the audio")
    duration: float = Field(..., description="Duration of the audio in seconds")

