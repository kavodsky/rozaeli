from fastapi import APIRouter, HTTPException
from fastapi.responses import Response

from .schemas import TTSRequest, TTSResponse
from .services import TTSService

router = APIRouter(prefix="/t2s", tags=["text-to-speech"])

# Initialize service (singleton pattern)
_tts_service: TTSService | None = None


def get_tts_service() -> TTSService:
    """Get or create the TTS service instance."""
    global _tts_service
    if _tts_service is None:
        _tts_service = TTSService()
    return _tts_service


@router.post("/synthesize", response_model=TTSResponse)
async def synthesize_speech(request: TTSRequest) -> TTSResponse:
    """
    Convert text to speech.

    Args:
        request: TTS request containing text, voice_name (or style_path), and speed

    Returns:
        TTS response with audio data, sample rate, and duration
    """
    try:
        service = get_tts_service()
        audio_data, sample_rate, duration = service.synthesize(
            text=request.text,
            voice_name=request.voice_name,
            speed=request.speed,
            style_path=request.style_path,
        )

        return TTSResponse(
            audio_data=audio_data,
            sample_rate=sample_rate,
            duration=duration,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"TTS synthesis failed: {str(e)}")


@router.get("/voices")
async def list_voices():
    """
    List all available voices.

    Returns:
        List of available voice names
    """
    try:
        service = get_tts_service()
        voices = service.list_available_voices()
        return {"voices": voices, "count": len(voices)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to list voices: {str(e)}")


@router.get("/audio/{request_id}")
async def get_audio(request_id: str) -> Response:
    """
    Get audio file (placeholder for future implementation with caching).

    Args:
        request_id: Request identifier

    Returns:
        Audio file response
    """
    # This is a placeholder for future implementation
    raise HTTPException(status_code=501, detail="Not implemented yet")

