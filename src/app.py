from fastapi import FastAPI

from .t2s import router as t2s_router

app = FastAPI(
    title="Rosaeli",
    description="Text-to-Speech API",
    version="0.1.0",
)

app.include_router(t2s_router)


@app.get("/")
async def root() -> dict[str, str]:
    """Root endpoint."""
    return {"message": "Rosaeli TTS API"}


@app.get("/health")
async def health() -> dict[str, str]:
    """Health check endpoint."""
    return {"status": "healthy"}

