"""Voice transcription routes."""
import logging
import os
import tempfile
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile

from ..state import config, event_logger, voice_transcriber
from ...integrations.voice import get_voice_transcriber

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["voice"])

# Same ceiling as document uploads; the body is streamed to disk in chunks so
# an oversized upload is refused without ever being held in memory.
MAX_AUDIO_BYTES = 25 * 1024 * 1024
_CHUNK_BYTES = 1024 * 1024


@router.post("/audio/transcribe")
async def transcribe_audio(file: UploadFile = File(...)):
    """Transcribe audio file to text"""
    global voice_transcriber

    tmp_path = None
    try:
        if voice_transcriber is None:
            voice_transcriber = get_voice_transcriber(
                model_size=config.voice.model,
                device=config.voice.device,
                compute_type=config.voice.compute_type,
                language=config.voice.language
            )

        # Save uploaded file temporarily, enforcing the size cap while streaming
        total = 0
        with tempfile.NamedTemporaryFile(delete=False, suffix=Path(file.filename or "").suffix) as tmp:
            tmp_path = tmp.name
            while chunk := await file.read(_CHUNK_BYTES):
                total += len(chunk)
                if total > MAX_AUDIO_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Audio file too large (max {MAX_AUDIO_BYTES} bytes)",
                    )
                tmp.write(chunk)

        # Transcribe
        result = voice_transcriber.transcribe_file(tmp_path)

        event_logger.log("audio_transcribe", language=result.get('language', ''))
        return {
            "success": True,
            "text": result['text'],
            "language": result['language'],
            "segments": result['segments']
        }

    except HTTPException:
        raise
    except RuntimeError as e:
        # faster-whisper not installed — feature unavailable, not a server bug
        logger.warning(f"Transcription unavailable: {e}")
        raise HTTPException(status_code=501, detail=str(e))
    except Exception as e:
        logger.error(f"Transcription error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        # Every exit path (success, transcriber error, disconnect) removes the upload.
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except FileNotFoundError:
                pass
