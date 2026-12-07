import os
import uuid
from pathlib import Path
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from src.rag_llm import (
    generate_grounded_answer,
    get_available_schemes,
)
from src.voice import DEFAULT_VOICE, run_voice_rag

app = FastAPI(
    title="VoxBharat API",
    description="Vernacular civic voice & text RAG backend for Indian welfare schemes",
    version="2.0.0",
)

UPLOAD_DIR = Path("outputs/uploads")
REPLY_DIR = Path("outputs/replies")


class TextQueryRequest(BaseModel):
    query: str = Field(..., min_length=1, description="User question in Hindi, Hinglish, or English")
    top_k: int = Field(default=4, ge=1, le=8)
    scheme: str | None = Field(default=None, description="Optional target scheme filter")


@app.get("/health")
def health_check() -> dict:
    return {
        "status": "ok",
        "service": "VoxBharat",
        "schemes_indexed": len(get_available_schemes()),
    }


@app.get("/schemes")
def list_schemes() -> dict:
    return {"schemes": get_available_schemes()}


@app.post("/query")
def query_rag(payload: TextQueryRequest) -> dict:
    try:
        return generate_grounded_answer(
            query=payload.query.strip(),
            top_k=payload.top_k,
            scheme=payload.scheme,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/voice-query")
async def voice_query_rag(
    file: UploadFile = File(...),
    scheme: str | None = Form(default=None),
    top_k: int = Form(default=4),
    voice: str = Form(default=DEFAULT_VOICE),
) -> dict:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Uploaded audio file must have a filename.")

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    REPLY_DIR.mkdir(parents=True, exist_ok=True)

    req_id = uuid.uuid4().hex[:8]
    ext = Path(file.filename).suffix or ".wav"
    in_path = UPLOAD_DIR / f"api_query_{req_id}{ext}"
    out_path = REPLY_DIR / f"api_reply_{req_id}.mp3"

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")

    with open(in_path, "wb") as f:
        f.write(content)

    try:
        return run_voice_rag(
            input_audio_path=str(in_path),
            output_audio_path=str(out_path),
            scheme=scheme,
            top_k=top_k,
            voice=voice,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc