import asyncio
import os
import re
import time
import uuid
from pathlib import Path
from dotenv import load_dotenv
import edge_tts
from groq import Groq

from src.rag_llm import generate_grounded_answer

load_dotenv()

OUTPUT_DIR = Path(os.getenv("VOICE_OUTPUT_DIR", "outputs"))
DEFAULT_VOICE = os.getenv("TTS_VOICE", "hi-IN-SwaraNeural")
DEFAULT_STT_MODEL = os.getenv("GROQ_STT_MODEL", "whisper-large-v3")

VOICE_OPTIONS = {
    "Hindi Female (Swara - Natural)": "hi-IN-SwaraNeural",
    "Hindi Male (Madhur - Natural)": "hi-IN-MadhurNeural",
    "English India Female (Neerja)": "en-IN-NeerjaNeural",
}


def clean_text_for_tts(text: str) -> str:
    """Strip Markdown formatting and symbols so neural TTS speaks cleanly."""
    if not text:
        return ""
    cleaned = re.sub(r"\*\*|__", "", text)
    cleaned = re.sub(r"[#*_`~]+", " ", cleaned)
    cleaned = re.sub(r"^\s*[-•▪▸]+\s*", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def normalize_spoken_query(query: str) -> str:
    """Normalize common regional/Hinglish/spoken phrases for better retrieval."""
    if not query:
        return ""
    q = query.strip()
    replacements = {
        r"\bkauno\b": "kaun sa",
        r"\bkaisan\b": "kaisa",
        r"\bkahe\b": "kyon",
        r"\bhamra\b": "mera",
        r"\bhamar\b": "mera",
        r"\braura\b": "aapka",
        r"\bkistwa\b": "kist",
        r"\bpaiswa\b": "paisa",
        r"\bkhatawa\b": "khata",
    }
    for pattern, sub in replacements.items():
        q = re.sub(pattern, sub, q, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", q).strip()


def transcribe_audio(audio_path: str, language: str | None = None) -> tuple[str, float]:
    """Transcribe audio file using Groq Whisper and return (text, stt_ms)."""
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is missing in environment.")

    client = Groq(api_key=api_key)
    t0 = time.perf_counter()
    with open(audio_path, "rb") as audio_file:
        kwargs = {
            "file": (os.path.basename(audio_path), audio_file.read()),
            "model": DEFAULT_STT_MODEL,
            "response_format": "text",
        }
        if language:
            kwargs["language"] = language
        transcript = client.audio.transcriptions.create(**kwargs)

    stt_ms = round((time.perf_counter() - t0) * 1000, 1)
    text = transcript if isinstance(transcript, str) else getattr(transcript, "text", "")
    return text.strip(), stt_ms


async def _synthesize_async(text: str, out_file: Path, voice: str) -> None:
    communicate = edge_tts.Communicate(text=text, voice=voice)
    await communicate.save(str(out_file))


def synthesize_speech(
    text: str,
    voice: str = DEFAULT_VOICE,
    output_audio_path: str | None = None,
) -> tuple[str, float]:
    """Synthesize speech via Edge-TTS and return (saved_audio_path, tts_ms)."""
    spoken_text = clean_text_for_tts(text)
    if not spoken_text:
        spoken_text = "क्षमा करें, इस प्रश्न के लिए कोई उत्तर उपलब्ध नहीं है।"

    if output_audio_path:
        out_file = Path(output_audio_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
    else:
        replies_dir = OUTPUT_DIR / "replies"
        replies_dir.mkdir(parents=True, exist_ok=True)
        out_file = replies_dir / f"reply_{uuid.uuid4().hex[:10]}.mp3"

    target_voice = voice or DEFAULT_VOICE

    t0 = time.perf_counter()
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop and loop.is_running():
        import concurrent.futures

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(
                asyncio.run, _synthesize_async(spoken_text, out_file, target_voice)
            ).result()
    else:
        asyncio.run(_synthesize_async(spoken_text, out_file, target_voice))

    tts_ms = round((time.perf_counter() - t0) * 1000, 1)
    return str(out_file), tts_ms


def run_voice_rag(
    input_audio_path: str,
    output_audio_path: str | None = None,
    scheme: str | None = None,
    top_k: int = 4,
    voice: str = DEFAULT_VOICE,
) -> dict:
    """End-to-end Voice RAG: Audio -> STT -> Hybrid RAG -> Edge-TTS Audio."""
    raw_transcript, stt_ms = transcribe_audio(input_audio_path)
    normalized_query = normalize_spoken_query(raw_transcript)

    rag_result = generate_grounded_answer(
        query=normalized_query or raw_transcript,
        top_k=top_k,
        scheme=scheme,
    )
    answer_text = rag_result["answer"]

    audio_out, tts_ms = synthesize_speech(
        text=answer_text,
        voice=voice,
        output_audio_path=output_audio_path,
    )

    latencies = dict(rag_result.get("latency_ms", {}))
    latencies["stt"] = stt_ms
    latencies["tts"] = tts_ms
    latencies["total"] = round(
        stt_ms + latencies.get("retrieval", 0.0) + latencies.get("llm", 0.0) + tts_ms,
        1,
    )

    return {
        "transcribed_query": raw_transcript,
        "normalized_query": normalized_query,
        "answer": answer_text,
        "audio_output": audio_out,
        "sources": rag_result.get("sources", []),
        "model": rag_result.get("model", ""),
        "latency_ms": latencies,
    }