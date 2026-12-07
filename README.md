# VoxBharat — Vernacular Civic Voice & Text RAG Assistant

VoxBharat is a bilingual/vernacular Retrieval-Augmented Generation (RAG) system built for accessing Indian government welfare scheme guidelines using **text and voice queries**, grounded in official PDF documents with **page-level citations**.

## Key Features
- **Multi-Scheme PDF Ingestion (`src/ingest.py`):** Extracts text across multiple welfare scheme PDFs in `data/`, tags schemes automatically, and stores chunks in `chroma_db/chunks.json` plus a persistent ChromaDB vector collection (`intfloat/multilingual-e5-small`).
- **Hybrid Retrieval + RRF (`src/rag_llm.py`):** Combines dense semantic vector search (ChromaDB) and pure-Python BM25 lexical search (with Hindi/Hinglish keyword expansion) using **Reciprocal Rank Fusion (RRF)** and case-insensitive scheme filtering.
- **Grounded Generation (`Groq LLM`):** Produces concise, source-grounded answers in Hindi/Hinglish with source document and page citations.
- **Voice Pipeline (`src/voice.py`):** Supports speech-to-text transcription (Groq Whisper), regional/spoken query normalization, Markdown text cleaning, and natural Hindi voice synthesis via **Edge-TTS (`hi-IN-SwaraNeural`)**.
- **Dual Interfaces:** Interactive **Streamlit UI** (`app.py`) with microphone recording, file upload, scheme selector, and top-k controls, plus a **FastAPI REST backend** (`src/api.py`).

## Project Structure
- `data/` — Source government scheme PDFs (`PM-KISAN Operational Guidelines.pdf`, `Claims Adjudication FAQs.pdf`)
- `src/ingest.py` — PDF loading, chunking, embedding generation, and ChromaDB/JSON indexing
- `src/rag_llm.py` — Dense search, BM25 search, RRF fusion, scheme routing, and grounded LLM generation
- `src/voice.py` — Whisper STT, spoken query normalization, Edge-TTS synthesis, and end-to-end `run_voice_rag`
- `src/api.py` — FastAPI endpoints (`/health`, `/schemes`, `/query`, `/voice-query`)
- `app.py` — Streamlit user interface
- `eval/benchmark.py` — Retrieval and latency evaluation script (`outputs/eval/benchmark_report.json`)

## Setup & Run Commands

1. **Create & activate virtual environment (Windows PowerShell):**
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   pip install -r requirements.txt