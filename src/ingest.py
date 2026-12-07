import json
import os
import re
from pathlib import Path
from dotenv import load_dotenv
from pypdf import PdfReader

load_dotenv()

DATA_DIR = Path(os.getenv("DATA_DIR", "data"))
CHROMA_DIR = Path(os.getenv("CHROMA_DIR", "chroma_db"))
CHUNKS_PATH = CHROMA_DIR / "chunks.json"
COLLECTION_NAME = os.getenv("CHROMA_COLLECTION", "voxbharat_schemes")
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", "intfloat/multilingual-e5-small"
)


def detect_scheme(filename: str, text: str = "") -> str:
    """Infer welfare scheme name from PDF filename or content."""
    haystack = f"{filename} {text[:400]}".lower()
    if "pmjdy" in haystack or "jan dhan" in haystack or "jan-dhan" in haystack:
        return "PMJDY"
    if "pm-kisan" in haystack or "pmkisan" in haystack or "kisan" in haystack:
        return "PM-KISAN"
    if "ayushman" in haystack or "pm-jay" in haystack or "pmjay" in haystack:
        return "Ayushman Bharat"
    if "awas" in haystack or "pmay" in haystack:
        return "PM Awas Yojana"
    if "scholarship" in haystack:
        return "Scholarship"
    cleaned = re.sub(r"[_\-]+", " ", Path(filename).stem).strip()
    return cleaned.upper() if cleaned else "General Scheme"


def clean_page_text(raw_text: str) -> str:
    text = re.sub(r"\s+", " ", raw_text or "").strip()
    return text


def chunk_text(text: str, chunk_size: int = 900, overlap: int = 150) -> list[str]:
    """Split text into overlapping character-bounded chunks on word boundaries."""
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    words = text.split(" ")
    chunks = []
    current_words = []
    current_len = 0

    for word in words:
        word_len = len(word) + 1
        if current_len + word_len > chunk_size and current_words:
            chunks.append(" ".join(current_words).strip())

            # Keep trailing overlap words for context continuity
            overlap_words = []
            overlap_len = 0
            for w in reversed(current_words):
                if overlap_len + len(w) + 1 > overlap:
                    break
                overlap_words.append(w)
                overlap_len += len(w) + 1
            current_words = list(reversed(overlap_words))
            current_len = sum(len(w) + 1 for w in current_words)

        current_words.append(word)
        current_len += word_len

    if current_words:
        last_chunk = " ".join(current_words).strip()
        if last_chunk and (not chunks or last_chunk != chunks[-1]):
            chunks.append(last_chunk)

    return chunks


def extract_chunks_from_pdfs(data_dir: Path = DATA_DIR) -> list[dict]:
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    pdf_files = sorted(data_dir.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in '{data_dir}'.")

    all_chunks = []
    chunk_counter = 0

    for pdf_path in pdf_files:
        reader = PdfReader(str(pdf_path))
        first_page_preview = ""
        if reader.pages:
            first_page_preview = clean_page_text(reader.pages[0].extract_text() or "")

        scheme_name = detect_scheme(pdf_path.name, first_page_preview)

        for page_idx, page in enumerate(reader.pages, start=1):
            page_text = clean_page_text(page.extract_text() or "")
            if not page_text:
                continue

            page_chunks = chunk_text(page_text, chunk_size=900, overlap=150)
            for part_idx, content in enumerate(page_chunks, start=1):
                chunk_counter += 1
                chunk_id = f"{scheme_name.lower().replace(' ', '_')}_p{page_idx}_c{part_idx}_{chunk_counter}"
                all_chunks.append(
                    {
                        "id": chunk_id,
                        "text": content,
                        "metadata": {
                            "scheme": scheme_name,
                            "source": pdf_path.name,
                            "page": page_idx,
                            "chunk_index": part_idx,
                        },
                    }
                )

    return all_chunks


def build_vector_store(chunks: list[dict]) -> None:
    """Index chunks into ChromaDB using SentenceTransformer embeddings."""
    try:
        import chromadb
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "chromadb and sentence-transformers are required for vector indexing."
        ) from exc

    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    model = SentenceTransformer(EMBEDDING_MODEL)

    # Prefix 'passage: ' helps E5-family models while remaining harmless on others
    texts_to_embed = [
        f"passage: {item['text']}" if "e5" in EMBEDDING_MODEL.lower() else item["text"]
        for item in chunks
    ]
    embeddings = model.encode(
        texts_to_embed,
        batch_size=32,
        show_progress_bar=False,
        normalize_embeddings=True,
    ).tolist()

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    try:
        client.delete_collection(name=COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    batch_size = 250
    for start in range(0, len(chunks), batch_size):
        end = start + batch_size
        batch = chunks[start:end]
        collection.add(
            ids=[c["id"] for c in batch],
            documents=[c["text"] for c in batch],
            metadatas=[
                {
                    "scheme": str(c["metadata"].get("scheme", "General Scheme")),
                    "source": str(c["metadata"].get("source", "unknown.pdf")),
                    "page": int(c["metadata"].get("page", 0)),
                    "chunk_index": int(c["metadata"].get("chunk_index", 1)),
                }
                for c in batch
            ],
            embeddings=embeddings[start:end],
        )


def ingest_all(data_dir: Path = DATA_DIR) -> list[dict]:
    chunks = extract_chunks_from_pdfs(data_dir)
    if not chunks:
        raise ValueError("No text chunks extracted from PDFs.")

    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    with open(CHUNKS_PATH, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    build_vector_store(chunks)
    return chunks


if __name__ == "__main__":
    created = ingest_all()
    schemes = sorted({c["metadata"]["scheme"] for c in created})
    print(f"Indexed {len(created)} chunks across schemes: {', '.join(schemes)}")
    print(f"Saved chunks to '{CHUNKS_PATH}' and ChromaDB to '{CHROMA_DIR}'.")