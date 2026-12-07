import json
import math
import os
import re
import time
from collections import Counter
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

CHROMA_DIR = Path(os.getenv("CHROMA_DIR", "chroma_db"))
CHUNKS_PATH = CHROMA_DIR / "chunks.json"
COLLECTION_NAME = os.getenv("CHROMA_COLLECTION", "voxbharat_schemes")
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", "intfloat/multilingual-e5-small"
)

_EMBEDDER = None
_CHROMA_COLLECTION = None
_CHUNKS_CACHE = None


def _get_embedder():
    global _EMBEDDER
    if _EMBEDDER is None:
        from sentence_transformers import SentenceTransformer

        _EMBEDDER = SentenceTransformer(EMBEDDING_MODEL)
    return _EMBEDDER


def _get_collection():
    global _CHROMA_COLLECTION
    if _CHROMA_COLLECTION is None and CHROMA_DIR.exists():
        try:
            import chromadb

            client = chromadb.PersistentClient(path=str(CHROMA_DIR))
            _CHROMA_COLLECTION = client.get_collection(name=COLLECTION_NAME)
        except Exception:
            _CHROMA_COLLECTION = None
    return _CHROMA_COLLECTION


def load_chunks() -> list[dict]:
    global _CHUNKS_CACHE
    if _CHUNKS_CACHE is None:
        if not CHUNKS_PATH.exists():
            raise FileNotFoundError(
                f"Chunks file not found at '{CHUNKS_PATH}'. Run 'python -m src.ingest' first."
            )
        with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
            _CHUNKS_CACHE = json.load(f)
    return _CHUNKS_CACHE


def get_available_schemes() -> list[str]:
    try:
        chunks = load_chunks()
        schemes = sorted(
            {
                str(c.get("metadata", {}).get("scheme", "")).strip()
                for c in chunks
                if c.get("metadata", {}).get("scheme")
            }
        )
        return schemes
    except Exception:
        return []


def resolve_scheme_name(scheme: str | None) -> str | None:
    """Match requested scheme against available indexed schemes; return None if unmatched."""
    if not scheme or scheme.strip().lower() in {"", "all", "all schemes"}:
        return None

    target = scheme.strip().lower()
    available = get_available_schemes()
    if not available:
        return None

    for s in available:
        if s.lower() == target:
            return s

    for s in available:
        if target in s.lower() or s.lower() in target:
            return s

    # Name mismatch case: do not block retrieval with a non-existent tag
    return None


def infer_scheme_from_query(query: str) -> str | None:
    q = query.lower()
    candidate = None

    if any(
        k in q
        for k in [
            "pmjdy",
            "jan dhan",
            "jandhan",
            "जन धन",
            "जनधन",
            "overdraft",
            "rupay",
            "claim",
            "claims",
            "adjudication",
            "faq",
        ]
    ):
        candidate = "PMJDY"
    elif any(
        k in q
        for k in [
            "pm-kisan",
            "pmkisan",
            "kisan",
            "किसान",
            "6000",
            "2000",
            "kist",
            "किस्त",
        ]
    ):
        candidate = "PM-KISAN"
    elif any(k in q for k in ["ayushman", "pmjay", "pm-jay", "आयुष्मान"]):
        candidate = "Ayushman Bharat"

    return resolve_scheme_name(candidate)


def expand_query_keywords(query: str) -> str:
    """Map common Hindi/Hinglish welfare terms to English policy keywords for BM25."""
    q = query.lower()
    expansions = [query]

    mapping = {
        "पात्रता": "eligibility criteria beneficiary exclusion",
        "योग्यता": "eligibility criteria beneficiary",
        "patrata": "eligibility criteria beneficiary",
        "किस्त": "installment amount 6000 2000",
        "kist": "installment amount 6000 2000",
        "जमीन": "land ownership cultivable land transfer succession",
        "zameen": "land ownership cultivable land transfer succession",
        "बैंक": "bank account dbt aadhaar seeding",
        "खाता": "zero balance bank account savings account",
        "khata": "zero balance bank account savings account",
        "बीमा": "accident insurance life cover 30000 1 lakh 2 lakh",
        "bima": "accident insurance life cover",
        "ओवरड्राफ्ट": "overdraft facility 5000 10000",
        "overdraft": "overdraft facility 5000 10000",
        "दस्तावेज": "documents aadhaar kyc officially valid",
        "kyc": "officially valid document ovd kyc",
        "परिवार": "family definition husband wife minor children",
        "क्लेम": "claim adjudication settlement approval rejection",
    }

    for key, extra in mapping.items():
        if key in q:
            expansions.append(extra)

    return " ".join(expansions)


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9\u0900-\u097F]+", text.lower())


def bm25_search(
    query: str,
    chunks: list[dict],
    top_k: int = 8,
    scheme: str | None = None,
) -> list[tuple[dict, float]]:
    matched_scheme = resolve_scheme_name(scheme)
    filtered = [
        c
        for c in chunks
        if not matched_scheme
        or str(c.get("metadata", {}).get("scheme", "")).lower()
        == matched_scheme.lower()
    ]
    if not filtered:
        filtered = chunks

    expanded = expand_query_keywords(query)
    q_tokens = _tokenize(expanded)
    if not q_tokens:
        return []

    docs_tokens = [_tokenize(c.get("text", "")) for c in filtered]
    num_docs = len(docs_tokens)
    avgdl = sum(len(dt) for dt in docs_tokens) / max(num_docs, 1)

    df = Counter()
    for dt in docs_tokens:
        for term in set(dt):
            df[term] += 1

    k1 = 1.5
    b = 0.75
    scored = []

    for chunk, dt in zip(filtered, docs_tokens):
        if not dt:
            continue
        tf = Counter(dt)
        doc_len = len(dt)
        score = 0.0
        for term in q_tokens:
            if term not in tf:
                continue
            idf = math.log(1 + (num_docs - df[term] + 0.5) / (df[term] + 0.5))
            freq = tf[term]
            denom = freq + k1 * (1 - b + b * (doc_len / max(avgdl, 1e-6)))
            score += idf * ((freq * (k1 + 1)) / denom)
        if score > 0:
            scored.append((chunk, score))

    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_k]


def dense_search(
    query: str,
    top_k: int = 8,
    scheme: str | None = None,
) -> list[tuple[dict, float]]:
    collection = _get_collection()
    if collection is None:
        return []

    embedder = _get_embedder()
    formatted_query = (
        f"query: {query}" if "e5" in EMBEDDING_MODEL.lower() else query
    )
    q_emb = embedder.encode(
        [formatted_query],
        normalize_embeddings=True,
    ).tolist()

    matched_scheme = resolve_scheme_name(scheme)
    where_filter = {"scheme": matched_scheme} if matched_scheme else None

    try:
        res = collection.query(
            query_embeddings=q_emb,
            n_results=top_k,
            where=where_filter,
        )
    except Exception:
        # Fallback without filter if metadata differs
        try:
            res = collection.query(
                query_embeddings=q_emb,
                n_results=top_k,
            )
        except Exception:
            return []

    ids = (res.get("ids") or [[]])[0]
    docs = (res.get("documents") or [[]])[0]
    metas = (res.get("metadatas") or [[]])[0]
    dists = (res.get("distances") or [[]])[0]

    results = []
    for cid, doc, meta, dist in zip(ids, docs, metas, dists):
        similarity = max(0.0, 1.0 - float(dist))
        results.append(
            (
                {
                    "id": cid,
                    "text": doc,
                    "metadata": meta or {},
                },
                similarity,
            )
        )
    return results


def retrieve_hybrid(
    query: str,
    top_k: int = 4,
    scheme: str | None = None,
) -> list[dict]:
    """Combine Dense Chroma retrieval and BM25 lexical search using Reciprocal Rank Fusion."""
    chunks = load_chunks()
    active_scheme = (
        resolve_scheme_name(scheme)
        if scheme and scheme.strip().lower() not in {"", "all", "all schemes"}
        else infer_scheme_from_query(query)
    )

    dense_hits = dense_search(query, top_k=top_k * 2, scheme=active_scheme)
    bm25_hits = bm25_search(query, chunks, top_k=top_k * 2, scheme=active_scheme)

    if len(dense_hits) + len(bm25_hits) == 0 and active_scheme:
        dense_hits = dense_search(query, top_k=top_k * 2, scheme=None)
        bm25_hits = bm25_search(query, chunks, top_k=top_k * 2, scheme=None)

    rrf_k = 60.0
    fused_scores: dict[str, float] = {}
    chunk_by_id: dict[str, dict] = {}

    for rank, (chunk, _) in enumerate(dense_hits, start=1):
        cid = chunk["id"]
        chunk_by_id[cid] = chunk
        fused_scores[cid] = fused_scores.get(cid, 0.0) + (1.0 / (rrf_k + rank))

    for rank, (chunk, _) in enumerate(bm25_hits, start=1):
        cid = chunk["id"]
        chunk_by_id[cid] = chunk
        fused_scores[cid] = fused_scores.get(cid, 0.0) + (1.0 / (rrf_k + rank))

    ranked_ids = sorted(
        fused_scores.keys(), key=lambda x: fused_scores[x], reverse=True
    )[:top_k]
    results = []
    for cid in ranked_ids:
        item = dict(chunk_by_id[cid])
        item["score"] = round(fused_scores[cid], 4)
        results.append(item)
    return results


def resolve_model(client: Groq) -> str:
    configured = os.getenv("GROQ_CHAT_MODEL", "").strip()
    if configured:
        return configured

    preferred_chat_models = [
        "llama-3.3-70b-versatile",
        "llama-3.1-8b-instant",
        "openai/gpt-oss-120b",
        "qwen/qwen3-32b",
    ]
    blocked_substrings = (
        "orpheus",
        "whisper",
        "tts",
        "playai",
        "guard",
        "embed",
        "vision",
        "audio",
    )

    try:
        available_chat = [
            m.id
            for m in client.models.list().data
            if not any(bad in m.id.lower() for bad in blocked_substrings)
        ]
        for candidate in preferred_chat_models:
            if candidate in available_chat:
                return candidate
        if available_chat:
            return available_chat[0]
    except Exception:
        pass

    return "llama-3.1-8b-instant"


def generate_grounded_answer(
    query: str,
    top_k: int = 4,
    scheme: str | None = None,
) -> dict:
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is missing in environment.")

    t0 = time.perf_counter()
    retrieved = retrieve_hybrid(query=query, top_k=top_k, scheme=scheme)
    retrieval_ms = round((time.perf_counter() - t0) * 1000, 1)

    if not retrieved:
        return {
            "answer": "माफ़ कीजिए, उपलब्ध सरकारी योजना दस्तावेज़ों में इस प्रश्न से जुड़ी स्पष्ट जानकारी नहीं मिली।",
            "sources": [],
            "latency_ms": {"retrieval": retrieval_ms, "llm": 0.0},
        }

    context_blocks = []
    sources = []
    seen_sources = set()

    for idx, item in enumerate(retrieved, start=1):
        meta = item.get("metadata", {})
        scheme_tag = meta.get("scheme", "Scheme")
        src_name = meta.get("source", "document.pdf")
        page_num = meta.get("page", "?")
        context_blocks.append(
            f"[Source {idx} | Scheme: {scheme_tag} | File: {src_name} | Page: {page_num}]\n{item['text']}"
        )
        key = (scheme_tag, src_name, page_num)
        if key not in seen_sources:
            seen_sources.add(key)
            sources.append(
                {
                    "scheme": scheme_tag,
                    "source": src_name,
                    "page": page_num,
                    "score": item.get("score", 0.0),
                }
            )

    context_text = "\n\n".join(context_blocks)

    system_prompt = (
        "आप VoxBharat हैं, जो भारतीय सरकारी कल्याण योजनाओं की सटीक जानकारी देने वाले सहायक हैं। "
        "केवल नीचे दिए गए आधिकारिक दस्तावेज़ संदर्भ (Context) के आधार पर सरल, स्पष्ट और प्राकृतिक हिंदी में उत्तर दें। "
        "कोई भी नियम, राशि या तारीख अपनी ओर से न जोड़ें। "
        "उत्तर को 3 से 5 छोटे वाक्यों या बुलेट बिंदुओं में रखें ताकि आवाज़ (Voice) में सुनने पर भी आसानी से समझ आए। "
        "यदि संदर्भ में उत्तर उपलब्ध नहीं है, तो विनम्रता से स्पष्ट कहें कि दिए गए दस्तावेज़ में यह जानकारी उपलब्ध नहीं है।"
    )

    user_prompt = (
        f"आधिकारिक दस्तावेज़ संदर्भ:\n{context_text}\n\n"
        f"नागरिक का प्रश्न: {query}\n\n"
        "सरल हिंदी में सटीक उत्तर:"
    )

    client = Groq(api_key=api_key)
    model_name = resolve_model(client)

    t1 = time.perf_counter()
    completion = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
        max_tokens=450,
    )
    llm_ms = round((time.perf_counter() - t1) * 1000, 1)

    answer = (completion.choices[0].message.content or "").strip()

    return {
        "answer": answer,
        "sources": sources,
        "model": model_name,
        "latency_ms": {
            "retrieval": retrieval_ms,
            "llm": llm_ms,
        },
    }


if __name__ == "__main__":
    sample_q = "PM-KISAN में पात्रता और किस्त की राशि क्या है?"
    res = generate_grounded_answer(sample_q)
    print("Model:", res.get("model"))
    print("Latency (ms):", res.get("latency_ms"))
    print("Answer:\n", res["answer"])
    print("Sources:", res["sources"])