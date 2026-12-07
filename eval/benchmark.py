import json
import time
from pathlib import Path

from src.rag_llm import (
    bm25_search,
    dense_search,
    generate_grounded_answer,
    load_chunks,
    retrieve_hybrid,
)

BENCHMARK_QUERIES = [
    {
        "id": "Q1",
        "scheme": "PM-KISAN",
        "query": "PM-KISAN mein salana kitni rash aur kitni kishton mein milti hai?",
        "expected_terms": ["6000", "6,000", "installment", "three", "2000"],
    },
    {
        "id": "Q2",
        "scheme": "PM-KISAN",
        "query": "PM-KISAN ke liye patrata aur zameen ka kya niyam hai?",
        "expected_terms": ["land", "family", "beneficiar", "cultivable"],
    },
    {
        "id": "Q3",
        "scheme": "CLAIMS ADJUDICATION FAQS",
        "query": "PMJAY card late dene par kitne din tak back-dated registration ho sakta hai?",
        "expected_terms": ["5", "tms", "back"],
    },
    {
        "id": "Q4",
        "scheme": "CLAIMS ADJUDICATION FAQS",
        "query": "Claim settlement TAT kitna hai aur portability cases mein kitne din lagte hain?",
        "expected_terms": ["15", "30", "days"],
    },
    {
        "id": "Q5",
        "scheme": "CLAIMS ADJUDICATION FAQS",
        "query": "LAMA ya DAMA ke case mein surgery se pehle aur baad kitna claim milta hai?",
        "expected_terms": ["75%", "lama", "dama"],
    },
]


def _hit_rate(chunks: list[dict], expected_terms: list[str]) -> bool:
    combined = " ".join(c.get("text", "").lower() for c in chunks)
    return any(term.lower() in combined for term in expected_terms)


def run_benchmark(top_k: int = 4, run_llm: bool = True) -> dict:
    chunks = load_chunks()
    rows = []

    dense_hits_count = 0
    bm25_hits_count = 0
    hybrid_hits_count = 0

    for item in BENCHMARK_QUERIES:
        q = item["query"]
        scheme = item["scheme"]
        expected = item["expected_terms"]

        t0 = time.perf_counter()
        d_res = [c for c, _ in dense_search(q, top_k=top_k, scheme=scheme)]
        dense_ms = round((time.perf_counter() - t0) * 1000, 1)

        t1 = time.perf_counter()
        b_res = [c for c, _ in bm25_search(q, chunks, top_k=top_k, scheme=scheme)]
        bm25_ms = round((time.perf_counter() - t1) * 1000, 1)

        t2 = time.perf_counter()
        h_res = retrieve_hybrid(q, top_k=top_k, scheme=scheme)
        hybrid_ms = round((time.perf_counter() - t2) * 1000, 1)

        d_hit = _hit_rate(d_res, expected)
        b_hit = _hit_rate(b_res, expected)
        h_hit = _hit_rate(h_res, expected)

        dense_hits_count += int(d_hit)
        bm25_hits_count += int(b_hit)
        hybrid_hits_count += int(h_hit)

        llm_ms = 0.0
        model_used = ""
        if run_llm:
            rag_out = generate_grounded_answer(q, top_k=top_k, scheme=scheme)
            llm_ms = rag_out.get("latency_ms", {}).get("llm", 0.0)
            model_used = rag_out.get("model", "")

        rows.append(
            {
                "id": item["id"],
                "scheme": scheme,
                "dense_hit": d_hit,
                "bm25_hit": b_hit,
                "hybrid_hit": h_hit,
                "dense_ms": dense_ms,
                "bm25_ms": bm25_ms,
                "hybrid_ms": hybrid_ms,
                "llm_ms": llm_ms,
                "model": model_used,
            }
        )

    total_q = max(len(BENCHMARK_QUERIES), 1)
    summary = {
        "total_queries": len(BENCHMARK_QUERIES),
        "total_indexed_chunks": len(chunks),
        "top_k": top_k,
        "dense_recall_at_k": round(dense_hits_count / total_q, 2),
        "bm25_recall_at_k": round(bm25_hits_count / total_q, 2),
        "hybrid_recall_at_k": round(hybrid_hits_count / total_q, 2),
        "avg_hybrid_retrieval_ms": round(
            sum(r["hybrid_ms"] for r in rows) / total_q, 1
        ),
        "avg_llm_ms": round(sum(r["llm_ms"] for r in rows) / total_q, 1),
        "results": rows,
    }

    out_dir = Path("outputs/eval")
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "benchmark_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return summary


if __name__ == "__main__":
    rep = run_benchmark(top_k=4, run_llm=True)
    print("\n=== VoxBharat RAG Benchmark Summary ===")
    print(f"Indexed Chunks     : {rep['total_indexed_chunks']}")
    print(f"Dense Recall@4     : {rep['dense_recall_at_k'] * 100:.1f}%")
    print(f"BM25 Recall@4      : {rep['bm25_recall_at_k'] * 100:.1f}%")
    print(f"Hybrid RRF Recall@4: {rep['hybrid_recall_at_k'] * 100:.1f}%")
    print(f"Avg Hybrid Latency : {rep['avg_hybrid_retrieval_ms']} ms")
    print(f"Avg LLM Latency    : {rep['avg_llm_ms']} ms")
    print("Saved report to    : outputs/eval/benchmark_report.json")