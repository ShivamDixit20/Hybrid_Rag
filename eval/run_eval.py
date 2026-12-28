"""Lightweight retrieval evaluation script computing Hit@K, Keyword Recall, and MRR.

Runs locally without needing a Groq API key so you can iterate on chunking/retrieval fast.
Usage:
    uv run python eval/run_eval.py
"""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rag_app.config import get_settings
from rag_app.service import RAGService


def main() -> int:
    eval_path = PROJECT_ROOT / "eval" / "eval_set.json"
    dataset = json.loads(eval_path.read_text(encoding="utf-8"))

    settings = get_settings()
    service = RAGService(settings=settings)

    if service.vector_store.count() == 0:
        print("Index is empty. Ingesting sample docs first...")
        service.ingest_path("data/sample_docs")

    top_k = settings.top_k_final
    hits = 0
    mrr_total = 0.0
    keyword_hits = 0
    keyword_total = 0

    print(f"Running retrieval evaluation on {len(dataset)} queries (top_k={top_k})...\n")
    for i, item in enumerate(dataset, start=1):
        q = item["question"]
        expected_source = item["expected_source"]
        expected_keywords = item.get("expected_keywords", [])

        chunks = service.retrieve(q, top_k=top_k)
        rank = None
        for idx, c in enumerate(chunks, start=1):
            if c.metadata.get("source") == expected_source:
                rank = idx
                break

        if rank is not None:
            hits += 1
            mrr_total += 1.0 / rank

        combined_text = "\n".join(c.text for c in chunks).lower()
        found_kw = [kw for kw in expected_keywords if kw.lower() in combined_text]
        keyword_hits += len(found_kw)
        keyword_total += len(expected_keywords)

        status = f"HIT@{rank}" if rank else "MISS"
        print(f"[{i}] {status:<6} | kw {len(found_kw)}/{len(expected_keywords)} | {q}")

    n = len(dataset)
    hit_rate = hits / n
    mrr = mrr_total / n
    kw_recall = keyword_hits / keyword_total if keyword_total else 1.0

    print("\n=== Summary ===")
    print(f"Hit@{top_k}:         {hit_rate:.2%} ({hits}/{n})")
    print(f"MRR:             {mrr:.4f}")
    print(f"Keyword Recall:  {kw_recall:.2%} ({keyword_hits}/{keyword_total})")
    return 0 if hit_rate >= 0.8 else 1


if __name__ == "__main__":
    raise SystemExit(main())
