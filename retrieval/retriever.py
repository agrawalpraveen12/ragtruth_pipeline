"""
Phase 3 — retriever.py
Shared retriever used by ALL systems (B, C, D, E).

Functions:
  retrieve(query, k)       → top-k passages (used by System B, C)
  retrieve_top20(query)    → top-20 pool (used by System D, E before reranking)

Usage:
  from retrieval.retriever import retrieve, retrieve_top20
"""

import os
import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

INDEX_DIR  = "retrieval/index"
MODEL_NAME = "all-MiniLM-L6-v2"

# ── Lazy-load globals (loaded once, reused across all calls) ──
_model   = None
_index   = None
_store   = None

def _load():
    global _model, _index, _store

    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)

    if _index is None:
        faiss_path = os.path.join(INDEX_DIR, "faiss.index")
        if not os.path.exists(faiss_path):
            raise FileNotFoundError(
                f"FAISS index not found at {faiss_path}. "
                "Run: python retrieval/build_index.py first."
            )
        _index = faiss.read_index(faiss_path)

    if _store is None:
        store_path = os.path.join(INDEX_DIR, "passage_store.json")
        with open(store_path, encoding="utf-8") as f:
            _store = json.load(f)

def retrieve(query: str, k: int = 5) -> list[dict]:
    """
    Retrieve top-k passages for a query.
    Returns list of dicts: [{text, passage_id, score}, ...]
    Used by: System B, System C
    """
    _load()

    query_vec = _model.encode([query], convert_to_numpy=True,
                               normalize_embeddings=True).astype("float32")
    scores, indices = _index.search(query_vec, k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        entry = _store[idx]
        results.append({
            "text":       entry["text"],
            "passage_id": entry["passage_id"],
            "score":      float(score)
        })
    return results

def retrieve_top20(query: str) -> list[dict]:
    """
    Retrieve top-20 passages — used as the reranking pool.
    Used by: System D, System E (before CrossEncoder reranking)
    """
    return retrieve(query, k=20)

if __name__ == "__main__":
    # ── Quick test ────────────────────────────────────────────
    import time

    print("\nTesting retriever...\n")

    test_queries = [
        "Who built the Eiffel Tower?",
        "What causes DNA mutations?",
        "How does photosynthesis work?",
    ]

    for q in test_queries:
        start = time.time()
        results = retrieve(q, k=3)
        elapsed = (time.time() - start) * 1000

        print(f"Query : {q}")
        print(f"Time  : {elapsed:.1f}ms")
        for i, r in enumerate(results):
            print(f"  [{i+1}] score={r['score']:.4f} | {r['text'][:80]}...")
        print()

    print("✅ Retriever working. Phase 3 complete.")
    print("   Say 'Phase 3 done' to get Phase 4 code.\n")