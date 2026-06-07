"""
systems/run_all_systems_v2.py
Run all 5 RAG systems on HalluRAG-Eval 1480-question dataset.
Uses Groq (llama-3.1-8b-instant) only. On rate limit: wait 60s and retry.

Run from hallu_rag/ root:
    python systems/run_all_systems_v2.py
"""

import os, sys, json, asyncio, time
sys.path.insert(0, ".")

from tqdm import tqdm
from tqdm.asyncio import tqdm_asyncio
from retrieval.retriever import retrieve, retrieve_top20
from utils.llm_client import ask_async, GROQ_MODEL

# ── CrossEncoder lazy init ─────────────────────────────────────────
_reranker = None

def get_reranker():
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder
        _reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    return _reranker

def rerank(query: str, docs: list, top_k: int = 5) -> list:
    if not docs:
        return docs
    reranker = get_reranker()
    pairs = [(query, d["text"]) for d in docs]
    scores = reranker.predict(pairs)
    ranked = sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)
    return [d for _, d in ranked[:top_k]]

DATASET     = "data/hallurag_eval_v2/full_dataset.json"
OUT_DIR     = "results/raw_v2"
CONCURRENCY = 10
MODEL_KEY   = "claude"
os.makedirs(OUT_DIR, exist_ok=True)

REWRITE_SYSTEM = (
    "Rewrite the following question as a concise search query optimized for document retrieval. "
    "Output only the rewritten query, nothing else."
)

CONSTRAINED_SYSTEM = (
    "You are a factual assistant. Answer ONLY using information from the provided documents. "
    "If the documents do not contain enough information to answer, say exactly: "
    "'Insufficient information.' "
    "Do not add prior knowledge. Be concise (1-3 sentences)."
)

QUOTE_SYSTEM = (
    "You are a precise assistant. Answer the question by closely paraphrasing "
    "relevant sentences from the provided documents. Stay very close to the exact "
    "wording of the documents. "
    "If the documents do not contain enough information, say exactly: "
    "'Insufficient information.' Be concise (1-3 sentences)."
)

FILTER_SYSTEM = (
    "You are a strict fact-checker. Review the draft answer sentence by sentence. "
    "Keep a sentence ONLY if it is directly and explicitly supported by the documents. "
    "Copy each kept sentence EXACTLY as it appears in the draft — no rephrasing whatsoever. "
    "If no sentences pass, return exactly: 'Insufficient information.' "
    "Return only the kept sentences, nothing else."
)

def load_dataset() -> list:
    with open(DATASET, encoding="utf-8") as f:
        return json.load(f)


def skip_check(out_path: str, threshold: int) -> bool:
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as f:
            data = json.load(f)
        if len(data) >= threshold:
            print(f"  Skipping {os.path.basename(out_path)} — already {len(data)} entries")
            return True
    return False


# ── System A: No retrieval ─────────────────────────────────────────
async def run_system_a(dataset: list):
    out_path = os.path.join(OUT_DIR, f"system_a_{MODEL_KEY}.json")
    if skip_check(out_path, len(dataset)):
        return

    semaphore = asyncio.Semaphore(CONCURRENCY)

    async def process(entry):
        answer = await ask_async(
            semaphore, None,
            f"Answer this question in 1-3 sentences:\n{entry['question']}",
            max_tokens=200
        )
        return {
            "id": entry["id"], "question": entry["question"],
            "ground_truth": entry["ground_truth"], "subset": entry["subset"],
            "system": "A", "model": GROQ_MODEL, "model_key": MODEL_KEY,
            "answer": answer, "retrieved_docs": []
        }

    tasks   = [process(e) for e in dataset]
    results = await tqdm_asyncio.gather(*tasks, desc="  System A")
    json.dump(results, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"  Saved {len(results)} entries -> {out_path}")


# ── System B: Standard RAG k=5 ────────────────────────────────────
async def run_system_b(dataset: list):
    out_path = os.path.join(OUT_DIR, f"system_b_{MODEL_KEY}_k5.json")
    if skip_check(out_path, len(dataset)):
        return

    semaphore = asyncio.Semaphore(CONCURRENCY)

    async def process(entry):
        docs     = retrieve(entry["question"], k=5)
        doc_text = "\n\n".join([f"[Doc {i+1}]: {d['text']}" for i, d in enumerate(docs)])
        answer   = await ask_async(
            semaphore,
            "You are a helpful assistant. Use the provided documents to answer the question.",
            f"Documents:\n{doc_text}\n\nQuestion: {entry['question']}\n\nAnswer in 1-3 sentences.",
            max_tokens=200
        )
        return {
            "id": entry["id"], "question": entry["question"],
            "ground_truth": entry["ground_truth"], "subset": entry["subset"],
            "system": "B", "model": GROQ_MODEL, "model_key": MODEL_KEY, "k": 5,
            "answer": answer,
            "retrieved_docs": [{"text": d["text"], "passage_id": d["passage_id"], "score": d["score"]} for d in docs]
        }

    tasks   = [process(e) for e in dataset]
    results = await tqdm_asyncio.gather(*tasks, desc="  System B")
    json.dump(results, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"  Saved {len(results)} entries -> {out_path}")


# ── System C: RAG + Constrained Prompt k=5 ────────────────────────
async def run_system_c(dataset: list):
    out_path = os.path.join(OUT_DIR, f"system_c_{MODEL_KEY}_k5.json")
    if skip_check(out_path, len(dataset)):
        return

    semaphore = asyncio.Semaphore(CONCURRENCY)

    async def process(entry):
        docs     = retrieve(entry["question"], k=5)
        doc_text = "\n\n".join([f"[Doc {i+1}]: {d['text']}" for i, d in enumerate(docs)])
        answer   = await ask_async(
            semaphore, CONSTRAINED_SYSTEM,
            f"Documents:\n{doc_text}\n\nQuestion: {entry['question']}",
            max_tokens=200
        )
        return {
            "id": entry["id"], "question": entry["question"],
            "ground_truth": entry["ground_truth"], "subset": entry["subset"],
            "system": "C", "model": GROQ_MODEL, "model_key": MODEL_KEY, "k": 5,
            "answer": answer,
            "retrieved_docs": [{"text": d["text"], "passage_id": d["passage_id"], "score": d["score"]} for d in docs]
        }

    tasks   = [process(e) for e in dataset]
    results = await tqdm_asyncio.gather(*tasks, desc="  System C")
    json.dump(results, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"  Saved {len(results)} entries -> {out_path}")


# ── Precompute: async query rewrites + FAISS top-5 retrieval ──────
# (System D improvement: better queries via LLM rewriting, no CrossEncoder needed)
async def precompute_advanced(dataset: list) -> dict:
    print(f"\n  Precomputing {len(dataset)} query rewrites (async)...")
    semaphore = asyncio.Semaphore(CONCURRENCY)

    async def rewrite_one(entry):
        rq = await ask_async(semaphore, REWRITE_SYSTEM, entry["question"],
                             max_tokens=60, temperature=0.3)
        return entry["id"], rq

    rewrite_tasks = [rewrite_one(e) for e in dataset]
    rewrite_results = await tqdm_asyncio.gather(*rewrite_tasks, desc="  rewrites")
    rq_map = {eid: rq for eid, rq in rewrite_results}

    print(f"  FAISS retrieval for {len(dataset)} rewritten queries...")
    precomputed = {}
    for entry in tqdm(dataset, desc="  faiss-k5"):
        rq   = rq_map[entry["id"]]
        docs = retrieve(rq, k=5)
        precomputed[entry["id"]] = {"rewritten_q": rq, "reranked_docs": docs}

    print("  Precompute done.")
    return precomputed


# ── System D: Advanced RAG — query rewrite + top-20 → CrossEncoder rerank → top-5 ──
async def run_system_d(dataset: list):
    out_path = os.path.join(OUT_DIR, f"system_d_{MODEL_KEY}_k5.json")
    if skip_check(out_path, len(dataset)):
        return

    semaphore = asyncio.Semaphore(CONCURRENCY)

    async def process(entry):
        # Stage 1: rewrite query for better retrieval
        rq = await ask_async(semaphore, REWRITE_SYSTEM, entry["question"],
                             max_tokens=60, temperature=0.3)
        # Stage 2: FAISS top-20 → CrossEncoder rerank → top-5
        candidates = retrieve_top20(rq)
        docs       = rerank(rq, candidates, top_k=5)
        doc_text   = "\n\n".join([f"[Doc {i+1}]: {d['text']}" for i, d in enumerate(docs)])
        answer     = await ask_async(
            semaphore, QUOTE_SYSTEM,
            f"Documents:\n{doc_text}\n\nQuestion: {entry['question']}",
            max_tokens=200
        )
        return {
            "id": entry["id"], "question": entry["question"],
            "ground_truth": entry["ground_truth"], "subset": entry["subset"],
            "system": "D", "model": GROQ_MODEL, "model_key": MODEL_KEY, "k": 5,
            "rewritten_query": rq,
            "answer": answer,
            "retrieved_docs": [{"text": d["text"], "passage_id": d["passage_id"], "score": d["score"]} for d in docs]
        }

    tasks   = [process(e) for e in dataset]
    results = await tqdm_asyncio.gather(*tasks, desc="  System D")
    json.dump(results, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"  Saved {len(results)} entries -> {out_path}")


# ── System E: Advanced RAG + query rewrite + top-20 → rerank + Claim Filtering [NOVEL] ──
async def run_system_e(dataset: list):
    out_path = os.path.join(OUT_DIR, f"system_e_{MODEL_KEY}_k5.json")
    if skip_check(out_path, len(dataset)):
        return

    semaphore = asyncio.Semaphore(CONCURRENCY)

    async def process(entry):
        # Stage 1: rewrite query for better retrieval
        rq = await ask_async(semaphore, REWRITE_SYSTEM, entry["question"],
                             max_tokens=60, temperature=0.3)
        # Stage 2: FAISS top-20 → CrossEncoder rerank → top-5
        candidates = retrieve_top20(rq)
        docs       = rerank(rq, candidates, top_k=5)
        doc_text   = "\n\n".join([f"[Doc {i+1}]: {d['text']}" for i, d in enumerate(docs)])
        # Step 3: quote-close draft
        draft  = await ask_async(
            semaphore, QUOTE_SYSTEM,
            f"Documents:\n{doc_text}\n\nQuestion: {entry['question']}",
            max_tokens=200
        )
        # Step 4: post-hoc claim filtering
        answer = await ask_async(
            semaphore, FILTER_SYSTEM,
            f"Documents:\n{doc_text}\n\nDraft answer: {draft}",
            max_tokens=200
        )
        return {
            "id": entry["id"], "question": entry["question"],
            "ground_truth": entry["ground_truth"], "subset": entry["subset"],
            "system": "E", "model": GROQ_MODEL, "model_key": MODEL_KEY, "k": 5,
            "rewritten_query": rq,
            "draft_answer": draft,
            "answer": answer,
            "retrieved_docs": [{"text": d["text"], "passage_id": d["passage_id"], "score": d["score"]} for d in docs]
        }

    tasks   = [process(e) for e in dataset]
    results = await tqdm_asyncio.gather(*tasks, desc="  System E")
    json.dump(results, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"  Saved {len(results)} entries -> {out_path}")


# ── Main ───────────────────────────────────────────────────────────
async def main():
    print("\n" + "="*60)
    print("  RAG HALLUCINATION PIPELINE v2 — HalluRAG-Eval 1480 questions")
    print("  Groq llama-3.1-8b-instant (primary)")
    print("="*60)

    dataset = load_dataset()
    print(f"  Loaded {len(dataset)} questions from dataset")
    LIMIT = 200  # set to None for full run
    if LIMIT:
        import random
        random.seed(42)
        dataset = random.sample(dataset, LIMIT)
    print(f"  Running on {len(dataset)} questions\n")

    start = time.time()

    print("--- System A: Baseline (no retrieval) ---")
    await run_system_a(dataset)

    print("\n--- System B: Standard RAG k=5 ---")
    await run_system_b(dataset)

    print("\n--- System C: RAG + Constrained Prompt k=5 ---")
    await run_system_c(dataset)

    print("\n--- System D: Advanced RAG (quote-close prompt) ---")
    await run_system_d(dataset)

    print("\n--- System E: Advanced RAG + Claim Filtering [NOVEL] ---")
    await run_system_e(dataset)

    elapsed = (time.time() - start) / 60

    print("\n" + "="*60)
    print("  FILES CREATED")
    print("="*60)
    for fname in sorted(os.listdir(OUT_DIR)):
        if fname.endswith(".json"):
            with open(os.path.join(OUT_DIR, fname), encoding="utf-8") as f:
                data = json.load(f)
            print(f"  {fname:<40} {len(data):>5} entries")

    print(f"\n  Total time: {elapsed:.1f} minutes")
    print("  Next step: python detection/run_detection_v2.py")
    print("="*60 + "\n")


if __name__ == "__main__":
    asyncio.run(main())
