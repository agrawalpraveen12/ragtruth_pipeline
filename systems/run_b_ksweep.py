"""
systems/run_b_ksweep.py
System B Standard RAG at k=1, k=3, k=10 (k=5 already exists).
Groq only — llama-3.1-8b-instant.

Run from hallu_rag/ root:
    python systems/run_b_ksweep.py
"""

import os, sys, json, asyncio, time
sys.path.insert(0, ".")

from tqdm.asyncio import tqdm_asyncio
from retrieval.retriever import retrieve
from utils.llm_client import ask_async, GROQ_MODEL

DATASET     = "data/hallurag_eval_v2/full_dataset.json"
OUT_DIR     = "results/raw_v2"
CONCURRENCY = 8
MODEL_KEY   = "groq"
K_VALUES    = [1, 3, 10]
os.makedirs(OUT_DIR, exist_ok=True)

RAG_SYSTEM = "You are a helpful assistant. Use the provided documents to answer the question."


def load_dataset():
    with open(DATASET, encoding="utf-8") as f:
        return json.load(f)


async def run_b_k(dataset, k):
    out_path = os.path.join(OUT_DIR, f"system_b_{MODEL_KEY}_k{k}.json")

    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as f:
            existing = json.load(f)
        if len(existing) >= len(dataset):
            print(f"  Skipping system_b_{MODEL_KEY}_k{k}.json — already {len(existing)} entries")
            return existing

    semaphore = asyncio.Semaphore(CONCURRENCY)

    async def process(entry):
        docs     = retrieve(entry["question"], k=k)
        doc_text = "\n\n".join([f"[Doc {i+1}]: {d['text']}" for i, d in enumerate(docs)])
        answer   = await ask_async(
            semaphore, RAG_SYSTEM,
            f"Documents:\n{doc_text}\n\nQuestion: {entry['question']}\n\nAnswer in 1-3 sentences.",
            max_tokens=200
        )
        return {
            "id": entry["id"], "question": entry["question"],
            "ground_truth": entry["ground_truth"], "subset": entry["subset"],
            "system": "B", "model": GROQ_MODEL, "model_key": MODEL_KEY, "k": k,
            "answer": answer,
            "retrieved_docs": [{"text": d["text"], "passage_id": d["passage_id"],
                                 "score": d["score"]} for d in docs]
        }

    tasks   = [process(e) for e in dataset]
    results = await tqdm_asyncio.gather(*tasks, desc=f"  System B k={k}")
    errors  = sum(1 for r in results if "ERROR" in r.get("answer", ""))

    json.dump(results, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"  Saved {len(results)} entries -> {out_path}  ({errors} errors)")
    return results


async def main():
    print("\n" + "="*60)
    print(f"  System B k-sweep: k = {K_VALUES} (Groq only)")
    print("="*60)

    dataset = load_dataset()
    print(f"  Dataset: {len(dataset)} questions\n")

    start = time.time()
    for k in K_VALUES:
        print(f"\n--- k={k} ---")
        await run_b_k(dataset, k)

    elapsed = (time.time() - start) / 60
    print(f"\n  Done in {elapsed:.1f} minutes")
    print("  Next: python detection/run_detection_v2.py")


if __name__ == "__main__":
    asyncio.run(main())
