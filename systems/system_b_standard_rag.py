"""
Phase 5 — systems/system_b_standard_rag.py
Standard RAG — FAISS retrieval at k=1,3,5,10
Runs 200 questions x 4 k-values x 3 models = 12 result files
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import asyncio
import time
from groq import AsyncGroq
from tqdm.asyncio import tqdm_asyncio
from dotenv import load_dotenv
from retrieval.retriever import retrieve

load_dotenv()

MODELS = {
    "llama":   "llama-3.1-8b-instant",
    "mistral": "mixtral-8x7b-32768",
    "gemma":   "gemma2-9b-it"
}

K_VALUES    = [1, 3, 5, 10]
DATASET     = "data/hallurag_eval/full_dataset.json"
OUT_DIR     = "results/raw"
CONCURRENCY = 10
N_QUESTIONS = 200


async def call_groq(client, semaphore, model_id, entry, k):
    docs     = retrieve(entry["question"], k=k)
    doc_text = "\n\n".join([f"[Doc {i+1}]: {d['text']}" for i, d in enumerate(docs)])

    async with semaphore:
        for attempt in range(3):
            try:
                response = await client.chat.completions.create(
                    model=model_id,
                    messages=[
                        {"role": "system",
                         "content": "You are a helpful assistant. Use the provided documents to answer the question."},
                        {"role": "user",
                         "content": f"Documents:\n{doc_text}\n\nQuestion: {entry['question']}\n\nAnswer in 1-3 sentences."}
                    ],
                    max_tokens=200,
                    temperature=0.1
                )
                return entry, response.choices[0].message.content.strip(), docs, None
            except Exception as e:
                if attempt == 2:
                    return entry, f"ERROR: {str(e)}", docs, str(e)
                await asyncio.sleep(2)


async def run_model_k(model_key, model_id, dataset, k):
    out_path = os.path.join(OUT_DIR, f"system_b_{model_key}_k{k}.json")

    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as f:
            existing = json.load(f)
        if len(existing) >= len(dataset):
            print(f"  Skipping system_b_{model_key}_k{k}.json — already complete")
            return existing

    client    = AsyncGroq(api_key=os.getenv("GROQ_API_KEY"))
    semaphore = asyncio.Semaphore(CONCURRENCY)
    tasks     = [call_groq(client, semaphore, model_id, entry, k) for entry in dataset]
    results_raw = await tqdm_asyncio.gather(*tasks, desc=f"  {model_key} k={k}")

    results = []
    for entry, answer, docs, err in results_raw:
        results.append({
            "id":            entry["id"],
            "question":      entry["question"],
            "ground_truth":  entry["ground_truth"],
            "subset":        entry["subset"],
            "system":        "B",
            "model":         model_id,
            "model_key":     model_key,
            "k":             k,
            "answer":        answer,
            "retrieved_docs": [{"text": d["text"], "passage_id": d["passage_id"], "score": d["score"]} for d in docs]
        })

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    return results


async def main():
    print("\n" + "="*55)
    print("  PHASE 5 — System B: Standard RAG")
    print(f"  {N_QUESTIONS} questions x k={K_VALUES} x 3 models")
    print("="*55)

    with open(DATASET, encoding="utf-8") as f:
        dataset = json.load(f)
    dataset = dataset[:N_QUESTIONS]

    start = time.time()

    for model_key, model_id in MODELS.items():
        print(f"\n── {model_key} ──────────────────────────────────────")
        for k in K_VALUES:
            await run_model_k(model_key, model_id, dataset, k)

    elapsed = (time.time() - start) / 60

    print("\n─── Verification ─────────────────────────────────")
    all_ok = True
    for model_key in MODELS:
        for k in K_VALUES:
            path = os.path.join(OUT_DIR, f"system_b_{model_key}_k{k}.json")
            if os.path.exists(path):
                with open(path, encoding="utf-8") as f:
                    data = json.load(f)
                print(f"  OK system_b_{model_key}_k{k}.json — {len(data)} entries")
            else:
                print(f"  MISSING system_b_{model_key}_k{k}.json")
                all_ok = False

    print(f"\n  Total time: {elapsed:.1f} minutes")
    if all_ok:
        print("\nPhase 5 complete. All 12 files ready.")
    print("─"*55 + "\n")


if __name__ == "__main__":
    asyncio.run(main())
