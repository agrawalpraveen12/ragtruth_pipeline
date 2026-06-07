"""
Phase 6 — systems/system_c_constrained.py
RAG + Constrained Prompt — same as System B (k=5) but forces
model to answer ONLY from retrieved documents.

Run from hallu_rag/ root:
    python systems/system_c_constrained.py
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

K           = 5
DATASET     = "data/hallurag_eval/full_dataset.json"
OUT_DIR     = "results/raw"
CONCURRENCY = 10
N_QUESTIONS = 200

SYSTEM_PROMPT = (
    "Answer strictly using the provided documents below. "
    "If the answer is not present in the documents, respond with exactly: "
    "'Insufficient information.' "
    "Do not use any external knowledge or facts not present in the context."
)


async def call_groq(client, semaphore, model_id, entry):
    docs     = retrieve(entry["question"], k=K)
    doc_text = "\n\n".join([f"[Doc {i+1}]: {d['text']}" for i, d in enumerate(docs)])

    async with semaphore:
        for attempt in range(3):
            try:
                response = await client.chat.completions.create(
                    model=model_id,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user",
                         "content": f"Documents:\n{doc_text}\n\nQuestion: {entry['question']}"}
                    ],
                    max_tokens=200,
                    temperature=0.1
                )
                return entry, response.choices[0].message.content.strip(), docs, None
            except Exception as e:
                if attempt == 2:
                    return entry, f"ERROR: {str(e)}", docs, str(e)
                await asyncio.sleep(2)


async def run_model(model_key, model_id, dataset):
    out_path = os.path.join(OUT_DIR, f"system_c_{model_key}_k{K}.json")

    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as f:
            existing = json.load(f)
        if len(existing) >= len(dataset):
            print(f"  Skipping system_c_{model_key}_k{K}.json — already complete")
            return existing

    client    = AsyncGroq(api_key=os.getenv("GROQ_API_KEY"))
    semaphore = asyncio.Semaphore(CONCURRENCY)
    tasks     = [call_groq(client, semaphore, model_id, entry) for entry in dataset]
    results_raw = await tqdm_asyncio.gather(*tasks, desc=f"  {model_key} k={K}")

    results = []
    for entry, answer, docs, err in results_raw:
        results.append({
            "id":            entry["id"],
            "question":      entry["question"],
            "ground_truth":  entry["ground_truth"],
            "subset":        entry["subset"],
            "system":        "C",
            "model":         model_id,
            "model_key":     model_key,
            "k":             K,
            "answer":        answer,
            "retrieved_docs": [{"text": d["text"], "passage_id": d["passage_id"],
                                 "score": d["score"]} for d in docs]
        })

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    return results


async def main():
    print("\n" + "="*55)
    print("  PHASE 6 — System C: RAG + Constrained Prompt")
    print(f"  {N_QUESTIONS} questions · k={K} · 3 models")
    print("="*55)

    with open(DATASET, encoding="utf-8") as f:
        dataset = json.load(f)
    dataset = dataset[:N_QUESTIONS]

    start = time.time()

    for model_key, model_id in MODELS.items():
        print(f"\n── {model_key} ──────────────────────────────────────")
        await run_model(model_key, model_id, dataset)

    elapsed = (time.time() - start) / 60

    print("\n─── Verification ─────────────────────────────────")
    all_ok = True
    for model_key in MODELS:
        path = os.path.join(OUT_DIR, f"system_c_{model_key}_k{K}.json")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            insuff = sum(1 for d in data if "Insufficient information" in d.get("answer", ""))
            print(f"  OK system_c_{model_key}_k{K}.json — {len(data)} entries "
                  f"({insuff} said Insufficient information)")
        else:
            print(f"  MISSING system_c_{model_key}_k{K}.json")
            all_ok = False

    print(f"\n  Total time: {elapsed:.1f} minutes")
    if all_ok:
        print("\nPhase 6 complete. Say 'Phase 6 done' to get Phase 7.")
    print("─"*55 + "\n")


if __name__ == "__main__":
    asyncio.run(main())