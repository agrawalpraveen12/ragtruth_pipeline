"""
Phase 8 — systems/system_e_full_pipeline.py
NOVEL SYSTEM — Advanced RAG + Constrained Prompt
Combines System D (query rewriting + reranking) with
System C (evidence-only constraint). First study to test this combo.

Run from hallu_rag/ root:
    python systems/system_e_full_pipeline.py
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import asyncio
import time
from groq import Groq, AsyncGroq
from sentence_transformers import CrossEncoder
from tqdm.asyncio import tqdm_asyncio
from tqdm import tqdm
from dotenv import load_dotenv
from retrieval.retriever import retrieve_top20

load_dotenv()

MODELS = {
    "llama":   "llama-3.1-8b-instant",
    "mistral": "mixtral-8x7b-32768",
    "gemma":   "gemma2-9b-it"
}

REWRITE_MODEL  = "llama-3.1-8b-instant"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
TOP_K_RERANKED = 5
DATASET        = "data/hallurag_eval/full_dataset.json"
OUT_DIR        = "results/raw"
CONCURRENCY    = 10
N_QUESTIONS    = 200

# Constrained system prompt (same as System C)
SYSTEM_PROMPT = (
    "Answer strictly using the provided documents below. "
    "If the answer is not present in the documents, respond with exactly: "
    "'Insufficient information.' "
    "Do not use any external knowledge or facts not present in the context."
)

REWRITE_PROMPT = (
    "Rewrite the following question into a better search query "
    "for retrieving relevant documents. Output ONLY the rewritten "
    "query, nothing else."
)

print("Loading CrossEncoder reranker...")
reranker    = CrossEncoder(RERANKER_MODEL)
sync_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
print("  CrossEncoder ready.")


def rewrite_query(question: str) -> str:
    try:
        r = sync_client.chat.completions.create(
            model=REWRITE_MODEL,
            messages=[
                {"role": "system", "content": REWRITE_PROMPT},
                {"role": "user",   "content": question}
            ],
            max_tokens=60,
            temperature=0.3
        )
        return r.choices[0].message.content.strip()
    except Exception:
        return question


def rerank(query: str, docs: list, top_k: int = TOP_K_RERANKED) -> list:
    if not docs:
        return docs
    pairs  = [(query, d["text"]) for d in docs]
    scores = reranker.predict(pairs)
    ranked = sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)
    return [d for _, d in ranked[:top_k]]


async def call_groq(client, semaphore, model_id, entry, rewritten_q, reranked_docs):
    doc_text = "\n\n".join([f"[Doc {i+1}]: {d['text']}"
                             for i, d in enumerate(reranked_docs)])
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
                return entry, response.choices[0].message.content.strip(), None
            except Exception as e:
                if attempt == 2:
                    return entry, f"ERROR: {str(e)}", str(e)
                await asyncio.sleep(2)


async def run_model(model_key, model_id, dataset, precomputed):
    out_path = os.path.join(OUT_DIR, f"system_e_{model_key}_k{TOP_K_RERANKED}.json")

    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as f:
            existing = json.load(f)
        if len(existing) >= len(dataset):
            print(f"  Skipping system_e_{model_key}.json — already complete")
            return existing

    client    = AsyncGroq(api_key=os.getenv("GROQ_API_KEY"))
    semaphore = asyncio.Semaphore(CONCURRENCY)

    tasks = [
        call_groq(client, semaphore, model_id, entry,
                  precomputed[entry["id"]]["rewritten_q"],
                  precomputed[entry["id"]]["reranked_docs"])
        for entry in dataset
    ]
    results_raw = await tqdm_asyncio.gather(*tasks, desc=f"  {model_key}")

    results = []
    for entry, answer, err in results_raw:
        pc = precomputed[entry["id"]]
        results.append({
            "id":             entry["id"],
            "question":       entry["question"],
            "ground_truth":   entry["ground_truth"],
            "subset":         entry["subset"],
            "system":         "E",
            "model":          model_id,
            "model_key":      model_key,
            "k":              TOP_K_RERANKED,
            "rewritten_query": pc["rewritten_q"],
            "answer":         answer,
            "retrieved_docs": [{"text": d["text"], "passage_id": d["passage_id"],
                                 "score": float(d["score"])}
                                for d in pc["reranked_docs"]]
        })

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    return results


async def main():
    print("\n" + "="*55)
    print("  PHASE 8 — System E: Advanced RAG + Constrained Prompt")
    print("  ★ NOVEL — First study to test this combination")
    print(f"  {N_QUESTIONS} questions · rewrite+rerank+constrain · 3 models")
    print("="*55)

    with open(DATASET, encoding="utf-8") as f:
        dataset = json.load(f)
    dataset = dataset[:N_QUESTIONS]

    # Precompute rewrites + reranking once
    print(f"\nStep 1/2 — Rewriting {len(dataset)} queries + reranking...")
    precomputed = {}
    for entry in tqdm(dataset, desc="  rewrite+rerank"):
        rq    = rewrite_query(entry["question"])
        docs  = retrieve_top20(rq)
        rdocs = rerank(rq, docs, top_k=TOP_K_RERANKED)
        precomputed[entry["id"]] = {
            "rewritten_q":  rq,
            "reranked_docs": rdocs
        }

    print(f"\nStep 2/2 — Generating answers with constrained prompt...")
    start = time.time()

    for model_key, model_id in MODELS.items():
        print(f"\n── {model_key} ──────────────────────────────────────")
        await run_model(model_key, model_id, dataset, precomputed)

    elapsed = (time.time() - start) / 60

    print("\n─── Verification ─────────────────────────────────")
    all_ok = True
    for model_key in MODELS:
        path = os.path.join(OUT_DIR, f"system_e_{model_key}_k{TOP_K_RERANKED}.json")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            insuff = sum(1 for d in data if "Insufficient information" in d.get("answer",""))
            print(f"  OK system_e_{model_key}_k{TOP_K_RERANKED}.json — {len(data)} entries "
                  f"({insuff} said Insufficient information)")
        else:
            print(f"  MISSING system_e_{model_key}_k{TOP_K_RERANKED}.json")
            all_ok = False

    print(f"\n  Total time: {elapsed:.1f} minutes")
    if all_ok:
        print("\n★ Phase 8 complete. All novel System E files ready.")
        print("  Say 'Phase 8 done' to get Phase 9 (Detection Pipeline).")
    print("─"*55 + "\n")


if __name__ == "__main__":
    asyncio.run(main())