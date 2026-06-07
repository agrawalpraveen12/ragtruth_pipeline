"""
Phase 4 — systems/system_a_baseline.py
FAST VERSION — async concurrent calls (10 at a time)
Reduces runtime from ~25 mins to ~3 mins per model.

Run from hallu_rag/ root:
    python systems/system_a_baseline.py
"""

import os
import json
import asyncio
import time
from groq import AsyncGroq
from tqdm.asyncio import tqdm_asyncio
from dotenv import load_dotenv

load_dotenv()

MODELS = {
    "llama":   "llama-3.1-8b-instant",
    "mistral": "mixtral-8x7b-32768",
    "gemma":   "gemma2-9b-it"
}

DATASET     = "data/hallurag_eval/full_dataset.json"
OUT_DIR     = "results/raw"
CONCURRENCY = 10          # 10 requests at a time — safe for Groq free tier


async def call_groq(client, semaphore, model_id, entry):
    async with semaphore:
        for attempt in range(3):
            try:
                response = await client.chat.completions.create(
                    model=model_id,
                    messages=[{"role": "user",
                                "content": f"Answer this question in 1-3 sentences:\n{entry['question']}"}],
                    max_tokens=200,
                    temperature=0.1
                )
                return entry, response.choices[0].message.content.strip(), None
            except Exception as e:
                if attempt == 2:
                    return entry, f"ERROR: {str(e)}", str(e)
                await asyncio.sleep(2)


async def run_model(model_key, model_id, dataset):
    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, f"system_a_{model_key}.json")

    # Skip if already complete
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as f:
            existing = json.load(f)
        if len(existing) >= len(dataset):
            print(f"  ⏭️  system_a_{model_key}.json already complete — skipping")
            return existing

    print(f"\n{'─'*55}")
    print(f"  System A — {model_key} ({model_id})")
    print(f"  {len(dataset)} questions | concurrency={CONCURRENCY} | temp=0.1")
    print(f"{'─'*55}")

    client    = AsyncGroq(api_key=os.getenv("GROQ_API_KEY"))
    semaphore = asyncio.Semaphore(CONCURRENCY)

    tasks = [call_groq(client, semaphore, model_id, entry) for entry in dataset]

    results_raw = await tqdm_asyncio.gather(*tasks, desc=f"  {model_key}")

    results = []
    failed  = 0
    for entry, answer, err in results_raw:
        if err:
            failed += 1
        results.append({
            "id":             entry["id"],
            "question":       entry["question"],
            "ground_truth":   entry["ground_truth"],
            "subset":         entry["subset"],
            "system":         "A",
            "model":          model_id,
            "model_key":      model_key,
            "answer":         answer,
            "retrieved_docs": []
        })

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"  ✅ Saved {len(results)} results → {out_path}")
    if failed:
        print(f"  ⚠️  {failed} API errors")
    return results


async def main():
    print("\n" + "="*55)
    print("  PHASE 4 — System A: Baseline LLM (No Retrieval)")
    print("="*55)

    with open(DATASET, encoding="utf-8") as f:
        dataset = json.load(f)
    dataset = dataset[:200]

    start = time.time()

    for key, model_id in MODELS.items():
        await run_model(key, model_id, dataset)

    elapsed = (time.time() - start) / 60

    # Verify
    print("\n─── Verification ─────────────────────────────────")
    all_ok = True
    for key in MODELS:
        path = os.path.join(OUT_DIR, f"system_a_{key}.json")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            print(f"  ✅ system_a_{key}.json — {len(data)} entries")
        else:
            print(f"  ❌ system_a_{key}.json — MISSING")
            all_ok = False

    print(f"\n  Total time: {elapsed:.1f} minutes")

    if all_ok:
        print("\n✅ Phase 4 complete. Say 'Phase 4 done' to get Phase 5.")
    print("─"*55 + "\n")


if __name__ == "__main__":
    asyncio.run(main())
    