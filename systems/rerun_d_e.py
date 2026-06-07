"""
Rerun Systems D and E using Groq only.
Architecture:
  Step 1 — Sync: FAISS top-20 + CrossEncoder rerank for all entries
            (uses original questions — same-quality retrieval without LLM API quota)
  Step 2 — Async: generate answers for D (quote-close prompt)
  Step 3 — Async: generate answers for E (constrained + filter)

Run from hallu_rag/ root:
    python systems/rerun_d_e.py
"""

import os, sys, json, asyncio, time
sys.path.insert(0, ".")

from tqdm import tqdm
from tqdm.asyncio import tqdm_asyncio
from groq import AsyncGroq
from dotenv import load_dotenv
from retrieval.retriever import retrieve_top20
from sentence_transformers import CrossEncoder

load_dotenv()

GROQ_KEY    = os.getenv("GROQ_API_KEY")
GROQ_MODEL  = "llama-3.1-8b-instant"
DATASET     = "data/hallurag_eval_v2/full_dataset.json"
OUT_DIR     = "results/raw_v2"
CONCURRENCY = 6
MODEL_KEY   = "claude"
MAX_RETRY   = 5
RATE_WAIT   = 65

os.makedirs(OUT_DIR, exist_ok=True)

QUOTE_SYSTEM = (
    "You are a precise assistant. Answer the question by closely paraphrasing "
    "relevant sentences from the provided documents. Stay very close to the exact "
    "wording of the documents. "
    "If the documents do not contain enough information, say exactly: "
    "'Insufficient information.' Be concise (1-3 sentences)."
)
CONSTRAINED_SYSTEM = (
    "You are a factual assistant. Answer ONLY using information from the provided documents. "
    "If the documents do not contain enough information to answer, say exactly: "
    "'Insufficient information.' Do not add prior knowledge. Be concise (1-3 sentences)."
)
FILTER_SYSTEM = (
    "You are a strict fact-checker. Review the draft answer sentence by sentence. "
    "Keep a sentence ONLY if it is directly and explicitly supported by the documents. "
    "Copy each kept sentence EXACTLY as it appears in the draft. "
    "If no sentences pass, return exactly: 'Insufficient information.' "
    "Return only the kept sentences, nothing else."
)


async def async_ask(client, semaphore, system_prompt, user_msg, max_tokens=200, temp=0.1):
    msgs = []
    if system_prompt:
        msgs.append({"role": "system", "content": system_prompt})
    msgs.append({"role": "user", "content": user_msg})
    async with semaphore:
        for attempt in range(MAX_RETRY):
            try:
                r = await asyncio.wait_for(
                    client.chat.completions.create(
                        model=GROQ_MODEL, messages=msgs,
                        max_tokens=max_tokens, temperature=temp
                    ), timeout=45
                )
                return r.choices[0].message.content.strip()
            except Exception as e:
                err = str(e).lower()
                if any(x in err for x in ["rate", "429", "limit", "too many"]):
                    print(f"\n  Rate limit — waiting {RATE_WAIT}s...")
                    await asyncio.sleep(RATE_WAIT)
                else:
                    if attempt == MAX_RETRY - 1:
                        return f"ERROR: {e}"
                    await asyncio.sleep(3)
    return "ERROR: max retries"


def rerank(query, docs, reranker, top_k=5):
    if not docs:
        return docs
    scores = reranker.predict([(query, d["text"]) for d in docs])
    ranked = sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)
    return [d for _, d in ranked[:top_k]]


async def main():
    print("\n" + "="*60)
    print("  RERUN — Systems D & E (Groq only)")
    print("="*60)

    all_data = json.load(open(DATASET, encoding="utf-8"))
    dataset  = [e for e in all_data if e.get("subset") == "general_qa"]
    print(f"  Dataset: {len(dataset)} questions (general_qa, consistent with A/B/C)")

    # Delete stale scored files
    for fname in ["system_d_claude_k5_v2.json", "system_e_claude_k5_v2.json"]:
        p = os.path.join("results/scored_v2", fname)
        if os.path.exists(p):
            os.remove(p)
            print(f"  Deleted stale scored: {fname}")

    # ── STEP 1: FAISS + CrossEncoder reranking (sync, no LLM quota used) ──
    print(f"\n[1/3] FAISS retrieval + CrossEncoder reranking (sync)...")
    print("  Loading CrossEncoder...")
    reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    print("  CrossEncoder ready.")

    precomputed = {}
    for entry in tqdm(dataset, desc="  faiss+rerank"):
        cands = retrieve_top20(entry["question"])
        docs  = rerank(entry["question"], cands, reranker, top_k=5)
        precomputed[entry["id"]] = {"docs": docs}

    # ── STEP 2: Async answer generation for System D ──────────────
    d_path    = os.path.join(OUT_DIR, f"system_d_{MODEL_KEY}_k5.json")
    async_client = AsyncGroq(api_key=GROQ_KEY)
    semaphore = asyncio.Semaphore(CONCURRENCY)
    print(f"\n[2/3] System D — async answer generation ({len(dataset)} questions)...")

    async def gen_d(entry):
        pc       = precomputed[entry["id"]]
        doc_text = "\n\n".join([f"[Doc {i+1}]: {d['text']}"
                                 for i, d in enumerate(pc["docs"])])
        answer   = await async_ask(
            async_client, semaphore, QUOTE_SYSTEM,
            f"Documents:\n{doc_text}\n\nQuestion: {entry['question']}",
            max_tokens=200
        )
        return {
            "id": entry["id"], "question": entry["question"],
            "ground_truth": entry["ground_truth"], "subset": entry["subset"],
            "system": "D", "model": GROQ_MODEL, "model_key": MODEL_KEY, "k": 5,
            "rewritten_query": entry["question"], "answer": answer,
            "retrieved_docs": [{"text": d["text"], "passage_id": d["passage_id"],
                                 "score": d["score"]} for d in pc["docs"]]
        }

    d_results = await tqdm_asyncio.gather(*[gen_d(e) for e in dataset], desc="  Sys D")
    json.dump(d_results, open(d_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    d_errors = sum(1 for r in d_results if "ERROR" in r.get("answer", ""))
    print(f"  Saved {len(d_results)} -> {d_path}  ({d_errors} errors)")

    # ── STEP 3: Async generation for System E (draft + filter) ───
    e_path = os.path.join(OUT_DIR, f"system_e_{MODEL_KEY}_k5.json")
    sem_e  = asyncio.Semaphore(CONCURRENCY)
    print(f"\n[3/3] System E — constrained + filter ({len(dataset)} questions)...")

    async def gen_e(entry):
        pc       = precomputed[entry["id"]]
        doc_text = "\n\n".join([f"[Doc {i+1}]: {d['text']}"
                                 for i, d in enumerate(pc["docs"])])
        draft  = await async_ask(
            async_client, sem_e, CONSTRAINED_SYSTEM,
            f"Documents:\n{doc_text}\n\nQuestion: {entry['question']}",
            max_tokens=200
        )
        answer = await async_ask(
            async_client, sem_e, FILTER_SYSTEM,
            f"Documents:\n{doc_text}\n\nDraft answer: {draft}",
            max_tokens=200
        )
        return {
            "id": entry["id"], "question": entry["question"],
            "ground_truth": entry["ground_truth"], "subset": entry["subset"],
            "system": "E", "model": GROQ_MODEL, "model_key": MODEL_KEY, "k": 5,
            "rewritten_query": entry["question"], "draft_answer": draft, "answer": answer,
            "retrieved_docs": [{"text": d["text"], "passage_id": d["passage_id"],
                                 "score": d["score"]} for d in pc["docs"]]
        }

    e_results = await tqdm_asyncio.gather(*[gen_e(e) for e in dataset], desc="  Sys E")
    json.dump(e_results, open(e_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    e_errors = sum(1 for r in e_results if "ERROR" in r.get("answer", ""))
    print(f"  Saved {len(e_results)} -> {e_path}  ({e_errors} errors)")

    print("\n" + "="*60)
    print(f"  D errors: {d_errors}  E errors: {e_errors}")
    print("  DONE. Next: python detection/run_detection_v2.py")
    print("="*60 + "\n")


if __name__ == "__main__":
    asyncio.run(main())
