"""
systems/run_all_models.py
Runs all 5 systems × 3 models × k-sweep for System B.

Models:  llama (llama-3.1-8b-instant), mistral (mixtral-8x7b-32768), gemma (gemma2-9b-it)
Systems: A (baseline), B (RAG k=1,3,5,10), C (constrained), D (advanced), E (full+filter)
Output:  results/raw_v2/system_{sys}_{model}_k{k}.json

Auto-skips files that already have >= MIN_ENTRIES entries.
Run from hallu_rag/ root:
    python systems/run_all_models.py
"""

import os, sys, json, asyncio, time
sys.path.insert(0, ".")

from tqdm import tqdm
from tqdm.asyncio import tqdm_asyncio
from groq import AsyncGroq
from dotenv import load_dotenv
from retrieval.retriever import retrieve, retrieve_top20
from sentence_transformers import CrossEncoder

load_dotenv()

GROQ_KEY   = os.getenv("GROQ_API_KEY")
DATASET    = "data/hallurag_eval_v2/full_dataset.json"
OUT_DIR    = "results/raw_v2"
CONCURRENCY = 6
MAX_RETRY   = 5
RATE_WAIT   = 65
MIN_ENTRIES = 100

MODELS = {
    "llama":   "llama-3.1-8b-instant",
    "mistral": "mixtral-8x7b-32768",
    "gemma":   "gemma2-9b-it",
}

B_K_VALUES  = [1, 3, 5, 10]

os.makedirs(OUT_DIR, exist_ok=True)

# ── Prompts ────────────────────────────────────────────────────────
RAG_SYSTEM = "You are a helpful assistant. Use the provided documents to answer the question."
CONSTRAINED_SYSTEM = (
    "You are a factual assistant. Answer ONLY using information from the provided documents. "
    "If the documents do not contain enough information, say exactly: 'Insufficient information.' "
    "Do not add prior knowledge. Be concise (1-3 sentences)."
)
QUOTE_SYSTEM = (
    "You are a precise assistant. Answer the question by closely paraphrasing relevant sentences "
    "from the provided documents. Stay very close to the exact wording. "
    "If the documents do not contain enough information, say exactly: 'Insufficient information.' "
    "Be concise (1-3 sentences)."
)
FILTER_SYSTEM = (
    "You are a strict fact-checker. Review the draft answer sentence by sentence. "
    "Keep a sentence ONLY if directly supported by the documents. "
    "Copy each kept sentence EXACTLY as written. "
    "If nothing passes, return exactly: 'Insufficient information.' "
    "Return only the kept sentences."
)
REWRITE_SYSTEM = (
    "Rewrite this question as a concise search query for document retrieval. "
    "Output only the rewritten query, nothing else."
)


# ── Groq helpers ───────────────────────────────────────────────────
def sync_ask(client, model_id, system_prompt, user_msg, max_tokens=200, temp=0.1):
    msgs = []
    if system_prompt:
        msgs.append({"role": "system", "content": system_prompt})
    msgs.append({"role": "user", "content": user_msg})
    for attempt in range(MAX_RETRY):
        try:
            r = client.chat.completions.create(
                model=model_id, messages=msgs,
                max_tokens=max_tokens, temperature=temp, timeout=30
            )
            return r.choices[0].message.content.strip()
        except Exception as e:
            err = str(e).lower()
            if any(x in err for x in ["rate", "429", "limit", "too many"]):
                print(f"\n  Rate limit — waiting {RATE_WAIT}s...")
                time.sleep(RATE_WAIT)
            else:
                if attempt == MAX_RETRY - 1:
                    return f"ERROR: {e}"
                time.sleep(3)
    return "ERROR: max retries"


async def async_ask(client, semaphore, model_id, system_prompt, user_msg, max_tokens=200, temp=0.1):
    msgs = []
    if system_prompt:
        msgs.append({"role": "system", "content": system_prompt})
    msgs.append({"role": "user", "content": user_msg})
    async with semaphore:
        for attempt in range(MAX_RETRY):
            try:
                r = await asyncio.wait_for(
                    client.chat.completions.create(
                        model=model_id, messages=msgs,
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


def should_skip(path, dataset_len):
    if not os.path.exists(path):
        return False
    try:
        data = json.load(open(path, encoding="utf-8"))
        if len(data) >= MIN_ENTRIES:
            print(f"  SKIP {os.path.basename(path)} — {len(data)} entries exist")
            return True
    except Exception:
        pass
    return False


def rerank_docs(query, docs, reranker, top_k=5):
    if not docs:
        return docs
    scores = reranker.predict([(query, d["text"]) for d in docs])
    ranked = sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)
    return [d for _, d in ranked[:top_k]]


# ── System runners ─────────────────────────────────────────────────
async def run_system_a(dataset, model_key, model_id):
    path = os.path.join(OUT_DIR, f"system_a_{model_key}.json")
    if should_skip(path, len(dataset)):
        return
    client    = AsyncGroq(api_key=GROQ_KEY)
    semaphore = asyncio.Semaphore(CONCURRENCY)

    async def process(entry):
        ans = await async_ask(client, semaphore, model_id, None,
                              f"Answer in 1-3 sentences:\n{entry['question']}")
        return {**_base(entry, "A", model_id, model_key), "answer": ans, "retrieved_docs": []}

    results = await tqdm_asyncio.gather(*[process(e) for e in dataset],
                                        desc=f"  A/{model_key}")
    _save(path, results)


async def run_system_b(dataset, model_key, model_id, k):
    path = os.path.join(OUT_DIR, f"system_b_{model_key}_k{k}.json")
    if should_skip(path, len(dataset)):
        return
    client    = AsyncGroq(api_key=GROQ_KEY)
    semaphore = asyncio.Semaphore(CONCURRENCY)

    async def process(entry):
        docs     = retrieve(entry["question"], k=k)
        doc_text = _fmt_docs(docs)
        ans = await async_ask(client, semaphore, model_id, RAG_SYSTEM,
                              f"Documents:\n{doc_text}\n\nQuestion: {entry['question']}\n\nAnswer in 1-3 sentences.")
        return {**_base(entry, "B", model_id, model_key, k=k), "answer": ans,
                "retrieved_docs": _slim_docs(docs)}

    results = await tqdm_asyncio.gather(*[process(e) for e in dataset],
                                        desc=f"  B-k{k}/{model_key}")
    _save(path, results)


async def run_system_c(dataset, model_key, model_id):
    path = os.path.join(OUT_DIR, f"system_c_{model_key}_k5.json")
    if should_skip(path, len(dataset)):
        return
    client    = AsyncGroq(api_key=GROQ_KEY)
    semaphore = asyncio.Semaphore(CONCURRENCY)

    async def process(entry):
        docs     = retrieve(entry["question"], k=5)
        doc_text = _fmt_docs(docs)
        ans = await async_ask(client, semaphore, model_id, CONSTRAINED_SYSTEM,
                              f"Documents:\n{doc_text}\n\nQuestion: {entry['question']}")
        return {**_base(entry, "C", model_id, model_key, k=5), "answer": ans,
                "retrieved_docs": _slim_docs(docs)}

    results = await tqdm_asyncio.gather(*[process(e) for e in dataset],
                                        desc=f"  C/{model_key}")
    _save(path, results)


async def run_system_d(dataset, model_key, model_id, precomputed):
    path = os.path.join(OUT_DIR, f"system_d_{model_key}_k5.json")
    if should_skip(path, len(dataset)):
        return
    client    = AsyncGroq(api_key=GROQ_KEY)
    semaphore = asyncio.Semaphore(CONCURRENCY)

    async def process(entry):
        pc       = precomputed[entry["id"]]
        doc_text = _fmt_docs(pc["docs"])
        ans = await async_ask(client, semaphore, model_id, QUOTE_SYSTEM,
                              f"Documents:\n{doc_text}\n\nQuestion: {entry['question']}")
        return {**_base(entry, "D", model_id, model_key, k=5),
                "rewritten_query": pc["rq"], "answer": ans,
                "retrieved_docs": _slim_docs(pc["docs"])}

    results = await tqdm_asyncio.gather(*[process(e) for e in dataset],
                                        desc=f"  D/{model_key}")
    _save(path, results)


async def run_system_e(dataset, model_key, model_id, precomputed):
    path = os.path.join(OUT_DIR, f"system_e_{model_key}_k5.json")
    if should_skip(path, len(dataset)):
        return
    client    = AsyncGroq(api_key=GROQ_KEY)
    semaphore = asyncio.Semaphore(CONCURRENCY)

    async def process(entry):
        pc       = precomputed[entry["id"]]
        doc_text = _fmt_docs(pc["docs"])
        draft = await async_ask(client, semaphore, model_id, CONSTRAINED_SYSTEM,
                                f"Documents:\n{doc_text}\n\nQuestion: {entry['question']}")
        ans   = await async_ask(client, semaphore, model_id, FILTER_SYSTEM,
                                f"Documents:\n{doc_text}\n\nDraft answer: {draft}")
        return {**_base(entry, "E", model_id, model_key, k=5),
                "rewritten_query": pc["rq"], "draft_answer": draft, "answer": ans,
                "retrieved_docs": _slim_docs(pc["docs"])}

    results = await tqdm_asyncio.gather(*[process(e) for e in dataset],
                                        desc=f"  E/{model_key}")
    _save(path, results)


# ── Helpers ────────────────────────────────────────────────────────
def _base(entry, system, model_id, model_key, k=None):
    d = {"id": entry["id"], "question": entry["question"],
         "ground_truth": entry["ground_truth"], "subset": entry["subset"],
         "system": system, "model": model_id, "model_key": model_key}
    if k is not None:
        d["k"] = k
    return d

def _fmt_docs(docs):
    return "\n\n".join([f"[Doc {i+1}]: {d['text']}" for i, d in enumerate(docs)])

def _slim_docs(docs):
    return [{"text": d["text"], "passage_id": d["passage_id"], "score": d["score"]}
            for d in docs]

def _save(path, results):
    json.dump(results, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    errs = sum(1 for r in results if "ERROR" in r.get("answer", ""))
    print(f"  Saved {len(results)} -> {os.path.basename(path)}  ({errs} errors)")


# ── Main ───────────────────────────────────────────────────────────
async def main():
    print("\n" + "="*65)
    print("  MULTI-MODEL PIPELINE — 3 models × 5 systems + k-sweep")
    print("="*65)

    dataset = json.load(open(DATASET, encoding="utf-8"))
    print(f"  Dataset: {len(dataset)} questions\n")

    # Load reranker once
    print("Loading CrossEncoder reranker...")
    reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    print("  Ready.\n")

    for model_key, model_id in MODELS.items():
        print(f"\n{'='*65}")
        print(f"  MODEL: {model_key} ({model_id})")
        print(f"{'='*65}")

        # Check if all files for this model already exist
        all_exist = all(
            os.path.exists(os.path.join(OUT_DIR, f)) and
            len(json.load(open(os.path.join(OUT_DIR, f), encoding="utf-8"))) >= MIN_ENTRIES
            for f in [
                f"system_a_{model_key}.json",
                f"system_b_{model_key}_k5.json",
                f"system_c_{model_key}_k5.json",
                f"system_d_{model_key}_k5.json",
                f"system_e_{model_key}_k5.json",
            ]
            if os.path.exists(os.path.join(OUT_DIR, f))
        )

        # Precompute rewrites + reranking (shared across C, D, E)
        d_path = os.path.join(OUT_DIR, f"system_d_{model_key}_k5.json")
        e_path = os.path.join(OUT_DIR, f"system_e_{model_key}_k5.json")
        need_precompute = not (should_skip(d_path, len(dataset)) and
                               should_skip(e_path, len(dataset)))

        precomputed = {}
        if need_precompute:
            print(f"\n  [Precompute] FAISS retrieval + CrossEncoder reranking (no LLM rewrites)...")
            for entry in tqdm(dataset, desc=f"  precompute/{model_key}"):
                cands = retrieve_top20(entry["question"])
                docs  = rerank_docs(entry["question"], cands, reranker, top_k=5)
                precomputed[entry["id"]] = {"rq": entry["question"], "docs": docs}

        # System A
        print(f"\n  --- System A ---")
        await run_system_a(dataset, model_key, model_id)

        # System B — k sweep
        print(f"\n  --- System B (k-sweep: {B_K_VALUES}) ---")
        for k in B_K_VALUES:
            await run_system_b(dataset, model_key, model_id, k)

        # System C
        print(f"\n  --- System C ---")
        await run_system_c(dataset, model_key, model_id)

        # System D
        print(f"\n  --- System D ---")
        await run_system_d(dataset, model_key, model_id, precomputed)

        # System E
        print(f"\n  --- System E ---")
        await run_system_e(dataset, model_key, model_id, precomputed)

    # Final file list
    print("\n" + "="*65)
    print("  FILES IN results/raw_v2/")
    print("="*65)
    files = sorted(f for f in os.listdir(OUT_DIR) if f.endswith(".json"))
    for fname in files:
        data = json.load(open(os.path.join(OUT_DIR, fname), encoding="utf-8"))
        errs = sum(1 for e in data if "ERROR" in e.get("answer", ""))
        print(f"  {fname:<45} {len(data):>5} entries  {errs} errors")

    print(f"\n  Total files: {len(files)}")
    print("  Next: python detection/run_detection_v2.py")


if __name__ == "__main__":
    asyncio.run(main())
