"""
Phase 9 — detection/run_detection.py
Master script. Processes all 21 result files through the 4-step detection pipeline.

Pipeline per answer:
  Step 1: Claim extraction   (Groq async)
  Step 2: Evidence matching  (cosine similarity)
  Step 3: NLI verification   (DeBERTa)
  Step 4: Score computation  (all 8 formulas)

Run from hallu_rag/ root:
    python detection/run_detection.py

Output:
  results/scored/   — one scored JSON per input file
  results/summary.csv — final comparison table
"""

import os
import sys
import faulthandler
faulthandler.enable()
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
sys.stderr.reconfigure(encoding="utf-8", line_buffering=True)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import asyncio
import csv
from tqdm import tqdm
from dotenv import load_dotenv

load_dotenv()

from detection.claim_extractor import extract_claims_batch
from detection.nli_verifier    import classify_claim_vs_docs
from evaluation.metrics        import (
    hallucination_rate, claim_support_ratio, evidence_coverage_score,
    faithfulness_score, retrieval_precision, rouge_l,
    classify_hallucination_type
)

RAW_DIR    = "results/raw"
SCORED_DIR = "results/scored"
SUMMARY    = "results/summary.csv"


def get_all_result_files():
    files = []
    for f in sorted(os.listdir(RAW_DIR)):
        if f.endswith(".json") and f.startswith("system_"):
            files.append(os.path.join(RAW_DIR, f))
    return files


async def process_file(filepath: str):
    filename   = os.path.basename(filepath)
    out_path   = os.path.join(SCORED_DIR, filename.replace(".json", "_scored.json"))

    if os.path.exists(out_path):
        print(f"  ⏭️  {filename} already scored — skipping")
        with open(out_path, encoding="utf-8") as f:
            return json.load(f)

    with open(filepath, encoding="utf-8") as f:
        data = json.load(f)

    print(f"\n  Processing {filename} ({len(data)} entries)...")

    # ── Step 1: Extract claims for all answers (async batch) ──────
    answers = [entry.get("answer", "") for entry in data]
    print(f"    Step 1/3: Extracting claims ({len(answers)} answers)...", flush=True)
    try:
        all_claims = await extract_claims_batch(answers, concurrency=15)
    except Exception as e:
        import traceback
        print(f"    CLAIM EXTRACTION FAILED: {e}", flush=True)
        traceback.print_exc()
        raise
    print(f"    Claims extracted: {sum(len(c) for c in all_claims)} total across {len(all_claims)} answers", flush=True)

    # ── Steps 2+3+4: NLI (local) + Score per entry ───────────────
    print(f"    Step 2/3: NLI verification + scoring...", flush=True)
    from detection.nli_verifier import _tokenize, _tfidf_vec, _cosine
    import math as _math

    def _claim_sim(claim: str, doc_texts: list) -> float:
        c_toks = _tokenize(claim)
        if not c_toks:
            return 0.0
        sims = []
        for dt in doc_texts:
            d_toks = _tokenize(dt[:600])
            if not d_toks:
                continue
            all_t = c_toks + d_toks
            df = {t: (1 if t in set(c_toks) else 0) + (1 if t in set(d_toks) else 0)
                  for t in set(all_t)}
            idf = {t: _math.log(3.0 / df[t]) + 1 for t in df}
            sims.append(_cosine(_tfidf_vec(c_toks, idf), _tfidf_vec(d_toks, idf)))
        return float(sum(sims) / len(sims)) if sims else 0.0

    scored = []
    for entry, claims in tqdm(zip(data, all_claims),
                               total=len(data), desc=f"    {filename[:30]}"):
        docs = entry.get("retrieved_docs", [])
        gt   = entry.get("ground_truth", "")
        ans  = entry.get("answer", "")

        if not claims:
            scored.append({**entry,
                "claims": [],
                "nli_labels": [],
                "hallucination_types": [],
                "HR":  100.0 if ans and "ERROR" not in ans and "Insufficient" not in ans else 0.0,
                "CSR": 0.0,
                "ECS": 0.0,
                "faithfulness": 0.0,
                "retrieval_precision": retrieval_precision(docs, gt),
                "rouge_l": rouge_l(ans, gt),
                "num_claims": 0
            })
            continue

        nli_labels = [classify_claim_vs_docs(c, docs) for c in claims]
        hal_types  = [classify_hallucination_type(
                          c, nli_labels[i], docs, retrieval_precision(docs, gt))
                      for i, c in enumerate(claims)]

        claim_sims = []
        if docs:
            doc_texts = [d.get("text", "") for d in docs[:3]]
            claim_sims = [_claim_sim(c, doc_texts) for c in claims]

        scored.append({
            **entry,
            "claims":               claims,
            "nli_labels":           nli_labels,
            "hallucination_types":  hal_types,
            "HR":                   hallucination_rate(nli_labels),
            "CSR":                  claim_support_ratio(nli_labels),
            "ECS":                  evidence_coverage_score(claim_sims),
            "faithfulness":         faithfulness_score(claims, docs),
            "retrieval_precision":  retrieval_precision(docs, gt),
            "rouge_l":              rouge_l(ans, gt),
            "num_claims":           len(claims)
        })

    os.makedirs(SCORED_DIR, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(scored, f, ensure_ascii=False, indent=2)

    print(f"    ✅ Saved → {out_path}")
    return scored


def compute_summary(all_scored: dict):
    """Compute per-system-model averages and write summary.csv"""
    rows = []

    for filename, scored in all_scored.items():
        if not scored:
            continue

        name    = filename.replace("_scored.json", "")
        system  = scored[0].get("system", "?")
        model   = scored[0].get("model_key", "?")
        k       = scored[0].get("k", "-")

        avg_hr   = round(sum(e["HR"]  for e in scored) / len(scored), 2)
        avg_csr  = round(sum(e["CSR"] for e in scored) / len(scored), 4)
        avg_ecs  = round(sum(e["ECS"] for e in scored) / len(scored), 4)
        avg_f    = round(sum(e["faithfulness"] for e in scored) / len(scored), 4)
        avg_rp   = round(sum(e["retrieval_precision"] for e in scored) / len(scored), 4)
        avg_rl   = round(sum(e["rouge_l"] for e in scored) / len(scored), 4)
        avg_nc   = round(sum(e["num_claims"] for e in scored) / len(scored), 2)

        # Taxonomy breakdown
        all_types = [t for e in scored for t in e.get("hallucination_types", [])]
        type_counts = {t: all_types.count(t) for t in
                       ["supported","unsupported","fabricated","context_ignoring","overgeneralization"]}

        rows.append({
            "file":           name,
            "system":         system,
            "model":          model,
            "k":              k,
            "n":              len(scored),
            "avg_HR_%":       avg_hr,
            "avg_CSR":        avg_csr,
            "avg_ECS":        avg_ecs,
            "avg_faithfulness": avg_f,
            "avg_retrieval_precision": avg_rp,
            "avg_rouge_l":    avg_rl,
            "avg_num_claims": avg_nc,
            **{f"taxonomy_{k2}": v for k2, v in type_counts.items()}
        })

    # Sort by system then model
    rows.sort(key=lambda x: (x["system"], x["model"], str(x["k"])))

    if rows:
        with open(SUMMARY, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print(f"\n✅ Summary saved → {SUMMARY}")

    return rows


def print_summary_table(rows):
    print("\n" + "="*80)
    print("  HALLUCINATION DETECTION SUMMARY")
    print("="*80)
    print(f"  {'System':<8} {'Model':<10} {'k':<5} {'HR%':>7} {'CSR':>7} "
          f"{'Faith':>7} {'RP':>7} {'ROUGE-L':>8}")
    print("  " + "-"*72)

    last_sys = None
    for r in rows:
        if r["system"] != last_sys:
            if last_sys:
                print()
            last_sys = r["system"]
        print(f"  Sys-{r['system']:<4} {r['model']:<10} {str(r['k']):<5} "
              f"{r['avg_HR_%']:>6.1f}% {r['avg_CSR']:>7.4f} "
              f"{r['avg_faithfulness']:>7.4f} {r['avg_retrieval_precision']:>7.4f} "
              f"{r['avg_rouge_l']:>8.4f}")
    print("="*80)


async def main():
    print("\n" + "="*55)
    print("  PHASE 9 — Hallucination Detection Pipeline")
    print("  4-Step: Claims → Evidence → NLI → Score")
    print("="*55)

    files = get_all_result_files()
    print(f"\nFound {len(files)} result files to process:\n")
    for f in files:
        print(f"  {os.path.basename(f)}")

    os.makedirs(SCORED_DIR, exist_ok=True)

    all_scored = {}
    for filepath in files:
        filename = os.path.basename(filepath).replace(".json", "_scored.json")
        scored   = await process_file(filepath)
        all_scored[filename] = scored

    print("\n\nComputing summary statistics...")
    rows = compute_summary(all_scored)
    print_summary_table(rows)

    print(f"\n✅ Phase 9 complete.")
    print(f"   Scored files → results/scored/")
    print(f"   Summary CSV  → results/summary.csv")
    print(f"\n   Say 'Phase 9 done' to get Phase 10 (Experiments).\n")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except Exception as e:
        import traceback
        print(f"\nFATAL ERROR: {e}", flush=True)
        traceback.print_exc()
        sys.exit(1)