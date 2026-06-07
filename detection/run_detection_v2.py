"""
detection/run_detection_v2.py
Scores ALL .json files in results/raw_v2/.
Adds: HR, CSR, faithfulness, hallucination_types per entry.

System A  (no docs): claims vs ground truth
Systems B-E (docs):  claims vs retrieved documents

Run from hallu_rag/ root:
    python detection/run_detection_v2.py
"""

import os, sys, re, json, csv
sys.path.insert(0, ".")

from detection.evidence_matcher import (
    get_doc_text, match_claim_to_docs, match_claim_to_ground_truth,
    nli_label, faithfulness_score
)
from detection.taxonomy_classifier import classify

RAW_DIR    = "results/raw_v2"
SCORED_DIR = "results/scored_v2"
SUMMARY    = "results/summary_v2.csv"
os.makedirs(SCORED_DIR, exist_ok=True)


def split_claims(text):
    if not text or "Insufficient information" in text or "ERROR" in text:
        return []
    sents = re.split(r'(?<=[.!?])\s+', text.strip())
    return [s.strip() for s in sents if len(s.split()) >= 4][:6]


def retrieval_precision(docs, ground_truth):
    if not docs or not ground_truth:
        return 0.0
    gt_lower = ground_truth.lower()
    relevant = sum(1 for d in docs if gt_lower in get_doc_text(d).lower())
    return round(relevant / len(docs), 4)


def rouge_l(pred, ref):
    if not pred or not ref:
        return 0.0
    p_tok, r_tok = pred.lower().split(), ref.lower().split()
    if not p_tok or not r_tok:
        return 0.0
    m, n = len(p_tok), len(r_tok)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            dp[i][j] = dp[i-1][j-1] + 1 if p_tok[i-1] == r_tok[j-1] \
                        else max(dp[i-1][j], dp[i][j-1])
    lcs = dp[m][n]
    p = lcs / m if m else 0
    r = lcs / n if n else 0
    return round(2 * p * r / (p + r), 4) if (p + r) else 0.0


def score_file(filepath):
    filename = os.path.basename(filepath)
    out_path = os.path.join(SCORED_DIR, filename.replace(".json", "_v2.json"))

    if os.path.exists(out_path):
        print(f"  Skipping {filename} — already scored")
        return json.load(open(out_path, encoding="utf-8"))

    data   = json.load(open(filepath, encoding="utf-8"))
    system = data[0].get("system", "?") if data else "?"
    print(f"  Scoring {filename} (System {system}, {len(data)} entries)...")

    error_count = sum(1 for e in data if "ERROR" in e.get("answer", ""))
    if error_count:
        print(f"    WARNING: {error_count}/{len(data)} entries have ERROR answers")

    scored = []
    for entry in data:
        answer = entry.get("answer", "")
        gt     = entry.get("ground_truth", "")
        docs   = entry.get("retrieved_docs", [])
        claims = split_claims(answer)
        rp     = retrieval_precision(docs, gt)

        if not claims:
            scored.append({**entry,
                "claims": [], "nli_labels": [], "hallucination_types": [],
                "HR": 0.0, "CSR": 0.0, "faithfulness": 0.0,
                "rouge_l": rouge_l(answer, gt),
                "retrieval_precision": rp,
                "detection_method": "no_claims"
            })
            continue

        if system == "A":
            sims   = [match_claim_to_ground_truth(c, gt) for c in claims]
            labels = [nli_label(s, high=0.50, low=0.20) for s in sims]
            method = "ground_truth_comparison"
            faith  = 0.0
        else:
            sims   = [match_claim_to_docs(c, docs) for c in claims]
            labels = [nli_label(s) for s in sims]
            method = "document_faithfulness"
            faith  = faithfulness_score(claims, docs)

        types        = [classify(c, l, docs, rp) for c, l in zip(claims, labels)]
        supported    = sum(1 for l in labels if l == "entail")
        hallucinated = len(labels) - supported
        HR  = round(hallucinated / len(labels) * 100, 2)
        CSR = round(supported   / len(labels), 4)

        scored.append({**entry,
            "claims":              claims,
            "nli_labels":          labels,
            "hallucination_types": types,
            "HR":                  HR,
            "CSR":                 CSR,
            "faithfulness":        faith,
            "rouge_l":             rouge_l(answer, gt),
            "retrieval_precision": rp,
            "detection_method":    method
        })

    json.dump(scored, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    return scored


def main():
    print("\n" + "="*60)
    print("  DETECTION V2 — All files in results/raw_v2/")
    print("  evidence_matcher + taxonomy_classifier")
    print("="*60)

    files = sorted([f for f in os.listdir(RAW_DIR) if f.endswith(".json")])
    print(f"\nFound {len(files)} files to process\n")

    all_scored = {}
    for fname in files:
        result = score_file(os.path.join(RAW_DIR, fname))
        all_scored[fname] = result

    # ── Summary ────────────────────────────────────────────────────
    print("\n" + "="*78)
    print(f"  {'File':<38} {'Sys':<4} {'Model':<9} {'HR%':>6} {'CSR':>6} {'Faith':>6} {'RL':>6}")
    print("  " + "-"*74)

    rows = []
    for fname, scored in all_scored.items():
        if not scored:
            continue
        system    = scored[0].get("system",    "?")
        model_key = scored[0].get("model_key", "?")
        k         = scored[0].get("k", "-")
        n         = len(scored)
        avg_hr    = round(sum(e["HR"]                      for e in scored) / n, 2)
        avg_csr   = round(sum(e["CSR"]                     for e in scored) / n, 4)
        avg_faith = round(sum(e.get("faithfulness", 0.0)   for e in scored) / n, 4)
        avg_rl    = round(sum(e["rouge_l"]                 for e in scored) / n, 4)
        name      = fname.replace(".json", "")
        print(f"  {name:<38} {system:<4} {model_key:<9} {avg_hr:>5.1f}% {avg_csr:>6.4f} {avg_faith:>6.4f} {avg_rl:>6.4f}")
        rows.append({
            "file": name, "system": system, "model": model_key, "k": k,
            "avg_HR_%": avg_hr, "avg_CSR": avg_csr,
            "avg_faithfulness": avg_faith, "avg_rouge_l": avg_rl
        })

    if rows:
        with open(SUMMARY, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print(f"\n  Summary -> {SUMMARY}  ({len(rows)} rows)")

    print("\nDetection complete.\n")


if __name__ == "__main__":
    main()
