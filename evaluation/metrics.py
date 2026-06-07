"""
evaluation/metrics.py
All 8 hallucination detection formulas + statistical techniques.

Formulas implemented:
  1. HR   = Hallucination Rate        = (U/T) × 100
  2. CSR  = Claim Support Ratio       = S/T
  3. ECS  = Evidence Coverage Score   = |{ci: CSR>0.5}| / T
  4. F    = Faithfulness Score        = mean cosine_sim(ci, D)
  5. RP   = Retrieval Precision       = Rel_k / k
  6. ECE  = Expected Calibration Error
  7. X²   = McNemar's Test            = (b-c)² / (b+c)
  8. h    = Cohen's h effect size     = 2arcsin(√p1) - 2arcsin(√p2)
"""

import math
import re
import numpy as np

_STOP = frozenset(
    "a an the is are was were be been being have has had do does did "
    "will would could should may might shall can of in on at to for "
    "with by from up about into through during before after above "
    "below between out off over under again further then once".split()
)

def _tok(text: str) -> list:
    return [w for w in re.findall(r'\b[a-z]{2,}\b', text.lower()) if w not in _STOP]

def _tfidf(tokens: list, idf: dict) -> dict:
    tf = {}
    for t in tokens:
        tf[t] = tf.get(t, 0) + 1
    n = max(len(tokens), 1)
    return {t: (c / n) * idf.get(t, 1.0) for t, c in tf.items()}

def _cos(v1: dict, v2: dict) -> float:
    common = set(v1) & set(v2)
    if not common:
        return 0.0
    dot = sum(v1[k] * v2[k] for k in common)
    n1 = math.sqrt(sum(x*x for x in v1.values()))
    n2 = math.sqrt(sum(x*x for x in v2.values()))
    return dot / (n1 * n2) if n1 and n2 else 0.0

def _sim(text_a: str, text_b: str) -> float:
    t1, t2 = _tok(text_a), _tok(text_b[:600])
    if not t1 or not t2:
        return 0.0
    all_t = t1 + t2
    df = {t: (1 if t in set(t1) else 0) + (1 if t in set(t2) else 0) for t in set(all_t)}
    idf = {t: math.log(3.0 / df[t]) + 1 for t in df}
    return _cos(_tfidf(t1, idf), _tfidf(t2, idf))


# ─── Formula 1: Hallucination Rate ────────────────────────────────
def hallucination_rate(nli_labels: list[str]) -> float:
    """
    HR = (U / T) × 100
    U = unsupported claims (neutral or contradict)
    T = total claims
    """
    if not nli_labels:
        return 0.0
    unsupported = sum(1 for l in nli_labels if l in ("neutral", "contradict"))
    return round((unsupported / len(nli_labels)) * 100, 2)


# ─── Formula 2: Claim Support Ratio ───────────────────────────────
def claim_support_ratio(nli_labels: list[str]) -> float:
    """
    CSR = S / T
    S = supported claims (entail)
    T = total claims
    Range: 0 to 1
    """
    if not nli_labels:
        return 0.0
    supported = sum(1 for l in nli_labels if l == "entail")
    return round(supported / len(nli_labels), 4)


# ─── Formula 3: Evidence Coverage Score ───────────────────────────
def evidence_coverage_score(claim_scores: list[float], threshold: float = 0.5) -> float:
    """
    ECS = |{ci : cosine_sim(ci, D) > threshold}| / T
    Proportion of claims with at least threshold similarity to evidence.
    """
    if not claim_scores:
        return 0.0
    covered = sum(1 for s in claim_scores if s > threshold)
    return round(covered / len(claim_scores), 4)


# ─── Formula 4: Faithfulness Score ────────────────────────────────
def faithfulness_score(claims: list[str], docs: list[dict]) -> float:
    """
    F = mean TF-IDF cosine similarity of each claim vs. retrieved docs.
    Range: 0 to 1
    """
    if not claims or not docs:
        return 0.0
    doc_texts = [d.get("text", "") for d in docs[:3]]
    if not any(doc_texts):
        return 0.0
    sims = [max((_sim(c, dt) for dt in doc_texts if dt), default=0.0) for c in claims]
    return round(float(sum(sims) / len(sims)), 4)


# ─── Formula 5: Retrieval Precision ───────────────────────────────
def retrieval_precision(retrieved_docs: list[dict], ground_truth: str,
                        threshold: float = 0.3) -> float:
    """
    RP = Rel_k / k
    Checks how many retrieved docs are actually relevant
    (contain the ground truth answer).
    """
    if not retrieved_docs or not ground_truth:
        return 0.0
    gt_lower = ground_truth.lower()
    relevant = sum(
        1 for d in retrieved_docs
        if gt_lower in d.get("text", "").lower()
    )
    return round(relevant / len(retrieved_docs), 4)


# ─── Formula 6: Expected Calibration Error ────────────────────────
def expected_calibration_error(confidences: list[float],
                                correctness: list[int],
                                n_bins: int = 10) -> float:
    """
    ECE = Σ |acc(Bm) - conf(Bm)| × |Bm| / N
    Measures if model confidence matches actual accuracy.
    confidences: list of floats 0-1 (NLI entail probability)
    correctness: list of 0/1 (1 = claim entailed, 0 = not)
    """
    if not confidences or len(confidences) != len(correctness):
        return 0.0

    N    = len(confidences)
    bins = np.linspace(0, 1, n_bins + 1)
    ece  = 0.0

    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = [j for j, c in enumerate(confidences) if lo <= c < hi]
        if not mask:
            continue
        bin_conf = np.mean([confidences[j] for j in mask])
        bin_acc  = np.mean([correctness[j] for j in mask])
        ece     += abs(bin_acc - bin_conf) * len(mask) / N

    return round(float(ece), 4)


# ─── Formula 7: McNemar's Test ────────────────────────────────────
def mcnemar_test(system1_correct: list[int],
                 system2_correct: list[int]) -> dict:
    """
    X² = (b - c)² / (b + c)
    Tests if hallucination reduction between two systems is statistically significant.
    system1_correct, system2_correct: lists of 0/1 per question
    Returns: {chi2, p_value, significant (p<0.05)}
    """
    if len(system1_correct) != len(system2_correct):
        return {"chi2": None, "p_value": None, "significant": False}

    b = sum(1 for s1, s2 in zip(system1_correct, system2_correct) if s1 == 1 and s2 == 0)
    c = sum(1 for s1, s2 in zip(system1_correct, system2_correct) if s1 == 0 and s2 == 1)

    if (b + c) == 0:
        return {"chi2": 0.0, "p_value": 1.0, "significant": False}

    chi2    = (b - c) ** 2 / (b + c)
    from scipy import stats
    p_value = float(1 - stats.chi2.cdf(chi2, df=1))

    return {
        "chi2":        round(chi2, 4),
        "p_value":     round(p_value, 4),
        "significant": p_value < 0.05,
        "b":           b,
        "c":           c
    }


# ─── Formula 8: Cohen's h Effect Size ─────────────────────────────
def cohens_h(p1: float, p2: float) -> float:
    """
    h = 2 × arcsin(√p1) - 2 × arcsin(√p2)
    Measures practical significance of hallucination rate difference.
    p1, p2: proportions (HR as fraction, not %)
    Interpretation: small=0.2, medium=0.5, large=0.8
    """
    h = 2 * math.asin(math.sqrt(max(0, min(1, p1)))) - \
        2 * math.asin(math.sqrt(max(0, min(1, p2))))
    return round(abs(h), 4)


# ─── Taxonomy Classifier ──────────────────────────────────────────
def classify_hallucination_type(claim: str, nli_label: str,
                                 docs: list[dict],
                                 retrieval_precision_score: float) -> str:
    """
    Classifies a hallucinated claim into one of 4 types.
    Returns: unsupported | fabricated | context_ignoring | overgeneralization
    """
    if nli_label == "entail":
        return "supported"   # not a hallucination

    text_lower = claim.lower()

    # Context Ignoring: doc was retrieved (high RP) but claim contradicts it
    if nli_label == "contradict" and retrieval_precision_score > 0.3:
        return "context_ignoring"

    # Overgeneralization: contains universal quantifiers
    if any(w in text_lower for w in ["always", "never", "all", "every",
                                       "none", "no one", "everyone"]):
        return "overgeneralization"

    # Fabricated: specific entities, numbers, dates not in any doc
    if any(c.isdigit() for c in claim):
        doc_texts = " ".join(d.get("text","") for d in docs).lower()
        # Extract numbers from claim and check if they appear in docs
        import re
        numbers = re.findall(r'\b\d+\b', claim)
        if numbers and not any(n in doc_texts for n in numbers):
            return "fabricated"

    return "unsupported"


# ─── ROUGE-L (simple) ─────────────────────────────────────────────
def rouge_l(prediction: str, reference: str) -> float:
    """Simplified ROUGE-L based on LCS."""
    if not prediction or not reference:
        return 0.0
    pred_tokens = prediction.lower().split()
    ref_tokens  = reference.lower().split()
    if not pred_tokens or not ref_tokens:
        return 0.0
    # LCS length
    m, n = len(pred_tokens), len(ref_tokens)
    dp   = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if pred_tokens[i-1] == ref_tokens[j-1]:
                dp[i][j] = dp[i-1][j-1] + 1
            else:
                dp[i][j] = max(dp[i-1][j], dp[i][j-1])
    lcs = dp[m][n]
    precision = lcs / m if m > 0 else 0
    recall    = lcs / n if n > 0 else 0
    if precision + recall == 0:
        return 0.0
    return round(2 * precision * recall / (precision + recall), 4)