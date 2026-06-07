"""
NLI via TF-IDF cosine similarity — zero downloads, zero network, zero torch.
Uses only Python stdlib + numpy (already present).
"""
import re
import math
import numpy as np

_STOP = frozenset(
    "a an the is are was were be been being have has had do does did "
    "will would could should may might shall can of in on at to for "
    "with by from up about into through during before after above "
    "below between out off over under again further then once".split()
)

CONTRADICT_WORDS = {"not", "never", "false", "incorrect", "wrong", "no",
                    "cannot", "won't", "doesn't", "isn't", "aren't", "wasn't"}


def _tokenize(text: str) -> list:
    return [w for w in re.findall(r'\b[a-z]{2,}\b', text.lower())
            if w not in _STOP]


def _tfidf_vec(tokens: list, idf: dict) -> dict:
    tf = {}
    for t in tokens:
        tf[t] = tf.get(t, 0) + 1
    n = max(len(tokens), 1)
    return {t: (c / n) * idf.get(t, 1.0) for t, c in tf.items()}


def _cosine(v1: dict, v2: dict) -> float:
    common = set(v1) & set(v2)
    if not common:
        return 0.0
    dot = sum(v1[k] * v2[k] for k in common)
    n1 = math.sqrt(sum(x * x for x in v1.values()))
    n2 = math.sqrt(sum(x * x for x in v2.values()))
    if n1 == 0 or n2 == 0:
        return 0.0
    return dot / (n1 * n2)


def classify_claim(claim: str, doc_text: str) -> str:
    if not claim.strip() or not doc_text.strip():
        return "neutral"

    c_toks = _tokenize(claim)
    d_toks = _tokenize(doc_text[:600])
    if not c_toks or not d_toks:
        return "neutral"

    all_toks = c_toks + d_toks
    df = {}
    for t in set(all_toks):
        df[t] = (1 if t in set(c_toks) else 0) + (1 if t in set(d_toks) else 0)
    idf = {t: math.log(3.0 / df[t]) + 1 for t in df}

    v1 = _tfidf_vec(c_toks, idf)
    v2 = _tfidf_vec(d_toks, idf)
    sim = _cosine(v1, v2)

    if sim >= 0.25:
        c_words = set(c_toks)
        if c_words & CONTRADICT_WORDS:
            doc_words = set(d_toks)
            content = {w for w in c_words if len(w) > 4} - CONTRADICT_WORDS
            if content & doc_words:
                return "contradict"
        return "entail"
    return "neutral"


def classify_claim_vs_docs(claim: str, docs: list) -> str:
    if not docs:
        return "neutral"
    best = "neutral"
    for doc in docs[:3]:
        label = classify_claim(claim, doc.get("text", ""))
        if label == "entail":
            return "entail"
        if label == "contradict":
            best = "contradict"
    return best
