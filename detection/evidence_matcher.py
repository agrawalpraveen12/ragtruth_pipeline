"""
detection/evidence_matcher.py
Cosine similarity between claim and document embeddings.
"""

import numpy as np
from sentence_transformers import SentenceTransformer

_embedder = None

def get_embedder():
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer("all-MiniLM-L6-v2")
    return _embedder


def cosine(a, b):
    a, b = np.array(a), np.array(b)
    d = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / d) if d > 0 else 0.0


def get_doc_text(doc):
    if isinstance(doc, dict):
        return doc.get("text") or doc.get("passage_text") or doc.get("content") or doc.get("passage") or ""
    return str(doc)


def match_claim_to_docs(claim: str, docs: list) -> float:
    """Return best cosine similarity between claim and any doc. Range 0-1."""
    if not docs or not claim.strip():
        return 0.0
    emb = get_embedder()
    c_emb = emb.encode([claim], normalize_embeddings=True)[0]
    best = 0.0
    for doc in docs[:5]:
        txt = get_doc_text(doc)
        if not txt:
            continue
        d_emb = emb.encode([txt[:400]], normalize_embeddings=True)[0]
        best = max(best, cosine(c_emb, d_emb))
    return round(best, 4)


def match_claim_to_ground_truth(claim: str, ground_truth: str) -> float:
    """Return cosine similarity between claim and ground truth."""
    if not claim.strip() or not ground_truth.strip():
        return 0.0
    emb = get_embedder()
    embs = emb.encode([claim, ground_truth], normalize_embeddings=True)
    return round(cosine(embs[0], embs[1]), 4)


def nli_label(sim: float, high: float = 0.55, low: float = 0.18) -> str:
    if sim >= high: return "entail"
    if sim <= low:  return "contradict"
    return "neutral"


def faithfulness_score(claims: list, docs: list) -> float:
    """Mean cosine similarity of all claims against mean doc embedding."""
    if not claims or not docs:
        return 0.0
    doc_texts = [get_doc_text(d)[:400] for d in docs[:3] if get_doc_text(d)]
    if not doc_texts:
        return 0.0
    emb = get_embedder()
    c_embs = emb.encode(claims, normalize_embeddings=True)
    d_embs = emb.encode(doc_texts, normalize_embeddings=True)
    d_mean = d_embs.mean(axis=0)
    return round(float(np.mean([np.dot(ce, d_mean) for ce in c_embs])), 4)
