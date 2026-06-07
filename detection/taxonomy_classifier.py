"""
detection/taxonomy_classifier.py
Classifies hallucinated claims into 4 types.
"""

import re


def classify(claim: str, label: str, docs: list, retrieval_precision: float) -> str:
    """
    Returns one of: supported | context_ignoring | overgeneralization | fabricated | unsupported
    """
    if label == "entail":
        return "supported"

    words = claim.lower()

    if label == "contradict" and retrieval_precision > 0.3:
        return "context_ignoring"

    if any(w in words for w in ["always", "never", "all", "every", "none", "no one", "everyone"]):
        return "overgeneralization"

    nums = re.findall(r"\b\d+\b", claim)
    if nums:
        doc_text = " ".join(
            d.get("text") or d.get("passage_text") or d.get("content") or ""
            for d in docs
        ).lower()
        if not any(n in doc_text for n in nums):
            return "fabricated"

    return "unsupported"
