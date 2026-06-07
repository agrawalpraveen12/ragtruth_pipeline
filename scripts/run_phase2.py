"""
Phase 2 — run_phase2.py
Master script. Runs all 6 steps in sequence.
Run this from the hallu_rag/ root folder:
    python scripts/run_phase2.py
"""

import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

print("\n" + "="*55)
print("  PHASE 2 — HalluRAG-Eval Dataset Construction")
print("="*55)

print("\n[1/6] Downloading Wikipedia articles...")
from download_wikipedia import download_articles
download_articles()

print("\n[2/6] Chunking articles into 200-word passages...")
from chunk_articles import chunk_articles
chunk_articles()

print("\n[3/6] Generating General QA pairs (target: 400)...")
from generate_qa_pairs import generate_general_qa
generate_general_qa()

print("\n[4/6] Building Multi-Hop questions (target: 300)...")
from build_multihop import build_multihop
build_multihop()

print("\n[5/6] Building Adversarial questions (target: 200)...")
from build_adversarial import build_adversarial
build_adversarial()

print("\n[6/6] Building Time-Sensitive questions (100)...")
from build_time_sensitive import build_time_sensitive
build_time_sensitive()

print("\n[7/7] Combining all subsets into full_dataset.json...")
from combine_dataset import combine_dataset
combine_dataset()

print("\n" + "="*55)
print("  Phase 2 Complete.")
print("  Next: say 'Phase 2 done' to get Phase 3 code.")
print("="*55 + "\n")