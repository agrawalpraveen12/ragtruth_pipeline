import sys
sys.stdout.reconfigure(encoding='utf-8', line_buffering=True)
sys.stderr.reconfigure(encoding='utf-8', line_buffering=True)
import os
sys.path.insert(0, r'C:\Users\praveen agarwal\Desktop\hallu_rag')
print('step 1')
from detection.claim_extractor import extract_claims_batch
print('step 2')
from detection.nli_verifier import classify_claim_vs_docs
print('step 3')
from evaluation.metrics import hallucination_rate, claim_support_ratio
print('all imports ok')
