import os, sys
from dotenv import load_dotenv
load_dotenv()
errors = []

print("\nChecking Groq API...")
try:
    from groq import Groq
    client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": "Say: OK"}],
        max_tokens=5, temperature=0
    )
    print("  ✅ Groq API connected — llama-3.1-8b-instant reachable")
except Exception as e:
    print(f"  ❌ Groq API FAILED: {e}")
    errors.append("Groq API")

print("Checking FAISS...")
try:
    import faiss, numpy as np
    index = faiss.IndexFlatL2(384)
    index.add(np.random.rand(1, 384).astype("float32"))
    assert index.ntotal == 1
    print("  ✅ FAISS ok — IndexFlatL2 created")
except Exception as e:
    print(f"  ❌ FAISS FAILED: {e}")
    errors.append("FAISS")

print("Checking MiniLM...")
try:
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("all-MiniLM-L6-v2")
    emb = model.encode(["test sentence"])
    assert emb.shape[1] == 384
    print("  ✅ MiniLM loaded — all-MiniLM-L6-v2 ready (384-dim)")
except Exception as e:
    print(f"  ❌ MiniLM FAILED: {e}")
    errors.append("MiniLM")

print("Checking CrossEncoder...")
try:
    from sentence_transformers import CrossEncoder
    ce = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    score = ce.predict([("test query", "test passage")])
    assert score is not None
    print("  ✅ CrossEncoder loaded — ms-marco-MiniLM-L-6-v2 ready")
except Exception as e:
    print(f"  ❌ CrossEncoder FAILED: {e}")
    errors.append("CrossEncoder")

print("\n" + "─"*50)
if not errors:
    print("✅ ALL CHECKS PASSED — Phase 1 complete. Proceed to Phase 2.")
else:
    print(f"❌ FAILED: {', '.join(errors)}")
print("─"*50 + "\n")
