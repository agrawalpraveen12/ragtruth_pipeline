import os, json, csv

OK   = "[OK]  "
FAIL = "[!!]  "
results = []

def ck(cond, msg):
    status = OK if cond else FAIL
    print(f"  {status}{msg}")
    results.append(cond)
    return cond

def jc(path, minimum=1):
    if not os.path.exists(path): return False, 0
    try:
        d = json.load(open(path, encoding="utf-8"))
        return len(d) >= minimum, len(d)
    except: return False, 0

def fc(path):
    return os.path.exists(path)

print()
print("=" * 60)
print("  HALLURAG v2 — COMPLETE PHASE CHECK")
print("=" * 60)

# PHASE 1
print("\n--- PHASE 1: Setup ---")
ck(fc(".env"),                     ".env file exists")
ck("GROQ_API_KEY" in open(".env").read() if fc(".env") else False,
                                   "GROQ_API_KEY in .env")
ck(fc("utils/llm_client.py"),      "llm_client.py exists (Groq only)")
ck(fc("requirements.txt"),         "requirements.txt exists")
try:
    import faiss
    from sentence_transformers import SentenceTransformer
    from groq import Groq
    ck(True, "All packages importable")
except Exception as e:
    ck(False, f"Import error: {e}")

# PHASE 2
print("\n--- PHASE 2: Dataset ---")
ok, n = jc("data/hallurag_eval_v2/full_dataset.json", 900)
ck(ok, f"full_dataset.json — {n} questions")
if ok:
    data = json.load(open("data/hallurag_eval_v2/full_dataset.json", encoding="utf-8"))
    subsets = {}
    for e in data: subsets[e.get("subset","?")] = subsets.get(e.get("subset","?"),0)+1
    for s,c in subsets.items():
        ck(c>0, f"  subset '{s}': {c} entries")
    ck("multihop"      in subsets, "multihop subset exists")
    ck("adversarial"   in subsets, "adversarial subset exists")
    ck("time_sensitive" in subsets,"time_sensitive subset exists")

# PHASE 3
print("\n--- PHASE 3: FAISS Index ---")
ck(fc("retrieval/index/faiss.index"),        "faiss.index")
ck(fc("retrieval/index/passage_store.json"), "passage_store.json")
ck(fc("retrieval/retriever.py"),             "retriever.py")

# PHASE 4
print("\n--- PHASE 4: System A ---")
raw = "results/raw_v2"
# Check any system A file
a_files = [f for f in os.listdir(raw) if f.startswith("system_a") and f.endswith(".json")] if fc(raw) else []
ck(len(a_files)>0, f"system_a files: {a_files}")
for f in a_files:
    ok,n = jc(f"{raw}/{f}", 100)
    ck(ok, f"  {f} — {n} entries")

# PHASE 5
print("\n--- PHASE 5: System B ---")
b_files = [f for f in os.listdir(raw) if f.startswith("system_b") and f.endswith(".json")] if fc(raw) else []
ck(len(b_files)>0, f"system_b files found: {len(b_files)}")
for f in sorted(b_files):
    ok,n = jc(f"{raw}/{f}", 100)
    ck(ok, f"  {f} — {n} entries")

# PHASE 6
print("\n--- PHASE 6: System C ---")
c_files = [f for f in os.listdir(raw) if f.startswith("system_c") and f.endswith(".json")] if fc(raw) else []
ck(len(c_files)>0, f"system_c files found: {len(c_files)}")
for f in sorted(c_files):
    ok,n = jc(f"{raw}/{f}", 100)
    ck(ok, f"  {f} — {n} entries")

# PHASE 7
print("\n--- PHASE 7: System D ---")
d_files = [f for f in os.listdir(raw) if f.startswith("system_d") and f.endswith(".json")] if fc(raw) else []
ck(len(d_files)>0, f"system_d files found: {len(d_files)}")
for f in sorted(d_files):
    ok,n = jc(f"{raw}/{f}", 100)
    ck(ok, f"  {f} — {n} entries")

# PHASE 8
print("\n--- PHASE 8: System E ---")
e_files = [f for f in os.listdir(raw) if f.startswith("system_e") and f.endswith(".json")] if fc(raw) else []
ck(len(e_files)>0, f"system_e files found: {len(e_files)}")
for f in sorted(e_files):
    ok,n = jc(f"{raw}/{f}", 100)
    ck(ok, f"  {f} — {n} entries")

# PHASE 9
print("\n--- PHASE 9: Detection Pipeline ---")
scored = "results/scored_v2"
s_files = [f for f in os.listdir(scored) if f.endswith(".json")] if fc(scored) else []
ck(len(s_files)>0, f"scored files: {len(s_files)}")
# Check HR values are not all 0
hr_ok = True
for f in sorted(s_files):
    data2 = json.load(open(f"{scored}/{f}", encoding="utf-8"))
    hrs = [e.get("HR",0) for e in data2 if e.get("HR",0) > 0]
    avg_hr = sum(e.get("HR",0) for e in data2)/len(data2) if data2 else 0
    has_faith = any("faithfulness" in e for e in data2[:5])
    has_tax   = any("hallucination_types" in e for e in data2[:5])
    status = OK if avg_hr > 0 else FAIL
    if avg_hr == 0: hr_ok = False
    print(f"  {status}{f[:40]:<40} HR={avg_hr:.1f}% faith={'Y' if has_faith else 'N'} tax={'Y' if has_tax else 'N'}")
ck(hr_ok, "All systems have non-zero HR (no scoring bug)")
ck(fc("results/summary_v2.csv"), "summary_v2.csv exists")

# PHASE 10
print("\n--- PHASE 10: Experiments & Figures ---")
figs = [f for f in os.listdir("results/figures") if f.endswith(".png")] if fc("results/figures") else []
ck(len(figs)>=8, f"figures: {len(figs)}/8")
ck(fc("results/statistical_tests.json"), "statistical_tests.json")
for f in sorted(figs): print(f"           {f}")

# PHASE 11
print("\n--- PHASE 11: Final Analysis ---")
ck(fc("final_analysis.py"),  "final_analysis.py exists")
ck(fc("show_stats.py"),      "show_stats.py exists")
ck(fc("demo.py"),            "demo.py exists")
ck(fc("app.py"),             "app.py exists (Streamlit)")
ck(fc("check_phases.py"),    "check_phases.py exists")
ck(fc("DEMO_COMMANDS.txt"),  "DEMO_COMMANDS.txt exists")

# SUMMARY
total  = len(results)
passed = sum(results)
failed = total - passed

print()
print("=" * 60)
print(f"  {passed}/{total} checks passed — {failed} issues found")
if failed == 0:
    print("  ALL PHASES COMPLETE")
else:
    print("  Check [!!] items above")
print("=" * 60)
print()