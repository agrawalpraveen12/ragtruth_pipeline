import json, csv

print()
print("=" * 60)
print("  STATISTICAL TESTS — Cohen's h Effect Sizes")
print("=" * 60)
stats = json.load(open("results/statistical_tests.json"))
print(f"  {'Comparison':<15} {'HR1':>6} {'HR2':>6} {'Delta':>9} {'h':>8}  Effect")
print("  " + "-" * 55)
for pair, r in stats.items():
    print(f"  {pair:<15} {r['HR_system1']:>5.1f}%  {r['HR_system2']:>5.1f}%  {r['HR_reduction']:>+8.1f}%  {r['cohens_h']:>7.3f}  {r['effect_size']}")

print()
print("=" * 60)
print("  HALLUCINATION PROGRESSION — Claude Model")
print("=" * 60)
rows = list(csv.DictReader(open("results/summary_v2.csv")))
order = ["system_a_claude","system_b_claude_k5","system_c_claude_k5","system_d_claude_k5","system_e_claude_k5"]
labels = {"system_a_claude":"System A  Baseline LLM","system_b_claude_k5":"System B  Standard RAG","system_c_claude_k5":"System C  Constrained","system_d_claude_k5":"System D  Advanced RAG","system_e_claude_k5":"System E  Novel STAR"}
prev = None
for key in order:
    row = next((r for r in rows if r["file"] == key), None)
    if not row: continue
    hr = float(row["avg_HR_%"])
    delta = f"-{prev-hr:.1f}%" if prev is not None else "baseline"
    bar = "#" * int(hr/5) + "." * (20 - int(hr/5))
    print(f"  {labels[key]:<30} [{bar}] {hr:.1f}%  {delta}")
    prev = hr
print()
