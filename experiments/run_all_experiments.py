"""
experiments/run_all_experiments.py
Generates 8 experiment figures from scored results (Claude model, k=5).

Run from hallu_rag/ root:
    python experiments/run_all_experiments.py
"""

import os, sys, json, csv, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy import stats

SUMMARY_CSV = "results/summary_v2.csv"
SCORED_DIR  = "results/scored_v2"
FIGURES_DIR = "results/figures"
STATS_OUT   = "results/statistical_tests.json"
os.makedirs(FIGURES_DIR, exist_ok=True)

C = {
    "A": "#EF4444", "B": "#3B82F6", "C": "#10B981",
    "D": "#F59E0B", "E": "#8B5CF6",
    "bg": "#0F172A", "grid": "#1E293B", "text": "#E2E8F0",
    "muted": "#64748B"
}

def dark_style(ax, title, xlabel, ylabel):
    ax.set_facecolor(C["bg"])
    ax.figure.patch.set_facecolor(C["bg"])
    ax.set_title(title,  color=C["text"], fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel(xlabel, color=C["text"], fontsize=10)
    ax.set_ylabel(ylabel, color=C["text"], fontsize=10)
    ax.tick_params(colors=C["text"])
    ax.spines["bottom"].set_color(C["grid"])
    ax.spines["left"].set_color(C["grid"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.yaxis.grid(True, color=C["grid"], linewidth=0.6, linestyle="--")
    ax.set_axisbelow(True)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_color(C["text"])


def load_summary():
    rows = []
    with open(SUMMARY_CSV, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            row["avg_HR_%"]   = float(row["avg_HR_%"])
            row["avg_CSR"]    = float(row["avg_CSR"])
            row["avg_rouge_l"] = float(row["avg_rouge_l"])
            try: row["k"] = int(row["k"])
            except: row["k"] = 0
            rows.append(row)
    return rows


def get(rows, system=None, model=None, k=None):
    out = rows
    if system: out = [r for r in out if r["system"] == system]
    if model:  out = [r for r in out if r["model"]  == model]
    if k is not None: out = [r for r in out if r["k"] == k]
    return out


def load_nli_counts():
    counts = {s: {"entail": 0, "neutral": 0, "contradict": 0, "total": 0}
              for s in ["A","B","C","D","E"]}
    for fname in os.listdir(SCORED_DIR):
        if not fname.endswith(".json"): continue
        with open(os.path.join(SCORED_DIR, fname), encoding="utf-8") as f:
            data = json.load(f)
        if not data: continue
        sys = data[0].get("system", "?")
        if sys not in counts: continue
        for entry in data:
            for label in entry.get("nli_labels", []):
                if label in counts[sys]:
                    counts[sys][label] += 1
                    counts[sys]["total"] += 1
    return counts


# ── EXP 1: Hallucination Rate Progression A→E ─────────────────────
def exp1(rows):
    print("  Exp 1: HR progression A→E...")
    order  = ["A", "B", "C", "D", "E"]
    labels = ["A\n(Baseline)", "B\n(RAG k=5)", "C\n(+Constraint)", "D\n(+Quote)", "E ★\n(+Filter)"]
    colors = [C["A"], C["B"], C["C"], C["D"], C["E"]]
    hrs    = [get(rows, s, "claude")[0]["avg_HR_%"] if get(rows, s, "claude") else 0 for s in order]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(labels, hrs, color=colors, width=0.55, zorder=3)
    for bar, val in zip(bars, hrs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.8,
                f"{val:.1f}%", ha="center", va="bottom",
                color=C["text"], fontsize=11, fontweight="bold")
    for i in range(len(hrs)-1):
        delta = hrs[i] - hrs[i+1]
        if delta > 0:
            ax.text(i + 0.6, hrs[i+1] + (hrs[i]-hrs[i+1])/2,
                    f"−{delta:.1f}%", color=C["C"], fontsize=8, ha="left")
    dark_style(ax, "Exp 1 (RQ1): Hallucination Rate Progression A → E (Claude)",
               "System", "Hallucination Rate (%)")
    ax.set_ylim(0, max(hrs) * 1.2 + 5)
    patches = [mpatches.Patch(color=C[s], label=f"System {s}") for s in order]
    ax.legend(handles=patches, facecolor=C["grid"], edgecolor=C["grid"],
              labelcolor=C["text"], fontsize=9)
    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "exp1_baseline_vs_rag.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"    Saved -> {path}")


# ── EXP 2: CSR + ROUGE-L across systems ───────────────────────────
def exp2(rows):
    print("  Exp 2: CSR, HR, and ROUGE-L across systems...")
    order  = ["A", "B", "C", "D", "E"]
    csrs   = [get(rows, s, "claude")[0]["avg_CSR"] if get(rows, s, "claude") else 0 for s in order]
    rls    = [get(rows, s, "claude")[0]["avg_rouge_l"] if get(rows, s, "claude") else 0 for s in order]
    hrs_n  = [get(rows, s, "claude")[0]["avg_HR_%"] / 100 if get(rows, s, "claude") else 0 for s in order]

    x = np.arange(len(order))
    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax2 = ax1.twinx()
    ax1.bar(x - 0.2, csrs,  width=0.38, color=C["C"], label="CSR (Claim Support Rate)", zorder=3, alpha=0.85)
    ax1.bar(x + 0.2, hrs_n, width=0.38, color=C["A"], label="Normalized HR (1 = 100%)",  zorder=3, alpha=0.85)
    ax2.plot(x, rls, "o-", color=C["D"], linewidth=2.5, markersize=8, label="ROUGE-L", zorder=4)
    ax1.set_xticks(x)
    ax1.set_xticklabels(["A\n(Baseline)", "B\n(RAG)", "C\n(+Constraint)", "D\n(+Quote)", "E\n(+Filter)"])
    dark_style(ax1, "Exp 2 (RQ2): Claim Support Rate, Hallucination & ROUGE-L Across Systems",
               "System", "Rate (0–1)")
    ax2.tick_params(colors=C["text"])
    ax2.set_ylabel("ROUGE-L Score", color=C["text"], fontsize=10)
    ax2.spines["right"].set_color(C["grid"])
    ax2.yaxis.label.set_color(C["text"])
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2,
               facecolor=C["grid"], edgecolor=C["grid"], labelcolor=C["text"], fontsize=9)
    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "exp2_k_sweep.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"    Saved -> {path}")


# ── EXP 3: NLI label distribution ─────────────────────────────────
def exp3(rows):
    print("  Exp 3: NLI label distribution per system...")
    counts = load_nli_counts()
    order  = ["A", "B", "C", "D", "E"]
    entails     = [counts[s]["entail"]     / max(counts[s]["total"], 1) * 100 for s in order]
    neutrals    = [counts[s]["neutral"]    / max(counts[s]["total"], 1) * 100 for s in order]
    contradicts = [counts[s]["contradict"] / max(counts[s]["total"], 1) * 100 for s in order]

    x = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x, entails, color=C["C"], width=0.55, label="Entail (supported)", zorder=3)
    ax.bar(x, neutrals, color=C["D"], width=0.55, label="Neutral",
           bottom=entails, zorder=3)
    ax.bar(x, contradicts, color=C["A"], width=0.55, label="Contradict",
           bottom=[e+n for e,n in zip(entails, neutrals)], zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(["A\n(Baseline)", "B\n(RAG)", "C\n(+Constraint)", "D\n(+Quote)", "E\n(+Filter)"])
    dark_style(ax, "Exp 3 (RQ3): NLI Label Distribution Per System (Claude)",
               "System", "Proportion (%)")
    ax.legend(facecolor=C["grid"], edgecolor=C["grid"], labelcolor=C["text"], fontsize=9)
    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "exp3_retrieval_scatter.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"    Saved -> {path}")


# ── EXP 4: Hallucination reduction waterfall ──────────────────────
def exp4(rows):
    print("  Exp 4: Hallucination reduction waterfall...")
    order  = ["A", "B", "C", "D", "E"]
    step_labels = ["A\n(Baseline)", "A→B\n(+RAG)", "B→C\n(+Constraint)", "C→D\n(+Quote)", "D→E\n(+Filter)"]
    hrs    = [get(rows, s, "claude")[0]["avg_HR_%"] if get(rows, s, "claude") else 0 for s in order]
    deltas = [hrs[0]] + [hrs[i-1] - hrs[i] for i in range(1, len(hrs))]
    colors = [C["A"]] + [C["C"] if d > 0 else C["A"] for d in deltas[1:]]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(step_labels, deltas, color=colors, width=0.55, zorder=3)
    for bar, val, d in zip(bars, deltas, deltas):
        label_text = f"{hrs[0]:.1f}%" if d == hrs[0] else f"−{d:.1f}%"
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                label_text, ha="center", va="bottom",
                color=C["text"], fontsize=10, fontweight="bold")
    dark_style(ax, "Exp 4 (RQ4): Hallucination Reduction at Each Pipeline Step",
               "Step", "HR% / Reduction (pp)")
    ax.set_ylim(0, hrs[0] * 1.2 + 5)
    patches = [mpatches.Patch(color=C["A"], label="Starting HR"),
               mpatches.Patch(color=C["C"], label="Reduction achieved")]
    ax.legend(handles=patches, facecolor=C["grid"], edgecolor=C["grid"],
              labelcolor=C["text"], fontsize=9)
    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "exp4_taxonomy.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"    Saved -> {path}")


# ── EXP 5: System B vs C ──────────────────────────────────────────
def exp5(rows):
    print("  Exp 5: System B vs C — Constrained Prompt effect...")
    b = get(rows, "B", "claude", 5)[0]["avg_HR_%"] if get(rows,"B","claude",5) else 0
    c = get(rows, "C", "claude", 5)[0]["avg_HR_%"] if get(rows,"C","claude",5) else 0

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(["Sys B\n(Standard RAG)", "Sys C\n(RAG + Constraint)"],
                  [b, c], color=[C["B"], C["C"]], width=0.45, zorder=3)
    for bar, val in zip(bars, [b, c]):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f"{val:.1f}%", ha="center", va="bottom",
                color=C["text"], fontsize=11, fontweight="bold")
    delta = b - c
    ax.annotate("", xy=(1, c), xytext=(0, b),
                arrowprops=dict(arrowstyle="->", color=C["C"], lw=2))
    ax.text(0.5, (b + c) / 2, f"Δ {delta:+.1f}%",
            ha="center", va="center", color=C["C"],
            fontsize=10, fontweight="bold",
            bbox=dict(facecolor=C["bg"], edgecolor=C["C"], alpha=0.9))
    dark_style(ax, "Exp 5 (RQ5): Constrained Prompt Reduces Hallucination (Claude, k=5)",
               "System", "Hallucination Rate (%)")
    ax.set_ylim(0, max(b, c) * 1.3 + 5)
    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "exp5_constrained_prompt.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"    Saved -> {path}")


# ── EXP 6: System B vs D — multi-metric comparison ────────────────
def exp6(rows):
    print("  Exp 6: System B vs D — Advanced RAG effect...")
    def r(sys, k=5):
        res = get(rows, sys, "claude", k)
        return res[0] if res else {"avg_HR_%": 0, "avg_CSR": 0, "avg_rouge_l": 0}

    metrics = ["HR%\n(lower=better)", "CSR%\n(higher=better)", "ROUGE-L×100\n(higher=better)"]
    b_vals  = [r("B")["avg_HR_%"], r("B")["avg_CSR"]*100, r("B")["avg_rouge_l"]*100]
    d_vals  = [r("D")["avg_HR_%"], r("D")["avg_CSR"]*100, r("D")["avg_rouge_l"]*100]

    x = np.arange(len(metrics))
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - 0.2, b_vals, width=0.38, color=C["B"], label="System B (Standard RAG)", zorder=3)
    ax.bar(x + 0.2, d_vals, width=0.38, color=C["D"], label="System D (Quote-close RAG)", zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    dark_style(ax, "Exp 6 (RQ6): Standard RAG vs Quote-close RAG — All Metrics (Claude, k=5)",
               "Metric", "Score")
    ax.legend(facecolor=C["grid"], edgecolor=C["grid"], labelcolor=C["text"], fontsize=9)
    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "exp6_advanced_rag.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"    Saved -> {path}")


# ── EXP 7 (NOVEL): B→C→D→E stacked mitigation ────────────────────
def exp7(rows):
    print("  Exp 7 (NOVEL): Stacked mitigation B→C→D→E...")
    def hr(sys):
        r = get(rows, sys, "claude", 5)
        return r[0]["avg_HR_%"] if r else 0
    b, c, d, e = hr("B"), hr("C"), hr("D"), hr("E")
    systems = ["B\nStandard RAG\n(baseline)", "C\nRAG +\nConstraint",
               "D\nRAG +\nQuote-close", "E ★\nRAG + Quote\n+ Filter"]
    vals   = [b, c, d, e]
    colors = [C["B"], C["C"], C["D"], C["E"]]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(systems, vals, color=colors, width=0.55, zorder=3)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f"{val:.1f}%", ha="center", va="bottom",
                color=C["text"], fontsize=11, fontweight="bold")
    ax.annotate("", xy=(3, e + 1), xytext=(0, b - 1),
                arrowprops=dict(arrowstyle="->", color=C["muted"],
                                lw=1.5, linestyle="dashed"))
    ax.text(1.5, max(vals) * 0.6, f"Total reduction\n{b-e:+.1f}%",
            ha="center", color=C["E"], fontsize=9, fontweight="bold",
            bbox=dict(facecolor=C["bg"], edgecolor=C["E"], alpha=0.9))
    dark_style(ax, "Exp 7 ★ (RQ7 — NOVEL): Stacked Mitigation — Additive or Redundant? (Claude)",
               "System", "Hallucination Rate (%)")
    ax.set_ylim(0, max(vals) * 1.35 + 3)
    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "exp7_stacked_mitigation.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"    Saved -> {path}")


# ── EXP 8: Multi-metric heatmap all 5 systems ─────────────────────
def exp8(rows):
    print("  Exp 8: Multi-metric heatmap all 5 systems...")
    order   = ["A", "B", "C", "D", "E"]
    xlabels = ["Sys A\n(Baseline)", "Sys B\n(RAG k=5)",
               "Sys C\n(+Constraint)", "Sys D\n(+Quote)", "Sys E\n(★Novel)"]
    metrics = ["HR% (↓)", "CSR% (↑)", "ROUGE-L×100 (↑)"]

    matrix = []
    for sys in order:
        r = get(rows, sys, "claude")
        matrix.append([r[0]["avg_HR_%"], r[0]["avg_CSR"]*100, r[0]["avg_rouge_l"]*100] if r else [0,0,0])
    matrix = np.array(matrix).T  # shape: (3, 5)

    fig, ax = plt.subplots(figsize=(11, 4))
    im = ax.imshow(matrix, cmap="RdYlGn_r", aspect="auto")
    ax.set_xticks(range(len(xlabels)))
    ax.set_xticklabels(xlabels, color=C["text"], fontsize=9)
    ax.set_yticks(range(len(metrics)))
    ax.set_yticklabels(metrics, color=C["text"], fontsize=10)
    for i in range(len(metrics)):
        for j in range(len(order)):
            val = matrix[i, j]
            txt_color = "white" if val > 35 else "black"
            ax.text(j, i, f"{val:.1f}", ha="center", va="center",
                    color=txt_color, fontsize=11, fontweight="bold")
    cbar = plt.colorbar(im, ax=ax)
    cbar.ax.tick_params(colors=C["text"])
    cbar.set_label("Score", color=C["text"])
    ax.set_facecolor(C["bg"])
    ax.figure.patch.set_facecolor(C["bg"])
    ax.set_title("Exp 8 (RQ8): Multi-Metric Heatmap — All 5 Systems (Claude)",
                 color=C["text"], fontsize=11, fontweight="bold", pad=12)
    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "exp8_cross_model_heatmap.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"    Saved -> {path}")


# ── Statistical Tests ──────────────────────────────────────────────
def compute_stats(rows):
    stats_out = {}
    pairs = [("A","B"), ("B","C"), ("C","D"), ("D","E"), ("B","D"), ("C","E")]
    for s1, s2 in pairs:
        r1 = get(rows, s1, "claude")
        r2 = get(rows, s2, "claude")
        if not r1 or not r2: continue
        p1 = r1[0]["avg_HR_%"] / 100
        p2 = r2[0]["avg_HR_%"] / 100
        h  = abs(2 * math.asin(math.sqrt(max(0, min(1, p1)))) -
                 2 * math.asin(math.sqrt(max(0, min(1, p2)))))
        interp = "small" if h < 0.2 else "medium" if h < 0.5 else "large"
        stats_out[f"{s1}_vs_{s2}"] = {
            "HR_system1":   round(p1*100, 2),
            "HR_system2":   round(p2*100, 2),
            "cohens_h":     round(h, 4),
            "effect_size":  interp,
            "HR_reduction": round((p1 - p2) * 100, 2)
        }
    with open(STATS_OUT, "w", encoding="utf-8") as f:
        json.dump(stats_out, f, indent=2)
    return stats_out


# ── Main ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "="*55)
    print("  PHASE 10 — All 8 Experiments + Figures")
    print("="*55 + "\n")

    rows = load_summary()
    print(f"  Loaded {len(rows)} rows from summary_v2.csv\n")

    exp1(rows)
    exp2(rows)
    exp3(rows)
    exp4(rows)
    exp5(rows)
    exp6(rows)
    exp7(rows)
    exp8(rows)

    stats_out = compute_stats(rows)

    print("\n─── Statistical Tests (Cohen's h) ─────────────────")
    for pair, result in stats_out.items():
        print(f"  {pair:<12} HR: {result['HR_system1']:>5.1f}% → {result['HR_system2']:>5.1f}%  "
              f"Δ={result['HR_reduction']:+.1f}%  h={result['cohens_h']:.3f} ({result['effect_size']})")

    print("\n─── Figures Generated ─────────────────────────────")
    for f in sorted(os.listdir(FIGURES_DIR)):
        print(f"  {f}")

    print(f"\n  Statistical tests -> {STATS_OUT}")
    print("\nPhase 10 complete.")
    print("─"*55 + "\n")
