"""
demo.py — Pre-computed hallucination reduction demo.
Zero API calls. All data from results/scored_v2/.
"""
import os, sys, json, textwrap
sys.stdout.reconfigure(encoding="utf-8")

SCORED_DIR = "results/scored_v2"
WIDTH      = 60

# ── ANSI colours ──────────────────────────────────────────────────
RESET = "\033[0m"
BOLD  = "\033[1m"
RED   = "\033[91m"
GRN   = "\033[92m"
YLW   = "\033[93m"
BLU   = "\033[94m"
PRP   = "\033[95m"
DIM   = "\033[2m"

SYSTEM_META = {
    "A": ("Baseline LLM (no retrieval)",   RED),
    "B": ("Standard RAG k=5",             BLU),
    "C": ("RAG + Constrained Prompt",     GRN),
}

SYSTEMS = ["A", "B", "C"]

CLAIM_ICON = {
    "entail":     f"{GRN}OK {RESET}",
    "neutral":    f"{YLW}?? {RESET}",
    "contradict": f"{RED}XX {RESET}",
}


# ── Load all scored files ──────────────────────────────────────────
def load_all():
    if not os.path.isdir(SCORED_DIR):
        print(f"ERROR: {SCORED_DIR} not found. Run detection first.")
        sys.exit(1)
    files = sorted(f for f in os.listdir(SCORED_DIR) if f.endswith(".json"))
    if not files:
        print(f"ERROR: No scored files in {SCORED_DIR}. Run detection first.")
        sys.exit(1)

    by_system = {}
    for fname in files:
        data = json.load(open(os.path.join(SCORED_DIR, fname), encoding="utf-8"))
        if not data:
            continue
        letter = data[0].get("system", "?")
        by_system[letter] = {e["id"]: e for e in data}

    combined = {}
    all_ids = set()
    for entries in by_system.values():
        all_ids |= set(entries.keys())
    for qid in all_ids:
        row = {letter: entries[qid] for letter, entries in by_system.items() if qid in entries}
        if len(row) == len(by_system):
            combined[qid] = row
    return combined


# ── Find best demo questions ───────────────────────────────────────
def find_best_questions(combined):
    strict = []
    for qid, row in combined.items():
        if not all(s in row for s in SYSTEMS):
            continue
        hr = {s: row[s]["HR"] for s in SYSTEMS}
        # A > B >= C with A > 40%
        if hr["A"] > 40 and hr["B"] < hr["A"] and hr["C"] <= hr["B"]:
            strict.append((hr["A"], qid, row))
    if len(strict) >= 10:
        strict.sort(key=lambda x: x[0], reverse=True)
        return strict[:10]
    # fallback: best spread A->last system
    last = SYSTEMS[-1]
    fallback = []
    for qid, row in combined.items():
        if not all(s in row for s in SYSTEMS):
            continue
        hr_a    = row["A"][  "HR"]
        hr_last = row[last]["HR"]
        fallback.append((hr_a - hr_last, hr_a, qid, row))
    fallback.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return [(hr_a, qid, row) for _, hr_a, qid, row in fallback[:10]]


# ── Display one system ─────────────────────────────────────────────
def show_system(letter, entry, prev_hr):
    name, color = SYSTEM_META.get(letter, (letter, RESET))
    hr     = entry.get("HR", 0.0)
    csr    = entry.get("CSR", 0.0)
    answer = entry.get("answer", "")
    claims = entry.get("claims", [])
    labels = entry.get("nli_labels", [])

    print(f"\n{color}{BOLD}{'─'*WIDTH}{RESET}")
    print(f"{color}{BOLD}  System {letter} — {name}{RESET}")
    print(f"{color}{'─'*WIDTH}{RESET}")

    for line in textwrap.fill(answer or "(no answer)", width=WIDTH-4).splitlines():
        print(f"  {line}")

    if claims:
        print(f"\n  {DIM}Claims:{RESET}")
        for claim, label in zip(claims, labels):
            icon  = CLAIM_ICON.get(label, "   ")
            short = (claim[:52] + "…") if len(claim) > 55 else claim
            print(f"    {icon} {short}")

    bar_filled = min(20, int(hr / 5))
    bar = f"{color}{'█'*bar_filled}{RESET}{'░'*(20-bar_filled)}"
    print(f"\n  HR: [{bar}] {BOLD}{hr:.1f}%{RESET}  CSR: {csr:.3f}")

    if prev_hr is not None:
        delta = hr - prev_hr
        if delta < 0:
            print(f"  {GRN}Reduction vs prev: -{abs(delta):.1f}pp{RESET}")
        elif delta > 0:
            print(f"  {RED}Increase vs prev: +{abs(delta):.1f}pp{RESET}")
        else:
            print(f"  {DIM}No change vs prev{RESET}")
    return hr


# ── Summary table ──────────────────────────────────────────────────
def show_summary(hrs):
    print(f"\n{BOLD}{'='*WIDTH}{RESET}")
    print(f"{BOLD}  HALLUCINATION REDUCTION SUMMARY{RESET}")
    print(f"{'='*WIDTH}{RESET}")
    prev = None
    for sys in SYSTEMS:
        hr = hrs.get(sys, 0.0)
        name, color = SYSTEM_META[sys]
        label = f"Sys {sys} — {name}"
        bar = "█"*min(20,int(hr/5)) + "░"*(20-min(20,int(hr/5)))
        delta = "baseline" if prev is None else f"-{prev-hr:.1f}pp"
        print(f"  {color}{BOLD}{label:<36}{RESET} [{bar}] {hr:.1f}%  {delta}")
        prev = hr
    total = hrs.get("A",0) - hrs.get(SYSTEMS[-1],0)
    print(f"\n  {GRN}{BOLD}Total reduction: -{total:.1f} percentage points{RESET}")
    print(f"{'='*WIDTH}\n")


# ── Run demo for one question ──────────────────────────────────────
def run_demo(qid, row):
    q = row.get("A",{}).get("question", qid)
    print(f"\n{BOLD}{'='*WIDTH}{RESET}")
    print(f"{BOLD}  QUESTION: {q}{RESET}")
    print(f"{'='*WIDTH}{RESET}")
    prev_hr = None
    hrs = {}
    for letter in SYSTEMS:
        if letter in row:
            prev_hr = show_system(letter, row[letter], prev_hr)
            hrs[letter] = prev_hr
    show_summary(hrs)


# ── Word-overlap matcher ───────────────────────────────────────────
def find_closest(user_q, combined):
    words = set(user_q.lower().split())
    best_score, best_id = 0, None
    for qid, row in combined.items():
        q_words = set(row.get("A",{}).get("question","").lower().split())
        score = len(words & q_words)
        if score > best_score:
            best_score, best_id = score, qid
    return best_id


# ── Main ───────────────────────────────────────────────────────────
def main():
    print(f"\n{BOLD}{'='*WIDTH}{RESET}")
    print(f"{BOLD}   HALLUCINATION REDUCTION DEMO{RESET}")
    print(f"{BOLD}   Loading pre-computed results...{RESET}")
    print(f"{'='*WIDTH}{RESET}")

    combined = load_all()
    print(f"  Loaded {len(combined)} questions with all 5 systems.\n")

    best = find_best_questions(combined)

    last = SYSTEMS[-1]
    print(f"  {BOLD}TOP DEMO QUESTIONS (baseline HR -> {last} HR):{RESET}")
    for i, (hr_a, qid, row) in enumerate(best, 1):
        q     = row.get("A",{}).get("question", qid)
        short = (q[:55]+"…") if len(q)>58 else q
        hr_z  = row.get(last,{}).get("HR", 0)
        print(f"  {i:>2}. [{RED}{hr_a:.0f}%{RESET}->{GRN}{hr_z:.0f}%{RESET}] {short}")

    n = len(best)
    print(f"\n  {n+1}. Enter your own question")
    print()

    try:
        choice = input(f"  Select [1-{n+1}] or type a question: ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\nExiting.")
        return

    if choice.isdigit():
        idx = int(choice) - 1
        if idx == n:
            # user typed the "Enter your own" option number
            try:
                user_q = input("  Your question: ").strip()
            except (EOFError, KeyboardInterrupt):
                return
            qid = find_closest(user_q, combined)
            if not qid:
                print("No match found.")
                return
            row = combined[qid]
            print(f"\n  Closest match: {row.get('A',{}).get('question', qid)}")
        elif 0 <= idx < n:
            _, qid, row = best[idx]
        else:
            print("Invalid choice.")
            return
    else:
        # treat the input as a question text
        qid = find_closest(choice, combined)
        if not qid:
            print("No match found.")
            return
        row = combined[qid]
        print(f"\n  Closest match: {row.get('A',{}).get('question', qid)}")

    run_demo(qid, row)


if __name__ == "__main__":
    main()
