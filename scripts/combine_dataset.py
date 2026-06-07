"""
Phase 2 — Step 7
combine_dataset.py
Merges all 4 subsets into full_dataset.json
Prints final count verification.
"""

import os
import json

def combine_dataset(data_dir="data/hallurag_eval"):

    subsets = {
        "general_qa":    "general_qa.json",
        "multihop":      "multihop.json",
        "adversarial":   "adversarial.json",
        "time_sensitive":"time_sensitive.json",
    }

    combined = []
    print("\nCombining all subsets...\n")

    for subset_name, filename in subsets.items():
        path = os.path.join(data_dir, filename)
        if not os.path.exists(path):
            print(f"  ❌ Missing: {path} — run the build script for {subset_name} first")
            continue
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        print(f"  ✅ {subset_name}: {len(data)} questions")
        combined.extend(data)

    print(f"\n  TOTAL: {len(combined)} questions")

    out_path = os.path.join(data_dir, "full_dataset.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(combined, f, ensure_ascii=False, indent=2)

    print(f"\n📁 Saved to: {out_path}")

    # Validation
    print("\n─── Validation ───────────────────────")
    missing_fields = []
    for entry in combined:
        if not entry.get("question"):
            missing_fields.append(f"{entry['id']}: missing question")
        if not entry.get("ground_truth"):
            missing_fields.append(f"{entry['id']}: missing ground_truth")
        if not entry.get("supporting_passage"):
            missing_fields.append(f"{entry['id']}: missing supporting_passage")

    if missing_fields:
        print(f"❌ {len(missing_fields)} entries have missing fields:")
        for m in missing_fields[:5]:
            print(f"   {m}")
    else:
        print("✅ All entries have required fields (question, ground_truth, supporting_passage)")

    if len(combined) >= 900:
        print(f"✅ Dataset size OK: {len(combined)} questions")
    else:
        print(f"⚠️  Dataset smaller than expected: {len(combined)} questions (target: 1000)")

    print("─────────────────────────────────────")
    print("\n✅ Phase 2 complete. Proceed to Phase 3.\n")

    return combined

if __name__ == "__main__":
    combine_dataset()