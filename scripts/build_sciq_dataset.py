from datasets import load_dataset
import json, os, random

os.makedirs("data/hallurag_eval_v2", exist_ok=True)
print("Downloading SciQ dataset...")
sciq = load_dataset("allenai/sciq", split="train")
entries = []
seen = set()
entry_id = 0
for item in sciq:
    if len(entries) >= 1000: break
    q = item["question"].strip()
    a = item["correct_answer"].strip()
    p = item["support"].strip()
    if not p or len(p.split()) < 20 or q in seen: continue
    seen.add(q)
    entries.append({
        "id": f"sciq_{entry_id:05d}",
        "question": q,
        "ground_truth": a,
        "supporting_passage": p,
        "passage_id": f"sciq_passage_{entry_id:05d}",
        "topic": "science_ai_ds",
        "subset": "general_qa",
        "adversarial_passage": None
    })
    entry_id += 1
random.shuffle(entries)
json.dump(entries, open("data/hallurag_eval_v2/full_dataset.json","w",encoding="utf-8"), ensure_ascii=False, indent=2)
print(f"Saved {len(entries)} questions to data/hallurag_eval_v2/full_dataset.json")
