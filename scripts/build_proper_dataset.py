from datasets import load_dataset
import json, os, random
os.makedirs("data/hallurag_eval_v2", exist_ok=True)

entries = []
seen = set()
eid = 0

# SOURCE 1: SciQ — real science passages (700 questions)
# SciQ has REAL supporting passages written by domain experts
print("Loading SciQ...")
sciq = load_dataset("allenai/sciq", split="train")
for item in sciq:
    if len(entries) >= 700: break
    q = item["question"].strip()
    a = item["correct_answer"].strip()
    p = item["support"].strip()
    if not p or len(p.split()) < 30 or q in seen: continue
    seen.add(q)
    entries.append({
        "id": f"sciq_{eid:05d}",
        "question": q,
        "ground_truth": a,
        "supporting_passage": p,
        "passage_id": f"sciq_{eid:05d}",
        "topic": "science",
        "subset": "general_qa",
        "source": "sciq",
        "adversarial_passage": None
    })
    eid += 1
print(f"SciQ: {len(entries)} questions")

# SOURCE 2: SQuAD CS/AI filtered — real Wikipedia passages (300 questions)
AI_KW = ["machine learning","neural","algorithm","computer","software",
         "data","programming","artificial","robot","digital","processor",
         "network","binary","logic","computation","information","internet"]
print("Loading SQuAD CS filter...")
squad = load_dataset("rajpurkar/squad", split="train")
for item in squad:
    if len(entries) >= 1000: break
    q = item["question"].strip()
    a = item["answers"]["text"][0].strip() if item["answers"]["text"] else ""
    p = item["context"].strip()
    if not a or not p or q in seen: continue
    if not any(k in p.lower() for k in AI_KW): continue
    if len(p.split()) < 50: continue
    seen.add(q)
    entries.append({
        "id": f"squad_{eid:05d}",
        "question": q,
        "ground_truth": a,
        "supporting_passage": p,
        "passage_id": f"squad_{eid:05d}",
        "topic": "cs_ai",
        "subset": "general_qa",
        "source": "squad_cs",
        "adversarial_passage": None
    })
    eid += 1
print(f"Total: {len(entries)} questions")

random.shuffle(entries)
final = entries[:1000]
json.dump(final, open("data/hallurag_eval_v2/full_dataset.json","w",
          encoding="utf-8"), ensure_ascii=False, indent=2)
print(f"Saved {len(final)} questions with REAL passages")
sources = {}
for e in final:
    sources[e["source"]] = sources.get(e["source"],0)+1
for s,c in sources.items():
    print(f"  {s}: {c}")
