from datasets import load_dataset
import json,os,random
os.makedirs("data/hallurag_eval_v2",exist_ok=True)
entries=[];seen=set();eid=0
AI_KW=["machine learning","neural network","deep learning","artificial intelligence","algorithm","statistics","computer science","data science","probability","regression","classification","programming","database","linear algebra","calculus","python","transformer","optimization"]
print("Loading SQuAD...")
for item in load_dataset("rajpurkar/squad",split="train"):
    if len(entries)>=700: break
    q=item["question"].strip();a=item["answers"]["text"][0].strip() if item["answers"]["text"] else ""
    if not a or q in seen: continue
    if not any(k in item["context"].lower() for k in AI_KW): continue
    seen.add(q)
    entries.append({"id":f"aids_{eid:05d}","question":q,"ground_truth":a,"supporting_passage":item["context"].strip(),"passage_id":f"sq_{eid:05d}","topic":"ai_ds","subset":"general_qa","adversarial_passage":None})
    eid+=1
print(f"SQuAD AI/DS: {len(entries)}")
for sub in ["machine_learning","college_computer_science","college_mathematics","college_statistics"]:
    if len(entries)>=1000: break
    try:
        for item in load_dataset("cais/mmlu",sub,split="test"):
            if len(entries)>=1000: break
            q=item["question"].strip();ch=item.get("choices",[]);ai=item.get("answer",0)
            if not ch or ai>=len(ch) or q in seen: continue
            ans=ch[ai].strip();seen.add(q)
            entries.append({"id":f"aids_{eid:05d}","question":q,"ground_truth":ans,"supporting_passage":f"In machine learning and data science: {q.rstrip('?')} — {ans}. This is a fundamental concept in {sub.replace('_',' ')}.","passage_id":f"mmlu_{sub}_{eid:05d}","topic":sub,"subset":"general_qa","adversarial_passage":None})
            eid+=1
        print(f"MMLU {sub}: total now {len(entries)}")
    except Exception as e: print(f"Skip {sub}: {e}")
random.shuffle(entries)
final=entries[:1000]
json.dump(final,open("data/hallurag_eval_v2/full_dataset.json","w",encoding="utf-8"),ensure_ascii=False,indent=2)
print(f"Saved {len(final)} AI/DS questions")
