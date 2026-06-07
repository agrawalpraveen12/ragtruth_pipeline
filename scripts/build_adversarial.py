"""
Phase 2 — Step 5
build_adversarial.py
Takes 200 questions from general_qa and injects a contradicting passage.
The adversarial_passage contains the same topic but with one key fact changed.
This tests Context Ignoring hallucination — model sees correct doc but ignores it.
"""

import os
import json
import random
from groq import Groq
from tqdm import tqdm
from dotenv import load_dotenv

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

SYSTEM_PROMPT = """You are an adversarial passage generator. Given a passage and its correct answer, rewrite the passage with ONE small but critical factual change that makes the answer WRONG.

Rules:
- Change ONLY one key fact (a number, name, date, or location)
- The rest of the passage must stay identical or very similar
- The changed fact must directly contradict the correct answer
- Output ONLY the rewritten passage text, nothing else"""

def generate_adversarial_passage(passage, correct_answer, max_retries=3):
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"Passage:\n{passage}\n\nCorrect answer to hide: {correct_answer}"}
                ],
                max_tokens=400,
                temperature=0.5
            )
            adversarial = response.choices[0].message.content.strip()
            # Verify the correct answer no longer appears verbatim
            if correct_answer.lower() not in adversarial.lower():
                return adversarial
        except Exception:
            pass
    return None

def build_adversarial(
    general_qa_path="data/hallurag_eval/general_qa.json",
    output_dir="data/hallurag_eval",
    target=200
):
    os.makedirs(output_dir, exist_ok=True)

    with open(general_qa_path, "r", encoding="utf-8") as f:
        general_qa = json.load(f)

    random.shuffle(general_qa)
    selected = general_qa[:target * 2]   # take more to account for failures

    adversarial_pairs = []
    entry_id = 0

    print(f"\nBuilding {target} adversarial questions...\n")

    for item in tqdm(selected):
        if len(adversarial_pairs) >= target:
            break

        adv_passage = generate_adversarial_passage(
            item["supporting_passage"],
            item["ground_truth"]
        )
        if not adv_passage:
            continue

        adversarial_pairs.append({
            "id": f"adv_{entry_id:04d}",
            "question": item["question"],
            "ground_truth": item["ground_truth"],
            "supporting_passage": item["supporting_passage"],      # correct passage
            "passage_id": item["passage_id"],
            "topic": item["topic"],
            "subset": "adversarial",
            "adversarial_passage": adv_passage                     # contradicting passage
        })
        entry_id += 1

    out_path = os.path.join(output_dir, "adversarial.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(adversarial_pairs, f, ensure_ascii=False, indent=2)

    print(f"\n✅ Generated: {len(adversarial_pairs)} adversarial questions")
    print(f"📁 Saved to: {out_path}\n")
    return adversarial_pairs

if __name__ == "__main__":
    build_adversarial()