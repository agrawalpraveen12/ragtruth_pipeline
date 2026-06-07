"""
Phase 2 — Step 3
generate_qa_pairs.py
Uses Groq (Llama 3.1 8B) to generate Q&A pairs from chunks.
Keeps only questions where the answer appears in the passage.
Targets 400 general QA pairs.
"""

import os
import json
import random
from groq import Groq
from tqdm import tqdm
from dotenv import load_dotenv

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

SYSTEM_PROMPT = """You are a question generator. Given a passage, generate ONE factual question and its short answer.

Rules:
- Question must be answerable ONLY from the passage
- Answer must be 1-3 words or a short phrase found verbatim in the passage
- Do not ask opinion or yes/no questions
- Output ONLY valid JSON: {"question": "...", "answer": "..."}
- No other text, no markdown, no explanation"""

def generate_qa(passage, max_retries=3):
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"Passage:\n{passage}"}
                ],
                max_tokens=100,
                temperature=0.3
            )
            raw = response.choices[0].message.content.strip()
            # Clean JSON if needed
            if raw.startswith("```"):
                raw = raw.split("```")[1].replace("json", "").strip()
            data = json.loads(raw)
            # Verify answer appears in passage
            if data.get("answer", "").lower() in passage.lower():
                return data
        except Exception:
            pass
    return None

def generate_general_qa(
    chunks_path="data/processed/chunks.json",
    output_dir="data/hallurag_eval",
    target=400
):
    os.makedirs(output_dir, exist_ok=True)

    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    # Filter: only chunks with enough content
    good_chunks = [c for c in chunks if c["word_count"] >= 100]
    random.shuffle(good_chunks)

    qa_pairs = []
    seen_questions = set()
    entry_id = 0

    print(f"\nGenerating {target} general QA pairs from {len(good_chunks)} chunks...\n")

    for chunk in tqdm(good_chunks):
        if len(qa_pairs) >= target:
            break

        result = generate_qa(chunk["text"])
        if not result:
            continue

        q = result["question"].strip()
        a = result["answer"].strip()

        if q in seen_questions or len(a) < 2:
            continue

        seen_questions.add(q)
        qa_pairs.append({
            "id": f"gen_{entry_id:04d}",
            "question": q,
            "ground_truth": a,
            "supporting_passage": chunk["text"],
            "passage_id": chunk["chunk_id"],
            "topic": chunk["topic"],
            "subset": "general_qa",
            "adversarial_passage": None
        })
        entry_id += 1

    out_path = os.path.join(output_dir, "general_qa.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(qa_pairs, f, ensure_ascii=False, indent=2)

    print(f"\n✅ Generated: {len(qa_pairs)} general QA pairs")
    print(f"📁 Saved to: {out_path}\n")
    return qa_pairs

if __name__ == "__main__":
    generate_general_qa()