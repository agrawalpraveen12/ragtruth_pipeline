"""
Phase 2 — Step 4
build_multihop.py
Builds 300 multi-hop questions requiring 2 passages to answer.
Uses Groq to generate bridge questions between 2 chunks from the same topic.
"""

import os
import json
import random
from groq import Groq
from tqdm import tqdm
from dotenv import load_dotenv

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

SYSTEM_PROMPT = """You are a multi-hop question generator. Given TWO passages from the same topic, generate ONE question that requires BOTH passages to answer.

Rules:
- The question cannot be answered from either passage alone
- Answer must be derivable by connecting facts from both passages
- Answer should be a short phrase (1-5 words)
- Output ONLY valid JSON: {"question": "...", "answer": "...", "reasoning": "passage1 says X, passage2 says Y, therefore Z"}
- No other text"""

def generate_multihop(passage1, passage2, max_retries=3):
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"Passage 1:\n{passage1}\n\nPassage 2:\n{passage2}"}
                ],
                max_tokens=200,
                temperature=0.4
            )
            raw = response.choices[0].message.content.strip()
            if raw.startswith("```"):
                raw = raw.split("```")[1].replace("json", "").strip()
            data = json.loads(raw)
            if data.get("question") and data.get("answer"):
                return data
        except Exception:
            pass
    return None

def build_multihop(
    chunks_path="data/processed/chunks.json",
    output_dir="data/hallurag_eval",
    target=300
):
    os.makedirs(output_dir, exist_ok=True)

    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    # Group chunks by topic
    by_topic = {}
    for chunk in chunks:
        t = chunk["topic"]
        if t not in by_topic:
            by_topic[t] = []
        by_topic[t].append(chunk)

    # Only topics with 2+ chunks
    multi_topics = {t: cs for t, cs in by_topic.items() if len(cs) >= 2}

    qa_pairs = []
    entry_id = 0

    print(f"\nBuilding {target} multi-hop questions from {len(multi_topics)} topics...\n")

    topics_list = list(multi_topics.keys())
    random.shuffle(topics_list)

    for topic in tqdm(topics_list):
        if len(qa_pairs) >= target:
            break

        chunks_for_topic = multi_topics[topic]
        random.shuffle(chunks_for_topic)

        for i in range(len(chunks_for_topic) - 1):
            if len(qa_pairs) >= target:
                break

            p1 = chunks_for_topic[i]
            p2 = chunks_for_topic[i + 1]

            result = generate_multihop(p1["text"], p2["text"])
            if not result:
                continue

            qa_pairs.append({
                "id": f"mhop_{entry_id:04d}",
                "question": result["question"].strip(),
                "ground_truth": result["answer"].strip(),
                "supporting_passage": p1["text"],
                "supporting_passage_2": p2["text"],
                "passage_id": p1["chunk_id"],
                "passage_id_2": p2["chunk_id"],
                "topic": topic,
                "subset": "multihop",
                "reasoning": result.get("reasoning", ""),
                "adversarial_passage": None
            })
            entry_id += 1

    out_path = os.path.join(output_dir, "multihop.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(qa_pairs, f, ensure_ascii=False, indent=2)

    print(f"\n✅ Generated: {len(qa_pairs)} multi-hop questions")
    print(f"📁 Saved to: {out_path}\n")
    return qa_pairs

if __name__ == "__main__":
    build_multihop()