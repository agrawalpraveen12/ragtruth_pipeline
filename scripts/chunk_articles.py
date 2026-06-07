"""
Phase 2 — Step 2
chunk_articles.py
Splits each Wikipedia article into 200-word passages.
Saves to data/processed/chunks.json
"""

import os
import json
from tqdm import tqdm

def chunk_text(text, chunk_size=200, overlap=20):
    """Split text into chunks of ~chunk_size words with small overlap."""
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start += chunk_size - overlap
    return chunks

def chunk_articles(
    input_path="data/raw/wikipedia_articles.json",
    output_dir="data/processed"
):
    os.makedirs(output_dir, exist_ok=True)

    with open(input_path, "r", encoding="utf-8") as f:
        articles = json.load(f)

    all_chunks = []
    chunk_id = 0

    print(f"\nChunking {len(articles)} articles into 200-word passages...\n")

    for topic, article in tqdm(articles.items()):
        text = article["text"]
        chunks = chunk_text(text, chunk_size=200, overlap=20)

        for i, chunk in enumerate(chunks):
            all_chunks.append({
                "chunk_id": f"chunk_{chunk_id:05d}",
                "topic": topic,
                "article_title": article["title"],
                "chunk_index": i,
                "text": chunk,
                "word_count": len(chunk.split()),
                "source_url": article["url"]
            })
            chunk_id += 1

    out_path = os.path.join(output_dir, "chunks.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)

    print(f"✅ Total chunks created: {len(all_chunks)}")
    print(f"📁 Saved to: {out_path}\n")
    return all_chunks

if __name__ == "__main__":
    chunk_articles()