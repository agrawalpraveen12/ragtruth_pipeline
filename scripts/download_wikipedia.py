"""
Phase 2 — Step 1
download_wikipedia.py
Downloads Wikipedia articles for 50 topics and saves to data/raw/
"""

import os
import json
import time
import wikipediaapi
from tqdm import tqdm

# 50 diverse topics
TOPICS = [
    # Science
    "Photosynthesis", "DNA", "Black hole", "Vaccination", "Quantum mechanics",
    "Evolution", "Newton's laws of motion", "Periodic table", "Gravity", "Atom",
    # History
    "World War II", "French Revolution", "Ancient Rome", "Silk Road", "Cold War",
    "Industrial Revolution", "Alexander the Great", "Ottoman Empire", "Moon landing", "Renaissance",
    # Geography
    "Amazon rainforest", "Sahara Desert", "Mount Everest", "Great Barrier Reef", "Nile",
    "Himalayas", "Pacific Ocean", "Sahel", "Andes", "Gobi Desert",
    # Technology
    "Artificial intelligence", "Internet", "Blockchain", "Solar panel", "Electric vehicle",
    "CRISPR", "Satellite", "Nuclear reactor", "Telescope", "Computer",
    # Art & Culture
    "Shakespeare", "Leonardo da Vinci", "Beethoven", "Taj Mahal", "Olympics",
    "Buddhism", "Islam", "Ancient Egypt", "Jazz", "Photography"
]

def download_articles(output_dir="data/raw"):
    os.makedirs(output_dir, exist_ok=True)

    wiki = wikipediaapi.Wikipedia(
        language="en",
        user_agent="HalluRAG/1.0 (research pipeline)"
    )

    results = {}
    failed = []

    print(f"\nDownloading {len(TOPICS)} Wikipedia articles...\n")

    for topic in tqdm(TOPICS):
        try:
            page = wiki.page(topic)
            if page.exists():
                results[topic] = {
                    "title": page.title,
                    "text": page.text[:8000],   # first 8000 chars is enough
                    "url": page.fullurl
                }
            else:
                print(f"  ⚠️  Page not found: {topic}")
                failed.append(topic)
            time.sleep(0.3)   # be polite to Wikipedia
        except Exception as e:
            print(f"  ❌ Error on {topic}: {e}")
            failed.append(topic)

    # Save
    out_path = os.path.join(output_dir, "wikipedia_articles.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\n✅ Downloaded: {len(results)} articles")
    if failed:
        print(f"⚠️  Failed: {failed}")
    print(f"📁 Saved to: {out_path}\n")
    return results

if __name__ == "__main__":
    download_articles()