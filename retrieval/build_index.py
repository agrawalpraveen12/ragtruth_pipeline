import json
import os
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

DATASET_PATH = 'data/hallurag_eval_v2/full_dataset.json'
INDEX_DIR = 'retrieval/index'
INDEX_PATH = os.path.join(INDEX_DIR, 'faiss.index')
STORE_PATH = os.path.join(INDEX_DIR, 'passage_store.json')
MODEL_NAME = 'all-MiniLM-L6-v2'

def main():
    os.makedirs(INDEX_DIR, exist_ok=True)

    print(f'Loading dataset from {DATASET_PATH}...')
    with open(DATASET_PATH, encoding='utf-8') as f:
        dataset = json.load(f)
    print(f'Loaded {len(dataset)} entries.')

    # Deduplicate passages by passage_id
    seen = {}
    for entry in dataset:
        pid = entry['passage_id']
        if pid not in seen:
            seen[pid] = {
                'passage_id': pid,
                'text': entry['supporting_passage'],
                'topic': entry.get('topic', ''),
                'subset': entry.get('subset', ''),
            }
    passages = list(seen.values())
    print(f'Unique passages to index: {len(passages)}')

    print(f'Loading embedding model: {MODEL_NAME}...')
    model = SentenceTransformer(MODEL_NAME)

    texts = [p['text'] for p in passages]
    print('Encoding passages...')
    embeddings = model.encode(texts, batch_size=64, show_progress_bar=True, convert_to_numpy=True)
    embeddings = embeddings.astype(np.float32)
    faiss.normalize_L2(embeddings)

    dim = embeddings.shape[1]
    print(f'Building FAISS index (dim={dim}, passages={len(passages)})...')
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    faiss.write_index(index, INDEX_PATH)
    print(f'Saved FAISS index -> {INDEX_PATH}')

    with open(STORE_PATH, 'w', encoding='utf-8') as f:
        json.dump(passages, f, ensure_ascii=False, indent=2)
    print(f'Saved passage store -> {STORE_PATH}')
    print(f'\nDone. Index contains {index.ntotal} vectors.')

if __name__ == '__main__':
    main()
