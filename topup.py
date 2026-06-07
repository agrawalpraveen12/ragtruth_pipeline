import json
from datasets import load_dataset

with open('data/hallurag_eval/full_dataset.json', encoding='utf-8') as f:
    existing = json.load(f)

needed = 1000 - len(existing)
print(f'Current: {len(existing)} questions. Topping up {needed} from SQuAD...')

squad = load_dataset('squad', split='train')
existing_qs = set(d['question'] for d in existing)
new_entries = []
entry_id = len(existing)

for item in squad:
    if len(new_entries) >= needed:
        break
    q = item['question'].strip()
    if q in existing_qs:
        continue
    pid = item['id']
    new_entries.append({
        'id': 'gen_' + str(entry_id).zfill(4),
        'question': q,
        'ground_truth': item['answers']['text'][0].strip(),
        'supporting_passage': item['context'].strip(),
        'passage_id': 'squad_' + pid,
        'topic': item['title'],
        'subset': 'general_qa',
        'adversarial_passage': None
    })
    entry_id += 1

combined = existing + new_entries

with open('data/hallurag_eval/full_dataset.json', 'w', encoding='utf-8') as f:
    json.dump(combined, f, ensure_ascii=False, indent=2)

print('Done. Total:', len(combined), 'questions')
