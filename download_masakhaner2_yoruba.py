"""
Download Yoruba subset of MasakhaNER2 dataset directly from GitHub

Dataset: masakhane/masakhaner2
Language: yor (Yoruba)
Task: Named Entity Recognition (NER)
"""

import os
import json
import requests

# Create output directory
output_dir = "data/masakhaner2_yoruba"
os.makedirs(output_dir, exist_ok=True)

# MasakhaNER2 data is hosted on GitHub
base_url = "https://raw.githubusercontent.com/masakhane-io/masakhane-ner/main/MasakhaNER2.0/data/yor"

splits = ["train", "dev", "test"]

def parse_conll(text):
    """Parse CoNLL format data into tokens and NER tags"""
    sentences = []
    current_tokens = []
    current_tags = []
    
    for line in text.strip().split('\n'):
        line = line.strip()
        if line == '':
            if current_tokens:
                sentences.append({
                    'tokens': current_tokens,
                    'ner_tags': current_tags
                })
                current_tokens = []
                current_tags = []
        else:
            parts = line.split()
            if len(parts) >= 2:
                current_tokens.append(parts[0])
                current_tags.append(parts[-1])
    
    # Don't forget the last sentence
    if current_tokens:
        sentences.append({
            'tokens': current_tokens,
            'ner_tags': current_tags
        })
    
    return sentences

print("Downloading MasakhaNER2 Yoruba (yor) data...")

all_data = {}
for split in splits:
    url = f"{base_url}/{split}.txt"
    print(f"  Downloading {split}...")
    
    response = requests.get(url)
    if response.status_code == 200:
        sentences = parse_conll(response.text)
        all_data[split] = sentences
        print(f"    Found {len(sentences)} sentences")
    else:
        print(f"    Failed to download {split}: {response.status_code}")

# Save as JSONL
print(f"\nSaving to {output_dir}/...")
for split, sentences in all_data.items():
    output_file = f"{output_dir}/{split}.jsonl"
    with open(output_file, 'w', encoding='utf-8') as f:
        for sent in sentences:
            f.write(json.dumps(sent, ensure_ascii=False) + '\n')
    print(f"  Saved {output_file} ({len(sentences)} examples)")

# Show sample
print("\n--- Sample from train split ---")
if 'train' in all_data and all_data['train']:
    sample = all_data['train'][0]
    print(f"Tokens: {sample['tokens']}")
    print(f"NER Tags: {sample['ner_tags']}")

# Get unique NER tags
all_tags = set()
for split_data in all_data.values():
    for sent in split_data:
        all_tags.update(sent['ner_tags'])
print(f"\nUnique NER tags: {sorted(all_tags)}")

print("\nDone!")
