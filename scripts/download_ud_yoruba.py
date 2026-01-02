#!/usr/bin/env python3
"""
download_ud_yoruba.py

Download UD Yoruba YTB treebank from Universal Dependencies.

Treebank: UD_Yoruba-YTB
License: CC BY-SA 4.0
Source: https://github.com/UniversalDependencies/UD_Yoruba-YTB

NOTE: This is a test-only treebank (317 sentences).
We create train/dev/test splits deterministically for reproducibility.
"""

import os
import json
import hashlib
import requests
from pathlib import Path

SEED = 42

# Output directory
OUTPUT_DIR = Path("data/ud_yoruba_ytb")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# UD Yoruba YTB - only has test file (test-only treebank)
BASE_URL = "https://raw.githubusercontent.com/UniversalDependencies/UD_Yoruba-YTB/master"

FILES = {
    "test": "yo_ytb-ud-test.conllu"  # Only test exists
}

def download_file(url: str, output_path: Path) -> bool:
    """Download a file from URL."""
    print(f"  Downloading {url}...")
    response = requests.get(url)
    if response.status_code == 200:
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(response.text)
        return True
    else:
        print(f"    Failed: {response.status_code}")
        return False

def parse_conllu(filepath: Path) -> list:
    """Parse CoNLL-U file and extract tokens with UPOS tags."""
    try:
        import conllu
    except ImportError:
        print("Installing conllu package...")
        os.system("pip install conllu")
        import conllu
    
    sentences = []
    with open(filepath, 'r', encoding='utf-8') as f:
        data = f.read()
    
    for sentence in conllu.parse(data):
        tokens = []
        upos_tags = []
        
        for token in sentence:
            # Skip multiword tokens (they have ranges like 1-2)
            if isinstance(token['id'], int):
                tokens.append(token['form'])
                upos_tags.append(token['upos'])
        
        if tokens:
            # Add a hash for deterministic splitting
            text = ' '.join(tokens)
            sent_hash = hashlib.sha1(text.encode('utf-8')).hexdigest()
            sentences.append({
                'tokens': tokens,
                'upos_tags': upos_tags,
                'hash': sent_hash
            })
    
    return sentences

def deterministic_split(sentences, train_ratio=0.7, dev_ratio=0.15):
    """
    Split sentences deterministically based on hash.
    train: 70%, dev: 15%, test: 15%
    """
    train, dev, test = [], [], []
    
    for sent in sentences:
        hash_int = int(sent['hash'][:8], 16)
        bucket = hash_int % 100
        
        if bucket < train_ratio * 100:  # 0-69
            train.append(sent)
        elif bucket < (train_ratio + dev_ratio) * 100:  # 70-84
            dev.append(sent)
        else:  # 85-99
            test.append(sent)
    
    return train, dev, test

def main():
    print("=" * 60)
    print("Downloading UD Yoruba YTB Treebank")
    print("=" * 60)
    print("\nNOTE: This is a test-only treebank.")
    print("We will create deterministic train/dev/test splits.\n")
    
    # Download the single CoNLL-U file
    print("Downloading CoNLL-U file...")
    url = f"{BASE_URL}/{FILES['test']}"
    conllu_path = OUTPUT_DIR / FILES['test']
    download_file(url, conllu_path)
    
    # Parse all sentences
    print("\nParsing CoNLL-U file...")
    all_sentences = parse_conllu(conllu_path)
    print(f"Total sentences: {len(all_sentences)}")
    
    # Create deterministic splits
    print("\nCreating deterministic train/dev/test splits...")
    train_sents, dev_sents, test_sents = deterministic_split(all_sentences)
    
    splits = {
        'train': train_sents,
        'dev': dev_sents,
        'test': test_sents
    }
    
    stats = {}
    
    # Save as JSONL (remove hash before saving)
    print("\nSaving splits as JSONL...")
    for split_name, sents in splits.items():
        # Remove hash from output
        clean_sents = [{'tokens': s['tokens'], 'upos_tags': s['upos_tags']} for s in sents]
        
        jsonl_path = OUTPUT_DIR / f"{split_name}.jsonl"
        with open(jsonl_path, 'w', encoding='utf-8') as f:
            for sent in clean_sents:
                f.write(json.dumps(sent, ensure_ascii=False) + '\n')
        
        stats[split_name] = len(sents)
        print(f"  {split_name}: {len(sents)} sentences → {jsonl_path.name}")
    
    # Show statistics
    print("\n" + "=" * 60)
    print("Dataset Statistics:")
    for split, count in stats.items():
        print(f"  {split}: {count} sentences")
    print(f"  Total: {sum(stats.values())} sentences")
    print("=" * 60)
    
    # Show sample
    print("\n--- Sample from train split ---")
    if splits['train']:
        sample = splits['train'][0]
        print(f"Tokens: {sample['tokens']}")
        print(f"UPOS Tags: {sample['upos_tags']}")
    
    # Get unique UPOS tags
    all_tags = set()
    for sents in splits.values():
        for sent in sents:
            all_tags.update(sent['upos_tags'])
    
    print(f"\nUnique UPOS tags: {sorted(all_tags)}")
    
    # Save metadata
    metadata = {
        'source': 'Universal Dependencies',
        'treebank': 'UD_Yoruba-YTB',
        'language': 'Yoruba (yo)',
        'license': 'CC BY-SA 4.0',
        'url': 'https://github.com/UniversalDependencies/UD_Yoruba-YTB',
        'note': 'Test-only treebank. Splits created deterministically using SHA1 hash.',
        'split_ratios': {'train': 0.70, 'dev': 0.15, 'test': 0.15},
        'splits': stats,
        'upos_tags': sorted(all_tags),
        'seed': SEED
    }
    
    with open(OUTPUT_DIR / 'metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"\nMetadata saved to {OUTPUT_DIR / 'metadata.json'}")
    print("\nDone!")

if __name__ == "__main__":
    main()
