#!/usr/bin/env python3
"""
01_build_mlm_corpus.py

Build a deterministic MLM corpus from allenai/c4 Yoruba subset.
- Minimal cleaning (length filter, Unicode normalization)
- Deterministic train/dev split using SHA1 hash
- Outputs manifest for reproducibility verification

Usage:
    python scripts/01_build_mlm_corpus.py
"""

import os
import sys
import json
import hashlib
import unicodedata
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Configuration
SEED = 42
MIN_TEXT_LENGTH = 200  # Characters
DEV_PERCENT = 1  # 1% for dev set (hash % 100 == 0)
INPUT_DIR = PROJECT_ROOT / "data" / "yoruba_c4"
OUTPUT_DIR = PROJECT_ROOT / "data"

def compute_hash(text: str) -> str:
    """Compute SHA1 hash of text for deterministic splitting."""
    return hashlib.sha1(text.encode('utf-8')).hexdigest()

def hash_to_split(hash_str: str) -> str:
    """Deterministically assign to train/dev based on hash."""
    # Convert first 8 hex chars to int, mod 100
    hash_int = int(hash_str[:8], 16)
    if hash_int % 100 == 0:
        return "dev"
    return "train"

def clean_text(text: str) -> str:
    """Minimal deterministic cleaning."""
    # Strip whitespace
    text = text.strip()
    # Unicode NFKC normalization
    text = unicodedata.normalize('NFKC', text)
    return text

def load_c4_data(input_dir: Path):
    """Load C4 Yoruba data from saved Arrow format or JSONL."""
    from datasets import load_from_disk
    
    print(f"Loading C4 Yoruba data from {input_dir}...")
    
    try:
        # Try loading from Arrow format (saved by datasets library)
        ds = load_from_disk(str(input_dir))
        print(f"Loaded dataset with splits: {list(ds.keys())}")
        
        # Combine train and validation if both exist
        all_examples = []
        for split_name in ds.keys():
            print(f"  Processing {split_name}: {len(ds[split_name])} examples")
            for example in ds[split_name]:
                all_examples.append({
                    'text': example['text'],
                    'url': example.get('url', ''),
                    'timestamp': example.get('timestamp', '')
                })
        return all_examples
    except Exception as e:
        print(f"Could not load from disk format: {e}")
        
        # Fall back to JSONL
        jsonl_file = input_dir / "train_sample.jsonl"
        if jsonl_file.exists():
            print(f"Loading from {jsonl_file}...")
            examples = []
            with open(jsonl_file, 'r', encoding='utf-8') as f:
                for line in f:
                    examples.append(json.loads(line))
            return examples
        
        raise ValueError(f"No valid data found in {input_dir}")

def main():
    print("=" * 60)
    print("Building MLM Corpus from C4 Yoruba")
    print("=" * 60)
    
    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Load data
    examples = load_c4_data(INPUT_DIR)
    print(f"\nTotal examples loaded: {len(examples)}")
    
    # Process and split
    train_examples = []
    dev_examples = []
    manifest_entries = []
    
    stats = {
        'total': len(examples),
        'filtered_short': 0,
        'filtered_empty': 0,
        'kept': 0
    }
    
    seen_hashes = set()  # For deduplication
    
    print("\nProcessing examples...")
    for i, example in enumerate(examples):
        if i % 10000 == 0:
            print(f"  Processed {i}/{len(examples)}...")
        
        text = example.get('text', '')
        url = example.get('url', '')
        
        # Clean text
        text = clean_text(text)
        
        # Filter empty
        if not text:
            stats['filtered_empty'] += 1
            continue
        
        # Filter short texts
        if len(text) < MIN_TEXT_LENGTH:
            stats['filtered_short'] += 1
            continue
        
        # Compute hash (prefer URL for determinism, fall back to text)
        if url:
            doc_hash = compute_hash(url)
        else:
            doc_hash = compute_hash(text)
        
        # Deduplicate by hash
        if doc_hash in seen_hashes:
            continue
        seen_hashes.add(doc_hash)
        
        # Deterministic split assignment
        split = hash_to_split(doc_hash)
        
        output_example = {
            'text': text,
            'hash': doc_hash
        }
        
        if split == 'dev':
            dev_examples.append(output_example)
        else:
            train_examples.append(output_example)
        
        manifest_entries.append(f"{doc_hash}\t{split}")
        stats['kept'] += 1
    
    # Print statistics
    print("\n" + "=" * 60)
    print("Statistics:")
    print(f"  Total input:        {stats['total']}")
    print(f"  Filtered (empty):   {stats['filtered_empty']}")
    print(f"  Filtered (short):   {stats['filtered_short']}")
    print(f"  After dedup:        {stats['kept']}")
    print(f"  Train examples:     {len(train_examples)}")
    print(f"  Dev examples:       {len(dev_examples)}")
    print("=" * 60)
    
    # Save train set
    train_file = OUTPUT_DIR / "mlm_train.jsonl"
    print(f"\nSaving train set to {train_file}...")
    with open(train_file, 'w', encoding='utf-8') as f:
        for example in train_examples:
            f.write(json.dumps(example, ensure_ascii=False) + '\n')
    
    # Save dev set
    dev_file = OUTPUT_DIR / "mlm_dev.jsonl"
    print(f"Saving dev set to {dev_file}...")
    with open(dev_file, 'w', encoding='utf-8') as f:
        for example in dev_examples:
            f.write(json.dumps(example, ensure_ascii=False) + '\n')
    
    # Save manifest (for reproducibility verification)
    manifest_file = OUTPUT_DIR / "manifest_train.txt"
    print(f"Saving manifest to {manifest_file}...")
    with open(manifest_file, 'w', encoding='utf-8') as f:
        f.write("# MLM Corpus Manifest\n")
        f.write(f"# Generated with SEED={SEED}, MIN_LENGTH={MIN_TEXT_LENGTH}\n")
        f.write(f"# Train: {len(train_examples)}, Dev: {len(dev_examples)}\n")
        f.write("# hash\\tsplit\n")
        for entry in sorted(manifest_entries):
            f.write(entry + '\n')
    
    # Save statistics
    stats_file = OUTPUT_DIR / "mlm_stats.json"
    final_stats = {
        'seed': SEED,
        'min_text_length': MIN_TEXT_LENGTH,
        'dev_percent': DEV_PERCENT,
        'total_input': stats['total'],
        'filtered_empty': stats['filtered_empty'],
        'filtered_short': stats['filtered_short'],
        'after_dedup': stats['kept'],
        'train_examples': len(train_examples),
        'dev_examples': len(dev_examples)
    }
    with open(stats_file, 'w') as f:
        json.dump(final_stats, f, indent=2)
    
    print("\nDone!")
    print(f"  Train: {train_file}")
    print(f"  Dev:   {dev_file}")
    print(f"  Manifest: {manifest_file}")
    print(f"  Stats: {stats_file}")

if __name__ == "__main__":
    main()
