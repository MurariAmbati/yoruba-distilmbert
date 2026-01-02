"""
Download Yoruba subset of C4 dataset from allenai/c4

Dataset: allenai/c4
Language: yo (Yoruba)
License: ODC-BY
Fields: text, url, timestamp
"""

from datasets import load_dataset
import os

# Create output directory
output_dir = "data/yoruba_c4"
os.makedirs(output_dir, exist_ok=True)

print("Loading Yoruba (yo) subset of C4...")
print("This may take a while depending on your connection speed.\n")

# Load Yoruba subset - this downloads the data
# The 'yo' config loads from multilingual/c4-yo.*.json.gz
yo_dataset = load_dataset("allenai/c4", "yo")

print(f"\nDataset loaded successfully!")
print(f"Train split: {len(yo_dataset['train'])} examples")
print(f"Validation split: {len(yo_dataset['validation'])} examples")

# Show sample
print("\n--- Sample from train split ---")
sample = yo_dataset['train'][0]
print(f"URL: {sample['url']}")
print(f"Timestamp: {sample['timestamp']}")
print(f"Text (first 500 chars): {sample['text'][:500]}...")

# Save to disk in Arrow format (efficient for later use)
print(f"\nSaving dataset to {output_dir}/...")
yo_dataset.save_to_disk(output_dir)
print("Done! Dataset saved.")

# Optionally export to JSON Lines for inspection
print("\nExporting first 1000 examples to JSONL for inspection...")
yo_dataset['train'].select(range(min(1000, len(yo_dataset['train'])))).to_json(
    f"{output_dir}/train_sample.jsonl"
)
print(f"Sample saved to {output_dir}/train_sample.jsonl")
