# Yoruba-specialized DistilmBERT

A minimal, reproducible pipeline for adapting DistilmBERT to Yoruba through continued masked language modeling (MLM) pretraining, with evaluation on NER and POS tagging.

## Research Question

> Does a small amount of Yoruba-only continued MLM pretraining improve token-level performance (NER + POS) compared to vanilla DistilmBERT?

## Quick Start

```bash
# Setup environment
make setup

# Run full reproducible pipeline
make reproduce
```

Or step by step:

```bash
# 1. Setup
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Prepare data
python download_yoruba_c4.py          # C4 Yoruba
python download_masakhaner2_yoruba.py # MasakhaNER2
python scripts/download_ud_yoruba.py  # UD Yoruba YTB
python scripts/01_build_mlm_corpus.py # Build MLM corpus

# 3. Train
python scripts/02_run_mlm.py          # MLM pretraining
python scripts/03_finetune_ner.py     # NER fine-tuning
python scripts/04_finetune_upos.py    # UPOS fine-tuning

# 4. Results
python scripts/05_collect_results.py  # Collect results
```

## Project Structure

```
eacl/
├── configs/
│   ├── mlm.yaml          # MLM pretraining config
│   ├── ner.yaml          # NER fine-tuning config
│   └── upos.yaml         # UPOS fine-tuning config
├── scripts/
│   ├── 01_build_mlm_corpus.py
│   ├── 02_run_mlm.py
│   ├── 03_finetune_ner.py
│   ├── 04_finetune_upos.py
│   ├── 05_collect_results.py
│   └── download_ud_yoruba.py
├── data/
│   ├── yoruba_c4/        # C4 Yoruba raw data
│   ├── masakhaner2_yoruba/
│   ├── ud_yoruba_ytb/
│   ├── mlm_train.jsonl   # Processed MLM train
│   └── mlm_dev.jsonl     # Processed MLM dev
├── checkpoints/
│   ├── distilmbert-yo-mlm/      # Adapted backbone
│   ├── distilmbert-yo-mlm-ner/  # NER head (adapted)
│   ├── distilmbert-yo-mlm-upos/ # UPOS head (adapted)
│   ├── distilmbert-baseline-ner/
│   └── distilmbert-baseline-upos/
├── results/
│   ├── results.csv
│   ├── ner_test.json
│   └── upos_test.json
├── download_yoruba_c4.py
├── download_masakhaner2_yoruba.py
├── requirements.txt
├── Makefile
├── MANIFEST.md           # Full reproducibility info
└── README.md
```

## Datasets

| Dataset | Task | License | Source |
|---------|------|---------|--------|
| allenai/c4 (yo) | MLM Pretraining | ODC-BY | [HuggingFace](https://huggingface.co/datasets/allenai/c4) |
| masakhane/masakhaner2 (yor) | NER | AFL-3.0* | [HuggingFace](https://huggingface.co/datasets/masakhane/masakhaner2) |
| UD Yoruba YTB | POS Tagging | CC BY-SA 4.0 | [Universal Dependencies](https://github.com/UniversalDependencies/UD_Yoruba-YTB) |

*Note: MasakhaNER2 has licensing ambiguity (metadata: AFL-3.0, card: CC 4.0-NC). See MANIFEST.md.

## Model

- **Base:** `distilbert/distilbert-base-multilingual-cased` (6 layers, 134M params)
- **License:** Apache 2.0
- **Adaptation:** Continued MLM on Yoruba C4 text

## Results

| Model | MLM Dev Loss ↓ | NER F1 ↑ | UPOS Acc ↑ |
|-------|----------------|----------|------------|
| DistilmBERT (no MLM) | - | x | y |
| DistilmBERT + Yoruba MLM | a | b | c |

(Results populated after running `make reproduce`)

## Reproducibility

- **Seed:** 42 (all experiments)
- **Deterministic splits:** SHA1 hash-based
- **Manifest:** `data/manifest_train.txt` contains document hashes
- **Configs:** `configs/` contains all hyperparameters

See [MANIFEST.md](MANIFEST.md) for complete reproducibility information.

## Citation

```bibtex
@misc{yoruba-distilmbert-2026,
    title = {Yoruba-specialized DistilmBERT},
    author = {Your Name},
    year = {2026}
}
```

## License

Code: MIT  
See MANIFEST.md for dataset and model licenses.
