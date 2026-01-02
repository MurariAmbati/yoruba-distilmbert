# Data & Model Manifest

This document provides full reproducibility information for the Yoruba-specialized DistilmBERT project.

## Research Question

**Does a small amount of Yoruba-only continued MLM pretraining improve token-level performance (NER + POS) compared to vanilla DistilmBERT?**

## Datasets

### 1. Continued Pretraining Text

| Property | Value |
|----------|-------|
| Dataset | `allenai/c4` |
| Config/Subset | `yo` (Yoruba) |
| HuggingFace URL | https://huggingface.co/datasets/allenai/c4 |
| License | **ODC-BY** (Open Data Commons Attribution License) |
| Fields Used | `text`, `url` (for deterministic splitting) |
| Cleaning | Unicode NFKC normalization, min 200 chars, SHA1 deduplication |

### 2. NER Evaluation

| Property | Value |
|----------|-------|
| Dataset | `masakhane/masakhaner2` |
| Config | `yor` (Yorùbá) |
| HuggingFace URL | https://huggingface.co/datasets/masakhane/masakhaner2 |
| Task | Named Entity Recognition (NER) |
| Entity Types | PER, ORG, LOC, DATE |
| Tagging Scheme | BIO |

**⚠️ Licensing Note (Important for Reproducibility):**
- Dataset metadata shows: **AFL-3.0** (Academic Free License 3.0)
- Dataset card states: **CC 4.0 Non-Commercial**
- **Recommendation:** Quote both licenses in publications; avoid redistributing data files without verification.

### 3. POS/Morphology Evaluation

| Property | Value |
|----------|-------|
| Treebank | UD Yoruba YTB |
| Code | `yo` |
| Repository | https://github.com/UniversalDependencies/UD_Yoruba-YTB |
| License | **CC BY-SA 4.0** |
| Task | Universal POS tagging (UPOS) |
| Genre | Bible, Wikipedia |

**Note:** This is a test-only treebank (317 sentences). We create deterministic train/dev/test splits (70/15/15) using SHA1 hashing for reproducibility.

**Citation:**
```bibtex
@inproceedings{ishola-zeman-2020-yoruba,
    title = "{Y}or{\`u}b{\'a} Dependency Treebank ({YTB})",
    author = "Ishola, Ol{\'a}j{\'i}d{\'e} and Zeman, Daniel",
    booktitle = "Proceedings of LREC 2020",
    year = "2020",
    pages = "5178--5186"
}
```

## Model

| Property | Value |
|----------|-------|
| Base Model | `distilbert/distilbert-base-multilingual-cased` |
| HuggingFace URL | https://huggingface.co/distilbert/distilbert-base-multilingual-cased |
| Architecture | 6 layers, 134M parameters |
| License | **Apache 2.0** |
| Tokenizer | WordPiece (shared multilingual vocabulary) |

## Output Checkpoints

| Checkpoint | Description |
|------------|-------------|
| `checkpoints/distilmbert-yo-mlm/` | Backbone after Yoruba MLM pretraining |
| `checkpoints/distilmbert-yo-mlm-ner/` | NER head fine-tuned from adapted backbone |
| `checkpoints/distilmbert-yo-mlm-upos/` | UPOS head fine-tuned from adapted backbone |
| `checkpoints/distilmbert-baseline-ner/` | NER head from vanilla DistilmBERT (baseline) |
| `checkpoints/distilmbert-baseline-upos/` | UPOS head from vanilla DistilmBERT (baseline) |

## Reproducibility Information

### Environment

- Python: 3.10+
- Key packages: See `requirements.txt`
- Random seed: 42 (all experiments)

### Hardware

Report in paper:
- GPU model and memory
- Training time for MLM
- Training time for fine-tuning

### Determinism

- All splits use SHA1 hashing for deterministic assignment
- `SEED=42` used throughout
- Manifest files provided for verification:
  - `data/manifest_train.txt` - MLM corpus document hashes
  - `data/ud_yoruba_ytb/metadata.json` - UPOS split info

## License Summary

| Component | License |
|-----------|---------|
| C4 Yoruba text | ODC-BY |
| MasakhaNER2 | AFL-3.0 / CC 4.0-NC (ambiguous) |
| UD Yoruba YTB | CC BY-SA 4.0 |
| DistilmBERT | Apache 2.0 |
| This code | MIT (recommended) |

## Ethical Considerations

1. **Domain Bias:** MasakhaNER2 is news-domain; UD Yoruba includes Bible and Wikipedia text. Results may not generalize to other domains.

2. **Data Quality:** C4 is web-derived using automated language detection (CLD3). Some non-Yoruba text may be included.

3. **Low-Resource Language:** Yoruba is a low-resource language. Model performance should be interpreted with appropriate caveats.

4. **Licensing Ambiguity:** The MasakhaNER2 licensing inconsistency should be noted in publications.

## Citation

If you use this work, please cite:

```bibtex
@misc{yoruba-distilmbert,
    title = {Yoruba-specialized DistilmBERT: Continued MLM Pretraining for Low-Resource NLP},
    author = {Your Name},
    year = {2026},
    url = {https://github.com/your-repo}
}
```
