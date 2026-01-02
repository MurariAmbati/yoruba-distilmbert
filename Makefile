# Yoruba-specialized DistilmBERT
# Makefile for reproducible experiments

PYTHON = .venv/bin/python
SEED = 42

.PHONY: all setup data mlm ner upos results clean help

# Default target
all: help

help:
	@echo "Yoruba DistilmBERT - Reproducible Pipeline"
	@echo ""
	@echo "Usage: make <target>"
	@echo ""
	@echo "Setup:"
	@echo "  setup          Create virtual environment and install dependencies"
	@echo ""
	@echo "Data:"
	@echo "  data           Download and prepare all datasets"
	@echo "  data-c4        Download C4 Yoruba subset"
	@echo "  data-ner       Download MasakhaNER2 Yoruba"
	@echo "  data-upos      Download UD Yoruba YTB"
	@echo "  mlm-corpus     Build MLM corpus from C4"
	@echo ""
	@echo "Training:"
	@echo "  mlm            Run continued MLM pretraining"
	@echo "  ner            Fine-tune on NER (both baseline and adapted)"
	@echo "  ner-baseline   Fine-tune baseline on NER"
	@echo "  upos           Fine-tune on UPOS (both baseline and adapted)"
	@echo "  upos-baseline  Fine-tune baseline on UPOS"
	@echo ""
	@echo "Results:"
	@echo "  results        Collect and format all results"
	@echo ""
	@echo "Full Pipeline:"
	@echo "  reproduce      Run full reproducible pipeline"
	@echo ""
	@echo "Cleanup:"
	@echo "  clean          Remove generated files"
	@echo "  clean-all      Remove everything including checkpoints"

# ============================================================
# Setup
# ============================================================

setup:
	@echo "Creating virtual environment..."
	python3 -m venv .venv
	@echo "Installing dependencies..."
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install -r requirements.txt
	@echo "Setup complete!"

# ============================================================
# Data Preparation
# ============================================================

data: data-c4 data-ner data-upos mlm-corpus
	@echo "All data prepared!"

data-c4:
	@echo "Downloading C4 Yoruba..."
	$(PYTHON) download_yoruba_c4.py

data-ner:
	@echo "Downloading MasakhaNER2 Yoruba..."
	$(PYTHON) download_masakhaner2_yoruba.py

data-upos:
	@echo "Downloading UD Yoruba YTB..."
	$(PYTHON) scripts/download_ud_yoruba.py

mlm-corpus: data-c4
	@echo "Building MLM corpus..."
	$(PYTHON) scripts/01_build_mlm_corpus.py

# ============================================================
# Training
# ============================================================

mlm: mlm-corpus
	@echo "Running MLM pretraining..."
	$(PYTHON) scripts/02_run_mlm.py --config configs/mlm.yaml

ner: 
	@echo "Fine-tuning on NER (baseline + adapted)..."
	$(PYTHON) scripts/03_finetune_ner.py --config configs/ner.yaml

ner-baseline:
	@echo "Fine-tuning baseline on NER..."
	$(PYTHON) scripts/03_finetune_ner.py --config configs/ner.yaml --baseline-only

ner-adapted: mlm
	@echo "Fine-tuning adapted model on NER..."
	$(PYTHON) scripts/03_finetune_ner.py --config configs/ner.yaml --adapted-only

upos:
	@echo "Fine-tuning on UPOS (baseline + adapted)..."
	$(PYTHON) scripts/04_finetune_upos.py --config configs/upos.yaml

upos-baseline:
	@echo "Fine-tuning baseline on UPOS..."
	$(PYTHON) scripts/04_finetune_upos.py --config configs/upos.yaml --baseline-only

upos-adapted: mlm
	@echo "Fine-tuning adapted model on UPOS..."
	$(PYTHON) scripts/04_finetune_upos.py --config configs/upos.yaml --adapted-only

# ============================================================
# Results
# ============================================================

results:
	@echo "Collecting results..."
	$(PYTHON) scripts/05_collect_results.py

# ============================================================
# Full Pipeline
# ============================================================

reproduce: setup data mlm ner upos results
	@echo ""
	@echo "============================================================"
	@echo "Full pipeline complete!"
	@echo "============================================================"
	@echo ""
	@echo "Outputs:"
	@echo "  - Checkpoints: checkpoints/"
	@echo "  - Results: results/"
	@echo "  - Results CSV: results/results.csv"
	@echo ""

# Baseline-only pipeline (skip MLM)
baseline-only: setup data ner-baseline upos-baseline results
	@echo "Baseline experiments complete!"

# ============================================================
# Cleanup
# ============================================================

clean:
	rm -rf results/
	rm -rf __pycache__/
	rm -rf scripts/__pycache__/
	rm -f data/mlm_train.jsonl data/mlm_dev.jsonl
	rm -f data/manifest_train.txt data/mlm_stats.json
	@echo "Cleaned generated files."

clean-all: clean
	rm -rf checkpoints/
	rm -rf .venv/
	rm -rf data/
	@echo "Cleaned everything."
