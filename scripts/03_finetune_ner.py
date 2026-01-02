#!/usr/bin/env python3
"""
03_finetune_ner.py

Fine-tune DistilmBERT on MasakhaNER2 Yorùbá for Named Entity Recognition.
Runs both baseline (vanilla DistilmBERT) and adapted (after Yoruba MLM) models.

Usage:
    python scripts/03_finetune_ner.py [--config configs/ner.yaml] [--baseline-only] [--adapted-only]
"""

import os
import sys
import json
import yaml
import argparse
import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from datasets import Dataset, DatasetDict
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    DataCollatorForTokenClassification,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback,
    set_seed,
)
from seqeval.metrics import (
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)

# Setup logging
logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s",
    level=logging.INFO,
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

# Project root
PROJECT_ROOT = Path(__file__).parent.parent


def load_config(config_path: str) -> dict:
    """Load YAML configuration."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def load_ner_data(data_file: str) -> List[Dict]:
    """Load NER data from JSONL file."""
    examples = []
    with open(data_file, 'r', encoding='utf-8') as f:
        for line in f:
            examples.append(json.loads(line))
    return examples


def create_label_mapping(label_list: List[str]) -> tuple:
    """Create label to ID and ID to label mappings."""
    label2id = {label: i for i, label in enumerate(label_list)}
    id2label = {i: label for i, label in enumerate(label_list)}
    return label2id, id2label


def tokenize_and_align_labels(
    examples: Dict,
    tokenizer,
    label2id: Dict[str, int],
    max_length: int = 128,
) -> Dict:
    """
    Tokenize inputs and align labels with subword tokens.
    Standard approach: first subword gets label, rest get -100.
    """
    tokenized_inputs = tokenizer(
        examples["tokens"],
        truncation=True,
        max_length=max_length,
        is_split_into_words=True,
        padding=False,
    )
    
    labels = []
    for i, label_list in enumerate(examples["ner_tags"]):
        word_ids = tokenized_inputs.word_ids(batch_index=i)
        previous_word_idx = None
        label_ids = []
        
        for word_idx in word_ids:
            if word_idx is None:
                # Special tokens ([CLS], [SEP], [PAD])
                label_ids.append(-100)
            elif word_idx != previous_word_idx:
                # First subword of a word - assign the label
                label_ids.append(label2id.get(label_list[word_idx], 0))
            else:
                # Subsequent subwords - ignore in loss
                label_ids.append(-100)
            previous_word_idx = word_idx
        
        labels.append(label_ids)
    
    tokenized_inputs["labels"] = labels
    return tokenized_inputs


def compute_metrics(p, id2label: Dict[int, str]):
    """Compute entity-level metrics using seqeval."""
    predictions, labels = p
    predictions = np.argmax(predictions, axis=2)
    
    # Remove ignored index (-100) and convert to label strings
    true_predictions = []
    true_labels = []
    
    for prediction, label in zip(predictions, labels):
        true_pred = []
        true_lab = []
        for pred_id, label_id in zip(prediction, label):
            if label_id != -100:
                true_pred.append(id2label[pred_id])
                true_lab.append(id2label[label_id])
        true_predictions.append(true_pred)
        true_labels.append(true_lab)
    
    return {
        "precision": precision_score(true_labels, true_predictions),
        "recall": recall_score(true_labels, true_predictions),
        "f1": f1_score(true_labels, true_predictions),
    }


def train_ner_model(
    model_name: str,
    output_dir: str,
    train_dataset: Dataset,
    eval_dataset: Dataset,
    test_dataset: Dataset,
    tokenizer,
    label2id: Dict[str, int],
    id2label: Dict[int, str],
    config: dict,
    run_name: str,
) -> Dict:
    """Train a single NER model and return results."""
    
    logger.info(f"\n{'='*60}")
    logger.info(f"Training: {run_name}")
    logger.info(f"Model: {model_name}")
    logger.info(f"Output: {output_dir}")
    logger.info(f"{'='*60}")
    
    # Load model
    model = AutoModelForTokenClassification.from_pretrained(
        model_name,
        num_labels=len(label2id),
        id2label=id2label,
        label2id=label2id,
    )
    
    # Data collator
    data_collator = DataCollatorForTokenClassification(
        tokenizer=tokenizer,
        padding=True,
    )
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        overwrite_output_dir=True,
        
        # Training
        num_train_epochs=config['num_train_epochs'],
        per_device_train_batch_size=config['per_device_train_batch_size'],
        per_device_eval_batch_size=config['per_device_eval_batch_size'],
        
        # Optimizer
        learning_rate=config['learning_rate'],
        weight_decay=config['weight_decay'],
        warmup_ratio=config['warmup_ratio'],
        
        # Precision
        fp16=config.get('fp16', False) and torch.cuda.is_available(),
        
        # Logging
        logging_dir=f"{output_dir}/logs",
        logging_steps=config['logging_steps'],
        
        # Evaluation & Saving
        eval_strategy=config['eval_strategy'],
        save_strategy=config['save_strategy'],
        load_best_model_at_end=config['load_best_model_at_end'],
        metric_for_best_model=config['metric_for_best_model'],
        greater_is_better=config['greater_is_better'],
        save_total_limit=config['save_total_limit'],
        
        # Reproducibility
        seed=config['seed'],
        data_seed=config['seed'],
        
        # Misc
        report_to="none",
        disable_tqdm=False,
    )
    
    # Create compute_metrics function with id2label
    def compute_metrics_fn(p):
        return compute_metrics(p, id2label)
    
    # Callbacks
    callbacks = []
    if config.get('early_stopping_patience'):
        callbacks.append(
            EarlyStoppingCallback(
                early_stopping_patience=config['early_stopping_patience']
            )
        )
    
    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics_fn,
        callbacks=callbacks,
    )
    
    # Train
    logger.info("Starting training...")
    train_result = trainer.train()
    
    # Save model
    logger.info("Saving model...")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    
    # Evaluate on dev set
    logger.info("Evaluating on dev set...")
    eval_results = trainer.evaluate()
    
    # Evaluate on test set
    logger.info("Evaluating on test set...")
    test_results = trainer.evaluate(test_dataset)
    
    # Get detailed classification report on test
    predictions = trainer.predict(test_dataset)
    preds = np.argmax(predictions.predictions, axis=2)
    
    true_predictions = []
    true_labels = []
    
    for prediction, label in zip(preds, predictions.label_ids):
        true_pred = []
        true_lab = []
        for pred_id, label_id in zip(prediction, label):
            if label_id != -100:
                true_pred.append(id2label[pred_id])
                true_lab.append(id2label[label_id])
        true_predictions.append(true_pred)
        true_labels.append(true_lab)
    
    report = classification_report(true_labels, true_predictions, output_dict=True)
    
    # Compile results
    results = {
        "run_name": run_name,
        "model_name": model_name,
        "output_dir": output_dir,
        "train_loss": train_result.metrics.get("train_loss"),
        "eval_loss": eval_results.get("eval_loss"),
        "eval_f1": eval_results.get("eval_f1"),
        "test_loss": test_results.get("eval_loss"),
        "test_precision": test_results.get("eval_precision"),
        "test_recall": test_results.get("eval_recall"),
        "test_f1": test_results.get("eval_f1"),
        "classification_report": report,
    }
    
    # Save results
    results_file = Path(output_dir) / "ner_results.json"
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    logger.info(f"\nResults for {run_name}:")
    logger.info(f"  Dev F1:  {eval_results.get('eval_f1', 'N/A'):.4f}")
    logger.info(f"  Test F1: {test_results.get('eval_f1', 'N/A'):.4f}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description="NER Fine-tuning")
    parser.add_argument("--config", type=str, default="configs/ner.yaml")
    parser.add_argument("--baseline-only", action="store_true", help="Run only baseline")
    parser.add_argument("--adapted-only", action="store_true", help="Run only adapted model")
    args = parser.parse_args()
    
    # Load config
    config_path = PROJECT_ROOT / args.config
    config = load_config(config_path)
    
    logger.info("=" * 60)
    logger.info("NER Fine-tuning: MasakhaNER2 Yorùbá")
    logger.info("=" * 60)
    
    # Set seed
    seed = config.get('seed', 42)
    set_seed(seed)
    logger.info(f"Random seed: {seed}")
    
    # Device info
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Device: {device}")
    
    # Create label mappings
    label_list = config['label_list']
    label2id, id2label = create_label_mapping(label_list)
    logger.info(f"Labels: {label_list}")
    
    # Load tokenizer (same for both models)
    logger.info("\nLoading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(config['baseline_model_name'])
    
    # Load data
    logger.info("Loading NER data...")
    train_data = load_ner_data(PROJECT_ROOT / config['train_file'])
    dev_data = load_ner_data(PROJECT_ROOT / config['dev_file'])
    test_data = load_ner_data(PROJECT_ROOT / config['test_file'])
    
    logger.info(f"  Train: {len(train_data)} examples")
    logger.info(f"  Dev:   {len(dev_data)} examples")
    logger.info(f"  Test:  {len(test_data)} examples")
    
    # Create datasets
    train_dataset = Dataset.from_list(train_data)
    dev_dataset = Dataset.from_list(dev_data)
    test_dataset = Dataset.from_list(test_data)
    
    # Tokenize datasets
    logger.info("Tokenizing datasets...")
    
    def tokenize_fn(examples):
        return tokenize_and_align_labels(
            examples, tokenizer, label2id, config['max_seq_length']
        )
    
    train_dataset = train_dataset.map(tokenize_fn, batched=True, remove_columns=train_dataset.column_names)
    dev_dataset = dev_dataset.map(tokenize_fn, batched=True, remove_columns=dev_dataset.column_names)
    test_dataset = test_dataset.map(tokenize_fn, batched=True, remove_columns=test_dataset.column_names)
    
    all_results = []
    
    # Train baseline model (vanilla DistilmBERT)
    if not args.adapted_only:
        baseline_results = train_ner_model(
            model_name=config['baseline_model_name'],
            output_dir=str(PROJECT_ROOT / config['baseline_output_dir']),
            train_dataset=train_dataset,
            eval_dataset=dev_dataset,
            test_dataset=test_dataset,
            tokenizer=tokenizer,
            label2id=label2id,
            id2label=id2label,
            config=config,
            run_name="Baseline (DistilmBERT)",
        )
        all_results.append(baseline_results)
    
    # Train adapted model (after Yoruba MLM)
    if not args.baseline_only:
        adapted_model_path = PROJECT_ROOT / config['model_name']
        if adapted_model_path.exists():
            adapted_results = train_ner_model(
                model_name=str(adapted_model_path),
                output_dir=str(PROJECT_ROOT / config['output_dir']),
                train_dataset=train_dataset,
                eval_dataset=dev_dataset,
                test_dataset=test_dataset,
                tokenizer=tokenizer,
                label2id=label2id,
                id2label=id2label,
                config=config,
                run_name="Adapted (DistilmBERT + Yoruba MLM)",
            )
            all_results.append(adapted_results)
        else:
            logger.warning(f"Adapted model not found at {adapted_model_path}")
            logger.warning("Run 02_run_mlm.py first to create the adapted backbone.")
    
    # Save combined results
    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(exist_ok=True)
    
    combined_results_file = results_dir / "ner_test.json"
    with open(combined_results_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    # Print summary
    logger.info("\n" + "=" * 60)
    logger.info("NER Results Summary")
    logger.info("=" * 60)
    logger.info(f"{'Model':<40} {'Test F1':>10}")
    logger.info("-" * 52)
    for result in all_results:
        logger.info(f"{result['run_name']:<40} {result['test_f1']:>10.4f}")
    logger.info("=" * 60)
    logger.info(f"\nResults saved to: {combined_results_file}")


if __name__ == "__main__":
    main()
