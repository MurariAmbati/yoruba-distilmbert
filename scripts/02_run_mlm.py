#!/usr/bin/env python3
"""
02_run_mlm.py

Continued MLM pretraining of DistilmBERT on Yoruba C4 data.
Produces the adapted backbone: distilmbert-yo-mlm

Usage:
    python scripts/02_run_mlm.py [--config configs/mlm.yaml]
"""

import os
import sys
import json
import yaml
import argparse
import logging
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

import torch
import numpy as np
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForMaskedLM,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
    set_seed,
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


def load_mlm_dataset(train_file: str, dev_file: str, tokenizer, max_seq_length: int):
    """Load and tokenize MLM dataset."""
    logger.info(f"Loading train data from {train_file}")
    logger.info(f"Loading dev data from {dev_file}")
    
    data_files = {
        "train": train_file,
        "validation": dev_file
    }
    
    raw_datasets = load_dataset("json", data_files=data_files)
    
    logger.info(f"Train examples: {len(raw_datasets['train'])}")
    logger.info(f"Validation examples: {len(raw_datasets['validation'])}")
    
    def tokenize_function(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=max_seq_length,
            padding=False,
            return_special_tokens_mask=True,
        )
    
    logger.info("Tokenizing datasets...")
    tokenized_datasets = raw_datasets.map(
        tokenize_function,
        batched=True,
        num_proc=4,
        remove_columns=raw_datasets["train"].column_names,
        desc="Tokenizing",
    )
    
    return tokenized_datasets


def main():
    parser = argparse.ArgumentParser(description="MLM Pretraining")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/mlm.yaml",
        help="Path to config file"
    )
    args = parser.parse_args()
    
    # Load config
    config_path = PROJECT_ROOT / args.config
    config = load_config(config_path)
    
    logger.info("=" * 60)
    logger.info("MLM Continued Pretraining")
    logger.info("=" * 60)
    logger.info(f"Config: {config_path}")
    logger.info(f"Model: {config['model_name']}")
    logger.info(f"Output: {config['output_dir']}")
    
    # Set seed for reproducibility
    seed = config.get('seed', 42)
    set_seed(seed)
    logger.info(f"Random seed: {seed}")
    
    # Device info
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Device: {device}")
    if device == "cuda":
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    # Load tokenizer
    logger.info(f"\nLoading tokenizer from {config['model_name']}...")
    tokenizer = AutoTokenizer.from_pretrained(config['model_name'])
    
    # Load model
    logger.info(f"Loading model from {config['model_name']}...")
    model = AutoModelForMaskedLM.from_pretrained(config['model_name'])
    
    # Log model info
    num_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model parameters: {num_params:,} ({num_params/1e6:.1f}M)")
    
    # Load and tokenize data
    train_file = str(PROJECT_ROOT / config['train_file'])
    dev_file = str(PROJECT_ROOT / config['dev_file'])
    
    tokenized_datasets = load_mlm_dataset(
        train_file=train_file,
        dev_file=dev_file,
        tokenizer=tokenizer,
        max_seq_length=config['max_seq_length']
    )
    
    # Data collator for MLM
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=True,
        mlm_probability=config['mlm_probability'],
    )
    
    # Output directory
    output_dir = PROJECT_ROOT / config['output_dir']
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        overwrite_output_dir=True,
        
        # Training params
        max_steps=config['max_steps'],
        per_device_train_batch_size=config['per_device_train_batch_size'],
        per_device_eval_batch_size=config['per_device_eval_batch_size'],
        gradient_accumulation_steps=config.get('gradient_accumulation_steps', 1),
        
        # Optimizer
        learning_rate=config['learning_rate'],
        weight_decay=config['weight_decay'],
        warmup_steps=config['warmup_steps'],
        
        # Precision
        fp16=config.get('fp16', False) and torch.cuda.is_available(),
        
        # Logging
        logging_dir=str(output_dir / "logs"),
        logging_steps=config['logging_steps'],
        
        # Evaluation
        eval_strategy="steps",
        eval_steps=config['eval_steps'],
        
        # Saving
        save_strategy="steps",
        save_steps=config['save_steps'],
        save_total_limit=config['save_total_limit'],
        
        # Reproducibility
        seed=seed,
        data_seed=seed,
        dataloader_drop_last=config.get('dataloader_drop_last', True),
        dataloader_num_workers=config.get('dataloader_num_workers', 0),
        
        # Misc
        report_to="none",  # Disable wandb/tensorboard for simplicity
        disable_tqdm=False,
    )
    
    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["validation"],
        tokenizer=tokenizer,
        data_collator=data_collator,
    )
    
    # Train
    logger.info("\n" + "=" * 60)
    logger.info("Starting training...")
    logger.info("=" * 60)
    
    train_result = trainer.train()
    
    # Save final model
    logger.info("\nSaving final model...")
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    
    # Save training metrics
    metrics = train_result.metrics
    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)
    
    # Evaluate on dev set
    logger.info("\nEvaluating on dev set...")
    eval_results = trainer.evaluate()
    trainer.log_metrics("eval", eval_results)
    trainer.save_metrics("eval", eval_results)
    
    # Save final results
    results_file = output_dir / "mlm_results.json"
    results = {
        "model": config['model_name'],
        "output_dir": str(output_dir),
        "seed": seed,
        "max_steps": config['max_steps'],
        "train_loss": metrics.get("train_loss"),
        "eval_loss": eval_results.get("eval_loss"),
        "eval_perplexity": np.exp(eval_results.get("eval_loss", 0)) if eval_results.get("eval_loss") else None,
    }
    
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    logger.info("\n" + "=" * 60)
    logger.info("Training complete!")
    logger.info(f"Final train loss: {metrics.get('train_loss', 'N/A'):.4f}")
    logger.info(f"Final eval loss: {eval_results.get('eval_loss', 'N/A'):.4f}")
    if eval_results.get('eval_loss'):
        logger.info(f"Eval perplexity: {np.exp(eval_results['eval_loss']):.2f}")
    logger.info(f"Model saved to: {output_dir}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
