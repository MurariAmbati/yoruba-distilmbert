#!/usr/bin/env python3
"""
05_collect_results.py

Collect and format all experimental results into a paper-ready table.

Usage:
    python scripts/05_collect_results.py
"""

import json
import csv
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"


def load_json(filepath):
    """Load JSON file if it exists."""
    if filepath.exists():
        with open(filepath, 'r') as f:
            return json.load(f)
    return None


def get_mlm_results():
    """Get MLM pretraining results."""
    mlm_results_file = PROJECT_ROOT / "checkpoints" / "distilmbert-yo-mlm" / "mlm_results.json"
    return load_json(mlm_results_file)


def get_ner_results():
    """Get NER fine-tuning results."""
    ner_results_file = RESULTS_DIR / "ner_test.json"
    return load_json(ner_results_file)


def get_upos_results():
    """Get UPOS fine-tuning results."""
    upos_results_file = RESULTS_DIR / "upos_test.json"
    return load_json(upos_results_file)


def main():
    print("=" * 70)
    print("Collecting Experimental Results")
    print("=" * 70)
    
    RESULTS_DIR.mkdir(exist_ok=True)
    
    # Collect all results
    mlm_results = get_mlm_results()
    ner_results = get_ner_results()
    upos_results = get_upos_results()
    
    # Build results table
    results_table = []
    
    # Row 1: Baseline (DistilmBERT without MLM)
    baseline_row = {
        "model": "DistilmBERT (no MLM)",
        "mlm_dev_loss": "-",
        "ner_f1": "-",
        "upos_acc": "-",
    }
    
    # Row 2: Adapted (DistilmBERT + Yoruba MLM)
    adapted_row = {
        "model": "DistilmBERT + Yoruba MLM",
        "mlm_dev_loss": "-",
        "ner_f1": "-",
        "upos_acc": "-",
    }
    
    # Fill in MLM results
    if mlm_results:
        adapted_row["mlm_dev_loss"] = f"{mlm_results.get('eval_loss', 0):.4f}"
    
    # Fill in NER results
    if ner_results:
        for result in ner_results:
            if "Baseline" in result.get("run_name", ""):
                baseline_row["ner_f1"] = f"{result.get('test_f1', 0):.4f}"
            elif "Adapted" in result.get("run_name", ""):
                adapted_row["ner_f1"] = f"{result.get('test_f1', 0):.4f}"
    
    # Fill in UPOS results
    if upos_results:
        for result in upos_results:
            if "Baseline" in result.get("run_name", ""):
                baseline_row["upos_acc"] = f"{result.get('test_accuracy', 0):.4f}"
            elif "Adapted" in result.get("run_name", ""):
                adapted_row["upos_acc"] = f"{result.get('test_accuracy', 0):.4f}"
    
    results_table.append(baseline_row)
    results_table.append(adapted_row)
    
    # Print results table
    print("\n")
    print("=" * 70)
    print("RESULTS TABLE (Paper-ready)")
    print("=" * 70)
    print()
    
    # Header
    header = f"{'Model':<35} {'MLM Dev Loss ↓':>15} {'NER F1 ↑':>12} {'UPOS Acc ↑':>12}"
    print(header)
    print("-" * 70)
    
    # Rows
    for row in results_table:
        print(f"{row['model']:<35} {row['mlm_dev_loss']:>15} {row['ner_f1']:>12} {row['upos_acc']:>12}")
    
    print("=" * 70)
    
    # Save as CSV
    csv_file = RESULTS_DIR / "results.csv"
    with open(csv_file, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=["model", "mlm_dev_loss", "ner_f1", "upos_acc"])
        writer.writeheader()
        writer.writerows(results_table)
    print(f"\nResults saved to: {csv_file}")
    
    # Save as JSON (combined)
    combined_file = RESULTS_DIR / "all_results.json"
    combined_results = {
        "mlm": mlm_results,
        "ner": ner_results,
        "upos": upos_results,
        "table": results_table,
    }
    with open(combined_file, 'w') as f:
        json.dump(combined_results, f, indent=2)
    print(f"Combined results saved to: {combined_file}")
    
    # Print LaTeX table
    print("\n")
    print("=" * 70)
    print("LATEX TABLE")
    print("=" * 70)
    print(r"""
\begin{table}[h]
\centering
\begin{tabular}{lccc}
\toprule
\textbf{Model} & \textbf{MLM Dev Loss $\downarrow$} & \textbf{NER F1 $\uparrow$} & \textbf{UPOS Acc $\uparrow$} \\
\midrule""")
    
    for row in results_table:
        model_name = row['model'].replace('DistilmBERT', 'DistilmBERT')
        print(f"{model_name} & {row['mlm_dev_loss']} & {row['ner_f1']} & {row['upos_acc']} \\\\")
    
    print(r"""\bottomrule
\end{tabular}
\caption{Comparison of vanilla DistilmBERT vs. DistilmBERT with Yoruba-specific continued MLM pretraining on downstream tasks.}
\label{tab:results}
\end{table}
""")
    
    print("=" * 70)
    
    # Print detailed NER results if available
    if ner_results:
        print("\n")
        print("=" * 70)
        print("DETAILED NER RESULTS")
        print("=" * 70)
        for result in ner_results:
            print(f"\n{result.get('run_name', 'Unknown')}:")
            print(f"  Precision: {result.get('test_precision', 'N/A'):.4f}")
            print(f"  Recall:    {result.get('test_recall', 'N/A'):.4f}")
            print(f"  F1:        {result.get('test_f1', 'N/A'):.4f}")
            
            # Per-entity results
            report = result.get('classification_report', {})
            if report:
                print("\n  Per-entity F1:")
                for entity in ['PER', 'ORG', 'LOC', 'DATE']:
                    if entity in report:
                        print(f"    {entity}: {report[entity].get('f1-score', 0):.4f}")
    
    print("\nDone!")


if __name__ == "__main__":
    main()
