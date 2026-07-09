"""
Evaluate the fine-tuned orchestrator against a labelled dataset.

Usage:
    python scripts/evaluate.py \
        --dataset src/orchestrator/data/orchestrator_eval_data_150.csv \
        --adapter-dir orchestrator_adapter_1b_10k_v2 \
        --output-dir results/orchestrator_dataset_eval
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Ensure project imports work when running as standalone script
PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.orchestrator.gemma3 import OrchestratorInference  # noqa: E402


LABELS = ["direct", "parallel", "sequential"]


def normalize(text: str) -> str:
    return text.strip().lower()


def load_dataset(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    expected_cols = {"query", "label"}
    if not expected_cols.issubset(df.columns):
        raise ValueError(f"Dataset must contain {expected_cols}, found columns={df.columns.tolist()}")

    df = df.copy()
    df["query"] = df["query"].astype(str)
    df["label"] = df["label"].astype(str).map(normalize)

    return df


def evaluate(
    df: pd.DataFrame,
    adapter_dir: Path,
    batch_log_interval: int = 25,
) -> pd.DataFrame:
    inference = OrchestratorInference(adapter_dir=str(adapter_dir))

    predictions: List[str] = []
    latencies: List[float] = []

    for idx, query in enumerate(df["query"], start=1):
        start_time = time.perf_counter()
        pred = normalize(inference.predict(query))
        latencies.append(time.perf_counter() - start_time)
        predictions.append(pred)

        if batch_log_interval > 0 and idx % batch_log_interval == 0:
            print(f"  Processed {idx}/{len(df)} queries ({idx/len(df)*100:.1f}%)")

    df = df.copy()
    df["predicted"] = predictions
    df["correct"] = df["label"] == df["predicted"]
    df["latency_sec"] = latencies

    return df


def save_reports(results: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    results.to_csv(output_dir / "detailed_predictions.csv", index=False, encoding="utf-8-sig")

    accuracy = accuracy_score(results["label"], results["predicted"])
    cls_report = classification_report(
        results["label"],
        results["predicted"],
        labels=LABELS,
        zero_division=0,
        output_dict=True,
    )
    cm = confusion_matrix(results["label"], results["predicted"], labels=LABELS)

    summary = {
        "num_samples": int(len(results)),
        "accuracy": float(accuracy),
        "macro_f1": float(cls_report["macro avg"]["f1-score"]),
        "avg_latency_ms": float(results["latency_sec"].mean() * 1000),
        "per_class": {
            label: {
                "precision": cls_report[label]["precision"],
                "recall": cls_report[label]["recall"],
                "f1": cls_report[label]["f1-score"],
                "support": cls_report[label]["support"],
            }
            for label in LABELS
        },
        "confusion_matrix": cm.tolist(),
    }

    summary_path = output_dir / "summary.json"
    import json

    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== Evaluation Summary ===")
    print(f"Samples    : {summary['num_samples']}")
    print(f"Accuracy   : {summary['accuracy']*100:.2f}%")
    print(f"Macro F1   : {summary['macro_f1']*100:.2f}%")
    print(f"Avg latency: {summary['avg_latency_ms']:.2f} ms")
    print("\nPer-class metrics:")
    for label in LABELS:
        stats = summary["per_class"][label]
        print(
            f"  {label.capitalize():10s} | "
            f"P={stats['precision']*100:6.2f}% "
            f"R={stats['recall']*100:6.2f}% "
            f"F1={stats['f1']*100:6.2f}% "
            f"support={int(stats['support'])}"
        )
    print("==========================\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the orchestrator on a labelled dataset.")
    parser.add_argument(
        "--dataset",
        type=str,
        default=str(PROJECT_ROOT / "src" / "orchestrator" / "data" / "orchestrator_eval_data_150.csv"),
        help="CSV file with columns [query, label].",
    )
    parser.add_argument(
        "--adapter-dir",
        type=str,
        default=str(PROJECT_ROOT / "orchestrator_adapter_1b_10k_v2"),
        help="Directory containing the fine-tuned LoRA adapter weights.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(PROJECT_ROOT / "results" / "orchestrator_dataset_eval"),
        help="Directory to store evaluation artefacts.",
    )
    parser.add_argument(
        "--log-interval",
        type=int,
        default=25,
        help="How frequently to print progress updates (set 0 to disable).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_path = Path(args.dataset)
    adapter_dir = Path(args.adapter_dir)
    output_dir = Path(args.output_dir)

    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")
    if not adapter_dir.exists():
        raise FileNotFoundError(f"Adapter dir not found: {adapter_dir}")

    print(f"[INFO] Loading dataset: {dataset_path}")
    df = load_dataset(dataset_path)
    print(f"[INFO] Loaded {len(df)} samples.")

    print(f"[INFO] Evaluating orchestrator adapter at: {adapter_dir}")
    results = evaluate(df, adapter_dir, batch_log_interval=args.log_interval)

    print(f"[INFO] Saving reports to: {output_dir}")
    save_reports(results, output_dir)


if __name__ == "__main__":
    main()

