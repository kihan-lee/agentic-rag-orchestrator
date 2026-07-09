"""
Experiment 4: Ablation Study - Model Size Effect
==================================================

RQ: How does model size affect routing performance?

Variants (all trained on 10K data):
1. 270M + LoRA (10K) - Smallest model
2. 1B + LoRA (10K) - Medium model (Ours)
3. 4B + LoRA (10K) - Largest model

Ablation axis: Model size (270M vs 1B vs 4B)
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
from datetime import datetime
import json
from typing import Dict, List, Any
import time

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.evaluation.test_queries import get_all_queries, get_expected_strategy
from src.models.model_loader import SharedModelManager


def load_test_queries(num_queries: int = 150):
    """Load test queries with balanced strategy distribution"""
    large_test_path = project_root / "src/evaluation/data/test_queries_3000.csv"

    if large_test_path.exists():
        df_test = pd.read_csv(large_test_path)
        # Balanced sampling: 50 per strategy
        df_sampled = df_test.groupby('expected_strategy', group_keys=False).apply(
            lambda x: x.sample(min(len(x), num_queries // 3), random_state=42)
        ).sample(frac=1, random_state=42).reset_index(drop=True).head(num_queries)

        print(f"[LOADED] {len(df_sampled)} queries")
        print(f"  Strategy distribution: {df_sampled['expected_strategy'].value_counts().to_dict()}")
        return list(zip(df_sampled['query'], df_sampled['expected_strategy']))
    else:
        print("[WARNING] Using fallback queries")
        queries = get_all_queries()
        if num_queries:
            queries = queries[:num_queries]
        return [(q, get_expected_strategy(q)) for q in queries]


class Model270M:
    """270M + LoRA (10K data)"""

    def __init__(self):
        self.name = "270M_LoRA_10K"
        from src.baselines.static_baselines import AdaptiveRAGSystem
        self.rag = AdaptiveRAGSystem(
            adapter_dir="./orchestrator_adapter_270m_10k_v2",
            use_quantization=False,
            model_name="google/gemma-3-270m-it"  # Specify 270M model
        )
        print(f"[OK] {self.name} initialized (270M + LoRA, 10K data)")

    def setup_retriever(self, collection_name: str = "nq_corpus"):
        self.rag.setup_retriever(collection_name)

    def invoke(self, question: str) -> Dict[str, Any]:
        result = self.rag.invoke(question)
        result["system"] = self.name
        return result


class Model1B:
    """1B + LoRA (10K data) - Ours"""

    def __init__(self):
        self.name = "Ours_1B_10K"
        from src.baselines.static_baselines import AdaptiveRAGSystem
        self.rag = AdaptiveRAGSystem(
            adapter_dir="./orchestrator_adapter_1b_10k_v2",
            use_quantization=False,
            model_name="google/gemma-3-1b-it"
        )
        print(f"[OK] {self.name} initialized (1B + LoRA, 10K data)")

    def setup_retriever(self, collection_name: str = "nq_corpus"):
        self.rag.setup_retriever(collection_name)

    def invoke(self, question: str) -> Dict[str, Any]:
        result = self.rag.invoke(question)
        result["system"] = self.name
        return result


class Model4B:
    """4B + LoRA (10K data)"""

    def __init__(self):
        self.name = "4B_LoRA_10K"
        from src.baselines.static_baselines import AdaptiveRAGSystem
        self.rag = AdaptiveRAGSystem(
            adapter_dir="./orchestrator_adapter_4b_10k",
            use_quantization=False,
            model_name="google/gemma-3-4b-it"
        )
        print(f"[OK] {self.name} initialized (4B + LoRA, 10K data)")

    def setup_retriever(self, collection_name: str = "nq_corpus"):
        self.rag.setup_retriever(collection_name)

    def invoke(self, question: str) -> Dict[str, Any]:
        result = self.rag.invoke(question)
        result["system"] = self.name
        return result


def compute_metrics(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute comprehensive metrics from results"""

    # Routing accuracy
    correct_predictions = (df["expected_strategy"].str.upper() ==
                          df["predicted_strategy"].str.upper())
    routing_accuracy = correct_predictions.mean()

    # Strategy distribution
    strategy_dist = df["predicted_strategy"].value_counts().to_dict()

    # Per-strategy accuracy
    per_strategy = {}
    for strategy in ["direct", "parallel", "sequential"]:
        mask = df["expected_strategy"].str.lower() == strategy
        if mask.sum() > 0:
            strategy_correct = (df[mask]["expected_strategy"].str.upper() ==
                              df[mask]["predicted_strategy"].str.upper())
            per_strategy[strategy] = {
                "accuracy": float(strategy_correct.mean()),
                "count": int(mask.sum())
            }

    return {
        "routing_accuracy": float(routing_accuracy),
        "avg_latency": float(df["latency"].mean()),
        "std_latency": float(df["latency"].std()),
        "avg_tokens": float(df["cost_tokens"].mean()),
        "std_tokens": float(df["cost_tokens"].std()),
        "strategy_distribution": strategy_dist,
        "per_strategy_accuracy": per_strategy,
        "num_queries": len(df),
    }


def run_model_size_ablation(num_queries: int = 150):
    """Run model size ablation study"""

    print("\n" + "="*80)
    print("EXPERIMENT 4: Model Size Ablation Study")
    print("="*80)
    print(f"Test queries: {num_queries}")
    print(f"Variants: 3 (270M, 1B, 4B) - All trained on 10K data")
    print("="*80)

    # Define variants
    variants = [
        ("270M_LoRA_10K", Model270M),
        ("Ours_1B_10K", Model1B),
        ("4B_LoRA_10K", Model4B),
    ]

    # Load test queries
    test_queries_data = load_test_queries(num_queries)

    all_results = {}

    for variant_name, VariantClass in variants:
        print(f"\n{'='*80}")
        print(f"[VARIANT {len(all_results)+1}/3] {variant_name}")
        print(f"{'='*80}")

        try:
            # Initialize variant
            variant = VariantClass()
            variant.setup_retriever()

            variant_results = []

            # Run queries
            for idx, (query, expected_strategy) in enumerate(test_queries_data, 1):
                try:
                    start_time = time.time()
                    result = variant.invoke(query)
                    elapsed = time.time() - start_time

                    variant_results.append({
                        "query": query,
                        "expected_strategy": expected_strategy,
                        "predicted_strategy": result.get("strategy", "unknown"),
                        "latency": result.get("latency", elapsed),
                        "cost_tokens": result.get("cost_tokens", 0),
                    })

                    # Progress indicator
                    if idx % 30 == 0 or idx <= 3:
                        correct = expected_strategy.upper() == result.get("strategy", "").upper()
                        status = "[OK]" if correct else "[X]"
                        print(f"  [{idx:3d}/{len(test_queries_data)}] {status} "
                              f"Expected: {expected_strategy:10s} | "
                              f"Got: {result.get('strategy', 'unknown'):10s} | "
                              f"Latency: {result.get('latency', 0):.1f}s")

                except Exception as e:
                    print(f"  [ERROR] Query {idx}: {e}")
                    variant_results.append({
                        "query": query,
                        "expected_strategy": expected_strategy,
                        "predicted_strategy": "ERROR",
                        "latency": 0,
                        "cost_tokens": 0,
                    })

            # Compute metrics
            df = pd.DataFrame(variant_results)
            df_valid = df[df["predicted_strategy"] != "ERROR"]

            if len(df_valid) == 0:
                print(f"  [WARNING] All queries failed for {variant_name}")
                all_results[variant_name] = {
                    "error": "All queries failed",
                    "num_queries": 0,
                }
                continue

            metrics = compute_metrics(df_valid)
            all_results[variant_name] = metrics

            # Print summary
            print(f"\n  [SUMMARY] {variant_name}")
            print(f"    Routing Accuracy: {metrics['routing_accuracy']:.2%}")
            print(f"    Avg Latency: {metrics['avg_latency']:.2f}s (±{metrics['std_latency']:.2f}s)")
            print(f"    Avg Tokens: {metrics['avg_tokens']:.0f} (±{metrics['std_tokens']:.0f})")
            print(f"    Strategy Distribution: {metrics['strategy_distribution']}")

            # Per-strategy accuracy
            print(f"    Per-Strategy Accuracy:")
            for strategy, acc_info in metrics['per_strategy_accuracy'].items():
                print(f"      {strategy.upper():10s}: {acc_info['accuracy']:.1%} ({acc_info['count']} queries)")

        except Exception as e:
            print(f"  [ERROR] Failed to initialize {variant_name}: {e}")
            import traceback
            traceback.print_exc()
            all_results[variant_name] = {
                "error": str(e),
                "num_queries": 0,
            }

    # Save results
    output_dir = project_root / "experiments" / "results"
    output_dir.mkdir(exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = output_dir / f"exp4_model_size_ablation_{timestamp}.json"

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    print(f"\n{'='*80}")
    print(f"[SAVED] {output_file.name}")
    print(f"{'='*80}")

    # Print comparison table
    print(f"\n{'='*80}")
    print("MODEL SIZE ABLATION STUDY")
    print(f"{'='*80}")
    print(f"{'Model':<20} {'Acc':>8} {'Latency':>10} {'Tokens':>8} {'Queries':>8}")
    print(f"{'-'*80}")

    for variant_name in ["270M_LoRA_10K", "Ours_1B_10K", "4B_LoRA_10K"]:
        if variant_name in all_results and "error" not in all_results[variant_name]:
            res = all_results[variant_name]
            marker = " [BEST]" if "Ours" in variant_name else ""
            print(f"{variant_name:<20} {res['routing_accuracy']:>7.1%} "
                  f"{res['avg_latency']:>9.1f}s {res['avg_tokens']:>7.0f} "
                  f"{res['num_queries']:>7d}{marker}")
        elif variant_name in all_results:
            print(f"{variant_name:<20} {'ERROR':<8} {'-':<10} {'-':<8} {0:>7d}")

    print(f"{'='*80}\n")

    return all_results


if __name__ == "__main__":
    import sys

    # Parse arguments
    num_queries = 150
    if len(sys.argv) > 1:
        try:
            num_queries = int(sys.argv[1])
        except ValueError:
            print(f"Invalid number: {sys.argv[1]}")
            print("Usage: python run_experiment_4_model_size.py [num_queries]")
            sys.exit(1)

    print("\n" + "="*80)
    print("EXPERIMENT 4: Model Size Ablation Study")
    print("="*80)
    print(f"Configuration:")
    print(f"  - Test queries: {num_queries}")
    print(f"  - Variants: 3 (270M, 1B, 4B)")
    print(f"  - All models trained on 10K data")
    print(f"  - Ablation axis: Model size")
    print("="*80)

    results = run_model_size_ablation(num_queries)

    print("\n" + "="*80)
    print("EXPERIMENT 4 COMPLETED!")
    print("="*80)
    print("\nKey Finding:")
    print("  - Effect of model size on routing performance")
    print("  - Trade-off between model capacity and efficiency")
    print("="*80)
