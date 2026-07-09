"""
Run only Experiment 1: Orchestrator Routing Accuracy

Measures:
- Overall routing accuracy
- Per-strategy accuracy (DIRECT, PARALLEL, SEQUENTIAL)
- Confusion matrix
- Strategy distribution
"""

import sys
from pathlib import Path
import pandas as pd
from datetime import datetime
import json

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.evaluation.test_queries import get_all_queries, get_expected_strategy
from src.orchestrator.gemma3_4b import OrchestratorInference
from src.settings import config


def load_test_queries(num_queries: int = None):
    """Load test queries with balanced strategy distribution"""
    large_test_path = project_root / "src/evaluation/data/test_queries_3000.csv"

    if large_test_path.exists() and num_queries:
        df_test = pd.read_csv(large_test_path)
        df_sampled = df_test.groupby('expected_strategy', group_keys=False).apply(
            lambda x: x.sample(min(len(x), num_queries // 3 + 1), random_state=42)
        ).sample(frac=1, random_state=42).reset_index(drop=True).head(num_queries)

        print(f"[LOADED] {num_queries} queries")
        print(f"  Strategy distribution: {df_sampled['expected_strategy'].value_counts().to_dict()}")
        return list(zip(df_sampled['query'], df_sampled['expected_strategy']))
    else:
        queries = get_all_queries()
        if num_queries:
            queries = queries[:num_queries]
        return [(q, get_expected_strategy(q)) for q in queries]


def experiment_1_routing_accuracy(num_queries: int = 150):
    """
    RQ: How accurate is AdaptiveRAG's routing decision?

    Measures:
    - Overall routing accuracy
    - Per-strategy accuracy (DIRECT, PARALLEL, SEQUENTIAL)
    - Confusion matrix
    """
    print("\n" + "="*80)
    print("EXPERIMENT 1: Orchestrator Routing Accuracy")
    print("="*80)

    # Load AdaptiveRAG orchestrator
    print("\n[INIT] Loading AdaptiveRAG orchestrator...")
    orchestrator = OrchestratorInference(
        adapter_dir=config.settings.training_settings.orchestrator_adapter_dir,
        use_quantization=False
    )
    print("[OK] AdaptiveRAG orchestrator loaded")

    test_queries_with_labels = load_test_queries(num_queries)
    results = []

    print("\n[EVALUATING] Testing routing accuracy...")
    for idx, (query, expected) in enumerate(test_queries_with_labels, 1):
        expected = expected.lower()
        predicted = orchestrator.predict(query).lower()
        is_correct = (expected == predicted)

        results.append({
            "query": query,
            "expected": expected,
            "predicted": predicted,
            "correct": is_correct
        })

        if idx % 50 == 0 or idx <= 10:
            status = "[OK]" if is_correct else "[X]"
            print(f"  [{idx}/{len(test_queries_with_labels)}] {status} Expected: {expected}, Got: {predicted}")

    df = pd.DataFrame(results)
    accuracy = df["correct"].mean()

    print(f"\n{'='*80}")
    print(f"[RESULTS] Routing Accuracy")
    print(f"{'='*80}")
    print(f"  Overall Accuracy: {accuracy:.2%} ({int(df['correct'].sum())}/{len(df)})")
    print(f"\n  Per-Strategy Accuracy:")

    per_strategy_results = {}
    for strategy in ['direct', 'parallel', 'sequential']:
        strategy_df = df[df['expected'] == strategy]
        if len(strategy_df) > 0:
            strat_acc = strategy_df['correct'].mean()
            correct_count = int(strategy_df['correct'].sum())
            total_count = len(strategy_df)
            per_strategy_results[strategy] = {
                "accuracy": float(strat_acc),
                "correct": correct_count,
                "total": total_count
            }
            print(f"    {strategy.upper():<12}: {strat_acc:>6.2%} ({correct_count}/{total_count})")

    # Confusion matrix
    from sklearn.metrics import confusion_matrix
    strategies = ['direct', 'parallel', 'sequential']
    cm = confusion_matrix(df['expected'], df['predicted'], labels=strategies)

    print(f"\n  Confusion Matrix:")
    print(f"    {'':>12} {'DIRECT':>10} {'PARALLEL':>10} {'SEQUENTIAL':>10}")
    print(f"    {'-'*50}")
    for i, true_label in enumerate(strategies):
        print(f"    {true_label.upper():>12} {cm[i][0]:>10} {cm[i][1]:>10} {cm[i][2]:>10}")

    # Strategy distribution
    print(f"\n  Predicted Strategy Distribution:")
    for strategy, count in df['predicted'].value_counts().items():
        print(f"    {strategy.upper():<12}: {count:>3} ({count/len(df):.1%})")

    # Save results
    output_dir = project_root / "experiments" / "results"
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Save CSV with all results
    df.to_csv(output_dir / f"exp1_routing_accuracy_{timestamp}.csv", index=False)
    print(f"\n[SAVED] exp1_routing_accuracy_{timestamp}.csv")

    # Save JSON summary
    summary = {
        "overall_accuracy": float(accuracy),
        "correct": int(df['correct'].sum()),
        "total": len(df),
        "per_strategy_accuracy": per_strategy_results,
        "confusion_matrix": {
            "matrix": cm.tolist(),
            "labels": [s.upper() for s in strategies]
        },
        "strategy_distribution": df['predicted'].value_counts().to_dict(),
    }

    with open(output_dir / f"exp1_routing_accuracy_{timestamp}.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"[SAVED] exp1_routing_accuracy_{timestamp}.json")

    return {"accuracy": accuracy, "results": results, "summary": summary}


if __name__ == "__main__":
    import sys

    # Parse command-line arguments
    if len(sys.argv) > 1:
        try:
            num_queries = int(sys.argv[1])
        except ValueError:
            print(f"Error: Invalid number '{sys.argv[1]}'")
            print("\nUsage:")
            print("  python run_experiment_1_only.py [num_queries]")
            print("  Example: python run_experiment_1_only.py 150")
            sys.exit(1)
    else:
        num_queries = 150  # Default

    print("="*80)
    print(f"Experiment 1: Orchestrator Routing Accuracy")
    print(f"Test Queries: {num_queries}")
    print("="*80)

    experiment_1_routing_accuracy(num_queries)

    print("\n" + "="*80)
    print("EXPERIMENT 1 COMPLETED!")
    print("="*80)
