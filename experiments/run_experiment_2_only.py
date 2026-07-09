"""
Run only Experiment 2: End-to-End System Comparison
(Experiment 1 already completed, skip it)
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
from src.models.model_loader import SharedModelManager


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


def experiment_2_end_to_end_comparison(num_queries: int = 150):
    """
    RQ: How does AdaptiveRAG compare to naive baselines in end-to-end performance?

    Systems:
    1. Always DIRECT (Vanilla RAG)
    2. Always PARALLEL (Naive)
    3. Always SEQUENTIAL (Naive)
    4. Random Routing (Sanity check)
    5. Rule-based Adaptive
    6. AdaptiveRAG (Ours)
    """
    print("\n" + "="*80)
    print("EXPERIMENT 2: End-to-End System Comparison")
    print("="*80)

    # Import baselines
    sys.path.insert(0, str(project_root / "experiments"))
    from baselines import (
        AlwaysDirectBaseline,
        AlwaysParallelBaseline,
        AlwaysSequentialBaseline,
        RandomRoutingBaseline
    )
    from src.baselines.ablation_routers import RuleBasedRouter
    from src.baselines.static_baselines import AdaptiveRAGSystem

    # Initialize systems
    systems = []

    print("\n[1/6] Initializing Always DIRECT...")
    always_direct = AlwaysDirectBaseline()
    always_direct.setup_retriever()
    systems.append(("Always_DIRECT", always_direct))

    print("[2/6] Initializing Always PARALLEL...")
    always_parallel = AlwaysParallelBaseline()
    always_parallel.setup_retriever()
    systems.append(("Always_PARALLEL", always_parallel))

    print("[3/6] Initializing Always SEQUENTIAL...")
    always_sequential = AlwaysSequentialBaseline()
    always_sequential.setup_retriever()
    systems.append(("Always_SEQUENTIAL", always_sequential))

    print("[4/6] Initializing Random Routing...")
    random_routing = RandomRoutingBaseline()
    random_routing.setup_retriever()
    systems.append(("Random_Routing", random_routing))

    print("[5/6] Initializing Rule-based...")
    rule_based = RuleBasedRouter()
    rule_based.setup_retriever()
    systems.append(("Rule_Based", rule_based))

    print("[6/6] Initializing AdaptiveRAG...")
    rag = AdaptiveRAGSystem()
    rag.setup_retriever()
    systems.append(("AdaptiveRAG_Ours", rag))

    # Load queries
    test_queries_data = load_test_queries(num_queries)
    test_queries = [q for q, _ in test_queries_data]

    all_results = {}

    for system_name, system in systems:
        print(f"\n[EVALUATING] {system_name}...")
        system_results = []

        for idx, query in enumerate(test_queries, 1):
            try:
                result = system.invoke(query)

                system_results.append({
                    "query": query,
                    "answer": result.get("answer", ""),
                    "strategy": result.get("strategy", "unknown"),
                    "latency": result.get("latency", 0),
                    "orchestrator_latency": result.get("orchestrator_latency", 0),
                    "executor_latency": result.get("executor_latency", 0),
                    "cost_tokens": result.get("cost_tokens", 0),
                })

                if idx % 50 == 0 or idx <= 5:
                    print(f"  [{idx}/{len(test_queries)}] Latency: {result.get('latency', 0):.2f}s, Tokens: {result.get('cost_tokens', 0)}")

            except Exception as e:
                print(f"  [ERROR] Query {idx}: {str(e)}")
                system_results.append({
                    "query": query,
                    "answer": f"ERROR: {str(e)}",
                    "strategy": "ERROR",
                    "latency": 0,
                    "orchestrator_latency": 0,
                    "executor_latency": 0,
                    "cost_tokens": 0,
                })

        df = pd.DataFrame(system_results)
        all_results[system_name] = {
            "avg_latency": float(df["latency"].mean()),
            "avg_tokens": float(df["cost_tokens"].mean()),
            "total_tokens": int(df["cost_tokens"].sum()),
            "strategy_distribution": df["strategy"].value_counts().to_dict(),
            "results": system_results
        }

        print(f"  [SUMMARY]")
        print(f"    Avg Latency: {df['latency'].mean():.2f}s")
        print(f"    Avg Tokens: {df['cost_tokens'].mean():.0f}")
        print(f"    Strategy Distribution: {dict(df['strategy'].value_counts())}")

    # Save
    output_dir = project_root / "experiments" / "results"

    def convert_to_serializable(obj):
        import numpy as np
        if isinstance(obj, (np.integer, np.int64)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float64)):
            return float(obj)
        elif isinstance(obj, dict):
            return {k: convert_to_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_to_serializable(item) for item in obj]
        return obj

    all_results_clean = convert_to_serializable(all_results)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    with open(output_dir / f"exp2_end_to_end_comparison_{timestamp}.json", "w", encoding="utf-8") as f:
        json.dump(all_results_clean, f, indent=2, ensure_ascii=False)

    print(f"\n[SAVED] exp2_end_to_end_comparison_{timestamp}.json")

    return all_results


if __name__ == "__main__":
    import sys

    # Parse command-line arguments
    if len(sys.argv) > 1:
        try:
            num_queries = int(sys.argv[1])
        except ValueError:
            print(f"Error: Invalid number '{sys.argv[1]}'")
            print("\nUsage:")
            print("  python run_experiment_2_only.py [num_queries]")
            print("  Example: python run_experiment_2_only.py 150")
            sys.exit(1)
    else:
        num_queries = 150  # Default

    print("="*80)
    print(f"Experiment 2: End-to-End System Comparison")
    print(f"Test Queries: {num_queries}")
    print("="*80)

    experiment_2_end_to_end_comparison(num_queries)

    print("\n" + "="*80)
    print("EXPERIMENT 2 COMPLETED!")
    print("="*80)
