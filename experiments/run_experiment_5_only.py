"""
Run only Experiment 5: Query Complexity Adaptation Analysis
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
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


def experiment_5_complexity_adaptation(num_queries: int = 150):
    """
    RQ: Does AdaptiveRAG adapt its strategy based on query complexity?

    Complexity levels:
    - Simple (DIRECT queries)
    - Medium (PARALLEL queries)
    - Complex (SEQUENTIAL queries)
    """
    print("\n" + "="*80)
    print("EXPERIMENT 5: Query Complexity Adaptation")
    print("="*80)

    from src.baselines.static_baselines import AdaptiveRAGSystem

    # Load queries
    test_queries_data = load_test_queries(num_queries)

    # Group by complexity
    query_sets = {"Simple": [], "Medium": [], "Complex": []}

    for query, expected in test_queries_data:
        if expected.lower() == "direct":
            query_sets["Simple"].append(query)
        elif expected.lower() == "parallel":
            query_sets["Medium"].append(query)
        elif expected.lower() == "sequential":
            query_sets["Complex"].append(query)

    print(f"\n[DISTRIBUTION]")
    for complexity, queries in query_sets.items():
        print(f"  {complexity}: {len(queries)} queries")

    # Initialize AdaptiveRAG
    print("\n[SYSTEM] Initializing AdaptiveRAG...")
    rag = AdaptiveRAGSystem()
    rag.setup_retriever()

    all_results = {}

    for complexity, queries in query_sets.items():
        if len(queries) == 0:
            continue

        print(f"\n[EVALUATING] {complexity} queries...")
        complexity_results = []

        for idx, query in enumerate(queries, 1):
            try:
                result = rag.invoke(query)

                complexity_results.append({
                    "query": query,
                    "complexity": complexity,
                    "strategy": result.get("strategy", "unknown"),
                    "latency": result.get("latency", 0),
                    "cost_tokens": result.get("cost_tokens", 0),
                })

                if idx % 20 == 0 or idx <= 3:
                    print(f"  [{idx}/{len(queries)}] Strategy: {result.get('strategy')}")

            except Exception as e:
                print(f"  [ERROR] {idx}: {e}")

        df = pd.DataFrame(complexity_results)

        # Filter out ERROR cases
        df_valid = df[df["strategy"] != "ERROR"] if "strategy" in df.columns else df

        all_results[complexity] = {
            "avg_latency": float(df_valid["latency"].mean()) if not df_valid.empty and not pd.isna(df_valid["latency"].mean()) else 0.0,
            "avg_tokens": float(df_valid["cost_tokens"].mean()) if not df_valid.empty and not pd.isna(df_valid["cost_tokens"].mean()) else 0.0,
            "strategy_distribution": df_valid["strategy"].value_counts().to_dict() if not df_valid.empty else {},
            "num_queries": len(queries),
            "num_errors": len(df) - len(df_valid),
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
    with open(output_dir / f"exp5_complexity_adaptation_{timestamp}.json", "w", encoding="utf-8") as f:
        json.dump(all_results_clean, f, indent=2, ensure_ascii=False)

    print(f"\n[SAVED] exp5_complexity_adaptation_{timestamp}.json")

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
            print("  python run_experiment_5_only.py [num_queries]")
            print("  Example: python run_experiment_5_only.py 150")
            sys.exit(1)
    else:
        num_queries = 150  # Default

    print("="*80)
    print(f"Experiment 5: Query Complexity Adaptation")
    print(f"Test Queries: {num_queries}")
    print("="*80)

    experiment_5_complexity_adaptation(num_queries)

    print("\n" + "="*80)
    print("EXPERIMENT 5 COMPLETED!")
    print("="*80)
