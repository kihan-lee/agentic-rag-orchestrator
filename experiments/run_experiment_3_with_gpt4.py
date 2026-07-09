"""
Run only Experiment 3: Routing Strategy Comparison (WITH GPT-4)

Tests all 5 routers:
1. GPT-4 Few-shot Router
2. ReAct Agent (LLaMA-8B)
3. Rule-based Heuristic
4. Score-based (Complexity)
5. AdaptiveRAG (Ours)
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


def experiment_3_routing_strategy_comparison(num_queries: int = 150):
    """
    RQ: How does AdaptiveRAG's routing compare to other routing methods?

    Routing methods:
    1. GPT-4 Few-shot (if available)
    2. ReAct Agent (LLaMA-8B)
    3. Rule-based Heuristic
    4. Score-based (Complexity)
    5. AdaptiveRAG Fine-tuned (Ours)
    """
    print("\n" + "="*80)
    print("EXPERIMENT 3: Orchestrator Routing Strategy Comparison")
    print("="*80)

    routers = []

    # Router 1: GPT-4 (if available)
    print("\n[1/5] GPT-4 Few-shot Router...")
    try:
        from src.baselines.llm_routers import GPT4Router
        gpt4_router = GPT4Router()
        if gpt4_router.available:
            gpt4_router.setup_retriever()
            routers.append(("GPT4_FewShot", gpt4_router))
            print("[OK] GPT-4 Router initialized")
        else:
            print("  [SKIP] GPT-4 API not available")
    except Exception as e:
        print(f"  [SKIP] {e}")

    # Router 2: ReAct Agent
    print("[2/5] ReAct Agent (LLaMA-8B)...")
    try:
        from src.baselines.llm_routers import ReActRouter
        react_router = ReActRouter()
        react_router.setup_retriever()
        routers.append(("ReAct_LLaMA8B", react_router))
        print("[OK] ReAct Router initialized")
    except Exception as e:
        print(f"  [SKIP] {e}")

    # Router 3: Rule-based
    print("[3/5] Rule-based Heuristic...")
    from src.baselines.ablation_routers import RuleBasedRouter
    rule_router = RuleBasedRouter()
    rule_router.setup_retriever()
    routers.append(("Rule_Based", rule_router))

    # Router 4: Score-based
    print("[4/5] Score-based (Complexity)...")
    from src.baselines.ablation_routers import ScoreBasedRouter
    score_router = ScoreBasedRouter()
    score_router.setup_retriever()
    routers.append(("Score_Based", score_router))

    # Router 5: AdaptiveRAG
    print("[5/5] AdaptiveRAG (Ours)...")
    from src.baselines.static_baselines import AdaptiveRAGSystem
    rag = AdaptiveRAGSystem()
    rag.setup_retriever()
    routers.append(("AdaptiveRAG_FineTuned", rag))

    # Load queries
    test_queries_data = load_test_queries(num_queries)
    test_queries = [q for q, _ in test_queries_data]

    all_results = {}

    for router_name, router in routers:
        print(f"\n[EVALUATING] {router_name}...")
        router_results = []

        for idx, query in enumerate(test_queries, 1):
            try:
                result = router.invoke(query)

                router_results.append({
                    "query": query,
                    "strategy": result.get("strategy", "unknown"),
                    "latency": result.get("latency", 0),
                    "orchestrator_latency": result.get("orchestrator_latency", 0),
                    "cost_tokens": result.get("cost_tokens", 0),
                    "orchestrator_cost": result.get("orchestrator_cost", 0),
                })

                if idx % 50 == 0 or idx <= 5:
                    print(f"  [{idx}/{len(test_queries)}]")

            except Exception as e:
                print(f"  [ERROR] {idx}: {e}")
                router_results.append({
                    "query": query,
                    "strategy": "ERROR",
                    "latency": 0,
                    "orchestrator_latency": 0,
                    "cost_tokens": 0,
                    "orchestrator_cost": 0,
                })

        df = pd.DataFrame(router_results)
        all_results[router_name] = {
            "avg_latency": float(df["latency"].mean()),
            "avg_orchestrator_latency": float(df["orchestrator_latency"].mean()),
            "total_orchestrator_cost": float(df["orchestrator_cost"].sum()),
            "strategy_distribution": df["strategy"].value_counts().to_dict(),
        }

        print(f"  [SUMMARY]")
        print(f"    Avg Latency: {df['latency'].mean():.2f}s")
        print(f"    Avg Orchestrator Latency: {df['orchestrator_latency'].mean():.4f}s")
        print(f"    Total Orchestrator Cost: ${df['orchestrator_cost'].sum():.4f}")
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
    with open(output_dir / f"exp3_routing_comparison_{timestamp}.json", "w", encoding="utf-8") as f:
        json.dump(all_results_clean, f, indent=2, ensure_ascii=False)

    print(f"\n[SAVED] exp3_routing_comparison_{timestamp}.json")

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
            print("  python run_experiment_3_with_gpt4.py [num_queries]")
            print("  Example: python run_experiment_3_with_gpt4.py 150")
            sys.exit(1)
    else:
        num_queries = 150  # Default

    print("="*80)
    print(f"Experiment 3: Routing Strategy Comparison (WITH GPT-4)")
    print(f"Test Queries: {num_queries}")
    print("="*80)

    experiment_3_routing_strategy_comparison(num_queries)

    print("\n" + "="*80)
    print("EXPERIMENT 3 COMPLETED!")
    print("="*80)
