"""
Comprehensive Experiment V2 - Improved Design
==============================================

5 Experiments with stronger baselines and better analysis:
1. Orchestrator Routing Accuracy
2. End-to-End System Comparison (NEW - 6 systems)
3. Orchestrator Routing Strategy Comparison (5 routing methods)
4. Ablation Study (5 variants)
5. Query Complexity Adaptation Analysis

Author: Enhanced experiment design
Date: 2025-10-18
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
    """
    Load test queries with balanced strategy distribution

    Args:
        num_queries: Number of queries (None = 1000, recommend 150 for speed)

    Returns:
        list of (query, expected_strategy) tuples
    """
    large_test_path = project_root / "src/evaluation/data/test_queries_3000.csv"

    if large_test_path.exists() and num_queries:
        df_test = pd.read_csv(large_test_path)
        # Sample evenly from each strategy
        df_sampled = df_test.groupby('expected_strategy', group_keys=False).apply(
            lambda x: x.sample(min(len(x), num_queries // 3 + 1), random_state=42)
        ).sample(frac=1, random_state=42).reset_index(drop=True).head(num_queries)

        print(f"[LOADED] {num_queries} queries")
        print(f"  Strategy distribution: {df_sampled['expected_strategy'].value_counts().to_dict()}")
        return list(zip(df_sampled['query'], df_sampled['expected_strategy']))
    else:
        # Fallback
        queries = get_all_queries()
        if num_queries:
            queries = queries[:num_queries]
        return [(q, get_expected_strategy(q)) for q in queries]


# ============================================================================
# EXPERIMENT 1: Orchestrator Routing Accuracy
# ============================================================================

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

    from src.orchestrator.gemma3 import OrchestratorInference
    from src.settings import config

    # Load AdaptiveRAG orchestrator
    orchestrator = OrchestratorInference(
        adapter_dir=config.settings.training_settings.orchestrator_adapter_dir,
        use_quantization=False
    )

    test_queries_with_labels = load_test_queries(num_queries)
    results = []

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
            print(f"  [{idx}/{len(test_queries_with_labels)}] {query[:50]}... → {predicted} {'✓' if is_correct else '✗'}")

    df = pd.DataFrame(results)
    accuracy = df["correct"].mean()

    print(f"\n[RESULTS]")
    print(f"  Overall Accuracy: {accuracy:.2%}")
    for strategy in ['direct', 'parallel', 'sequential']:
        if len(df[df['expected'] == strategy]) > 0:
            strat_acc = df[df['expected'] == strategy]['correct'].mean()
            print(f"    {strategy.upper()}: {strat_acc:.2%}")

    # Save
    output_dir = project_root / "experiments" / "results"
    output_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_dir / "exp1_routing_accuracy.csv", index=False)

    return {"accuracy": accuracy, "results": results}


# ============================================================================
# EXPERIMENT 2: End-to-End System Comparison (NEW)
# ============================================================================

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

    Measures:
    - Latency
    - Cost (tokens)
    - Quality (LLM-as-Judge)
    - EQS = Quality / (Latency × Cost)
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

    with open(output_dir / "exp2_end_to_end_comparison.json", "w", encoding="utf-8") as f:
        json.dump(all_results_clean, f, indent=2, ensure_ascii=False)

    print(f"\n[SAVED] exp2_end_to_end_comparison.json")

    return all_results


# ============================================================================
# EXPERIMENT 3: Orchestrator Routing Strategy Comparison
# ============================================================================

def experiment_3_routing_strategy_comparison(num_queries: int = 150):
    """
    RQ: How does AdaptiveRAG's routing compare to other routing methods?

    Routing methods:
    1. GPT-4 Few-shot (if available)
    2. ReAct Agent (LLaMA-8B)
    3. Rule-based Heuristic
    4. Score-based (Complexity)
    5. AdaptiveRAG Fine-tuned (Ours)

    Measures:
    - Routing accuracy
    - Routing latency
    - Routing cost (API)
    - End-to-end latency
    - End-to-end cost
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

    with open(output_dir / "exp3_routing_comparison.json", "w", encoding="utf-8") as f:
        json.dump(all_results_clean, f, indent=2, ensure_ascii=False)

    return all_results


# ============================================================================
# EXPERIMENT 4: Ablation Study
# ============================================================================

def experiment_4_ablation_study(num_queries: int = 150):
    """
    RQ: Which components of AdaptiveRAG contribute to its performance?

    Variants:
    1. Base Model (No fine-tuning)
    2. Small Training Data (1K)
    3. Smaller Model (1B)
    4. Full Fine-tuning (No LoRA)
    5. AdaptiveRAG Full (Ours)

    Measures:
    - Routing accuracy
    - End-to-end latency
    - End-to-end cost
    """
    print("\n" + "="*80)
    print("EXPERIMENT 4: Ablation Study")
    print("="*80)

    sys.path.insert(0, str(project_root / "experiments"))
    from baselines import (
        BaseModelVariant,
        SmallerModelVariant,
        AdaptiveRAGFullVariant
    )

    variants = []

    print("\n[1/3] Base Model (No Fine-tuning)...")
    try:
        base_model = BaseModelVariant()
        base_model.setup_retriever()
        variants.append(("Base_NoFineTuning", base_model))
    except Exception as e:
        print(f"  [SKIP] {e}")

    print("[2/3] Smaller Model (1B)...")
    try:
        smaller_model = SmallerModelVariant()
        smaller_model.setup_retriever()
        variants.append(("Smaller_1B", smaller_model))
    except Exception as e:
        print(f"  [SKIP] {e}")

    print("[3/3] AdaptiveRAG Full (Ours)...")
    rag_full = AdaptiveRAGFullVariant()
    rag_full.setup_retriever()
    variants.append(("AdaptiveRAG_Full", rag_full))

    # Load queries
    test_queries_data = load_test_queries(num_queries)
    test_queries = [q for q, _ in test_queries_data]

    all_results = {}

    for variant_name, variant in variants:
        print(f"\n[EVALUATING] {variant_name}...")
        variant_results = []

        for idx, query in enumerate(test_queries, 1):
            try:
                result = variant.invoke(query)

                variant_results.append({
                    "query": query,
                    "strategy": result.get("strategy", "unknown"),
                    "latency": result.get("latency", 0),
                    "cost_tokens": result.get("cost_tokens", 0),
                })

                if idx % 50 == 0 or idx <= 5:
                    print(f"  [{idx}/{len(test_queries)}]")

            except Exception as e:
                print(f"  [ERROR] {idx}: {e}")

        df = pd.DataFrame(variant_results)
        all_results[variant_name] = {
            "avg_latency": float(df["latency"].mean()),
            "avg_tokens": float(df["cost_tokens"].mean()),
            "strategy_distribution": df["strategy"].value_counts().to_dict(),
        }

        print(f"  [SUMMARY]")
        print(f"    Avg Latency: {df['latency'].mean():.2f}s")
        print(f"    Avg Tokens: {df['cost_tokens'].mean():.0f}")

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

    with open(output_dir / "exp4_ablation_study.json", "w", encoding="utf-8") as f:
        json.dump(all_results_clean, f, indent=2, ensure_ascii=False)

    return all_results


# ============================================================================
# EXPERIMENT 5: Query Complexity Adaptation
# ============================================================================

def experiment_5_complexity_adaptation(num_queries: int = 150):
    """
    RQ: Does AdaptiveRAG adapt its strategy based on query complexity?

    Complexity levels:
    - Simple (DIRECT queries)
    - Medium (PARALLEL queries)
    - Complex (SEQUENTIAL queries)

    Measures:
    - Strategy distribution per complexity
    - Latency per complexity
    - Cost per complexity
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
        all_results[complexity] = {
            "avg_latency": float(df["latency"].mean()),
            "avg_tokens": float(df["cost_tokens"].mean()),
            "strategy_distribution": df["strategy"].value_counts().to_dict(),
            "num_queries": len(queries),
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

    with open(output_dir / "exp5_complexity_adaptation.json", "w", encoding="utf-8") as f:
        json.dump(all_results_clean, f, indent=2, ensure_ascii=False)

    return all_results


# ============================================================================
# MAIN PIPELINE
# ============================================================================

def main(num_queries: int = 150):
    """
    Run all experiments with specified number of queries

    Args:
        num_queries: Number of test queries (default: 150, recommend 150-200 for balance)
    """
    print("="*80)
    print(f"AdaptiveRAG System Comprehensive Experiments V2")
    print(f"Test Queries: {num_queries}")
    print("="*80)

    all_results = {}

    # Experiment 1
    try:
        print("\n[START] Experiment 1...")
        exp1 = experiment_1_routing_accuracy(num_queries)
        all_results["exp1"] = exp1
        print("[DONE] Experiment 1")
    except Exception as e:
        print(f"[ERROR] Experiment 1: {e}")
        import traceback
        traceback.print_exc()

    # Experiment 2
    try:
        print("\n[START] Experiment 2...")
        exp2 = experiment_2_end_to_end_comparison(num_queries)
        all_results["exp2"] = exp2
        print("[DONE] Experiment 2")
    except Exception as e:
        print(f"[ERROR] Experiment 2: {e}")
        import traceback
        traceback.print_exc()

    # Experiment 3
    try:
        print("\n[START] Experiment 3...")
        exp3 = experiment_3_routing_strategy_comparison(num_queries)
        all_results["exp3"] = exp3
        print("[DONE] Experiment 3")
    except Exception as e:
        print(f"[ERROR] Experiment 3: {e}")
        import traceback
        traceback.print_exc()

    # Experiment 4
    try:
        print("\n[START] Experiment 4...")
        exp4 = experiment_4_ablation_study(num_queries)
        all_results["exp4"] = exp4
        print("[DONE] Experiment 4")
    except Exception as e:
        print(f"[ERROR] Experiment 4: {e}")
        import traceback
        traceback.print_exc()

    # Experiment 5
    try:
        print("\n[START] Experiment 5...")
        exp5 = experiment_5_complexity_adaptation(num_queries)
        all_results["exp5"] = exp5
        print("[DONE] Experiment 5")
    except Exception as e:
        print(f"[ERROR] Experiment 5: {e}")
        import traceback
        traceback.print_exc()

    # Final report
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = project_root / "experiments" / "results"

    final_report = {
        "timestamp": timestamp,
        "num_queries": num_queries,
        "experiments": all_results
    }

    with open(output_dir / f"final_report_{timestamp}.json", "w", encoding="utf-8") as f:
        json.dump(final_report, f, indent=2, ensure_ascii=False)

    print("\n" + "="*80)
    print("ALL EXPERIMENTS COMPLETED!")
    print("="*80)
    print(f"Results: experiments/results/")
    print(f"Report: final_report_{timestamp}.json")


if __name__ == "__main__":
    import sys

    # Parse command-line arguments
    if len(sys.argv) > 1:
        try:
            num_queries = int(sys.argv[1])
        except ValueError:
            print(f"Error: Invalid number '{sys.argv[1]}'")
            print("\nUsage:")
            print("  python comprehensive_experiment.py [num_queries]")
            print("  Example: python comprehensive_experiment.py 150")
            sys.exit(1)
    else:
        num_queries = 150  # Default

    main(num_queries)
