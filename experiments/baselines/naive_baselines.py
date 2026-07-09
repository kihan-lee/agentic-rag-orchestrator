"""
Naive Baseline Systems
- Always DIRECT
- Always PARALLEL
- Always SEQUENTIAL
- Random Routing
"""

from typing import Dict, Any
import random

from src.executors.b1_vanilla_rag import VanillaRAGPipeline
from src.executors.b2_parallel_fanout import ParallelFanOutPipeline
from src.executors.b3_sequential_cot import SequentialCoTPipeline
from src.models.model_loader import SharedModelManager


class AlwaysDirectBaseline:
    """Always use DIRECT strategy (Vanilla RAG)"""

    def __init__(self):
        self.name = "Always DIRECT (Vanilla RAG)"
        self.strategy = "ALWAYS_DIRECT"

        # Shared model manager
        model_manager = SharedModelManager()
        embedding_model = model_manager.get_embedding_model()
        llm_model, llm_tokenizer = model_manager.get_llm_model()

        # Executor
        self.executor = VanillaRAGPipeline(
            shared_embedding_model=embedding_model,
            shared_llm_model=llm_model,
            shared_llm_tokenizer=llm_tokenizer
        )

        print(f"[OK] {self.name} initialized")

    def setup_retriever(self, collection_name: str = "nq_corpus"):
        self.executor.setup_retriever(collection_name)

    def invoke(self, question: str) -> Dict[str, Any]:
        import time
        start_time = time.time()

        result = self.executor.invoke(question, return_dict=True)
        total_latency = time.time() - start_time

        return {
            "system": self.name,
            "strategy": "DIRECT",
            "question": question,
            "answer": result["answer"],
            "latency": total_latency,
            "orchestrator_latency": 0.0,  # No orchestrator
            "executor_latency": total_latency,
            "cost_tokens": result.get("cost_tokens", len(result["answer"]) // 4),
            "orchestrator_cost": 0.0,
            "metadata": {"executor": "VanillaRAG"}
        }


class AlwaysParallelBaseline:
    """Always use PARALLEL strategy"""

    def __init__(self, max_parallel_agents: int = 3):
        self.name = "Always PARALLEL"
        self.strategy = "ALWAYS_PARALLEL"

        model_manager = SharedModelManager()
        embedding_model = model_manager.get_embedding_model()
        llm_model, llm_tokenizer = model_manager.get_llm_model()

        self.executor = ParallelFanOutPipeline(
            max_parallel_agents=max_parallel_agents,
            shared_embedding_model=embedding_model,
            shared_llm_model=llm_model,
            shared_llm_tokenizer=llm_tokenizer
        )

        print(f"[OK] {self.name} initialized")

    def setup_retriever(self, collection_name: str = "nq_corpus"):
        self.executor.setup_retriever(collection_name)

    def invoke(self, question: str) -> Dict[str, Any]:
        import time
        start_time = time.time()

        result = self.executor.invoke(question)
        total_latency = time.time() - start_time

        # Calculate tokens
        agent_tokens = sum(len(a["answer"]) // 4 for a in result["agent_results"])
        synthesis_tokens = len(result["final_answer"]) // 4
        total_tokens = agent_tokens + synthesis_tokens

        return {
            "system": self.name,
            "strategy": "PARALLEL",
            "question": question,
            "answer": result["final_answer"],
            "latency": total_latency,
            "orchestrator_latency": 0.0,
            "executor_latency": total_latency,
            "cost_tokens": total_tokens,
            "orchestrator_cost": 0.0,
            "metadata": {
                "executor": "ParallelFanOut",
                "num_agents": len(result["agent_results"])
            }
        }


class AlwaysSequentialBaseline:
    """Always use SEQUENTIAL strategy"""

    def __init__(self, max_steps: int = 4):
        self.name = "Always SEQUENTIAL"
        self.strategy = "ALWAYS_SEQUENTIAL"

        model_manager = SharedModelManager()
        embedding_model = model_manager.get_embedding_model()
        llm_model, llm_tokenizer = model_manager.get_llm_model()

        self.executor = SequentialCoTPipeline(
            max_steps=max_steps,
            shared_embedding_model=embedding_model,
            shared_llm_model=llm_model,
            shared_llm_tokenizer=llm_tokenizer
        )

        print(f"[OK] {self.name} initialized")

    def setup_retriever(self, collection_name: str = "nq_corpus"):
        self.executor.setup_retriever(collection_name)

    def invoke(self, question: str) -> Dict[str, Any]:
        import time
        start_time = time.time()

        result = self.executor.invoke(question)
        total_latency = time.time() - start_time

        # Calculate tokens
        step_tokens = sum(len(s["answer"]) // 4 for s in result["reasoning_steps"])
        final_tokens = len(result["final_answer"]) // 4
        verification_tokens = len(result["verification"]["verification_notes"]) // 4
        total_tokens = step_tokens + final_tokens + verification_tokens

        return {
            "system": self.name,
            "strategy": "SEQUENTIAL",
            "question": question,
            "answer": result["final_answer"],
            "latency": total_latency,
            "orchestrator_latency": 0.0,
            "executor_latency": total_latency,
            "cost_tokens": total_tokens,
            "orchestrator_cost": 0.0,
            "metadata": {
                "executor": "SequentialCoT",
                "num_steps": len(result["reasoning_steps"])
            }
        }


class RandomRoutingBaseline:
    """Randomly select strategy (sanity check)"""

    def __init__(self):
        self.name = "Random Routing"
        self.strategy = "RANDOM"

        model_manager = SharedModelManager()
        self.shared_embedding = model_manager.get_embedding_model()
        self.shared_llm, self.shared_tokenizer = model_manager.get_llm_model()

        # Lazy loading
        self.executor_direct = None
        self.executor_parallel = None
        self.executor_sequential = None
        self.collection_name = "nq_corpus"

        print(f"[OK] {self.name} initialized")

    def setup_retriever(self, collection_name: str = "nq_corpus"):
        self.collection_name = collection_name

    def _ensure_executors_loaded(self):
        """Lazy load all executors"""
        if self.executor_direct is None:
            from src.executors.b1_vanilla_rag import VanillaRAGPipeline
            from src.executors.b2_parallel_fanout import ParallelFanOutPipeline
            from src.executors.b3_sequential_cot import SequentialCoTPipeline

            self.executor_direct = VanillaRAGPipeline(
                shared_embedding_model=self.shared_embedding,
                shared_llm_model=self.shared_llm,
                shared_llm_tokenizer=self.shared_tokenizer
            )
            self.executor_direct.setup_retriever(self.collection_name)

            self.executor_parallel = ParallelFanOutPipeline(
                max_parallel_agents=3,
                shared_embedding_model=self.shared_embedding,
                shared_llm_model=self.shared_llm,
                shared_llm_tokenizer=self.shared_tokenizer
            )
            self.executor_parallel.setup_retriever(self.collection_name)

            self.executor_sequential = SequentialCoTPipeline(
                max_steps=4,
                shared_embedding_model=self.shared_embedding,
                shared_llm_model=self.shared_llm,
                shared_llm_tokenizer=self.shared_tokenizer
            )
            self.executor_sequential.setup_retriever(self.collection_name)

    def invoke(self, question: str) -> Dict[str, Any]:
        import time

        self._ensure_executors_loaded()

        start_time = time.time()

        # Randomly select strategy
        strategy = random.choice(["DIRECT", "PARALLEL", "SEQUENTIAL"])

        if strategy == "DIRECT":
            result = self.executor_direct.invoke(question, return_dict=True)
            answer = result["answer"]
            tokens = result.get("cost_tokens", len(answer) // 4)
        elif strategy == "PARALLEL":
            result = self.executor_parallel.invoke(question)
            answer = result["final_answer"]
            tokens = sum(len(a["answer"]) // 4 for a in result["agent_results"]) + len(answer) // 4
        else:  # SEQUENTIAL
            result = self.executor_sequential.invoke(question)
            answer = result["final_answer"]
            tokens = sum(len(s["answer"]) // 4 for s in result["reasoning_steps"]) + len(answer) // 4

        total_latency = time.time() - start_time

        return {
            "system": self.name,
            "strategy": strategy,
            "question": question,
            "answer": answer,
            "latency": total_latency,
            "orchestrator_latency": 0.0,
            "executor_latency": total_latency,
            "cost_tokens": tokens,
            "orchestrator_cost": 0.0,
            "metadata": {"routing": "random"}
        }
