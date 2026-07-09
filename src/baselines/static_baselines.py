from typing import Dict, Any

from src.executors.b2_parallel_fanout import ParallelFanOutPipeline
from src.executors.b3_sequential_cot import SequentialCoTPipeline
from src.models.model_loader import SharedModelManager


class StaticParallelBaseline:
    def __init__(self, max_parallel_agents: int = 3):
        self.name = "Static Parallel Baseline"
        self.strategy = "ALWAYS_PARALLEL"

        # 공유 모델 매니저 사용
        model_manager = SharedModelManager()
        embedding_model = model_manager.get_embedding_model()
        llm_model, llm_tokenizer = model_manager.get_llm_model()

        # Executor에 공유 모델 주입
        self.executor = ParallelFanOutPipeline(
            max_parallel_agents=max_parallel_agents,
            shared_embedding_model=embedding_model,
            shared_llm_model=llm_model,
            shared_llm_tokenizer=llm_tokenizer
        )

        print(f"[OK] {self.name} 초기화 완료")

    def setup_retriever(self, collection_name: str = "nq_corpus"):
        self.executor.setup_retriever(collection_name)

    def invoke(self, question: str) -> Dict[str, Any]:
        result = self.executor.invoke(question)
        total_tokens = self._estimate_tokens(result)

        return {
            "system": self.name,
            "strategy": self.strategy,
            "question": question,
            "answer": result["final_answer"],
            "latency": result["total_latency"],
            "cost_tokens": total_tokens,
            "metadata": {
                "num_agents": len(result["agent_results"]),
                "max_agent_latency": result["max_agent_latency"]
            }
        }

    def _estimate_tokens(self, result: Dict[str, Any]) -> int:
        agent_tokens = sum(
            len(agent["answer"]) // 4
            for agent in result["agent_results"]
        )
        synthesis_tokens = len(result["final_answer"]) // 4

        return agent_tokens + synthesis_tokens


class StaticSequentialBaseline:
    def __init__(self, max_steps: int = 4):
        self.name = "Static Sequential Baseline"
        self.strategy = "ALWAYS_SEQUENTIAL"

        # 공유 모델 매니저 사용
        model_manager = SharedModelManager()
        embedding_model = model_manager.get_embedding_model()
        llm_model, llm_tokenizer = model_manager.get_llm_model()

        # Executor에 공유 모델 주입
        self.executor = SequentialCoTPipeline(
            max_steps=max_steps,
            shared_embedding_model=embedding_model,
            shared_llm_model=llm_model,
            shared_llm_tokenizer=llm_tokenizer
        )

        print(f"[OK] {self.name} 초기화 완료")

    def setup_retriever(self, collection_name: str = "nq_corpus"):
        self.executor.setup_retriever(collection_name)

    def invoke(self, question: str) -> Dict[str, Any]:
        result = self.executor.invoke(question)
        total_tokens = self._estimate_tokens(result)

        return {
            "system": self.name,
            "strategy": self.strategy,
            "question": question,
            "answer": result["final_answer"],
            "latency": result["total_latency"],
            "cost_tokens": total_tokens,
            "metadata": {
                "num_steps": len(result["reasoning_steps"]),
                "verification_confidence": result["verification"]["confidence"],
                "was_corrected": result["draft_answer"] != result["final_answer"]
            }
        }

    def _estimate_tokens(self, result: Dict[str, Any]) -> int:
        step_tokens = sum(
            len(step["answer"]) // 4
            for step in result["reasoning_steps"]
        )
        final_tokens = len(result["final_answer"]) // 4
        verification_tokens = len(result["verification"]["verification_notes"]) // 4

        return step_tokens + final_tokens + verification_tokens


class AdaptiveRAGSystem:
    def __init__(self, adapter_dir: str = None, use_quantization: bool = False):
        from src.settings import config

        self.name = "AdaptiveRAG (Proposed)"

        # Orchestrator 설정 저장 (lazy loading)
        if adapter_dir is None:
            adapter_dir = config.settings.training_settings.orchestrator_adapter_dir

        self.orchestrator_adapter_dir = adapter_dir
        self.orchestrator_use_quantization = use_quantization
        self.orchestrator = None  # Lazy loading

        # 공유 모델 매니저 사용 (메모리 효율성)
        self.model_manager = SharedModelManager()
        self.shared_embedding = None
        self.shared_llm = None
        self.shared_tokenizer = None

        # Lazy loading: Executor를 미리 로드하지 않음
        self.executor_1 = None
        self.executor_2 = None
        self.executor_3 = None

        # Retriever 설정을 위한 collection name 저장
        self.collection_name = "nq_corpus"

        print(f"[OK] {self.name} 초기화 완료 (Lazy loading + Shared models)")

    def setup_retriever(self, collection_name: str = "nq_corpus"):
        """Collection name만 저장, 실제 설정은 Executor 로드 시"""
        self.collection_name = collection_name
        print(f"[OK] Retriever 설정 준비 완료 (collection: {collection_name})")

    def _ensure_shared_models_loaded(self):
        """공유 모델들을 최초 1회만 로드"""
        if self.shared_embedding is None or self.shared_llm is None:
            print(f"\n[Shared Models] 공유 모델 로드 중...")
            self.shared_embedding = self.model_manager.get_embedding_model()
            self.shared_llm, self.shared_tokenizer = self.model_manager.get_llm_model()
            print(f"[OK] 공유 모델 로드 완료")

    def _ensure_executor_loaded(self, executor_name: str):
        """필요한 Executor만 lazy loading (공유 모델 재사용)"""
        from src.executors.b1_vanilla_rag import VanillaRAGPipeline
        from src.executors.b2_parallel_fanout import ParallelFanOutPipeline
        from src.executors.b3_sequential_cot import SequentialCoTPipeline

        # 공유 모델이 아직 로드되지 않았다면 로드
        self._ensure_shared_models_loaded()

        if executor_name == "executor_1_standard_rag" and self.executor_1 is None:
            print(f"\n[Lazy Loading] Executor 1 (Vanilla RAG) 로드 중...")
            self.executor_1 = VanillaRAGPipeline(
                shared_embedding_model=self.shared_embedding,
                shared_llm_model=self.shared_llm,
                shared_llm_tokenizer=self.shared_tokenizer
            )
            self.executor_1.setup_retriever(self.collection_name)
            print(f"[OK] Executor 1 준비 완료")

        elif executor_name == "executor_2_multi_hop_react" and self.executor_2 is None:
            print(f"\n[Lazy Loading] Executor 2 (Parallel Fan-Out) 로드 중...")
            self.executor_2 = ParallelFanOutPipeline(
                max_parallel_agents=3,
                shared_embedding_model=self.shared_embedding,
                shared_llm_model=self.shared_llm,
                shared_llm_tokenizer=self.shared_tokenizer
            )
            self.executor_2.setup_retriever(self.collection_name)
            print(f"[OK] Executor 2 준비 완료")

        elif executor_name == "executor_3_corrective_cove" and self.executor_3 is None:
            print(f"\n[Lazy Loading] Executor 3 (Sequential CoT) 로드 중...")
            self.executor_3 = SequentialCoTPipeline(
                max_steps=4,
                shared_embedding_model=self.shared_embedding,
                shared_llm_model=self.shared_llm,
                shared_llm_tokenizer=self.shared_tokenizer
            )
            self.executor_3.setup_retriever(self.collection_name)
            print(f"[OK] Executor 3 준비 완료")

    def invoke(self, question: str) -> Dict[str, Any]:
        import time
        import torch
        import gc

        start_time = time.time()

        # Step 1: Orchestrator 일시 로드 → 전략 선택 → 즉시 메모리 해제
        orchestrator_start = time.time()

        if self.orchestrator is None:
            print(f"[Temp] Orchestrator 로드 중...")
            from src.orchestrator.gemma3 import OrchestratorInference
            temp_orchestrator = OrchestratorInference(
                adapter_dir=self.orchestrator_adapter_dir,
                use_quantization=self.orchestrator_use_quantization
            )
        else:
            temp_orchestrator = self.orchestrator

        # 전략 선택
        strategy_raw = temp_orchestrator.predict(question).upper()

        orchestrator_latency = time.time() - orchestrator_start

        # Orchestrator 메모리 해제 (매우 중요!)
        if self.orchestrator is None:  # 일시 로드한 경우만
            print(f"[Temp] Orchestrator 메모리 해제 중... (전략: {strategy_raw})")
            del temp_orchestrator
            torch.cuda.empty_cache()
            gc.collect()

        # 전략에 따라 Executor 선택
        if strategy_raw == "DIRECT":
            selected_executor = "executor_1_standard_rag"
        elif strategy_raw == "PARALLEL":
            selected_executor = "executor_2_multi_hop_react"
        elif strategy_raw == "SEQUENTIAL":
            selected_executor = "executor_3_corrective_cove"
        else:
            # 기본값: DIRECT
            selected_executor = "executor_1_standard_rag"
            strategy_raw = "DIRECT"

        # Step 2: 선택된 Executor만 lazy loading
        executor_start = time.time()
        self._ensure_executor_loaded(selected_executor)

        # 선택된 Executor 실행
        if selected_executor == "executor_1_standard_rag":
            result = self.executor_1.invoke(question, return_dict=True)
            answer = result["answer"]
            strategy = "DIRECT"
            tokens = result.get("cost_tokens", len(answer) // 4)
            metadata = {"executor": "Executor 1"}

        elif selected_executor == "executor_2_multi_hop_react":
            result = self.executor_2.invoke(question)
            answer = result["final_answer"]
            strategy = "PARALLEL"
            tokens = sum(len(a["answer"]) // 4 for a in result["agent_results"]) + len(answer) // 4
            metadata = {
                "executor": "Executor 2",
                "num_agents": len(result["agent_results"])
            }
        else:  # executor_3_corrective_cove
            result = self.executor_3.invoke(question)
            answer = result["final_answer"]
            strategy = "SEQUENTIAL"
            tokens = sum(len(s["answer"]) // 4 for s in result["reasoning_steps"]) + len(answer) // 4
            metadata = {
                "executor": "Executor 3",
                "num_steps": len(result["reasoning_steps"])
            }

        total_latency = time.time() - start_time
        executor_latency = time.time() - executor_start

        return {
            "system": self.name,
            "strategy": strategy,
            "question": question,
            "answer": answer,
            "latency": total_latency,
            "orchestrator_latency": orchestrator_latency,
            "executor_latency": executor_latency,
            "cost_tokens": tokens,
            "orchestrator_cost": 0.0,  # Fine-tuned model, no API cost
            "metadata": metadata
        }
