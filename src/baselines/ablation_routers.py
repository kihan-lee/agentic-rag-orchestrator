"""
Ablation Study를 위한 라우터들
- RandomRouter: 무작위로 전략 선택
- RuleBasedRouter: 규칙 기반으로 전략 선택 (키워드, 쿼리 길이 등)
- ScoreBasedRouter: 수학적 복잡도 점수 기반으로 전략 선택
"""

import random
from typing import Dict, Any
from src.models.model_loader import SharedModelManager
from src.executors.b1_vanilla_rag import VanillaRAGPipeline
from src.executors.b2_parallel_fanout import ParallelFanOutPipeline
from src.executors.b3_sequential_cot import SequentialCoTPipeline
from src.orchestrator.score_based_orchestrator import ScoreBasedOrchestrator


class RandomRouter:
    """무작위로 전략을 선택하는 베이스라인"""

    def __init__(self):
        self.name = "Random Router"
        self.strategies = ["DIRECT", "PARALLEL", "SEQUENTIAL"]

        # 공유 모델 매니저
        model_manager = SharedModelManager()
        embedding_model = model_manager.get_embedding_model()
        llm_model, llm_tokenizer = model_manager.get_llm_model()

        # 3개 Executor 준비
        self.executor_direct = VanillaRAGPipeline(
            shared_embedding_model=embedding_model,
            shared_llm_model=llm_model,
            shared_llm_tokenizer=llm_tokenizer
        )

        self.executor_parallel = ParallelFanOutPipeline(
            max_parallel_agents=3,
            shared_embedding_model=embedding_model,
            shared_llm_model=llm_model,
            shared_llm_tokenizer=llm_tokenizer
        )

        self.executor_sequential = SequentialCoTPipeline(
            max_steps=4,
            shared_embedding_model=embedding_model,
            shared_llm_model=llm_model,
            shared_llm_tokenizer=llm_tokenizer
        )

        print(f"[OK] {self.name} 초기화 완료")

    def setup_retriever(self, collection_name: str = "nq_corpus"):
        """Retriever 설정"""
        print(f"Vector DB '{collection_name}' 연결 중...")
        self.executor_direct.setup_retriever(collection_name)
        self.executor_parallel.setup_retriever(collection_name)
        self.executor_sequential.setup_retriever(collection_name)
        print(f"[OK] Retriever 준비 완료 (All Executors)")

    def invoke(self, question: str) -> Dict[str, Any]:
        """무작위로 전략 선택 후 실행"""
        import time

        start_time = time.time()

        # 무작위로 전략 선택
        strategy = random.choice(self.strategies)

        # 선택된 Executor 실행
        if strategy == "DIRECT":
            result = self.executor_direct.invoke(question, return_dict=True)
        elif strategy == "PARALLEL":
            result = self.executor_parallel.invoke(question)
            result["strategy"] = "PARALLEL"
        else:  # SEQUENTIAL
            result = self.executor_sequential.invoke(question)
            result["strategy"] = "SEQUENTIAL"

        result["latency"] = time.time() - start_time
        result["system"] = self.name

        return result


class RuleBasedRouter:
    """규칙 기반으로 전략을 선택하는 베이스라인"""

    def __init__(self):
        self.name = "Rule-Based Router"

        # 키워드 기반 규칙
        self.direct_keywords = [
            "who", "what", "where", "when", "which",
            "누구", "무엇", "어디", "언제", "어느"
        ]

        self.parallel_keywords = [
            "compare", "difference", "versus", "vs", "both",
            "비교", "차이", "둘 다", "모두"
        ]

        self.sequential_keywords = [
            "why", "how", "explain", "reason", "because",
            "왜", "어떻게", "설명", "이유"
        ]

        # 공유 모델 매니저
        model_manager = SharedModelManager()
        embedding_model = model_manager.get_embedding_model()
        llm_model, llm_tokenizer = model_manager.get_llm_model()

        # 3개 Executor 준비
        self.executor_direct = VanillaRAGPipeline(
            shared_embedding_model=embedding_model,
            shared_llm_model=llm_model,
            shared_llm_tokenizer=llm_tokenizer
        )

        self.executor_parallel = ParallelFanOutPipeline(
            max_parallel_agents=3,
            shared_embedding_model=embedding_model,
            shared_llm_model=llm_model,
            shared_llm_tokenizer=llm_tokenizer
        )

        self.executor_sequential = SequentialCoTPipeline(
            max_steps=4,
            shared_embedding_model=embedding_model,
            shared_llm_model=llm_model,
            shared_llm_tokenizer=llm_tokenizer
        )

        print(f"[OK] {self.name} 초기화 완료")

    def setup_retriever(self, collection_name: str = "nq_corpus"):
        """Retriever 설정"""
        print(f"Vector DB '{collection_name}' 연결 중...")
        self.executor_direct.setup_retriever(collection_name)
        self.executor_parallel.setup_retriever(collection_name)
        self.executor_sequential.setup_retriever(collection_name)
        print(f"[OK] Retriever 준비 완료 (All Executors)")

    def _route(self, question: str) -> str:
        """규칙 기반으로 전략 선택"""
        question_lower = question.lower()

        # 1. Parallel 키워드 확인
        if any(kw in question_lower for kw in self.parallel_keywords):
            return "PARALLEL"

        # 2. Sequential 키워드 확인
        if any(kw in question_lower for kw in self.sequential_keywords):
            return "SEQUENTIAL"

        # 3. Direct 키워드 확인
        if any(kw in question_lower for kw in self.direct_keywords):
            return "DIRECT"

        # 4. 쿼리 길이 기반 (fallback)
        word_count = len(question.split())
        if word_count <= 8:
            return "DIRECT"
        elif word_count <= 15:
            return "PARALLEL"
        else:
            return "SEQUENTIAL"

    def invoke(self, question: str) -> Dict[str, Any]:
        """규칙 기반으로 전략 선택 후 실행"""
        import time

        start_time = time.time()

        # 규칙 기반으로 전략 선택
        strategy = self._route(question)

        # 선택된 Executor 실행
        if strategy == "DIRECT":
            result = self.executor_direct.invoke(question, return_dict=True)
        elif strategy == "PARALLEL":
            result = self.executor_parallel.invoke(question)
            result["strategy"] = "PARALLEL"
        else:  # SEQUENTIAL
            result = self.executor_sequential.invoke(question)
            result["strategy"] = "SEQUENTIAL"

        result["latency"] = time.time() - start_time
        result["system"] = self.name

        return result


class ScoreBasedRouter:
    """수학적 복잡도 점수 기반으로 전략을 선택하는 베이스라인"""

    def __init__(self):
        self.name = "Score-Based Router"

        # 복잡도 점수 기반 orchestrator
        self.orchestrator = ScoreBasedOrchestrator(
            metric='dual',
            alpha=0.1,
            beta=0.9,
            direct_threshold=3.0,
            parallel_threshold=6.0
        )

        # 공유 모델 매니저
        model_manager = SharedModelManager()
        embedding_model = model_manager.get_embedding_model()
        llm_model, llm_tokenizer = model_manager.get_llm_model()

        # 3개 Executor 준비
        self.executor_direct = VanillaRAGPipeline(
            shared_embedding_model=embedding_model,
            shared_llm_model=llm_model,
            shared_llm_tokenizer=llm_tokenizer
        )

        self.executor_parallel = ParallelFanOutPipeline(
            max_parallel_agents=3,
            shared_embedding_model=embedding_model,
            shared_llm_model=llm_model,
            shared_llm_tokenizer=llm_tokenizer
        )

        self.executor_sequential = SequentialCoTPipeline(
            max_steps=4,
            shared_embedding_model=embedding_model,
            shared_llm_model=llm_model,
            shared_llm_tokenizer=llm_tokenizer
        )

        print(f"[OK] {self.name} 초기화 완료")

    def setup_retriever(self, collection_name: str = "nq_corpus"):
        """Retriever 설정"""
        print(f"Vector DB '{collection_name}' 연결 중...")
        self.executor_direct.setup_retriever(collection_name)
        self.executor_parallel.setup_retriever(collection_name)
        self.executor_sequential.setup_retriever(collection_name)
        print(f"[OK] Retriever 준비 완료 (All Executors)")

    def invoke(self, question: str) -> Dict[str, Any]:
        """복잡도 점수 기반으로 전략 선택 후 실행"""
        import time

        start_time = time.time()

        # 복잡도 점수로 전략 선택
        routing_result = self.orchestrator.route_with_score(question)
        strategy = routing_result['strategy']

        # 선택된 Executor 실행
        if strategy == "DIRECT":
            result = self.executor_direct.invoke(question, return_dict=True)
        elif strategy == "PARALLEL":
            result = self.executor_parallel.invoke(question)
            result["strategy"] = "PARALLEL"
        else:  # SEQUENTIAL
            result = self.executor_sequential.invoke(question)
            result["strategy"] = "SEQUENTIAL"

        result["latency"] = time.time() - start_time
        result["system"] = self.name

        # 복잡도 메트릭 추가
        result["complexity_entropy"] = routing_result['complexity_entropy']
        result["complexity_graph"] = routing_result['complexity_graph']
        result["complexity_total"] = routing_result['complexity_total']

        return result
