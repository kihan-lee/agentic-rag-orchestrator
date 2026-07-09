"""
AdaptiveRAG (Large Action Orchestrator) System
학습된 Orchestrator를 사용한 적응형 RAG 시스템
"""

from typing import Dict, Any, Optional
import time

from src.orchestrator.gemma3 import OrchestratorInference
from src.orchestrator.complexity_scorer import ComplexityScorer
from src.executors.b1_vanilla_rag import VanillaRAGPipeline
from src.executors.b2_parallel_fanout import ParallelFanOutPipeline
from src.executors.b3_sequential_cot import SequentialCoTPipeline
from src.models.model_loader import SharedModelManager


class AdaptiveRAGSystem:
    """
    AdaptiveRAG System: Adaptive RAG with Learned Orchestrator

    쿼리 복잡도에 따라 최적의 실행 전략을 동적으로 선택:
    - DIRECT: Vanilla RAG (단순 검색+생성)
    - PARALLEL: Multi-Agent Parallel Reasoning
    - SEQUENTIAL: Chain-of-Thought Sequential Reasoning
    """

    def __init__(
        self,
        orchestrator_adapter_dir: Optional[str] = None,
        use_quantization: bool = False,
        max_parallel_agents: int = 3,
        max_sequential_steps: int = 3
    ):
        """
        Args:
            orchestrator_adapter_dir: Orchestrator 어댑터 경로
            use_quantization: 양자화 사용 여부 (False 권장)
            max_parallel_agents: Parallel 전략 최대 에이전트 수
            max_sequential_steps: Sequential 전략 최대 스텝 수
        """
        self.name = "AdaptiveRAG System"

        print("="*80)
        print("AdaptiveRAG System 초기화")
        print("="*80)

        # 1. Orchestrator 로드
        print("\n[1/4] Orchestrator 로드 중...")
        self.orchestrator = OrchestratorInference(
            adapter_dir=orchestrator_adapter_dir,
            use_quantization=use_quantization
        )
        print("[OK] Orchestrator 준비 완료")

        # 2. 공유 모델 매니저 초기화
        print("\n[2/4] 공유 모델 매니저 초기화 중...")
        self.model_manager = SharedModelManager()
        embedding_model = self.model_manager.get_embedding_model()
        llm_model, llm_tokenizer = self.model_manager.get_llm_model()
        print("[OK] 공유 모델 준비 완료")

        # 3. Executor 파이프라인 초기화
        print("\n[3/4] Executor 파이프라인 초기화 중...")

        # Executor 1: DIRECT (Vanilla RAG)
        self.executor_direct = VanillaRAGPipeline(
            shared_embedding_model=embedding_model,
            shared_llm_model=llm_model,
            shared_llm_tokenizer=llm_tokenizer
        )

        # Executor 2: PARALLEL (Multi-Agent)
        self.executor_parallel = ParallelFanOutPipeline(
            max_parallel_agents=max_parallel_agents,
            shared_embedding_model=embedding_model,
            shared_llm_model=llm_model,
            shared_llm_tokenizer=llm_tokenizer
        )

        # Executor 3: SEQUENTIAL (Chain-of-Thought)
        self.executor_sequential = SequentialCoTPipeline(
            max_steps=max_sequential_steps,
            shared_embedding_model=embedding_model,
            shared_llm_model=llm_model,
            shared_llm_tokenizer=llm_tokenizer
        )
        print("[OK] 모든 Executor 준비 완료")

        # 4. Retriever 설정
        print("\n[4/4] Vector DB 연결 중...")
        self.executor_direct.setup_retriever()
        self.executor_parallel.setup_retriever()
        self.executor_sequential.setup_retriever()
        print("[OK] Vector DB 연결 완료")

        print("\n" + "="*80)
        print("AdaptiveRAG System 초기화 완료!")
        print("="*80)

        # 통계
        self.stats = {
            "total_queries": 0,
            "strategy_counts": {"DIRECT": 0, "PARALLEL": 0, "SEQUENTIAL": 0},
            "total_latency": 0.0,
            "total_tokens": 0
        }

    def invoke(self, question: str, verbose: bool = True) -> Dict[str, Any]:
        """
        쿼리 실행 (Orchestrator → Executor)

        Args:
            question: 사용자 질문
            verbose: 중간 과정 출력 여부

        Returns:
            {
                "system": "AdaptiveRAG System",
                "question": str,
                "strategy": "DIRECT" | "PARALLEL" | "SEQUENTIAL",
                "answer": str,
                "latency": float,
                "cost_tokens": int,
                "metadata": dict
            }
        """
        start_time = time.time()

        # 1. Orchestrator: 전략 결정
        if verbose:
            print(f"\n[Orchestrator] 전략 결정 중...")

        routing_start = time.time()
        strategy = self.orchestrator.predict(question).upper()
        routing_time = time.time() - routing_start

        # 복잡도 점수 계산 (로깅용)
        # Shannon 0.1 + Graph 0.9 (구조적 복잡도 중심)
        complexity_scorer = ComplexityScorer(metric='dual', alpha=0.1, beta=0.9)
        complexity_metrics = complexity_scorer.score(question)

        if verbose:
            print(f"[Orchestrator] 선택된 전략: {strategy} ({routing_time:.3f}s)")
            print(f"[Complexity] Entropy={complexity_metrics['entropy']:.2f}, Graph={complexity_metrics['graph']:.2f}, Total={complexity_metrics['total']:.2f}")

        # 2. Executor: 전략에 따른 실행
        exec_start = time.time()

        if strategy == "DIRECT":
            result = self.executor_direct.invoke(question)
            answer = result["answer"]
            exec_metadata = {
                "retrieved_docs": len(result.get("context", [])),
                "executor_latency": result.get("latency", 0)
            }

        elif strategy == "PARALLEL":
            result = self.executor_parallel.invoke(question)
            answer = result["final_answer"]
            exec_metadata = {
                "num_agents": len(result["agent_results"]),
                "max_agent_latency": result["max_agent_latency"],
                "executor_latency": result["total_latency"]
            }

        elif strategy == "SEQUENTIAL":
            result = self.executor_sequential.invoke(question)
            answer = result["final_answer"]
            exec_metadata = {
                "num_steps": len(result["steps"]),
                "executor_latency": result["total_latency"]
            }

        else:
            # Fallback to DIRECT
            if verbose:
                print(f"[WARNING] Unknown strategy '{strategy}', fallback to DIRECT")
            result = self.executor_direct.invoke(question)
            answer = result["answer"]
            strategy = "DIRECT"
            exec_metadata = {}

        exec_time = time.time() - exec_start
        total_latency = time.time() - start_time

        # 3. 토큰 사용량 추정
        cost_tokens = self._estimate_tokens(answer, strategy, exec_metadata)

        # 4. 통계 업데이트
        self.stats["total_queries"] += 1
        self.stats["strategy_counts"][strategy] += 1
        self.stats["total_latency"] += total_latency
        self.stats["total_tokens"] += cost_tokens

        if verbose:
            print(f"[Executor] 실행 완료 ({exec_time:.3f}s)")
            print(f"[AdaptiveRAG] 총 지연시간: {total_latency:.3f}s")

        return {
            "system": self.name,
            "question": question,
            "strategy": strategy,
            "answer": answer,
            "latency": total_latency,
            "cost_tokens": cost_tokens,
            "metadata": {
                "routing_time": routing_time,
                "execution_time": exec_time,
                "complexity_entropy": complexity_metrics['entropy'],
                "complexity_graph": complexity_metrics['graph'],
                "complexity_total": complexity_metrics['total'],
                "complexity_predicted_strategy": complexity_metrics['strategy'],
                **exec_metadata
            }
        }

    def _estimate_tokens(
        self,
        answer: str,
        strategy: str,
        metadata: Dict[str, Any]
    ) -> int:
        """토큰 사용량 추정 (간단한 휴리스틱)"""
        # 답변 토큰 (4 chars ≈ 1 token)
        answer_tokens = len(answer) // 4

        # 전략별 오버헤드
        if strategy == "DIRECT":
            overhead = 100  # 단순 RAG
        elif strategy == "PARALLEL":
            # 여러 에이전트 사용
            num_agents = metadata.get("num_agents", 3)
            overhead = 300 * num_agents
        elif strategy == "SEQUENTIAL":
            # 여러 단계 사용
            num_steps = metadata.get("num_steps", 3)
            overhead = 200 * num_steps
        else:
            overhead = 100

        return answer_tokens + overhead

    def get_stats(self) -> Dict[str, Any]:
        """시스템 통계 반환"""
        return {
            **self.stats,
            "avg_latency": (
                self.stats["total_latency"] / self.stats["total_queries"]
                if self.stats["total_queries"] > 0 else 0
            ),
            "avg_tokens": (
                self.stats["total_tokens"] / self.stats["total_queries"]
                if self.stats["total_queries"] > 0 else 0
            )
        }

    def print_stats(self):
        """통계 출력"""
        stats = self.get_stats()
        print("\n" + "="*80)
        print("AdaptiveRAG System 통계")
        print("="*80)
        print(f"총 쿼리 수: {stats['total_queries']}")
        print(f"평균 지연시간: {stats['avg_latency']:.3f}s")
        print(f"평균 토큰 사용: {stats['avg_tokens']:.0f}")
        print(f"\n전략 분포:")
        for strategy, count in stats['strategy_counts'].items():
            ratio = count / stats['total_queries'] * 100 if stats['total_queries'] > 0 else 0
            print(f"  {strategy}: {count}회 ({ratio:.1f}%)")
        print("="*80)

    def get_params(self) -> Dict[str, Any]:
        """시스템 파라미터 반환 (MLflow 로깅용)"""
        return {
            "orchestrator_model": "gemma-3-1b-it",
            "use_quantization": False,
            "max_parallel_agents": 3,
            "max_sequential_steps": 3,
            "num_executors": 3
        }


if __name__ == "__main__":
    # 간단한 테스트
    rag = AdaptiveRAGSystem(
        orchestrator_adapter_dir="./orchestrator_adapter_1b_10k_v2",
        use_quantization=False
    )

    test_queries = [
        "What is the capital of France?",
        "Compare renewable energy sources",
        "How did the Industrial Revolution lead to urbanization?"
    ]

    for query in test_queries:
        print(f"\n{'='*80}")
        print(f"Query: {query}")
        print('='*80)
        result = rag.invoke(query, verbose=True)
        print(f"\nAnswer: {result['answer'][:200]}...")

    rag.print_stats()
