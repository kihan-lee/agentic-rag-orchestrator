"""
Score-based Orchestrator
수학적 복잡도 점수로 전략 결정 (Rule-based의 대안)
"""
from typing import Literal
from .complexity_scorer import ComplexityScorer

StrategyType = Literal["DIRECT", "PARALLEL", "SEQUENTIAL"]


class ScoreBasedOrchestrator:
    """
    복잡도 점수 기반 Orchestrator

    Shannon Entropy + Graph Complexity 조합으로 전략 결정
    - DIRECT: 0 <= score < 3.0
    - PARALLEL: 3.0 <= score < 6.0
    - SEQUENTIAL: 6.0 <= score <= 10.0
    """

    def __init__(
        self,
        metric: str = 'dual',
        alpha: float = 0.1,
        beta: float = 0.9,
        direct_threshold: float = 3.0,
        parallel_threshold: float = 6.0
    ):
        """
        Args:
            metric: 'shannon', 'graph', 'dual'
            alpha: Shannon 가중치 (dual 사용시)
            beta: Graph 가중치 (dual 사용시)
            direct_threshold: DIRECT 상한
            parallel_threshold: PARALLEL 상한 (SEQUENTIAL 하한)
        """
        self.scorer = ComplexityScorer(metric=metric, alpha=alpha, beta=beta)
        self.direct_threshold = direct_threshold
        self.parallel_threshold = parallel_threshold

    def route(self, query: str) -> StrategyType:
        """
        쿼리 복잡도 점수로 전략 결정

        Args:
            query: 입력 질문

        Returns:
            전략: "DIRECT", "PARALLEL", "SEQUENTIAL"
        """
        metrics = self.scorer.score(query)
        score = metrics['total']

        if score < self.direct_threshold:
            return "DIRECT"
        elif score < self.parallel_threshold:
            return "PARALLEL"
        else:
            return "SEQUENTIAL"

    def route_with_score(self, query: str) -> dict:
        """
        전략 + 복잡도 메트릭 반환

        Returns:
            {
                'strategy': str,
                'complexity_entropy': float,
                'complexity_graph': float,
                'complexity_total': float
            }
        """
        metrics = self.scorer.score(query)
        score = metrics['total']

        if score < self.direct_threshold:
            strategy = "DIRECT"
        elif score < self.parallel_threshold:
            strategy = "PARALLEL"
        else:
            strategy = "SEQUENTIAL"

        return {
            'strategy': strategy,
            'complexity_entropy': metrics['entropy'],
            'complexity_graph': metrics['graph'],
            'complexity_total': metrics['total']
        }
