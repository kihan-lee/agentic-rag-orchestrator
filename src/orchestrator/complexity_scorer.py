"""
Query Complexity Scorer - Mathematical Metrics
Shannon Entropy + Graph Complexity 기반 쿼리 복잡도 측정
"""

import math
from collections import Counter
from typing import Dict, Literal


class ComplexityScorer:
    """
    수학적 지표 기반 쿼리 복잡도 측정

    지원 메트릭:
    - shannon: Shannon Entropy (정보 밀도)
    - graph: Graph Complexity (구조 복잡도)
    - dual: Shannon + Graph 결합 (기본값)
    """

    def __init__(
        self,
        metric: Literal['shannon', 'graph', 'dual'] = 'dual',
        alpha: float = 0.1,
        beta: float = 0.9
    ):
        """
        Args:
            metric: 사용할 복잡도 메트릭
            alpha: Shannon Entropy 가중치 (dual 모드에서만 사용, 기본값 0.1)
            beta: Graph Complexity 가중치 (dual 모드에서만 사용, 기본값 0.9)
        """
        self.metric = metric
        self.alpha = alpha
        self.beta = beta

        # 가중치 검증 (dual 모드)
        if metric == 'dual' and abs(alpha + beta - 1.0) > 0.01:
            raise ValueError(f"alpha + beta must equal 1.0, got {alpha + beta}")

    def shannon_entropy(self, query: str) -> float:
        """
        Shannon Entropy 계산 (0~10 스케일)

        H(Q) = -Σ p(wᵢ) log₂ p(wᵢ)

        짧은 쿼리의 경우 단어 수에 따라 페널티를 적용하여
        더 현실적인 복잡도 점수를 생성

        Args:
            query: 입력 쿼리

        Returns:
            엔트로피 점수 (0~10)
        """
        words = query.lower().split()

        if len(words) <= 1:
            return 0.0

        # 단어 빈도 계산
        freq = Counter(words)
        total = len(words)

        # 엔트로피 계산
        entropy = 0.0
        for count in freq.values():
            p = count / total
            if p > 0:
                entropy -= p * math.log2(p)

        # 정규화: 최대 엔트로피 = log₂(n)
        max_entropy = math.log2(total)
        normalized = entropy / max_entropy if max_entropy > 0 else 0

        # 짧은 쿼리 페널티: 단어 수가 적으면 복잡도 낮춤
        # 3단어 이하: 큰 페널티
        # 4-7단어: 중간 페널티
        # 8단어 이상: 페널티 없음
        if total <= 3:
            length_factor = 0.3  # 매우 짧음 → 단순 질문
        elif total <= 5:
            length_factor = 0.5  # 짧음
        elif total <= 8:
            length_factor = 0.7  # 중간
        else:
            length_factor = 1.0  # 충분히 김

        # 최종 점수 = 정규화된 엔트로피 × 길이 팩터
        score = normalized * length_factor * 10

        return score

    def graph_complexity(self, query: str) -> float:
        """
        Graph Complexity 계산 (0~10 스케일)

        G(Q) = |E| + diameter(G)

        - |E|: 관계 개수 (edges)
        - diameter(G): 최장 경로 길이

        Args:
            query: 입력 쿼리

        Returns:
            그래프 복잡도 점수 (0~10)
        """
        query_lower = query.lower()

        # ===== Edges: 관계 개수 =====
        # 명시적 관계 표지어
        relation_markers = [
            'compare', 'versus', 'vs', 'vs.',
            'and', 'or', 'but',
            'lead to', 'cause', 'result in',
            'through', 'by', 'with',
            'between', 'among'
        ]

        num_edges = sum(1 for marker in relation_markers if marker in query_lower)

        # 쉼표도 관계로 카운트
        num_edges += query.count(',')

        # ===== Diameter: 그래프 직경 (최장 경로) =====
        # 인과 체인 깊이 측정
        causal_chain_markers = [
            'lead to', 'result in', 'cause',
            'through', 'then', 'therefore'
        ]
        causal_depth = sum(1 for marker in causal_chain_markers if marker in query_lower)

        # 종속절 (nested structure)
        subordinators = [
            'because', 'although', 'while', 'if',
            'when', 'that', 'which'
        ]
        nesting_depth = sum(1 for sub in subordinators if sub in query_lower)

        diameter = causal_depth + nesting_depth + 1  # +1 for root

        # ===== Graph Complexity =====
        # G = edges + diameter
        graph_score = num_edges + diameter

        # 0~10 스케일로 정규화
        # 스케일 조정: /1.0 으로 변경하여 점수를 더 크게 만듦
        normalized = min(graph_score / 1.0, 10.0)

        return normalized

    def score(self, query: str) -> Dict[str, float]:
        """
        복잡도 점수 계산

        Args:
            query: 입력 쿼리

        Returns:
            {
                'entropy': float,       # Shannon Entropy 점수
                'graph': float,         # Graph Complexity 점수
                'total': float,         # 최종 복잡도 점수
                'strategy': str         # 추천 전략
            }
        """
        # 각 메트릭 계산
        H = self.shannon_entropy(query)
        G = self.graph_complexity(query)

        # 메트릭에 따라 총점 계산
        if self.metric == 'shannon':
            C = H
        elif self.metric == 'graph':
            C = G
        elif self.metric == 'dual':
            C = self.alpha * H + self.beta * G
        else:
            raise ValueError(f"Unknown metric: {self.metric}")

        # 전략 매핑
        strategy = self._map_to_strategy(C)

        return {
            'entropy': round(H, 2),
            'graph': round(G, 2),
            'total': round(C, 2),
            'strategy': strategy
        }

    def predict(self, query: str) -> str:
        """
        쿼리에 대한 전략 예측 (간편 메서드)

        Args:
            query: 입력 쿼리

        Returns:
            전략 문자열 (DIRECT/PARALLEL/SEQUENTIAL)
        """
        result = self.score(query)
        return result['strategy']

    def _map_to_strategy(self, score: float) -> str:
        """
        복잡도 점수를 전략으로 매핑

        Args:
            score: 복잡도 점수 (0~10)

        Returns:
            전략 문자열
        """
        if score <= 3.0:
            return "DIRECT"
        elif score <= 6.0:
            return "PARALLEL"
        else:
            return "SEQUENTIAL"


def test_complexity_scorer():
    """복잡도 측정 시스템 테스트"""

    test_queries = [
        "What is Paris?",
        "What is the capital of France?",
        "Compare Python and Java",
        "What are the advantages of solar energy?",
        "How did the Industrial Revolution lead to urbanization through economic transformation?",
        "Compare renewable energy sources including solar, wind, and hydroelectric power",
        "Explain how climate change causes biodiversity loss through habitat destruction"
    ]

    print("="*80)
    print("Complexity Scorer Test")
    print("="*80)

    for metric in ['shannon', 'graph', 'dual']:
        print(f"\n{'='*80}")
        print(f"Metric: {metric.upper()}")
        print(f"{'='*80}")

        scorer = ComplexityScorer(metric=metric)

        for query in test_queries:
            result = scorer.score(query)

            print(f"\nQuery: {query[:60]}...")
            print(f"  Entropy: {result['entropy']:5.2f} | Graph: {result['graph']:5.2f} | Total: {result['total']:5.2f}")
            print(f"  → Strategy: {result['strategy']}")


if __name__ == "__main__":
    test_complexity_scorer()
