from typing import List, Dict, Any, Optional
import time
from dataclasses import dataclass

from langchain_core.prompts import ChatPromptTemplate
from langchain.schema.output_parser import StrOutputParser


@dataclass
class EvaluationResult:
    question: str
    system_name: str
    strategy: str
    answer: str
    latency: float
    cost_tokens: int
    quality_score: float
    quality_breakdown: Dict[str, float]
    metadata: Dict[str, Any]
    complexity_entropy: Optional[float] = None
    complexity_graph: Optional[float] = None
    complexity_total: Optional[float] = None
    complexity_predicted_strategy: Optional[str] = None


class LLMJudge:
    def __init__(self, judge_model_id: str = None):
        from src.settings import config
        from src.models.model_loader import load_judge_model

        self.judge_model_id = judge_model_id or config.settings.evaluation_settings.judge_model_id
        self.llm = None
        self.tokenizer = None
        self._load_judge_model()

    def _load_judge_model(self):
        """공통 모델 로더 사용"""
        from src.models.model_loader import load_judge_model
        self.llm, self.tokenizer = load_judge_model(self.judge_model_id)

    def evaluate_answer(
        self,
        question: str,
        answer: str,
        reference_context: Optional[str] = None
    ) -> Dict[str, Any]:
        evaluation_prompt ="""You are an expert evaluator of question-answering systems.
Evaluate the given answer based on the following criteria:

1. **Relevance** (1-5): How well does the answer address the question?
2. **Faithfulness** (1-5): Is the answer factually accurate and consistent?
3. **Completeness** (1-5): Does the answer fully cover all aspects of the question?

### Question:
{question}

### Answer to Evaluate:
{answer}

### Evaluation Instructions:
- Provide scores from 1 (worst) to 5 (best) for each criterion
- Provide brief reasoning for each score
- Calculate an overall score as the average of the three scores

### Output Format:
Relevance: [score]/5 - [brief reason]
Faithfulness: [score]/5 - [brief reason]
Completeness: [score]/5 - [brief reason]
Overall Score: [average]/5

### Your Evaluation:
"""

        prompt = ChatPromptTemplate.from_template(evaluation_prompt)

        chain = (
            prompt
            | self.llm
            | StrOutputParser()
        )

        evaluation_text = chain.invoke({
            "question": question,
            "answer": answer
        })

        scores = self._parse_evaluation(evaluation_text)

        return scores

    def _parse_evaluation(self, evaluation_text: str) -> Dict[str, Any]:
        import re

        scores = {
            "relevance": 3.0,
            "faithfulness": 3.0,
            "completeness": 3.0,
            "overall_score": 3.0,
            "reasoning": evaluation_text
        }

        relevance_match = re.search(r"Relevance:\s*(\d+(?:\.\d+)?)", evaluation_text, re.IGNORECASE)
        if relevance_match:
            scores["relevance"] = float(relevance_match.group(1))

        faithfulness_match = re.search(r"Faithfulness:\s*(\d+(?:\.\d+)?)", evaluation_text, re.IGNORECASE)
        if faithfulness_match:
            scores["faithfulness"] = float(faithfulness_match.group(1))

        completeness_match = re.search(r"Completeness:\s*(\d+(?:\.\d+)?)", evaluation_text, re.IGNORECASE)
        if completeness_match:
            scores["completeness"] = float(completeness_match.group(1))

        scores["overall_score"] = (
            scores["relevance"] + scores["faithfulness"] + scores["completeness"]
        ) / 3.0

        return scores


class SystemEvaluator:
    def __init__(self, use_llm_judge: bool = True):
        self.use_llm_judge = use_llm_judge
        self.judge = LLMJudge() if use_llm_judge else None

    def evaluate_system(
        self,
        system: Any,
        test_queries: List[str],
        ground_truths: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        print(f"\n{'='*80}")
        print(f"{system.name} 평가 시작")
        print(f"{'='*80}")

        results = []

        for i, question in enumerate(test_queries, 1):
            print(f"\n[{i}/{len(test_queries)}] {question[:60]}...")

            start_time = time.time()
            response = system.invoke(question)
            execution_time = time.time() - start_time

            if self.use_llm_judge and self.judge:
                quality_eval = self.judge.evaluate_answer(question, response["answer"])
            else:
                quality_eval = {
                    "overall_score": 0.0,
                    "relevance": 0.0,
                    "faithfulness": 0.0,
                    "completeness": 0.0,
                    "reasoning": "LLM Judge not used"
                }

            # 복잡도 메트릭 추출
            metadata = response.get("metadata", {})

            eval_result = EvaluationResult(
                question=question,
                system_name=response["system"],
                strategy=response["strategy"],
                answer=response["answer"],
                latency=response["latency"],
                cost_tokens=response["cost_tokens"],
                quality_score=quality_eval["overall_score"],
                quality_breakdown={
                    "relevance": quality_eval["relevance"],
                    "faithfulness": quality_eval["faithfulness"],
                    "completeness": quality_eval["completeness"]
                },
                metadata=metadata,
                complexity_entropy=metadata.get("complexity_entropy"),
                complexity_graph=metadata.get("complexity_graph"),
                complexity_total=metadata.get("complexity_total"),
                complexity_predicted_strategy=metadata.get("complexity_predicted_strategy")
            )

            results.append(eval_result)

            print(f"  지연: {eval_result.latency:.2f}s | 토큰: {eval_result.cost_tokens} | 품질: {eval_result.quality_score:.2f}/5")

        summary = self._compute_summary(results)

        print(f"\n{'='*80}")
        print(f"{system.name} 평가 완료")
        print(f"{'='*80}")

        return {
            "system_name": system.name,
            "results": results,
            "summary": summary
        }

    def _compute_summary(self, results: List[EvaluationResult]) -> Dict[str, float]:
        n = len(results)

        avg_latency = sum(r.latency for r in results) / n
        avg_cost = sum(r.cost_tokens for r in results) / n
        avg_quality = sum(r.quality_score for r in results) / n

        # Normalized Harmonic Mean EQS
        # 1) 품질 정규화 (0-1)
        q_norm = avg_quality / 5.0

        # 2) 효율성 정규화 (latency 낮을수록 높은 점수)
        e_norm = 1 / (1 + avg_latency)

        # 3) 비용 효율성 정규화 (cost 낮을수록 높은 점수)
        c_norm = 1 / (1 + avg_cost / 1000)

        # 4) 조화평균 (0-1 범위, 모든 지표가 균형있게 좋아야 높은 점수)
        eqs = 3 / (1/q_norm + 1/e_norm + 1/c_norm) if q_norm > 0 and e_norm > 0 and c_norm > 0 else 0.0

        return {
            "avg_latency": avg_latency,
            "avg_cost_tokens": avg_cost,
            "avg_quality_score": avg_quality,
            "eqs": eqs,
            "num_queries": n
        }


def compare_systems(
    systems: List[Any],
    test_queries: List[str],
    use_llm_judge: bool = False
) -> Dict[str, Any]:
    evaluator = SystemEvaluator(use_llm_judge=use_llm_judge)

    comparison_results = {}

    for system in systems:
        eval_result = evaluator.evaluate_system(system, test_queries)
        comparison_results[system.name] = eval_result

    return comparison_results
