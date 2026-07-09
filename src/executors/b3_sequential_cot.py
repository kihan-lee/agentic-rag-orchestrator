from typing import List, Dict, Any, Optional
import time

from langchain_core.prompts import ChatPromptTemplate
from langchain.schema.output_parser import StrOutputParser
from langchain.schema.runnable import RunnablePassthrough
from langchain_chroma import Chroma

from src.settings import config
from src.models.model_loader import load_embedding_model, load_llm_model


class ReasoningStep:
    def __init__(self, step_num: int, question: str, context: str = ""):
        self.step_num = step_num
        self.question = question
        self.context = context
        self.retrieved_docs = []
        self.reasoning_trace = ""
        self.answer = ""
        self.latency = 0.0

    def __repr__(self):
        return f"Step {self.step_num}: {self.question[:50]}..."


class SequentialCoTPipeline:
    def __init__(
        self,
        max_steps: int = 4,
        shared_embedding_model=None,
        shared_llm_model=None,
        shared_llm_tokenizer=None
    ):
        """
        Args:
            max_steps: 최대 추론 단계 수
            shared_embedding_model: 외부에서 주입된 임베딩 모델 (None이면 새로 로드)
            shared_llm_model: 외부에서 주입된 LLM 모델 (None이면 새로 로드)
            shared_llm_tokenizer: 외부에서 주입된 LLM 토크나이저 (None이면 새로 로드)
        """
        self.embedding_model = shared_embedding_model
        self.llm = shared_llm_model
        self.tokenizer = shared_llm_tokenizer
        self.retriever = None
        self.max_steps = max_steps

        self._load_models()

    def _load_models(self):
        """공통 모델 로더 사용 (외부 주입이 없는 경우만 로드)"""
        print("Sequential CoT Pipeline 초기화 중...")

        if self.embedding_model is None:
            self.embedding_model = load_embedding_model()
        else:
            print("  [재사용] 외부 임베딩 모델 사용")

        if self.llm is None or self.tokenizer is None:
            self.llm, self.tokenizer = load_llm_model()
        else:
            print("  [재사용] 외부 LLM 모델 사용")

        print("[OK] Executor 3 (Sequential CoT) 준비 완료")

    def setup_retriever(self, collection_name: str = "nq_corpus"):
        print(f"Vector DB '{collection_name}' 연결 중...")
        vectorstore = Chroma(
            persist_directory=str(config.VECTOR_DB_PATH),
            embedding_function=self.embedding_model,
            collection_name=collection_name
        )
        self.retriever = vectorstore.as_retriever(**config.settings.retriever_config.search_kwargs)
        print("[OK] Retriever 준비 완료 (Executor 3)")

    def _decompose_query(self, question: str) -> List[str]:
        question_lower = question.lower()

        if any(keyword in question_lower for keyword in ["how", "why", "어떻게", "왜", "영향"]):
            return [
                f"Background information needed for: {question}",
                f"Main concepts in: {question}",
                f"Final answer to: {question}"
            ]
        elif any(keyword in question_lower for keyword in ["first", "then", "finally", "먼저", "그다음", "마지막"]):
            return [
                f"First step: {question}",
                f"Second step: {question}",
                f"Final conclusion: {question}"
            ]
        elif any(keyword in question_lower for keyword in ["understand", "explain", "이해", "설명"]):
            return [
                f"Prerequisites for understanding: {question}",
                f"Core explanation: {question}",
                f"Complete answer: {question}"
            ]

        return [
            f"Step 1 - Foundation: {question}",
            f"Step 2 - Analysis: {question}",
            f"Step 3 - Conclusion: {question}"
        ]

    def _execute_step(self, step: ReasoningStep) -> ReasoningStep:
        start_time = time.time()

        if step.context:
            search_query = f"{step.question}\nContext: {step.context[:200]}"
        else:
            search_query = step.question

        step.retrieved_docs = self.retriever.invoke(search_query)

        prompt_template = """You are a step-by-step reasoning assistant. Generate your reasoning trace explicitly.

        ### Previous Context:
        {previous_context}

        ### Current Question (Step {step_num}):
        {question}

        ### Retrieved Information:
        {retrieved_info}

        ### Instructions:
        1. First, explain your reasoning process (Reasoning Trace)
        2. Then, provide a clear answer to the current question
        3. Your answer will be used as context for the next step

        ### Reasoning Trace:
        [Explain your thought process here]

        ### Answer:
        """

        retrieved_info = "\n\n".join([
            f"[Doc {i+1}] {doc.page_content[:300]}..."
            for i, doc in enumerate(step.retrieved_docs)
        ]) if step.retrieved_docs else "No relevant documents found."

        prompt = ChatPromptTemplate.from_template(prompt_template)

        chain = (
            prompt
            | self.llm
            | StrOutputParser()
        )

        response = chain.invoke({
            "previous_context": step.context if step.context else "No previous context (first step)",
            "step_num": step.step_num,
            "question": step.question,
            "retrieved_info": retrieved_info
        })

        if "### Answer:" in response:
            parts = response.split("### Answer:")
            step.reasoning_trace = parts[0].strip()
            step.answer = parts[1].strip() if len(parts) > 1 else response
        else:
            step.reasoning_trace = "No explicit reasoning trace generated"
            step.answer = response

        step.latency = time.time() - start_time

        return step

    def _verify_answer(self, question: str, answer: str, all_steps: List[ReasoningStep]) -> Dict[str, Any]:
        verification_prompt = """You are a fact-checker. Verify if the final answer is consistent with the reasoning steps.

        ### Original Question:
        {question}

        ### Reasoning Steps:
        {reasoning_steps}

        ### Final Answer to Verify:
        {answer}

        ### Verification Task:
        1. Check if the answer is logically consistent with the reasoning steps
        2. Identify any contradictions or gaps in logic
        3. Assess confidence level (HIGH/MEDIUM/LOW)

        ### Verification Result:
        Consistency: [YES/NO]
        Confidence: [HIGH/MEDIUM/LOW]
        Notes: [Any issues found]
        """

        reasoning_steps_text = "\n\n".join([
            f"Step {step.step_num}: {step.question}\nAnswer: {step.answer[:200]}..."
            for step in all_steps
        ])

        prompt = ChatPromptTemplate.from_template(verification_prompt)

        chain = (
            prompt
            | self.llm
            | StrOutputParser()
        )

        verification_result = chain.invoke({
            "question": question,
            "reasoning_steps": reasoning_steps_text,
            "answer": answer
        })

        is_consistent = "YES" in verification_result or "consistent" in verification_result.lower()

        if "HIGH" in verification_result:
            confidence = "HIGH"
        elif "MEDIUM" in verification_result:
            confidence = "MEDIUM"
        else:
            confidence = "LOW"

        return {
            "is_consistent": is_consistent,
            "verification_notes": verification_result,
            "confidence": confidence
        }

    def _correct_if_needed(self, question: str, answer: str, verification: Dict[str, Any]) -> str:
        if verification["is_consistent"] and verification["confidence"] == "HIGH":
            return answer

        print(f"  [WARNING] 낮은 신뢰도 감지 ({verification['confidence']}), 답변 교정 시도 중...")

        correction_prompt = """You are tasked with correcting an answer that has low confidence or inconsistencies.

        ### Original Question:
        {question}

        ### Original Answer:
        {original_answer}

        ### Verification Issues:
        {verification_notes}

        ### Instructions:
        Generate a corrected, more accurate answer. If information is insufficient, acknowledge the limitations clearly and concisely.

        ### Corrected Answer:
        """

        prompt = ChatPromptTemplate.from_template(correction_prompt)

        chain = (
            prompt
            | self.llm
            | StrOutputParser()
        )

        corrected_answer = chain.invoke({
            "question": question,
            "original_answer": answer,
            "verification_notes": verification["verification_notes"]
        })

        return corrected_answer

    def invoke(self, question: str) -> Dict[str, Any]:
        if not self.retriever:
            raise ValueError("Retriever가 설정되지 않았습니다. setup_retriever()를 먼저 호출해주세요.")

        start_time = time.time()

        print(f"\n[Step 1] 질의 분해 (Query Decomposition)...")
        sub_questions = self._decompose_query(question)
        sub_questions = sub_questions[:self.max_steps]
        print(f"  분해된 하위 질문: {len(sub_questions)}개")

        print(f"\n[Step 2] 순차적 추론 실행 (Sequential Reasoning)...")
        reasoning_steps = []
        previous_context = ""

        for i, sub_q in enumerate(sub_questions, 1):
            print(f"\n  [Sub-step {i}/{len(sub_questions)}] {sub_q[:60]}...")

            step = ReasoningStep(
                step_num=i,
                question=sub_q,
                context=previous_context
            )

            step = self._execute_step(step)
            reasoning_steps.append(step)

            previous_context += f"\nStep {i}: {step.answer}\n"

            print(f"    완료 (지연: {step.latency:.2f}초)")

        draft_answer = reasoning_steps[-1].answer if reasoning_steps else "답변을 생성할 수 없습니다."

        print(f"\n[Step 3] 답변 검증 (Verification)...")
        verification = self._verify_answer(question, draft_answer, reasoning_steps)
        print(f"  검증 결과: {verification['confidence']} 신뢰도")

        print(f"\n[Step 4] 답변 교정 (Correction if needed)...")
        final_answer = self._correct_if_needed(question, draft_answer, verification)

        if final_answer != draft_answer:
            print(f"  [OK] 답변이 교정되었습니다.")
        else:
            print(f"  [OK] 교정 불필요 (원본 답변 유지)")

        total_latency = time.time() - start_time

        print(f"\n[OK] Executor 3 완료")
        print(f"  총 소요 시간: {total_latency:.2f}초")
        print(f"  추론 단계: {len(reasoning_steps)}개")

        # Calculate cost_tokens
        step_tokens = sum(len(step.answer) // 4 for step in reasoning_steps)
        final_tokens = len(final_answer) // 4
        verification_tokens = len(verification["verification_notes"]) // 4
        cost_tokens = step_tokens + final_tokens + verification_tokens

        return {
            "question": question,
            "strategy": "SEQUENTIAL",  # Orchestrator 출력과 일치
            "sub_questions": sub_questions,
            "reasoning_steps": [
                {
                    "step_num": step.step_num,
                    "question": step.question,
                    "reasoning_trace": step.reasoning_trace,
                    "answer": step.answer,
                    "num_docs": len(step.retrieved_docs),
                    "latency": step.latency
                }
                for step in reasoning_steps
            ],
            "draft_answer": draft_answer,
            "verification": verification,
            "answer": final_answer,  # DIRECT와 일관성 유지
            "final_answer": final_answer,
            "latency": total_latency,  # 표준 키 이름
            "total_latency": total_latency,
            "cost_tokens": cost_tokens
        }
