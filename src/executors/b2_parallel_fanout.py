from typing import List, Dict, Any
from concurrent.futures import ThreadPoolExecutor, as_completed
import time

from langchain_core.prompts import ChatPromptTemplate
from langchain.schema.output_parser import StrOutputParser
from langchain.schema.runnable import RunnablePassthrough
from langchain_chroma import Chroma

from src.settings import config
from src.models.model_loader import load_embedding_model, load_llm_model


class SpecializedAgent:
    def __init__(self, name: str, focus: str, retriever, llm):
        self.name = name
        self.focus = focus
        self.retriever = retriever
        self.llm = llm

        self.prompt_template = f"""You are a specialized assistant focusing on: {focus}

        Analyze the provided context from your specialized perspective and answer the question.

        ### Context:
        {{context}}

        ### Question:
        {{input}}

        ### Your Analysis ({name}):
        """

    def invoke(self, question: str) -> Dict[str, Any]:
        start_time = time.time()

        retrieved_docs = self.retriever.invoke(question)
        prompt = ChatPromptTemplate.from_template(self.prompt_template)
        rag_chain = (
            {"context": lambda x: retrieved_docs, "input": RunnablePassthrough()}
            | prompt
            | self.llm
            | StrOutputParser()
        )

        answer = rag_chain.invoke(question)

        latency = time.time() - start_time

        return {
            "agent_name": self.name,
            "focus": self.focus,
            "answer": answer,
            "retrieved_docs": retrieved_docs,
            "latency": latency
        }


class ParallelFanOutPipeline:
    def __init__(
        self,
        max_parallel_agents: int = 3,
        shared_embedding_model=None,
        shared_llm_model=None,
        shared_llm_tokenizer=None
    ):
        """
        Args:
            max_parallel_agents: 최대 병렬 에이전트 수
            shared_embedding_model: 외부에서 주입된 임베딩 모델 (None이면 새로 로드)
            shared_llm_model: 외부에서 주입된 LLM 모델 (None이면 새로 로드)
            shared_llm_tokenizer: 외부에서 주입된 LLM 토크나이저 (None이면 새로 로드)
        """
        self.embedding_model = shared_embedding_model
        self.llm = shared_llm_model
        self.tokenizer = shared_llm_tokenizer
        self.retriever = None
        self.max_parallel_agents = max_parallel_agents

        self._load_models()

    def _load_models(self):
        """공통 모델 로더 사용 (외부 주입이 없는 경우만 로드)"""
        print("Parallel Fan-Out Pipeline 초기화 중...")

        if self.embedding_model is None:
            self.embedding_model = load_embedding_model()
        else:
            print("  [재사용] 외부 임베딩 모델 사용")

        if self.llm is None or self.tokenizer is None:
            self.llm, self.tokenizer = load_llm_model()
        else:
            print("  [재사용] 외부 LLM 모델 사용")

        print("[OK] Executor 2 (Parallel Fan-Out) 준비 완료")

    def setup_retriever(self, collection_name: str = "nq_corpus"):
        print(f"Vector DB '{collection_name}' 연결 중...")
        vectorstore = Chroma(
            persist_directory=str(config.VECTOR_DB_PATH),
            embedding_function=self.embedding_model,
            collection_name=collection_name
        )
        self.retriever = vectorstore.as_retriever(**config.settings.retriever_config.search_kwargs)
        print("[OK] Retriever 준비 완료 (Executor 2)")

    def _identify_aspects(self, question: str) -> List[str]:
        question_lower = question.lower()

        if any(keyword in question_lower for keyword in ["compare", "비교", "차이", "difference", "vs"]):
            return ["Aspect_A", "Aspect_B"]
        elif any(keyword in question_lower for keyword in ["장단점", "pros and cons", "advantages", "disadvantages"]):
            return ["Advantages", "Disadvantages"]
        elif any(keyword in question_lower for keyword in ["analyze", "분석", "explain", "설명"]):
            return ["Technical_Aspect", "Practical_Aspect", "Contextual_Aspect"]

        return ["Perspective_1", "Perspective_2"]

    def _create_agents(self, aspects: List[str]) -> List[SpecializedAgent]:
        agents = []

        for aspect in aspects[:self.max_parallel_agents]:
            agent = SpecializedAgent(
                name=f"{aspect}_Agent",
                focus=f"Focusing on {aspect} and related information",
                retriever=self.retriever,
                llm=self.llm
            )
            agents.append(agent)

        return agents

    def _execute_parallel(self, agents: List[SpecializedAgent], question: str) -> List[Dict[str, Any]]:
        results = []

        with ThreadPoolExecutor(max_workers=len(agents)) as executor:
            future_to_agent = {
                executor.submit(agent.invoke, question): agent
                for agent in agents
            }

            for future in as_completed(future_to_agent):
                agent = future_to_agent[future]
                try:
                    result = future.result()
                    results.append(result)
                    print(f"[OK] {agent.name} 완료 (지연: {result['latency']:.2f}초)")
                except Exception as e:
                    print(f"[WARNING] {agent.name} 실행 중 오류: {e}")
                    results.append({
                        "agent_name": agent.name,
                        "focus": agent.focus,
                        "answer": f"Error: {str(e)}",
                        "retrieved_docs": [],
                        "latency": 0.0
                    })

        return results

    def _synthesize_results(self, question: str, agent_results: List[Dict[str, Any]]) -> str:
        synthesis_prompt_template = """You are a master synthesizer. Your task is to combine multiple specialized analyses into a single, comprehensive answer.

        ### Original Question:
        {question}

        ### Specialized Analyses:
        {analyses}

        ### Instructions:
        - Integrate insights from all analyses
        - Highlight agreements and contradictions if any
        - Provide a balanced, comprehensive, and concise answer
        - Cite which analysis each point comes from when relevant

        ### Synthesized Answer:
        """

        analyses_text = "\n\n".join([
            f"[{result['agent_name']} - {result['focus']}]\n{result['answer']}"
            for result in agent_results
        ])

        prompt = ChatPromptTemplate.from_template(synthesis_prompt_template)

        synthesis_chain = (
            prompt
            | self.llm
            | StrOutputParser()
        )

        final_answer = synthesis_chain.invoke({
            "question": question,
            "analyses": analyses_text
        })

        return final_answer

    def invoke(self, question: str) -> Dict[str, Any]:
        if not self.retriever:
            raise ValueError("Retriever가 설정되지 않았습니다. setup_retriever()를 먼저 호출해주세요.")

        start_time = time.time()

        print(f"\n[Step 1] 질의 분석 및 관점 식별...")
        aspects = self._identify_aspects(question)
        print(f"  식별된 관점: {aspects}")

        print(f"\n[Step 2] {len(aspects)}개 특화 에이전트 생성...")
        agents = self._create_agents(aspects)

        print(f"\n[Step 3] 에이전트 병렬 실행 (Fan-out)...")
        agent_results = self._execute_parallel(agents, question)

        print(f"\n[Step 4] 결과 종합 (Fan-in)...")
        final_answer = self._synthesize_results(question, agent_results)

        total_latency = time.time() - start_time
        max_agent_latency = max([r['latency'] for r in agent_results]) if agent_results else 0.0

        print(f"\n[OK] Executor 2 완료")
        print(f"  총 소요 시간: {total_latency:.2f}초")
        print(f"  최대 에이전트 지연: {max_agent_latency:.2f}초")

        # Calculate cost_tokens
        agent_tokens = sum(len(agent["answer"]) // 4 for agent in agent_results)
        synthesis_tokens = len(final_answer) // 4
        cost_tokens = agent_tokens + synthesis_tokens

        return {
            "question": question,
            "strategy": "PARALLEL",  # Orchestrator 출력과 일치
            "aspects": aspects,
            "agent_results": agent_results,
            "answer": final_answer,  # DIRECT와 일관성 유지
            "final_answer": final_answer,
            "latency": total_latency,  # 표준 키 이름
            "total_latency": total_latency,
            "max_agent_latency": max_agent_latency,
            "cost_tokens": cost_tokens
        }
