from typing import Optional
from langchain_core.prompts import ChatPromptTemplate
from langchain.schema.output_parser import StrOutputParser
from langchain.schema.runnable import RunnablePassthrough
from langchain_chroma import Chroma

from src.settings import config
from src.models.model_loader import load_embedding_model, load_llm_model

class VanillaRAGPipeline:
    def __init__(
        self,
        shared_embedding_model=None,
        shared_llm_model=None,
        shared_llm_tokenizer=None
    ):
        """
        Args:
            shared_embedding_model: 외부에서 주입된 임베딩 모델 (None이면 새로 로드)
            shared_llm_model: 외부에서 주입된 LLM 모델 (None이면 새로 로드)
            shared_llm_tokenizer: 외부에서 주입된 LLM 토크나이저 (None이면 새로 로드)
        """
        self.embedding_model = shared_embedding_model
        self.llm = shared_llm_model
        self.tokenizer = shared_llm_tokenizer
        self.retriever = None
        self.rag_chain = None
        self._load_models()

    def _load_models(self):
        """공통 모델 로더 사용 (외부 주입이 없는 경우만 로드)"""
        print("Vanilla RAG Pipeline 초기화 중...")

        if self.embedding_model is None:
            self.embedding_model = load_embedding_model()
        else:
            print("  [재사용] 외부 임베딩 모델 사용")

        if self.llm is None or self.tokenizer is None:
            self.llm, self.tokenizer = load_llm_model()
        else:
            print("  [재사용] 외부 LLM 모델 사용")

    def setup_retriever(self, collection_name: str = "nq_corpus"):
        import sys
        print(f"[DEBUG] setup_retriever 시작: collection_name={collection_name}", flush=True)
        print(f"[DEBUG] Vector DB 경로: {config.VECTOR_DB_PATH}", flush=True)
        print(f"[DEBUG] 임베딩 모델: {self.embedding_model}", flush=True)
        sys.stdout.flush()

        print(f"[DEBUG] Chroma 초기화 중...", flush=True)
        sys.stdout.flush()

        vectorstore = Chroma(
            persist_directory=str(config.VECTOR_DB_PATH),
            embedding_function=self.embedding_model,
            collection_name=collection_name
        )

        print(f"[DEBUG] Chroma 초기화 완료", flush=True)
        print(f"[DEBUG] Retriever 생성 중...", flush=True)
        sys.stdout.flush()

        self.retriever = vectorstore.as_retriever(**config.settings.retriever_config.search_kwargs)

        print(f"[DEBUG] setup_retriever 완료", flush=True)
        sys.stdout.flush()

    def invoke(self, question: str, return_dict: bool = False):
        """
        Args:
            question: 입력 질문
            return_dict: True면 dict 반환, False면 string 반환 (하위 호환성)
        """
        import time

        if not self.retriever:
            raise ValueError("Retriever not setup. Call setup_retriever() first.")

        prompt = ChatPromptTemplate.from_template(config.settings.rag_prompt_template)

        rag_chain = (
            {"context": self.retriever, "input": RunnablePassthrough()}
            | prompt
            | self.llm
            | StrOutputParser()
        )

        start_time = time.time()
        answer = rag_chain.invoke(question)
        latency = time.time() - start_time

        # 토큰 계산 (토크나이저가 있으면 정확하게, 없으면 추정)
        if self.tokenizer:
            try:
                cost_tokens = len(self.tokenizer.encode(answer))
            except:
                cost_tokens = len(answer) // 4
        else:
            cost_tokens = len(answer) // 4

        if return_dict:
            return {
                "system": "Vanilla RAG",
                "strategy": "DIRECT",
                "question": question,
                "answer": answer,
                "final_answer": answer,  # 다른 executor와 일관성 유지
                "latency": latency,
                "cost_tokens": cost_tokens,
                "metadata": {}
            }
        else:
            return answer
