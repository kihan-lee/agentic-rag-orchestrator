from tqdm.auto import tqdm
from langchain_huggingface import HuggingFaceEmbeddings

class SentenceEmbedder:
    """
    문서 임베딩을 전담하는 클래스.
    HuggingFace 임베딩 모델을 로드하고, 문서를 벡터로 변환하는 기능을 제공합니다.
    """
    def __init__(self, model_name: str, device: str = "cuda"):
        print(f"임베딩 모델 '{model_name}'을/를 로드합니다...")
        self.model = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={"device": device},
            encode_kwargs={"normalize_embeddings": True},
        )
        print("모델 로드 완료.")

    def embed_documents(self, docs: list[str], batch_size: int = 32) -> list[list[float]]:
        """ 여러 문서를 한 번에 임베딩합니다."""
        print(f"{len(docs)}개의 문서에 대한 임베딩 계산을 시작합니다...")
        
        all_vectors = []
        # tqdm으로 루프를 감싸고, 설명(desc)을 추가하여 진행률 바를 생성합니다.
        for i in tqdm(range(0, len(docs), batch_size), desc="문서 임베딩 중"):
            batch = docs[i:i + batch_size]
            batch_vectors = self.model.embed_documents(batch)
            all_vectors.extend(batch_vectors)
        
        print("임베딩 계산 완료.")
        return all_vectors

    def embed_query(self, query: str) -> list[float]:
        """ 하나의 질문(쿼리)을 임베딩합니다. """
        return self.model.embed_query(query)