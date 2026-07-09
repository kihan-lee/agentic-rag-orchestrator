import pickle
import os

from langchain_core.documents import Document
from langchain_chroma import Chroma

from src.embedding.embedder import SentenceEmbedder
from src.settings import config
from utils import init_log


file_name = os.path.basename(__file__)
logger = init_log(file_name)


def load_embedded_data(embeddings_path: str) -> list[Document]:
    """저장된 임베딩 파일에서 문서 조각을 불러옵니다."""
    logger.info(f"'{embeddings_path}'에서 임베딩을 불러옵니다...")
    with open(embeddings_path, "rb") as f:
        loaded_data = pickle.load(f)
    docs = loaded_data["docs"]
    logger.info(f"총 {len(docs)}개의 문서 조각을 불러왔습니다.")
    return docs


def create_and_persist_db(docs: list[Document]):
    """Chroma DB를 생성하고 디스크에 저장합니다."""
    logger.info("임베딩 모델을 로드합니다...")
    # Chroma.from_documents는 내부적으로 임베딩을 다시 계산하므로,
    # embed_corpus.py에서 사용한 것과 동일한 모델을 지정해야 합니다.
    embedder = SentenceEmbedder(model_name=config.settings.model_settings.embedding_model_id)

    logger.info(f"Chroma DB를 생성하여 '{config.VECTOR_DB_PATH}'에 저장합니다...")
    Chroma.from_documents(
        documents=docs,
        embedding=embedder.model,
        persist_directory=str(config.VECTOR_DB_PATH),
        collection_name="nq_corpus",
    )

    logger.info("Chroma DB 생성이 완료되었습니다.")


def main():
    """메인 실행 함수"""
    try:
        # 1. 저장된 임베딩 파일 불러오기
        docs = load_embedded_data(config.EMBEDDINGS_SAVE_PATH)

        # 2. Chroma DB 생성 및 저장
        create_and_persist_db(docs)

    except Exception as e:
        logger.error(f"벡터 DB 빌드 중 심각한 오류 발생: {e}", exc_info=True)


if __name__ == "__main__":
    main()


rag_prompt_template = """You are a helpful assistant that answers questions based on the provided context.

Instructions:
- Answer the question using ONLY the information from the context below
- Be concise and factual
- If the answer is not in the context, say "I cannot find this information in the provided context."
- Do NOT make up information

Context:
{context}

Question:
{input}

Answer:
"""