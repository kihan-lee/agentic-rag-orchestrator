import re
import json
import os

from tqdm.auto import tqdm
from datasets import load_dataset, Dataset
from typing import Iterator, Any

from src.settings import config
from utils import init_log

file_name = os.path.basename(__file__)
logger = init_log(file_name)

def clean_document_text(sample: dict[str, Any]) -> str:
    """
    Hugging Face 'natural_questions' 데이터셋 샘플에서
    HTML 태그를 제거하고 공백을 정리하여 순수 텍스트를 추출합니다.
    """
    doc_tokens = sample["document"]["tokens"]["token"]
    is_html = sample["document"]["tokens"]["is_html"]

    # zip과 제너레이터 표현식을 사용하여 메모리 효율적으로 텍스트 결합
    doc_text = " ".join([token for token, html in zip(doc_tokens, is_html) if not html])

    # 여러 공백을 하나의 공백으로 변경하고, 앞뒤 공백 제거
    doc_text_clean = re.sub(r"\s+", " ", doc_text).strip()
    return doc_text_clean


def generate_corpus_data(dataset: Dataset) -> Iterator[dict[str, str]]:
    """
    데이터셋을 순회하며 질문과 정리된 문서 텍스트를 포함하는 딕셔너리를 생성합니다.
    문서 text가 비어있는 경우는 제외합니다.
    """
    logger.info("코퍼스 데이터 생성 시작...")
    for sample in tqdm(dataset, desc="코퍼스 생성 중"):
        try:
            doc_text_clean = clean_document_text(sample)
            if doc_text_clean:
                yield {
                    "question": sample["question"]["text"],
                    "document": doc_text_clean,
                }
        except KeyError as e:
            logger.warning(f"샘플 처리 중 키 에러 발생: {e} - 이 샘플을 건너뜁니다.")
            continue


def main():
    """메인 실행 함수"""
    logger.info("Natural Questions 데이터셋 스트리밍 시작...")
    try:
        dataset_args = config.settings.dataset_config.model_dump()
        stream_size = dataset_args.pop("stream_size")
        logger.info(f"데이터셋 '{dataset_args.get('path')}'에서 {stream_size}개 항목을 스트리밍합니다.")
        dataset = load_dataset(**dataset_args).take(stream_size)

        corpus_data = list(generate_corpus_data(dataset))

        output_path = config.CORPUS_PATH
        logger.info(f"'{output_path}' 경로에 코퍼스 파일 작성 시작...")
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(corpus_data, f, ensure_ascii=False, indent=4)

        logger.info(f"총 {len(corpus_data)}개의 코퍼스 생성 완료. 저장 위치: {output_path}")
    except Exception as e:
        logger.error(f"코퍼스 빌드 중 심각한 오류 발생: {e}", exc_info=True)


if __name__ == "__main__":
    main()