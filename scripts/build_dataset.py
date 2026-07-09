"""
Orchestrator 학습/평가 데이터셋 구축 스크립트

Natural Questions에서 원본 질의를 추출한 뒤,
1) LLM으로 실행 전략(DIRECT/PARALLEL/SEQUENTIAL) 라벨링
2) 부족한 전략은 같은 주제를 비교형/인과형 질문으로 재구성하여 쿼터 충족
3) 의미 보존 패러프레이즈 템플릿으로 증강
하여 학습용 10,000개 / 평가용 150개 CSV를 생성한다.

Usage:
    python scripts/build_dataset.py
"""

import random
import re
import sys
from pathlib import Path

import pandas as pd
from datasets import load_dataset
from tqdm.auto import tqdm

# 프로젝트 루트를 Python path에 추가
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.settings import config
from src.models.model_loader import load_llm_model

SEED = 42
NUM_BASE_QUERIES = 600          # NQ에서 추출할 원본 질의 수
BASE_PER_STRATEGY = 200         # 전략당 사용할 원본 질의 수
EVAL_BASE_PER_STRATEGY = 3      # 평가셋으로 분리할 원본 질의 수 (유출 방지용)
TRAIN_SIZE = {"DIRECT": 3334, "PARALLEL": 3333, "SEQUENTIAL": 3333}
EVAL_PER_STRATEGY = 50

STRATEGIES = ["DIRECT", "PARALLEL", "SEQUENTIAL"]

# 의미 보존 패러프레이즈 템플릿 (논문 [표 5])
PARAPHRASE_TEMPLATES = [
    "Please explain in detail: {q}",
    "Walk me through the key ideas behind {q}",
    "Teach this to a beginner: {q}",
    "Could you clarify this for me? {q}",
    "Give me a concise overview: {q}",
    "Frame the context for {q}",
    "What are the essential points about {q}?",
    "Highlight why {q} matters.",
    "Break down the concept of {q} for me.",
    "Explain the background behind {q}",
    "Share practical examples related to {q}",
    "Provide insights on {q} step by step.",
    "List the crucial details regarding {q}",
    "Summarize the fundamentals of {q}",
    "How would you brief someone on {q}?",
    "I need a step-by-step breakdown of {q}",
]

# 질의의 언어적 패턴을 기준으로 전략을 할당하는 라벨링 프롬프트
# 예시 질의는 논문 [표 4]에서 가져옴
LABELING_PROMPT = """Classify the query into ONE word: DIRECT, PARALLEL, or SEQUENTIAL.
DIRECT: Simple factual questions answerable with a single retrieval.
PARALLEL: Questions that compare or analyze multiple aspects at once.
SEQUENTIAL: Questions requiring multi-step causal reasoning.

Examples:
Query: "Where is Apple located?" -> DIRECT
Query: "Compare the features of tennis and badminton" -> PARALLEL
Query: "How did the Industrial Revolution influence modern capitalism?" -> SEQUENTIAL

Query: "{query}"
Answer with ONLY ONE WORD."""

# NQ 원본 질의는 단순 사실형이 대부분이므로, 부족한 전략은
# 같은 주제를 해당 전략 유형의 질문으로 재구성하여 확보한다.
RECONSTRUCT_PROMPTS = {
    "DIRECT": (
        "Rewrite the following question as ONE short factual question about "
        "the same topic that can be answered with a single fact. "
        "Output only the rewritten question.\n\nQuestion: \"{query}\""
    ),
    "PARALLEL": (
        "Rewrite the following question as ONE comparative question that "
        "contrasts two related aspects or entities of the same topic. "
        "Output only the rewritten question.\n\nQuestion: \"{query}\""
    ),
    "SEQUENTIAL": (
        "Rewrite the following question as ONE question about the "
        "cause-and-effect chain or multi-step process behind the same topic. "
        "Output only the rewritten question.\n\nQuestion: \"{query}\""
    ),
}


def chat_prompt(llm, text: str) -> str:
    """모델의 채팅 템플릿을 적용한 프롬프트 생성 (지시 이행률 확보)"""
    tokenizer = llm.pipeline.tokenizer
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": text}],
        tokenize=False,
        add_generation_prompt=True,
    )


def extract_base_queries(num_queries: int) -> list[str]:
    """NQ 말뭉치에서 원본 질의를 추출 (코퍼스 구축과 동일한 스트리밍 방식)"""
    dataset_args = config.settings.dataset_config.model_dump()
    dataset_args.pop("stream_size")
    dataset = load_dataset(**dataset_args)

    queries = []
    seen = set()
    for sample in dataset:
        question = sample["question"]["text"].strip()
        if question and question not in seen:
            seen.add(question)
            queries.append(question)
        if len(queries) >= num_queries * 3:  # 재구성 소스용 여유분 확보
            break

    random.seed(SEED)
    random.shuffle(queries)
    return queries


def label_queries(llm, queries: list[str]) -> tuple[pd.DataFrame, list[str]]:
    """LLM으로 각 질의에 실행 전략 라벨 할당. 파싱 실패분은 재구성 소스로 반환"""
    records, leftovers = [], []
    for query in tqdm(queries, desc="전략 라벨링 중"):
        response = llm.invoke(chat_prompt(llm, LABELING_PROMPT.format(query=query)))
        match = re.search(r"\b(DIRECT|PARALLEL|SEQUENTIAL)\b", response.upper())
        if match:
            records.append({"query": query, "label": match.group(1)})
        else:
            leftovers.append(query)

    df = pd.DataFrame(records)
    print(f"[OK] 라벨링 완료: {len(df)}개 (파싱 실패 {len(leftovers)}개)")
    print(f"  전략별 분포: {df['label'].value_counts().to_dict()}")
    return df, leftovers


def parse_reconstructed(response: str) -> str | None:
    """재구성 응답에서 질문 한 줄만 추출"""
    for line in response.strip().splitlines():
        line = line.strip().strip('"').strip()
        if len(line) > 15 and " " in line:
            return line
    return None


def fill_quota(llm, labeled: pd.DataFrame, sources: list[str]) -> pd.DataFrame:
    """부족한 전략을 주제 재구성으로 채워 전략당 BASE_PER_STRATEGY개 확보"""
    parts = []
    seen = set(labeled["query"])
    source_iter = iter(sources)

    for strategy in STRATEGIES:
        pool = labeled[labeled["label"] == strategy].head(BASE_PER_STRATEGY)
        rows = pool.to_dict("records")
        shortfall = BASE_PER_STRATEGY - len(rows)

        if shortfall > 0:
            pbar = tqdm(total=shortfall, desc=f"{strategy} 재구성 중")
            while shortfall > 0:
                try:
                    source = next(source_iter)
                except StopIteration:
                    break
                response = llm.invoke(
                    chat_prompt(llm, RECONSTRUCT_PROMPTS[strategy].format(query=source))
                )
                question = parse_reconstructed(response)
                if question and question not in seen:
                    seen.add(question)
                    rows.append({"query": question, "label": strategy})
                    shortfall -= 1
                    pbar.update(1)
            pbar.close()

        if len(rows) < BASE_PER_STRATEGY:
            raise RuntimeError(
                f"{strategy} 원본 질의 부족: {len(rows)}/{BASE_PER_STRATEGY} "
                f"(NUM_BASE_QUERIES를 늘려서 재시도)"
            )
        parts.append(pd.DataFrame(rows))

    return pd.concat(parts, ignore_index=True)


def augment(df: pd.DataFrame) -> pd.DataFrame:
    """원본 질의 + 패러프레이즈 16종으로 증강 (라벨은 원본에서 상속)"""
    rows = []
    for _, row in df.iterrows():
        base_query, label = row["query"], row["label"]
        rows.append({"query": base_query, "label": label, "base": base_query})
        for template in PARAPHRASE_TEMPLATES:
            rows.append({
                "query": template.format(q=base_query),
                "label": label,
                "base": base_query,
            })
    return pd.DataFrame(rows)


def main():
    random.seed(SEED)

    print(f"[1/5] Natural Questions에서 원본 질의 추출 중...")
    extracted = extract_base_queries(NUM_BASE_QUERIES)
    base_queries, reserve = extracted[:NUM_BASE_QUERIES], extracted[NUM_BASE_QUERIES:]

    llm, _ = load_llm_model(max_new_tokens=64)

    print(f"[2/5] 실행 전략 라벨링 중...")
    labeled, leftovers = label_queries(llm, base_queries)

    print(f"[3/5] 전략별 쿼터 충족 (재구성) 중...")
    balanced = fill_quota(llm, labeled, leftovers + reserve)
    print(f"  원본 질의 확보: {balanced['label'].value_counts().to_dict()}")

    print(f"[4/5] 패러프레이즈 증강 중...")
    augmented = augment(balanced)

    # 평가셋은 원본 질의 단위로 분리하여 학습/평가 간 유출 방지
    train_parts, eval_parts = [], []
    for strategy in STRATEGIES:
        pool = augmented[augmented["label"] == strategy]
        bases = pool["base"].unique().tolist()
        random.seed(SEED)
        eval_bases = set(random.sample(bases, EVAL_BASE_PER_STRATEGY))

        eval_pool = pool[pool["base"].isin(eval_bases)]
        train_pool = pool[~pool["base"].isin(eval_bases)]

        eval_parts.append(eval_pool.sample(n=EVAL_PER_STRATEGY, random_state=SEED))
        train_parts.append(train_pool.sample(n=TRAIN_SIZE[strategy], random_state=SEED))

    train_df = pd.concat(train_parts).sample(frac=1, random_state=SEED)[["query", "label"]]
    eval_df = pd.concat(eval_parts).sample(frac=1, random_state=SEED)[["query", "label"]]

    print(f"[5/5] CSV 저장 중...")
    output_dir = project_root / "src" / "orchestrator" / "data"
    output_dir.mkdir(parents=True, exist_ok=True)

    train_path = output_dir / f"orchestrator_training_data_{len(train_df)}.csv"
    eval_path = output_dir / f"orchestrator_eval_data_{len(eval_df)}.csv"
    train_df.to_csv(train_path, index=False)
    eval_df.to_csv(eval_path, index=False)

    print(f"[OK] 학습 데이터: {train_path} ({len(train_df)}개)")
    print(f"  전략별 분포: {train_df['label'].value_counts().to_dict()}")
    print(f"[OK] 평가 데이터: {eval_path} ({len(eval_df)}개)")
    print(f"  전략별 분포: {eval_df['label'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
