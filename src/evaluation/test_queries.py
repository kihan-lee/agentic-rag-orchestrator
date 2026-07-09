DIRECT_QUERIES = [
    "What is the capital of Japan?",
    "Who invented the telephone?",
    "When was the United Nations founded?",
    "What is the tallest mountain in the world?",
    "Who wrote the novel '1984'?",
    "What year did the Berlin Wall fall?",
    "What is the chemical symbol for gold?",
    "Who was the first person to walk on the moon?",
    "What is the largest ocean on Earth?",
    "When did World War II end?",
]


PARALLEL_QUERIES = [
    "Compare renewable energy sources like solar, wind, and hydroelectric power",
    "What are the main differences between democracy and authoritarianism?",
    "Compare the economic systems of capitalism and socialism",
    "What are the advantages and disadvantages of nuclear energy?",
    "Compare the educational systems of Finland and South Korea",
    "What are the similarities and differences between RNA and DNA?",
    "Compare the impacts of the French Revolution and American Revolution",
    "What are the pros and cons of urban living versus rural living?",
    "Compare classical conditioning and operant conditioning in psychology",
    "What are the different theories explaining the extinction of dinosaurs?",
]


SEQUENTIAL_QUERIES = [
    "How did the Industrial Revolution lead to urbanization and modern cities?",
    "Explain the chain of events from the assassination of Archduke Franz Ferdinand to World War I",
    "How does climate change affect ocean currents and marine ecosystems?",
    "Trace the development of the internet from ARPANET to today",
    "How did the printing press contribute to the Protestant Reformation?",
    "Explain how photosynthesis affects the global carbon cycle and climate",
    "How did the Civil Rights Movement influence subsequent social movements?",
    "Trace the evolutionary path from single-celled organisms to complex life",
    "How did the fall of the Roman Empire lead to the Middle Ages?",
    "Explain the relationship between inflation, unemployment, and economic policy",
]

ALL_QUERIES = DIRECT_QUERIES + PARALLEL_QUERIES + SEQUENTIAL_QUERIES


QUERY_TO_EXPECTED_STRATEGY = {}
for q in DIRECT_QUERIES:
    QUERY_TO_EXPECTED_STRATEGY[q] = "direct"
for q in PARALLEL_QUERIES:
    QUERY_TO_EXPECTED_STRATEGY[q] = "parallel"
for q in SEQUENTIAL_QUERIES:
    QUERY_TO_EXPECTED_STRATEGY[q] = "sequential"


def get_queries_by_type(query_type: str) -> list[str]:
    if query_type == "direct":
        return DIRECT_QUERIES.copy()
    elif query_type == "parallel":
        return PARALLEL_QUERIES.copy()
    elif query_type == "sequential":
        return SEQUENTIAL_QUERIES.copy()
    else:
        raise ValueError(f"Unknown query type: {query_type}")


def get_all_queries() -> list[str]:
    return ALL_QUERIES.copy()


def get_expected_strategy(query: str) -> str:
    return QUERY_TO_EXPECTED_STRATEGY.get(query, "unknown")


def print_query_summary():
    print("=" * 80)
    print("테스트 질의 데이터셋")
    print("=" * 80)
    print(f"전체 질의: {len(ALL_QUERIES)}개")
    print(f"  - Direct (단순 사실): {len(DIRECT_QUERIES)}개")
    print(f"  - Parallel (비교/분석): {len(PARALLEL_QUERIES)}개")
    print(f"  - Sequential (복합 추론): {len(SEQUENTIAL_QUERIES)}개")
    print("=" * 80)

    print("\n[Direct Queries - 예시]")
    for i, q in enumerate(DIRECT_QUERIES[:3], 1):
        print(f"  {i}. {q}")
    print(f"  ... (총 {len(DIRECT_QUERIES)}개)")

    print("\n[Parallel Queries - 예시]")
    for i, q in enumerate(PARALLEL_QUERIES[:3], 1):
        print(f"  {i}. {q}")
    print(f"  ... (총 {len(PARALLEL_QUERIES)}개)")

    print("\n[Sequential Queries - 예시]")
    for i, q in enumerate(SEQUENTIAL_QUERIES[:3], 1):
        print(f"  {i}. {q}")
    print(f"  ... (총 {len(SEQUENTIAL_QUERIES)}개)")
    print("=" * 80)


if __name__ == "__main__":
    print_query_summary()
