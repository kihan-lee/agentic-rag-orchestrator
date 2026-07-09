"""
확장된 테스트 질의 데이터셋 (150개)
논문 실험용 - 각 전략당 50개씩
"""

DIRECT_QUERIES = [
    # 기본 사실 (20개)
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
    "What is the speed of light in a vacuum?",
    "Who discovered penicillin?",
    "What is the boiling point of water at sea level?",
    "When was the Eiffel Tower completed?",
    "Who painted the Sistine Chapel ceiling?",
    "What is the smallest country in the world?",
    "When did the Titanic sink?",
    "What is the largest mammal on Earth?",
    "Who developed the theory of relativity?",
    "What is the currency of Japan?",

    # 정의 및 개념 (15개)
    "What is photosynthesis?",
    "Define artificial intelligence",
    "What is the greenhouse effect?",
    "Explain what DNA stands for",
    "What is Newton's first law of motion?",
    "Define what a black hole is",
    "What is the Pythagorean theorem?",
    "Explain what GDP means",
    "What is Ohm's law?",
    "Define what entropy is in physics",
    "What is the difference between mass and weight?",
    "Explain what a neural network is",
    "What is the water cycle?",
    "Define what antibiotics are",
    "What is the concept of evolution?",

    # 역사적 사실 (15개)
    "When did Christopher Columbus reach the Americas?",
    "Who was the first emperor of Rome?",
    "When did India gain independence?",
    "What year did the French Revolution begin?",
    "Who was the pharaoh during the construction of the Great Pyramid?",
    "When was the Declaration of Independence signed?",
    "Who was the first person to circumnavigate the globe?",
    "When did the Soviet Union collapse?",
    "Who was the last emperor of China?",
    "When was the Magna Carta signed?",
    "Who discovered America for Europeans?",
    "When did the Renaissance period begin?",
    "Who founded the Mongol Empire?",
    "When was the printing press invented?",
    "Who was the first woman to win a Nobel Prize?",
]

PARALLEL_QUERIES = [
    # 비교 분석 (25개)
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
    "Compare Python and Java programming languages",
    "What are the differences between machine learning and deep learning?",
    "Compare the symptoms and treatments of Type 1 and Type 2 diabetes",
    "What are the main differences between the brain's left and right hemispheres?",
    "Compare the characteristics of baroque and classical music",
    "What are the differences between aerobic and anaerobic respiration?",
    "Compare the philosophies of Plato and Aristotle",
    "What are the main differences between viruses and bacteria?",
    "Compare the literary styles of Shakespeare and Milton",
    "What are the differences between climate and weather?",
    "Compare the economic policies of Keynesianism and monetarism",
    "What are the main differences between mitosis and meiosis?",
    "Compare the architecture of Gothic and Romanesque cathedrals",
    "What are the differences between direct and representative democracy?",
    "Compare the painting techniques of impressionism and expressionism?",

    # 장단점 및 다면적 분석 (25개)
    "What are the benefits and drawbacks of artificial intelligence in healthcare?",
    "Analyze the pros and cons of globalization",
    "What are the advantages and disadvantages of remote work?",
    "Evaluate the benefits and risks of genetic engineering",
    "What are the pros and cons of electric vehicles?",
    "Analyze the advantages and disadvantages of social media",
    "What are the benefits and drawbacks of free trade agreements?",
    "Evaluate the pros and cons of cryptocurrency",
    "What are the advantages and disadvantages of nuclear power plants?",
    "Analyze the benefits and risks of space exploration",
    "What are the pros and cons of universal basic income?",
    "Evaluate the advantages and disadvantages of online education?",
    "What are the benefits and drawbacks of automation in manufacturing?",
    "Analyze the pros and cons of mandatory vaccination programs",
    "What are the advantages and disadvantages of fast food?",
    "Evaluate the benefits and risks of cloud computing",
    "What are the pros and cons of genetically modified organisms (GMOs)?",
    "Analyze the advantages and disadvantages of high-speed rail",
    "What are the benefits and drawbacks of wind energy?",
    "Evaluate the pros and cons of standardized testing in education",
    "What are the advantages and disadvantages of biodiesel fuel?",
    "Analyze the benefits and risks of facial recognition technology",
    "What are the pros and cons of charter schools?",
    "Evaluate the advantages and disadvantages of telehealth services",
    "What are the benefits and drawbacks of hydroelectric dams?",
]

SEQUENTIAL_QUERIES = [
    # 인과 연쇄 추론 (30개)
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
    "How does deforestation contribute to climate change and biodiversity loss?",
    "Trace the development of democracy from ancient Athens to modern times",
    "How did the discovery of antibiotics transform modern medicine?",
    "Explain how the steam engine led to the Industrial Revolution",
    "How does income inequality affect social mobility and economic growth?",
    "Trace the evolution of human language from primitive communication to writing systems",
    "How did the agricultural revolution change human civilization?",
    "Explain how fossil fuel combustion contributes to global warming",
    "How does education level impact employment opportunities and lifetime earnings?",
    "Trace the development of computing from mechanical calculators to artificial intelligence",
    "How did the Enlightenment influence the American and French Revolutions?",
    "Explain how the discovery of DNA led to modern biotechnology",
    "How does poverty affect child development and educational outcomes?",
    "Trace the evolution of transportation from horses to electric vehicles",
    "How did World War I lead to World War II?",
    "Explain how the discovery of electricity revolutionized society",
    "How does air pollution affect respiratory health and life expectancy?",
    "Trace the development of vaccines from smallpox to mRNA technology",
    "How did the Cold War influence technological and space race development?",
    "Explain how social media algorithms influence political polarization",

    # 다단계 복합 추론 (20개)
    "Why do countries with higher education levels tend to have stronger economies and better health outcomes?",
    "How does social media use influence mental health, relationships, and political views?",
    "Why are some countries more innovative than others in terms of patents and startups?",
    "How does childhood nutrition affect cognitive development, academic performance, and adult income?",
    "Why do financial crises in one country tend to spread globally?",
    "How does urbanization impact public health, disease transmission, and healthcare access?",
    "Why do some species adapt to environmental changes while others go extinct?",
    "How does technology adoption affect labor productivity, employment rates, and wage inequality?",
    "Why do political revolutions happen and what are their short-term and long-term consequences?",
    "How does cultural exchange through trade influence artistic movements and scientific progress?",
    "Why do some educational reforms succeed while others fail?",
    "How does climate change affect agricultural productivity, food security, and migration patterns?",
    "Why do some startups succeed exponentially while most fail?",
    "How does parenting style affect child behavior, academic success, and adult relationships?",
    "Why do some cities become innovation hubs while others decline?",
    "How does exercise affect brain function, mood, and cognitive aging?",
    "Why do some languages spread globally while others disappear?",
    "How does income inequality affect crime rates, health outcomes, and political stability?",
    "Why do some scientific theories gain acceptance while others are rejected?",
    "How does early childhood education affect lifetime earnings, health, and social outcomes?",
]

ALL_QUERIES_EXPANDED = DIRECT_QUERIES + PARALLEL_QUERIES + SEQUENTIAL_QUERIES

QUERY_TO_EXPECTED_STRATEGY_EXPANDED = {}
for q in DIRECT_QUERIES:
    QUERY_TO_EXPECTED_STRATEGY_EXPANDED[q] = "DIRECT"
for q in PARALLEL_QUERIES:
    QUERY_TO_EXPECTED_STRATEGY_EXPANDED[q] = "PARALLEL"
for q in SEQUENTIAL_QUERIES:
    QUERY_TO_EXPECTED_STRATEGY_EXPANDED[q] = "SEQUENTIAL"


def get_expanded_queries_by_type(query_type: str) -> list[str]:
    """전략 유형별 확장된 질의 반환"""
    if query_type.upper() == "DIRECT":
        return DIRECT_QUERIES.copy()
    elif query_type.upper() == "PARALLEL":
        return PARALLEL_QUERIES.copy()
    elif query_type.upper() == "SEQUENTIAL":
        return SEQUENTIAL_QUERIES.copy()
    else:
        raise ValueError(f"Unknown query type: {query_type}")


def get_all_expanded_queries() -> list[str]:
    """전체 확장된 질의 반환"""
    return ALL_QUERIES_EXPANDED.copy()


def get_expected_strategy_expanded(query: str) -> str:
    """질의에 대한 예상 전략 반환"""
    return QUERY_TO_EXPECTED_STRATEGY_EXPANDED.get(query, "unknown")


def print_expanded_query_summary():
    """확장된 질의 데이터셋 요약 출력"""
    print("=" * 80)
    print("확장된 테스트 질의 데이터셋 (논문용)")
    print("=" * 80)
    print(f"전체 질의: {len(ALL_QUERIES_EXPANDED)}개")
    print(f"  - DIRECT (단순 사실): {len(DIRECT_QUERIES)}개")
    print(f"  - PARALLEL (비교/분석): {len(PARALLEL_QUERIES)}개")
    print(f"  - SEQUENTIAL (복합 추론): {len(SEQUENTIAL_QUERIES)}개")
    print("=" * 80)

    print("\n[DIRECT Queries - 샘플]")
    for i, q in enumerate(DIRECT_QUERIES[:3], 1):
        print(f"  {i}. {q}")
    print(f"  ... (총 {len(DIRECT_QUERIES)}개)")

    print("\n[PARALLEL Queries - 샘플]")
    for i, q in enumerate(PARALLEL_QUERIES[:3], 1):
        print(f"  {i}. {q}")
    print(f"  ... (총 {len(PARALLEL_QUERIES)}개)")

    print("\n[SEQUENTIAL Queries - 샘플]")
    for i, q in enumerate(SEQUENTIAL_QUERIES[:3], 1):
        print(f"  {i}. {q}")
    print(f"  ... (총 {len(SEQUENTIAL_QUERIES)}개)")
    print("=" * 80)


if __name__ == "__main__":
    print_expanded_query_summary()
