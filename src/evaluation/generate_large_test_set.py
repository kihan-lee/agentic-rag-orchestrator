"""
대규모 테스트 데이터셋 생성 (3000개)
각 전략별 1000개씩 생성
"""

import pandas as pd
from pathlib import Path
import random


def generate_direct_queries(n=1000):
    """DIRECT 전략 쿼리 생성 (단순 사실 질문)"""
    templates = [
        "What is the capital of {}?",
        "Who invented {}?",
        "When was {} founded?",
        "What is the population of {}?",
        "What does {} mean?",
        "Where is {} located?",
        "Who is the CEO of {}?",
        "What year did {} happen?",
        "What is the definition of {}?",
        "How many {} are there?",
        "What is the currency of {}?",
        "What language is spoken in {}?",
        "Who wrote {}?",
        "What is the symbol for {}?",
        "When did {} die?",
        "What is the area of {}?",
        "Who discovered {}?",
        "What is the formula for {}?",
        "What color is {}?",
        "What is the capital city of {}?",
    ]

    entities = [
        "France", "Japan", "Germany", "Brazil", "Canada", "Australia", "India", "China",
        "the telephone", "the internet", "electricity", "penicillin", "the wheel", "paper",
        "Google", "Microsoft", "Apple", "Amazon", "Tesla", "Facebook", "IBM", "Intel",
        "New York", "London", "Tokyo", "Paris", "Berlin", "Sydney", "Mumbai", "Beijing",
        "democracy", "photosynthesis", "gravity", "DNA", "evolution", "quantum", "entropy",
        "Mount Everest", "the Pacific Ocean", "the Amazon River", "the Sahara Desert",
        "Albert Einstein", "Isaac Newton", "Marie Curie", "Charles Darwin", "Galileo",
        "the United States", "the European Union", "the United Nations", "NATO", "WHO",
        "World War I", "World War II", "the Renaissance", "the Industrial Revolution",
        "Shakespeare", "Tolstoy", "Hemingway", "Jane Austen", "George Orwell",
        "hydrogen", "oxygen", "carbon", "gold", "silver", "iron", "uranium",
        "dogs", "cats", "elephants", "whales", "tigers", "eagles", "sharks",
        "Bitcoin", "Ethereum", "blockchain", "AI", "machine learning", "neural networks",
        "the Eiffel Tower", "the Great Wall", "the Pyramids", "the Colosseum",
        "mathematics", "physics", "chemistry", "biology", "geology", "astronomy",
    ]

    queries = []
    for _ in range(n):
        template = random.choice(templates)
        entity = random.choice(entities)
        queries.append(template.format(entity))

    return queries


def generate_parallel_queries(n=1000):
    """PARALLEL 전략 쿼리 생성 (비교/분석)"""
    templates = [
        "Compare {} and {}",
        "What are the differences between {} and {}?",
        "What are the similarities between {} and {}?",
        "Analyze the pros and cons of {} versus {}",
        "Compare and contrast {} with {}",
        "What are the advantages of {} over {}?",
        "How does {} differ from {}?",
        "Compare the features of {} and {}",
        "What are the key differences between {} and {}?",
        "Evaluate {} versus {} for {}",
        "Which is better: {} or {}?",
        "Compare the performance of {} and {}",
        "Analyze {} in comparison to {}",
        "What distinguishes {} from {}?",
        "Compare the benefits of {} and {}",
        "How do {} and {} compare in terms of {}?",
        "Contrast {} with {} regarding {}",
        "What are the trade-offs between {} and {}?",
        "Compare the costs of {} versus {}",
        "Analyze the strengths and weaknesses of {} and {}",
    ]

    entity_pairs = [
        ("Python", "Java"), ("Python", "JavaScript"), ("Python", "C++"), ("Java", "C#"),
        ("React", "Vue"), ("React", "Angular"), ("MySQL", "PostgreSQL"), ("MongoDB", "Redis"),
        ("AWS", "Azure"), ("AWS", "Google Cloud"), ("Docker", "Kubernetes"), ("Git", "SVN"),
        ("democracy", "autocracy"), ("capitalism", "socialism"), ("federal", "unitary systems"),
        ("iOS", "Android"), ("Mac", "Windows"), ("Chrome", "Firefox"), ("iPhone", "Samsung"),
        ("electric cars", "gas cars"), ("solar energy", "wind energy"), ("nuclear", "coal power"),
        ("remote work", "office work"), ("online learning", "classroom learning"),
        ("cats", "dogs"), ("lions", "tigers"), ("whales", "dolphins"), ("eagles", "hawks"),
        ("winter", "summer"), ("mountains", "beaches"), ("city", "countryside"),
        ("breakfast", "dinner"), ("tea", "coffee"), ("beer", "wine"),
        ("novels", "short stories"), ("fiction", "non-fiction"), ("poetry", "prose"),
        ("football", "basketball"), ("tennis", "badminton"), ("chess", "poker"),
        ("film", "theater"), ("painting", "sculpture"), ("classical", "jazz music"),
        ("quantitative", "qualitative research"), ("inductive", "deductive reasoning"),
    ]

    contexts = ["performance", "usability", "cost", "efficiency", "scalability", "security"]

    queries = []
    for _ in range(n):
        template = random.choice(templates)
        pair = random.choice(entity_pairs)

        # 일부 템플릿은 context 필요
        if "{}" in template and template.count("{}") == 3:
            context = random.choice(contexts)
            queries.append(template.format(pair[0], pair[1], context))
        else:
            queries.append(template.format(pair[0], pair[1]))

    return queries


def generate_sequential_queries(n=1000):
    """SEQUENTIAL 전략 쿼리 생성 (다단계 추론)"""
    templates = [
        "How did {} lead to {}?",
        "Explain the causal relationship between {} and {}",
        "What were the steps that led from {} to {}?",
        "Trace the development from {} to {}",
        "How did {} evolve into {}?",
        "What is the connection between {} and {} in history?",
        "Explain how {} caused {}",
        "Describe the progression from {} to {}",
        "What events connected {} and {}?",
        "How did {} result in {}?",
        "Trace the historical path from {} to {}",
        "Explain the chain of events from {} to {}",
        "How did {} influence the development of {}?",
        "What role did {} play in causing {}?",
        "Describe how {} contributed to {}",
        "Explain the process by which {} led to {}",
        "What factors linked {} to {}?",
        "How did {} transform into {}?",
        "Trace the evolution from {} to {}",
        "Explain the sequence of events connecting {} and {}",
    ]

    event_chains = [
        ("World War I", "World War II"),
        ("the Industrial Revolution", "modern capitalism"),
        ("the printing press", "mass literacy"),
        ("the steam engine", "the Industrial Revolution"),
        ("the Renaissance", "the Scientific Revolution"),
        ("the discovery of DNA", "modern genetics"),
        ("the invention of the transistor", "the digital age"),
        ("the Enlightenment", "democratic revolutions"),
        ("colonialism", "modern geopolitics"),
        ("the Cold War", "the fall of the Soviet Union"),
        ("globalization", "cultural homogenization"),
        ("climate change", "ecological crises"),
        ("urbanization", "social inequality"),
        ("the internet", "the information age"),
        ("artificial intelligence", "job automation"),
        ("social media", "political polarization"),
        ("economic inequality", "political instability"),
        ("deforestation", "climate change"),
        ("overfishing", "marine ecosystem collapse"),
        ("antibiotic overuse", "drug-resistant bacteria"),
        ("agricultural revolution", "population growth"),
        ("the French Revolution", "Napoleonic Wars"),
        ("the Great Depression", "World War II"),
        ("the American Revolution", "French Revolution"),
        ("the Scientific Revolution", "the Enlightenment"),
        ("ancient philosophy", "modern science"),
        ("ancient Rome", "Western legal systems"),
        ("the Silk Road", "cultural exchange"),
        ("the Mongol Empire", "the spread of technology"),
        ("the Black Death", "social upheaval"),
    ]

    queries = []
    for _ in range(n):
        template = random.choice(templates)
        chain = random.choice(event_chains)
        queries.append(template.format(chain[0], chain[1]))

    return queries


def generate_test_dataset(output_path: str = None, n_per_strategy: int = 1000):
    """
    대규모 테스트 데이터셋 생성

    Args:
        output_path: 저장 경로
        n_per_strategy: 전략별 샘플 개수
    """
    print("=" * 80)
    print(f"대규모 테스트 데이터셋 생성 (각 전략별 {n_per_strategy}개)")
    print("=" * 80)

    # 각 전략별 쿼리 생성
    print(f"\n[1/4] DIRECT 쿼리 생성 중... ({n_per_strategy}개)")
    direct_queries = generate_direct_queries(n_per_strategy)

    print(f"[2/4] PARALLEL 쿼리 생성 중... ({n_per_strategy}개)")
    parallel_queries = generate_parallel_queries(n_per_strategy)

    print(f"[3/4] SEQUENTIAL 쿼리 생성 중... ({n_per_strategy}개)")
    sequential_queries = generate_sequential_queries(n_per_strategy)

    # 데이터프레임 생성
    print(f"\n[4/4] 데이터 결합 및 셔플 중...")
    data = []

    for query in direct_queries:
        data.append({"query": query, "expected_strategy": "direct"})

    for query in parallel_queries:
        data.append({"query": query, "expected_strategy": "parallel"})

    for query in sequential_queries:
        data.append({"query": query, "expected_strategy": "sequential"})

    df = pd.DataFrame(data)

    # 셔플
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    # 저장
    if output_path is None:
        output_path = Path(__file__).parent / "data" / "test_queries_3000.csv"

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(output_path, index=False, encoding='utf-8-sig')

    print("\n" + "=" * 80)
    print("데이터셋 생성 완료!")
    print("=" * 80)
    print(f"총 샘플 수: {len(df)}")
    print(f"전략별 분포:")
    print(df['expected_strategy'].value_counts())
    print(f"\n저장 경로: {output_path.resolve()}")
    print("=" * 80)

    return df


if __name__ == "__main__":
    generate_test_dataset(n_per_strategy=1000)
