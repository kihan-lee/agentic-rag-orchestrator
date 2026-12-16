# 학위논문 정오표

대상: 이기한, 「Agentic RAG의 성능과 효율 간 상충관계 최적화를 위한 경량 적응형 오케스트레이션 연구」, 국민대학교 소프트웨어융합대학원 석사학위논문, 2025년 12월.

작성: 2026년 12월 16일

## 1. 무엇이 틀렸는가

실험 5(Ablation test)의 4B 모델 수치가 틀렸습니다.

4B 어댑터를 평가하는 코드가 기반 모델을 지정하지 않아, 설정 파일의 기본값인 Gemma-3-1B에 4B 어댑터를 불러왔습니다. 두 모델은 층 이름과 크기가 달라 어댑터 가중치가 하나도 적용되지 않았고, 불러오는 과정은 경고만 내고 그대로 진행됐습니다. 그 결과 "4B_10k"라고 적힌 열은 실제로는 미세 조정하지 않은 Gemma-3-1B를 측정한 값입니다.

## 2. 정정 내용

표 11의 4B_10k 열 (44쪽)

| 항목 | 논문 | 정정 |
|---|---|---|
| 라우팅 정확도 | 86.0% | 100.0% (150/150) |
| DIRECT 정확도 | 94% | 100% |
| PARALLEL 정확도 | 80% | 100% |
| SEQUENTIAL 정확도 | 84% | 100% |
| 평균 지연시간(초) | 83.2 | 철회. 미세 조정하지 않은 1B가 고른 전략으로 잰 값이며 다시 재지 않았음 |
| 평균 토큰 소비량 | 1,212 | 철회. 같은 이유 |

표 12의 4B_10k 예측 열 (44쪽)

| 질의 전략 | 논문 | 정정 |
|---|---|---|
| DIRECT | 60 | 50 |
| PARALLEL | 45 | 50 |
| SEQUENTIAL | 45 | 50 |

## 3. 철회하는 서술

4B가 1B보다 정확도가 낮다는 것을 전제로 한 서술을 모두 철회합니다.

- 44쪽: "1B_10k가 4B_10k보다 라우팅 정확도가 12.7% 높은 것을 확인할 수 있다"와, 이어지는 4B 오분류 경향 분석
- 44~45쪽: 최적화 불균형, 과소적합, 역 스케일링(Inverse Scaling)으로 해석한 문단
- 46쪽 5.1: "상대적으로 더 큰 4B 모델(86.0%)보다 1B 모델이 최적화 불균형 문제 없이 효율적인 과업 정확도 달성을 입증하였다"
- 46쪽 5.2: "라우팅 과업에서 1B 모델이 4B 모델보다 상대적으로 높은 정확도를 달성하였는데"로 시작하는 문장
- 국문요약 vi쪽: "Ablation Study 결과에서는 1B 규모의 모델이 4B 규모의 모델보다 더 높은 라우팅 정확도를 달성하였다"와 그 해석, 그리고 "더 큰 매개변수의 모델보다 의사결정 작업에서 더 효율적이고 정확할 수 있음을 입증하였다" 중 4B 비교에 기댄 부분
- Abstract 53~54쪽: "Notably, ablation studies revealed that the 1B model outperformed its 4B counterpart"부터 "superior task-specific adaptation"까지, "purpose-built sLMs can outperform larger general-purpose models" 중 4B 비교에 기댄 부분, 키워드 Inverse Scaling

## 4. 정정 후에 말할 수 있는 것

- 같은 150문항에서 4B는 150개, 1B는 148개를 맞혔습니다. 차이는 2문항이고 통계적으로 구분되지 않습니다(McNemar exact p = 0.5).
- "작은 모델이 더 정확하다"는 결론은 성립하지 않습니다. 남는 서술은 "1B 모델이 4B의 약 4분의 1 크기로 2문항 차이의 정확도를 냈다"입니다.

## 5. 영향받지 않는 것

- 1B 라우터의 98.7%(148/150)는 그대로입니다. 다시 돌렸을 때 틀린 두 문항까지 같았습니다.
- 이 오류는 4B 어댑터를 불러오는 실험 5에서만 생깁니다. 다른 실험의 라우터는 1B 기반 모델에 1B 어댑터를 쓰므로 같은 오류가 생기지 않습니다.
- 다만 이 정오표는 다른 실험의 수치를 다시 검증한 것이 아닙니다.

## 6. 같은 표에서 함께 발견한 불일치

어댑터 파일과 모델 파일의 가중치 수를 직접 세어 확인했습니다. 4B 결론과는 무관합니다.

| 위치 | 논문 | 파일에서 센 값 |
|---|---|---|
| 표 11 총 매개변수 수 | 1.3B (1B), 4.0B (4B) | 1.0B (999,885,952), 4.3B (4,300,079,472) |
| 표 11 학습 매개변수 수 | 0.9M (1B), 3.6M (4B) | 26.1M (26,091,520), 65.6M (언어 모델 59.6M, 비전 타워 6.0M) |
| 30쪽 본문, 표 7 | 26.3M (2.63%, 2.61%) | 26.1M (2.61%) |

## 7. 확인 방법

- 원인 코드: 논문 당시 실험 스크립트(이 저장소에는 없음)는 4B 변형을 어댑터 경로만 주고 만들었습니다. 기반 모델은 `config.yaml`의 `orchestrator_model_id: "google/gemma-3-1b-it"`에서 오므로 1B가 불렸습니다. 이 저장소의 `AdaptiveRAGSystem`도 기반 모델을 인자로 받지 않습니다.
- 논문 당시 결과 파일(이 저장소에는 없음): 표 11의 지연시간과 토큰 수(105.4, 1,390, 83.2, 1,212)는 2025년 10월 28일 실행 결과와 일치합니다. 기반 모델 항목을 고쳐 다시 돌린 2025년 11월 1일 실행에서는 4B 두 항목이 미세 조정하지 않은 1B 항목과 정확도(0.86), 전략별 정확도(0.94, 0.80, 0.84), 예측 분포(60, 45, 45)가 모두 같습니다.
- 재실행(2026년 12월 16일, DGX Spark, bf16):
  - 1B 기반 + 4B 어댑터: 어댑터를 켠 예측과 끈 예측이 150문항 모두 같음. 정답 128개(논문 당시 실행에서는 129개였음. 실행 환경에 따라 경계 문항 몇 개의 예측이 달라짐)
  - 4B 기반 + 4B 어댑터: 정답 150개
  - 1B 기반 + 1B 어댑터: 정답 148개

## 8. 이 저장소에서 바뀐 것

- `results/exp4_ablation_study.png`를 내렸습니다. 이 그림의 4B 막대 두 개(Small Data, Large Data)는 모두 같은 오류로 미세 조정하지 않은 1B를 잰 값입니다. 이전 커밋 기록에는 남아 있습니다.
- README의 학습 매개변수 수를 26.3M에서 26.1M으로 고쳤습니다.

---

# Erratum

Kihan Lee, "A Study on Lightweight Adaptive Orchestration to Optimize the Performance-Efficiency Trade-off in Agentic RAG", master's thesis, Kookmin University, December 2025.

The 4B column of the ablation (Tables 11 and 12, p. 44) is wrong. The evaluation script loaded the 4B adapter onto the default Gemma-3-1B base model. No adapter weight matched that model, loading continued with only a warning, and the column reports the un-adapted Gemma-3-1B.

| | Thesis | Corrected |
|---|---|---|
| Routing accuracy, 4B_10k | 86.0% | 100.0% (150/150) |
| Per-class accuracy (DIRECT, PARALLEL, SEQUENTIAL) | 94%, 80%, 84% | 100%, 100%, 100% |
| Predicted strategies (DIRECT, PARALLEL, SEQUENTIAL) | 60, 45, 45 | 50, 50, 50 |
| Latency 83.2 s, tokens 1,212 | reported | withdrawn, not re-measured |

Withdrawn: the claim that the 1B router is more accurate than the 4B router, and its interpretation as optimization imbalance or inverse scaling (pp. 44-46, both abstracts, keyword "Inverse Scaling"). On the same 150 queries the two routers differ on 2 queries (150 vs 148 correct, McNemar exact p = 0.5).

Unaffected: the 98.7% (148/150) of the 1B router, which reproduces down to the same two errors. Other experiments were not re-verified here.

Also found in the same tables, unrelated to the conclusion: total parameters are 1.0B and 4.3B (not 1.3B and 4.0B), and trainable parameters are 26.1M and 65.6M (not 0.9M and 3.6M; p. 30 and Table 7 say 26.3M).

In this repository: the figure `results/exp4_ablation_study.png` showed the wrong 4B values in both of its 4B bars and has been removed (it remains in the commit history), and the trainable parameter count in the README was corrected from 26.3M to 26.1M.
