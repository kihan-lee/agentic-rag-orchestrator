# 학위논문 정오표

이기한, 「Agentic RAG의 성능과 효율 간 상충관계 최적화를 위한 경량 적응형 오케스트레이션 연구」, 국민대학교 소프트웨어융합대학원 석사학위논문, 2025년 12월.

위 논문의 실험 5(Ablation test)에서 4B 모델의 결과가 잘못 측정되었기에 아래와 같이 바로잡습니다.

## 정정 사유

4B 어댑터를 평가할 때 base model을 지정하지 않아, 설정 파일의 기본값인 Gemma-3-1B에 4B 어댑터가 로드되었습니다. 두 모델은 layer 이름과 크기가 서로 달라 어댑터 가중치가 하나도 적용되지 않았지만, 경고만 출력되고 평가는 그대로 진행되었습니다. 그래서 논문에 4B_10k로 실린 수치는 실제로는 fine-tuning하지 않은 Gemma-3-1B의 결과입니다.

## 정정 내용

| 쪽 | 위치 | 정정 전 | 정정 후 |
|---|---|---|---|
| 44 | 표 11, 4B_10k 라우팅 정확도 | 86.0% | 100.0% (150/150) |
| 44 | 표 11, 4B_10k 전략별 정확도 (DIRECT, PARALLEL, SEQUENTIAL) | 94%, 80%, 84% | 100%, 100%, 100% |
| 44 | 표 11, 4B_10k 평균 지연시간과 평균 토큰 소비량 | 83.2초, 1,212 | 삭제 |
| 44 | 표 12, 4B_10k 예측 분포 (DIRECT, PARALLEL, SEQUENTIAL) | 60, 45, 45 | 50, 50, 50 |

평균 지연시간과 평균 토큰 소비량은 fine-tuning하지 않은 1B 모델이 고른 전략으로 측정된 값입니다. 다시 측정하지 않았으므로 삭제합니다.

## 철회하는 서술

4B의 정확도가 1B보다 낮다는 잘못된 결과를 근거로 한 다음 서술을 철회합니다.

- 44쪽: "1B_10k가 4B_10k보다 라우팅 정확도가 12.7% 높은 것을 확인할 수 있다"와 그 뒤에 이어지는 4B 오분류 경향 분석
- 44~45쪽: 이 차이를 최적화 불균형, 과소적합, 역 스케일링(Inverse Scaling)으로 해석한 문단
- 46쪽 5.1절: "상대적으로 더 큰 4B 모델(86.0%)보다 1B 모델이 최적화 불균형 문제 없이 효율적인 과업 정확도 달성을 입증하였다"
- 46쪽 5.2절: "라우팅 과업에서 1B 모델이 4B 모델보다 상대적으로 높은 정확도를 달성하였는데"로 시작하는 문장
- 국문요약(vi쪽): "Ablation Study 결과에서는 1B 규모의 모델이 4B 규모의 모델보다 더 높은 라우팅 정확도를 달성하였다"와 그 해석. "더 큰 매개변수의 모델보다 의사결정 작업에서 더 효율적이고 정확할 수 있음을 입증하였다"에서는 4B와의 비교를 근거로 한 부분
- Abstract(53~54쪽): "Notably, ablation studies revealed that the 1B model outperformed its 4B counterpart"부터 "superior task-specific adaptation"까지. "purpose-built sLMs can outperform larger general-purpose models"에서는 4B와의 비교를 근거로 한 부분. 키워드 Inverse Scaling

## 정정 후 결과

같은 150개 query에서 4B는 150개, 1B는 148개를 올바르게 분류했습니다. 두 모델의 차이는 2개이며 통계적으로 유의하지 않습니다(McNemar 정확 검정, p = 0.5). 따라서 작은 모델이 더 정확하다는 결론은 성립하지 않습니다. 1B 모델은 크기가 4B의 약 4분의 1이지만 정확도 차이는 query 2개에 그쳤습니다.

1B 라우터의 정확도 98.7%(148/150)에는 변동이 없습니다. 다시 실행했을 때에도 논문 실험과 같은 두 query를 틀렸습니다.

이 오류는 4B 어댑터를 쓴 실험 5에만 해당합니다. 나머지 실험은 1B base model에 1B 어댑터를 쓰므로 같은 문제가 생기지 않습니다. 다만 나머지 실험의 수치를 이번에 다시 검증한 것은 아닙니다.

## 그 밖의 표기 오류

같은 표를 확인하다가 찾은 표기 오류로, 위 결론과는 관계가 없습니다. 정정 후의 값은 모델 파일과 어댑터 파일에서 가중치 수를 직접 세어 확인했습니다.

| 위치 | 정정 전 | 정정 후 |
|---|---|---|
| 표 11 총 매개변수 수 | 1.3B (1B), 4.0B (4B) | 1.0B (999,885,952), 4.3B (4,300,079,472) |
| 표 11 학습 매개변수 수 | 0.9M (1B), 3.6M (4B) | 26.1M (26,091,520), 65.6M (언어 모델 59.6M, 비전 타워 6.0M) |
| 30쪽 본문과 표 7의 학습 매개변수 수 | 26.3M (2.63%, 2.61%) | 26.1M (2.61%) |

## 확인 근거

- 논문 실험 당시의 스크립트(이 저장소에는 없음)는 4B 모델을 만들 때 어댑터 경로만 넘겼습니다. base model은 `config.yaml`의 `orchestrator_model_id: "google/gemma-3-1b-it"`를 따르기 때문에 1B 모델이 로드되었습니다. 이 저장소의 `AdaptiveRAGSystem`도 base model을 인자로 받지 않습니다.
- 표 11의 지연시간과 토큰 수(105.4, 1,390, 83.2, 1,212)는 2025년 10월 28일 실행 결과와 일치합니다. 2025년 11월 1일 실행 결과에는 fine-tuning하지 않은 1B 모델 항목이 따로 있는데, 4B 두 항목의 정확도(0.86), 전략별 정확도(0.94, 0.80, 0.84), 예측 분포(60, 45, 45)가 이 항목과 모두 같았습니다. 두 결과 파일은 이 저장소에 없습니다.
- 2026년 12월 16일에 세 가지 구성을 다시 실행했습니다(DGX Spark, bf16).
  - 1B base model + 4B 어댑터: 어댑터를 켰을 때와 껐을 때의 예측이 150개 query 모두에서 같았습니다. 정답은 128개였습니다. 논문 실험에서는 129개였는데, 실행 환경에 따라 일부 query의 예측이 달라집니다(CPU에서는 131개).
  - 4B base model + 4B 어댑터: 정답 150개
  - 1B base model + 1B 어댑터: 정답 148개

## 저장소 변경 사항

- `results/exp4_ablation_study.png`를 삭제했습니다. 이 그림의 4B 막대 두 개(Small Data, Large Data)는 모두 같은 오류로 fine-tuning하지 않은 1B를 측정한 값입니다. 이전 커밋 기록에는 남아 있습니다.
- README의 학습 매개변수 수를 26.3M에서 26.1M으로 고쳤습니다.

2026년 12월 16일, 이기한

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
