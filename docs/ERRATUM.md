# 학위논문 정오표

- 논문: 「Agentic RAG의 성능과 효율 간 상충관계 최적화를 위한 경량 적응형 오케스트레이션 연구」
- 저자: 이기한
- 학위: 국민대학교 소프트웨어융합대학원 석사학위논문, 2025년 12월
- 정정 대상: 실험 5(Ablation test)에서 잘못 측정된 4B 모델의 결과
- 정정 일자: 2026년 12월 16일

## 원인

4B 어댑터의 평가 과정에서 base model을 지정하지 않아, 설정 파일의 기본값인 Gemma-3-1B에 4B 어댑터가 로드되었다. 두 모델은 layer의 이름과 크기가 서로 달라 어댑터 가중치가 전혀 적용되지 않았으나, 경고 메시지만 출력된 채 평가가 그대로 진행되었다. 따라서 논문에 4B_10k로 제시한 수치는 실제로는 fine-tuning을 수행하지 않은 Gemma-3-1B의 결과이다.

## 정정 내용

| 쪽 | 위치 | 정정 전 | 정정 후 |
|---|---|---|---|
| 44 | 표 11, 4B_10k 라우팅 정확도 | 86.0% | 100.0% (150/150) |
| 44 | 표 11, 4B_10k 전략별 정확도 (DIRECT, PARALLEL, SEQUENTIAL) | 94%, 80%, 84% | 100%, 100%, 100% |
| 44 | 표 11, 4B_10k 평균 지연시간과 평균 토큰 소비량 | 83.2초, 1,212 | 삭제 |
| 44 | 표 12, 4B_10k 예측 분포 (DIRECT, PARALLEL, SEQUENTIAL) | 60, 45, 45 | 50, 50, 50 |

평균 지연시간과 평균 토큰 소비량은 fine-tuning을 수행하지 않은 1B 모델이 선택한 전략으로 측정한 값이며, 재측정하지 않았으므로 삭제한다.

## 철회 내용

다음 내용은 4B 모델의 정확도가 1B 모델보다 낮다는 잘못된 결과를 전제로 작성된 것이므로 철회한다.

- 44쪽: "1B_10k가 4B_10k보다 라우팅 정확도가 12.7% 높은 것을 확인할 수 있다"와 이어지는 4B 오분류 경향 분석
- 44~45쪽: 이 차이를 최적화 불균형, 과소적합, 역 스케일링(Inverse Scaling)으로 해석한 문단
- 46쪽 5.1절: "상대적으로 더 큰 4B 모델(86.0%)보다 1B 모델이 최적화 불균형 문제 없이 효율적인 과업 정확도 달성을 입증하였다"
- 46쪽 5.2절: "라우팅 과업에서 1B 모델이 4B 모델보다 상대적으로 높은 정확도를 달성하였는데"로 시작하는 문장
- 국문요약(vi쪽): "Ablation Study 결과에서는 1B 규모의 모델이 4B 규모의 모델보다 더 높은 라우팅 정확도를 달성하였다"와 그에 대한 해석. "더 큰 매개변수의 모델보다 의사결정 작업에서 더 효율적이고 정확할 수 있음을 입증하였다" 중 4B 모델과의 비교에 해당하는 부분
- Abstract(53~54쪽): "Notably, ablation studies revealed that the 1B model outperformed its 4B counterpart"부터 "superior task-specific adaptation"까지. "purpose-built sLMs can outperform larger general-purpose models" 중 4B 모델과의 비교에 해당하는 부분. 키워드 Inverse Scaling

## 정정 후 결과

동일한 150개 query에 대하여 4B 모델은 150개, 1B 모델은 148개를 정확히 분류하였다. 두 모델의 차이는 2개이며 통계적으로 유의하지 않다(McNemar exact test, p = 0.5). 따라서 규모가 작은 모델이 더 정확하다는 결론은 성립하지 않는다. 1B 모델의 규모는 4B 모델의 약 4분의 1이며, 두 모델의 정확도 차이는 query 2개에 그쳤다.

1B 라우터의 라우팅 정확도 98.7%(148/150)는 변함이 없다. 재실행 결과에서도 논문 실험과 동일한 두 query를 오분류하였다.

본 오류는 4B 어댑터를 사용한 실험 5에만 해당한다. 그 외의 실험은 1B base model에 1B 어댑터를 사용하므로 동일한 문제가 발생하지 않는다. 다만 그 외 실험의 수치를 이번에 재검증한 것은 아니다.

## 그 밖의 표기 오류

다음은 동일한 표를 확인하는 과정에서 발견한 표기 오류이며, 위의 결론과는 무관하다. 정정 후의 값은 모델 파일과 어댑터 파일의 가중치 수를 직접 계산하여 확인하였다.

| 위치 | 정정 전 | 정정 후 |
|---|---|---|
| 표 11 총 매개변수 수 | 1.3B (1B), 4.0B (4B) | 1.0B (999,885,952), 4.3B (4,300,079,472) |
| 표 11 학습 매개변수 수 | 0.9M (1B), 3.6M (4B) | 26.1M (26,091,520), 65.6M (언어 모델 59.6M, 비전 타워 6.0M) |
| 30쪽 본문과 표 7의 학습 매개변수 수 | 26.3M (2.63%, 2.61%) | 26.1M (2.61%) |

## 확인 방법

- 논문 실험 당시의 스크립트(본 저장소에는 포함되어 있지 않음)는 4B 모델을 생성할 때 어댑터 경로만 전달하였다. base model은 `config.yaml`의 `orchestrator_model_id: "google/gemma-3-1b-it"`를 따르므로 1B 모델이 로드되었다. 본 저장소의 `AdaptiveRAGSystem` 역시 base model을 인자로 받지 않는다.
- 표 11의 지연시간과 토큰 수(105.4, 1,390, 83.2, 1,212)는 2025년 10월 28일 실행 결과와 일치한다. 2025년 11월 1일 실행 결과에는 fine-tuning을 수행하지 않은 1B 모델 항목이 별도로 포함되어 있으며, 4B 모델 두 항목의 정확도(0.86), 전략별 정확도(0.94, 0.80, 0.84), 예측 분포(60, 45, 45)가 이 항목과 모두 일치하였다. 두 결과 파일은 본 저장소에 포함되어 있지 않다.
- 2026년 12월 16일에 다음 세 가지 구성을 재실행하였다(DGX Spark, bf16).
  - 1B base model + 4B 어댑터: 어댑터를 적용한 경우와 적용하지 않은 경우의 예측이 150개 query 모두에서 일치하였다. 정답 수는 128개였다. 논문 실험에서는 129개였으며, 실행 환경에 따라 일부 query의 예측이 달라진다(CPU에서는 131개).
  - 4B base model + 4B 어댑터: 정답 150개
  - 1B base model + 1B 어댑터: 정답 148개

## 저장소 변경 사항

- `results/exp4_ablation_study.png`를 삭제하였다. 이 그림의 4B 막대 두 개(Small Data, Large Data)는 모두 동일한 오류로 인해 fine-tuning을 수행하지 않은 1B 모델을 측정한 값이다. 이전 커밋 기록에는 남아 있다.
- README의 학습 매개변수 수를 26.3M에서 26.1M으로 정정하였다.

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
