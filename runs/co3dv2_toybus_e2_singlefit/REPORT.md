# E2 단일 객체 NCSN 학습 능력 검증

## 상태

CPU 사전 검증, 20-update RTX A5000 smoke, 6,000-update 학습 및 여섯 checkpoint 평가는 **완료**했다. Validation, 잠금 Test, 추가 학습 및 E3는 실행하지 않았다.

## 목적과 가설

다중 객체 조건부 학습의 어려움을 제거하고 기존 E2 Conditional NCSN이 하나의 고정 Toybus deficit target 분포에서 Score field를 적합하고 독립 Gaussian Noise로부터 신규 128점을 생성하는지 검증한다. 이는 의도적인 단일 객체 fit 실험이며 객체 일반화 검증이 아니다.

## 사전 선택 객체 및 데이터

E2 basic_distribution에서 결과를 확인한 뒤 고른 것이 아니라, 해당 Oracle 진단의 사전등록 객체 `104_12348_21852`를 그대로 사용한다. 동일한 anchor 6-view 조건과 고정 E2 정규화를 유지한다. SfM 입력 206점, 실제 기존 Deficit Target Pool 2269점이다. 타깃은 입력 SfM 최근접 거리가 0.12 이상인 참조점을 0.045 voxel로 deduplicate한 배열이다. 사진측량 reference proxy이며 독립 표면 GT가 아니다.

## 방법 및 통제

ConditionalPointScore 구조·RGB/SfM/카메라 조건, DSM, Adam lr=0.001, batch=8, 초기화 seed=0, target/noise stream seed=3, 6,000 updates, σ 6→0.02의 기존 12 levels, ALD 16 updates/level 및 step factor 0.1을 유지한다. 바꾸는 요인은 학습 객체 수(95개에서 1개)다. Checkpoint는 0/1200/2400/3600/4800/6000에 저장한다.

기존 Oracle ALD와 target-direct seed 0/1/2 결과를 그대로 재사용한다. 새 Conditional ALD도 기존 frozen 초기 Gaussian과 CPU noise stream으로 같은 초기점 및 z 난수를 재생한다. 모든 점수는 필터링 전, target pool을 기준으로 계산한다.

## 결과 확인 전에 고정한 판정 기준

전체 기준은 `config.json`의 `criteria_locked_before_training`에 기록했다. Score 학습은 step 0 대비 DSM ε-MSE가 12개 중 최소 9개 σ에서 낮아지고, 가장 작은 네 σ 평균도 낮아지며, 6000-step 단일 denoising의 가장 작은 네 σ 평균 거리 개선이 양수여야 한다. 생성 gate는 6000-step 3-seed 평균이 사전 측정 Oracle 평균(거리 ≤0.0362021, Precision ≥0.981771, Recall ≥0.179668, F-score ≥0.303729, Chamfer L1 ≤0.197142)을 모두 만족하고, 세 seed 중 2개 이상에서 생성→target 거리가 Oracle seed 평균 이하인 경우다. 두 gate가 모두 통과해야 단일 객체 Score 학습과 직접 생성의 증거로 판정한다. 이는 일반화나 3DGS 성능 기준이 아니다.

Target 직접표본은 같은 유한 pool에서 추출·평가해 Precision 1 및 생성→target 거리 0이 정의상 발생한다. 따라서 이 수치는 분포를 완벽하게 재현하는 독립 baseline이 아니라 finite-pool reference다. Oracle은 target을 직접 쓰는 점별 marginal score이고 NCSN은 joint point-set score이므로 그 차이는 학습 오차와 같지 않다.

## CPU 사전 검증

Forward/backward, finite loss 및 비영 gradient, condition tensor shape, input SfM 불변성, source/target/checkpoint 해시, frozen Oracle 산출물 schema와 0.08 기준을 확인했다. CPU optimizer update는 하지 않았다. 결과는 `preflight.json`에 기록한다.

## GPU 결과

GPU 학습과 6개 checkpoint 평가를 완료했다. 최종 gate: Score learning `True`, Oracle 기준 직접 생성 `False`, 둘 다 통과 `False`.

| Updates | dist mean | P | R | F | Chamfer L1 | small-σ ε-MSE | small-σ denoise gain |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 16.63270 | 0.0000 | 0.0000 | 0.0000 | 19.93667 | 1.0438 | -0.00022 |
| 1200 | 1.22834 | 0.0365 | 0.0054 | 0.0094 | 1.63270 | 0.9594 | 0.00705 |
| 2400 | 0.88925 | 0.0312 | 0.0062 | 0.0103 | 1.25843 | 0.9005 | 0.01057 |
| 3600 | 0.81800 | 0.0547 | 0.0091 | 0.0155 | 1.17706 | 0.8645 | 0.01155 |
| 4800 | 0.62963 | 0.0677 | 0.0125 | 0.0209 | 0.96206 | 0.8574 | 0.01196 |
| 6000 | 0.61021 | 0.0625 | 0.0088 | 0.0154 | 0.93745 | 0.8473 | 0.01309 |

6000-step noise-level score probe 및 Oracle same-coordinate 비교는 `score_diagnostics.csv`; 실제 ALD 궤적과 수준별 기하는 `ald_trajectories.csv`; seed별 최종 및 cached reference 결과는 `direct_generation.csv`에 있다. 동일 좌표 범위 점군과 checkpoint 곡선은 `figures/`에 기록했다.

RTX A5000 학습은 118.80초, 최대 allocated VRAM 50.41 MiB였다. 20-step GPU smoke는 1.08초였다. 여섯 checkpoint × 세 seed × 12 ALD level, 총 216개의 새 NCSN 궤적을 저장했다. 총 CSV 행 수에는 재사용된 Oracle 궤적 36행도 포함된다. 새 NCSN은 필터링 없이 모든 seed에서 128점을 생성했다.

Score-learning gate의 MSE 개선 sigma 수는 12/12이며 가장 작은 네 sigma 평균 ε-MSE는 step 0 1.043831, step 6000 0.847255이다. 작은 네 σ 평균 denoise 거리 개선은 0.013092이다.

6000 update의 seed별 기하는 다음과 같다.

| Seed | Precision | Recall | F-score | Chamfer L1 | 생성→target 평균 거리 |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.0781 | 0.00926 | 0.01655 | 0.93227 | 0.60381 |
| 1 | 0.0625 | 0.00926 | 0.01612 | 0.97873 | 0.66966 |
| 2 | 0.0469 | 0.00793 | 0.01357 | 0.90135 | 0.55716 |

Oracle ALD 평균은 Precision 0.98177, Recall 0.17967, F-score 0.30373, Chamfer L1 0.19714, 거리 0.03620였다. NCSN은 사전 generation gate의 모든 평균 기준에 미달했고, 세 seed 모두 Oracle 평균 거리 기준도 넘지 못했다. 기존 multi-object Conditional ALD(거리 1.33107, Precision 0.02865, Recall 0.00411, F-score 0.00708, Chamfer 1.83028)보다는 수치가 나아졌지만, 이 단일 객체 실험의 사전 성공 기준은 Oracle 기준이며 통과하지 못했다. Target-direct의 Recall 0.27325 및 Chamfer 0.13444는 같은 유한 pool에서 표본을 뽑고 평가한 값이므로 자명한 거리/precision과 함께 독립 생성 기준으로 해석하지 않는다.

## 실측 결과 해석

**판정: 이 단일 객체에서 고정 noisy-target probe의 score-learning gate는 통과했지만, 독립 Gaussian Noise로부터의 생성 gate는 통과하지 못했다.** ε-MSE는 step 0보다 12/12 noise levels에서 낮았고 가장 작은 네 σ 평균도 1.04383에서 0.84725로 줄었다. 작은 네 σ 단일 denoising 거리 개선 평균도 +0.01309였다. 하지만 ALD 평균 생성→target 거리는 step 0의 16.63270에서 6000의 0.61021로 줄어든 뒤에도 Oracle 평균 0.03620보다 훨씬 컸다. Precision/Recall/F-score도 각각 0.0625/0.00881/0.01541로 Oracle보다 낮았다. 즉 이 훈련은 고정 객체의 noisy target에 대한 score 예측 개선을 보였지만, 사전 기준에 정의한 분포 생성 능력을 확인하지 못했다.

중간 checkpoint에서 평균 거리와 Chamfer는 계속 감소했지만, Precision과 Recall은 4800 update에서 각각 0.06771과 0.01249로 최고였고 6000에서 0.06250과 0.00881로 낮아졌다. 거리 감소만으로 점 집합의 support coverage가 개선됐다고 볼 수 없다. 6000-step fixed probe의 NCSN-vs-Oracle score cosine은 σ=6에서 0.99585, σ=0.02에서 0.28710으로 작아졌다. 같은 ALD 경로 좌표의 score cosine은 저 σ에서도 약 0.80이었지만 score 크기는 NCSN이 Oracle보다 크게 작았다. Oracle은 target-pool pointwise marginal score, NCSN은 joint point-set score이므로 cosine과 크기 차이는 직접적인 추정 오차로 단정할 수 없다.

기존 다중 객체 모델보다 단일 객체 수치가 향상된 점은 여러 객체를 한 모델에서 적합하는 어려움이 일부 기여했을 가능성과 일치한다. 그러나 동일 프로토콜의 재학습 간 변동, target pool 자체의 reference 편향, 단일 객체라는 제한 때문에 그 인과를 확정하지 않는다.

Oracle는 target pool을 알고 있는 pointwise marginal mixture이며 NCSN은 joint point-set score다. 같은 좌표에서 score cosine/norm은 이 차이를 포함하므로 단독으로 학습 오차를 의미하지 않는다. 평가도 같은 Train target pool을 기준으로 한 단일 객체 진단이며 범주 일반화나 3DGS 렌더 이득을 입증하지 않는다. 현재 결과로는 이 고정 설정의 single-object score 개선이 성공적 독립 생성으로 이어지지 않았다고 결론 내린다. 본 실험의 종료 조건에 따라 추가 학습·샘플러 조정·E3는 진행하지 않는다.

## 재현 및 결과 해석

실행 명령은 `REPRODUCE.md`에 있다. 단일 객체 성공은 다중 객체 성능이나 Validation/Test 일반화를 의미하지 않는다. 생성 실패 시 Score fit 부족, condition 경로 차이, Oracle joint/marginal 정의 차이를 결과와 함께 구분하며 추가 학습 또는 E3는 이 실험 범위 밖이다.
