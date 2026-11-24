# Bonsai NCSN 위치 Prior 적용 시점

## 기존 Rendering-guided 실행 감사

보관된 `bonsai-render-guided-g0fu_7ct/gpu-t6m7vbte`는 RTX A5000, seed 0, 학습 8뷰·평가 37뷰, 초기 4,096개, 1,000 iterations에서 실행했다. 각 r에서 초기화만 적용한 군과 Guided 군의 보관 `input.ply` SHA-256이 일치했다. [준비 설정](../runs/bonsai-render-guided-g0fu_7ct/config.json) · [실행 설정](../runs/bonsai-render-guided-g0fu_7ct/gpu-t6m7vbte/config.json) · [감사 JSON](../runs/bonsai-prior-analysis-201y5e59/1-gpu-t6m7vbte/archive_schedule_audit.json)

- **첫 Prior 10, 마지막 Prior 500, 총 50회.** `every=10`, `last=500`과 두 JSONL의 전체 iteration 목록이 일치한다. 기존 Adam step 직후 Prior 적용마다 한 줄을 남기므로 50줄은 전체 적용 횟수다.
- **첫 densify/prune 호출은 600.** 기본 설정은 `densify_from_iter=500`, `densification_interval=100`, `densify_until_iter=15000`이다. 호출 조건은 `iteration > 500`, `iteration % 100 == 0`, `iteration < 15000`이다. 완료된 1,000-iteration 실행에는 600, 700, 800, 900, 1000에 이 블록이 실행된다. Prior 적용 중 clone·split·prune은 발생하지 않았다. 보관 기록에서 처음으로 실제 추가·삭제된 iteration이나 호출별 개수는 확인할 수 없었다.
- **가중치 및 이동 상한.** `λ=1.0`, `σ=0.10`, `h=0.15σ²`이며 학습 중 제안에는 확률 이동항이 없다. Gaussian별 제안 길이 상한은 정규화 좌표 0.02, 월드 좌표 약 0.130638이다. 이 상한은 고정 목표를 만드는 제안에 적용된다. 실제 위치 이동은 기존 Adam의 gradient와 상태로 결정된다.
- **최종 Gaussian 수의 기준.** 기존 3DGS는 iteration 1000의 PLY를 해당 iteration의 density 호출 전에 저장한다. 최종 렌더는 이 PLY를 읽는다. 체크포인트는 density 호출 후 저장되므로 아래 표와 새 분석 모두 렌더에 사용한 PLY 개수를 기준으로 하고 마지막 호출 후 개수를 따로 기록한다. [학습 루프](../vendor/gaussian-splatting/train.py)

## 실행된 GPU 결과

| 보관 실험 | PSNR (dB) | SSIM | 초기 → 렌더 PLY Gaussian 수 | DSCF5653 PSNR / SSIM |
|---|---:|---:|---:|---:|
| r=1 초기화만 | 11.76425 | 0.379432 | 4,096 → 7,245 | 10.643 / 0.236877 |
| r=1 기존 Guided | 12.07292 | 0.384005 | 4,096 → 7,126 | 10.813 / 0.258973 |
| r=2 초기화만 | 12.39432 | 0.385571 | 4,096 → 7,439 | 11.820 / 0.261207 |
| r=2 기존 Guided | 12.11211 | 0.380292 | 4,096 → 7,413 | 6.638 / 0.207207 |

| 대응 초기화 대비 | 평균 ΔPSNR | 중앙 ΔPSNR | 하위 5% ΔPSNR | 최악 ΔPSNR | PSNR 개선 | SSIM 개선 |
|---|---:|---:|---:|---:|---:|---:|
| r=1 기존 Guided | +0.309 | +0.152 | −1.302 | −5.407 (DSCF5725) | 26/37 | 24/37 |
| r=2 기존 Guided | −0.282 | +0.027 | −3.046 | −5.182 (DSCF5653) | 20/37 | 19/37 |

하위 5%는 뷰별 차이의 5번째 백분위수다. r=2의 DSCF5653은 픽셀의 96.0%에서 절대 오차가 증가했다. r=1도 평균 PSNR은 개선됐지만 개별 뷰에서 큰 하락이 나타났다. [집계 CSV](../runs/bonsai-prior-analysis-201y5e59/1-gpu-t6m7vbte/schedule_metrics.csv) · [분포 PDF](../runs/bonsai-prior-analysis-201y5e59/1-gpu-t6m7vbte/view_psnr_distribution.pdf) · [r=1 뷰별 CSV](../runs/bonsai-prior-analysis-201y5e59/1-gpu-t6m7vbte/guided-r1/per_view.csv) · [r=2 뷰별 CSV](../runs/bonsai-prior-analysis-201y5e59/1-gpu-t6m7vbte/guided-r2/per_view.csv) · [DSCF5653 렌더·GT·오차 지도](../runs/bonsai-prior-analysis-201y5e59/1-gpu-t6m7vbte/guided-r2/focus/comparison.png)

기존 로그의 step별 요약값을 50 step에 걸쳐 중앙값으로 집계했다. r=1/r=2의 음수 cosine 비율은 52.9%/53.8%, 평균 Prior norm을 평균 렌더 norm으로 나눈 비율은 0.267/0.239였다. step별 평균 월드 이동은 NCSN 제안 0.05045/0.04789, Adam 실제 이동 0.000324/0.000310이었다. 가우시안별 gradient 비율과 특정 뷰에서 악화된 픽셀의 원인은 기존 로그로 복원할 수 없다. [Gradient 그래프](../runs/bonsai-prior-analysis-201y5e59/1-gpu-t6m7vbte/position_gradients.pdf) · [전체 요약](../runs/bonsai-prior-analysis-201y5e59/1-gpu-t6m7vbte/summary.json)

## 새 실험의 설정과 계측

같은 r 안에서 초기 PLY·동결 checkpoint·고정 Ray 행, 학습·평가 이미지, optimizer와 렌더 손실, density 설정, 학습 예산, 가중치·sigma·상한을 공유한다. 사전에 고정한 50/200은 3DGS iteration 구간이며, 한 변수만 비교하기 위해 기존 매 10 iteration 적용 주기를 유지한다. 시작·종료는 포함 경계다. Upstream의 마지막 iteration에는 Adam step이 없다. [준비 Manifest](../runs/bonsai-prior-schedule-07avgr4m/config.json) · [seed 0 실행 계획](../runs/bonsai-prior-schedule-07avgr4m/plan.json)

| 실험 | 구간 | 실제 적용 예정 iteration | r=1 | r=2 |
|---|---|---|---|---|
| A0 초기화만 | — | 0회 | 보관 완료 · 새 실행 준비 | 보관 완료 · 새 실행 준비 |
| A1 초기 50 | 1–50 | 10–50, 5회 | 준비 | 준비 |
| A2 초기 200 | 1–200 | 10–200, 20회 | 준비 | 준비 |
| A3 첫 density 호출 전 | 1–599 | 10–590, 59회 | 준비 | 준비 |
| 기존 Guided | 1–500 | 10–500, 50회 | 보관 완료 | 보관 완료 |
| A4 density 호출 이후 | — | 보류 | 행 대응 미구현 | 행 대응 미구현 |

A3의 510~590에서 9회가 추가되므로 기존 Guided와 구분된다. 사용자 지정 구간은 `--schedule custom --prior-start … --prior-last …`로 실행한다. 각 Gaussian의 고정 Ray는 density 호출 시 행 추가·삭제에 따라 추적되지 않는다. 새 런처는 활성 Prior step이 첫 density 호출과 겹치거나 이후에 있으면 실행 전에 거부한다. 학습 루프에도 같은 검사와 checkpoint 재개 검사로 행 대응을 보호한다. Graphdeco renderer와 rasterizer 소스는 그대로다.

- `position_prior.jsonl`과 `position_diagnostics/*.npz`는 적용 iteration, 가우시안별 렌더·Prior gradient와 norm, cosine과 제외된 near-zero 행, gradient norm 비율 `R_i` (`ε=1e-12`), 클립 전·후 제안, 동일 Adam step 전후 중심과 Ray 성분을 기록한다. 동일 학습 뷰의 RGB 손실과 고정 detached 목표에 대한 prior 손실을 같은 step 전후에 계산한다. Adam 업데이트에는 렌더와 Prior뿐 아니라 누적 moment가 반영된다.
- `training_trace.jsonl`은 매 iteration 업데이트 직전 현재 학습 뷰의 렌더 loss·PSNR·SSIM과 개수를 기록한다. `densification.jsonl`은 초기 개수, clone·split 자식·split 부모 제거·prune 개수와 최종 개수 및 호출 바로 전후 37뷰 평균 PSNR·SSIM을 기록한다. 이 품질 지표는 실수 RGB 렌더에서 계산하므로 최종 PNG를 채점한 표와 계산 시점이 다르다.
- 분석은 실제 적용 로그와 계획을 대조한 뒤 A0 대비 37뷰의 분포, 고정 DSCF5653과 조건별 최악 뷰의 GT·렌더·오차 지도를 저장한다. 초기/후기 gradient 통계, density 개수와 품질 변화 곡선도 저장한다. `--disable-density-control`은 별도 대조에서 같은 Prior 구간을 유지한 채 clone·split·prune과 해당 블록의 opacity reset을 함께 끈다.
- 대표 조건을 seed 1·2로 반복할 때 NCSN 모델과 초기화 PLY는 seed 0에서 고정한다. 이 반복은 3DGS 최적화 변동을 측정한다. 분석기에 대응하는 seed 0·1·2 시도 경로를 넘기면 평균과 표본 표준편차를 저장한다. 학습 중 Prior에 이득이 확인되고 별도 validation split을 확보하면 선택한 한 구간에서 λ를 0.5·1·2배로 비교한다.

## 검증 범위와 연구 해석

- **확인한 결과.** 같은 초기 PLY에서 50회의 Prior가 있을 때 r=1 평균은 증가했고 r=2 평균은 감소했다. 초기화만 비교하면 두 r 모두 이 파일럿의 B1-random 평균 PSNR 11.667 dB를 상회했다. 이는 같은 장면의 255뷰 teacher를 사용한 단일 seed 결과다. [보관 비교 JSON](../runs/bonsai-render-guided-g0fu_7ct/gpu-t6m7vbte/comparison.json)
- **미검증 가설.** H1의 실제 기하 개선에는 독립 위치 GT 또는 적절한 기하 대조가 필요하다. H2·H3의 최적 적용 구간과 r별 차이에는 A1~A3 재실행이 필요하다. H4, DSCF5653 하락과 방향 충돌·이동량·density의 인과 관계에는 계측된 새 GPU 실행과 통제 대조가 필요하다. 보관 평균 gradient 비율이나 최종 Gaussian 개수 차이만으로 원인을 설명할 수 없다.
- **현재 실행 상태.** 체크포인트·시작 PLY의 SHA-256, 4,096행의 XYZ·Ray 대응, 8/37 카메라 분할, CPU 대리 손실의 gradient와 Adam 1회 step, Prior 경계, 보관 렌더 재채점을 검증했다. 현재 실행 셸의 NVIDIA 장치 부재로 새 렌더 계측과 1,000 iteration 실행은 시작되지 않았다. [CPU 스모크](../runs/NCSN-refinement-smoke-i_dvaz6k/results.json) · [GPU 명령](../README.md#ncsn-위치-prior-적용-시점-ablation)
