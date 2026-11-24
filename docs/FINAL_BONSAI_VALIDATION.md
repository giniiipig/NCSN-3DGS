# Bonsai Sparse-view 3DGS 최종 검증

## 최종 GPU 결과 · 2026-11-23

RTX A5000에서 자연 초기화 및 831점 통제 각 4군, r=2 A0/A1 30-iteration 스모크, r=1·r=2 A0~A3 각 1,000 iterations를 완료했다. 모두 bonsai 8/37뷰, seed 0이다. 스모크는 10·20 iteration의 실제 Adam 이동과 NPZ를 확인했다. 아래 환경 제약 기록은 GPU 실행 전 CPU 점검의 이력이다. [최종 산출물 출처](../runs/bonsai-final-report-szyjfok3/sources.json)

| 초기화 | 자연 초기화 PSNR / SSIM | 831점 통제 PSNR / SSIM |
|---|---:|---:|
| B0 Known-pose Sparse SIFT | **14.912 / 0.46197** | **14.865 / 0.45536** |
| B1 랜덤 | 11.562 / 0.36709 | 12.217 / 0.38987 |
| E1 NCSN r=1 | 12.244 / 0.38547 | 12.320 / 0.38749 |
| E2 NCSN r=2 | 12.149 / 0.38275 | 12.180 / 0.39007 |

B0는 가장 높은 PSNR을 기록한 NCSN보다 자연 초기화에서 2.667 dB, 831점 통제에서 2.545 dB 앞섰다. 자연 초기화에서 두 NCSN 모두 랜덤보다 PSNR·SSIM이 상승했다. 점 수를 통제하면 r=1은 랜덤 대비 PSNR +0.103 dB·SSIM −0.00238, r=2는 −0.037 dB·+0.00020으로 이득이 지표마다 엇갈렸다. B0의 렌더 PLY는 각각 5,400·5,306점이었다. B0의 두 실행은 같은 PLY와 seed를 사용했으나 평균 PSNR이 0.047 dB 달라 GPU 재실행 간 차이가 관측됐다. 점 수를 통제해도 B0의 관측 색상·공간 분포와 NCSN의 255뷰 teacher 사용은 차이로 남는다. [표 1과 자원 비용](../runs/bonsai-final-report-szyjfok3/table1_sparse_comparison.csv) · [정성 비교](../runs/bonsai-final-report-szyjfok3/figure2_sparse_qualitative.pdf)

| 스케줄 | 횟수 | r=1 PSNR / SSIM | r=1 ΔPSNR | r=2 PSNR / SSIM | r=2 ΔPSNR |
|---|---:|---:|---:|---:|---:|
| A0 | 0 | 12.090 / 0.38623 | — | 12.058 / 0.37871 | — |
| A1 10–50 | 5 | **12.608 / 0.38940** | **+0.518** | **12.164 / 0.37944** | **+0.106** |
| A2 10–200 | 20 | 12.377 / 0.38949 | +0.287 | 11.908 / 0.37719 | −0.150 |
| A3 10–590 | 59 | 12.022 / 0.38080 | −0.068 | 11.988 / 0.38098 | −0.071 |

A1은 두 r에서 평균 PSNR이 가장 높았으나, 하위 5번째 백분위 ΔPSNR은 r=1 −1.399, r=2 −0.671 dB였고 최악 하락은 각각 −2.648, −4.961 dB였다. r=1은 A2의 하위 5번째 백분위가 −1.095 dB로 A1보다 높았다. r=2의 고정 실패 뷰 DSCF5653은 A0/A1/A2/A3에서 6.839/8.119/9.790/12.943 dB로, A3에서 가장 크게 회복했으나 37뷰 평균은 감소했다. r=2 A1~A3의 최악 하락 뷰는 DSCF5693이었다. 새 r=2 A0의 DSCF5653은 보관 A0의 11.820 dB와 차이가 크므로 보관 Guided 효과는 보관 A0와의 대응 차이로만 인용한다. [표 2 및 뷰 통계](../runs/bonsai-final-report-szyjfok3/table2_prior_schedule.csv) · [37뷰 분포](../runs/bonsai-final-report-szyjfok3/new_schedule/view_psnr_distribution.pdf) · [스케줄 그래프](../runs/bonsai-final-report-szyjfok3/figure3_schedule_vs_psnr.pdf) · [r=2 실패 뷰](../runs/bonsai-final-report-szyjfok3/figure4_schedule_failure_r2.pdf)

첫 Gaussian 추가·삭제는 8개 군 모두 iteration 600에서 발생했다. 최종 렌더 PLY는 7,164~7,455점이었다. A1의 음수 cosine 비율 중앙값은 r=1 69.0%, r=2 65.6%로 A3의 53.0%·53.8%보다 높았지만, 평균 성능 변화는 A1이 더 좋았다. 이 비교에서 충돌 비율 하나로 품질 차이를 설명하기 어렵고, 적용 기간·이동량·Densification의 인과적 기여는 분리하지 않았다. seed 1·2와 독립 기하 GT는 미측정이다. [gradient 그래프](../runs/bonsai-final-report-szyjfok3/new_schedule/position_gradients.pdf) · [Densification 전후](../runs/bonsai-final-report-szyjfok3/new_schedule/densification_quality.pdf)

## GPU 실행 전 점검 이력

| 항목 | 상태 | 근거 |
|---|---|---|
| 실험 1-A · Known-pose Sparse SIFT 대비 자연 초기화 | CPU 입력 통과 · GPU 미실행 | [831/4,096점 입력 검사](../runs/bonsai-final-verification-4svNb9CD/sparse-natural-preflight.log) · [실행 로그](../runs/bonsai-final-verification-4svNb9CD/sparse-natural-launch.log) |
| 실험 1-B · 831개 통제 | CPU 입력 통과 · GPU 미실행 | [831점 입력 검사](../runs/bonsai-final-verification-4svNb9CD/sparse-matched-preflight.log) · [실행 로그](../runs/bonsai-final-verification-4svNb9CD/sparse-matched-launch.log) |
| 실험 2 · r=2 A0/A1 스모크 | 입력과 스케줄 확인 · GPU 미실행 | [30-iteration 실행 로그](../runs/bonsai-final-verification-4svNb9CD/prior-smoke-launch.log) |
| 실험 2 · r=1, r=2 A0~A3 | 입력과 스케줄 확인 · GPU 미실행 | [1,000-iteration 실행 로그](../runs/bonsai-final-verification-4svNb9CD/prior-full-launch.log) |
| 기존 Guided 50회 | RTX A5000에서 실행 완료 · 저장 렌더 분석 확인 | [보관 결과](../runs/bonsai-render-guided-g0fu_7ct/gpu-t6m7vbte/comparison.json) · [보고서용 보관 결과표](../runs/bonsai-final-report-xdfv61l_/archived_guided/schedule_metrics.csv) |

현재 셸의 `nvidia-smi`는 NVIDIA 드라이버와 통신에 실패했다. PyTorch에서 CUDA도 감지되지 않아 새 네 실행은 학습 시작 전에 종료했다. 보관 결과는 2026-11-21 RTX A5000의 단일 seed 0 결과다. 별도 이름의 `CHATGPT_RESEARCH_SUMMARY (4).md`는 프로젝트에서 찾지 못했고, 정본의 최신 인계와 GPU 산출물을 대조했다. [GPU 환경 로그](../runs/bonsai-final-verification-4svNb9CD/nvidia-smi.log) · [Rasterizer 점검](../runs/bonsai-final-verification-4svNb9CD/rasterizer-launch.log) · [연구 요약](../CHATGPT_RESEARCH_SUMMARY.md)

## 실험 1 · Known-pose B0와 NCSN

B0는 8장의 RGB에 대한 SIFT 대응과 전체 장면 COLMAP에서 가져온 고정 포즈로 삼각측량한 831점이다. 동일한 포즈·카메라 보정·학습 8뷰·평가 37뷰·780×520을 사용한다. B0는 두 대조에서 동일한 831점 PLY를 사용한다. 사용자 요청의 E1/E2는 각각 저장 폴더 `E2-ray-isotropic`, `E3-ray-anisotropic-r2`와 대응한다. [기존 준비 설정](../runs/bonsai-sparse-colmap-v0a4qti7/config.json)

| 방법 | 자연 초기점 수 | 점 수 통제 | 초기 RGB | NCSN 타깃 |
|---|---:|---:|---|---|
| B0-Sparse SIFT | 831 | 831 | 관측 RGB, 760가지 색 | — |
| B1 무작위 | 4,096 | 831 | (128, 128, 128) | — |
| E1 등방성 r=1 | 4,096 | 831 | (128, 128, 128) | 같은 장면의 255뷰 dense 3DGS teacher |
| E2 비등방성 r=2 | 4,096 | 831 | (128, 128, 128) | 같은 장면의 255뷰 dense 3DGS teacher |

831점 대조는 B1과 두 Ray NCSN 초기 중심에서 같은 인덱스를 선택한다. 저장된 PLY의 XYZ·색과 원본 배열, Ray 단위 norm, 두 checkpoint 해시, 카메라·이미지 출처를 대조했다. 공식 초기화는 입력 RGB를 spherical harmonics의 DC로 옮기며, opacity는 0.1, rotation은 단위 회전으로 초기화한다. Scale은 각 초기 점군의 근방 거리로 정하므로 개수를 맞춰도 공간 분포와 scale이 달라질 수 있다. 색상 고정 대조는 이번 실행에 포함하지 않았다. B0는 Train-only SfM과 구분하며 NCSN teacher의 추가 영상도 함께 밝힌다. [공식 Gaussian 초기화 경로](../vendor/gaussian-splatting/scene/gaussian_model.py)

## 실험 2 · Prior Schedule

같은 r 안에서 시작 PLY와 동결 checkpoint, 고정 Ray, seed, 이미지, optimizer·렌더링 loss·학습 예산을 고정했다. A0/A1/A2/A3의 Prior 적용 예정 횟수는 0/5/20/59회다. 모든 활성 구간은 첫 densify/prune 호출인 iteration 600보다 앞선다. 보관 Guided는 iteration 10~500에 50회 적용했으며 기존 초기화 전용 군과 보관 PLY 해시가 일치한다. 비교 그래프에서 보관 점은 해당 보관 A0에 대한 차이로 표시한다. 새 GPU 학습의 A0에 보관 Guided를 직접 빼서 해석하지 않는다. [스케줄 실행 계획](../runs/bonsai-prior-schedule-07avgr4m/plan.json) · [Prior 상세 감사](PRIOR_SCHEDULE.md)

| 보관 GPU 조건 | r | Prior 횟수 | PSNR (dB) | SSIM | 렌더 Gaussian 수 |
|---|---:|---:|---:|---:|---:|
| 초기화만 | 1 | 0 | 11.76425 | 0.379432 | 7,245 |
| Guided 10–500 | 1 | 50 | 12.07292 | 0.384005 | 7,126 |
| 초기화만 | 2 | 0 | 12.39432 | 0.385571 | 7,439 |
| Guided 10–500 | 2 | 50 | 12.11211 | 0.380292 | 7,413 |

r=2의 보관 Guided는 평균 ΔPSNR −0.282 dB, 중앙값 +0.027 dB, 하위 5번째 백분위 −3.046 dB였다. 개선은 20/37뷰였고, `DSCF5653.JPG`는 11.820→6.638 dB였다. 기존 음수 cosine 비율의 step별 중앙값은 r=1 52.9%, r=2 53.8%였다. 집계 gradient와 렌더 품질은 실패 원인의 인과 관계를 입증하지 않는다. 새 러너는 가우시안별 gradient norm·cosine·Ray 평행/수직 성분과 실제 Adam 이동, topology가 처음 바뀐 시점, Densification 전후 품질을 CSV/JSON 분석으로 추적할 수 있게 저장한다. [뷰별 변화](../runs/bonsai-final-report-xdfv61l_/archived_guided/guided-r2/per_view.csv) · [보관 Gradient 그래프](../runs/bonsai-final-report-xdfv61l_/archived_guided/position_gradients.pdf)

## GPU 실행 전 산출물 이력

| 항목 | 현재 사용 가능 | 새 GPU 실행 후 |
|---|---|---|
| 표 1 · Sparse 3DGS와 NCSN | 위 초기화 조건표 | 각 군의 PSNR·SSIM, 점 수, 학습 시간, peak allocated GPU 메모리, PLY·포즈·teacher가 담긴 CSV |
| 표 2 · Prior Schedule | 보관 0/50회 대응 비교 | A0~A3의 PSNR·SSIM, 실제 적용 구간과 횟수, A0 대비 뷰별 성능 변화 CSV |
| 그림 1 · 파이프라인 | [PDF](../runs/bonsai-final-report-xdfv61l_/figure1_pipeline.pdf) | — |
| 그림 2 · Sparse 정성 비교 | 기존 Guided 실패 뷰는 아래 그림에 포함 | B0·두 NCSN·보관 Guided와 같은 GT로 비교 |
| 그림 3 · Prior 횟수와 ΔPSNR | [보관 조건 PDF](../runs/bonsai-final-report-xdfv61l_/figure3_schedule_vs_psnr.pdf) | A0~A3 곡선을 같은 축에 추가 |
| 그림 4 · DSCF5653 실패 | [보관 r=2 렌더 및 오차 지도 PDF](../runs/bonsai-final-report-xdfv61l_/figure4_archived_failure_r2.pdf) | r마다 A0~A3와 GT, 같은 절대 오차 눈금 |

보관 결과는 NCSN 초기화가 랜덤 초기화보다 높았고, 기존 50회 적용의 평균 효과가 r에 따라 달랐음을 보여준다. Known-pose Sparse SIFT 대비 우위와 개수 통제 후 효과, 최적 스케줄은 새 GPU 결과가 필요하다. LPIPS와 독립 GT depth/mesh 평가는 이번에 수행하지 않았으므로 결론의 범위는 novel-view 렌더 품질이다. seed 1·2 반복도 아직 수행하지 않았다. [정확한 실행 및 분석 명령](../README.md#bonsai-최종-검증)
