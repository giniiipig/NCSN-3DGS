# Bonsai SfM + NCSN 초기 위치 보정

## Toybus E2 STEP 2 · 단일 객체 NCSN 학습 능력 검증

기존 Oracle 진단의 Train 객체 `104_12348_21852`(2,269점 deficit pool)에 대해 Conditional NCSN을 seed 0으로 처음부터 6,000 update 학습했다. Score-learning gate는 통과했으나 Oracle 기준 독립 생성 gate는 미통과했다. 전체 지표와 절차는 [보고서](../../runs/co3dv2_toybus_e2_singlefit/REPORT.md), [요약](../../runs/co3dv2_toybus_e2_singlefit/SUMMARY.json), [REPRODUCE](../../runs/co3dv2_toybus_e2_singlefit/REPRODUCE.md)에 기록했다.

## Toybus E2 STEP 2 · 단일 객체 Oracle Score 진단

E2 Conditional 6,000-step checkpoint를 바꾸지 않고, Train manifest의 첫 유효 객체(`104_12348_21852`)에서 target-pool Gaussian-mixture Oracle과 같은 ALD를 CPU 비교한다. 실행 결과와 해석 한계는 [진단 보고서](../../runs/co3dv2_toybus_e2_basic_distribution/REPORT.md)에 기록한다.

```bash
cd /home/20223154/NCSN_3DGS_RESEARCH_SPEC
export PYTHONPATH=/usr/lib/python3/dist-packages
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLCONFIGDIR=/tmp/e2-step2-mpl
PYTHON=/usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/python
"$PYTHON" -B -u experiments/sfm_ncsn/co3d_e2_basic_distribution.py \
  --output runs/co3dv2_toybus_e2_basic_distribution_repro
```

본 진단은 CPU 추론만 수행한다. NCSN은 점 집합 결합 Score, Oracle은 target pool의 점별 marginal mixture Score이며 target pool 자체로 평가하므로 held-out 성능으로 해석하지 않는다.

## GPU 실행

RTX A5000이 보이는 노트북 터미널에서 실행한다. 프로젝트가 사용하는 PyTorch 환경과 로컬 CUDA rasterizer를 재사용한다. 실행마다 새 `runs/bonsai-sfm-ncsn-*` 경로를 만들고 터미널에 표시한다. 세부 출력과 팀에서 재실행할 명령은 해당 경로의 `run.log`에 저장된다.

```bash
cd /home/20223154/NCSN_3DGS_RESEARCH_SPEC
source /etc/profile.d/python.sh
pyenv pytorch-2.14.0-cuda13.0-py3.10
nvidia-smi
python -I -B -u experiments/sfm_ncsn/run.py --seeds 0
```

이 명령은 seed 0의 A와 B를 각각 학습하고 평가한 뒤 C와 λ=0.50, 1.00을 실행한다. A와 B만 실행하려면 `--ab-only`를 추가한다. 세 seed를 한 번에 실행하려면 `--seeds 0 1 2`를 사용한다. 이 경우 최종 평균과 표본 표준편차가 `seed_statistics.csv`에 기록된다. `--prepare-only`는 같은 데이터로 점군 및 이동 거리 분석을 CPU에서 실행한다.

## 고정 실험 조건

| 군 | 시작점 | 이동 | 정보 의존성 |
| --- | --- | --- | --- |
| A | 831개 Known-pose SIFT SfM 좌표 | λ=0 | 동일 장면 전체 COLMAP 등록 포즈 및 학습 RGB 8장 |
| B | A와 동일한 831개 좌표와 RGB | λ=0.25, 학습된 score와 확산 | A의 입력과 255-view teacher 체크포인트 및 정규화 |
| C | A와 동일한 831개 좌표와 RGB | λ=0.25, B와 짝지은 확산 | A의 입력과 teacher 기반 정규화·월드 노이즈 스케일 |
| B 강도 비교 | A와 동일한 831개 좌표와 RGB | 동일한 B 종점에 λ=0.50 또는 1.00 | B와 동일 |

전체 장면에서 사전 등록한 COLMAP 포즈를 모든 군에 사용한다. SIFT 점 대응·삼각측량과 초기 색상은 8개 학습 RGB에 기반한다. NCSN의 좌표 전용 모델은 동일한 Bonsai 장면의 255-view teacher PLY에서 뽑은 4,096개 Gaussian 중심과 그 정규화로 학습했다. Teacher 학습 RGB에는 8-view 이외의 247장이 포함된다. 37개 평가 RGB와 teacher 학습 RGB의 교집합은 0장이다. C에서는 모델을 로드하지 않으며, B와 동일한 잡음 크기를 유지하기 위해 teacher의 좌표 정규화를 사용한다. 다른 장면에서의 일반화는 미검증이다.

기존 coordinate E1의 σ=0.20, 0.10, 0.05, 0.02, 수준당 8회, h=0.15σ²를 사용한다. 정규화 좌표에서 score=-εθ/σ이고 업데이트는 h/2×score+√h×z다. B와 C는 같은 seed+1에서 같은 z를 쓰며, C의 score drift는 0이다. 후보가 기존 경계 상자 안에 있고 2개 이상 학습 카메라의 전방 유효 프레임에 있을 때만 이동을 수락한다. 외부에 있는 SfM 시작점도 원래 행 그대로 공급한다. 한 번도 수락하지 못한 행은 원래 float32 좌표를 유지한다. 최종 XYZ는 원래 위치와 sampler 종점 사이를 λ로 보간한다. B의 λ=0.25는 평가 렌더를 보기 전에 고정했다.

세 군의 3DGS는 기존 8/37뷰 분할, 780×520, 1,000 iteration, optimizer와 LR, densification, seed를 공유한다. 행 순서 및 RGB가 같다. 초기 SH, 회전과 opacity는 기존 규칙을 적용한다. 초기 scale 역시 기존 이웃 거리 규칙을 적용하므로 XYZ가 달라지면 scale 값이 달라질 수 있다. 100·250·500·750·1,000 iteration의 upstream PLY 스냅샷을 학습 후 동일 해상도로 렌더링하고 저장된 RGB PNG에서 PSNR·SSIM을 집계한다. 14 dB에 도달한 첫 계측 스냅샷 시간은 구간 안의 실제 첫 교차 시간보다 늦을 수 있다. 로컬 AlexNet과 LPIPS v0.1 가중치가 있으면 최종 LPIPS도 계산한다.

## 결과 경로

- `config.json`에 정확한 뷰 목록과 파일 해시, sampler·optimizer 설정, 정보 의존성을 기록한다.
- `seed-*/<arm>/config.json`, `sampler.npz`에 위치 이동 통계와 원본·보정 좌표, RGB, 단계별 수락 여부를 저장한다.
- `seed-*/<arm>/model/`에 최종 3DGS 체크포인트, 스냅샷 PLY 5개, 5×37 뷰별 점수와 PNG를 저장한다.
- `seed-*/AB_pilot.json`은 A와 B의 렌더 평가 직후 기록한다. 이후 `comparison.json`, `comparison.csv`, `per_view.csv`, 최종 렌더와 오차 지도, PSNR 및 SSIM 학습 곡선을 생성한다.
- `results.json`에 위치 통계, 비교 결과, 실행 비용과 도달 시간을 기록한다. PNG와 PDF 그림을 함께 저장한다.

3DGS 학습 벽시계 시간, 최적화 구간 시간, CPU 보정 시간, 렌더·지표 계산 시간을 분리한다. 체크포인트 재사용 조건의 arm별 합산 시간에 SfM 사전 생성 비용을 더한 수치는 알려진 포즈의 SIFT 생성 시간을 사용한 추정치다. 최적화 타이머는 optimizer 설정 완료부터 스냅샷 저장 직전까지의 벽시계 시간에서 이전 PLY 저장 시간을 제외한다. 콜드 스타트 비용에는 전체 COLMAP 포즈 등록과 좌표 NCSN 단독 학습 시간이 필요하다. 확보된 역사적 타이머는 SIFT 점군 생성 4.73초, 255-view teacher 3DGS 학습 45.70초, XYZ와 RGB 모델 합산 NCSN 학습 15.10초다. 이 값을 새 GPU 실행의 실측으로 해석할 수 없다.

## 2026-11-23 실행 기록

- A/B GPU 시도에서 `nvidia-smi`가 드라이버 연결에 실패했고 PyTorch CUDA 장치를 찾지 못했다. 학습과 렌더링은 시작 전 종료됐다. [실패 로그](../../runs/bonsai-sfm-ncsn-6lfd28gj/run.log) · [GPU 점검](../../runs/bonsai-sfm-ncsn-6lfd28gj/nvidia-smi.log)
- CPU에서 seed 0·1·2의 831점 초기화, RGB 동일성, 공식 3DGS loader의 8/37뷰 분할, 체크포인트와 teacher 해시를 확인했다. 세 seed의 위치 분석 결과와 그림을 저장했다. [CPU 결과 JSON](../../runs/bonsai-sfm-ncsn-egre0p1k/results.json) · [seed 0 점군 PDF](../../runs/bonsai-sfm-ncsn-egre0p1k/seed-0/point_clouds.pdf) · [seed 0 이동 분포 PDF](../../runs/bonsai-sfm-ncsn-egre0p1k/seed-0/displacement.pdf)

| seed 0 | 이동 평균 (COLMAP 월드 단위) | P90 이동 | 최대 이동 | SIFT 원래 관측의 프레임 이탈 수 | 점유 셀 수 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 0 | 0 | 0 | 0 | 462 |
| B λ=0.25 | 0.187 | 0.550 | 1.126 | 5 | 457 |
| C λ=0.25 | 0.228 | 0.651 | 1.208 | 21 | 504 |
| B λ=0.50 | 0.375 | 1.099 | 2.252 | 19 | 477 |
| B λ=1.00 | 0.750 | 2.199 | 4.503 | 129 | 544 |

원본의 474점이 legacy 경계 상자 밖에 있고 B에서 463점이 그대로 남았다. 따라서 중앙값은 0이고 이동한 점만 보면 이동량이 더 크다. seed 0의 B에서 상위 10개 점유 셀의 점 비중은 10.71%에서 9.27%로 줄었고, 최근접 이웃 거리의 중앙값은 0.116에서 0.134로 증가했다. B는 세 seed에서 C보다 원래 SIFT 관측의 프레임 이탈이 적었다. 유효 관측 수는 카메라와의 일관성을 보여 주는 보조 지표다. 단순 가시성은 원래 특징점 픽셀이나 독립 실제 표면과의 거리를 측정하지 않는다. 강한 보정에서 원래 관측 손실이 커져 렌더 품질이 저하된다면 검토할 첫 원인 중 하나다.

보관된 831점 SfM/B1/Random+NCSN RTX A5000 결과의 SfM 평균은 14.865 dB 및 0.4554 SSIM이다. 당시 NCSN 군은 SfM 보정군과 시작점 및 색상이 달라 새 A/B의 효과 추정에 사용할 수 없다. 새 GPU 파일럿에서 최종 PSNR·SSIM과 수렴 시점 및 캐시 재사용 비용을 확인했다. LPIPS와 콜드 스타트 전체 비용은 미측정이다. 프로젝트에서 독립 등록 depth/mesh를 확인하지 못했다. [기존 참고 비교](../../runs/bonsai-sparse-colmap-v0a4qti7/gpu-18iewz_8/comparison.json)

추가 검증에서 seed 0의 score-on과 score-off에 대해 기존 E1 sampler와 수락된 행의 종점이 정확히 일치했다. 수락이 한 번도 없었던 행은 원본 XYZ와 정확히 일치했다. 보관된 A의 37개 렌더를 기존 평가 함수로 다시 집계해 기록된 PSNR, SSIM, 최종 Gaussian 수를 재현했다. 이후 CUDA가 보이는 환경에서 seed 0의 다섯 군을 완료했다. [GPU 파일럿 결과](SEED0_REPORT.md)

## 최종 Teacher Ablation 및 seed 반복

GPU가 보이는 노트북 터미널에서 아래 명령을 실행한다. Seed 0의 A~E가 끝나면 seed 1·2를 순서대로 실행한다. Seed 0만 먼저 실행하려면 `--seeds 0`을 사용한다. 다른 터미널에서 시작 시 표시된 실행 폴더의 `run.log`를 `tail -f`로 볼 수 있다.

```bash
cd /home/20223154/NCSN_3DGS_RESEARCH_SPEC
source /etc/profile.d/python.sh
pyenv pytorch-2.14.0-cuda13.0-py3.10
python -I -B -u experiments/sfm_ncsn/teacher_ablation.py --seeds 0 1 2
```

`--prepare-only`는 보관 A/B/C 감사 및 A~E CPU 초기화와 위치 분석만 수행한다. 두 모드는 기존 보관 실행을 읽고 새 `runs/bonsai-teacher-ablation-*`에 결과를 쓴다. GPU 모드는 장치와 실행 조건을 공유하도록 A/B/C도 다시 학습한다.

- D는 전체 유한 teacher Gaussian 중심에서 정확한 XYZ 최근접 1개를, E는 정확한 최근접 8개의 산술평균을 보정 목표로 삼는다. 좌표별로 B의 이동 거리를 예산으로 사용하고 목표까지의 거리가 짧으면 보간 계수를 0.95에서 제한한다. B의 미이동 행은 유지한다. 각 목표, teacher 행 ID, 보간 계수, 이동량 차이 및 제한된 행 수를 저장한다. B는 같은 teacher에서 뽑은 4,096점으로 학습한 모델이다. D/E는 전체 teacher를 검색하지만 행별 이동 예산은 B에 의존한다.
- 모든 군은 SfM 원본 XYZ와 RGB, 전체 장면에서 등록된 COLMAP 포즈, 8/37뷰, 1,000회와 3DGS 기본 설정을 공유한다. Teacher에는 같은 Bonsai 장면의 추가 RGB 247장이 사용됐다. 평가 RGB 37장과의 교집합은 0장이다.
- `archive_audit.json`에 보관된 A/B/C의 설정과 재채점 결과를 저장한다. `REPORT.md`는 seed별 측정, A 대비 및 B 대비 차이, 해석 범위를 담는다. `seed_statistics.csv`에 seed별 짝지은 차이의 평균·표본 표준편차가 포함된다. `seed-*/ablation_metrics.csv`와 `seed-*/per_view.csv`에서 이동 거리, 학습·보정 시간, 평가 뷰별 PSNR·SSIM을 확인할 수 있다.
- 대표 뷰는 B−A PSNR 차이가 해당 seed의 중앙값에 가장 가까운 뷰로 정한다. 최대 개선·하락 뷰와 대표 뷰의 A~E 합성 패널은 `seed-*/render_*.pdf` 및 PNG, 원본 GT·렌더·절대 오차 지도는 `seed-*/qualitative/`에 저장한다.
- D/E 보정 시간은 이 구현의 정확 검색 및 보간 비용이다. B의 이동 예산을 계산하는 NCSN 실행 시간은 별도 가산 열로 제공한다. 체크포인트 구축 비용은 원래 기록에서 가져오며 좌표 전용 모델 단독 학습 시간은 미측정이다.

## Bonsai 255-view 품질 검증

아래 명령으로 원본 255-view SfM, 255-view SfM+NCSN 및 기존 255-view 모델의 추가 학습을 비교한다. GPU 터미널에서는 `--prepare-only` 없이 실행한다.

```bash
cd /home/20223154/NCSN_3DGS_RESEARCH_SPEC
source /etc/profile.d/python.sh
pyenv pytorch-2.14.0-cuda13.0-py3.10
python -I -B -u experiments/sfm_ncsn/dense_bonsai.py
```

| 군 | 초기화와 optimizer | 새 3DGS 학습 |
| --- | --- | ---: |
| A | 보관된 206,613점 COLMAP SfM 원본, 새 optimizer | 1,000회 |
| B | 같은 행과 RGB에 기존 좌표 NCSN의 λ=0.25 보정, 새 optimizer | 1,000회 |
| C | 기존 255-view teacher의 1,000회 체크포인트와 Gaussian optimizer 상태 | 추가 1,000회 |

A/B/C는 같은 학습 255장과 평가 37장, 780×520, seed 0을 사용한다. B는 8-view 실험에서 사용한 정규화·노이즈 단계·경계 상자와 동일한 8개 학습 카메라 frustum을 보정 단계에 사용한다. 3DGS 최적화에는 255장 모두를 사용한다. RGB·행 순서 및 Gaussian 속성 초기화 규칙을 유지한다. 기존 255-view 실험과 동일한 전체 장면 COLMAP 재구성의 정보 의존성을 공유한다. 평가 RGB 37장은 teacher 3DGS 최적화에 사용되지 않았다.

A/B 비교는 1,000회 최적화가 같고, B/C 비교는 teacher를 공유하며 새로 실행할 3DGS iteration 수가 같다. B의 NCSN fit과 CPU 보정 비용을 별도 기록한다. 정확히 동일한 벽시계 비용의 비교는 아니다. 보관 PLY는 iteration 1,000의 densification 전에 저장한 326,050점이고, C에 사용하는 체크포인트는 그 후에 저장한 365,851점이다. 업스트림 재개 시 RNG와 카메라 큐는 초기화된다.

실행마다 별도 `runs/bonsai-sfm-ncsn-dense-*` 폴더가 생긴다. 시작 시 출력된 폴더의 `run.log`에서 진행 상태를 확인한다. `config.json`, `displacement.npz`, `per_view.csv`, `results.json`, `REPORT.md`, 대표 렌더 비교 그림 및 새 체크포인트가 저장된다. `--prepare-only`에서는 CUDA 없이 체크포인트 메타데이터와 입력·보정 좌표를 검증한다.

## 최종 세 실험 실행

```bash
cd /home/20223154/NCSN_3DGS_RESEARCH_SPEC
source /etc/profile.d/python.sh
pyenv pytorch-2.14.0-cuda13.0-py3.10
python -I -B -u experiments/sfm_ncsn/final_suite.py dense transfer multi
```

위 명령은 RTX A5000에서 세 실험을 순차 실행한다. 하나의 이름만 전달하면 해당 실험만 실행한다. `--prepare-only`는 새 렌더 품질을 측정하지 않고 CPU에서 점군·프레임·DSM 코드 경로를 검증한다. `transfer` 및 `multi`는 단독 실행 시 `--seed 1` 또는 `--seed 2`를 사용할 수 있다. 실험 2가 실패해도 실험 3을 별도로 시도한다. 진행 로그는 각 실행 시작 시 표시하는 폴더의 `run.log`에 기록한다.

| 실행 | 프로토콜 | 핵심 통제 |
| --- | --- | --- |
| `dense` | 같은 255/37뷰, 206,613점, λ=0, .025, .05, .10, .25 | 보관 λ=0의 지표와 B의 sampler 종점을 검증 후 재사용한다. 보관 λ=.25는 위치 보정 후 scale을 계산했으므로 역사적 지표로 남긴다. 새 비영 λ는 원본 좌표로 Gaussian 초기화를 한 뒤 trainable XYZ만 교체한다. |
| `transfer` | Bonsai 좌표 NCSN을 Kitchen의 8뷰 SIFT 점군으로 전이 | Kitchen 875점에 원본·Score-on·Score-off를 적용한다. Known-pose Sparse-view 분할을 사용한다. Kitchen 전체 COLMAP 점군과 dense teacher는 읽지 않는다. |
| `multi` | Bonsai·Counter·Room teacher의 공통 DSM 학습, Kitchen 평가 | Counter·Room teacher 생성 후 동일 모델 구조로 다중 장면 4,095점(장면당 1,365점)과 Bonsai 단독 4,095점을 각각 3,000회 훈련한다. Source validation은 teacher의 별도 행이며 Kitchen은 사전학습에서 제외한다. |

공통 좌표계는 8-view SfM의 점별 좌표 중앙값과 중심으로부터의 거리 중앙값, 입력 카메라 평균 상방 축과 첫 카메라의 수평 방향으로 정한다. 기존 Bonsai score의 전이에서는 Kitchen 공통 좌표를 Bonsai의 입력 기반 프레임으로 옮기고, 그 뒤 체크포인트의 기존 teacher 정규화를 적용해 score를 계산한다. NCSN에서 제안된 변위를 Kitchen 좌표로 역변환한다. 새 다중 장면 및 예산 일치 Bonsai 모델은 공통 좌표에서 직접 학습한다. 축 정의 및 정규화 방식 자체는 범용 성능이 검증된 가정이 아니다. Kitchen 평가 RGB는 위치 보정과 DSM fit이 끝난 후 렌더 평가용으로만 준비한다.

`runs/ncsn-final-<experiment>-*`에 실행별 Config, 로그, 보정 변위, 3DGS Checkpoint, CSV, 정량 그래프와 대표 렌더·오차 지도를 저장하고, `runs/ncsn-final-summary-*/REPORT.md`에 통합표를 만든다. Dense sweep의 λ는 미리 고정했으며 평가 37뷰를 보정 강도 선택의 독립 테스트로 재해석할 수 없다.
