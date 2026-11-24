# NCSN-Guided Gaussian Densification 파일럿 보고서

**RTX A5000 seed 0 완료.** Score군은 최종 PSNR에서 중간점 대비 −0.0197 dB, 점별 이동량 일치 무작위 대비 −0.3749 dB였다. 두 비교에서 SSIM도 낮아 계획대로 seed 1·2는 보류했다. [실험 계획 및 선행연구](NCSN_GUIDED_DENSIFICATION_PLAN.md)

## 구현과 입력

[별도 파일럿 실행기](../experiments/sfm_ncsn/guided_densification.py)가 보관 Bonsai known-pose 8/37 분할, 초기 SfM 831점과 기존 Gaussian 코드, 기존 좌표 NCSN을 재사용한다. [학습 루프](../vendor/gaussian-splatting/train.py)에 파일럿의 공통 상태 저장·복원 및 난수 재생 훅을 추가했다. 일반 실행은 이 훅을 전달하지 않는다. 보관 seed 0 로그의 첫 기본 densification은 600회이고, 이때 831점에서 1,195점으로 변했다. 실제 실험은 기존 600회 처리 직후의 신규 공통 파일을 모든 군이 공유한다.

좌표 모델은 정규 XYZ, log σ, 영으로 채운 7차원 조건 벡터로 표준화 노이즈 ε를 예측한다. 정규화 밀도의 score는 −ε/σ이며 월드 score의 단위는 역 월드 단위다. 이동은 정규화 공간의 결정론적 drift를 월드 변위로 변환한다. σ=0.02, 기존 h/σ²=0.15, 보간 강도 0.25, 최대 변위는 부모 간격의 20%다. 확률적 Langevin 노이즈는 적용하지 않는다. B/C/D는 같은 부모 행에서 속성을 복사하고 XYZ만 다르게 초기화한다. [학습 및 정규화 기록](../runs/NCSN-iso-bonsai-9ptcvz6h/config.json) · [보관 600회 로그](../runs/bonsai-track-render-gpu-seed0/A-original/trace/densification.jsonl)

## CPU 실측

| 측정 | 결과 |
| --- | ---: |
| 보관 1,000회 checkpoint Gaussian | 8,781 |
| 신규 후보 / score 유효 이동 | 256 / 256 |
| 후보 중간점·score·무작위 근접 중복률 | 모두 0% |
| 후보 셀 크기 | 0.10391 월드 단위 |
| 새 점유 voxel B/C/D | 240 / 240 / 242 |
| Score 이동 중앙값 / 최댓값 | 0.002751 / 0.005877 월드 단위 |
| Score vs 무작위 점별 이동 길이 최대 차이 | 2.07×10⁻⁷ 월드 단위 |
| bounds·frustum에 따른 쌍별 이동 취소 / 길이 제한 적용 | 0 / 0 |
| Score 로드 및 결정론적 변위 계산 / 전체 후보 파이프라인 | 약 0.0058초 / 1.33초 |

여섯 실제 Adam parameter group을 검사했다. 256행 추가 후 기존 파라미터·모멘트·누적값이 보존되고 새 모멘트와 누적값이 0으로 시작했으며, 연결된 파라미터가 CPU backward와 optimizer step을 통과했다. 별도의 CPU fixture에서는 exposure 파라미터와 Adam, 카메라 큐, RNG 상태 복원 및 vanilla의 native RNG 재생을 확인했다. CUDA RNG 복원과 실제 600회 warm start는 GPU에서 검증한다. [CPU 조작 검증](../runs/guided-densification-cpu-02/cpu_check.json) · [후보 진단](../runs/guided-densification-cpu-02/candidates.json) · [부모·후보·속성 NPZ](../runs/guided-densification-cpu-02/candidates.npz) · [CPU 로그](../runs/guided-densification-cpu-02/run.log)

## GPU 공통 600회 및 로드 오류

첫 RTX A5000 실행은 600회까지 15.70초 걸렸고 831개에서 1,196개로 늘어난 Gaussian을 저장했다. 이후 Gaussian·exposure Adam 학습률이 NumPy float64로 직렬화되어 PyTorch의 제한 모드가 체크포인트 로드를 거절했다. 앞으로는 저장 시 두 optimizer의 학습률을 Python float로 바꾼다. NumPy 학습률을 넣은 CPU 회귀 검사에서 제한 모드 재로딩을 확인했다. 기존 GPU 체크포인트도 제한 모드의 기존 NumPy 타입 허용 목록을 사용해 CPU에서 읽었으며 실제 600회 상태에서 후보 256개 모두 이동, C/D 길이 최대 오차 1.19×10⁻⁷ 월드 단위, 후보 기준 통과를 확인했다. 원래 실행과 체크포인트는 보존했다. 수정 후 신규 GPU 실행에서 네 비교군까지 완료했다. [첫 GPU 오류](../runs/guided-densification-gpu-seed0/failure.log) · [실제 600회 상태 후보 확인](../runs/guided-densification-recovered-600-cpu/candidates.json) · [수정 후 CPU 검증](../runs/guided-densification-cpu-03/cpu_check.json)

## GPU 비교군 · seed 0 완료

| 군 | 최종 PSNR (dB) | SSIM | 렌더 PLY Gaussian | 601–1,000회 학습 (초) |
| --- | ---: | ---: | ---: | ---: |
| A 기본 3DGS | 14.8267 | 0.45373 | 5,274 | 7.64 |
| B 중간점 | 14.0807 | 0.44199 | 5,556 | 8.57 |
| C 중간점 + 결정론적 NCSN score | 14.0611 | 0.44170 | 5,538 | 7.16 |
| D 이동량 일치 무작위 | 14.4360 | 0.44442 | 5,488 | 7.29 |

Score군의 차이는 B 대비 **−0.0197 dB / −0.00029 SSIM**, D 대비 **−0.3749 dB / −0.00272 SSIM**이었다. C는 B보다 17/37뷰, D보다 12/37뷰에서 높았다. C−D의 최대 개선은 DSCF5821.JPG의 +1.09 dB, 최대 하락은 DSCF5677.JPG의 −3.21 dB였다. A는 네 군 중 평균 PSNR과 SSIM이 가장 높았다. A는 중간점을 추가하지 않았으므로 A와의 차이는 추가 생성 개입 전체를 반영한다. 이번 seed와 고정된 단일 보정 강도에서는 학습된 score 방향의 이점이 확인되지 않아 반복 기준을 충족하지 못했다.

모든 군이 공통 600회 체크포인트와 같은 601–1,000회 카메라 순서를 사용했다. 기본 600회 densification 후 1,196개가 남았으며 B/C/D는 같은 후보 256개를 추가했다. C/D의 점별 이동 길이 차이는 최대 1.12×10⁻⁷ 월드 단위였다. C의 이동 중앙값은 0.001996, 최댓값은 0.006164 월드 단위였다. 복합 근접 중복률은 B/C/D 모두 0%였고 새 점유 voxel 수는 120/120/121개였다. 이동 취소와 이동량 상한 적용은 0건이었다. Score 추론 및 변위 계산은 0.0051초, 공통 학습은 16.45초, 렌더·채점을 포함한 전체 실행은 191.17초였다. 렌더는 iteration 1,000의 densification 직전 PLY를 사용했다. 해당 iteration 처리 후 체크포인트의 점 수는 A/B/C/D에서 8,779/9,116/9,098/9,037개다.

[최종 지표](../runs/guided-densification-gpu-seed0-retry-20261123-181617-98603/results.json) · [뷰별 CSV](../runs/guided-densification-gpu-seed0-retry-20261123-181617-98603/per_view.csv) · [후보 진단](../runs/guided-densification-gpu-seed0-retry-20261123-181617-98603/candidates.json) · [C−D 최악 뷰](../runs/guided-densification-gpu-seed0-retry-20261123-181617-98603/C-minus-D-worst-DSCF5677.JPG.png) · [C−D 최상 뷰](../runs/guided-densification-gpu-seed0-retry-20261123-181617-98603/C-minus-D-best-DSCF5821.JPG.png) · [전체 실행 산출물](../runs/guided-densification-gpu-seed0-retry-20261123-181617-98603)

## 실행 재현

GPU 접근이 가능한 사용자 노트북 터미널에서 직접 실행한다. 기존 출력 폴더가 있으면 새 이름을 지정한다.

```sh
cd /mnt/srv/home/dlpc.4136/NCSN_3DGS_RESEARCH_SPEC &&
source /usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/activate &&
nvidia-smi -L &&
PYTHONPATH=/usr/lib/python3/dist-packages python -B -u \
  experiments/sfm_ncsn/guided_densification.py --gpu --seed 0 \
  --output runs/guided-densification-gpu-seed0-retry-manual
```

배치 실행은 프로젝트 루트에서 다음 한 줄을 사용한다. seed 0이 계획의 기준을 통과하면 seed 1·2가 이어진다. 이미 완료한 결과는 재사용하고 불완전 실행에는 새 출력 폴더를 할당한다.

```sh
nohup bash scripts/run_guided_densification_batch.sh >> runs/guided-densification-batch.log 2>&1 </dev/null &
```

완료 시 `results.json`, `per_view.csv`, `common-600.pth`, `vanilla-density-rng.pth`, 후보 JSON/NPZ, 비교군별 checkpoint·로그 및 C−B/C−D의 최대 개선·최대 하락 이미지가 출력된다. 실패 시 `failure.log`와 군별 로그를 확인한다. 후보 검증이 실패하면 분기 전에 중단한다. Seed 0의 C−B/C−D가 모두 +0.10 dB 이상이고 SSIM도 두 군 이상일 때 반복한다. 효과가 없으면 이 체크포인트·단일 drift·후속 예산 범위에서 해석한다.

같은 Bonsai 255뷰 teacher의 학습 RGB와 평가 37뷰 RGB 교집합은 0이며, 8장 외 teacher 입력은 247장이다. 전체 장면 등록 포즈와 동일 장면 teacher를 사용하므로 이 파일럿으로 장면 간 일반화나 엄격한 8-view-only 복원에 대한 결론을 내릴 수 없다. [검증한 데이터 출처](../runs/guided-densification-cpu-02/config.json)

## 후속 진단 · 신규 중간점 opacity 제한

완료한 seed 0의 공통 600회 체크포인트와 저장된 중간점 256개를 재사용한다. A는 기본, B는 원래 중간점, B′는 같은 중간점의 초기 alpha만 `min(부모 alpha, 0.05)`로 제한한다. CPU 검사에서 114점의 opacity가 바뀌며 XYZ·scale·rotation·SH 배열은 동일함을 확인했다. 추가점 추적은 원래 새 행에 한정하며 clone/split의 후손 수와 구분한다. 초기 오차는 삽입 직후 입력 8뷰의 평균 학습 손실로 기록한다. 1,000회에서는 보관 37뷰의 PSNR·SSIM과 비교한다. 이 분할은 탐색 진단에 사용한다. GPU 새 결과는 미측정이다. [구현](../experiments/sfm_ncsn/midpoint_opacity_pilot.py) · [CPU 검증](../runs/midpoint-opacity-cpu-01/cpu_check.json)

GPU 터미널에서 사용자가 직접 실행한다. 출력 폴더가 이미 있으면 새 이름을 사용한다.

```sh
cd /mnt/srv/home/dlpc.4136/NCSN_3DGS_RESEARCH_SPEC &&
source /usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/activate &&
PYTHONPATH=/usr/lib/python3/dist-packages python -B -u \
  experiments/sfm_ncsn/midpoint_opacity_pilot.py \
  --output runs/midpoint-opacity-gpu-seed0
```

결과는 `results.json`, `per_view.csv`와 군별 `run.log`에 저장한다.

### 후속 GPU 결과 · seed 0 완료

| 군 | 삽입 직후 입력 8뷰 평균 손실 ↓ | 최종 PSNR (dB) | 최종 SSIM | 원래 신규 점 생존 (최종 렌더 PLY / 최종 prune 후) |
| --- | ---: | ---: | ---: | ---: |
| A 기본 3DGS | 0.192416 | 15.0441 | 0.46077 | — |
| B 중간점 | 0.194577 | 13.9506 | 0.44228 | 104 / 92 |
| B′ 중간점 초기 alpha 제한 | 0.190787 | 14.6094 | 0.45137 | 123 / 108 |

B′−B는 입력 학습 손실 −0.003790, 최종 +0.6587 dB와 +0.00909 SSIM이었다. B′는 A보다 최종 −0.4348 dB와 −0.00940 SSIM이었다. B′는 B보다 원래 추가점이 더 많이 남았으므로 보존된 원래 행이 모두 제거돼 회복된 결과로 해석할 수 없다. 첫 700회 densification 이후 생존은 B 138개, B′ 193개였다. 최종 렌더 PLY는 1,000회 densification 전에 저장되므로 최종 prune 후 checkpoint의 생존 수와 구분한다. 같은 600회 체크포인트와 이전 실행의 카메라 순서를 재현했다. 수치는 이번 실행 내부의 대비이며 과거 실행과 절대값이 조금 다르다. seed 0의 known-pose 탐색 결과로, opacity가 추가 점의 성능 손실에 일부 기여했음을 지지한다. 같은 분할에서 opacity나 scale을 선택하면 최종 성능 주장은 별도 평가에서 재확인해야 한다. [최종 수치와 생존 기록](../runs/midpoint-opacity-gpu-seed0/results.json) · [37뷰 CSV](../runs/midpoint-opacity-gpu-seed0/per_view.csv)

다음 단일 변수 대조는 초기 alpha를 제한한 B′를 유지하고 그 신규 점의 scale만 줄이는 것이다. 기존 결과로는 NCSN 방향 보정을 다시 적용할 근거가 생기지 않았다.

### 후속 진단 · 신규 중간점 scale 절반

A 기본, B′ alpha 상한 0.05, B½ 같은 alpha 상한 및 신규 점의 축별 scale 0.5배를 공통 체크포인트로 비교한다. B′/B½는 XYZ·회전·색·opacity·점 수가 동일하다. CPU에서 256점의 실제 scale이 절반으로 줄었고 다른 초기 속성이 같은지 확인했다. GPU seed 0 평가를 완료했다. [CPU 확인](../runs/midpoint-scale-cpu-03/cpu_check.json)

```sh
cd /mnt/srv/home/dlpc.4136/NCSN_3DGS_RESEARCH_SPEC &&
source /usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/activate &&
PYTHONPATH=/usr/lib/python3/dist-packages python -B -u \
  experiments/sfm_ncsn/midpoint_opacity_pilot.py --half-scale \
  --output runs/midpoint-scale-gpu-seed0
```

출력은 `runs/midpoint-scale-gpu-seed0/results.json`, `per_view.csv` 및 군별 로그다. B½−B′의 삽입 직후 입력 뷰 손실, 최종 PSNR·SSIM, 원래 추가 행 생존 수를 우선 비교한다. B½−A는 기본군과의 남은 격차를 보여준다.


#### Scale 절반 GPU 결과 · seed 0

| 군 | 삽입 직후 입력 8뷰 손실 ↓ | 최종 PSNR (dB) | SSIM | 원래 추가점 생존 (렌더 PLY / 최종 prune 후) |
| --- | ---: | ---: | ---: | ---: |
| A 기본 3DGS | 0.192416 | 14.7110 | 0.45338 | — |
| B′ alpha 상한 0.05 | 0.190787 | 14.6668 | 0.45087 | 128 / 115 |
| B½ 같은 alpha, 신규 scale 절반 | 0.192009 | 14.4824 | 0.44574 | 99 / 78 |

B½−B′는 입력 손실 +0.001222, 최종 PSNR −0.1844 dB, SSIM −0.00514였다. B½는 B′보다 13/37뷰에서 높았다. B½−A는 −0.2286 dB였고, B′는 이번 실행의 A보다 0.0442 dB 낮았다. 모든 군의 평가 뷰, 체크포인트, 카메라 순서를 확인했다. 기본군의 PSNR은 이전 opacity 실행보다 약 0.333 dB 낮으므로 강도 간 효과 해석에는 같은 실행의 짝지은 대비를 쓴다. 새 점 scale 절반은 이 파일럿에서 개선되지 않았다. 줄어든 생존 수는 결과의 일부이며 손실 원인을 확정하지 않는다. 다음 비교에서는 alpha 상한과 원래 scale을 고정하고, 입력 뷰의 렌더 오차를 이용한 후보 선택의 효과를 검토한다. [GPU 결과](../runs/midpoint-scale-gpu-seed0/results.json) · [뷰별 CSV](../runs/midpoint-scale-gpu-seed0/per_view.csv)

### 후속 진단 · Bonsai 8뷰와 32뷰

기존 8뷰를 포함한 32뷰 분할을 장면의 촬영 순서에서 균등하게 채웠다. 공통 평가 37장은 두 학습 집합에서 모두 제외했다. 양쪽 모두 기존 8뷰 SfM 831점과 RGB, 알려진 포즈 및 8뷰 기준 scene extent를 사용한다. 같은 초기 점군을 사용하므로 32뷰에서 SfM부터 다시 생성했을 때의 효과는 이 비교 범위 밖이다. 학습 예산은 양쪽 1,000회다. 따라서 32뷰 조건의 뷰당 평균 노출 횟수가 더 적다.

각 뷰 조건에서 600회까지 한 번 학습한 상태를 저장하고 기본군 A와 중간점 추가군 B로 나눈다. 후보는 각 조건의 600회 부모 점에서 같은 규칙과 동일한 기존 8뷰 frustum을 사용해 생성한다. 양쪽 모두 같은 수 256개, 초기 opacity 0.05 상한, 부모 scale을 사용한다. 부모의 위치가 학습 뷰 조건에 따라 달라지므로 실제 후보 좌표는 달라질 수 있다. NCSN 이동은 쓰지 않는다. 최종 비교는 `(B−A)₃₂ − (B−A)₈`이며, 각 조건의 B−A도 함께 보고한다.

CPU에서 동일 초기 XYZ·RGB, 중첩된 8/32 분할, 공통 37뷰와 scene extent, 보관 8뷰 600회 checkpoint의 중간점 256개 재현을 확인했다. GPU seed 0에서 두 뷰 조건 모두 후보 256개를 생성했고 렌더 평가를 마쳤다. [CPU 확인](../runs/midpoint-view-count-cpu-01/cpu_check.json) · [분할 설정](../runs/midpoint-view-count-cpu-01/config.json)

```sh
cd /mnt/srv/home/dlpc.4136/NCSN_3DGS_RESEARCH_SPEC &&
source /usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/activate &&
PYTHONPATH=/usr/lib/python3/dist-packages python -B -u \
  experiments/sfm_ncsn/midpoint_view_count_pilot.py \
  --output runs/midpoint-view-count-gpu-seed0
```

GPU는 사용자가 직접 실행한다. 합산 `results.json`, 뷰별 `per_view.csv`, 8/32 조건별 checkpoints와 렌더는 `runs/midpoint-view-count-gpu-seed0`에 저장된다.


#### 8뷰/32뷰 GPU 결과 · seed 0

| 학습 뷰 | 기본 PSNR / SSIM | 중간점 PSNR / SSIM | 중간점 − 기본 PSNR | 중간점 − 기본 SSIM | PSNR이 개선된 평가 뷰 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8 | 15.0083 / 0.46165 | 14.6841 / 0.45218 | −0.3242 dB | −0.00948 | 12/37 |
| 32 | 17.9811 / 0.54977 | 18.1497 / 0.54935 | +0.1686 dB | −0.00042 | 27/37 |

중간점 효과의 32−8 변화는 **+0.4928 dB** 및 **+0.00905 SSIM**이었다. 평가 뷰별로는 28/37뷰의 중간점 효과가 32뷰에서 개선됐고, 그 차이의 중앙값은 +0.3317 dB였다. 600회 공통 부모는 8뷰 1,201개, 32뷰 1,167개였고 두 추가군은 각 조건의 부모로 만든 중간점 256개를 사용했다. 같은 초기 831점, 평가 37뷰, scene extent, 1,000회 예산을 고정했다. 각 뷰 조건 안에서 분기 후 학습 카메라 순서는 동일했다. 두 조건의 체크포인트와 실제 후보 좌표는 달라질 수 있으므로 고정 후보의 가시성 효과까지 분리한 실험은 아니다. 결과는 known-pose Bonsai의 한 seed에서 더 많은 학습 뷰가 같은 추가 규칙을 적용할 때 PSNR 이점과 양립함을 보여준다. 32뷰에서도 SSIM은 소폭 낮았다. 반복 확인 및 NCSN 개입은 미실행이다. [GPU 실측](../runs/midpoint-view-count-gpu-seed0/results.json) · [37뷰 비교](../runs/midpoint-view-count-gpu-seed0/per_view.csv)
