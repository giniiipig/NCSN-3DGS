# NCSN 기반 3D Gaussian Splatting 위치 탐색

## 2026-11-26 · Oracle 기하 정보의 유용성 STEP 1

24-view SfM에서 얻은 기하 정보가 6-view 3DGS의 점 추가에 기여하는지 진단하는 CPU 준비를 완료했다. 세 Toybus 개발 객체에서 기존 6-view SfM, 24-view SfM, photographic reference를 같은 객체별 canonical frame에서 비교했고, 6-view 기하 지원이 부족한 24-view SfM 위치 128개를 객체마다 확보했다. A/B/D와 A/A 반복의 저장 렌더는 해시 검증 후 재채점한다. 새 GPU 계산은 C 세 조건과 누락된 E 두 조건만 실행한다. 24-view 구성에 쓰인 24장을 평가에서 빼고 동일한 40개 뷰를 쓴다. GPU PSNR/SSIM은 아직 측정하지 않았다. [보고서](runs/co3dv2_toybus_oracle_geometry_step1_ready/REPORT.md) · [실행 안내](runs/co3dv2_toybus_oracle_geometry_step1_ready/REPRODUCE.md)

준비된 출력은 실행기의 `check` 단계로 CPU에서 확인할 수 있다. GPU 명령도 C의 6/40과 E의 24/40 분할을 먼저 검증하고 학습을 시작한다.

GPU 완료 후 공통 40뷰에서 24뷰 SfM 후보 삽입은 6뷰 기본 대비 +0.431 dB, 동일 128점 Random 대비 +0.018 dB였다. Random 대비 PSNR이 오른 객체는 1/3이었다. [결과와 해석](runs/co3dv2_toybus_oracle_geometry_step1_ready/REPORT.md)

## 2026-11-23 · SfM + NCSN 초기 위치 보정

Bonsai 동일 831점 비교에서 λ=0.25의 B는 A보다 +0.920 dB, C보다 +1.247 dB였다. GPU seed 0의 다섯 군을 완료했다. 다음 비교는 같은 255-view teacher 점군을 직접 활용한 위치 보정과 seed 반복이다. [실행 안내](experiments/sfm_ncsn/README.md) · [결과와 해석](experiments/sfm_ncsn/SEED0_REPORT.md)

Sparse-view 환경에서 3DGS의 초기 가우시안 중심 위치를 개선할 수 있는지 검증하는 연구다. 원본 3DGS는 알려진 카메라 포즈와 초기 점을 사용하고, 렌더링 오차로 중심과 다른 가우시안 속성을 함께 최적화한다. 한 카메라의 투영 중심은 동일한 ray 위의 양의 깊이에서 일정하므로 sparse-view 입력에서 깊이가 모호할 수 있다.

다수 뷰로 최적화한 3DGS 중심을 pseudo-clean 학습 표본으로 사용한다. 이미지와 카메라 조건을 공유하는 E1/E2에서 등방성 교란과 고정 카메라 ray 기반 비등방성 교란을 비교한다. 같은 `σ`에서 공분산의 trace를 맞춰 총 noise energy를 통제한다. 초기 위치를 NCSN으로 생성하거나 보정한 뒤 기존 3DGS로 최적화하는 모드 A가 핵심 범위다. [연구 명세서](NCSN_3DGS_RESEARCH_SPEC.md)

## 디렉터리 구조

```text
NCSN_3DGS_RESEARCH_SPEC/
├── NCSN_3DGS_RESEARCH_SPEC.md
├── AGENTS.md
├── README.md
├── HANDOFF.md
├── scripts/
│   ├── check_torch_cuda.py
│   ├── check_cuda_compiler.cu
│   ├── fetch_3dgs_sources.py
│   ├── build_3dgs_rasterizer.sh
│   ├── check_3dgs_rasterizer.py
│   ├── check_3dgs_dependencies.py
│   ├── run_b0_smoke.py
│   ├── run_b0_bonsai.py
│   ├── run_ncsn_isotropic_toy.py
│   ├── check_bonsai_geometry.py
│   ├── run_ncsn_bonsai_pilot.py
│   ├── run_bonsai_isotropic_comparison.py
│   ├── run_bonsai_anisotropic_comparison.py
│   ├── run_bonsai_refinement_comparison.py
│   ├── run_bonsai_teacher_comparison.py
│   └── check_ncsn_refinement.py
├── ncsn/
│   ├── geometry.py
│   └── image_features.py
└── docs/
    ├── RESEARCH_LOG.md
    ├── EXPERIMENT_LOG.md
    ├── POSITION_REFINEMENT.md
    └── ISSUES.md
```

## 개발 환경과 의존성

2026-11-19 사용자 노트북 터미널의 `nvidia-smi`에서 RTX A5000 1장(24,564 MiB), 드라이버 615.71.09, CUDA UMD 13.4가 확인됐다. 컴파일러는 CUDA Toolkit 13.0.88이다. Codex 셸에서는 기본 Python 3.10.12에 torch가 없었으나, 사전 설치된 `pytorch-2.14.0-cuda13.0-py3.10` 환경에서 PyTorch 2.14.0+cu130(CUDA 빌드 13.0)을 import했다. 이 셸에서는 CUDA 장치가 0개로 확인됐고 NumPy 2.2.6과 PyTorch의 배열 변환도 실패했다. 사용자 터미널에서는 같은 PyTorch 환경에서 CUDA 순전파(14.0)와 역전파([2.0, 4.0, 6.0])가 통과했다. NumPy 변환은 사용자 터미널에서도 실패했다.

GPU가 보이는 사용자 노트북 터미널에서 프로젝트 디렉터리로 이동한 뒤 아래 명령으로 검증한다. 예상 출력은 CUDA forward `14.0`, gradient `[2.0, 4.0, 6.0]`, NumPy 변환 결과 `6.0`이다.

```bash
pyenv pytorch-2.14.0-cuda13.0-py3.10
python -B -u scripts/check_torch_cuda.py
```

Baseline에는 선택한 3DGS 구현과 호환되는 PyTorch/CUDA, C++ 빌드 도구 및 rasterizer가 필요하다. SfM 입력을 직접 생성할 경우 COLMAP이 필요하다. 의존성 버전은 GPU 할당 세션에서 실제 조합을 확인한 뒤 고정한다.


### B0 환경 준비

기존 PyTorch 2.14.0+cu130 프로세스에서 사전 설치된 NumPy 1.21.5만 먼저 import하면 CPU 배열 왕복이 통과했다. 선택은 해당 Python 프로세스에 한정된다. 사용자 GPU 터미널에서도 같은 조합의 CUDA 순전파·역전파와 NumPy 왕복이 통과했다. 독립 CUDA 커널은 사용자 GPU 터미널에서 컴파일·실행을 통과했다. 공식 rasterizer는 RTX A5000에서 렌더링과 역전파를 통과했다. simple-knn의 RTX A5000 거리 계산과 PLY 왕복도 통과했다.

B0 후보는 Graphdeco 공식 3DGS 구현이다. 공식 문서의 기본 환경은 CUDA SDK 11 계열을 사용한다. 현재 CUDA 13.0 조합의 rasterizer 및 기타 CUDA 확장은 실제 빌드와 실행으로 검증해야 한다. B0 smoke test에서는 프로젝트 내부의 작은 COLMAP 장면을 사용하고, 평가 카메라가 학습에서 제외됐는지 확인한다. 이 검증에서는 적은 iteration과 축소 해상도를 사용하며 비교 실험의 설정은 별도로 기록한다. [공식 3DGS 실행 문서](https://github.com/graphdeco-inria/gaussian-splatting#optimizer)

네트워크가 연결된 프로젝트 터미널에서 `python -B scripts/fetch_3dgs_sources.py`로 공식 소스와 고정된 하위 모듈을 `vendor/gaussian-splatting`에 확보한다. 실제 다운로드한 버전과 해시를 `SOURCE_MANIFEST.json`에서 확인할 수 있다.

소스 확보 후 CUDA 13과 RTX A5000용 rasterizer를 프로젝트 안에서 빌드하고 GPU 터미널에서 점 하나를 그려 역전파를 확인한다.

```bash
pyenv pytorch-2.14.0-cuda13.0-py3.10
CUDA_HOME=/usr/local/cuda bash scripts/build_3dgs_rasterizer.sh
python -B scripts/check_3dgs_rasterizer.py
```

[의존성 검사](scripts/check_3dgs_dependencies.py)는 프로젝트 내 `vendor/wheels/plyfile-1.0.3-py3-none-any.whl`과 빌드된 simple-knn을 사용한다. wheel은 공식 SHA-256으로 확인한다. [공식 PLY 패키지](https://pypi.org/project/plyfile/1.0.3/)

## 데이터셋 준비 계획

1. RGB 이미지와 카메라 내부·외부 파라미터가 있는 소규모 장면을 확보한다. 출처, 버전, 사용 조건과 실제 제공되는 pose·sparse points·mesh·depth를 확인한다. 현재 프로젝트와 공유 데이터셋 최상위 목록에서 확정된 연구용 입력은 없다.
2. 3DGS smoke test용 장면을 한 개 선정한다. B0의 SfM 점은 사용할 뷰 범위와 생성 절차를 명시한다. Sparse-view 본 실험에서는 held-out 이미지에서 얻은 정보를 초기화와 튜닝에 사용하지 않는다.
3. NCSN 연구용 장면은 객체 또는 장면 단위로 학습·검증·테스트를 분리한다. 각 장면에서도 sparse 입력 뷰와 평가 뷰 목록을 저장한다. 정규화 규약과 역변환, 데이터 경로 및 입력 체크섬을 기록한다.

## 학습 및 평가 계획

| 단계 | 실행 계획 | 확인할 산출물 |
| --- | --- | --- |
| B0 smoke test | 호환 3DGS 구현의 학습 진입점에서 작은 장면과 짧은 iteration 사용 | 체크포인트, PLY의 유한한 xyz 및 점 수 |
| 렌더링·평가 | 저장한 모델로 held-out 뷰 렌더링 후 지표 실행 | 렌더와 PSNR, SSIM, LPIPS 및 측정 조건 |
| B1 및 E1/E2 | 랜덤 초기화와 조건부 NCSN 초기화를 독립 설정으로 실행 | seed, 초기·최종 가우시안 수, 지표, 시간, peak GPU memory |

GPU 터미널에서는 `pyenv pytorch-2.14.0-cuda13.0-py3.10`으로 환경을 선택하고 `python -I -B -u scripts/run_b0_smoke.py`를 실행한다. 프로젝트 내부에 64 × 64 합성 장면을 자동 생성하고 20 iteration의 학습과 평가 뷰 렌더링을 실행한다. 회차별 `runs/B0-smoke-*`에 설정, 체크포인트, PLY, 렌더, PSNR·SSIM을 저장한다. LPIPS는 smoke 범위에서 미측정이다.

RTX A5000에서 20회 GPU 학습, 체크포인트·PLY 저장 및 평가 뷰 2개 렌더링을 완료했다. 고정 카메라 행렬의 역행렬은 MAGMA 의존성을 피하도록 CPU에서 계산한다. 저장 렌더의 평균 PSNR은 17.52996 dB, SSIM은 0.698857이다. 합성 점을 초기화에 사용했으며 연구용 SfM 기준선 비교는 대기 중이다. [실행 결과](runs/B0-smoke-sfqpzqpi/results.json)

## 실제 장면 B0 데이터 준비

Mip-NeRF 360 `bonsai`를 프로젝트 내 `data/mipnerf360/bonsai`에 확보했다. `images_4`의 292개 파일이 COLMAP 등록 이미지와 일치했고 `sparse/0`의 SfM 점군 헤더에서 206,613개를 확인했다. 매 8번째 뷰를 평가에 사용하는 기준선의 예정 분할은 학습 255장과 평가 37장이다. 1,000회 단축 B0 학습을 완료했다. [작업 인계](HANDOFF.md)

### bonsai 단축 기준선 실행

RTX A5000 터미널에서 기존 PyTorch 환경을 활성화하고 `python -I -B -u scripts/run_b0_bonsai.py`를 실행한다. 이 파일은 `images_4` 해상도와 기본 optimizer를 사용해 1,000회 학습하고, RAM에 입력 이미지를 보관해 GPU 상주 메모리를 줄인다. 고정 분할, 입력 COLMAP 파일의 SHA-256, checkpoint, PLY와 평가 렌더는 실행별 `runs/B0-bonsai-pilot-*`에 남긴다. 저장 이미지에서 PSNR·SSIM을 집계하며 LPIPS는 미측정이다.

`--prepare-only`로 공식 로더의 이미지 크기, 뷰 분할 및 초기 점군을 확인했다. RTX A5000에서 1,000회 학습하고 평가 렌더 37장을 저장했다. 평균 PSNR은 25.77975 dB, SSIM은 0.858391이다. [실행 결과](runs/B0-bonsai-pilot-nk7zmog6/results.json)

## 등방성 NCSN toy 실행

PyTorch 환경에서 `python -I -B -u scripts/run_ncsn_isotropic_toy.py`를 실행한다. CPU에서 합성 3D Gaussian의 noise-conditioned score를 학습하고, 해석적 score 및 좌표 보정 RMSE와 비교한다. 실행별 `runs/NCSN-iso-toy-*`에 설정·체크포인트·지표를 저장한다. 네 noise 단계의 독립 평가 표본에서 좌표 RMSE 감소를 확인했다. [결과](runs/NCSN-iso-toy-oks1pa8_/results.json)

## 카메라 기하 검증

`python -B -u scripts/check_bonsai_geometry.py`는 `bonsai`의 COLMAP 관측으로 투영, pixel ray, 유효 깊이 및 프레임 mask를 확인한다. 결과는 실행별 `runs/geometry-bonsai-*`에 저장한다. [검증 결과](runs/geometry-bonsai-1da9n94q/results.json)

## 실제 점군의 등방성 이미지 조건 pilot

PyTorch 환경에서 `python -I -B -u scripts/run_ncsn_bonsai_pilot.py`를 실행하면 B0 PLY의 일부 중심으로 좌표 전용 모델과 투영 RGB 조건 모델을 CPU에서 학습한다. 실행별 `runs/NCSN-iso-bonsai-*`에 설정, 점 ID, 체크포인트 및 지표를 저장한다. 현재 단일 장면 파일럿에서 RGB 조건의 개선은 일관되지 않았다. [결과](runs/NCSN-iso-bonsai-9ptcvz6h/results.json)

## 전체 장면 sparse-view B1/E1 비교

`scripts/run_bonsai_isotropic_comparison.py`는 B1 랜덤 초기화와 E1 등방성 NCSN 초기화를 같은 8뷰 및 같은 초기 점 수에서 비교한다. 준비 실행에서는 `--prepare-only`로 검증하며, GPU 터미널에서는 `--run-id bonsai-B1-E1-e7lfa7ky`를 지정해 해당 준비 입력으로 두 모델을 학습한다. 실행별 `gpu-*` 폴더에 각 체크포인트, 평가 렌더와 `comparison.json`을 저장한다. 같은 장면의 dense-view teacher를 사용한 연결 검증이다. [실험 설정](runs/bonsai-B1-E1-e7lfa7ky/config.json)

RTX A5000에서 첫 B1/E1 비교를 완료했다. 37개 평가 뷰에서 E1은 B1보다 평균 PSNR이 0.40119 dB, SSIM이 0.013579 높았다. [비교 결과](runs/bonsai-B1-E1-e7lfa7ky/gpu-1negyayk/comparison.json)

## 등방성 E1과 비등방성 E2 비교

`scripts/run_bonsai_anisotropic_comparison.py`는 동일 ray 입력의 E1(r=1)과 E2(r=2)를 학습한다. `--run-id bonsai-E1-E2-_ztddng4`로 준비된 초기 점을 재사용해 GPU 렌더링을 비교한다. 기존 B1/E1 결과의 E1은 별도 비교로 보존한다. [설정](runs/bonsai-E1-E2-_ztddng4/config.json)

실제 RTX A5000 단일 실행에서 E2−E1은 PSNR +0.02362 dB, SSIM −0.001085였다. [비교 결과](runs/bonsai-E1-E2-_ztddng4/gpu-re_o2g9l/comparison.json)

### B0와 같은 255뷰에서 E1/E2 비교

`--match-b0-views --prepare-only`로 준비하면 B0와 같은 학습 255장 및 평가 37장을 사용한다. 기존 8뷰 E1/E2의 공통 후보 4,096개와 후보 범위, seed 0, 잡음 스케줄, 후속 3DGS 1,000회를 유지한다. CPU에서 255개 학습 카메라로 고정 ray를 다시 배정하여 E1과 E2를 각각 학습하고 초기 점군을 생성한다. NCSN의 조건은 카메라 ray이고, 255장의 RGB는 후속 3DGS 학습에서 사용한다.

준비한 실험은 RTX A5000 터미널에서 재사용한다.

```bash
pyenv pytorch-2.14.0-cuda13.0-py3.10
python -I -B -u scripts/run_bonsai_anisotropic_comparison.py --run-id bonsai-E1-E2-b0-views-b6fanuh1
```

`gpu-*`에 E1/E2의 체크포인트, PLY, 평가 렌더, `comparison.json`이 저장된다. 비교 JSON에는 기존 B0의 PSNR·SSIM 및 각 방식의 B0 대비 차이도 들어간다. B0는 COLMAP 점 206,613개와 SfM 색상을 사용한다. E1/E2의 회색 초기 점 4,096개와 초기화 조건이 다르므로 입력 사진 수와 후속 최적화를 맞춘 참고 비교다. NCSN 사전 학습에 같은 장면의 B0 teacher를 사용한 파일럿이다. [실험 설정](runs/bonsai-E1-E2-b0-views-b6fanuh1/config.json)

작업공간에서 255뷰 E1/E2의 초기 점군과 NCSN 체크포인트를 확인했다. 해당 실행의 GPU 비교 JSON과 평가 지표는 미확인이다. 기존 렌더 미리보기는 각각 37프레임이다. [255뷰 B0 영상](runs/B0-bonsai-pilot-nk7zmog6/heldout-preview.mp4) · [8뷰 E2 영상](runs/bonsai-E1-E2-_ztddng4/gpu-re_o2g9l/E2-anisotropic-r2/heldout-preview.mp4)

## Sparse-view 위치 보정 확장 · 8뷰 파일럿

[구현 점검](docs/POSITION_REFINEMENT.md)에 체크포인트 입력과 출력, Whitening, Adaptive 계수, 데이터 출처, Rendering-guided 설계를 정리했다. 새 비교군의 E2·E3는 이전 기록의 ray E1(r=1)·E2(r=2)에 해당한다. 감사 가능한 체크포인트와 결과는 모두 별도 실행 디렉터리에 저장된다.

### CPU 실행

Python 환경은 기존 `pytorch-2.14.0-cuda13.0-py3.10`을 사용한다. 이전 초기화 재생성, 새 score-off와 Adaptive 초기화, 알려진 포즈의 Teacher 출처 대조 및 순전파·역전파 검증을 각각 실행할 수 있다. Teacher 출처 준비는 CUDA 없이 OpenCV 5.0.0의 SIFT를 사용한다.

```bash
cd /home/20223154/NCSN_3DGS_RESEARCH_SPEC
pyenv pytorch-2.14.0-cuda13.0-py3.10
OPENBLAS_NUM_THREADS=1 python -I -B -u scripts/run_bonsai_isotropic_comparison.py --prepare-only
OPENBLAS_NUM_THREADS=1 python -I -B -u scripts/run_bonsai_anisotropic_comparison.py --prepare-only
OPENBLAS_NUM_THREADS=1 python -I -B -u scripts/check_ncsn_refinement.py --legacy-preparations bonsai-B1-E1-r2xttbtq bonsai-E1-E2-la2v0vp_
OPENBLAS_NUM_THREADS=1 python -I -B -u scripts/run_bonsai_refinement_comparison.py --prepare-only
OPENBLAS_NUM_THREADS=1 python -I -B -u scripts/run_bonsai_teacher_comparison.py --prepare-only
```

새로 생성한 준비 실행은 출력된 ID로 참조한다. `--adaptive-strength`는 0~1이고, 0은 기존 샘플러에 해당한다. 이번 준비 실행은 1을 사용했다. [Adaptive 및 Score-off 결과](runs/bonsai-refinement-073tmril/results.json) · [Teacher 출처 결과](runs/bonsai-teacher-source-8xee2abd/results.json) · [CPU 스모크 결과](runs/NCSN-refinement-smoke-ch6zb0as/results.json)

### RTX A5000에서 렌더링 평가

프로젝트 디렉터리의 같은 환경에서 아래 명령으로 이미 준비한 데이터를 사용한다. 모든 arm의 seed 0, 4,096개 후보, 학습 8뷰·평가 37뷰, 780×520, upstream 기본 optimizer와 1,000 iterations를 맞춘다. 새 `gpu-*`에 checkpoint, 렌더, 뷰별 지표와 `comparison.json`을 저장한다. 먼저 기본 density control 설정으로 실행한 뒤 같은 Adaptive run에 `--disable-density-control`을 붙여 대조할 수 있다.

```bash
python -I -B -u scripts/run_bonsai_refinement_comparison.py --run-id bonsai-refinement-073tmril
python -I -B -u scripts/run_bonsai_teacher_comparison.py --run-id bonsai-teacher-source-8xee2abd
```

기존 8-view GPU 파일럿 자체를 다시 돌리려면 다음 명령을 사용한다. 이미 완료된 파일럿의 네 방법은 저장 PNG를 CPU에서 재채점해 기존 PSNR·SSIM을 확인했다.

```bash
python -I -B -u scripts/run_bonsai_isotropic_comparison.py --run-id bonsai-B1-E1-e7lfa7ky
python -I -B -u scripts/run_bonsai_anisotropic_comparison.py --run-id bonsai-E1-E2-_ztddng4
```

두 8-view GPU 파일럿을 RTX A5000에서 완료했다. [Score-off 및 Adaptive 비교](runs/bonsai-refinement-073tmril/gpu-d09i4u9i/comparison.json) · [Teacher 출처 비교](runs/bonsai-teacher-source-8xee2abd/gpu-9eu9cluu/comparison.json) · [지표 및 해석](docs/EXPERIMENT_LOG.md#2026-11-21--8뷰-rtx-a5000-렌더링-결과)

## 8뷰 COLMAP 기준선 및 Rendering-guided 파일럿

기존 PyTorch 환경에서 프로젝트 디렉터리 기준으로 실행한다. 아래 ID의 Rendering-guided GPU 파일럿을 완료했다. 동일 초기점의 prior-off 대비 r=1은 +0.309 dB, r=2는 −0.282 dB였다. 아래 명령으로 재실행하면 새로운 결과 디렉터리를 만든다. [완료 결과](runs/bonsai-render-guided-g0fu_7ct/gpu-t6m7vbte/comparison.json) Ray 등방성·비등방성 초기화에 동일한 초기점을 쓰는 prior-off/prior-on 대조와 B1을 포함한다. 동결 NCSN, σ=0.10, λ=1, 10 step마다 최대 500 step까지라는 초기 검증값을 사용한다. 새 `gpu-*` 아래에 비교 JSON과 guided 군의 `position_prior.jsonl`을 저장한다.

```bash
python -I -B -u scripts/run_bonsai_render_guided.py --run-id bonsai-render-guided-g0fu_7ct
```

COLMAP 실행 파일이 설치된 곳에서 Known-pose 기준선을 준비한다. 아래 예시 마지막 두 명령의 `PREPARED_ID`는 첫 명령이 출력한 Run ID다. 기본 비교는 원래 점 수와 색을 사용한다. Count-matched 비교는 양쪽 중 작은 수에 맞춰 큰 쪽의 점을 seed 0으로 비복원 추출한다. B1·NCSN 행을 줄여야 할 때는 같은 행을 추출한다. 렌더링은 RTX A5000에서 실행한다.

```bash
python -I -B -u scripts/run_bonsai_sparse_colmap.py --prepare-only
python -I -B -u scripts/run_bonsai_sparse_colmap.py --run-id PREPARED_ID
python -I -B -u scripts/run_bonsai_sparse_colmap.py --run-id PREPARED_ID --count-matched
```

별도의 `--train-only-sfm`은 RGB 8장으로 COLMAP mapper를 실행해 연결 성분별 등록 수와 점 수를 기록한다. 평가 카메라의 별도 위치 추정과 Train-only NCSN 학습·평가는 후속 단계다. Known-pose 비교에 재사용한 NCSN 군은 기존 Dense Teacher Assisted 체크포인트다. Density control 비활성화는 GPU 실행의 `--disable-density-control`로 선택한다.

```bash
python -I -B -u scripts/run_bonsai_sparse_colmap.py --train-only-sfm
python -I -B -u scripts/run_bonsai_refinement_comparison.py --run-id bonsai-refinement-8b_5575h --disable-density-control
```

마지막 ID에는 고정 평균 Uniform Gate와 순열 Shuffle Gate를 더한 12개 군이 준비되어 있다. 필요하면 같은 ID에서 density control을 켜고 비교한다. [검증 내용 및 기하 평가 계획](docs/POSITION_REFINEMENT.md)

### 8뷰 Known-pose SIFT 대안

COLMAP 실행 파일이 없는 환경에서는 이전 Teacher 출처 대조에 사용한 SIFT 대응 및 삼각측량으로 기준선을 준비할 수 있다. 입력 RGB 8장만 대응점과 초기 색상에 쓰고, 카메라는 전체 장면에서 등록된 기존 COLMAP 포즈를 사용한다. 2026-11-22 준비 결과는 831점이다. 기준선과 B1, XYZ·Ray 등방성, Ray 비등방성, 두 Guided 군에 같은 8/37뷰와 1,000 iterations를 사용한다. 기본 비교에서 B0는 831점, 나머지는 4,096점이다. Count-matched 비교는 나머지 군의 초기 중심과 Guided 고정 Ray에 동일한 831개 행을 사용한다. B0의 관측 색상과 NCSN의 회색 초기 색상은 각 파이프라인을 따른다. [준비 설정](runs/bonsai-sparse-colmap-v0a4qti7/config.json)

```bash
python -I -B -u scripts/run_bonsai_sparse_colmap.py --known-pose-sift
python -I -B -u scripts/run_bonsai_sparse_colmap.py --run-id bonsai-sparse-colmap-v0a4qti7
python -I -B -u scripts/run_bonsai_sparse_colmap.py --run-id bonsai-sparse-colmap-v0a4qti7 --count-matched --disable-density-control
```

마지막 두 명령은 해당 준비 결과를 사용하는 GPU 명령이다. 학습이 완료되면 준비 디렉터리 아래 새 `gpu-*/comparison.json`과 각 군의 체크포인트, 렌더, Gaussian 개수, GPU 메모리 및 학습 시간이 저장된다. 기본 density control의 count-matched 대조에는 마지막 명령에서 `--disable-density-control`을 뺀다. COLMAP을 사용할 수 있으면 `--train-only-sfm`으로 등록 가능성을 먼저 확인하고, `--prepare-only`로 기존 포즈에서 COLMAP이 학습 RGB를 삼각측량하는 비교를 준비한다.

### Rendering-guided 실패 분석

```bash
python -I -B scripts/analyze_bonsai_render_guided.py
python -I -B scripts/analyze_bonsai_render_guided.py --ray-ratio 1
python -I -B -u scripts/check_ncsn_refinement.py
python -I -B -u scripts/run_bonsai_render_guided.py --run-id bonsai-render-guided-g0fu_7ct --ray-ratio 2 --diagnostics --iterations 30
python -I -B -u scripts/run_bonsai_render_guided.py --run-id bonsai-render-guided-g0fu_7ct --ray-ratio 2 --diagnostics
```

첫 두 명령은 CPU에서 기존 GPU 결과를 읽는다. 이후 GPU 실행의 결과는 `--attempt runs/<준비 ID>/gpu-<실행 ID>`로 분석한다. 분석은 카메라 이름과 두 GT의 픽셀 일치를 검사하고 저장 렌더의 PSNR을 대조한다. `runs/bonsai-guided-analysis-*/`에 하락 순 `per_view.csv`, 분위수·선택 뷰·기존 prior 로그 요약을 담은 `summary.json`, 네 뷰의 GT·렌더·절대 오차 패널을 저장한다. `--foreground-masks`에 평가 RGB와 같은 해상도의 `<카메라 stem>.png` 이진 마스크들을 주면 전경·배경 MAE 변화를 계산한다.

GPU 스모크 명령의 prior 적용 step은 10·20이다. GPU 진단 결과에는 `gpu-*/guided-r2/position_prior.jsonl`과 `position_diagnostics/iter-*.npz`가 저장된다. 추가 렌더 역전파와 파일 저장 비용이 있어 진단 실행의 시간·메모리와 일반 실행의 비용은 따로 해석한다. [계측 정의](docs/POSITION_REFINEMENT.md) · [최악 뷰 패널](runs/bonsai-guided-analysis-7s0aeyc5/worst/comparison.png)

### NCSN 위치 Prior 적용 시점 Ablation

기존 bonsai 준비 데이터와 동결 NCSN을 재사용한다. 기본 실행은 seed 0에서 A0·A1·A2·A3를 r=1과 r=2 모두 비교한다. Prior 주기는 기존과 같은 10 iterations이며 실제 적용 횟수는 각각 0·5·20·59회다. 보관 Guided는 50회로 A3와 구분한다. [감사 및 실험 보고서](docs/PRIOR_SCHEDULE.md) · [준비된 설정과 예상 iteration](runs/bonsai-prior-schedule-07avgr4m/plan.json)

RTX A5000이 보이는 터미널에서 프로젝트 루트로 이동한 뒤 기존 PyTorch 환경을 사용한다.

```sh
pyenv pytorch-2.14.0-cuda13.0-py3.10
python -I -B -u scripts/run_bonsai_prior_schedule.py --run-id bonsai-prior-schedule-07avgr4m --ray-ratio 2 --schedule A0 A1 --iterations 30
python -I -B -u scripts/run_bonsai_prior_schedule.py --run-id bonsai-prior-schedule-07avgr4m
```

첫 GPU 명령은 10·20 iteration의 per-Gaussian NPZ와 실제 Adam 이동을 확인하는 스모크다. 두 번째는 1,000-iteration 파일럿으로 실행별 `gpu-*` 하위에 모델·최종 PLY·PNG·계측 및 설정을 저장한다. 출력된 경로를 분석기에 넘긴다.

```sh
python -I -B scripts/analyze_bonsai_prior_schedule.py runs/bonsai-prior-schedule-07avgr4m/gpu-ATTEMPT
```

준비를 다시 검증하려면 `python -I -B scripts/run_bonsai_prior_schedule.py --prepare-only`로 독립 설정을 만든다. CPU에서는 `python -I -B scripts/check_ncsn_refinement.py`로 대리 손실과 경계를 검사하고, `python -I -B scripts/analyze_bonsai_prior_schedule.py`로 보관 GPU 결과를 재분석한다. 분석기는 NumPy, Pillow, Matplotlib을 사용한다. 산출물은 `runs/bonsai-prior-analysis-*` 아래 CSV·JSON·PNG·PDF다.

선택한 조건과 해당 r의 A0만 seed 1·2에서 재실행하려면 `--schedule A0 <선택한 조건> --ray-ratio <1 또는 2> --seed <1 또는 2>`를 사용한다. 이후 분석기에 같은 조건의 seed 0·1·2 결과 경로를 함께 전달하면 seed 평균과 표본 표준편차가 저장된다. `--schedule A0 custom --prior-start 51 --prior-last 200`은 60~200 iteration에서만 기존 간격으로 활성화하는 예다. `--schedule A0 A3 --ray-ratio 2 --disable-density-control`은 별도 density 대조다.

### Bonsai 최종 검증

기존 831점 Known-pose SIFT 준비 결과를 재사용한다. `--core-only`는 B0, B1, Ray 등방성, Ray 비등방성 네 군만 실행한다. `--preflight`를 함께 주면 공식 씬 로더와 초기 PLY·색·행 대응·checkpoint를 CPU에서 점검한다. [보고서 및 현재 실행 상태](docs/FINAL_BONSAI_VALIDATION.md)

RTX A5000이 보이는 터미널에서 프로젝트 루트로 이동해 실행한다.

```sh
pyenv pytorch-2.14.0-cuda13.0-py3.10
python -I -B -u scripts/check_3dgs_rasterizer.py
python -I -B -u scripts/run_bonsai_sparse_colmap.py --run-id bonsai-sparse-colmap-v0a4qti7 --core-only
python -I -B -u scripts/run_bonsai_sparse_colmap.py --run-id bonsai-sparse-colmap-v0a4qti7 --core-only --count-matched
python -I -B -u scripts/run_bonsai_prior_schedule.py --run-id bonsai-prior-schedule-07avgr4m --ray-ratio 2 --schedule A0 A1 --iterations 30
python -I -B -u scripts/run_bonsai_prior_schedule.py --run-id bonsai-prior-schedule-07avgr4m
```

각 실행이 출력한 `GPU comparison:` 경로를 사용한다. 완료된 자연·통제 시도를 순서대로 `--sparse`, 완료된 1,000-iteration A0~A3 시도를 `--schedule`에 전달한다. 선택 인자 없이 실행하면 보관 자료로 만들 수 있는 표·그림만 생성한다.

```sh
python -I -B -u scripts/analyze_bonsai_final.py \
  --sparse runs/bonsai-sparse-colmap-v0a4qti7/gpu-NATURAL \
  --sparse runs/bonsai-sparse-colmap-v0a4qti7/gpu-MATCHED \
  --schedule runs/bonsai-prior-schedule-07avgr4m/gpu-SCHEDULE
```

분석은 `runs/bonsai-final-report-*`에 저장된다. PSNR·SSIM은 최종 저장 PNG를 채점한다. Peak allocated GPU 메모리와 학습 시간은 러너가 측정하며, Prior 실험 시간에는 계측 비용도 포함된다.

### Bonsai Gradient Agreement

기존 체크포인트와 A1의 다섯 적용 시점을 공유하는 네 군을 사용한다. [실험 보고서와 CPU 결과](docs/GRADIENT_AGREEMENT.md)

```sh
cd /home/20223154/NCSN_3DGS_RESEARCH_SPEC
pyenv pytorch-2.14.0-cuda13.0-py3.10
python -I -B -u scripts/run_bonsai_prior_schedule.py --run-id bonsai-prior-schedule-qwb20xh5 --ray-ratio 2 --iterations 30
```

스모크 통과 후 두 r의 전체 비교를 실행한다.

```sh
python -I -B -u scripts/run_bonsai_prior_schedule.py --run-id bonsai-prior-schedule-qwb20xh5
```

각 GPU 실행이 출력한 `Analysis command:` 줄을 실행한다. 분석 결과는 `runs/bonsai-gradient-agreement-analysis-*`에 비교 CSV, 뷰별 CSV, gradient 통계, PSNR·SSIM 그래프, cosine·가중치 분포, 실패 뷰와 Markdown 보고서로 저장된다. 새 준비 폴더가 필요하면 같은 러너에 `--prepare-agreement`를 사용한다.

## 국소 기하 기반 8뷰 SfM 위치 보정

보관 Bonsai SIFT를 재현하고 동일 COLMAP 트랙의 추가 관측을 A/B로 나눠 교차 재투영을 검증했다. 참조 보정과 점별 이동 길이 일치 무작위 3DGS 입력을 별도 실행 경로에 준비했다. CPU 재현과 사용자 GPU 터미널 실행 명령은 인계 문서에 있다. [계획](docs/SPARSE_GEOMETRY_REFINEMENT_PLAN.md) · [결과](docs/SPARSE_GEOMETRY_REFINEMENT_REPORT.md) · [실행 안내](docs/SPARSE_GEOMETRY_REFINEMENT_HANDOFF.md)

## NCSN-guided Gaussian densification 파일럿

공통 Bonsai 체크포인트의 동일 중간점을 대상으로 원본, 중간점, score 및 점별 이동량 일치 무작위를 비교한다. CPU 검증과 사용자 GPU 실행 방법은 보고서에 있다. [실험 계획](docs/NCSN_GUIDED_DENSIFICATION_PLAN.md) · [결과와 GPU 명령](docs/NCSN_GUIDED_DENSIFICATION_REPORT.md)

## 장면 분리 상대 위치 보정

Bonsai·Counter·Room에서 8뷰 동일 트랙 참조를 생성하고 CPU 장면 보류 회귀를 실행했다. [검증 기준과 결과](docs/SOURCE_ONLY_NCSN_REFINEMENT.md)

## 2026-11-23 · 최종 NCSN 검증

Kitchen 초기 gradient·실제 손실, Kitchen의 점별 이동량 일치 무작위 3-seed 대조, Bonsai의 831점 고정 8·32·128·255뷰 3-seed 대조를 수행한다. 기본 출력은 `runs/final_ncsn_validation_20261123/`이다. CPU는 기존 체크포인트·분할·초기 위치·이동량과 보관 지표를 검증한다. GPU 터미널에서 사용자 실행으로 신규 렌더 및 학습을 진행한다.

```bash
source /usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/activate
nvidia-smi -L
PYTHONPATH=/usr/lib/python3/dist-packages python -B -u experiments/sfm_ncsn/final_validation.py gpu
```

성능에 따른 조기 종료를 사용하지 않는다. 같은 프로토콜의 성공 arm은 재실행 시 검증하여 이어가며, 실패한 시도 로그는 유지한다. 초기 비-XYZ 파라미터, 실제 학습 카메라 순서, 중간 스냅샷과 최종 평가 PNG를 보존한다. [재현 및 출력 구조](runs/final_ncsn_validation_20261123/REPRODUCE.md) · [통합 보고서](runs/final_ncsn_validation_20261123/FINAL_REPORT.md)

## Mip-NeRF 360 미학습 실외 장면 검증

Garden·Bicycle·Stump는 `data/mipnerf360/360_v2.zip`에서 축소 이미지와 카메라 파일을 풀어 준비했다. 기존 Bonsai 체크포인트를 동결하고 λ=.25, 8뷰, seed 0·1·2에서 원본 SfM 초기화와 NCSN 초기화만 비교한다. CPU 준비는 `outdoor_transfer.py prepare`로 수행했다. 준비된 공유 프로젝트에서 사용자 GPU 터미널로 다음 명령을 실행한다.

```bash
PYTHONPATH=/usr/lib/python3/dist-packages /usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/python -B -u experiments/sfm_ncsn/outdoor_transfer.py gpu
```

[분할과 체크포인트](runs/outdoor_ncsn_transfer_20261123/config.json) · [준비 로그](runs/outdoor_ncsn_transfer_20261123/prepare.log)

## Tanks and Temples 소스 확대

NerfBaselines 배포 Training 7장면으로 teacher 3DGS를 추가하고 기존 3소스 NCSN(B)과 10소스 NCSN(C)을 비교한다. 원본 3DGS(A)를 주 기준선으로 두고, Mip-NeRF 360 Garden·Bicycle·Stump 및 공식 Intermediate·Advanced 14장면의 8뷰 입력을 평가한다. [CPU 준비와 GPU 명령](runs/tandt_ncsn_training_expansion_20261123/REPRODUCE.md)

## CO3Dv2 toybus 미학습 객체 전이

`bash scripts/download_co3dv2_toybus.sh`로 toybus 공식 ZIP 3개를 `data/co3dv2/`에 받는다. 같은 범주의 학습·검증·평가 시퀀스를 분리하고 미학습 객체에서 원본 SfM과 NCSN 초기화의 전경 PSNR·SSIM을 비교한다. [준비 및 실행](runs/co3dv2_toybus_transfer/REPRODUCE.md)

실물 데이터로 학습 16개, 검증 4개, 평가 8개를 준비했다. RTX A5000에서 평가 48조건을 완료했다. 객체 균등 평균에서 NCSN 위치 보정의 전경 PSNR 차이는 −0.012 dB였다. [준비 설정](runs/co3dv2_toybus_transfer/config.json) · [완료 감사](runs/co3dv2_toybus_transfer/completion_audit.json)

6뷰에서 신규 Gaussian 위치를 비교하는 별도 CPU 형상 prior 파일럿을 완료했다. 15개 source와 3개 개발 검증 시퀀스를 사용하고, 무작위·voxel·템플릿의 추가점 수를 128개로 통제했다. [결과와 GPU 실행](runs/co3dv2_toybus_shape_prior_cpu_20261124/REPORT.md)

## CO3Dv2 toybus 커버리지 가중·NCSN 배치

6뷰 CPU에서 기존 voxel, 커버리지 가중 voxel, 조건부 NCSN 및 길이 일치 무작위를 점 128개로 비교했다. [결과와 GPU 명령](runs/co3dv2_toybus_shape_score_cpu_20261124/REPORT.md)

RTX A5000 평가 15조건을 완료했다. 세 개발 객체 평균에서 NCSN은 coverage voxel보다 −0.039 dB, 기존 voxel보다 −0.116 dB, 이동 길이 일치 random보다 −0.207 dB였다. [GPU 결과](runs/co3dv2_toybus_shape_score_gpu_20261124/REPORT.md) · [완료 감사](runs/co3dv2_toybus_shape_score_gpu_20261124/completion_audit.json)

후속 실험 1은 기존 복셀 128점을 고정하고 NCSN과 길이 일치 무작위 이동을 비교한다. CPU 기하 지표와 GPU 입력 검증을 완료했다. [후속 결과와 GPU 실행](runs/co3dv2_toybus_followup_123/REPORT.md)

조건부 NCSN 연장 학습은 보관 1,200회 학습 상태를 재현해 3,000/6,000/12,000회를 비교한다. [CPU 결과](runs/co3dv2_toybus_score_continuation/REPORT.md) · [기존 600회 상태에서 GPU 실행](runs/co3dv2_toybus_score_continuation/REPRODUCE.md)

장난감 버스 105개 시퀀스의 6·12·24뷰 입력을 고정하여 1,200 step NCSN을 CPU에서 비교했다. [결과](runs/co3dv2_toybus_nested_views_1200/REPORT.md) · [GPU 실행](runs/co3dv2_toybus_nested_views_1200/REPRODUCE.md)

6·12·24뷰 NCSN 사전 학습과 1,200/2,400/3,600/6,000 step의 GPU 비교를 완료했다. 모든 군은 같은 6뷰로 복원했다. 6뷰·6,000 step의 개발 객체 평균 전경 PSNR은 17.394 dB로 기본 3DGS 대비 +0.569 dB, 원래 복셀 대비 +0.079 dB였다. [검증 결과](runs/co3dv2_toybus_view_sweep/REPORT.md) · [재현 명령](runs/co3dv2_toybus_view_sweep/REPRODUCE.md)

SuperSplat용 실제 24뷰 복원은 개발 버스 한 대에서 기본 3DGS와 최상위 NCSN의 보관 후보 128개를 추가한 군을 비교한다. 사용자 GPU 터미널의 [24뷰 실행기](experiments/sfm_ncsn/co3d_toybus_reconstruct24.py)에 `gpu`를 주면 동일한 24장으로 학습하고 `runs/co3dv2_toybus_reconstruct24/toybus-24views-supersplat.zip`에 PLY 두 개를 저장한다.


## CO3Dv2 Toybus Experiment 1 · Oracle XYZRGB 삽입

기존 개발 객체 세 개와 고정 6/58뷰 분할에서 보관 600회 체크포인트를 네 군으로 분기한다. 기본 3DGS, 참조 XYZ와 동일 SH DC 삽입, 참조 RGB 삽입, 참조 RGB 삽입 및 601~800회 opacity pruning 보호를 비교한다. GPU 실행 전 참조점과 후보 배열, 보관 상태, SH와 Adam 행, 보호 및 계보 추적을 CPU에서 검증했다. [보고서](runs/co3dv2_toybus_oracle_xyzrgb_exp1/REPORT.md) · [CPU 및 GPU 명령](runs/co3dv2_toybus_oracle_xyzrgb_exp1/REPRODUCE.md)

### Experiment 1-B · 동일한 삽입 수에서 Gaussian 배치 비교

개발 객체 세 개의 같은 6/58뷰와 600회 상태에서 기본 3DGS, 6뷰 정보에 기반한 균일 무작위와 SfM midpoint, 원본 범주별 Voxel, 1-A Oracle 및 동일 Oracle 반복을 비교한다. 추가 행은 모두 128개이며 색·scale·opacity를 통제한다. 후보와 CPU 기하 감사를 완료했고 사용자 GPU 18조건은 실행 대기다. [보고서](runs/co3dv2_toybus_oracle_placement_exp1b/REPORT.md) · [GPU 명령과 CPU 재검증](runs/co3dv2_toybus_oracle_placement_exp1b/REPRODUCE.md)

준비된 Experiment 1-B는 프로젝트 루트에서 `bash scripts/run_toybus_placement.sh`로 실행한다. `--check`는 실행 경로만 검사하고, `analyze`는 GPU 완료 후 저장 결과를 CPU에서 재채점한다.

Experiment 1-B의 RTX A5000 18조건을 실행했다. 무작위 128점 추가는 평균 전경 PSNR을 +.446 dB, Oracle은 무작위 대비 +.241 dB 높였다. 동일 Oracle 반복의 객체별 절대 차이는 .219~.463 dB였다. Experiment 2는 보류다. [결과 해석](runs/co3dv2_toybus_oracle_placement_exp1b/INTERPRETATION.md)

### E1-3 · 가시성 기반 저장 렌더 재평가

CPU에서 저장 렌더 4,872장과 최종 모델·계보 30조건을 확인했다. 참조 깊이로 입력 6뷰의 표면 가시성을 평가했으나 unseen 픽셀 품질 기준은 한 객체만 통과했다. 시점 각도 분석은 별도로 보존했다. E2를 보류했다. [결과](runs/co3dv2_toybus_visibility_exp1c/INTERPRETATION.md) · [재현](runs/co3dv2_toybus_visibility_exp1c/REPRODUCE.md)

### E2 · Toybus Conditional NCSN 구현 및 실행

고정 6뷰를 95 Train, 10 Validation, 3 개발 객체에서 CPU로 복구했다. 잠금 Test 8개 중 1개는 SfM 점 수 기준에 미달해 실패로 보존했다. 모델은 XYZ 128점을 독립 노이즈에서 생성한다. CPU에서는 입력·조건 gradient·DSM·ALD·샘플과 체크포인트 재현을 검증했다. GPU가 할당된 서버 터미널에서 `bash scripts/run_toybus_e2.sh --check`로 경로를 확인한 뒤 `bash scripts/run_toybus_e2.sh gpu-smoke`를 실행할 수 있다. 본 학습 및 검증·재개 명령과 결과 경로는 보고서에 있다. [E2 구현 및 실행 보고서](E2_IMPLEMENTATION_REPORT.md)

### E2 · 동결 체크포인트 실패 원인 진단

Validation 10개에서 타깃과 필터의 정합성, ALD 궤적, 조건 교체의 영향을 CPU로 분석했다. 보관 GPU 끝점도 대조했다. 재현은 `co3d_e2_failure_analysis.py`의 `archive`, `replay`, `analyze` 단계로 실행한다. [진단 보고서](runs/co3dv2_toybus_e2_failure_analysis/REPORT.md) · [실행법](runs/co3dv2_toybus_e2_failure_analysis/REPRODUCE.md)

### E2 · Score와 국소 ALD 설정 분리

동결 체크포인트로 Validation 10개에서 단일 denoising과 참조점 근처에서 시작한 ALD를 비교했다. 실행기는 `co3d_e2_local_denoising.py`이며 `smoke`, `run`, `analyze` 단계로 재현한다. [분석 보고서](runs/co3dv2_toybus_e2_local_denoising/REPORT.md) · [실행 명령](runs/co3dv2_toybus_e2_local_denoising/REPRODUCE.md)

### E2 · 단일 객체 Score fit 진단

기존 Oracle 진단 객체 `104_12348_21852`와 2,269점 deficit target으로 Conditional NCSN을 처음부터 6,000 update 학습했다. Score-learning 기준은 통과했지만 독립 Gaussian Noise 생성은 cached Oracle 기준에 미달했다. RTX A5000에서 smoke와 여섯 checkpoint 평가까지 완료했다. [실험 결과](runs/co3dv2_toybus_e2_singlefit/REPORT.md) · [정량 요약](runs/co3dv2_toybus_e2_singlefit/SUMMARY.json) · [runner](experiments/sfm_ncsn/co3d_e2_singlefit.py)

### E2 · 최종 ALD 검증 및 종료

동일 독립 노이즈에서 원래 ALD와 후기 5레벨의 확률항을 제거한 drift를 Validation 10개에서 비교했다. 평균 표면 거리는 줄었고 128점 충족은 두 방식 모두 24/30이었다. 사전 E3 조건을 충족하지 못해 Toybus E2 샘플러 실험을 종료했다. [최종 보고서](runs/co3dv2_toybus_e2_ald_final/REPORT.md) · [재현](runs/co3dv2_toybus_e2_ald_final/REPRODUCE.md)

### E2-NORM · 입력 6뷰 정규화 진단

기존 E2, RayDiffusion 카메라 프레임, Viewset Diffusion 수직을 결합한 프레임을 CPU에서 비교했다. 실제 좌표의 객체 간 정렬이 악화돼 기존 프레임을 유지했다. GPU 재학습은 진행하지 않았다. [분석 및 재현](E2_NORMALIZATION_REPORT.md)

24뷰 SfM 점별 score 증류는 `experiments/sfm_ncsn/co3d_e2_oracle_score.py`의 `prepare`, `train --arm oracle_distill`, `train --arm dsm`, `evaluate` 순서로 실행한다. [CPU smoke 및 범위](runs/co3dv2_toybus_e2_oracle_score/REPORT.md)
