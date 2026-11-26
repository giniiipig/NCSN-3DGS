# 실험 기록

2026-11-19 기준 학습, 렌더링, 평가 실험을 실행하지 않았다. 환경 점검은 [HANDOFF](../HANDOFF.md)와 [이슈 기록](ISSUES.md)에 남겼다.

B0/B1/E1/E2는 명세서의 비교 방법 ID다. 실행 건에는 별도의 고유 ID를 부여하며 재시도도 독립 실행으로 기록한다. 실제 측정값, 미측정 항목, 실패한 단계와 원인을 구분한다. 설정과 측정 결과는 가능하면 각각 YAML/JSON 및 CSV/JSON으로 보존한다.

## 실행 기록 양식

- 실행 ID, 날짜, 상태, 비교 방법 ID
- 실험 목적 및 가설
- 코드 상태와 의존성, Python, PyTorch, GPU, 드라이버, CUDA
- 데이터셋 버전, 장면 분할과 입력·평가 뷰, 해상도
- 모델 구조, loss, hyperparameter, noise schedule 및 covariance, seed
- 초기·최종 Gaussian 수, iteration, 실행 명령 및 설정 파일 경로
- 사전 학습·추론·렌더링 최적화 시간과 peak GPU memory
- 체크포인트, 렌더링, 지표 파일 경로
- 실제 PSNR·SSIM·LPIPS와 측정 조건, 기하 평가 여부
- 비교 실행 ID, 조건 차이, 분석과 한계
- 실패 단계 및 증상, 확인된 원인 또는 원인 가설, 관련 이슈와 후속 실행 ID

## ENV-001 · PyTorch CUDA 점검

- 2026-11-19 환경 점검. 목적은 B0 실행 환경의 CUDA forward·backward와 NumPy 변환 가능 여부 확인이다. 데이터셋, 모델 학습 및 렌더링은 사용하지 않았다.
- 실행은 Codex 셸에서 `/usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/python -I -B -u scripts/check_torch_cuda.py`로 재현한다. Python 3.10.12, PyTorch 2.14.0+cu130, CUDA 빌드 13.0, NumPy 2.2.6을 관측했다.
- 결과는 **실패(종료 코드 1)**다. CUDA 장치는 0개였고 CUDA 텐서 생성 및 NumPy 배열 변환에 실패했다. 사용자 터미널의 `nvidia-smi`에서 확인한 RTX A5000의 PyTorch 연산 여부는 미측정이다. 관련 이슈는 ISS-001 및 ISS-005다.

## ENV-002 · 사용자 터미널 PyTorch CUDA 점검

- 2026-11-19 사용자 제공 출력. 기존 사전 설치 PyTorch 환경에서 `python -B -u scripts/check_torch_cuda.py`를 실행했다. 데이터셋, 학습 및 렌더링은 사용하지 않았다.
- Python 3.10.12, PyTorch 2.14.0+cu130, 빌드 CUDA 13.0, NVIDIA RTX A5000 1개에서 CUDA 순전파 14.0과 역전파 [2.0, 4.0, 6.0]이 기대값과 일치했다.
- NumPy 2.2.6 왕복 변환은 `Numpy is not available`로 실패했다. 시작 시 `_distutils_hack` 누락 경고가 있었으나 torch import는 완료됐다. CUDA 항목은 통과했고 전체 점검은 NumPy 실패로 미통과다.
- ENV-001의 Codex 셸과 달리 사용자 터미널에서 CUDA 장치가 보였다. NumPy 변환 실패는 두 환경에서 재현됐다. 관련 이슈는 ISS-001과 ISS-005다.

## ENV-003 · 사전 설치 NumPy 1.21.5 CPU 왕복

- 2026-11-19 Codex 셸. PyTorch 2.14.0+cu130을 유지하고 `importlib.metadata.distributions(name="numpy")`에서 1.21.5의 설치 경로를 찾아 해당 프로세스에서 NumPy만 우선 import했다.
- **통과.** NumPy 1.21.5, PyTorch 2.14.0+cu130에서 `torch.from_numpy(...).numpy().sum().item()`이 기대값 6.0을 반환했다. ENV-001/002의 기본 NumPy 2.2.6에서는 변환에 실패했다.
- CPU 배열 호환성만 측정했다. 이 조합의 GPU 연산과 3DGS 확장은 미측정이다. 관련 이슈는 ISS-001과 ISS-005다.

## ENV-004 · 사용자 터미널 CUDA와 NumPy 통합 점검

- 2026-11-19 사용자 제공 출력. 사전 설치 PyTorch 2.14.0+cu130에서 NumPy 1.21.5를 프로세스에 먼저 불러온 뒤 `scripts/check_torch_cuda.py`를 실행했다.
- RTX A5000에서 순전파 14.0, 역전파 [2.0, 4.0, 6.0], NumPy 왕복 6.0이 모두 기대값과 일치했다. `_distutils_hack` 경고는 출력됐으며 테스트 값에는 영향이 없었다. B0 및 rasterizer는 미실행이다.

## ENV-005 · CUDA 컴파일러 스모크 테스트

- Codex 셸에서 `nvcc -arch=sm_86 scripts/check_cuda_compiler.cu -o <임시 실행 파일>` 빌드에 성공했다. 실행은 장치가 없어 `no CUDA-capable device is detected`로 실패했다. GPU 터미널에서의 기대값은 42다. 이 테스트는 독립 CUDA 커널이며 3DGS 확장 호환성은 미측정이다.

## ENV-006 · 사용자 터미널 CUDA 컴파일 및 소스 접근 점검

- 2026-11-19 사용자 제공 출력. CUDA 컴파일러 probe를 RTX A5000에서 실행해 42를 확인했다. 공식 3DGS GitHub 아카이브에 대한 HEAD 요청은 HTTP 200이었다.
- PyTorch rasterizer 빌드, 공식 소스 다운로드, B0 학습은 이 점검에서 수행하지 않았다.

## ENV-007 · 공식 3DGS 소스 확보 및 rasterizer 빌드

- 2026-11-19 사용자 터미널에서 `python -B scripts/fetch_3dgs_sources.py`를 실행했다. 공식 3DGS `54c035f7834b564019656c3e3fcc3646292f727d`와 의존 소스 4개가 프로젝트에 확보됐다. [소스 매니페스트](../vendor/gaussian-splatting/SOURCE_MANIFEST.json)
- Codex 셸에서 PyTorch 2.14.0+cu130, CUDA Toolkit 13.0.88, 타깃 `sm_86`으로 프로젝트 내부 빌드를 시도했다. 첫 시도는 ccache 임시 디렉터리 쓰기 오류였고, 두 번째는 헤더의 `std::uintptr_t` 및 고정 폭 정수 타입 정의 누락으로 실패했다.
- 재시도는 `CUDA_HOME=/usr/local/cuda bash scripts/build_3dgs_rasterizer.sh <PyTorch Python 경로>`로 실행했다. ccache를 비활성화하고 CUDA 컴파일러에 `--pre-include cstdint`를 전달했다. 공식 소스는 수정하지 않았다.
- **컴파일 및 import 통과.** 빌드 종료 코드는 0이었다. `build/3dgs/rasterizer` 아래 생성된 확장을 로드했다. `python -B scripts/check_3dgs_rasterizer.py`는 CUDA 텐서 생성 단계에서 장치 접근 제한으로 중단됐다. GPU 렌더링 및 역전파는 사용자 터미널 검증 대기 중이다.

## ENV-008 · RTX A5000 rasterizer 순전파 및 역전파

- 2026-11-19 사용자 제공 출력. PyTorch 2.14.0+cu130 환경에서 `python -B scripts/check_3dgs_rasterizer.py`를 실행했다.
- **통과.** 가우시안 한 개를 32 × 32 이미지에 렌더링했다. 반경 6, 이미지 합계 18.556015014648438, opacity gradient 23.195030212402344가 관측됐다. 검사에서 중심, 화면 좌표, 불투명도 gradient의 유한성도 확인했다.
- 기본 NumPy 2.2.6 ABI 및 `_distutils_hack` 경고가 있었지만 이 검사는 NumPy 배열 변환을 사용하지 않았다. 데이터셋 학습 및 평가 결과는 없다.

## ENV-009 · simple-knn CUDA 13 빌드

- 2026-11-19 Codex 셸에서 공식 simple-knn을 CUDA 13.0.88, PyTorch 2.14.0+cu130, `sm_86`으로 빌드했다. 하위 모듈에서 `python -B setup.py build --build-base <project>/build/3dgs/simple-knn`을 실행했다. `CCACHE_DISABLE=1`, `TORCH_CUDA_ARCH_LIST=8.6`, `NVCC_PREPEND_FLAGS="--pre-include cstdint"`를 사용했다.
- 빌드 종료 코드는 0이었다. 새 확장에서 `distCUDA2`를 import했다. 사용자 GPU에서 거리 계산과 PLY 왕복은 아직 실행하지 않았다.

## ENV-010 · PLY 및 simple-knn 통합 확인

- 2026-11-19 사용자 터미널에서 `python -I -B scripts/check_3dgs_dependencies.py` 실행 결과. PyTorch 2.14.0+cu130, NumPy 1.21.5 및 프로젝트 내 SHA-256 검증된 plyfile 1.0.3 wheel을 사용했다.
- **통과.** PLY 좌표 왕복에 성공했다. RTX A5000에서 simple-knn의 거리 결과는 [1.0, 1.6666666269302368, 1.6666666269302368, 1.6666666269302368]이었다. `_distutils_hack` 시작 경고는 검사를 중단시키지 않았다.

## B0 준비 · 합성 COLMAP fixture

- Codex에서 `python -I -B scripts/run_b0_smoke.py --prepare-only`를 성공적으로 실행했다. 공식 COLMAP 로더로 중심 49개, 64 × 64 입력 이미지 9장, 학습 카메라 7개와 held-out 카메라 2개를 확인했다. 준비 출력은 `runs/B0-smoke-ywoy2qmh/config.json`이다.
- 별도 CPU 테스트 입력에서 PLY 검사와 두 렌더/GT 쌍의 PSNR·SSIM 집계를 검증했다. 이 테스트 값은 B0 학습 결과에 포함하지 않는다.
- 전체 B0 GPU 실행은 대기 중이다. fixture 초기 점은 합성 장면의 알려진 좌표이며, SfM 재구성 및 연구 비교용 지표를 평가하지 않는다. LPIPS는 이 smoke test에서 측정하지 않는다.

## B0-smoke-yjlhc7wu · 첫 GPU 스모크 테스트 실패

- 2026-11-19 사용자 터미널에서 `python -I -B -u scripts/run_b0_smoke.py` 실행. RTX A5000, PyTorch 2.14.0+cu130, NumPy 1.21.5, 고정 seed 0, 49 초기 점, 64 × 64 이미지, 학습 7뷰 및 평가 2뷰. 자세한 설정은 `runs/B0-smoke-yjlhc7wu/config.json`에 있다.
- 공식 학습 진입점이 데이터를 읽었으나 GPU에서 카메라 행렬을 역변환할 때 `libmagma.so.2`가 없어 중단됐다. 첫 iteration, 최종 checkpoint, 평가 렌더 및 지표는 없다. 실패 디렉터리를 보존했다.
- 후속 수정으로 카메라 초기화의 동일한 역행렬 계산을 CPU에서 수행한다. 카메라 수치 일치는 로컬 CPU 검사에서 검증했고 GPU 재실행은 대기 중이다. 관련 이슈는 ISS-010이다.

## B0-smoke-sfqpzqpi · 첫 GPU 학습 및 렌더링 통과

- 2026-11-19 사용자 GPU 터미널에서 `python -I -B -u scripts/run_b0_smoke.py` 실행. RTX A5000, PyTorch 2.14.0+cu130, NumPy 1.21.5, seed 0, 64 × 64 합성 장면, 학습 7뷰 및 평가 2뷰, 20 iterations. 가우시안 수는 초기 49개, 최종 49개였다.
- **통과.** 저장된 PNG 두 쌍의 평균 PSNR은 **17.52996 dB**, SSIM은 **0.698857**이었다. 학습 중 GPU 직접 평가의 PSNR은 17.63555 dB로 별도 기록한다. LPIPS는 미측정이다.
- 러너가 측정한 학습 구간은 4.167초였고 PyTorch 최대 할당량은 10,274,816바이트(9.80 MiB)였다. 렌더링 및 지표 집계는 이 구간 밖이다.
- checkpoint, 최종 PLY, 렌더/GT 두 쌍 및 저장된 요약을 확인했다. 카메라 CPU 역행렬 수정이 적용된 소스의 SHA-256은 실행 설정과 일치했다. 합성 점을 사용한 실행 경로 검증이며, 연구용 SfM 기준선 비교는 아직 수행하지 않았다. [설정](../runs/B0-smoke-sfqpzqpi/config.json) · [결과](../runs/B0-smoke-sfqpzqpi/results.json)

## B0-bonsai-pilot-9mw9pxve · 실제 장면 준비 검사

- 2026-11-19 Codex에서 `python -I -B -u scripts/run_b0_bonsai.py --prepare-only` 실행. 공식 3DGS COLMAP 로더로 학습 255뷰, 평가 37뷰, 초기 SfM 206,613점을 확인했다. 정확한 분할과 COLMAP 파일의 SHA-256을 기록했다. [설정](../runs/B0-bonsai-pilot-9mw9pxve/config.json)
- **데이터 준비 통과.** GPU 학습, PLY 출력, 평가 렌더와 지표는 이 실행에서 수행하지 않았다. 예정 설정은 1,000 iterations, 원본 `images_4` 크기, default optimizer, seed 0이다.

## B0-bonsai-pilot-nk7zmog6 · bonsai 단축 B0 완료

- 2026-11-19 사용자 터미널에서 `python -I -B -u scripts/run_b0_bonsai.py` 실행. RTX A5000, PyTorch 2.14.0+cu130, NumPy 1.21.5, 780×520, 학습 255뷰·평가 37뷰, seed 0, 1,000 iterations, 공식 COLMAP 점군과 upstream 기본 optimizer 사용.
- **통과.** 초기·최종 Gaussian 206,613 → 326,050개. 저장된 평가 렌더 PSNR 25.77975 dB, SSIM 0.858391, LPIPS 미측정. 학습 구간 45.698초, PyTorch 최대 GPU 할당량 649,704,960바이트(619.6 MiB).
- 체크포인트, 최종 PLY, 렌더 37장과 원본 37장, 결과 JSON 및 뷰별 매핑을 확인했다. 단축 baseline으로 기록하며 논문 설정 재현 및 NCSN 비교는 별도다. [설정](../runs/B0-bonsai-pilot-nk7zmog6/config.json) · [결과](../runs/B0-bonsai-pilot-nk7zmog6/results.json)

## TOY-ISO-001 · 등방성 r=1 수치 확인

- 2026-11-19 NumPy CPU 계산. 예시 σ=0.1, r=1, ray (1, 2, 3) 단위 정규화, seed 0, 표준정규 잡음 100,000개, 동일 난수 score 배열을 사용했다.
- 이론상 분산은 각 축 0.01, 총 에너지는 0.03이었다. 표본 평균 에너지는 0.0300668126364였다. 같은 난수의 잡음 벡터가 등방성 공식과 정확히 일치했고 두 DSM 값은 3.0337723977974353으로 일치했다.
- 수식 검사만 실행했다. 해당 DSM 값은 학습 성능 지표가 아니며 3DGS B0와 별도다.

## NCSN-iso-toy-oks1pa8_ · 등방성 NCSN toy 학습

- 2026-11-19 `python -I -B -u scripts/run_ncsn_isotropic_toy.py`를 PyTorch 2.14.0+cu130 환경에서 실행했다. CPU 1스레드, 학습 seed 0과 평가 seed 1, 고정 합성 학습 점 4,096개, 별도 합성 평가 점 16,384개. 원점 중심 3D Gaussian의 축별 표준편차는 0.4, 0.65, 1.0이다.
- 두 은닉층(64, 64)의 noise-conditioned MLP, Adam 0.001, 3,000 steps, batch 256. `x_noisy`와 `log σ`에서 표준정규 noise를 예측하고 `-ε_hat/σ`로 score를 얻었다. 네 σ의 공분산은 각각 σ²I다. GPU 및 CUDA 연산은 사용하지 않았다.
- **통과.** 네 σ에서 모두 좌표 RMSE가 감소했다. DSM 첫 100단계 평균 1.99092, 마지막 100단계 평균 1.67885, CPU 학습 시간 5.914초. 체크포인트 재로딩 결과도 저장된 지표와 동일했다.

| σ | noisy RMSE | NCSN 보정 RMSE | 해석적 보정 RMSE | 감소율 | score 평균 cosine |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.2 | 0.19969 | 0.18905 | 0.18878 | 5.33% | 0.98885 |
| 0.4 | 0.39939 | 0.33479 | 0.33391 | 16.18% | 0.99374 |
| 0.8 | 0.79878 | 0.51127 | 0.50870 | 35.99% | 0.99826 |
| 1.2 | 1.19817 | 0.60101 | 0.59660 | 49.84% | 0.99845 |

- 점 단위 합성 Gaussian과 이미 본 noise 수준에서 수행한 독립 표본 평가다. 이미지 조건, 낯선 실제 장면, 3DGS 초기화, PSNR·SSIM·LPIPS 및 비등방성 모델은 평가하지 않았다. [설정](../runs/NCSN-iso-toy-oks1pa8_/config.json) · [결과](../runs/NCSN-iso-toy-oks1pa8_/results.json)

## geometry-bonsai-1da9n94q · COLMAP 기하 검증

- 2026-11-19 `python -B -u scripts/check_bonsai_geometry.py`를 CPU에서 실행했다. 단축 B0의 학습 분할에서 고르게 고른 8개 카메라와 seed 0으로 뽑은 카메라당 COLMAP 관측 128개를 사용했다. 이 뷰는 기하 점검 표본이다. sparse-view 비교 분할은 미확정이다.
- **통과.** 780×520에서 1,024개 대응점 모두 양의 깊이 및 프레임 안이었다. COLMAP 관측 픽셀 대비 재투영 오차 중앙값 0.19760픽셀, 95백분위 0.60621픽셀. 투영 픽셀에서 되돌린 단위 ray와 중심–점 방향의 최대 L2 차이는 4.48e-16이었다. 합성 사례에서 경계·카메라 뒤·깊이 0 mask도 통과했다.
- COLMAP 원본 pinhole의 주점은 프레임 중앙에 있었다. 프레임 mask가 가림을 판정하는 것은 아니다. 이미지 특징 샘플링, 실제 장면에서의 NCSN 학습, 초기화 및 렌더링은 이 실행에 포함하지 않았다. [결과](../runs/geometry-bonsai-1da9n94q/results.json)

## NCSN-iso-bonsai-9ptcvz6h · 실제 장면 가우시안 좌표 보정 비교

- 실행은 PyTorch 환경의 `python -I -B -u scripts/run_ncsn_bonsai_pilot.py`다. CPU 1스레드, B0-bonsai-pilot-nk7zmog6의 최종 PLY를 teacher로 사용했다. 유한한 Gaussian 중심에서 무작위로 뽑은 학습 4,096점과 별도 평가 2,048점은 PLY 행 ID 기준으로 겹치지 않는다. 두 집합은 같은 장면에 속하며 인접 점을 포함할 수 있다.
- B0 학습 분할의 카메라 8장만 이미지 조건에 사용했다. noisy 중심을 축소 이미지에 투영해 bilinear RGB를 샘플링하고, 유효한 뷰의 RGB 평균·분산·비율을 사용했다. 좌표 전용 대조군은 같은 입력 크기와 가중치 초기화에서 이미지 특징 7개를 0으로 받았다. 두 모델은 동일한 perturbation, 배치 순서, Adam 0.001, 3,000 steps, batch 256, MLP 64·64, 등방성 `σ²I`를 사용했다.
- 학습점에서만 계산한 중앙 좌표와 중심으로부터의 거리 중앙값으로 정규화했다. 각 잡음 수준에서 학습 점당 8개, 평가 점당 4개의 독립 교란을 사용했고, 두 모델에 같은 평가 입력을 제공했다. 표의 RMSE는 teacher 중심에 대한 world 좌표 오차다.

| 정규화 σ | noisy 입력 | 좌표만 | RGB 조건 | RGB의 좌표 전용 대비 RMSE 감소율 |
| ---: | ---: | ---: | ---: | ---: |
| 0.02 | 0.13086 | 0.12805 | 0.12780 | +0.19% |
| 0.05 | 0.32679 | 0.29736 | 0.29686 | +0.17% |
| 0.10 | 0.65283 | 0.53096 | 0.53332 | −0.45% |
| 0.20 | 1.29699 | 0.95982 | 0.97370 | −1.45% |

- 두 모델 모두 네 수준에서 noisy 입력 대비 RMSE를 줄였고, RGB 추가의 이점은 일관되지 않았다. 잡음이 커질수록 평균 유효 투영은 4.12→2.71뷰로 감소했다. 이는 가림 판정이나 원인 분석 결과가 아니다. 특징 준비 약 0.61초, 두 모델 학습 합계 약 15.10초. 단일 seed, 동일 장면 teacher, 단순 RGB 특징 실험이며, 독립 장면 일반화, 실제 초기화 오차, 3DGS 렌더링 품질은 미측정이다. [설정](../runs/NCSN-iso-bonsai-9ptcvz6h/config.json) · [결과](../runs/NCSN-iso-bonsai-9ptcvz6h/results.json)

## bonsai-B1-E1-e7lfa7ky · 전체 장면 초기화 비교 준비

- `python -I -B -u scripts/run_bonsai_isotropic_comparison.py --prepare-only` 실행. 학습 사진 8장과 같은 평가 사진 37장, 780×520, seed 0, 초기 점 각 4,096개, 동일 초기 회색 및 1,000회 3DGS 최적화를 설정했다. 이 실행은 준비 단계이며, 3DGS 학습은 수행하지 않았다.
- B1은 학습 카메라에서 정한 동일 관측 범위에 균일 샘플을 생성했다. E1은 그 후보에서 좌표 전용 등방성 NCSN을 사용해 4개 σ 수준에서 8단계씩 Langevin 이동을 적용했다. 상자 밖 후보와 2개 미만 입력 프레임으로 투영되는 후보는 거부했다. 카메라와 뷰 분할이 양 군에서 동일하며 3DGS의 공식 로더가 의도한 뷰와 점 수를 읽는 것을 확인했다.
- 초기 점 수는 양쪽이 같고 정확히 중복된 점은 없었다. 유효 입력 투영은 점당 B1 4.26뷰, E1 6.25뷰였다. 16³ 격자 점유 셀은 B1 2,231개, E1 1,455개로 감소했다. E1의 초기 후보 대비 중앙 이동 거리는 world 좌표에서 2.11846이었다. 이 수치는 시야 조건과 공간 집중도이며 물체 표면 또는 렌더링 정확도가 아니다.
- 동일 `bonsai`의 dense-view B0 점군으로 학습한 score를 사용한 연결 검증이다. B1과 E1의 비교는 전체 sampler 효과를 측정하며, score의 drift만 분리하려면 동일 sampler의 score-off 대조가 필요하다. GPU checkpoint, 평가 렌더, PSNR·SSIM은 아직 없다. [설정](../runs/bonsai-B1-E1-e7lfa7ky/config.json)
- 참고 진단으로 score 학습에 사용한 teacher 중심 4,096개까지의 최근접 거리도 계산했다. 중앙값은 B1 1.356, E1 0.541 world 단위였다. 최대 학습 σ 이내에 있는 비율은 48.12%와 87.92%였다. 학습 표본에 대한 거리이며 독립적인 3D 정답 오차로 해석하지 않는다. [진단](../runs/bonsai-B1-E1-e7lfa7ky/initial_support_diagnostics.json)

## bonsai-B1-E1-e7lfa7ky/gpu-1negyayk · 전체 장면 B1/E1 비교 완료

- 사용자 RTX A5000에서 `python -I -B -u scripts/run_bonsai_isotropic_comparison.py --run-id bonsai-B1-E1-e7lfa7ky` 실행. 학습 8뷰, 평가 37뷰, 해상도 780×520, seed 0, 초기 후보 4,096개와 후속 1,000회 3DGS 최적화를 공유했다. E1은 같은 후보를 등방성 NCSN sampler로 이동했다.
- B1 평균 PSNR **11.90043 dB**, SSIM **0.371151**. E1 평균 PSNR **12.30163 dB**, SSIM **0.384731**. E1−B1은 **+0.40119 dB**, **+0.013579**였다. E1이 더 높았던 평가 뷰는 PSNR 20/37, SSIM 22/37이다. LPIPS는 미측정이다.
- 초기 → 최종 가우시안 수는 B1 4,096 → 8,648개, E1 4,096 → 7,399개였다. 3DGS 학습 구간은 B1 18.69초, E1 14.38초였다. 타이밍은 각 실행 한 번이며 E1 최초 점군 생성 시간은 별도다.
- 각 모델의 checkpoint, PLY, 렌더·GT 37쌍과 뷰 ID 매핑을 확인했다. 같은 장면의 dense-view teacher와 단일 seed를 사용한 연결 검증이다. RGB 조건 효과, 비등방성 효과, 독립 장면 재현성과 score-only drift 기여는 이번 비교에 포함되지 않았다. [비교 JSON](../runs/bonsai-B1-E1-e7lfa7ky/gpu-1negyayk/comparison.json)

## bonsai-E1-E2-_ztddng4 · 비등방성 r=2 준비

- `python -I -B -u scripts/run_bonsai_anisotropic_comparison.py --prepare-only` 실행. 같은 `bonsai`의 teacher 학습점 4,096개로 E1(r=1)과 E2(r=2)를 동일한 XYZ·log σ·고정 카메라 ray 조건, MLP 64·64, Adam 0.001, 3,000 steps, batch 256으로 학습했다. 학습에서 독립 최대 σ 등방성 교란으로 anchor를 만들고, 샘플링에서는 공통 랜덤 초기 후보의 anchor에서 ray를 한 번 계산했다. 입력 사진이나 teacher 렌더의 RGB는 사용하지 않았다.
- 공분산 trace가 수식상 두 방식 모두 3이었다. 10만 개 표준정규 표본에서 r=2의 trace는 3.00632였고 r=1은 항등 변환과 정확히 일치했다. r=2의 이론 분산 배율은 ray 방향 2, 수직 두 축 각각 0.5다.
- B1/E1 실험의 후보 4,096개, seed 및 8 학습 뷰와 37 평가 뷰를 재사용했다. E1/E2의 초기 점군을 준비해 공식 로더 검증과 비중복·유한성 확인을 완료했다. 유효 투영은 E1 5.83뷰, E2 6.26뷰였다. 16³ 공간 격자 점유는 E1 1,695셀, E2 1,502셀이었다.
- **두 NCSN의 CPU 학습과 초기 점군 생성 완료.** 후속 GPU 3DGS 학습, 37뷰 렌더링, PSNR·SSIM은 대기 중이다. 이전 E1은 ray 입력을 사용하지 않아 이번 통제 비교의 E1 점수로 재사용하지 않는다. 단일 seed 및 같은 장면 teacher의 연결 실험이다. [설정](../runs/bonsai-E1-E2-_ztddng4/config.json)

## bonsai-E1-E2-_ztddng4/gpu-re_o2g9l · 비등방성 r=2 렌더링 비교 완료

- 사용자 RTX A5000에서 `python -I -B -u scripts/run_bonsai_anisotropic_comparison.py --run-id bonsai-E1-E2-_ztddng4` 실행. 동일 8장 학습, 37장 평가, 780×520, seed 0, 초기 후보 4,096개, 1,000회 3DGS 최적화 및 잡음 공분산 trace를 적용했다. 두 NCSN 모두 고정 ray를 입력받았다.
- E1(r=1)은 평균 PSNR 12.13105 dB, SSIM 0.383006이었다. E2(r=2)는 평균 PSNR 12.15467 dB, SSIM 0.381921이었다. E2−E1 평균은 +0.02362 dB, −0.001085다. E2 우세 뷰는 PSNR 15/37, SSIM 17/37이었다. LPIPS는 미측정이다.
- 최종 Gaussian 수와 학습 시간은 E1 7,195개·17.38초, E2 7,407개·13.99초였다. 이는 개별 단일 실행이며 NCSN 훈련과 초기화는 별도다. 두 체크포인트, PLY와 렌더·원본 37쌍, 뷰별 매핑 및 평균 지표를 대조했다.
- 이번 동일 장면·단일 seed 조건에서 비등방성의 일관된 품질 향상을 확인하지 못했다. 3D 정답 위치 오차, 다중 seed 및 새 장면은 미평가다. [비교 결과](../runs/bonsai-E1-E2-_ztddng4/gpu-re_o2g9l/comparison.json)

## bonsai-E1-E2-b0-views-b6fanuh1 · 255뷰 초기화 준비

- 2026-11-20에 PyTorch 2.14.0+cu130과 NumPy 1.21.5로 `OPENBLAS_NUM_THREADS=1 python -I -B -u scripts/run_bonsai_anisotropic_comparison.py --match-b0-views --prepare-only`를 실행했다. B0와 동일한 학습 255장과 평가 37장, 780×520 크기, 카메라 파일 해시 및 seed 0을 확인했다. 후속 반복 수는 B0와 같은 1,000회다. 두 모델은 이전 8뷰 실험의 후보 4,096개와 범위를 공유하며, ray와 frustum 조건은 255개 학습 카메라로 계산했다.
- CPU score 모델 2개를 총 55.84초에 학습했다. E1/E2의 유한한 고유 초기점 4,096개씩과 체크포인트를 확인했다. 공식 COLMAP 로더에서 저장 초기점과 뷰 목록을 대조했다. 초기점당 평균 유효 투영은 E1 179.10뷰, E2 195.90뷰다. 이는 양의 깊이와 프레임 범위 검사 결과다. 8뷰 기준의 ray 배정은 저장값과 정확히 일치했다. 모의 GPU 실행에서 기존 B0 지표의 평가 뷰 매핑 및 차이 계산을 확인했다. [설정 및 초기 진단](../runs/bonsai-E1-E2-b0-views-b6fanuh1/config.json)
- 실제 `--run-id bonsai-E1-E2-b0-views-b6fanuh1` 실행은 Codex 셸의 CUDA 점검에서 코드 1로 종료됐다. GPU 3DGS 최적화, 렌더, PSNR·SSIM·LPIPS는 미실행이다. [ISS-001](ISSUES.md#iss-001--현재-셸의-nvidia-드라이버-통신-실패)

## 2026-11-20 · 255뷰 E1/E2 산출물 및 기존 렌더 영상 확인

- `runs/bonsai-E1-E2-b0-views-b6fanuh1`의 설정, 초기 점군 및 NCSN 체크포인트 2개를 확인했다. 설정상 E2는 E1보다 초기 점당 유효 투영 뷰가 많았고(195.90 대 179.10), 16³ 격자 점유 셀은 적었다(1,554 대 1,814). 유효 투영은 양의 깊이와 프레임 범위 기준이며, 가림이나 표면 정확도는 측정하지 않았다. 작업공간에 해당 실행의 `gpu-*` 및 `comparison.json`이 없어 255뷰 PSNR·SSIM은 미확인이다. [설정](../runs/bonsai-E1-E2-b0-views-b6fanuh1/config.json)
- 기존 실행 B0-bonsai-pilot-nk7zmog6과 bonsai-E1-E2-_ztddng4/gpu-re_o2g9l의 E2 미리보기는 `ffprobe`로 각각 H.264, 780×520, 5 fps, 37프레임, 7.4초임을 확인했다. `ffmpeg -v error -xerror -i <영상> -f null -`로 두 영상의 전체 디코딩이 통과했다. [255뷰 B0 영상](../runs/B0-bonsai-pilot-nk7zmog6/heldout-preview.mp4) · [8뷰 E2 영상](../runs/bonsai-E1-E2-_ztddng4/gpu-re_o2g9l/E2-anisotropic-r2/heldout-preview.mp4)

## 2026-11-21 · 8뷰 기존 실험의 CPU 재현 및 스모크

- `--prepare-only`로 `bonsai-B1-E1-r2xttbtq`와 `bonsai-E1-E2-la2v0vp_`를 새로 준비했다. 전자는 기존 좌표 체크포인트를 로드했고, 후자는 두 ray 모델을 3,000단계씩 다시 학습했다. B1·좌표 E1·ray r=1과 r=2의 각각 4,096점 및 ray가 저장 배열과 정확히 일치했다.
- `check_ncsn_refinement.py --legacy-preparations bonsai-B1-E1-r2xttbtq bonsai-E1-E2-la2v0vp_`에서 세 체크포인트의 순전파, 입력과 파라미터의 유한한 비영 gradient, (g=0,0.25,1)에서 두 공분산의 drift·확률항을 검사했다. 기존 GPU 저장 PNG 37쌍씩에서 B1 11.90043/0.371151, 좌표 E1 12.30163/0.384731, ray r=1 12.13105/0.383006, ray r=2 12.15467/0.381921의 PSNR·SSIM을 다시 계산했다. 기존 결과·설정·체크포인트·NPZ 39개 해시를 변경 전후 대조했다. [결과](../runs/NCSN-refinement-smoke-ch6zb0as/results.json)
- Python 3.10.12, PyTorch 2.14.0+cu130, NumPy 1.21.5, CPU 1스레드. 이번 셸의 GPU 진입 시도는 CUDA 가용성 확인에서 종료했다. 새 GPU 학습 및 렌더는 생성되지 않았다.

## bonsai-refinement-073tmril · Score-off 및 Adaptive 초기화 준비

- seed 0, 8 입력 / 37 평가 뷰, 초기 후보 4,096개. 세 legacy 체크포인트를 재사용했다. r=1 좌표·ray score-off 경로는 동일 배열과 수락률을 냈다. r=1/r=2 score-off의 평균 입력 투영 수는 4.202/4.685, score-on ray r=1/r=2는 5.834/6.260이었다. B1은 4.263이었다.
- (g=1-c)의 중앙값은 0.790, 범위는 0.122~0.996이었다. 전체 중앙 이동량은 r=1 1.933→1.730, r=2 2.035→1.793 world 단위였다. 상위 신뢰도 사분위는 1.690→1.297과 1.684→1.279였다. 이 수치는 입력 카메라와 후보 위치에 따른 이동 진단이다. [설정](../runs/bonsai-refinement-073tmril/config.json) · [결과](../runs/bonsai-refinement-073tmril/results.json)

## bonsai-teacher-source-8xee2abd · Teacher 출처 대조 초기화 준비

- 첫 SIFT 전역 매칭 시도는 공통 탐색 범위에 18점만 남아 훈련 전에 종료했다. 후속 실행은 알려진 포즈에서 양쪽 epipolar 거리를 2픽셀로 제한하고 양방향 ratio test를 적용했다. 필터 통과 915쌍, feature 재사용 제외 후 831점, 공통 범위 안 357점을 얻었다. 선택 357점의 두 입력 뷰 중 최대 재투영 오차 중앙값은 0.301픽셀이었다. [첫 시도 실패 기록](../runs/bonsai-teacher-source-u5mkxxg6/failure.json)
- 동일 후보/카메라/정규화 및 seed에서 dense 357점과 sparse 357점의 r=1·r=2 모델을 각각 학습했다. CPU 학습은 두 비율 합계 dense 14.89초, sparse 12.60초였다. 중심의 평균 입력 투영 뷰는 dense에서 6.449·6.818, sparse에서 5.144·5.606이었다. 포즈는 전체 COLMAP 등록을 공유한다. 투영 수와 재투영 잔차로 독립적인 표면 오차를 추정하지 않았다. [설정](../runs/bonsai-teacher-source-8xee2abd/config.json) · [결과](../runs/bonsai-teacher-source-8xee2abd/results.json)

## 2026-11-21 · 8뷰 RTX A5000 렌더링 결과

두 실행은 seed 0, bonsai 입력 8장·평가 37장, 780×520, 초기 가우시안 4,096개, 3DGS 1,000 iterations와 기본 density control을 사용했다. 두 GPU 설정에서 PyTorch 2.14.0+cu130 및 NumPy 1.21.5를 확인했다. 13개 군의 checkpoint와 최종 PLY, 군별 37개 렌더·GT 파일명 및 입력 뷰 매핑을 대조했다. 뷰별 JSON에서 다시 계산한 평균은 비교 JSON과 일치했다. LPIPS는 미측정이다.

### bonsai-refinement-073tmril/gpu-d09i4u9i · Score-off 및 Adaptive

| 비교군 | PSNR (dB) | SSIM | 최종 Gaussian | 학습 (s) | 최대 PyTorch 할당 (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| B1 랜덤 | 11.60016 | 0.367485 | 8,600 | 21.34 | 143.7 |
| E1 좌표 등방성 | 12.38154 | 0.384223 | 7,390 | 15.71 | 143.2 |
| E2 Ray 등방성 | 12.01518 | 0.379529 | 7,352 | 15.96 | 143.2 |
| E3 Ray 비등방성 | 12.21222 | 0.383851 | 7,337 | 15.83 | 142.2 |
| Score-off r=1 | 11.73647 | 0.370658 | 8,828 | 15.62 | 143.9 |
| Score-off r=2 | 11.84431 | 0.370743 | 8,362 | 16.41 | 144.2 |
| E4 Adaptive 등방성 | 11.98748 | 0.380609 | 7,492 | 15.94 | 143.7 |
| E5 Adaptive 비등방성 | 12.23067 | 0.385979 | 7,505 | 16.31 | 143.2 |

- Score-off도 B1보다 평균 PSNR이 +0.136 dB(r=1), +0.244 dB(r=2) 높았다. 같은 잡음과 제안 거부 규칙을 적용한 score-off와 비교하면 좌표 E1은 +0.645 dB/+0.01357 SSIM, Ray E2는 +0.279 dB/+0.00887, Ray E3는 +0.368 dB/+0.01311이었다. PSNR 우세 뷰는 각각 22/37, 25/37, 24/37이었다.
- E3−E2는 평균 +0.197 dB/+0.00432이며 비등방성의 우세 뷰는 PSNR 15/37, SSIM 18/37이었다. Adaptive의 차이(E4−E2)는 −0.028 dB/+0.00108, (E5−E3)는 +0.018 dB/+0.00213이었다. 이 실행 내에서 좌표 E1의 PSNR과 E5의 SSIM이 가장 높았다. [비교 결과](../runs/bonsai-refinement-073tmril/gpu-d09i4u9i/comparison.json)

### bonsai-teacher-source-8xee2abd/gpu-9eu9cluu · Teacher 출처 대조

| 타깃 출처 | PSNR (dB) | SSIM | 최종 Gaussian | 학습 (s) | 최대 PyTorch 할당 (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| B1 랜덤 | 11.65305 | 0.369402 | 8,633 | 17.73 | 143.7 |
| Dense r=1 | 12.64227 | 0.392581 | 7,421 | 14.92 | 140.2 |
| Dense r=2 | 12.79346 | 0.388544 | 7,587 | 14.56 | 139.7 |
| Sparse r=1 | 12.08132 | 0.379580 | 8,266 | 15.57 | 143.7 |
| Sparse r=2 | 12.29387 | 0.379540 | 7,959 | 15.35 | 143.7 |

- Dense−sparse는 r=1에서 +0.561 dB/+0.01300, r=2에서 +0.500 dB/+0.00900이었다. PSNR 우세 뷰는 각각 22/37, 25/37이었다. 8장 RGB 삼각측량 타깃을 사용한 두 군도 같은 실행의 B1 대비 각각 +0.428 dB/+0.01018, +0.641 dB/+0.01014였다.
- r=2−r=1 평균은 dense에서 +0.151 dB/−0.00404, sparse에서 +0.213 dB/−0.00004였다. 이 타깃 출처 대조는 양쪽 모두 357점 및 동일한 Known-pose 조건을 사용한다. Dense 3DGS 중심과 sparse 삼각측량점은 생성 방법도 다르므로 이 차이에는 훈련 타깃 출처의 효과가 함께 포함된다. [비교 결과](../runs/bonsai-teacher-source-8xee2abd/gpu-9eu9cluu/comparison.json)

두 실행의 B1 초기 PLY는 바이트 단위로 같았으며 측정값은 0.053 dB, 0.00192 SSIM 차이가 났다. 변동 원인은 확인하지 않았다. 이 값은 다른 군의 오차 범위를 추정하는 데 사용할 수 없으므로 방법 효과는 같은 실행 안에서 비교하고, 작은 Adaptive 차이의 안정성은 독립 반복으로 확인해야 한다. 두 파일럿에서 독립 표면 GT, 여러 seed, density control 비활성 조건은 평가하지 않았다.

## 2026-11-21 · B0-Sparse 및 Rendering-guided 준비·검증

- 새 8뷰 GPU 두 실험의 뷰별 PSNR·SSIM을 집계해 비교 JSON과 대조했다. Teacher 타깃은 둘 다 357점이지만 공통 16³ 격자 점유 셀은 dense 95개·sparse 203개, 최근접 이웃 거리 중앙값은 dense 0.06794·sparse 0.14642 월드 단위였다. 이 진단은 확보한 타깃의 공간 분포 차이를 보여준다. [감사 결과](../runs/bonsai-protocol-audit-dsv1kxgd/results.json)
- Known-pose B0의 컬러 점군 전달과 크기별 count-matched 분기를 11점·4,098점의 모의 COLMAP 결과 및 실제 3DGS 씬 로더에서 확인했다. 실제 COLMAP 실행은 실행 파일 부재로 종료했다. apt 패키지 다운로드도 이 셸의 소켓 제한에 걸렸다. [실패 기록](../runs/bonsai-sparse-colmap-hr6_mcpb/failure.json)
- 두 동결 체크포인트에서 detached prior의 해석적 gradient, 합산 gradient, 다른 파라미터의 gradient 보존, Adam 1회 step, 실제 중심 이동을 CPU 대리 손실로 검사했다. 기존 초기 중심과 보관 GPU 렌더 재채점 검사도 통과했다. [CPU 검사](../runs/NCSN-refinement-smoke-zkwdqjb_/results.json) · [GPU 준비 설정](../runs/bonsai-render-guided-g0fu_7ct/config.json)
- Uniform/Shuffle Gate를 포함한 12개 군을 CPU에서 준비했다. 첫 σ=0.20에서 기본 r=1의 상자·상자 안 frustum 거부는 10.88%·4.43%, 기본 r=2는 9.62%·3.20%였다. 제안 drift와 노이즈의 평균 norm 및 신뢰도 사분위별 이동도 저장했다. [준비 결과](../runs/bonsai-refinement-8b_5575h/results.json)
- 독립 GT 기하 평가 도구를 합성 XYZ 사례에서 확인했다. 실제 bonsai 독립 표면과 새 GPU 렌더링은 평가하지 않았다.

## 2026-11-21 · Rendering-guided GPU 파일럿

실행 ID는 `bonsai-render-guided-g0fu_7ct/gpu-t6m7vbte`다. RTX A5000, bonsai 학습 8뷰·평가 37뷰, seed 0, 초기 4,096점, 1,000 iterations 및 기본 densification을 사용했다. 각 guided 군과 대응 기준군은 같은 초기 PLY를 읽었다. 5개 군의 checkpoint·최종 PLY, 37개 렌더·GT, 뷰별 지표와 평균값을 대조했다. LPIPS는 미측정이다.

| 군 | PSNR (dB) | SSIM | 최종 Gaussian | 학습 (s) |
| --- | ---: | ---: | ---: | ---: |
| B1 랜덤 | 11.66741 | 0.366394 | 8,596 | 17.50 |
| E2 Ray 등방성 | 11.76425 | 0.379432 | 7,245 | 14.80 |
| Guided r=1 | 12.07292 | 0.384005 | 7,126 | 15.08 |
| E3 Ray 비등방성 | 12.39432 | 0.385571 | 7,439 | 14.78 |
| Guided r=2 | 12.11211 | 0.380292 | 7,413 | 15.02 |

- 대응 prior-off 대비 r=1은 PSNR +0.30867 dB, SSIM +0.004573이었다. PSNR 및 SSIM 우세 뷰는 26/37, 24/37이었다. r=2는 평균 PSNR −0.28221 dB, SSIM −0.005279였고 우세 뷰는 20/37, 19/37이었다. r=2에서는 우세 뷰 수와 평균 개선 방향이 달랐다. [비교 JSON](../runs/bonsai-render-guided-g0fu_7ct/gpu-t6m7vbte/comparison.json)
- 각 guided 군에서 10~500 step의 50개 prior 로그를 확인했다. 기록된 값은 모두 유한했다. step별 평균 prior gradient norm / 평균 렌더 gradient norm 비의 중앙값은 r=1 0.267, r=2 0.239였다. step별 평균 Adam 실제 위치 이동의 중앙값은 0.000324·0.000310 월드 단위였다. 두 하강 방향이 반대인 행 비율의 중앙값은 52.9%·53.8%였다. 두 군 모두 prior가 위치 gradient에 포함됐고, 이 비율만으로 렌더 품질 차이의 원인을 특정할 수 없다. [r=1 로그](../runs/bonsai-render-guided-g0fu_7ct/gpu-t6m7vbte/guided-r1/position_prior.jsonl) · [r=2 로그](../runs/bonsai-render-guided-g0fu_7ct/gpu-t6m7vbte/guided-r2/position_prior.jsonl)

## 2026-11-22 · 보관 Guided 평가 재분석

실행 ID는 r=2 `bonsai-guided-analysis-7s0aeyc5`, r=1 `bonsai-guided-analysis-dlovjkmr`다. 새 3DGS 학습 없이 기존 37뷰 RGB를 카메라 이름으로 연결해 양쪽 GT 픽셀 일치를 확인했다. 기존 Guided 5군과 Score-off·Adaptive 8군의 PLY 행 수와 PNG 기반 per-view PSNR·SSIM을 동일한 CPU 지표 함수로 재계산해 보관 JSON 및 연구 요약 수치와 대조했다. LPIPS와 GT 전경 마스크는 확인되지 않았다. [재채점 및 초기 제안 감사](../runs/bonsai-guided-analysis-7s0aeyc5/archive_audit.json)

| prior 추가 효과 | 평균 ΔPSNR | 중앙 ΔPSNR | 5번째 백분위 ΔPSNR | ΔSSIM 평균 | PSNR 개선 |
| --- | ---: | ---: | ---: | ---: | ---: |
| r=1 | +0.30867 | +0.15236 | −1.30217 | +0.004573 | 26/37 |
| r=2 | −0.28221 | +0.02729 | −3.04592 | −0.005279 | 20/37 |

r=2에서 절대 PSNR의 10번째 백분위는 9.514→8.659 dB, 최저 PSNR은 6.000→6.023 dB였다. 가장 큰 하락의 뷰 DSCF5653는 11.820→6.638 dB였고 96.0% 픽셀에서 RGB 평균 절대 오차가 증가했다. 이 뷰에서 밝기 지표 Y′의 평균은 GT 0.194, 초기화만 0.372, Guided 0.619였고 표준편차는 0.169, 0.144, 0.081이었다. 오차 지도에서 화분과 주변 배경 모두 오차가 커졌다. 최고 개선은 DSCF5829의 +1.757 dB, 평균 변화에 가장 가까운 뷰는 DSCF5837의 −0.252 dB, 0에 가장 가까운 뷰는 DSCF5661의 +0.022 dB였다. [r=2 CSV](../runs/bonsai-guided-analysis-7s0aeyc5/per_view.csv) · [최악 뷰](../runs/bonsai-guided-analysis-7s0aeyc5/worst/comparison.png) · [r=1 요약](../runs/bonsai-guided-analysis-dlovjkmr/summary.json)

보관 학습 로그에서 step별 음수 cosine 비율의 중앙값은 r=1 52.9%, r=2 53.8%였다. step별 평균 실제 Adam 이동의 중앙값은 r=1 0.000324, r=2 0.000310 월드 단위였다. 별도로 동결 체크포인트를 각 군의 초기 4,096점에 CPU에서 평가했다. 학습 시작 전 한 번의 prior 제안에서 r=2의 Ray 평행·수직 이동 성분 중앙값은 0.03494·0.02361 월드 단위였고 r=1은 0.02735·0.03628이었다. 클립 전 전체 norm 중앙값은 r=1 0.04958, r=2 0.04665이고 클립 상한을 넘은 제안은 각각 0행, 5행이었다. 이 제안 검사는 학습 과정의 분포를 측정하지 않는다. 초기화 Langevin의 첫 σ=0.20에서 저장된 총 제안 거부율은 r=1 15.31%, r=2 12.82%였다. 현재 관측으로 방향 충돌 또는 길이 초과가 최악 뷰 하락을 일으켰는지 판단할 수 없다. [초기 제안 감사](../runs/bonsai-guided-analysis-7s0aeyc5/archive_audit.json)

## 2026-11-22 · 8뷰 B0 준비와 계측 스모크

- `bonsai-sparse-colmap-iflcpnt5`에서 `--train-only-sfm`이 COLMAP 바이너리를 찾지 못해 종료했다. 실제 mapper의 등록 성공률은 미측정이다. [실패 JSON](../runs/bonsai-sparse-colmap-iflcpnt5/failure.json)
- `bonsai-sparse-colmap-v0a4qti7`은 8장의 RGB와 전체 장면 등록 포즈로 중복 제거 전 915쌍, 제거 후 컬러 831점을 만들었다. 점별 두 투영 오차의 최대값을 모은 중앙값은 0.195 px이고 삼각측량과 점군 저장은 4.73초였다. 공식 씬 로더로 XYZ·RGB 및 8/37뷰를 확인했다. Natural 군은 B0 831점 및 다른 군 4,096점, matched 군은 모두 831점이다. r=1/r=2 Guided 각 대응군의 초기 PLY가 동일하고 선택된 고정 Ray 행이 초기점과 맞음을 검사했다. GPU 학습 시간, 메모리, 최종 Gaussian 개수, 기준선 지표는 미측정이다. [준비 설정](../runs/bonsai-sparse-colmap-v0a4qti7/config.json)
- CPU 스모크에서 두 동결 체크포인트의 detached prior, 합산 gradient, 다른 파라미터의 gradient, Adam 1회 step, per-row 방향 ±1 및 near-zero 제외, Ray 성분, 저장 배열의 XYZ 차이를 검증했다. 기존 초기화 재현성과 기존 GPU 렌더 재채점도 통과했다. `bonsai-render-guided-oxj3ofhs`의 준비 및 checkpoint 해시 검사도 통과했다. CUDA가 보이지 않아 새 30-step 렌더 계측은 학습 시작 전에 종료됐다. [최종 스모크](../runs/NCSN-refinement-smoke-vlnbqrz2/results.json) · [Legacy 포함 스모크](../runs/NCSN-refinement-smoke-pjsn8j9b/results.json)

## 2026-11-23 · NCSN 위치 Prior 적용 시점

- `bonsai-prior-analysis-201y5e59`에서 보관 실행의 두 50-step 로그가 설정과 정확히 일치함을 확인했다. 첫 density 호출은 600으로, 기존 적용은 호출 전에 종료했다. 각 r의 첫 변화 시점과 clone·split·prune 수는 보관 로그에서 확인할 수 없다. [감사 JSON](../runs/bonsai-prior-analysis-201y5e59/1-gpu-t6m7vbte/archive_schedule_audit.json) · [결과표 및 해석](PRIOR_SCHEDULE.md)
- `bonsai-prior-schedule-07avgr4m`에서 기본 8개 군을 준비했다. 기존 NCSN·초기 PLY·Ray 해시와 8/37 카메라 분할을 확인했다. A0/A1/A2/A3의 계획 적용 횟수는 0/5/20/59회다. [실행 계획](../runs/bonsai-prior-schedule-07avgr4m/plan.json)
- CPU `NCSN-refinement-smoke-i_dvaz6k`는 시작·종료 경계, 밀도 호출과 같은 iteration에서의 Prior 차단, 렌더 대리 손실과 Prior의 gradient, 동일 Adam step, 변위·Ray 성분·gradient 비율, 보관 PLY/렌더의 수치 재계산을 통과했다. 실사용 rasterizer 계측 및 1,000-iteration 새 렌더 결과는 CUDA 미검출로 미실행이다. [CPU 결과](../runs/NCSN-refinement-smoke-i_dvaz6k/results.json) · [GPU 재현 경로](../README.md#ncsn-위치-prior-적용-시점-ablation)


## 2026-11-23 · 최종 RTX A5000 검증 완료

자연 초기화 및 831점 통제의 Known-pose Sparse 비교와 r=1/r=2의 A0~A3 1,000-iteration 비교를 완료했다. B0 PSNR은 자연 14.912 dB, 통제 14.865 dB로 각 NCSN보다 높았다. A1은 A0 대비 r=1 +0.518 dB, r=2 +0.106 dB로 이번 seed에서 평균 PSNR이 가장 높았다. r=2 A3는 DSCF5653을 6.839→12.943 dB로 회복했으나 전체 평균은 −0.071 dB였다. 첫 실제 topology 변화는 전 조건에서 iteration 600에 관측됐다. seed 1·2, 색상 통제 및 독립 기하 GT는 미실행이다. [최종 보고서](FINAL_BONSAI_VALIDATION.md) · [GPU 산출물 출처](../runs/bonsai-final-report-szyjfok3/sources.json)

## 2026-11-23 · Gradient Agreement 구현 및 CPU 검증

G0~G3의 기본 계획은 `bonsai-prior-schedule-qwb20xh5`다. `NCSN-refinement-smoke-j2ovzh0z`에서 부호, zero-norm 및 hard/soft 가중치, Adam moment를 검증했다. 보관 A1 NPZ replay는 당시 gradient의 가중치만 재계산했다. [계획](../runs/bonsai-prior-schedule-qwb20xh5/plan.json) · [실험 보고서](GRADIENT_AGREEMENT.md)

RTX A5000에서 `bonsai-prior-schedule-qwb20xh5/gpu-pmw2ijzc`의 r=2 G0~G3 30 iterations를 완료했다. 활성 step 10·20의 Priors와 가중치가 독립 계산과 일치했다. [GPU 결과](../runs/bonsai-prior-schedule-qwb20xh5/gpu-pmw2ijzc/comparison.json)

## 2026-11-23 · Bonsai Gradient Agreement GPU 검증 완료

`bonsai-prior-schedule-qwb20xh5/gpu-1iz34_aq`에서 r=1·r=2 각각 G0~G3의 1,000-iteration RTX A5000 실행을 완료했다. 원래 Prior(G1) 대비 Hard/Soft의 평균 ΔPSNR은 r=1 +0.765/+0.378 dB, r=2 −0.235/−0.347 dB였다. r=2 DSCF5653은 G1 13.117 dB에서 Hard 5.790, Soft 7.390 dB로 하락했다. r=1의 새 G1–G0 차이는 −0.332 dB로 보관 A1–A0의 +0.518 dB와 부호가 달랐다. 원인과 seed 간 일반화는 미검증이다. [결과와 해석](GRADIENT_AGREEMENT.md) · [GPU 결과](../runs/bonsai-prior-schedule-qwb20xh5/gpu-1iz34_aq/comparison.json)


## 2026-11-23 · bonsai-teacher-ablation-fbigss7q

보관 GPU A/B/C의 111쌍을 재채점했다. 원본 RGB와 포즈, 초기 PLY, GT와 뷰별 평가 점수, train.py 인자 및 소스 해시를 대조했다. 세 seed의 A~E CPU 초기화와 seed 0의 보관 A/B/C 좌표·수락 마스크 재현에 성공했다. 새 GPU 학습은 미실행이다. [감사 JSON](../runs/bonsai-teacher-ablation-fbigss7q/archive_audit.json) · [CPU 결과](../runs/bonsai-teacher-ablation-fbigss7q/results.json)


## 2026-11-23 · bonsai-sfm-ncsn-dense-7ny1ejz2

255/37뷰, 동일 SfM 206,613점 및 RGB, λ=0.25 초기 위치와 1,000회 continuation 체크포인트를 CPU에서 검증했다. 현재 셸은 CUDA 미검출이며 GPU 결과는 미측정이다. [설정](../runs/bonsai-sfm-ncsn-dense-7ny1ejz2/config.json) · [CPU 결과](../runs/bonsai-sfm-ncsn-dense-7ny1ejz2/results.json)


## 최종 통합 CPU 실행 · ncsn-final-summary-5fc9e5n_

Dense λ별 좌표와 Kitchen 875점의 동일 초기화·좌표계, 3개 공급원 DSM 코드 스모크를 검증했다. GPU 지표는 별도 실행에 저장된다. [CPU 통합 보고서](../runs/ncsn-final-summary-5fc9e5n_/REPORT.md)


## 최종 세 실험 · RTX A5000 검증 완료

세 실험을 GPU에서 완료했다. 전체 측정과 연구 질문별 해석을 통합 문서에 기록했다. [기말 통합 분석](FINAL_NCSN_SUITE.md) · [통합 실행](../runs/ncsn-final-summary-g6onwhjq/REPORT.md)

## 2026-11-23 · cpu-03 NCSN 후속 진단

보관 실험에서 계산한 DSM, 위치 이동과 ray 성분, 렌더 PSNR 및 gradient 진단을 이관했다. [cpu-03 지표](../ncsn-diagnosis/cpu-03/metrics.json) · [재현 명령](../ncsn-diagnosis/REPRODUCE.md)

이관한 스크립트를 프로젝트 루트에서 새 임시 출력 경로로 실행했다. metrics.json과 NPZ 6개는 보관된 cpu-03과 바이트 단위로 일치했다.

## 2026-11-23 · bonsai-track-refinement-cpu-03

입력 8뷰 및 렌더 평가 37뷰를 제외한 추가 관측으로 A/B 참조를 만들었다. 적격 185/831점에서 행별 평균 교차 개선의 중앙값은 +0.1977 px였고 133점에 보정량을 적용했다. 세 렌더 비교군의 CPU preflight를 완료했다. 사용자 RTX A5000 실행 전이며 새 PSNR·SSIM은 미측정이다. [CPU 결과](../runs/bonsai-track-refinement-cpu-03/results.json) · [렌더 준비](../runs/bonsai-track-render-prep-seed0/prepared.json) · [상세 보고](SPARSE_GEOMETRY_REFINEMENT_REPORT.md)

## 2026-11-23 · bonsai-track-render-gpu-seed0

사용자 RTX A5000에서 A 원본/B 참조/C 점별 길이 일치 무작위의 최종 PSNR은 14.5643/14.7298/14.5096 dB, SSIM은 0.45435/0.45819/0.45015였다. 참조군은 반복 기준을 통과했으며 원본 대비 20/37뷰에서 하락했다. seed 1·2는 입력 준비 완료 및 GPU 실행 대기다. [실행 지표](../runs/bonsai-track-render-gpu-seed0/results.json) · [보고서](SPARSE_GEOMETRY_REFINEMENT_REPORT.md)

## 동일 트랙 참조 보정 GPU 반복 · seed 1·2

seed 1 재실행과 seed 2를 완료했다. 참조−원본 PSNR은 +0.3905 / −0.1522 dB, 참조−길이 일치 무작위는 +0.0423 / −0.0122 dB였다. [seed 1](../runs/bonsai-track-render-gpu-seed1-retry1/results.json) · [seed 2](../runs/bonsai-track-render-gpu-seed2/results.json) · [세 seed 비교](SPARSE_GEOMETRY_REFINEMENT_REPORT.md)

## NCSN densification · guided-densification-cpu-02

보관 1,000회 Bonsai state를 CPU 검증에만 사용했다. 신규 후보 256개, 중복률 0%, 점별 이동 길이 편차 최대 2.07×10⁻⁷ 월드 단위, Adam 업데이트 확인. 공통 600회 GPU 파일럿은 미실행. [결과](NCSN_GUIDED_DENSIFICATION_REPORT.md)

## guided-densification-gpu-seed0-retry-20261123-181617-98603

RTX A5000에서 공통 600회에서 분기한 기본·중간점·NCSN·무작위 네 군을 완료했다. 최종 PSNR은 14.8267/14.0807/14.0611/14.4360 dB였다. 후보 256개와 점별 길이 일치를 검증했다. 반복 기준 미충족으로 seed 1·2를 실행하지 않았다. [실측](../runs/guided-densification-gpu-seed0-retry-20261123-181617-98603/results.json) · [보고서](NCSN_GUIDED_DENSIFICATION_REPORT.md)

## midpoint-opacity-gpu-seed0

공통 600회 상태의 기본/중간점/alpha 상한 비교를 완료했다. 최종 PSNR 15.0441/13.9506/14.6094 dB. alpha 상한은 삽입 직후 손실을 낮추고 신규 원래 행 생존을 92→108개로 늘렸다. 기본군보다 최종 PSNR은 0.4348 dB 낮았다. [실측](../runs/midpoint-opacity-gpu-seed0/results.json)

## midpoint-scale-gpu-seed0

기본/alpha 상한/alpha 상한과 scale 절반을 1,000회까지 비교했다. PSNR은 14.7110/14.6668/14.4824 dB였다. scale 절반은 alpha 상한군을 개선하지 못했다. [실측](../runs/midpoint-scale-gpu-seed0/results.json)

## midpoint-view-count-cpu-01

Bonsai 8/32뷰 프로토콜을 준비했다. 같은 초기 831점과 평가 37뷰, 공통 scene extent를 확인했고 기존 8뷰 체크포인트의 중간점 후보 256개를 재현했다. 32뷰 GPU 결과는 미실행이다. [CPU 확인](../runs/midpoint-view-count-cpu-01/cpu_check.json)

## midpoint-view-count-gpu-seed0

8·32뷰의 기본/중간점 네 군을 완료했다. 중간점−기본 PSNR은 8뷰 −0.3242 dB, 32뷰 +0.1686 dB이며 두 차이의 변화는 +0.4928 dB다. [GPU 지표](../runs/midpoint-view-count-gpu-seed0/results.json) · [보고서](NCSN_GUIDED_DENSIFICATION_REPORT.md)

## source-only-refinement-cpu-01 · source-only-regression-cpu-01

Bonsai·Counter·Room의 동일 트랙 참조 구축 뒤 장면 보류 회귀를 실행했다. 국소 회귀의 무보정 대비 RMSE 개선은 −167.94%/−117.27%/−12.81%였다. Conditional NCSN과 타깃 GPU 평가는 미실행이다. [실험 보고](SOURCE_ONLY_NCSN_REFINEMENT.md)

## FNVAL-20261123 · 최종 NCSN 통제 GPU 실행 준비

- **감사 및 CPU 검증 완료.** 보관 핵심 32행의 checkpoint·설정·시작 및 최종 PLY를 확인했다. 보관 뷰별 평균을 다시 집계하고 각 모델의 첫·중앙·마지막 뷰를 재채점했다. Kitchen 원본 875점과 8/35 분할, 두 NCSN 체크포인트와 seed 0의 On/Off 행별 재현을 확인했다. 이 CPU 셸에는 CUDA가 없다. [보관 감사](../runs/final_ncsn_validation_20261123/audit/REPORT.md) · [CPU 준비와 환경](../runs/final_ncsn_validation_20261123/audit/)
- **FNVAL-20261123-E1.** Raw Score-on과 길이 일치 random 초기 위치 준비 완료. 두 모델의 8-view 손실·gradient 및 α별 변화는 사용자 CUDA 실행 대기다. [E1](../runs/final_ncsn_validation_20261123/E1_gradient_alignment/REPORT.md)
- **FNVAL-20261123-E2.** 두 모델의 seed 0·1·2에서 원래의 이동 행 874개를 유지했고 길이 최대 오차 1.52×10⁻⁶을 확인했다. 24개 신규 3DGS 학습은 미실행이다. [E2](../runs/final_ncsn_validation_20261123/E2_matched_random/REPORT.md)
- **FNVAL-20261123-E3.** 같은 831점·RGB, 37개 평가 카메라, 8 ⊂ 32 ⊂ 128 ⊂ 255 학습 분할 및 같은 seed의 B 초기화를 확인했다. 24개 신규 3DGS 학습은 미실행이다. [E3](../runs/final_ncsn_validation_20261123/E3_view_count/REPORT.md)
- [GPU 명령](../runs/final_ncsn_validation_20261123/REPRODUCE.md) · [통합 CSV](../runs/final_ncsn_validation_20261123/FINAL_RESULTS.csv) · [논문 형식 보고서](../runs/final_ncsn_validation_20261123/FINAL_REPORT.md)

## FNVAL-20261123 · 최종 GPU 실행과 검증 완료

RTX A5000에서 E1 두 모델과 E2/E3 각 24조건을 완료했다. GPU 단계는 1,809초였다. 완료 포인터 49개, 프로토콜 지문, seed별 PSNR·SSIM과 뷰별 평균, 중간 평가 및 그림을 확인했다. 실행기의 재채점은 최종 PNG 1,728쌍과 평가 카메라·속성·체크포인트를 대조했다. [GPU 로그·환경](../runs/final_ncsn_validation_20261123/audit/gpu_m1wqbbc3/) · [통합 결과](../runs/final_ncsn_validation_20261123/FINAL_RESULTS.csv)

- **FNVAL-20261123-E1.** 평균 cosine은 단일 −0.019, 다중 +0.034였다. α=.1과 1에서 두 모델 모두 입력 8뷰의 평균 손실이 증가했고, 같은 길이의 Random은 감소했다. [E1 결과](../runs/final_ncsn_validation_20261123/E1_gradient_alignment/REPORT.md)
- **FNVAL-20261123-E2.** Score-on−Random은 단일 +0.608 ± 0.218 dB, 다중 +0.142 ± 0.124 dB였다. 모두 3/3 seed에서 양수이며 단일 모델만 사전 기준 전체를 통과했다. [E2 결과](../runs/final_ncsn_validation_20261123/E2_matched_random/REPORT.md)
- **FNVAL-20261123-E3.** 8/32/128/255뷰의 평균 ΔPSNR은 +0.281/−0.034/−0.053/+0.062 dB였다. [E3 결과](../runs/final_ncsn_validation_20261123/E3_view_count/REPORT.md)

## outdoor_ncsn_transfer_20261123 · 실외 미학습 장면 CPU 준비

Garden·Bicycle·Stump의 8뷰 known-pose SIFT 원본과 동결 Bonsai NCSN λ=.25의 seed 0·1·2 초기화를 준비했다. 학습·평가 사진의 중복과 해상도, 로드한 SfM XYZ·RGB를 검사했다. 보관 포즈를 사용했고 전체 장면 점군은 추출하지 않았다. 18개 3DGS 학습은 사용자 GPU 실행 대기다. [분할](../runs/outdoor_ncsn_transfer_20261123/config.json) · [CPU 로그](../runs/outdoor_ncsn_transfer_20261123/prepare.log)

## tandt_ncsn_training_expansion_20261123 · NerfBaselines 자료 준비와 통제 B CPU 학습

입력 21개 압축의 장면·카메라·이미지와 8뷰 SfM을 확인했다. Training 7장면의 teacher 로더가 지정된 훈련/홀드아웃 카메라를 읽음을 확인했다. Intermediate·Advanced 14장면과 Mip-NeRF 360 3장면은 평가 전용으로 고정했다. 기존 3소스 B를 3,000회 CPU 학습했으며 source validation DSM은 3.00903→2.84407이었다. Family에서 세 seed의 B 좌표 추론을 확인했다. 새 GPU teacher 7개, C 학습과 153개 A/B/C GPU 조건의 렌더 결과는 미실행이다. [확인 상태](../runs/tandt_ncsn_training_expansion_20261123/STATUS.json) · [실행](../runs/tandt_ncsn_training_expansion_20261123/REPRODUCE.md)

## 2026-11-24 · Tanks and Temples 확장 NCSN C 체크포인트 확인

`tandt_ncsn_training_expansion_20261123`의 7개 teacher와 10소스 C 3,000-step 학습을 확인했다. A/B/C 평가 성공 포인터는 48/153개다. 전체 seed 및 장면 확인과 최종 집계는 평가 재개 후 수행한다. [모델과 로그](../runs/tandt_ncsn_training_expansion_20261123/models/)

48개 완료 arm에서 16개 A/B/C 쌍의 최종 PSNR·SSIM을 집계했다. 완결 5장면 중 C−A의 PSNR은 1장면에서 양수, C−B는 4장면에서 양수였다. Horse seed 0의 SSIM 독립 재채점 오류를 해결하고 해당 비교군의 평가 파일 재검증을 통과했다. 최종 판단은 153조건의 GPU 평가가 끝날 때까지 보류한다. [중간 정량표](../runs/tandt_ncsn_training_expansion_20261123/interim_per_scene.csv) · [검증 로그](../runs/tandt_ncsn_training_expansion_20261123/interim_recovery_audit.log)

## CO3Dv2 toybus · 공식 few-view dev 메타데이터 검사

공식 체크섬이 일치한 `toybus_000.zip`에서 train 207시퀀스와 dev 평가 27시퀀스를 확인했다. Train 시퀀스는 val·test와 겹치지 않으며, 공식 val과 test는 동일한 27시퀀스를 공유한다. 현재 준비 코드는 27시퀀스를 평가 후보로 두고 별도 검증 시퀀스를 train 후보에서 분리한다. 카메라·마스크가 기록된 프레임 수의 사전 조건을 207/27 시퀀스 모두 통과했다. 실제 이미지, SIFT 점 수 및 학습은 두 이미지 ZIP을 확보한 뒤 검증한다.

## 2026-11-24 · `co3dv2_toybus_transfer` 실물 CPU 준비

ZIP 000–002의 공식 SHA-256을 확인했다. 학습 16, 검증 4, 평가 8개 시퀀스의 등록 카메라, RGB·마스크, 초기 XYZ·RGB를 검증했다. 평가용 초기점은 32–440개이며 객체당 입력 8뷰와 홀드아웃 40–41뷰는 겹치지 않는다. 총 37개 후보를 프레임 전경 또는 삼각측량 품질 문제로 제외했다. GPU 학습과 평가 48개 조건은 미실행이다. [준비 로그](../runs/co3dv2_toybus_transfer/prepare_real_retry.log) · [감사](../runs/co3dv2_toybus_transfer/prepare_audit.json)

## 2026-11-24 · `co3dv2_toybus_transfer` GPU 평가 완료

평가 8개 객체 × seed 0·1·2 × A/B 48조건을 확인했다. 978개 뷰-시드 쌍에서 객체·seed 평균을 다시 계산하고 144장 렌더를 재채점했다. 객체 균등 평균에서 전경 PSNR은 A 18.7218, B 18.7103 dB였고 전경 SSIM은 A 0.65344, B 0.65173이었다. B−A 전경 PSNR은 −0.0116 ± 0.1197 dB(객체 간 표본 SD)이며 3/8 객체에서 양수였다. 전체 프레임 B−A는 PSNR −0.0066 dB, SSIM +0.00076이었다. 이번 A/B 비교는 확률적 보정 전체의 효과를 측정한다. [객체별](../runs/co3dv2_toybus_transfer/per_object.csv) · [완료 감사](../runs/co3dv2_toybus_transfer/completion_audit.json)

## 2026-11-24 · `co3dv2_toybus_shape_prior_cpu_20261124`

15개 source와 3개 개발 검증 시퀀스로 6뷰 위치 제안 파일럿을 완료했다. 무작위/voxel/템플릿의 미관측 참조 recall은 3.99/5.86/4.36%, 추가점 precision은 15.97/37.76/41.75%였다. 27개 추가 조건의 점 수와 최소 거리, 두 지표를 독립 거리 계산으로 재검증했다. 렌더 실측은 대기다. [결과 및 실행](../runs/co3dv2_toybus_shape_prior_cpu_20261124/REPORT.md)

## 2026-11-24 · `co3dv2_toybus_shape_prior_gpu_20261124`

3개 개발 시퀀스에서 600회 공통 상태의 A/R/V/T 총 12개 조건을 검증했다. 객체 균등 평균의 전경 PSNR은 16.6837/16.9015/17.0106/16.9082 dB다. V−R은 +0.1091 dB(2/3 객체 양수), SSIM −0.00231이며 T−R은 +0.0068 dB였다. [객체별 결과](../runs/co3dv2_toybus_shape_prior_gpu_20261124/per_object.csv) · [완료 감사](../runs/co3dv2_toybus_shape_prior_gpu_20261124/completion_audit.json)

## 2026-11-24 · `co3dv2_toybus_shape_score_cpu_20261124`

V/C/N/D의 미관측 참조 recall은 각각 5.86/5.57/5.66/5.53%, 추가점 precision은 37.76/31.77/33.25/31.42%다. 3개 개발 시퀀스의 36조건을 독립 거리 계산으로 검증했다. 렌더 15조건은 준비 완료, GPU 미실행이다. [결과](../runs/co3dv2_toybus_shape_score_cpu_20261124/REPORT.md)


## 2026-11-24 · `co3dv2_toybus_shape_score_gpu_20261124`

RTX A5000에서 세 개발 시퀀스 × A/V/C/N/D의 15개 최종 모델을 완료했다. 각 arm의 58개 held-out view metric 키와 카메라 순서, 완료 포인터, PLY 및 렌더 수를 확인했다. 독립 재채점 45쌍의 PSNR·SSIM은 저장값과 정확히 일치했다. 객체 균등 평균 A/V/C/N/D 순서의 PSNR은 16.966/17.094/17.016/16.978/17.185 dB, SSIM은 .52100/.51313/.50746/.51115/.51370이다. N−C −.039 dB, N−V −.116 dB, N−D −.207 dB였다. seed 하나, 세 객체 파일럿이며 표면 GT는 없다. [보고서](../runs/co3dv2_toybus_shape_score_gpu_20261124/REPORT.md) · [감사](../runs/co3dv2_toybus_shape_score_gpu_20261124/completion_audit.json)

## 2026-11-24 · `co3dv2_toybus_followup_123/E1_cpu`

원래 복셀 후보 128개의 배열 일치 및 N/D 길이 일치를 검증했다. 후보 27개 조건에서 N−V의 미관측 참조 recall/추가점 precision은 +0.100/+1.563%p, N−D는 +0.136/+0.521%p였다. GPU 12조건은 입력 준비 완료, 실행 대기다. [보고서](../runs/co3dv2_toybus_followup_123/REPORT.md)

## 2026-11-24 · `co3dv2_toybus_followup_123/E1_score_audit`

보관 모델의 개발 3객체×4σ 노이즈 예측과 45개 후보 배치 조건을 CPU에서 평가했다. 원래 E1 NCSN 좌표를 재현했다. 미관측 참조에서는 σ=.12만 0 예측보다 평균 MSE가 낮았다. 올바른 SfM 조건과 다른 객체 조건의 recall/precision 차이는 +0.007/+0.217%p였다. [진단](../runs/co3dv2_toybus_followup_123/E1_score_audit/REPORT.md)

## 2026-11-24 · `co3dv2_toybus_score_continuation`

1,200회 학습 상태를 재현하여 3,000/6,000/12,000회를 저장했다. CPU 노이즈 480행, 배치 216행과 300회 간격 손실 40행을 확인했다. 미관측 커버리지 및 precision의 조건 차이를 함께 사용해 6,000회를 선정했다. GPU 15조건 입력 검증 완료, 렌더 미실행이다. [보고서](../runs/co3dv2_toybus_score_continuation/REPORT.md) · [감사](../runs/co3dv2_toybus_score_continuation/completion_audit.json)

이후 GPU 15조건을 완료했다. 6,000회−1,200회 평균 전경 PSNR은 −0.145 dB(0/3 개선)였고, 6,000회−길이 일치 무작위는 +0.071 dB(2/3 개선)였다. [GPU 감사](../runs/co3dv2_toybus_score_continuation/gpu/completion_audit.json)

## 2026-11-24 · `co3dv2_toybus_training_expansion_audit`

188개 추가 학습 후보 전수 검사를 완료했다. 91개 통과, 63개 참조 마스크 전경 부족, 34개 6뷰 SfM 실패였다. 기존 학습 15개와 합쳐 106개가 6뷰 기준 후보다. 공식 개발 및 평가 분할과 시퀀스 ID 분리를 확인했다. [보고서](../runs/co3dv2_toybus_training_expansion_audit/REPORT.md)

## 2026-11-24 · `co3dv2_toybus_nested_views_1200`

공통 105개 시퀀스에서 중첩 6·12·24뷰 입력과 1,200 step 모델 세 개를 완료했다. 고정 6뷰 조건으로 개발 객체 세 개에서 노이즈 288행과 후보 배치 144행을 측정했다. 24뷰 학습은 6뷰보다 미관측 참조 커버리지 +0.057%p 및 미관측 신규점 precision −0.087%p였다. GPU 24조건은 준비 완료, 렌더 미실행이다. [보고서](../runs/co3dv2_toybus_nested_views_1200/REPORT.md)

## `co3dv2_toybus_view_sweep` 완료

GPU 학습 12개 체크포인트와 96개 렌더 조건을 확인했다. 모든 군은 복원에 같은 6뷰를 쓰고 홀드아웃 58뷰로 평가했다. 6뷰·6,000 step의 전경 PSNR이 17.394 dB로 가장 높았다. 같은 실행 기준 기본 3DGS 대비 +0.569 dB, 복셀 대비 +0.079 dB, 길이 일치 무작위 대비 +0.283 dB였다. 24뷰·3,600 step은 복셀 대비 +0.543 dB였다. 최종 렌더 36쌍의 재채점이 저장값과 일치했다. [보고서](../runs/co3dv2_toybus_view_sweep/REPORT.md) · [검증](../runs/co3dv2_toybus_view_sweep/completion_audit.json)

## `co3dv2_toybus_reconstruct24` 완료

버스 한 대에서 동일한 24장과 초기 SfM 964점을 사용해 기본 3DGS와 보관 NCSN 후보 128개를 추가한 군을 비교했다. 홀드아웃 40뷰에서 후보 추가군의 평균 전경 PSNR 차이는 −0.0145 dB(16/40뷰 개선), SSIM 차이는 +0.00195였다. [결과](../runs/co3dv2_toybus_reconstruct24/per_object.csv)

## 2026-11-24 · `co3dv2_toybus_oracle_xyzrgb_exp1` CPU 준비

개발 객체별 사진측량 참조 12,288점과 유효한 RGB 12,288행, seed 0 후보 128개를 검증했다. 세 객체에서 미관측 후보는 94/40/40개다. 보관 600회 체크포인트 SHA-256, 객체별 6/58 카메라 분할 및 순서, Gaussian/Adam, 비활성 exposure optimizer와 RNG payload를 검사했다. SH 왕복, A2~A4 속성 통제, CPU append 및 합성 clone/split/prune 보호 테스트가 통과했다. 실제 GPU 렌더와 보호 효과는 0/12 조건, pending이다. [CPU 로그](../runs/co3dv2_toybus_oracle_xyzrgb_exp1/cpu_preflight.log) · [재현](../runs/co3dv2_toybus_oracle_xyzrgb_exp1/REPRODUCE.md)

## 2026-11-24 · `co3dv2_toybus_oracle_xyzrgb_exp1` GPU 완료 및 독립 검증

RTX A5000의 12조건을 확인했다. 저장 렌더 1,914건의 전경 점수와 모델·계보 12개의 대응을 CPU에서 검증했다. 객체 균등 평균 최종 A1/A2/A3/A4는 PSNR 15.669/16.403/16.354/16.331 dB, SSIM .44523/.45953/.46114/.46267이었다. A2−A1 +.734 dB(3/3 객체), A3−A2 −.049 dB, A4−A3 −.024 dB, A4−A1 +.662 dB다. 800회에 A4 원행 2개가 보호됐고 각 최종 A4 모델에서 127–128/128 계보가 남았다. LPIPS 공식 가중치 미확보로 미측정이다. [최종 보고서](../runs/co3dv2_toybus_oracle_xyzrgb_exp1/REPORT.md) · [독립 검증](../runs/co3dv2_toybus_oracle_xyzrgb_exp1/postrun_audit/verify_artifacts.log)

## 2026-11-24 · `co3dv2_toybus_oracle_placement_exp1b` CPU 준비

공통 600회 checkpoint의 해시 및 6/58 분할을 다시 확인했다. 각 객체의 128개 후보 네 세트를 생성하거나 정확히 재사용하고, 참조를 연 뒤 18행의 기하 지표를 독립 거리 계산으로 검증했다. B2/B3/B4/B5의 객체 균등 평균 추가점 precision은 .1745/.5703/.3620/1.0000이었다. B5는 같은 사진측량 참조에서 가져온 점이다. GPU 0/18과 A/A 결과는 대기다. [CPU 로그](../runs/co3dv2_toybus_oracle_placement_exp1b/cpu_preflight.log) · [실행과 분석](../runs/co3dv2_toybus_oracle_placement_exp1b/REPRODUCE.md)

## 2026-11-25 · `co3dv2_toybus_oracle_placement_exp1b` GPU 완료 및 검증

RTX A5000의 18개 조건과 저장 렌더 2,958장을 CPU에서 검증했다. 평균 최종 전경 PSNR은 B1/B2/B3/B4/B5/B5-repeat 순서로 15.615/16.061/15.632/15.940/16.302/16.288 dB였다. B5−B2/B3/B4는 +.241/+.671/+.362 dB였고, 최종 절대 A/A 차이는 .219~.463 dB였다. LPIPS는 공식 가중치가 없어 미측정이다. [결과 및 해석](../runs/co3dv2_toybus_oracle_placement_exp1b/INTERPRETATION.md) · [CPU 검증](../runs/co3dv2_toybus_oracle_placement_exp1b/cpu_postrun.log)

## 2026-11-25 · `co3dv2_toybus_visibility_exp1c` CPU 분석 완료

E1-1/E1-2의 같은 174개 홀드아웃 카메라, 렌더 4,872장과 최종 checkpoint·PLY·계보 30조건을 검증했다. 마스크 세 조건 522개의 전경 분할과 해시를 확인했다. Visible Random−Vanilla 평균 +.056 dB, Far 시점 Oracle−Random −.027 dB, 반복 Oracle−Random +.026 dB였다. 일부 unseen 표본의 A/A 절대 차이는 .167/.822 dB이며 unseen SSIM은 유효 내부 창 부족으로 미측정이다. 추가 GPU 계산 없이 완료했다. [보고서](../runs/co3dv2_toybus_visibility_exp1c/REPORT.md) · [완료 감사](../runs/co3dv2_toybus_visibility_exp1c/completion_audit.json)

## 2026-11-25 · Toybus E2 데이터 감사와 CPU 소표본 재현

기존 105개 NPZ 및 매니페스트 해시를 검증했다. XYZ 배열은 [105,3,128,3]과 [105,4096,3]이다. 보관 6뷰를 소스 세 객체에서 재구축해 33/215/979개 SfM 행과 기존 샘플 좌표를 최대 1.78×10⁻⁷ 오차로 재현했다. 검증한 대체 6뷰 6건은 4건 성공, 같은 객체의 2건 전경 부족이었다. 이 표본 시간은 0.74–1.14초였다. E2 본 학습과 평가 지표는 미실행이다. [설계 및 감사](../E2_MODEL_DESIGN.md)

## 2026-11-25 · Toybus E2 CPU 구현 검증

실행 ID `co3dv2_toybus_e2`. 고정 6뷰 116조건 중 115개 입력을 복구했고 Train 95개와 Validation 10개는 모두 유효했다. CPU 검증에서 합성 320 update의 고정 DSM 2.863→0.328과 노이즈 기반 샘플을 기록했다. 실제 3객체로 20 update한 모델의 직접 생성 128점은 모두 유한했으며 공통 필터 통과는 42점이었다. optimizer와 입력 난수 스트림의 체크포인트 재생을 확인했다. GPU 학습과 검증 및 잠금 평가, E3는 미실행이다. [CPU 검증](../runs/co3dv2_toybus_e2/cpu_validation/validation.json) · [보고서](../E2_IMPLEMENTATION_REPORT.md)

## 2026-11-25 · Toybus E2 GPU 기하 파일럿과 Validation

실행 ID `co3dv2_toybus_e2`. RTX A5000에서 smoke와 두 모델의 6,000 step을 완료했다. 고정 검증 120건 중 22건이 128점에 미달했다. 6개 유효 paired 객체의 D−C 부족 영역 recall은 +0.179%p, D−Voxel은 −0.507%p였다. 사전 E3 진입 기준은 미충족이다. [보고서](../E2_IMPLEMENTATION_REPORT.md) · [요약](../runs/co3dv2_toybus_e2/evaluation_validation/summary.json)

## 2026-11-25 · Toybus E2 실패 원인 통합 진단

실행 ID `co3dv2_toybus_e2_failure_analysis`. 기존 원본 GPU C/D 최종점과 CPU 재실행 153 draw, Train 95·Validation 10 DSM 및 Validation 조건 교체를 분석했다. Conditional mean 거리는 CPU에서 7.885→1.228이었고 보관 GPU 첫 draw의 raw precision은 2.53%였다. Test 접근 및 추가 학습 없이 완료했다. [요약](../runs/co3dv2_toybus_e2_failure_analysis/SUMMARY.json)

## 2026-11-25 · Toybus E2 Score / 국소 ALD 추론

실행 ID `co3dv2_toybus_e2_local_denoising`. Validation 10개×3 seed의 단일 score 1,440행, 조건 차이 720행, 국소 ALD 최종 540행, 궤적 4,320행을 저장했다. σ≈0.159의 Conditional drift 16과 stochastic 16 표면 거리는 각각 0.08367과 0.15355였다. 32회 효과는 시작 σ에 따라 달랐다. [수치](../runs/co3dv2_toybus_e2_local_denoising/SUMMARY.json)

## 2026-11-25 · Toybus E2 최종 후기 drift 대응 검증

실행 ID `co3dv2_toybus_e2_ald_final`. 10개 객체×3 seed×4 draw에서 기존 ALD와 후기 drift를 대응 비교했다. 최종 후보 평균 거리 차이는 −0.03436, 완전한 짝의 부족 recall은 +0.005%p였다. 128점 충족은 둘 다 24/30, 수치 오류는 0, E3 진입은 미충족이다. [결과](../runs/co3dv2_toybus_e2_ald_final/SUMMARY.json)

## 2026-11-25 · E2-NORM CPU 비교

실행 ID `co3dv2_toybus_e2_norm`. 105개 관측, 세 프레임, 1,890개 프레임별 뷰 제거 기록, 13,530개 객체쌍·방법 행과 CPU smoke를 저장했다. 재학습이나 새 GPU 성능은 미측정이다. [정량 결과](../runs/co3dv2_toybus_e2_norm/SUMMARY.json)
## 2026-11-25 · STEP 2 단일 객체 fit · GPU 완료

실행 ID `co3dv2_toybus_e2_singlefit`. CPU preflight 후 RTX A5000에서 20-update smoke와 6,000-update fit(118.80초, peak allocated 50.41 MiB), 여섯 checkpoint 및 3-seed ALD/Score 평가를 완료했다. Fixed-probe ε-MSE는 step 0보다 12/12 σ에서 감소했고 작은 네 σ 평균은 1.04383→0.84725, denoise gain은 +.01309였다. 그러나 step 6000 생성 평균 거리 .61021, Precision/Recall/F-score .06250/.00881/.01541, Chamfer .93745로 cached Oracle .03620/.98177/.17967/.30373/.19714에 미달했다. 기존 multi-object NCSN(.1.33107/.02865/.00411/.00708/1.83028)보다 좋아졌지만 사전 gate는 실패했다. CSV metrics의 독립 재계산 오차는 0, 초기 Gaussian noise는 Oracle cache와 seed별 정확히 일치했다. Validation/Test와 E3는 사용하지 않았다. [보고서](../runs/co3dv2_toybus_e2_singlefit/REPORT.md) · [정량표](../runs/co3dv2_toybus_e2_singlefit/checkpoint_summary.csv) · [재현](../runs/co3dv2_toybus_e2_singlefit/REPRODUCE.md)

## 2026-11-25 · STEP 2 단일 객체 기본 분포 진단

실행 ID `co3dv2_toybus_e2_basic_distribution`. E2 고정 Train 순서의 첫 유효 객체 `104_12348_21852` (SfM 206, deficit target 2,269)를 결과 확인 전에 선택했다. 동결 Conditional 6,000-step 모델과 target-pool Oracle mixture score를 CPU에서 독립 Gaussian Noise의 seed 0/1/2로 paired ALD했다. 최종 생성→target mean은 Oracle 0.03620, NCSN 1.33107이다. Precision/Recall은 Oracle .98177/.17967, NCSN .02865/.00411; 직접 target 표본의 precision 1.0은 같은 pool 내 추출·채점의 자명한 값이다. σ=.02에서 NCSN single-denoise 거리 개선은 .00036, Oracle은 .01832였고 score cosine은 .1639였다. 단일 Train 객체, pointwise mixture Oracle 대 joint NCSN, target-pool 재사용의 낙관 편향을 한계로 기록한다. 학습·GPU·Validation/Test·E3는 실행하지 않았다. [보고서](../runs/co3dv2_toybus_e2_basic_distribution/REPORT.md) · [요약](../runs/co3dv2_toybus_e2_basic_distribution/SUMMARY.json)


## ORACLE-GEO-STEP1-CPU · 24-view 기하 후보 준비 (2026-11-26)

- **상태:** CPU 사전검증 완료; GPU 렌더/평가 pending. 기존 학습이나 체크포인트를 변경하지 않았다.
- **목적:** 사진측량 Oracle 삽입 성과와 별개로, 추가 18뷰로 만든 24-view SfM의 지원 부족 영역이 실제 6-view 3DGS에 쓸 만한 후보를 제공하는지 확인한다.
- **입력:** 기존 개발 객체 `407_55021_106540`, `426_59654_115487`, `77_7953_16424`; 기존 6-view SfM 및 600-step fork, E1-1 photo Oracle과 E1-2 random 후보.
- **관측:** 6-view SfM 394/155/223점, 24-view foreground SfM 964/1022/852점, photo reference 각 12,288점. 24→6 최근접 거리가 canonical .08보다 큰 24-view 점 비율은 49.1/74.9/64.7%. 기존 geometric support와 .045 spacing 이후 C 후보 128개를 세 객체 모두 확보했다. B/C/D non-XYZ SH DC, scale .04, opacity .05, identity rotation, higher SH zero가 일치했다.
- **평가 분할:** 24-view 학습 24장 중 기존 6 입력 6장과 추가 관측 18장. 이 24장 모두를 평가에서 제외하고 공통 40장을 사용한다. 이전 58-view 점수는 재사용하지 않는다. D의 photo PLY 원본 카메라 overlap은 불명이다.
- **실행 및 산출물:** CPU 명령 `PYTHONPATH=/usr/lib/python3/dist-packages /usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/python -B -u experiments/sfm_ncsn/co3d_oracle_geometry_step1.py prepare --output runs/co3dv2_toybus_oracle_geometry_step1_ready`. [보고서](../runs/co3dv2_toybus_oracle_geometry_step1_ready/REPORT.md), [CPU 기하 CSV](../runs/co3dv2_toybus_oracle_geometry_step1_ready/cpu_geometry.csv), [후보 감사](../runs/co3dv2_toybus_oracle_geometry_step1_ready/candidate_audit.json).
- **검증:** Python syntax, xyz/rgb finite 및 shape, shared-frame 왕복, view split disjointness, 128점 후보, exact D reuse, B/C/D insertion attributes 통제 통과. CPU 실행 중 SciPy–NumPy compatibility warning이 출력됐으나 거리/최근접 계산은 완료됐다.
- **렌더 재사용 및 다음:** 기존 E1-1 A1/A2, E1-2 B1/B2의 source checkpoint, camera order, candidate 및 40개 PNG hash를 CPU에서 검증했다. 저장 렌더를 재채점해 A/B/D와 A/A repeat를 사용한다. GPU 신규 계산은 6뷰 C 3조건과 기존 산출물이 없는 24뷰 E 2조건(총 5조건)이다. 사용자가 GPU가 보이는 가상환경에서 `REPRODUCE.md` 명령을 실행하면 된다. NCSN 학습과 E3는 범위 밖.

## ORACLE-GEO-STEP1-GPU-RETRY · stage 경로 오류 수정 (2026-11-26)

사용자 GPU의 첫 실행은 C 조건의 `checked_stage()`가 부모 실행 디렉터리 생성 전에 `attempt_*` 임시 폴더를 만들면서 `FileNotFoundError`로 중단됐다. 해당 단계의 학습은 시작되지 않았고 완료 포인터도 없음을 확인했다. runner가 C/E stage 디렉터리를 먼저 생성하도록 수정하고 Python syntax 및 기록된 PyTorch 가상환경에서 CLI를 재검증했다. 준비 config의 runner SHA-256도 갱신했다. 동일 출력 경로로 GPU 명령을 재실행하면 된다. GPU 산출물은 여전히 pending이다. [재현 및 복구 안내](../runs/co3dv2_toybus_oracle_geometry_step1_ready/REPRODUCE.md)

두 번째 GPU 재개는 407 객체 C의 초기 속성 구성에서 E1-2 helper가 B5 및 전체 arm 목록을 전제해 중단됐다. 학습 업데이트 전 실패했으며 attempt 폴더는 보존했다. 신규 runner에서 고정 NPZ에 실제 포함된 B3/B5 배열만 helper에 전달하고, 공통 SH·scale·rotation·opacity 검사를 유지하도록 runtime arm 목록을 조정했다. 준비 checkpoint와 후보 NPZ를 이용한 CPU 초기화 검증을 통과했다. runner/config hash를 갱신했으며 같은 GPU 명령으로 재실행한다. [복구 안내](../runs/co3dv2_toybus_oracle_geometry_step1_ready/REPRODUCE.md)

세 번째 GPU 시도는 `ForkControl.start()`에서 장면의 입력 카메라 순서/exposure mapping이 공통 checkpoint와 다르다고 판정되어 종료됐다. 신규 runner에 입력 이미지 이름 집합을 checkpoint와 대조하고, 동일한 카메라 객체를 checkpoint의 저장 순서와 exposure 인덱스로 정렬하는 복구 hook을 추가했다. 카메라 선택은 바꾸지 않으며 원본 checkpoint도 수정하지 않는다. CPU synthetic alignment 검사를 통과했고 runner hash를 갱신했다. [재현/복구 기록](../runs/co3dv2_toybus_oracle_geometry_step1_ready/REPRODUCE.md)

세 번째 GPU 로그로 camera alignment hook 이전 단계의 데이터 분할 오류를 확인했다. 신규 실행기가 기존 E1 runner의 `sceneLoadTypeCallbacks` 패치를 누락해 vendor 기본 LLFF holdout이 적용되었고, 그 결과 전체 scene에서 55개 train camera가 전달됐다. 이는 체크포인트 정렬 문제가 아니다. C 학습 및 신규 E 렌더 생성 때 기존과 동일한 `llffhold=0` reader를 명시적으로 등록하도록 수정했다. 407의 COLMAP `images.txt`/`test.txt` CPU 감사에서 총 64개, held-out 58개, 정확히 6개 입력 train camera의 여집합을 확인했다. 준비 데이터는 재생성하지 않으며 같은 GPU 명령을 재시도한다. [수정 이력 및 재현](../runs/co3dv2_toybus_oracle_geometry_step1_ready/REPRODUCE.md)

## ORACLE-GEO-STEP1-GPU-EVAL-SPLIT · 공통 평가 분할 복구 (2026-11-26)

407/C의 `attempt_y4xx61p7`은 6-view checkpoint 복원 뒤 초기 평가에서 58개 실제 held-out 카메라와 40개 target의 불일치로 중단됐다. 기존 6/58 분할을 읽어 확인한 뒤 C의 평가 카메라만 공통 40장으로 제한했다. 세 객체에 대해 CPU loader, checkpoint, exposure, 후보, ADC RNG 일정과 E 24/40 분할을 검증했다. 새 GPU 성능은 대기 중이다. [재현 및 복구](../runs/co3dv2_toybus_oracle_geometry_step1_ready/REPRODUCE.md)

## ORACLE-GEO-STEP1-GPU · 24뷰 SfM 위치 삽입 비교 완료 (2026-11-26)

RTX A5000에서 C 3조건과 E 2조건을 완료했다. 세 객체의 공통 40뷰에서 C−A +0.4313 dB/+0.00712 SSIM, C−B +0.0179 dB/+0.00101, C−D −0.3150 dB/−0.00912를 얻었다. C−B 개선은 1/3 객체였고 그 객체를 제외하면 −0.1574 dB였다. 참고군 E−A는 +6.6011 dB였다. CPU 재채점 960장과 18개 객체·실험군의 집계, C의 optimizer 분기와 최종 PLY·계보를 검증했다. [보고서](../runs/co3dv2_toybus_oracle_geometry_step1_ready/REPORT.md) · [완료 감사](../runs/co3dv2_toybus_oracle_geometry_step1_ready/postrun_audit.json)

## Toybus E2 Oracle Score 증류 CPU smoke

12개 σ의 analytic mixture gradient를 확인했다. Train 104에서 증류 및 DSM 각 8 update와 192회 ALD를 완료했다. [결과](../runs/co3dv2_toybus_e2_oracle_score/REPORT.md)
