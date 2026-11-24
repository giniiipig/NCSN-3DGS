# Toybus E2 구현 및 CPU 검증

2026-11-25 · CPU 검증 및 GPU Validation 완료 · E3 기준 미충족

E2는 고정 6뷰로부터 신규 XYZ 128개를 독립 노이즈에서 생성하는 기하 파일럿이다. E1-3에서 미관측 평가의 표본과 재현성이 제한됐으므로, 이번 주 지표는 SfM 거리로 정의한 지원 부족 영역의 recall과 생성점 precision이다. 지원 부족은 카메라 가시성과 별개다. E2는 E1의 색상 초기화 및 보호 정책을 변경하지 않는다. 삽입 후 렌더링 가설은 E3 범위다. [승인된 설계](E2_MODEL_DESIGN.md) · [E1-3 결과](runs/co3dv2_toybus_visibility_exp1c/INTERPRETATION.md)

## 구현과 데이터

| 코드 | 역할 |
|---|---|
| [conditional_points.py](ncsn/conditional_points.py) | Sparse XYZRGB·관측·카메라 인코더, 상대 기하 kNN, 생성점 kNN과 전역 pooling, noise 예측, DSM 및 ALD |
| [co3d_e2_data.py](experiments/sfm_ncsn/co3d_e2_data.py) | 분할 감사, 6뷰 복구, 관측·타깃 분리, 정규화, 가변 관측 조합 로더 |
| [co3d_e2_eval.py](experiments/sfm_ncsn/co3d_e2_eval.py) | Random, Train Voxel prior, Unconditional, Conditional 제안 및 기하 채점 |
| [co3d_conditional_generation_e2.py](experiments/sfm_ncsn/co3d_conditional_generation_e2.py) | 학습·체크포인트 재개·샘플링·평가 진입점 |
| [co3d_e2_smoke.py](experiments/sfm_ncsn/co3d_e2_smoke.py) · [run_toybus_e2.sh](scripts/run_toybus_e2.sh) | CPU 검증과 서버 실행 명령 |
| [run_bonsai_sparse_colmap.py](scripts/run_bonsai_sparse_colmap.py) · [run_bonsai_teacher_comparison.py](scripts/run_bonsai_teacher_comparison.py) | 기존 SIFT의 실제 대응점 ID·픽셀 반환 옵션 |

| 객체 분할 | 고정 ID | 유효 입력 수 | 전체 SfM 점 최소 / 중앙 / 최대 | 타깃 풀 최소 / 중앙 / 최대 |
|---|---:|---:|---:|---:|
| Train | 95 | 95 | 33 / 215 / 979 | 986 / 2,861 / 3,998 |
| Validation | 10 | 10 | 47 / 378.5 / 956 | 1,498 / 2,857.5 / 3,947 |
| 개발 진단 | 3 | 3 | 155 / 223 / 394 | 평가까지 보류 |
| 잠금 Test | 8 | 7 | 45 / 88 / 228 | 평가까지 잠금 |

116개 고정 6뷰를 CPU에서 시도했다. Test의 `121_14153_28986`는 전경 SfM 10개로 최소 32개에서 실패했고, 원 ID와 실패 이유를 보존했다. Test의 8개 ID는 이전 8뷰 transfer 실험에 사용됐다. 해당 코드에서 학습에는 train/validation만 사용하고 Test는 학습 뒤 평가했다. 당시 결과가 이후 연구 판단에 미친 비공식 영향까지는 확인할 수 없으므로, 이번 E2의 잠금 분할로 해석한다. 이번 데이터 준비와 검증에서 Test 참조는 열지 않았다. [분할·해시·실패 기록](runs/co3dv2_toybus_e2/data_manifest.json) · [준비 로그](runs/co3dv2_toybus_e2/prepare.log)

각 SfM 행에는 실제 SIFT 매칭의 두 endpoint ID와 픽셀, 카메라별 관측 여부, ray, 거리 및 재투영 오차가 기록된다. 이 데이터는 2뷰 매칭이며 3뷰 이상 병합 track은 제공되지 않는다. 캔버스 640×480과 6뷰 known-pose를 적용했다. CO3D 포즈는 전체 시퀀스 등록으로 얻었다. 전체 6뷰 SfM에서 중앙값 중심·중앙 거리 scale·방향을 만들고, 참조는 그 변환을 그대로 적용한다. Train/Validation 타깃은 SfM 거리 0.12 이상인 참조를 0.045 voxel로 정리한 뒤 샘플링한다. Train/Validation을 제외한 참조는 생성 후보와 해시를 저장한 다음 채점 단계에서 읽는다. 이전 105개 가중치는 불러오지 않는다. 같은 객체의 다른 조합은 로더에서 같은 분할로 묶을 수 있으며 첫 평가는 객체별 고정 anchor만 사용한다.

## 모델, 학습, 샘플링

C와 D는 각각 94,275개 파라미터의 같은 구조다. 승인된 설계에 사용자가 요청한 생성점 간 국소 공유를 반영해 kNN(8) 블록 8,576개 파라미터를 추가했다. `N=256`개의 조건점까지 패딩·마스킹하며 중복 좌표는 관측 ID로 동률을 해소한다. 점 입력은 `[B,N,3]` XYZ/RGB, `[B,N,6,7]` 실제 관측 특징, `[B,6,13]` 카메라, 각 유효 mask다. 색은 정규화된 관측 조건이며, 색 결측은 유효 플래그와 0으로 표현한다. 생성점 `[B,128,3]`에 대해 상대 좌표와 거리로 이웃을 다시 계산한다. 생성 local 특징과 생성 global mean/max를 공유하고 head는 `[B,128,3]` 표준화 노이즈를 예측한다. C는 관측 인코더에 접근하지 않고 D의 조건 fusion 채널을 0으로 채운다. 두 모델은 관측으로 정의한 정규화 좌표, 공통 제안 필터, 동일 Train 타깃과 난수 순서를 사용한다.

학습은 점마다 XYZ 오차를 합하고 배치와 점 개수로 평균한 DSM이다. 한 객체의 모든 타깃 점에는 동일한 σ가 적용된다. 입력 SfM은 수정하지 않는다.

- **DSM** $Y=X+\sigma\epsilon$, $\epsilon\sim\mathcal N(0,I)$, $s_\theta=-\hat\epsilon/\sigma$, $L=(BK)^{-1}\sum_{b,k}\|\hat\epsilon_{bk}-\epsilon_{bk}\|_2^2$.
- **ALD** $X_0\sim\mathcal N(0,6^2I)$에서 시작해 $X_{t+1}=X_t+(\alpha/2)s_\theta+\sqrt{\alpha}z_t$, $z_t\sim\mathcal N(0,I)$. $\alpha=0.10\sigma^2$, σ 6.0→0.02 등비 12단계, 단계당 16회로 총 192회 갱신한다. Chain 안에서 좌표 clipping이나 최종 deterministic 보정을 하지 않는다.
- **학습 예산** Adam, 학습률 0.001, 배치 8, 초기 모델 seed 0, 객체·타깃·noise stream seed 3, 각 arm 6,000 update. 단계 0, 매 1,200 step 및 고정 endpoint 6,000에 체크포인트를 저장한다. [동결 설정](runs/co3dv2_toybus_e2/protocol.json)

실제 Train 타깃에서 객체당 2,048점씩 샘플링했다. 최고 단계에서 $X+6\epsilon$의 축별 분산은 37.27/37.06/37.11, $6z$는 36.21/36.21/35.79였다. 반경 p95/p99는 각각 17.11/20.59와 16.77/20.23이었다. $X+6\epsilon$의 평균은 약 −0.14/+0.61/−0.51로 잔차가 남는다. 설계의 초기 σ를 유지했다.

## CPU 검증 결과

- 최종 CPU 검증 27.50초. 분할, shape, 원점 복원과 재투영, 실제 관측·RGB 결측, 조건 및 생성점 permutation, Unconditional의 조건 차단, DSM과 score 수식, ALD drift 및 확률항, 기하 지표와 원본 SfM 불변성을 확인했다. 실제 RGB·카메라·track 입력과 생성점 local/global 학습 블록 모두 0이 아닌 gradient를 확인했다.
- 합성 소량 학습 320 update에서 고정 난수 DSM이 2.863→0.328, 독립 노이즈에서 생성한 점의 합성 중심 기준 RMS가 6.030→1.681이었다. 생성 분포는 합성 타깃보다 넓었다.
- 본 학습 runner를 CPU로 호출해 배치 8의 20 update, 0/20 체크포인트 저장, 20에서 재개한 ALD trace 일치를 확인했다. 평가 runner도 Validation 한 객체에 대해 4개 arm × 3개 seed 후보를 먼저 동결하고 CSV와 preview를 생성했다. 두 검사는 임시 경로에서 수행한 실행 검증이다. [학습 runner 검증](runs/co3dv2_toybus_e2/logs/cpu-runner-lifecycle.log) · [평가 runner 검증](runs/co3dv2_toybus_e2/logs/cpu-evaluator-lifecycle.log)
- 실제 Train 3객체에서 20 update 후 독립 노이즈부터 직접 128점을 생성했다. 저장 표본은 128점 모두 유한하고 서로 다른 voxel에 있었다. 원시 출력의 94.53%가 입력 좌표로 정의한 상자 밖이었다. 같은 난수에서 샘플링과 optimizer 재생은 재현됐다. 공통 전처리 파이프라인에서 Random/Voxel은 각각 128점을 채웠고, 미학습 C는 16점, 20 update D는 42점만 통과했다. 이 점 수는 초기 상태에서의 필터 진단이다. 본 학습 모델의 성능과 128점 충족은 GPU 학습 후 확인한다.
- 서버 Python에서 SciPy가 NumPy 1.21.5의 버전 범위를 경고했다. 이번 거리, 마스크 및 voxel 필터 CPU 경로는 통과했다. 기존 환경 패키지를 교체하지 않았다. [검증 수치·ALD trace](runs/co3dv2_toybus_e2/cpu_validation/validation.json) · [실제 3방향 표본](runs/co3dv2_toybus_e2/cpu_validation/real_input_sample.png) · [합성 표본](runs/co3dv2_toybus_e2/cpu_validation/synthetic_0.png) · [실행 로그](runs/co3dv2_toybus_e2/logs/cpu-check.log)

## 동결한 평가 지표와 E3 검토 기준

Random은 입력 좌표 상자의 균일분포, Voxel은 Train 참조만 사용한 48³ smoothed grid, C/D는 학습된 ALD를 사용한다. 비교군은 seed 0/1/2와 동일한 128점 예산으로 평가한다. 최대 4회 추출에 공통 radius·SfM 및 후보 간 최소 거리·입력 기하 필터를 적용하며, 부족하면 결과 파일에 남기고 점을 복제하지 않는다. 유효한 전체 쌍은 seed 평균 후 객체 균등 비교한다. NPZ에는 필터 전·후 점을 보존한다.

주 지표는 normalized 거리 0.08에서의 SfM 지원 부족 영역 recall과 생성점 precision이다. 보조 지표는 completed-cloud Chamfer L1, precision/recall/F-score, coverage 증가 및 근접 중복률과 voxel 집중도다. CO3D 사진측량 참조 기준이며 실제 표면 GT로 해석하지 않는다.

Validation 10개 모두에서 유효 128점 및 샘플링 수치 안정성이 필요하다. D는 Voxel과 C 각각에 대해 부족 영역 recall 평균 +2%p 이상, 10객체 중 6개 이상 개선, 최고 개선 객체를 제외한 평균 양수, precision 평균 차이 −2%p 이상이어야 한다. D의 부족 영역 recall 평균은 Random 이상이어야 한다. 유한 학습과 체크포인트는 별도 실행 조건이다. 통과 여부는 `evaluation_validation/summary.json`에 기록하며 E3 실행과는 분리한다. Test는 고정 endpoint 두 해시가 validation과 일치하는 경우의 최초 동결 성능 평가에 사용한다.

## GPU 실행 및 복구

이 터미널에서 가상환경과 `torch 2.14.0+cu130`의 CUDA 13.0 빌드를 확인했다. `nvidia-smi`는 드라이버에 접근하지 못했다. 아래 명령은 GPU가 할당된 서버 터미널에서 실행한다. `--check`는 Python·준비 경로, `nvidia-smi`는 그 터미널의 GPU 접근을 확인한다. 런처가 `PYTHONPATH`, 로그 디렉터리와 `pipefail`을 설정한다.

```bash
cd /home/20223154/NCSN_3DGS_RESEARCH_SPEC
source /usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/activate
bash scripts/run_toybus_e2.sh --check
nvidia-smi
bash scripts/run_toybus_e2.sh gpu-smoke
```

Smoke 완료 뒤 `runs/co3dv2_toybus_e2/gpu_smoke/conditional/complete.json`에서 20 update, ALD trace, VRAM를 확인한다. 본 학습과 생성·기하 평가 명령은 아래와 같다. 평가 기본값은 CUDA 샘플링과 CPU 기하 채점이다. CPU에서 생성하려면 평가 명령에 `--device cpu`를 추가한다.

```bash
bash scripts/run_toybus_e2.sh unconditional
bash scripts/run_toybus_e2.sh conditional
bash scripts/run_toybus_e2.sh evaluate validation
```

동결된 두 모델의 독립 평가가 필요할 때 별도 실행한다.

```bash
bash scripts/run_toybus_e2.sh evaluate test
```

중단된 phase의 동일 명령 뒤에 `--resume`을 붙인다. 예를 들어 `bash scripts/run_toybus_e2.sh conditional --resume`은 마지막 원자 저장 지점의 모델·optimizer·객체/노이즈 RNG를 복원한다. 최초 체크포인트는 0 step이고 저장 사이의 update는 다시 실행한다. 이미 완료한 실행이나 같은 디렉터리의 재시작은 차단한다. 평가를 재시도할 때는 실패한 `evaluation_<split>` 디렉터리를 보존할 별도 이름으로 옮긴다.

| 산출물 | `runs/co3dv2_toybus_e2/` 기준 |
|---|---|
| 로그 | `logs/gpu-smoke.log`, `logs/{unconditional,conditional}.log`, `logs/evaluate_<split>.log` |
| 진행 및 체크포인트 | `training/<arm>/progress.jsonl`, `step_*.pth`, `complete.json` |
| 연속 진행 확인 | `tail -f runs/co3dv2_toybus_e2/logs/conditional.log` |
| 기하 평가 | `evaluation_<split>/{frozen_proposals.json,per_seed.csv,per_object.csv,summary.json}` 및 객체별 NPZ, preview |

배치 8에서 Conditional forward 선형층은 약 233M MAC이다. 역전파를 포함해 forward의 3배로 잡을 때 각 모델의 6,000 update 상한 추정은 약 4.2T MAC이며 C는 조건 인코더 계산을 건너뛴다. FP32 학습 peak VRAM는 0.5–2 GiB를 계획 범위로 잡았다. update당 10–50 ms를 가정하면 학습은 모델당 약 1–5분으로, 검증·샘플링 시간은 별도다. 타이밍 및 VRAM은 추정치이며 실제 수치는 GPU smoke와 학습의 `complete.json`에 저장된다. 실제 측정값은 아래에 기록했다.

## GPU 파일럿 결과 · Validation

RTX A5000에서 20-step smoke와 두 모델의 6,000-step 학습을 완료했다. 저장한 세 체크포인트, 평가 모델 두 해시, 제안 NPZ 120개를 대조했다. Smoke 1.28초, Unconditional 47.51초, Conditional 101.56초는 학습 루프 기준이다. PyTorch peak reserved 메모리는 각각 약 74/48/74 MiB였다. [Smoke 완료 기록](runs/co3dv2_toybus_e2/gpu_smoke/conditional/complete.json) · [Unconditional 완료 기록](runs/co3dv2_toybus_e2/training/unconditional/complete.json) · [Conditional 완료 기록](runs/co3dv2_toybus_e2/training/conditional/complete.json)

| 방법 | 128점 충족 / 30 | 부족 건 | 부족 건에서 확보한 점 수 범위 |
|---|---:|---:|---:|
| Random | 18 | 12 | 79–118 |
| Voxel | 27 | 3 | 94–126 |
| Unconditional | 30 | 0 | |
| Conditional | 23 | 7 | 88–123 |

120건 중 22건 모두 공통 필터 이후 128점 미달이었다. 샘플링 수치 오류는 0건이었다. 미달 건에서 가장 큰 탈락 사유는 6뷰 기반 기하 일관성 검사였다. 각 비교는 해당 두 방법에 세 seed가 모두 유효한 객체의 평균이며, 아래 비교에 남은 객체는 각각 6개였다. [평가 행](runs/co3dv2_toybus_e2/evaluation_validation/per_seed.csv) · [동결 제안](runs/co3dv2_toybus_e2/evaluation_validation/frozen_proposals.json)

| 비교 | 지원 부족 recall 차이 (%p) | recall 개선 객체 | 생성점 precision 차이 (%p) |
|---|---:|---:|---:|
| Conditional − Unconditional | +0.179 | 5/6 | +2.387 |
| Conditional − Voxel | −0.507 | 0/6 | −7.378 |
| Conditional − Random | −0.006 | 4/6 | +1.476 |
| Unconditional − Random | −0.184 | 1/6 | −0.911 |

조건부 모델이 무조건 모델보다 나은 방향은 유효 쌍에서 관찰됐다. Voxel 대비 recall은 유효 객체 6개 모두 낮았고, 평균 precision 차이도 허용한 −2%p를 밑돌았다. 두 비교에 요구한 recall +2%p와 10객체 완전 평가를 충족하지 못해 `validation_e3_geometry_gate`는 `false`다. 현재 파일럿은 E3로 넘어갈 기하 근거를 충족하지 못했다. 남은 6객체는 128점 통과 여부로 선택된 부분집합이라는 한계가 있다. 잠금 Test와 E3는 미실행이다. [객체별 지표](runs/co3dv2_toybus_e2/evaluation_validation/per_object.csv) · [동결 기준 평가](runs/co3dv2_toybus_e2/evaluation_validation/summary.json)
