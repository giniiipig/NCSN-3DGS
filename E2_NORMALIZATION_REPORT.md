# Toybus E2-NORM · 정규화 비교

**기존 E2 정규화를 유지한다.** 카메라 광축 중심 정규화는 한 뷰를 뺐을 때 scale이 더 안정적이었지만, 실제 모델에 들어가는 좌표에서 중심 오차가 약 두 배로 늘었다. Validation의 객체 간 평균 Chamfer는 기존 0.7351에서 Ray 1.5649, Ray+수직 정렬 1.6065로 악화됐다. 정규화 변경을 뒷받침할 CPU 근거가 부족해 GPU 재학습 준비 단계로 넘어가지 않았다.

## 문헌 및 구현 대조

- **RayDiffusion**은 카메라 주점 광축까지의 수직 거리를 제곱합으로 최소화하는 위치를 원점으로 쓰고, 첫 카메라의 회전을 기준으로 잡으며 첫 카메라 중심에서 원점까지의 거리를 1로 만든다. 6뷰 OpenCV 카메라에서 같은 similarity를 구현했다. [논문 §3.4](https://arxiv.org/html/2402.14817v3) · [공식 normalize.py](https://github.com/jasonyzhang/RayDiffusion/blob/main/ray_diffusion/utils/normalize.py)
- **Viewset Diffusion**의 CO3D 전처리는 중심을 뺀 카메라 x축 행렬의 SVD로 수직을 정하고 카메라 up으로 부호를 맞춘다. 공식 구현은 별도로 시퀀스 점군의 질량중심 및 범위에서 이동·scale을 정하고, SVD와 카메라 부호가 불안정한 시퀀스를 표시한다. 이번 결합 방식은 6뷰 SVD 수직과 부호만 채택했다. 좌우/전후는 기존 E2의 수평 투영으로 정하고 Ray의 중심·scale을 유지했다. 공식 Viewset의 dense 점군 기반 중심·크기와 전 시퀀스 카메라 추정은 사용하지 않았다. 실측 비교를 위해 시퀀스를 제외하지 않았다. [논문 부록 §3.1](https://arxiv.org/html/2306.07881v2#A3.SS1) · [공식 CO3D 정규화](https://github.com/szymanowiczs/viewset-diffusion/blob/main/data_manager/co3d_normalisation.py)
- **Matrix3D**는 객체 중심 데이터의 scene normalization에 RayDiffusion 광축을 적용하고, 별도 camera normalization으로 첫 뷰를 (R=I,T=[0,0,1])에 맞춘다. 공식 전처리에서 광축 교차의 실패 분기도 확인했다. Matrix3D의 깊이 기반 대체 규칙과 별도 학습 방식은 이번 두 카메라 변형에 추가하지 않았다. [논문 부록 §8](https://arxiv.org/html/2502.07685v2#A8) · [공식 전처리](https://github.com/apple-aiml-research/ml-matrix3d/blob/main/data/data_preprocessor.py)

기존 E2와 원래 Toybus Voxel prior는 같은 `frame_from_input()`에 기반한다. 입력 SfM의 좌표별 중앙값이 중심이고, 그 중심까지의 거리 중앙값이 scale이다. 6뷰의 평균 camera up과 첫 카메라 벡터의 수평 성분으로 축을 만든다. Voxel prior는 이 좌표에서 Train 참조를 입력 SfM의 분위수 상자에 넣어 smoothed voxel density를 만든다. 이 상자는 제안 범위다. NCSN은 독립 노이즈에서 시작하고, 양쪽 모두 기존 평가 프레임에서 공통 필터를 받는다. 따라서 두 방법의 성능 차이를 원래 정규화의 차이로 설명할 수 없다. [기존 similarity](experiments/sfm_ncsn/final_transfer.py) · [Toybus Voxel](experiments/sfm_ncsn/co3d_shape_prior_pilot.py) · [E2 비교군](experiments/sfm_ncsn/co3d_e2_eval.py)

## CPU 비교

Train 95와 Validation 10의 고정 6뷰 관측만 사용해 세 similarity를 추정했다. 프레임과 입력 perturbation을 먼저 계산하고 사진측량 참조는 이후 학습 타깃·기하 진단으로만 읽었다. 잠금 Test 8개의 데이터 파일은 열지 않았고 기존 분할을 유지했다. 105개 원래 world 좌표와 카메라를 그대로 사용했다. 재구성이나 데이터 추가는 없었다.

- **공통 단위 중첩.** Train 95의 새/기존 world scale 비율 중앙값을 한 개의 전역 단위 환산 계수로 사용했다. 이 계수는 두 카메라 방식 모두 9.42073이다. 이 단계에서는 객체별 중심과 scale을 그대로 유지한다.
- **중심·크기 통제.** 동일한 256개 참조 행으로 각 객체를 자체 평균에 맞추고 RMS 반경을 1로 만든 후, 회전을 다시 맞추지 않고 대칭 최근접 거리를 구했다. 따라서 단순 축소나 프레임 중심 변경으로 이 지표를 개선할 수 없다. Train의 4,465쌍과 Validation의 45쌍을 각각 집계했다. 이 쌍들은 객체를 공유하므로 독립 통계 표본으로 취급하지 않았다.
- **관측 안정성.** 각 6뷰에서 한 뷰를 빼면서 해당 뷰가 endpoint인 SfM track도 제거하고 프레임을 다시 추정했다. 모든 630개 제거 조건이 세 방법에서 유효했다. 5뷰 진단이며, 새로운 6뷰 관측 조합을 복원한 실험과 구분한다. [객체·중심·scale·회전·반경](runs/co3dv2_toybus_e2_norm/objects.csv) · [제거한 뷰별 안정성](runs/co3dv2_toybus_e2_norm/leave_one_view_out.csv) · [동일 참조 행의 객체 쌍](runs/co3dv2_toybus_e2_norm/shape_pairs.csv)

| CPU 지표 | 분할 | E2 | Ray | Ray+수직 |
|---|---|---:|---:|---:|
| 공통 단위 중첩 Chamfer ↓ | Train | 0.7415 | 1.5291 | 1.6324 |
| 공통 단위 중첩 Chamfer ↓ | Validation | 0.7351 | 1.5649 | 1.6065 |
| 중심·크기 통제 Chamfer ↓ | Train | 0.3295 | **0.3200** | 0.3336 |
| 중심·크기 통제 Chamfer ↓ | Validation | 0.3091 | **0.2961** | 0.3193 |
| 참조 중심까지의 거리 / 참조 RMS 중앙값 ↓ | Validation | **0.6042** | 1.2117 | 1.2117 |
| 객체 간 중심 제거 참조 반경 log IQR ↓ | Validation | **0.2643** | 0.3013 | 0.3013 |
| 1뷰 제거 시 중심 이동 / 참조 RMS 중앙값 ↓ | Validation | 0.0827 | 0.0829 | 0.0829 |
| 1뷰 제거 시 절대 log-scale 변화 중앙값 ↓ | Validation | 0.0414 | **0.0088** | **0.0088** |
| 첫 카메라를 제거했을 때 회전 변화 중앙값 ↓ | Validation | 3.161° | 2.881° | 3.010° |

Ray는 크기와 중심을 통제한 Validation 31/45쌍에서 더 가까웠지만, 모델이 실제로 보는 공통 단위 좌표에서는 7/45쌍만 개선됐다. 결합 방식도 공통 단위 비교에서 7/45쌍만 개선됐고, 중심·크기 통제 평균이 악화됐다. Ray의 회전은 첫 카메라를 유지할 때 고정되는 정의여서, 전체 제거 조건의 회전 중앙값이 거의 0이라는 결과를 객체 방향 추정의 품질로 해석하지 않았다. SVD의 작은 특잇값이 충분히 분리된 경우는 Train 53/95, Validation 4/10이었다. 모든 광축 교차점은 여섯 카메라 앞에 있었다. 그럼에도 객체 중심과의 오차는 컸으며, 전방성은 좋은 정렬을 보장하지 않았다.

참조 radial p99의 Validation 객체 간 p90은 공통 단위에서 E2 4.741, Ray 계열 6.114였다. 12를 넘는 참조점은 세 방법 모두 없었다. 이 반경 통계는 비교용이며 기존 생성 필터를 변경하지 않는다. 동일 객체 색을 유지한 중첩 그림의 위 행은 공통 단위로, 아래 행은 중심·크기를 통제한 점군이다. [XY 중첩](runs/co3dv2_toybus_e2_norm/overlay.png) · [XZ 중첩](runs/co3dv2_toybus_e2_norm/overlay_xz.png) · [수치 요약](runs/co3dv2_toybus_e2_norm/SUMMARY.json)

## 좌표·DSM·ALD 검증과 판단

순방향 및 역변환을 105개 모두 확인했다. float64 world round-trip 최대 오차는 (4.62\times10^{-14})이고 재투영 최대 오차는 (1.36\times10^{-11}) px였다. 실제 float32 모델 입력의 재투영도 한 Train 객체에서 최대 (4.37\times10^{-5}) px 이내였다. 기존 retained SfM 행, RGB, 관측 마스크, intrinsics를 고정하고 카메라와 ray를 같이 변환했다. 기존 128개 타깃 행을 같은 world 위치에서 새 좌표로 변환했다. 별도 옵티마이저 업데이트 없이 같은 모델에서 유한 DSM과 gradient, 기존 12×16 ALD, 독립 노이즈의 XYZ 128개 출력 및 기존 좌표로의 역변환을 확인했다. 고정 검증점의 기존 필터 통과 판정도 왕복 후 같았다. 이 smoke의 무학습 모델 출력은 생성 성능으로 해석하지 않는다.

Ray 계열의 smoke에 한해서 기존 σ 전체를 Train-only 계수 9.42073으로 나눠 σ 최대 0.63689, 최소 0.002123을 사용했다. 모든 σ 비율과 단계 수, 반복 수, step factor는 그대로였다. 전역 환산은 객체별 실제 scale 비율 차이까지 없애지는 않는다. 실제로 선택한 E2는 기존 σ 6→0.02를 유지한다. 기존 타깃 선정, 모델, RGB 및 6,000-step 설정도 그대로다. [CPU smoke 결과](runs/co3dv2_toybus_e2_norm/CPU_SMOKE.json)

현재 후보 중 학습 좌표를 가장 잘 맞춘 방식은 **기존 E2**였다. Ray의 부분적인 방향 개선과 scale 안정성이 중심 오차 및 실제 공통 형상 분포의 악화를 상쇄하지 못했다. 프레임 지표는 NCSN 성능의 대리 지표이며, 새 정규화의 학습 결과는 측정하지 않았다. CPU 근거가 부족해 GPU smoke·재학습·새 Validation 평가 실행은 생략했다. 보관 Random·Voxel·Conditional·Unconditional 결과와 기존 E3 기준은 그대로다. [기존 Validation 결과](E2_IMPLEMENTATION_REPORT.md#gpu-파일럿-결과--validation)

## CPU 재현

```bash
cd /home/20223154/NCSN_3DGS_RESEARCH_SPEC
source /usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/activate
export PYTHONPATH=/usr/lib/python3/dist-packages OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLCONFIGDIR=/tmp/toybus-e2-mpl
set -o pipefail
out=runs/co3dv2_toybus_e2_norm/reproduction
mkdir -p "$out"
python -B -u experiments/sfm_ncsn/co3d_e2_normalization.py --output "$out" 2>&1 | tee "$out/audit.log" &&
python -B -u experiments/sfm_ncsn/co3d_e2_normalization.py --output "$out" --smoke 2>&1 | tee "$out/smoke.log"
```
