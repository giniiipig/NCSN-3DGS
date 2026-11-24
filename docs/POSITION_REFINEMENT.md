# Sparse-view Gaussian 위치 보정 · 구현 점검

2026-11-21에 8뷰 Score-off·Adaptive와 Teacher 출처 대조의 GPU 평가를 완료했다. 최신 수치와 해석은 실험 기록에 정리했다. Rendering-guided 위치 prior는 CPU 스모크와 8뷰 GPU 파일럿을 완료했다. [GPU 실험 기록](EXPERIMENT_LOG.md#2026-11-21--8뷰-rtx-a5000-렌더링-결과)

## 코드 경로와 좌표계

| 단계 | 실제 구현 |
| --- | --- |
| 모델 | [ToyScoreNetwork](../scripts/run_ncsn_isotropic_toy.py). 입력은 정규화 XYZ와 log σ에 선택 특징을 붙인 벡터다. 은닉층은 64·64 SiLU, 출력은 3축 표준정규 잡음 예측값 ε̂이다. toy는 4차원, 기존 좌표 전용 E1은 RGB 대조와 입력 폭을 맞추기 위해 0인 특징 7개를 포함한 11차원, ray 모델은 단위 ray를 포함한 7차원이다. |
| 등방성 학습 | [실제 장면 pilot](../scripts/run_ncsn_bonsai_pilot.py)의 `perturb`와 `train_models`가 표준정규 ε로 `x + σ ε`를 만들고 `mean(sum((ε̂−ε)²))`를 학습한다. RGB 대조군은 투영 RGB 평균·분산과 유효 뷰 비율을 사용한다. |
| ray 조건 학습 | [비등방성 runner](../scripts/run_bonsai_anisotropic_comparison.py)의 `fit_models`가 `x + σ A^(1/2) ε`에 같은 ε 예측 손실을 사용한다. 같은 초기 가중치, 표본 인덱스, σ와 ε를 두 비율에 제공한다. 모델별 Adam 0.001, 3,000 steps, batch 256이다. |
| 고정 ray | `anchor_rays`에서 카메라 중심에서 월드 좌표 anchor로 향하는 방향을 정규화한다. 양의 깊이·프레임 안을 우선하고 광축 내적이 최대인 카메라를 선택한다. 모든 카메라에서 프레임 밖이면 가장 큰 내적을 사용한다. 학습 anchor는 teacher 중심에 σmax 등방성 교란을 더한 값이며 DSM 교란과 난수가 독립이다. 추론 anchor는 공통 초기 후보이고 위치가 이동해도 ray를 고정한다. |
| 초기화와 학습 | [등방성 runner](../scripts/run_bonsai_isotropic_comparison.py)의 `sample_e1`, 비등방성 runner의 `generate`에서 중심을 월드 좌표로 복원한다. `make_scene`은 카메라와 뷰 분할을 쓰고 회색 점군을 COLMAP 형식으로 저장한다. 공식 로더와 `GaussianModel.create_from_pcd`가 점군을 읽어 XYZ를 Adam 파라미터로 만들고 이웃 거리로 초기 scale을 계산한다. |
| 렌더링 역전파 | [renderer](../vendor/gaussian-splatting/gaussian_renderer/__init__.py)는 `pc.get_xyz`를 rasterizer의 `means3D`로 보낸다. [train.py](../vendor/gaussian-splatting/train.py)는 0.8 L1 + 0.2 (1−SSIM)과 설정된 경우 깊이 손실로 역전파한다. `get_xyz.grad`는 중심의 월드 좌표 gradient다. Densification은 별도의 2D 화면 공간 gradient를 누적한다. |

## Whitening과 Langevin 계수

고정 단위 ray d에서 $B=\sigma A^{1/2}$이고 $A$의 고윳값은 ray 방향 $a_\parallel^2$, 수직 방향 $a_\perp^2$ 두 개다. `shape_noise`는 $A^{1/2}$ 곱을 rank-one projection으로 계산한다. 두 경우 모두 `trace(A)=3`이다. r=2에서 고윳값은 $(2,0.5,0.5)$이다. 측정한 100,000개 noise의 trace는 3.00632였다.

학습 타깃 ε에 대응하는 조건부 Score는 $s_u=-B^{-T}\hat\epsilon$이다. 여기서 $u=(x-c)/s$는 정규화 좌표이며 월드 좌표 Score는 $s_x=s_u/s$이다. $A\,s_u=-A^{1/2}\hat\epsilon/\sigma$이므로 코드의 drift는 $h/2$를 곱한 이 식과 같다. 확률항은 $\sqrt h A^{1/2}z$다. 기존 $h=0.15\sigma^2$, 각 σ당 8단계, σ 순서 0.20·0.10·0.05·0.02를 사용한다. 범위 밖 또는 2개 미만 학습 프레임으로 투영되는 제안은 거부한다. 경계에서의 제안 거부, 유한 단계의 annealing, 학습과 추론 anchor 분포 차이가 실험에 영향을 줄 수 있다. [Annealed Langevin Dynamics와 DSM](https://arxiv.org/abs/1907.05600)

Adaptive는 처음 후보에서 계산한 $J_i=\sum_j (I-d_{ij}d_{ij}^{T})/\lVert x_i-C_j\rVert^2$의 최소·최대 고윳값 비율 $c_i$를 사용한다. 합에는 프레임 안에 투영되는 입력 카메라를 포함한다. 관측 카메라가 2개 미만이면 $c_i=0$이다. $g_i=1-\text{strength}\cdot c_i$를 샘플링 내내 고정하고 drift에 $g_i$, 확률항에 $\sqrt{g_i}$를 적용한다. 기본 strength 1은 초기 검증값이다. 이 조건수 지표는 가시성, 대응점, per-point SfM 재투영 오차나 실제 위치 오차를 측정하지 않는다. Random 후보에 추적 길이·오차를 부여하려면 별도 대응이 필요하다. Adaptive 방향의 효과를 균일한 이동 축소와 구분하려면 후보 간 gate 순열 또는 평균 gate 고정 대조가 필요하다.

Score-off는 같은 초기 후보, seed 1의 확률열, 단계와 경계에서 drift를 0으로 둔다. r=1 좌표 전용과 ray 모델의 score-off는 좌표와 제안 수락률이 일치하므로 한 군으로 공유한다. B1과 score-off의 비교는 확률적 이동과 거부 규칙의 결합 효과다. Score-on/Score-off는 같은 거부 규칙 아래에서 학습된 drift의 효과를 측정한다. 경계 자체의 상호작용을 보려면 동일 frustum 조건에서 상자 규칙만 바꾸는 추가 실험이 필요하다. Densification 영향은 `--disable-density-control`로 clone·split·prune과 같은 블록의 opacity reset을 끈 후 기본 실행과 비교할 수 있다. 좌표만 바꿔도 이웃 거리 초기 scale과 후속 density control 결과가 달라질 수 있다.

## Teacher 출처와 예산

- 기존 좌표 및 ray 체크포인트는 같은 장면의 255-view B0 최종 PLY에서 4,096개 중심으로 학습했다. PLY 해시가 두 기록과 일치했다. 정규화 중심과 scale도 이 중심에서 계산했다. Dense B0와 평가 RGB는 겹침이 0이며, 입력 8장 외의 247장 RGB가 teacher 훈련에 들어갔다. 모든 군의 카메라는 전체 이미지에서 제공된 COLMAP 등록을 재사용한다.
- 기존 B1은 입력 카메라로 후보를 만든다. Legacy score-off는 checkpoint 없이 실행하며 teacher에서 계산한 월드 잡음 스케일을 비교 조건으로 공유한다. Adaptive gate는 입력 카메라와 초기 후보만 사용하고 위치 보정에는 기존 teacher 체크포인트가 쓰인다.
- [Teacher source 비교](../scripts/run_bonsai_teacher_comparison.py)는 포즈를 고정해 학습 타깃의 출처만 바꾸는 별도 실험이다. sparse 쪽은 입력 8장의 RGB에서 얻은 SIFT 대응과 알려진 포즈로 3D 점을 삼각측량한다. 두 출처는 동일 카메라 기반 정규화, 같은 수의 점, σ와 초기 후보 및 학습 예산을 쓴다. Known-pose 조건이며 Train-only SfM과 일반화 검증에는 독립 카메라 추정 또는 별도 장면이 필요하다.
- Legacy 이름은 기존 결과에 그대로 남겨 둔다. 새 이름에서 E2는 기존 ray E1(r=1), E3는 기존 ray E2(r=2)다. Legacy B0는 dense 기준선이고 새 B0 계획은 선택된 사진만으로 COLMAP을 실행하는 sparse 기준선이다.

## Rendering-guided 구현

[학습 루프](../vendor/gaussian-splatting/train.py)의 렌더 손실 계산 뒤에 동결된 NCSN이 제안하는 detached 목표를 추가한다. 기존 Adam이 한 번에 합산 gradient를 사용하므로 같은 렌더 gradient가 두 번 적용되는 문제를 피할 수 있다. Explicit update를 택할 경우 XYZ를 원래 Adam step에서 제외하고, 그 그룹의 moment와 learning rate 스케줄을 별도로 다뤄야 한다. 나머지 Gaussian 속성의 원래 step은 계속 필요하다. 3DGS는 가우시안 최적화와 density control을 교대로 수행한다. [Graphdeco 3DGS 논문](https://arxiv.org/abs/2308.04079)

1. 동일 초기 점군과 기존 optimizer에서 기본군과 prior 군을 시작한다. 사전 학습 모델은 `eval()`과 `requires_grad_(False)`로 동결한다. 첫 실험은 첫 densification 이전 구간에서 적용하여 초기 후보와 고정 ray/gate의 행 대응을 보존한다.
2. 지정 iteration마다 XYZ를 detach해 $u$로 변환한다. 고정 σ에서 $\Delta x=s\,(h/2)\,g_i A_i s_u$를 계산한다. 순수 guided는 $g_i=1$, 결합군은 Adaptive gate를 쓴다. 초기 튜닝은 검증용 시점에서 σ·prior 가중치·world 이동 상한을 선택하고 한 변수씩 바꾼다. 이 단계의 목표 계산에는 확률 이동을 넣지 않는다.
3. `target = (xyz.detach() + delta_world).detach()`와 $L_{prior}=\lambda/(2N)\sum_i\lVert x_i-target_i\rVert^2$로 정의하고 `(L_render + L_prior).backward()`를 한 번 호출한다. position gradient는 $\nabla_x L_{render}-\lambda\Delta x/N$이다. 가중된 preconditioned 방향은 기하 보정 surrogate로 해석한다. 이산 step은 Adam의 moment와 스케줄을 따르므로 제안 이동량과 실제 이동량을 따로 기록한다.
4. 한 번의 backward 뒤 위치 합산 gradient에서 해석적으로 계산한 prior gradient를 빼 렌더 gradient를 복원한다. CPU 스모크에서는 별도로 구한 렌더 gradient와 비교했다. 유한성, nonzero 위치 gradient 비율, world score norm, 실제 prior·render gradient norm, 하강 방향 $-\nabla_x L_{render}$와 $\Delta x$의 cosine 및 음수 비율을 기록한다. norm이 0인 행은 cosine 통계에서 제외한다. 같은 iteration의 optimizer 전후 이동, loss, Gaussian 수와 고정 구간의 PSNR을 기록한다. 최종 iteration에서는 upstream이 optimizer step을 건너뛰므로 전후 이동도 그 규칙을 따른다.
5. Densification 후 실험에서는 파라미터 교체·행 삭제·복제·split 시 ray와 gate의 수명을 명시한다. 단순히 이전 행 번호를 재사용하면 잘못된 Gaussian에 prior가 연결된다. baseline과 동일한 density control 조건으로 비교하고 final PLY와 공식 렌더 경로에서 NCSN 의존성이 없는지 확인한다.

위치 prior 구현은 [Rendering-guided runner](../scripts/run_bonsai_render_guided.py)에 있다. sigma 0.10, λ=1, 매 10 step, 최대 500 step, 정규화 좌표의 이동 상한 0.02를 초기 파일럿에 고정했다. 8뷰 GPU 파일럿에서 두 군 모두 50개 위치 prior 로그가 유한했다. 최종 PSNR 변화는 r=1 +0.309 dB, r=2 −0.282 dB였다. 단계별 PSNR과 여러 seed 재현성은 대기 중이다. [결과](EXPERIMENT_LOG.md#2026-11-21--rendering-guided-gpu-파일럿) 8·12·24뷰 최종 실험은 동일 평가 분할, 분리한 validation 및 다중 seed를 사용하며 LPIPS, 학습 시간·VRAM·Gaussian 수·FPS와 가능한 독립 GT 기하 지표를 기록한다.

## 비교 프로토콜과 평가

- Known-pose B0는 기존 45뷰의 카메라 포즈를 평가까지 사용하고 COLMAP 특징·매칭·삼각측량에는 입력 8장만 넘긴다. 빈 점 모델에서 시작하며 COLMAP 출력의 학습 카메라·intrinsics가 고정값과 일치하는지 검사한다. 자연점 수와 점 개수 통제 비교를 별도로 저장하며, COLMAP RGB와 기존 NCSN의 회색 초기화 차이는 남는다. [COLMAP의 Known-pose 절차](https://colmap.github.io/faq.html#reconstruct-sparse-dense-model-from-known-camera-poses)
- Train-only SfM은 8장만 전달하는 별도 COLMAP mapper다. 완전 등록이 실패하면 연결 성분별 결과와 명령 로그를 보존한다. 이 포즈로 평가하려면 별도 단계에서 훈련 모델을 고정한 채 평가 카메라를 위치 추정해야 한다. 평가 영상이 훈련 점·포즈·NCSN 타깃이나 파라미터 선택에 들어가지 않도록 관리한다.
- Ray 축과 실제 오차 축을 비교하려면 독립 기하에서 정의한 대응점과 초기 Ray로 오차를 평행·수직 성분으로 분해한다. 현재 좌표 전용과 Ray 모델은 학습 방식과 입력 폭도 달라, Ray 특징 자체의 효과에는 동일 너비·동일 타깃으로 정상 Ray와 0 Ray를 비교해야 한다. 경계의 인과 효과를 확인하려면 동일 프레임 조건에서 상자 규칙을 바꾸는 대조가 필요하다.
- 독립 GT 기하 후보는 구조광 참조 점군과 관측 마스크가 있는 DTU MVS다. 실제 장면의 메쉬 표면과 시점별 깊이를 같은 좌표에서 비교하는 관리된 평가로는 Replica 메쉬에서 RGB와 깊이를 렌더하는 방법이 가능하다. 기하 데이터를 확보하면 평가 영역·단위·정렬을 사전에 고정한다. [DTU MVS](https://roboimagedata.compute.dtu.dk/?page_id=36%2F) · [Replica](https://arxiv.org/abs/1906.05797)
- [기하 평가 도구](../scripts/evaluate_reference_geometry.py)는 사전 정렬한 독립 스캔 또는 표면 표본에 대한 최근접 거리와 커버리지, 행 대응이 있는 경우 이동량과 거리 변화를 계산한다. 삼각형까지의 정확한 거리는 별도 계산이 필요하다. 기존 rasterizer의 depth 출력은 불투명도·투과율로 가중한 역깊이 합이므로, 그대로 역수를 취해 GT metric depth와 대조하면 안 된다.

## 2026-11-22 · 위치 prior 계측 감사

- Prior의 목표는 순방향에서 당시 XYZ로 만들고 detach한다. 정규화 좌표에서 계산한 drift를 월드 scale로 곱한 뒤 월드 상한을 적용한다. `N`개 중심의 해석적 prior gradient는 `λ/N × (before − target)`이다. 렌더 손실과 prior를 합쳐 한 번 backward하고 기존 Adam이 한 번 step한다. `before`와 `after`의 차이는 합산 gradient와 Adam 상태가 반영된 실제 이동량이다. 같은 Adam 상태에서 prior를 끈 가상 step의 이동은 계측 범위 밖이다.
- `--diagnostics`는 같은 순방향 그래프에서 `autograd.grad(L_render, xyz, retain_graph=True)`로 렌더 위치 gradient를 구한 뒤 기존 합산 backward와 Adam step을 수행한다. 클립 전 제안, 적용 목표 차이, 렌더·prior gradient, 전후 XYZ, 실제 이동과 고정 Ray 성분을 Gaussian 행별 NPZ로 저장한다. 이 옵션의 별도 역전파와 저장 비용은 GPU 파일럿에서 확인해야 한다. 기존 집계 로그는 합산 gradient와 해석적 prior의 차로 렌더 gradient를 추정한다.
- 방향은 `target − before`와 `−render_grad`를 비교한다. 어느 한 norm이 `1e-12` 이하면 cosine에서 제외하고 행 수를 기록한다. `radii > 0`으로 raster 활성 행을 구분한다. 이 판별은 가려짐 또는 최종 픽셀 기여도를 판정하지 않는다. JSONL의 각 step에 학습 뷰, cosine 히스토그램, 음수 비율, near-zero 행 수, norm 분위수와 상한 적용률이 들어간다. 초기화 Langevin의 경계·frustum 제안 거부와 학습 prior의 길이 상한은 서로 다른 연산이다.
- Prior는 첫 densification 전의 원래 행에서만 실행한다. Count-matched B0 비교에서 초기 중심을 줄이는 경우 고정 Ray도 같은 원본 행 번호로 줄인다. 체크포인트 재개 후 행 재매핑은 지원 범위 밖이다.
- 학습 Ray는 잡음을 독립으로 더한 teacher anchor에서, 추론 Ray는 공통 초기 후보에서 고른다. 두 경우 카메라 중심과 anchor를 잇는 단위 방향이지만 anchor의 분포가 다르다. Guided 중에도 초기 Ray가 고정되며 SfM 관측 track과 occlusion은 반영하지 않는다. 저장된 로그는 학습 step의 집계만 포함하므로 특정 held-out 뷰의 악화를 특정 Gaussian이나 방향 충돌에 귀속할 수 없다. [기존 r=2 분석](../runs/bonsai-guided-analysis-7s0aeyc5/summary.json)

## 2026-11-23 · 적용 시점 Ablation

보관 Guided는 10~500 iteration에서 10회 간격으로 50번 적용했다. 첫 density 호출은 600 iteration이다. A1·A2·A3는 같은 주기로 50·200·599까지 허용한다. 학습 루프는 첫 density 호출부터 고정 Ray Prior 적용을 거부한다. 자세한 입력 해시, 관측 결과, 새 계측과 검증 범위는 [적용 시점 보고서](PRIOR_SCHEDULE.md)에 정리했다.
