# NCSN 기반 3D Gaussian Splatting 위치 탐색 연구 명세

- 영문 가제: Camera-Aware Anisotropic Score-Based Gaussian Position Estimation for 3D Gaussian Splatting
- 목적: 메타버스컴퓨팅 기말 프로젝트의 연구 설계 및 Codex CLI 구현 인계
- 문서 범위: 초기 중심 위치 추정의 연구 가설 및 구현 명세.
- 기본 범위: 정적 객체/장면, 알려진 카메라 내부·외부 파라미터, 다중 시점 RGB 이미지. 중심 좌표에 집중한다.

실측 결과는 [Kitchen·Bonsai 최종 통제 실험](runs/final_ncsn_validation_20261123/FINAL_REPORT.md)과 [Toybus 신규 가우시안 배치 후속 실험](runs/co3dv2_toybus_view_sweep/REPORT.md)에 기록한다. Toybus에서 바꾼 6·12·24뷰는 NCSN의 사전 학습 관측 수이며, 3DGS 복원에는 모든 군에서 같은 6뷰를 사용했다. [통합 연구 요약](CHATGPT_RESEARCH_SUMMARY.md)

## 1. 연구 동기와 핵심 질문

기존 3D Gaussian Splatting(3DGS)은 높은 품질과 빠른 렌더링을 제공하지만, 2D 이미지의 재구성 오차를 최소화한다고 해서 실제 3D 위치가 유일하거나 정확하게 결정되는 것은 아니다. 관측 시점이 부족하거나 텍스처가 적으면 초기 SfM 점이 부족할 수 있고, 학습 중 잘못된 깊이의 가우시안이나 floater가 생길 수 있다.

본 연구는 가우시안 중심을 찾는 과정을 확률적 위치 탐색 문제로 재해석한다. 충분한 다중 시점으로 최적화한 여러 3DGS의 중심 좌표를 pseudo-clean data로 이용해 Noise Conditional Score Network(NCSN)를 사전 학습한다. 새로운 장면에서는 관측 이미지와 카메라 정보를 조건으로 score를 예측하여 가우시안의 초기 위치를 생성하거나 기존 위치를 보정한다. 렌더링에 필요한 나머지 속성 및 최종 미세조정은 기존 3DGS가 담당한다.

연구 가설:
- H1: 이미지 조건부 score를 사용하면 동일한 sparse-view 입력에서 랜덤 초기화 또는 SfM 초기화만 사용한 3DGS보다 좋은 위치 후보를 얻을 수 있다.
- H2: 카메라 관측 불확실성에 맞춘 비등방성 noise로 학습한 score가 동일한 총 noise 에너지의 등방성 방식보다 실제 위치 오류를 더 잘 복원할 수 있다.
- H3(선택): 학습 중 score 보정을 주기적으로 적용하면 초기화만 개선한 경우보다 floater나 수렴 과정이 개선될 수 있다.

이들은 검증할 가설이지 달성한 성과가 아니다. 높은 좌표 밀도가 좋은 렌더링을 보장하지 않는다. 밀집/커버리지 문제는 별도의 한계로 평가한다.

## 2. 원본 3DGS의 이론적 배경

### 2.1 가우시안 표현

가우시안 i의 파라미터: 중심 μ_i ∈ R³, 양의 scale s_i ∈ R³, 회전 R_i, opacity a_i, 시점 의존 색상 c_i(Spherical Harmonics). 3차 SH는 RGB에 대해 48개 계수이며 quaternion 회전 표현을 사용하면 일반적으로 59개 학습 파라미터를 가진다.

Σ_g,i = R_i diag(s_i²) R_iᵀ

G_i(x) = exp[-(x-μ_i)ᵀ Σ_g,i⁻¹ (x-μ_i)/2]

G_i는 렌더링 영향 범위를 나타내는 비정규화 함수이며 중심 위치의 확률 분포 그 자체가 아니다. Σ_g는 물체를 표현하는 가우시안의 공분산이다. 아래의 Σ_noise와 반드시 구분한다.

### 2.2 초기화, 투영과 최적화

원본 3DGS는 보통 SfM(COLMAP)의 특징점 매칭과 삼각측량에서 추정한 sparse point cloud로 중심 좌표를 초기화한다. 랜덤 초기화도 가능한 비교 조건이다. 카메라 포즈는 이미 확보되었다고 가정한다. 본 연구가 카메라 포즈 추정까지 대체하는 것은 아니다.

world-to-camera: x_c = R_v x + t_v = (X_c,Y_c,Z_c)

projection: π_v(x) = (f_x X_c/Z_c + c_x, f_y Y_c/Z_c + c_y)

투영 공분산은 국소 선형화에서 Σ_2D ≈ J_v Σ_g J_vᵀ (J_v는 world 좌표에 대한 투영 Jacobian). 2D 가우시안의 픽셀별 불투명도 α_i(u)는 가우시안 응답과 a_i로 계산한다. 깊이 순으로 정렬하고 alpha blending 한다.

C(u) = Σ_i c_i α_i(u) ∏_{j<i}(1-α_j(u)) + C_bg ∏_j(1-α_j(u))

L_render = (1-λ)L1(I_render,I_gt) + λ L_D-SSIM(I_render,I_gt)

미분 가능한 rasterizer를 통해 중심과 나머지 속성을 공동 최적화한다. 단순화한 SGD 중심 업데이트는 μ ← μ - η∇_μ L_render 이고 실제 구현은 Adam을 사용한다.

Adaptive Density Control: 화면 평면 중심 gradient 크기의 누적 평균과 scale을 기반으로 작은 가우시안을 clone하거나 큰 가우시안을 split한다. Split은 원래 가우시안의 분포에서 새 중심을 샘플링한다. 낮은 opacity 등의 조건은 pruning에 사용한다. 따라서 초기 점의 수와 최종 가우시안의 수가 동일하지 않다.

### 2.3 깊이 방향 불확실성의 기하학적 근거

카메라 중심 o_v = -R_vᵀ t_v, 정규화 ray d_v = (μ-o_v)/||μ-o_v||.

같은 camera ray 위에서 양의 깊이를 유지하며 이동하면 π_v(o_v + r d_v)는 일정하다. 따라서 투영 중심의 Jacobian은 J_v d_v = 0을 만족한다. 단일 카메라에서는 ray 방향 위치를 투영 중심만으로 구별할 수 없다. 반대로 ray에 수직인 방향은 투영 좌표가 변한다.

다만 전체 렌더링 gradient가 ray 방향에서 항상 0인 것은 아니다. 투영 크기, 깊이 정렬, 가림, 색상 등의 영향이 남는다. 또한 여러 관측 시점의 ray가 교차하면 깊이 모호성이 크게 해소될 수 있다. 따라서 실제 위치 오류가 ray 방향에 집중된다는 주장은 먼저 분석해야 한다.

## 3. NCSN: Score-based Generative Modeling

### 3.1 목표 분포

C = (입력 이미지 집합 I, 카메라 파라미터 P, 필요하면 고정 anchor/ray 및 관측 가능한 scene 정보).

X_0 = {μ_1,...,μ_N}: 정상적인 중심 집합. 목표는 p_data(X_0 | C)의 noisy 분포 score를 학습하는 것이다. 첫 구현에서는 고정 수의 좌표를 표본 추출하거나 가우시안별/국소 patch별 score를 사용한다. 순서 없는 집합에는 permutation-equivariant 구조가 적절하다. 개별 좌표 marginal의 score만 학습하는 구현과 집합의 joint score 학습은 서로 다르다.

NCSN은 score ∇_x log p_σ(x|C)를 추정한다. score 크기 자체를 최대화하는 것이 아니다. 그 방향은 국소적으로 log density를 증가시키며, Langevin dynamics는 stochastic sampling을 수행한다. 높은 밀도에 모든 점을 몰아넣는 것은 의도하지 않는다.

### 3.2 등방성 noise와 DSM

ε ~ N(0,I), σ > 0

x_t = x_0 + σ ε
q_σ(x_t | x_0,C) = N(x_0, σ²I)

∇_{x_t} log q_σ = -(x_t-x_0)/σ² = -ε/σ

L_DSM = E[ σ² ||s_θ(x_t,σ,C) + ε/σ||² ]

여러 noise level을 사용해 공유 score network를 학습한다. 학습 시 clean coordinate를 직접 복원하는 MSE와 DSM은 구별한다. 위 DSM의 최적해는 조건부 noisy marginal의 score이다. 이는 DDPM의 VP forward chain을 그대로 사용하는 방법이 아니라 가산 noise를 사용하는 NCSN 방식이다.

### 3.3 Annealed Langevin Dynamics

높은 σ에서 낮은 σ로 순차적으로 sampling한다. 한 noise 수준의 단순 업데이트는 다음과 같다.

x ← x + (h/2) s_θ(x,σ,C) + √h z, z ~ N(0,I)

h를 σ에 비례해 스케줄할 수 있다(예: h = base_step × σ²/σ_min², 안정성은 검증 필요). 초기 샘플은 관측 가능한 bounding volume 내 랜덤 점 또는 공정한 초기 점 집합으로 시작한다. 최대 noise가 데이터 분포의 크기에 비해 충분한지 확인한다. 경계 clipping을 사용하면 엄밀한 sampling 성질이 변할 수 있으므로 기록한다.

## 4. 제안: 카메라 방향 기반 비등방성 NCSN

### 4.1 Single-view/anchor 기반 noise 설계

핵심은 world xyz축의 고정 방향이 아니라 관측 ray를 기준으로 방향별 noise 표준편차를 다르게 하자는 것이다.

참조 카메라의 고정 픽셀/anchor로부터 unit ray d를 계산한다. P_parallel = ddᵀ, P_perp = I - ddᵀ.

A = a_parallel² P_parallel + a_perp² P_perp
Σ_noise = σ² A
σ_parallel = σ a_parallel, σ_perp = σ a_perp

a_parallel > a_perp > 0. Forward noise는 다음과 같다.

B = σ(a_parallel P_parallel + a_perp P_perp)
x_t = x_0 + B ε, ε ~ N(0,I)

B Bᵀ = Σ_noise.

참조 ray 방향에는 큰 교란을, 수직 방향에는 작은 교란을 가한다. 수직 noise를 정확히 0으로 두면 full 3D 공분산이 singular하므로 첫 실험에서는 양수로 유지한다. ray 방향만 학습하는 1D depth 모델은 별개 방법이다.

공정한 비교를 위한 trace(A)=3 조건: r = a_parallel/a_perp, a_perp = √(3/(r²+2)), a_parallel = r a_perp. r=1은 isotropic, r=2 및 4는 탐색할 예시. 모든 방법에서 E||noise||²=3σ²를 유지한다.

중요한 구현 제약: 기본 수학에서는 C에 포함된 anchor/ray를 학습 및 sampling 동안 고정한다. 매번 noisy 좌표나 미관측 clean 좌표에서 재계산하는 방식은 같은 조건부 분포를 모델링하는 것이 아닐 수 있으므로 별도 실험으로 다룬다. 학습에서는 알려진 clean 가우시안을 참조 픽셀에 대응시킬 수 있지만, 추론에서는 입력 픽셀/patch/초기 anchor에서 동일한 규칙으로 ray를 정해야 한다. 정답 좌표를 추론에 사용하면 안 된다.

### 4.2 Anisotropic DSM

q(x_t | x_0,C)=N(x_0,Σ_noise)

s_target = -Σ_noise⁻¹(x_t-x_0) = -B⁻ᵀ ε

L_DSM_aniso = E[ ||Bᵀ s_θ(x_t,σ,A,C) + ε||² ]

위 loss는 조건별 고정 양의 정부호 Σ_noise에 대한 whitened DSM이다. 작은 분산 축의 score 크기 때문에 loss가 과도하게 커지는 것을 완화한다. r=1이면 등방성 σ² 가중 DSM과 일치한다.

실장 시 B 또는 Σ_noise를 명시적으로 역행렬로 계산하기보다 linear solve/Cholesky를 사용한다. 대안으로 네트워크가 standardized noise ε_hat을 예측하고 score = -B⁻ᵀ ε_hat으로 변환할 수 있다. 이 경우 loss는 E||ε_hat-ε||²이다.

### 4.3 Sampling과 denoising

고정 A에 대해 preconditioned Langevin update를 사용할 수 있다.

x ← x + (h/2) A s_θ(x,σ,A,C) + √h A^(1/2) z

동일한 covariance preconditioner를 drift와 stochastic term에 일관되게 적용한다. A=I일 때 일반 ALD로 환원된다. A가 위치에 따라 변하면 이 식을 엄밀한 posterior sampler라고 주장하지 않는다(추가 보정 조건 필요).

단일 단계 보정 후보(고정 Σ_noise의 Tweedie identity):

x_hat = x_t + Σ_noise s_θ(x_t,σ,A,C)

정확한 score일 때 x_hat은 조건부 posterior mean E[x_0|x_t,C]이다. 이는 확률적 샘플 하나나 실제 최적 렌더링 위치와 동일하지 않다. 첫 refinement 실험에는 ALD 전체보다 이 식이 간단할 수 있다. x_t가 실제 3DGS 오류인 경우 forward noise 분포와 다를 수 있으므로 성능 보장은 없다.

### 4.4 다중 시점 불확실성 확장(선택)

카메라 v의 world-coordinate projection Jacobian:

J_v = [[f_x/Z_c, 0, -f_x X_c/Z_c²], [0, f_y/Z_c, -f_y Y_c/Z_c²]] R_v

여러 가시 카메라에서 관측 정보 행렬 H_i = Σ_v w_iv J_ivᵀ J_iv 를 구성한다. w_iv는 유효한 투영, 가시성, 신뢰도 또는 픽셀 관측 분산을 반영한다. 픽셀 오차가 동일 등방성이라는 가정에서 단순화한 기하학적 정보 행렬이며 실제 렌더링 Hessian/Fisher와 동일한 것은 아니다.

A_i ∝ (H_i + δI)⁻¹, trace(A_i)=3으로 정규화.

작은 고유값 방향에는 큰 noise를 부여하며 고유값 상·하한을 두어 ill-conditioning을 완화한다. H를 단일 카메라의 ray보다 일반적인 불확실성 추정으로 활용한다. 처음에는 입력 이미지와 고정 anchor에서 H를 계산하며, 실제 깊이 오류와의 상관관계를 검증한다.

## 5. 다중 시점 이미지를 조건으로 사용하는 방법

좌표만 입력하는 네트워크는 새 장면의 구조를 알 수 없다. 장면별 절대 xyz를 암기하는 것을 피한다.

1. 각 입력 이미지 I_v에 대해 공유 CNN encoder로 feature map F_v를 계산하고 cache한다. 초기 baseline에서는 RGB/patch 특징만 사용해도 된다.
2. 현재 noisy 좌표 x를 각 카메라에 projection한다. u_v=π_v(x).
3. bilinear interpolation(grid_sample)로 f_v(x)=F_v(u_v)를 추출한다. feature resolution에 맞는 K scaling, camera convention, align_corners를 검증한다.
4. Z_c>0, image bounds, 유효한 관측 여부를 mask한다. 가려짐(occlusion)은 별도 문제이며 frustum 안에 있다고 보이는 것으로 단정하지 않는다.
5. 유효한 feature들의 masked mean, variance, pairwise similarity, ray/depth, reference feature를 집계한다. 유효 관측 수와 mask도 모델에 제공한다. 유효 관측이 0이면 별도 처리한다.
6. 선택적으로 현재 좌표 주변 또는 참조 ray의 여러 depth 후보에서 feature agreement를 계산하여 방향 정보를 보강한다(cost-volume 개념).
7. score MLP/PointNet 계열 모델에 normalized xyz, log σ embedding, 집계 feature, ray/A 및 필요하면 주변 좌표를 제공하고 3D score를 출력한다. 학습 시 조건 이미지 자체는 noise에 독립적으로 고정하고, feature sampling 위치만 noisy x에 따라 변경한다.

입력 예시: xyz [B,N,3], camera matrices [B,V,...], image features [B,V,D,H,W], sampled feature [B,N,V,D], aggregate [B,N,D_agg], noise level [B,1], A [B,N,3,3], output [B,N,3]. 구체적 차원은 기존 저장소와 GPU 환경을 확인하여 설정한다.

비교용 비학습 방법으로 multi-view feature variance/photometric cost를 최소화하는 depth 후보 선택을 포함할 수 있다. 단순한 기하학적 방법보다 NCSN이 실제 이점을 제공하는지 확인하는 것이 중요하다.

## 6. 데이터 구성 및 학습 계획

- 가능하면 정답 mesh 및 camera pose를 제공할 수 있는 합성 객체 데이터부터 시작한다. 데이터셋의 mesh 제공 여부와 사용 조건을 실제 확인한다. NeRF Synthetic 형식의 이미지/카메라 포즈가 있다는 이유만으로 mesh가 포함되어 있다고 가정하지 않는다.
- 사전 학습 장면마다 충분한 시점으로 기존 3DGS를 학습하여 pseudo-clean 중심, 선택적으로 covariance/opacity, 카메라 정보, RGB를 저장한다. .ply의 xyz를 읽고 log-scale/opacity logit/quaternion 등 raw 저장 형식은 실제 저장소 코드에 맞춰 해석한다.
- train/validation/test를 장면 또는 객체 단위로 분리한다. 같은 객체의 좌표를 여러 번 교란한 데이터를 무작위로 train/test에 나누는 방식은 일반화 검증이 아니다.
- score 학습에 사용하는 C는 평가할 sparse-view 조건과 비슷해야 한다. teacher는 학습 객체의 많은 이미지로 제작하지만, student에는 그중 선택한 적은 입력 이미지와 카메라 정보만 제공한다.
- test 객체의 dense-view teacher나 GT mesh는 평가 목적으로만 별도 준비한다. 최적화/초기화/좌표 정규화/범위/하이퍼파라미터 선택에 test 정답을 사용하지 않는다.
- scene normalization은 관측 가능한 camera/SfM 또는 알려진 공통 데이터 규약을 기반으로 동일하게 적용하고 역변환을 저장한다. scene 단위 좌표계, world-to-camera/camera-to-world, scale 차이를 점검한다.
- 실제 오류의 방향성 분석: GT mesh가 있으면 가까운 표면까지의 displacement와 ray 평행·수직 성분을 비교한다. nearest surface correspondence의 모호성을 기록한다. 학습 checkpoint 간 lineage가 확보된 좌표는 이동을 추적할 수 있으나 단순 이동이 실제 오류라는 의미는 아니다. split/clone/prune로 생긴 점의 대응 관계를 강제하지 않는다. full-view 3DGS의 중심은 정답으로 간주하지 않는다.

## 7. 3DGS와 결합하는 두 가지 모드

### 모드 A: 중심 좌표 생성/초기화 (핵심 MVP)

다중 시점 이미지 및 카메라 → feature cache → 고정 reference pixel/anchor에서 초기 후보 구성 → NCSN ALD 또는 초기 좌표 refinement → xyz 집합 → 기존 3DGS의 scale/rotation/opacity/색 초기화 및 렌더링 최적화 → 최종 3DGS.

색은 입력에서 관측 가능한 값으로 초기화하거나 기존 구현을 따라간다. scale은 기존 근접점 거리 규칙 등 동일한 방식 사용. 나머지 파라미터 및 ADC는 우선 바꾸지 않는다. 위치도 vanilla 방식으로 최종 미세조정한다. pure-score 위치 탐색의 성능을 분리하려면 score 생성 후 위치를 고정한 ablation을 선택적으로 실행한다.

### 모드 B: 학습 중 score 기반 보정 (확장)

adam_step으로 기존 학습 수행 → 설정된 간격마다 선택된 중심에서 score를 추정 → 위치 보정 적용 → 렌더링 기반 최적화 계속.

예시: μ ← μ + κ Σ_noise s_θ(μ,σ,A,C), κ는 보정 강도. 실제 학습에는 기존 rendering update도 포함된다. 이 결합은 heuristic refinement이며 Bayesian posterior sampling으로 단정하지 않는다. NCSN은 우선 freeze한다. 위치를 수동 변경할 때 optimizer parameter 참조 및 Adam momentum state, ADC gradient 누적 상태가 일관되는지 확인하고 처리 방식을 기록한다. 모든 점에 매 iteration 적용하지 말고 주기적/부분적 보정을 우선 고려한다.

선택 연구: pseudo-clean에 대한 DSM 외에 x_hat으로 렌더링한 L_render를 추가해 score network를 미분 가능하게 fine-tune할 수 있다. 이때 기존 Gaussian의 나머지 속성을 유지하는 대응 관계가 필요하며 L_total = L_DSM + λ L_render는 순수 score 학습과 다른 목적이다. 기본 실험이 끝나기 전에는 추가하지 않는다.

## 8. 실험 설계

| ID | 방식 | 검증 목적 |
|---|---|---|
| B0 | 원본 3DGS + SfM 초기화 | 주요 기준선 |
| B1 | 원본 3DGS + 랜덤 초기화 | 초기 좌표 탐색 난이도 |
| B2 | 3DGS-MCMC (공식 구현) | noise 기반 탐색 대조 |
| B3 | 카메라 방향 noise injection + 기존 rendering gradient, score 없음 | NCSN 자체의 필요성 |
| B4 | 다중 시점 feature/cost 기반 깊이 또는 위치 초기화, score 없음 | 조건 정보만의 효과(가능하면) |
| E1 | 조건부 isotropic NCSN + 3DGS | NCSN 기본 효과 |
| E2 | 조건부 anisotropic NCSN + 3DGS | 제안 핵심 |
| E3 | E2 + 다중 시점 불확실성 A 또는 학습 중 보정 | 선택 확장, 한 번에 하나씩 분리 |

MVP 우선순위: B0, B1, E1, E2를 먼저 재현하고 B3를 포함하여 learned score의 필요성 검증. B2/B4는 자원에 맞춰 추가한다. B3는 초기화 또는 학습 중 noise를 적용하는 위치가 E2와 다를 수 있으므로 같은 단계의 direct-noise/score-off 비교를 별도로 설계한다.

통제 조건: 동일한 장면, input/test view split, 초기 점 수 및 초기 후보 생성 규칙(해당 비교에서), 해상도, renderer, 후속 최적화 iteration과 hyperparameter, gaussian budget, seed. E1/E2는 architecture, parameter count, training data, σ schedule, total noise energy, sampling step 수를 동일하게 통제한다. 방법 특성상 동일 조건이 불가능하면 차이를 명시한다. 동일 iteration과 실제 동일 wall-clock budget 비교는 구분한다. 여러 seed 평균과 변동성을 기록한다.

평가:
- held-out novel view PSNR↑, SSIM↑, LPIPS↓, 렌더링 이미지/동영상(같은 카메라 경로).
- GT mesh가 존재하면 center-to-surface 거리, threshold별 off-surface 비율(장면 scale 정규화), 표면 샘플과 Chamfer Distance 및 coverage/precision/recall. Gaussian 중심과 실제 표면은 다른 표현이므로 이 지표만으로 정확한 렌더링을 단정하지 않는다. GT depth가 있으면 depth 오차도 비교한다.
- NCSN 초기화 직후 및 최종 최적화 후의 지표를 분리하고, 초기 수렴 곡선도 기록한다.
- 사전 학습 시간과 장면별 inference/optimization 시간, peak GPU memory, Gaussian count, 렌더링 FPS를 별도 보고한다.
- 가우시안 밀집/공간 누락, 얇은 구조 보존, 투영 feature의 occlusion 실패를 시각적으로 분석한다.

가설이 실패하면 noise 방향 가정, 조건 정보, teacher bias, score/inference mismatch 및 계산 비용을 분석한다. 성능을 억지로 개선하거나 결과를 꾸미지 않는다.

## 9. Codex CLI 구현 요청 및 작업 규칙

기존 프로젝트 파일과 GPU/CUDA/PyTorch/renderer 버전, 사용할 수 있는 데이터/체크포인트, 저장 공간 및 실행 권한을 먼저 확인한다. 기존 레포가 없으면 공식 3DGS 또는 호환 renderer를 후보로 제안하고 사용 조건에 맞춰 선택한다. 실제 파일/모델/데이터가 존재한다고 가정하지 않는다.

다음 순서로 작업한다. 각 단계는 독립적으로 실행 가능한 config, script, log와 작은 smoke test를 갖춘다.

1. 원본 3DGS baseline 구동 및 저장된 PLY 검사. 작은 예제에서 렌더링 확인.
2. geometry module: projection, ray, mask, 특징 추출 구현 및 camera convention unit test.
3. score-only toy test: sphere/plane synthetic point set에서 isotropic score와 covariance-aware DSM 구현. 알려진 Gaussian 분포에서 score 부호와 수식을 검증.
4. anisotropic corruption: r 설정, A/B, trace 정규화, empirical covariance 확인. r=1일 때 동일 seed의 isotropic corruption/DSM과 일치하는지 검증. SPD 및 finite gradient 확인.
5. 학습 데이터 loader와 scene split, teacher export, condition feature cache 구현.
6. 조건부 NCSN 사전 학습 및 sampling/denoising script 구현. 학습/검증 loss 및 checkpoint 저장.
7. Gaussian center initialization hook을 추가하고 기존 3DGS baseline과 E1/E2 비교. 기존 방식은 수정 없이 실행 가능하게 유지.
8. 예산이 허용되면 B3 및 MCMC 비교, 선택적 in-loop refinement/multiview uncertainty 구현.
9. 결과를 CSV/JSON, plots, 비교 렌더링 및 영상으로 기록. README에 재현 명령과 실험 설정을 작성.

권장 모듈명(실제 저장소 구조에 맞게 변경): geometry.py, noise.py, score_network.py, train_score.py, sample_centers.py, gs_integration.py, evaluate.py, configs/, tests/. 각 변경은 작은 단위로 테스트한다. 기존 baseline 코드/사용자 파일을 불필요하게 삭제하거나 덮어쓰지 않는다. 무거운 학습 및 대규모 다운로드 전에 필요한 자원과 실행 조건을 확인한다. 실험한 결과와 실행하지 못한 항목을 구분한다.

첫 작업의 산출물: 현재 환경 및 코드를 확인한 결과, 구현 가능한 MVP 범위, 데이터 요구사항, 변경할 파일과 의존성, 재현 실험 계획. 구현할 수 없는 요소는 이유와 대체 방법을 명시한다.

## 10. 선행 연구 및 차별성

아래는 관련성이 확인된 문헌이다. 동일 방법이 없다는 사실이나 SOTA를 주장하지 않는다. 구현 전 추가 선행 연구 조사가 필요하다.

1. Kerbl et al., 3D Gaussian Splatting for Real-Time Radiance Field Rendering, SIGGRAPH 2023. https://arxiv.org/abs/2308.04079 ; 코드 https://github.com/graphdeco-inria/gaussian-splatting — 원본 Gaussian 표현, 최적화 및 ADC.
2. Song & Ermon, Generative Modeling by Estimating Gradients of the Data Distribution, NeurIPS 2019. https://arxiv.org/abs/1907.05600 ; 코드 https://github.com/ermongroup/ncsn — 다중 noise level, score matching, annealed Langevin dynamics.
3. Luo & Hu, Score-Based Point Cloud Denoising, ICCV 2021. https://openaccess.thecvf.com/content/ICCV2021/html/Luo_Score-Based_Point_Cloud_Denoising_ICCV_2021_paper.html — 3D 점의 score-based 위치 보정.
4. Kheradmand et al., 3D Gaussian Splatting as Markov Chain Monte Carlo, NeurIPS 2024. https://arxiv.org/abs/2404.09591 ; 코드 https://github.com/ubc-vision/3dgs-mcmc — Gaussian optimization을 SGLD 관점으로 해석하고 noise 주입 및 재배치 수행. 가우시안 속성에 기반한 비등방성 주입도 활용하므로 anisotropy 자체가 기여가 될 수 없다. 제안은 관측 기하에 기반한 corruption으로 neural score를 학습한다는 점이 다르다.
5. Chen et al., MVSplat: Efficient 3D Gaussian Splatting from Sparse Multi-View Images, ECCV 2024. https://arxiv.org/abs/2403.14627 — 다중 시점 feature cost volume을 이용한 중심 깊이 추정. 본 연구의 이미지 conditioning 참고.
6. Chen et al., Text-to-3D using Gaussian Splatting, CVPR 2024. https://openaccess.thecvf.com/content/CVPR2024/html/Chen_Text-to-3D_using_Gaussian_Splatting_CVPR_2024_paper.html — 3D point cloud diffusion prior를 이용한 Gaussian 기하 최적화. 3D diffusion prior 자체는 새롭지 않다.
7. Exploration Matters for Escaping the Blur Trap in 3D Gaussian Splatting, 2026 preprint. https://arxiv.org/abs/2607.17965 ; https://github.com/Chengbo-Wang/Exploration-for-GS — depth-gradient deficiency와 탐색 문제에 대한 관련 연구. 카메라 불확실성 기반 NCSN과의 차이를 본문/코드로 추가 확인할 것.

잠정 차별점: 다중 시점 관측의 기하학적 방향성을 이용해 조건부 NCSN의 noise covariance와 DSM을 설계하고, 동일한 noise 에너지에서 등방성 방식/비학습 방식과 Gaussian 중심 탐색 및 렌더링 품질을 비교한다.

## 11. 한계 및 보고서 구성

- teacher 위치가 실제 표면과 다를 수 있다. GT mesh 기반 검증이 필요하다.
- 큰 depth noise는 복원 난이도를 오히려 증가시킬 수 있다. anisotropic 방식 우월성은 미검증이다.
- 다중 시점으로 깊이 모호성이 해소되는 영역에서는 큰 ray 방향 noise가 부적절할 수 있다.
- 점 marginal score만으로는 전체 surface coverage, 점 중복 및 가변 개수 문제를 해결할 수 없다. 기존 ADC를 유지하면서 별도로 평가한다.
- 카메라 포즈 오차, occlusion, texture 부족, 반사 재질 등은 feature conditioning의 오류를 유발할 수 있다.
- 별도 NCSN 사전 학습 비용과 sampling 비용이 필요하다. 학부 프로젝트에서는 제한된 객체/해상도에서 수행한다.
- 본 명세는 가설 및 연구 설계이며 실제 저장소, 데이터, GPU 환경은 아직 확인되지 않았다. 모드 A를 MVP, 모드 B와 렌더링 joint loss를 확장으로 정한 것은 구현 부담을 줄이기 위한 제안이며 변경 가능하다.

과제 제출은 Introduction / Related Work / Methodology / Experiments & Results / Conclusion & Future Work의 논문 형식으로 작성하고, 구동 장면 YouTube 링크 및 결과 스틸 컷을 포함한다(제공된 메타버스컴퓨팅 기말고사 대체 프로젝트 안내, pp.2, 9–13).
