# 희소 뷰 3D Gaussian Splatting에서 NCSN을 이용한 초기 중심 위치 보정

메타버스컴퓨팅 기말 연구 보고서 · 2026-11-23

**검증 상태** · 신규 GPU 실험과 후속 검증을 모두 완료했다.

## 초록

Known-pose sparse-view 3D Gaussian Splatting에서 SfM 중심을 유지하거나 Noise Conditional Score Network(NCSN)로 한 번 보정한 뒤 동일한 렌더링 최적화를 수행했다. 기존 Bonsai 8뷰 same-scene teacher 비교에서 보정은 3개 seed 평균 +0.854 dB를 얻었다. 206,613점의 Bonsai dense 초기화와 Kitchen 전이에서는 이득이 조건에 따라 달랐다. 마지막 검증은 Kitchen에서 초기 손실 gradient와 이동 방향을 비교하고, 이동량을 통제한 무작위 대조로 방향의 이득을 검증하며, Bonsai의 시작 점군 및 속성을 고정하고 후속 학습 뷰 수를 바꾼다. Kitchen에서 원본 SfM으로 초기화한 3DGS 대비 최종 PSNR은 단일 NCSN이 +0.285 ± 0.275 dB, 다중 NCSN이 +0.095 ± 0.105 dB였다. 두 모델 모두 입력 8뷰의 초기 평균 렌더 손실은 증가했다. 이동량 일치 Random을 사용한 방향 검증에서는 단일 모델이 사전 기준을 충족했다. Bonsai의 보정 이득은 8뷰에서 가장 컸으며 뷰 수에 따라 단조롭게 변하지 않았다. 최종 판단은 렌더 지표에 한정한다.

## 1. Introduction

3D Gaussian Splatting(3DGS)은 카메라별 렌더와 관측 이미지의 차이를 최소화하여 중심·색·형상·불투명도를 최적화한다. 관측 뷰가 적으면 여러 3D 위치가 비슷한 입력 투영을 만들고, SfM의 색과 중심은 일부 영역에 집중될 수 있다. 이 연구는 기존 SfM 점 순서와 속성을 보존하면서 초기 XYZ만 보정하여 이후 최적화의 경로가 달라지는지 검증한다.

세 최종 질문은 초기 입력 손실에 대한 NCSN 이동 방향의 정렬, 이동만으로 설명할 수 없는 방향의 추가 효과, 그리고 831개 희소 점을 고정했을 때 학습 이미지 수와 보정 효과의 관계다. 이 비교는 점군 생성·추가 파일럿과 별개로 해석한다.

## 2. Related Work

원본 3DGS는 SfM 점에서 시작하고 Gaussian 속성의 경사 최적화와 적응형 밀도 제어를 결합한다. Few-shot 환경에서 FSGS는 새로운 Gaussian의 배치와 가상 뷰 기하 정규화를 결합한다. 본 연구의 초기화 대조는 후속 렌더 최적화를 그대로 사용하며 시작 시 고정된 행의 XYZ만 조작한다. [Kerbl et al., SIGGRAPH 2023](https://arxiv.org/abs/2308.04079) · [Zhu et al., ECCV 2024](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/5583_ECCV_2024_paper.php)

NCSN은 가우시안 잡음 수준별 데이터 밀도의 로그 gradient를 추정하고, 큰 잡음에서 작은 잡음으로 Langevin 이동을 적용한다. Score-Based Point Cloud Denoising은 관측 점군에서 학습한 score를 사용해 표면에 가까운 점 위치를 추정한다. 본 실험의 좌표 모델은 teacher Gaussian 중심 분포를 학습하고, 최종 판단의 대상은 렌더링 품질이다. [Song and Ermon, NeurIPS 2019](https://arxiv.org/abs/1907.05600) · [Luo and Hu, ICCV 2021](https://openaccess.thecvf.com/content/ICCV2021/html/Luo_Score-Based_Point_Cloud_Denoising_ICCV_2021_paper.html)

## 3. Methodology

(y)를 모델의 정규화 좌표, (x)를 월드 좌표로 둔다. (y_sigma=y_0+sigmaepsilon)의 표준 잡음을 DSM으로 추정하고 (s_	heta(y_sigma,sigma)=-hatepsilon_	heta/sigma)로 score를 구한다. 기존 sampler는 (y'=y+rac h2s_	heta+sqrt h z)를 사용하며, (h=0.15sigma^2)와 입력 뷰 frustum 및 범위 판정을 적용한다. 최종 월드 좌표에 (lambda=0.25)로 보간한다. Score-off는 같은 seed의 noise-only 경로를 유지한다. 모델의 유효 입력은 정규화 XYZ와 log σ다. Kitchen 단일 모델은 Bonsai 프레임을 거쳐 보관 정규화를 적용하고, 다중 모델은 Bonsai·Counter·Room 소스 teacher로 학습한 정규 좌표 모델을 사용한다. 두 모델에는 Kitchen dense teacher가 없으며 전체 장면에서 등록된 포즈를 사용한다. [분할·해시·설정](config.json)

(L=rac18sum_v [0.8 L_{1,v}+0.2(1-SSIM_v)])의 위치 gradient (g_i)는 원본 SfM에서 계산한다. 부호 정렬은 이동 (d_i)와 (-g_i)의 cosine으로, 일차 손실 변화는 (alphasum_i g_i^	op d_i)로 측정한다. α=0, 0.1, 1.0에서 실제 손실을 구한다. 이는 최적화와 densification을 거친 novel-view PSNR과 별개의 지표다.

각 Gaussian은 원본 점으로부터 SH 색·kNN 기반 scale·회전·opacity를 초기화하고 arm에 맞춰 XYZ만 복사한다. E2에서 B와 D의 공통 기하학적 마스크와 점별 길이를 검증한다. 무작위 방향은 정규벡터를 정규화해 생성하고 입력 frustum 및 bounds를 통과한 점에 적용한다. E3의 B는 같은 seed에서 네 학습 뷰 수에 동일하게 적용한다. 알려진 포즈와 RGB의 학습/평가 분할을 고정하고 1,000회 3DGS, 기본 Adam과 densification을 사용한다. 최종 Gaussian 수는 렌더 시점의 PLY와 최종 density 처리 후 checkpoint를 각각 기록한다. [재현 방법](REPRODUCE.md)

## 4. Experiments & Results

### 4.1 보관 실험

| 조건 | 기준 PSNR / SSIM | NCSN 또는 개입 PSNR / SSIM | 해석 범위 |
| --- | ---: | ---: | --- |
| Bonsai 8뷰, 831점, seed 0–2 평균 | 14.452 / 0.45181 | 15.306 / 0.46963 | 같은 장면 255뷰 teacher |
| Bonsai 255뷰, 206,613점, λ=.25, seed 0 | 25.914 / 0.85847 | 25.571 / 0.84233 | 고정 scale, dense SfM |
| Kitchen 8뷰, 875점, 단일 모델, seed 0 | 16.351 / 0.42406 | 16.611 / 0.42976 | Score-off 16.548 / 0.42541 |
| Kitchen 8뷰, 875점, 다중 모델, seed 0 | 16.351 / 0.42406 | 16.697 / 0.42828 | Score-off 16.878 / 0.42891 |
| Bonsai 600회 점 삽입, seed 0 | 14.827 / 0.45373 | 14.061 / 0.44170 | 중간점 14.081 dB, 이동량 일치 Random 14.436 dB |

Same-scene 보정의 B−A는 +0.854 ± 0.408 dB였고 B−Score-off는 +0.432 ± 0.339 dB였다. 이 실험의 teacher는 입력 8장 외 Bonsai RGB 247장에 의존했다. Dense SfM 비교의 비영 λ 전체가 원본 아래였으며 8뷰 결과와 dense 결과를 비교할 때는 초기 점군의 차이도 반영된다. Kitchen 보관 단일 모델의 원본 대비 평균은 +0.261 dB였지만 뷰별 중앙값은 −0.064 dB였다. 다중 모델은 원본을 앞섰고 Score-off에 −0.181 dB였다. [보관 결과 감사](audit/REPORT.md) · [보관 seed 통계](../bonsai-teacher-ablation-p9xduab4/seed_statistics.csv) · [Kitchen 실패 렌더](figures/historical_kitchen_worst.png) · [Bonsai dense 비교](figures/historical_bonsai_dense_median.png) · [Bonsai 8뷰 개선 사례](../../runs/bonsai-teacher-ablation-p9xduab4/seed-0/render_largest_B_minus_A.png) · [Bonsai 8뷰 실패 사례](../../runs/bonsai-teacher-ablation-p9xduab4/seed-0/render_smallest_B_minus_A.png)

### 4.2 E1 · Kitchen 초기 Gradient 정렬

single_scene의 음수 cosine 비율은 50.0%, 평균 cosine은 -0.019였다. α=.1/1의 실측 손실 변화는 +2.30595e-05/+0.000686791이고 입력 8뷰 중 손실이 감소한 뷰는 3/2개였다. 길이를 맞춘 Random의 ΔL은 -0.000115745/-0.001175였다. NCSN의 일차 예측은 +4.8494e-06/+4.8494e-05였다.

multi_scene의 음수 cosine 비율은 47.9%, 평균 cosine은 +0.034였다. α=.1/1의 실측 손실 변화는 +4.00841e-06/+0.000463061이고 입력 8뷰 중 손실이 감소한 뷰는 4/4개였다. 길이를 맞춘 Random의 ΔL은 -0.000116125/-0.00113316였다. NCSN의 일차 예측은 -1.65278e-05/-0.000165278였다.

[점별 계측과 α별 손실](E1_gradient_alignment/REPORT.md)

### 4.3 E2 · Kitchen Matched-displacement Ablation

**주 비교 · 원본 SfM 초기화 3DGS(A)와 NCSN 초기화 3DGS(B).** 두 군은 같은 초기 Gaussian 속성과 1,000회 학습을 사용했다. 아래 수치는 3개 seed의 평균이며, ΔPSNR의 ±는 짝지은 차이의 표본 표준편차다.

| Kitchen 8뷰 | 원본 3DGS PSNR (dB) | NCSN 초기화 PSNR (dB) | ΔPSNR (dB) | ΔSSIM |
| --- | ---: | ---: | ---: | ---: |
| 단일 Bonsai NCSN | 16.671 | 16.957 | +0.285 ± 0.275 | +0.00161 |
| 다중 장면 NCSN | 16.552 | 16.647 | +0.095 ± 0.105 | +0.00350 |

**방향 검증 · 이동량 일치 Random(D).** B−D는 같은 거리에서 방향이 추가로 기여했는지 평가한다.


single_scene의 B−D는 +0.608 ± 0.218 dB였고 3/3 seed가 양수였다. 평균 B−A는 +0.285 dB, B−C는 +0.390 dB였다. 원본 대비 평균 SSIM 차이는 +0.00161였다. 사전 판정 기준을 충족했다.

multi_scene의 B−D는 +0.142 ± 0.124 dB였고 3/3 seed가 양수였다. 평균 B−A는 +0.095 dB, B−C는 +0.096 dB였다. 원본 대비 평균 SSIM 차이는 +0.00350였다. 사전 판정 기준을 충족하지 못했다.

사전 기준은 평균 B−D ≥ +0.15 dB, 양의 B−D가 ≥2/3 seeds, 평균 B−A > 0 dB, 평균 B의 SSIM ≥ 평균 A의 SSIM이다. 실험 단위는 Kitchen의 seed이며 장면은 한 개다. [seed별·뷰별 대비와 사전 판정](E2_matched_random/REPORT.md)

### 4.4 E3 · Bonsai View-count Controlled Ablation

8뷰의 ΔPSNR은 +0.281 ± 0.457 dB, ΔSSIM은 +0.01092 ± 0.00551였다.

32뷰의 ΔPSNR은 -0.034 ± 0.137 dB, ΔSSIM은 +0.00049 ± 0.00154였다.

128뷰의 ΔPSNR은 -0.053 ± 0.124 dB, ΔSSIM은 +0.00121 ± 0.00446였다.

255뷰의 ΔPSNR은 +0.062 ± 0.151 dB, ΔSSIM은 -0.00055 ± 0.00372였다.

평균 PSNR 보정 효과는 뷰 수가 커질 때 증감 방향이 관측 수 구간에 따라 달랐다. 255−8뷰의 효과 차이는 -0.219 dB였다.

831점의 초기화와 37개 평가 카메라를 고정한 채 8·32·128·255뷰를 중첩한다. 원본과 보정군의 뷰별 분포 및 수렴 스냅샷을 함께 비교한다. 이 결과의 255뷰는 전체 SfM을 dense로 재구성한 보관 조건과 초기화가 다르다. [뷰 수별·반복 seed별 비교](E3_view_count/REPORT.md)

## 5. Discussion

**초기 위치 보정의 이점.** Same-scene Bonsai 831점 실험은 평균 PSNR·SSIM의 개선을 지지한다. Dense SfM을 사용하는 Bonsai에서는 고정-scale 보정도 원본에 미치지 못했다. Kitchen의 기존 on/off 순위는 두 모델에서 달랐다. 초기 위치 보정의 이득은 초기화와 장면에 의존했다.

**렌더링 손실과 Score 방향.** DSM은 teacher 중심 분포의 score를 학습한다. 초기 입력 렌더 손실의 gradient는 현재 카메라, Gaussian footprint, 색·불투명도, 가림과 합성의 영향을 받는다. NCSN의 최종 이동에도 확률적 sampler와 기하학적 거절이 반영된다. 따라서 cosine 분포, 점별 내적의 합, 유한 이동의 실제 손실과 최종 품질을 각각 해석한다. [E1 근거](E1_gradient_alignment/REPORT.md)

**무작위 이동과 학습 뷰 수.** 보관 Kitchen의 Score-off는 B와 길이가 서로 다르므로 B−C에 방향과 이동 규모가 함께 반영된다. E2의 B−D는 공통 기하학적 마스크의 유효 영역에서 방향 효과를 분리한다. E3는 뷰별 평균 노출 횟수가 달라지는 고정 1,000-step 조건이며, 동일 초기화에서 제공하는 관측 수가 달라지는 효과를 평가한다. [E2](E2_matched_random/REPORT.md) · [E3](E3_view_count/REPORT.md)

**Densification 이후 유지 여부.** 보관 Bonsai 8뷰 same-scene 비교의 최종 이득은 기본 densification을 거친 후에도 관측됐다. 이 궤적만으로 densification이 개선의 원인인지 판별할 수 없다. Bonsai의 별도 Gradient Agreement 파일럿은 Hard gate가 r=1에서는 기존 prior보다 +0.765 dB, r=2에서는 −0.235 dB였다. 적용 시점과 강도가 함께 달라지고 같은 seed 재실행에서 기준 대비 부호도 바뀌었다. [기존 gradient gate 실험](../../docs/GRADIENT_AGREEMENT.md)

**장면 전이가 불안정한 이유.** Canonical 변환은 장면의 중심·척도·방향을 맞추지만 물체별 대응과 가림은 좌표 입력에서 복원하기 어렵다. Kitchen 교란 SfM의 CPU 진단에서 다중 모델의 DSM은 3.907, 영 노이즈 예측은 2.977이었다. 이는 그 합성 교란 조건에서 얻은 진단이다. 장면 간 좌표 모호성, teacher 분포와 실제 초기 오차의 불일치, 과한 변위는 가능한 설명이며 인과 효과를 따로 확인하지 않았다. Bonsai·Counter·Room 장면 분리 회귀에서도 세 fold 모두 국소 모델이 무보정보다 RMSE가 높았다. 이 결과는 별도 회귀와 선택된 참조 트랙에 한정된다. [좌표 모델 진단](../../ncsn-diagnosis/REPORT.md) · [장면 분리 검증](../../docs/SOURCE_ONLY_NCSN_REFINEMENT.md)

**신규 Gaussian 추가의 성능 하락.** 600회 삽입 파일럿에서 Score 방향은 중간점과 이동량 일치 Random 모두에 뒤졌다. 별도 단일 seed 실험에서 신규 중간점의 초기 alpha를 0.05로 제한하자 원래 중간점군보다 +0.659 dB를 회복했지만 동일 실행의 vanilla보다 −0.435 dB였다. alpha를 고정하고 신규 scale을 절반으로 줄이자 비교군 대비 −0.184 dB였다. 이 결과는 초기 opacity와 footprint가 신규 점 삽입의 성능 변화에 관련된다는 단서이며, NCSN 방향이나 생존 점 수 하나로 원인을 확정할 수 없다. 8·32뷰의 별도 midpoint 파일럿은 후속 관측 수에 따라 삽입 효과가 달랐으나 새 점의 실제 위치와 부모가 서로 달랐다. [Densification 및 속성 대조](../../docs/NCSN_GUIDED_DENSIFICATION_REPORT.md) · [파일럿 실패 렌더](figures/historical_densification_worst.png)

## 6. Conclusion & Limitations

같은 장면의 추가 RGB로 학습한 위치 prior는 Bonsai의 희소 초기화에서 후속 렌더 품질을 높일 수 있었다. Dense SfM의 모든 시험 λ와 신규 Gaussian 삽입 방향에서는 이득이 확인되지 않았다. Kitchen의 보관 전이 비교만으로 안정적인 방향 우위를 뒷받침하기 어렵다. 최종 검증에서 Kitchen 단일 모델의 이득은 이동 크기를 맞춰도 유지됐으며, 초기 평균 렌더 손실이 증가한 상태에서도 나타났다. 다중 모델은 사전 판정 기준에 미달했다. Bonsai에서 시작 SfM을 고정하면 8뷰의 평균 이득이 가장 컸고 32·128뷰에서 낮아진 뒤 255뷰에서 소폭 양수였다. 전체 장면 등록 포즈, 두 장면의 렌더 평가, 세 seed, 1,000-step 한정 예산과 독립 3D GT의 부재가 해석 범위를 정한다. 평가된 렌더 지표로 표면 위치 정확도 향상이나 장면 간 일반화를 주장할 수 없다.

**Future Work.** 별도의 독립 기하 GT에서 중심 오차와 표면 coverage를 측정하면 렌더 개선의 기하적 의미를 분리할 수 있다.

[통합 정량 CSV](FINAL_RESULTS.csv) · [실행 및 검증 재현](REPRODUCE.md)
