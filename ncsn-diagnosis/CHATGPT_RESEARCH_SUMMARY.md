# NCSN 기반 3D Gaussian Splatting 연구 요약

## 최종 세 실험 · RTX A5000 검증 완료

Bonsai 고정-scale 255-view에서 원본은 25.9140 dB / 0.85847, λ=.025/.05/.10/.25는 각각 25.8512/25.8766/25.7539/25.5710 dB였다. 약한 강도에서 손실이 작아졌고 B는 어느 강도에서도 원본을 넘지 못했다. 기존 재계산-scale λ=.25의 24.8688 dB는 역사적 대조다.

Kitchen 8뷰→35뷰 seed 0에서 원본/Bonsai Score-on/Score-off는 16.3505/16.6111/16.5482 dB였다. Score-on 이득은 원본 대비 +0.261 dB, Score-off 대비 +0.063 dB였고 원본 대비 뷰별 ΔPSNR 중앙값은 −0.064 dB였다. Kitchen dense teacher와 추가 학습 RGB는 쓰지 않았고 전체 장면 등록 pose는 사용했다. 다중 장면 Score-on/동일 조건 Score-off/예산 일치 Bonsai 단독은 16.6973/16.8780/16.7838 dB였다. 다중 장면 score가 두 대조군을 능가한다는 증거는 없다. Kitchen 추가 seed, 다른 대상 장면, 독립 기하 GT 및 LPIPS는 미검증이다. [기말 통합 분석](../docs/FINAL_NCSN_SUITE.md) · [통합 실행](../runs/ncsn-final-summary-g6onwhjq/REPORT.md)

## 후속 연구 검토 · 희소 뷰 및 오브젝트 단위 NCSN

### 연구 질문
학부 프로젝트 범위에서 **사진 8장으로 학습한 3D Gaussian Splatting의 새 시점 렌더 품질을 NCSN 기반 초기 위치 보정으로 개선**하고 싶다. 기존에는 장면 전체의 Gaussian 중심을 학습했다. 이제 **물체 단위로 학습 범위를 좁히면 처음 보는 물체에서도 도움이 될지** 검토하고 있다. 연구 방향은 아직 결정하지 않았다. 우선 기존 결과를 바탕으로 다음 실험 하나를 고르고 싶다.

### CPU 진단과 현재 모델의 한계
- 최종 SfM 초기 위치 보정에 쓴 등방성 모델의 유효 입력은 **정규화 XYZ와 log σ**다. 카메라 ray, 국소 SfM 구조, 물체 식별 정보는 모델에 들어가지 않는다. 정규화는 대략적인 위치·크기·방향을 맞춰주지만 같은 좌표에서 물체의 부품이나 표면이 대응한다는 보장은 없다.
- 다중 장면 모델의 소스 보류 DSM은 3.011에서 2.832까지 낮아졌다. 학습 예산이 같은 Bonsai 단독은 2.124였다. Kitchen의 희소 SfM을 합성 교란한 진단에서는 다중 모델의 평균 DSM이 3.907, 영벡터 예측이 2.977이었다. 이 지표는 해당 점군에서 합성 잡음을 얼마나 잘 예측하는지 나타낸다. 실제 표면이나 렌더 품질의 개선은 별도 검증이 필요하다.
- Kitchen 다중 장면 On/Off의 평균 이동은 비슷했지만 최대 이동은 0.534/0.241 월드 단위였다. 점별 이동량을 맞춘 무작위 제어와 초기 렌더 gradient는 미측정이다. 따라서 On−Off PSNR 차이를 Score 방향의 효과로만 해석할 수 없다.
- 가능한 원인은 **A. 독립적인 학습 장면 수 부족**, **B. 좌표 전용 입력의 모호성**, **C. teacher 밀도와 렌더·위치 보정 목표의 차이**다. 현재 자료는 B와 C를 후속 실험에서 우선 검토할 이유를 준다. 원인별 인과 효과는 아직 분리되지 않았다.

### 비교할 연구 방향
| 후보 | 답할 수 있는 질문 | 비용과 한계 |
|---|---|---|
| **기존 장면 체크포인트로 Kitchen 재검증** | 현재 Score 방향이 희소 뷰 3DGS에 기여하는가 | 새 NCSN 학습 없이 가능하다. 오브젝트 단위 전이는 검증 범위 밖이다. |
| **물체별 전용 NCSN** | 동일 물체의 dense teacher를 이용하면 그 물체의 8뷰 결과가 나아지는가 | 구현이 단순하고 기존 Bonsai와 연결하기 쉽다. 대상의 다수 뷰가 필요하며 새 물체에 적용하는 문제와 정보 조건이 다르다. |
| **같은 범주의 여러 물체로 공통 NCSN** | 예컨대 여러 의자로 학습한 모델이 처음 보는 의자의 8뷰 렌더를 개선하는가 | 전이를 직접 검증한다. 물체별 분할, teacher 생성, foreground 처리, 좌표 정규화가 필요하다. 장면 전체와 물체 중심 설정 사이의 차이를 하나의 실험으로 섞으면 어느 변경이 영향을 줬는지 해석하기 어렵다. |

오브젝트 단위가 유망한 이유는 범위와 배경을 제한하고 공유할 구조를 좁힐 수 있기 때문이다. 같은 범주라도 회전, 크기, 부품 배치가 다르다. **좌표만 유지한 상태에서 물체 단위로 묶는 것이 충분할지**, 또는 **8뷰 SfM 국소 특징을 처음부터 넣어야 할지**가 미결정이다. 서로의 효과를 구분하려면 학습 물체·teacher·학습 행·optimizer update를 고정하고 입력 특징 하나만 바꾸는 비교가 필요하다.

### 최소 실험 후보 · 미실행
**기존 체크포인트 경로.** Kitchen 875점을 고정하고 원본 SfM, Score-off, 등방성 Score-on, Score-on과 점별 이동 길이가 같은 무작위 방향을 비교한다. 색·scale·rotation·opacity를 공통 원본에서 초기화한다. 먼저 8개 학습 뷰에서 초기 XYZ gradient 및 이동 직후 렌더 손실을 측정하고, 1,000회 3DGS를 seed 0에서 확인한 뒤 필요하면 seed 1·2를 추가한다. 최종 35뷰에서 PSNR·SSIM과 뷰별 하위 성능을 비교한다. Score-on이 원본을 앞서는지와 Score-off·길이 일치 대조를 각각 앞서는지를 따로 본다.

**오브젝트 전이 경로.** 범주 하나를 정하고 **물체 ID 기준**으로 소스와 타깃을 분리한다. 소스에만 dense teacher를 만들고, 타깃의 정규화·마스크·SfM 점과 색은 8개 입력 뷰에서 준비한다. 카메라 pose 정책은 모든 군에서 고정해 명시한다. 타깃의 별도 평가 뷰로 foreground와 전체 이미지의 PSNR·SSIM을 함께 본다. 평가 뷰와 평가용 마스크는 보정 강도나 모델 선택에 쓰지 않는다. 평가 물체가 하나라면 결론도 그 물체의 파일럿 범위에 둔다.

### 추가 검토 질문
1. **학부 과제에서 가장 작은 비용으로 의미 있는 결론을 낼 실험 한 가지**를 추천해줘. Kitchen 재검증, 물체별 전용 모델, 같은 범주의 공통 모델을 비교해줘.
2. 오브젝트 단위가 낫다면 **장면을 물체로 제한하는 효과**와 **국소 입력을 추가하는 효과**를 어떤 순서로 분리해 검증할지 제안해줘.
3. 같은 물체의 풍부한 teacher를 쓰는 연구와 처음 보는 물체에 전이하는 연구 중, 현재 결과를 바탕으로 어디까지를 주 주장으로 삼을 수 있는지 판단해줘.
4. 추천안에 대해 비교군, 정보 접근 조건, 측정 지표, 성공·실패 기준을 제시해줘. 외부 데이터셋 다운로드, 새 학습, 구현은 방향을 결정하기 전에는 진행하지 말아줘.

[종합 원인 분석](REPORT.md) · [CPU 진단 수치](cpu-03/metrics.json)

## 실험 4 후보 · 학습 뷰 수 통제 · 미실행

실험 4에서는 NCSN의 효과가 3DGS 학습 뷰 수에 따라 달라지는지 검증한다. Bonsai에서 동일한 SfM 시작 XYZ, 행별 RGB, 초기 scale·rotation·opacity, teacher 체크포인트, λ, optimizer·densification과 학습 예산을 고정한다. 학습 이미지만 사전에 지정한 중첩 집합 `8 ⊂ 32 ⊂ 128 ⊂ 255`로 바꾸고, 공통 평가 37뷰는 고정한다. 각 뷰 수에서 동일 seed로 원본 SfM과 SfM+NCSN의 ΔPSNR·ΔSSIM을 짝지어 보고한다. 뷰 수에 맞춰 SfM 점군도 새로 만들 경우에는 별도의 실험으로 해석한다.

기존 Bonsai 8-view와 255-view 결과는 초기 SfM 점 수와 품질도 달랐다. 위 통제 비교가 있어야 학습 뷰 수만 바꿀 때 보정의 상대적 효과가 어떻게 변하는지 판단할 수 있다. 이 설계안의 구현·GPU 실행·결과는 아직 없다.

[기말 통합 분석](../docs/FINAL_NCSN_SUITE.md)

## 최종 세 실험 · 통제 조건과 CPU 검증

보관 255-view λ=0의 원본 25.9140 dB / 0.85847은 재사용한다. 보관 λ=0.25의 24.8688 dB / 0.81628은 보정 후 이웃 거리로 scale을 다시 계산했으므로 역사적 대조로 둔다. 새 sweep은 같은 SfM 점 및 RGB에서 초기 속성을 계산한 뒤 XYZ만 교체한다. CPU의 λ=.025/.05/.10/.25 평균 이동은 각각 약 0.0243/0.0486/0.0972/0.2431 월드 단위다.

Kitchen에서 8-view SIFT 875점을 만들었고 35개 평가 뷰를 고정했다. 보관 전체 장면 카메라 pose를 사용하고 Kitchen의 전체 COLMAP 점군·Dense Teacher 및 추가 학습 RGB는 배제한다. Bonsai 전이의 score-on/off를 CPU에서 준비했다. 다중 장면 실험은 Bonsai·Counter·Room의 8-view 입력으로 정의한 프레임과 균형 DSM 스모크를 검증했다. 실제 공급원 Counter·Room teacher 학습 및 Kitchen GPU 지표는 새 실행에서 확인한다. [CPU 통합표](../runs/ncsn-final-summary-5fc9e5n_/REPORT.md) · [GPU 명령](../experiments/sfm_ncsn/README.md#최종-세-실험-실행)

## Bonsai 255-view 동일 SfM NCSN 비교 · 결과 분석 완료

최신 실행 `bonsai-sfm-ncsn-dense-x84oldnt`는 A/B/C 학습·렌더·지표 저장을 완료했다. Bonsai 학습 RGB 255장, 평가 RGB 37장, 780×520, seed 0을 사용했다. A와 B는 동일한 전체 장면 COLMAP SfM 206,613점과 행별 RGB를 공유하며, B의 XYZ만 λ=0.25로 사전 보정했다. 두 군은 각각 1,000회 최적화했다. C는 기존 255-view teacher 체크포인트의 365,851점과 optimizer를 복원해 1,000회를 추가 학습했다. 이전 `bonsai-E1-E2-b0-views`의 초기화는 군당 4,096점이므로 별도 비교다. [실행 코드](../experiments/sfm_ncsn/dense_bonsai.py) · [설정](../runs/bonsai-sfm-ncsn-dense-x84oldnt/config.json) · [이전 4,096점 설정](../runs/bonsai-E1-E2-b0-views-b6fanuh1/config.json)

| 군 | 최종 PSNR (dB) | 최종 SSIM | 최종 Gaussian 수 | 이번 3DGS 학습 (초) |
| --- | ---: | ---: | ---: | ---: |
| A · 원본 SfM | 25.9140 | 0.85847 | 326,217 | 49.200 |
| B · 동일 SfM + NCSN | 24.8688 | 0.81628 | 291,354 | 44.139 |
| C · 기존 teacher 추가 학습 | 27.8705 | 0.90068 | 694,043 | 52.132 |

B는 A보다 **−1.045 dB, −0.04219 SSIM**였고, 37개 뷰 중 1개에서 PSNR이 높았다. C는 B보다 **+3.002 dB** 높았다. B의 CPU 보정은 19.860초였다. B와 C의 추가 3DGS iteration 수는 같으며 B에는 NCSN fit과 보정 비용이 더 들어간다. 이번 결과는 동일 장면의 dense 입력에서 현재 보정 설정이 품질을 낮췄음을 보여준다. 이전 Bonsai 8-view에서 관찰한 이득은 해당 sparse 입력·동일 장면 teacher 조건에 한정한다. 255-view 다중 seed와 기하 정확도는 미검증이다. [최종 보고서](../runs/bonsai-sfm-ncsn-dense-x84oldnt/REPORT.md) · [전체 결과](../runs/bonsai-sfm-ncsn-dense-x84oldnt/results.json) · [뷰별 지표](../runs/bonsai-sfm-ncsn-dense-x84oldnt/per_view.csv)

B의 NCSN과 C의 체크포인트는 같은 Bonsai 255장에 의존하며, teacher가 사용한 RGB와 평가 RGB의 교집합은 0장이다. 전체 장면 COLMAP 포즈와 점군은 모든 군이 공유한다. 다른 장면 일반화는 아래의 보류된 설계에 해당하며 코드 구현·GPU 실행·결과가 없다.

## 장면 간 NCSN 보정 일반화 가설 · 설계 보류

**가설.** 유사한 실내 장면에서 학습한 NCSN이, 사전 학습에서 제외한 장면의 희소 입력과 SfM 점군을 보정해 새 시점 렌더 품질을 높일 수 있다. 이는 같은 Bonsai의 255-view teacher를 사용한 8-view 보정 및 Bonsai 255-view 재학습과 별도의 질문이다. 구현과 실험은 보류 상태다.

- **파일럿 후보.** 기존 Bonsai 좌표 NCSN을 Kitchen에 적용하고, 동일 8-view SfM을 사용하는 원본·Score-on·Score-off를 비교한다. 보정에 사용하는 원점·스케일·축은 입력 SfM 또는 입력 카메라로 정하는 규칙을 사전에 고정한다. 기존 체크포인트는 Bonsai 좌표 분포를 학습했으므로, 파일럿 결과만으로 좌표계 차이와 장면 일반화 효과를 구분하기 어렵다.
- **본 검증 후보.** Bonsai·Counter·Room의 dense teacher로 공통 NCSN을 학습하고 Kitchen을 제외해 평가한다. 평가 장면을 바꿔 반복하고, 같은 대상에 소스 장면 1개와 3개로 학습한 모델을 비교한다. 소스 장면 다양성의 효과를 보려면 학습 점 수와 optimizer 업데이트를 맞추고 소스 1개 조건은 소스 선택에 따라 반복한다. 좌표 정렬 방법은 입력 전용 장면 정규화와 점 주변 이웃 구조 기반 표현을 검토한다.
- **대상 장면 정보 통제.** 대상의 dense teacher, 추가 RGB, 평가 RGB를 NCSN 학습·정규화·강도 선택에 사용하지 않는다. 대상의 8뷰로 SfM을 생성하고, 전체 장면에서 사전 등록된 카메라 포즈가 필요하면 그 의존성을 별도로 기록한다. 보정 세기와 하이퍼파라미터는 소스 또는 별도 검증 장면에서 고정한다.
- **성공 기준.** 동일 초기 SfM 점·RGB, 학습 예산 및 seed에서 여러 미학습 장면의 PSNR·SSIM을 보고한다. 순수 SfM과 Score-off 대비 장면별·seed별 차이를 평가한다. 보정 성능 검증에는 GPU 3DGS 학습이 필요하다. 로컬 Mip-NeRF 360 압축 파일에 Bonsai, Counter, Kitchen, Room이 포함된 것을 확인했다.

[검증 설계 기록](../docs/RESEARCH_LOG.md#장면-간-ncsn-보정-일반화-가설--설계-보류)

## 2026-11-23 · 동일 teacher ablation GPU 검증 완료

Bonsai 8/37뷰, 1,000회, 동일 SfM 831점·RGB에서 A~E의 seed 0·1·2를 모두 완료했다. B의 3-seed 평균은 15.306 dB / 0.46963으로 모든 seed에서 PSNR·SSIM이 가장 높았다. 평균 짝지은 ΔPSNR ± 표본 SD는 B−A +0.854 ± 0.408, B−C +0.432 ± 0.339, B−D +0.766 ± 0.544, B−E +0.430 ± 0.235 dB다. C도 A보다 평균 +0.422 dB였고, B−C의 새 seed 0 차이는 +0.041 dB로 보관 +1.247 dB보다 작았다. B는 37뷰 중 36뷰에서 최소 한 seed에, 15뷰에서 세 seed 모두 A를 앞섰다. [최종 보고서](../runs/bonsai-teacher-ablation-p9xduab4/REPORT.md) · [seed 통계](../runs/bonsai-teacher-ablation-p9xduab4/seed_statistics.csv)

평균 학습 벽시계 시간은 A/B 18.71/19.07초, B의 좌표 보정은 0.10초였다. A와 B 모두 세 seed의 첫 14 dB 스냅샷은 250회다. D/E의 평균 이동은 약 0.074로 B의 0.185와 차이가 있다. D/E의 보정 시간에는 38.93초의 teacher PLY 로드·검색 준비가 포함된다. 모든 군은 전체 장면 COLMAP 포즈를 공유하고, teacher는 동일 Bonsai의 추가 RGB 247장을 사용했다. 실제 표면 오차, 다른 장면 일반화 및 준비 비용을 포함한 속도 우위는 미검증이다.

## 2026-11-23 · 동일 teacher 기반 최종 ablation 준비

보관 A/B/C 최종 렌더 111쌍을 재채점해 보고값을 재현했다. 동일 SfM 시작 831점·RGB와 포즈, 평가 원본 픽셀, 학습 명령 및 optimizer를 확인했다. D는 전체 teacher의 최근접점, E는 최근접 8점 평균으로 이동한다. B의 행별 이동량을 목표로 하고 최대 0.95 보간으로 제한했다. seed 0 평균 이동은 B/D/E 0.1875/0.0749/0.0740 월드 단위였다. D/E 이동량이 B와 다른 행은 각각 300/307개로, 이후 렌더 차이를 좌표 방향 단독 효과로 해석할 수 없다.

seed 0·1·2의 A~E CPU 초기화를 완료했다. 이번 셸에 CUDA 장치가 없어 새 3DGS 렌더 결과는 미측정이다. GPU 실행은 새 경로에서 seed 0의 A~E부터 순차 실행한다. [CPU 및 보관 감사 보고서](../runs/bonsai-teacher-ablation-fbigss7q/REPORT.md) · [GPU 실행 안내](../experiments/sfm_ncsn/README.md#최종-teacher-ablation-및-seed-반복)

## 2026-11-23 · Bonsai SfM + NCSN 초기 위치 보정 GPU 파일럿

동일한 Known-pose SIFT 831점과 행별 RGB에서 시작해 Bonsai 8개 학습 뷰·37개 평가 뷰, 780×520, 1,000 iteration으로 비교했다. GPU 결과는 seed 0이다. B의 λ=0.25는 평가 전에 고정한 SfM 좌표와 NCSN sampler 종점의 보간 계수이며, C는 동일한 난수·경계 처리에서 score drift만 제거했다. [설정과 출처](../runs/bonsai-sfm-ncsn-p4zjul6p/config.json) · [실험 보고서](../experiments/sfm_ncsn/SEED0_REPORT.md)

| 초기화 | PSNR (dB) | SSIM | 최종 Gaussian 수 |
| --- | ---: | ---: | ---: |
| A · SfM | 14.624 | 0.45369 | 5,360 |
| B · SfM + NCSN, λ=0.25 | 15.545 | 0.47522 | 4,865 |
| C · Score-off, λ=0.25 | 14.298 | 0.45240 | 4,861 |
| SfM + NCSN, λ=0.50 | 15.015 | 0.46410 | 4,841 |
| SfM + NCSN, λ=1.00 | 14.643 | 0.44796 | 4,635 |

- **효과와 비용.** B는 A보다 +0.920 dB 및 +0.02153 SSIM, C보다 +1.247 dB였다. A 대비 37뷰 중 30뷰에서 PSNR이 높았다. A와 B 모두 iteration 250에서 처음 14 dB 이상을 관측했고, B의 PSNR 우위는 평가 시점 기준 750회부터 나타났다. 보정은 CPU 0.10초였다. A/B 최적화 벽시계 시간은 17.01/16.81초, 사전 자산 재사용부터 평가 완료까지는 132.51/131.94초였다. 후자는 순차 실행 1회이며, teacher와 NCSN 구축을 포함한 전체 비용 우위는 미검증이다. [결과 JSON](../runs/bonsai-sfm-ncsn-p4zjul6p/results.json) · [수렴 그래프](../runs/bonsai-sfm-ncsn-p4zjul6p/seed-0/convergence_psnr.pdf)
- **정보 의존성과 한계.** 세 군 모두 전체 장면에서 등록한 COLMAP 포즈를 사용한다. B의 같은 장면 255-view teacher는 8개 입력 외의 RGB 247장을 사용했고 평가 RGB 37장과 겹치지 않았다. C는 teacher 기반 정규화와 월드 잡음 크기를 공유한다. 강도 λ=1.00에서는 원래 SIFT 관측의 프레임 이탈이 λ=0.25의 5건에서 129건으로 늘었다. 독립 기하 GT, LPIPS, GPU seed 1·2, 다른 장면 일반화는 미검증이다.
- **논문 기여와 다음 비교.** 초기 점을 유지하면서 학습 시작 전 위치만 보정하는 접근을 검증했다. 데이터 조건이 다른 논문의 PSNR과 직접 비교할 수 없다. 우선 동일 teacher 점군 최근접 이웃 또는 국소 평균 기반 보정과 이동량을 맞춰 비교한다. 이후 고정한 λ=0.25를 seed 1·2 및 다른 장면에서 검증한다. 대상 장면 추가 RGB 없이 사용할 수 있는지는 별도 검증이 필요하다. [FSGS](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/5583_ECCV_2024_paper.php) · [DNGaussian](https://arxiv.org/abs/2403.06912) · [Initialize to Generalize](https://arxiv.org/abs/2510.17479)

## 2026-11-23 · Bonsai Gradient Agreement GPU 검증 완료

RTX A5000에서 bonsai 학습 8뷰·평가 37뷰, seed 0, 1,000 iterations로 r=1·r=2의 G0~G3를 완료했다. G0는 학습 중 Prior 없이 NCSN 초기 PLY에서 시작했고, G1은 원래 A1 Prior를, G2·G3는 동일한 10·20·30·40·50 iteration에 Hard·Soft Gate를 적용했다. [GPU 실행 기록](../runs/bonsai-prior-schedule-qwb20xh5/gpu-1iz34_aq/comparison.json) · [방법과 해석](../docs/GRADIENT_AGREEMENT.md)

- **평균 성능.** G1 대비 Hard/Soft의 평균 ΔPSNR은 r=1 **+0.765/+0.378 dB**, r=2 **−0.235/−0.347 dB**였다. r=1은 Hard가 PSNR·SSIM 모두 최고(12.443 dB, 0.38459), r=2는 G1이 모두 최고(12.481 dB, 0.38469)였다. [비교표 CSV](../runs/bonsai-gradient-agreement-analysis-0ct2ehsq/comparison.csv) · [PSNR·SSIM 그래프](../runs/bonsai-gradient-agreement-analysis-0ct2ehsq/render_metrics.pdf)
- **실패 뷰.** DSCF5653의 G1→Hard/Soft PSNR은 r=1에서 6.866→13.642/11.957 dB, r=2에서 13.117→5.790/7.390 dB였다. G1 대비 뷰별 ΔPSNR 하위 5번째 백분위는 r=1 Hard/Soft −0.392/−0.980 dB, r=2 −0.985/−2.641 dB였다. r=2 최악 하락은 Hard −7.328 dB, Soft −5.727 dB였다. [37뷰 CSV](../runs/bonsai-gradient-agreement-analysis-0ct2ehsq/per_view.csv) · [r=2 실패 뷰 PDF](../runs/bonsai-gradient-agreement-analysis-0ct2ehsq/r2-DSCF5653.pdf)
- **기전과 한계.** Gate는 두 하강 방향을 같은 step에서 비교하고, 어느 한 gradient norm이 1e-12 이하면 가중치를 0으로 둔다. 유효 Prior gradient는 줄었지만 실제 Adam 중심 이동의 step 중앙값은 두 r에서 소폭 늘었다. Gate는 방향에 따른 행 선택과 유효 Prior 강도를 함께 바꾼다. 새 r=1 G1–G0는 −0.332 dB로 보관 A1–A0의 +0.518 dB와 부호가 달랐다. 실행 간 차이의 원인, seed 간 일반화, 강도 통제 대조와 독립 기하 GT는 미검증이다. 결과는 단일 실행의 새 시점 렌더 품질에 한정한다. [Gradient 통계 CSV](../runs/bonsai-gradient-agreement-analysis-0ct2ehsq/gradient_statistics.csv) · [Cosine·가중치 분포](../runs/bonsai-gradient-agreement-analysis-0ct2ehsq/gradient_distributions.pdf)

## 2026-11-23 · 최종 RTX A5000 검증 완료

두 핵심 실험의 RTX A5000 실행과 분석을 완료했다. Bonsai 8장 학습·37장 평가, seed 0, 1,000 iterations 결과다. 다음 단계는 논문 형식 기말 보고서 작성이다. [최종 검증 보고서](../docs/FINAL_BONSAI_VALIDATION.md) · [실행 출처](../runs/bonsai-final-report-szyjfok3/sources.json)

- **Sparse 기준선.** Known-pose Sparse SIFT B0가 자연 초기화와 831점 통제 모두 PSNR·SSIM에서 최고였다. B0는 각각 14.912 dB / 0.46197, 14.865 dB / 0.45536였다. 각 대조에서 최고 PSNR인 NCSN은 각각 12.244, 12.320 dB였다. 831점 통제에서 랜덤 대비 r=1은 PSNR이 높고 SSIM이 낮았으며 r=2는 반대였다. B0는 관측 RGB와 전체 장면 COLMAP 포즈를 사용했고, NCSN은 회색 초기점과 255뷰 dense teacher를 사용했다. [표 1 CSV](../runs/bonsai-final-report-szyjfok3/table1_sparse_comparison.csv) · [정성 비교 PDF](../runs/bonsai-final-report-szyjfok3/figure2_sparse_qualitative.pdf)
- **Prior 시점.** A1(10~50 iteration, 5회)의 평균 PSNR이 두 r에서 가장 높았다. A0 대비 r=1 +0.518 dB, r=2 +0.106 dB였다. r=2의 DSCF5653은 A3에서 6.839→12.943 dB로 회복했지만 전체 평균은 −0.071 dB였다. 첫 실제 Gaussian 추가·삭제는 모든 군에서 iteration 600이었다. 방향 충돌 비율은 A1이 A3보다 높았고, 이 수치만으로 실패 원인을 설명하기 어렵다. 보관 Guided는 보관 A0와 대응 비교한다. [표 2 CSV](../runs/bonsai-final-report-szyjfok3/table2_prior_schedule.csv) · [스케줄 비교 PDF](../runs/bonsai-final-report-szyjfok3/figure3_schedule_vs_psnr.pdf) · [실패 뷰 PDF](../runs/bonsai-final-report-szyjfok3/figure4_schedule_failure_r2.pdf) · [Gradient 그래프](../runs/bonsai-final-report-szyjfok3/new_schedule/position_gradients.pdf)
- **해석 범위.** 단일 장면·seed의 새 시점 렌더 품질 결과다. Seed 1·2 반복, 색상 통제, Train-only SfM과 독립 GT depth/mesh 검증은 수행하지 않았다.

기록 기준일 2026-11-23. 연구 목적, 실험 설정, 측정 결과, 해석 범위와 다음 검증 질문을 한 파일에 정리했다.

## 2026-11-23 최종 GPU 실행 전 기록 · Prior 스케줄 준비

기존 bonsai 프로젝트에서 적용 시점만 바꿔 비교한다. 보관 GPU 파일럿은 RTX A5000, seed 0, 학습 8뷰·평가 37뷰, 초기 4,096개, 1,000 iterations 및 기본 Densification을 사용했다.

- **기존 적용 구간 확인.** 두 Guided 군 모두 10~500 iteration에서 10회 간격으로 총 50번 적용했다. JSONL의 50줄은 전체 적용 기록이다. 첫 densify/prune 호출은 600이며 Prior 적용 중 Gaussian 추가·삭제는 없었다. 첫 비어 있지 않은 추가·삭제의 시점은 보관 로그에서 확인할 수 없다. 가중치는 `λ=1`, `σ=0.10`, 제안 상한은 정규화 좌표 `0.02`(월드 약 `0.13064`)였다. [실행 감사](../runs/bonsai-prior-analysis-201y5e59/1-gpu-t6m7vbte/archive_schedule_audit.json)
- **보관 GPU 관측.** r=1의 초기화만→기존 Guided는 PSNR 11.76425→12.07292, SSIM 0.379432→0.384005였다. r=2는 PSNR 12.39432→12.11211, SSIM 0.385571→0.380292였다. r=2는 20/37뷰가 개선됐고 중앙 ΔPSNR은 +0.027 dB, 하위 5번째 백분위는 −3.046 dB였다. `DSCF5653.JPG`는 11.820→6.638 dB로 하락했다. 구간, 방향 충돌, 이동량 또는 Densification의 인과 효과와 최적 적용 시점은 아직 미확인이다. [결과표](../runs/bonsai-prior-analysis-201y5e59/1-gpu-t6m7vbte/schedule_metrics.csv) · [37뷰 분포](../runs/bonsai-prior-analysis-201y5e59/1-gpu-t6m7vbte/view_psnr_distribution.pdf) · [실패 사례](../runs/bonsai-prior-analysis-201y5e59/1-gpu-t6m7vbte/guided-r2/focus/comparison.png)
- **새 GPU 비교 준비.** r=1·r=2에서 각각 A0(0회), A1(10~50, 5회), A2(10~200, 20회), A3(10~590, 59회)를 준비했다. A3는 보관 Guided보다 9회 더 적용한다. 동일 r의 초기 PLY·checkpoint·고정 Ray를 공유한다. 스케줄 경계, 가우시안별 gradient 및 Ray 성분, 기존 Adam 1회 업데이트를 CPU에서 검증했다. 계측은 학습 뷰의 loss·PSNR·SSIM과 Densification 전후 개수·평가 품질도 기록한다. 이번 셸은 CUDA 미검출로 새 30/1,000-iteration 학습을 시작하지 못했다. [실행 계획](../runs/bonsai-prior-schedule-07avgr4m/plan.json) · [CPU 결과](../runs/NCSN-refinement-smoke-i_dvaz6k/results.json)
- **이어갈 작업.** RTX A5000 터미널에서 r=2의 A0/A1 30-iteration 스모크를 실행한 뒤 seed 0으로 전체 8군을 비교한다. 결과는 같은 r의 A0 대비 37뷰 분포와 고정 실패 뷰, gradient·density 로그로 비교하고 대표 조건만 seed 1·2에서 반복한다. A4는 Gaussian 생성·삭제 후 Ray 행 계승이 검증될 때까지 보류한다. 가중치 비교는 적용 시점의 이득을 확인하고 별도 validation 뷰를 확보한 뒤 진행한다. [GPU 실행 및 분석 명령](../README.md#ncsn-위치-prior-적용-시점-ablation) · [상세 보고서](../docs/PRIOR_SCHEDULE.md)

## 2026-11-23 최종 GPU 실행 전 기록 · 8뷰 기준선과 Guided 실패 분석

- **8뷰 기준선 준비 완료.** 학습 RGB 8장과 전체 장면의 기존 COLMAP 포즈로 SIFT 삼각측량한 컬러 점 831개를 공식 3DGS 씬 로더에서 검증했다. 원래 점 수 비교는 B0 831점과 B1·NCSN 4,096점이며, 통제 비교는 모두 831점이다. Guided의 초기 중심과 고정 Ray에도 같은 행을 선택했다. 이 Known-pose 대안은 기존 255뷰 teacher를 사용한 NCSN과 비교할 준비가 됐다. COLMAP 실행 파일 부재로 Train-only SfM은 시작되지 않았다. [기준선 설정](../runs/bonsai-sparse-colmap-v0a4qti7/config.json) · [실패 기록](../runs/bonsai-sparse-colmap-iflcpnt5/failure.json)
- **보관 결과 재검증 완료.** 기존 Guided 5군과 Score-off·Adaptive 8군의 저장 렌더와 PLY에서 PSNR·SSIM 및 최종 Gaussian 수를 다시 계산해 보관 JSON과 대조했다. r=2 Guided의 평균 변화는 -0.282 dB, 중앙 변화는 +0.027 dB, 하위 5번째 백분위는 -3.046 dB였다. 20/37뷰에서 개선됐다. 최악 하락 뷰 `DSCF5653.JPG`는 11.820→6.638 dB였고, 픽셀의 96.0%에서 절대 오차가 증가했다. 오차 지도에서 화분과 주변 배경 모두 오차가 커졌다. [37뷰 CSV](../runs/bonsai-guided-analysis-7s0aeyc5/per_view.csv) · [최악 뷰 패널](../runs/bonsai-guided-analysis-7s0aeyc5/worst/comparison.png) · [재채점 감사](../runs/bonsai-guided-analysis-7s0aeyc5/archive_audit.json)
- **Gaussian별 계측 추가.** 렌더러 구현과 기존 Adam 업데이트를 유지하면서 NCSN 제안의 클립 전후 norm, 렌더·prior gradient, cosine, 고정 Ray 성분 및 Adam 업데이트 전후 XYZ를 저장하도록 했다. 두 체크포인트로 CPU 스모크를 통과했다. 기존 step별 음수 cosine 비율의 중앙값은 r=1 52.9%, r=2 53.8%였다. 이 집계로 특정 평가 뷰의 악화 원인을 판단할 수 없다. [CPU 스모크](../runs/NCSN-refinement-smoke-vlnbqrz2/results.json) · [계측 정의](../docs/POSITION_REFINEMENT.md#2026-11-22--위치-prior-계측-감사)
- **다음 실행.** CUDA가 보이는 환경에서 r=2 30-iteration 계측 스모크를 먼저 수행한 뒤 1,000-iteration 비교를 진행한다. 새 B0 학습과 실제 렌더 gradient 계측은 현재 셸에서 CUDA를 감지하지 못해 미실행이다. 독립 GT 기하, 다중 seed, 12·24뷰 효과도 미검증이다. Gradient Agreement Gate는 방향 충돌과 성능 하락의 관계를 확인한 뒤 검토한다. [명령과 결과 경로](../README.md#rendering-guided-실패-분석)

## 2026-11-21 결과 · bonsai 8뷰 GPU 파일럿

RTX A5000에서 seed 0, 학습 8뷰·평가 37뷰, 초기 Gaussian 4,096개, 780×520, 3DGS 1,000 iterations 및 기본 density control로 두 비교를 완료했다. 두 실행의 13개 군에서 최종 체크포인트, PLY, 37뷰 렌더·GT 인덱스와 PSNR·SSIM 집계를 확인했다. 새 비교군 E2·E3는 아래 이전 파일럿의 Ray E1(r=1)·Ray E2(r=2)에 해당한다.

| 같은 실행 내 대조 | PSNR 차이 (dB) | SSIM 차이 |
| --- | ---: | ---: |
| 좌표 등방성 − Score-off r=1 | +0.645 | +0.01357 |
| Ray 등방성 − Score-off r=1 | +0.279 | +0.00887 |
| Ray 비등방성 − Score-off r=2 | +0.368 | +0.01311 |
| Adaptive Ray 등방성 − Ray 등방성 | −0.028 | +0.00108 |
| Adaptive Ray 비등방성 − Ray 비등방성 | +0.018 | +0.00213 |
| Sparse 타깃 r=1 − B1 | +0.428 | +0.01018 |
| Sparse 타깃 r=2 − B1 | +0.641 | +0.01014 |
| Dense 타깃 − Sparse 타깃, r=1 | +0.561 | +0.01300 |
| Dense 타깃 − Sparse 타깃, r=2 | +0.500 | +0.00900 |

- Score-off는 같은 후보·잡음·경계 판정에서 학습된 drift를 제거한다. Score-off도 랜덤 B1 대비 r=1에서 +0.136 dB, r=2에서 +0.244 dB였다. 같은 조건에서 learned drift를 추가한 세 모델은 대응 Score-off보다 평균 PSNR·SSIM이 모두 높았다. [Score-off·Adaptive 결과](../runs/bonsai-refinement-073tmril/gpu-d09i4u9i/comparison.json)
- Adaptive는 입력 포즈로 계산한 기하 조건 지표로 drift와 노이즈를 조절한다. 상위 신뢰도 사분위의 중앙 이동량은 r=1에서 1.690→1.297, r=2에서 1.684→1.279 월드 단위였다. 렌더링 변화는 작았고, 두 실행의 동일 초기 PLY를 쓰는 B1도 PSNR이 0.053 dB 달랐다. 이 한 쌍으로 Adaptive 효과의 오차 범위를 추정할 수 없다. [초기화 결과](../runs/bonsai-refinement-073tmril/results.json)
- Teacher 출처 대조는 255뷰 3DGS 중심과 8장 RGB만으로 삼각측량한 점을 각각 357개 쓰고 나머지 조건을 맞췄다. 두 군은 전체 이미지 기반 COLMAP 포즈를 공유하는 Known-pose 설정이다. 타깃 생성 방식도 다르므로 출처 차이는 추가 이미지 수 하나의 효과로 해석할 수 없다. r=2는 이 대조의 두 출처에서 평균 PSNR을 높였으나 SSIM은 낮았다. [Teacher 출처 대조](../runs/bonsai-teacher-source-8xee2abd/gpu-9eu9cluu/comparison.json)

## 학습 중 위치 prior · Rendering-guided 파일럿

기존 동결 NCSN으로 detached target을 만들고 기존 3DGS Adam의 한 번의 업데이트에 위치 prior를 합산했다. 같은 초기 PLY를 쓴 쌍끼리 비교했다. 설정은 bonsai 8뷰 학습·37뷰 평가, seed 0, 1,000 iterations, 기본 density control이다.

| 방식 | 초기화만 PSNR | 위치 prior 추가 PSNR | PSNR 차이 (dB) | SSIM 차이 |
| --- | ---: | ---: | ---: | ---: |
| Ray 등방성 r=1 | 11.76425 | 12.07292 | +0.30867 | +0.004573 |
| Ray 비등방성 r=2 | 12.39432 | 12.11211 | −0.28221 | −0.005279 |

초기화만 적용한 이 실행에서는 r=2가 더 높은 평균 PSNR을 기록했다. 학습 중 prior를 추가하면 r=1 평균이 개선됐고 r=2 평균은 하락했다. r=2의 PSNR은 20/37뷰에서 올랐으나 최저 변화는 −5.18 dB였다. 두 guided 군 모두 50개 유한한 prior 로그와 실제 위치 이동을 확인했다. 고정 Ray 비등방성 prior의 이득은 이 단일 seed에서 지지되지 않았다. 실제 위치 오차 방향과의 관계는 독립 기하 GT가 필요하다. [비교 JSON](../runs/bonsai-render-guided-g0fu_7ct/gpu-t6m7vbte/comparison.json) · [실험 기록](../docs/EXPERIMENT_LOG.md#2026-11-21--rendering-guided-gpu-파일럿)

### 같은 실행의 기존 3DGS 대비

랜덤 초기화로 시작한 기존 3DGS(B1)의 PSNR은 11.667 dB, SSIM은 0.36639였다.

| 방법 | PSNR (dB) | B1 대비 PSNR (dB) | B1 대비 SSIM |
| --- | ---: | ---: | ---: |
| 등방성 NCSN + Guided | 12.073 | +0.406 | +0.01761 |
| 비등방성 NCSN + Guided | 12.112 | +0.445 | +0.01390 |
| 비등방성 NCSN 초기화만 | 12.394 | +0.727 | +0.01918 |

같은 8뷰·단일 seed GPU 실행에서의 비교다. 8장으로 재구성한 Sparse COLMAP 점군을 사용하는 기존 3DGS와의 차이는 아직 미측정이다. [비교 JSON](../runs/bonsai-render-guided-g0fu_7ct/gpu-t6m7vbte/comparison.json)

## 연구 목적과 방법

적은 수의 카메라 뷰가 주어졌을 때 NCSN(Noise Conditional Score Network)이 **3D 가우시안 중심의 초기 배치**를 개선하는지 검증한다. 두 평가 질문은 초기 중심이 실제 표면에 더 가까워지는지와, 기존 3DGS로 후속 최적화한 뒤 새 시점 렌더링 품질이 개선되는지다. NCSN은 초기 XYZ 중심에 적용한다. 크기·회전·색·불투명도의 초기화 규칙과 후속 최적화는 기존 3DGS를 사용한다.

- **B0**는 COLMAP SfM 점군을 사용한 공식 3DGS 기준선이다.
- **B1**은 입력 카메라에서 얻은 공간 범위 안의 랜덤 후보로 시작한다.
- **E1**은 동일 초기 후보에 등방성 NCSN 점수와 Langevin 이동을 적용한다.
- **E2**는 고정 카메라 ray 방향으로 더 큰 잡음을 사용하는 비등방성 모델이다. 등방성 대 비등방성 실험에서 두 모델 모두 정규화 XYZ, log σ, 같은 규칙의 고정 ray를 입력받았다. RGB는 이 비교에서 사용하지 않았다.

등방성 공분산은 σ²I다. 비등방성 공분산은 고정 단위 ray d에 대해 Σ = σ²[a_parallel² ddᵀ + a_perp²(I−ddᵀ)]다. r = a_parallel/a_perp, a_perp = √(3/(r²+2))로 정규화해 두 방식의 trace와 총 잡음 에너지를 3σ²로 맞췄다. r=2에서 분산 배율은 ray 방향 2, 수직 두 방향 각각 0.5다. 표준화된 잡음을 예측하는 whitened DSM을 학습하고, Langevin 이동에서 A = Σ/σ²를 drift의 사전조건 행렬로 사용하고, 확률항에는 A의 제곱근을 적용했다.

## 데이터 및 환경

- Mip-NeRF 360의 `bonsai` 한 장면을 사용했다. 축소 이미지 292장(780×520)과 카메라 등록 정보, COLMAP SfM 초기 점 206,613개를 확인했다. 이름을 정렬한 뒤 0번부터 매 8번째 뷰를 평가에 사용해 37개 평가 뷰를 고정했다. [공식 데이터](https://jonbarron.info/mipnerf360/)
- 사용자 터미널의 RTX A5000에서 PyTorch 2.14.0+cu130, CUDA Toolkit 13.0.88 및 프로젝트 내부 공식 3DGS rasterizer·simple-knn 빌드를 사용했다. NumPy 배열 호환성은 사전 설치 NumPy 1.21.5를 Python 프로세스에서 선택해 해결했다. Codex 셸의 GPU 접근 제한 때문에 NCSN 파일럿은 CPU, 3DGS 학습과 렌더링은 사용자 GPU 터미널에서 실행했다.
- 공식 Graphdeco 3DGS 소스 커밋은 `54c035f7834b564019656c3e3fcc3646292f727d`다. MAGMA 누락으로 초기 스모크 실행이 실패했으며 고정 카메라 행렬 역변환만 CPU로 옮겨 해결했다. [3DGS 논문](https://arxiv.org/abs/2308.04079) · [공식 구현](https://github.com/graphdeco-inria/gaussian-splatting)

## 실행한 검증과 측정 결과

### 환경, 기하, 좌표 보정

1. **합성 3DGS 스모크 테스트.** 64×64 장면에서 학습 7뷰와 평가 2뷰로 20회 GPU 학습했다. 체크포인트, 최종 PLY와 두 평가 렌더 저장까지 확인했다.
2. **등방성 NCSN 합성 점군.** 학습 4,096점과 별도 검증 16,384점을 사용했다. σ=0.2, 0.4, 0.8, 1.2에서 보정 후 좌표 RMSE가 각각 5.33%, 16.18%, 35.99%, 49.84% 감소했다. 해석적 score와 평균 코사인 유사도는 0.989~0.998이었다.
3. **실제 카메라 기하.** COLMAP 관측 1,024개의 재투영 오차 중앙값은 0.198픽셀, 95백분위는 0.606픽셀이었다. 3D 점과 pixel ray의 왕복, 프레임 및 깊이 mask를 검증했다.
4. **실제 장면의 가우시안 일부에서 좌표 복원.** 같은 bonsai의 255뷰 3DGS 최종 PLY를 teacher로 쓰고 학습 4,096점과 별도 평가 2,048점으로 나눴다. 교란한 좌표 대비 좌표 전용 NCSN의 RMSE는 2.2~26.0% 감소했다. 투영 RGB 조건을 추가한 효과는 좌표 전용 대비 +0.19%, +0.17%, −0.45%, −1.45%로 일관되지 않았다. 이 지표의 타깃은 학습된 teacher 중심이다.

### 실제 장면 3DGS 렌더링

모든 아래 실행은 3DGS 1,000회 최적화 후, 저장한 렌더링을 같은 카메라의 실제 촬영 사진과 비교했다. 평가 뷰 37개의 평균이며 LPIPS는 미측정이다.

| 실험 | 학습 뷰 | 초기 → 최종 가우시안 수 | 평균 PSNR ↑ | 평균 SSIM ↑ |
| --- | ---: | ---: | ---: | ---: |
| B0, 제공 COLMAP 초기화 | 255 | 206,613 → 326,050 | 25.77975 dB | 0.858391 |
| B1, 랜덤 초기화 | 8 | 4,096 → 8,648 | 11.90043 dB | 0.371151 |
| E1, 좌표 전용 등방성 | 8 | 4,096 → 7,399 | 12.30163 dB | 0.384731 |
| E1, 고정 ray를 입력받는 등방성 | 8 | 4,096 → 7,195 | 12.13105 dB | 0.383006 |
| E2, 고정 ray를 입력받는 비등방성 r=2 | 8 | 4,096 → 7,407 | 12.15467 dB | 0.381921 |

- **B1 대 좌표 전용 E1.** 같은 8장·후보 4,096개·학습 예산에서 E1 평균 차이는 PSNR **+0.40119 dB**, SSIM **+0.013579**였다. 각각 20/37, 22/37뷰에서 E1이 높았다. 이 비교는 NCSN score, 확률적 이동 및 경계 판정을 포함한 전체 초기화 과정의 효과를 측정했다.
- **고정 ray 입력을 맞춘 E1 대 E2.** 같은 8장, 후보, seed, 후속 3DGS 최적화 및 noise energy에서 E2 평균 차이는 PSNR **+0.02362 dB**, SSIM **−0.001085**였다. E2가 앞선 뷰는 각각 15/37, 17/37이었다. 이번 조건에서 일관된 개선을 확인하지 못했다.
- B0와 sparse-view 실험은 학습 뷰 수와 초기화가 다르다. 두 E1은 ray 입력 구조가 다르므로 효과는 각 비교 쌍 안에서 해석한다.

### B0와 같은 255뷰의 E1/E2 초기화

B0와 같은 학습 255뷰·평가 37뷰 및 3DGS 1,000회 예산으로 후속 비교를 준비했다. E1/E2는 seed 0의 공통 초기 후보 4,096개를 사용하고, 255개 학습 카메라로 고정 ray를 배정했다. 두 NCSN 체크포인트와 초기 점군을 확인했다. [설정 및 초기 진단](../runs/bonsai-E1-E2-b0-views-b6fanuh1/config.json)

| 초기 점군 지표 | E1(r=1) | E2(r=2) |
| --- | ---: | ---: |
| 점 수 | 4,096 | 4,096 |
| 점당 평균 유효 투영 뷰 | 179.10 | 195.90 |
| 16³ 격자 점유 셀 | 1,814 | 1,554 |

유효 투영은 양의 깊이와 프레임 내 투영을 기준으로 센 값이다. 가림과 실제 표면 오차는 미측정이다. 작업공간에서 이 실행의 GPU 비교 JSON과 평가 렌더를 찾지 못해 255뷰 E1/E2의 PSNR·SSIM은 미확인이다. 같은 뷰 분할을 쓰는 B0는 SfM 점 206,613개와 SfM 색상으로 시작하고, E1/E2는 회색 초기점 4,096개를 사용한다. NCSN은 같은 bonsai의 B0 teacher에서 학습했다.

## 한계와 다음에 검증할 내용

- 현재까지 렌더링의 PSNR·SSIM과 합성 교란에 대한 teacher 좌표 복원 오차를 측정했다. **실제 표면에 대한 3D 중심 위치 정확도는 미측정**이다. 현재 확보한 bonsai 입력에서 독립 정답 mesh·depth는 확인되지 않았다.
- Sparse-view 비교는 한 장면·한 seed 실험이다. 원래 파일럿과 Score-off·Adaptive 실험은 같은 장면의 255뷰 Teacher를 사용했다. 별도 출처 대조에서 sparse 타깃은 8장 RGB로 구성했고 양쪽은 전체 이미지 기반 카메라 포즈를 사용했다. 새 장면 일반화와 Train-only SfM은 미검증이다.
- 여러 seed 및 12·24뷰 반복, density control 비활성 대조, 독립 mesh 또는 depth 기반 기하 평가는 대기 중이다. Rendering-guided의 단일 GPU 파일럿을 완료했다. Sparse COLMAP 기준선, 여러 seed에서의 guided 재현성 및 단계별 지표는 미확인이다. LPIPS는 미측정이다. [구현 검토와 설계](../docs/POSITION_REFINEMENT.md)
- 별도 sparse SfM B0를 만들 때 초기 점군을 생성한 이미지 목록을 고정하고, 제외한 뷰가 초기화로 정보를 전달하는지 확인한다.

## 근거 파일

이 요약만으로 연구 흐름을 검토할 수 있다. 상세 설계와 수치 확인에 필요한 파일은 다음과 같다.

- [연구 명세서](../NCSN_3DGS_RESEARCH_SPEC.md) · [작업 인계](../HANDOFF.md) · [실험 설정·결과·실패 기록](../docs/EXPERIMENT_LOG.md)
- [255뷰 B0 결과](../runs/B0-bonsai-pilot-nk7zmog6/results.json)
- [B1 대 E1 설정](../runs/bonsai-B1-E1-e7lfa7ky/config.json) · [비교 JSON](../runs/bonsai-B1-E1-e7lfa7ky/gpu-1negyayk/comparison.json)
- [E1 대 E2 설정](../runs/bonsai-E1-E2-_ztddng4/config.json) · [비교 JSON](../runs/bonsai-E1-E2-_ztddng4/gpu-re_o2g9l/comparison.json)

- [255뷰 B0 미리보기](../runs/B0-bonsai-pilot-nk7zmog6/heldout-preview.mp4) · [8뷰 E2 미리보기](../runs/bonsai-E1-E2-_ztddng4/gpu-re_o2g9l/E2-anisotropic-r2/heldout-preview.mp4). 두 영상 모두 37프레임 전체 디코딩을 확인했다.

## ChatGPT에 함께 보낼 질문

> 이 요약에서 실제로 측정한 결과와 아직 검증이 필요한 주장을 구분해 줘. 연구 목표는 3D 가우시안 중심의 위치 정확도를 높이는 거야. 지금까지의 렌더링 비교와 좌표 보정 결과를 바탕으로, 위치 정확도 개선을 직접 검증할 다음 실험을 우선순위, 비교군, 평가 지표 중심으로 제안해 줘.
