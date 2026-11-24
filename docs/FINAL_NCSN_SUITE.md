# SfM + NCSN 최종 통합 검증

## 초록

초기 Gaussian의 위치만 NCSN으로 보정하는 방법을 세 가지 조건에서 평가했다. Bonsai 255-view에서는 초기 scale을 통제하고도 모든 비영 보정 강도가 원본 SfM보다 낮았다. Kitchen 8-view에서는 다른 장면의 Bonsai score를 사용한 조건이 원본보다 0.261 dB 높았으나 score를 끈 조건 대비 차이는 0.063 dB였다. 다중 장면 score는 원본보다 0.347 dB 높았으나 같은 좌표계의 Score-off 및 학습 예산이 같은 Bonsai 단독 score보다 낮았다. 세 실험은 seed 0에서 수행했다. [통합 실행 결과](../runs/ncsn-final-summary-g6onwhjq/REPORT.md)

## 방법

- **Bonsai dense ablation.** 학습 255뷰, 동일 평가 37뷰, 780×520, 전체 장면 COLMAP SfM 206,613점, 3DGS 1,000회. 보관 NCSN 종점에서 λ=0.025·0.05·0.10·0.25를 사전 지정했다. 원래 SfM 좌표로 3DGS의 초기 scale·회전·opacity·색을 계산한 뒤 XYZ만 교체했다. λ=0은 원본 실행을 감사 후 재사용했다. 종전 λ=0.25는 이동한 위치로 scale을 재계산했으므로 별도 역사적 대조로 보존한다. [설정](../runs/ncsn-final-dense-yn10dv7d/config.json) · [재사용 감사](../runs/ncsn-final-dense-yn10dv7d/archive_audit.json)
- **Kitchen 전이.** 전체 장면에서 등록된 포즈를 사용한 Known-pose Sparse-view다. 입력 RGB 8장으로 SIFT 875점과 RGB를 만들고 별도 35뷰에서 평가했다. A/B/C는 같은 초기 점·RGB·속성과 1,000회 학습을 공유했다. Kitchen의 전체 COLMAP 점군, dense teacher와 추가 학습 RGB는 사용하지 않았다. Kitchen의 입력 SfM·카메라로 정한 프레임을 Bonsai 입력 프레임에 대응시킨 뒤 기존 Bonsai NCSN 정규화를 적용했다. B와 C는 확산 난수 seed를 공유한다. 평가 RGB는 위치 보정 후 렌더 평가용으로 준비했다. [설정](../runs/ncsn-final-transfer-l2b2jwaz/config.json)
- **다중 장면.** Bonsai·Counter·Room teacher를 사용했다. Kitchen은 NCSN 학습·정규화·하이퍼파라미터 선택에서 제외했다. 각 장면의 8-view SfM 좌표 중앙값과 반경 중앙값, 입력 카메라 평균 상방 및 첫 카메라 수평 방향으로 공통 프레임을 정했다. 좌표 전용 MLP와 DSM을 사용했으며 다중 장면 모델에 장면당 1,365점씩 총 4,095점을 제공했다. 예산을 맞춘 Bonsai 단독 모델도 4,095점, 배치 256, Adam 0.001, 3,000회로 학습했다. Source validation은 같은 소스 teacher에서 분리한 행이다. Kitchen A 및 보관 Bonsai 모델 B는 점군 해시와 설정을 대조한 뒤 전이 실험의 결과를 재사용했다. [설정](../runs/ncsn-final-multi-nxu3qlkn/config.json) · [다중 장면 학습 로그와 체크포인트 설정](../runs/ncsn-final-multi-nxu3qlkn/priors/multi/config.json)

## 결과

### 실험 1 · Bonsai 255-view 초기 scale 고정

| λ | 평균·중앙·최대 이동 (COLMAP 단위) | PSNR (dB) | ΔPSNR vs 원본 | SSIM | 최종 Gaussian | 3DGS 학습 (초) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 · 0 · 0 | **25.9140** | — | **0.85847** | 326,217 | 49.20 |
| .025 | .02431 · .02452 · .12355 | 25.8512 | −0.0628 | 0.85767 | 332,480 | 42.51 |
| .05 | .04861 · .04903 · .24710 | 25.8766 | −0.0374 | 0.85525 | 334,035 | 33.80 |
| .10 | .09722 · .09806 · .49419 | 25.7539 | −0.1601 | 0.85183 | 333,246 | 33.81 |
| .25 | .24306 · .24515 · 1.23549 | 25.5710 | −0.3430 | 0.84233 | 327,033 | 40.15 |

SSIM과 개선된 뷰 수(15→14→9→5/37)는 강도가 커질수록 감소했다. PSNR은 .05가 .025보다 소폭 높아 비영 강도 범위에서 엄밀히 단조롭지 않았다. 고정-scale λ=.25는 이전 scale 재계산 실행보다 +0.702 dB였다. 후자는 개별 GPU 실행을 비교한 수치다. 약한 보정에서 손실이 줄었지만 원본을 앞선 강도는 없었다. 공통 sampler 종점의 원래 CPU 생성 비용은 19.86초로, 새 비교에서는 한 번 계산한 종점을 재사용했다. 시험한 강도는 사전 지정했으며 37뷰는 별도 강도 선택용 validation으로 사용되지 않았다. [뷰별 지표](../runs/ncsn-final-dense-yn10dv7d/per_view.csv) · [λ 그래프](../runs/ncsn-final-dense-yn10dv7d/render_metrics.pdf) · [렌더와 오차 지도](../runs/ncsn-final-dense-yn10dv7d/render_median.pdf)

### 실험 2·3 · Kitchen 8-view 전이

| 초기화 | PSNR (dB) | ΔPSNR vs 원본 | SSIM | 초기 → 최종 Gaussian | 평균 이동 | 보정 (초) | 3DGS 학습 (초) |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| 원본 SfM, 두 실험 공통 | 16.3505 | — | 0.42406 | 875 → 5,513 | 0 | 0 | 18.42 |
| 기존 Bonsai Score-on, 두 실험 공통 | 16.6111 | +0.2606 | 0.42976 | 875 → 5,268 | 0.14809 | 0.107 | 18.21 |
| 기존 Bonsai Score-off | 16.5482 | +0.1977 | 0.42541 | 875 → 5,494 | 0.08481 | 0.079 | 18.57 |
| 다중 장면 Score-on | 16.6973 | +0.3469 | 0.42828 | 875 → 5,387 | 0.10945 | 0.098 | 18.39 |
| 다중 장면 Score-off | **16.8780** | +0.5275 | 0.42891 | 875 → 5,416 | 0.10696 | 0.069 | 18.53 |
| 예산 일치 Bonsai 단독 Score-on | 16.7838 | +0.4334 | **0.43108** | 875 → 5,320 | 0.14848 | 0.091 | 18.45 |

기존 Bonsai Score-on은 Score-off 대비 +0.0629 dB 및 +0.00435 SSIM이었다. 원본 대비 PSNR 차이의 중앙값은 −0.064 dB였고 16/35뷰에서 개선됐다. 최대 이득은 DSCF0840 +5.339 dB, 최대 하락은 DSCF0824 −3.150 dB다. 평균 이득의 뷰별 분포가 고르지 않았다. Score-on 최대 이동은 3.418 월드 단위로 Score-off의 0.191보다 컸다. 좌표 분포 불일치와 큰 변위의 인과적 기여는 이 설계에서 분리하지 않았다. [뷰별 지표](../runs/ncsn-final-transfer-l2b2jwaz/per_view.csv) · [최대 개선 렌더](../runs/ncsn-final-transfer-l2b2jwaz/render_best.pdf) · [최대 하락 렌더](../runs/ncsn-final-transfer-l2b2jwaz/render_worst.pdf)

다중 장면 Score-on은 원본보다 25/35뷰에서 개선됐고, 전체 PSNR은 기존 Bonsai score보다 +0.0863 dB였다. 동일 정규화의 Score-off에는 −0.1806 dB, 동일 학습 예산의 Bonsai 단독에는 −0.0865 dB였다. SSIM도 두 통제보다 낮았다. 다중 및 단독 DSM fit은 각각 6.14초, 6.03초였으며 teacher 3DGS 학습은 Bonsai 45.70초(보관), Counter 30.76초, Room 27.62초였다. NCSN 온라인 실행 시간과 별개다. [시간 및 이동량](../runs/ncsn-final-multi-nxu3qlkn/comparison.csv) · [뷰별 지표](../runs/ncsn-final-multi-nxu3qlkn/per_view.csv) · [대표 렌더와 오차 지도](../runs/ncsn-final-multi-nxu3qlkn/render_median.pdf)

## 연구 질문과 한계

1. **RQ1 · 보정 강도.** 강도를 낮추면 255-view 손실이 줄었다. 같은 초기 scale과 점수를 가진 조건에서도 원본이 PSNR과 SSIM에서 가장 높았다. 이전 8-view의 +0.854 dB는 동일 Bonsai의 255-view teacher를 재사용한 결과다. 8-view와 255-view 비교는 SfM 초기 점 수와 품질도 다르므로 차이를 이미지 수 하나에 귀속할 수 없다. [보관 8-view 통계](../runs/bonsai-teacher-ablation-p9xduab4/seed_statistics.csv)
2. **RQ2 · 단일 장면 전이.** Kitchen에 같은 장면 teacher 없이 적용한 보정에서 평균 지표가 소폭 개선됐다. Score-off 대비 +0.063 dB였지만 한 seed이고, 뷰별 중앙값이 낮아 일반화나 안정적인 score 기여를 주장하기에는 부족하다.
3. **RQ3 · 다중 장면 사전학습.** 다중 장면 score가 원본보다 높았으나 Score-off와 예산을 맞춘 단독 모델을 넘지 못했다. 소스 장면 수를 늘렸을 때의 렌더 품질 우위는 확인되지 않았다. Kitchen 외의 대상과 반복 seed는 검증하지 않았다.

LPIPS 가중치는 실행 환경에서 사용하지 못해 미측정이다. 영상 지표는 새 시점 렌더 품질을 측정한다. 독립 depth/mesh로 표면 위치 오차를 평가하지 않았다. 이 결과를 바탕으로 새 아키텍처나 추가 파라미터 튜닝 없이 현재 실험을 마감한다.

## 실험 4 후보 · 학습 뷰 수 통제 · 미실행

실험 4에서는 NCSN의 효과가 3DGS 학습 뷰 수에 따라 달라지는지 검증한다. Bonsai에서 동일한 SfM 시작 XYZ, 행별 RGB, 초기 scale·rotation·opacity, teacher 체크포인트, λ, optimizer·densification과 학습 예산을 고정한다. 학습 이미지만 사전에 지정한 중첩 집합 `8 ⊂ 32 ⊂ 128 ⊂ 255`로 바꾸고, 공통 평가 37뷰는 고정한다. 각 뷰 수에서 동일 seed로 원본 SfM과 SfM+NCSN의 ΔPSNR·ΔSSIM을 짝지어 보고한다. 뷰 수에 맞춰 SfM 점군도 새로 만들 경우에는 별도의 실험으로 해석한다.

기존 Bonsai 8-view와 255-view 결과는 초기 SfM 점 수와 품질도 달랐다. 위 통제 비교가 있어야 학습 뷰 수만 바꿀 때 보정의 상대적 효과가 어떻게 변하는지 판단할 수 있다. 이 설계안의 구현·GPU 실행·결과는 아직 없다.

