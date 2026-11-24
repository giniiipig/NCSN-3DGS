# Bonsai SfM + NCSN seed 0 GPU 파일럿

8개 학습 뷰와 37개 평가 뷰, 동일 SfM 831점과 RGB, 780×520 및 1,000 iteration을 사용했다. 사전에 고정한 λ=0.25는 SfM 위치와 기존 NCSN sampler 종점 사이의 보간 계수다. [실행 설정](../../runs/bonsai-sfm-ncsn-p4zjul6p/config.json) · [전체 결과](../../runs/bonsai-sfm-ncsn-p4zjul6p/results.json)

| 초기화 | 최종 PSNR (dB) | 최종 SSIM | 최종 Gaussian 수 | 점군 재사용부터 학습 완료까지 (초) |
| --- | ---: | ---: | ---: | ---: |
| A · SfM | 14.624 | 0.45369 | 5,360 | 19.84 |
| B · SfM + NCSN, λ=0.25 | 15.545 | 0.47522 | 4,865 | 17.79 |
| C · Score-off, λ=0.25 | 14.298 | 0.45240 | 4,861 | 18.24 |
| SfM + NCSN, λ=0.50 | 15.015 | 0.46410 | 4,841 | 17.60 |
| SfM + NCSN, λ=1.00 | 14.643 | 0.44796 | 4,635 | 19.04 |

B는 A보다 평균 PSNR 0.920 dB, SSIM 0.02153 높았고, 37뷰 중 30뷰에서 PSNR이 높았다. DSCF5677에서 +6.937 dB, DSCF5773에서 −2.489 dB로 뷰별 편차가 있었다. B는 같은 난수와 경계 처리에서 score drift를 끈 C보다 1.247 dB 높았고, C는 A보다 0.326 dB 낮았다. 이 seed에서는 학습된 score가 렌더 품질에 기여했다. [뷰별 결과](../../runs/bonsai-sfm-ncsn-p4zjul6p/seed-0/per_view.csv) · [최대 개선 뷰](../../runs/bonsai-sfm-ncsn-p4zjul6p/seed-0/render_largest_B_minus_A.pdf) · [최대 하락 뷰](../../runs/bonsai-sfm-ncsn-p4zjul6p/seed-0/render_smallest_B_minus_A.pdf)

A와 B는 14 dB를 처음 관측한 스냅샷이 모두 iteration 250이었다. B는 100·250·500회 PSNR이 A보다 0.045~0.066 dB 낮았고, 750회부터 +0.404 dB로 역전했다. 기본 densification의 첫 예정 시점은 600회다. 500회와 750회 사이에 Gaussian 수가 늘어난 것은 확인했으며, densification의 인과적 기여는 분리하지 않았다. [PSNR 곡선](../../runs/bonsai-sfm-ncsn-p4zjul6p/seed-0/convergence_psnr.pdf) · [SSIM 곡선](../../runs/bonsai-sfm-ncsn-p4zjul6p/seed-0/convergence_ssim.pdf)

B의 CPU 보정은 0.100초였다. PLY 저장을 제외한 최적화 벽시계 시간은 A 17.01초, B 16.81초였고, 점군 재사용부터 모든 스냅샷 평가 완료까지 A 132.51초, B 131.94초였다. 캐시된 입력의 단일 순차 실행에서 측정한 차이이며 A가 먼저 실행됐다. 과거에 기록된 SIFT 생성은 4.73초, teacher 3DGS 학습은 45.70초, 두 NCSN 모델 합산 학습은 15.10초였다. 전체 COLMAP 포즈 등록과 좌표 NCSN 단독 학습 시간은 미측정이다. [시간 비교](../../runs/bonsai-sfm-ncsn-p4zjul6p/seed-0/comparison.csv)

λ를 1.00으로 높였을 때 A 대비 PSNR은 +0.018 dB였고 SSIM은 0.00573 낮았다. λ=0.25와 1.00의 평균 좌표 이동은 각각 0.187과 0.750 COLMAP 월드 단위였고, 화면에서 이탈한 원래 SIFT 관측이 각각 5건과 129건이었다. 이 관측 손실은 강한 보정의 성능 저하를 설명할 수 있는 가설이다. 독립 depth나 mesh를 확보하지 못해 실제 표면에 대한 위치 오차는 평가하지 못했다. [보정 점군](../../runs/bonsai-sfm-ncsn-p4zjul6p/seed-0/point_clouds.pdf) · [좌표 이동 분포](../../runs/bonsai-sfm-ncsn-p4zjul6p/seed-0/displacement.pdf)

모든 군은 전체 장면에서 등록한 COLMAP 포즈를 공유한다. B는 동일 Bonsai 장면 255-view teacher의 score와 정규화에 의존한다. Teacher는 8개 입력 외의 RGB 247장을 사용했고, 평가 RGB 37장과 겹치지 않았다. C는 학습된 score 없이 teacher 유래의 정규화와 월드 잡음 크기를 공유한다. GPU seed 1·2, LPIPS, 다른 장면에 대한 일반화는 미검증이다.

## 관련 연구와 후속 검증

FSGS는 희소 점 사이에 Gaussian을 추가하고, DNGaussian은 학습 중 depth prior를 적용한다. Initialize to Generalize는 SfM 대응, 추가 점 생성, 점군 정규화를 개선한다. 이번 실험은 기존 831개 좌표를 학습 전에 보정한다. SparseGS의 Mip-NeRF 360 설정은 12·24뷰이므로 이번 8뷰 PSNR과 직접 비교하기 어렵다. [FSGS](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/5583_ECCV_2024_paper.php) · [DNGaussian](https://arxiv.org/abs/2403.06912) · [Initialize to Generalize](https://arxiv.org/abs/2510.17479) · [SparseGS](https://vgl.ict.usc.edu/Research/SparseGS/)

현재 결과는 기존 dense teacher의 정보를 재사용할 때의 렌더링 품질 이점을 뒷받침한다. NCSN 자체의 기여를 확인하려면 동일 teacher 점군에서 최근접점 또는 국소 평균으로 SfM 좌표를 보정하는 기준선을 추가한다. 점 수·색상·학습 설정을 유지하고, 이동량과 보정 대상 행을 가능한 한 맞춘다. 이후 고정된 λ로 seed 1·2, 다른 장면을 평가한다. 별도의 sparse 입력 전용 주장을 하려면 대상 장면의 추가 RGB를 배제한 설정에서 효과를 측정해야 한다.
