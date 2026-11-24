# Sparse-view 3DGS 초기 위치 보정 결과 보고서

Bonsai의 **831개 초기 점 중 185개**에 대해 추가 뷰로 두 참조 위치를 독립적으로 계산했다. 이 집합에서 교차 재투영 개선량의 중앙값은 **0.198 px**였고 **133개**가 사전에 정한 보정 기준을 충족했다. 사용자 RTX A5000의 seed 0에서 참조 보정은 최종 PSNR을 원본 대비 +0.1655 dB, 이동량 일치 무작위 대비 +0.2202 dB 높였다. 37뷰 중 20뷰는 원본보다 낮았다. seed 1·2까지 반복한 결과 원본 대비 +0.135 ± 0.273 dB, 무작위 대비 +0.083 ± 0.122 dB였다(평균 ± 표본 SD). Seed 2에서는 참조군이 두 대조군보다 낮았다. [실험 설계](SPARSE_GEOMETRY_REFINEMENT_PLAN.md)

## 진행 상태

| 단계 | 상태 | 결과 및 사유 |
| --- | --- | --- |
| 0 데이터와 코드 감사 | 완료 | 보관 경로, 전체 뷰 자료, 체크포인트와 기존 측정 확인 |
| 1 동일 트랙 A/B CPU | 완료 | 운영 기준 통과. Bonsai known-pose 참조 부분집합에서 교차 재투영 개선 |
| 2 참조 보정 3DGS | 완료 | 세 seed의 GPU 비교 완료. 최종 평균 개선은 관측됐으나 방향의 이득은 일관되지 않음 |
| 3 국소 회귀 | 미실행 | 렌더 진단 및 Counter·Room의 행별 대응 검증 필요 |
| 4 Conditional NCSN | 미실행 | 잔차 예측 가능성과 동일 조건 회귀 비교가 먼저 필요 |
| 5 Kitchen 최종 평가 | 미실행 | Target 학습·평가와 강도 선택 미실행. Kitchen 전체 점군은 아카이브 헤더의 점 개수만 감사 |

## Stage 0 · 실제 파일과 환경

| 장면 | 로컬 축소 RGB 및 전체 뷰 등록 자료 | 보관 8뷰 점 |
| --- | --- | --- |
| Bonsai | RGB 292장 및 COLMAP cameras/images/points. 전체 뷰 206,613점. [장면 경로](../data/mipnerf360/bonsai) | 831행. 두 카메라와 두 SIFT 인덱스 및 재투영 오차. [NPZ](../runs/bonsai-sparse-colmap-v0a4qti7/triangulation.npz) |
| Counter | RGB 240장 및 COLMAP 세 파일. 전체 뷰 155,767점. [장면 경로](../runs/ncsn-final-multi-nxu3qlkn/data/counter) | 기존 전이 코드가 8뷰 SIFT를 생성한다. 행별 Source NPZ 및 검증된 대응표는 감사 범위에서 미확인 |
| Room | RGB 311장 및 COLMAP 세 파일. 전체 뷰 112,627점. [장면 경로](../runs/ncsn-final-multi-nxu3qlkn/data/room) | Counter와 같은 상태 |
| Kitchen | 로컬 RGB 43장 및 전체 뷰 cameras/images. 로컬 ZIP에는 RGB 279장 및 전체 뷰 점 241,367개. [로컬 경로](../runs/ncsn-final-multi-nxu3qlkn/data/kitchen) · [아카이브](../data/mipnerf360/360_v2.zip) | 875행. XYZ·RGB·관측 카메라 인덱스. [NPZ](../runs/ncsn-final-multi-nxu3qlkn/initial_sfm.npz) |

Bonsai·Counter·Room의 전체 뷰 `points3D.bin`에서 재투영 오차 및 트랙 레코드가 존재함을 확인했다. 알고리즘은 `images.bin`의 2D 위치와 트랙 ID를 사용했다. 기존 8뷰 SIFT 인덱스는 전체 뷰의 키포인트 ID와 독립이다. 보관 Bonsai teacher PLY, Counter·Room teacher 체크포인트와 PLY, 기존 좌표 NCSN 및 다중 장면 NCSN 체크포인트가 존재한다. 별도 독립 3D 기하 GT는 확인되지 않았다. [경로·포맷 감사 JSON](../runs/sparse-geometry-audit-01/inventory.json)

Stage 1은 4136 CPU에서 Python 3.10 환경, OpenCV 5.0.0, NumPy 2.2.6, SciPy 1.15.3으로 실행했다. CPU 장면 preflight는 기존 PyTorch 가상환경의 NumPy 1.21.5 설정을 재사용했다. 셸의 `nvidia-smi -L`은 NVIDIA 드라이버와 통신하지 못했고, COLMAP 실행 파일도 PATH에 없었다. RTX A5000은 이전 GPU 결과에 기록된 장치다. [실행 환경](../runs/bonsai-track-refinement-cpu-03/config.json) · [로컬 GPU 확인](../runs/sparse-geometry-audit-01/inventory.json)

### 보관된 결과 · 새 측정과 별개

| 실험과 군 | PSNR dB | SSIM |
| --- | ---: | ---: |
| Bonsai 8뷰 원본, 3-seed 평균 | 14.452 | 0.45181 |
| Bonsai 8뷰 동일 장면 teacher Score-on | 15.306 | 0.46963 |
| Bonsai 8뷰 Score-off | 14.874 | 0.45655 |
| Bonsai 255뷰 고정 scale 원본 | 25.9140 | 0.85847 |
| Kitchen 원본, seed 0 | 16.3505 | 0.42406 |
| Kitchen 기존 Bonsai Score-on | 16.6111 | 0.42976 |
| Kitchen 기존 Bonsai Score-off | 16.5482 | 0.42541 |
| Kitchen 다중 장면 Score-on | 16.6973 | 0.42828 |
| Kitchen 다중 장면 Score-off | 16.8780 | 0.42891 |

Bonsai 8뷰 Score-on의 평균 짝지은 이득은 원본 대비 +0.854 ± 0.408 dB, Score-off 대비 +0.432 ± 0.339 dB였다. 동일 장면의 추가 RGB 247장을 쓴 teacher와 보정 후 scale 계산이 포함된다. 255뷰 고정 scale sweep에서는 원본이 모든 보정 강도를 앞섰다. Kitchen의 기존 Bonsai Score-on은 Score-off 대비 +0.063 dB였고 다중 모델은 −0.181 dB였다. 이동량이 점별로 통제되지 않았고 Kitchen은 한 seed였다. Kitchen에 대한 DSM 3.907 대 영벡터 2.977은 합성 잡음 실험이다. 이 수치는 실제 표면 오차를 측정하지 않는다. [Bonsai 결과](../runs/bonsai-teacher-ablation-p9xduab4/REPORT.md) · [고정 scale과 Kitchen 결과](FINAL_NCSN_SUITE.md) · [DSM 진단](../ncsn-diagnosis/REPORT.md)

## Stage 1 · 새 CPU 측정

기존 SIFT 루틴으로 보관된 XYZ·RGB·관측 인덱스를 정확히 재현했다. 보관된 float32 좌표로 원 관측을 다시 투영했을 때 오차의 최대 차이는 0.0000353 px였다. 기본 실행 로그의 CPU 처리 시간은 12.9초였다. 전체 모델과 보관 점 모두 같은 고정 COLMAP 포즈·좌표계를 사용하므로 별도 similarity transform이 필요하지 않았다. 8뷰와 렌더 평가 37뷰를 빼고 남긴 247개 후보 이미지의 저장 관측 중 각 트랙에 속한 관측만 A/B 적합에 사용했다.

| 대응 및 참조 단계 | 수 | 831점 대비 |
| --- | ---: | ---: |
| 양쪽 SIFT 관측에서 같은 트랙 확인 | 190 | 22.9% |
| 중복 제거 후 독립 트랙 | 187 | 22.5% |
| A/B 교차 평가 가능 | 185 | 22.3% |
| 보정 기준 통과, pooled 참조 적용 | 133 | 16.0% |

1 px 반경에서 280행은 한쪽 이상에서 유일 대응 후보가 없었으며 별도 272행은 모호했다. 89행은 두 관측이 서로 다른 트랙을 가리켰다. 중복 트랙 3행을 제외했고, 2행은 추가 관측 수가 부족했다. 적격 185점 중 174점에서 양방향 재투영이 모두 개선됐고, 11점은 그 조건을 충족하지 않았다. 적격이었으나 최종 보정 기준을 통과하지 못한 점은 총 52개다.

| 적격점 185개의 측정 | 중앙값 |
| --- | ---: |
| 원본 → B 참조의 A 재투영 오차 | 0.4565 → 0.2544 px |
| 원본 → A 참조의 B 재투영 오차 | 0.4517 → 0.2489 px |
| 행별 두 방향 개선 평균 | +0.1977 px |
| A/B 위치 차이 | 0.00581 월드 단위 |
| 원본 대비 A/B 이동 크기 | 0.01759 / 0.01798 월드 단위 |
| A/B 이동 방향 코사인 | 0.9941 |
| 1 px 독립 오차 가정의 최약축 표준편차 A/B | 0.03291 / 0.03302 월드 단위 |
| 보정한 133점의 pooled 이동 | 0.02051 월드 단위 |

| A/B 중 더 작은 값의 구간 | 적격 | 보정 채택 | 교차 개선 중앙값(px) |
| --- | ---: | ---: | ---: |
| 그룹당 관측 3–4개 | 9 | 3 | +0.1411 |
| 그룹당 관측 5–8개 | 21 | 13 | +0.1978 |
| 그룹당 관측 9개 이상 | 155 | 117 | +0.2004 |
| 최대 시차 2° 이상 5° 미만 | 1 | 0 | +0.0711 |
| 최대 시차 5° 이상 15° 미만 | 36 | 19 | +0.2337 |
| 최대 시차 15° 이상 | 148 | 114 | +0.1958 |

관측 9개 이상인 트랙이 적격 집합의 84%였다. 낮은 시차 구간은 사례가 한 건뿐이다. 알려진 포즈 조건의 엄격한 대응 필터에서도 실제 이동 방향과 교차 재투영 개선이 관측됐지만, 오차의 최약축 척도가 중간 이동 크기보다 컸다. 이는 포즈와 관측 오차를 온전히 반영한 신뢰구간이 아니라 1 px 가정의 민감도다. 두 참조는 동일한 포즈 편향과 트랙 오대응을 공유할 수 있고, 방향 코사인에는 동일 원본 좌표를 빼는 구조의 영향도 있다. 대응 필터를 통과한 점에 대해서만 결론을 낸다. 전체 뷰 COLMAP은 기존 37뷰도 등록 및 트랙 구성에 사용했으므로 37뷰 픽셀을 새 적합에서 제외해도 포즈와 트랙 구성의 간접 의존성은 남는다. 후속 8뷰-only 주장을 하려면 별도 입력 포즈 및 대응 프로토콜이 필요하다.

[설정·해시](../runs/bonsai-track-refinement-cpu-03/config.json) · [정량 JSON](../runs/bonsai-track-refinement-cpu-03/results.json) · [행별 CSV](../runs/bonsai-track-refinement-cpu-03/tracks.csv) · [좌표 NPZ](../runs/bonsai-track-refinement-cpu-03/positions.npz) · [재투영·참조 차이·공간 분포 그림](../runs/bonsai-track-refinement-cpu-03/track_geometry.png) · [실행 로그](../runs/bonsai-track-refinement-cpu-03/run.log)

## Stage 2 · Bonsai RTX A5000 seed 0

세 군을 PyTorch 2.14.0+cu130과 CUDA 13.0의 사용자 GPU 환경에서 1,000회 학습하고 각 시점에서 동일한 37뷰를 평가했다. 초기 점 831개와 RGB, 원본 좌표에서 계산한 초기 속성, 알려진 포즈, 뷰 분할, 최적화와 densification 설정을 공유했다. B와 C는 같은 133점을 이동했으며 점별 이동 길이의 최대 차이는 5.68×10⁻⁷ 월드 단위였다. 참조에는 추가 관측을 썼다. 렌더 학습 RGB는 입력 8장이다.

| 군 | 최종 PSNR (dB) | 최종 SSIM | 최종 Gaussian | 첫 학습 뷰 loss | GPU 학습 (초) |
| --- | ---: | ---: | ---: | ---: | ---: |
| A 원본 | 14.5643 | 0.45435 | 5,257 | 0.30066666 | 27.20 |
| B 참조 보정 | 14.7298 | 0.45819 | 5,288 | 0.30066416 | 19.44 |
| C 점별 이동량 일치 무작위 | 14.5096 | 0.45015 | 5,400 | 0.30066627 | 20.29 |

B–A는 **+0.1655 dB, +0.00384 SSIM**, B–C는 **+0.2202 dB**다. 사전에 정한 두 PSNR 비교의 +0.10 dB 기준과 원본 SSIM 기준을 통과했다. LPIPS는 미측정이다. 첫 학습 뷰는 세 군 모두 DSCF5607.JPG였고 loss 차이는 0.000003 미만이었다. 500회에는 원본 14.8676 dB, 참조 14.8584 dB로 참조가 −0.0092 dB였다. 평균 이점은 측정한 스냅샷 중 1,000회에서 뚜렷했다. Densification 이후 차이가 생기는 양상과 일치하며, 이 결과만으로 원인을 특정하거나 수렴 가속을 주장할 수 없다. 학습 시간도 각 군에서 한 번 측정했다.

뷰별 B–A 중앙값은 **−0.0383 dB**였고, **20/37뷰(54.1%)**가 하락했다. 최대 개선은 DSCF5589.JPG의 +3.5266 dB, 최대 하락은 DSCF5701.JPG의 −2.9587 dB였다. 따라서 평균 이득과 함께 뷰별 변동을 보고한다. 세 군의 최종 체크포인트, 다섯 스냅샷별 37쌍의 렌더·GT 및 평가 이미지 이름을 확인했다. 이 비교는 신뢰 가능한 참조로 초기 XYZ를 옮겼을 때의 효과를 보여주는 same-scene 진단이다. 미학습 장면에서 예측한 보정의 효과는 아직 측정하지 않았다.

[GPU 설정](../runs/bonsai-track-render-gpu-seed0/config.json) · [최종 지표](../runs/bonsai-track-render-gpu-seed0/results.json) · [수렴 CSV](../runs/bonsai-track-render-gpu-seed0/convergence.csv) · [뷰별 CSV](../runs/bonsai-track-render-gpu-seed0/per_view.csv) · [렌더 진단 그림](../runs/bonsai-track-render-gpu-seed0/render_diagnostic.png) · [GPU 로그·모델](../runs/bonsai-track-render-gpu-seed0) · [seed 1·2 실행 안내](SPARSE_GEOMETRY_REFINEMENT_HANDOFF.md)

### seed 1·2 반복 및 최종 해석

| Seed | 원본 PSNR | 참조 PSNR | 무작위 PSNR | 참조−원본 | 참조−무작위 | 참조−원본 SSIM | 원본보다 낮은 뷰 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 14.5643 | 14.7298 | 14.5096 | +0.1655 | +0.2202 | +0.00384 | 20/37 |
| 1 | 14.7264 | 15.1169 | 15.0746 | +0.3905 | +0.0423 | +0.01158 | 15/37 |
| 2 | 14.6404 | 14.4882 | 14.5004 | −0.1522 | −0.0122 | −0.00239 | 22/37 |
| 평균 ± 표본 SD | — | — | — | +0.1346 ± 0.2727 | +0.0834 ± 0.1216 | +0.00434 ± 0.00700 | — |

최종 PSNR 단위는 dB다. Seed 1에서는 무작위 이동만으로도 원본 대비 +0.3482 dB여서, 참조 방향의 추가 이득은 +0.0423 dB였다. 동일한 +0.10 dB 두 비교와 SSIM 기준을 반복 결과에 대입하면 seed 0만 충족한다. 500회 시점에서 참조군은 세 seed 모두 원본보다 약 0.009–0.013 dB 낮았다. 최악 뷰의 차이는 seed 2에서 −6.39 dB였다. 참조 방향의 일관된 이점이나 수렴 가속을 뒷받침하기에는 부족하다. 세 seed와 한 장면만으로 초기화 효과가 없다고 일반화하기도 어렵다.

Seed 1의 첫 실행은 원본군 평가 중 사용자 중단으로 부분 결과만 남았다. 별도 재실행으로 세 군을 모두 완료했다. 성공한 세 실행에서 37개 평가 이미지 이름과 세 군의 최종 체크포인트를 확인했다. [seed 0](../runs/bonsai-track-render-gpu-seed0/results.json) · [seed 1 재실행](../runs/bonsai-track-render-gpu-seed1-retry1/results.json) · [seed 2](../runs/bonsai-track-render-gpu-seed2/results.json)

## 코드, 실패 기록과 가설 판정

- [CPU 검증 스크립트](../scripts/audit_bonsai_track_refinement.py)는 보관 SIFT 재현과 동일 트랙 연결, robust triangulation, 행별 교차 평가를 수행한다. [렌더 파일럿 진입점](../experiments/sfm_ncsn/track_reference_pilot.py)은 기존 장면 생성·스케일 고정·3DGS train/render·지표 루틴을 재사용한다. 기존 결과와 체크포인트를 수정하지 않았다.
- 첫 두 CPU 시도는 보관 float32 XYZ의 재투영 차이에 0.00002 px 허용오차를 적용해 114행에서 중단됐다. 정상 반올림 차이를 허용하도록 키포인트 확인에 0.001 px 한계를 적용하되, SIFT XYZ·RGB·인덱스의 정확 일치와 보관 오차의 재현 검사는 유지했다. 대응 반경·참조 품질·보정·진행 기준은 동일했다. [첫 실패](../runs/bonsai-track-refinement-cpu-01/run.log) · [두 번째 실패](../runs/bonsai-track-refinement-cpu-02/run.log)

| 가설 | 판단 |
| --- | --- |
| H1 국소 기하의 장면 간 예측 우위 | 판단 보류. 모델과 장면 간 비교를 수행하지 않았다. |
| H2 재현 가능하고 학습 가능한 보정량 | Bonsai known-pose 적격점의 **재현 가능한 참조 보정량**에는 제한적으로 지지. 미학습 장면에서의 예측 가능성은 판단 보류. |
| H3 위치 보정의 렌더 품질 이점 | **판단 보류.** 세 seed 평균은 양수였지만 seed 2에서 두 대조군보다 낮았고, 일관된 방향 이점과 초기 수렴 개선은 확인되지 않았다. |
| H4 Conditional NCSN이 회귀보다 유리 | 판단 보류. 새 회귀와 NCSN 모두 미실행. |

**뷰별 CPU 집계.** 평가 37뷰를 seed 사이에서 이미지 이름으로 비교했다. 참조가 원본보다 세 seed에서 모두 낮은 뷰는 4개, 무작위보다 모두 낮은 뷰는 3개였다. DSCF5741.JPG는 유일하게 두 대조군보다 세 seed 모두 낮았다. 이 뷰의 참조−원본 차이는 −0.038 / −0.326 / −1.004 dB였다.

**다음 우선순위는 DSCF5741.JPG의 기존 500회·1,000회 렌더와 원본을 비교해 오차가 커진 위치를 찾는 것이다.** 손실이 같은 표면에 집중되는지 확인하고 검사 결과로 다음 반증 실험을 정한다. 이 37뷰에서 보정 강도나 점 선택을 조정하면 성능은 별도 평가 분할에서 다시 검증해야 한다. 회귀, Conditional NCSN 및 Kitchen 최종 평가는 보류한다.
