# 범주별 3D 형상 prior를 이용한 sparse-view 3DGS 보완 타당성

검토일 2026-11-24 UTC. 근거는 **확인**(파일·코드·논문 확인), **실측**(보관 결과 또는 이번 CPU 시간 측정), **해석**(수학적 결과나 자료에 대한 판단), **제안**(이후 검증할 설계)으로 구분한다.

## 후속 실험 결과

아래 타당성 검토 이후 188개 추가 소스를 조사해 91개가 6뷰 및 참조 점군 기준을 통과했다. 6·12·24뷰가 모두 유효한 소스 105개로 NCSN을 학습하고, 개발 객체 3개에서 GPU 렌더 96조건을 검증했다. 모든 군은 평가 객체의 같은 6뷰로 복원했다. 6뷰·6,000 step은 기본 3DGS보다 +0.569 dB, 복셀 기준보다 +0.079 dB, 같은 거리의 무작위 방향보다 +0.283 dB였다. 그 외 뷰 수와 체크포인트의 효과는 혼재했고 독립 평가 객체의 결과는 없다. 이 범위에서는 개발 객체의 국소적인 개선을 확인했다. [소스 감사](runs/co3dv2_toybus_training_expansion_audit/REPORT.md) · [렌더 보고서](runs/co3dv2_toybus_view_sweep/REPORT.md)

## 1. Executive Summary

**판정은 Conditional Go다. CO3Dv2 toybus에서 voxel과 템플릿 파일럿을 먼저 수행할 근거가 있다. Conditional NCSN은 같은 점 수에서 이 단순 기준선을 넘을 때 채택한다.**

- **확인.** 기존 위치 보정기는 관측 SfM 점을 출발점으로 삼는 좌표 모델이다. 당시 학습 데이터는 dense-view teacher의 Gaussian 중심이므로 이미 조밀한 장면 분포를 학습한 경우가 있다. 다만 평가 객체의 부분 점군으로 전체 형상을 선택하는 조건부 모델은 아니며, 일반 초기화 경로는 점을 늘리지 않는다. 신규 아이디어가 직접 바꾸는 것은 **학습 데이터의 관측 범위, 객체별 conditioning, 신규점의 배치 범위**다.
- **확인.** 다운로드한 CO3Dv2 toybus 전체는 29.13 GB(27.13 GiB), 262개 촬영 시퀀스, 카메라가 기록된 RGB 46,859장, 재구성 점군 234개다. 공식 few-view dev 학습 207개와 평가 27개 모두 점군을 갖는다. 이 점군으로 geometry 파일럿을 시작할 수 있다. 개별 버스의 후면 커버리지와 실물 디자인의 중복 여부는 아직 검증되지 않았다.
- **해석.** 기존 삽입 실패로 범주 prior까지 기각할 수 없다. 기존 실험은 Bonsai의 부모 점 사이 후보를 미세 이동했고, 삽입 위치 외에도 opacity·footprint가 렌더 결과에 영향을 줬다. 반대로 범주 prior가 제안한 위치라도 입력에서 완전히 가려진 표면의 실제 모양과 색은 일반적으로 유일하게 결정되지 않는다.
- **제안.** 후속 검증은 **추가점 자체 → 범주 prior → 관측점 조건 → 확률적 샘플링** 순서로 효과를 분리한다. 현재 위치 보정 평가가 끝난 뒤 착수한다. 이번 검토에서는 기존 산출물을 읽고 CPU 연산 시간만 측정했다. 새 모델 학습과 후속 렌더 실험은 미실행이다.

## 2. 기존 프로젝트 분석

### 학습 자료와 실제 연산

| 구성 | 확인한 현재 동작 |
| --- | --- |
| 학습 자료 | 보관 Bonsai 파일럿은 dense teacher PLY에서 학습 4,096점과 점 단위 검증 2,048점을 사용한다. 다중 장면 모델은 Bonsai·Counter·Room의 dense teacher 중심을 좌표 변환 후 균형 표본으로 사용한다. toybus 경로는 공식 학습 집합에서 분리한 16개 학습·4개 검증 시퀀스의 teacher를 사용하며, 시퀀스당 준비된 최대 64개 teacher 뷰로 1,000회 최적화한다. [Bonsai 설정](runs/NCSN-iso-bonsai-9ptcvz6h/config.json) · [다중 설정](runs/ncsn-final-multi-nxu3qlkn/config.json) · [toybus 실행기](experiments/sfm_ncsn/co3d_toybus.py#L278) |
| 모델과 손실 | 감사한 전이 및 densification 경로는 `ToyScoreNetwork`의 64–64 SiLU MLP를 사용한다. 입력은 정규 XYZ, $\log\sigma$, 0으로 채운 7개 feature다. 따라서 이 경로에서 실제 학습하는 것은 정규화된 teacher 중심의 **좌표 주변분포**다. 표준 잡음 $\epsilon$ 예측의 $E\|\hat\epsilon-\epsilon\|_2^2$를 최소화하고 $s=-\hat\epsilon/\sigma$로 변환한다. toybus와 다중 장면 경로의 σ는 0.02, 0.05, 0.10, 0.20이고 Adam 3,000 step, batch 256, 학습률 0.001이다. 과거 ray 조건 등을 따로 다룬 파일럿은 존재한다. [MLP](scripts/run_ncsn_isotropic_toy.py#L25) · [DSM](experiments/sfm_ncsn/final_transfer.py#L221) · [설정](scripts/run_ncsn_bonsai_pilot.py#L20) |
| 초기 XYZ 보정 | 기존 SfM 위치에서 시작해 σ마다 8회의 Langevin 업데이트를 한다. $h=0.15\sigma^2$, drift $hs/2$, 확률항 $\sqrt h\,z$를 사용하고, 입력 프러스텀 2개 이상 및 범위 조건을 통과한 이동만 반영한다. 최종 위치는 원점과 제안점 사이에서 λ=0.25로 보간한다. 프러스텀은 투영 범위 검사이며 가림 판정과 다르다. [샘플러](experiments/sfm_ncsn/run.py#L120) · [월드 변환](experiments/sfm_ncsn/final_transfer.py#L153) |
| Gaussian 추가 | 기본 3DGS는 화면 공간 gradient에 따라 clone/split하고 opacity·크기를 이용해 prune한다. Bonsai 파일럿은 기본 densification 직후인 600회 체크포인트에서 근접 부모 간 중간점 후보 256개를 선택했다. 중간점, 작은 결정론적 score drift, 같은 점별 길이의 무작위 이동 비교에서 부모의 비위치 속성을 공유했다. 이 score drift에는 Langevin 잡음이 없었다. 신규 후보는 기존 부모 주변에서만 시작한다. [기본 학습 루프](vendor/gaussian-splatting/train.py#L191) · [후보 생성](experiments/sfm_ncsn/guided_densification.py#L44) · [파일럿 보고서](docs/NCSN_GUIDED_DENSIFICATION_REPORT.md) |

### 실측 결과와 해석

| 결과 | 판단 범위 |
| --- | --- |
| Bonsai same-scene 8뷰 초기 보정은 원본 대비 +0.854 ± 0.408 dB. | teacher가 같은 장면의 추가 RGB 247장을 사용했다. 해당 장면의 개선 증거이며 미학습 객체 전이 효과와 구분한다. [최종 보고서](runs/final_ncsn_validation_20261123/FINAL_REPORT.md) |
| Kitchen 길이 일치 무작위 대비 단일 모델 +0.608 ± 0.218 dB, 다중 모델 +0.142 ± 0.124 dB. 평균 초기 8뷰 렌더 손실은 두 score 모델 모두 증가. | 단일 모델만 그 실험의 사전 기준을 통과했다. teacher 좌표 밀도의 score, 입력 이미지 손실 gradient, 최종 홀드아웃 품질은 서로 다른 양이다. 장면 수는 하나다. [길이 일치 대조](runs/final_ncsn_validation_20261123/E2_matched_random/REPORT.md) · [gradient 정렬](runs/final_ncsn_validation_20261123/E1_gradient_alignment/REPORT.md) |
| Bonsai seed 0 삽입의 PSNR은 기본 14.8267, 중간점 14.0807, score 14.0611, 길이 일치 무작위 14.4360 dB. score가 중간점 대비 −0.0197 dB, 무작위 대비 −0.3749 dB이고 SSIM도 낮았다. | 삽입 자체와 score의 결과를 같은 실행에서 분리할 수 있다. 이 조건에서 score 방향의 이점은 관측되지 않았다. [삽입 결과](docs/NCSN_GUIDED_DENSIFICATION_REPORT.md#gpu-비교군--seed-0-완료) |
| 별도 짝지은 삽입에서 초기 alpha 상한 0.05는 같은 중간점 대비 +0.6587 dB를 회복했지만 기본군에 −0.4348 dB였다. 다른 짝지은 실험에서 scale 절반은 같은 alpha의 군보다 −0.1844 dB였다. | 초기 비위치 속성이 렌더 결과에 영향을 준다는 직접 증거다. 잘못된 깊이, 기존 표면 가림, 미관측점의 약한 gradient, teacher 분포 편향의 개별 기여는 추정이다. 서로 다른 재실행의 원본 절대값을 섞어 효과를 계산하지 않는다. [opacity 및 scale 대조](docs/NCSN_GUIDED_DENSIFICATION_REPORT.md#후속-진단--신규-중간점-opacity-제한) |

**현재 toybus 작업 상태.** 03:09:54 UTC 확인 시 teacher 완료 포인터 20개와 NCSN 체크포인트 1개, A/B 평가 완료 포인터 12/48개가 있었고 최종 객체 집계는 생성 전이었다. 저장된 NCSN 기록에는 학습 5,856점, 검증 1,464점(각 시퀀스 366점), DSM 3,000-step CPU 학습 5.93초가 기록됐다. 이 실행의 source validation DSM은 첫 기록 3.0105에서 마지막 3.0364로 변했다. 렌더링 효과는 최종 A/B 결과로 판단해야 한다. [학습 기록](runs/co3dv2_toybus_transfer/models/ncsn/attempt_4_99wi5c/results.json) · [평가 프로토콜](runs/co3dv2_toybus_transfer/REPRODUCE.md)

## 3. 데이터셋 분석 결과

**확인 방법.** ZIP 중앙 디렉터리를 읽고, 시퀀스·프레임 주석 및 few-view dev 목록의 ID와 자산 경로를 대조했다. PLY 헤더 하나를 직접 읽었다. ZIP 전체를 재압축하거나 풀어 쓰지 않았다. 앞선 공식 체크섬 검증 기록의 세 파일이 현재 존재한다. [체크섬](runs/co3dv2_toybus_transfer/archive_verification.log) · [기존 28개 시퀀스 준비 감사](runs/co3dv2_toybus_transfer/prepare_audit.json)

| 항목 | 확인 결과 |
| --- | --- |
| 이름·크기 | Meta CO3Dv2 `toybus` 촬영 데이터. `toybus_001.zip`은 20.049 GB이지만 000–002 총합은 29,134,087,157 bytes다. 압축 파일 엔트리에서 depth가 약 22.80 GB, RGB가 약 2.93 GB, PLY가 약 1.62 GB다. 용량의 대부분은 여러 시점의 depth다. |
| 객체 수 | 주석의 고유 시퀀스 ID 262개, RGB 프레임 46,859개, 시퀀스당 4–202장(중앙값 202장). 이 값은 객체 단위 촬영 시퀀스 수다. 같은 상품 디자인이나 동일 실물의 재촬영 여부를 판별할 신뢰 가능한 고유 디자인 ID는 확인되지 않았다. |
| 자산 | 46,859개 프레임의 RGB·전경 마스크·depth 경로가 아카이브와 모두 일치했고 카메라가 전부 기록됐다(`ndc_isotropic`). depth 마스크도 같은 수다. 시퀀스별 PLY 주석 234개 모두 실제 파일과 일치한다. 주석상 점 수는 14,527–980,001개, 중앙값 425,355개다. 확인한 PLY 예시는 XYZ·RGB vertex로 구성됐다. Mesh와 렌더링용 3DGS 속성 파일은 ZIP 목록에 없다. |
| 분리 | 공식 few-view dev의 학습 207개와 평가 27개는 겹치지 않는다. 공식 val/test가 같은 27개 시퀀스를 공유하므로, 별도 검증 객체는 공식 학습 207개에서 분리한다. 이 234개 모두 PLY가 있다. 나머지 28개는 이 dev 시퀀스 집합 밖이다. 기존 준비는 16/4/8만 선택했다. 후속 파일럿 설계에 이미 결과를 열어 본 8개를 재사용한다면 탐색 결과로 해석하고, 최종 주장은 별도로 잠근 객체에서 검증한다. |

**어떤 3D 타깃을 만들 수 있나.** 1차 타깃으로 학습 객체의 재구성 PLY를 전경·outlier 필터링하고 voxel 균등화해 사용할 수 있다. depth-mask를 적용한 depth 융합을 선택할 경우 카메라 정합·depth 스케일·360° 커버리지를 검증한다. 이 자료에서 추출한 좌표는 **다중 뷰 사진측량 기반 표면 참조**다. 360°·바닥면·반사 부위까지 완전한 실측 표면으로 가정할 수 없다. teacher 중심은 약한 표면 참조 대신 별도 방식의 학습 타깃으로 비교할 수 있다. 관측된 모든 뷰를 teacher에 쓰더라도 test teacher는 평가에만 쓴다. [CO3D 제작 방식](https://ai.meta.com/blog/common-objects-in-3d-dataset-for-3d-reconstruction/)

**정렬과 일반화.** 카메라 up과 관측 SfM을 이용한 similarity transform부터 검증한다. 현행 `frame_from_input()`은 첫 입력 카메라 방향을 사용하므로 그 축을 버스의 앞 방향으로 해석하면 좌우·앞뒤가 섞일 수 있다. 일부만 보이는 점군의 중앙값과 반경도 3/6/12뷰마다 달라질 수 있다. 학습 객체는 같은 sparse-view 입력에서 추정한 변환을 partial과 dense target 모두에 적용한다. 여러 초기 축 후보를 시험하더라도 시점·실루엣은 입력 자료로만 비교하며, test 참조에 맞춘 ICP나 정답 bbox는 금지한다. 디자인 중복은 메타데이터만으로 판단하기 어려우므로 대표 프레임을 묶어 점검하고 가능한 경우 디자인 군집 단위로 분리한다. toybus 내부 전이 파일럿에 추가 다운로드는 필요하지 않다. 실제 도로 버스나 다른 범주의 일반화, 실측 3D 정확도까지 주장하려면 그에 맞는 별도 외부 데이터가 필요하다. [현행 변환](experiments/sfm_ncsn/final_transfer.py#L47)

## 4. 선행연구와의 비교 및 차별성

지정 논문 네 편의 원문을 열람했다. PVD는 arXiv PDF 대신 ICCV 공식 PDF의 §3.3과 §4를 확인했다.

| 연구 | 원문에서 확인한 방법 | 이번 설계에 주는 기준 |
| --- | --- | --- |
| **DiffGS** | §3.2의 GauPF는 최근접 teacher Gaussian 중심까지의 거리를 잘라 [0,1] 값으로 변환한 위치 함수다. §3.4는 높은 GauPF 영역을 octree로 탐색하고, proxy 위치를 GauPF로 최적화한 뒤, 별도 함수 GauCF/GauTF로 색·회전·scale·opacity를 얻는다. 부록 A.2의 completion은 완성 3DGS를 8개 spatial chunk로 나누고 7개를 가린 partial로 실험하며, 변형 PointNet의 global embedding으로 latent diffusion을 조건화한다. | 위치와 속성을 분리하거나 PointNet으로 partial GS를 조건화하는 아이디어가 이미 있다. 제안은 실제 희소 영상에서 삼각측량된 점을 조건으로 쓰고, 전체 GS 대신 부족한 위치에 정량이 통제된 소수의 점을 추가한다. [원문](https://arxiv.org/html/2410.19657v2) |
| **Point-Voxel Diffusion** | §3.3은 관측 partial 점을 forward와 reverse 과정에서 고정한다. 누락 점에만 noise를 주고, reverse step마다 관측·생성 점을 함께 넣는 point–voxel 모델을 쓴다. §4에서는 단일 시점에서 얻은 partial shape 조건으로 완성과 다양성을 비교한다. | 관측점을 고정하고 누락 점들끼리 정보를 공유하게 하는 직접적인 참고다. 기존 보정과 신규 생성을 분리하고, 경량 점별 모델의 일관성이 부족할 때 소규모 패치 단위 결합을 먼저 고려한다. [CVF 공식 원문](https://openaccess.thecvf.com/content/ICCV2021/papers/Zhou_3D_Shape_Generation_and_Completion_Through_Point-Voxel_Diffusion_ICCV_2021_paper.pdf) |
| **FSGS** | §3.2의 proximity score는 kNN 평균 거리이고, threshold를 넘은 점의 연결 edge 중간에 새 Gaussian을 만든다. §3.3은 perturbation으로 pseudo-view를 만들고 입력·pseudo-view의 단안 깊이와 렌더 깊이 사이 Pearson 상관으로 상대 깊이를 정규화한다. | 중간점은 강한 비범주 기준선이다. FSGS 전체를 비교할 경우 깊이·pseudo-view를 추가한 별도 방법으로 취급한다. 현재 프로젝트의 중간점 파일럿은 FSGS 전체 재현 결과와 동일하게 해석할 수 없다. [원문](https://arxiv.org/html/2312.00451) |
| **DreamCar** | Car360의 5,600개 합성 차량으로 차량 특화 3D-aware 생성 prior를 구축하고, SDS·대칭·pose refinement를 이용해 소수 영상의 차량 재구성을 유도한다. | 범주에 맞춘 prior의 동기와 알려진 대칭의 제약을 참고할 수 있다. 차체 좌우 대칭과 앞뒤 대칭은 구별한다. 제안은 이미지 생성 또는 SDS 대신 좌표 후보를 직접 배치한다. [원문](https://arxiv.org/html/2407.16988) · [저자 프로젝트](https://xiaobiaodu.github.io/dreamcar-project/) |

**차별화 가능한 연구 질문.** 같은 SfM·같은 점 추가 예산에서 **미학습 toybus의 관측 범위에 따라 좌표 전용 prior가 단순한 범주 평균 또는 정렬 템플릿보다 더 나은 신규점 배치와 홀드아웃 렌더를 만드는가?** 문제와 구성요소의 최초성 대신, 구체적 통제와 기하·렌더 지표의 분리로 기여를 정의한다.

## 5. 수학적 타당성

**조건부 점밀도 자체는 학습 가능하다.** 학습 시퀀스마다 실제 sparse SfM $O$와 같은 객체의 dense 참조 $X_0$를 짝짓고 $x_\sigma=x_0+\sigma\epsilon$로 교란한다. noise-weighted DSM 또는 표준 잡음 회귀는 데이터 분포와 관측 조건이 일치하면 $\nabla_x\log p_\sigma(x\mid O)$를 추정한다. 파일럿에서 3/6/12뷰별 가림과 SfM 오차는 실제 입력으로 구성한다. 완성 점군에서 균일하게 점을 지운 synthetic subsampling은 구현 점검에는 쓸 수 있으나 실제 SfM의 질감 편향과 연속 가림을 재현하는 대용 평가로 해석하지 않는다.

**Score는 밀도의 순위가 아니다.** 가우시안 밀도 $p(x)\propto\exp[-x^2/(2v)]$의 score는 $-x/v$다. 밀도가 가장 높은 $x=0$에서 score 크기는 0이고, 중심에서 멀수록 크다. $\|s\|$로 표면 후보의 우선순위를 매기지 않는다. 1차 기준선은 검증 가능한 voxel 밀도나 템플릿의 표면까지 거리로 후보를 만들고 최소 간격·가시성 제약을 적용한다. NCSN에서는 각 σ의 score로 후보를 이동시킨 후 동일한 후보 필터를 적용한다. 저잡음 score의 강한 drift나 Langevin의 반복 자체로 균일한 표면 coverage가 보장되지는 않는다.

**주변분포로 형상 전체의 일관성은 보장되지 않는다.** 고정 $O$에서 점을 독립 샘플링하면 $p(x_1,\ldots,x_M\mid O)$를 각 점 주변분포 곱으로 근사한다. 같은 앞모습에 짧은 차체와 긴 차체가 모두 가능할 때, 독립 샘플은 두 뒷면에 동시에 점을 놓을 수 있다. 점별 조건부 평균을 사용하는 결정론적 보정은 두 모드 사이에 존재하지 않는 표면을 만들 수도 있다. PointNet global pooling은 관측된 외형 비율을 요약할 수 있지만, 안 보인 바퀴 또는 지역 대응의 정보를 추가로 얻지는 못한다. `global feature + 후보 주변 kNN 구조 + 입력에서 얻은 가시성·관측 빈도`를 검증하고, 정합된 템플릿을 한 개 선택하거나 하나의 객체 latent·소수 패치 변형을 공유하면 점 사이 의존성을 적은 비용으로 담을 수 있다. 모든 점의 joint diffusion은 이 때문에 유용할 수 있지만 첫 검증의 전제는 아니다.

**‘미관측’과 ‘빈 공간’은 다르다.** SfM 점이 희소한 곳에는 무텍스처로 매칭되지 않은 가시 표면, 실제 빈 공간, 가려진 영역이 섞인다. 먼저 카메라·전경 마스크가 확실히 배제하는 후보를 제거한다. 입력에서 얻은 신뢰 가능한 표면 깊이가 있는 ray에서는 그 표면 앞의 free space와 표면 뒤의 unknown을 구분한다. 얕은 z-buffer나 유효하지 않은 depth는 unknown으로 둔다. 후보가 실루엣 안에 있거나 프러스텀에 걸린다는 정보는 표면의 존재를 증명하지 않는다. 테스트에서는 배포된 dense 재구성 depth를 새 입력으로 쓰지 않고, 필요하면 평가 마스크 계산에만 사용한다.

**표면 점과 Gaussian 중심의 차이가 중요하다.** 표면은 물체 경계이고, 3DGS 중심과 footprint는 여러 시점의 광선 합성과 렌더 손실을 최적화하는 표현이다. 큰 Gaussian의 중심이 표면에서 떨어지거나 특정 질감 영역에 몰릴 수 있다. 표면 prior로는 PLY를 균등 표집하고, 중심 prior로는 teacher의 opacity·scale·outlier를 따로 검증한다. 추가 직후 **후보 XYZ의 표면 거리**와 최종 **렌더된 깊이에서 역투영한 표면 거리**를 구분하면 작은 중심 거리와 좋은 3D 표현을 동일시하는 오류를 피한다.

## 6. 예상되는 실패 원인

| 위험 | 관측할 징후와 대응 |
| --- | --- |
| 후면 정답의 낮은 coverage | 참조에서 후면 표본이나 깊이 유효 픽셀이 거의 없다. 먼저 가시 각도별 유효 참조 비율을 기록하고 평가 불가 영역은 별도 표기한다. |
| 축 뒤집힘과 scale 추정 오류 | 템플릿이 앞·뒤로 바뀌거나 덧붙인 점이 옆면 밖에 놓인다. 동일 입력으로 후보 정렬을 평가하고 실패율을 공개한다. 기준점을 확보하지 못하는 3뷰 객체는 공통 실패로 집계한다. |
| 빈 공간·평균화·중복 | 새 점이 바퀴 사이를 메우거나 겹친 두 뒷면을 만든다. free-space 위반율, 최근접 간격, 신규 coverage와 표면 precision을 함께 본다. |
| 초기 opacity·scale 및 후속 pruning | 추가 직후 관측 뷰 손실이 오르거나 최종에 추가점이 사라진다. 공통 초기화와 삽입 직후·최종의 짝지은 측정, 원래 행 생존과 clone/split 후손 수의 분리로 진단한다. |
| 완전 가림의 색·기하 미식별 | 새 점 위치가 참조에 가까워도 입력 렌더 loss가 해당 점의 색이나 실제 표면 위치를 직접 구속하지 못한다. 첫 비교의 색 속성은 공통 초기화한다. 멀리 가려진 표면의 형상 근사와 화질은 별도 결과로 보고한다. |
| 누출과 과대표집 | 동일 버스 디자인 반복, 정답 좌표를 쓴 alignment, 밀집 PLY 한 개가 prior를 지배하는 문제가 생긴다. 디자인 후보 군집, 입력 기반 정합, 객체별 동일 샘플 예산, 객체 단위 통계로 완화한다. |

## 7. 구현 가능성 및 계산 비용

**확인한 환경.** 검토 셸은 Xeon Silver 4210R(온라인 CPU 2개), RAM 9.0 GiB, PyTorch 2.14.0+cu130/CUDA 빌드 13.0이다. `nvidia-smi`가 드라이버에 접근하지 못했고 PyTorch에 보이는 GPU는 0개였다. 기존 toybus 학습 로그는 사용자 GPU에서 같은 빌드와 NVIDIA RTX A5000을 확인했다. A5000의 제품 VRAM은 24 GB이며 현재 사용자 GPU의 가용량·호스트 RAM은 측정하지 않았다. [GPU 런타임 로그](runs/co3dv2_toybus_transfer/fit_environment.json) · [NVIDIA 사양](https://www.nvidia.com/en-us/products/workstations/rtx-a5000/)

**비교의 공통 가정.** 학습 시퀀스 32개 × 참조 점 2,048개, 관측점 최대 512개, 테스트 후보 2,048개, float32 좌표 기준이다. 파일 디코드·정렬·teacher·3DGS 렌더와 재최적화 비용은 아래 prior 비용과 분리한다. 이번 단일 스레드 CPU 측정은 임시 인메모리 균일 난수 좌표(seed 104)에서 1회 warm-up 후 7회 중앙값이다. 해당 SciPy가 설치 NumPy 버전에 호환성 경고를 냈으므로 속도 참고용이다.

| 방식 | 시간 근거와 계획값 | 메모리 근거 |
| --- | --- | --- |
| Voxel / KDE | CPU 실측 voxel binning 및 Gaussian smoothing 64³ 14.15 ms, 128³ 86.78 ms. 정렬·자료 준비가 끝난 뒤 한 번 집계하는 비용이다. 정확 KDE는 한 객체의 후보 2,048개를 참조 65,536개와 비교만 해도 약 1.34억 pair 평가이므로 초기 실험에는 voxel 경로가 적합하다. | float32 grid 1장 64³ 1 MiB, 128³ 8 MiB. smoothing 버퍼와 정수 bin에 추가 RAM이 필요하다. 정확 KDE의 pair 배열을 한꺼번에 저장하지 않는다. |
| Template / NN | CPU 실측 cKDTree 32개 구축 21.82 ms, 512 관측점과 32 template의 단일 방향 NN 잔차 계산 23.46 ms. 축·척도 후보와 ICP 반복에 이 비용이 누적된다. 예를 들어 후보 전체를 동일 크기로 10–30회 다시 질의하면 순수 NN 비용이 약 0.23–0.70초라는 외삽이며 실제 정합 속도는 미측정이다. | 32×2,048×3 float32 원시 좌표 약 0.75 MiB. tree 내부 변환·인덱스·미리 계산한 특징이 별도로 필요하다. |
| Unconditional NCSN | 기존 MLP의 2,048개 × 32 순방향 CPU 실측 42.98 ms(고정 입력, 샘플러·필터 비용 제외). 기존 toybus 3,000 step DSM 실측 5.93초는 CPU 점별 학습의 기준점이다. 새로운 데이터와 설정의 수렴 시간은 미측정이다. | 기존 MLP 5,123 파라미터. FP32 가중치 약 20 KiB, batch 256의 두 hidden 활성값 약 128 KiB, optimizer·autograd 및 PyTorch 런타임 별도. |
| Conditional NCSN + PointNet | GPU에서 5천–2만 step, 관측 encode 및 DSM을 합쳐 2–20 ms/step이라는 **예산 계산용 가정**을 두면 약 10초–6.7분. 학습 처리 속도·필요 step은 미측정이다. 추론에서는 객체 feature를 한 번 인코딩하고 캐시한다. | B=8, 점 2,048, 폭 128에서 점별 score 활성 텐서 한 장 8 MiB. 관측 512점 encoder 텐서 한 장 2 MiB. 저장 레이어 수와 gradient·optimizer에 따라 증가한다. activation 규모상 A5000에서 검토 가능한 경량 구조다. |
| Joint Point Cloud Diffusion | GPU에서 2만–10만 step, 20–150 ms/step이라는 **예산 계산용 가정**이면 약 7분–4.2시간. layer·voxel·neighbor·diffusion step과 실제 수렴에 크게 의존하며 이 범위는 성능 측정이 아니다. | 예시로 B=8, 2,048점, 8 heads, FP16 dense attention score 한 장은 512 MiB/층이며 역전파와 레이어 누적이 별도다. fused·지역 attention 또는 점–voxel 방식에서는 메모리 항이 달라진다. 24 GB 적합성은 구현별 peak를 측정해야 한다. |

승인 후 GPU 비용은 소량의 warm-up 다음 일정 step의 동기화 wall time과 `max_memory_allocated`·`max_memory_reserved`로 다시 산정한다. 3DGS 전체 비교에서는 사진 처리, prior fit, 객체별 후보 생성, 3DGS 최적화, 렌더 평가 시간을 따로 기록한다. 후보 생성 시간만으로 복원 속도 개선을 주장할 수 없다.

## 8. 최소 검증 실험

### 8.1 CPU에서 위치를 먼저 채점

공식 학습 목록에서 개발 검증용으로 분리한 2–3개 객체를 사용한다. 승인 후 6뷰의 partial SfM을 먼저 만들고, 남은 학습 객체의 정렬된 참조로 voxel을 만든다. 각 객체에서 아래 R/V/T의 제안점 수 K를 같게 하고 동일한 bounding support, 관측점 중복 억제, 실루엣·free-space 검사, 최소 점 간격을 적용한다. K는 예를 들어 128부터 검토하되 입력 크기와 공통 후보 수로 검증 단계에서 사전 확정한다. 조건이 모자라면 실제 제안·채택 수와 실패율을 기록하고, 질이 낮은 후보로 숫자를 채우지 않는다.

| 군 | 후보 생성 | 판단에 쓰는 비교 |
| --- | --- | --- |
| A | 원본, 추가 없음 | 공통 초기 기하와 3DGS 기준선 |
| R | 공유 후보 영역에서 무작위 K개 | R−A가 점 추가 자체의 효과다. |
| V | 객체별 표본을 균형화한 coarse voxel prior에서 K개 | V−R은 동일 점 예산에서 범주 표면분포의 효과다. 모두 동일한 입력 기반 좌표계를 쓴다. |
| F / T | 학습 셋의 대표 템플릿 F를 동일 범위에 배치하거나, 관측 O로 선택·정합한 템플릿 T를 배치 | T−F는 동일 형상 뱅크에서 관측 기반 형상 선택·정합의 추가 효과다. 파일럿을 더 줄이면 R/V/T를 우선하고, 이때 T−V는 conditioning과 표현 차이의 합이므로 F 대조를 GPU 전에 추가한다. |

**기하 평가.** 표본 수를 통제한 Chamfer와 거리 threshold를 사전 고정한 F-score를 보고한다. 생성점→참조는 accuracy/precision, 참조→생성점은 completeness/recall이다. 삽입 직후는 '추가점만'과 '기존+추가점' 두 집합을 함께 보고한다. 참조 점을 입력 깊이에 투영해 참조의 가시·미관측 마스크를 평가용으로 분리하되, 판정 신뢰도가 낮은 경계와 참조가 빠진 구역은 평가 커버리지에서 제외하고 표본 수를 보고한다. 전체 객체 Chamfer 하나로 미관측부 성능을 주장하지 않는다. 사진측량 PLY와의 일치도는 수치화 가능하며, 독립 3D GT가 없는 구역은 실제 표면 정확도 판정이 불가능하다.

### 8.2 GPU에서 효과 분리

CPU에서 V 또는 T가 R보다 추가점 precision을 희생하지 않고 미관측 참조 coverage를 반복적으로 개선하면, 검증 객체 3개 × 한 seed × A/R/V/T 4군(12 arm)을 첫 GPU 렌더 파일럿으로 삼는다. F는 conditioning을 단독 식별하고자 할 때 추가한다. 이후 본 비교에서 **기존 NCSN densification**, 중간점만 추가한 대응군, **unconditional NCSN**, **Conditional NCSN**을 포함한다. 기존 NCSN densification vs 대응 중간점은 기존 score drift의 효과를 측정한다. 해당 군을 다른 후보 계열과 비교하는 결과에는 후보 계열 차이도 반영된다.

- **예산 통제.** 물체별·뷰 수별 공통 vanilla 체크포인트에서 분기하고 A는 점 추가 없이 나머지 step을 동일하게 수행한다. A의 분기 시점과 최종 시점을 함께 기록하면 추가 최적화의 기여를 볼 수 있다. 추가군은 삽입 시 같은 K, 초기 SH·scale·rotation·opacity, optimizer 상태 처리 및 후속 학습 카메라 순서·step 수·densification 정책을 공유한다. native densification이 바꾼 최종 개수는 결과 변수다. 필요하다면 native densification을 분기 이후 끈 동일 정책의 보조 대조로 개수 변화 경로를 점검한다.
- **생성형 모델의 효과.** 핵심 비교는 조건 없이 학습한 NCSN과 같은 구조의 O 조건부 모델, 같은 O를 쓰는 결정론적 템플릿·회귀, 그리고 조건부 score의 확률적 sampler와 같은 초기 후보를 쓰는 결정론적 제안이다. 각각 conditioning, 강한 비생성 대조 대비 이득, 확률 샘플링의 추가 이득을 검토한다. 같은 학습 객체와 계산 예산을 기록한다. 평가 사진으로 여러 샘플 중 최고를 선택하지 않는다.
- **평가 지표.** foreground PSNR·SSIM, 동일 crop·마스크 규칙의 LPIPS, 홀드아웃 각도별 지표, 관측 뷰의 보존, 렌더 depth 역투영 geometry, Gaussian 수·추가 원본 행 생존율·후손 수, 실행 시간을 보고한다. 추가 직후와 최종의 지표를 함께 제시한다. 객체별 paired 차이와 신뢰구간을 사용하며 프레임과 seeds를 독립 객체 수로 세지 않는다.
- **3/6/12뷰의 의미.** 본 실험은 객체마다 평가 뷰를 먼저 봉인하고 입력 $V_3\subset V_6\subset V_{12}$를 구성한다. 같은 뷰 수의 모든 군에서 같은 sparse SfM을 사용한다. 각 뷰 수별로 SfM을 다시 만들면 관측 수와 초기점 수가 함께 바뀌는 실제 파이프라인 효과를 측정한다. 이미지 수만의 효과가 필요하면 점군을 고정한 별도 대조가 필요하다. 뷰 수가 같아도 주위에 분산된 카메라와 한쪽에 몰린 카메라는 정보량이 다르므로 각도 범위를 기록한다.

## 9. 단계별 구현 계획

| 순서 | 작업 | 다음 단계로 넘어갈 때 볼 산출물 |
| --- | --- | --- |
| 0 | 현재 toybus 원본 SfM 대 위치 보정 A/B 48조건을 완료하고 기존 결과를 감사한다. | 기존 `per_object.csv`, `per_seed.csv`, `per_view.csv`와 분할. 후속 형상 실험은 이 결과 폴더와 별도 경로를 사용한다. |
| 1 | 시퀀스별 커버리지·디자인 중복·참조 자산 품질을 검사하고 6뷰 선별 기준을 고정한다. | 씬 manifest, 정렬 오차·실패율, 가시·미관측 참조 표본 수. 재현 가능한 학습/검증/최종 테스트 목록. |
| 2 | voxel prior와 template baseline의 CPU 위치 채점. | 추가점 정확도·완전성 짝지은 표, free-space 및 후보 부족 사례. 독립 GPU 실험 전에 후보 수와 마스크 기준을 고정한다. |
| 3 | A/R/V/T와 필요 시 F를 공통 3DGS 체크포인트에서 평가한다. | 6뷰에서 동일 예산 렌더 결과. 확인 효과와 공통 실패를 기록한다. |
| 4 | 단순 prior의 배치 한계가 확인될 때만 소형 PointNet + 점별 DSM을 학습한다. | 학습 객체에서 partial과 참조 쌍, held-out validation score·기하, 조건 없이 학습한 대조. 공간 일관성이 부족할 때는 전체 joint diffusion 전에 정렬 템플릿+공유 패치 변형부터 비교한다. |
| 5 | 확정 구성으로 3/6/12뷰를 평가하고 잠근 객체에 적용한다. | 픽셀·기하·추가점 생존·전체 비용. 승인 단계에서 실용적 향상 및 관측 뷰 보존 기준을 먼저 정하고 최종 객체 결과를 본 뒤 수정하지 않는다. |

## 10. 재활용 가능한 코드 목록

| 기존 경로·함수 | 재사용과 수정 범위 |
| --- | --- |
| [`co3d_toybus.py`](experiments/sfm_ncsn/co3d_toybus.py#L32) `open_parts`, `read_member`, `calibrated_camera`, `materialize`, `masked_scores` | ZIP·카메라·이미지·전경 지표 재사용. 기존 `prepare_object`의 8뷰 고정 선택·캐시 경로 대신 별도 3/6/12 manifest를 후속 실행기에 둔다. PLY/깊이 품질·가시성 계산은 신규 기능이다. |
| [`run_bonsai_sparse_colmap.py`](scripts/run_bonsai_sparse_colmap.py#L145) `sift_points` · [`geometry.py`](ncsn/geometry.py#L9) `PinholeCamera`, `bearing_confidence` · [`run_bonsai_isotropic_comparison.py`](scripts/run_bonsai_isotropic_comparison.py#L106) `make_scene` | known-pose SfM, 투영과 원본 3DGS 씬 포맷 재사용. `PinholeCamera.project` 범위 판정에 실제 가시 깊이 검사와 물체 기준축 검증을 추가 설계한다. |
| [`final_transfer.py`](experiments/sfm_ncsn/final_transfer.py#L31) `Frame`, `frame_from_input`, `pools`, `fit_dsm` · [`run_ncsn_isotropic_toy.py`](scripts/run_ncsn_isotropic_toy.py#L25) `ToyScoreNetwork` | 좌표 변환 인터페이스, PLY 읽기 예, ε 예측 손실을 재사용한다. 현재 0 feature와 좌표-only 체크포인트는 비교군에 사용한다. 신규 모델은 객체별 partial/dense 쌍, 정렬 검증, PointNet·mask·조건 입력이 필요하다. |
| [`run.py`](experiments/sfm_ncsn/run.py#L120) `sample` · [`guided_densification.py`](experiments/sfm_ncsn/guided_densification.py#L44) `midpoint_candidates`, `proposal` | 기존 보정 및 중간점 파일럿 기준선. 신규 샘플러는 기존 XYZ 대신 템플릿/voxel 또는 규정된 초기 분포에서 출발하고, 입력에 안 보이는 후보까지 허용할 수 있도록 프러스텀 검사와 가림 제약의 적용 범위를 검증한다. |
| [`guided_densification.py`](experiments/sfm_ncsn/guided_densification.py#L158) `append_gaussians`, `ForkControl`, `capture` · [`gaussian_model.py`](vendor/gaussian-splatting/scene/gaussian_model.py#L366) `cat_tensors_to_optimizer` | 공통 포크, Adam 상태·통계·카메라 큐 보존 및 추가 행 계측 재사용. 정해진 부모가 없는 생성점의 RGB/scale/opacity 초기화 규칙은 새로 고정한다. [`fixed_xyz`](experiments/sfm_ncsn/final_validation_gpu.py#L40)는 행 수와 비-XYZ 속성이 같은 보정 비교용이므로 생성 방식에 그대로 연결하면 안 된다. |
| [`final_validation_gpu.py`](experiments/sfm_ncsn/final_validation_gpu.py#L230) `evaluate`, `checked_stage` · [`final_validation_report.py`](experiments/sfm_ncsn/final_validation_report.py#L211) `read_group` · [`run.py`](experiments/sfm_ncsn/run.py#L298) `score_lpips` | 렌더 저장·평가·재개와 카메라 일치 검사 재사용. 생성군 검증에서는 기존 행 불변 검사와 신규 행의 정수 예산·속성·생존 검사가 필요하다. Geometry, 미관측 영역 마스크와 참조 coverage 계측은 신규다. |

## 11. Go / Conditional Go / No-Go

- **Go — 참조 품질 검사와 저비용 위치 파일럿.** 기존 작업을 완료한 뒤 현재 CO3D 자료로 진행할 수 있다. 우선순위는 미관측 참조 coverage와 정렬 성공률이다.
- **Conditional Go — 렌더 비교 및 Conditional NCSN.** V/T가 동일 후보 수의 R보다 일관되게 더 유용한 위치를 찾고, GPU에서 관측부 화질을 해치지 않으면서 원본 3DGS에 실용적 이득을 보일 때 단계적으로 확대한다. 조건부 NCSN은 같은 입력을 이용하는 템플릿·결정론적 회귀보다 기하 또는 홀드아웃 렌더에서 재현 가능한 이득이 있어야 한다. 추가 비용과 실패 사례도 함께 본다.
- **No-Go — 현시점의 전체 joint diffusion과 완전한 후면 복원 주장.** 독립 3D 근거가 없거나 단순 대조와의 차이가 재현되지 않는 상태에서는 복잡한 모델 비용을 정당화할 증거가 없다. 템플릿이 동일하거나 우수하면 템플릿이 실용적 결론이다. 그 경우에도 미관측 영역과 표현의 한계를 정량화한 결과는 연구 기여가 될 수 있다.
