# 연구 기록

## 2026-11-26 · 24-view Oracle geometry usefulness STEP 1 준비

E1의 사진측량 Oracle 위치 개선이 추가 관측의 양 때문인지, 해당 Oracle 위치 선택 때문인지 확인하기 위한 단계적 진단을 시작했다. 먼저 실제 6-view/24-view SfM 좌표계와 지원 영역을 CPU에서 검증했다. 세 객체에서 24-view SfM이 852–1,022점을 제공했고, 6-view의 지원 부족 영역에 해당하는 128개 후보를 기존 6-view foreground·sparse-depth 조건으로 모두 확보했다. A/B/D와 A/A repeat의 저장 렌더를 정확한 checkpoint·카메라 순서·후보·PNG hash 확인 후 재사용하고, 새 GPU 계산은 C 3조건 및 누락된 24-view E 2조건으로 한정했다. 24-view에 사용한 24장은 공통 40-view 평가에서 제외한다. D는 원본 photographic reference 구축 프레임의 overlap 여부를 알 수 없으므로 privileged diagnostic이다. GPU 완료 전 렌더 효과를 주장하지 않는다. 자세한 준비와 제한은 [STEP 1 보고서](../runs/co3dv2_toybus_oracle_geometry_step1_ready/REPORT.md).

## 2026-11-26 · 24뷰 SfM Oracle 삽입의 렌더링 효과

동일 40개 평가 뷰에서 24뷰 SfM의 후보 128점을 6뷰 3DGS에 삽입한 C의 전경 PSNR은 기본 A 대비 +0.431 dB였다. 동일 예산 Random 대비 +0.018 dB(1/3 객체)였고 최대 개선 객체를 빼면 −0.157 dB였다. 사진측량 Oracle 대비 −0.315 dB였다. 24뷰 영상으로 학습한 참고군 E는 A 대비 +6.601 dB였다. 입력 뷰 확대와 점 삽입의 효과는 별개다. 이번 후보와 삽입 조건에서는 Random 대비 일관된 이점이 확인되지 않았다. [결과](../runs/co3dv2_toybus_oracle_geometry_step1_ready/REPORT.md)

날짜순으로 항목을 추가한다. 기말 보고서의 Introduction, Methodology, Experiments & Results에 사용할 근거는 관련 명세 절, 이슈 또는 실험 ID에 연결한다.

## 2026-11-19 · 명세 검토와 연구 기록 시작

**연구 가설**  
H1은 이미지 조건부 score로 sparse-view 초기 위치 후보를 개선할 수 있다는 가설이다. H2는 동일 noise energy에서 카메라 방향 기반 비등방성 교란이 등방성 교란보다 위치 오류를 더 잘 복원할 수 있다는 가설이다. H3은 학습 중 주기적 보정의 추가 효과를 묻는 선택 과제다. 세 가설의 측정 결과는 아직 없다.

**이론적 분석과 한계**  
단일 카메라에서는 투영 Jacobian에 대해 `Jd = 0`이므로 투영 중심만으로 ray 방향 이동을 구분하기 어렵다. 투영 크기, 깊이 정렬, 가림과 여러 관측 시점은 이 모호성을 완화할 수 있다. 실제 3DGS 위치 오류의 방향 분포는 분석이 필요하다. Dense-view teacher의 중심에는 렌더링 최적화에 따른 편향이 있을 수 있다.

**제안과 선택 이유**  
모드 A에서 중심만 초기화하고 나머지 속성과 후속 최적화를 원본 3DGS에 맡겨 위치 초기화 효과를 비교한다. 비등방성 방식은 입력으로 정한 고정 ray에서 축별 표준편차를 달리한다. `trace(A) = 3`이면 E1/E2에서 `E[||noise||²] = 3σ²`로 맞출 수 있다. 양의 정부호 공분산에 대한 whitened DSM은 `r = 1`에서 등방성 DSM과 일치한다. Conditioning은 noisy 좌표를 입력 이미지로 투영해 샘플링한 특징을 사용한다. 가려짐과 유효 투영 0건은 구현 시 검증한다.

**진행 상황과 방향 변경**  
초기 파일과 환경을 점검했다. 방법론 변경, 모델 실행 및 실험은 없었다.

**추가 검증**  
먼저 B0 학습·PLY·렌더링을 확인한다. 이어 카메라 좌표계와 ray, `r = 1` 동등성, empirical covariance, finite gradient를 검사한다. GT mesh 또는 depth가 있는 데이터가 확보되면 ray 방향 오류 분포와 초기화 직후 위치 품질을 함께 확인한다. [연구 명세서](../NCSN_3DGS_RESEARCH_SPEC.md) · [이슈 기록](ISSUES.md)

## 2026-11-19 · PyTorch 환경 점검

사용자 터미널에서 RTX A5000을 확인했고 Codex 셸에서 사전 설치 PyTorch import에 성공했다. Codex 셸에서는 CUDA 장치 접근과 NumPy 변환이 실패했다. 환경 점검만 진행했으며, 연구 가설과 B0 계획은 유지했다. [ENV-001](EXPERIMENT_LOG.md#env-001--pytorch-cuda-점검)

## 2026-11-19 · 사용자 터미널 CUDA 검증

RTX A5000에서 CUDA 순전파와 역전파를 확인했다. NumPy 변환은 실패했고 Baseline은 미실행 상태다. [ENV-002](EXPERIMENT_LOG.md#env-002--사용자-터미널-pytorch-cuda-점검)

## 2026-11-19 · B0 환경 준비

사전 설치된 NumPy 1.21.5를 현재 Python 프로세스에서만 선택해 PyTorch 배열 변환에 성공했다. 공식 3DGS의 COLMAP 입력과 학습·렌더링·평가 진입점을 B0 smoke test 후보로 확인했다. 연구 방법과 평가 설계는 그대로이며 학습 결과는 없다. [ENV-003](EXPERIMENT_LOG.md#env-003--사전-설치-numpy-1215-cpu-왕복)

## 2026-11-19 · 통합 검증 및 컴파일러 점검

사용자 터미널에서 CUDA·NumPy 통합 검증을 통과했다. Codex 셸에서 독립 CUDA 커널을 컴파일했고 실행은 장치 접근 제한으로 실패했다. B0 학습이나 평가를 실행하지 않았다. [실험 기록](EXPERIMENT_LOG.md)

## 2026-11-19 · B0 소스 확보 준비

사용자 터미널에서 독립 CUDA 커널을 실행했고 공식 3DGS의 GitHub 다운로드 주소 접근을 확인했다. 원본과 CUDA 하위 모듈을 일치하는 버전으로 확보할 다운로드 스크립트를 작성했다. [실험 기록](EXPERIMENT_LOG.md)

## 2026-11-19 · 공식 rasterizer CUDA 13 빌드

고정된 공식 소스를 확보하고 CUDA 13 컴파일 옵션만 조정해 rasterizer 확장을 빌드했다. Codex에서는 CUDA 텐서 생성에 실패해 GPU 렌더링과 역전파는 실행 전이다. [실험 기록](EXPERIMENT_LOG.md)

## 2026-11-19 · RTX A5000 rasterizer 검증 통과

공식 rasterizer의 작은 입력 렌더링과 역전파가 사용자 GPU 터미널에서 통과했다. 이 결과는 B0의 핵심 의존성 검증에 해당한다. [실험 기록](EXPERIMENT_LOG.md)

## 2026-11-19 · B0 스모크 테스트 준비

PLY와 simple-knn을 검증했다. 작은 합성 COLMAP 형식 장면으로 공식 학습 진입점과 held-out 산출물을 검사할 러너를 작성했다. 합성 점군은 학습 스모크 테스트용으로 제공하며 SfM 초기화 효과는 별도 실험 대상이다. 이 단계에서 연구 가설의 성능 결과는 측정하지 않았다. [실험 기록](EXPERIMENT_LOG.md)

## 2026-11-19 · MAGMA 호출 우회

첫 GPU B0 smoke가 카메라 초기화에서 중단됐다. 고정 world-view 역행렬의 계산 위치만 CPU로 변경하고 카메라 중심의 수치 일치를 확인했다. 실제 학습, 렌더링 및 지표는 GPU 재실행을 기다리고 있다. [실험 기록](EXPERIMENT_LOG.md)

## 2026-11-19 · 첫 B0 GPU 스모크 통과

RTX A5000에서 공식 3DGS의 학습·저장·평가 뷰 렌더링을 재현했다. CPU 카메라 역행렬 수정 후 기존 MAGMA 오류는 재발하지 않았다. 스모크 지표는 합성 장면의 파이프라인 동작을 기록한다. [실험 기록](EXPERIMENT_LOG.md)

## 2026-11-19 · 실제 장면 데이터 확보

Mip-NeRF 360 공식 `360_v2.zip`에서 `bonsai/images_4`와 `bonsai/sparse/0`을 확보했다. 292개 이미지 이름이 공식 COLMAP 파서로 읽은 등록 정보와 일치했고 모든 등록 카메라 ID가 유효했다. `points3D.bin` 헤더가 보고한 점은 206,613개다. 정렬된 이미지의 매 8번째를 평가로 두면 학습 255장, 평가 37장이다. 실제 장면 학습 결과는 아직 없다. [Mip-NeRF 360 공식 데이터](https://jonbarron.info/mipnerf360/)

## 2026-11-19 · bonsai 단축 기준선 준비

논문식 매 8번째 평가 뷰 분할을 공식 로더 결과와 대조했다. 1,000회 실행은 실제 장면의 파이프라인과 자원 사용을 확인하기 위해 정했다. 논문 수치 재현과 sparse-view NCSN 비교는 후속 단계다. [준비 실행 기록](EXPERIMENT_LOG.md)

## 2026-11-19 · 실제 장면 B0 단축 실행 완료

공식 3DGS로 bonsai를 1,000회 학습했다. 37개 평가 시점에서 저장 렌더 평균 PSNR 25.77975 dB와 SSIM 0.858391을 확인했다. 현재 검증 범위는 실제 장면에서의 기준선 실행과 평가 산출물이다. [실행 기록](EXPERIMENT_LOG.md)

## 2026-11-19 · 등방성 r=1 기준 계산

같은 난수에서 등방성 Gaussian corruption 및 σ² 가중 DSM이 비등방성 일반식의 r=1 값과 일치했다. 예시 σ=0.1은 본 실험 noise schedule로 확정하지 않았다. [TOY-ISO-001](EXPERIMENT_LOG.md#toy-iso-001--등방성-r1-수치-확인)

## 2026-11-19 · 등방성 score의 합성 점군 좌표 보정

등방성 조건에서 ε 예측형 DSM을 학습했다. 독립 검증 표본의 네 σ에서 score 평균 cosine은 0.989~0.998이었고 좌표 RMSE는 5.33~49.84% 감소했다. 해석적 posterior mean의 오차도 함께 기록했다. 다음 단계는 카메라 투영·ray·mask 검증과 실제 장면 일부 연결이다. [실험 기록](EXPERIMENT_LOG.md)

## 2026-11-19 · 실제 장면 카메라 기하 확인

COLMAP world-to-camera 방향과 축소 이미지 크기에 맞춘 intrinsics로 `bonsai`의 관측을 재투영했다. 카메라 8개의 1,024개 관측에서 픽셀 대응, 단위 ray와 프레임·깊이 mask를 확인했다. 다음은 이 투영으로 실제 이미지 조건을 추출하는 단계다. [검증 결과](../runs/geometry-bonsai-1da9n94q/results.json)

## 2026-11-19 · bonsai 가우시안 이미지 조건 비교

B0 teacher의 일부 중심에서 등방성 DSM을 학습했다. 투영 RGB 조건을 추가해도 좌표 전용 대조군 대비 이점이 일관되지 않았다. 현재 지표는 실제 장면에서 합성 교란을 가한 teacher 좌표의 복원 오차다. [실험 기록](EXPERIMENT_LOG.md)

## 2026-11-19 · 다음 실험 계획: 등방성 NCSN 중심 초기화

좌표 복원 pilot 다음 단계로 B1(랜덤 후보)과 E1(같은 후보에 등방성 score 적용)의 후속 sparse-view 3DGS 렌더링을 비교할 계획이다. 중심 개수와 후보, 입력·평가 뷰, 후속 최적화를 통제한다. RGB 조건 추가가 이번 비교의 독립 변수는 아니다. 고정된 `bonsai` checkpoint를 쓴 연결 시험과 장면이 분리된 정식 비교를 별도로 기록한다. 계획 단계이며 이 비교는 아직 실행하지 않았다. [인계 문서](../HANDOFF.md)

## 2026-11-19 · 전체 장면용 B1/E1 초기 점군 생성

같은 후보 4,096개로 B1과 등방성 Langevin E1 초기화를 만들었다. B1/E1의 학습 8뷰·평가 37뷰가 공식 COLMAP 로더에서 같음을 확인했다. 초기 투영 진단을 기록했으며 GPU 렌더링 측정은 대기 중이다. [실험 기록](EXPERIMENT_LOG.md)

## 2026-11-19 · 전체 장면 B1/E1 렌더링 비교

RTX A5000에서 같은 8장 입력과 4,096개 후보로 두 모델을 각각 1,000회 학습했다. E1의 저장 렌더링 평균은 B1 대비 PSNR +0.40119 dB, SSIM +0.013579였다. 같은 장면의 연결 검증 결과이므로 장면 일반화나 anisotropy의 효과는 미측정이다. [실험 기록](EXPERIMENT_LOG.md)

## 2026-11-19 · 비등방성 비교 준비

비등방성 E2를 먼저 비교하고 seed 조정은 이후로 보류했다. r=2와 r=1은 동일 총 공분산 trace와 같은 카메라 ray 입력을 갖도록 맞췄고, 두 모델을 학습해 전체 bonsai 초기 점을 생성했다. 후속 GPU 평가가 남아 있다. [실험 기록](EXPERIMENT_LOG.md)

## 2026-11-19 · 비등방성 r=2 GPU 평가

동일 noise energy와 ray 입력을 맞춘 E1/E2에서 평균 PSNR은 0.02362 dB 높고 SSIM은 0.001085 낮았다. 비등방성 이점은 이번 조건에서 일관되지 않았다. 다중 seed 검증과 score-off는 후속 비교다. [실험 기록](EXPERIMENT_LOG.md)

## 2026-11-20 · B0와 같은 255뷰 E1/E2 파일럿

E1/E2가 255장 입력에서 어떻게 동작하는지 확인하기 위해 B0의 정확한 학습·평가 분할을 재사용했다. 기존 8뷰 E1/E2와의 비교를 위해 랜덤 후보 4,096개와 후보 범위, seed 0, 좌표 정규화, DSM·샘플링 및 후속 3DGS 예산을 유지했다. 255개 학습 카메라를 사용해 NCSN 학습과 초기화의 ray를 다시 배정했다. 두 NCSN의 입력은 XYZ·log σ·ray이며, RGB는 후속 3DGS에서 사용한다. B0는 제공된 COLMAP 점과 색상으로 시작하므로 같은 뷰·최적화 예산의 참고 기준이다. 같은 장면의 B0 teacher를 이용한 연결 검증이며 독립 장면 평가는 별도다. [실험 설정](../runs/bonsai-E1-E2-b0-views-b6fanuh1/config.json)

## 2026-11-20 · 255뷰 초기 점군과 평가 산출물 확인

`bonsai-E1-E2-b0-views-b6fanuh1`에서 E2는 E1보다 평균 유효 투영 뷰가 많고 격자 점유 셀이 적었다. 초기점의 투영과 공간 분포 차이까지 확인했으며, 255뷰에서의 렌더 품질과 실제 표면 위치 오차는 미확인이다. 기존 255뷰 B0와 8뷰 E2 미리보기 영상의 디코딩을 확인했다. [실험 기록](EXPERIMENT_LOG.md#2026-11-20--255뷰-e1e2-산출물-및-기존-렌더-영상-확인)

## 2026-11-21 · Score-off, Adaptive 및 Teacher 출처 비교

- 이전 초기화를 CPU에서 재실행했고 저장점이 모두 정확히 재현됐다. GPU 학습으로 저장된 4개 37뷰 렌더 세트도 CPU에서 재채점했다. [스모크와 재현 결과](../runs/NCSN-refinement-smoke-ch6zb0as/results.json)
- Score-off는 잡음, seed와 경계 규칙을 공유한다. Adaptive는 초기 후보의 bearing conditioning으로 drift와 확률항을 함께 조절한다. 상위 신뢰도 사분위에서 이동 중앙값이 r=1과 r=2 모두 감소했다. 이동량과 투영 수는 초기화 진단이다. [초기화 결과](../runs/bonsai-refinement-073tmril/results.json)
- 카메라 출처와 teacher 파일 해시를 확인했다. Known-pose 조건에서 동일한 수의 dense 3DGS 중심 또는 sparse RGB 삼각측량점을 타깃으로 모델을 각각 훈련했다. [Teacher 출처 결과](../runs/bonsai-teacher-source-8xee2abd/results.json)
- Rendering-guided는 동결된 score의 월드 좌표 제안을 detached target으로 만들어 기존 Adam의 한 step에 결합하는 설계를 우선한다. 좌표계 변환, 진단 시점과 densification 행 대응을 정리했다. [구현 점검 및 설계](POSITION_REFINEMENT.md)

## 2026-11-21 · 8뷰 GPU 결과 확인

- 같은 잡음과 경계 판정에서 learned drift를 추가한 세 모델 모두 대응 Score-off보다 높은 평균 PSNR·SSIM을 냈다. Score-off 또한 B1보다 높았다. Adaptive 수치는 등방성에서 혼합, 비등방성에서 소폭 증가였다. [비교 결과](../runs/bonsai-refinement-073tmril/gpu-d09i4u9i/comparison.json)
- Known-pose에서 8장으로 삼각측량한 357점으로 학습한 두 NCSN도 B1 대비 향상됐다. 255-view Teacher 타깃은 같은 비율의 sparse 타깃보다 평균 PSNR·SSIM이 높았다. 두 출처의 r=2는 평균 PSNR이 늘었으나 SSIM이 줄었다. 카메라 포즈를 고정한 단일 장면·seed 파일럿이다. [비교 결과](../runs/bonsai-teacher-source-8xee2abd/gpu-9eu9cluu/comparison.json)

## 2026-11-21 · 비교 기준 강화 및 Rendering-guided 구현

- Known-pose COLMAP B0와 별도 Train-only SfM 준비 경로를 추가했다. 별도 평가 포즈 추정은 Train-only 재구성이 확인된 후 진행한다.
- 기존 Adam용 동결 NCSN 위치 prior를 구현하고 CPU 역전파 검사를 통과했다. Uniform/Shuffle Gate와 거부 유형별 진단을 준비했다. [검증 기록](EXPERIMENT_LOG.md#2026-11-21--b0-sparse-및-rendering-guided-준비검증)

## 2026-11-21 · Rendering-guided GPU 결과

동일 초기점의 prior-off와 비교해 등방성 guided의 평균은 +0.309 dB/+0.00457 SSIM, 비등방성 guided는 −0.282 dB/−0.00528 SSIM이었다. 두 군 모두 실제 학습 중 prior gradient와 위치 이동을 기록했다. 결합 방식의 개선 효과는 현재 단일 장면·seed에서 비등방성 설정에 따라 달랐다. [실험 기록](EXPERIMENT_LOG.md#2026-11-21--rendering-guided-gpu-파일럿)

## 2026-11-22 · 8뷰 대안 기준선과 Guided 실패 분석

- 기존 Guided 체크포인트와 저장 렌더를 재사용해 r=1·r=2의 뷰별 PSNR을 재계산했다. r=2에서 20/37뷰가 개선됐고 중앙 변화는 +0.027 dB였다. 하위 5번째 백분위는 −3.046 dB였고 DSCF5653의 악화는 −5.182 dB로 프레임 전반에 나타났다. [뷰별 결과](../runs/bonsai-guided-analysis-7s0aeyc5/per_view.csv)
- COLMAP 실행 파일이 없는 현재 셸에서 기존 SIFT 삼각측량을 재사용해 실제 입력 RGB 8장의 컬러 점 831개를 준비했다. 원래 점 수를 쓰는 실험과 831개로 맞춘 실험에 B1 및 초기화·Guided 대응군을 구성했다. 포즈는 전체 장면 COLMAP 등록을 재사용하며 비교 대상 NCSN 체크포인트는 255뷰 teacher를 사용했다. [기준선 설정](../runs/bonsai-sparse-colmap-v0a4qti7/config.json)
- 위치 prior의 해석적 gradient와 기존 Adam step을 유지한 상태에서 진단 옵션을 추가했다. CPU 대리 렌더 손실에서 방향 부호, near-zero 제외, Ray 성분과 실제 이동을 확인했다. 실제 렌더 gradient와 방향 충돌의 인과 효과는 GPU 대응 실행에서 검증할 예정이다. [스모크 결과](../runs/NCSN-refinement-smoke-pjsn8j9b/results.json)

## 2026-11-23 · 학습 중 Prior 구간 검증

기존 r=1·r=2 Guided의 적용이 실제로는 10~500의 50회로 끝났음을 확인했다. 같은 주기로 첫 density 직전까지 적용하면 종료는 590이고 9회가 더해진다. 기존 가중치로 A0·A1·A2·A3를 고정하고 3DGS seed 반복, 스텝별 gradient·Adam·Ray 및 density 직접 계측을 준비했다. 현재 보관 결과로는 r=2 실패를 적용 기간, 방향 충돌, 이동 크기, density 중 하나에 귀속할 수 없다. [연구 보고서](PRIOR_SCHEDULE.md)


## 2026-11-23 · 최종 RTX A5000 검증 완료

자연 초기화 및 831점 통제의 Known-pose Sparse 비교와 r=1/r=2의 A0~A3 1,000-iteration 비교를 완료했다. B0 PSNR은 자연 14.912 dB, 통제 14.865 dB로 각 NCSN보다 높았다. A1은 A0 대비 r=1 +0.518 dB, r=2 +0.106 dB로 이번 seed에서 평균 PSNR이 가장 높았다. r=2 A3는 DSCF5653을 6.839→12.943 dB로 회복했으나 전체 평균은 −0.071 dB였다. 첫 실제 topology 변화는 전 조건에서 iteration 600에 관측됐다. seed 1·2, 색상 통제 및 독립 기하 GT는 미실행이다. [최종 보고서](FINAL_BONSAI_VALIDATION.md) · [GPU 산출물 출처](../runs/bonsai-final-report-szyjfok3/sources.json)

## 2026-11-23 · 렌더 방향과 NCSN Prior의 정렬 실험

동일 A1 일정에서 원래 Prior, hard gate, soft gate를 비교한다. Gate는 동일 step에서 얻은 두 하강 방향의 cosine으로 결정하며, 가중치를 detached 상수로 사용한다. 길이가 불충분한 두 방향 중 하나라도 검출되면 가중치는 0이다. 공식 Adam과 초기 PLY를 공유한다. [검증 및 해석](GRADIENT_AGREEMENT.md)

## 2026-11-23 · Bonsai Gradient Agreement GPU 검증 완료

`bonsai-prior-schedule-qwb20xh5/gpu-1iz34_aq`에서 r=1·r=2 각각 G0~G3의 1,000-iteration RTX A5000 실행을 완료했다. 원래 Prior(G1) 대비 Hard/Soft의 평균 ΔPSNR은 r=1 +0.765/+0.378 dB, r=2 −0.235/−0.347 dB였다. r=2 DSCF5653은 G1 13.117 dB에서 Hard 5.790, Soft 7.390 dB로 하락했다. r=1의 새 G1–G0 차이는 −0.332 dB로 보관 A1–A0의 +0.518 dB와 부호가 달랐다. 원인과 seed 간 일반화는 미검증이다. [결과와 해석](GRADIENT_AGREEMENT.md) · [GPU 결과](../runs/bonsai-prior-schedule-qwb20xh5/gpu-1iz34_aq/comparison.json)


## 2026-11-23 · 동일 teacher 기반 최종 ablation 준비

같은 255-view Bonsai teacher에서 직접 최근접 1점과 8점 평균 보정을 통제군으로 정의했다. B의 행별 이동량을 보간 목표로 사용한다. teacher 목표점까지 거리의 95% 상한 때문에 D/E 이동량이 실제로 짧아져 품질 차이를 방향 단독 효과로 해석할 수 없다. [프로토콜](../experiments/sfm_ncsn/README.md#최종-teacher-ablation-및-seed-반복) · [CPU 결과](../runs/bonsai-teacher-ablation-fbigss7q/REPORT.md)


## 장면 간 NCSN 보정 일반화 가설 · 설계 보류

**가설.** 유사한 실내 장면에서 학습한 NCSN이, 사전 학습에서 제외한 장면의 희소 입력과 SfM 점군을 보정해 새 시점 렌더 품질을 높일 수 있다. 이는 같은 Bonsai의 255-view teacher를 사용한 8-view 보정 및 Bonsai 255-view 재학습과 별도의 질문이다. 구현과 실험은 보류 상태다.

- **파일럿 후보.** 기존 Bonsai 좌표 NCSN을 Kitchen에 적용하고, 동일 8-view SfM을 사용하는 원본·Score-on·Score-off를 비교한다. 보정에 사용하는 원점·스케일·축은 입력 SfM 또는 입력 카메라로 정하는 규칙을 사전에 고정한다. 기존 체크포인트는 Bonsai 좌표 분포를 학습했으므로, 파일럿 결과만으로 좌표계 차이와 장면 일반화 효과를 구분하기 어렵다.
- **본 검증 후보.** Bonsai·Counter·Room의 dense teacher로 공통 NCSN을 학습하고 Kitchen을 제외해 평가한다. 평가 장면을 바꿔 반복하고, 같은 대상에 소스 장면 1개와 3개로 학습한 모델을 비교한다. 소스 장면 다양성의 효과를 보려면 학습 점 수와 optimizer 업데이트를 맞추고 소스 1개 조건은 소스 선택에 따라 반복한다. 좌표 정렬 방법은 입력 전용 장면 정규화와 점 주변 이웃 구조 기반 표현을 검토한다.
- **대상 장면 정보 통제.** 대상의 dense teacher, 추가 RGB, 평가 RGB를 NCSN 학습·정규화·강도 선택에 사용하지 않는다. 대상의 8뷰로 SfM을 생성하고, 전체 장면에서 사전 등록된 카메라 포즈가 필요하면 그 의존성을 별도로 기록한다. 보정 세기와 하이퍼파라미터는 소스 또는 별도 검증 장면에서 고정한다.
- **성공 기준.** 동일 초기 SfM 점·RGB, 학습 예산 및 seed에서 여러 미학습 장면의 PSNR·SSIM을 보고한다. 순수 SfM과 Score-off 대비 장면별·seed별 차이를 평가한다. 보정 성능 검증에는 GPU 3DGS 학습이 필요하다. 로컬 Mip-NeRF 360 압축 파일에 Bonsai, Counter, Kitchen, Room이 포함된 것을 확인했다.


## 최종 세 실험의 해석 계획

고정 scale sweep에서 약한 보정으로 품질이 회복되면 강도 의존성을 뒷받침한다. Bonsai→Kitchen은 동일 장면 teacher의 이득이 제거됐을 때의 전이 가능성을 판정한다. 보정과 Score-off를 함께 비교해 확산 이동의 효과를 통제한다. 다중 장면 NCSN과 예산이 일치하는 Bonsai 단독 모델을 비교해 소스 구성이 결과에 미치는 영향을 검증한다. Kitchen 단일 대상에서 얻은 결과는 해당 대상과 seed에 한정한다.


## 최종 세 실험 · RTX A5000 검증 완료

세 실험을 GPU에서 완료했다. 전체 측정과 연구 질문별 해석을 통합 문서에 기록했다. [기말 통합 분석](FINAL_NCSN_SUITE.md) · [통합 실행](../runs/ncsn-final-summary-g6onwhjq/REPORT.md)

## 2026-11-23 · 후속 CPU 진단 자료 통합

보관된 DSM, 위치 보정 및 렌더 gradient 진단 자료와 희소 뷰·오브젝트 단위 후속 연구 검토를 프로젝트에 통합했다. Kitchen의 점별 이동량 일치 대조와 새 물체 전이 평가는 제안 단계다. [진단 보고서](../ncsn-diagnosis/REPORT.md) · [연구 요약](../CHATGPT_RESEARCH_SUMMARY.md)

## 2026-11-23 · 동일 트랙 기반 8뷰 위치 보정

학습 후보를 Dense Gaussian 밀도에서 동일 SfM 특징점의 잔차로 옮기는 후속 가설을 검토했다. Bonsai known-pose 부분집합에서 참조 방향 안정성과 재투영 이점을 관측했다. 초기 XYZ만 바꾸는 3DGS 비교를 다음 단계로 두었다. 장면 간 회귀와 Conditional NCSN은 렌더 파일럿 이후 검토한다. [계획](SPARSE_GEOMETRY_REFINEMENT_PLAN.md) · [보고서](SPARSE_GEOMETRY_REFINEMENT_REPORT.md)

## 2026-11-23 · 동일 트랙 참조 보정의 렌더 파일럿

Bonsai known-pose seed 0에서는 참조 방향 보정이 원본 및 점별 이동량 일치 대조보다 높은 최종 평균 PSNR을 보였다. 뷰별 중앙값은 음수였고 초기 수렴 이점은 확인되지 않았다. 새 장면 전이나 NCSN의 이점은 미검증이다. [결과](SPARSE_GEOMETRY_REFINEMENT_REPORT.md)

## NCSN densification · 동일 후보 위치 방향 파일럿

기존 동장면 좌표 NCSN을 신규 중간점의 한 번의 결정론적 보정에 적용하고, 중간점 원본 및 점별 길이 일치 무작위와 비교하도록 설계했다. 기존 전체 초기 점 보정과 개입 대상이 다르다. [실험 계획](NCSN_GUIDED_DENSIFICATION_PLAN.md)

## 장면 분리 상대 잔차 · 예측 가능성 검증

동일 트랙 보정량은 세 장면에서 구축했지만 이번 8뷰 관측 기하와 국소 점군 특징의 회귀는 독립 장면의 무보정 기준을 넘지 못했다. Conditional NCSN 도입을 보류했다. [방법과 결과](SOURCE_ONLY_NCSN_REFINEMENT.md)

## 2026-11-23 · 최종 NCSN 방향 및 뷰 수 통제

최종 검증은 보관 모델의 위치 초기화만 조사한다. Kitchen E1에서 원본 SfM의 8개 입력 뷰마다 렌더 손실을 미분하고 산술평균 gradient도 기록한다. Raw NCSN과 같은 이동 길이의 Random에 α=0, 0.1, 1을 적용한다. Kitchen E2에서 원본·공통 마스크 Score-on·Score-off·길이 일치 Random을 비교하며, 후보 종점의 sampler 범위 및 입력 frustum 두 곳 이상을 공통 적용한다. Bonsai E3는 원본 831점과 초기 scale을 고정한 채 기존 8뷰를 32·128·255뷰까지 중첩 확장한다. 8뷰의 scene extent를 공유해 위치 학습률과 densification 거리 통제도 유지한다. 세 조건 모두 전체 장면 등록 포즈를 사용한다.

CPU에서 Kitchen 보관 seed 0의 두 모델과 대응 Score-off를 정확히 재현했다. 두 모델의 총 6개 seed 비교에서 874개 이동점을 유지했으며 최대 길이 오차는 1.52×10⁻⁶ 월드 단위였다. Bonsai의 3개 B 초기화도 보관 8뷰와 일치했다. 이 수치는 입력 검증이다. 신규 학습 및 렌더 손실은 CUDA 환경의 측정과 분리한다. [설정](../runs/final_ncsn_validation_20261123/config.json) · [CPU 검사](../runs/final_ncsn_validation_20261123/audit/cpu_checks.json)

## 2026-11-23 · 최종 통제 실험 결론

Kitchen에서 두 초기 보정 모두 입력 평균 손실을 늘렸지만, 1,000회 이후 Bonsai 단일 모델의 Score-on은 같은 이동 길이의 Random과 원본 SfM을 모두 앞섰다. 다중 모델도 3개 seed에서 Random보다 높았고 평균 차이는 사전 기준인 +0.15 dB에 못 미쳤다. 초기 손실 감소는 이 조건에서 최종 품질 이득의 필요조건이 아니었다. Bonsai 831점 통제에서 평균 보정 이득은 8뷰에서 가장 컸으며 뷰 수에 대해 단조롭지 않았다. 결과는 해당 장면과 고정 학습 예산의 렌더링 품질에 한정한다. [최종 보고서](../runs/final_ncsn_validation_20261123/FINAL_REPORT.md)

## 실외 장면 전이 · 사용자 요청 후속 검증

Kitchen 단일 장면 결과의 범위를 확인하기 위해 Mip-NeRF 360의 미학습 실외 Garden·Bicycle·Stump에서 동결 Bonsai 위치 보정을 원본 3DGS와 비교하도록 준비했다. 같은 데이터셋 내 장면 전이이며 GPU 렌더 지표는 미측정이다. [설정](../runs/outdoor_ncsn_transfer_20261123/config.json)

## Tanks and Temples 공식 Training을 이용한 소스 확대

사용자 요청에 따라 기존 3소스와 Tanks and Temples 공식 Training 전체 7장면을 합친 NCSN을 원본 SfM 3DGS 및 기존 3소스 NCSN과 비교하기로 했다. Garden·Bicycle·Stump를 외부 평가 장면으로 고정했다. B/C는 같은 4,080 학습점과 1,530 검증점 및 DSM 업데이트 수를 계획했다. 이전 3소스 체크포인트의 학습점 수와 차이가 있으므로 통제 비교의 B는 재학습한다. 기존 teacher 3개의 해시와 외부 평가 분할을 확인했다. [계획](../runs/tandt_ncsn_training_expansion_20261123/plan.json)

Tanks and Temples 입력은 NerfBaselines의 2배 축소 이미지와 함께 배포한 COLMAP을 사용한다. 평가에는 기존 Mip-NeRF 360 세 장면과 Tanks and Temples Intermediate·Advanced 14장면을 포함한다. 두 데이터셋의 장면별 결과는 구분한다. 평가 장면의 8뷰 SfM 점은 해당 8장만으로 삼각측량했고, 공급된 전체 장면 포즈를 사용한다. [분할과 실행](../runs/tandt_ncsn_training_expansion_20261123/REPRODUCE.md)

## 2026-11-24 · Tanks and Temples 확장 실험 설계 감사

C−B는 고정 총 4,080점·3,000회 DSM 예산에서 학습 소스 구성과 장면별 표본 비중을 바꾼 효과다. 기존 장면당 학습점은 B의 1,360개에서 C의 408개로 줄고, 같은 teacher의 실제 B/C 학습 행 교집합도 0/1/8개였다. B/C의 source validation DSM은 검증 장면 구성이 다르므로 공통 테스트 점수처럼 직접 비교할 수 없다. 완료된 16개 묶음에서 C의 최종 이동 방향은 같은 난수의 Score-off와 평균 cosine 0.940–0.979로 비슷했으며 Score-off 최종 렌더링은 미측정이다. A/B/C 학습 설정·초기 비-XYZ 속성·평가 분할의 일치를 실측했다. [감사](../runs/tandt_ncsn_training_expansion_20261123/METHOD_AUDIT.md)

## CO3Dv2 toybus 범주 내 전이

사용자 요청으로 같은 종류의 여러 객체에서 배운 NCSN이 미학습 객체의 3DGS에 주는 영향을 별도 실험으로 준비했다. CO3Dv2 toybus의 학습 16·검증 4·평가 8 시퀀스를 예정하고 평가 입력 8뷰와 홀드아웃을 분리한다. 합성 카메라와 프레임으로 카메라 변환, 3파트 ZIP 준비, 실제 SIFT 입력 및 공식 3DGS 장면 읽기 경로를 검증했다. 공식 ZIP은 DNS 실패로 미확보이며 실물 데이터의 적격 시퀀스 수와 GPU 성능은 미측정이다. [실행](../runs/co3dv2_toybus_transfer/REPRODUCE.md)

## 2026-11-24 · CO3Dv2 toybus 기존 위치 보정 재개

사용자가 받은 ZIP 세 개로 `co3dv2_toybus_transfer`를 재개했다. 기존 검증 후보 중 전경 품질 기준을 통과한 두 시퀀스를 유지하고, 동일한 공식 학습 후보 순열의 뒤쪽부터 미선택 시퀀스 두 개를 보충했다. 테스트 후보 선정 순서와 8뷰 분할 규칙, SfM·전경 품질 기준, 비교군은 기존과 같다. [실물 실행 설정](../runs/co3dv2_toybus_transfer/config.json)

## 2026-11-24 · CO3Dv2 toybus 범주 prior 기반 신규 위치 제안

사용자 요청으로 범주 prior 파일럿을 기존 이동 보정과 별도 경로에서 실행했다. 6뷰 SfM, 입력 기반 공통 공간 필터, 점 128개를 고정하고 무작위, voxel 밀도, 관측 조건부 템플릿을 비교했다. 후보 생성 후에만 평가용 사진측량 점군을 열었으며 기존 평가 객체 8개는 사용하지 않았다. [프로토콜](../runs/co3dv2_toybus_shape_prior_cpu_20261124/PROTOCOL.md)

## 2026-11-24 · 커버리지 가중 후보의 조건부 NCSN 보정

입력 6뷰의 보관 600회 Gaussian 중심과의 거리를 voxel 가중치에 반영하고, 관측 SfM 조건부 DSM으로 새 위치를 보정했다. 같은 이동 거리의 무작위 방향과 짝지어 평가했다. [프로토콜](../runs/co3dv2_toybus_shape_score_cpu_20261124/PROTOCOL.md)


## 2026-11-24 · 커버리지 가중 후보의 조건부 NCSN 렌더 평가

세 개발 객체의 RTX A5000 파일럿에서 NCSN은 coverage voxel보다 평균 PSNR −0.039 dB, 기존 voxel보다 −0.116 dB, 동일 길이 무작위 방향보다 −0.207 dB였다. seed 0의 세 객체 결과로 범주 일반화나 무작위 방식의 우위를 주장하지 않는다. [결과](../runs/co3dv2_toybus_shape_score_gpu_20261124/REPORT.md)

## 2026-11-24 · 원래 복셀에서 NCSN 방향 검증

가중 후보 선택과 NCSN의 영향을 구분하기 위해 원래 복셀을 V/N/D의 공통 초기 위치로 고정했다. CPU 참조점 기준 추가점 precision은 N이 V보다 세 객체 모두 높았다. 미관측 참조 recall 향상은 한 객체에 집중됐다. 렌더 성능과 2·3번 개선 경로의 효과는 미측정이다. [후속 보고서](../runs/co3dv2_toybus_followup_123/REPORT.md)

이후 완료한 GPU 12조건에서 N은 원래 복셀보다 평균 전경 PSNR +0.303 dB를 기록했다. 이동 길이 일치 대조 대비 PSNR은 −0.026 dB, SSIM은 +0.00502였다. 기존 체크포인트의 조건 바꾸기 진단에서 올바른 버스 SfM의 평균 배치 이득은 작았다. [렌더 보고서](../runs/co3dv2_toybus_followup_123/REPORT.md) · [학습 진단](../runs/co3dv2_toybus_followup_123/E1_score_audit/REPORT.md)

## 2026-11-24 · Toybus 조건부 NCSN 학습량 검증

기존 소스 15개와 동일 학습 설정을 유지했다. 추가 학습에서 학습 MSE가 내려가고 개발 MSE가 증가해 과적합과 일치하는 패턴을 확인했다. 조건을 맞춘 6,000회 모델은 미관측 precision을 일부 높였고 1,200회보다 미관측 커버리지와 노이즈 예측이 낮았다. [결과](../runs/co3dv2_toybus_score_continuation/REPORT.md)

기존 600회 3DGS 상태에서 분기한 비교에서 6,000회 모델은 1,200회 모델보다 세 개발 객체 모두 전경 PSNR이 낮았다. 이동 길이 일치 무작위 대비로는 평균 PSNR과 SSIM이 높았다. [GPU 결과](../runs/co3dv2_toybus_score_continuation/REPORT.md#gpu-렌더)

## 2026-11-24 · Toybus 학습 관측 뷰 수 비교

공통 105개 학습 시퀀스에서 6·12·24뷰 SfM과 공유 3D 참조점을 사용했고, 세 모델 모두 개발 시퀀스의 같은 6뷰를 입력했다. 24뷰 학습에서 미관측 참조점 커버리지는 소폭 증가했고 precision과 정규화 MSE는 유사했다. [결과](../runs/co3dv2_toybus_nested_views_1200/REPORT.md)

GPU에서 1,200–6,000회 비교를 완료했다. 모든 군은 평가 객체를 같은 6뷰로 복원했다. 6뷰·6,000회에서 전경 PSNR은 기본 3DGS 대비 +0.569 dB(2/3 객체)였으며, 이 값은 복셀 추가와 위치 보정의 합산 효과다. 복셀 대비 +0.079 dB, 같은 거리 무작위 대비 +0.283 dB(3/3 객체)였다. 12뷰와 24뷰에서는 6,000회까지 학습해도 각 조건의 앞선 최고 PSNR에 미치지 못했다. 실행별 복셀 대조 변동이 있어 짝지은 결과도 보고했다. [GPU 결과](../runs/co3dv2_toybus_view_sweep/REPORT.md)

## 2026-11-24 · Toybus Experiment 1 · Oracle XYZRGB 삽입

참조 표면 위치 삽입, 동일 XYZ의 참조 색 초기화, 생성 계보의 일시적 opacity pruning 보호를 A2−A1, A3−A2, A4−A3으로 비교한다. A2−A1에는 128점 추가 효과가 포함된다. 3개 개발 객체의 6/58뷰 분할과 600회 공통 Adam/RNG 상태를 재사용한다. 사진측량 참조의 행별 RGB와 12개 전경 필터 뷰를 사용했으며 필터 뷰에 홀드아웃이 포함된다. 보호는 601~800회 낮은 opacity로만 탈락하는 후보 계보에 적용한다. 일반 행 및 split parent 교체, 크기 기반 제거는 native 정책을 따른다. GPU 렌더 결과와 Experiment 2 판단은 대기다. [보고서](../runs/co3dv2_toybus_oracle_xyzrgb_exp1/REPORT.md)

## 2026-11-24 · Toybus Experiment 1 · 결과 및 후속 검증 판단

참조 XYZ 128개 삽입은 세 개발 객체의 PSNR을 높였지만 이득의 약 96%가 한 객체에 집중됐다. 동일 XYZ의 PLY RGB 초기화와 일시적 보호를 추가할 때 평균 최종 SSIM은 소폭 올랐고 PSNR은 낮아졌다. A4에서 실제 보호된 행은 2개뿐이며 보호 작동 전에도 A3/A4의 토폴로지가 달라졌다. 삽입 계보 제거 시 아홉 조건 모두 점수가 하락했다. 현재 결과로 XYZRGB 공동 학습 및 보호 기본 설정 채택은 보류한다. 다음 비교 후보는 동일한 128개와 속성을 통제한 입력 기반 위치 대조다. [객체별 분석](../runs/co3dv2_toybus_oracle_xyzrgb_exp1/REPORT.md#gpu-후속-분석)

## 2026-11-24 · Toybus Experiment 1-B 배치 통제

6뷰 SfM과 공통 600회 Gaussian으로 128개 균일 무작위와 12-NN midpoint 후보를 만들었다. 기존 Voxel과 1-A Oracle 위치를 같은 수와 초기 속성으로 비교한다. 동일 Oracle 후보로 GPU A/A를 별도 재실행해 초기 상태, 학습 loss, ADC와 최종 렌더 변동을 관측한다. Oracle은 원래 위치를 보존했으므로 일부 좌표가 공통 상자를 벗어나거나 기존 기하 필터와 일치하지 않는다. Experiment 2의 판단은 GPU 비교 이후다. [설정과 기하 감사](../runs/co3dv2_toybus_oracle_placement_exp1b/REPORT.md)

## 2026-11-25 · Toybus Experiment 1-B 위치 효과와 실행 변동

무작위 추가는 세 객체 모두 PSNR을 높였다. SfM midpoint는 참조점 precision이 높았으나 무작위보다 세 객체 모두 PSNR이 낮았다. Oracle−무작위의 평균 +.241 dB는 426 객체에 좌우됐고, 이 객체를 제외하면 −.194 dB였다. 두 Oracle 실행은 같은 초기 상태와 직후 PNG를 보였지만 601회 업데이트 직후부터 파라미터가 달라졌다. 최종 PSNR의 객체별 절대 A/A 차이는 .219~.463 dB였다. 현재 결과에서 조건부 XYZ NCSN 학습은 보류한다. [결과 및 한계](../runs/co3dv2_toybus_oracle_placement_exp1b/INTERPRETATION.md)

## 2026-11-25 · E1-3 가시성 재분석과 E2 판단

원본 CO3D의 유효 depth와 사진측량 참조 PLY로 평가 픽셀을 분류했다. unseen 256픽셀이 있는 평가 뷰는 407/426/77 객체에서 0/5/8개였고, 엄격 기준과 공통으로 남은 unseen 뷰는 한 장이었다. 동일한 128개 Oracle 위치를 새 기준으로 보면 세 객체에서 확실한 unseen 후보는 0개다. Far 시점 전체 전경에서도 Oracle−Random은 두 실행에서 −.027/+.026 dB였다. 위치나 RGB의 필요성을 판정하는 근거가 부족해 E2를 보류한다. [결과 해석](../runs/co3dv2_toybus_visibility_exp1c/INTERPRETATION.md)

## 2026-11-25 · Toybus E2 신규 XYZ 직접 생성 설계

E1-3의 미관측 커버리지와 A/A 한계를 반영해 이번 설계는 geometry 기준의 SfM 지원 부족 영역을 대상으로 한다. 105개 소스의 95/10 객체 분리와 잠금 평가 8객체, XYZ-only stochastic ALD, 동일한 구조와 예산에서 Fusion 조건을 차단한 Unconditional 대조를 제안했다. 다른 6뷰 조합은 메타데이터에서 구성 가능하지만 전경·SIFT 적격을 별도로 검증해야 한다. 원 연구 명세의 비등방성 비교군 명칭과 이번 후속 단계는 구분한다. [E2 설계](../E2_MODEL_DESIGN.md)

## 2026-11-25 · Toybus E2 구현과 기하 평가 기준 동결

사용자 승인 후 6뷰 known-pose SIFT의 실제 두 endpoint와 RGB, 카메라 및 ray를 복구했다. 승인 모델의 생성점 전역 pooling에 사용자 요청의 국소 kNN을 더했다. C/D는 94,275개 파라미터와 같은 타깃·스케줄·예산을 공유하고, C는 조건 특징을 차단한다. Validation의 부족 영역 recall·precision 및 객체별 조건을 GPU 학습 전에 동결했다. 이전 transfer에서 사용한 8개 Test 객체는 이번 E2에서 학습·설정 선택과 참조 구축에서 제외했다. [E2 구현 보고서](../E2_IMPLEMENTATION_REPORT.md)

## 2026-11-25 · Toybus E2 E3 진입 기준 판단

Validation 유효 쌍에서 조건부 모델은 무조건 모델 대비 지원 부족 영역 recall +0.179%p였으나 Voxel 대비 −0.507%p였다. 완전한 10객체 평가와 사전 recall·precision 기준을 충족하지 못했다. 잠금 Test 및 E3는 미실행 상태다. [결과와 범위](../E2_IMPLEMENTATION_REPORT.md)

## 2026-11-25 · Toybus E2 실패 원인 판단

H1은 지배적 원인으로 반박, H2의 최종 생성 분포 부족은 지지, H3의 인과는 판단 불가다. 타깃 128점 표본의 기하 통과율은 96.82%였고, ALD 출력은 표면 쪽으로 이동한 뒤 작은 σ에서 정체됐다. 조건 교체 시 출력과 DSM이 바뀌었으나 Validation에서 C/D DSM 순위는 Train과 달랐다. [가설별 분석](../runs/co3dv2_toybus_e2_failure_analysis/REPORT.md)

## 2026-11-25 · Toybus E2 국소 score와 확률적 이동

동결 score의 직접 denoising과 동일 스텝의 stochastic/drift 비교로 작은 σ에서 국소 복원과 샘플링을 구분했다. σ≈0.159의 단일 denoising은 표면 접근에 유용했고, 확률항이 있는 원래 국소 경로는 거리를 늘렸다. 조건 교체의 효과는 관측됐으나 Unconditional 대비의 일관된 DSM 우위는 관측되지 않았다. [근거와 한계](../runs/co3dv2_toybus_e2_local_denoising/REPORT.md)

## 2026-11-25 · 최종 Toybus E2 ALD 해석

Oracle 시작점의 개선 방향 일부를 독립 노이즈에서도 관찰했다. 후기 drift는 표면 거리를 줄였으나 완전한 짝의 부족 recall은 +0.005%p였고 128점 충족은 개선되지 않았다. Voxel 대조 및 사전 E3 조건을 충족하지 않아 E2 샘플러 실험을 종료했다. [최종 보고서](../runs/co3dv2_toybus_e2_ald_final/REPORT.md)

## 2026-11-25 · E2-NORM 정규화 선택

RayDiffusion의 광축과 첫 카메라, Viewset의 SVD 수직 성분을 입력 6뷰로 적용했다. Ray는 중심과 크기를 별도로 맞춘 모양 지표에서 일부 이득이 있었으나 실제 학습 좌표의 중심 오차와 공통 형상 중첩을 악화시켰다. 기존 E2를 유지했다. [근거와 출처](../E2_NORMALIZATION_REPORT.md)
# 2026-11-25 · STEP 2 단일 객체 NCSN fit 완료

결과 확인 전에 택한 Train 객체 `104_12348_21852`, anchor 조건 및 2,269점 deficit target으로 RTX A5000의 6,000-update 단일 객체 fit을 수행했다. Score-learning 기준(12/12 noise level 개선)은 통과했지만, 독립 Gaussian Noise 생성의 Oracle 기준은 통과하지 못했다. Step 6000 평균 target 거리는 .61021, P/R/F .06250/.00881/.01541로 Oracle의 .03620/.98177/.17967/.30373보다 낮았다. 고정 객체에서의 score probe 개선은 직접 생성 능력 성공을 의미하지 않았다. [보고서](../runs/co3dv2_toybus_e2_singlefit/REPORT.md)

# 2026-11-25 · STEP 2 기본 분포 생성 진단

고정 Train manifest의 첫 유효 객체를 사전 선택해 deficit target pool, 점별 Oracle Gaussian-mixture score, 동결 E2 Conditional NCSN score와 기존 ALD를 분리 진단했다. 동일한 독립 초기 Noise와 매 업데이트 noise를 사용한 3개 seed에서 Oracle ALD의 생성→target 평균 거리는 0.0362, NCSN ALD는 1.3311이었다. 단일 denoising과 DSM probe는 작은 σ에서 NCSN 개선량이 거의 0으로 떨어짐을 보였다. Oracle은 target pool을 직접 사용하고 NCSN은 joint score를 예측하므로 학습 실패의 단독 인과 증거가 아니라 단일 객체의 원인 진단으로 남긴다. 새 학습, GPU, Validation/Test, E3는 실행하지 않았다. [상세 결과](../runs/co3dv2_toybus_e2_basic_distribution/REPORT.md)

