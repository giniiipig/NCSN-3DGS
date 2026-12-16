# 이슈 기록

## 2026-12-16 · MVS 렌더 보관 및 문서 복구

렌더 검증 뒤 최종 체크포인트를 저장소로 복사하는 과정에서 저장 공간 할당량에 걸렸다. 복사 시도 중 생성된 사본만 제거했다. 결과표와 비교 이미지는 프로젝트에 보관했고 9개 체크포인트 원본은 임시 실행 폴더에 남아 있다. 할당량 소진으로 비워진 실험 로그와 인계 문서는 Git 기준본, 이전 세션에서 읽은 본문 및 편집 기록을 바탕으로 복구했다. 복구 전 로컬 문서와 바이트 단위 대조는 할 수 없었다. [런 검증 기록](../runs/co3dv2_toybus_mvs_render/verification.json)

## 2026-12-13 · 체크포인트 감사 noisy-target score의 noise level 누락

상태: **RESOLVED**.

최초 GPU 실행은 1,575개 후보 생성, 후보 동결 및 기하/궤적 평가까지 완료했다. score 평가에서 noisy-target loop가 noise-level 반복문 밖에 있어 `σ=0.02` 한 수준만 저장됐다(실제 23,625 score 행·130 요약행; 기대 37,800·240). 실행 상태 `complete`만으로 score 진단 완전성을 확인하지 못한 검증 누락이다. 후보 생성·기하 산출물은 정상 hash와 예상 행 수를 보였다.

**대응:** loop를 수정하고 `--score-frozen`으로 기존 proposal을 재사용해 12-level score 평가를 완료했다. 후속 audit에서 noisy-target query가 서로 다른 generation seed마다 동일하게 3회 저장됐음을 찾아 exact key 및 metric 일치 18,900개 그룹을 검증했다. 원본 행은 별도 보존하고, 복제 행 37,800개만 제거했다. score summary를 다시 계산했으며 기존 평균과 최대 절대차는 1.5×10⁻⁸이다. 최종 고유 score table 37,800행, summary 240행, 각 noise level 3,150행이 확인됐다. 학습이나 proposal 샘플링은 반복하지 않았다. [전체 검증과 결과](EXPERIMENT_LOG.md#gpu-실행-및-score-감사-완료)

상태는 OPEN, IN_PROGRESS, RESOLVED, DEFERRED를 사용한다. 원인 가설과 확인된 원인을 구분하고, 해결 후에도 재현 방법과 시도 기록을 보존한다.

## ISS-001 · 현재 셸의 NVIDIA 드라이버 통신 실패

- 발생 날짜 및 범위는 2026-11-19 환경 점검이며, 관련 학습 실험은 없다.
- `nvidia-smi`가 드라이버와 통신할 수 없다고 보고했다. `nvcc --version`은 13.0.88을 출력했고 `/dev` 검사에서는 `nvidia-caps`만 검색됐다.
- 가능한 원인으로 세션 GPU 미할당, 장치 매핑 또는 드라이버 문제를 확인해야 한다. 실제 원인은 미확인이다.
- GPU가 할당된 세션에서 `nvidia-smi`와 PyTorch CUDA 연산을 다시 확인한다. 상태는 OPEN이다.

- 후속 확인에서 사용자 노트북 터미널의 `nvidia-smi`는 RTX A5000을 보고했다. Codex 셸에서는 `nvidia-smi -L`이 실패했고 CUDA 장치가 0개였다. 사용자 터미널에서 CUDA 텐서 연산을 확인해야 한다. Codex 셸의 장치 접근 문제는 OPEN이다.

- 후속 진단. Codex 셸의 `/dev`는 별도 tmpfs 마운트다. `/proc/driver/nvidia/version`에서 커널 드라이버 615.71.09를 읽었으며, `/dev/nvidiactl`, `/dev/nvidia0`, `/dev/nvidia-uvm`을 읽기 전용으로 열면 모두 ENOENT가 반환됐다. `nvidia-smi -L`은 실패했다. 직접 확인한 차단 지점은 Codex에서 보이는 장치 노드의 부재이며, 어느 격리 계층에서 장치 노드를 제외했는지는 미확인이다. 이 세션은 샌드박스 외부 실행 승인을 지원하지 않는다. 상태는 OPEN이다.

- ENV-002에서 사용자 터미널의 CUDA 순전파·역전파가 통과했다. 사용자 터미널의 별도 마운트 네임스페이스에서는 NVIDIA 제어 및 UVM 장치 노드가 보였다. Codex 셸의 접근 문제는 OPEN이다.

- 2026-11-20에 `nvidia-smi -L` 및 CUDA 장치 노드 부재를 다시 확인했다. `bonsai-E1-E2-b0-views-b6fanuh1`의 CPU 준비는 완료됐고, 같은 셸에서 시도한 GPU 실행은 CUDA 가용성 점검에서 종료했다. 상태는 OPEN이다. [실험 기록](EXPERIMENT_LOG.md#bonsai-e1-e2-b0-views-b6fanuh1--255뷰-초기화-준비)

## ISS-002 · 기본 Python에서 PyTorch 미탐지

- 2026-11-19에 `/opt/python/bin/python`의 `importlib.util.find_spec`으로 점검했다. `torch`, `torchvision`, `lpips`를 찾지 못했다. 다른 커널이나 인터프리터의 설치 여부는 미확인이다.
- 설치나 빌드는 시도하지 않았다. GPU 할당 세션의 Python 환경을 확인한 다음 renderer와 호환되는 의존성 조합을 검증한다. 상태는 OPEN이다.

- 후속 확인에서 사전 설치 Python 환경으로 전환해 PyTorch 2.14.0+cu130 import에 성공했다. 기본 Python에서 torch가 필요할 때는 해당 환경으로 전환하는 우회 절차를 확인했다. 기본 환경 자체는 변경하지 않았으며, 대체 환경의 연산 문제는 ISS-001 및 ISS-005에서 추적한다. 환경 선택 이슈는 RESOLVED다.

## ISS-003 · 연구용 장면 입력 미확정

- 2026-11-19 프로젝트 파일 및 공유 데이터셋 최상위 목록을 확인했다. 프로젝트에 데이터나 체크포인트는 없었고, 목록에서 프로젝트용으로 확정할 입력을 확인하지 못했다.
- 소규모 RGB·카메라·초기 점군 장면을 확보하고 뷰 분할, 사용 조건, mesh·depth 제공 여부를 확인한다. 상태는 OPEN이다.

## ISS-004 · ray 방향 오류 가정 미검증

- 2026-11-19 명세 검토에서 식별한 이론적 한계다. 단일 투영의 ray 방향 모호성이 실제 sparse-view 3DGS 오류 방향과 얼마나 일치하는지는 실험이 필요하다.
- 독립적인 mesh/depth가 확보되면 오류의 평행·수직 성분을 비교하고 대응의 모호성을 기록한다. teacher 중심을 표면 정답으로 사용하는 경우의 편향도 추적한다. 관련 가설은 H2다. 상태는 OPEN이다.

## ISS-005 · 사전 설치 PyTorch 환경의 NumPy ABI 불일치

- 2026-11-19에 PyTorch 2.14.0+cu130과 NumPy 2.2.6 조합에서 NumPy 1.x 빌드 호환성 및 `_ARRAY_API not found` 경고를 관측했다. `torch.from_numpy`는 `RuntimeError: Numpy is not available`로 실패했다. 격리 옵션 `-I`에서도 재현됐다.
- 사용자 노트북 터미널에서 재현 여부를 확인한다. 재현되면 호환 NumPy 또는 PyTorch 조합을 프로젝트 내에서 격리해 검증하고 배열 왕복과 GPU 연산을 다시 확인한다. 상태는 OPEN이다. 관련 점검은 ENV-001이다.

- ENV-002에서 사용자 터미널에서도 동일한 NumPy 변환 실패가 재현됐다. CUDA 연산은 통과했다. 기존 환경과 패키지는 변경하지 않았다.

- ENV-003에서 사전 설치된 NumPy 1.21.5를 프로세스 단위로 선택했을 때 CPU 배열 왕복이 통과했다. GPU 터미널에서 통합 점검과 3DGS 의존성 검증이 남아 있다. 상태는 OPEN이다.

- ENV-004에서 RTX A5000과 프로세스 단위 NumPy 1.21.5 선택으로 CUDA 및 배열 변환을 함께 검증했다. 실험용 우회 절차는 검증됐으며 기본 NumPy 2.2.6 조합의 ABI 이슈는 OPEN이다.

## ISS-006 · 공식 3DGS 확장 미확보

- Codex의 사전 설치 PyTorch 환경에서 `diff_gaussian_rasterization`, `simple_knn`, `fused_ssim`, `plyfile` 모듈을 찾지 못했다. 프로젝트에 공식 소스도 없다.
- 공식 GitHub 소스에 대한 Codex 셸의 읽기 전용 접근 시도는 설정된 프록시 이름을 해석하지 못해 실패했다. 사용자 터미널에서의 접근은 미확인이다. 상태는 OPEN이다.

- ENV-006에서 사용자 터미널은 GitHub 아카이브 주소에 HTTP 200으로 응답받았다. 하위 모듈과 GitHub API, Inria GitLab 아카이브 접근은 아직 미검증이다.

- ENV-007에서 공식 소스와 하위 모듈 확보를 완료했고 rasterizer 빌드 및 import에 성공했다. 소스 확보는 RESOLVED다. GPU 렌더링·역전파, simple-knn 빌드 및 plyfile 사용은 검증 대기 중이다.

## ISS-007 · CUDA 13 rasterizer 빌드에서 정수 타입 정의 누락

- ENV-007의 CUDA 13.0.88 빌드에서 공식 헤더의 정수 타입 정의를 찾지 못했다. 별도로 ccache 임시 디렉터리 쓰기 실패도 있었다.
- 프로젝트 빌드 스크립트에서 ccache를 비활성화하고 NVCC에 `--pre-include cstdint`를 전달해 빌드와 import를 확인했다. 소스는 유지했다. 컴파일 이슈는 RESOLVED다.

## ISS-008 · B0 PLY 의존성 미확보

- 현재 PyTorch 환경에 `plyfile`이 없다. 프로젝트 내부에 1.0.3 wheel을 두고 사전 설치 NumPy 1.21.5와 함께 사용할 계획이다. 공식 패키지의 메타데이터는 NumPy 1.17 이상을 요구한다. [공식 패키지](https://pypi.org/project/plyfile/1.0.3/)
- Codex 셸에서 파일 다운로드를 시도했으나 프록시 이름 해석 오류로 실패했다. 사용자 터미널에서 다운로드와 배열 왕복을 확인해야 한다. 상태는 OPEN이다.

- ENV-010에서 프로젝트 wheel의 PLY 왕복과 RTX A5000의 simple-knn 거리 검사가 통과했다. B0 PLY 의존성은 RESOLVED다.

## ISS-009 · B0 준비 단계의 공식 viewer import 및 지표 입력 오류

- 초기 준비 검사는 공식 `train.py --help`에서 viewer 소켓 생성이 Codex 샌드박스에 막혔다. 준비 단계에서 공식 COLMAP 로더를 직접 호출하도록 변경해 데이터 검증을 통과했다. 실제 학습은 GPU 사용자 터미널에서 `--disable_viewer`를 사용한다. Codex의 소켓 제한은 유지된다.
- 공식 PSNR은 메모리 연속 입력이 필요했다. 러너에서 이미지 Tensor를 연속 배치로 변환했고, PLY 읽기는 NFS 임시 파일을 남기지 않도록 mmap을 비활성화했다. CPU 합성 입력에서 두 항목을 다시 검사해 통과했다. 준비 및 지표 입력 문제는 RESOLVED다.

## ISS-010 · 카메라 초기화에서 CUDA MAGMA 공유 라이브러리 누락

- 2026-11-19 GPU 실행 B0-smoke-yjlhc7wu에서 공식 `Camera.__init__`의 CUDA 역행렬 호출이 `libmagma.so.2` 로드 실패로 중단됐다. PyTorch는 MAGMA 지원 빌드로 보고했고 현재 Codex의 시스템 로더 목록에는 MAGMA가 없었다.
- `vendor/gaussian-splatting/scene/cameras.py`의 카메라 중심 계산만 CPU로 옮겼다. 회전, 변환, 오프셋, 스케일이 있는 카메라의 CPU 테스트에서 기존 수식과 일치했다. RTX A5000의 실제 B0 재실행을 기다리는 상태는 IN_PROGRESS다.

- 후속 실행 B0-smoke-sfqpzqpi에서 카메라 초기화, 20회 학습, checkpoint와 PLY 저장 및 평가 렌더링을 완료했다. ISS-010은 RESOLVED다.

## ISS-011 · 단순 RGB 조건의 좌표 보정 이점이 일관되지 않음

- NCSN-iso-bonsai-9ptcvz6h에서 RGB 조건 추가 효과는 좌표 전용 대비 +0.19%부터 −1.45%까지였으며, 큰 교란에서는 오차가 증가했다. 유효 투영 뷰 수도 감소했다.
- 원인은 확인하지 않았다. 가림·잘못된 픽셀 대응, 단순 RGB 집계 및 같은 장면의 위치 사전분포를 후보로 검토한다. 반복 seed, 유효 뷰 수에 따른 분석과 다중 뷰 patch 특징은 후속 실험이다. 상태는 OPEN이다.

## ISS-012 · 8뷰 Teacher 대조에서 사용 가능한 대응점 부족

- 최초 순수 descriptor 전역 매칭은 탐색 상자 및 frustum 조건 이후 18점이었다. 알려진 포즈로 epipolar 후보를 제한하고 양방향 일치와 재투영 필터를 적용한 후 357점으로 두 출처의 CPU 학습을 완료했다. Known-pose 파일럿의 준비 단계는 RESOLVED다. Train-only SfM은 현재 셸에서 COLMAP 실행 파일을 찾지 못해 OPEN이다. [실험 기록](EXPERIMENT_LOG.md)
- 새 두 파일럿의 GPU 학습은 ISS-001에 따라 대기한다. 새 기하 정확도 평가에 쓸 독립 GT depth 또는 mesh는 현재 `data/`에서 확인하지 못했다.

## ISS-013 · COLMAP 실행 파일 부재

- Codex 셸에서 Known-pose B0 준비가 COLMAP 실행 파일 부재로 종료했다. apt 패키지 다운로드는 소켓 제한으로 실패했다. 모의 결과를 사용한 데이터 준비 검사는 통과했으며 실제 삼각측량과 Train-only mapper는 OPEN이다. [실패 기록](../runs/bonsai-sparse-colmap-hr6_mcpb/failure.json)

## 2026-11-22 · Sparse COLMAP과 CUDA 접근

- Train-only SfM은 `colmap` 실행 파일을 찾는 단계에서 중단됐다. 8장으로 등록 가능한지는 미측정이다. 기존 SIFT 삼각측량으로 Known-pose 컬러 점 831개를 준비했다. [실패 기록](../runs/bonsai-sparse-colmap-iflcpnt5/failure.json) · [준비 설정](../runs/bonsai-sparse-colmap-v0a4qti7/config.json)
- 이 셸에서 `nvidia-smi`가 드라이버에 접근하지 못하고 PyTorch는 CUDA를 감지하지 못했다. 새 B0 학습 및 추가 역전파를 사용하는 Guided 계측은 GPU 터미널 실행을 기다린다. [실행 명령](../README.md#rendering-guided-실패-분석)
- 기존 r=2 로그에는 step별 합산 통계만 있어 가우시안별 충돌을 재구성할 수 없다. 새로운 NPZ 계측을 CPU 대리 손실에서 확인했다. 마스크 및 독립 기하 GT는 확인되지 않았다. [위치 계측 정의](POSITION_REFINEMENT.md#2026-11-22--위치-prior-계측-감사)

## ISS-014 · 고정 Ray Prior와 Gaussian 행 생명주기

- 첫 density 호출 시 clone·split·prune이 행과 optimizer 파라미터를 바꿀 수 있다. Shape 검사만으로는 행이 같은 Gaussian인지 확인할 수 없다. 새 러너에서 충돌 구간을 검증하고 학습 루프에서 해당 호출 iteration부터, 또는 checkpoint 재개 시 Prior를 거부한다. 범위 내 적용은 CPU 검증을 완료했다. Density 이후 Ray 계승은 미구현으로 A4는 보류 중이다.
- ISS-001의 NVIDIA 장치 부재를 재확인했다. 새 실행은 공식 COLMAP 로더와 입력 해시를 검증한 뒤 CUDA 가용성 검사에서 학습 전에 종료했다. [재현 경로](../README.md#ncsn-위치-prior-적용-시점-ablation)

## 2026-11-23 · Gradient Agreement GPU 환경

Codex에서 prepared G0~G3의 XYZ/Ray/PLY를 검증한 뒤 CUDA 미검출로 학습 전 종료했다. 렌더 실측은 RTX A5000 노트북 터미널을 사용한다. [실행 로그](../runs/bonsai-prior-schedule-qwb20xh5/local-smoke-launch.log)

## 2026-11-23 · 보관 SfM 행 재투영 확인의 반올림 허용오차

CPU 첫 두 실행은 보관 float32 좌표를 재투영한 값과 좌표 반올림 전 기록한 SIFT 오차의 차이가 초기 0.00002 px 기준을 넘어 114행에서 중단됐다. SIFT 결과의 행별 일치를 유지하면서 보관 좌표 재투영 확인 기준을 0.001 px로 조정했다. 성공 실행의 최대 차이는 0.0000353 px였다. 대응 반경과 실험 통과 기준은 그대로 적용했다. 재투영 확인 이슈는 RESOLVED다. 현재 셸의 GPU 접근 이슈는 ISS-001을 따른다. [성공 실행](../runs/bonsai-track-refinement-cpu-03/run.log) · [실패 로그](../runs/bonsai-track-refinement-cpu-02/run.log)

## NCSN densification 공통 체크포인트 로드

RTX A5000 공통 600회 이후 Adam과 exposure Adam의 NumPy float64 학습률 때문에 제한 로드가 중단됐다. 저장 시 학습률을 Python float로 변환한다. 수정 후 CPU에서 제한 모드 재로딩을 검증했고 기존 GPU 파일에서도 후보 생성이 가능함을 확인했다. GPU 재실행은 사용자 터미널에서 진행한다. [보고서](NCSN_GUIDED_DENSIFICATION_REPORT.md)

## 최종 NCSN 검증 · 좌표계 재계산과 GPU 접근

준비 첫 시도는 재계산한 Kitchen 프레임과 JSON 보관 프레임의 완전 동일 비교에서 중단됐다. 동일 규칙의 프레임을 절대 오차 1e-12 이내로 확인하고 보관 프레임을 그대로 사용했을 때 seed 0의 실제 Score-on 및 Score-off XYZ가 두 모델에서 행별로 정확히 일치했다. 첫 시도는 별도 폴더에 보존했다. [첫 실패](../runs/final_ncsn_validation_20261123-cpu_attempt_1/failures.log) · [준비 로그](../runs/final_ncsn_validation_20261123/audit/prepare.log)

현재 셸에서 torch CUDA 가용성은 false이고 `nvidia-smi`는 드라이버와 통신하지 못했다. 보관 3DGS의 viewer 모듈에서 소켓을 생성하는 import도 이 CPU 셸에서 차단됐다. CPU 입력 점검에서는 viewer 객체를 테스트 중에만 대체하여 trainer import와 학습 옵션을 검증했다. 실제 GPU 측정은 별도 사용자 터미널에서 실행한다. [환경](../runs/final_ncsn_validation_20261123/audit/environment.json) · [CPU preflight](../runs/final_ncsn_validation_20261123/audit/gpu_input_preflight_on_cpu_retry.log)

초기 보관 감사는 실험별 루트 집계 JSON에 뷰별 필드가 있다고 가정해 densification 및 teacher 집계에서 중단됐다. 두 실험은 비교군별 원본 결과 JSON으로 평가 카메라와 저장 지표를 검증한다. Float64 separable SSIM과 보관 float32 SSIM의 처음 관측된 차이는 약 1.86×10⁻⁵였다. 기존 지표 정의와 11×11 Gaussian 창, 0-padding은 동일하고 독립 재채점의 SSIM 허용오차는 1e-4다. [보관 감사 방법과 결과](../runs/final_ncsn_validation_20261123/audit/REPORT.md)

## 실외 전이 · Tanks and Temples 다운로드 접근

Codex 셸의 공식 Inria ZIP 요청은 프록시 DNS 오류(curl 5)로 실패했다. 직접 연결 점검도 호스트 DNS 오류(curl 6)로 실패했다. Mip-NeRF 360 실외 3장면은 보관 ZIP에서 별도로 준비했다.

### 공식 다운로더의 Auditorium 체크섬 오류

사용자 터미널의 공식 다운로더가 `KeyError: 'Auditorium'`으로 중단했다. 실제 `Auditorium.zip`과 `image_sets_md5.chk`는 Google Drive 로그인 HTML이고, 영상 체크섬 파일은 quota 오류 HTML이었다. 원래 파일을 보존했다. [대체 ZIP 다운로드](../scripts/download_tandt_images.py)는 보관 공식 코드에서 21개 파일 ID를 읽어 gdown으로 받으며 ZIP 구조를 확인한다. Drive 로그인·quota가 계속되면 장면 링크를 출력한다. 목록과 CLI 옵션을 로컬에서 검증했다. 이 Codex 셸에서는 Drive도 프록시 DNS가 해석되지 않아 다운로드 성공은 미검증이다.

NerfBaselines Hugging Face 배포본으로 공식 분할과 대응하는 21개의 이미지·COLMAP 묶음을 사용자 터미널에서 확보하고 로컬 검증했다. Google Drive의 HTML 응답은 보존했다. [최종 준비 상태](../runs/tandt_ncsn_training_expansion_20261123/STATUS.json)

## 2026-11-24 · Tanks and Temples 평가 재개 시 SSIM 검증 중단

Horse seed 0 C의 `00017.png`에서 저장 GPU SSIM은 0.64578778, 독립 float64 separable SSIM은 0.64568433으로 기존 절대 허용차 0.0001을 근소하게 초과했다. GPU와 같은 Graphdeco SSIM 구현을 CPU에서 계산하면 0.64580041이고 저장값과의 차이는 0.00001264다. 독립 검사를 넘는 SSIM에 한해 동일 구현으로 한 번 더 검증하도록 공통 재채점 경로를 수정했다. 기존 GPU 결과, 평가 방식, PSNR 검사 및 절대 허용차를 보존했다. Tanks and Temples 실행기와 기존 완료 포인터의 해시가 일치해 재개 시 학습을 다시 할 필요가 없다.

## CO3Dv2 toybus 공식 ZIP 다운로드

공식 파일 서버 요청은 Codex 셸에서 프록시 DNS 해석 실패(curl 5)로 중단됐다. [다운로드 스크립트](../scripts/download_co3dv2_toybus.sh)는 인터넷이 되는 사용자 터미널에서 공식 toybus 3파트를 받는다.

## 2026-11-24 · CO3Dv2 toybus 실물 준비의 검증 후보 부족 해결

첫 준비는 검증 후보 네 개 중 두 개의 선택 프레임에 전경이 부족해 중단됐다. 후보 보충을 허용하되 학습에 채택된 시퀀스를 제외하고 동일 품질 기준을 적용했다. 재실행에서 16/4/8로 준비됐다. [첫 실행](../runs/co3dv2_toybus_transfer/prepare_real.log) · [재실행](../runs/co3dv2_toybus_transfer/prepare_real_retry.log)

## 2026-11-24 · 6뷰 렌더 준비 중 Tensor 변환 수정

보관된 공통 포크의 SH 색을 NumPy로 읽는 초기 검증에서 gradient 추적 텐서 변환 오류가 발생했다. 읽기 전에 `detach()`를 적용하고 실제 보관 포크에서 신규 128행의 색·scale·rotation·opacity shape와 유한성을 재검증했다. 좌표 파일이나 기하 결과는 변경하지 않았다. CPU 기하 실행의 SciPy–NumPy 버전 경고는 기록했으며, 직접 거리 행렬로 지표가 일치함을 확인했다. [결과](../runs/co3dv2_toybus_shape_prior_cpu_20261124/REPORT.md)

## 2026-11-24 · Toybus 연장 GPU 입력의 보관 카메라 이름

GPU 준비 첫 검사가 보관 카메라 이름에서 확장자를 제거할 것으로 가정해 중단됐다. 실제 체크포인트는 .png를 포함한 이름을 저장한다. 기록된 이름과 분할의 집합과 개수를 비교하도록 고쳤고 동일 보관 상태로 입력 준비를 마쳤다. [첫 시도](../runs/co3dv2_toybus_score_continuation/prepare_attempt_1.log) · [검증](../runs/co3dv2_toybus_score_continuation/completion_audit.json)

## 2026-11-24 · Toybus 추가 소스 감사 첫 실행 수정

첫 감사는 참조 점군 함수에 임시 마스크 디렉터리를 전달하지 않아 중단됐다. 누락 인자를 복구했고 SIFT를 실행하는 작업자는 OpenCV 설정을 각 프로세스에서 사용하도록 분리했다. [첫 시도](../runs/co3dv2_toybus_training_expansion_audit/scan_attempt_1.log) · [재실행 로그](../runs/co3dv2_toybus_training_expansion_audit/scan.log)

## Toybus GPU sweep · 3,600 step 경로와 카메라 분할

COLMAP 로더가 경로의 `360` 문자열을 보고 명시적 분할(`llffhold=0`)을 덮어써서 `render_3600` 준비가 중단됐다. 명시적 분할을 우선하도록 수정했고 실제 경로 패턴에서 세 객체의 6/58 분할과 보관 600회 분기점 확인을 통과했다. GPU 재개는 사용자 터미널에서 `render`만 실행한다. [CPU 준비 검증](../runs/co3dv2_toybus_view_sweep/render_resume_preflight.log)

재개한 GPU 실행에서 3,600·6,000 step을 완료했다. 네 시점 모두 명시적 6/58 분할과 렌더 결과를 검증했다. 상태는 RESOLVED다. [완료 감사](../runs/co3dv2_toybus_view_sweep/completion_audit.json)

## 2026-11-24 · Toybus Oracle Experiment 1 CPU 준비

첫 검사는 exposure optimizer 모멘트가 존재한다고 가정해 실패했다. 기존 실행의 `train_test_exp=False`에서 exposure가 항등이고 Adam 상태가 비어 있음을 감사하도록 수정했다. 두 번째 검사는 600회 XYZ 텐서의 gradient를 분리하지 않고 NumPy로 변환해 실패했다. `detach()` 적용 후 정상 실행에서 세 객체 모두 통과했다. 기존 Python의 SciPy–NumPy 버전 경고는 CPU 로그에 포함되어 있다. GPU의 CUDA RNG 복원과 보호 이벤트는 실행 대기다. [시도 기록](../runs/co3dv2_toybus_oracle_xyzrgb_exp1/cpu_attempts) · [최종 CPU 로그](../runs/co3dv2_toybus_oracle_xyzrgb_exp1/cpu_preflight.log)

추가 import 점검에서 현재 CPU 샌드박스가 upstream GUI 소켓 생성을 거절했다. 해당 점검에서는 사용하지 않는 GUI 모듈만 대체했고, 나머지 import와 배열 재검사, 합성 색 복원·집계는 통과했다. 실제 upstream 학습 경로는 GPU 터미널 실행에서 검증한다.

## 2026-11-24 · Toybus Oracle GPU 경로 오타와 paired 변동

첫 사용자 명령은 출력 경로에 `co3d2`를 사용해 config 로드 전에 종료됐다. `co3dv2` 경로에서 RTX A5000 12조건을 완료했다. A3/A4의 삽입 직후 174뷰 PNG는 모두 일치했지만, 이후 426 객체의 700회 split 수와 보호 행이 없었던 77 객체의 최종 모델이 달랐다. 난수·카메라 재생 조건에서 관측된 변동으로 기록하며 단일 seed의 A4−A3를 보호 단독 효과로 해석하지 않는다. LPIPS는 공식 가중치가 캐시에 없어 미측정이다. [독립 검증](../runs/co3dv2_toybus_oracle_xyzrgb_exp1/postrun_audit/verify_artifacts.log)

## 2026-11-24 · Toybus Experiment 1-B 후보 필터 차이와 GPU 검증 대기

B5의 공통 상자 밖 점 수는 세 객체에서 15/2/2개, 기존 기하 필터 불통과 점 수는 7/2/4개다. 1-A 위치 재사용 조건에 따라 원래 배열을 보존했다. CPU의 SciPy–NumPy 버전 경고가 기록됐으며 거리 행렬 독립 검산이 통과했다. CPU 샌드박스에서 GPU 훈련 모듈 import 점검은 GUI 소켓만 대체했다. CUDA 상태 복원과 최종 학습 변동은 사용자 GPU 실행 대기다. [후보 감사](../runs/co3dv2_toybus_oracle_placement_exp1b/candidate_audit.json)

## 2026-11-25 · Experiment 1-B 명령 경로 오타

사용자 명령에서 `exp1b`가 `explb`로 입력되어 runner와 로그 경로를 찾지 못했다. 준비된 기본 실행은 `bash scripts/run_toybus_placement.sh`로 통일했다. Bash 구문, 실제 파일 경로, 필수 파일이 빠졌을 때의 오류 메시지를 CPU에서 확인했다. [실행 안내](../runs/co3dv2_toybus_oracle_placement_exp1b/REPRODUCE.md)

## 2026-11-25 · Experiment 1-B GPU 종료 후 집계 충돌

학습 및 렌더 18조건과 완료 포인터는 RTX A5000에서 저장됐다. 마지막 Spearman 계산에서 `scipy.stats`가 NumPy 1.21.5에 없는 dtype API를 사용해 실패했다. 후속 진입점에서 평균 순위와 Pearson 상관을 표준 라이브러리로 계산해 동일 Spearman 방법을 유지했다. 기존 GPU 설정과 runner 해시 검증을 보존했다. [원래 GPU 로그](../runs/co3dv2_toybus_oracle_placement_exp1b/gpu.log) · [CPU 집계 진입점](../experiments/sfm_ncsn/co3d_oracle_placement_cli.py)

## 2026-11-25 · E1-3 깊이 커버리지와 CPU 재개

저장 depth는 원본 RGB와 크기 및 축이 일치했지만 유효 표본이 희소했다. 앞면 참조점 및 같은 깊이의 제한적 보완을 추가해도 세 객체 중 한 객체만 unseen 품질 기준을 통과했다. 이 한계를 기록하고 카메라 각도 대체 분석을 적용했다. 첫 CPU 실행은 마스크 처리 중 종료됐다. 생성된 파일을 기하 사전 실행의 SHA-256과 대조하고, 검증된 마스크에서 재개해 분석을 완료했다. [초기 로그](../runs/co3dv2_toybus_visibility_exp1c/cpu_initial_interrupted.log) · [재개 로그](../runs/co3dv2_toybus_visibility_exp1c/cpu_run.log)

## 2026-11-25 · Toybus E2 조건 당 원본 관측 정보 결측

기존 105개 훈련 NPZ에는 참조와 추출된 SfM XYZ만 보관되어 있다. 실제 RGB·관측 픽셀·매칭 ID는 새 6뷰 SfM 경로에서 캡처해야 한다. 기존 구현은 두 뷰의 실제 매칭을 반환하며 3뷰 이상의 병합 트랙을 구성하지 않는다. 대체 6뷰 표본에서 전경 부족 실패를 확인했다. 첫 파일럿은 기존 조합을 재사용하고 전체 재구축은 검토 후 수행한다. [데이터 검증 및 입력 스키마](../E2_MODEL_DESIGN.md)

## 2026-11-25 · Toybus E2 입력 복구와 실행 환경

SIFT의 opt-in 관측 픽셀 저장 초기 실행에서 투영 변수와 저장 목록 이름이 충돌했다. 이름을 고치고 105개 소스에서 재검증을 완료했다. 잠금 Test `121_14153_28986`의 고정 6뷰는 전경 SfM 10개로 최소 32개 조건에 미달했다. 객체를 교체하지 않고 입력 실패로 기록했다. Python 환경의 SciPy와 NumPy 버전 경고가 남아 있으며 이번 CPU 경로는 통과했다. 현재 터미널에서는 NVIDIA 드라이버 확인이 실패했다. GPU 준비·학습 검증은 할당된 사용자 터미널에서 대기 중이다. [실패 기록과 재현 경로](../E2_IMPLEMENTATION_REPORT.md)

## 2026-11-25 · Toybus E2 Validation 128점 미달

22/120건이 고정 제안 예산과 공통 필터에서 128점을 채우지 못했다. Random 12건, Conditional 7건, Voxel 3건이다. 가장 큰 탈락 사유는 입력 6뷰 기하 일관성 검사였고 수치 오류는 0건이었다. 기존 설정과 실패 행을 보존했다. [실패 상태](../runs/co3dv2_toybus_e2/evaluation_validation/per_seed.csv)

## 2026-11-25 · Toybus E2 원본 CUDA 궤적 재현 대기

이번 터미널에서 CUDA 드라이버에 접근할 수 없었다. CPU 재실행은 동일 seed·draw의 153개 CUDA 원시 끝점과 허용 오차 내에서 일치하지 않았다. 원본 끝점 및 이동 로그와 CPU 중간 좌표를 구분해 기록했다. [GPU 추론 재현 방법](../runs/co3dv2_toybus_e2_failure_analysis/REPRODUCE.md#cuda-원본-궤적-대조)

## 2026-11-25 · Toybus E2 국소 진단 집계 정정

기존 독립 노이즈 CPU 진단의 최종 Conditional 평균 표면 거리는 1.228이다. 후속 작업 요청의 0.228은 보관 결과와 일치하지 않았다. 후속 분석 초기에는 정확히 0인 대응 차이가 결측으로 처리돼 집계가 중단됐다. 수치 0을 포함하도록 고친 뒤 원래 추론 결과에서 집계와 그림을 다시 작성했다. [분석 로그](../runs/co3dv2_toybus_e2_local_denoising/analyze.log)

## 2026-11-25 · Toybus E2 최종 기준선 및 생성 개수 미달

후기 drift와 stochastic의 동일한 여섯 seed 조건이 128점 미달이다. 기존 Voxel·Unconditional·Random 결과는 보관 GPU 실행이며 최종 대응 실험은 CPU다. 기존 결과와 추론 설정을 유지하고 미달을 기록한 상태에서 연구를 종료했다. [상세](../runs/co3dv2_toybus_e2_ald_final/REPORT.md)

## 2026-11-25 · E2-NORM 광축 중심과 수직 안정성

광축이 모두 전방에서 교차해도 사진측량 참조 중심과 거리가 컸다. Viewset SVD 특잇값 조건도 Validation 10 중 4개에서만 만족했다. 분할이나 좌표 임계값을 변경하지 않았다. [진단](../E2_NORMALIZATION_REPORT.md)

## 2026-11-26 · Oracle geometry STEP 1 평가 카메라 불일치

C의 6뷰 원본 장면은 held-out 58장을 등록하지만 공통 평가 target은 40장이었다. 즉시 평가에서 집합 일치 검사가 실패했다. GPU 단계에 쓰이는 C 전용 COLMAP reader에서 원본 분할을 검사한 뒤 평가 카메라 목록을 40장으로 제한했다. 세 객체에서 CPU 검증을 통과했다. GPU 3DGS 계산 확인은 사용자 재개 대기다. [복구 기록](../runs/co3dv2_toybus_oracle_geometry_step1_ready/REPRODUCE.md)

Oracle geometry STEP 1의 6/40 평가 분할 수정 후 사용자 GPU 실행 5조건을 완료했다. 세 객체의 저장 렌더 및 평가 카메라를 CPU에서 대조해 분할 오류 해결을 확인했다. [완료 감사](../runs/co3dv2_toybus_oracle_geometry_step1_ready/postrun_audit.json)

## 2026-12-12 · 최종 E의 참조 근처 시작 이후 기하 저하

Validation 30쌍에서 참조 근처 분기의 평균 최근접 거리 0.351 → 0.399, 부족 recall 1.469% → 1.200%를 확인했다. 9/10객체에서 평균 거리가 늘었다. 최종 E와 기존 ALD의 결합에서 확인된 현상이며 score와 확률 항의 영향은 미분리 상태다. [짝별 결과](../runs/co3dv2_toybus_e2_oracle_score/paired_start_diagnostic/paired.csv) · [진단 기록](EXPERIMENT_LOG.md#gpu-실행-완료-및-검증)

후속 대조에서 σ≈0.449, 첫 16회로 범위를 고정했다. 같은 시작점과 최종 E에서 확률 항을 제거하면 30/30쌍의 평균 거리가 stochastic보다 짧았고 부족 recall은 평균 +0.684%p였다. 이 국소 조건에서는 확률 항의 영향을 확인했다. 전체 경로의 효과는 미검증이다. [대응 비교](../runs/co3dv2_toybus_e2_oracle_score/paired_drift_diagnostic/paired.csv)

확률 항 없이 같은 σ에서 반복을 늘린 경우에도 지표의 차이가 남았다. 24회 부족 recall 2.668%에서 48회 1.912%, 64회 1.194%로 하락했다. 48회의 p90 거리는 가장 낮았으므로 거리 감소만으로 부족 영역 보완이 향상됐다고 판단할 수 없다. [회차별 결과](../runs/co3dv2_toybus_e2_oracle_score/drift_steps_diagnostic/summary_by_step.csv)

## 2026-12-12 · 24뷰/48뷰 참조 감사의 미관측 평가 표본 부족

48뷰의 신규점 중 71개가 입력 6뷰 모두에서 보이지 않는 것으로 분류됐다. per-view 재투영을 확인한 결과 모두 화면 밖이었고, 픽셀 깊이로 가려짐이 확인된 경우는 없었다. 고정 PLY 표본의 미관측 영역도 3점으로 적었다. 참조 뷰 확대의 이득은 가시 부족 영역에서만 확인됐으며, 가려진 표면에 대한 제한은 미해결이다. [가시성별 결과](../runs/co3dv2_toybus_e2_oracle_score/reference_view_audit_24_48/visibility.csv)

## 2026-12-12 · 국소 24회 score 이동의 전체 생성 부족 recall 한계

독립 노이즈에서 시작한 최종 E의 σ≈0.449에 확률 항 없는 24회를 적용했다. 같은 128점 예산에서 평균 최근접 거리는 기존 E 대비 1.049 → 0.927이었지만 부족 recall은 0.863% → 0.886%였다. Deficit Voxel의 부족 recall 1.120%와 생성 precision 4.531% 모두에 미달했다. 참조점을 시작점으로 사용한 국소 결과와 전체 생성 결과를 구분한다. [짝별 결과](../runs/co3dv2_toybus_e2_oracle_score/six_view_drift_comparison/paired_comparison.csv)

## 2026-12-12 · Voxel 보정 뒤 후보 예산 미충족

같은 Deficit Voxel 128점에 최종 E의 이동을 적용한 결과, 재필터 통과점은 평균 116.7개이고 128점 유지가 1/30조건이었다. 탈락 원인은 기하 충돌 273점, 새 후보끼리 근접 42점, 기존 SfM 근접 25점이었다. 공통 점 수 비교에서 E의 기하 이득을 확인했으나 128점 예산 유지는 미해결이다. [동결 후보와 필터 감사](../runs/co3dv2_toybus_e2_oracle_score/voxel_e_refinement_comparison/frozen_proposals.json)

## 2026-12-12 · Voxel/E 렌더 비교의 삽입 수 검증 조건 오류

첫 GPU 시도는 seed 0의 Voxel 128점과 필터된 E 123점 렌더를 완료했다. 결과 검사기가 두 arm 모두 128점 삽입을 기대해 중단했으나, 실제 append count는 각각 128·123이고 held-out 40개 뷰 목록은 일치했다. 검사를 실제 후보 수에 맞추도록 수정했다. 입력·렌더 알고리즘은 변경하지 않았으며, 기존 seed 0 완료 산출물을 보존해 재개하도록 runner 변경 사유를 별도 JSON에 기록한다. [부분 실행 산출물](../runs/co3dv2_toybus_e2_oracle_score/voxel_vs_ncsn_render/) · [수정 runner](../experiments/sfm_ncsn/co3d_e2_render_voxel_vs_ncsn.py)
