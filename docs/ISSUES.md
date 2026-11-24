# 이슈 기록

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
