# 최종 검증 재현

## GPU 실행

RTX A5000이 보이는 사용자 터미널의 프로젝트 루트에서 실행한다. 기본 출력은 `runs/final_ncsn_validation_20261123/`이다. CPU 준비가 끝난 기본 경로에서는 바로 GPU 명령을 실행한다.

```bash
source /usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/activate
nvidia-smi -L
PYTHONPATH=/usr/lib/python3/dist-packages python -B -u experiments/sfm_ncsn/final_validation.py gpu
```

순서는 E1 두 모델 → E2 24조건 → E3 24조건이다. 성능 지표는 실행 순서나 완료 판정에 관여하지 않는다. 비교군별 `attempt_*/run.log`, 체크포인트, 초기 속성 NPZ, 100·250·500·750·1,000회 평가, 최종 평가 PNG가 남는다. 호출별 환경과 작업 시간은 `audit/gpu_*/`에 저장된다. 기술 오류는 `failures.log`와 마지막 attempt 로그에서 확인한다. 같은 명령을 다시 실행하면 동일 GPU 프로토콜의 성공 arm을 읽고 실패 arm은 새 attempt에 실행한다. 코드, 빌드 또는 준비 데이터가 변경된 경우 새 경로에서 CPU 준비와 GPU를 실행한다.

## 독립 재현과 재집계

```bash
source /usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/activate
export PYTHONPATH=/usr/lib/python3/dist-packages
python -B -u experiments/sfm_ncsn/final_validation.py prepare --output runs/final_ncsn_validation_20261123_replay
# GPU 터미널에서만 실행
python -B -u experiments/sfm_ncsn/final_validation.py gpu --output runs/final_ncsn_validation_20261123_replay
# 기본 출력 경로의 기존 산출물을 GPU 없이 점검하고 표·그림 생성
python -B -u experiments/sfm_ncsn/final_validation.py report
```

`config.json`에 코드와 체크포인트 해시, 카메라 분할, 이미지 해시 및 모든 optimizer 설정이 있다. E2의 기하 검사에는 sampler 범위와 8개 입력 카메라 중 2개 이상의 frustum을 사용한다. 최대 512회 재추첨하며 길이 오차는 world 단위 (2\cdot10^{-6}) 이하다. E1은 seed 0, 원래 Score-on, 동일 길이의 별도 무작위 방향으로 계산한다. 학습 시간에는 장면 초기화, 유한값 검사 및 스냅샷 저장이 포함되며 렌더 평가·NCSN CPU 처리 시간은 별도다. 원본 저장소 HEAD를 읽을 수 없는 환경에선 값을 null로 기록하고, vendored upstream revision과 사용한 파일 해시를 기록한다.
