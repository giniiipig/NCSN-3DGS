# Toybus 학습 조건의 관측 뷰 수 비교

같은 학습 시퀀스, 같은 참조점과 같은 1,200회 DSM 학습 예산에서 관측 SfM만 6·12·24뷰로 바꾼다. 기존 6뷰 점군을 기준으로 각 시퀀스의 좌표 정규화를 정하고, 카메라 방향 범위를 넓히는 규칙으로 12뷰와 24뷰를 중첩 생성한다. 모든 군에서 관측점 128개와 참조점 4,096개를 사용한다. 시퀀스는 세 뷰 조건이 모두 유효할 때만 공통 학습 세트에 포함한다.

세 모델은 학습에서 제외한 기존 개발 객체 세 개의 동일한 6뷰 SfM과 복셀 후보 128개로 평가한다. 별도 최종 평가 시퀀스는 사용하지 않는다. 고정 노이즈 MSE, 다른 객체 조건, 조건 제거, 사진측량 참조점의 커버리지와 precision, 점별 이동량을 기록한다.

GPU 단계는 기존 E1의 동일 600회 상태에서 총 1,000회까지 3DGS를 학습한다. 기본 3DGS, 원래 복셀, 세 뷰 모델 및 각 모델과 점별 이동 길이를 맞춘 무작위 대조를 비교한다. 추가군의 초기 속성과 점 수를 고정하고 각 객체의 기존 평가 58뷰를 사용한다.

```bash
cd /home/20223154/NCSN_3DGS_RESEARCH_SPEC
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=/usr/lib/python3/dist-packages
toybus_python=/usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/python
toybus_script=experiments/sfm_ncsn/co3d_toybus_view_training.py
toybus_audit=runs/co3dv2_toybus_training_expansion_audit/scan
toybus_run=runs/co3dv2_toybus_nested_views_1200_reproduction
mkdir -p "$toybus_run"
"$toybus_python" -B -u "$toybus_script" data --source "$toybus_audit" --output "$toybus_run/data"
"$toybus_python" -B -u "$toybus_script" compare --source "$toybus_run/data" --output "$toybus_run/cpu"
"$toybus_python" -B -u "$toybus_script" prepare --source "$toybus_run/cpu" --output "$toybus_run/gpu"
```

본 실행의 GPU 명령은 사용자 GPU 터미널에서 실행한다.

```bash
cd /home/20223154/NCSN_3DGS_RESEARCH_SPEC
PYTHONPATH=/usr/lib/python3/dist-packages \
  /usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/python -B -u \
  experiments/sfm_ncsn/co3d_toybus_view_training.py gpu \
  --output runs/co3dv2_toybus_nested_views_1200/gpu
```
