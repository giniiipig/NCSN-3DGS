# E2 singlefit 재현

## GPU 환경 확인, smoke, 학습 및 checkpoint 평가

```bash
cd /home/20223154/NCSN_3DGS_RESEARCH_SPEC
source /usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/activate
export PYTHONPATH=/usr/lib/python3/dist-packages
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLCONFIGDIR=/tmp/e2-singlefit-mpl
set -euo pipefail
PYTHON=/usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/python
OUT=runs/co3dv2_toybus_e2_singlefit
nvidia-smi
"$PYTHON" -B -u experiments/sfm_ncsn/co3d_e2_singlefit.py gpu-smoke --output "$OUT" --device cuda 2>&1 | tee "$OUT/gpu_smoke.log"
"$PYTHON" -B -u experiments/sfm_ncsn/co3d_e2_singlefit.py train --output "$OUT" --device cuda 2>&1 | tee "$OUT/train.log"
"$PYTHON" -B -u experiments/sfm_ncsn/co3d_e2_singlefit.py evaluate --output "$OUT" --device cuda 2>&1 | tee "$OUT/evaluate.log"
```

CPU preflight는 이미 완료되어 `OUT` 디렉터리와 설정 파일이 존재한다. 위 명령은 20-update GPU smoke → 6,000-update fit → 여섯 checkpoint 평가를 차례로 실행한다. 학습 및 평가 출력은 각각 `gpu_smoke.log`, `train.log`, `evaluate.log`에 저장된다. 기존 E2 Conditional 6,000-step 학습은 약 102초였으며, 이번 단일 객체 학습은 비슷한 규모로 예상한다. 여섯 checkpoint의 3-seed ALD 평가는 별도로 수분이 걸릴 수 있으며 실제 시간과 peak VRAM을 completion JSON에 기록한다. 이는 계획 추정이며 이번 실행 시간 측정값이 아니다.

학습이 중단되면 smoke를 다시 실행하지 말고 마지막 저장점에서 다음 명령으로 재개한다. Checkpoint는 1,200 update 간격으로 원자 저장되며 모델·Adam·데이터/노이즈 RNG 및 CUDA RNG 상태를 보존한다. 저장 간격 이후의 update는 재실행된다.

```bash
"$PYTHON" -B -u experiments/sfm_ncsn/co3d_e2_singlefit.py train --output "$OUT" --device cuda --resume 2>&1 | tee -a "$OUT/train.log"
```

재개가 6,000 update를 완료하면 평가 명령만 실행한다. 완료된 학습 및 평가를 같은 경로에 덮어쓰지 않는다.

```bash
"$PYTHON" -B -u experiments/sfm_ncsn/co3d_e2_singlefit.py evaluate --output "$OUT" --device cuda 2>&1 | tee -a "$OUT/evaluate.log"
```

평가는 CUDA NCSN 추론을 사용하지만 학습이나 새 Oracle 생성은 하지 않는다. 기존 Oracle ALD 및 Target-direct 결과를 해시 확인 후 재사용한다. 결과 및 gate는 `SUMMARY.json`, `REPORT.md`, `score_diagnostics.csv`, `ald_trajectories.csv`, `direct_generation.csv`, `checkpoint_summary.csv`, `trajectory_points.npz`, `figures/`에 저장한다. `.gitignore`는 대형 NPZ 및 모델 checkpoint를 제외하고 작은 보고서·정량표·그림만 추적하도록 설정했다.

## 파일 무결성 및 잠금 범위

입력 conditional checkpoint `runs/co3dv2_toybus_e2/training/conditional/step_6000.pth`는 학습에 사용하지 않는다. 새 초기 모델은 seed 0에서 처음부터 생성한다. Train 객체 1개의 기존 condition/target만 로드하며 Validation, 잠금 Test, E3는 접근하지 않는다. 매 단계의 identity와 checkpoint SHA-256을 저장한다.
