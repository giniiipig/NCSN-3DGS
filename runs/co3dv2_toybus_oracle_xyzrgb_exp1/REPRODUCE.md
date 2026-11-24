# Experiment 1 재현

프로젝트 루트에서 보관 CO3Dv2 Toybus ZIP 3개, 개발 6뷰 데이터, E1 후속 실험의 공통 체크포인트와 현재 3DGS 확장 빌드를 사용한다. 설치 경로는 [기존 Toybus GPU 재현 환경](../co3dv2_toybus_view_sweep/REPRODUCE.md)과 같다.

## 사용자 GPU 터미널

CPU 사전 준비는 현재 출력 경로에서 완료했다. GPU는 3DGS rasterization, 600회 상태의 optimizer 복원 및 601~1,000회 학습, held-out 렌더에 필요하다. 아래 명령을 Bash 또는 Zsh에서 실행한다.

```bash
cd /home/20223154/NCSN_3DGS_RESEARCH_SPEC
export PYTHONPATH=/usr/lib/python3/dist-packages
oracle_python=/usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/python
oracle_output=runs/co3dv2_toybus_oracle_xyzrgb_exp1
set -o pipefail
"$oracle_python" -B -u experiments/sfm_ncsn/co3d_oracle_xyzrgb.py gpu \
  --output "$oracle_output" 2>&1 | tee -a "$oracle_output/gpu.log"
```

성공 시 명령이 종료 코드 0을 반환하고 `completion_audit.json`의 `status`가 `complete`, `arms`가 12다. 객체별 완료 포인터 아래에 A1~A4의 모델, 직후·최종 렌더, 계보 제거 렌더(A2~A4), 비교 이미지가 있다. 최종 CSV는 `per_view.csv`, `per_object.csv`, `summary.csv`, `gaussian_survival.csv`, `pruning_events.csv`다. `REPORT.md`에 집계 결과가 추가된다.

실패하면 `gpu.log`, 해당 객체의 `attempt_*/run.log`, 마지막으로 진입한 `attempt_*/A*/run.log`를 확인한다. 같은 명령은 종료 포인터가 없는 객체를 새 attempt에서 재실행한다. 완료 객체는 동일 입력과 GPU 종류, Torch, LPIPS 설정에서 재사용한다. 완료 후 `completion_audit.json`과 `summary.csv`를 알려 주면 렌더 및 짝지은 지표를 검증할 수 있다.

A1~A4는 최종 ADC 이후 상태를 `final_post_adc.ply`와 `model/chkpnt1000.pth`에 보존한다. 원본 코드가 자동 저장한 `model/point_cloud/iteration_1000/point_cloud.ply`에는 마지막 ADC 호출 직전 상태가 들어 있다. `final_lineage.npz` 행은 `final_post_adc.ply`와 맞는다. LPIPS는 GPU 환경의 Torch Hub에 VGG 및 LPIPS v0.1 공식 가중치가 모두 있을 때만 평가하고, 그 외에는 CSV에 빈 값과 환경 감사에 사유를 남긴다.

## CPU 준비를 새로 재현할 때

```bash
cd /home/20223154/NCSN_3DGS_RESEARCH_SPEC
export PYTHONPATH=/usr/lib/python3/dist-packages
oracle_python=/usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/python
"$oracle_python" -B -u experiments/sfm_ncsn/co3d_oracle_xyzrgb.py prepare \
  --output runs/co3dv2_toybus_oracle_xyzrgb_exp1_reproduction
```

이후 같은 출력 경로의 GPU 명령을 사용한다. CPU는 원본 PLY의 RGB와 참조/후보 대응, SH 변환, 보관 checkpoint의 Adam 및 난수 payload, 카메라 분할과 후속 순서, 합성 clone/split/prune 보호 경계를 검사한다. CUDA RNG 복원과 3DGS renderer 동작은 GPU 실행에서 확인한다.

## 완료 결과 CPU 검증

프로젝트 루트에서 아래를 실행하면 저장된 렌더의 전경 점수, 객체별 집계, 완료 포인터와 해시, PLY 행과 lineage 대응, pruning 행 수를 독립 검증한다.

```bash
PYTHONPATH=/usr/lib/python3/dist-packages \
  /usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/python -B -u \
  runs/co3dv2_toybus_oracle_xyzrgb_exp1/postrun_audit/verify_artifacts.py
```

[독립 검증 로그](postrun_audit/verify_artifacts.log)
