# Sparse-view 3DGS 초기 위치 보정 인계

Stage 0 감사, Stage 1 Bonsai CPU 교차 재투영과 Stage 2 세 군의 CPU preflight를 마쳤다. 적격 185점 중 133점에 참조 보정을 적용할 수 있었고, 적격점 전체의 행별 교차 재투영 개선량 중앙값은 +0.1977 px였다. seed 0의 RTX A5000 사용자 실행까지 완료했다. [계획](SPARSE_GEOMETRY_REFINEMENT_PLAN.md) · [현재 결과](SPARSE_GEOMETRY_REFINEMENT_REPORT.md)

## 현재 상태 및 다음 GPU 실행

Bonsai seed 0의 사용자 RTX A5000 실행을 완료했다. 참조군은 원본 대비 +0.1655 dB, 무작위 대비 +0.2202 dB 및 원본 대비 +0.00384 SSIM으로 반복 기준을 통과했다. seed 1·2의 세 비교군 입력을 CPU에서 검증했다. [seed 0 결과](../runs/bonsai-track-render-gpu-seed0/results.json) · [seed 1 입력](../runs/bonsai-track-render-prep-seed1/prepared.json) · [seed 2 입력](../runs/bonsai-track-render-prep-seed2/prepared.json)

사용자가 RTX A5000 노트북 터미널에서 직접 실행한다.

```sh
cd /mnt/srv/home/dlpc.4136/NCSN_3DGS_RESEARCH_SPEC &&
source /usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/activate &&
nvidia-smi -L &&
for seed in 1 2; do
  PYTHONPATH=/usr/lib/python3/dist-packages python -B -u \
    experiments/sfm_ncsn/track_reference_pilot.py \
    --gpu-from "runs/bonsai-track-render-prep-seed${seed}" \
    --output "runs/bonsai-track-render-gpu-seed${seed}" || break
done
```

성공 시 각 GPU 실행 디렉터리의 `results.json`, `convergence.csv`, `per_view.csv`, 군별 로그와 체크포인트가 생성된다. 재시도는 새 출력 이름을 사용한다. 세 seed의 평균·표본 표준편차, 방향의 반복성 및 뷰별 저하율을 비교하고 H3를 갱신한다. 보정량 회귀, NCSN, 미학습 장면 평가가 남았다.

## CPU 입력 재현

```sh
OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/ncsn-track-mpl PYTHONPATH=.   python3 -B scripts/audit_bonsai_track_refinement.py runs/bonsai-track-refinement-cpu-recheck
```

가장 최근의 CPU 입력 준비 명령은 다음과 같다. 재현 시 새 출력 이름을 사용한다.

```sh
PYTHONPATH=/usr/lib/python3/dist-packages /usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/python -B   experiments/sfm_ncsn/track_reference_pilot.py   --prepare-from runs/bonsai-track-refinement-cpu-03 --seed 2   --output runs/bonsai-track-render-prep-seed2
```

## 세 seed GPU 반복 완료

위 GPU 반복 단계는 완료했다. seed 1의 최초 폴더는 부분 실행이고 공식 결과는 `runs/bonsai-track-render-gpu-seed1-retry1`이다. seed 2는 원래 출력 경로에 완료했다. 참조 보정의 평균 차이는 원본 +0.1346 dB, 무작위 +0.0834 dB이고 seed 2에서는 모두 하락했다. 다음은 기존 뷰별 지표와 렌더의 저하 재현성을 확인하는 CPU 진단이다. 회귀 및 NCSN은 보류한다. [최종 반복 결과](SPARSE_GEOMETRY_REFINEMENT_REPORT.md)
