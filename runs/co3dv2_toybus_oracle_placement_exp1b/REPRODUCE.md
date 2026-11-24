# Experiment 1-B 재현

현재 디렉터리의 CPU 준비를 완료했다. 기존 1-A의 개발 객체별 카메라와 600회 체크포인트, 원본 Voxel 및 Oracle 후보를 읽는다. GPU는 18개의 CUDA rasterization 학습과 렌더링에 필요하다. 사용자 GPU 터미널에서 다음 블록 전체를 실행한다.

```bash
cd /home/20223154/NCSN_3DGS_RESEARCH_SPEC
bash scripts/run_toybus_placement.sh
```

실행 전에 경로만 확인하려면 `bash scripts/run_toybus_placement.sh --check`를 사용한다. 스크립트가 Python, 준비 설정, 결과 및 로그 경로를 지정한다.

`completion_audit.json`에 `status: complete`, `arms: 18`이 기록되면 완료다. 결과 디렉터리에 환경 정보, `summary.csv`, `per_view.csv`, `per_object.csv`, `aa_reproducibility.csv`, `gaussian_survival.csv`, `pruning_events.csv`, `geometry_render_relationship.csv`와 보고서가 생긴다. 객체별 `comparison/`에 렌더 비교가 있으며, 각 군의 `completed.json`이 실제 학습 시도를 가리킨다. 각 시도에는 삽입 직후 및 최종 PNG, B2~B5-repeat의 계보 제거 PNG, `training_trace.csv`, 최종 ADC 기준 `final_post_adc.ply`, `final_lineage.npz`, `model/chkpnt1000.pth`가 있다. 기존 3DGS가 자동 저장하는 `model/point_cloud/iteration_1000/point_cloud.ply`는 최종 ADC 직전이다.

실패 시 `gpu.log`와 해당 `<object>/<arm>/attempt_*/run.log`를 보낸다. 같은 GPU 환경에서 같은 명령을 실행하면 완료된 조건을 재사용하고, 실패한 조건은 기존 시도 로그를 보존한 채 새 시도 경로에서 재실행한다. GPU나 Torch 또는 LPIPS 가중치 구성이 바뀌면 아래 준비 및 새 경로 실행 명령을 사용한다.

## GPU 이후 CPU 분석

`analyze`는 GPU 학습 및 새 렌더링 없이 저장 PNG에서 전경 PSNR/SSIM을 다시 계산하고 모델·학습 손실·카메라·계보와 A/A 차이를 대조한다. LPIPS는 공식 가중치가 있는 GPU 실행의 저장값을 사용한다. 공식 가중치가 없으면 미측정이 기록된다.

```bash
cd /home/20223154/NCSN_3DGS_RESEARCH_SPEC
bash scripts/run_toybus_placement.sh analyze
```

## CPU 준비를 새 경로에서 재현

```bash
cd /home/20223154/NCSN_3DGS_RESEARCH_SPEC
PYTHONPATH=/usr/lib/python3/dist-packages \
  /usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/python -B -u \
  experiments/sfm_ncsn/co3d_oracle_placement_exp1b.py prepare \
  --output runs/co3dv2_toybus_oracle_placement_exp1b_reproduction
```

새 경로의 GPU 실행에는 같은 Python으로 `experiments/sfm_ncsn/co3d_oracle_placement_cli.py gpu --output` 뒤에 준비한 경로를 지정한다. 이 진입점은 CPU 순위 계산에 표준 라이브러리를 사용하고, 기존 학습 runner 및 설정의 해시를 검사한다. 로그도 같은 새 경로에 저장한다.

후보별 색은 시각화용이다. GPU 학습은 모든 삽입군에서 동일한 공통 모델의 SH DC 중앙값을 사용한다. 후보 생성 후의 CPU 진단은 같은 사진측량 기반 참조와 canonical .08 거리 기준을 사용한다. [CPU 보고서](REPORT.md) · [설정](config.json)

현재 준비본의 독립 거리 계산과 A/A 집계 합성 검사는 아래에서 다시 실행할 수 있다.

```bash
PYTHONPATH=/usr/lib/python3/dist-packages \
  /usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/python -B -u \
  runs/co3dv2_toybus_oracle_placement_exp1b/preflight/verify_cpu.py
```
