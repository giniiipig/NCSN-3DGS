# NCSN 기반 3D Gaussian Splatting 연구 아카이브

희소 뷰 3DGS에서 NCSN을 이용한 기존 SfM 위치 보정과 신규 Gaussian 중심 생성을 검증한 저장소다. **실험을 찾으려면 [RESEARCH_INDEX.md](RESEARCH_INDEX.md)에서 시작한다.** 각 행에서 연구 질문, 비교군, 실행 코드, 결과·체크포인트 위치, 판정과 다음 실험을 확인할 수 있다.

| 연구 | 범위 |
|---|---|
| [과거 연구](RESEARCH_INDEX.md#과거-연구) | Bonsai/Kitchen의 SfM 위치 보정, ray 공분산, 렌더 prior, densification, 장면 전이 |
| [선행 연구](RESEARCH_INDEX.md#선행-연구) | Toybus 범주 prior, Voxel 후보 보정, 6·12·24뷰 학습 소스 |
| [본 연구](RESEARCH_INDEX.md#본-연구) | Toybus Conditional NCSN 직접 생성, Oracle Score 증류, 최종 E, Geometry Gate 및 탐색 렌더링 |
| [보조 연구](RESEARCH_INDEX.md#보조-연구) | Oracle 위치·색상 삽입, 가시성 재평가, 24뷰 SfM 후보의 효용 |
| [실패 원인 분석](RESEARCH_INDEX.md#실패-원인-분석) | Score와 ALD, 입력 정규화, 단일 객체 fit, 학습 좌표 범위의 근거 |

[현재 상태와 인계](HANDOFF.md) · [실행 ID로 찾기](docs/RUN_REGISTRY.md) · [기존 실행 명령과 환경](LEGACY_RUNBOOK.md) · [연구 명세](NCSN_3DGS_RESEARCH_SPEC.md)

[현재 연구 흐름](RESEARCH_FLOW.md) · [실험 정리](docs/EXPERIMENT_REVIEW.md) · [12월 13일 결과 요약](docs/PROJECT_PROGRESS.md)

[Toybus 416의 복셀 128점과 입력 6뷰 MVS 커버리지 비교](docs/EXPERIMENT_LOG.md#2026-12-15--toybus-416-입력-6뷰-mvs-커버리지)는 CPU에서 재현할 수 있다. 저장소 루트에서 실행한다.

```bash
PYTHONPATH=/usr/lib/python3/dist-packages:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/python -B \
  experiments/sfm_ncsn/co3d_toybus_mvs_coverage.py --output /tmp/toybus-416-mvs-replay
```

보관 후보에서 [깊이 합의가 있는 부족 표면 우선 배정](docs/EXPERIMENT_LOG.md#깊이-합의가-있는-부족-표면-우선-배정)을 다시 채점한다.

```bash
python -B experiments/sfm_ncsn/co3d_toybus_mvs_select.py --output /tmp/toybus-416-gap-replay
```

[MVS 추가점의 새 시점 렌더 파일럿](docs/EXPERIMENT_LOG.md#2026-12-15--toybus-mvs-추가점-렌더-파일럿-준비)은 GPU 터미널에서 아래처럼 실행한다. 입력 검증만 할 때는 `--check-inputs`를 붙인다.

```bash
PYTHONPATH=/usr/lib/python3/dist-packages:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/python -B \
  experiments/sfm_ncsn/co3d_toybus_render_mvs.py
```

[E2 입력 카메라 조합 증강 비교](docs/EXPERIMENT_LOG.md#2026-12-16--ncsn-처음부터-재학습하는-입력-6뷰-증강-실험)는 같은 초기화·6,000 업데이트로 두 군을 처음부터 학습한다. GPU 터미널에서 저장소 루트로 이동한 뒤 실행한다.

```bash
PYTHONPATH=/usr/lib/python3/dist-packages:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/python -B \
  experiments/sfm_ncsn/co3d_e2_view_augmentation.py
```

학습 없이 CPU에서 증강 자료를 준비하려면 `--prepare`를 붙인다. 기본 검증 결과는 `/tmp/ncsn-view-augmentation/validation/paired.csv`다.

[Toybus 뒷면 템플릿 파일럿](docs/EXPERIMENT_LOG.md#2026-12-16--toybus-템플릿-기반-뒷면-보완-파일럿)은 고정 6뷰와 Train donor만으로 A 템플릿을 만든 뒤, 검증 1대의 연결부와 축을 점검한다. 저장소 루트에서 다음 명령을 실행한다.

```bash
PYTHONPATH=/usr/lib/python3/dist-packages:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/python -B \
  experiments/sfm_ncsn/co3d_toybus_rear_completion.py --output /tmp/toybus-rear-fresh
```

`--failure-panels`는 입장 기준에 미달한 파일럿 한 대의 A/B/C 점군 실패 캡처를 별도 경로에 생성한다. `--diagnostic-e`는 C에 파인튜닝 없이 기존 E를 사용한다. [3DGS 렌더러](experiments/sfm_ncsn/co3d_toybus_rear_render.py)는 기하 입장 기준을 통과한 경우만 GPU 터미널에서 실행할 수 있다.

[E 중간 체크포인트 분포 적합 감사](docs/EXPERIMENT_LOG.md#2026-12-13--e-중간-체크포인트-분포-적합-감사-설계)는 기존 다섯 Toybus E 체크포인트의 DSM·직접 생성·필터 전후 결과를 Train/Validation에서 비교한다. GPU 결과와 검증 완료 상태는 [실험 결과](docs/EXPERIMENT_LOG.md#gpu-실행-및-score-감사-완료)에 기록했다.

최종 E의 [시작 위치 진단](docs/EXPERIMENT_LOG.md#2026-12-12--최종-e-시작-위치-대조), [확률 항 대조](docs/EXPERIMENT_LOG.md#2026-12-12--최종-e-ald-확률-항-대조), [이동 횟수 비교 실행 명령](docs/EXPERIMENT_LOG.md#2026-12-12--최종-e-score-이동-반복-횟수-대조)은 같은 고정 체크포인트를 사용한다.

[Toybus 16회·24회 렌더 미리보기 실행](docs/EXPERIMENT_LOG.md#2026-12-12--최종-e-24회-탐색-렌더-미리보기)은 저장된 참조 근처 후보와 기존 6뷰 3DGS 체크포인트를 재사용한다.

[24뷰·48뷰 학습 참조 감사](docs/EXPERIMENT_LOG.md#2026-12-12--24뷰48뷰-학습-참조-감사)는 Train 파일럿에서 고정 6뷰의 SfM 부족 영역을 가시성별로 비교한다.

[실제 6뷰 독립 노이즈 추론과 Deficit Voxel 비교 실행](docs/EXPERIMENT_LOG.md#2026-12-12--6뷰-독립-노이즈-추론에서-24회-비교)은 최종 E의 σ≈0.449 구간만 분기한다.

[Voxel 후보 보정 A/B/C 실행](docs/EXPERIMENT_LOG.md#2026-12-12--동일-voxel-후보의-e-보정과-무작위-이동)은 같은 128개에서 후보 유지, 최종 E 보정, 점별 이동 거리 일치 무작위 방향을 비교한다.

[Voxel 후보의 6뷰 조건 교체](docs/EXPERIMENT_LOG.md#2026-12-12--voxel-후보의-6뷰-조건-교체)는 같은 128개에서 해당 객체의 조건과 다른 Toybus 객체의 조건을 비교한다.

[6뷰 조건 유무 학습과 렌더 비교](docs/EXPERIMENT_LOG.md#2026-12-12--6뷰-조건-유무-학습과-렌더-비교)는 기존 E와 같은 타깃으로 조건 없는 모델을 학습하고 동일한 Voxel 128점에서 비교한다.

[신규 중심 고정 후 속성 학습](docs/EXPERIMENT_LOG.md#2026-12-12--신규-중심-고정-후-속성-학습)은 기존 Voxel 및 E 좌표를 그대로 사용해 새 점의 중심을 잠시 고정하는 최적화 일정을 비교한다.

[이웃 간격 기반 초기 크기 비교](docs/EXPERIMENT_LOG.md#2026-12-12--이웃-간격-기반-초기-크기-비교)는 Voxel과 조건부 E에서 새 점의 크기 초기값을 바꾸고 처음부터 공동 최적화한다.

[입력 화면 밖 후보 배정](docs/EXPERIMENT_LOG.md#2026-12-12--입력-화면-밖-후보-배정)은 기존 Voxel·E와 같은 128점에서 화면 밖 영역에 후보를 배정하고, 그대로 두거나 NCSN 이동을 적용해 비교한다.

[화면 밖 이동 방향 재분석](experiments/sfm_ncsn/co3d_e2_audit_outside_drift.py)은 저장된 Validation 후보, 입력 카메라 및 24뷰 SfM 참조를 CPU에서 재사용해 이동 전후 최근접 거리와 이동 방향을 화면 범위별로 집계한다. [결과 기록](docs/EXPERIMENT_LOG.md#화면-밖-이동-방향-cpu-재분석)

[DSM과 DSM+coverage 비교](docs/VOXEL_COVERAGE_EXPERIMENT.md#dsm과-dsmcoverage-비교)는 E2 학습 두 군과 복셀 기준선을 Validation에서 같은 128점으로 평가한다. 프로젝트 루트의 GPU 환경에서 `python -B -u experiments/sfm_ncsn/co3d_e2_coverage_ablation.py`로 실행한다. 재실행에는 새 `--output` 경로를 사용한다.

[Coverage 렌더링 비교](docs/VOXEL_COVERAGE_EXPERIMENT.md#렌더링-후속-비교)는 저장된 후보를 GPU 환경에서 `python -B -u experiments/sfm_ncsn/co3d_e2_render_coverage_ablation.py`로 비교한다. 입력 확인은 `--check-inputs`를 사용한다.

[E2 이동량 절반 비교](docs/VOXEL_COVERAGE_EXPERIMENT.md#기존-e2-이동량의-절반-비교)는 GPU 환경에서 `python -B -u experiments/sfm_ncsn/co3d_e2_render_half_displacement.py`로 실행한다. 기본 결과는 `/tmp/ncsn-half-displacement-render`에 저장한다.

[Toytruck Train 전처리 파일럿](experiments/sfm_ncsn/co3d_toytruck_prepare.py)은 `data/co3dv2/toytruck_*.zip`을 읽어 6뷰 SfM 관측과 24뷰 부족 참조를 만든다. 프로젝트 Python 환경에서 `python -B -u experiments/sfm_ncsn/co3d_toytruck_prepare.py`로 세 시퀀스를 전처리하며, 다시 실행할 때는 새 `--output`을 지정한다.

[Toybus+Toytruck 비교](docs/TOYTRUCK_TRANSFER_EXPERIMENT.md)의 GPU 학습은 프로젝트 루트에서 `python -B -u experiments/sfm_ncsn/co3d_e2_category_transfer.py`로 시작한다. 이후 `python -B -u experiments/sfm_ncsn/co3d_e2_render_coverage_ablation.py --category-transfer`로 같은 held-out 렌더를 비교한다.

[탈락점 복원 렌더 실험](docs/EXPERIMENT_LOG.md#2026-12-12--e-보정-후-탈락한-voxel-좌표-복원-렌더)은 E 통과점을 고정하고 탈락한 점의 보정 전 좌표가 후속 렌더에 기여하는지 비교한다.

[선택 이동 파일럿](docs/VOXEL_COVERAGE_EXPERIMENT.md#입력-렌더-오차를-이용한-선택-이동-파일럿)은 GPU 환경에서 `python -B -u experiments/sfm_ncsn/co3d_e2_render_selective_displacement.py`를 실행한다. 기본 결과는 `/tmp/ncsn-selective-displacement`에 저장한다.


[입력 전경 투영 coverage 학습](docs/VOXEL_COVERAGE_EXPERIMENT.md#입력-전경-투영-coverage-학습-비교)은 GPU 환경에서 `python -B -u experiments/sfm_ncsn/co3d_e2_image_coverage.py`로 실행한다.

### Toybus 426 뒷판 배치와 보정 비교

[저장한 좌표](docs/EXPERIMENT_LOG.md#2026-12-16--426-뒷판-재배치와-기존-ncsn-보정)로 GPU 터미널에서 같은 카메라를 렌더한다.

```bash
PYTHONPATH=/usr/lib/python3/dist-packages:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/python -B \
  experiments/sfm_ncsn/co3d_toybus_rear_render.py --layout-audit \
  --geometry runs/co3dv2_toybus_rear_layout_refinement_426 --output /tmp/toybus-426-rear-layout-render
```

### Toybus 426 화면 커버리지 파일럿 재구성

[CPU 산출물](runs/co3dv2_toybus_rear_coverage_426_reconstructed/comparison.csv)을 사용해 GPU 터미널에서 고정 3DGS와 같은 카메라를 렌더한다. GPU 출력은 새 임시 폴더에 저장한다. 결과표는 `layout_audit.csv`와 `observed_view_change.csv`다.

```bash
render_dir=$(mktemp -d /tmp/toybus-426-coverage-render.XXXXXX) && \
PYTHONPATH=/usr/lib/python3/dist-packages:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/python -B \
  experiments/sfm_ncsn/co3d_toybus_rear_render.py --layout-audit \
  --geometry runs/co3dv2_toybus_rear_coverage_426_reconstructed \
  --output "$render_dir/render" && \
  ls "$render_dir/render/"{completion.json,layout_audit.csv,observed_view_change.csv}
```

CPU 학습을 재현할 때는 새 출력 경로를 지정한다.

```bash
PYTHONPATH=/usr/lib/python3/dist-packages:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/python -B \
  experiments/sfm_ncsn/co3d_toybus_rear_coverage_train.py \
  --output /tmp/toybus-426-coverage-replay
```

### Toybus 426 차체색 비교

같은 A_layout 128점을 회색과 입력 6뷰에서 추출한 노란 차체색으로 렌더한다. GPU 터미널에서 프로젝트 루트로 이동한 후 실행한다.

```bash
color_dir=$(mktemp -d /tmp/toybus-426-color-render.XXXXXX) && \
PYTHONPATH=/usr/lib/python3/dist-packages:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/python -B \
  experiments/sfm_ncsn/co3d_toybus_rear_render.py --color-audit \
  --geometry runs/co3dv2_toybus_rear_coverage_426_reconstructed \
  --output "$color_dir/render" && \
  ls "$color_dir/render/"{completion.json,color_audit.csv,426_59617_115270_camera_panel.png}
```

### Toybus 426 노란 뒷판 유지와 옆면 보완

[CPU 후보](runs/co3dv2_toybus_side_completion_426/config.json)를 준비했다. 같은 6뷰 중 3뷰 이상에서 깊이가 일치하는 옆면 후보를 저장했다. GPU에서는 노란 뒷판을 넣은 기준 렌더의 입력 뷰 중 alpha가 0.50 미만인 곳에서만 최대 128점을 추가한다. 후보에 입힐 색은 해당 점을 지지하는 입력 영상의 RGB 중앙값이다.

```bash
side_dir=$(mktemp -d /tmp/toybus-426-side-render.XXXXXX) && \
PYTHONPATH=/usr/lib/python3/dist-packages:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/python -B \
  experiments/sfm_ncsn/co3d_toybus_side_completion.py render \
  --prepared runs/co3dv2_toybus_side_completion_426 \
  --output "$side_dir/render" && \
  ls "$side_dir/render/"{completion.json,heldout_views.png,input_views.png}
```

### Toybus 426 반대편 옆판 대칭 보완

[CPU 후보](runs/co3dv2_toybus_opposite_completion_426/config.json)는 보이는 옆판을 차체 중앙 기준으로 반사하고 입력 마스크와 충돌하는 위치를 제외해 만든 128점이다. 노란 뒷판 128점과 첫 옆면 보완 128점을 유지한 상태에서 GPU로 비교한다.

```bash
mirror_dir=$(mktemp -d /tmp/toybus-426-mirror-render.XXXXXX) && \
PYTHONPATH=/usr/lib/python3/dist-packages:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/python -B \
  experiments/sfm_ncsn/co3d_toybus_opposite_completion.py render \
  --prepared runs/co3dv2_toybus_opposite_completion_426 \
  --output "$mirror_dir/render" && \
  ls "$mirror_dir/render/"{completion.json,heldout_views.png,input_views.png}
```

### Toybus 426 반대편 커버리지 요인 비교

[CPU 비교 입력](runs/co3dv2_toybus_opposite_ablation_426/config.json)은 기존 초안과 대칭 배치 128점을 기준으로 배치 범위, 점 수, 가우시안 크기, 불투명도를 각각 바꾼다. GPU에서는 공통 카메라로 평가 및 입력 비교표와 패널을 작성한다.

```bash
ablation_dir=$(mktemp -d /tmp/toybus-426-ablation.XXXXXX) && \
PYTHONPATH=/usr/lib/python3/dist-packages:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/python -B \
  experiments/sfm_ncsn/co3d_toybus_opposite_ablation.py render \
  --prepared runs/co3dv2_toybus_opposite_ablation_426 \
  --output "$ablation_dir/render" && \
  ls "$ablation_dir/render/"{completion.json,heldout_views.png,heldout_views.csv,input_views.png}
```

### Toybus Validation 반대편 대칭 보완

426에서 사용한 좌우 반사를 나머지 Validation 객체에 적용해, 입력 차체 축과 관측 방향 조건을 통과한 차량만 렌더한다. 선택은 입력 6뷰에서 완료하며, 426의 수동 정렬 결과는 별도 참조로 둔다.

CPU 준비를 재현할 때는 새 임시 디렉터리를 사용한다.

```bash
validation_dir=$(mktemp -d /tmp/toybus-opposite-validation.XXXXXX) &&
PYTHONPATH=/usr/lib/python3/dist-packages:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/python -B \
  experiments/sfm_ncsn/co3d_toybus_opposite_validation.py prepare \
  --output "$validation_dir/prepared"
```

GPU 터미널에서 같은 준비 경로를 사용해 렌더한다.

```bash
validation_dir=/tmp/toybus-opposite-validation.tvorFU &&
validation_render=$(mktemp -d /tmp/toybus-opposite-render.XXXXXX) &&
PYTHONPATH=/usr/lib/python3/dist-packages:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/python -B \
  experiments/sfm_ncsn/co3d_toybus_opposite_validation.py render \
  --prepared "$validation_dir/prepared" --output "$validation_render/render" &&
cat "$validation_render/render/summary.csv"
```
