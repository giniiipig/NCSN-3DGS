# E1-3 재현

전체 분석은 CPU에서 실행된다. 같은 로컬 CO3D Toybus ZIP 3개와 E1-1/E1-2 저장 결과를 사용한다. 아래는 기존 산출물을 보존하는 새 출력 경로에서 재현하는 명령이다.

```bash
cd /home/20223154/NCSN_3DGS_RESEARCH_SPEC
set -o pipefail
PYTHONPATH=/usr/lib/python3/dist-packages OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/python -B -u \
  experiments/sfm_ncsn/co3d_visibility_analysis_exp1c.py \
  --output runs/co3dv2_toybus_visibility_exp1c_reproduction \
  2>&1 | tee runs/co3dv2_toybus_visibility_exp1c_reproduction_cpu.log
```

완료 로그와 출력의 `completion_audit.json`을 확인한다. 원본 실행 로그는 이 폴더의 `cpu_run.log`다. 각 객체의 `masks/`에 primary의 네 boolean 영역과 foreground, 세 threshold의 label map이 있다. `overlays/`에는 입력 및 평가 뷰의 시각화, `comparison/E1-1/`과 `comparison/E1-2/`에는 같은 카메라의 삽입 직후와 최종 비교 이미지가 있다. 각 실험 블록의 모델을 독립적으로 비교한다.

- 파랑은 visible, 주황은 unseen, 회색은 ambiguous, 보라색은 unassigned다.
- `camera_proxy` 점수는 전체 전경을 Near/Intermediate/Far 평가 시점으로 묶는다.
- 영역별 SSIM이 빈 칸이면 유효 내부 중심점 수가 부족하다. LPIPS 가중치 확인 결과는 `lpips_audit.json`에 있다.
- `*_common_views`는 세 threshold 모두에서 픽셀 최솟값을 만족하는 동일 평가 뷰의 민감도를 보여 준다.

[입력 뷰 검토](input_overlay_review.png) · [평가 뷰 검토](heldout_overlay_review.png) · [방법 및 결과](REPORT.md)

실행이 마스크 완성 뒤 중단되면 같은 명령에 해당 출력 경로와 `--resume`을 지정할 수 있다. 완료된 마스크와 객체별 점수 파일을 확인한 뒤 이어서 처리한다. 원 실행은 기하 단계 중 한 번 종료돼, 먼저 생성된 마스크의 SHA-256을 기하 실측 실행과 대조하고 완료된 동일 마스크를 재사용했다.
