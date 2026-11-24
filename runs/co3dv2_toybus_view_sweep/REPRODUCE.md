# Toybus GPU 학습 뷰·step 비교 재현

기존 실행은 완료했다. 새로 재현할 때는 GPU 터미널에서 다른 출력 경로를 사용한다. 학습 입력은 기존에 검사한 공통 105개 시퀀스의 6·12·24뷰 SfM이다. 세 모델은 각각 GPU에서 처음부터 6,000 step까지 학습하고, 1,200/2,400/3,600/6,000 step에 모델과 Adam·난수 상태를 저장한다. 모든 모델의 후보 진단과 3DGS 최적화는 개발 객체의 같은 6뷰를 사용한다. 새 시점 점수는 같은 홀드아웃 58뷰에서 계산한다.

```bash
cd /home/20223154/NCSN_3DGS_RESEARCH_SPEC
export PYTHONPATH=/usr/lib/python3/dist-packages
toybus_python=/usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/python
toybus_runner=experiments/sfm_ncsn/co3d_toybus_view_sweep.py
toybus_output=runs/co3dv2_toybus_view_sweep_reproduction
"$toybus_python" -B -u "$toybus_runner" fit --output "$toybus_output" &&
"$toybus_python" -B -u "$toybus_runner" render --output "$toybus_output"
```

저장된 체크포인트로 렌더만 재개할 때는 동일 경로에 `render`를 실행한다. 특정 시점만 렌더할 때는 `--step 3600`처럼 지정한다. 3,600 step 경로의 문자열이 카메라 분할을 바꿨던 문제는 명시적 분할을 우선하도록 수정했고, 실제 GPU 실행에서 3,600/6,000 step을 완료했다. [원래 실행 보고서](REPORT.md) · [CPU 분할 검증](render_resume_preflight.log)

비교 결과는 `checkpoint_comparison.csv`와 `render_comparison.csv`에 저장한다. 보관한 실행의 [요약표](summary.csv)와 [완료 감사](completion_audit.json)는 실측 자료다.
