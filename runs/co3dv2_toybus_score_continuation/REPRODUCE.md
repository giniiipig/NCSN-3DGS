# Toybus 조건부 NCSN 추가 학습

원래 15개 소스 시퀀스와 기존 모델, DSM 손실, σ 네 수준, 고정 학습률 0.001의 Adam을 사용한다. 보관 1,200 step 파일에는 모델 가중치만 있다. 원래 CPU 학습의 seed와 배치 추출 순서를 재현하고, 가중치 및 원래 손실 기록이 정확히 일치할 때 재현한 Adam 및 난수 상태를 이어 쓴다. 별도 스케줄러는 없다. 각 저장 파일에는 모델, Adam, 배치 난수 및 PyTorch 난수 상태가 들어 있다.

개발 객체 3개에서 기존 6뷰 조건, 참조점, 원래 복셀 128개, 후보 seed 0·1·2를 이용한다. 각 영역의 고정 노이즈 표본에서 좌표당 MSE와 같은 입력의 0 예측 MSE로 나눈 값을 기록한다. 조건 대조는 올바른 SfM, 다른 두 개발 객체의 SfM, 인코더 출력 벡터를 0으로 둔 경우다. 마지막 대조는 동일한 모델에서 조건 신호를 제거하는 조작이다. 별도 무조건 모델의 성능과는 구분한다.

GPU 후보 선정은 3,000/6,000/12,000 step 사이에서 개발 지표의 순위 합을 사용한다. 미관측 참조점 커버리지, 해당 참조점 근처에 놓인 신규 후보의 precision, 각 지표에서 올바른 조건이 두 조건 대조 중 더 좋은 쪽을 앞선 폭의 네 항목에 같은 비중을 준다. 동률은 짧은 학습을 선택한다. 독립 최종 평가 객체는 사용하지 않는다.

새 CPU 경로가 필요하면 실행 디렉터리를 한 번만 지정하고 단계별 출력은 그 아래에 작성한다.

```bash
cd /home/20223154/NCSN_3DGS_RESEARCH_SPEC
export PYTHONPATH=/usr/lib/python3/dist-packages
toybus_python=/usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/python
toybus_run=runs/co3dv2_toybus_score_continuation_reproduction
mkdir -p "$toybus_run"
"$toybus_python" -B -u experiments/sfm_ncsn/co3d_score_continue.py fit --output "$toybus_run/cpu"
"$toybus_python" -B -u experiments/sfm_ncsn/co3d_score_continue.py evaluate --output "$toybus_run/diagnostics"
"$toybus_python" -B -u experiments/sfm_ncsn/co3d_score_continue.py prepare --source "$toybus_run/diagnostics" --output "$toybus_run/gpu"
```

본 실행의 GPU 단계는 사용자 RTX A5000 터미널에서 아래 명령으로 실행한다. 기존 E1 GPU 실험의 객체별 600회 상태를 복원한다. 5군 모두 601–1,000회까지 학습하며 A의 외부 추가는 0개, 나머지 4군은 128개다. 전경 PSNR·SSIM은 객체별 홀드아웃 58뷰에서 계산한다.

```bash
cd /home/20223154/NCSN_3DGS_RESEARCH_SPEC
PYTHONPATH=/usr/lib/python3/dist-packages \
  /usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/python -B -u \
  experiments/sfm_ncsn/co3d_score_continue.py gpu \
  --output runs/co3dv2_toybus_score_continuation/gpu
```
