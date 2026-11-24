# 6뷰 toybus · 커버리지 가중 배치와 조건부 NCSN

기존 6뷰 개발 시퀀스 3개, 동일 128점 예산, 샘플링 seed 0·1·2를 사용한다. 앞선 파일럿에서 선택한 15개 공식 학습 시퀀스의 6뷰 SfM과 촬영 점군으로만 모델을 학습한다. 입력에 없던 개발용 참조 표면은 후보를 전부 저장한 뒤에 읽는다. 기존 위치 보정 실험의 8개 평가 객체는 사용하지 않는다.

| 군 | 배치 |
| --- | --- |
| V | 보관된 voxel 후보 128개 |
| C | 동일한 48³ voxel 밀도에 600회 모델의 최근접 Gaussian 중심 거리로 커버리지 가중치를 곱해 샘플링 |
| N | C의 후보를 조건부 NCSN으로 보정 |
| D | C의 같은 후보에서 N과 점별 이동 거리를 맞춘 무작위 방향 |

C의 가중치는 정규화한 최근접 중심 거리를 0.35에서 포화했다. 카메라 가시성과 Gaussian footprint를 별도 식으로 모델링하는 대신 기존 중심과의 거리를 coverage proxy로 썼다. 공통 위치 필터는 입력 실루엣과 국소 SfM 깊이, 관측점·후보 사이 최소 간격을 적용한다. N/D는 서로 실행 가능한 방향이 있는 점만 같이 움직이며, 모든 행의 길이가 일치하는지 확인한다.

N은 관측점 128개를 pointwise MLP와 max-pooling으로 인코딩하고, 조건부 noise prediction loss를 1,200 step 동안 CPU에서 학습했다. 기존 0-feature 체크포인트와 conditioning 구조가 달라 새로 학습한다. 추론은 정규 좌표 σ=0.12→0.06→0.03→0.015의 결정론적 감쇠 보정이며, 샘플마다 추가 무작위 노이즈를 넣지 않는다. 이동 상한은 정규 좌표 0.12다. 낮은 σ만 쓰는 군을 따로 평가하지 않아 스케줄만의 효과는 판단 범위 밖이다.

개발 시퀀스 3개 중 2개 이상에서 미관측 참조 recall이 개선되고 추가점 precision이 떨어지지 않는지 본다. C는 V와 비교하고 N은 C 및 D 모두와 비교한다. 기준을 통과하는 효과는 이후 별도 GPU 렌더 대조에서 검증할 수 있다. CPU의 표면 점수는 촬영 점군 기준이다.

## 재현

```bash
export PYTHONPATH=/usr/lib/python3/dist-packages
export OPENBLAS_NUM_THREADS=1
shape_python=/usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/python
"$shape_python" -B -u experiments/sfm_ncsn/co3d_shape_prior_score.py \
  --output runs/co3dv2_toybus_shape_score_cpu_reproduce
```
