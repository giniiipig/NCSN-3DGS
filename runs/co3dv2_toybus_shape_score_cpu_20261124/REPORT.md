# toybus 6뷰 · 커버리지 가중 voxel과 조건부 NCSN 결과

학습 시퀀스 15개, 개발 검증 시퀀스 3개, 후보 샘플링 seed 0·1·2, 조건당 추가점 128개로 비교했다. 조건부 NCSN은 관측 6뷰 SfM 포인트를 인코딩하며 1,200-step DSM을 CPU에서 새로 학습했다. 기존 0-feature 모델의 체크포인트는 구조가 달라 사용하지 않았다. 상세 설정과 판정 기준은 프로토콜에 있다. [프로토콜](PROTOCOL.md)

| 위치 제안 | 미관측 참조 recall ↑ | 추가점 precision ↑ | 전체 F-score ↑ |
| --- | ---: | ---: | ---: |
| V · 기존 voxel | **5.86%** | **37.76%** | **24.12%** |
| C · 커버리지 가중 voxel | 5.57% | 31.77% | 23.15% |
| N · C + 조건부 NCSN | 5.66% | 33.25% | 23.32% |
| D · C + 이동 거리 일치 무작위 | 5.53% | 31.42% | 23.25% |

C−V 평균은 recall −0.29%p와 precision −5.99%p였다. 단순 거리 가중치는 더 먼 점을 우선하지만, 기존 중심에서 먼 위치가 유용한 표면임을 보장하지 않는다. 이번 설정에서 표면 precision은 세 객체 모두 낮아졌다.

N은 C에 비해 recall +0.095%p, precision +1.48%p였다. D 대비 recall +0.133%p, precision +1.82%p였고, 두 기준을 모두 이긴 개발 객체는 2/3개였다. 기존 voxel V 대비 평균은 recall −0.196%p, precision −4.51%p다. 학습한 방향은 가중 voxel을 일부 회복했으며, 전체 파이프라인이 기존 voxel보다 낫다는 증거는 얻지 못했다. 기존 voxel에 NCSN을 직접 적용하는 대조와 고정 저노이즈 스케줄 대조는 이 실험에 없다.

36조건의 좌표 예산·분할·해시·최소 간격을 재확인했다. 독립 거리 행렬로 미관측 recall과 추가점 precision을 다시 계산했다. N/D는 객체·seed당 124–127개가 실제로 움직였으며, 원래 후보 대비 점별 이동 길이의 최대 차이는 정규 좌표 `6.94e-16`이었다. 실측은 촬영 참조 표면과의 일치도이며 최종 렌더 품질은 GPU에서 확인한다. [검증](completion_audit.json) · [조건별](per_seed.csv) · [객체별](results.json)

## GPU 후속 실행

검증용 시퀀스 3개 × seed 0 × A/V/C/N/D의 15조건을 준비했다. A는 점 추가가 없는 원본이다. 각 시퀀스에서 새 600회 공통 상태로부터 같은 예산으로 1,000회까지 최적화한다. 가중치 계산에는 앞선 실험에서 입력 6뷰만으로 만든 보관 600회 Gaussian 중심을 사용했다. GPU 단계의 카메라와 초기점은 씬 로더로 검사했다. CUDA 실측은 사용자 GPU 터미널에서 진행한다. [GPU 설정](../co3dv2_toybus_shape_score_gpu_20261124/config.json)

```bash
cd /home/20223154/NCSN_3DGS_RESEARCH_SPEC
nvidia-smi -L &&
PYTHONPATH=/usr/lib/python3/dist-packages \
/usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/python -B -u \
  experiments/sfm_ncsn/co3d_shape_score_render.py gpu \
  --output runs/co3dv2_toybus_shape_score_gpu_20261124
```
