# CO3Dv2 toybus 6뷰 형상 prior 파일럿 결과

6뷰에서 SIFT를 다시 실행했다. 원래 학습 후보 16개 중 15개에서 형상 prior를 구성했고, 기존 학습 후보에서 분리해 둔 검증 시퀀스 4개 중 3개에서 평가했다. 학습 후보 한 개와 검증 후보 한 개는 6뷰 입력 품질 기준에 미달했다. 기존 A/B 실험의 평가 시퀀스 8개는 이번 파일럿에 사용하지 않았다.

## CPU 기하 결과

개발 검증 시퀀스 3개 × 후보 샘플링 seed 3개 평균. 세 추가군은 모든 경우 정확히 128점을 추가했다.

| 군 | 미관측 참조 recall ↑ | 추가점 precision ↑ | 전체 F-score ↑ | Chamfer L1 ↓ |
| --- | ---: | ---: | ---: | ---: |
| A · 기존 SfM | 2.86% | — | 20.50% | 0.5483 |
| R · 무작위 | 3.99% | 15.97% | 20.80% | 0.6709 |
| V · Voxel prior | 5.86% | 37.76% | 24.12% | 0.3964 |
| T · 관측 조건부 템플릿 | 4.36% | 41.75% | 23.66% | 0.4565 |

미관측 참조 recall은 입력 6뷰에서 직접 닿기 어려운 것으로 분류한 사진측량 참조 표본 중, 기존점과 추가점의 합집합이 허용 거리 안에서 덮은 비율이다. 추가점 precision은 새로 제안한 점 중 전체 사진측량 참조에 허용 거리 안으로 들어온 비율이다. 허용 거리 0.08 및 Chamfer L1은 입력 SfM 정규 좌표의 단위다.

- Voxel prior는 무작위보다 미관측 recall이 **+1.87%p**, 추가점 precision이 **+21.79%p**였다. 세 시퀀스에서 두 지표가 모두 올랐다. 미관측 recall의 객체별 차이는 +0.51, +4.24, +0.87%p였다.
- 템플릿은 무작위보다 추가점 precision이 **+25.78%p**, 미관측 recall이 **+0.37%p**였다. 미관측 recall은 세 시퀀스 중 두 곳에서 높았다. Voxel보다 추가점 precision이 높고 미관측 recall은 낮았다. 고정 템플릿 대조가 없으므로 이 결과에서 conditioning의 효과만 따로 추출할 수 없다.
- V와 T 모두 사전 CPU 기준을 통과했다. 미관측 recall의 절대값은 가장 좋은 방법도 5.86%였다. 기하 결과는 사진측량 표본에 한정된다. 후속 3DGS 렌더 측정은 아래에 있다.

모든 후보의 정확한 점 수와 기존점·추가점 사이 최소 거리, 각 뷰 분리, 코드 해시를 확인했다. 저장한 좌표에서 KD-tree 대신 직접 거리 행렬을 계산해 27개 추가 조건의 미관측 recall 및 추가점 precision을 재현했다. CPU 실행 시간은 105.14초였다. 이 환경의 SciPy–NumPy 버전 경고는 두 계산 모두에서 관측됐고 대상 지표의 교차 계산은 일치했다. [실험 설정](config.json) · [seed별 표](per_seed.csv) · [대비 및 판정](results.json)

## GPU 렌더 준비 및 실행

같은 3개 시퀀스의 6뷰 씬을 실제 Graphdeco 로더로 읽어 카메라·초기점·RGB를 확인했다. GPU에서는 seed 0의 후보 128개를 사용한다. 600회 native 처리 직후의 공통 상태를 저장하고 A/R/V/T를 분기해 1,000회까지 이어간다. 추가군의 SH 초기색·scale·회전·opacity는 동일하며 신규 행 opacity는 0.05다. 분기 시점과 최종 렌더의 전경 PSNR·SSIM, 원래 추가 행 생존 수, 소요 시간을 기록한다.

준비 및 보관 체크포인트를 사용한 속성 배열 검증을 완료했다. 사용자 RTX A5000에서 렌더 12조건을 실행했다. 아래 명령은 같은 설정을 재현한다.

```bash
cd /home/20223154/NCSN_3DGS_RESEARCH_SPEC
export PYTHONPATH=/usr/lib/python3/dist-packages
shape_python=/usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/python

nvidia-smi -L &&
"$shape_python" -B -u experiments/sfm_ncsn/co3d_shape_prior_render.py gpu \
  --output runs/co3dv2_toybus_shape_prior_gpu_20261124
```

최종 전경 지표는 `runs/co3dv2_toybus_shape_prior_gpu_20261124/per_object.csv`에 저장된다. 같은 명령으로 완료한 시퀀스의 포크 결과를 재사용한다. [CPU 프로토콜](PROTOCOL.md) · [GPU 입력](../co3dv2_toybus_shape_prior_gpu_20261124/config.json)

## GPU 렌더 결과 · seed 0

| 군 | 전경 PSNR (dB) | 전경 SSIM | A 대비 PSNR (dB) |
| --- | ---: | ---: | ---: |
| 공통 600회 | 13.1305 | 0.39897 | — |
| A · 추가 없음 | 16.6837 | 0.51646 | — |
| R · 무작위 | 16.9015 | 0.51100 | +0.2177 |
| V · Voxel prior | 17.0106 | 0.50869 | +0.3268 |
| T · 템플릿 | 16.9082 | 0.50619 | +0.2245 |

동일한 재최적화 예산에서 V는 A보다 3/3개 객체의 PSNR이 높았고, 같은 수의 점을 추가한 R보다 평균 +0.1091 dB, 2/3개 객체에서 높았다. V−R의 평균 SSIM은 −0.00231이었다. T−R의 평균 PSNR 차이는 +0.0068 dB였다. 기준선 A 자체도 600회 이후 계속 최적화하면서 +3.5532 dB를 얻었다. 추가점의 위치 효과를 해석할 때는 재최적화 예산을 맞춘 V−R과 T−R을 사용한다.

원래 추가한 128행 가운데 최종 prune 후 남은 수는 객체 순서대로 R 99/87/56, V 97/32/54, T 107/47/49개였다. 시퀀스 완료 포인터 3개, 12개 최종 체크포인트, 공통 체크포인트 및 제안 파일 해시, 뷰별 평균을 검증했고 600회 및 1,000회 렌더 45장을 재채점했다. 이 결과는 개발 시퀀스 3개, seed 0의 홀드아웃 전경 렌더에 한정된다. Voxel의 PSNR 이득은 관측됐고 SSIM 개선과 실제 후면 기하의 정확도는 입증되지 않았다. [객체별 결과](../co3dv2_toybus_shape_prior_gpu_20261124/per_object.csv) · [완료 감사](../co3dv2_toybus_shape_prior_gpu_20261124/completion_audit.json)
