# Toybus 후속 실험 1 · 원래 복셀 위의 NCSN 방향

## 비교 설정

CO3Dv2 toybus 개발 시퀀스 3개에서 기존 6뷰 SfM, 평가 이미지 58개와 보관 복셀 후보 128개를 그대로 사용했다. V는 복셀 후보 그대로, N은 V에 보관 조건부 NCSN의 위치 보정을 적용, D는 V에 N과 점별 이동 길이를 맞춘 무작위 방향을 적용한다. N/D는 같은 후보 행과 공통 기하 필터를 적용했다. A는 외부 후보 추가 없이 기본 3DGS를 계속 학습하는 기준이다.

CPU는 후보 seed 0·1·2를 평가했다. 원래 V 좌표의 배열 일치, 길이 오차 최대 2.28×10⁻¹⁵ 월드 단위, 동일 이동 행, 최소 점 간격을 확인했다. 유효 이동은 조건당 122–126개였다. 두 기하 지표는 저장 좌표와 사진측량 참조점의 쌍별 거리를 직접 계산해 재현했다. 독립 3D 표면 정답은 없다.

| 후보 | 미관측 참조점 recall | 추가점 precision | F-score |
|---|---:|---:|---:|
| V · 원래 복셀 | 5.858% | 37.760% | 24.122% |
| N · 복셀 + NCSN | 5.958% | 39.323% | 24.228% |
| D · 복셀 + 길이 일치 무작위 | 5.822% | 38.802% | 24.171% |

N은 V보다 recall +0.100%p, precision +1.563%p였고 D보다 각각 +0.136%p, +0.521%p였다. 미관측 recall은 V 대비 1/3 객체에서, 추가점 precision은 3/3 객체에서 올랐다. 평균 recall 증가는 한 객체의 향상에 좌우됐다. [객체·seed별 CPU 수치](E1_cpu/per_seed.csv) · [감사](E1_cpu/completion_audit.json)

## GPU 렌더 결과

GPU에서 seed 0의 최종 모델 12개를 평가했다. 각 객체의 새 공통 600회 체크포인트에서 A/V/N/D를 분기하고 입력, 초기 추가점 속성 및 기본 densification 일정을 맞춰 1,000회까지 학습했다. 객체별 58뷰 점수를 재집계하고 카메라 키, 최종 PLY와 렌더 파일 수를 확인했다.

| 비교군 | 평균 전경 PSNR (dB) | 평균 전경 SSIM |
|---|---:|---:|
| A · 기본 3DGS | 16.838 | 0.51402 |
| V · 원래 복셀 | 16.752 | 0.51008 |
| N · 복셀 + NCSN | 17.055 | 0.51578 |
| D · 복셀 + 길이 일치 무작위 | 17.081 | 0.51075 |

N은 V보다 세 객체 모두 PSNR과 SSIM이 높았다(평균 +0.303 dB, +0.00570). D 대비 PSNR은 평균 −0.026 dB이고 1/3 객체에서 높았으며, SSIM은 평균 +0.00502이고 3/3 객체에서 높았다. A 대비 PSNR은 평균 +0.217 dB이나 1/3 객체만 개선됐다. 렌더 기준에서 원래 복셀을 보정하는 이득은 관측됐고, 같은 거리의 무작위 대비 결과는 지표에 따라 달랐다. [GPU 감사](E1_gpu/completion_audit.json) · [학습 및 조건 사용 진단](E1_score_audit/REPORT.md)

```bash
cd /home/20223154/NCSN_3DGS_RESEARCH_SPEC
PYTHONPATH=/usr/lib/python3/dist-packages \
  /usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/python -B -u \
  experiments/sfm_ncsn/co3d_voxel_direction.py gpu \
  --output runs/co3dv2_toybus_followup_123/E1_gpu
```

2번 학습 데이터 확대와 3번 관측 근거 기반 후보 선택은 1번 결과를 먼저 보기로 해 보류했다. 데이터 확대의 사전 입력 확인은 중단 로그에 보존했다.
