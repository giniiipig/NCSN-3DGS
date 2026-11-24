# CO3Dv2 toybus 6뷰 형상 prior CPU 파일럿

실험 ID `co3dv2_toybus_shape_prior_cpu_20261124`. 기존 실험의 학습 후보 16개를 source로, 검증 후보 4개 중 입력 품질을 통과한 순서의 첫 3개를 개발 평가에 사용한다. 기존 평가 8개는 봉인한다. 시퀀스 ID 분리는 검사하며 실물·상품 디자인 단위 중복 검사는 진행 범위에 포함되지 않았다.

1. 시간순으로 고른 제한된 구간의 RGB·포즈 6장으로 known-pose SIFT를 새로 삼각측량한다. 카메라 광축의 최대 쌍별 각도 12–115°, 전경 점 32개 이상을 공통 기준으로 삼는다. 첫 적격 클립을 채택한다.
2. 입력에서 추정한 정규 좌표에 source PLY를 변환한다. 카메라 up과 첫 입력 카메라 방향을 쓰며, 좌표계의 축은 버스의 의미상 앞·뒤 방향을 보장하지 않는다. source PLY는 12개 뷰 전경 마스크로 정제하고 공간 표집한다.
3. A는 6뷰 SfM을 그대로 사용한다. R은 입력 기반 동일 경계 내 균일 샘플, V는 source 표본으로 구성한 48³ voxel 밀도, T는 입력 SfM에서 source까지의 중앙 최근접 거리를 최소화하는 템플릿 및 제한된 평행 이동이다. 제안은 군당 8,192개다. 입력 실루엣과 국소 SfM 깊이, 기존점·후보 사이 최소 간격을 똑같이 적용하고, seed 0·1·2 각각 128점을 목표로 한다.
4. 목표 시퀀스의 촬영 점군은 후보 파일을 저장한 뒤 처음 읽는다. 추가 Gaussian의 후보 좌표를 참조 표면에 대해 채점한다. PLY의 z-buffer에 대한 입력 뷰 가림 및 화면 범위로 미관측 참조를 근사하고 불확실한 참조를 별도 계수한다. 허용 거리 0.08은 각 객체의 입력 SfM 정규 좌표 단위다.
5. 미관측 참조가 64점 이상이고 세 추가군 모두 128점을 채운 경우를 비교한다. V 또는 T가 R 대비 미관측 참조 recall을 높이고 추가점 precision을 낮추지 않는 검증 시퀀스가 2개 이상이면 해당 군의 렌더 파일럿을 검토한다. 3 seeds는 후보 샘플링 반복이다. 복원 모델 최적화나 물체 단위 독립 반복을 뜻하지 않는다.

사진측량 점군에서 관측 가능한 참조와의 기하 일치도를 측정한다. 실제 뒷면 전체의 표면 정확도와 PSNR은 이 CPU 단계의 측정 범위 밖이다.

## 재현

프로젝트 루트에서 새 출력 경로를 지정한다.

```bash
export PYTHONPATH=/usr/lib/python3/dist-packages
export OPENBLAS_NUM_THREADS=1
shape_python=/usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/python
"$shape_python" -B -u experiments/sfm_ncsn/co3d_shape_prior_pilot.py \
  --output runs/co3dv2_toybus_shape_prior_cpu_reproduce
```

`config.json`에 입력 후보·선택 프레임·좌표 변환을 저장한다. `per_seed.csv` 및 `results.json`에 지표와 통과 여부를 저장한다. 실제 후보 좌표와 평가 참조의 가시성 배열은 객체별 NPZ에 있다.
