# CPU 진단 재현

프로젝트 원본 디렉터리는 읽기 전용으로 사용했다. 새 출력 경로를 지정하면 보류 DSM, Kitchen 희소 DSM, teacher KDE의 방향 충돌, 보정 위치와 ray 성분, PNG PSNR, 보관 Guided gradient 재계산을 수행한다.

~~~sh
cd ncsn-diagnosis  # 프로젝트 루트에서 실행
PYTHONPATH=/usr/lib/python3/dist-packages \
  /usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/python -B \
  diagnose.py \
  .. \
  ./cpu-recheck
~~~

보고서의 실행 ID는 cpu-03이다. metrics.json에 집계값과 원래의 source validation 레코드 재현 결과가 있다. 각 NPZ 행은 원래 SfM 순서를 따르며 초기 XYZ·RGB, 각 방법의 보정 XYZ와 월드 변위, ray 벡터·평행 성분·수직 norm을 보존한다. 동일 체크포인트의 초기점 Score가 seed에 따라 달라지지 않는 Bonsai 희소 조건에서는 seed 0 NPZ에만 Score를 저장했다. Dense 파일에는 학습 뷰 관측이 없는 74점의 ray가 NaN으로 표시된다.
