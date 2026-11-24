# NCSN-Guided Gaussian Densification 파일럿 계획

Bonsai에서 동일 생성 후보에 사전학습 좌표 score를 한 번 적용했을 때, 중간점 그대로와 점별 동일 거리의 무작위 방향보다 37개 새 시점 렌더가 좋아지는지 확인한다. 초기 SfM 전체를 보정한 기존 실험과 개입 시점 및 대상이 다르다.

## 선행연구와 범위

- 원본 3DGS는 위치 gradient와 Gaussian 크기에 따라 clone/split하고 투명도 등으로 prune한다. 이 파일럿에서도 기본 처리를 유지한다. [3DGS 원 논문](https://arxiv.org/html/2308.04079) · [로컬 구현](../vendor/gaussian-splatting/scene/gaussian_model.py)
- FSGS의 proximity score는 평균 kNN 거리다. 그래프 에지 중간점으로 Gaussian을 늘리고 깊이 및 합성 뷰 제약도 사용한다. 중간점 생성에는 선례가 있으며, 파일럿은 생성 위치에 학습된 log-density gradient를 추가하는 효과만 측정한다. [FSGS 논문](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/05583.pdf) · [저자 구현 안내](https://zehaozhu.github.io/FSGS/)
- Luo와 Hu는 국소 점군 정보에서 score를 추정해 위치를 반복 갱신하며 upsampling 가능성을 보였다. 여기서는 국소 조건 없이 이미 학습된 동일 장면 좌표 모델을 사용한다. [Score-Based Point Cloud Denoising](https://arxiv.org/abs/2107.10981) · [공식 코드](https://github.com/luost26/score-denoise)
- 3DGS-MCMC는 학습 중 Gaussian covariance에 따른 노이즈와 저불투명 Gaussian 재배치를 사용한다. 이번 개입은 한 번의 결정론적 좌표 보정이다. [3DGS-MCMC](https://arxiv.org/html/2404.09591v3) · [공식 코드](https://github.com/ubc-vision/3dgs-mcmc)

## 비교와 통제

- 보관 Bonsai SfM 831점과 known-pose 8/37 분할을 재사용한다. 기본 densification 최초 호출과 기존 행 변화 관측 시점은 600회다. 총 1,000회 스케줄 안에서 600회 기본 densification과 optimizer 처리가 끝난 직후 공통 파일을 한 번 저장한다. A/B/C/D가 이 파일에서 601회부터 이어서 학습한다. A는 기존 3DGS 그대로 이어가고, B/C/D는 같은 후보를 한 번 추가한다.
- 공통 파일은 Gaussian, Adam, exposure 값과 optimizer, 누적 gradient·denom·radius, 카메라 순서와 큐, Python/NumPy/Torch CPU·CUDA RNG를 저장한다. A는 복원한 난수 상태로 기존 학습을 그대로 진행한다. B/C/D는 각 기본 densification 호출 직전에 동일 iteration의 A 시작 난수 상태를 재생한다. 분기 후 다른 수의 split 후보가 생길 수 있어 모든 Gaussian에 동일 난수가 일대일로 대응한다고 가정하지 않는다. 각 군의 601~1,000회 카메라 순서를 검증한다.
- 각 부모의 가장 가까운 다른 부모를 구해 무방향 에지를 중복 제거한다. 중간점에 기존 Gaussian 또는 채택된 중간점이 전체 부모 중앙 최근접 거리의 0.10배 이내에 있으면 제외한다. 짧은 국소 연결을 위해 부모 간 간격은 전체 부모 중앙 최근접 거리의 4배 이하로 제한한다. 입력 포즈의 두 frustum 이상에 들어가는 후보만 채택하고, 긴 에지 순으로 최대 256개까지 사용한다. 장면 bounds에는 보정 최대 길이만큼 여유를 둔다.
- B는 중간점, C는 결정론적으로 한 번 이동한 후보, D는 C의 실제 행별 XYZ 이동 길이를 맞춘 등방 무작위 방향이다. 같은 부모 행의 log-scale, quaternion, SH 색 및 opacity logit을 B/C/D가 모두 복사한다. 기존 Adam의 여섯 parameter group에 새 행을 붙이며 기존 모멘트와 누적값을 유지하고 새 행은 0으로 시작한다.
- 체크포인트는 정규화 XYZ y=(x−c)/s, log σ 및 영벡터 7개를 받아 ε를 예측한다. 정규화 score는 −ε/σ, 월드 score는 정규화 score/s다. C는 훈련된 최소 σ=0.02에서 기존 갱신의 drift 항 (h/2)·score를 한 번 적용한다. h는 기존 h/σ² 배율을 쓰고, 보관 초기화와 같은 0.25 강도로 보간해 월드 변위로 변환한다. 점별 이동은 부모 간 거리의 20%로 제한한다. frustum 또는 유한값 검증에서 실패한 행은 C/D 모두 중간점으로 환원한다. 중복률이 5%를 넘거나 유효 이동이 후보의 절반 미만이면 GPU 분기를 중단하고 기하 진단을 남긴다.
- 후보 부모 행 번호, XYZ와 속성, 공통 체크포인트와 해시, 점별 길이와 score, 최근접 거리와 중복률, 공간 커버리지의 근사치, 단계별 Gaussian 수 및 소요시간을 저장한다. GPU 첫 파일럿의 최종 37뷰 평균 PSNR·SSIM과 뷰별 차이를 기록하고 C−B/C−D 각각의 최상·최악 비교 이미지를 생성한다. Seed 0에서 C가 B/D보다 각각 +0.10 dB 이상이고 SSIM이 두 군 이상이면 seed 1·2를 반복할 근거로 본다. 이 기준은 파일럿 운영 기준이다.
- 1,000회에서 새 점에 주어지는 후속 최적화는 400회 렌더/역전파, 399회 optimizer 업데이트다. 2,000회 연장은 사후 37뷰 점수 최적화에 쓰지 않고, 후속 최적화 부족의 명시적 근거가 있을 때 별도 동일 예산 실험으로 설계한다.

동일 Bonsai 255뷰 teacher 학습 RGB와 37개 평가 RGB는 분리되어 있다. Teacher와 8뷰 실험 모두 전체 장면 COLMAP으로 등록된 포즈에 의존한다. 새 장면 전이 및 엄격한 8-view-only 재구성에 대한 결론은 이 파일럿으로 내릴 수 없다.
