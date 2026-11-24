# CO3Dv2 toybus · 미학습 객체 전이

프로젝트 루트에서 다운로드부터 실행한다.

```bash
bash scripts/download_co3dv2_toybus.sh
```

공식 ZIP 3개를 `data/co3dv2/`에 저장한다. 공식 SHA-256을 검증한 ZIP은 건너뛰고, 중단된 다운로드는 `.part`에서 이어받는다. [공식 목록](https://github.com/facebookresearch/co3d/blob/main/co3d/links.json)

데이터 확보 후 다음 명령으로 CPU 준비를 실행한다.

```bash
export PYTHONPATH=/usr/lib/python3/dist-packages
python -B -u experiments/sfm_ncsn/co3d_toybus.py prepare
```

목표는 학습 16, 검증 4, 평가 8 시퀀스다. 공식 few-view dev의 시퀀스 역할을 사용하고 공식 학습 후보 일부를 별도 검증에 할당한다. 초기 검증 후보가 품질 기준을 통과하지 못하면, 이미 학습에 선택된 시퀀스를 제외하고 같은 순열의 뒤쪽부터 검증 후보를 보충한다. 선택·제외 목록은 `config.json`에 기록한다. 평가에는 사용자 지정 8뷰와 별도 홀드아웃을 쓰므로 공식 리더보드 프로토콜과는 결과를 따로 해석한다. 평가 시퀀스의 입력은 공급된 포즈, 입력 RGB와 전경 마스크다. 입력 8장으로 SIFT 초기점을 만들고 시퀀스 중심·척도·좌표계를 구한다. 렌더러와 COLMAP의 중심 투영을 일치시키기 위해 보정된 640×480 이미지로 변환한다. RGB는 지정 마스크 밖을 검정으로 합성한다.

GPU 단계는 사용자 CUDA 터미널에서 아래 명령으로 재현한다. 보관 실행에서 A/B 평가 48조건을 완료했다. [완료 감사](completion_audit.json)

```bash
export PYTHONPATH=/usr/lib/python3/dist-packages
python -B -u experiments/sfm_ncsn/co3d_toybus.py fit &&
python -B -u experiments/sfm_ncsn/co3d_toybus.py evaluate
```

`fit`은 학습 및 검증용 teacher 3DGS와 좌표 NCSN을 만든다. `evaluate`는 기존과 같은 1,000회, seed 0·1·2, λ=.25를 사용해 원본 SfM과 보정 초기화의 전경 PSNR·SSIM 및 전체 프레임 점수를 저장한다. 결과 이름은 `per_seed.csv`, `per_object.csv`, `per_view.csv`이다. [공식 메타데이터 형식](https://github.com/facebookresearch/co3d)

실물 CPU 준비는 완료됐다. [ZIP 체크섬](archive_verification.log) · [CPU 검증](prepare_audit.json). 학습 완료 포인터는 `models/ncsn/completed.json`, 평가 완료 포인터는 `evaluation/<시퀀스>/seed_<seed>/<A 또는 B>/completed.json`이다. 같은 설정에서 중단된 단계의 명령을 다시 실행하면 완료한 작업을 재사용한다.
