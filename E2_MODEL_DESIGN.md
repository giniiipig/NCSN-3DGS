# E2 · Conditional NCSN for Sparse-view Gaussian Point Generation

설계 및 로컬 데이터 감사 · 2026-11-25 · 사용자 검토 대기

## 1. 판단과 검증 범위

E2에서는 별도의 가우시안 노이즈에서 **신규 XYZ 128개**를 생성하는 최소 조건부 모델을 설계한다. 입력 SfM의 위치와 기존 Gaussian 파라미터에는 NCSN을 적용하지 않는다. 이 문서의 E2는 Toybus 후속 연구 단계이며, 원 연구 명세에서 카메라 방향 비등방성 비교군에 부여한 E2 식별자는 그대로 유지한다. 이번 Toybus 파일럿은 등방성 DSM으로 조건화와 직접 생성의 타당성을 검증한다. [기존 연구 명세](NCSN_3DGS_RESEARCH_SPEC.md)

| 앞선 관측 | E2에 적용할 해석 |
|---|---|
| E1-1에서 Oracle 위치 삽입 +0.734 dB, RGB 추가 −0.049 dB, 보호 −0.024 dB | 위치와 점 수의 합산 변화가 관측됐다. E2의 생성 타깃은 XYZ이고 RGB는 조건 또는 후속 초기화에만 사용한다. |
| E1-2에서 Oracle−Random +0.241 dB, A/A의 객체별 절대 차이 0.219–0.463 dB | Oracle의 평균 차이는 재현성 변동과 객체 집중을 고려해야 한다. E2는 Random·Voxel·Unconditional을 같은 예산으로 비교한다. |
| E1-3에서 저장 렌더 4,872장과 최종 모델·계보 30조건 검증. Unseen 유효 뷰 0/5/8, 품질 통과 객체 1개, 세 임계값 공통 뷰 1장 | 이전 가시성 평가로는 미관측 위치나 색 생성의 가치를 결정하기 어렵다. 제한된 표본의 Oracle−Random은 +0.167/−0.327 dB, Far 전경은 −0.027/+0.026 dB, RGB 평균은 +0.005 dB였다. E2의 부족 영역은 SfM 지원 거리로 정의한다. |

- **H1**은 소스 Toybus 참조에서 학습한 범주 모델이 무작위보다 참조에 가까우면서 넓게 퍼진 점을 생성할 수 있는지 평가한다.
- **H2**는 6뷰의 점·색·관측 및 카메라 조건이 동일 구조의 Unconditional 모델과 기존 Voxel prior보다 입력 객체의 부족 영역 보완에 도움이 되는지 평가한다.
- **H3**는 생성점을 삽입했을 때 렌더링 품질이 개선되는지에 관한 E3의 가설이다. E2의 전경 PSNR·SSIM과 렌더 품질은 측정 대상 밖이다.

직접 생성의 이득은 아직 미측정이다. 사용자 검토를 마친 뒤 구현과 학습을 시작한다. [E1-1 보고서](runs/co3dv2_toybus_oracle_xyzrgb_exp1/REPORT.md) · [E1-2 결과](runs/co3dv2_toybus_oracle_placement_exp1b/INTERPRETATION.md) · [E1-3 보고서](runs/co3dv2_toybus_visibility_exp1c/REPORT.md) · [E1-3 해석](runs/co3dv2_toybus_visibility_exp1c/INTERPRETATION.md)

## 2. 로컬 데이터 감사 및 구성

### 확인된 데이터

| 항목 | 로컬 확인 결과 |
|---|---|
| 기존 공통 소스 | 고유 객체 105개(기존 15, 추가 90). 매니페스트 순서와 NPZ 행 대응, GPU sweep에 기록된 두 파일 SHA-256, shape·dtype·유한값 검사를 통과했다. 106번째 준비 후보는 기존 중첩 실험에서 제외됐다. |
| 보관 학습 배열 | `observed[105,3,128,3]` 및 `clean[105,4096,3]`, 둘 다 float32. 관측 축의 세 목록은 각각 6/12/24뷰다. 객체마다 검증된 6뷰 조합은 현재 한 개다. 6뷰에서 128행 중 고유 좌표는 31–128개, 중앙값 124개다. |
| 원래 SfM과 참조 | 6뷰 전경 SfM 33–979개, 중앙값 232개. 22개 객체는 128점 미만이다. 참조 필터 통과 후 보관 추출 전 점 수 4,877–12,288개, 중앙값 12,288개다. 학습 NPZ의 참조는 그중 4,096행이다. |
| 원본 RGB·마스크·포즈 | 기존 Toybus ZIP 3개에 105개 모두 원본 PLY가 있다. RGB·마스크·카메라가 함께 있는 등록 프레임은 객체당 129–202개, 중앙값 202개다. 세 관측 목록이 중첩되며 각 목록의 이미지 이름이 소스 archive metadata에 존재함을 확인했다. |
| RGB와 관측 track 보관 | 105개 학습 NPZ에는 XYZ 두 배열만 있다. 6/12/24뷰 목록, 카메라 기반 정규화 및 점 수는 매니페스트에 있다. 점별 RGB·매칭 ID·실제 keypoint 픽셀·reprojection error는 본 NPZ에 없다. |
| 보류 평가 객체 | 기존 transfer의 8개 객체에 RGB, 카메라, foreground mask와 원본 참조 PLY가 있다. 기존 `sfm.npz`에는 8뷰 XYZ·RGB 및 R/T/focal이 있고 관측 행은 없다. 기존 8뷰 목록에서 고른 신규 6뷰 파일과 마스크가 모두 있으며, 옛 홀드아웃과 겹치지 않음을 확인했다. 6뷰 XYZ 자체는 아직 재구축하지 않았다. |

[105개 매니페스트](runs/co3dv2_toybus_nested_views_1200/data/data.json) · [보관 배열](runs/co3dv2_toybus_nested_views_1200/data/training_arrays.npz) · [해시 기준](runs/co3dv2_toybus_view_sweep/config.json) · [보류 평가 매니페스트](runs/co3dv2_toybus_transfer/config.json)

### CPU 표본 재현과 다양한 6뷰의 비용

제안 Train에서 기존 6뷰 SfM 점 수 순으로 최소·중앙·최대 객체를 골라 원본을 임시 디렉터리에 복원하고 기존 known-pose SIFT 및 foreground 필터를 적용했다. 원래 6뷰의 전체 점 수 33/215/979개와 RGB 행, 두 뷰의 매칭 ID를 확인했다. 역사적 규칙으로 다시 128행을 뽑아 canonical XYZ를 비교한 최대 절대 차이는 1.78×10⁻⁷이었다. 프레임 준비를 포함한 기존 6뷰 재구성은 표본당 0.79–1.01초였다. 이 검사는 SIFT와 포즈를 사용했으며 GPU 계산을 포함하지 않는다.

| 조합 | 구성과 실제 검증 |
|---|---|
| 기존 6뷰 | 역사적 anchor clip 고정. 105/105가 이전 실행에서 유효했고, 이번 CPU 표본 3/3에서 재현됐다. 여섯 카메라 광축 간 최대 각도 중앙값 41.75°. |
| 분산 6뷰 후보 | 기존처럼 최대 64장 균등 프레임을 만든 뒤, 카메라 광축 최소 분리각을 최대화하는 greedy 선택. 메타데이터에서 105/105가 anchor와 다르고 최대 각도 중앙값 97.31°. 표본 3개 중 2개가 전경 SfM 43/1,398점을 확보했다. |
| 부분 구간 6뷰 후보 | 시간순 최대 64장의 가운데 1/3 구간 안에서 같은 광축 선택. 105/105가 anchor와 다르고 최대 각도 중앙값 77.16°. 표본 3개 중 2개가 48/966점을 확보했다. 특정 방향의 관측 부족을 판별할 때는 전체 사용 가능 광축에 대한 최근접 입력 각도와 선택된 구간을 함께 기록한다. 실제 표면 가시성은 별도다. |

두 대체 후보의 실패는 한 저밀도 객체에서 같은 프레임의 전경이 64픽셀 미만이었기 때문이다. 조합이 존재하거나 포즈가 넓게 분포한다는 이유만으로 SfM 품질을 가정할 수 없다. 첫 파일럿은 **보관 anchor 한 조합**을 사용하고, 다른 조합의 파일럿 확대는 전체 유효율 및 구축 비용을 확인한 뒤 별도로 검토한다. 서로 다른 6뷰 조합이 구현되더라도 같은 객체의 한 분할 안에 둔다.

기존 매처는 각 보존 점에 실제 SIFT 매칭 endpoint 두 개 `(view_a,keypoint_a,view_b,keypoint_b)`를 붙인다. 3뷰 이상을 연결해 최적화한 COLMAP track을 구성하지 않는다. 현재 helper는 픽셀 배열을 내부 변수로 보유하므로 후속 구현에서 두 endpoint의 원래 픽셀과 keypoint ID, 재투영 오차를 opt-in 방식으로 저장한다. 기본 동작과 반환값은 기존 호출자에게 그대로 둔다. 픽셀을 보관하지 못한 기존 자료에는 관측 진리값을 채워 넣지 않는다. 카메라 내 투영 가능성과 실제 endpoint 관측을 다른 배열로 저장한다. [매칭·삼각측량](scripts/run_bonsai_teacher_comparison.py) · [XYZ 및 RGB 추출](scripts/run_bonsai_sparse_colmap.py)

### 분리 확정안

- **Train 95개, 내부 Validation 10개.** 기존 105개 ID를 `sha256("toybus-e2-val-v1:" + sequence_id)`의 16진수 오름차순으로 정렬해 앞의 10개를 검증으로 고정한다. 나머지 95개만 DSM 학습과 Voxel grid 구성, σ 통계 산출에 쓴다. 기존 105개 정보로 사전학습한 가중치는 재사용하지 않는다. 10개는 이 E2 모델에서 학습이 제외되는 내부 검증이며, 역사적으로 처음 보는 객체라는 주장은 하지 않는다.
- **외부 개발 진단 3개.** `407_55021_106540`, `426_59654_115487`, `77_7953_16424`. E1에서 반복 사용한 객체이므로 별도 점검용이다. 이외 transfer validation 객체도 Train/Test에 포함하지 않는다.
- **잠금 Test 8개.** 기존 transfer 평가 객체 ID를 재사용한다. 현 E2 학습·설정 선택에서는 봉인한다. 이전 8뷰 refinement 실험에서 사용한 객체이므로 프로젝트 전체에서 처음 보는 데이터는 아니다. 이번 감사는 테스트의 파일·메타데이터와 옛 NPZ 스키마만 확인했다. 새 테스트 지표와 참조 기하는 평가 설정 동결 후에만 계산한다. 공식 CO3D val/test의 객체 ID 집합은 모두 같은 27개이며, 이 8개는 그 안에 있다.

| 검증 객체 10개 | 잠금 평가 객체 8개 |
|---|---|
| 420_58322_112886, 406_54420_105669, 614_98401_197605, 426_59617_115270, 121_14149_27577 | 534_77451_149928, 616_99323_199114, 422_58634_113509, 353_37445_70480 |
| 416_57423_111044, 385_45791_91517, 606_94821_190480, 111_13154_25988, 385_45436_90873 | 604_94281_189586, 472_66734_131065, 121_14153_28986, 463_65507_128133 |

평가 6뷰는 기존 8개 `sparse_input`에서 0-based index [0, 1, 2, 4, 5, 7]을 선택한다. 같은 여섯 원본 이미지에서 새로 SIFT를 실행한다. 실패한 객체는 그대로 기록하며 독립 test의 어떤 파일럿 결과도 후보 선택, 초기화, 하이퍼파라미터 결정에 사용하지 않는다. [이전 평가 분할](runs/co3dv2_toybus_transfer/config.json)

## 3. 좌표계와 생성 타깃

기존 `Frame` 및 `frame_from_input()`을 사용한다. 전체 6뷰 SfM의 좌표별 중앙값 $m$, 그 중심으로부터 거리의 중앙값 $s$, 입력 카메라 up과 첫 정렬 카메라 방향으로 구성한 직교축 $A$를 저장한다. 열벡터 기준으로 $x'=A(x-m)/s$, 복원은 $x=m+sA^\top x'$이다. 캔버스 640×480의 반픽셀 중심 규약을 유지한다. 원 카메라가 $x_c=R x+t$이면 정규화 장면에서는 $R'=RA^\top$, $t'=(Rm+t)/s$를 써 같은 픽셀을 재현한다. 정규화 카메라 중심은 $A(o-m)/s$, ray 방향은 $A d$다.

조건점 개수 제한이나 마스킹을 하기 전에 전체 SfM으로 이 변환을 확정한다. 참조도 동일 변환으로만 정규화한다. 기존 4,096점의 canonical 배열을 재사용하는 경우 저장된 역사적 프레임으로 world를 복원한 뒤 해당 6뷰의 프레임을 적용한다. 추론에서 참조 파일을 읽지 못하게 하고, 모델·범위·후처리 확정과 생성 NPZ 저장 이후 별도 평가기가 참조를 읽는다. CO3D 포즈는 전체 관측으로 등록된 known-pose 조건이며 6장만으로 포즈를 추정한 결과는 아니다. 학습·평가 ID를 나누어도 그 정보 의존성은 남는다. [좌표 변환 구현](experiments/sfm_ncsn/final_transfer.py) · [투영 구현](ncsn/geometry.py)

| 타깃 | 설계 결론 |
|---|---|
| A · 전체 참조점 | 형상 범위를 넓게 학습할 수 있다. 입력점 주변이 이미 표현되어 있어 점 증가 예산을 중복에 소비할 수 있다. 타깃 진단 또는 추후 대안으로만 기록한다. |
| B · SfM 지원 부족 참조점 | 첫 파일럿에 채택한다. 전체 SfM 집합 $C_{\mathrm{full}}$에 대해 $d(x,C_{\mathrm{full}})=\min_{c\in C_{\mathrm{full}}}\lVert x-c\rVert_2$를 계산하고 $d\ge .12$인 참조 행을 남긴다. 너비 .045의 voxel에서 행 하나를 고른 뒤 균등하게 비복원으로 점 128개를 뽑는다. 객체를 균등 샘플링하고 다른 6뷰가 추가되면 객체 안에서 조건을 균등 샘플링한다. |

Train 95개의 **보관 128행을 대신 사용한 진단**에서 $d\ge .12$ 후보 최소/중앙/최대는 2,347/3,476/4,075개이고 .045 voxel 중복 제거 뒤 1,462/3,045/3,998개였다. 완전한 SfM 밀도보다 희소한 조건점으로 잰 값이므로 실제 타깃 수의 상향 편향 가능성이 있다. 전체 SfM을 재구축한 객체 3개에서는 voxel 중복 제거 전 4,075/3,989/1,442개를 확인했다. 재구축 뒤 95개 전체의 통계를 다시 계산하고, 어느 객체든 voxel 후 128개 미만이면 후보 복제 없이 데이터 실패로 남긴다. 임계값을 임의로 완화하지 않고 사용자와 타깃을 재검토한다. 이전 box로 B 타깃을 자르면 proxy에서 보존율이 최저 49.2%까지 내려가므로 학습 참조를 그 box로 자르지 않는다.

참조는 12뷰 전경 확인과 유한점·voxel 정리를 적용한 사진측량 자료다. 기준 .12는 카메라 가림을 의미하지 않는다. 참조 표면의 비균일한 밀도와 오차, 덜 촬영된 구조, 경계의 이상점이 학습에 전달될 수 있다. 생성 시점의 불확실성으로 해석할 수 있도록 결측을 채우지 않고 원인과 유효율을 기록한다.

## 4. 파이프라인과 텐서 설계

```mermaid
flowchart LR
    I["6 RGB + 입력 마스크 + known pose"] --> S["SIFT 대응 · sparse XYZ/RGB · 관측 행"]
    S --> N["입력만으로 frame · padded condition"]
    R["Train 참조 XYZ"] --> T["동일 frame · SfM 지원 부족 타깃"]
    S --> T
    T --> Q["128 clean XYZ + 등방성 noise"]
    Z["추론용 독립 Gaussian noise"] --> Y["128 noisy XYZ"]
    Q --> Y
    N --> L["카메라·관측 인코딩 + sparse kNN"]
    Y --> L
    L --> F["query 융합 + 생성점 mean/max pool"]
    F --> H["표준화 noise 예측"]
    H --> A["추론 ALD · 128 신규 XYZ 저장"]
    A --> M["동결 후 독립 기하 평가"]
    E["평가 참조 XYZ"] --> M
```

파일럿은 $B=8$, $N\le256$, $V=6$, $K=128$, $H=64$, sparse neighbor 8로 시작한다. N이 작으면 `valid_point_mask[B,N]`와 pad를 쓰고 중복 추출하지 않는다. N이 크면 전체 점에서 좌표 다양성을 유지하는 결정적 farthest-point subset을 사용하며 동률은 canonical 좌표 순서로 해소한다. 전체 SfM은 타깃 선정, 정규화, 최종 중복 검사, 평가에 별도로 보존한다. 연산량 표는 N=256으로 계산한다.

| 블록 | 입력 → 출력 | 연산 및 정보 제한 |
|---|---|---|
| 카메라 encoder | $[B,6,13]\to[B,6,32]$ | 중심 XYZ 3, canonical world-to-camera rotation의 첫 두 행 6, 해상도로 나눈 $f_x,f_y,c_x,c_y$ 4. MLP $13\to32\to32$. |
| 실제 관측 조합 | $[B,N,6,7]+[B,6,32]\to[B,N,6,39]\to[B,N,32]$ | 실제 keypoint ray 3, camera→점 log거리 1, 정규화 픽셀 2, 정규화 endpoint 재투영 오차 1. MLP $39\to32\to32$과 실제 관측 마스크 mean. 관측 없음은 0과 결측 플래그로 표현한다. |
| Sparse point encoder | $[B,N,42]\to[B,N,64]$ | XYZ 3, RGB 3, 관측 집계 32, 관측 비율·실제 ray 시차 cosine·RGB 유효 플래그·관측 유효 플래그 4. MLP $42\to64\to64$. RGB는 `uint8 / 255`를 $[-1,1]$로 매핑한다. RGB 비활성 또는 결측은 0과 유효 플래그 0이다. |
| 조건 global | $[B,160]\to[B,64]$ | 유효 sparse mean/max 128과 입력 카메라 mean 32를 연결해 $160\to64\to64$. |
| Noise 및 query | $[B,9]\to[B,32]$, $[B,K,35]\to[B,K,64]$ | $\log\sigma$와 주파수 1/2/4/8의 sin/cos를 합쳐 $9\to32\to32$. XYZ에 broadcast embedding을 붙여 $35\to64\to64$. |
| Sparse local | $[B,K,8,73]\to[B,K,64]$ | $h_j$ 64, 상대 XYZ 3, 거리 1, 실제 관측 ray 평균 방향 3, 변위와 ray 평균의 내적 1, ray 유효 1. $73\to64\to64$ 뒤 유효 이웃 max. 노이즈 점이 이동할 때마다 거리·이웃을 다시 계산한다. |
| Query의 카메라 기하 | $[B,K,6,37]\to[B,K,32]$ | 카메라 embedding 32와 query 방향 3, log거리 1, positive depth 및 화면 경계 조건을 통과한 투영 플래그 1. $37\to32\to32$ 뒤 카메라 mean. 여기서 투영 가능은 관측·가시성과 별도다. |
| Fusion | $[B,K,256]\to[B,K,64]$ | query 64 + sparse local 64 + 조건 global 64 + 카메라 32 + noise 32. Concatenate 후 $256\to64\to64$. |
| 생성점 간 상호작용 | $[B,128]\to[B,64]$ | 융합된 생성점 feature의 mean/max에 $128\to64\to64$. 이 요약을 모든 query에 broadcast해 각 점의 예측이 다른 생성점에 의존하게 한다. |
| Score head | $[B,K,128]\to[B,K,3]$ | query와 생성점 요약 각각 64를 $128\to64\to3$으로 매핑한다. 출력은 표준화 noise $\hat\epsilon$이다. |

두 affine 사이에 SiLU를 사용한다. Query마다 shared weight를 쓰고 mask pooling과 geometry kNN을 사용한다. 생성점 순서를 섞으면 출력도 같은 순서로 섞여야 한다. Sparse 순서 및 카메라 순서를 재배열한 순열 테스트는 관측 인덱스와 mask를 함께 바꾼다. 샘플별 프레임은 카메라 ID 순서로 먼저 고정한다. kNN 동률은 좌표와 안정적인 관측 ID로 해소하고 길이가 0인 방향은 유효성 플래그를 내린다. 생성점 global pooling은 저비용의 집합 상호작용이며 세밀한 국소 생성 구조를 명시적으로 보장하지 않는다. 초기점·출력점의 군집 및 유효 voxel 수를 평가한다.

비교군 C의 Unconditional은 D와 같은 아키텍처·타깃·배치 및 노이즈 순서를 사용한다. Fusion 직전에 Sparse local, 조건 global 및 query 카메라 입력을 0으로 고정한다. **입력의 분포를 연산적으로 차단**하되, 모델 경계 밖의 정규화와 공통 필터는 양쪽에서 사용한다. C는 입력 기반 canonical frame 내의 타깃 주변분포를 근사하므로, 완전한 world-coordinate 무조건 모델의 성능과 구분한다. 사전 계산된 image CNN과 cross-attention은 이번 구조에 포함하지 않는다. 6장 RGB의 영향은 SIFT 좌표와 SfM RGB를 통해 전달된다.

## 5. DSM 학습과 독립 노이즈 생성

### DSM

학습 대상은 $p(X\mid C,P)$의 가산 noise 버전이다. $C$는 sparse SfM, RGB 및 관측 정보이고 $P$는 6뷰 카메라다. 집합의 위치 gradient $s_\theta(Y,\sigma,C,P)\approx\nabla_Y\log p_\sigma(Y\mid C,P)$를 점별 XYZ 출력으로 표현한다. 각 객체 배치 항목 $b$에서 검증된 타깃 풀을 비복원으로 샘플링하고, 점 순서를 무작위로 섞는다. 한 집합의 모든 점에 같은 $\sigma_b$를 적용하고, 집합마다 12개 noise level을 균등 샘플링한다. Gaussian noise는 모든 점과 좌표에서 독립이다. 희소 조건의 XYZ와 RGB는 그대로 전달한다.

$$
\epsilon_{b,k}\sim\mathcal{N}(0,I_3),\qquad
Y_{b,k}=X_{b,k}+\sigma_b\epsilon_{b,k},\qquad
s_\theta(Y,\sigma,C,P)=-\hat\epsilon_\theta(Y,\sigma,C,P)/\sigma.
$$

$$
L_{\mathrm{DSM}} =
\frac{1}{BK}\sum_{b=1}^{B}\sum_{k=1}^{K}
\left\lVert\hat\epsilon_{\theta,b,k}-\epsilon_{b,k}\right\rVert_2^2
=
\frac{1}{BK}\sum_{b,k}\left\lVert \sigma_b s_{\theta,b,k}+\epsilon_{b,k}\right\rVert_2^2.
$$

XYZ 차원은 합하고 batch와 점 수로 평균한다. 좌표 평균을 함께 보고할 때는 3으로 나눈 값을 별도 이름으로 기록한다. noise level에 추가 가중치는 두지 않는다. 이 구성은 각 $\sigma$에서 등방성 noise energy가 같은 C/D의 집합 DSM이다. 기존 Toybus 학습의 loss/optimizer 루프와 체크포인트 구조를 참고하고 point별 $\sigma$를 집합별 $\sigma$로 바꾼다. 제안값은 Adam $10^{-3}$, batch 8, 모델당 6,000 update다. 모델 seed 0, batch/noise stream seed 3을 공유하고 1,200/2,400/3,600/6,000회 상태를 저장한다. 고정 파일럿 endpoint는 6,000회이고 중간 상태는 학습 안정성 감사에 사용한다.

등비 스케줄은 $\sigma_{\max}=6.0,\ \sigma_{\min}=.02$의 12단계다.

| 수준 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| $\sigma$ 근삿값 | 6.000 | 3.572 | 2.127 | 1.266 | .754 | .449 | .267 | .159 | .0948 | .0564 | .0336 | .0200 |

기존 .12–.015는 원래 후보를 소폭 이동하는 경우에 쓰였다. 이번 초기값의 6.0은 Train proxy B 타깃의 축별 분산 약 1.58/1.11/1.13과 반경 p95 4.28, p99 5.96을 기준으로 한 제안이다. 최상위 noise의 축별 분산은 36이므로 고주파 구조를 크게 흐리지만, clean 평균과 분산이 남아 순수 초기 노이즈와 최고 단계의 분포가 정확히 같아지지는 않는다. 실제 전체 SfM 재구축 뒤 Train에서 $X+6\epsilon$과 $6z$의 평균·축별 분산·반경 분위수를 비교한다. 차이가 크면 파일럿 학습 전에 설정을 재검토하고 기록한다. Test 통계는 이 결정에 쓰지 않는다. [기존 DSM](experiments/sfm_ncsn/co3d_shape_prior_score.py) · [기존 체크포인트](experiments/sfm_ncsn/co3d_toybus_view_sweep.py)

### 추론용 ALD

정규화 좌표계에서 새 $K=128$개의 $X^0\sim\mathcal{N}(0,\sigma_{\max}^2I_3)$을 뽑는다. 같은 객체·seed에서 C/D의 초기 draw와 각 step의 $z$를 짝짓는다. level마다 16 update, 총 192회. $\alpha_l=.10\,\sigma_l^2$이고 update는 다음과 같다.

$$
X^{j+1}=X^j+\frac{\alpha_l}{2}s_\theta(X^j,\sigma_l,C,P)+\sqrt{\alpha_l}\,z
=X^j-\frac{\alpha_l}{2\sigma_l}\hat\epsilon_\theta(X^j,\sigma_l,C,P)+\sqrt{\alpha_l}\,z,
\quad z\sim\mathcal{N}(0,I).
$$

큰 $\sigma$에서 작은 $\sigma$ 순으로 진행하고 새 noise draw를 사용한다. 이 프로토콜에서 내부 clipping, 내부 frustum rejection, 마지막 deterministic denoise는 비활성화한다. 조건·카메라 embedding은 캐시하고 step마다 query의 카메라 기하와 sparse 상대거리를 다시 계산한다. nonfinite 행은 실패로 기록하고 σ별 이동 크기·최대 좌표·정상 종료율을 저장한다. 학습 1회씩의 C/D 모델에 생성 seed 0/1/2를 사용한다. seed는 객체 ID와 draw 번호를 포함해 안정적으로 파생하고 방법 간 비교를 맞춘다. 여러 생성 seed는 모델 재학습 반복을 의미하지 않는다.

기존 sample 구현의 drift 부호와 난수 항을 참고하되, 원래 SfM 행을 복사해 초기화하는 경로와 bounded-update의 fallback은 사용하지 않는다. 특히 이전 Toybus의 refine은 확률항 없이 기존 후보를 이동하는 방식이다. 추론 전후 전체 SfM 버퍼 해시와 row 수를 확인한다. [기존 Langevin 구현](experiments/sfm_ncsn/run.py) · [기존 후보 보정](experiments/sfm_ncsn/co3d_shape_prior_score.py)

## 6. 신규점 선별, 비교군과 기하 지표

| 군 | 같은 6뷰의 후보 생성 |
|---|---|
| A · Random | 기존 canonical box. 전체 SfM의 축별 2/98% 분위수에 .50×max(두 분위수 차이, .50)의 축별 여유를 양쪽으로 적용하고 seed별 균일 샘플링한다. |
| B · Voxel shape prior | 기존 48³ grid에 **Train 95개** 참조를 객체당 합계 가중치가 같도록 적재하고 기존 Gaussian smoothing $\sigma=.8$ voxel을 적용한다. A와 같은 입력 box에서 기존 셀 샘플과 셀 내부 균일 jitter를 사용한다. 개발 객체의 보관 V 파일은 방법 대조에만 읽고 새 검증·시험 객체의 V로 대신하지 않는다. |
| C · Unconditional NCSN | 같은 정규화 타깃을 학습한 조건 차단 모델에서 독립 노이즈로 생성한다. |
| D · Conditional NCSN | 같은 대표성·학습·sampling 예산을 사용하고 XYZ/RGB·실제 관측·카메라 특징을 제공한다. |

모든 군에서 생성 직후와 공통 선별 뒤 좌표를 모두 저장한다. 공통 선별은 유한값과 gross outlier $\lVert x'\rVert_2 \le 12$, 전체 SfM 최소 거리 .045, 신규점 간 최소 거리 .045, 그리고 기존 입력-only foreground·sparse-depth 기하 일관성이다. 유효한 투영이 없다는 이유로 자동 제외하지 않는다. A/B의 box는 이전 방법의 **proposal 범위**로 유지한다. C/D는 독립 노이즈에서 시작하므로 해당 box를 경계로 삼지 않는다. 네 군의 최종 허용 규칙은 같고, 원래 box 밖 생성·채택 비율을 별도 보고해 공간 범위의 영향을 해석한다. 최종 선별은 생성 집합의 분포를 바꾸므로 raw 및 선별 후 결과를 함께 기록한다. [기존 후보 및 기하 규칙](experiments/sfm_ncsn/co3d_shape_prior_pilot.py)

seed별로 네 군 모두 최초 128개와 최대 세 번의 추가 128개 제안 묶음에서 같은 선별 순서를 적용하고, 유효한 첫 128개를 남긴다. C/D의 추가 묶음은 새 독립 노이즈에서 전체 ALD를 수행한다. 중복 복제나 다른 방법의 점으로 채우는 보충은 사용하지 않는다. 유한성·범위·거리·foreground 사유 및 시도별 채택 수, raw와 채택의 차이, 128개 미달 실패를 기록한다. 예산 실패 객체를 제외한 평균에는 별도 표시를 붙이고 사전 진행 기준에는 실패를 반영한다.

### 지표 및 진행 기준

정규화 threshold는 .08로 고정한다. 평가용 전체 reference는 원래 사진측량 자료의 고정된 전경/voxel 기준으로 구성한다. Train의 label proxy와 Test의 inference 입력을 분리한다. 부족 영역 $U=\{r:d(r,C_{\mathrm{full}})\ge .12\}$는 참조 기반 geometry subset이며 실제 이미지의 unseen mask와 구분한다.

- 생성 $G$만의 $G\to R$ 최근접 거리 평균·중앙값·p90과 precision $P_{.08}$, 생성점 내부 최근접 거리 분포, 0.045 이내 raw 중복률, 유효 voxel 수 및 단일 voxel 최대 점유율을 기록한다.
- 전체 $Q=C_{\mathrm{full}}\cup G$에서 $R\to Q$ 평균 거리, 양방향 비제곱 평균 거리 합인 Chamfer L1, $P_{.08}$, $R_{.08}$, 조화평균 F-score를 기록한다. 기존 $C_{\mathrm{full}}$만의 같은 지표도 병기한다.
- $U$에서 threshold recall과 최근접 거리 분포, $Q$−$C_{\mathrm{full}}$의 coverage 증가분을 기록한다. $G$가 전체 SfM .045 이내인 중복 비율을 raw/채택 후로 구분한다. $U$가 비어 있으면 지원 부족 recall은 결측이다.
- 생성 seed를 객체 안에서 평균한 뒤 객체를 균등 가중한다. 동일 seed·조건의 A/B/C/D를 paired 비교하고 개선 객체 수와 최대 개선 객체 제외 평균을 표시한다. 각 객체에 후보 예산 성공 여부와 분모를 남기고, 고정된 canonical 정면·측면·평면에 sparse, reference, 네 군 생성점과 합친 점군을 같은 축으로 시각화한다.

**사전 제안 진행 기준.** 고정된 검증 10개에서 C/D가 finite DSM 및 ALD를 통과하고 동일 후보 예산을 충족해야 한다. 모델별 검증 DSM은 고정 noise draw에서 zero predictor와 level별로 비교하되, 단독 통과 요건으로 쓰지 않는다. H1의 기하 근거는 C가 Random보다 생성 precision과 $U$ recall의 객체 평균을 함께 높이는 것이다. E3 검토는 D가 B와 C 각각에 대해 $U$ recall 평균 **+2.0%p 이상**, 생성 precision 변화 **−2.0%p 이상**, recall 개선 **6/10 객체 이상**, 최대 개선 객체를 빼도 평균 recall 증가가 양수일 때만 한다. D가 Random보다 부족 영역 평균이 낮으면 보류한다. 생성 실패가 있는 비교군이나 결측으로 유효 10개를 다 얻지 못한 경우 이 기준을 통과한 것으로 처리하지 않는다. 결과를 열기 전에 사용자 검토로 수치를 확정한다. 잠금 8개에서는 동결한 설정으로 한 번 평가하고 객체별 실제 성공률과 방향을 보고한다. E3 실행은 자동으로 시작하지 않는다.

## 7. E3에 넘길 색과 Gaussian 초기화

E2에서 RGB의 역할은 위 표의 sparse 보조 조건이다. 새 점에 RGB·opacity·scale·rotation을 예측하는 별도 head는 없다. E3가 승인되면 다음 동일 초기화 정책을 모든 신규점 비교군에 적용한다.

1. **Projection RGB.** 입력 6뷰에 world XYZ를 투영하고 positive depth·bilinear footprint·foreground 내부를 검사한다. 입력 SfM만으로 그린 local z-buffer에 근처 여러 뒷받침 표본이 있고, 그 깊이들이 정규화 .04 범위에서 일치하며 후보 depth 잔차도 .04 이하인 시점만 사용한다. 두 뷰 이상에서 RGB가 합의하면 픽셀 깊이 일치도와 관측 지지에 따른 가중 평균을 구한다. RGB를 $[0,1]$로 변환해 후보 뷰의 RGB RMS 차이 .10 이내를 초기 합의 기준으로 두고 Train/Validation에서 고정한다. 점이 시야 안에 있다는 사실만으로 색을 가져오지 않는다. Sparse depth는 추정치다. 입력 3DGS depth를 검토할 경우 renderer가 출력한 depth convention과 단위를 입력에서 검증할 때만 별도 근거로 사용할 수 있다.
2. **KNN RGB.** 앞 단계가 불확실하면 같은 객체의 전체 sparse SfM으로 $k\le4$, 정규화 거리 .12 이내 유효색을 모은다. 최소 두 점에서 충분한 색 일치를 확인하고 inverse-distance 가중을 사용한다. 서로 다른 표면의 픽셀이 섞였거나 유효점이 없으면 다음 단계로 보낸다.
3. **Neutral.** RGB $[.5,.5,.5]$를 부여한다. 그 점의 실제 색이 관측되었다고 기록하지 않는다. 각 점에 source, confidence, 유효 투영 뷰 수, KNN 최대 거리 및 유효 K를 함께 저장한다.

색은 공식 $\mathrm{RGB2SH}(RGB)=(RGB-.5)/C_0$로 변환하고 DC $[K,1,3]$, higher SH 0을 사용한다. 회전은 identity quaternion, opacity는 확률 .05의 logit, scale은 E1의 고정 정규화 .04를 world로 변환한다. 신규점 위치에 따라 KNN scale을 다시 계산하지 않는다. 기존 Gaussian은 공통 checkpoint에서 로그·optimizer 상태와 함께 유지하고, 새로운 행만 append한다. 이후 native 3DGS 최적화와 densification은 공통 조건으로 적용하며 추가 보호는 넣지 않는다.

같은 색 알고리즘도 위치가 바뀌면 결과 색이 달라진다. E3의 결과는 공통 색 정책 아래 배치 효과로 해석하고, 기존 median-color Oracle은 설정이 완전히 동일할 때만 paired에 포함한다. 동일 600회 분기점·seed·입력/평가·1,000회 종료·추가 수를 기록하고 최종 Gaussian 수 및 비용 차이를 따로 보고한다. 유효하지 않은 unseen PSNR/SSIM을 E3에 이월하지 않는다. [공통 초기 속성](experiments/sfm_ncsn/co3d_shape_prior_render.py) · [SH 변환](vendor/gaussian-splatting/utils/sh_utils.py) · [후속 Gaussian 삽입 경로](experiments/sfm_ncsn/guided_densification.py) · [보간 보조 함수](ncsn/image_features.py)

## 8. 비용과 구현 순서

| 항목 | 근거와 예산 |
|---|---|
| CPU 데이터 재구축 | 세 anchor 표본의 0.79–1.01초를 105개에 단순 외삽하면 83–106초다. 실제 파일 IO, manifest 검증, 추가 속성 저장과 보류 객체를 포함한 한 번의 준비 예산은 3–10분으로 잡는다. 서로 다른 두 6뷰 조합을 105개 모두에서 시도하는 210건은 성공 표본의 0.74–1.14초 기준으로 약 2.6–4.0분의 단순 외삽이며 실패 재시도와 저장은 별도다. 지금 조합 전체를 재구축하지 않았다. |
| 캐시 | 105개 × 4,096 × 3 × float32의 참조 좌표는 약 5.2 MB. 실제 SfM과 관측 행은 가변 길이로 저장한다. RGB 6장의 640×480×3 바이트 배열을 105개 전부 상주시킬 경우 약 581 MB이고 마스크는 약 194 MB다. 등록 이미지 디코드 캐시와 학습 tensor cache는 분리하고 학습 시 전체 RGB 영상은 GPU에 상주시키지 않는다. |
| 모델과 연산 | 표의 두 affine 블록과 bias 기준 약 85,699 parameters. $B=8,N=256,V=6,K=128,k=8$에서 MLP forward 약 164M MAC/update. dense kNN의 $BKN$ 거리와 검증·입출력은 별도다. forward+backward를 MLP forward의 약 세 배로 가정하면 C/D 각 6,000 update에서 총 약 5.9T MAC이다. |
| GPU 메모리 및 시간 | float32 kNN 거리 tensor 약 1.0 MiB, sparse edge 약 2.3 MiB, 관측 edge 약 1.8 MiB다. activation 저장·Adam·CUDA allocator 포함 여유 예산은 약 0.5–2 GiB로 추정한다. 관측된 GPU는 이전 로그의 RTX A5000이며 새로운 E2의 peak VRAM·step 시간은 미측정이다. 구현 승인 후 warmup 다음에 100 update의 step time과 peak를 측정한다. 전체 학습 시간은 12,000×실측 step time과 별도 평가 시간을 합산해 산정한다. |

### 재사용과 변경 경계

| 재사용 경로 | 범위 및 구현 주의 |
|---|---|
| [Toybus materialize와 원본 ZIP](experiments/sfm_ncsn/co3d_toybus.py), [105개 준비](experiments/sfm_ncsn/co3d_toybus_view_training.py) | 경로·보정·마스크 및 소스 매니페스트를 읽는다. 원래 XYZ-only 저장 구조는 유지하고 새 E2 데이터셋에 관측 행을 추가한다. |
| [known-pose SIFT](scripts/run_bonsai_teacher_comparison.py), [SfM RGB](scripts/run_bonsai_sparse_colmap.py) | 매칭 ID 및 실제 keypoint 픽셀·오차의 E2 옵션을 제안한다. 현재 RGB는 두 뷰의 재투영 픽셀에서 샘플링한다. 이는 실제 매칭 픽셀과 동일하다고 가정하지 않는다. |
| [정규화](experiments/sfm_ncsn/final_transfer.py), [카메라](ncsn/geometry.py) | 입력 기반 frame 및 ray 계산을 보존한다. Frame과 camera origin 변환을 함께 검사한다. |
| [기존 score 학습](experiments/sfm_ncsn/co3d_shape_prior_score.py), [GPU 상태 저장](experiments/sfm_ncsn/co3d_toybus_view_sweep.py), [CPU 분석용 toy score](scripts/run_ncsn_isotropic_toy.py) | 표준화 noise loss와 Adam/RNG 저장을 참고한다. 새 E2 구조에 기존 가중치를 적재하지 않는다. 기존 단일 row-wise 예측기는 새 모델의 생성점 상호작용을 구현하지 않는다. |
| [과거 sampling](experiments/sfm_ncsn/run.py), [Voxel 및 기하 평가](experiments/sfm_ncsn/co3d_shape_prior_pilot.py), [E1-B 통제](experiments/sfm_ncsn/co3d_oracle_placement_exp1b.py) | score 부호·난수 경로·거리 기준·짝지은 표 형식을 참고한다. 기존 refinement와 평가 참조를 소비하는 경로는 직접 생성 입력으로 들어가지 않도록 역할을 분리한다. |

1. 검토 후 E2 전용 데이터 manifest를 만든다. split·경로·hash를 동결하고 6뷰 전체 SfM/실제 두 endpoint·RGB·카메라를 기록한다. 관측 생성 스크립트는 실제 6뷰를 제외한 원본 이미지·참조를 열지 않는다.
2. Train/Validation 참조만 새 입력 frame과 연결해 B 타깃 수·coverage·정규화 분포를 감사한다. reference I/O는 train target builder와 별도 evaluator에 둔다. 6뷰 endpoint의 매칭 픽셀은 SfM 재투영 및 반환된 오차와 비교한다.
3. 최소 구조의 CPU forward/backward를 추가하고 shape, mask 및 permutation equivariance, 동률 기준, RGB null 조건, 카메라/점 결측을 검사한다. 테스트 fixture에서 pad 값을 바꾸어도 unpadded 출력이 일치해야 한다. C에서 sparse RGB/XYZ, 카메라 값을 바꿔도 출력이 같아야 한다.
4. CPU에서 알려진 Gaussian의 analytic score와 한 ALD step을 대조한다. $\sigma\hat s+\epsilon$ loss와 noise loss의 일치, score 부호와 stochastic 항 분산, 192 step의 유한성, 새 점 수 128, 전체 SfM 불변, seed replay를 검사한다. 학습 smoke는 합성 데이터 또는 Train에서만 진행한다. CPU smoke 성능을 연구 성과로 보고하지 않는다.
5. CPU에서 A/B 및 조건 경계 모의 평가를 검증한다. 평가 참조 경로를 제거하거나 바꾸어도 추론 생성 해시가 같아야 한다. 기하 기준은 직접 거리 행렬과 대조하고 후보 부족과 nonfinite의 처리도 확인한다.
6. GPU 학습을 승인받은 뒤 구성된 런타임에서 CPU smoke, 테스트 봉인, checkpoint 재개, dtype/device, log 디렉터리와 peak 추정치를 확인한다. 이후 같은 seed의 C/D를 각 한 번 학습한다. Validation 기준을 확인한 다음 잠긴 Test를 평가하고 E3 진행 여부를 별도로 결정한다.

높은 noise에서의 분포 근사, 유한한 192 step, 제한된 객체 범주와 단일 anchor 조건, known-pose·foreground mask 의존성, 사진측량 reference의 편향, 단일 학습 seed 모두 결과의 한계다. E2가 geometry에서 통과해도 sparse-view 렌더 향상과 색상 복원은 검증되지 않은 상태다.

현재 사용 가능한 기존 런타임 경로는 /usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/python이고 해당 activate 파일과 실행 권한을 확인했다. GPU를 당장 사용할 단계가 아니며 실행 가능한 E2 학습 runner도 아직 없다. 이번 문서에는 실행을 가정한 GPU 명령이나 미측정 수치를 결과로 넣지 않았다.
