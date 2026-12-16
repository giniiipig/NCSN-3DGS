# 희소 입력 뷰에서 Voxel·NCSN 렌더 비교 설계안

- 상태: 제안. 현재 공식 Geometry Gate와 E2 연구 명세를 대체하지 않는다.
- 목적: 사용자가 확인한 본래 질문을 재현 가능한 렌더 실험으로 정의한다.
- GPU 학습·렌더 실행: 하지 않음.

## 1. 연구 질문

**동일한 적은 입력 이미지와 같은 Deficit Voxel 시작 후보를 쓸 때, Conditional NCSN의 위치 보정이 입력에 쓰지 않은 시점의 3DGS 렌더 품질을 높이는가?**

주장은 보이지 않는 모든 표면을 복원한다는 것이 아니다. 관심 결과는 novel-view 렌더 품질이다. 기하 위치 지표는 원인을 설명하는 보조 지표로 사용한다.

## 2. 현재 실험과의 차이

최근 `voxel_vs_ncsn_render`는 Voxel 128점과 필터 후 NCSN 통과점 123·119·120점을 같은 6장 입력으로 렌더했다. 단일 버스에서 PSNR 차이는 −0.297 dB, SSIM 차이는 −0.00271이었다. 이 실험은 입력이 영상 초반의 좁은 카메라 호에 모였고 점 수도 달랐다. 따라서 특정 좁은 6뷰 조건의 end-to-end 결과이며, 임의의 희소 입력 구성에서 위치 보정 자체가 렌더에 미치는 효과를 분리하지 못한다.

기존 `co3dv2_toybus_transfer`는 영상 프레임 전체 구간에서 고른 8뷰로 기존 SfM 중심을 NCSN이 보정했다. 8개 평가 객체의 평균 전경 PSNR 변화는 −0.0116 dB였다. 이는 현재 Deficit Voxel 후보 이동과 다른 이전 방법이다. 모든 면을 보는 카메라 배치를 명시적으로 감사한 실험도 아니므로 새 설계의 대체 결과로 취급하지 않는다.

## 3. 제안 실험 프로토콜

### 3.1 입력 뷰 선택

- 입력 수는 현 E2와 같은 **6장**으로 유지한다. 8장으로 늘리지 않는다.
- 각 객체의 기존 24개 유효 카메라 후보에서 프레임 번호가 연속된 초반 6장을 고정하는 대신, 전체 후보에서 사전 고정한 seed로 6장씩 여러 subset을 뽑는다.
- Validation 객체마다 입력 subset을 최소 3개 만든다. subset 생성 seed와 6개 view ID를 실험 전에 저장해 고정한다.
- 각 subset의 카메라 방향을 객체 중심 기준 azimuth/elevation으로 계산한다. 최대 각도 간격, 최소 각도 간격, elevation 범위를 기록한다. “모든 면을 관측했다”는 표현은 실제 방향과 마스크로 확인된 경우에만 쓴다.
- 같은 subset을 Vanilla 3DGS, Voxel, Voxel+NCSN 모든 arm에 사용한다. held-out 평가는 해당 입력에 쓰지 않은 동일 프레임으로 한다.
- 24뷰 reference/deficit target에 사용한 이미지는 held-out 렌더 평가에서 제외한다. 잠금 Test는 열지 않는다.

### 3.2 조건부 학습

- 입력 개수는 계속 6이므로 E2의 입력 차원과 모델 용량은 유지한다.
- 다만 현재 체크포인트는 기존 고정 6뷰 앵커 조건으로 학습됐다. 새로운 카메라 subset에 그대로 적용한 결과는 out-of-distribution 진단에 그친다.
- 본 검증에서는 Train split 객체만 사용해 위와 같은 6뷰 subset 조건을 새로 구성하고, 같은 24뷰 reference 규칙에서 부족 영역 target을 산출해 Conditional E를 재학습한다. Validation subset과 객체는 학습에 넣지 않는다.
- 입력 subset 생성, voxel prior 생성, target 산출의 seed·좌표계·해시를 manifest로 동결한다. 모델, noise schedule, 학습 예산은 기존 E2 사양을 우선 유지한다. 바꾸어야 하는 경우 별도 승인을 받고 기존 Gate와 직접 비교 가능성을 기록한다.

### 3.3 렌더 비교군

모든 군은 동일한 입력 이미지·카메라·공통 3DGS checkpoint·후속 최적화 예산·render camera 순서를 사용한다.

| 군 | 초기 중심 및 처리 | 역할 |
|---|---|---|
| Vanilla | 6뷰 입력 SfM만 사용 | 희소 입력의 기본 렌더 기준 |
| Voxel | Train에서 정한 Deficit Voxel prior가 생성한 128개 후보 | NCSN 없는 후보 생성 기준 |
| Voxel+NCSN fixed-128 | 해당 Voxel 128개를 그대로 시작점으로 삼아 E의 사전 고정 24회 score 이동. 이동 뒤 제거하지 않음 | 후보 수를 고정해 위치 이동 효과를 분리하는 주 비교 |
| Voxel+NCSN filtered | 같은 24회 이동 뒤 기존 기하 필터 적용. 통과 수를 그대로 기록 | 실제 필터 포함 파이프라인의 보조 비교 |

주 비교는 Voxel 대 fixed-128 Voxel+NCSN이다. 두 군은 같은 128개에서 시작하고 끝까지 같은 후보 수를 유지하므로 가우시안 수 변화 없이 이동의 렌더 영향을 본다. 필터군은 실제 사용 경로의 결과를 보여주되, 점 수가 다른 비교임을 별도로 보고한다. 필요하면 Voxel 후보를 같은 수로 맞춘 보조 대조를 추가하되 주 비교와 섞지 않는다.

RGB, scale, opacity, rotation, higher-order SH 초기화는 두 후보군에서 같은 규칙을 쓴다. NCSN은 위치만 바꾼다. 동일한 후보 좌표를 이용한 pairwise seed를 유지한다.

### 3.4 평가

- **주 지표:** 입력에 쓰지 않은 held-out 이미지의 foreground PSNR 및 SSIM.
- **보조 지표:** view별 점수, angular coverage bin별 점수, geometry precision/deficit recall, 필터 통과 수, 최종 Gaussian 수.
- 40개 시점은 한 렌더 조건 안의 반복 측정이다. 통계 단위는 객체와 입력 subset으로 두며, 40장을 독립 표본처럼 취급하지 않는다.
- 각 subset에서 방법별 점수를 paired delta로 계산한다. 전체는 객체별 평균 후 macro-average하고, 객체를 단위로 bootstrap 신뢰구간을 보고한다.
- 렌더 결과와 입력 방향 범위의 관계를 함께 표시한다. 좁은 subset에서 낮고 넓은 subset에서 높을 경우 이를 “임의 희소뷰 전체에서 개선”으로 일반화하지 않는다.
- 개선 판정 기준은 GPU 결과를 본 뒤 정하지 않는다. 사전 등록 시 평균 paired PSNR 변화와 신뢰구간, SSIM의 동반 하락 여부를 고정한다.

## 4. 실험 단계와 종료 조건

### Stage A · CPU 카메라/분할 사전 감사

**목적:** 기존 24개 유효 카메라 후보에서 여러 6뷰 subset을 만들 수 있는지 검증한다.

**가설:** 고정 초반 6장보다 카메라 방향이 다양한 subset을 구성할 수 있다.

**방법:** Train/Validation manifest의 카메라 위치, 마스크, view overlap, 6뷰 SfM point 수를 확인한다. subset ID와 coverage 통계를 저장한다.

**결과 해석:** 유효 입력과 충분한 방향 변화가 있으면 Stage B로 간다. CO3D 카메라가 수평 회전만 제공하면 상·하 방향을 봤다고 주장하지 않고, 해당 한계를 연구 범위에 적는다.

**종료 조건:** Train/Validation 분할 누수 없음, 각 subset의 6개 유효 이미지·카메라·SfM 산출물 및 held-out 분리 확인.

### Stage B · Train 조건 재구성 및 E 학습

**목적:** NCSN이 한 고정 카메라 패턴만 외우지 않고 여러 희소 6뷰 조건에 반응하는지 학습한다.

**가설:** Train 객체에서 바뀌는 6뷰 카메라 조건으로 학습한 Conditional E가 Validation의 미사용 subset에서도 유효한 위치 이동을 낸다.

**방법:** Train만으로 subset-conditioned observation/target을 준비하고 현재 E2 모델 사양으로 학습한다. 기존 model checkpoint는 참고 비교로만 유지한다.

**결과 해석:** Train score만 좋아지고 Validation이 나쁘면 조건 일반화 실패다. Train/Validation 둘 다 나쁘면 학습 또는 target 문제를 분리해 보고한다.

**종료 조건:** Train/Validation 조건 출처와 checkpoint hash, DSM 요약, seed, 모든 설정이 기록되고 Validation 정보가 optimizer에 들어가지 않았음을 확인.

### Stage C · Voxel 대 Voxel+NCSN 렌더 검증

**목적:** 새 시점 렌더 성능이 위치 이동 때문에 개선되는지 직접 검증한다.

**가설:** fixed-128 Voxel+NCSN이 같은 Voxel 시작점보다 held-out PSNR을 높이고 SSIM을 크게 저하시키지 않는다.

**방법:** 사전에 고정한 Validation subset·candidate seed에서 Vanilla, Voxel, fixed-128 Voxel+NCSN 및 filtered 보조군을 같은 3DGS 조건으로 렌더한다.

**결과 해석:** fixed-128이 개선되면 score 이동의 렌더 기여를 지지한다. geometry만 좋아지고 렌더가 그대로거나 나빠지면 위치 지표를 렌더 품질의 대리 지표로 주장하지 않는다. filtered만 나빠지면 제거 수/위치와 연관을 기록한다.

**종료 조건:** 고정한 모든 subset·seed 완료, paired CSV와 PNG 검증, 누락·실패 조건 공개. 개선이 없으면 기준을 바꾸거나 subset을 다시 고르지 않는다.

## 5. 비용과 현재 결론

- CPU 비용: 카메라 subset 선택, 입력별 SIFT/SfM, target 재산출, 누수·해시 검증. GPU를 쓰기 전에 반드시 완료한다.
- GPU 비용: 적어도 새 6뷰 조건 학습 1회와 Vanilla/Voxel/NCSN의 여러 Validation subset 렌더. 기존 모델을 그대로 재사용하는 것보다 크며, 입력 구성과 관측 condition이 달라졌기 때문에 필요하다.
- 최소 비용 사전 확인은 Stage A다. Stage A가 유효한 방향 범위를 확보하지 못하면 GPU 재학습을 시작하지 않는다.
- 현재 좁은 6뷰 렌더 비교는 해당 조건에서 NCSN 이득을 관찰하지 못한 결과로 보존한다. 새 설계의 데이터나 결과로 섞지 않는다.
- 본 제안은 공식 연구 프로토콜 변경 승인을 받은 것이 아니다. 승인 전에는 source data, model, training, GPU experiment 및 기존 official Gate를 변경하지 않는다.

## 6. 확인할 기존 자료

- [현재 6뷰 Voxel/E 렌더 결과](../runs/co3dv2_toybus_e2_oracle_score/voxel_vs_ncsn_render/paired.csv)
- [현재 6뷰 카메라와 평가 프레임](../runs/co3dv2_toybus_e2_oracle_score/voxel_vs_ncsn_render/config.json)
- [기존 Toybus 8뷰 SfM 보정 결과](../runs/co3dv2_toybus_transfer/completion_audit.json)
- [기존 8뷰 입력 선택 기록](../runs/co3dv2_toybus_transfer/config.json)
- [현행 공식 Geometry Gate](../runs/co3dv2_toybus_e2_oracle_score/final_e_geometry_gate/gate.json)
- [현행 작업 인계](../HANDOFF.md)
