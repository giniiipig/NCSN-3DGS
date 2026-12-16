# 실험 기록

## 2026-12-16 · Toybus 426 관측 랜드마크로 연결부 정렬

416의 연결 실패 이후, 426 한 대를 별도 수동 입력 실험으로 지정했다. 같은 6장 중 네 장에서 앞·뒤 바퀴 중심 및 지붕 모서리 세 곳의 픽셀을 표시하고 카메라 보정값으로 삼각측량했다. 다섯 랜드마크의 재투영 RMS는 약 2.60–5.90px였다. 기존 Train 81대의 템플릿을 바퀴가 알려준 앞뒤 축, 보이는 지붕과 차체 폭에 맞췄다. 참조를 읽기 전 연결부 후보 51개 중 입력 SfM의 정규화 거리 0.30 이내가 19개였고 지붕 쪽 접점 4개, 옆 차체 쪽 접점 11개를 확인했다. 지붕·옆 분류는 겹칠 수 있다. 416의 기존 자동 정렬 실패 상태와 결과는 그대로 보존했다.

A 좌표를 고정한 뒤, 기존 80-update CPU 파일럿의 B·C 가중치를 재사용해서 추가 학습 없이 각 128점을 비교했다. 모든 군의 연결부 51점 좌표와 기존 SfM 좌표는 동일했다. 후보를 모두 저장한 뒤에만 Validation 24뷰 가설 뒷면 456점을 채점했다. A 정규 평균 거리/precision/recall은 0.20979/10.16%/3.73%, B는 0.21183/7.03%/2.85%, C seed 0·1·2는 각각 0.21251/8.59%/4.17%, 0.20788/7.81%/3.51%, 0.20746/10.94%/4.39%였다. 이 결과는 입력 사진의 수동 표시가 있는 한 객체에 한정된다. 정렬된 형상이 실제 새 시점에서 자연스럽게 보이는지 3DGS 렌더로 확인하는 단계는 GPU 실행 대기다. 잠금 Test는 사용하지 않았다. [지점표](../runs/co3dv2_toybus_rear_landmark_426/input_landmarks.json) · [연결 검사](../runs/co3dv2_toybus_rear_landmark_426/seam_audit.json) · [A/B/C 비교](../runs/co3dv2_toybus_rear_landmark_426/comparison.csv)

### 426 고정 3DGS의 추가 직후 렌더

600회 체크포인트 가우시안은 그대로 두고 A/B/C의 중립 회색 128점을 동일 opacity 0.05와 정규 scale 0.04로 삽입했다. 추가 최적화 없이 동일 뒷면·사선·연결부 카메라에서 before, A, B, C seed 0·1·2의 18개 PNG와 입력 6뷰의 36행을 확인했다. 입력에서 기존 alpha가 0.5 이상인 픽셀의 채널당 평균 절대 RGB 변화는 0~1 범위에서 A·B·C 모두 약 0.00044~0.00046이었다.

뒷면에서 삽입 전 평균 RGB가 0.05 미만이었던 정답 전경 픽셀 29,963개를 고정해 비교했다. 이 영역의 평균 밝기는 삽입 전 0.0043에서 A/B/C의 0.0136~0.0141로 늘었고, 입력에 쓰지 않은 뒷면 사진의 같은 픽셀 평균은 0.3897이었다. 동일 카메라 캡처에선 희미한 점이 추가됐고, 세 방법 모두 닫힌 뒷판이 뚜렷하지 않았다. 이는 고정 scale·opacity의 추가 직후 렌더 결과다. [렌더 패널](../runs/co3dv2_toybus_rear_landmark_426/render/426_59617_115270_camera_panel.png) · [같은 카메라 참조](../runs/co3dv2_toybus_rear_landmark_426/render/toybus-426-rear-reference-panel.jpg) · [픽셀 감사](../runs/co3dv2_toybus_rear_landmark_426/render/render_audit.csv)

### 426 좌표 고정 scale·opacity 진단 준비

템플릿 A의 128개 위치와 기존 3DGS, 추가점의 중립색, 카메라를 고정하고 정규 scale 0.04/0.08과 opacity 0.05/0.20의 네 조합을 검사하도록 준비했다. 추가 최적화는 하지 않는다. 평가 뷰에서 원래 alpha가 0.10 미만이었던 정답 전경 픽셀을 고정해 alpha 변화와 0.5 도달 비율을 확인한다. 배경 alpha 유출 및 기존 입력 뷰 중 원래 덮였던 영역의 RGB 변화도 기록한다. 정답 마스크는 평가용이다. [실행기](../experiments/sfm_ncsn/co3d_toybus_rear_render.py)

GPU 실행에서 같은 카메라의 before와 기존 A PNG가 이전 렌더와 픽셀 단위로 일치했다. 평가 15행과 입력 6뷰의 30행을 확인했다. 뒷면의 원래 저alpha 전경 28,612개에서 before 평균 alpha는 0.011이었다. A 원래 설정, opacity 증가, scale 증가, 둘 다 증가는 각각 0.030, 0.090, 0.083, 0.278이었다. 둘 다 높인 경우에도 alpha 0.5에 도달한 비율은 8.1%였고, 뒤쪽 사선에서는 0.9%였다. 가장 강한 설정에서 배경 평균 alpha는 뒷면에서 +0.00246, 사선에서 +0.00297였으며 입력의 기존 가시 픽셀 평균 RGB 변화는 0.00657이었다. 비교 패널에선 회색 후보가 더 두드러졌지만 닫힌 뒷판은 확인되지 않았다. 다른 좌표나 비등방성 커널은 이번에 시험하지 않았다. [alpha 비교표](../runs/co3dv2_toybus_rear_landmark_426/coverage_render/coverage_audit.csv) · [같은 카메라 렌더](../runs/co3dv2_toybus_rear_landmark_426/coverage_render/426_59617_115270_camera_panel.png)

### 426 템플릿 A의 뒷판 방향 커널 비교 준비

A 좌표 128개와 관측 가우시안을 고정하고, 차체 정규화 축에서 뒤쪽 0.86 이상인 후보 26개에만 커널을 바꾼다. 불투명도 0.20, 중립 회색, 나머지 후보 102개의 구형 scale 0.08은 공통이다. 뒷판 접선 scale 0.08과 0.12 각각에서 같은 크기의 구형 대 법선 scale 0.02의 납작한 가우시안을 비교한다. 법선은 입력 랜드마크로 구한 차체 장축을 월드 좌표로 변환해 사용한다. 이전과 같은 카메라의 저alpha 전경, 배경 alpha 변화, 입력 뷰의 기존 RGB 변화를 기록한다. CPU에서 같은 XYZ, 연결부를 포함한 나머지 후보의 고정 설정과 월드 법선을 확인했다. [렌더 실행기](../experiments/sfm_ncsn/co3d_toybus_rear_render.py)

GPU 실행을 확인했다. 26개 뒷판 후보 중 접선 폭 0.08을 고정하고 납작하게 만들면 저alpha 전경 평균 alpha가 뒤에서 0.278→0.244, 사선에서 0.137→0.088로 감소했다. 배경 평균 alpha 증가량도 각각 0.00246→0.00150, 0.00297→0.00125로 줄었다. 접선 폭 0.12에서 구형→납작형의 평균 alpha는 뒤에서 0.355→0.287, 사선에서 0.219→0.114였다. 모든 조건에서 뒷판은 여전히 뚜렷하게 닫히지 않았다. 이 설정에서는 납작형이 번짐을 낮췄지만 전경 커버리지도 낮아졌다. 후면 점의 위치나 수는 비교 중에 바꾸지 않았다. 기존 렌더와 before 및 구형 0.08 PNG가 픽셀 단위로 일치했고, 평가 15행과 입력 30행을 확인해 결과를 보관했다. [alpha 비교표](../runs/co3dv2_toybus_rear_landmark_426/surface_render/surface_audit.csv) · [동일 카메라 비교](../runs/co3dv2_toybus_rear_landmark_426/surface_render/426_59617_115270_camera_panel.png)

## 2026-12-16 · Toybus 템플릿 기반 뒷면 보완 파일럿

목표는 입력에 보이는 차체를 유지하면서 어울리는 뒷면 기하를 추가하는 것이다. 기존 범주 템플릿 실험은 전 객체 후보 생성이었고, 기존 Voxel→E는 Voxel 시작점을 이동했다. 이번에는 Train donor의 후보를 정규 차체 좌표에서 평균하고, 그 템플릿 하나에서 A(그대로), B(동일한 관측을 이용한 XYZ 잔차 MLP), C(작은 노이즈에서 조건부 score 보정)를 비교하는 후속 실험을 구현했다.

기존 Train 95 / Validation 10 / 잠금 Test 8을 유지했다. 적용에 쓴 데이터는 입력 6뷰의 SfM, 카메라·마스크다. 가시 볼륨의 장축을 구하고 평균 카메라 쪽의 반대 끝을 보완 후보 영역으로 정의했다. 이 방향에는 의미상의 뒤쪽을 확인하는 신호가 없다. Validation 열 대 중 9대는 깊이 탐색 범위 또는 축·방향 안정성 기준으로 불확실했다. 입력 사진 별도 판독에서 121의 첫 두 뷰에는 실제 뒤판이 보였다. 416은 크롭과 흐릿한 끝면 때문에 의미상의 앞뒤를 확정하기 어려웠다. 10대 전부를 기록했고 어느 것도 결과에 따라 제외하지 않았다.

Train 95대 중 가설 영역의 참조점이 충분한 81대를 템플릿 donor로 사용했다. Train 학습 입력 템플릿에서는 해당 객체를 제외했다. A/B/C의 시작점과 기존 입력점은 같고, 같은 점 간격·6뷰 기하 검사와 최대 128점 예산을 쓴다. 연결 밴드의 원래 좌표를 보존하고, 이동으로 연결 밴드에 들어오는 새 좌표도 거부했다. 별도 CPU 실패 진단에서 B는 80 업데이트, C는 보관 E의 일부 계층을 Train 가설 영역 타깃으로 80 업데이트했다. 기존 E를 그대로 쓴 C의 seed 0·1·2도 별도로 채점했다. 노이즈는 σ≈0.0564, 0.0336, 0.02를 사용했다. Train 템플릿 시작점이 첫 노이즈의 6σ 이내에 위치한 비율의 객체 중앙값은 기존 부족 타깃 43.8%, 가설 뒷면 타깃 46.9%였다. 이는 거리 진단이며 실제 뒷면 학습 범위를 보증하지 않는다.

**정식 1대 파일럿은 A 기준선에서 중단했다.** 416의 후보 128개를 고정했지만 연결 밴드 50개 중 입력 SfM에 정규 거리 0.30 이내인 점은 0개였고, 가장 가까운 연결 후보도 1.229 떨어졌다. 축 방향 검증도 통과하지 못했다. 이 실행은 Validation 24뷰 참조를 열지 않았다. 별도 실패 진단에서는 후보를 모두 동결한 후 24뷰 참조를 열었다.

| 416 실패 진단 | 추가점 | 가설 영역 참조까지 평균 거리 | Precision / Recall |
|---|---:|---:|---:|
| A 정렬 템플릿 | 128 | 1.546 | 0 / 0 |
| B 잔차 MLP | 128 | 1.537 | 0 / 0 |
| C 짧은 보정 seed 0 | 128 | 1.534 | 0 / 0 |
| C 짧은 보정 seed 1 | 128 | 1.524 | 0 / 0 |
| C 짧은 보정 seed 2 | 128 | 1.525 | 0 / 0 |

가설 영역 참조는 10점뿐이었다. 거리 차이는 연결 실패를 해결하지 못했다. 게이트 구축 전에 3대에 대해 만든 초기 탐색 표도 따로 보관했다. 정식 3대 비교와 3DGS 렌더는 이제 고정된 입장 기준을 통과하기 전에는 실행하지 않는다. 캡처는 동일한 세 직교 투영으로 그린 점군이며 3DGS RGB 렌더가 아니다.

[1대 게이트](../runs/co3dv2_toybus_rear_completion_pilot/gated/pilot_gate.json) · [10대 입력 캡처](../runs/co3dv2_toybus_rear_completion_pilot/validation_input_views.jpg) · [A/B/C 실패 캡처](../runs/co3dv2_toybus_rear_completion_pilot/failure_diagnostic/416_57423_111044_comparison.png) · [실패 진단 CSV](../runs/co3dv2_toybus_rear_completion_pilot/failure_diagnostic/comparison.csv) · [보관 E 진단 CSV](../runs/co3dv2_toybus_rear_completion_pilot/archived_e_diagnostic/comparison.csv)


## 2026-12-16 · E2 학습 타깃과 증강 시 타깃 변경 감사

E2 학습은 입력 6뷰에서 계산한 SfM 점과 관측 특징을 조건으로, 후보 XYZ와 노이즈 크기마다 3성분 벡터를 예측한다. 지도에 사용한 24뷰 SfM 참조는 입력 6뷰 SfM 점에서 정규화 거리 0.12 이상 떨어진 점을 골라 중복을 줄여 만든다. 배치 절반은 참조점에 노이즈를 더한 좌표, 나머지 절반은 거리 범위를 제한한 보관 ALD 경로 좌표다. 양쪽 모두 같은 Gaussian mixture의 analytic score에 −σ를 곱한 벡터를 타깃으로 사용한다. 따라서 학습 손실은 후보의 XYZ 확률 분포에 대한 벡터 오차이며, 새 시점 렌더와 RGB 오차는 손실에 포함되지 않는다. [학습기](../experiments/sfm_ncsn/co3d_e2_score_domain.py) · [analytic score](../experiments/sfm_ncsn/co3d_e2_basic_distribution.py)

증강 입력 171개에서 동일한 24뷰 SfM 참조점 행을 추적했다. 후보 간격 필터 이전에 원래 6뷰 및 증강 6뷰 각각에 대해 정규화 거리 0.12 이상의 부족 참조점 집합을 만들고 교집합/합집합 비율을 비교했다. 중앙값은 전체 52.6%, 넓게 분산한 조합 65.2%(80개), 중간 연속 조합 41.7%(91개)였다. 타깃 변화에는 입력 SfM과 입력별 정규화 변화가 함께 반영된다. 이 결과는 증강이 조건과 그에 대응하는 지도 타깃을 함께 바꿨음을 보여주며, 성능 하락의 원인을 분리한 결과는 아니다.

## 2026-12-16 · NCSN 처음부터 재학습하는 입력 6뷰 증강 실험

목적은 학습 버스는 고정하고 입력 카메라 조합을 다양하게 보여주면, 새 버스의 고정 입력 6뷰에서 최종 E의 신규점 제안이 개선되는지 확인하는 것이다. 기존 E2는 객체마다 고정한 6뷰 SfM 조건을 이용했고, 이번 가설은 관측 방향 변화에 따라 달라지는 부족 영역을 더 많이 경험하면 조건을 활용하는 score를 학습할 수 있다는 것이다.

학습 객체 95개의 기존 24뷰에서 기존 입력 외에 넓게 분산된 6장 및 중간 연속 구간의 6장을 구성한다. 매 조합마다 입력 SfM·카메라 조건을 재구성하고, 동일 24뷰 SfM을 새 입력 좌표계로 변환해 새 SfM에서 0.12 이상 떨어진 점을 다시 산출한다. 기존 ALD 학습 경로도 같은 좌표계로 옮겨 기존 E 거리 제한을 적용한다. 새 조합에서 SfM 점을 32개 확보하지 못하는 등 입력 조건을 만족하지 못하면 그 슬롯에는 해당 객체의 원래 6뷰를 넣어 객체별 표본 가중치를 유지한다.

대조군은 기존 6뷰만, 증강군은 기존 입력과 두 추가 슬롯을 사용한다. 두 군 모두 기존 E 가중치를 가져오지 않고 같은 초기화 시드, 구조, 학습 목적 및 6,000 업데이트로 시작한다. 고정 Validation 10개 × 3 seed에서 같은 공통 필터, 필터 후 공통 개수의 부족 recall과 precision, 128점 채움 정도를 비교한다. 후보를 저장한 뒤 24뷰 참조를 열며 잠금 Test는 사용하지 않는다. Recall과 precision을 함께 보고 후보 단계에서 개선이 확인되면 후속 MVS 혼합 및 렌더 비교로 이어간다. 렌더 품질은 이번 종료 조건에 포함하지 않는다.

CPU 예비 실행에서 Train 2개와 4개 조합을 확인했다. 실물 조합 세 개가 통과했고 한 개는 SfM 21점이라 기존 입력으로 대체했다. 변환한 학습 입력과 시범 ALD 좌표를 써서 CPU Adam 업데이트 한 번을 확인했다. 전체 Train 95개에서 추가 조합 190개를 점검해 171개를 확보했고(분산 80, 중간 91) 19개는 원래 입력으로 대체했다. 대조군 95개와 증강군 285개 학습 슬롯 및 보관 ALD 경로의 좌표 변환을 검증했다. Validation 비교 코드는 보관 후보를 재사용한 60행 CPU 점검을 통과했다. 이후 완료 결과는 아래에 기록했다. 실행기 기본 경로는 `/tmp/ncsn-view-augmentation`이며 GPU 터미널에서는 `--prepare` 없이 실행한다. 최종 비교표는 `validation/paired.csv`다. [실행기](../experiments/sfm_ncsn/co3d_e2_view_augmentation.py)

### 6뷰 증강 학습 및 검증 완료

두 군 모두 6,000회의 유한 학습 스텝으로 완료했다. Validation 10객체 × 3 seed의 필터 후 후보를 저장된 좌표에서 다시 채점했고 60행 및 객체 균등 집계가 일치했다. Recall과 precision은 짝별 공통 점 수에서 계산했다.

| 지표 | 고정 6뷰 | 카메라 조합 증강 | 증강군이 앞선 객체 |
|---|---:|---:|---:|
| 부족 영역 recall | 1.006% | 0.669% | 3/10 |
| 생성점 precision | 3.872% | 2.573% | 1/10 |
| 평균 필터 통과점 | 128.00 | 125.73 | 0/10 |
| 128점 충족 | 30/30 | 24/30 | — |

이번 카메라 조합 증강은 고정 Validation에서 recall을 0.337%p, precision을 1.299%p 낮췄다. 결과는 이 증강 구성과 학습 seed에 한정된다. MVS 혼합 렌더 및 파인튜닝은 수행하지 않았다. 비교표, 검증 후보와 두 최종 체크포인트를 프로젝트에 보관했다. [짝 비교](../runs/co3dv2_toybus_e2_view_augmentation/paired.csv) · [seed별 결과](../runs/co3dv2_toybus_e2_view_augmentation/per_seed.csv)

## 2026-12-16 · MVS 유지와 독립 E 후보의 미확인 영역 배정

목적은 관측 깊이가 확인되지 않은 영역에서 독립 E 후보가 기존 MVS 배치에 추가 가치를 주는지 탐색하는 것이다. 가설은 관측으로 지지되는 MVS 점을 유지하고 일부 예산을 범주 prior에 배정하면 부족 참조 커버리지가 높아진다는 것이다. 기존 복셀 128점은 모든 군에서 유지하고 MVS 추가 128점, MVS 96점+복셀 후보 32점, MVS 96점+독립 E 후보 32점을 비교했다. E 후보는 seed 0의 보관된 최종 Geometry Gate 독립 생성 결과다. MVS 96점의 좌표는 두 혼합군에서 공통으로 보존했다.

선별은 입력 6뷰만 썼다. 3뷰 이상 일치한 MVS 깊이에서 후보와 같은 표면이 관측되거나 후보가 신뢰 깊이보다 앞서는 충돌이 있으면 예약 후보에서 제외했다. 신뢰 깊이 뒤로 투영되는 뷰 수와 기존 점까지 거리를 사용해 순위를 매겼다. 후보마다 정상 깊이를 얻지 못한 픽셀도 허용했다. 모든 객체에서 두 후보원이 동일하게 32점 예산을 채웠다. 선택을 저장한 후에만 24뷰 부족 참조에 접근했다.

| 객체 | MVS 128 | MVS 96 + 복셀 후보 32 | MVS 96 + 독립 E 후보 32 |
|---|---:|---:|---:|
| 416 | 6/78 | 5/78 | 5/78 |
| 121 | 8/1,488 | 11/1,488 | 7/1,488 |
| 606 | 58/621 | 54/621 | 51/621 |

입력 깊이 일치와 앞쪽 충돌이 모두 확인되지 않은 부족 참조에서 MVS / 복셀 예약 / E 예약은 각각 416에서 3/2/2개, 121에서 5/8/4개, 606에서 28/28/25개를 커버했다. 6뷰 모두에서 깊이 뒤 또는 화면 밖으로 판정된 부분은 별도로 집계했다. 이 분류는 입력 MVS 추정에 근거하므로 실제 가림의 정답으로 취급하지 않는다. 등록한 세 객체와 세 군의 같은 예산을 확인하고 종료했다. 이번 규칙에서 독립 E의 기하 이득은 관찰되지 않았다. 새 렌더와 파인튜닝은 수행하지 않았다. [실행기](../experiments/sfm_ncsn/co3d_toybus_mvs_e_proposals.py) · [배정 결과](../runs/co3dv2_toybus_mvs_e_proposals/allocation.csv) · [기하 비교](../runs/co3dv2_toybus_mvs_e_proposals/coverage.csv)

## 2026-12-15 · Toybus 416 입력 6뷰 MVS 커버리지

실험 ID는 `co3dv2_toybus_mvs_coverage_416`이다. 목적은 복셀 128점이 놓친 24뷰 SfM 부족 영역에 입력 6뷰의 깊이로 신규점을 배치할 수 있는지 확인하는 것이다. 여러 입력 시점이 같은 위치의 깊이를 지지하면 사용할 만한 후보가 생긴다는 가설을 검증했다.

6장 각각을 기준으로 나머지 5장을 사용하는 CPU 평면 스윕을 수행했다. 320×240 영상에서 역깊이 평면 160개와 7×7 정규화 패치 상관을 사용했다. 깊이 합의는 정규 좌표계 깊이 차이 0.03 이내와 왕복 재투영 오차 2픽셀 이내로 판정했다. 복셀 128점 모델의 입력 뷰 RGB·alpha 쌍은 보관본에서 찾지 못해, 합의 뷰 수와 깊이 오차로 순위를 매기고 기존 SfM·복셀 및 후보 사이의 최소 간격 0.045를 적용했다. 보관 RGB·alpha가 있으면 저alpha·저밝기 전경은 순위에만 반영하는 옵션을 준비했다.

| 단계 | MVS 후보 수 | 커버한 부족 참조점 |
|---|---:|---:|
| 복셀 128점 재현 | 0 | 0/78 |
| 여섯 시점의 깊이 후보 전체 | 384,830 | 39/78 |
| 기준 뷰를 포함해 2뷰 이상 깊이 일치 | 105,110 | 34/78 |
| 기준 뷰를 포함해 3뷰 이상 깊이 일치 | 21,971 | 27/78 |
| 기존 SfM·복셀 점과의 중복 제거 | 21,659 | 27/78 |
| MVS 후보끼리 최소 간격 적용 | 3,325 | 25/78 |
| 최종 추가 128점 | 128 | 3/78 |

후보와 단계별 인덱스를 저장한 뒤에만 Validation 24뷰 참조를 열었다. 입력 SfM에서 0.12 이상 떨어진 78개 참조 중 중심에서 0.08 이내인 참조를 커버한 것으로 채점했다. 중복 제거보다 128점 예산에서의 감소가 컸다. 6개 기준 시점과 7단계 채점을 확인하고 종료했다. 이 결과는 단일 객체의 기하 평가이며 RGB·PSNR 평가는 수행하지 않았다.

[CPU 실행기](../experiments/sfm_ncsn/co3d_toybus_mvs_coverage.py) · [단계별 CSV](../runs/co3dv2_toybus_mvs_coverage_416/coverage.csv) · [설정](../runs/co3dv2_toybus_mvs_coverage_416/config.json)

### 동일 후보의 공간 분산 재선별

동일한 3,325개 후보와 128점 예산에서 정규 좌표 간격 0.16의 셀마다 후보를 한 점씩 우선 배정했다. 셀 내부 순서는 기존 깊이 일치 순위를 따랐다. 기존 순위는 3/78, 기본 셀 배치는 4/78, 셀 원점을 각 축에서 0.08씩 옮긴 배치는 3/78을 커버했다. 기본 셀 기준으로 선택점이 포함된 셀 수는 98개에서 128개로 늘었지만, 부족 영역 커버리지의 이득은 작은 탐색 결과로 남았다. [공간 분산 비교 CSV](../runs/co3dv2_toybus_mvs_coverage_416/spatial_selection_audit/coverage.csv)

### 깊이 합의가 있는 부족 표면 우선 배정

같은 3,325개 후보, 기존 복셀 128점, 추가 128점 예산에서 깊이 일치 순위와 비교했다. 각 후보의 가중치는 다른 입력 뷰의 깊이 합의 비율과 기존 SfM·복셀 점까지의 거리를 곱해 정했다. 거리 가중치는 정규 거리 0.045에서 0, 0.12에서 1이다. 정규 거리 0.08 이내에 아직 반영되지 않은 후보의 가중치 합이 가장 큰 위치를 선택하고, 선택 반경의 가중치를 0으로 낮춘 뒤 반복했다. 순위를 정한 다음에만 24뷰 부족 참조를 채점했다.

부족 영역 커버리지는 기존 깊이 순위 3/78에서 우선 배정 6/78로 늘었다. 기존 커버 3개를 유지하고 3개를 새로 커버했다. 객체 416 한 개의 기하 탐색이며, 후속 3DGS 렌더와 RGB·PSNR 비교는 보류했다. [재선별 코드](../experiments/sfm_ncsn/co3d_toybus_mvs_select.py) · [짝 비교 결과](../runs/co3dv2_toybus_mvs_coverage_416/supported_gap_selection/coverage.csv)

### 동일 규칙의 Toybus 121·606 비교

416에서 정한 MVS 깊이 합의, 점 간격, 빈 표면 우선 순위의 임계값을 그대로 적용했다. 각 객체의 고정 입력 6장으로 MVS 후보를 생성했다. 기존 복셀 128점은 모든 조건에 동일하게 사용했다. 추가 복셀군은 보관 입력과 원래 seed 0 추출 규칙으로 재구성한 추가점 128개를 사용했다. 두 MVS군은 같은 중복 제거 후보 풀에서 각 128개를 선택했다. 입력 뷰 렌더 우선순위는 적용하지 않았고, Validation 24뷰 참조는 선별 후 채점에 사용했다.

| 객체 | 기존 복셀 128점 | + 복셀 128점 | + MVS 깊이 순위 128점 | + MVS 빈 표면 우선 128점 |
|---|---:|---:|---:|---:|
| 121 | 1/1,488 | 12/1,488 | 1/1,488 | 8/1,488 |
| 606 | 15/621 | 34/621 | 19/621 | 58/621 |

빈 표면 우선은 깊이 순위가 커버한 참조점을 모두 유지하며 121에서 7개, 606에서 39개를 더 커버했다. 추가 복셀 대비 121에서는 4개 적었고, 606에서는 24개 많았다. 중복 제거 후 전체 MVS 후보가 커버한 참조점은 각각 55개와 190개였다. 이 비교는 기하에 한정했고 RGB·PSNR은 평가하지 않았다. [121 결과](../runs/co3dv2_toybus_mvs_coverage_121/supported_gap_selection/coverage.csv) · [606 결과](../runs/co3dv2_toybus_mvs_coverage_606/supported_gap_selection/coverage.csv)

### E2 보정 128점과 MVS 128점의 동일 참조 비교

원래 256점 E2 좌표 파일을 확보하지 못해 같은 복셀 추가점, 보관 E2+coverage 6,000회 체크포인트, 결정적 이동 24회, 원래 기하 필터로 CPU에서 재구성했다. 최종 이동점 126·115·124개(416·121·606)는 당시 GPU 기록과 일치했다. 같은 코드로 별도 보관된 기존 복셀 128점의 E2 보정을 재현했을 때 GPU 좌표와의 최대 절대차는 \(4.77\times10^{-7}\)이었다. 추가점 자체의 원본 GPU 좌표 파일은 대조하지 못했다.

| 객체 | 기존 복셀 128점 + E2 보정 128점 | 기존 복셀 128점 + MVS 빈 표면 우선 128점 | E2 128점만 | MVS 128점만 |
|---|---:|---:|---:|---:|
| 416 | 1/78 | 6/78 | 0/78 | 6/78 |
| 121 | 6/1,488 | 8/1,488 | 9/1,488 | 7/1,488 |
| 606 | 23/621 | 58/621 | 12/621 | 43/621 |

총 128점 열의 E2는 기존 복셀 128점을 보정한 별도의 보관 후보이고, MVS는 기존 복셀 점을 포함하지 않고 동일한 선택 좌표만 채점한 참고군이다. 같은 SfM과 24뷰 부족 참조에서 비교했다. 렌더링은 수행하지 않았다. [실행기](../experiments/sfm_ncsn/co3d_toybus_mvs_vs_e2.py) · [비교 CSV](../runs/co3dv2_toybus_mvs_vs_e2_128/coverage.csv)

## 2026-12-15 · Toybus MVS 추가점 렌더 파일럿 준비

- **목적과 가설**은 입력 6뷰로 확인되는 표면의 빈 곳에 MVS로 점을 배치하면 새 시점 렌더가 개선되는지 검증하는 것이다.
- **근거**는 고정 128점 예산에서 빈 표면 우선 MVS가 E2 보정보다 세 객체 모두에서 부족 참조를 더 많이 커버한 결과다. 기하 이득이 RGB 이득으로 이어지는지는 별도로 측정한다.
- **검증**은 Toybus 416·121·606, seed 0에서 복셀 128점, 복셀 256점, 복셀 128점과 빈 표면 우선 MVS 128점을 비교한다. 공통 600회 체크포인트에서 같은 초기 속성 정책, 학습 순서 및 밀도 제어 설정으로 1,000회까지 최적화한다. 객체당 학습에 쓰지 않은 동일 40뷰를 채점한다. 후보는 기존 기하 비교에서 저장한 좌표를 사용한다.
- **판독**은 같은 256점 예산의 MVS 대 복셀을 주요 비교로 보고, 복셀 128점 대비도 기록한다. 전경 PSNR을 주 지표로 사용하고 SSIM, 객체별 차이, 평균·중앙값과 개선 객체 수를 함께 본다.
- **종료 조건**은 9개 조건, 360개 평가 행, 실제 삽입 수, 공통 체크포인트와 뷰 순서 및 짝 비교를 검증하는 것이다. 세 객체의 파일럿 결과로 판단한다.

CPU에서 고정 입력, 참조와 평가 뷰의 비중복, 체크포인트, 밀도 제어 일정, 128/256/256개 좌표를 확인했다. 실행 ID는 `toybus-mvs-render`이며 기본 출력은 `/tmp/toybus-mvs-render`다. [렌더 실행기](../experiments/sfm_ncsn/co3d_toybus_render_mvs.py)

### 2026-12-16 · GPU 렌더 완료

세 객체의 9개 조건과 객체당 40뷰를 완료했다. 아래 수치는 객체를 균등하게 평균했다.

| 신규점 배치 | 전경 PSNR (dB) | 전경 SSIM |
|---|---:|---:|
| 복셀 128 | 14.2825 | 0.55136 |
| 복셀 256 | 14.1758 | 0.52091 |
| 복셀 128 + 빈 표면 우선 MVS 128 | 14.5371 | 0.56715 |

MVS군은 같은 256점 복셀 대비 평균 PSNR +0.361 dB(2/3 개선), 평균 SSIM +0.04624(3/3 개선)였다. 객체별 PSNR 차이는 416 +0.829 dB, 121 +0.262 dB, 606 −0.007 dB였다. 기존 복셀 128점 대비로는 평균 PSNR +0.255 dB와 SSIM +0.01579였고, 두 지표 모두 세 객체에서 향상됐다. 이는 고정 6뷰, 세 객체, 단일 seed에서 얻은 렌더 결과다. [짝 비교](../runs/co3dv2_toybus_mvs_render/render_paired.csv) · [객체별 결과](../runs/co3dv2_toybus_mvs_render/render_per_object.csv)

공통 체크포인트, 실제 삽입 좌표와 수, 40뷰 순서를 확인했다. 최종 PNG 360장을 CPU에서 다시 채점해 객체별 결과와 짝 비교 수치가 일치하는 것을 확인했다. 결과표와 비교 이미지를 저장소에 보관했다. 저장 공간 할당량으로 체크포인트 복사본은 보관하지 못해 원본은 임시 실행 경로에 남았다. [검증 기록과 원본 체크포인트 해시](../runs/co3dv2_toybus_mvs_render/verification.json)

## 2026-12-13 · 입력 렌더 오차 기준 선택 이동 파일럿 완료

실험 ID는 `selective_displacement_render`다. 고정 Toybus 3개, 6뷰 입력, 객체당 동일 평가 40뷰, 삽입 128점으로 검증했다. 두 이동군 모두 정확히 16개 후보를 옮겼으며 후보 파일 해시, 9군·360뷰와 짝 비교를 확인했다. 평균 이동 거리(정규 좌표)는 무작위 0.3530, 오차 기준 0.3506이었다.

| 후보 배치 | 전경 PSNR (dB) | 전경 SSIM |
|---|---:|---:|
| Voxel | 14.5728 | 0.55313 |
| 무작위 16점 이동 | 14.1763 | 0.53955 |
| 입력 오차 기준 16점 이동 | 14.2333 | 0.53412 |

오차 기준군은 무작위 이동 대비 PSNR +0.057 dB(2/3 개선), SSIM −0.00543였다. Voxel 대비 PSNR −0.339 dB이고 세 객체 모두 하락했다(각각 약 −0.027, −0.917, −0.075 dB). 두 대조군을 함께 넘어야 하는 확대 기준에 미달했다. [짝 비교 표](../runs/co3dv2_toybus_e2_oracle_score/selective_displacement_render/render_paired.csv)

## 2026-12-13 · E2+coverage 이동량 절반 렌더 비교 완료

실험 ID는 `half_displacement_render`다. Toybus Validation 10객체의 seed 0에서 복셀, 수용된 E2 전체 이동, 복셀과 전체 이동 좌표의 중점에 필터를 다시 적용한 군을 비교했다. 세 군 모두 같은 객체별 40뷰와 128점 삽입 예산을 사용했다. 총 1,200행과 객체별 평균, 짝 차이, 승리 수, 중점·원래 위치와의 좌표 일치를 확인했다. 절반군과 전체군의 실제 평균 이동점 수는 113.3과 117.9개, 후보당 평균 이동 거리는 0.1500과 0.3149였다.

| 방법 | 전경 PSNR (dB) | 전경 SSIM |
|---|---:|---:|
| Voxel | 14.3597 | 0.45724 |
| E2 절반 이동 | 14.1504 | 0.45276 |
| E2 전체 이동 | 14.3785 | 0.46772 |

절반군은 전체군 대비 −0.228 dB(3/10 개선), SSIM −0.01496(2/10 개선)였다. 복셀 대비 −0.209 dB(4/10 개선), SSIM −0.00448(2/10 개선)였다. 중점으로 축소하고 다시 필터링한 이번 방법의 일관된 렌더 개선 근거는 얻지 못했다. 공식 Geometry Gate와 잠금 Test는 그대로 유지했다. [짝별 결과표](../runs/co3dv2_toybus_e2_oracle_score/half_displacement_render/render_paired.csv)

## 2026-12-13 · Toybus+Toytruck 학습 완료 및 렌더 중간 확인

실험 ID는 `category_transfer`다. 두 학습군 각각 6,000개 로그, 최종 체크포인트, 기하 90행 및 후보 파일 30개의 해시를 확인했다. 혼합군은 버스 단독 대비 부족 recall −0.289%p, 신규점 precision −1.172%p였다.

`category_transfer_render`는 9/10 객체에서 3개 군의 40뷰와 동일 체크포인트 및 128점 삽입을 확인했다. 잠정 혼합군−버스 단독 평균은 전경 PSNR −0.130 dB, SSIM +0.00814였다. 마지막 객체 `614_98401_197605`의 첫 렌더 시도는 1,000회 체크포인트 저장 이후 최종 지표 파일을 만들기 전에 끊겼다. 완료 기록은 당시 0바이트였고 원인은 미확인이다. [학습·기하 결과](../runs/co3dv2_toybus_e2_oracle_score/category_transfer/)

### 렌더 복구 및 최종 결과

사용자 터미널에서 저장 할당량 오류가 확인됐다. `--scratch`로 마지막 객체를 마친 뒤 최종 1,200행을 대상으로 객체별 동일 뷰, 128점 삽입, 객체 평균, 짝지은 평균·중앙값과 승리 수를 재확인했다. `recovery_completion.json` 및 최종 CSV와 비교 스틸 10개는 프로젝트 렌더 폴더에 있다.

| 방법 | 전경 PSNR (dB) | 전경 SSIM |
|---|---:|---:|
| Voxel | 14.3597 | 0.45724 |
| Toybus 단독 학습 | 14.2935 | 0.45967 |
| Toybus+Toytruck 학습 | 14.1408 | 0.46680 |

혼합군−버스 단독 PSNR는 평균 −0.153 dB, 중앙값 −0.062 dB였으며 SSIM은 평균 +0.00713, 중앙값 −0.00027이었다. 각 지표에서 5/10개가 개선됐다. 혼합군은 복셀 대비 PSNR −0.219 dB였다. 추가 트럭 8개, 고정 학습 예산 및 학습 seed 하나에서 일관된 개선은 확인되지 않았다. [최종 결과표](../runs/co3dv2_toybus_e2_oracle_score/category_transfer_render/render_paired.csv)

## 2026-12-13 · Toytruck 10개 전처리

실험 ID는 `co3dv2_toytruck_train10`이다. 24뷰 선택 과정에서 기존 이미지·마스크 전처리 조건에 실패한 프레임을 건너뛰었다. 사전에 고정한 Train 10개 중 8개의 6뷰 관측과 24뷰 부족 참조를 생성했다. 2개는 기존 6뷰 품질 조건을 넘지 못했다. [전처리 결과](../runs/co3dv2_toytruck_train10/manifest.json) · [학습 비교 설계](TOYTRUCK_TRANSFER_EXPERIMENT.md)

## 2026-12-13 · Toytruck 전처리 파일럿

실험 ID는 `co3dv2_toytruck_data_pilot`이다. 첫 이미지 ZIP에서 RGB·마스크·카메라가 모두 있는 프레임이 24장 이상인 공식 Train 시퀀스 93개를 찾았다. 고정 해시 순서의 첫 3개에 기존 E2 6뷰 관측과 24뷰 부족 참조 빌더를 적용했다. 2개에서 각각 179·1,323개의 6뷰 SfM 점과 716·1,532개의 부족 참조점을 얻었다. 1개는 24뷰에 선택된 프레임의 전경 면적이 기존 최소 기준에 못 미쳐 실패했다. 두 성공 시퀀스의 좌표 파일 해시, 유한성, 6뷰의 24뷰 내 포함을 확인했다. 모델 학습 및 렌더링 평가는 미실행이다. [개별 결과](../runs/co3dv2_toytruck_data_pilot/manifest.json)

## 2026-12-13 · DSM과 DSM+coverage의 held-out 렌더 비교 완료

실험 ID는 `coverage_ablation_render`다. RTX 3090에서 Validation 10객체, 고정 seed 0과 같은 128점 삽입 예산을 사용했다. 공통 600회 체크포인트에서 1,000회까지 최적화했다. 저장된 최종 1,200행을 다시 집계하고 30군 모두 설정에 기록된 객체별 동일 40뷰와 삽입 수 128을 확인했다.

| 비교군 | 전경 PSNR (dB) | 전경 SSIM |
|---|---:|---:|
| Voxel | 14.3597 | 0.45724 |
| Voxel+DSM | 14.1878 | 0.45340 |
| Voxel+DSM+coverage | 14.3785 | 0.46772 |

Coverage 추가군은 DSM 대비 +0.191 dB(6/10 개선)와 SSIM +0.01432(9/10 개선)를 기록했다. PSNR 차이 중앙값은 +0.012 dB였다. Voxel 대비 차이는 +0.019 dB(4/10 개선), SSIM +0.01048(7/10 개선)였다. 최대 개선 객체를 제외하면 Voxel 대비 평균은 −0.164 dB와 −0.00302였다. 이는 사후 민감도 분석이다. 최다 개선 사례도 예시 스틸의 지붕에서 심한 흐림과 늘어짐이 남았다. 입력에서 가려진 표면의 복원은 확인하지 않았다. 공식 Geometry Gate 판정은 이 보조 연구와 별개다.

[짝 비교](../runs/co3dv2_toybus_e2_oracle_score/coverage_ablation_render/render_paired.csv) · [최다 개선 객체](../runs/co3dv2_toybus_e2_oracle_score/coverage_ablation_render/comparisons/406_54420_105669.png) · [Voxel 대비 하락 객체](../runs/co3dv2_toybus_e2_oracle_score/coverage_ablation_render/comparisons/416_57423_111044.png)

기존 SfM 점으로 초기화하고 후보를 추가하지 않은 3DGS 결과를 같은 비교에 추가했다. 네 방법의 공통 체크포인트, 후속 학습 카메라 순서, 객체별 40뷰 및 삽입 수(0점 또는 128점)를 확인했다. SfM 기준선의 전경 PSNR·SSIM은 13.914 dB와 0.45605였다. DSM+coverage는 SfM 대비 +0.465 dB(9/10 개선), SSIM +0.01167(6/10 개선)였다. Voxel의 SfM 대비 PSNR 차이는 +0.446 dB였다. [객체별 지표와 비교 이미지](../runs/co3dv2_toybus_e2_oracle_score/coverage_ablation_render/with_sfm_baseline/)

## 2026-12-13 · DSM과 DSM+coverage 비교 완료

실험 ID는 `coverage_ablation`이다. [설계와 사전 판정 기준](VOXEL_COVERAGE_EXPERIMENT.md#dsm과-dsmcoverage-비교). RTX 3090에서 두 학습군 각각 6,000 updates와 Validation 10객체 × 3 seed × 3군을 완료했다. 30개 후보 파일의 해시와 유한한 128×3 좌표를 확인했다. 평가 90행에서 객체 평균, 짝별 차이, 승리 수와 최대 개선 객체 제외 평균을 재집계했다.

| 비교군 | 부족 참조 recall | 신규점 precision | 부족 참조 평균 거리 |
|---|---:|---:|---:|
| Voxel | 1.120% | 4.531% | 0.6619 |
| DSM | 1.837% | 7.135% | 0.7263 |
| DSM+coverage | 1.521% | 6.380% | 0.7220 |

DSM+coverage는 DSM 대비 recall −0.316%p(3/10 개선)와 precision −0.755%p(2/10 개선)를 기록했다. 평균 거리는 0.00436 감소했다(8/10 개선). Voxel 대비 recall은 +0.401%p였으나 두 대조군을 함께 요구하는 사전 판정 기준은 미충족이다. coverage 항 가중치는 0.1이며 단일 학습 seed와 Validation의 24뷰 SfM 참조에 한정된다. 잠금 Test는 사용하지 않았다.

첫/마지막 600 스텝에서 DSM 단독 loss는 7.001 → 4.034, 추가 손실군의 DSM 성분은 7.008 → 4.106, total은 7.875 → 5.018이었다. 두 로그의 연속 6,000행과 유한성을 확인했다. 추가 항은 2,970 스텝에서 양수였고 DSM과 추가 항을 합친 값은 저장 total과 최대 3.22×10⁻⁶ 차이였다. [짝 비교](../runs/co3dv2_toybus_e2_oracle_score/coverage_ablation/paired_comparison.csv) · [완료 기록](../runs/co3dv2_toybus_e2_oracle_score/coverage_ablation/completion.json)

## 2026-12-13 · E 중간 체크포인트 분포 적합 감사 설계

### 실험 계획

- **목적:** 확정 연구 Stage 2의 학습·일반화·샘플링 진단을 위해 이미 학습된 Toybus E 체크포인트의 변화 추이를 비교한다. 최종 6,000-step 결과는 기존 `score_domain_e`에 있으므로 다시 단독 실행하지 않고, 저장된 1,200·2,400·3,600·4,800·6,000-step 모델을 한 프로토콜에서 감사한다.
- **가설:** 학습이 진행되면서 Train DSM이 좋아져도 Validation DSM이나 직접 생성의 기하 품질은 같은 폭으로 개선되지 않을 수 있다. noise level별 오차와 궤적을 함께 보면 학습 부족, 일반화 간극, 샘플링 결과 간의 불일치를 구분하는 데 도움이 된다.
- **이론적 근거:** DSM은 각 noise scale에서 score 예측을 측정하고, 직접 생성 궤적은 같은 score를 ALD sampler에 적용했을 때 발생하는 누적 효과를 측정한다. 따라서 한 지표만으로 분포 학습과 생성 성능을 동일시하지 않는다. Train과 Validation을 분리하고 validation 참조는 모든 후보를 저장한 뒤에만 열어 평가한다.
- **검증 방법:** 고정 95 Train/10 Validation, 기존 E 조건·체크포인트·noise schedule·샘플러를 사용한다. 체크포인트마다 프로토콜 evaluation seed 0·1·2의 128점 궤적을 같은 seed로 짝지어 보관한다. 12개 noise level에서 고정된 세 noisy-target query seed와 생성 궤적 각각의 NCSN score를 24-view deficit 참조의 analytic mixture score와 비교한다. 생성 점은 기존 E2 input-only filter 통과 전후의 점 수와 기하 지표를 기록한다. 각 지표를 객체 macro 평균하며 loss는 마지막 100/500 step 평균을 저장한다. 학습, 모델 구조, 타깃, sampler, 후보 수 및 공식 Gate를 변경하지 않는다.
- **결과별 해석:** Train/Validation DSM이 함께 개선되고 생성 기하도 좋아지면 학습된 분포 및 샘플링이 함께 개선된 근거가 된다. Train만 개선되면 일반화 간극 가능성, 양 split의 DSM 개선에도 생성이 정체되면 sampler 또는 score-to-generation 누적 문제 가능성과 부합한다. 특정 noise 구간의 악화는 그 구간의 복원 오류로 기록한다. 이런 패턴만으로 인과 원인을 확정하거나 새로운 방법의 성능 향상을 주장하지 않는다. 필터 후 지표는 필터 통과 점 수가 달라질 수 있으므로 raw 결과와 함께 제시한다.
- **종료 조건:** 다섯 체크포인트 × 두 split에서 후보 생성과 참조 채점이 완료되고, 산출물 hash·행 수·요약을 검증하면 종료한다. 실행 실패나 자원 부족은 해당 단계와 누락 범위를 기록하며, 잠금 Test는 열지 않는다. 이 진단만으로 개선이 확인되지 않으면 추가 학습이나 sampler 변경 없이 결과 및 한계로 정리한다.

### 실행 및 산출물

CPU 사전 점검에서 고정 manifest의 95 Train/10 Validation, 다섯 체크포인트, 6,000 loss 행 및 24,000 restriction 행을 확인했다. 최초 GPU 실행에서는 후보 생성이 완료됐고 DSM score의 누락을 발견해 score-only 재평가를 준비했다. 실행기는 기존 후보 sampler·input-only filter·기하 평가를 재사용하며 참조점은 후보 파일을 모두 동결한 다음에만 읽는다. 체크포인트별 후보 생성은 evaluation seed 0·1·2, 각 seed당 12 noise level × 16 Langevin update로 총 302,400 sampler update다. 각 필터 적용은 해당 단일 128점 생성 draw만 처리하며 점을 보충하지 않아 filter 전후 점 수 차이를 그대로 기록한다.

예상 결과 위치는 `runs/co3dv2_toybus_e2_oracle_score/score_checkpoint_audit/`이며 주요 파일은 `config.json`, `completion.json`, `frozen_proposals.json`, `generation_per_object.csv`, `generation_summary.csv`, `ald_trajectories.csv`, `score_diagnostics.csv`, `score_summary.csv`, `loss_windows.csv`다. 기존 경로가 이미 있으면 덮어쓰지 말고 `--output`으로 새 실행 경로를 지정한다.

```bash
cd /home/20223154/NCSN_3DGS_RESEARCH_SPEC
PYTHONPATH=/usr/lib/python3/dist-packages OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/python -B -u \
  experiments/sfm_ncsn/co3d_e2_score_checkpoint_audit.py
```

실행기는 [co3d_e2_score_checkpoint_audit.py](../experiments/sfm_ncsn/co3d_e2_score_checkpoint_audit.py)다. 최초 GPU 실행 상태와 후속 score 평가 수정은 다음 항목에 기록한다.

### GPU 실행 및 score 감사 완료

사용자가 RTX 3090에서 후보 1,575개(5 checkpoint × 105 objects × 3 seed)를 생성했고, 1,713.7초가 걸렸다. manifest/checkpoint hash와 후보 hash를 확인했다. generation per object 3,150행, generation summary 20행, ALD trajectory 18,900행, loss window 5행이다.

첫 실행에는 noisy-target DSM 누락 오류가 있어 `--score-frozen`으로 저장된 후보를 재사용해 전체 score를 GPU에서 다시 계산했다. 이 복구에서는 **같은 noisy-target query가 생성 seed마다 세 번 반복 기록**됐다. 18,900개 고유 query key 각각의 세 행에서 score 수치가 완전히 동일함을 확인해 duplicate만 제거했고, 원본은 `score_diagnostics_raw_with_repeated_noisy_queries.csv`로 보존했다. 요약을 다시 계산한 값은 원래 요약과 최대 절대차 1.5×10⁻⁸ 이내였다. 따라서 추가 GPU 실행 없이 최종 canonical score 37,800행(생성점 18,900 + noisy-target 18,900), score summary 240행을 확보했다. 12 noise level 각각 3,150행이며 `score_repair.json`의 hash와 행 수를 확인했다.

학습 loss의 마지막 500 update 평균은 1,200 step 5.878에서 6,000 step 4.007로 낮아졌다. 하지만 score 적합도와 직접 생성은 같은 추세가 아니다. Noisy-target에서 Train score MSE는 `σ=0.449`에서 1.134→0.911, `σ=0.020`에서 2,532→2,308로 낮아졌다. Validation은 큰 noise `σ=6`의 MSE가 0.00300→0.00132로 감소했으나 작은 noise `σ=0.267`은 1,200→3,600→6,000에서 5.550→4.313→6.638, `σ=0.020`은 2,583→2,901→4,472로 악화했다. 작은 noise의 Validation cosine은 이 구간에서 상승해 MSE와 방향 정렬이 동일하게 움직이지 않았다. 이를 단순한 학습 실패나 방향 학습 부족 하나로 환원할 수 없다.

Raw 직접 생성의 deficit recall은 Train/Validation 각각 1,200 step 0.00632/0.00509, 2,400 step 0.00471/0.00359, 3,600 step 0.00710/0.00682, 4,800 step 0.00646/0.00510, 6,000 step 0.00639/0.00419였다. 3,600 step이 이 다섯 저장점에서 두 split 모두 가장 높았지만, 표본 10 Validation 객체의 탐색적 최고점으로 모델 선택 성능이나 일반화 개선을 주장하지 않는다. loss 감소와 직접 생성의 단조 개선은 일치하지 않았다. input-only filter는 raw 128점 중 평균 약 47–53% (Train), 58–64% (Validation)를 통과시켰으며, 필터 통과 후 후보 수가 줄어 deficit recall도 낮아지는 경향이 있었다. 동일 후보 예산을 통제하지 않았으므로 raw와 filtered 지표는 별개로 해석한다.

**해석:** 현재 체크포인트는 고 noise score를 개선하고 Train noisy-target MSE를 낮추지만, 낮은 noise Validation MSE와 생성 성능은 불안정하며 6,000-step이 3,600-step보다 낫지 않았다. 이는 “더 오래 학습하면 더 잘 생성한다”는 가정을 지지하지 않는다. 다만 한 Toybus 범주와 10개 Validation 객체의 관측이며, SFM deficit은 완전한 표면 GT가 아니다. 3,600-step 최고점은 사후 관찰이라 향후 공식 체크포인트 선택 기준으로 쓰지 않는다. 잠금 Test는 열지 않았다.

복구 재현 명령:

```bash
cd /home/20223154/NCSN_3DGS_RESEARCH_SPEC
PYTHONPATH=/usr/lib/python3/dist-packages OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/python -B -u \
  experiments/sfm_ncsn/co3d_e2_score_checkpoint_audit.py --score-frozen
```

GPU 재평가는 완료됐고 이후 CPU에서 검증된 중복 레코드만 제거했다. 수정된 runner는 앞으로 noisy-target query를 생성 seed마다 반복 계산하지 않으며 예상 행 수도 검사한다. 최초 집계 오류와 복구는 [이슈 기록](ISSUES.md)에 보존했다.

2026-11-19 기준 학습, 렌더링, 평가 실험을 실행하지 않았다. 환경 점검은 [HANDOFF](../HANDOFF.md)와 [이슈 기록](ISSUES.md)에 남겼다.

B0/B1/E1/E2는 명세서의 비교 방법 ID다. 실행 건에는 별도의 고유 ID를 부여하며 재시도도 독립 실행으로 기록한다. 실제 측정값, 미측정 항목, 실패한 단계와 원인을 구분한다. 설정과 측정 결과는 가능하면 각각 YAML/JSON 및 CSV/JSON으로 보존한다.

## 실행 기록 양식

- 실행 ID, 날짜, 상태, 비교 방법 ID
- 실험 목적 및 가설
- 코드 상태와 의존성, Python, PyTorch, GPU, 드라이버, CUDA
- 데이터셋 버전, 장면 분할과 입력·평가 뷰, 해상도
- 모델 구조, loss, hyperparameter, noise schedule 및 covariance, seed
- 초기·최종 Gaussian 수, iteration, 실행 명령 및 설정 파일 경로
- 사전 학습·추론·렌더링 최적화 시간과 peak GPU memory
- 체크포인트, 렌더링, 지표 파일 경로
- 실제 PSNR·SSIM·LPIPS와 측정 조건, 기하 평가 여부
- 비교 실행 ID, 조건 차이, 분석과 한계
- 실패 단계 및 증상, 확인된 원인 또는 원인 가설, 관련 이슈와 후속 실행 ID

## ENV-001 · PyTorch CUDA 점검

- 2026-11-19 환경 점검. 목적은 B0 실행 환경의 CUDA forward·backward와 NumPy 변환 가능 여부 확인이다. 데이터셋, 모델 학습 및 렌더링은 사용하지 않았다.
- 실행은 Codex 셸에서 `/usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/python -I -B -u scripts/check_torch_cuda.py`로 재현한다. Python 3.10.12, PyTorch 2.14.0+cu130, CUDA 빌드 13.0, NumPy 2.2.6을 관측했다.
- 결과는 **실패(종료 코드 1)**다. CUDA 장치는 0개였고 CUDA 텐서 생성 및 NumPy 배열 변환에 실패했다. 사용자 터미널의 `nvidia-smi`에서 확인한 RTX A5000의 PyTorch 연산 여부는 미측정이다. 관련 이슈는 ISS-001 및 ISS-005다.

## ENV-002 · 사용자 터미널 PyTorch CUDA 점검

- 2026-11-19 사용자 제공 출력. 기존 사전 설치 PyTorch 환경에서 `python -B -u scripts/check_torch_cuda.py`를 실행했다. 데이터셋, 학습 및 렌더링은 사용하지 않았다.
- Python 3.10.12, PyTorch 2.14.0+cu130, 빌드 CUDA 13.0, NVIDIA RTX A5000 1개에서 CUDA 순전파 14.0과 역전파 [2.0, 4.0, 6.0]이 기대값과 일치했다.
- NumPy 2.2.6 왕복 변환은 `Numpy is not available`로 실패했다. 시작 시 `_distutils_hack` 누락 경고가 있었으나 torch import는 완료됐다. CUDA 항목은 통과했고 전체 점검은 NumPy 실패로 미통과다.
- ENV-001의 Codex 셸과 달리 사용자 터미널에서 CUDA 장치가 보였다. NumPy 변환 실패는 두 환경에서 재현됐다. 관련 이슈는 ISS-001과 ISS-005다.

## ENV-003 · 사전 설치 NumPy 1.21.5 CPU 왕복

- 2026-11-19 Codex 셸. PyTorch 2.14.0+cu130을 유지하고 `importlib.metadata.distributions(name="numpy")`에서 1.21.5의 설치 경로를 찾아 해당 프로세스에서 NumPy만 우선 import했다.
- **통과.** NumPy 1.21.5, PyTorch 2.14.0+cu130에서 `torch.from_numpy(...).numpy().sum().item()`이 기대값 6.0을 반환했다. ENV-001/002의 기본 NumPy 2.2.6에서는 변환에 실패했다.
- CPU 배열 호환성만 측정했다. 이 조합의 GPU 연산과 3DGS 확장은 미측정이다. 관련 이슈는 ISS-001과 ISS-005다.

## ENV-004 · 사용자 터미널 CUDA와 NumPy 통합 점검

- 2026-11-19 사용자 제공 출력. 사전 설치 PyTorch 2.14.0+cu130에서 NumPy 1.21.5를 프로세스에 먼저 불러온 뒤 `scripts/check_torch_cuda.py`를 실행했다.
- RTX A5000에서 순전파 14.0, 역전파 [2.0, 4.0, 6.0], NumPy 왕복 6.0이 모두 기대값과 일치했다. `_distutils_hack` 경고는 출력됐으며 테스트 값에는 영향이 없었다. B0 및 rasterizer는 미실행이다.

## ENV-005 · CUDA 컴파일러 스모크 테스트

- Codex 셸에서 `nvcc -arch=sm_86 scripts/check_cuda_compiler.cu -o <임시 실행 파일>` 빌드에 성공했다. 실행은 장치가 없어 `no CUDA-capable device is detected`로 실패했다. GPU 터미널에서의 기대값은 42다. 이 테스트는 독립 CUDA 커널이며 3DGS 확장 호환성은 미측정이다.

## ENV-006 · 사용자 터미널 CUDA 컴파일 및 소스 접근 점검

- 2026-11-19 사용자 제공 출력. CUDA 컴파일러 probe를 RTX A5000에서 실행해 42를 확인했다. 공식 3DGS GitHub 아카이브에 대한 HEAD 요청은 HTTP 200이었다.
- PyTorch rasterizer 빌드, 공식 소스 다운로드, B0 학습은 이 점검에서 수행하지 않았다.

## ENV-007 · 공식 3DGS 소스 확보 및 rasterizer 빌드

- 2026-11-19 사용자 터미널에서 `python -B scripts/fetch_3dgs_sources.py`를 실행했다. 공식 3DGS `54c035f7834b564019656c3e3fcc3646292f727d`와 의존 소스 4개가 프로젝트에 확보됐다. [소스 매니페스트](../vendor/gaussian-splatting/SOURCE_MANIFEST.json)
- Codex 셸에서 PyTorch 2.14.0+cu130, CUDA Toolkit 13.0.88, 타깃 `sm_86`으로 프로젝트 내부 빌드를 시도했다. 첫 시도는 ccache 임시 디렉터리 쓰기 오류였고, 두 번째는 헤더의 `std::uintptr_t` 및 고정 폭 정수 타입 정의 누락으로 실패했다.
- 재시도는 `CUDA_HOME=/usr/local/cuda bash scripts/build_3dgs_rasterizer.sh <PyTorch Python 경로>`로 실행했다. ccache를 비활성화하고 CUDA 컴파일러에 `--pre-include cstdint`를 전달했다. 공식 소스는 수정하지 않았다.
- **컴파일 및 import 통과.** 빌드 종료 코드는 0이었다. `build/3dgs/rasterizer` 아래 생성된 확장을 로드했다. `python -B scripts/check_3dgs_rasterizer.py`는 CUDA 텐서 생성 단계에서 장치 접근 제한으로 중단됐다. GPU 렌더링 및 역전파는 사용자 터미널 검증 대기 중이다.

## ENV-008 · RTX A5000 rasterizer 순전파 및 역전파

- 2026-11-19 사용자 제공 출력. PyTorch 2.14.0+cu130 환경에서 `python -B scripts/check_3dgs_rasterizer.py`를 실행했다.
- **통과.** 가우시안 한 개를 32 × 32 이미지에 렌더링했다. 반경 6, 이미지 합계 18.556015014648438, opacity gradient 23.195030212402344가 관측됐다. 검사에서 중심, 화면 좌표, 불투명도 gradient의 유한성도 확인했다.
- 기본 NumPy 2.2.6 ABI 및 `_distutils_hack` 경고가 있었지만 이 검사는 NumPy 배열 변환을 사용하지 않았다. 데이터셋 학습 및 평가 결과는 없다.

## ENV-009 · simple-knn CUDA 13 빌드

- 2026-11-19 Codex 셸에서 공식 simple-knn을 CUDA 13.0.88, PyTorch 2.14.0+cu130, `sm_86`으로 빌드했다. 하위 모듈에서 `python -B setup.py build --build-base <project>/build/3dgs/simple-knn`을 실행했다. `CCACHE_DISABLE=1`, `TORCH_CUDA_ARCH_LIST=8.6`, `NVCC_PREPEND_FLAGS="--pre-include cstdint"`를 사용했다.
- 빌드 종료 코드는 0이었다. 새 확장에서 `distCUDA2`를 import했다. 사용자 GPU에서 거리 계산과 PLY 왕복은 아직 실행하지 않았다.

## ENV-010 · PLY 및 simple-knn 통합 확인

- 2026-11-19 사용자 터미널에서 `python -I -B scripts/check_3dgs_dependencies.py` 실행 결과. PyTorch 2.14.0+cu130, NumPy 1.21.5 및 프로젝트 내 SHA-256 검증된 plyfile 1.0.3 wheel을 사용했다.
- **통과.** PLY 좌표 왕복에 성공했다. RTX A5000에서 simple-knn의 거리 결과는 [1.0, 1.6666666269302368, 1.6666666269302368, 1.6666666269302368]이었다. `_distutils_hack` 시작 경고는 검사를 중단시키지 않았다.

## B0 준비 · 합성 COLMAP fixture

- Codex에서 `python -I -B scripts/run_b0_smoke.py --prepare-only`를 성공적으로 실행했다. 공식 COLMAP 로더로 중심 49개, 64 × 64 입력 이미지 9장, 학습 카메라 7개와 held-out 카메라 2개를 확인했다. 준비 출력은 `runs/B0-smoke-ywoy2qmh/config.json`이다.
- 별도 CPU 테스트 입력에서 PLY 검사와 두 렌더/GT 쌍의 PSNR·SSIM 집계를 검증했다. 이 테스트 값은 B0 학습 결과에 포함하지 않는다.
- 전체 B0 GPU 실행은 대기 중이다. fixture 초기 점은 합성 장면의 알려진 좌표이며, SfM 재구성 및 연구 비교용 지표를 평가하지 않는다. LPIPS는 이 smoke test에서 측정하지 않는다.

## B0-smoke-yjlhc7wu · 첫 GPU 스모크 테스트 실패

- 2026-11-19 사용자 터미널에서 `python -I -B -u scripts/run_b0_smoke.py` 실행. RTX A5000, PyTorch 2.14.0+cu130, NumPy 1.21.5, 고정 seed 0, 49 초기 점, 64 × 64 이미지, 학습 7뷰 및 평가 2뷰. 자세한 설정은 `runs/B0-smoke-yjlhc7wu/config.json`에 있다.
- 공식 학습 진입점이 데이터를 읽었으나 GPU에서 카메라 행렬을 역변환할 때 `libmagma.so.2`가 없어 중단됐다. 첫 iteration, 최종 checkpoint, 평가 렌더 및 지표는 없다. 실패 디렉터리를 보존했다.
- 후속 수정으로 카메라 초기화의 동일한 역행렬 계산을 CPU에서 수행한다. 카메라 수치 일치는 로컬 CPU 검사에서 검증했고 GPU 재실행은 대기 중이다. 관련 이슈는 ISS-010이다.

## B0-smoke-sfqpzqpi · 첫 GPU 학습 및 렌더링 통과

- 2026-11-19 사용자 GPU 터미널에서 `python -I -B -u scripts/run_b0_smoke.py` 실행. RTX A5000, PyTorch 2.14.0+cu130, NumPy 1.21.5, seed 0, 64 × 64 합성 장면, 학습 7뷰 및 평가 2뷰, 20 iterations. 가우시안 수는 초기 49개, 최종 49개였다.
- **통과.** 저장된 PNG 두 쌍의 평균 PSNR은 **17.52996 dB**, SSIM은 **0.698857**이었다. 학습 중 GPU 직접 평가의 PSNR은 17.63555 dB로 별도 기록한다. LPIPS는 미측정이다.
- 러너가 측정한 학습 구간은 4.167초였고 PyTorch 최대 할당량은 10,274,816바이트(9.80 MiB)였다. 렌더링 및 지표 집계는 이 구간 밖이다.
- checkpoint, 최종 PLY, 렌더/GT 두 쌍 및 저장된 요약을 확인했다. 카메라 CPU 역행렬 수정이 적용된 소스의 SHA-256은 실행 설정과 일치했다. 합성 점을 사용한 실행 경로 검증이며, 연구용 SfM 기준선 비교는 아직 수행하지 않았다. [설정](../runs/B0-smoke-sfqpzqpi/config.json) · [결과](../runs/B0-smoke-sfqpzqpi/results.json)

## B0-bonsai-pilot-9mw9pxve · 실제 장면 준비 검사

- 2026-11-19 Codex에서 `python -I -B -u scripts/run_b0_bonsai.py --prepare-only` 실행. 공식 3DGS COLMAP 로더로 학습 255뷰, 평가 37뷰, 초기 SfM 206,613점을 확인했다. 정확한 분할과 COLMAP 파일의 SHA-256을 기록했다. [설정](../runs/B0-bonsai-pilot-9mw9pxve/config.json)
- **데이터 준비 통과.** GPU 학습, PLY 출력, 평가 렌더와 지표는 이 실행에서 수행하지 않았다. 예정 설정은 1,000 iterations, 원본 `images_4` 크기, default optimizer, seed 0이다.

## B0-bonsai-pilot-nk7zmog6 · bonsai 단축 B0 완료

- 2026-11-19 사용자 터미널에서 `python -I -B -u scripts/run_b0_bonsai.py` 실행. RTX A5000, PyTorch 2.14.0+cu130, NumPy 1.21.5, 780×520, 학습 255뷰·평가 37뷰, seed 0, 1,000 iterations, 공식 COLMAP 점군과 upstream 기본 optimizer 사용.
- **통과.** 초기·최종 Gaussian 206,613 → 326,050개. 저장된 평가 렌더 PSNR 25.77975 dB, SSIM 0.858391, LPIPS 미측정. 학습 구간 45.698초, PyTorch 최대 GPU 할당량 649,704,960바이트(619.6 MiB).
- 체크포인트, 최종 PLY, 렌더 37장과 원본 37장, 결과 JSON 및 뷰별 매핑을 확인했다. 단축 baseline으로 기록하며 논문 설정 재현 및 NCSN 비교는 별도다. [설정](../runs/B0-bonsai-pilot-nk7zmog6/config.json) · [결과](../runs/B0-bonsai-pilot-nk7zmog6/results.json)

## TOY-ISO-001 · 등방성 r=1 수치 확인

- 2026-11-19 NumPy CPU 계산. 예시 σ=0.1, r=1, ray (1, 2, 3) 단위 정규화, seed 0, 표준정규 잡음 100,000개, 동일 난수 score 배열을 사용했다.
- 이론상 분산은 각 축 0.01, 총 에너지는 0.03이었다. 표본 평균 에너지는 0.0300668126364였다. 같은 난수의 잡음 벡터가 등방성 공식과 정확히 일치했고 두 DSM 값은 3.0337723977974353으로 일치했다.
- 수식 검사만 실행했다. 해당 DSM 값은 학습 성능 지표가 아니며 3DGS B0와 별도다.

## NCSN-iso-toy-oks1pa8_ · 등방성 NCSN toy 학습

- 2026-11-19 `python -I -B -u scripts/run_ncsn_isotropic_toy.py`를 PyTorch 2.14.0+cu130 환경에서 실행했다. CPU 1스레드, 학습 seed 0과 평가 seed 1, 고정 합성 학습 점 4,096개, 별도 합성 평가 점 16,384개. 원점 중심 3D Gaussian의 축별 표준편차는 0.4, 0.65, 1.0이다.
- 두 은닉층(64, 64)의 noise-conditioned MLP, Adam 0.001, 3,000 steps, batch 256. `x_noisy`와 `log σ`에서 표준정규 noise를 예측하고 `-ε_hat/σ`로 score를 얻었다. 네 σ의 공분산은 각각 σ²I다. GPU 및 CUDA 연산은 사용하지 않았다.
- **통과.** 네 σ에서 모두 좌표 RMSE가 감소했다. DSM 첫 100단계 평균 1.99092, 마지막 100단계 평균 1.67885, CPU 학습 시간 5.914초. 체크포인트 재로딩 결과도 저장된 지표와 동일했다.

| σ | noisy RMSE | NCSN 보정 RMSE | 해석적 보정 RMSE | 감소율 | score 평균 cosine |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.2 | 0.19969 | 0.18905 | 0.18878 | 5.33% | 0.98885 |
| 0.4 | 0.39939 | 0.33479 | 0.33391 | 16.18% | 0.99374 |
| 0.8 | 0.79878 | 0.51127 | 0.50870 | 35.99% | 0.99826 |
| 1.2 | 1.19817 | 0.60101 | 0.59660 | 49.84% | 0.99845 |

- 점 단위 합성 Gaussian과 이미 본 noise 수준에서 수행한 독립 표본 평가다. 이미지 조건, 낯선 실제 장면, 3DGS 초기화, PSNR·SSIM·LPIPS 및 비등방성 모델은 평가하지 않았다. [설정](../runs/NCSN-iso-toy-oks1pa8_/config.json) · [결과](../runs/NCSN-iso-toy-oks1pa8_/results.json)

## geometry-bonsai-1da9n94q · COLMAP 기하 검증

- 2026-11-19 `python -B -u scripts/check_bonsai_geometry.py`를 CPU에서 실행했다. 단축 B0의 학습 분할에서 고르게 고른 8개 카메라와 seed 0으로 뽑은 카메라당 COLMAP 관측 128개를 사용했다. 이 뷰는 기하 점검 표본이다. sparse-view 비교 분할은 미확정이다.
- **통과.** 780×520에서 1,024개 대응점 모두 양의 깊이 및 프레임 안이었다. COLMAP 관측 픽셀 대비 재투영 오차 중앙값 0.19760픽셀, 95백분위 0.60621픽셀. 투영 픽셀에서 되돌린 단위 ray와 중심–점 방향의 최대 L2 차이는 4.48e-16이었다. 합성 사례에서 경계·카메라 뒤·깊이 0 mask도 통과했다.
- COLMAP 원본 pinhole의 주점은 프레임 중앙에 있었다. 프레임 mask가 가림을 판정하는 것은 아니다. 이미지 특징 샘플링, 실제 장면에서의 NCSN 학습, 초기화 및 렌더링은 이 실행에 포함하지 않았다. [결과](../runs/geometry-bonsai-1da9n94q/results.json)

## NCSN-iso-bonsai-9ptcvz6h · 실제 장면 가우시안 좌표 보정 비교

- 실행은 PyTorch 환경의 `python -I -B -u scripts/run_ncsn_bonsai_pilot.py`다. CPU 1스레드, B0-bonsai-pilot-nk7zmog6의 최종 PLY를 teacher로 사용했다. 유한한 Gaussian 중심에서 무작위로 뽑은 학습 4,096점과 별도 평가 2,048점은 PLY 행 ID 기준으로 겹치지 않는다. 두 집합은 같은 장면에 속하며 인접 점을 포함할 수 있다.
- B0 학습 분할의 카메라 8장만 이미지 조건에 사용했다. noisy 중심을 축소 이미지에 투영해 bilinear RGB를 샘플링하고, 유효한 뷰의 RGB 평균·분산·비율을 사용했다. 좌표 전용 대조군은 같은 입력 크기와 가중치 초기화에서 이미지 특징 7개를 0으로 받았다. 두 모델은 동일한 perturbation, 배치 순서, Adam 0.001, 3,000 steps, batch 256, MLP 64·64, 등방성 `σ²I`를 사용했다.
- 학습점에서만 계산한 중앙 좌표와 중심으로부터의 거리 중앙값으로 정규화했다. 각 잡음 수준에서 학습 점당 8개, 평가 점당 4개의 독립 교란을 사용했고, 두 모델에 같은 평가 입력을 제공했다. 표의 RMSE는 teacher 중심에 대한 world 좌표 오차다.

| 정규화 σ | noisy 입력 | 좌표만 | RGB 조건 | RGB의 좌표 전용 대비 RMSE 감소율 |
| ---: | ---: | ---: | ---: | ---: |
| 0.02 | 0.13086 | 0.12805 | 0.12780 | +0.19% |
| 0.05 | 0.32679 | 0.29736 | 0.29686 | +0.17% |
| 0.10 | 0.65283 | 0.53096 | 0.53332 | −0.45% |
| 0.20 | 1.29699 | 0.95982 | 0.97370 | −1.45% |

- 두 모델 모두 네 수준에서 noisy 입력 대비 RMSE를 줄였고, RGB 추가의 이점은 일관되지 않았다. 잡음이 커질수록 평균 유효 투영은 4.12→2.71뷰로 감소했다. 이는 가림 판정이나 원인 분석 결과가 아니다. 특징 준비 약 0.61초, 두 모델 학습 합계 약 15.10초. 단일 seed, 동일 장면 teacher, 단순 RGB 특징 실험이며, 독립 장면 일반화, 실제 초기화 오차, 3DGS 렌더링 품질은 미측정이다. [설정](../runs/NCSN-iso-bonsai-9ptcvz6h/config.json) · [결과](../runs/NCSN-iso-bonsai-9ptcvz6h/results.json)

## bonsai-B1-E1-e7lfa7ky · 전체 장면 초기화 비교 준비

- `python -I -B -u scripts/run_bonsai_isotropic_comparison.py --prepare-only` 실행. 학습 사진 8장과 같은 평가 사진 37장, 780×520, seed 0, 초기 점 각 4,096개, 동일 초기 회색 및 1,000회 3DGS 최적화를 설정했다. 이 실행은 준비 단계이며, 3DGS 학습은 수행하지 않았다.
- B1은 학습 카메라에서 정한 동일 관측 범위에 균일 샘플을 생성했다. E1은 그 후보에서 좌표 전용 등방성 NCSN을 사용해 4개 σ 수준에서 8단계씩 Langevin 이동을 적용했다. 상자 밖 후보와 2개 미만 입력 프레임으로 투영되는 후보는 거부했다. 카메라와 뷰 분할이 양 군에서 동일하며 3DGS의 공식 로더가 의도한 뷰와 점 수를 읽는 것을 확인했다.
- 초기 점 수는 양쪽이 같고 정확히 중복된 점은 없었다. 유효 입력 투영은 점당 B1 4.26뷰, E1 6.25뷰였다. 16³ 격자 점유 셀은 B1 2,231개, E1 1,455개로 감소했다. E1의 초기 후보 대비 중앙 이동 거리는 world 좌표에서 2.11846이었다. 이 수치는 시야 조건과 공간 집중도이며 물체 표면 또는 렌더링 정확도가 아니다.
- 동일 `bonsai`의 dense-view B0 점군으로 학습한 score를 사용한 연결 검증이다. B1과 E1의 비교는 전체 sampler 효과를 측정하며, score의 drift만 분리하려면 동일 sampler의 score-off 대조가 필요하다. GPU checkpoint, 평가 렌더, PSNR·SSIM은 아직 없다. [설정](../runs/bonsai-B1-E1-e7lfa7ky/config.json)
- 참고 진단으로 score 학습에 사용한 teacher 중심 4,096개까지의 최근접 거리도 계산했다. 중앙값은 B1 1.356, E1 0.541 world 단위였다. 최대 학습 σ 이내에 있는 비율은 48.12%와 87.92%였다. 학습 표본에 대한 거리이며 독립적인 3D 정답 오차로 해석하지 않는다. [진단](../runs/bonsai-B1-E1-e7lfa7ky/initial_support_diagnostics.json)

## bonsai-B1-E1-e7lfa7ky/gpu-1negyayk · 전체 장면 B1/E1 비교 완료

- 사용자 RTX A5000에서 `python -I -B -u scripts/run_bonsai_isotropic_comparison.py --run-id bonsai-B1-E1-e7lfa7ky` 실행. 학습 8뷰, 평가 37뷰, 해상도 780×520, seed 0, 초기 후보 4,096개와 후속 1,000회 3DGS 최적화를 공유했다. E1은 같은 후보를 등방성 NCSN sampler로 이동했다.
- B1 평균 PSNR **11.90043 dB**, SSIM **0.371151**. E1 평균 PSNR **12.30163 dB**, SSIM **0.384731**. E1−B1은 **+0.40119 dB**, **+0.013579**였다. E1이 더 높았던 평가 뷰는 PSNR 20/37, SSIM 22/37이다. LPIPS는 미측정이다.
- 초기 → 최종 가우시안 수는 B1 4,096 → 8,648개, E1 4,096 → 7,399개였다. 3DGS 학습 구간은 B1 18.69초, E1 14.38초였다. 타이밍은 각 실행 한 번이며 E1 최초 점군 생성 시간은 별도다.
- 각 모델의 checkpoint, PLY, 렌더·GT 37쌍과 뷰 ID 매핑을 확인했다. 같은 장면의 dense-view teacher와 단일 seed를 사용한 연결 검증이다. RGB 조건 효과, 비등방성 효과, 독립 장면 재현성과 score-only drift 기여는 이번 비교에 포함되지 않았다. [비교 JSON](../runs/bonsai-B1-E1-e7lfa7ky/gpu-1negyayk/comparison.json)

## bonsai-E1-E2-_ztddng4 · 비등방성 r=2 준비

- `python -I -B -u scripts/run_bonsai_anisotropic_comparison.py --prepare-only` 실행. 같은 `bonsai`의 teacher 학습점 4,096개로 E1(r=1)과 E2(r=2)를 동일한 XYZ·log σ·고정 카메라 ray 조건, MLP 64·64, Adam 0.001, 3,000 steps, batch 256으로 학습했다. 학습에서 독립 최대 σ 등방성 교란으로 anchor를 만들고, 샘플링에서는 공통 랜덤 초기 후보의 anchor에서 ray를 한 번 계산했다. 입력 사진이나 teacher 렌더의 RGB는 사용하지 않았다.
- 공분산 trace가 수식상 두 방식 모두 3이었다. 10만 개 표준정규 표본에서 r=2의 trace는 3.00632였고 r=1은 항등 변환과 정확히 일치했다. r=2의 이론 분산 배율은 ray 방향 2, 수직 두 축 각각 0.5다.
- B1/E1 실험의 후보 4,096개, seed 및 8 학습 뷰와 37 평가 뷰를 재사용했다. E1/E2의 초기 점군을 준비해 공식 로더 검증과 비중복·유한성 확인을 완료했다. 유효 투영은 E1 5.83뷰, E2 6.26뷰였다. 16³ 공간 격자 점유는 E1 1,695셀, E2 1,502셀이었다.
- **두 NCSN의 CPU 학습과 초기 점군 생성 완료.** 후속 GPU 3DGS 학습, 37뷰 렌더링, PSNR·SSIM은 대기 중이다. 이전 E1은 ray 입력을 사용하지 않아 이번 통제 비교의 E1 점수로 재사용하지 않는다. 단일 seed 및 같은 장면 teacher의 연결 실험이다. [설정](../runs/bonsai-E1-E2-_ztddng4/config.json)

## bonsai-E1-E2-_ztddng4/gpu-re_o2g9l · 비등방성 r=2 렌더링 비교 완료

- 사용자 RTX A5000에서 `python -I -B -u scripts/run_bonsai_anisotropic_comparison.py --run-id bonsai-E1-E2-_ztddng4` 실행. 동일 8장 학습, 37장 평가, 780×520, seed 0, 초기 후보 4,096개, 1,000회 3DGS 최적화 및 잡음 공분산 trace를 적용했다. 두 NCSN 모두 고정 ray를 입력받았다.
- E1(r=1)은 평균 PSNR 12.13105 dB, SSIM 0.383006이었다. E2(r=2)는 평균 PSNR 12.15467 dB, SSIM 0.381921이었다. E2−E1 평균은 +0.02362 dB, −0.001085다. E2 우세 뷰는 PSNR 15/37, SSIM 17/37이었다. LPIPS는 미측정이다.
- 최종 Gaussian 수와 학습 시간은 E1 7,195개·17.38초, E2 7,407개·13.99초였다. 이는 개별 단일 실행이며 NCSN 훈련과 초기화는 별도다. 두 체크포인트, PLY와 렌더·원본 37쌍, 뷰별 매핑 및 평균 지표를 대조했다.
- 이번 동일 장면·단일 seed 조건에서 비등방성의 일관된 품질 향상을 확인하지 못했다. 3D 정답 위치 오차, 다중 seed 및 새 장면은 미평가다. [비교 결과](../runs/bonsai-E1-E2-_ztddng4/gpu-re_o2g9l/comparison.json)

## bonsai-E1-E2-b0-views-b6fanuh1 · 255뷰 초기화 준비

- 2026-11-20에 PyTorch 2.14.0+cu130과 NumPy 1.21.5로 `OPENBLAS_NUM_THREADS=1 python -I -B -u scripts/run_bonsai_anisotropic_comparison.py --match-b0-views --prepare-only`를 실행했다. B0와 동일한 학습 255장과 평가 37장, 780×520 크기, 카메라 파일 해시 및 seed 0을 확인했다. 후속 반복 수는 B0와 같은 1,000회다. 두 모델은 이전 8뷰 실험의 후보 4,096개와 범위를 공유하며, ray와 frustum 조건은 255개 학습 카메라로 계산했다.
- CPU score 모델 2개를 총 55.84초에 학습했다. E1/E2의 유한한 고유 초기점 4,096개씩과 체크포인트를 확인했다. 공식 COLMAP 로더에서 저장 초기점과 뷰 목록을 대조했다. 초기점당 평균 유효 투영은 E1 179.10뷰, E2 195.90뷰다. 이는 양의 깊이와 프레임 범위 검사 결과다. 8뷰 기준의 ray 배정은 저장값과 정확히 일치했다. 모의 GPU 실행에서 기존 B0 지표의 평가 뷰 매핑 및 차이 계산을 확인했다. [설정 및 초기 진단](../runs/bonsai-E1-E2-b0-views-b6fanuh1/config.json)
- 실제 `--run-id bonsai-E1-E2-b0-views-b6fanuh1` 실행은 Codex 셸의 CUDA 점검에서 코드 1로 종료됐다. GPU 3DGS 최적화, 렌더, PSNR·SSIM·LPIPS는 미실행이다. [ISS-001](ISSUES.md#iss-001--현재-셸의-nvidia-드라이버-통신-실패)

## 2026-11-20 · 255뷰 E1/E2 산출물 및 기존 렌더 영상 확인

- `runs/bonsai-E1-E2-b0-views-b6fanuh1`의 설정, 초기 점군 및 NCSN 체크포인트 2개를 확인했다. 설정상 E2는 E1보다 초기 점당 유효 투영 뷰가 많았고(195.90 대 179.10), 16³ 격자 점유 셀은 적었다(1,554 대 1,814). 유효 투영은 양의 깊이와 프레임 범위 기준이며, 가림이나 표면 정확도는 측정하지 않았다. 작업공간에 해당 실행의 `gpu-*` 및 `comparison.json`이 없어 255뷰 PSNR·SSIM은 미확인이다. [설정](../runs/bonsai-E1-E2-b0-views-b6fanuh1/config.json)
- 기존 실행 B0-bonsai-pilot-nk7zmog6과 bonsai-E1-E2-_ztddng4/gpu-re_o2g9l의 E2 미리보기는 `ffprobe`로 각각 H.264, 780×520, 5 fps, 37프레임, 7.4초임을 확인했다. `ffmpeg -v error -xerror -i <영상> -f null -`로 두 영상의 전체 디코딩이 통과했다. [255뷰 B0 영상](../runs/B0-bonsai-pilot-nk7zmog6/heldout-preview.mp4) · [8뷰 E2 영상](../runs/bonsai-E1-E2-_ztddng4/gpu-re_o2g9l/E2-anisotropic-r2/heldout-preview.mp4)

## 2026-11-21 · 8뷰 기존 실험의 CPU 재현 및 스모크

- `--prepare-only`로 `bonsai-B1-E1-r2xttbtq`와 `bonsai-E1-E2-la2v0vp_`를 새로 준비했다. 전자는 기존 좌표 체크포인트를 로드했고, 후자는 두 ray 모델을 3,000단계씩 다시 학습했다. B1·좌표 E1·ray r=1과 r=2의 각각 4,096점 및 ray가 저장 배열과 정확히 일치했다.
- `check_ncsn_refinement.py --legacy-preparations bonsai-B1-E1-r2xttbtq bonsai-E1-E2-la2v0vp_`에서 세 체크포인트의 순전파, 입력과 파라미터의 유한한 비영 gradient, (g=0,0.25,1)에서 두 공분산의 drift·확률항을 검사했다. 기존 GPU 저장 PNG 37쌍씩에서 B1 11.90043/0.371151, 좌표 E1 12.30163/0.384731, ray r=1 12.13105/0.383006, ray r=2 12.15467/0.381921의 PSNR·SSIM을 다시 계산했다. 기존 결과·설정·체크포인트·NPZ 39개 해시를 변경 전후 대조했다. [결과](../runs/NCSN-refinement-smoke-ch6zb0as/results.json)
- Python 3.10.12, PyTorch 2.14.0+cu130, NumPy 1.21.5, CPU 1스레드. 이번 셸의 GPU 진입 시도는 CUDA 가용성 확인에서 종료했다. 새 GPU 학습 및 렌더는 생성되지 않았다.

## bonsai-refinement-073tmril · Score-off 및 Adaptive 초기화 준비

- seed 0, 8 입력 / 37 평가 뷰, 초기 후보 4,096개. 세 legacy 체크포인트를 재사용했다. r=1 좌표·ray score-off 경로는 동일 배열과 수락률을 냈다. r=1/r=2 score-off의 평균 입력 투영 수는 4.202/4.685, score-on ray r=1/r=2는 5.834/6.260이었다. B1은 4.263이었다.
- (g=1-c)의 중앙값은 0.790, 범위는 0.122~0.996이었다. 전체 중앙 이동량은 r=1 1.933→1.730, r=2 2.035→1.793 world 단위였다. 상위 신뢰도 사분위는 1.690→1.297과 1.684→1.279였다. 이 수치는 입력 카메라와 후보 위치에 따른 이동 진단이다. [설정](../runs/bonsai-refinement-073tmril/config.json) · [결과](../runs/bonsai-refinement-073tmril/results.json)

## bonsai-teacher-source-8xee2abd · Teacher 출처 대조 초기화 준비

- 첫 SIFT 전역 매칭 시도는 공통 탐색 범위에 18점만 남아 훈련 전에 종료했다. 후속 실행은 알려진 포즈에서 양쪽 epipolar 거리를 2픽셀로 제한하고 양방향 ratio test를 적용했다. 필터 통과 915쌍, feature 재사용 제외 후 831점, 공통 범위 안 357점을 얻었다. 선택 357점의 두 입력 뷰 중 최대 재투영 오차 중앙값은 0.301픽셀이었다. [첫 시도 실패 기록](../runs/bonsai-teacher-source-u5mkxxg6/failure.json)
- 동일 후보/카메라/정규화 및 seed에서 dense 357점과 sparse 357점의 r=1·r=2 모델을 각각 학습했다. CPU 학습은 두 비율 합계 dense 14.89초, sparse 12.60초였다. 중심의 평균 입력 투영 뷰는 dense에서 6.449·6.818, sparse에서 5.144·5.606이었다. 포즈는 전체 COLMAP 등록을 공유한다. 투영 수와 재투영 잔차로 독립적인 표면 오차를 추정하지 않았다. [설정](../runs/bonsai-teacher-source-8xee2abd/config.json) · [결과](../runs/bonsai-teacher-source-8xee2abd/results.json)

## 2026-11-21 · 8뷰 RTX A5000 렌더링 결과

두 실행은 seed 0, bonsai 입력 8장·평가 37장, 780×520, 초기 가우시안 4,096개, 3DGS 1,000 iterations와 기본 density control을 사용했다. 두 GPU 설정에서 PyTorch 2.14.0+cu130 및 NumPy 1.21.5를 확인했다. 13개 군의 checkpoint와 최종 PLY, 군별 37개 렌더·GT 파일명 및 입력 뷰 매핑을 대조했다. 뷰별 JSON에서 다시 계산한 평균은 비교 JSON과 일치했다. LPIPS는 미측정이다.

### bonsai-refinement-073tmril/gpu-d09i4u9i · Score-off 및 Adaptive

| 비교군 | PSNR (dB) | SSIM | 최종 Gaussian | 학습 (s) | 최대 PyTorch 할당 (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| B1 랜덤 | 11.60016 | 0.367485 | 8,600 | 21.34 | 143.7 |
| E1 좌표 등방성 | 12.38154 | 0.384223 | 7,390 | 15.71 | 143.2 |
| E2 Ray 등방성 | 12.01518 | 0.379529 | 7,352 | 15.96 | 143.2 |
| E3 Ray 비등방성 | 12.21222 | 0.383851 | 7,337 | 15.83 | 142.2 |
| Score-off r=1 | 11.73647 | 0.370658 | 8,828 | 15.62 | 143.9 |
| Score-off r=2 | 11.84431 | 0.370743 | 8,362 | 16.41 | 144.2 |
| E4 Adaptive 등방성 | 11.98748 | 0.380609 | 7,492 | 15.94 | 143.7 |
| E5 Adaptive 비등방성 | 12.23067 | 0.385979 | 7,505 | 16.31 | 143.2 |

- Score-off도 B1보다 평균 PSNR이 +0.136 dB(r=1), +0.244 dB(r=2) 높았다. 같은 잡음과 제안 거부 규칙을 적용한 score-off와 비교하면 좌표 E1은 +0.645 dB/+0.01357 SSIM, Ray E2는 +0.279 dB/+0.00887, Ray E3는 +0.368 dB/+0.01311이었다. PSNR 우세 뷰는 각각 22/37, 25/37, 24/37이었다.
- E3−E2는 평균 +0.197 dB/+0.00432이며 비등방성의 우세 뷰는 PSNR 15/37, SSIM 18/37이었다. Adaptive의 차이(E4−E2)는 −0.028 dB/+0.00108, (E5−E3)는 +0.018 dB/+0.00213이었다. 이 실행 내에서 좌표 E1의 PSNR과 E5의 SSIM이 가장 높았다. [비교 결과](../runs/bonsai-refinement-073tmril/gpu-d09i4u9i/comparison.json)

### bonsai-teacher-source-8xee2abd/gpu-9eu9cluu · Teacher 출처 대조

| 타깃 출처 | PSNR (dB) | SSIM | 최종 Gaussian | 학습 (s) | 최대 PyTorch 할당 (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| B1 랜덤 | 11.65305 | 0.369402 | 8,633 | 17.73 | 143.7 |
| Dense r=1 | 12.64227 | 0.392581 | 7,421 | 14.92 | 140.2 |
| Dense r=2 | 12.79346 | 0.388544 | 7,587 | 14.56 | 139.7 |
| Sparse r=1 | 12.08132 | 0.379580 | 8,266 | 15.57 | 143.7 |
| Sparse r=2 | 12.29387 | 0.379540 | 7,959 | 15.35 | 143.7 |

- Dense−sparse는 r=1에서 +0.561 dB/+0.01300, r=2에서 +0.500 dB/+0.00900이었다. PSNR 우세 뷰는 각각 22/37, 25/37이었다. 8장 RGB 삼각측량 타깃을 사용한 두 군도 같은 실행의 B1 대비 각각 +0.428 dB/+0.01018, +0.641 dB/+0.01014였다.
- r=2−r=1 평균은 dense에서 +0.151 dB/−0.00404, sparse에서 +0.213 dB/−0.00004였다. 이 타깃 출처 대조는 양쪽 모두 357점 및 동일한 Known-pose 조건을 사용한다. Dense 3DGS 중심과 sparse 삼각측량점은 생성 방법도 다르므로 이 차이에는 훈련 타깃 출처의 효과가 함께 포함된다. [비교 결과](../runs/bonsai-teacher-source-8xee2abd/gpu-9eu9cluu/comparison.json)

두 실행의 B1 초기 PLY는 바이트 단위로 같았으며 측정값은 0.053 dB, 0.00192 SSIM 차이가 났다. 변동 원인은 확인하지 않았다. 이 값은 다른 군의 오차 범위를 추정하는 데 사용할 수 없으므로 방법 효과는 같은 실행 안에서 비교하고, 작은 Adaptive 차이의 안정성은 독립 반복으로 확인해야 한다. 두 파일럿에서 독립 표면 GT, 여러 seed, density control 비활성 조건은 평가하지 않았다.

## 2026-11-21 · B0-Sparse 및 Rendering-guided 준비·검증

- 새 8뷰 GPU 두 실험의 뷰별 PSNR·SSIM을 집계해 비교 JSON과 대조했다. Teacher 타깃은 둘 다 357점이지만 공통 16³ 격자 점유 셀은 dense 95개·sparse 203개, 최근접 이웃 거리 중앙값은 dense 0.06794·sparse 0.14642 월드 단위였다. 이 진단은 확보한 타깃의 공간 분포 차이를 보여준다. [감사 결과](../runs/bonsai-protocol-audit-dsv1kxgd/results.json)
- Known-pose B0의 컬러 점군 전달과 크기별 count-matched 분기를 11점·4,098점의 모의 COLMAP 결과 및 실제 3DGS 씬 로더에서 확인했다. 실제 COLMAP 실행은 실행 파일 부재로 종료했다. apt 패키지 다운로드도 이 셸의 소켓 제한에 걸렸다. [실패 기록](../runs/bonsai-sparse-colmap-hr6_mcpb/failure.json)
- 두 동결 체크포인트에서 detached prior의 해석적 gradient, 합산 gradient, 다른 파라미터의 gradient 보존, Adam 1회 step, 실제 중심 이동을 CPU 대리 손실로 검사했다. 기존 초기 중심과 보관 GPU 렌더 재채점 검사도 통과했다. [CPU 검사](../runs/NCSN-refinement-smoke-zkwdqjb_/results.json) · [GPU 준비 설정](../runs/bonsai-render-guided-g0fu_7ct/config.json)
- Uniform/Shuffle Gate를 포함한 12개 군을 CPU에서 준비했다. 첫 σ=0.20에서 기본 r=1의 상자·상자 안 frustum 거부는 10.88%·4.43%, 기본 r=2는 9.62%·3.20%였다. 제안 drift와 노이즈의 평균 norm 및 신뢰도 사분위별 이동도 저장했다. [준비 결과](../runs/bonsai-refinement-8b_5575h/results.json)
- 독립 GT 기하 평가 도구를 합성 XYZ 사례에서 확인했다. 실제 bonsai 독립 표면과 새 GPU 렌더링은 평가하지 않았다.

## 2026-11-21 · Rendering-guided GPU 파일럿

실행 ID는 `bonsai-render-guided-g0fu_7ct/gpu-t6m7vbte`다. RTX A5000, bonsai 학습 8뷰·평가 37뷰, seed 0, 초기 4,096점, 1,000 iterations 및 기본 densification을 사용했다. 각 guided 군과 대응 기준군은 같은 초기 PLY를 읽었다. 5개 군의 checkpoint·최종 PLY, 37개 렌더·GT, 뷰별 지표와 평균값을 대조했다. LPIPS는 미측정이다.

| 군 | PSNR (dB) | SSIM | 최종 Gaussian | 학습 (s) |
| --- | ---: | ---: | ---: | ---: |
| B1 랜덤 | 11.66741 | 0.366394 | 8,596 | 17.50 |
| E2 Ray 등방성 | 11.76425 | 0.379432 | 7,245 | 14.80 |
| Guided r=1 | 12.07292 | 0.384005 | 7,126 | 15.08 |
| E3 Ray 비등방성 | 12.39432 | 0.385571 | 7,439 | 14.78 |
| Guided r=2 | 12.11211 | 0.380292 | 7,413 | 15.02 |

- 대응 prior-off 대비 r=1은 PSNR +0.30867 dB, SSIM +0.004573이었다. PSNR 및 SSIM 우세 뷰는 26/37, 24/37이었다. r=2는 평균 PSNR −0.28221 dB, SSIM −0.005279였고 우세 뷰는 20/37, 19/37이었다. r=2에서는 우세 뷰 수와 평균 개선 방향이 달랐다. [비교 JSON](../runs/bonsai-render-guided-g0fu_7ct/gpu-t6m7vbte/comparison.json)
- 각 guided 군에서 10~500 step의 50개 prior 로그를 확인했다. 기록된 값은 모두 유한했다. step별 평균 prior gradient norm / 평균 렌더 gradient norm 비의 중앙값은 r=1 0.267, r=2 0.239였다. step별 평균 Adam 실제 위치 이동의 중앙값은 0.000324·0.000310 월드 단위였다. 두 하강 방향이 반대인 행 비율의 중앙값은 52.9%·53.8%였다. 두 군 모두 prior가 위치 gradient에 포함됐고, 이 비율만으로 렌더 품질 차이의 원인을 특정할 수 없다. [r=1 로그](../runs/bonsai-render-guided-g0fu_7ct/gpu-t6m7vbte/guided-r1/position_prior.jsonl) · [r=2 로그](../runs/bonsai-render-guided-g0fu_7ct/gpu-t6m7vbte/guided-r2/position_prior.jsonl)

## 2026-11-22 · 보관 Guided 평가 재분석

실행 ID는 r=2 `bonsai-guided-analysis-7s0aeyc5`, r=1 `bonsai-guided-analysis-dlovjkmr`다. 새 3DGS 학습 없이 기존 37뷰 RGB를 카메라 이름으로 연결해 양쪽 GT 픽셀 일치를 확인했다. 기존 Guided 5군과 Score-off·Adaptive 8군의 PLY 행 수와 PNG 기반 per-view PSNR·SSIM을 동일한 CPU 지표 함수로 재계산해 보관 JSON 및 연구 요약 수치와 대조했다. LPIPS와 GT 전경 마스크는 확인되지 않았다. [재채점 및 초기 제안 감사](../runs/bonsai-guided-analysis-7s0aeyc5/archive_audit.json)

| prior 추가 효과 | 평균 ΔPSNR | 중앙 ΔPSNR | 5번째 백분위 ΔPSNR | ΔSSIM 평균 | PSNR 개선 |
| --- | ---: | ---: | ---: | ---: | ---: |
| r=1 | +0.30867 | +0.15236 | −1.30217 | +0.004573 | 26/37 |
| r=2 | −0.28221 | +0.02729 | −3.04592 | −0.005279 | 20/37 |

r=2에서 절대 PSNR의 10번째 백분위는 9.514→8.659 dB, 최저 PSNR은 6.000→6.023 dB였다. 가장 큰 하락의 뷰 DSCF5653는 11.820→6.638 dB였고 96.0% 픽셀에서 RGB 평균 절대 오차가 증가했다. 이 뷰에서 밝기 지표 Y′의 평균은 GT 0.194, 초기화만 0.372, Guided 0.619였고 표준편차는 0.169, 0.144, 0.081이었다. 오차 지도에서 화분과 주변 배경 모두 오차가 커졌다. 최고 개선은 DSCF5829의 +1.757 dB, 평균 변화에 가장 가까운 뷰는 DSCF5837의 −0.252 dB, 0에 가장 가까운 뷰는 DSCF5661의 +0.022 dB였다. [r=2 CSV](../runs/bonsai-guided-analysis-7s0aeyc5/per_view.csv) · [최악 뷰](../runs/bonsai-guided-analysis-7s0aeyc5/worst/comparison.png) · [r=1 요약](../runs/bonsai-guided-analysis-dlovjkmr/summary.json)

보관 학습 로그에서 step별 음수 cosine 비율의 중앙값은 r=1 52.9%, r=2 53.8%였다. step별 평균 실제 Adam 이동의 중앙값은 r=1 0.000324, r=2 0.000310 월드 단위였다. 별도로 동결 체크포인트를 각 군의 초기 4,096점에 CPU에서 평가했다. 학습 시작 전 한 번의 prior 제안에서 r=2의 Ray 평행·수직 이동 성분 중앙값은 0.03494·0.02361 월드 단위였고 r=1은 0.02735·0.03628이었다. 클립 전 전체 norm 중앙값은 r=1 0.04958, r=2 0.04665이고 클립 상한을 넘은 제안은 각각 0행, 5행이었다. 이 제안 검사는 학습 과정의 분포를 측정하지 않는다. 초기화 Langevin의 첫 σ=0.20에서 저장된 총 제안 거부율은 r=1 15.31%, r=2 12.82%였다. 현재 관측으로 방향 충돌 또는 길이 초과가 최악 뷰 하락을 일으켰는지 판단할 수 없다. [초기 제안 감사](../runs/bonsai-guided-analysis-7s0aeyc5/archive_audit.json)

## 2026-11-22 · 8뷰 B0 준비와 계측 스모크

- `bonsai-sparse-colmap-iflcpnt5`에서 `--train-only-sfm`이 COLMAP 바이너리를 찾지 못해 종료했다. 실제 mapper의 등록 성공률은 미측정이다. [실패 JSON](../runs/bonsai-sparse-colmap-iflcpnt5/failure.json)
- `bonsai-sparse-colmap-v0a4qti7`은 8장의 RGB와 전체 장면 등록 포즈로 중복 제거 전 915쌍, 제거 후 컬러 831점을 만들었다. 점별 두 투영 오차의 최대값을 모은 중앙값은 0.195 px이고 삼각측량과 점군 저장은 4.73초였다. 공식 씬 로더로 XYZ·RGB 및 8/37뷰를 확인했다. Natural 군은 B0 831점 및 다른 군 4,096점, matched 군은 모두 831점이다. r=1/r=2 Guided 각 대응군의 초기 PLY가 동일하고 선택된 고정 Ray 행이 초기점과 맞음을 검사했다. GPU 학습 시간, 메모리, 최종 Gaussian 개수, 기준선 지표는 미측정이다. [준비 설정](../runs/bonsai-sparse-colmap-v0a4qti7/config.json)
- CPU 스모크에서 두 동결 체크포인트의 detached prior, 합산 gradient, 다른 파라미터의 gradient, Adam 1회 step, per-row 방향 ±1 및 near-zero 제외, Ray 성분, 저장 배열의 XYZ 차이를 검증했다. 기존 초기화 재현성과 기존 GPU 렌더 재채점도 통과했다. `bonsai-render-guided-oxj3ofhs`의 준비 및 checkpoint 해시 검사도 통과했다. CUDA가 보이지 않아 새 30-step 렌더 계측은 학습 시작 전에 종료됐다. [최종 스모크](../runs/NCSN-refinement-smoke-vlnbqrz2/results.json) · [Legacy 포함 스모크](../runs/NCSN-refinement-smoke-pjsn8j9b/results.json)

## 2026-11-23 · NCSN 위치 Prior 적용 시점

- `bonsai-prior-analysis-201y5e59`에서 보관 실행의 두 50-step 로그가 설정과 정확히 일치함을 확인했다. 첫 density 호출은 600으로, 기존 적용은 호출 전에 종료했다. 각 r의 첫 변화 시점과 clone·split·prune 수는 보관 로그에서 확인할 수 없다. [감사 JSON](../runs/bonsai-prior-analysis-201y5e59/1-gpu-t6m7vbte/archive_schedule_audit.json) · [결과표 및 해석](PRIOR_SCHEDULE.md)
- `bonsai-prior-schedule-07avgr4m`에서 기본 8개 군을 준비했다. 기존 NCSN·초기 PLY·Ray 해시와 8/37 카메라 분할을 확인했다. A0/A1/A2/A3의 계획 적용 횟수는 0/5/20/59회다. [실행 계획](../runs/bonsai-prior-schedule-07avgr4m/plan.json)
- CPU `NCSN-refinement-smoke-i_dvaz6k`는 시작·종료 경계, 밀도 호출과 같은 iteration에서의 Prior 차단, 렌더 대리 손실과 Prior의 gradient, 동일 Adam step, 변위·Ray 성분·gradient 비율, 보관 PLY/렌더의 수치 재계산을 통과했다. 실사용 rasterizer 계측 및 1,000-iteration 새 렌더 결과는 CUDA 미검출로 미실행이다. [CPU 결과](../runs/NCSN-refinement-smoke-i_dvaz6k/results.json) · [GPU 재현 경로](../README.md#ncsn-위치-prior-적용-시점-ablation)


## 2026-11-23 · 최종 RTX A5000 검증 완료

자연 초기화 및 831점 통제의 Known-pose Sparse 비교와 r=1/r=2의 A0~A3 1,000-iteration 비교를 완료했다. B0 PSNR은 자연 14.912 dB, 통제 14.865 dB로 각 NCSN보다 높았다. A1은 A0 대비 r=1 +0.518 dB, r=2 +0.106 dB로 이번 seed에서 평균 PSNR이 가장 높았다. r=2 A3는 DSCF5653을 6.839→12.943 dB로 회복했으나 전체 평균은 −0.071 dB였다. 첫 실제 topology 변화는 전 조건에서 iteration 600에 관측됐다. seed 1·2, 색상 통제 및 독립 기하 GT는 미실행이다. [최종 보고서](FINAL_BONSAI_VALIDATION.md) · [GPU 산출물 출처](../runs/bonsai-final-report-szyjfok3/sources.json)

## 2026-11-23 · Gradient Agreement 구현 및 CPU 검증

G0~G3의 기본 계획은 `bonsai-prior-schedule-qwb20xh5`다. `NCSN-refinement-smoke-j2ovzh0z`에서 부호, zero-norm 및 hard/soft 가중치, Adam moment를 검증했다. 보관 A1 NPZ replay는 당시 gradient의 가중치만 재계산했다. [계획](../runs/bonsai-prior-schedule-qwb20xh5/plan.json) · [실험 보고서](GRADIENT_AGREEMENT.md)

RTX A5000에서 `bonsai-prior-schedule-qwb20xh5/gpu-pmw2ijzc`의 r=2 G0~G3 30 iterations를 완료했다. 활성 step 10·20의 Priors와 가중치가 독립 계산과 일치했다. [GPU 결과](../runs/bonsai-prior-schedule-qwb20xh5/gpu-pmw2ijzc/comparison.json)

## 2026-11-23 · Bonsai Gradient Agreement GPU 검증 완료

`bonsai-prior-schedule-qwb20xh5/gpu-1iz34_aq`에서 r=1·r=2 각각 G0~G3의 1,000-iteration RTX A5000 실행을 완료했다. 원래 Prior(G1) 대비 Hard/Soft의 평균 ΔPSNR은 r=1 +0.765/+0.378 dB, r=2 −0.235/−0.347 dB였다. r=2 DSCF5653은 G1 13.117 dB에서 Hard 5.790, Soft 7.390 dB로 하락했다. r=1의 새 G1–G0 차이는 −0.332 dB로 보관 A1–A0의 +0.518 dB와 부호가 달랐다. 원인과 seed 간 일반화는 미검증이다. [결과와 해석](GRADIENT_AGREEMENT.md) · [GPU 결과](../runs/bonsai-prior-schedule-qwb20xh5/gpu-1iz34_aq/comparison.json)


## 2026-11-23 · bonsai-teacher-ablation-fbigss7q

보관 GPU A/B/C의 111쌍을 재채점했다. 원본 RGB와 포즈, 초기 PLY, GT와 뷰별 평가 점수, train.py 인자 및 소스 해시를 대조했다. 세 seed의 A~E CPU 초기화와 seed 0의 보관 A/B/C 좌표·수락 마스크 재현에 성공했다. 새 GPU 학습은 미실행이다. [감사 JSON](../runs/bonsai-teacher-ablation-fbigss7q/archive_audit.json) · [CPU 결과](../runs/bonsai-teacher-ablation-fbigss7q/results.json)


## 2026-11-23 · bonsai-sfm-ncsn-dense-7ny1ejz2

255/37뷰, 동일 SfM 206,613점 및 RGB, λ=0.25 초기 위치와 1,000회 continuation 체크포인트를 CPU에서 검증했다. 현재 셸은 CUDA 미검출이며 GPU 결과는 미측정이다. [설정](../runs/bonsai-sfm-ncsn-dense-7ny1ejz2/config.json) · [CPU 결과](../runs/bonsai-sfm-ncsn-dense-7ny1ejz2/results.json)


## 최종 통합 CPU 실행 · ncsn-final-summary-5fc9e5n_

Dense λ별 좌표와 Kitchen 875점의 동일 초기화·좌표계, 3개 공급원 DSM 코드 스모크를 검증했다. GPU 지표는 별도 실행에 저장된다. [CPU 통합 보고서](../runs/ncsn-final-summary-5fc9e5n_/REPORT.md)


## 최종 세 실험 · RTX A5000 검증 완료

세 실험을 GPU에서 완료했다. 전체 측정과 연구 질문별 해석을 통합 문서에 기록했다. [기말 통합 분석](FINAL_NCSN_SUITE.md) · [통합 실행](../runs/ncsn-final-summary-g6onwhjq/REPORT.md)

## 2026-11-23 · cpu-03 NCSN 후속 진단

보관 실험에서 계산한 DSM, 위치 이동과 ray 성분, 렌더 PSNR 및 gradient 진단을 이관했다. [cpu-03 지표](../ncsn-diagnosis/cpu-03/metrics.json) · [재현 명령](../ncsn-diagnosis/REPRODUCE.md)

이관한 스크립트를 프로젝트 루트에서 새 임시 출력 경로로 실행했다. metrics.json과 NPZ 6개는 보관된 cpu-03과 바이트 단위로 일치했다.

## 2026-11-23 · bonsai-track-refinement-cpu-03

입력 8뷰 및 렌더 평가 37뷰를 제외한 추가 관측으로 A/B 참조를 만들었다. 적격 185/831점에서 행별 평균 교차 개선의 중앙값은 +0.1977 px였고 133점에 보정량을 적용했다. 세 렌더 비교군의 CPU preflight를 완료했다. 사용자 RTX A5000 실행 전이며 새 PSNR·SSIM은 미측정이다. [CPU 결과](../runs/bonsai-track-refinement-cpu-03/results.json) · [렌더 준비](../runs/bonsai-track-render-prep-seed0/prepared.json) · [상세 보고](SPARSE_GEOMETRY_REFINEMENT_REPORT.md)

## 2026-11-23 · bonsai-track-render-gpu-seed0

사용자 RTX A5000에서 A 원본/B 참조/C 점별 길이 일치 무작위의 최종 PSNR은 14.5643/14.7298/14.5096 dB, SSIM은 0.45435/0.45819/0.45015였다. 참조군은 반복 기준을 통과했으며 원본 대비 20/37뷰에서 하락했다. seed 1·2는 입력 준비 완료 및 GPU 실행 대기다. [실행 지표](../runs/bonsai-track-render-gpu-seed0/results.json) · [보고서](SPARSE_GEOMETRY_REFINEMENT_REPORT.md)

## 동일 트랙 참조 보정 GPU 반복 · seed 1·2

seed 1 재실행과 seed 2를 완료했다. 참조−원본 PSNR은 +0.3905 / −0.1522 dB, 참조−길이 일치 무작위는 +0.0423 / −0.0122 dB였다. [seed 1](../runs/bonsai-track-render-gpu-seed1-retry1/results.json) · [seed 2](../runs/bonsai-track-render-gpu-seed2/results.json) · [세 seed 비교](SPARSE_GEOMETRY_REFINEMENT_REPORT.md)

## NCSN densification · guided-densification-cpu-02

보관 1,000회 Bonsai state를 CPU 검증에만 사용했다. 신규 후보 256개, 중복률 0%, 점별 이동 길이 편차 최대 2.07×10⁻⁷ 월드 단위, Adam 업데이트 확인. 공통 600회 GPU 파일럿은 미실행. [결과](NCSN_GUIDED_DENSIFICATION_REPORT.md)

## guided-densification-gpu-seed0-retry-20261123-181617-98603

RTX A5000에서 공통 600회에서 분기한 기본·중간점·NCSN·무작위 네 군을 완료했다. 최종 PSNR은 14.8267/14.0807/14.0611/14.4360 dB였다. 후보 256개와 점별 길이 일치를 검증했다. 반복 기준 미충족으로 seed 1·2를 실행하지 않았다. [실측](../runs/guided-densification-gpu-seed0-retry-20261123-181617-98603/results.json) · [보고서](NCSN_GUIDED_DENSIFICATION_REPORT.md)

## midpoint-opacity-gpu-seed0

공통 600회 상태의 기본/중간점/alpha 상한 비교를 완료했다. 최종 PSNR 15.0441/13.9506/14.6094 dB. alpha 상한은 삽입 직후 손실을 낮추고 신규 원래 행 생존을 92→108개로 늘렸다. 기본군보다 최종 PSNR은 0.4348 dB 낮았다. [실측](../runs/midpoint-opacity-gpu-seed0/results.json)

## midpoint-scale-gpu-seed0

기본/alpha 상한/alpha 상한과 scale 절반을 1,000회까지 비교했다. PSNR은 14.7110/14.6668/14.4824 dB였다. scale 절반은 alpha 상한군을 개선하지 못했다. [실측](../runs/midpoint-scale-gpu-seed0/results.json)

## midpoint-view-count-cpu-01

Bonsai 8/32뷰 프로토콜을 준비했다. 같은 초기 831점과 평가 37뷰, 공통 scene extent를 확인했고 기존 8뷰 체크포인트의 중간점 후보 256개를 재현했다. 32뷰 GPU 결과는 미실행이다. [CPU 확인](../runs/midpoint-view-count-cpu-01/cpu_check.json)

## midpoint-view-count-gpu-seed0

8·32뷰의 기본/중간점 네 군을 완료했다. 중간점−기본 PSNR은 8뷰 −0.3242 dB, 32뷰 +0.1686 dB이며 두 차이의 변화는 +0.4928 dB다. [GPU 지표](../runs/midpoint-view-count-gpu-seed0/results.json) · [보고서](NCSN_GUIDED_DENSIFICATION_REPORT.md)

## source-only-refinement-cpu-01 · source-only-regression-cpu-01

Bonsai·Counter·Room의 동일 트랙 참조 구축 뒤 장면 보류 회귀를 실행했다. 국소 회귀의 무보정 대비 RMSE 개선은 −167.94%/−117.27%/−12.81%였다. Conditional NCSN과 타깃 GPU 평가는 미실행이다. [실험 보고](SOURCE_ONLY_NCSN_REFINEMENT.md)

## FNVAL-20261123 · 최종 NCSN 통제 GPU 실행 준비

- **감사 및 CPU 검증 완료.** 보관 핵심 32행의 checkpoint·설정·시작 및 최종 PLY를 확인했다. 보관 뷰별 평균을 다시 집계하고 각 모델의 첫·중앙·마지막 뷰를 재채점했다. Kitchen 원본 875점과 8/35 분할, 두 NCSN 체크포인트와 seed 0의 On/Off 행별 재현을 확인했다. 이 CPU 셸에는 CUDA가 없다. [보관 감사](../runs/final_ncsn_validation_20261123/audit/REPORT.md) · [CPU 준비와 환경](../runs/final_ncsn_validation_20261123/audit/)
- **FNVAL-20261123-E1.** Raw Score-on과 길이 일치 random 초기 위치 준비 완료. 두 모델의 8-view 손실·gradient 및 α별 변화는 사용자 CUDA 실행 대기다. [E1](../runs/final_ncsn_validation_20261123/E1_gradient_alignment/REPORT.md)
- **FNVAL-20261123-E2.** 두 모델의 seed 0·1·2에서 원래의 이동 행 874개를 유지했고 길이 최대 오차 1.52×10⁻⁶을 확인했다. 24개 신규 3DGS 학습은 미실행이다. [E2](../runs/final_ncsn_validation_20261123/E2_matched_random/REPORT.md)
- **FNVAL-20261123-E3.** 같은 831점·RGB, 37개 평가 카메라, 8 ⊂ 32 ⊂ 128 ⊂ 255 학습 분할 및 같은 seed의 B 초기화를 확인했다. 24개 신규 3DGS 학습은 미실행이다. [E3](../runs/final_ncsn_validation_20261123/E3_view_count/REPORT.md)
- [GPU 명령](../runs/final_ncsn_validation_20261123/REPRODUCE.md) · [통합 CSV](../runs/final_ncsn_validation_20261123/FINAL_RESULTS.csv) · [논문 형식 보고서](../runs/final_ncsn_validation_20261123/FINAL_REPORT.md)

## FNVAL-20261123 · 최종 GPU 실행과 검증 완료

RTX A5000에서 E1 두 모델과 E2/E3 각 24조건을 완료했다. GPU 단계는 1,809초였다. 완료 포인터 49개, 프로토콜 지문, seed별 PSNR·SSIM과 뷰별 평균, 중간 평가 및 그림을 확인했다. 실행기의 재채점은 최종 PNG 1,728쌍과 평가 카메라·속성·체크포인트를 대조했다. [GPU 로그·환경](../runs/final_ncsn_validation_20261123/audit/gpu_m1wqbbc3/) · [통합 결과](../runs/final_ncsn_validation_20261123/FINAL_RESULTS.csv)

- **FNVAL-20261123-E1.** 평균 cosine은 단일 −0.019, 다중 +0.034였다. α=.1과 1에서 두 모델 모두 입력 8뷰의 평균 손실이 증가했고, 같은 길이의 Random은 감소했다. [E1 결과](../runs/final_ncsn_validation_20261123/E1_gradient_alignment/REPORT.md)
- **FNVAL-20261123-E2.** Score-on−Random은 단일 +0.608 ± 0.218 dB, 다중 +0.142 ± 0.124 dB였다. 모두 3/3 seed에서 양수이며 단일 모델만 사전 기준 전체를 통과했다. [E2 결과](../runs/final_ncsn_validation_20261123/E2_matched_random/REPORT.md)
- **FNVAL-20261123-E3.** 8/32/128/255뷰의 평균 ΔPSNR은 +0.281/−0.034/−0.053/+0.062 dB였다. [E3 결과](../runs/final_ncsn_validation_20261123/E3_view_count/REPORT.md)

## outdoor_ncsn_transfer_20261123 · 실외 미학습 장면 CPU 준비

Garden·Bicycle·Stump의 8뷰 known-pose SIFT 원본과 동결 Bonsai NCSN λ=.25의 seed 0·1·2 초기화를 준비했다. 학습·평가 사진의 중복과 해상도, 로드한 SfM XYZ·RGB를 검사했다. 보관 포즈를 사용했고 전체 장면 점군은 추출하지 않았다. 18개 3DGS 학습은 사용자 GPU 실행 대기다. [분할](../runs/outdoor_ncsn_transfer_20261123/config.json) · [CPU 로그](../runs/outdoor_ncsn_transfer_20261123/prepare.log)

## tandt_ncsn_training_expansion_20261123 · NerfBaselines 자료 준비와 통제 B CPU 학습

입력 21개 압축의 장면·카메라·이미지와 8뷰 SfM을 확인했다. Training 7장면의 teacher 로더가 지정된 훈련/홀드아웃 카메라를 읽음을 확인했다. Intermediate·Advanced 14장면과 Mip-NeRF 360 3장면은 평가 전용으로 고정했다. 기존 3소스 B를 3,000회 CPU 학습했으며 source validation DSM은 3.00903→2.84407이었다. Family에서 세 seed의 B 좌표 추론을 확인했다. 새 GPU teacher 7개, C 학습과 153개 A/B/C GPU 조건의 렌더 결과는 미실행이다. [확인 상태](../runs/tandt_ncsn_training_expansion_20261123/STATUS.json) · [실행](../runs/tandt_ncsn_training_expansion_20261123/REPRODUCE.md)

## 2026-11-24 · Tanks and Temples 확장 NCSN C 체크포인트 확인

`tandt_ncsn_training_expansion_20261123`의 7개 teacher와 10소스 C 3,000-step 학습을 확인했다. A/B/C 평가 성공 포인터는 48/153개다. 전체 seed 및 장면 확인과 최종 집계는 평가 재개 후 수행한다. [모델과 로그](../runs/tandt_ncsn_training_expansion_20261123/models/)

48개 완료 arm에서 16개 A/B/C 쌍의 최종 PSNR·SSIM을 집계했다. 완결 5장면 중 C−A의 PSNR은 1장면에서 양수, C−B는 4장면에서 양수였다. Horse seed 0의 SSIM 독립 재채점 오류를 해결하고 해당 비교군의 평가 파일 재검증을 통과했다. 최종 판단은 153조건의 GPU 평가가 끝날 때까지 보류한다. [중간 정량표](../runs/tandt_ncsn_training_expansion_20261123/interim_per_scene.csv) · [검증 로그](../runs/tandt_ncsn_training_expansion_20261123/interim_recovery_audit.log)

## CO3Dv2 toybus · 공식 few-view dev 메타데이터 검사

공식 체크섬이 일치한 `toybus_000.zip`에서 train 207시퀀스와 dev 평가 27시퀀스를 확인했다. Train 시퀀스는 val·test와 겹치지 않으며, 공식 val과 test는 동일한 27시퀀스를 공유한다. 현재 준비 코드는 27시퀀스를 평가 후보로 두고 별도 검증 시퀀스를 train 후보에서 분리한다. 카메라·마스크가 기록된 프레임 수의 사전 조건을 207/27 시퀀스 모두 통과했다. 실제 이미지, SIFT 점 수 및 학습은 두 이미지 ZIP을 확보한 뒤 검증한다.

## 2026-11-24 · `co3dv2_toybus_transfer` 실물 CPU 준비

ZIP 000–002의 공식 SHA-256을 확인했다. 학습 16, 검증 4, 평가 8개 시퀀스의 등록 카메라, RGB·마스크, 초기 XYZ·RGB를 검증했다. 평가용 초기점은 32–440개이며 객체당 입력 8뷰와 홀드아웃 40–41뷰는 겹치지 않는다. 총 37개 후보를 프레임 전경 또는 삼각측량 품질 문제로 제외했다. GPU 학습과 평가 48개 조건은 미실행이다. [준비 로그](../runs/co3dv2_toybus_transfer/prepare_real_retry.log) · [감사](../runs/co3dv2_toybus_transfer/prepare_audit.json)

## 2026-11-24 · `co3dv2_toybus_transfer` GPU 평가 완료

평가 8개 객체 × seed 0·1·2 × A/B 48조건을 확인했다. 978개 뷰-시드 쌍에서 객체·seed 평균을 다시 계산하고 144장 렌더를 재채점했다. 객체 균등 평균에서 전경 PSNR은 A 18.7218, B 18.7103 dB였고 전경 SSIM은 A 0.65344, B 0.65173이었다. B−A 전경 PSNR은 −0.0116 ± 0.1197 dB(객체 간 표본 SD)이며 3/8 객체에서 양수였다. 전체 프레임 B−A는 PSNR −0.0066 dB, SSIM +0.00076이었다. 이번 A/B 비교는 확률적 보정 전체의 효과를 측정한다. [객체별](../runs/co3dv2_toybus_transfer/per_object.csv) · [완료 감사](../runs/co3dv2_toybus_transfer/completion_audit.json)

## 2026-11-24 · `co3dv2_toybus_shape_prior_cpu_20261124`

15개 source와 3개 개발 검증 시퀀스로 6뷰 위치 제안 파일럿을 완료했다. 무작위/voxel/템플릿의 미관측 참조 recall은 3.99/5.86/4.36%, 추가점 precision은 15.97/37.76/41.75%였다. 27개 추가 조건의 점 수와 최소 거리, 두 지표를 독립 거리 계산으로 재검증했다. 렌더 실측은 대기다. [결과 및 실행](../runs/co3dv2_toybus_shape_prior_cpu_20261124/REPORT.md)

## 2026-11-24 · `co3dv2_toybus_shape_prior_gpu_20261124`

3개 개발 시퀀스에서 600회 공통 상태의 A/R/V/T 총 12개 조건을 검증했다. 객체 균등 평균의 전경 PSNR은 16.6837/16.9015/17.0106/16.9082 dB다. V−R은 +0.1091 dB(2/3 객체 양수), SSIM −0.00231이며 T−R은 +0.0068 dB였다. [객체별 결과](../runs/co3dv2_toybus_shape_prior_gpu_20261124/per_object.csv) · [완료 감사](../runs/co3dv2_toybus_shape_prior_gpu_20261124/completion_audit.json)

## 2026-11-24 · `co3dv2_toybus_shape_score_cpu_20261124`

V/C/N/D의 미관측 참조 recall은 각각 5.86/5.57/5.66/5.53%, 추가점 precision은 37.76/31.77/33.25/31.42%다. 3개 개발 시퀀스의 36조건을 독립 거리 계산으로 검증했다. 렌더 15조건은 준비 완료, GPU 미실행이다. [결과](../runs/co3dv2_toybus_shape_score_cpu_20261124/REPORT.md)


## 2026-11-24 · `co3dv2_toybus_shape_score_gpu_20261124`

RTX A5000에서 세 개발 시퀀스 × A/V/C/N/D의 15개 최종 모델을 완료했다. 각 arm의 58개 held-out view metric 키와 카메라 순서, 완료 포인터, PLY 및 렌더 수를 확인했다. 독립 재채점 45쌍의 PSNR·SSIM은 저장값과 정확히 일치했다. 객체 균등 평균 A/V/C/N/D 순서의 PSNR은 16.966/17.094/17.016/16.978/17.185 dB, SSIM은 .52100/.51313/.50746/.51115/.51370이다. N−C −.039 dB, N−V −.116 dB, N−D −.207 dB였다. seed 하나, 세 객체 파일럿이며 표면 GT는 없다. [보고서](../runs/co3dv2_toybus_shape_score_gpu_20261124/REPORT.md) · [감사](../runs/co3dv2_toybus_shape_score_gpu_20261124/completion_audit.json)

## 2026-11-24 · `co3dv2_toybus_followup_123/E1_cpu`

원래 복셀 후보 128개의 배열 일치 및 N/D 길이 일치를 검증했다. 후보 27개 조건에서 N−V의 미관측 참조 recall/추가점 precision은 +0.100/+1.563%p, N−D는 +0.136/+0.521%p였다. GPU 12조건은 입력 준비 완료, 실행 대기다. [보고서](../runs/co3dv2_toybus_followup_123/REPORT.md)

## 2026-11-24 · `co3dv2_toybus_followup_123/E1_score_audit`

보관 모델의 개발 3객체×4σ 노이즈 예측과 45개 후보 배치 조건을 CPU에서 평가했다. 원래 E1 NCSN 좌표를 재현했다. 미관측 참조에서는 σ=.12만 0 예측보다 평균 MSE가 낮았다. 올바른 SfM 조건과 다른 객체 조건의 recall/precision 차이는 +0.007/+0.217%p였다. [진단](../runs/co3dv2_toybus_followup_123/E1_score_audit/REPORT.md)

## 2026-11-24 · `co3dv2_toybus_score_continuation`

1,200회 학습 상태를 재현하여 3,000/6,000/12,000회를 저장했다. CPU 노이즈 480행, 배치 216행과 300회 간격 손실 40행을 확인했다. 미관측 커버리지 및 precision의 조건 차이를 함께 사용해 6,000회를 선정했다. GPU 15조건 입력 검증 완료, 렌더 미실행이다. [보고서](../runs/co3dv2_toybus_score_continuation/REPORT.md) · [감사](../runs/co3dv2_toybus_score_continuation/completion_audit.json)

이후 GPU 15조건을 완료했다. 6,000회−1,200회 평균 전경 PSNR은 −0.145 dB(0/3 개선)였고, 6,000회−길이 일치 무작위는 +0.071 dB(2/3 개선)였다. [GPU 감사](../runs/co3dv2_toybus_score_continuation/gpu/completion_audit.json)

## 2026-11-24 · `co3dv2_toybus_training_expansion_audit`

188개 추가 학습 후보 전수 검사를 완료했다. 91개 통과, 63개 참조 마스크 전경 부족, 34개 6뷰 SfM 실패였다. 기존 학습 15개와 합쳐 106개가 6뷰 기준 후보다. 공식 개발 및 평가 분할과 시퀀스 ID 분리를 확인했다. [보고서](../runs/co3dv2_toybus_training_expansion_audit/REPORT.md)

## 2026-11-24 · `co3dv2_toybus_nested_views_1200`

공통 105개 시퀀스에서 중첩 6·12·24뷰 입력과 1,200 step 모델 세 개를 완료했다. 고정 6뷰 조건으로 개발 객체 세 개에서 노이즈 288행과 후보 배치 144행을 측정했다. 24뷰 학습은 6뷰보다 미관측 참조 커버리지 +0.057%p 및 미관측 신규점 precision −0.087%p였다. GPU 24조건은 준비 완료, 렌더 미실행이다. [보고서](../runs/co3dv2_toybus_nested_views_1200/REPORT.md)

## `co3dv2_toybus_view_sweep` 완료

GPU 학습 12개 체크포인트와 96개 렌더 조건을 확인했다. 모든 군은 복원에 같은 6뷰를 쓰고 홀드아웃 58뷰로 평가했다. 6뷰·6,000 step의 전경 PSNR이 17.394 dB로 가장 높았다. 같은 실행 기준 기본 3DGS 대비 +0.569 dB, 복셀 대비 +0.079 dB, 길이 일치 무작위 대비 +0.283 dB였다. 24뷰·3,600 step은 복셀 대비 +0.543 dB였다. 최종 렌더 36쌍의 재채점이 저장값과 일치했다. [보고서](../runs/co3dv2_toybus_view_sweep/REPORT.md) · [검증](../runs/co3dv2_toybus_view_sweep/completion_audit.json)

## `co3dv2_toybus_reconstruct24` 완료

버스 한 대에서 동일한 24장과 초기 SfM 964점을 사용해 기본 3DGS와 보관 NCSN 후보 128개를 추가한 군을 비교했다. 홀드아웃 40뷰에서 후보 추가군의 평균 전경 PSNR 차이는 −0.0145 dB(16/40뷰 개선), SSIM 차이는 +0.00195였다. [결과](../runs/co3dv2_toybus_reconstruct24/per_object.csv)

## 2026-11-24 · `co3dv2_toybus_oracle_xyzrgb_exp1` CPU 준비

개발 객체별 사진측량 참조 12,288점과 유효한 RGB 12,288행, seed 0 후보 128개를 검증했다. 세 객체에서 미관측 후보는 94/40/40개다. 보관 600회 체크포인트 SHA-256, 객체별 6/58 카메라 분할 및 순서, Gaussian/Adam, 비활성 exposure optimizer와 RNG payload를 검사했다. SH 왕복, A2~A4 속성 통제, CPU append 및 합성 clone/split/prune 보호 테스트가 통과했다. 실제 GPU 렌더와 보호 효과는 0/12 조건, pending이다. [CPU 로그](../runs/co3dv2_toybus_oracle_xyzrgb_exp1/cpu_preflight.log) · [재현](../runs/co3dv2_toybus_oracle_xyzrgb_exp1/REPRODUCE.md)

## 2026-11-24 · `co3dv2_toybus_oracle_xyzrgb_exp1` GPU 완료 및 독립 검증

RTX A5000의 12조건을 확인했다. 저장 렌더 1,914건의 전경 점수와 모델·계보 12개의 대응을 CPU에서 검증했다. 객체 균등 평균 최종 A1/A2/A3/A4는 PSNR 15.669/16.403/16.354/16.331 dB, SSIM .44523/.45953/.46114/.46267이었다. A2−A1 +.734 dB(3/3 객체), A3−A2 −.049 dB, A4−A3 −.024 dB, A4−A1 +.662 dB다. 800회에 A4 원행 2개가 보호됐고 각 최종 A4 모델에서 127–128/128 계보가 남았다. LPIPS 공식 가중치 미확보로 미측정이다. [최종 보고서](../runs/co3dv2_toybus_oracle_xyzrgb_exp1/REPORT.md) · [독립 검증](../runs/co3dv2_toybus_oracle_xyzrgb_exp1/postrun_audit/verify_artifacts.log)

## 2026-11-24 · `co3dv2_toybus_oracle_placement_exp1b` CPU 준비

공통 600회 checkpoint의 해시 및 6/58 분할을 다시 확인했다. 각 객체의 128개 후보 네 세트를 생성하거나 정확히 재사용하고, 참조를 연 뒤 18행의 기하 지표를 독립 거리 계산으로 검증했다. B2/B3/B4/B5의 객체 균등 평균 추가점 precision은 .1745/.5703/.3620/1.0000이었다. B5는 같은 사진측량 참조에서 가져온 점이다. GPU 0/18과 A/A 결과는 대기다. [CPU 로그](../runs/co3dv2_toybus_oracle_placement_exp1b/cpu_preflight.log) · [실행과 분석](../runs/co3dv2_toybus_oracle_placement_exp1b/REPRODUCE.md)

## 2026-11-25 · `co3dv2_toybus_oracle_placement_exp1b` GPU 완료 및 검증

RTX A5000의 18개 조건과 저장 렌더 2,958장을 CPU에서 검증했다. 평균 최종 전경 PSNR은 B1/B2/B3/B4/B5/B5-repeat 순서로 15.615/16.061/15.632/15.940/16.302/16.288 dB였다. B5−B2/B3/B4는 +.241/+.671/+.362 dB였고, 최종 절대 A/A 차이는 .219~.463 dB였다. LPIPS는 공식 가중치가 없어 미측정이다. [결과 및 해석](../runs/co3dv2_toybus_oracle_placement_exp1b/INTERPRETATION.md) · [CPU 검증](../runs/co3dv2_toybus_oracle_placement_exp1b/cpu_postrun.log)

## 2026-11-25 · `co3dv2_toybus_visibility_exp1c` CPU 분석 완료

E1-1/E1-2의 같은 174개 홀드아웃 카메라, 렌더 4,872장과 최종 checkpoint·PLY·계보 30조건을 검증했다. 마스크 세 조건 522개의 전경 분할과 해시를 확인했다. Visible Random−Vanilla 평균 +.056 dB, Far 시점 Oracle−Random −.027 dB, 반복 Oracle−Random +.026 dB였다. 일부 unseen 표본의 A/A 절대 차이는 .167/.822 dB이며 unseen SSIM은 유효 내부 창 부족으로 미측정이다. 추가 GPU 계산 없이 완료했다. [보고서](../runs/co3dv2_toybus_visibility_exp1c/REPORT.md) · [완료 감사](../runs/co3dv2_toybus_visibility_exp1c/completion_audit.json)

## 2026-11-25 · Toybus E2 데이터 감사와 CPU 소표본 재현

기존 105개 NPZ 및 매니페스트 해시를 검증했다. XYZ 배열은 [105,3,128,3]과 [105,4096,3]이다. 보관 6뷰를 소스 세 객체에서 재구축해 33/215/979개 SfM 행과 기존 샘플 좌표를 최대 1.78×10⁻⁷ 오차로 재현했다. 검증한 대체 6뷰 6건은 4건 성공, 같은 객체의 2건 전경 부족이었다. 이 표본 시간은 0.74–1.14초였다. E2 본 학습과 평가 지표는 미실행이다. [설계 및 감사](../E2_MODEL_DESIGN.md)

## 2026-11-25 · Toybus E2 CPU 구현 검증

실행 ID `co3dv2_toybus_e2`. 고정 6뷰 116조건 중 115개 입력을 복구했고 Train 95개와 Validation 10개는 모두 유효했다. CPU 검증에서 합성 320 update의 고정 DSM 2.863→0.328과 노이즈 기반 샘플을 기록했다. 실제 3객체로 20 update한 모델의 직접 생성 128점은 모두 유한했으며 공통 필터 통과는 42점이었다. optimizer와 입력 난수 스트림의 체크포인트 재생을 확인했다. GPU 학습과 검증 및 잠금 평가, E3는 미실행이다. [CPU 검증](../runs/co3dv2_toybus_e2/cpu_validation/validation.json) · [보고서](../E2_IMPLEMENTATION_REPORT.md)

## 2026-11-25 · Toybus E2 GPU 기하 파일럿과 Validation

실행 ID `co3dv2_toybus_e2`. RTX A5000에서 smoke와 두 모델의 6,000 step을 완료했다. 고정 검증 120건 중 22건이 128점에 미달했다. 6개 유효 paired 객체의 D−C 부족 영역 recall은 +0.179%p, D−Voxel은 −0.507%p였다. 사전 E3 진입 기준은 미충족이다. [보고서](../E2_IMPLEMENTATION_REPORT.md) · [요약](../runs/co3dv2_toybus_e2/evaluation_validation/summary.json)

## 2026-11-25 · Toybus E2 실패 원인 통합 진단

실행 ID `co3dv2_toybus_e2_failure_analysis`. 기존 원본 GPU C/D 최종점과 CPU 재실행 153 draw, Train 95·Validation 10 DSM 및 Validation 조건 교체를 분석했다. Conditional mean 거리는 CPU에서 7.885→1.228이었고 보관 GPU 첫 draw의 raw precision은 2.53%였다. Test 접근 및 추가 학습 없이 완료했다. [요약](../runs/co3dv2_toybus_e2_failure_analysis/SUMMARY.json)

## 2026-11-25 · Toybus E2 Score / 국소 ALD 추론

실행 ID `co3dv2_toybus_e2_local_denoising`. Validation 10개×3 seed의 단일 score 1,440행, 조건 차이 720행, 국소 ALD 최종 540행, 궤적 4,320행을 저장했다. σ≈0.159의 Conditional drift 16과 stochastic 16 표면 거리는 각각 0.08367과 0.15355였다. 32회 효과는 시작 σ에 따라 달랐다. [수치](../runs/co3dv2_toybus_e2_local_denoising/SUMMARY.json)

## 2026-11-25 · Toybus E2 최종 후기 drift 대응 검증

실행 ID `co3dv2_toybus_e2_ald_final`. 10개 객체×3 seed×4 draw에서 기존 ALD와 후기 drift를 대응 비교했다. 최종 후보 평균 거리 차이는 −0.03436, 완전한 짝의 부족 recall은 +0.005%p였다. 128점 충족은 둘 다 24/30, 수치 오류는 0, E3 진입은 미충족이다. [결과](../runs/co3dv2_toybus_e2_ald_final/SUMMARY.json)

## 2026-11-25 · E2-NORM CPU 비교

실행 ID `co3dv2_toybus_e2_norm`. 105개 관측, 세 프레임, 1,890개 프레임별 뷰 제거 기록, 13,530개 객체쌍·방법 행과 CPU smoke를 저장했다. 재학습이나 새 GPU 성능은 미측정이다. [정량 결과](../runs/co3dv2_toybus_e2_norm/SUMMARY.json)
## 2026-11-25 · STEP 2 단일 객체 fit · GPU 완료

실행 ID `co3dv2_toybus_e2_singlefit`. CPU preflight 후 RTX A5000에서 20-update smoke와 6,000-update fit(118.80초, peak allocated 50.41 MiB), 여섯 checkpoint 및 3-seed ALD/Score 평가를 완료했다. Fixed-probe ε-MSE는 step 0보다 12/12 σ에서 감소했고 작은 네 σ 평균은 1.04383→0.84725, denoise gain은 +.01309였다. 그러나 step 6000 생성 평균 거리 .61021, Precision/Recall/F-score .06250/.00881/.01541, Chamfer .93745로 cached Oracle .03620/.98177/.17967/.30373/.19714에 미달했다. 기존 multi-object NCSN(.1.33107/.02865/.00411/.00708/1.83028)보다 좋아졌지만 사전 gate는 실패했다. CSV metrics의 독립 재계산 오차는 0, 초기 Gaussian noise는 Oracle cache와 seed별 정확히 일치했다. Validation/Test와 E3는 사용하지 않았다. [보고서](../runs/co3dv2_toybus_e2_singlefit/REPORT.md) · [정량표](../runs/co3dv2_toybus_e2_singlefit/checkpoint_summary.csv) · [재현](../runs/co3dv2_toybus_e2_singlefit/REPRODUCE.md)

## 2026-11-25 · STEP 2 단일 객체 기본 분포 진단

실행 ID `co3dv2_toybus_e2_basic_distribution`. E2 고정 Train 순서의 첫 유효 객체 `104_12348_21852` (SfM 206, deficit target 2,269)를 결과 확인 전에 선택했다. 동결 Conditional 6,000-step 모델과 target-pool Oracle mixture score를 CPU에서 독립 Gaussian Noise의 seed 0/1/2로 paired ALD했다. 최종 생성→target mean은 Oracle 0.03620, NCSN 1.33107이다. Precision/Recall은 Oracle .98177/.17967, NCSN .02865/.00411; 직접 target 표본의 precision 1.0은 같은 pool 내 추출·채점의 자명한 값이다. σ=.02에서 NCSN single-denoise 거리 개선은 .00036, Oracle은 .01832였고 score cosine은 .1639였다. 단일 Train 객체, pointwise mixture Oracle 대 joint NCSN, target-pool 재사용의 낙관 편향을 한계로 기록한다. 학습·GPU·Validation/Test·E3는 실행하지 않았다. [보고서](../runs/co3dv2_toybus_e2_basic_distribution/REPORT.md) · [요약](../runs/co3dv2_toybus_e2_basic_distribution/SUMMARY.json)


## ORACLE-GEO-STEP1-CPU · 24-view 기하 후보 준비 (2026-11-26)

- **상태:** CPU 사전검증 완료; GPU 렌더/평가 pending. 기존 학습이나 체크포인트를 변경하지 않았다.
- **목적:** 사진측량 Oracle 삽입 성과와 별개로, 추가 18뷰로 만든 24-view SfM의 지원 부족 영역이 실제 6-view 3DGS에 쓸 만한 후보를 제공하는지 확인한다.
- **입력:** 기존 개발 객체 `407_55021_106540`, `426_59654_115487`, `77_7953_16424`; 기존 6-view SfM 및 600-step fork, E1-1 photo Oracle과 E1-2 random 후보.
- **관측:** 6-view SfM 394/155/223점, 24-view foreground SfM 964/1022/852점, photo reference 각 12,288점. 24→6 최근접 거리가 canonical .08보다 큰 24-view 점 비율은 49.1/74.9/64.7%. 기존 geometric support와 .045 spacing 이후 C 후보 128개를 세 객체 모두 확보했다. B/C/D non-XYZ SH DC, scale .04, opacity .05, identity rotation, higher SH zero가 일치했다.
- **평가 분할:** 24-view 학습 24장 중 기존 6 입력 6장과 추가 관측 18장. 이 24장 모두를 평가에서 제외하고 공통 40장을 사용한다. 이전 58-view 점수는 재사용하지 않는다. D의 photo PLY 원본 카메라 overlap은 불명이다.
- **실행 및 산출물:** CPU 명령 `PYTHONPATH=/usr/lib/python3/dist-packages /usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/python -B -u experiments/sfm_ncsn/co3d_oracle_geometry_step1.py prepare --output runs/co3dv2_toybus_oracle_geometry_step1_ready`. [보고서](../runs/co3dv2_toybus_oracle_geometry_step1_ready/REPORT.md), [CPU 기하 CSV](../runs/co3dv2_toybus_oracle_geometry_step1_ready/cpu_geometry.csv), [후보 감사](../runs/co3dv2_toybus_oracle_geometry_step1_ready/candidate_audit.json).
- **검증:** Python syntax, xyz/rgb finite 및 shape, shared-frame 왕복, view split disjointness, 128점 후보, exact D reuse, B/C/D insertion attributes 통제 통과. CPU 실행 중 SciPy–NumPy compatibility warning이 출력됐으나 거리/최근접 계산은 완료됐다.
- **렌더 재사용 및 다음:** 기존 E1-1 A1/A2, E1-2 B1/B2의 source checkpoint, camera order, candidate 및 40개 PNG hash를 CPU에서 검증했다. 저장 렌더를 재채점해 A/B/D와 A/A repeat를 사용한다. GPU 신규 계산은 6뷰 C 3조건과 기존 산출물이 없는 24뷰 E 2조건(총 5조건)이다. 사용자가 GPU가 보이는 가상환경에서 `REPRODUCE.md` 명령을 실행하면 된다. NCSN 학습과 E3는 범위 밖.

## ORACLE-GEO-STEP1-GPU-RETRY · stage 경로 오류 수정 (2026-11-26)

사용자 GPU의 첫 실행은 C 조건의 `checked_stage()`가 부모 실행 디렉터리 생성 전에 `attempt_*` 임시 폴더를 만들면서 `FileNotFoundError`로 중단됐다. 해당 단계의 학습은 시작되지 않았고 완료 포인터도 없음을 확인했다. runner가 C/E stage 디렉터리를 먼저 생성하도록 수정하고 Python syntax 및 기록된 PyTorch 가상환경에서 CLI를 재검증했다. 준비 config의 runner SHA-256도 갱신했다. 동일 출력 경로로 GPU 명령을 재실행하면 된다. GPU 산출물은 여전히 pending이다. [재현 및 복구 안내](../runs/co3dv2_toybus_oracle_geometry_step1_ready/REPRODUCE.md)

두 번째 GPU 재개는 407 객체 C의 초기 속성 구성에서 E1-2 helper가 B5 및 전체 arm 목록을 전제해 중단됐다. 학습 업데이트 전 실패했으며 attempt 폴더는 보존했다. 신규 runner에서 고정 NPZ에 실제 포함된 B3/B5 배열만 helper에 전달하고, 공통 SH·scale·rotation·opacity 검사를 유지하도록 runtime arm 목록을 조정했다. 준비 checkpoint와 후보 NPZ를 이용한 CPU 초기화 검증을 통과했다. runner/config hash를 갱신했으며 같은 GPU 명령으로 재실행한다. [복구 안내](../runs/co3dv2_toybus_oracle_geometry_step1_ready/REPRODUCE.md)

세 번째 GPU 시도는 `ForkControl.start()`에서 장면의 입력 카메라 순서/exposure mapping이 공통 checkpoint와 다르다고 판정되어 종료됐다. 신규 runner에 입력 이미지 이름 집합을 checkpoint와 대조하고, 동일한 카메라 객체를 checkpoint의 저장 순서와 exposure 인덱스로 정렬하는 복구 hook을 추가했다. 카메라 선택은 바꾸지 않으며 원본 checkpoint도 수정하지 않는다. CPU synthetic alignment 검사를 통과했고 runner hash를 갱신했다. [재현/복구 기록](../runs/co3dv2_toybus_oracle_geometry_step1_ready/REPRODUCE.md)

세 번째 GPU 로그로 camera alignment hook 이전 단계의 데이터 분할 오류를 확인했다. 신규 실행기가 기존 E1 runner의 `sceneLoadTypeCallbacks` 패치를 누락해 vendor 기본 LLFF holdout이 적용되었고, 그 결과 전체 scene에서 55개 train camera가 전달됐다. 이는 체크포인트 정렬 문제가 아니다. C 학습 및 신규 E 렌더 생성 때 기존과 동일한 `llffhold=0` reader를 명시적으로 등록하도록 수정했다. 407의 COLMAP `images.txt`/`test.txt` CPU 감사에서 총 64개, held-out 58개, 정확히 6개 입력 train camera의 여집합을 확인했다. 준비 데이터는 재생성하지 않으며 같은 GPU 명령을 재시도한다. [수정 이력 및 재현](../runs/co3dv2_toybus_oracle_geometry_step1_ready/REPRODUCE.md)

## ORACLE-GEO-STEP1-GPU-EVAL-SPLIT · 공통 평가 분할 복구 (2026-11-26)

407/C의 `attempt_y4xx61p7`은 6-view checkpoint 복원 뒤 초기 평가에서 58개 실제 held-out 카메라와 40개 target의 불일치로 중단됐다. 기존 6/58 분할을 읽어 확인한 뒤 C의 평가 카메라만 공통 40장으로 제한했다. 세 객체에 대해 CPU loader, checkpoint, exposure, 후보, ADC RNG 일정과 E 24/40 분할을 검증했다. 새 GPU 성능은 대기 중이다. [재현 및 복구](../runs/co3dv2_toybus_oracle_geometry_step1_ready/REPRODUCE.md)

## ORACLE-GEO-STEP1-GPU · 24뷰 SfM 위치 삽입 비교 완료 (2026-11-26)

RTX A5000에서 C 3조건과 E 2조건을 완료했다. 세 객체의 공통 40뷰에서 C−A +0.4313 dB/+0.00712 SSIM, C−B +0.0179 dB/+0.00101, C−D −0.3150 dB/−0.00912를 얻었다. C−B 개선은 1/3 객체였고 그 객체를 제외하면 −0.1574 dB였다. 참고군 E−A는 +6.6011 dB였다. CPU 재채점 960장과 18개 객체·실험군의 집계, C의 optimizer 분기와 최종 PLY·계보를 검증했다. [보고서](../runs/co3dv2_toybus_oracle_geometry_step1_ready/REPORT.md) · [완료 감사](../runs/co3dv2_toybus_oracle_geometry_step1_ready/postrun_audit.json)

## Toybus E2 Oracle Score 증류 CPU smoke

12개 σ의 analytic mixture gradient를 확인했다. Train 104에서 증류 및 DSM 각 8 update와 192회 ALD를 완료했다. [결과](../runs/co3dv2_toybus_e2_oracle_score/REPORT.md)

## 2026-12-12 · 최종 E 시작 위치 대조

실행 ID `co3dv2_toybus_e2_oracle_score/paired_start_diagnostic` · 실행기 준비 및 구문·입력 해시 검증 완료 · GPU 실행 대기.

| 항목 | 사전 정의 |
|---|---|
| 연구 목적 | 동결 최종 E의 참조점 근처 복원 능력과 독립 노이즈에서 그 영역까지 접근하는 능력을 구분한다. |
| 가설 | 같은 남은 ALD 과정에서도 출발 위치를 참조 근처로 바꾸면 24뷰 SfM 부족 영역의 최종 recall이 높아진다. |
| 이론적 근거 | 시작 위치에 따라 모델이 score를 평가하는 좌표가 달라진다. 같은 모델과 후속 난수에서 위치만 바꾸면 해당 개입의 영향을 짝지어 관찰할 수 있다. |
| 검증 방법 | Validation 10객체 × seed 0·1·2에서 최종 E와 6뷰 조건을 고정한다. 첫 draw의 독립 노이즈 경로를 처음 5개 수준에서 그대로 실행하고, σ≈0.449의 첫 update 직전에 참조점 128개에 해당 σ의 잡음을 더한 분기를 추가한다. 이후 두 분기에 동일한 CUDA 난수 텐서와 기존 ALD를 적용한다. 양쪽의 필터 전 128점으로 시작·종료 및 수준별 평균 최근접 거리, p90, precision, deficit recall을 계산한다. 거리 임계값은 기존 정규화 거리 0.08이다. |
| 결과별 해석 | 참조 근처 분기에서 시작보다 거리와 coverage가 개선되고 원래 경로의 종료 결과도 앞서면 접근 단계의 병목을 지지한다. 시작 시점의 우위만 유지되거나 그 분기에서도 복원이 약하면, 참조 근처에서 score와 남은 ALD가 보이는 한계를 함께 검토한다. 이 비교는 참조를 의도적으로 사용하는 진단으로 기존 Gate 지표와 별도다. |
| 종료 조건 | 고정된 30쌍의 실행과 시작·종료 짝 지표를 검증하면 종료한다. 잠금 Test는 사용하지 않는다. |

GPU가 할당된 터미널에서 실행한다.

```bash
cd /home/20223154/NCSN_3DGS_RESEARCH_SPEC
PYTHONPATH=/usr/lib/python3/dist-packages OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/python -B -u \
  experiments/sfm_ncsn/co3d_e2_paired_start.py
```

기본 출력은 `runs/co3dv2_toybus_e2_oracle_score/paired_start_diagnostic/`이다. `per_level.csv`에 각 σ의 측정, `paired.csv`에 객체·seed별 시작과 종료 및 대응 차이, `summary.json`에 평균, `completion.json`에 완료 상태를 저장한다. 각 NPZ에는 두 분기의 시작·종료 좌표가 들어 있다. 기존 출력이 있으면 `--output`으로 새 경로를 지정한다. [실행기](../experiments/sfm_ncsn/co3d_e2_paired_start.py)

### GPU 실행 완료 및 검증

사용자가 RTX 3090에서 실행했다. PyTorch `2.14.0+cu130`, 39.32초. Validation 30쌍, 480개 수준별 평가 행, 30개 좌표 NPZ를 확인했다. 저장된 시작·종료 좌표의 네 지표를 최근접 거리로 독립 재채점했다. 최대 절대차는 거리 `1.65e-6` 미만, precision 0, 부족 recall `1.45e-9` 미만이었다. 체크포인트·매니페스트·러너·기존 Gate의 해시와 짝별 평균을 대조했다. 원래 경로의 첫 draw는 기존 Gate와 같은 난수 식을 썼으며 GPU가 달라 좌표가 비트 단위로 일치하지 않았다. 이 비교의 두 분기는 동일한 RTX 3090 실행에서 얻었다. [완료 기록](../runs/co3dv2_toybus_e2_oracle_score/paired_start_diagnostic/completion.json) · [실행 설정](../runs/co3dv2_toybus_e2_oracle_score/paired_start_diagnostic/config.json)

| 시작 조건 | 평균 최근접 거리 ↓ | p90 거리 ↓ | 생성 precision ↑ | 부족 recall ↑ |
|---|---:|---:|---:|---:|
| 원래 독립 노이즈 경로 | 1.470 → 1.107 | 2.880 → 2.071 | 0.677% → 1.875% | 0.221% → 0.419% |
| 참조점 근처 | 0.351 → 0.399 | 0.636 → 0.745 | 4.688% → 3.802% | 1.469% → 1.200% |

참조점 근처 분기는 원래 경로보다 높은 최종 부족 recall을 기록했다(짝 평균 +0.780%p). 출발 시점에 이미 +1.249%p 차이가 있었고, 이 분기의 자체 부족 recall은 −0.269%p였다. 자체 평균 거리는 9/10객체, 27/30쌍에서 증가했다. 참조 근처 분기의 평균 거리는 σ≈0.449의 첫 16회에서 0.351 → 0.413으로 늘었고 이후 0.399까지 회복했다. 이 조건에서 출발 위치가 최종 성능에 영향을 줬으며, 남은 E+ALD 구간은 참조 근처 출발의 기하 이점을 일부 잃었다. score와 ALD 확률 항의 개별 기여는 미확정이다. 기존 Gate와 잠금 Test 판정 범위는 유지했다. [수준별 결과](../runs/co3dv2_toybus_e2_oracle_score/paired_start_diagnostic/per_level.csv) · [짝별 결과](../runs/co3dv2_toybus_e2_oracle_score/paired_start_diagnostic/paired.csv) · [평균](../runs/co3dv2_toybus_e2_oracle_score/paired_start_diagnostic/summary.json)

## 2026-12-12 · 최종 E ALD 확률 항 대조

실행 ID `co3dv2_toybus_e2_oracle_score/paired_drift_diagnostic` · 실행기 준비 · GPU 실행 대기.

| 항목 | 사전 정의 |
|---|---|
| 연구 목적 | 시작 위치 대조에서 확인한 참조 근처 기하 저하에 ALD 확률 이동이 기여하는지 확인한다. |
| 가설 | σ≈0.449의 첫 16회에서 확률 항을 없애면 기존 ALD보다 참조 평균 거리·p90이 줄고 부족 recall이 개선된다. |
| 이론적 근거 | ALD update는 학습된 score에 따른 이동과 평균 0의 확률 이동을 더한다. 동일 상태에서 출발한 짝 비교로 이 구간에서 확률 항을 포함했을 때의 영향을 관찰한다. |
| 검증 방법 | 이전 GPU 실행의 `reference_near_start` 좌표를 Validation 10객체 × 3 seed에서 읽는다. 최종 E, 6뷰 조건, σ, score 이동 계수와 16회 예산을 고정한다. 원래 CUDA 난수로 stochastic을 재생하고, 짝에서는 확률 이동만 0으로 둔다. 시작 및 16회 후 필터 전 128점의 평균 거리·p90·precision·부족 recall을 채점하며 stochastic 재현 오차를 저장한다. |
| 결과별 해석 | drift에서 거리와 부족 recall이 함께 개선되면 확률 항이 이 구간의 저하에 기여한다. 거리만 줄면 표면 접근과 coverage의 효과를 나누어 해석한다. drift에서도 출발점 대비 악화가 남으면 현재 score 이동의 방향·크기를 추가 점검한다. 결과 범위는 참조 근처 시작의 해당 σ 한 단계다. |
| 종료 조건 | 30쌍과 stochastic 대조의 재현 오차 검증을 완료하면 종료한다. 잠금 Test 및 정식 E3에는 연결하지 않는다. |

```bash
cd /home/20223154/NCSN_3DGS_RESEARCH_SPEC
PYTHONPATH=/usr/lib/python3/dist-packages OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/python -B -u \
  experiments/sfm_ncsn/co3d_e2_paired_drift.py
```

출력은 `runs/co3dv2_toybus_e2_oracle_score/paired_drift_diagnostic/`의 `paired.csv`, `summary.json`, `completion.json` 및 좌표 NPZ다. [GPU 실행기](../experiments/sfm_ncsn/co3d_e2_paired_drift.py)

### 확률 항 대조 GPU 완료 및 검증

RTX 3090, PyTorch `2.14.0+cu130`에서 30쌍을 5.10초에 완료했다. 각 쌍의 시작 좌표가 직전 실험 NPZ와 정확히 일치했고, 원래 ALD 재현과 직전 σ≈0.449의 종료 행 사이에 네 기하 지표 모두 차이가 0이었다. NPZ 30개의 좌표를 독립적으로 재채점한 뒤 CSV와 대조했다. 최대 절대차는 평균 거리 `4.99e-8` 미만, p90 `2.99e-7` 미만, precision 0, 부족 recall `1.48e-9` 미만이다. 체크포인트, 기존 Gate, 실행기 및 원본 자료 해시도 일치했다. [완료 기록](../runs/co3dv2_toybus_e2_oracle_score/paired_drift_diagnostic/completion.json) · [실행 설정](../runs/co3dv2_toybus_e2_oracle_score/paired_drift_diagnostic/config.json)

| 같은 참조 근처 시작, σ≈0.449 | 평균 최근접 거리 ↓ | p90 거리 ↓ | 생성 precision ↑ | 부족 recall ↑ |
|---|---:|---:|---:|---:|
| 시작 | 0.35088 | 0.63628 | 4.688% | 1.469% |
| 원래 ALD, 16회 | 0.41331 | 0.76960 | 4.297% | 1.534% |
| 확률 항을 0으로 둔 ALD, 16회 | 0.28209 | 0.48656 | 7.344% | 2.218% |

확률 항 제거군은 stochastic 대비 평균 거리가 **30/30쌍**에서 줄었고, precision과 부족 recall이 각각 **24/30쌍**에서 높았다. 부족 recall의 평균 차이는 **+0.684%p**, 객체별 seed 평균에서는 **8/10객체**가 양수다. 제거군은 자신의 시작점보다도 평균 거리가 0.06879 줄었고 부족 recall이 0.749%p 올랐다. 따라서 이 시작 조건에서 최종 E의 score 이동은 참조에 접근하는 데 도움이 됐으며 확률 항을 포함한 update가 거리 악화에 기여했다. 이 결과의 범위는 참조 근처 시작과 σ≈0.449 한 단계다. 독립 노이즈 초기화의 전체 생성이나 기존 Geometry Gate의 효과는 미검증이다. [짝별 지표](../runs/co3dv2_toybus_e2_oracle_score/paired_drift_diagnostic/paired.csv) · [평균 및 재현 오차](../runs/co3dv2_toybus_e2_oracle_score/paired_drift_diagnostic/summary.json)

## 2026-12-12 · 최종 E score 이동 반복 횟수 대조

실행 ID `co3dv2_toybus_e2_oracle_score/drift_steps_diagnostic` · 실행기 준비 · GPU 실행 대기.

| 항목 | 사전 정의 |
|---|---|
| 연구 목적 | σ≈0.449에서 확률 항 없이 score 이동을 16회보다 늘렸을 때 부족 영역 보완이 더 좋아지는지 판단한다. |
| 가설 | score가 유효한 범위에서는 추가 이동이 참조 거리와 부족 영역 recall을 함께 개선한다. |
| 이론적 근거 | score 이동 계수를 고정해 반복을 늘리면 같은 추정 벡터장을 더 오래 따라간다. 참조에 가까워질 수 있고, 일부 영역에 집중되면 거리와 coverage가 다른 방향으로 변할 수 있다. |
| 검증 방법 | 앞선 RTX 3090 실행의 Validation 10객체 × 3 seed별 참조 근처 시작점과 최종 E를 재사용한다. σ와 score 이동 계수는 고정하고 확률 항은 0으로 둔다. 한 궤적에서 0·16·24·32·48·64회 좌표와 필터 전 128점의 거리·p90·precision·부족 recall을 기록한다. 16회 좌표를 보관 값과 대조한다. |
| 결과별 해석 | 거리와 recall이 함께 개선되면 해당 반복 수를 국소 개선 후보로 본다. 거리만 개선되면 coverage 개선의 근거는 부족하다. 16회 직후부터 지표가 정체되면 반복 증가의 필요성이 낮다. |
| 종료 조건 | 30개 궤적의 180개 측정과 16회 재현 오차를 검증한다. 최대 반복 수 64에서 종료한다. 기존 Gate와 잠금 Test는 별도다. |

```bash
cd /home/20223154/NCSN_3DGS_RESEARCH_SPEC
PYTHONPATH=/usr/lib/python3/dist-packages OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/python -B -u \
  experiments/sfm_ncsn/co3d_e2_drift_steps.py
```

출력 경로는 `runs/co3dv2_toybus_e2_oracle_score/drift_steps_diagnostic/`이다. `summary_by_step.csv`에 반복별 평균, `per_step.csv`에 객체·seed별 측정, `summary.json`에 16회 좌표 재현 오차, `completion.json`에 완료 상태를 저장한다. [GPU 실행기](../experiments/sfm_ncsn/co3d_e2_drift_steps.py)

### 이동 횟수 대조 GPU 완료 및 검증

RTX 3090에서 8.76초에 30개 궤적의 180개 측정을 완료했다. 저장된 시작점과 16회 좌표 모두 이전 확률 항 대조의 NPZ와 정확히 일치했다. 저장된 180개 점군의 네 지표를 최근접 거리로 재채점했고, 집계 CSV 및 JSON과 대조했다. 최대 절대차는 평균 거리 `4.99e-8` 미만, p90 `2.99e-7` 미만, precision 0, 부족 recall `5.24e-9` 미만이다. [완료 기록](../runs/co3dv2_toybus_e2_oracle_score/drift_steps_diagnostic/completion.json) · [회차별 원본](../runs/co3dv2_toybus_e2_oracle_score/drift_steps_diagnostic/per_step.csv)

| 이동 횟수 | 평균 최근접 거리 ↓ | p90 거리 ↓ | 생성 precision ↑ | 부족 recall ↑ |
|---:|---:|---:|---:|---:|
| 0 | 0.35088 | 0.63628 | 4.688% | 1.469% |
| 16 | 0.28209 | 0.48656 | 7.344% | 2.218% |
| 24 | 0.27057 | 0.45276 | 8.255% | 2.668% |
| 32 | 0.26702 | 0.42777 | 7.786% | 2.545% |
| 48 | 0.27585 | 0.42116 | 6.563% | 1.912% |
| 64 | 0.28664 | 0.42894 | 6.042% | 1.194% |

24회는 16회 대비 평균 거리 −0.01151, precision +0.911%p, 부족 recall +0.450%p다. 부족 recall은 30쌍에서 16개 개선·3개 동률·11개 하락이며 객체별 seed 평균에서는 5/10개가 개선됐다. 32회는 24회보다 평균 거리가 0.00356 더 낮지만 부족 recall은 0.123%p 낮다. 48회에서는 p90가 가장 작고, 64회에서는 부족 recall이 시작점보다 낮았다. 실측한 반복 수에서는 24회를 부족 영역 보완의 후속 후보로 둔다. 24회가 미측정 반복 수까지 포함한 최적값인지와 독립 노이즈 전체 생성에 도움이 되는지는 미검증이다. [요약 표](../runs/co3dv2_toybus_e2_oracle_score/drift_steps_diagnostic/summary_by_step.csv)

## 2026-12-12 · 최종 E 24회 탐색 렌더 미리보기

실행 ID `co3dv2_toybus_e2_oracle_score/drift_24_render_preview` · 실행기 및 보관 자료 검증 완료 · GPU 실행 대기.

| 항목 | 사전 정의 |
|---|---|
| 연구 목적 | 저장된 score 이동 24회 후보가 삽입됐을 때 실제 3DGS 렌더가 어떻게 보이는지 확인한다. |
| 가설 | 16회와 24회 좌표 차이가 같은 3DGS 최적화와 새 시점에서 시각적 차이를 낼 수 있다. |
| 이론적 근거 | Gaussian 수와 초기 속성을 고정하면 두 삽입군의 배치 차이가 후속 최적화 경로에 미치는 영향을 비교할 수 있다. |
| 검증 방법 | 이전 시연에 사용한 Validation 노란 버스 `426_59617_115270`, seed 0을 정했다. 기존 6뷰 600회 체크포인트에서 Vanilla, 참조 근처 16회와 24회의 저장 후보 각 128점 분기를 같은 GPU에서 1,000회까지 이어 간다. 후자의 색·scale·opacity 초기값은 기존 공통 정책을 재사용한다. 기존 40개 held-out 뷰에서 전경 PSNR·SSIM을 저장하고 그중 4개 뷰의 비교 PNG를 생성한다. |
| 결과별 해석 | 16회 대비 같은 시점의 가시적 차이와 평균 지표를 함께 비교한다. 24뷰 참조 근처 출발을 사용한 한 객체의 미리보기로 해석한다. |
| 종료 조건 | 세 실험군의 40뷰 렌더와 4뷰 비교 PNG를 확인한다. Stage 5의 기존 Gate, 잠금 Test 및 정식 E3 판정 범위는 유지한다. |

```bash
cd /home/20223154/NCSN_3DGS_RESEARCH_SPEC
PYTHONPATH=/usr/lib/python3/dist-packages OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/python -B -u \
  experiments/sfm_ncsn/co3d_e2_render_drift_preview.py
```

결과 경로 `runs/co3dv2_toybus_e2_oracle_score/drift_24_render_preview/`의 `comparison.png`, `summary.csv`, `per_view.csv`, `completion.json`을 확인한다. [실행기](../experiments/sfm_ncsn/co3d_e2_render_drift_preview.py)

### 24회 렌더 미리보기 GPU 완료 및 검증

RTX 3090에서 63.00초에 세 조건을 완료했다. 분기별 40뷰 순서, 0/128/128점 삽입 수, 최종 640×480 PNG 120장 및 비교 PNG를 검증했다. 뷰별 CSV에서 요약 지표를 재집계했고 후보·공통 체크포인트·렌더 설정·러너의 해시를 확인했다. 전경 PSNR/SSIM은 Vanilla 15.508 dB/.51793, 16회 17.561 dB/.52602, 24회 17.321 dB/.53024였다. 24회는 16회 대비 평균 PSNR −0.240 dB, 평균 SSIM +0.00422였고 PSNR은 6/40뷰에서 높았다. 그림의 앞쪽 시점은 형태를 보존했고, 000132 및 000197에서는 두 삽입군 모두 형태가 무너졌다. 결과 범위는 참조 근처 시작의 한 Validation 객체다. [비교 PNG](../runs/co3dv2_toybus_e2_oracle_score/drift_24_render_preview/comparison.png) · [요약 CSV](../runs/co3dv2_toybus_e2_oracle_score/drift_24_render_preview/summary.csv)

## 2026-12-12 · 24뷰/48뷰 학습 참조 감사

실행 ID `co3dv2_toybus_e2_oracle_score/reference_view_audit_24_48`.

| 항목 | 사전 정의 |
|---|---|
| 연구 목적 | 입력 6뷰가 고정된 상태에서 48뷰 참조가 24뷰 대비 새로운 부족 영역을 담는지 확인한다. |
| 가설 | 기존 참조 카메라에서 먼 방향을 우선 채우면 6뷰에서 관측 근거가 부족한 영역의 SfM 참조 coverage가 증가한다. |
| 이론적 근거 | known-pose SIFT 삼각측량은 한 영역이 두 카메라 이상에서 특징점 대응을 얻어야 한다. 추가 방향을 쓰면 기존 참조에 없는 영역에 대응을 얻을 수 있다. 조합 수 증가 및 일대일 트랙 제거도 참조 점 수와 분포에 영향을 준다. |
| 검증 방법 | 전체 Train 95개의 24뷰 최근접 방향 각도 p90 순위를 구한 뒤 25·50·75% 지점에서 세 객체를 고정한다. 같은 6뷰 및 기존 24장을 보존하며, 기존 및 추가로 선택된 뷰들과 최소 각도가 가장 큰 적격 뷰를 반복 추가한다. 같은 삼각측량 절차로 24·48뷰를 짝지어 만들고 기존 deficit 0.12, voxel 0.045를 유지한다. 공통 CO3D PLY의 부족 영역 표본을 고정하고 거리 0.08 이내 coverage를 비교한다. 기존 6뷰의 보관 MVS 깊이·유효 마스크와 기존 primary 임계값으로 가시·미관측·미확정을 나누며, 가림 또는 시야 밖이 6뷰 모두에서 확인돼야 미관측으로 분류한다. |
| 결과별 해석 | 미관측 PLY 표본 coverage와 24뷰 참조와 먼 신규 타깃이 함께 늘면 48뷰 학습 참조를 만들 근거가 된다. 참조 점 수만 늘거나 미확정 비중이 크면 미관측 표면 보완에 대한 해석을 제한한다. CO3D PLY와 깊이맵은 사진측량 기반 참조다. |
| 종료 조건 | 사전 선택한 Train 3개 객체와 6·24·48뷰 관계, 저장 좌표 및 집계를 검증하면 종료한다. Validation·잠금 Test·기존 Gate는 기존 평가 범위를 유지한다. |

```bash
cd /home/20223154/NCSN_3DGS_RESEARCH_SPEC
PYTHONPATH=/usr/lib/python3/dist-packages OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/python -B -u \
  experiments/sfm_ncsn/co3d_e2_reference_view_audit.py
```

기존 OpenCV의 CPU SfM 데이터 준비 경로를 사용한다. 출력 경로는 `runs/co3dv2_toybus_e2_oracle_score/reference_view_audit_24_48/`이며, `objects.csv`, `visibility.csv`, `depth_audit.csv`, 객체별 NPZ와 프레임 목록을 저장한다. [실행기](../experiments/sfm_ncsn/co3d_e2_reference_view_audit.py)

### 24뷰/48뷰 참조 감사 완료 및 검증

OpenCV 5.0.0의 기존 CPU SfM을 Train 3개 객체에서 48.25초에 완료했다. 48뷰 각각이 기존 24장과 고정 6장을 포함하고, 24뷰 부족 타깃 배열이 보관본과 3/3 객체에서 정확히 일치했다. 48뷰 타깃의 6뷰 대비 거리 조건, 24뷰 타깃으로부터 0.08 밖인 신규점 및 고정 PLY coverage를 NPZ에서 독립 재집계해 CSV와 일치함을 확인했다. SciPy의 NumPy 버전 경고가 있었으며, 별도 NumPy 환경의 최근접 재채점도 일치했다. [객체별 타깃](../runs/co3dv2_toybus_e2_oracle_score/reference_view_audit_24_48/objects.csv) · [완료 기록](../runs/co3dv2_toybus_e2_oracle_score/reference_view_audit_24_48/completion.json)

| Train 객체 | 24뷰 부족 타깃 | 48뷰 부족 타깃 | 기존 24뷰에서 거리 0.08 밖인 48뷰 타깃 |
|---|---:|---:|---:|
| `426_59728_116050` | 98 | 460 | 352 |
| `442_63442_125404` | 438 | 1,032 | 555 |
| `504_72687_141371` | 668 | 1,576 | 701 |

| 6뷰 기준 가시성 | 공통 PLY 부족 표본 수 | 24뷰 coverage | 48뷰 coverage | 신규 48뷰 타깃 |
|---|---:|---:|---:|---:|
| 가시 | 3,599 | 477/3,599 (13.254%) | 1,090/3,599 (30.286%) | 39 |
| 미관측 | 3 | 0/3 | 0/3 | 71 |
| 미확정 | 26,557 | 3,056/26,557 (11.507%) | 5,869/26,557 (22.100%) | 1,498 |

미관측 신규점 71개를 6개 원래 카메라로 다시 투영했다. 모두 여섯 영상의 화면 밖 조건에 해당했으며, 영상 내부에서 깊이로 가려짐을 확인한 경우는 0개였다. 이 71개 중 공통 PLY 부족 표본에 0.08 이내로 접근한 점도 0개였다. 미관측 평가 표본이 3개라 화면 밖이나 실제 가림 영역의 coverage 이득을 독립적으로 확인하기 어렵다. 기존 6뷰에서 대응이 잡힌 SfM 관측 중 유효 깊이에 겹친 123개 끝점의 80개가 0.08 이내로 정합했다. 48뷰 참조의 이득은 **가시 부족 영역**에서 확인했고, 실제 가림 영역을 목표로 한 학습 확대는 더 풍부한 평가 근거가 필요하다. [가시성별 지표](../runs/co3dv2_toybus_e2_oracle_score/reference_view_audit_24_48/visibility.csv) · [깊이 감사](../runs/co3dv2_toybus_e2_oracle_score/reference_view_audit_24_48/depth_audit.csv)

## 2026-12-12 · 저장된 24회 후보와 Deficit Voxel 재채점

`drift_steps_diagnostic`의 참조 근처 시작 좌표와 24회 좌표, `final_e_geometry_gate`의 Deficit Voxel 첫 raw draw를 고정 Validation 10개 × 3 seed에서 동일한 24뷰 deficit 참조, 임계값 0.08, 필터 전 128점으로 재채점했다. 모델 재추론이나 렌더 실행 없이 저장 좌표만 사용했다. 매니페스트와 참조·Voxel 후보의 해시, 객체·seed 및 점 수를 대조했다. [24회 좌표 원본](../runs/co3dv2_toybus_e2_oracle_score/drift_steps_diagnostic/) · [동결 Voxel 후보 기록](../runs/co3dv2_toybus_e2_oracle_score/final_e_geometry_gate/frozen_proposals.json)

| 후보 | 평균 최근접 거리 ↓ | 생성 precision ↑ | 부족 recall ↑ |
|---|---:|---:|---:|
| Deficit Voxel 첫 raw draw | 0.47106 | 2.8125% | 0.7040% |
| 참조 근처 시작 | 0.35088 | 4.6875% | 1.4692% |
| 참조 근처에서 최종 E로 score 이동 24회 | 0.27057 | 8.2552% | 2.6678% |

참조 근처 시작 자체가 Voxel보다 부족 recall이 0.765%p 높았고, E의 24회 이동 뒤 같은 분기의 recall이 추가로 1.199%p 상승했다. 24회 결과의 Voxel 대비 차이는 +1.964%p였지만, 검증용 24뷰 타깃으로 초기 좌표를 구성한 진단에 해당한다. 일반 6뷰 추론의 동일 타깃 Gate에서는 원래 최종 E의 부족 recall 0.863%, Deficit Voxel 1.120%였으며, 독립 노이즈에서 출발하는 24회 설정은 미실행이다. [공식 Gate 원본](../runs/co3dv2_toybus_e2_oracle_score/final_e_geometry_gate/gate.json)

## 2026-12-12 · 6뷰 독립 노이즈 추론에서 24회 비교

실행 ID `co3dv2_toybus_e2_oracle_score/six_view_drift_comparison` · CUDA 실행기 준비 · GPU 실행 대기.

| 항목 | 사전 정의 |
|---|---|
| 연구 목적 | 참조 근처에서 확인한 24회 score 이동 효과가 독립 노이즈부터 시작하는 6뷰 전체 생성에서도 나타나는지 확인하고, 동일 타깃 Deficit Voxel과 비교한다. |
| 가설 | σ≈0.449에서의 확률 항 제거와 추가 score 이동이 최종 부족 recall을 높이고 생성 precision을 유지한다. |
| 이론적 근거 | 국소 대조에서 score 이동은 표면 접근을 개선했고 확률 항은 그 개선을 줄였다. 이를 전체 경로의 같은 구간에 적용하면 후속 스케줄에 전달되는 후보 위치가 달라진다. |
| 검증 방법 | Validation 10객체 × 3 seed에서 동결 E, 6뷰 SfM 조건, 독립 가우시안 초기 후보, 난수 스트림을 고정한다. σ≈0.449의 기존 ALD 16회, 확률 항 없는 16회, 확률 항 없는 24회를 비교한다. 나머지 σ 단계에서는 세 방법에 같은 난수와 반복 수를 사용하고 24회 군의 추가 8회는 난수를 소비하지 않는다. 최대 4회×128점과 기존 공통 필터를 유지한다. 동일 Train 타깃으로 만든 기존 Deficit Voxel 후보를 재사용한다. 모든 후보 동결 뒤 Validation 참조로 필터 전 첫 128점, 필터 후 공통 개수, 완전한 128점 조건을 별도로 채점한다. |
| 결과별 해석 | score 이동 16회 대 기존 ALD는 확률 항 효과를, score 이동 24회 대 16회는 반복 효과를 비교한다. 부족 recall과 precision, 객체별 방향 일관성, 128점 충족률을 함께 본다. Deficit Voxel 비교는 기존 기준의 해당 항목과 대조하며 본 실험을 정식 E3 판정으로 사용하지 않는다. |
| 종료 조건 | 30개 조건의 후보 동결 파일, 세 평가 방식과 객체별 짝 지표를 검증한다. 잠금 Test를 사용하지 않는다. |

```bash
cd /home/20223154/NCSN_3DGS_RESEARCH_SPEC
PYTHONPATH=/usr/lib/python3/dist-packages OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/python -B -u \
  experiments/sfm_ncsn/co3d_e2_six_view_drift_comparison.py
```

출력은 `runs/co3dv2_toybus_e2_oracle_score/six_view_drift_comparison/`의 `paired_comparison.csv`, `per_seed.csv`, `per_object.csv`, `completion.json`, 동결 후보 및 필터 기록이다. [GPU 실행기](../experiments/sfm_ncsn/co3d_e2_six_view_drift_comparison.py)

### 6뷰 독립 노이즈 비교 GPU 완료 및 검증

사용자가 RTX 3090에서 129.39초에 완료했다. Validation 10객체 × 3 seed, 평가 360행, 동결 후보 파일 30개를 확인했다. 네 군 모두 공통 필터 후 30/30조건에서 128점을 확보했으며, 이 실행에서 공통 개수와 128점 전체 충족 집계가 같다. 동결 Voxel의 원래 파일과 저장된 좌표의 동일성을 확인했다. 저장 좌표에서 네 주요 지표를 모두 독립 재채점한 오차는 0이었다. 기존 E 대조는 공식 A5000 평가의 부족 recall 및 precision을 재현했다. 원시 좌표에는 장치 간 수치 차이가 있었다. [완료 기록](../runs/co3dv2_toybus_e2_oracle_score/six_view_drift_comparison/completion.json) · [짝별 결과](../runs/co3dv2_toybus_e2_oracle_score/six_view_drift_comparison/paired_comparison.csv)

| 공통 필터 후 128점 | 평균 최근접 거리 ↓ | p90 거리 ↓ | 생성 precision ↑ | 부족 recall ↑ |
|---|---:|---:|---:|---:|
| 기존 E stochastic 16회 | 1.04921 | 2.65890 | 3.385% | 0.863% |
| E drift 16회 | 0.97709 | 2.38068 | 2.943% | 0.904% |
| E drift 24회 | 0.92681 | 2.19793 | 3.307% | 0.886% |
| Deficit Voxel | 0.39673 | 0.70336 | 4.531% | 1.120% |

24회는 기존 E 대비 평균 거리를 10/10객체에서 줄였지만, 부족 recall은 평균 +0.023%p(5개 개선·1개 동률·4개 하락), precision은 −0.078%p였다. 16회 drift와 비교해 평균 거리와 precision은 24회가 좋았고, 부족 recall은 −0.018%p였다. Deficit Voxel 대비 24회 부족 recall −0.233%p(3개 개선·1개 동률·6개 하락), 생성 precision −1.224%p였다. 필터 전 첫 128점의 부족 recall도 24회 E 0.537%, Deficit Voxel 0.704%로 같은 순서였다. 현재 결과는 국소 진단에서 본 거리 개선 일부가 전체 생성에서도 남았음을 보여준다. Voxel 대비 부족 영역 보완이나 E3 진입의 근거는 확보되지 않았다. [개별 조건 지표](../runs/co3dv2_toybus_e2_oracle_score/six_view_drift_comparison/per_seed.csv)

## 2026-12-12 · 동일 Voxel 후보의 E 보정과 무작위 이동

실행 ID `co3dv2_toybus_e2_oracle_score/voxel_e_refinement_comparison` · CUDA 실행기 준비 · GPU 실행 대기.

| 항목 | 사전 정의 |
|---|---|
| 연구 목적 | 동일 타깃 Deficit Voxel의 제안을 최종 E가 보정하는 실질적 이득과, 이동 방향의 추가 기여를 확인한다. |
| 가설 | 동일한 Voxel 시작점에서 최종 E 보정은 후보 유지 및 거리 일치 무작위 이동보다 부족 recall을 높이며 precision을 유지한다. |
| 이론적 근거 | Voxel은 Train 범주의 부족 영역 prior를 제공한다. E의 6뷰 조건부 score는 제공된 후보에서 객체별 관측에 따른 이동 방향을 제안할 수 있다. 같은 크기의 무작위 이동으로 이 방향의 기여를 비교한다. |
| 검증 방법 | Validation 10객체 × 3 seed에서 공식 Gate에 보관된 Deficit Voxel 통과점 128개를 공통 시작점으로 사용한다. A는 유지, B는 동결 최종 E로 σ≈0.449에서 확률 항 없이 24회 이동, C는 B의 점별 시작–종료 직선 이동 거리를 유지하고 구면 균일 방향으로 한 번 이동한다. 세 군의 좌표를 저장한 뒤 같은 24뷰 deficit 참조로 채점한다. 재필터 전 128점과 재필터 후 같은 점 수를 비교하고, 128점 유지 및 길이 일치 오차를 함께 기록한다. |
| 결과별 해석 | B가 A보다 좋아지면 복셀 후속 보정의 이득을 지지한다. B가 C도 앞서면 학습한 방향의 추가 기여를 지지한다. 점 수가 줄거나 거리만 줄면 부족 recall과 precision을 함께 보고 해석한다. |
| 종료 조건 | 30조건과 이동 거리 일치, 후보 동결 및 비교 집계를 검증한 뒤 종료한다. 독립 노이즈 출발 성능, 정식 E3 및 잠금 Test는 기존 프로토콜로 추적한다. |

```bash
cd /home/20223154/NCSN_3DGS_RESEARCH_SPEC
PYTHONPATH=/usr/lib/python3/dist-packages OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/python -B -u \
  experiments/sfm_ncsn/co3d_e2_voxel_refinement.py
```

출력은 `runs/co3dv2_toybus_e2_oracle_score/voxel_e_refinement_comparison/`의 `paired_comparison.csv`, `per_seed.csv`, `completion.json` 및 동결 후보 NPZ다. [GPU 실행기](../experiments/sfm_ncsn/co3d_e2_voxel_refinement.py)

### Voxel 보정 대조 GPU 완료 및 검증

RTX 3090에서 10.34초에 30조건·270행을 완료했다. 저장된 A는 원래 동결 Voxel 128점과 정확히 같았다. B/C 점별 직선 이동 거리의 최대 절대차는 `2.384e-7`이며, 저장 좌표에서 재계산한 네 정량 지표는 CSV와 오차 0으로 일치했다. 객체별 seed 평균과 36개 짝 비교 행을 다시 계산했다. [완료 기록](../runs/co3dv2_toybus_e2_oracle_score/voxel_e_refinement_comparison/completion.json) · [짝별 비교](../runs/co3dv2_toybus_e2_oracle_score/voxel_e_refinement_comparison/paired_comparison.csv)

| 재필터 후 공통 점 수 | 평균 최근접 거리 ↓ | 생성 precision ↑ | 부족 recall ↑ | 보정 후 평균 통과점 | 128점 충족 |
|---|---:|---:|---:|---:|---:|
| A · Voxel | 0.39467 | 4.782% | 0.922% | 128.0 | 30/30 |
| B · Voxel + E 24회 | 0.33084 | 7.812% | 1.560% | 116.7 | 1/30 |
| C · Voxel + 거리 일치 무작위 방향 | 0.39693 | 5.050% | 1.025% | 109.8 | 1/30 |

공통 점 수는 조건별 84–127점, 평균 109.1점이었다. B는 부족 recall에서 A 대비 +0.638%p(6/10객체 개선), C 대비 +0.535%p(7/10객체 개선)였다. 가장 큰 이득을 보인 객체를 각 비교에서 제외하면 +0.118%p와 +0.029%p였다. 재필터 전 동일 128점 recall도 A/B/C 1.120%/1.783%/1.136% 순이다. E 보정의 기하 이득은 두 비교에서 관찰됐으며 크기는 객체에 따라 달랐다. B의 탈락 340점 가운데 273점은 기하 일관성 충돌이었다. 128점 충족 조건에서는 B/C에 세 seed를 모두 확보한 객체가 없어서 공식 방식의 전체 예산 대응 비교는 성립하지 않았다. 기존 독립 노이즈 생성, 공식 Gate, 잠금 Test와는 별도다. [개별 조건 CSV](../runs/co3dv2_toybus_e2_oracle_score/voxel_e_refinement_comparison/per_seed.csv)

## 2026-12-12 · E 보정 후 탈락한 Voxel 좌표 복원 렌더

실행 ID `co3dv2_toybus_e2_oracle_score/voxel_e_addback_render` · GPU 렌더 완료 및 결과 검증.

| 항목 | 사전 정의 |
|---|---|
| 연구 목적 | E 보정 뒤 필터에 걸린 후보가 원래 Voxel 위치에서 렌더에 추가로 도움이 되는지 확인한다. |
| 가설 | 탈락한 후보의 원래 위치가 유용하다면 동일한 E 통과점에 해당 후보를 되돌려 추가했을 때 새 시점 PSNR 또는 SSIM이 높아진다. |
| 이론적 근거 | 기하 필터는 이동 이후 위치의 적격성을 검사한다. 같은 E 통과점에 원래 Voxel 좌표를 다시 넣는 대응 실험은 그 집합의 렌더 기여를 직접 측정한다. |
| 검증 방법 | 기존 미리보기의 노란 버스 `426_59617_115270`에 seed 0·1·2를 사용한다. 동일한 E 통과 좌표로 통과점만(123·119·120점), 통과점 + 탈락한 점의 원래 Voxel 좌표(128점)를 만들고 복원 인덱스를 기록한다. 기존 6뷰 600회 체크포인트에서 같은 초기 속성, 카메라 순서, density-control replay로 1,000회까지 진행한다. 후속 held-out 40뷰에서 전경 PSNR·SSIM과 같은 시점 스틸을 비교한다. 공통점을 보존하기 위해 복원 후 필터를 다시 적용하는 대신 간격 충돌 수를 기록한다. |
| 결과별 해석 | 복원군의 일관된 개선은 되돌린 집합의 기여를 지지한다. 변화가 작거나 방향이 다르면 해당 객체·예산에서 기여가 불확실하다. 이 실험은 실제 추가점과 점 수가 함께 바뀌므로 동일 점 수에서 위치 자체의 효과는 측정 범위와 구분한다. |
| 종료 조건 | 3쌍의 삽입 수·공통 좌표·평가 시점과 240행을 검증한다. 잠금 Test 및 정식 E3는 기존 판정 범위를 유지한다. |

```bash
cd /home/20223154/NCSN_3DGS_RESEARCH_SPEC
PYTHONPATH=/usr/lib/python3/dist-packages OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/python -B -u \
  experiments/sfm_ncsn/co3d_e2_render_voxel_addback.py
```

결과는 `runs/co3dv2_toybus_e2_oracle_score/voxel_e_addback_render/`의 `comparison_seed0.png`부터 `comparison_seed2.png`, `paired.csv`, `summary.json`, `restoration_audit.json`, `completion.json`에 저장한다. [GPU 실행기](../experiments/sfm_ncsn/co3d_e2_render_voxel_addback.py)

### GPU 렌더 완료 및 검증

RTX GPU 실행이 110.54초에 완료됐다. 세 seed 모두 각 40개 동일 held-out 뷰에서 통과 E 점만 사용한 군과 탈락 Voxel 좌표를 원래 위치에 복원한 군을 비교했다. `per_view.csv`의 240행에서 seed별 평균을 재계산해 `paired.csv` 및 `summary.json`과 일치함을 확인했다. 복원 인덱스와 삽입 수는 5·9·8개이며 공통 E 좌표는 유지됐다. seed 0에서 복원점 하나가 E 통과점과 최소 간격 안에 겹치고 seed 1·2에서는 겹치지 않았다.

| seed | E 통과점만 PSNR / SSIM | 원래 Voxel 좌표 복원 PSNR / SSIM | 차이 PSNR / SSIM |
|---:|---:|---:|---:|
| 0 | 15.934 / 0.5160 | 16.207 / 0.5250 | +0.274 / +0.0090 |
| 1 | 16.061 / 0.5263 | 16.102 / 0.5176 | +0.041 / -0.0086 |
| 2 | 16.011 / 0.5264 | 16.180 / 0.5276 | +0.169 / +0.0012 |
| 평균 | 16.002 / 0.5229 | 16.163 / 0.5234 | +0.161 / +0.0005 |

전경 PSNR은 세 seed 모두 증가했으나 SSIM은 한 seed에서 감소했고 평균 차이도 작다. seed 0 비교 스틸에서는 첫 시점의 외관이 조금 개선됐지만 다른 시점의 큰 형상 오류는 남아 있으며, 복원점이 점멸·돌출처럼 보이는 뷰도 있다. 따라서 이 한 객체의 3 seed 렌더는 탈락 Voxel 좌표가 일정한 렌더 기여를 할 가능성을 보이지만, 일반적 유용성이나 가우시안 제거가 불필요했다는 결론을 지지하지 않는다. 점 수가 복원군에서 128로 늘어났고 장면 하나만 평가했으므로 점 수와 위치 효과를 분리하지 못한다. Geometry Gate, 잠금 Test, 정식 E3 판정은 변경하지 않았다. [완료 요약](../runs/co3dv2_toybus_e2_oracle_score/voxel_e_addback_render/summary.json) · [seed별 짝 비교](../runs/co3dv2_toybus_e2_oracle_score/voxel_e_addback_render/paired.csv) · [시각 비교](../runs/co3dv2_toybus_e2_oracle_score/voxel_e_addback_render/comparison_seed0.png)

## 2026-12-12 · Voxel과 NCSN 보정 후보의 렌더 비교

실행 ID `co3dv2_toybus_e2_oracle_score/voxel_vs_ncsn_render` · GPU 실행기 준비 · GPU 실측 대기.

| 항목 | 사전 정의 |
|---|---|
| 연구 목적 | 같은 희소 입력으로 만든 Deficit Voxel 위치와 이를 Conditional E로 보정한 뒤 공통 기하 필터를 적용한 위치가 최종 3DGS held-out 렌더 품질에서 차이를 만드는지 확인한다. |
| 가설 | 같은 입력 이미지와 렌더 최적화 조건에서 E 보정군이 Voxel군보다 전경 PSNR·SSIM을 높인다. |
| 이론적 근거 | Voxel은 부족 영역의 공통 시작점을 주고, E는 그 후보 위치에 6뷰 조건부 이동 방향을 적용한다. 이전 기하 비교에서 E 보정 뒤 남은 후보의 기하 지표 개선은 확인했으나 렌더링 이득은 직접 측정하지 않았다. |
| 검증 방법 | 기존 Validation 버스 `426_59617_115270`의 같은 6 입력 뷰와 seed 0·1·2를 재사용한다. Voxel 128점 대 E 24회 보정 후 공통 필터 통과점을 비교한다. 동일한 600회 공통 3DGS 체크포인트, 초기 속성, density-control replay, 연속 최적화 및 held-out 40뷰를 쓴다. 입력 뷰는 기존 앵커이며 카메라 분포 일반화 실험은 아니다. |
| 결과별 해석 | PSNR·SSIM의 seed별 짝 차이와 후보 수를 함께 보고, 렌더 변화가 후보 위치 보정과 필터 후 점 수 변화 중 무엇과 함께 나타났는지 구분한다. 필터 후 후보 수는 Voxel 128개, E 보정군은 seed별 저장값을 보고한다. |
| 종료 조건 | 3 seed의 후보 해시·공통 입력/체크포인트·40개 평가 뷰, 실제 삽입점 수 및 240개 렌더 평가 행을 검증한다. 잠금 Test를 쓰지 않고 공식 Gate 판정도 바꾸지 않는다. |

GPU 실행 명령:

```bash
cd /home/20223154/NCSN_3DGS_RESEARCH_SPEC
PYTHONPATH=/usr/lib/python3/dist-packages OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/python -B -u \
  experiments/sfm_ncsn/co3d_e2_render_voxel_vs_ncsn.py
```

결과는 `runs/co3dv2_toybus_e2_oracle_score/voxel_vs_ncsn_render/`의 `comparison_seed0.png`부터 `comparison_seed2.png`, `paired.csv`, `per_view.csv`, `candidate_audit.json`, `completion.json`에 저장한다. [GPU 실행기](../experiments/sfm_ncsn/co3d_e2_render_voxel_vs_ncsn.py)

### 첫 GPU 실행 중단 및 수정

첫 실행은 seed 0 두 arm의 GPU 렌더를 마친 뒤 종료됐다. 40개 평가 뷰는 모두 예상 목록과 일치했고, Voxel arm은 128점, 필터된 E arm은 123점이 실제 삽입됐다. 검증 코드가 두 arm 모두 128점일 것으로 잘못 가정해 E arm을 거부한 구현 오류다. 저장 렌더 자체는 유효하며, 검증 조건을 실제 필터 통과점 수와 비교하도록 고쳤다. 기존 출력 fingerprint를 보존해 seed 0 결과는 재사용하고 seed 1·2부터 이어갈 수 있다. 기존 GPU 결과나 공식 판정은 바꾸지 않았다.

### GPU 완료 및 결과 검증

재개 실행이 RTX 3090에서 76.31초 만에 완료됐다. seed 0의 기존 렌더는 동일 config fingerprint로 재사용됐고, seed 1·2는 재개 후 생성됐다. 전체 240행(3 seed × 2 arm × 40 held-out view), 비교 PNG 3장, 실제 삽입점 수를 확인했다. `per_view.csv`에서 seed별 전경 PSNR·SSIM을 독립 재집계해 `paired.csv`와 일치함을 확인했다. 모든 seed가 같은 카메라 40개를 사용했다.

| seed | Voxel 점 수 | Voxel+NCSN 필터 후 점 수 | PSNR 차이 (dB) | SSIM 차이 |
|---:|---:|---:|---:|---:|
| 0 | 128 | 123 | −0.283 | −0.00379 |
| 1 | 128 | 119 | −0.181 | +0.01129 |
| 2 | 128 | 120 | −0.427 | −0.01562 |
| 평균 | 128 | 120.7 | **−0.297** | **−0.00271** |

이 버스와 현재 좁은 6뷰 앵커에서는 NCSN 보정군의 PSNR이 세 seed 모두 낮았다. SSIM은 seed별 방향이 달랐고 평균은 낮았다. NCSN군은 기하 필터 후 5·9·8개 적은 후보를 사용했으므로 이 차이는 위치 이동과 가우시안 수 감소가 함께 반영된 end-to-end 결과이며, 두 요인의 효과를 분리하지 않는다. seed 0 스틸에서 근접 입력 시점 외 held-out 시점들의 큰 형상 오류는 두 군 모두 남아 있다. 이 단일 Validation 객체 결과는 현재 설정에서 NCSN이 렌더 성능을 높인다는 가설을 지지하지 않는다. 임의의 입력 카메라 조합이나 여러 객체에 일반화할 결론은 아니다. [완료 요약](../runs/co3dv2_toybus_e2_oracle_score/voxel_vs_ncsn_render/summary.json) · [seed별 비교](../runs/co3dv2_toybus_e2_oracle_score/voxel_vs_ncsn_render/paired.csv) · [seed 0 렌더](../runs/co3dv2_toybus_e2_oracle_score/voxel_vs_ncsn_render/comparison_seed0.png)

## 2026-12-12 · Voxel 후보의 6뷰 조건 교체

실행 ID `co3dv2_toybus_e2_oracle_score/voxel_e_condition_swap`. 실행기 진입점과 기존 입력 파일의 해시 확인 완료. GPU 측정 대기.

| 항목 | 설계 |
|---|---|
| 연구 목적 | 고정 Voxel 후보를 보정할 때 최종 E가 해당 객체의 6뷰 관측에서 얻는 이득을 측정한다. |
| 가설 | 자기 객체의 관측을 조건으로 주면 다른 Toybus 객체의 관측을 준 경우보다 SfM 지원 부족 영역의 참조점 recall이 높다. |
| 이론적 근거 | 같은 체크포인트와 시작점을 공유하면 정상 조건과 교체 조건의 차이는 주어진 SfM 및 카메라 조건의 영향이다. 다른 객체의 조건에도 Toybus 범주 정보가 들어 있다. |
| 검증 방법 | 기존 Validation 10객체 × 3 seed에서 Voxel 유지, 자기 조건으로 보정, 다른 객체 조건으로 보정을 비교한다. 각 seed의 객체 목록을 1·4·7자리씩 순환시켜 제공 객체를 정한다. 보정은 두 군 모두 σ≈0.449에서 확률 항 없이 24회 적용한다. 필터 전 128점을 동결한 뒤 각 대상의 같은 24뷰 SfM 참조로 채점한다. 주 지표는 부족 recall이며, 후보 precision과 최근접 참조점 평균 거리를 함께 본다. |
| 결과별 해석 | 자기 조건이 교체군과 Voxel을 함께 앞서면 현재 보정에서 관측 조건의 기하 기여를 지지한다. 자기 조건이 교체군을 앞서고 Voxel 이하라면 조건에 따른 차이만 확인된다. 차이가 작거나 객체별 방향이 다르면 이번 설정에서 조건 이득의 일관성이 확인되지 않는다. 별도로 학습한 범주 prior와의 비교 및 렌더 평가 결과는 후속 질문이다. |
| 종료 조건 | 고정 30조건과 비교군 90행을 확보한다. seed 평균을 객체 단위로 짝비교하고 평균·중앙값과 개선 객체 수를 기록한다. 평가 후 제공 객체나 지표를 다시 고르지 않는다. |

```bash
cd /home/20223154/NCSN_3DGS_RESEARCH_SPEC
PYTHONPATH=/usr/lib/python3/dist-packages OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/python -B -u \
  experiments/sfm_ncsn/co3d_e2_voxel_condition_swap.py
```

`runs/co3dv2_toybus_e2_oracle_score/voxel_e_condition_swap/`에 짝 비교 `paired_comparison.csv`, 객체·seed별 수치, 동결 좌표, `completion.json`을 저장한다.

### 조건 교체 GPU 결과 및 검증

RTX 3090에서 7.33초에 30조건·90행을 완료했다. 파일 해시와 객체·seed·대체 조건의 대응, 군별 128점 및 시작 좌표의 일치를 확인했다. 자기 조건의 최종 좌표는 이전 Voxel 보정 실행과 정확히 같았다. 동결 좌표의 거리 행렬에서 세 지표를 다시 계산해 저장 수치와 오차 0으로 일치함을 확인했고, 객체별 seed 평균의 짝 차이를 재집계했다.

| 조건 | 부족 recall ↑ | 후보 precision ↑ | 후보에서 최근접 참조점까지의 평균 거리 ↓ |
|---|---:|---:|---:|
| Voxel | 1.120% | 4.531% | 0.39673 |
| Voxel + E, 자기 객체 조건 | 1.783% | 7.109% | 0.34172 |
| Voxel + E, 다른 객체 조건 | 1.581% | 6.771% | 0.35473 |

자기 조건은 다른 객체 조건 대비 평균 거리를 0.01301 줄였고 10/10객체에서 가까워졌다. 주 지표인 부족 recall은 +0.202%p였으나 4개 개선·3개 동률·3개 하락이며 중앙값 차이는 0이었다. 최대 개선 객체를 제외하면 차이는 +0.027%p였다. Voxel 대비 자기 조건의 부족 recall 이득 역시 전체 +0.663%p에서 같은 객체를 제외하면 +0.090%p다. 다른 객체 조건도 Voxel 대비 평균 기하 지표가 개선됐다. 올바른 관측은 참조점 접근에 기여했으며, 참조 영역 보완의 이득은 객체별 편차가 컸다. 조건을 뺀 별도 학습과 렌더 성능은 미측정이다. [짝별 비교](../runs/co3dv2_toybus_e2_oracle_score/voxel_e_condition_swap/paired_comparison.csv) · [객체별 결과](../runs/co3dv2_toybus_e2_oracle_score/voxel_e_condition_swap/per_object.csv)

## 2026-12-12 · 6뷰 조건 유무 학습과 렌더 비교

실행 ID `co3dv2_toybus_e2_oracle_score/voxel_condition_training`. `--check-inputs`에서 기존 학습 데이터 출처, Voxel 30조건, 공통 3DGS 체크포인트 및 평가 이미지 목록을 확인했다. GPU 실행 대기.

| 항목 | 설계 |
|---|---|
| 연구 목적 | Toybus의 6뷰 관측을 NCSN에 입력하는 것이 범주 위치 prior만으로 얻는 효과에 더해 새 시점 렌더 품질을 개선하는지 검증한다. |
| 가설 | 기존 조건부 E의 Voxel 보정이 조건 없는 E보다 평균 전경 PSNR을 높인다. SSIM 및 객체별 차이를 함께 기록한다. |
| 이론적 근거 | 공통 Voxel 후보는 범주의 공간 정보와 대상 입력의 범위를 제공한다. 자기 객체의 관측 정보가 유용하다면 조건부 모델은 이 시작점에서 별도의 위치 이득을 얻을 수 있다. |
| 검증 방법 | 기존 E 학습 함수에 `conditional=False`를 적용해 같은 95개 Train 객체, 같은 24뷰 SfM 부족 타깃, 같은 학습 좌표 배치·난수·noise schedule·6,000 update로 조건 없는 모델을 학습한다. 학습 타깃과 좌표계는 기존 6뷰 SfM으로 정의되며 모델에는 관측 특징을 입력하지 않는다. 세 군은 Voxel, 새 조건 없는 E, 기존 조건부 E다. 보정 설정은 σ≈0.449, 확률 항 없이 24회다. Validation 10객체 × 3 seed에서 필터 전 128점을 채점한다. 렌더는 고정 seed 0에서 10객체의 기존 600회 3DGS를 각각 세 군으로 분기해 1,000회까지 최적화한다. 삽입 수와 비좌표 속성, 학습 카메라, ADC 설정 및 난수는 각 객체에서 맞춘다. 렌더 평가에는 24뷰 참조 구축에 사용하지 않은 기존 held-out 카메라를 사용한다. |
| 결과별 해석 | 조건부가 조건 없는 모델과 Voxel을 렌더에서 앞서면 조건의 실용적 이득을 지지한다. 조건 없는 모델이 Voxel을 앞서고 조건부와 차이가 작으면 이 파일럿은 단순 모델의 가능성을 지지한다. 단일 학습 seed 및 단일 렌더 후보 seed이므로 동등성은 주장하지 않는다. 두 보정군 모두 Voxel 이하라면 기하 지표가 개선돼도 렌더 이득은 확인되지 않는다. |
| 종료 조건 | 학습 6,000회 및 기하 90행, 렌더 30개와 각 군의 평가 뷰를 확인한다. 평균과 중앙값, 개선 객체 수를 객체별 짝 비교로 집계한다. |

```bash
cd /home/20223154/NCSN_3DGS_RESEARCH_SPEC
PYTHONPATH=/usr/lib/python3/dist-packages OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/python -B -u \
  experiments/sfm_ncsn/co3d_e2_voxel_condition_training.py
```

`runs/co3dv2_toybus_e2_oracle_score/voxel_condition_training/`에 `geometry_paired.csv`, `render_paired.csv`, 객체별 렌더 점수 및 `comparisons/`의 비교 이미지를 저장한다. 같은 설정으로 다시 실행하면 완료된 학습과 렌더를 재사용한다. [GPU 실행기](../experiments/sfm_ncsn/co3d_e2_voxel_condition_training.py)

### 6뷰 조건 유무 GPU 결과 및 검증

RTX 3090에서 781.49초에 완료됐다. 조건 없는 E의 6,000 update가 모두 유한했고, 기존 E의 배치 내 보정 경로 표본 24,000개와 객체·seed·σ·경로 제한 점 수가 일치했다. 렌더 30조건의 공통 체크포인트, 카메라 순서, 삽입 수 128점 및 좌표를 확인했다. 보관 좌표의 기하 지표 90행과 최종 렌더 PNG 1,200장의 PSNR·SSIM을 재계산했다. 저장 결과와의 최대 절대오차는 0이었다.

| 방법 | 부족 recall ↑ | 후보 precision ↑ | 참조점 평균 거리 ↓ | 전경 PSNR (dB) ↑ | 전경 SSIM ↑ |
|---|---:|---:|---:|---:|---:|
| Voxel | 1.120% | 4.531% | 0.39673 | 14.360 | 0.45724 |
| Voxel + 조건 없는 E | 1.459% | 6.380% | 0.35138 | 14.257 | 0.46711 |
| Voxel + 조건부 E | 1.783% | 7.109% | 0.34172 | 14.338 | 0.46667 |

조건부 E는 조건 없는 E 대비 부족 recall +0.324%p였고, 참조점 평균 거리가 9/10객체에서 줄었다. 렌더 PSNR은 평균 +0.080 dB로 6/10객체에서 개선됐으나 최고 개선 객체를 빼면 −0.003 dB였다. Voxel 대비 조건부 E는 PSNR −0.022 dB(4/10객체 개선), SSIM +0.00942(7/10 개선)였다. 조건 없는 E도 PSNR −0.103 dB, SSIM +0.00987로 지표 방향이 갈렸다. 관측 조건의 기하 이득은 관찰됐고 Voxel 대비 일관된 렌더 이득은 확인되지 않았다. 결과는 고정 6뷰 및 한 학습 seed와 한 렌더 후보 seed에 해당한다. [기하 CSV](../runs/co3dv2_toybus_e2_oracle_score/voxel_condition_training/geometry_paired.csv) · [렌더 CSV](../runs/co3dv2_toybus_e2_oracle_score/voxel_condition_training/render_paired.csv) · [렌더 비교 이미지](../runs/co3dv2_toybus_e2_oracle_score/voxel_condition_training/comparisons/)

노란 버스 `426_59617_115270`의 새 후보 색을 사후 확인했다. 600회 체크포인트의 공통 SH DC 중앙값을 RGB로 환산하면 `(158, 112, 13)`이며 신규 후보 전체에 같은 초기값이 적용됐다. 최종 PLY와 계보 파일의 XYZ 행을 대조한 뒤 분할 후손을 제외한 원래 신규점의 RGB 채널별 중앙값을 구했다. Voxel의 100점은 `(179, 117, 16)`, 조건부 E의 111점은 `(177, 114, 7)`이었다. 색은 학습 중 변했으나 이 수치는 창문 영역의 색이나 픽셀에 대한 기여를 따로 측정하지 않는다.

## 2026-12-12 · 신규 중심 고정 후 속성 학습

실행 ID `co3dv2_toybus_e2_oracle_score/voxel_attribute_warmup`. 입력 감사에서 Validation 10객체의 후보와 완성된 기준 렌더 20조건을 확인했다. 작은 Adam 검사에서 99회 동안 삽입 중심이 고정되고 다른 속성 및 기존 중심이 갱신되며, 700회에서 삽입 중심 갱신이 재개됨을 확인했다. GPU 렌더 결과는 대기 중이다.

| 항목 | 내용 |
|---|---|
| 연구 목적 | 보정된 XYZ에 렌더 속성을 먼저 맞추면 최종 새 시점 렌더가 개선되는지 확인한다. |
| 가설 | 조건부 E의 신규 중심을 잠시 고정한 군이 같은 위치에서 즉시 공동 최적화한 군 및 같은 일정을 적용한 Voxel 군보다 평균 전경 PSNR이 높다. |
| 이론적 근거 | 위치가 변하기 전에 각 후보의 색·scale·rotation·opacity를 관측 영상에 맞출 기회를 준다. 이 효과의 크기와 방향은 실험으로 확인한다. |
| 검증 방법 | 기존 Validation 10객체의 seed 0을 재사용하고 Voxel/조건부 E 각각 128점에서 즉시 공동 최적화와 중심 고정 후 공동 최적화를 비교한다. 600회 포크에서 시작해 신규 XYZ만 601–699회에 고정한다. 기존 행과 신규 비좌표 속성은 계속 학습하고 700회부터 신규 XYZ도 갱신한다. 700회의 첫 ADC와 이후 일정, 원래 비좌표 초기값, 입력 6뷰, 종료 1,000회, 평가 40뷰를 맞춘다. 기존 즉시 공동 최적화 렌더를 재사용한다. |
| 결과별 해석 | E에서만 효과가 관찰되면 보정 위치와 초기 속성 학습 일정의 결합을 지지한다. Voxel에서도 비슷하게 개선되면 위치 제안과 별개로 일정이 기여했을 수 있다. 평균 PSNR에 이득이 없거나 객체별 방향이 크게 다르면 효과를 제한적으로 해석하며 SSIM과 함께 기록한다. |
| 종료 조건 | 새 렌더 20개 및 기존 렌더를 포함한 총 40조건·1,600장에 대해 비교한다. 각 새 실행에서 고정된 128행 및 고정 종료 전까지의 좌표 일치, 각 짝의 초기 파라미터·카메라 순서 일치를 검증한다. |

```bash
cd /home/20223154/NCSN_3DGS_RESEARCH_SPEC
PYTHONPATH=/usr/lib/python3/dist-packages OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/python -B -u \
  experiments/sfm_ncsn/co3d_e2_render_attribute_warmup.py
```

`runs/co3dv2_toybus_e2_oracle_score/voxel_attribute_warmup/`에 `render_paired.csv`, `comparisons/`의 네 군 비교 이미지, 새 렌더의 `warmup_audit.json`을 저장한다. 같은 설정으로 실행하면 완료된 렌더를 재사용한다. [GPU 실행기](../experiments/sfm_ncsn/co3d_e2_render_attribute_warmup.py)

### 속성 학습 GPU 결과 및 검증

RTX 3090에서 395.0초에 새 렌더 20조건을 완료했다. 기존 렌더를 포함해 40조건과 1,600개 최종 평가 행을 재집계했다. 새 렌더에서 조건마다 평가 이미지 3장씩 총 60장을 재채점해 PSNR과 SSIM이 기록과 정확히 일치했다. 초기 위치와 128점 삽입 수, 공통 체크포인트, 초기 파라미터 해시 및 400회 카메라 순서는 각 기준군과 같았다. 새 실행 20개 모두 601–699회에 추가 중심 이동이 0이었다. 고정 구간에는 신규 중심 128점 중 조건별 101–128점의 SH DC 색, 크기, 회전 및 불투명도가 바뀌었다.

| 위치 | 즉시 공동 학습 PSNR / SSIM | 중심 고정 후 공동 학습 PSNR / SSIM | 고정군 − 즉시 공동 학습 |
|---|---:|---:|---:|
| Voxel | 14.360 / 0.45724 | 14.132 / 0.45019 | −0.227 dB / −0.00706 |
| Voxel + 조건부 E | 14.338 / 0.46667 | 14.223 / 0.46244 | −0.115 dB / −0.00423 |

조건부 E에서 고정군의 PSNR은 2/10객체에서 개선됐고, Voxel에서는 5/10객체에서 개선됐다. 두 고정군끼리 비교하면 조건부 E가 평균 +0.091 dB였지만 4/10객체에서 개선됐고 중앙값 차이는 −0.062 dB였다. 최대 개선 객체를 빼면 평균 차이는 −0.012 dB였다. 이번 99회 고정 일정이 위치 보정 및 속성 학습의 결합을 개선한다는 가설은 지지되지 않았다. 원인은 이 개입만으로 분리할 수 없다. [짝별 수치](../runs/co3dv2_toybus_e2_oracle_score/voxel_attribute_warmup/render_paired.csv) · [비교 이미지](../runs/co3dv2_toybus_e2_oracle_score/voxel_attribute_warmup/comparisons/)

#### 고정 구간의 학습 로그 재분석

기준군과 고정군의 입력 카메라 순서, 첫 번째 loss 및 삽입 직후 입력 점수가 같음을 확인했다. 601–699회의 평균 입력 렌더 loss는 조건부 E에서 공동 학습 0.059038, 고정군 0.059399였고 Voxel에서 각각 0.058693, 0.059209였다. 두 시작 위치 모두 10/10객체에서 고정군 loss가 높았다. 901–1,000회에도 두 시작 위치에서 각각 8/10객체의 고정군 loss가 높았다.

첫 ADC 직후(700회) 조건부 E의 생존 원래 추가점 불투명도 중앙값을 객체별로 구해 평균하면 공동 학습 0.1244, 고정군 0.0598이었다. 최종 시점의 원래 추가점 생존율은 공동 학습 58.5%, 고정군 62.7%였고, 분할 후손을 포함해 대표점이 하나라도 남은 계보 비율은 각각 95.9%, 93.4%였다. 초기 중심 고정과 학습 영상 적합 저하가 함께 관찰됐다. 불투명도 변화와 첫 ADC 이후의 경로 차이는 가능한 설명이며 이 기록만으로 각각의 인과 기여를 분리할 수 없다.

## 2026-12-12 · 이웃 간격 기반 초기 크기 비교

실행 ID `co3dv2_toybus_e2_oracle_score/voxel_local_scale`. 기존 Validation 10객체 및 기준 렌더 20조건의 입력 감사 완료. 보관된 20개 후보 묶음의 이웃 거리 계산과 크기만 바뀌는 속성 주입 경로를 CPU에서 확인했다. 절대 이웃 거리에 0.02–0.08 제한을 직접 적용한 초안은 모든 객체에서 중앙값이 상한 0.08에 걸려, 렌더 평가 전에 Voxel 간격에 대한 비율로 바꿨다. 검증에서 Voxel의 객체별 크기 중앙값은 0.04, E는 0.0244–0.0298이었다. 실제 공동 최적화 및 렌더 결과는 GPU 실행 대기.

| 항목 | 내용 |
|---|---|
| 연구 목적 | Voxel 및 NCSN 후보의 지역 점 간격을 초기 크기에 반영할 때 렌더 품질이 개선되는지 평가한다. |
| 가설 | 같은 시작 좌표와 공동 학습에서 이웃 기반 크기가 기존 고정 크기보다 새 시점 렌더의 전경 PSNR을 높인다. |
| 이론적 근거 | 공간의 점 간격은 가우시안이 초기에 차지할 범위를 정하는 기하 단서다. 고정 크기와 비교해 밀집부의 겹침과 성긴 곳의 빈틈이 완화되는지는 측정할 질문이다. |
| 검증 방법 | 600회 공통 3DGS 중심과 삽입할 128개 후보를 합친다. 각 후보 자신을 제외한 최근접 3점 거리의 제곱 평균 제곱근을 구한다. 같은 객체의 이동 전 Voxel 간격 중앙값에 대한 비율을 0.04에 곱하고 정규화 단위 0.02–0.08로 제한해 등방성 초기 크기로 쓴다. Voxel 및 조건부 E 각각에서 크기 초기화만 바꾸며 색·회전·불투명도 초기값, 입력 6뷰, 1,000회 종료, 40개 평가 뷰를 맞춘다. 중심을 포함한 전체 파라미터는 삽입 후 기존 방식으로 공동 최적화한다. |
| 결과별 해석 | NCSN과 Voxel 양쪽에서 개선되면 초기 크기 규칙의 효과를 평가한다. NCSN군에서만 개선되면 보정 위치와 크기 초기화의 결합 효과를 검토한다. Voxel 고정 크기와 이웃 기반 크기 양쪽을 앞서는지 확인한 뒤에 NCSN의 렌더 이득을 판단한다. |
| 종료 조건 | 새 렌더 20조건 및 보관 기준 20조건을 포함한 1,600 평가 행을 확인한다. 짝별 카메라·후보·공통 체크포인트의 일치와 초기 크기 감사 파일을 검증한다. |

```bash
cd /home/20223154/NCSN_3DGS_RESEARCH_SPEC
PYTHONPATH=/usr/lib/python3/dist-packages OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/python -B -u \
  experiments/sfm_ncsn/co3d_e2_render_local_scale.py
```

`runs/co3dv2_toybus_e2_oracle_score/voxel_local_scale/`에 `render_paired.csv`, `comparisons/` 및 `scale_initialization.npz`를 저장한다. [GPU 실행기](../experiments/sfm_ncsn/co3d_e2_render_local_scale.py)

### 초기 크기 GPU 결과 및 검증

RTX 3090에서 377.05초에 새 렌더 20조건을 완료했다. 기준 렌더를 포함한 40조건·1,600개 평가 행을 재집계했다. 20조건에서 후보 좌표와 수, 공통 체크포인트, 복원 상태와 학습 카메라 순서가 기준군과 일치했다. 보관된 초기 크기를 독립 거리 계산으로 확인했다. 새 렌더에서 조건당 3장씩 표본 60장의 PSNR·SSIM을 재계산해 저장값과 일치함을 확인했다.

| 위치 | 고정 크기 PSNR / SSIM | 이웃 기반 크기 PSNR / SSIM | PSNR 차이 | PSNR 개선 객체 |
|---|---:|---:|---:|---:|
| Voxel | 14.360 / 0.45724 | 14.275 / 0.45137 | −0.085 dB | 7/10 |
| Voxel + 조건부 E | 14.338 / 0.46667 | 14.210 / 0.45773 | −0.128 dB | 2/10 |

Voxel은 PSNR 차이 중앙값이 +0.067 dB였으며 가장 하락한 객체 `416_57423_111044`에서 −2.015 dB였다. 이 객체를 제외한 평균은 +0.129 dB다. 조건부 E는 가장 하락한 객체를 제외해도 평균 −0.081 dB였다. 두 이웃 기반 군끼리 비교하면 E는 Voxel보다 PSNR −0.065 dB, SSIM +0.00636이었다. 객체별 초기 크기 중앙값은 Voxel 0.040, E 0.0244–0.0298이었다. E의 성능 하락에서 상대적으로 작은 크기 수준과 후보별 크기 차이의 영향을 이 실험만으로 분리할 수 없다. [짝별 수치](../runs/co3dv2_toybus_e2_oracle_score/voxel_local_scale/render_paired.csv) · [렌더 비교](../runs/co3dv2_toybus_e2_oracle_score/voxel_local_scale/comparisons/)

#### 초기 입력 적합과 새 시점 차이 재분석

조건부 E의 이웃 기반 크기는 삽입 직후 입력 6뷰 loss를 10/10객체에서 높였고, 601–699회 평균 loss도 10/10객체에서 높았다. 901–1,000회에는 7/10객체에서 입력 loss가 낮아졌지만, 최종 새 시점 PSNR은 8/10객체에서 낮았다. 최종 신규 가우시안 계보 보존율은 고정 크기 95.94%, 이웃 기반 96.02%로 비슷했다. 후반 학습 뷰 적합이 새 시점 품질을 보장하지 않았고, 평균 계보 보존율 하락은 관찰되지 않았다.

`416_57423_111044`의 `000101.png`에서 조건부 E는 Voxel보다 고정 크기에서 +2.227 dB, 이웃 기반 크기에서 +2.029 dB였다. 이 객체의 40뷰 평균은 고정 크기에서 E−Voxel −0.223 dB, 이웃 기반에서 +1.238 dB였다. 같은 객체에서 크기 변경 직후 Voxel의 새 시점 PSNR 변화는 +0.006 dB였으나 최종 변화는 −2.015 dB로 커졌다. 마지막 100회의 입력 loss는 0.07073에서 0.06761로 낮아졌다. 이 수치는 특정 시점의 개선과 평균적인 새 시점 성능을 함께 보고할 근거다. [객체 비교 패널](../runs/co3dv2_toybus_e2_oracle_score/voxel_local_scale/comparisons/416_57423_111044.png)

## 2026-12-12 · 보관 Deficit Voxel 후보의 입력 화면 범위 확인

Validation 10객체 × 3 seed의 보관 후보를 원래 6개 카메라에 다시 투영했다. 통과한 3,840점 중 250점(6.51%, 9/10객체)이 어느 입력 화면에도 투영되지 않았다. 노란 버스 `426_59617_115270`에서는 384점 중 12점이었다. 필터 전 값은 8,448점 중 353점이다. 기존 기하 필터는 해당 카메라 화면에 들어온 점만 실루엣과 관측점의 앞쪽 깊이 조건으로 검사하며, 화면 안 투영이 최소 한 번 있어야 한다는 조건을 두지 않는다. 이 감사는 화면 범위만 판별했고, 화면 안 가림이나 참조 표면의 정확도는 판별하지 않았다. [보관 후보](../runs/co3dv2_toybus_e2_oracle_score/final_e_geometry_gate/frozen_proposals.json)

같은 기준으로 최종 E의 24뷰 SfM 학습 참조를 확인했다. Train 95객체의 부족 참조점 54,568점 중 2,755점(5.05%, 88/95객체)이 입력 6뷰 모두의 화면 밖에 있었다. Validation은 7,509점 중 894점이었다. 해당 참조점은 학습 타깃 풀에 포함됐지만 화면 밖 구간을 따로 선택하거나 가중한 방식은 적용하지 않았다. 화면 안에서 가려진 참조점 수는 확인하지 않았다. [학습 데이터 목록](../runs/co3dv2_toybus_e2_oracle_score/manifest.json)

### 시작 위치 및 참조점의 화면 범위별 보정 결과

동일 Voxel 시작점 보정 실험의 필터 전 좌표 30조건을 재사용했다. Voxel 시작점이 모든 입력 화면 밖에 있던 250점을 고정하고, 세 군에서 같은 후보 행을 비교했다. 전체 부족 참조점까지 평균 거리를 해당 객체별로 구해 평균하면 Voxel 1.0542, E 0.6463, 이동 거리 일치 무작위 0.9903이었다. E는 이 기준으로 9/9객체에서 두 대조군보다 가까웠다. 화면 밖 참조점만 기준으로 하면 거리 평균은 1.9845/1.8673/2.0974였고 E의 Voxel 대비 개선은 5/9객체였다. E가 이동한 뒤 처음 화면 밖에 있었던 250점 중 194점은 한 장 이상에 투영됐다. 화면 밖 참조점만 집계한 전체 후보 coverage는 Voxel 0%, E 0.0096%, 무작위 0%였다. 객체마다 유효 seed 평균을 구한 뒤 객체를 균등 가중했다.

Voxel 시작점의 전체 부족 참조점까지 거리가 0.08보다 컸던 3,666점을 따로 보면, 전체 부족 참조점까지 거리 평균은 Voxel 0.4061, E 0.3439, 이동 거리 일치 무작위 0.4157이었다. E는 Voxel 대비 9/10객체에서 거리 감소를 보였다. 저장 결과의 사후 분류이며, 화면 안 가림이나 실제 뒷면을 구분하는 평가는 아니다. 화면 밖에서 시작한 후보의 평균 위치 개선과 화면 밖 목표 위치의 coverage 개선은 별개다. [저장된 비교 좌표](../runs/co3dv2_toybus_e2_oracle_score/voxel_e_refinement_comparison/frozen_proposals.json)

## 2026-12-12 · 입력 화면 밖 후보 배정

실행 ID `co3dv2_toybus_e2_oracle_score/voxel_outside_coverage`. 입력 감사에서 고정 30조건의 후보 총 128점을 보존했다. 화면 밖 목표 32점은 25조건에서 달성됐다. 조건별 화면 밖 후보는 0–32점이다. GPU 평가 및 렌더는 실행 대기다.

| 항목 | 설계 |
|---|---|
| 연구 목적 | 입력에서 아무 화면에도 들어오지 않는 표면을 보완하는 데 별도 후보 배정과 영역 제한 score 이동이 도움이 되는지 검증한다. |
| 가설 | 같은 총 후보 수에서 화면 밖 후보를 배정한 뒤 해당 영역에서 보정하면, 화면 밖 참조점 recall이 기존 E 보정보다 높다. |
| 이론적 근거 | 화면 밖에서 시작한 기존 후보 중 상당수가 E 이동 후 입력 화면에 투영됐다. Voxel의 Train 범주 밀도와 입력 기반 상자를 활용해 가설 영역에 후보를 두고, 선택된 후보가 다른 영역으로 옮겨지는 것을 제한할 수 있다. |
| 검증 방법 | Train 95객체의 기존 Voxel 밀도로 추가 표본을 만들고, 입력 6장 모두에서 화면 밖이며 기존 중심·후보와 최소 거리 조건을 만족한 점을 선택한다. 기존 화면 밖 후보를 포함해 32점을 목표로 하고, 부족하면 확보된 만큼만 기존 화면 안 후보와 교체한다. 총 128점, 시작점의 속성 초기화, 6뷰 3DGS 최적화를 맞춘다. 기하 비교군은 기존 Voxel, 기존 Voxel+E, 화면 밖 배정 Voxel, 같은 배정에 제한 없는 E, 같은 배정에 화면 밖·입력 상자·Voxel 밀도 범위를 유지하는 E다. 학습된 E로 동일한 24회 score 이동을 적용하며, 영역 밖으로 가려는 개별 후보 이동만 취소한다. |
| 결과별 해석 | 배정 Voxel이 좋아지면 후보 배정 효과다. 같은 배정에서 제한 E가 단순 Voxel과 제한 없는 E를 앞서면 이동 제약의 추가 이득을 관찰한 것이다. 기하 지표와 렌더 지표는 따로 해석한다. 화면 안에서 차체에 가려진 영역은 이 마스크로 구분할 수 없다. |
| 종료 조건 | 후보를 동결한 뒤 Validation 10객체 × 3 seed의 5개 군에 화면 밖·안쪽의 부족 참조점 recall을 계산한다. 렌더를 실행하면 seed 0에서 제한 없는 새 배정 E를 제외한 네 군의 40뷰 전경 PSNR·SSIM을 비교한다. 화면 밖 참조점이 평가 마스크 안에 가장 많이 투영되는 양의 개수 상위 최대 10뷰도 별도로 집계한다. 이 투영 수는 평가 뷰에서 가림이 해소됐다는 직접 증거로 쓰지 않는다. |

```bash
cd /home/20223154/NCSN_3DGS_RESEARCH_SPEC
PYTHONPATH=/usr/lib/python3/dist-packages OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/python -B -u \
  experiments/sfm_ncsn/co3d_e2_voxel_outside_coverage.py
```

`--geometry-only`는 저장 좌표 평가까지 실행한다. 전체 모드는 기존 일반 Voxel·E 렌더를 재사용하고 20조건을 새로 렌더한다. 결과는 `runs/co3dv2_toybus_e2_oracle_score/voxel_outside_coverage/`의 `geometry_paired.csv`, `render_paired.csv`, `render_outside_reference_paired.csv` 및 비교 이미지에 저장한다. [실행기](../experiments/sfm_ncsn/co3d_e2_voxel_outside_coverage.py)

### 화면 밖 후보 배정 GPU 결과 및 검증

RTX 3090에서 완료했다. 기하 결과는 Validation 10객체 × 3 seed의 150행이다. 렌더는 40조건·1,600뷰이며 그중 기존 결과 재사용 20조건과 새 렌더 20조건으로 구성된다. 추가 score 학습은 없고 최종 E 체크포인트, 24회 결정적 이동, 동일 128점 예산을 사용했다. 모든 군에서 후보 동결 뒤에만 24뷰 참조점을 평가에 사용했다. [완료 상태](../runs/co3dv2_toybus_e2_oracle_score/voxel_outside_coverage/completion.json) · [설정과 해시](../runs/co3dv2_toybus_e2_oracle_score/voxel_outside_coverage/config.json)

입력 6개 카메라의 모든 프레임 바깥인 후보를 목표 32개 배정했다. 사전 점검에서는 30조건 중 25조건이 목표 수를 채웠다. 제한 이동 E는 배정된 후보를 입력 화면 밖으로 이동시키지 않았다. 제한 없는 E에서는 화면 밖 후보 평균이 regional Voxel의 28.7개에서 3.3개로 줄어 후보 대부분이 입력 화면 영역으로 이동했다. 이는 모델이 관측되지 않은 화면 밖 영역보다 학습된 score가 큰 입력 관측 영역 쪽으로 이동하는 현상과 일치한다.

| 비교 | 화면 밖 부족 참조 recall | 입력 화면 안 부족 참조 recall | 해석 |
|---|---:|---:|---|
| Regional Voxel − 기존 Voxel | +0.0137%p, 1/10 객체 승리 | −0.199%p | 후보 배정만으로 화면 밖 recall이 실질적으로 늘었다고 보기 어렵다. |
| 제한 E − Regional Voxel | 0.000%p, 0/10 | +0.451%p | 같은 후보 예산의 위치 이동은 화면 안 참조 근접도를 높였지만 화면 밖 recall은 추가로 만들지 못했다. |
| 제한 없는 E − Regional Voxel | −0.0137%p, 0/10 | +0.433%p | 후보가 관측 영역 쪽으로 이동했고, 화면 밖 참조 거리는 악화됐다. |

화면 밖 참조 거리의 평균은 regional Voxel 5.252, 제한 E 5.510, 기존 Voxel 5.365였다. 제약을 둔 E는 제한 없는 E(5.612)보다는 낮았지만 regional Voxel보다도 낮아지지는 않았다. 이 거리는 사진측량 참조에 대한 기하 거리이며 실제 가시 표면이나 가림을 직접 판정하지 않는다. recall은 각 객체의 입력 화면 밖 부족 참조점 중 거리 임계값 0.08 내 후보가 있는 비율이다. 객체 macro 평균이므로 매우 작은 차이를 일반 성능 향상으로 해석하지 않는다.

일반 held-out 40뷰 전경 렌더에서 regional Voxel은 기존 Voxel보다 PSNR +0.063 dB, SSIM +0.00363이었고 10개 중 7개 객체에서 PSNR이 높았다. 제한 E는 regional Voxel보다 PSNR −0.209 dB였고, 기존 조건부 E보다는 −0.123 dB였다. 입력 화면 밖 참조점이 평가 foreground mask에 많이 투영된 최대 10개 뷰만 모은 분석에서 regional Voxel은 기존 Voxel 대비 PSNR −0.028 dB, 제한 E는 regional Voxel 대비 −0.165 dB였다. 이 뷰 선택은 참조점의 화면 투영 수로 정했으며 실제 가림 해소를 보장하지 않는다. [전체 비교표](../runs/co3dv2_toybus_e2_oracle_score/voxel_outside_coverage/render_paired.csv) · [선택 뷰 비교표](../runs/co3dv2_toybus_e2_oracle_score/voxel_outside_coverage/render_outside_reference_paired.csv) · [전 객체 스틸](../runs/co3dv2_toybus_e2_oracle_score/voxel_outside_coverage/outside_reference_comparisons/)

이 결과는 NCSN score가 입력에서 지지되지 않는 화면 밖 공간으로 버스 형상을 완성한다는 가설을 지지하지 않는다. 제한 이동은 위치를 지정한 후보가 그 영역 밖으로 빠져나가는 것을 막았지만, 참조점에 가까운 중심이나 렌더 개선을 만들지 못했다. 반면 score 이동은 화면 안 참조 근접도에서 일부 이득을 보였다. 현재 실험은 화면 밖 영역에 후보를 둘 수 있는지와 3DGS 렌더로 이득이 이어지는지의 차이를 드러냈다. 다만 최종 3DGS 최적화에서 화면 밖 후보에 유효한 이미지 gradient가 없거나 부족했는지는 gradient/가시성 기록을 직접 수집하지 않아 인과적으로 확인하지 못했다. 추가 학습 전에 이 실험 결과를 실패·한계 근거로 보존한다.

### 화면 밖 이동 방향 CPU 재분석

기존 `frozen_proposals.json`의 Validation 10객체 × 3 seed, 고정 128점 시작과 regional Voxel·제한 없는 E·제한 E 좌표를 재사용했다. 새 학습 및 GPU 계산은 없었다. 입력 6개 프레임에서 모두 화면 밖인 시작점과 같은 24뷰 부족 참조점 집합(6뷰 SfM에서 0.12보다 먼 참조점)을 비교했다. 각 후보에서 시작 좌표와 가장 가까운 부족 참조점을 고정해 이동 뒤의 거리를 측정했다. 함께 이동 후 전체 참조점 집합까지의 최근접 거리도 계산했다. 후자는 이동 후 다른 참조점으로 최근접 대응이 바뀔 수 있다. [분석 코드](../experiments/sfm_ncsn/co3d_e2_audit_outside_drift.py) · [후보별 원자료 11,520행](../runs/co3dv2_toybus_e2_oracle_score/voxel_outside_coverage/movement_point_audit.csv) · [화면 범위별 요약](../runs/co3dv2_toybus_e2_oracle_score/voxel_outside_coverage/movement_screen_summary.csv) · [거리 구간별 요약](../runs/co3dv2_toybus_e2_oracle_score/voxel_outside_coverage/movement_summary.csv)

| 화면 밖에서 시작한 후보의 최초 최근접 참조 | 후보 수·객체 수 | 방법 | 고정한 참조까지 거리 변화 | 이동 후 임의 최근접 참조 거리 변화 | 고정 참조 쪽 이동 정렬도 | 최종 입력 화면 안 비율 |
|---|---:|---|---:|---:|---:|---:|
| 참조점은 화면 안 | 647 · 9 | 제한 없는 E | −0.369 | −0.443 | 0.755 | 92.2% |
| 참조점은 화면 안 | 647 · 9 | 제한 E | −0.165 | −0.179 | 0.754 | 0% |
| 참조점도 화면 밖 | 214 · 5 | 제한 없는 E | +0.217 | −0.103 | 0.017 | 72.5% |
| 참조점도 화면 밖 | 214 · 5 | 제한 E | +0.076 | −0.047 | 0.015 | 0% |

거리는 객체별 평균 후 객체를 균등 가중했다. 이동 정렬도는 시작점의 가장 가까운 참조점 방향과 score 이동 벡터의 cosine이다. 참조가 화면 안인 시작점에서는 E가 그 참조에 접근하는 경향이 뚜렷하고, 제한 없는 경우 대부분 입력 화면 영역으로 이동했다. 가장 가까운 참조도 화면 밖인 후보에서는 이 참조 방향과의 정렬도가 거의 0이며 그 참조까지 평균 거리가 늘었다. 다만 이동 후 다른 참조점까지의 최근접 거리는 감소했다. 이는 E가 임의의 참조점 근처로 후보를 옮길 수 있음을 보이나, 시작점에서 가까웠던 화면 밖 참조를 올바르게 찾았다는 증거는 아니다.

화면 밖 참조까지의 시작 거리가 0.08–0.40인 51개 후보(3–5개 객체)의 경우 제한 없는 E는 시작 시 고정한 참조까지의 평균 거리를 각각 0.295 및 0.474 늘렸다. 거리가 0.40보다 큰 162개 후보에서는 고정 참조까지 거리가 0.148 늘어난 반면 전체 참조집합 최근접 거리는 0.175 줄었다. 이 차이는 가까운 화면 밖 구조를 찾는 것과 넓은 점군 분포의 다른 지점으로 접근하는 것이 다름을 보여준다. 제한 E에서도 0.08–0.40 구간의 고정 참조 거리는 늘었다. 화면 밖·화면 안 분류는 투영 범위만 나타내며 실제 가림이나 정답 표면을 판정하지 않는다. 참조는 SfM 점군이며 완전한 표면 정답이 아니다. 다섯 객체 표본으로 전체 Toybus 범주에 일반화할 수 없다.

따라서 “NCSN이 버스의 화면 밖 위치를 전혀 찾지 못한다”는 표현은 지나치게 넓다. 이번에 확인한 더 구체적인 결과는 **화면 밖에서 시작한 후보가 화면 안 참조점 쪽으로 강하게 이동하고, 화면 밖 참조가 가장 가까운 위치에서는 특정 참조를 향한 일관된 방향성이 관찰되지 않았다**는 것이다. 최종 E 자체가 모든 미관측 구조를 추론할 수 없다고 증명한 것은 아니지만, 현재 후보·조건·σ≈0.449의 24회 drift가 그 능력을 보여주지는 못했다. 최종 3DGS 렌더가 나빠진 원인을 이동 방향과 Gaussian 속성 최적화로 분리하지는 않았다.

재현 명령은 CPU-only다. 현재 환경에서는 SciPy–NumPy 버전 경고가 출력됐지만 전체 11,520행 계산과 파일 저장이 완료됐다.

```bash
cd /home/20223154/NCSN_3DGS_RESEARCH_SPEC
PYTHONPATH=/usr/lib/python3/dist-packages OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/python -B -u \
  experiments/sfm_ncsn/co3d_e2_audit_outside_drift.py
```

## 2026-12-16 · 426 뒷판 재배치와 기존 NCSN 보정

실험 ID `co3dv2_toybus_rear_layout_426`, `co3dv2_toybus_rear_layout_refinement_426`. 기존 A의 128점 중 연결부 51점을 보존하고, 뒷판 43점과 둘레 34점을 배치했다. 표면을 따라 가우시안을 배치하는 아이디어는 SuGaR과 2DGS에서 참고했다. 426의 6뷰와 기존 정렬, 공통 입력 기하 필터를 사용했다. 잠금 Test는 열지 않았다. [SuGaR](https://arxiv.org/abs/2311.12775) · [2DGS](https://surfsplatting.github.io/) · [배치 감사](../runs/co3dv2_toybus_rear_layout_426/layout_audit.json)

가설은 고정 128점에서 뒷판을 따라 재배치하면 공간적으로 더 고르게 덮고, 기존 MLP 또는 NCSN의 작은 보정이 추가 이득을 낼 수 있다는 것이다. B와 C는 새 배치를 공유하고 기존 80-update 파일럿 가중치를 학습 없이 재사용했다. 좌표를 저장한 뒤에만 Validation 24뷰 참조 456점을 평가했다. A의 정규 평균 거리/precision/recall 0.20979/10.16%/3.73%에 대해 재배치는 0.17547/17.97%/7.02%, MLP는 0.18003/14.06%/6.36%였다. NCSN seed 0·1·2는 각각 0.18657/11.72%/5.04%, 0.18142/15.63%/8.11%, 0.17948/19.53%/8.55%였다. 기존 모델의 새 시작점 전이 진단이며 모든 seed를 보고했다. [비교표](../runs/co3dv2_toybus_rear_layout_refinement_426/comparison.csv) · [점군](../runs/co3dv2_toybus_rear_layout_refinement_426/layout_refinement_panel.png)

CPU에서 동일 배치 재생 및 모의 렌더 출력을 검증했다. 같은 고정 600회 체크포인트, RGB 0.5, opacity 0.20, 구형 scale 0.08로 뒷면·사선·연결부의 전경 alpha와 배경 유출, 입력 뷰의 기존 RGB 변화를 비교하면 이 한 대 진단을 종료한다. 실제 GPU 결과는 대기 중이다.

```bash
PYTHONPATH=/usr/lib/python3/dist-packages:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/python -B \
  experiments/sfm_ncsn/co3d_toybus_rear_layout.py --output runs/co3dv2_toybus_rear_layout_426
PYTHONPATH=/usr/lib/python3/dist-packages:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/python -B \
  experiments/sfm_ncsn/co3d_toybus_rear_layout.py --refine-from runs/co3dv2_toybus_rear_layout_426 \
  --output /tmp/toybus-426-layout-refinement
```

### 426 재배치 GPU 렌더 완료

평가 21행과 입력 42행을 검증했다. 세 카메라에서 before와 A의 alpha 통계는 이전 실행과 일치했다. A→A_layout의 저alpha 전경 평균 alpha는 뒷면 0.2783→0.2944, 사선 0.1368→0.2422, 연결부 0.0759→0.1290이었다. alpha 0.5 도달 비율은 사선 0.87%→18.27%, 뒷면 8.12%→5.13%였다. 배경 평균 alpha 증가량은 세 뷰에서 감소했고 입력 가시 영역 평균 RGB 변화는 0.00657→0.00757이었다. MLP와 세 NCSN seed의 저alpha 전경 평균 alpha는 세 카메라에서 모두 A_layout보다 낮았다. 뒷판은 반투명하게 남았다. 새 시점 RGB 정확도는 채점하지 않았다. `/tmp/toybus-426-rear-layout-render/layout_audit.csv`에 원본 기록을 보존했다.

후속 좌표 감사에서 뒷판 43점의 법선 방향 평균 절대 변위는 MLP 0.022, NCSN 0.039~0.054였고, 횡·높이 방향 변위 크기의 평균은 MLP 0.057, NCSN 0.067~0.078이었다. 정규화 SfM 좌표에서 128점의 최근접 간격 평균은 재배치 0.199, NCSN 0.176~0.180이었다. 뒤쪽 구간의 점 수는 56에서 55~56으로 거의 같았다. 이는 점 수 감소보다 배치 변화가 관찰된 차이라는 근거다. 법선 이동·평면 안 이동의 렌더 영향은 개별 통제하지 않았다.

### Toybus 426 · 화면 커버리지 손실 80회 파일럿

Train 8대의 고정 6뷰를 입력으로 사용했다. 별도 뒷면·사선 마스크 16장은 훈련 손실에만 사용했다. 최초 점검에서 추가 뷰가 차체의 앞쪽에만 있는 객체를 발견해 카메라 방향 조건을 적용하고 다시 실행했다. 기존 MLP와 NCSN 파일럿 가중치를 각각 80회 미세 조정했다. 동일한 표면 접선 이동 제약, 고정 가우시안 투영의 전경 alpha 부족분, 배경 유출 및 중복 손실을 사용했다. NCSN에는 작은 노이즈의 복원 손실을 함께 사용했다. 새 426의 추론은 기존 6뷰와 동일한 128점 배치만 사용했으며 연결부 51점은 전부 보존했다. Validation 24뷰 참조는 좌표 저장 뒤에만 읽었고 잠금 Test는 사용하지 않았다.

Train 투영 손실은 재배치 0.31746, MLP 0.31114→0.29197, NCSN 세 seed의 평균 0.30941→0.30979였다. 426의 참조 precision/recall은 재배치 17.97%/7.02%, MLP 12.50%/6.14%, NCSN seed 0·1·2가 16.41%/6.14%, 14.84%/7.02%, 17.19%/6.58%였다. 고정 3DGS에서 뒷면·사선의 alpha와 배경 및 입력 영역 변화를 확인하면 파일럿을 종료한다. 학습 스크립트와 실행 산출물은 저장 할당량으로 각각 `/tmp/co3d_toybus_rear_coverage_train.py`, `/tmp/toybus-426-coverage-pilot-rear`에 저장했다. 실제 3DGS 렌더는 미실행이다.

### Toybus 426 · 80회 화면 커버리지 CPU 재구성

실험 ID `co3dv2_toybus_rear_coverage_426_reconstructed`. 본 파일럿의 목표는 같은 128점과 고정 3DGS에서 화면 손실로 미세 조정한 두 모델이 고정 재배치보다 뒷면·사선의 전경을 더 잘 채울 수 있는지 확인하는 것이다. 표면 접선 이동으로 점의 깊이 이탈을 줄이고, 투영 alpha 부족분과 배경 유출 및 중복에 손실을 적용했다. 잃어버린 실행의 Train 객체·뷰 목록과 세부 손실 계수는 확인할 수 없어, 원본 카메라 방향으로 Train 8대와 후면·사선 마스크 16장을 다시 선택했다. 고정 SfM 투영을 기존 전경 지원의 근사로 사용했으며 가중치, 학습 시드, 조정 전 체크포인트의 해시를 저장했다. [설정](../runs/co3dv2_toybus_rear_coverage_426_reconstructed/config.json) · [학습 로그](../runs/co3dv2_toybus_rear_coverage_426_reconstructed/training.csv)

CPU에서 80회 업데이트 및 모든 손실의 유한성, 연결부 51점 불변, 이동 상한, 128점과 세 NCSN seed를 검증했다. 426 좌표 저장 후 평가한 재배치 precision/recall은 17.97%/7.02%, MLP는 14.84%/6.80%, NCSN seed 0·1·2는 각각 16.41%/9.43%, 14.06%/7.24%, 15.62%/6.58%였다. 이 기하 수치만으로 시각적 개선을 판정하기는 어렵다. GPU에서 동일 속성으로 뒷면·사선·연결부 alpha와 배경 증가량, 입력 가시 영역 RGB 변화 및 패널을 비교하면 파일럿을 종료한다. 잠금 Test는 사용하지 않았다. [기하 비교표](../runs/co3dv2_toybus_rear_coverage_426_reconstructed/comparison.csv)

### 426 화면 커버리지 재구성 GPU 렌더 완료

실험 ID는 `co3dv2_toybus_rear_coverage_426_reconstructed`다. 사용자 GPU 터미널의 임시 출력에서 평가 21행, 입력 42행과 PNG 22장을 확인했다. 같은 600회 체크포인트에 RGB 0.5, opacity 0.20, 구형 정규 scale 0.08로 128점을 추가한 직후를 비교했다.

| 방법 | 뒷면 저alpha 전경의 평균 alpha | 사선 | 연결부 | 입력 6뷰 평균 RGB 변화 |
|---|---:|---:|---:|---:|
| 고정 재배치 | 0.2944 | 0.2422 | 0.1290 | 0.00757 |
| MLP 미세 조정 | 0.2733 | 0.2171 | 0.1317 | 0.00784 |
| NCSN seed 0 | 0.2814 | 0.2226 | 0.1344 | 0.00778 |
| NCSN seed 1 | 0.2826 | 0.2281 | 0.1269 | 0.00761 |
| NCSN seed 2 | 0.2797 | 0.2239 | 0.1311 | 0.00787 |

NCSN 세 seed 모두 기준선보다 뒷면과 사선의 평균 alpha가 낮았다. 뒷면에서 alpha 0.5에 도달한 비율은 기준선 5.13%, NCSN 5.18–7.34%였다. 사선에서 이 비율은 18.27%에서 15.46–16.62%로 내려갔다. 연결부 평균 alpha는 두 seed에서 상승했고, 연결부 배경 유출은 전 seed에서 소폭 상승했다. 사선 배경 유출은 전 seed에서 줄었고 뒷면에서는 seed별로 방향이 달랐다. 패널의 뒷판은 회색 반투명 영역으로 남았다. 426 한 대의 고정 렌더에서 보완의 일관된 개선은 확인되지 않았으며, 새 시점 RGB 정확도는 채점하지 않았다. [렌더 패널](../runs/co3dv2_toybus_rear_coverage_426_reconstructed/render/426_59617_115270_camera_panel.png) · [alpha 결과](../runs/co3dv2_toybus_rear_coverage_426_reconstructed/render/layout_audit.csv) · [입력 RGB](../runs/co3dv2_toybus_rear_coverage_426_reconstructed/render/observed_view_change.csv)

#### 426 뒷판 점 간격과 이전 복셀 렌더 대조

보관 좌표에서 고정 재배치의 차체 정규 깊이 0.988 이상인 뒷판 43개 행을 고정하고, 차체 좌우·높이 평면에 투영한 43개 후보 내 최근접 간격을 계산했다. 정규 SfM 좌표의 평균은 재배치 0.15523, MLP 보정 0.15065, NCSN seed 0·1·2는 0.11863 / 0.11512 / 0.11344였다. 표준편차는 재배치 0.01679, NCSN 0.04234 / 0.04321 / 0.04085였다. 43개 행의 법선 이동은 표시 정밀도에서 0이었다. 깊이 0.86 이상에 있는 전체 128점 중 점 수는 재배치 56, NCSN 53 / 55 / 54였다. 면 안의 간격이 좁아지고 고르기가 떨어진 현상은, 세 seed에서 평균 alpha는 줄었지만 뒷면 alpha 0.5 도달 비율은 소폭 높아진 결과와 부합한다. MLP의 면 내 간격 감소는 작았고 렌더 전경 alpha도 낮아졌으므로, 간격 하나로 모든 팔의 변화를 설명할 수 없다.

같은 426의 이전 40뷰 최종 렌더에서 Voxel은 16.7008 dB, Voxel+DSM은 15.5754 dB, Voxel+DSM+coverage는 16.7395 dB였다. 추가점에 400회 공동 최적화를 허용한 복셀 시작 렌더와 426 고정 뒷판 삽입 직후의 alpha 평가는 시작점·모델 학습·지표·최적화가 달랐다. 재구성 파일럿은 Train 8대의 마스크와 고정 SfM 투영 근사로 지도했고, 실제 평가 렌더는 고정 3DGS로 계산했다. 이 손실과 평가의 차이는 가능한 일반화 원인이지만 이 비교에서 독립적으로 통제하지 않았다. [기존 40뷰 결과](../runs/co3dv2_toybus_e2_oracle_score/coverage_ablation_render/with_sfm_baseline/per_object.csv) · [파일럿 학습 코드](../experiments/sfm_ncsn/co3d_toybus_rear_coverage_train.py)

### 426 차체색 고정 위치 렌더 준비

실험 ID는 실행 옵션 `--color-audit`로 식별한다. 후보가 검게 보인 원인에서 색 효과를 확인한다. 입력 6뷰 각각에서 마스크 내부의 채도와 밝기가 충분한 노란 픽셀을 고르고 RGB 중앙값을 계산한다. 여섯 뷰 중앙값을 같은 가중치로 합친 색은 0–255 기준 (215, 154, 8)이다. 이전 A_layout 128점과 기존 600회 3DGS를 고정하고 중립 회색과 이 노란색을 비교한다. 추가점의 구형 정규 scale 0.08, opacity 0.20, 카메라와 배경은 공통이다. GPU 실행에서 두 색 조건의 alpha 일치를 검사하고 뒷면·사선·연결부의 저alpha 전경 RGB와 입력 6뷰 RGB 변화를 기록한다.

CPU에서 입력 마스크와 색, 기존 3DGS 속성 및 두 실험군의 색 이외 속성 일치를 검증했다. 모의 래스터러로 색 비교 평가 9행과 입력 18행, 기존 배치 비교 21행의 출력 경로를 확인했다. GPU 렌더가 완료되면 회색 대비 색 일관성과 잔여 투명 영역을 확인해 이 한 대 진단을 끝낸다. [GPU 명령](../README.md#toybus-426-차체색-비교)

#### 426 차체색 GPU 비교 완료

입력 6뷰에서 얻은 RGB (215, 154, 8)을 A_layout 128점에 적용해 회색과 비교했다. 출력은 평가 9행, 입력 18행이다. 회색 및 삽입 전 PNG는 이전 GPU 실행의 대응 이미지와 픽셀 단위로 일치했다. 두 색의 alpha는 뒷면·사선·연결부와 입력 6뷰에서 일치했다. 저alpha 전경 평균 alpha는 두 색 모두 뒷면 0.2944, 사선 0.2422, 연결부 0.1290이었다. 오른쪽 패널에서 새 점은 주변 차체와 비슷한 노란색으로 보이지만 뒷판의 어두운 틈과 반투명함이 남았다. [비교 이미지](../runs/co3dv2_toybus_rear_coverage_426_reconstructed/color_render/426_59617_115270_camera_panel.png) · [평가 CSV](../runs/co3dv2_toybus_rear_coverage_426_reconstructed/color_render/color_audit.csv)

### 426 입력에서 확인되는 옆면 보완 준비

실험 ID는 `co3dv2_toybus_side_completion_426`이다. 목적은 회색을 노란색으로 바꾼 기존 뒷판 128점과 원본 600회 3DGS를 유지한 상태에서, 입력으로 확인되는 옆면까지 보완할 수 있는지 검증하는 것이다. 옆면의 어두운 전경이 부족한 기하로 생겼다면 입력에서 합의된 깊이의 색 있는 가우시안을 추가할 때 전경 alpha가 늘어난다는 가설을 검증한다.

이전 MVS와 같은 평면 스윕, 왕복 투영 오차 및 깊이 기준으로 6뷰 중 3뷰 이상에서 지지되는 점을 고른다. 차체 좌우에 해당하는 후보로 제한하고 뒷판 깊이 구간을 제외했다. 기존 SfM 점과 뒷판 후보에서 정규 거리 0.045 이상 떨어진 후보는 34,301개였다. 이 수에는 서로 겹치는 깊이 후보가 포함된다. GPU에서 기준 렌더의 지지 입력에 alpha 0.50 미만인 픽셀이 있는 후보를 비교한다. 빈 곳이 확인된 뷰 수와 주변 alpha 부족을 우선하며, 새 점 사이에도 같은 최소 간격을 적용해 최대 128점을 추가한다. 색은 깊이를 지지한 입력 영상의 RGB 중앙값, scale은 0.08, opacity는 0.20이다. 기존 3DGS와 노란 뒷판의 모든 가우시안 속성을 비교군 사이에서 고정한다.

같은 뒷면·사선·연결부와 반대 옆면에서 빈 전경 alpha, RGB 오차, 배경 유출을 확인하고, 입력 6뷰 중 이미 덮인 영역의 RGB 변화를 함께 측정하면 종료한다. 후보 선택에는 입력만 사용하고, 평가 카메라 RGB와 마스크는 후보를 동결한 뒤 읽는다. CPU에서 후보 좌표, 3뷰 확인, 간격과 옆면 범위를 검증했다. 모의 래스터러로 기준선 전체 보존, 빈 곳이 없을 때 추가점 0개 및 패널·평가 출력 경로를 확인했다. 실제 GPU 렌더는 대기 중이다. [CPU 설정](../runs/co3dv2_toybus_side_completion_426/config.json) · [GPU 명령](../README.md#toybus-426-노란-뒷판-유지와-옆면-보완)

#### 426 옆면 보완 GPU 결과

노란 뒷판 128개를 보존하고, 입력 기준 렌더에서 저alpha 전경과 겹치는 깊이 후보 6,369개 중 간격 조건을 적용해 128개를 추가했다. 평가 8행, 입력 12행 및 기존 색상 비교 세 카메라에서 뒷판 기준 렌더 PNG의 픽셀 일치를 확인했다. 연결부와 옆면이 보이는 000053에서 빈 전경 평균 alpha는 0.2904→0.4316이었으며, 이 영역의 29.6%가 alpha 0.50에 도달하고 RGB 평균 절대 오차는 0.2218→0.2040으로 줄었다. 사선의 평균 alpha는 0.2149→0.2290, 반대 옆면은 0.1721→0.1752, 뒷면은 0.2899로 거의 같았다. 입력 6뷰의 평균 alpha는 0.3115→0.5660이었다. 입력을 사용해 선별했으므로 입력 뷰와 별도 평가 뷰의 변화는 따로 해석한다. 보완 효과는 입력에서 관측된 쪽에 집중됐고, 반대편의 큰 빈 영역은 남았다. [평가 패널](../runs/co3dv2_toybus_side_completion_426/render/heldout_views.png) · [입력 패널](../runs/co3dv2_toybus_side_completion_426/render/input_views.png) · [평가 CSV](../runs/co3dv2_toybus_side_completion_426/render/heldout_views.csv)

### 426 반대편 옆판 대칭 보완 준비

실험 ID는 `co3dv2_toybus_opposite_completion_426`이다. 첫 옆면 보완의 반대편 시점에서 평균 alpha 변화가 0.1721→0.1752에 그쳐, 기존 3DGS와 노란 뒷판 128점 및 첫 보완 128점을 공유하는 대칭 반사 대조를 준비했다. 여섯 입력 카메라는 모두 차체의 같은 쪽에 있었다. 차량 옆판 중심부의 좌우 대칭을 가정하면, 새 반대편 시점에서 빈 전경을 보완하면서 기존 입력을 보존할 수 있다는 가설이다.

입력 3뷰 이상에서 지지된 가시 옆판 중심부 후보의 위치를 수동 랜드마크 차체 좌표의 횡축 중앙에서 반사했다. 앞·뒤 끝과 지붕 및 밑부분은 제외하고 색은 대응하는 가시 표면에서 채취한 RGB를 복사했다. 입력 실루엣과 충돌하거나 기존 점에 가까운 후보를 제외한 15,568개에서 공간 간격 기준으로 128점을 골랐다. CPU에서 위치 반사, 간격, 원래 추가점 256개의 속성 보존과 평가 출력 경로를 확인했다. 가려진 쪽의 정확한 색·형상은 가정에 의존한다. GPU는 기존과 같은 반대편·연결부·뒷면·사선 및 입력 6뷰로 비교하며, 반대편 빈 영역 alpha·RGB 오차와 배경 유출 및 기존 입력 변화까지 점검하면 이 파일럿을 마친다. [CPU 설정](../runs/co3dv2_toybus_opposite_completion_426/config.json) · [GPU 명령](../README.md#toybus-426-반대편-옆판-대칭-보완)

#### 426 대칭 보완 GPU 결과

첫 보완의 뒷판 128점과 앞·옆면 128점을 유지하고 대칭 옆판 128점을 추가했다. 앞단 비교군의 평가 4뷰 PNG가 이전 옆면 보완 실행과 픽셀 단위로 일치했다. 반대편 000132에서 기존의 저alpha 전경 평균 alpha는 0.1711→0.3814, RGB 평균 절대 오차는 0.2826→0.2400이었다. 같은 영역의 36.43%가 alpha 0.50에 도달했다. 사선에서 평균 alpha는 0.2111→0.3192, 뒷면은 0.2899→0.4247, 연결부는 0.2908→0.2916이었다. 입력 6뷰에서 기준 초안이 이미 덮은 전경의 평균 RGB 변화는 0.00313이었다. 반대편이 더 이어져 보이지만 패널에는 흐림과 어두운 부분이 남는다. [평가 이미지](../runs/co3dv2_toybus_opposite_completion_426/render/heldout_views.png) · [평가 CSV](../runs/co3dv2_toybus_opposite_completion_426/render/heldout_views.csv)

#### 426 반대편 빈 영역의 화면 범위 감사

반대편 평가 뷰 000132의 실제 카메라로 반사 후보 128개의 중심을 투영했다. 영상에서 차체 마스크의 범위는 x=160–608, y=98–286px이고, 반사 후보 중심의 범위는 x=241–514, y=211–266px였다. 이 사각형은 가우시안의 꼬리까지 포함한 지원 범위가 아니다. 보완 전 밝기 0.15 미만의 전경 중 중심 사각형 안 10,645픽셀은 모두 채널 평균 RGB 차이 0.02를 넘었다. 사각형 밖의 어두운 전경 13,498픽셀에서는 같은 변화가 3,706픽셀(27.5%)에 나타났다. 투영된 중심의 최근접 거리 중앙값은 6.72px이고, 등방성 크기와 카메라 깊이만 사용한 중심부 표준편차 근사는 중앙값 8.44px였다. 각 후보의 초기 opacity는 0.20이었다. 관측한 결과는 중앙 옆판에 제한된 위치 배정과 주변 빈 공간이 함께 남았음을 보여준다. 현재 자료만으로 동일 범위에서 점 수·크기·불투명도를 바꾼 각각의 효과는 분리할 수 없다.

### 426 반대편 배치 범위·점 수·크기·불투명도 대조 준비

실험 ID는 `co3dv2_toybus_opposite_ablation_426`이다. 반대편의 빈 영역이 후보 배치 범위, 같은 영역의 점 밀도, 가우시안의 화면 크기, 불투명도 중 어떤 요인에 민감한지 검증한다. 앞단 렌더와 기본 대칭 128점, 기본에서 배치 범위만 넓힌 128점, 같은 영역에서 기본 128점을 유지하고 128개를 더한 256점, 기본 좌표에서 크기만 0.08→0.12로 바꾼 군, 기본 좌표에서 불투명도만 0.20→0.35로 바꾼 군을 비교한다. 앞단에는 기존 노란 뒷판 128점과 관측 기반 앞·옆면 128점이 포함된다.

CPU에서 3뷰 이상 입력 실루엣 지지, 최소 간격, 256점 군의 기존 128점 및 RGB 보존과 크기·불투명도 단일 변경을 확인했다. 반대편 평가 카메라에 투영한 점 중심 범위는 기본 x=241–514, y=211–266px, 범위 확대 x=231–581, y=207–274px, 밀도 증가 x=241–516, y=211–266px였다. 확대군도 관측된 옆판에서 얻을 수 있는 부분을 사용하므로 보완 범위에 한계가 있다. 모의 래스터러에서 평가 24행과 입력 36행을 확인했다.

실제 GPU 결과에서는 앞단 저alpha 마스크를 모든 군에 고정한 뒤, 빈 전경 alpha와 RGB 오차, 배경 alpha 증가 및 입력 6뷰에서 이미 보이던 차체의 RGB 변화를 함께 비교해 가장 민감한 요인을 판단한다. 결과는 차량 426과 설정한 변화 폭에 한정한다. [설정](../runs/co3dv2_toybus_opposite_ablation_426/config.json) · [실행 명령](../README.md#toybus-426-반대편-커버리지-요인-비교)

#### 426 반대편 커버리지 요인 GPU 결과

기존 초안과 대칭 기본군의 평가 PNG 8장이 이전 실행에서 픽셀 단위로 재현됐다. 평가 24행과 입력 36행을 확인했다. 반대편 시점(000132)에서 첫 보완 상태의 alpha 0.50 미만 전경을 고정해 여섯 군을 평가했다.

| 조건 | 빈 전경 평균 alpha | alpha 0.50 도달 비율 | 빈 전경 RGB MAE | 배경 평균 alpha 증가량 |
|---|---:|---:|---:|---:|
| 첫 보완만 | 0.1711 | 0.00% | 0.2826 | 0 |
| 대칭 기본 128점 | 0.3814 | 36.43% | 0.2400 | 0.00013 |
| 배치 범위 확대 128점 | 0.3827 | 25.33% | 0.2371 | 0.00021 |
| 동일 범위 256점 | 0.4849 | 46.16% | 0.2259 | 0.00023 |
| 128점 크기 0.12 | 0.5230 | 51.89% | 0.2192 | 0.00172 |
| 128점 불투명도 0.35 | 0.4765 | 46.30% | 0.2274 | 0.00026 |

실제 설정한 변화 폭에서 크기 증가가 반대편의 alpha와 RGB 오차를 가장 많이 개선했고 배경으로도 가장 많이 번졌다. 뒷면의 배경 alpha 증가는 기본군 0.00454, 크기 증가군 0.01394였다. 점 수 두 배와 불투명도 증가는 반대편의 RGB 오차와 alpha에서 비슷했다. 이번 범위 확대는 평균 alpha를 거의 바꾸지 않았고 alpha 0.50을 넘긴 픽셀은 줄었다. 입력 6뷰의 기존 가시 차체 RGB 변화의 평균은 기본군 0.00313, 범위 확대 0.00392, 256점 0.00463, 크기 증가 0.00550, 불투명도 증가 0.00456이었다. 한 대에서 한 수준씩 조절한 실험으로, 각 요인의 상호작용과 NCSN 보정은 별도 질문이다. [평가 패널](../runs/co3dv2_toybus_opposite_ablation_426/render/heldout_views.png) · [평가 CSV](../runs/co3dv2_toybus_opposite_ablation_426/render/heldout_views.csv) · [입력 CSV](../runs/co3dv2_toybus_opposite_ablation_426/render/input_views.csv)

#### 000132 지붕 위 번짐의 최초 관측 단계

426의 평가 뷰 000132에서 공통 600회 체크포인트의 Vanilla 삽입 직후 PNG를 확인했다. 체크포인트 해시는 현재 대조와 같은 fork이며 Gaussian 수는 750→750이었다. 실제 사진에서 차체 마스크 최상단은 y=98이다. 그 위에서 최대 RGB 채널이 32/255를 넘는 픽셀은 원본 600회와 뒷판, 관측 옆면, 대칭 옆면, 고불투명도 비교에서 모두 17,337개였다. 이 행 범위에서 원본 600회와 뒷판 추가 결과의 채널 최대 차이는 3/255였고, 이후 네 추가 단계의 상단 픽셀은 모두 서로 같았다. 상단의 큰 노란 번짐은 추가 전 3DGS에 이미 렌더됐으며, 그 원인이 되는 개별 가우시안과 학습 단계는 여기서 분리하지 않았다. [실제 사진](../runs/co3dv2_toybus_e2_oracle_score/exploratory_e_render/426_59617_115270/input/attempt_ve0uxci0/data/images_4/000132.png) · [원본 600회](../runs/co3dv2_toybus_e2_oracle_score/exploratory_e_render/426_59617_115270/vanilla/attempt_mth4kmzg/immediate/000132.png) · [고불투명도](../runs/co3dv2_toybus_opposite_ablation_426/render/high_opacity_000132.png)

CPU에서 같은 600회 체크포인트의 750개 가우시안을 000132 카메라에 투영했다. y<98이고 원본 렌더 최대 RGB 채널이 32/255를 넘는 픽셀에서, 원근 투영의 국소 선형화와 중심 깊이 순서로 각 가우시안의 alpha 기여를 근사했다. 상위 10개가 근사 alpha 질량의 61.4%였고 8개는 000132의 차체 마스크 밖에 중심이 있었다. 가장 기여가 큰 행의 화면 중심은 (399.9, 55.3)px, 투영 표준편차는 (23.1, 29.6)px, opacity는 0.86이었다. 해당 행이 투영되는 관측 5뷰에서는 중심이 모두 전경이었다. 이 순위는 실제 래스터라이저로 가우시안 제거 효과를 판정한 결과가 아니다. 기존 입력 실루엣만으로 이 행을 제거할 근거는 확보되지 않았으며, 000132 마스크는 이 사후 진단에만 사용했다.

### Toybus Validation 10대의 반대편 대칭 보완 적용 준비

실험 ID는 `co3dv2_toybus_opposite_validation`이다. 426의 관측 옆판 중앙 반사 방식이 다른 Toybus에서 적용 가능한지와, 적용된 경우 반대편 렌더를 개선하는지를 확인한다. Validation 10대의 기존 입력 6뷰를 유지했다. 426은 수동 정렬 참조로 별도 표기했다. 나머지에서는 입력 실루엣으로 차체 축과 대칭면을 추정하며, 탐색 상자를 넓혀도 축이 불안정하거나 잘리는 경우와 한쪽 옆판에 충분한 입력 관측이 모이지 않는 경우를 기록한다. 입장한 케이스에서 기존 600회 3DGS와 관측 옆면 추가군을 기준으로, 동일 기준에 입력 RGB를 가진 반대편 반사점을 더한다. 두 새 케이스에는 426 전용 수동 뒷판을 삽입하지 않는다.

CPU 결과는 385_45436_90873의 128점과 385_45791_91517의 35점이다. 두 번째는 입력 확인과 최소 간격을 통과한 후보가 예산을 채우지 못했다. 나머지는 차체 축 또는 관측 방향 조건으로 미진입 7대였다. 기존 426 반사 좌표와 RGB의 재현 결과가 원본과 일치했으며, 모의 렌더로 두 대상과 10대 감사 행을 확인했다. 실제 반대편 alpha와 RGB 오차, 배경 변화 및 입력 6뷰 RGB를 출력하고 각 케이스의 보완성을 판단한다. GPU 대조는 대기 중이다. [실행과 재현](../README.md#toybus-validation-반대편-대칭-보완)

#### Validation 반대편 대칭 보완 GPU 결과

Validation 10대 중 자동 준비한 두 대에서 GPU 렌더를 확인했다. 수동 정렬 426은 별도 참조다. 385_45436_90873의 반대편에서 128점 추가 후 저alpha 전경 평균 alpha는 0.1285→0.2130, RGB 평균 절대 오차는 0.1604→0.1732, 배경 평균 alpha 증가량은 0.00419였다. 385_45791_91517의 35점은 반대편 평가 이미지에서 실측 마스크 바깥 8,388픽셀만 바꿨다. 마스크 전경 변화는 0픽셀이었고 배경 평균 alpha 증가량은 0.01067이었다. 반사 후보 출처와 개수, 두 차량의 평가 8행·입력 12행씩을 확인했다. 현재 자동 파이프라인은 적용 범위가 제한됐으며 시도한 새 차량에서 426과 같은 RGB 오차 개선을 관측하지 못했다. [전체 요약](../runs/co3dv2_toybus_opposite_validation/render/summary.csv)
