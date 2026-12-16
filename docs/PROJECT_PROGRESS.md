# 메타버스컴퓨팅 기말 프로젝트 결과 요약

기준일 2026-12-13. 대상은 CO3Dv2 Toybus의 조건부 NCSN E2다.

## 연구 질문과 평가 조건

본 연구는 6개 입력 뷰를 조건으로 사용하는 NCSN이 SfM의 공간적 지원이 부족한 영역에 신규 Gaussian 중심을 제안할 수 있는지 검증했다. 후속 실험은 Deficit Voxel 후보를 NCSN으로 보정하면 3D Gaussian Splatting(3DGS)의 새 시점 렌더가 개선되는지를 검증했다.

기하 평가에서 사용한 24뷰 SfM 참조는 완전한 표면 정답이 아니다. Train의 참조는 학습 표적에 사용했고, Validation의 참조는 후보 생성이 끝난 뒤 채점에 사용했다. 렌더 비교는 Toybus Validation 10개, 고정 6뷰, 객체당 학습에 사용하지 않은 40뷰로 수행했다. 후보 삽입군은 공통 600회 3DGS 체크포인트에 128점을 추가하고 같은 설정으로 1,000회까지 최적화했다. 잠금 Test는 사용하지 않았다.

## 공식 직접 생성과 위치 보정

| 실험 | 관측 결과 | 해석 및 한계 |
|---|---|---|
| 독립 노이즈에서 E2 직접 생성 | 동일 128점의 Deficit Voxel 대비 부족 영역 recall −0.257%p, 생성 precision −1.146%p. 공식 Validation Geometry Gate 미통과. | 복셀을 대체하는 독립 생성의 유효성은 확인되지 않았다. |
| 샘플링의 확률 항 제거와 24회 이동 | 참조 가까이에서 시작하는 국소 진단에서는 개선됐다. 실제 6뷰 독립 노이즈 생성에서 24회 drift의 부족 recall은 0.886%, Voxel은 1.120%였다. | 좋은 시작 위치에서 나온 결과를 독립 생성 전체에 일반화할 수 없다. |
| 같은 복셀 시작점의 E2 위치 보정 | 필터 후 같은 점 수에서 부족 recall은 Voxel 0.922%, E2 보정 1.560%, 이동 거리 일치 무작위 1.025%였다. E2가 필터 뒤 128점을 유지한 경우는 30조건 중 1개였다. | 일부 기하 이득이 있었지만, 이후 렌더에서 점 수를 고정해야 위치 보정의 효과를 평가할 수 있었다. |
| 체크포인트 감사 | Train loss는 감소했으나 최종 6,000 스텝에서 작은 노이즈의 Validation 오차와 직접 생성이 함께 개선되지는 않았다. 관측한 다섯 체크포인트 중 3,600 스텝의 필터 전 부족 recall이 가장 높았다. | 탐색적 Validation 결과이고 일반화나 최종 체크포인트 선택의 근거로 단독 사용하지 않는다. |

[공식 Gate](../runs/co3dv2_toybus_e2_oracle_score/final_e_geometry_gate/gate.json) · [실제 6뷰 생성](../runs/co3dv2_toybus_e2_oracle_score/six_view_drift_comparison/paired_comparison.csv) · [동일 복셀 시작점](../runs/co3dv2_toybus_e2_oracle_score/voxel_e_refinement_comparison/paired_comparison.csv) · [상세 실험 기록](EXPERIMENT_LOG.md)

## 표 1. 고정 6뷰 렌더 결과

수치는 각 버스의 40뷰 평균을 구한 뒤 버스에 같은 가중치를 준 값이다. SfM 초기화 3DGS는 신규점 삽입이 0개다.

| 비교 | 방법 | 전경 PSNR ↑ | 전경 SSIM ↑ |
|---|---|---:|---:|
| 기준선 | SfM 초기화 3DGS | 13.914 dB | 0.4561 |
| 기준선 | Deficit Voxel | 14.360 dB | 0.4572 |
| E2 손실 비교 | Voxel + E2 | 14.188 dB | 0.4534 |
| E2 손실 비교 | Voxel + E2 + coverage, 전체 이동 | **14.378 dB** | **0.4677** |
| 이동량 비교 | Voxel + E2 + coverage, 절반 이동 및 재필터 | 14.150 dB | 0.4528 |
| 범주 추가 비교 | Voxel + 표준 DSM+coverage, Toybus 95개 | 14.294 dB | 0.4597 |
| 범주 추가 비교 | Voxel + 표준 DSM+coverage, Toybus 95개 + Toytruck 8개 | 14.141 dB | 0.4668 |

[SfM 포함 객체별 결과](../runs/co3dv2_toybus_e2_oracle_score/coverage_ablation_render/with_sfm_baseline/per_object.csv) · [Coverage 비교](../runs/co3dv2_toybus_e2_oracle_score/coverage_ablation_render/render_paired.csv) · [절반 이동](../runs/co3dv2_toybus_e2_oracle_score/half_displacement_render/render_paired.csv) · [범주 추가](../runs/co3dv2_toybus_e2_oracle_score/category_transfer_render/render_paired.csv)

### 가설별 판정

- **Coverage 손실의 효과.** E2에 coverage를 추가하자 부족 영역 recall은 1.837%에서 1.521%로 감소했고, 새 시점 렌더는 E2 단독 대비 +0.191 dB, SSIM +0.0143이었다. 이 실험에서 3D 중심 지표와 렌더 지표는 다른 방향으로 변했다. 색, 불투명도, 초기 크기 및 최적화가 각각 어떤 영향을 주었는지는 이 결과로 분리할 수 없다.
- **복셀 기준선 대비 효과.** E2+coverage는 복셀보다 평균 PSNR +0.019 dB, SSIM +0.0105였다. PSNR이 개선된 객체는 4/10이었고, 가장 크게 개선된 객체를 제외한 평균 PSNR 차이는 −0.164 dB였다. 학습 seed를 바꾼 동일 설정 반복은 미실행이다.
- **이동량 축소.** 중점으로 이동하고 다시 필터링했을 때 전체 이동 대비 PSNR −0.228 dB, 복셀 대비 −0.209 dB였다. 이동점 수도 평균 117.9개에서 113.3개로 바뀌었다.
- **Toytruck 추가.** 표준 DSM+coverage로 새로 학습한 두 군에서, 혼합군은 버스 단독군 대비 PSNR −0.153 dB, SSIM +0.0071이었다. 두 지표 모두 개선된 객체 수는 각각 5/10이었다. 양쪽에 표준 노이즈 예측 목표를 사용했으므로 이 차이는 기존 Oracle score 표적과 ALD 궤적을 사용한 E2 모델의 비교와 구별한다. 혼합군은 동일 전체 업데이트 예산의 일부를 트럭에 사용했다.

## 보조 실험

- 노란 버스에서 필터 탈락 후보를 원래 Voxel 위치로 복원했을 때, 3 seed 평균 PSNR은 16.002 → 16.163 dB였다. 복원한 점은 seed별 5·9·8개라 점 수 효과가 섞여 있다. [복원 실험](../runs/co3dv2_toybus_e2_oracle_score/voxel_e_addback_render/paired.csv)
- 128점에서 조건부 E는 조건 없는 E보다 렌더 PSNR이 +0.080 dB였으나 최대 개선 객체를 제외하면 이득이 사라졌다. 초기 크기 변경과 위치를 고정한 속성 선행 학습은 평균 PSNR을 올리지 못했다. 화면 밖 후보 배정도 해당 영역의 일관된 개선을 만들지 못했다. [보조 연구 색인](../RESEARCH_INDEX.md)
- 보이지 않는 표면을 정확히 복원했는지 직접 검증한 결과는 없다. 후보를 선택적으로 옮기거나 사전학습 생성 모델로 렌더를 보정하는 방식은 후속 가설이다.

## 보고서에 남길 결론과 증거

희소 6뷰를 조건으로 학습한 NCSN은 같은 Voxel 위치에서 시작한 후보의 일부 기하 지표를 개선했다. Coverage 손실을 추가하면 E2 단독 대비 최종 렌더가 개선됐지만, Voxel 기준선 대비 일관된 성능 향상은 확인되지 않았다. 평가에서는 신규 Gaussian 중심의 기하 지표와 새 시점의 렌더 지표를 함께 보고해야 한다.

보고서에서는 서론에 공식 연구 질문, 관련 연구에 희소 뷰 3DGS 및 score 기반 점군 생성, 방법론에 6뷰 입력 → 신규 중심 제안 → 필터 → 3DGS 최적화를 배치한다. 결과는 공식 직접 생성 Gate와 후속 Voxel 보정 표를 각각 제시한다. 정성 평가에는 [SfM을 포함한 같은 시점 비교 이미지](../runs/co3dv2_toybus_e2_oracle_score/coverage_ablation_render/with_sfm_baseline/)에서 개선과 하락 사례를 함께 사용한다. [시연 영상](../artifacts/submission-video/NCSN_3DGS_Submission.mp4)은 준비됐고 YouTube 링크는 아직 기록되지 않았다.

[연구 명세서](../NCSN_3DGS_RESEARCH_SPEC.md) · [연구 색인](../RESEARCH_INDEX.md) · [실험 로그](EXPERIMENT_LOG.md) · [연구 로그](RESEARCH_LOG.md) · [인계](../HANDOFF.md)
