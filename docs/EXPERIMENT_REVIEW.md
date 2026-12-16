# 3DGS·NCSN 실험 정리

2026-12-16 기준. 현재 질문은 **입력 6뷰로 그럴듯한 버스의 3DGS 초안을 만들고 NCSN으로 가려진 후보를 보정하면 렌더가 개선되는가**다. 앞선 직접 생성, 복셀 보정 및 뒷판 실험은 이 질문에 도달한 근거다. 24뷰 SfM은 기하 비교용 참조이며 표면 전체의 정답을 제공하지 않는다. [현재 연구 흐름](../RESEARCH_FLOW.md)

[연구 색인](../RESEARCH_INDEX.md) · [실험 상세 기록](EXPERIMENT_LOG.md) · [기존 실행 ID](RUN_REGISTRY.md)

## 보고서에 남길 실험 흐름

| 단계 | 실험 | 관측 결과와 남길 이유 |
|---|---|---|
| 1 | Toybus 범주 prior | 개발 3대에서 Voxel의 미관측 recall은 5.86%, Random은 3.99%였다. 전경 PSNR 차이는 +0.109 dB였다. 범주 prior의 초기 근거다. [결과](../SHAPE_PRIOR_FEASIBILITY_REPORT.md) |
| 2 | 위치 Oracle 삽입 | 6뷰 3DGS에 더 조밀한 참조 위치를 제공했을 때의 효과를 확인한 대조다. 위치 제안의 동기로 한 단락만 인용한다. [결과](../runs/co3dv2_toybus_oracle_geometry_step1_ready/SUMMARY.json) |
| 3 | 최종 E 독립 생성 대 Deficit Voxel | 같은 128점 예산에서 E의 부족 recall은 −0.257%p, 생성 precision은 −1.146%p였다. 공식 Validation Geometry Gate 미통과. 독립 생성의 핵심 판정이다. [Gate](../runs/co3dv2_toybus_e2_oracle_score/final_e_geometry_gate/gate.json) |
| 4 | 시작 위치와 동일 복셀 시작점 보정 | 참조 근처 시작과 실제 독립 생성의 결과가 갈렸다. 필터 후 공통 점 수에서 부족 recall은 복셀 0.922%, E 보정 1.560%, 이동 거리 일치 무작위 1.025%였다. E가 128개를 유지한 경우는 1/30이었다. [점군 대조](../runs/co3dv2_toybus_e2_oracle_score/voxel_e_refinement_comparison/paired_comparison.csv) |
| 5 | SfM, Voxel, E2, E2+coverage 공통 렌더 | Validation 10대에서 E2+coverage는 E2보다 +0.191 dB였다. Voxel 대비 +0.019 dB였고 4/10대에서 향상됐다. 최대 개선 객체 제외 시 −0.164 dB였다. [수치와 비교 이미지](PROJECT_PROGRESS.md) |
| 6 | 입력 6뷰 MVS 기준선과 독립 E 혼합 | 동일 256점 예산에서 MVS 혼합은 복셀보다 +0.361 dB(2/3대), SSIM +0.04624(3/3대)였다. 별도 기하 실험에서 동일 32점 예약 예산의 독립 E는 복셀 예약을 앞선 객체가 없었다. [MVS 렌더](../runs/co3dv2_toybus_mvs_render/render_paired.csv) · [혼합 기하](../runs/co3dv2_toybus_mvs_e_proposals/coverage.csv) |
| 7 | 416 자동 정렬 실패와 426 재배치 | 416은 연결부 후보 50개 중 입력 SfM의 정규 거리 0.30 이내가 0개여서 3DGS 단계에 진입하지 못했다. 426에서 재배치만 한 군의 저alpha 전경 평균 alpha가 세 카메라 모두에서 기존 MLP와 NCSN 보정보다 높았다. 뒷판은 반투명하게 남았다. [416 게이트](../runs/co3dv2_toybus_rear_completion_pilot/gated/pilot_gate.json) · [426 결과](EXPERIMENT_LOG.md#426-재배치-gpu-렌더-완료) |
| 8 | 426 화면 커버리지 80회 | 재구성 CPU 실행은 128점과 연결부 51점을 고정했다. 재배치 recall 7.02%, NCSN 세 seed는 9.43%, 7.24%, 6.58%였다. precision은 기준선 17.97%보다 세 seed 모두 낮았다. GPU 재시도와 검증을 완료했다. NCSN 세 seed 모두 고정 재배치보다 뒷면과 사선의 평균 alpha가 낮았다. [CPU 결과](../runs/co3dv2_toybus_rear_coverage_426_reconstructed/comparison.csv) · [GPU 결과](../runs/co3dv2_toybus_rear_coverage_426_reconstructed/render/layout_audit.csv) |
| 9 | 426 완성 초안과 반대편 대칭 보완 | 뒷판과 앞·옆면을 유지하며 반대편 평균 alpha를 0.1711에서 0.3814로 높였고 RGB 평균 절대 오차는 0.2826에서 0.2400으로 낮아졌다. 새 NCSN 보정의 기준선이다. [GPU CSV](../runs/co3dv2_toybus_opposite_completion_426/render/heldout_views.csv) |

## 본문에서 빼거나 한 줄로 묶을 실험

| 묶음 | 정리 판단 |
|---|---|
| 합성 score와 B0 환경 점검 | 실행 검증으로 묶는다. 계산 환경에서 발생한 실패와 성공은 연구 성능 비교에서 제외한다. |
| Bonsai/Kitchen 위치 prior, ray 공분산, teacher, Gradient Agreement, 트랙, densification | Toybus 뒷면 본문에서 제외한다. 이전 장면 연구의 대표 통제는 FNVAL이다. |
| Outdoor와 Tanks and Temples 확대 | 준비 또는 일부 조건만 완료했다. Toybus 본문과 보고 수치에서 제외한다. |
| Toybus 8뷰 기존점 전이, 초창기 가중 prior, 학습량·6/12/24뷰 sweep | 직접 생성으로 전환한 배경 한 단락으로 묶는다. 중첩 입력과 체크포인트는 이후 실행의 의존성이다. |
| Oracle XYZ·RGB, 배치 및 가시성, 24뷰 복원, 전체 후보 삽입 | 위치 Oracle 대표 대조를 남긴다. 나머지는 기준선의 설정과 참조 한계를 설명하는 보조 기록으로 둔다. |
| 초기 E2 준비, 원래 타깃, Oracle 증류와 DSM, A/B/C/D 범위, 대안 정규화 | 최종 E 학습 설정을 선택한 근거로 묶는다. 최종 판정은 Gate를 인용한다. |
| 단일 객체 fit, frozen score, 중간 체크포인트, 시작 위치와 확률 항, 횟수, 24/48뷰 참조 감사 | 실패 원인 진단으로 묶는다. 24회 렌더 미리보기는 참조 근처에서 시작한 한 객체의 사례라 본문 결론에서 뺀다. |
| 조건 교체와 조건 유무 재학습 | 관측 조건 기여를 다룬 대조다. 기하 이득과 렌더 효과를 별도로 보조 한 단락에 정리한다. [수치](EXPERIMENT_LOG.md#6뷰-조건-유무-gpu-결과-및-검증) |
| 탈락 복셀 복원, 속성 선행 학습, 초기 크기, 화면 밖 예약 | 부록 대상으로 돌린다. 탈락점 복원에서는 점 수도 달라졌고 다른 세 가지는 일관된 이득이 없었다. |
| 절반 이동, 선택 이동 | 이동량 대조로 묶는다. 절반 이동은 전체보다 −0.228 dB, 입력 오차 기준 선택 이동은 복셀보다 −0.339 dB였다. |
| Toytruck 추가, 6뷰 입력 조합 증강 | 데이터 확대 대조 한 줄로 묶는다. Toytruck 혼합은 −0.153 dB, 카메라 조합 증강은 부족 recall 1.006%에서 0.669%였다. |
| MVS 416 단독, 재선별, 121·606 대조 | 최종 3대 MVS 렌더의 후보 선택 근거로 합친다. 재채점을 별도 성공 사례로 세지 않는다. |
| 426 약한 초기 삽입, scale·opacity·납작한 커널 | 고정 재배치를 고른 과정으로 합친다. 납작한 커널은 배경 번짐과 전경 alpha를 함께 낮췄다. |
| 426 소실된 원래 80회와 이번 재구성 | 하나의 연구 질문으로 묶고 결과 수치는 별도로 보존한다. Train 뷰와 손실 설정 일부가 달라 두 결과를 합산할 수 없다. |
| 후보 중심 주변에 노이즈를 주고 NCSN으로 보정 | 후속 설계다. 현재 파일럿 판정에서 제외한다. |

## 파일 정리에서 보존할 근거

- 대표 실행의 설정, 분할, 후보 좌표, 결과표, 기준 체크포인트와 비교 패널은 후속 검증에 필요하다.
- 위치 Oracle의 prepared, final, validated, ready 폴더는 설정 또는 산출물이 다른 단계다. 같은 숫자의 CSV가 있어도 폴더 전체가 중복인 것으로 처리하지 않는다.
- E2 하위 실행들은 서로 체크포인트, 후보 및 렌더 입력 경로를 참조한다. 실험을 본문에서 제외해도 후속 의존성과 검증 기록은 유지한다.
- 화면 투영 coverage 실험의 완료 표식은 남아 있으나 GPU 결과 링크의 임시 대상은 현재 열리지 않는다. 정량 결론을 보류한다.
- 426의 GPU 실패 시도는 로그로 기록한다. 부분 PNG와 CPU 좌표는 용도가 다르다.

## 파일 정리 결과

- 자동 저장 사본 60개는 바이트 단위로 원본과 일치했다.
- 426의 할당량 오류로 끝난 GPU 실행에서 생성된 부분 PNG 5개를 정리했다. CPU 평가 자료와 재구성 가중치는 비교 검증용으로 보존했다.
- 원본 무결성이 확인된 잘린 자동 저장 사본 2개를 정리했다.
- 삭제 67개, 원래 파일 크기 합계 18,204,336바이트다. [삭제 목록과 원본 경로](EXPERIMENT_CLEANUP.csv)

## 보관 위치 전수 목록

runs/ 최상위 160개 항목과 최종 E2 하위 디렉터리 31개를 확인했다. 항목 수에는 설정 준비, 실패 시도, 재분석, 로그 및 ZIP도 포함된다.

### 이전 장면·환경

- `B0-bonsai-pilot-9mw9pxve`
- `B0-bonsai-pilot-nk7zmog6`
- `B0-smoke-bjncham7`
- `B0-smoke-sfqpzqpi`
- `B0-smoke-yjlhc7wu`
- `B0-smoke-ywoy2qmh`
- `NCSN-iso-bonsai-9ptcvz6h`
- `NCSN-iso-toy-oks1pa8_`
- `NCSN-refinement-smoke-a9cha636`
- `NCSN-refinement-smoke-ch6zb0as`
- `NCSN-refinement-smoke-fbofj0fq`
- `NCSN-refinement-smoke-ffo8l67s`
- `NCSN-refinement-smoke-i_dvaz6k`
- `NCSN-refinement-smoke-j2ovzh0z`
- `NCSN-refinement-smoke-pjsn8j9b`
- `NCSN-refinement-smoke-vlnbqrz2`
- `NCSN-refinement-smoke-zkwdqjb_`
- `bonsai-B1-E1-e7lfa7ky`
- `bonsai-B1-E1-r2xttbtq`
- `bonsai-E1-E2-_ztddng4`
- `bonsai-E1-E2-b0-views-b6fanuh1`
- `bonsai-E1-E2-la2v0vp_`
- `bonsai-final-report-ozjyx40s`
- `bonsai-final-report-szyjfok3`
- `bonsai-final-report-xdfv61l_`
- `bonsai-final-verification-4svNb9CD`
- `bonsai-gradient-agreement-analysis-0ct2ehsq`
- `bonsai-gradient-agreement-analysis-jmyp3lpp`
- `bonsai-gradient-agreement-analysis-vl8e_tpl`
- `bonsai-guided-analysis-7s0aeyc5`
- `bonsai-guided-analysis-dlovjkmr`
- `bonsai-prior-analysis-201y5e59`
- `bonsai-prior-analysis-hs0nqp87`
- `bonsai-prior-schedule-07avgr4m`
- `bonsai-prior-schedule-8_xy030b`
- `bonsai-prior-schedule-ke40xz3h`
- `bonsai-prior-schedule-qwb20xh5`
- `bonsai-protocol-audit-dsv1kxgd`
- `bonsai-refinement-073tmril`
- `bonsai-refinement-8b_5575h`
- `bonsai-render-guided-g0fu_7ct`
- `bonsai-render-guided-oxj3ofhs`
- `bonsai-sfm-ncsn-6lfd28gj`
- `bonsai-sfm-ncsn-dense-7ny1ejz2`
- `bonsai-sfm-ncsn-dense-nkas4hof`
- `bonsai-sfm-ncsn-dense-occ6mihc`
- `bonsai-sfm-ncsn-dense-x84oldnt`
- `bonsai-sfm-ncsn-dense-ya6yr6f6`
- `bonsai-sfm-ncsn-egre0p1k`
- `bonsai-sfm-ncsn-p4zjul6p`
- `bonsai-sfm-ncsn-vfhawisg`
- `bonsai-sfm-ncsn-ztpuzbov`
- `bonsai-sparse-colmap-hr6_mcpb`
- `bonsai-sparse-colmap-iflcpnt5`
- `bonsai-sparse-colmap-v0a4qti7`
- `bonsai-teacher-ablation-c6s5p53d`
- `bonsai-teacher-ablation-fbigss7q`
- `bonsai-teacher-ablation-p9xduab4`
- `bonsai-teacher-ablation-ytltmfih`
- `bonsai-teacher-source-8xee2abd`
- `bonsai-teacher-source-u5mkxxg6`
- `bonsai-track-refinement-cpu-01`
- `bonsai-track-refinement-cpu-02`
- `bonsai-track-refinement-cpu-03`
- `bonsai-track-render-gpu-seed0`
- `bonsai-track-render-gpu-seed1`
- `bonsai-track-render-gpu-seed1-retry1`
- `bonsai-track-render-gpu-seed2`
- `bonsai-track-render-prep-seed0`
- `bonsai-track-render-prep-seed1`
- `bonsai-track-render-prep-seed2`
- `final_ncsn_validation_20261123`
- `final_ncsn_validation_20261123-cpu_attempt_1`
- `geometry-bonsai-1da9n94q`
- `guided-densification-batch.lock`
- `guided-densification-batch.log`
- `guided-densification-cpu-01`
- `guided-densification-cpu-02`
- `guided-densification-cpu-03`
- `guided-densification-gpu-seed0`
- `guided-densification-gpu-seed0-retry-20261123-181617-98603`
- `guided-densification-recovered-600-cpu`
- `midpoint-opacity-cpu-01`
- `midpoint-opacity-cpu-02`
- `midpoint-opacity-cpu-03`
- `midpoint-opacity-gpu-seed0`
- `midpoint-render-comparisons-37-views.zip`
- `midpoint-scale-cpu-03`
- `midpoint-scale-gpu-seed0`
- `midpoint-supersplat-models.zip`
- `midpoint-view-count-cpu-01`
- `midpoint-view-count-gpu-seed0`
- `ncsn-final-dense-va0xhlx3`
- `ncsn-final-dense-yishpktj`
- `ncsn-final-dense-yn10dv7d`
- `ncsn-final-multi-00y8_yq9`
- `ncsn-final-multi-nxu3qlkn`
- `ncsn-final-multi-wnhm8skr`
- `ncsn-final-summary-5fc9e5n_`
- `ncsn-final-summary-g6onwhjq`
- `ncsn-final-transfer-7_n6hmoy`
- `ncsn-final-transfer-b26i8skn`
- `ncsn-final-transfer-l2b2jwaz`
- `outdoor_ncsn_transfer_20261123`
- `source-only-refinement-cpu-01`
- `source-only-regression-cpu-01`
- `source-scene-expansion-cpu-01`
- `sparse-geometry-audit-01`
- `tandt_ncsn_training_expansion_20261123`

### Toybus·Toytruck

- `co3dv2_toybus_e2`
- `co3dv2_toybus_e2_ald_final`
- `co3dv2_toybus_e2_basic_distribution`
- `co3dv2_toybus_e2_failure_analysis`
- `co3dv2_toybus_e2_local_denoising`
- `co3dv2_toybus_e2_norm`
- `co3dv2_toybus_e2_oracle_score`
- `co3dv2_toybus_e2_preliminary`
- `co3dv2_toybus_e2_prepare_attempt1`
- `co3dv2_toybus_e2_singlefit`
- `co3dv2_toybus_e2_view_augmentation`
- `co3dv2_toybus_followup_123`
- `co3dv2_toybus_mvs_coverage_121`
- `co3dv2_toybus_mvs_coverage_416`
- `co3dv2_toybus_mvs_coverage_606`
- `co3dv2_toybus_mvs_e_proposals`
- `co3dv2_toybus_mvs_render`
- `co3dv2_toybus_mvs_vs_e2_128`
- `co3dv2_toybus_nested_views_1200`
- `co3dv2_toybus_oracle_geometry_full`
- `co3dv2_toybus_oracle_geometry_step1`
- `co3dv2_toybus_oracle_geometry_step1_cpu_preflight.log`
- `co3dv2_toybus_oracle_geometry_step1_cpuverified`
- `co3dv2_toybus_oracle_geometry_step1_cpuverified_cpu_preflight.log`
- `co3dv2_toybus_oracle_geometry_step1_final`
- `co3dv2_toybus_oracle_geometry_step1_prepared`
- `co3dv2_toybus_oracle_geometry_step1_prepared_cpu_preflight.log`
- `co3dv2_toybus_oracle_geometry_step1_ready`
- `co3dv2_toybus_oracle_geometry_step1_ready_gpu.log`
- `co3dv2_toybus_oracle_geometry_step1_validated`
- `co3dv2_toybus_oracle_placement_exp1b`
- `co3dv2_toybus_oracle_xyzrgb_exp1`
- `co3dv2_toybus_rear_completion_pilot`
- `co3dv2_toybus_rear_coverage_426_reconstructed`
- `co3dv2_toybus_rear_landmark_426`
- `co3dv2_toybus_rear_layout_426`
- `co3dv2_toybus_rear_layout_refinement_426`
- `co3dv2_toybus_reconstruct24`
- `co3dv2_toybus_score_continuation`
- `co3dv2_toybus_shape_prior_cpu_20261124`
- `co3dv2_toybus_shape_prior_gpu_20261124`
- `co3dv2_toybus_shape_score_cpu_20261124`
- `co3dv2_toybus_shape_score_gpu_20261124`
- `co3dv2_toybus_training_expansion_audit`
- `co3dv2_toybus_transfer`
- `co3dv2_toybus_view_sweep`
- `co3dv2_toybus_visibility_exp1c`
- `co3dv2_toytruck_data_pilot`
- `co3dv2_toytruck_train10`

### 기타 운영 파일

- `final-gpu-logs-eG287zIh`
- `ncsn-research-handoff.zip`

### 최종 E2 하위 실행

- `co3dv2_toybus_e2_oracle_score/category_transfer`
- `co3dv2_toybus_e2_oracle_score/category_transfer_render`
- `co3dv2_toybus_e2_oracle_score/coverage_ablation`
- `co3dv2_toybus_e2_oracle_score/coverage_ablation_render`
- `co3dv2_toybus_e2_oracle_score/cpu_smoke`
- `co3dv2_toybus_e2_oracle_score/drift_24_render_preview`
- `co3dv2_toybus_e2_oracle_score/drift_steps_diagnostic`
- `co3dv2_toybus_e2_oracle_score/dsm`
- `co3dv2_toybus_e2_oracle_score/exploratory_e_render`
- `co3dv2_toybus_e2_oracle_score/final_e_geometry_gate`
- `co3dv2_toybus_e2_oracle_score/frozen_score_diagnostics`
- `co3dv2_toybus_e2_oracle_score/half_displacement_render`
- `co3dv2_toybus_e2_oracle_score/image_coverage`
- `co3dv2_toybus_e2_oracle_score/larger_budget_render`
- `co3dv2_toybus_e2_oracle_score/oracle_distill`
- `co3dv2_toybus_e2_oracle_score/paired_drift_diagnostic`
- `co3dv2_toybus_e2_oracle_score/paired_start_diagnostic`
- `co3dv2_toybus_e2_oracle_score/reference_view_audit_24_48`
- `co3dv2_toybus_e2_oracle_score/score_checkpoint_audit`
- `co3dv2_toybus_e2_oracle_score/score_domain`
- `co3dv2_toybus_e2_oracle_score/score_domain_e`
- `co3dv2_toybus_e2_oracle_score/selective_displacement_render`
- `co3dv2_toybus_e2_oracle_score/six_view_drift_comparison`
- `co3dv2_toybus_e2_oracle_score/voxel_attribute_warmup`
- `co3dv2_toybus_e2_oracle_score/voxel_condition_training`
- `co3dv2_toybus_e2_oracle_score/voxel_e_addback_render`
- `co3dv2_toybus_e2_oracle_score/voxel_e_condition_swap`
- `co3dv2_toybus_e2_oracle_score/voxel_e_refinement_comparison`
- `co3dv2_toybus_e2_oracle_score/voxel_local_scale`
- `co3dv2_toybus_e2_oracle_score/voxel_outside_coverage`
- `co3dv2_toybus_e2_oracle_score/voxel_vs_ncsn_render`
