# 작업 인계

## 2026-11-26 · Oracle geometry usefulness STEP 1 CPU 준비

사용자가 제안한 다음 질문은 24-view SfM 기하가 6-view 3DGS의 Gaussian 위치 보완에 유용한지 여부다. 기존 E1-1/E1-2의 세 개발 객체를 재사용했다. 새 runner `experiments/sfm_ncsn/co3d_oracle_geometry_step1.py`와 CPU-prepared 결과 `runs/co3dv2_toybus_oracle_geometry_step1_ready/`를 만들었다.

6-view SfM은 객체별 155–394점, 같은 CO3D world frame에서 다시 만든 24-view foreground SfM은 852–1,022점이었다(407 객체는 기존 964점과 일치). 사진측량 reference는 각 12,288점이다. E1 canonical 좌표 변환 왕복 오차는 3.6e-15 이하이며, 24-view 점 중 기존 6-view SfM에서 정규화 거리 0.08 이내인 비율은 객체별 25.1–50.9%였다. 기존 foreground/sparse-depth geometric support와 .045 후보 간격을 적용해도 C군 후보 128개를 각 객체에서 확보했다. B Random과 D 사진측량 Oracle은 기존 후보 배열을 그대로 재사용했고 B/C/D의 SH DC 중앙값 색, scale .04, opacity .05, identity 회전 및 0 고차 SH를 CPU에서 일치 검증했다.

24-view 입력에는 기존 6뷰와 추가 18뷰가 포함된다. 그 24장을 제외한 동일 40장을 A–E 평가 뷰로 설정했다. 따라서 이전 58-view 점수를 직접 재사용하지 않는다. D의 photographic PLY가 어떤 원본 프레임을 사용했는지는 알 수 없어 privileged diagnostic으로만 해석한다. 기존 A/B/D와 A/A 반복의 저장 렌더를 해시 검증 후 재채점한다. 새 GPU 계산은 C 세 조건과 부족했던 E 두 조건, 총 5조건으로 제한했다. 객체 407의 E 결과는 같은 24/40 분할을 확인해 기존 결과를 재사용한다. Experiment 2/NCSN 학습이나 E3는 시작하지 않았다.

현 세션 검증: runner `py_compile` 통과, CPU prep 및 세 후보/좌표/속성 감사를 통과했다. SciPy–NumPy 호환성 경고는 출력됐지만 CPU 최근접 이웃 계산은 완료됐다. GPU PSNR/SSIM 및 최종 Gaussian 수는 pending이다. 작업 시작 지침의 `RESEARCH_FLOW.md`는 저장소에 존재하지 않았고 기존 연구 기준 문서들은 보존했다.

## 2026-11-25 · STEP 2 단일 Train 객체 NCSN 검증 완료

기존 basic_distribution의 사전 선택 객체 `104_12348_21852`(anchor 6뷰, SfM 206점, E2 deficit target 2,269점)를 유지하는 별도 실험 `co3dv2_toybus_e2_singlefit`을 완료했다. ConditionalPointScore(94,275 parameters), 기존 RGB/카메라 조건, target resampling, DSM/Adam, seed, 6,000 updates, noise schedule 및 ALD를 유지하고 학습 객체만 하나로 고정했다. 여섯 checkpoint(0/1200/2400/3600/4800/6000)를 평가했다.

CPU preflight가 통과했고 RTX A5000에서 20-update smoke, 6,000-update 학습(118.80초, peak allocated 50.41 MiB) 및 여섯 checkpoint 평가를 마쳤다. Score-learning gate는 통과(12/12 σ에서 step 0 대비 fixed-probe ε-MSE 개선, 작은 네 σ MSE 1.04383→0.84725, 단일 denoise 개선 +0.01309)했으나 독립 노이즈 generation gate는 미통과다. Step 6000 평균 거리 0.61021, P/R/F .06250/.00881/.01541은 cached Oracle .03620/.98177/.17967/.30373보다 크게 낮은 정확도/coverage다. 기존 다중 객체 NCSN 수치보다 개선됐지만 사전 기준은 실패했다. Validation/Test 및 E3는 실행하지 않았다. [보고서](runs/co3dv2_toybus_e2_singlefit/REPORT.md) · [요약](runs/co3dv2_toybus_e2_singlefit/SUMMARY.json) · [재현](runs/co3dv2_toybus_e2_singlefit/REPRODUCE.md)

## 2026-11-25 · STEP 2 단일 Train 객체 Oracle Score 진단 완료

E2의 첫 유효 Train 객체를 manifest 순서로 사전 선택해(`104_12348_21852`, SfM 206점, deficit target 2,269점) 동결 Conditional checkpoint와 target-pool Oracle mixture score를 같은 독립 초기 Noise·ALD 난수로 비교했다. 3 seeds의 생성→target 평균 거리는 Oracle 0.0362, NCSN 1.3311이었다. Oracle은 Precision 0.9818이나 Recall 0.1797로 직접 target 표본의 Recall 0.2732보다 낮아 공간 커버리지 trade-off가 남았다. NCSN은 작은 σ에서 single-denoise 개선이 거의 사라지고 score cosine도 떨어졌다. 이는 단일 Train 객체 및 target-pool 내부 평가로, joint NCSN score와 pointwise marginal Oracle 간 차이와 reference 재사용 편향이 있다. 학습·GPU·Validation/Test·E3는 실행하지 않았다. [보고서와 산출물](runs/co3dv2_toybus_e2_basic_distribution/REPORT.md) · [재현 안내](runs/co3dv2_toybus_e2_basic_distribution/REPRODUCE.md)

연구 Git 업로드용 `.gitignore`를 추가했다. 데이터·실행 바이너리·렌더·모델 파일과 배포 묶음은 제외하고, 코드와 주요 실험의 소형 보고서·정량표를 포함한다. 이 세션에서 Git 인덱스가 보이지 않아 기존 추적 또는 스테이징 파일은 사용자 터미널에서 확인한다.

Toybus 24뷰 SuperSplat 비교를 완료했다. 개발 버스 한 대의 같은 평가 40뷰에서 기본 3DGS와 보관 NCSN 후보 추가군의 전경 PSNR은 각각 22.574/22.560 dB, SSIM은 0.73758/0.73953이었다. 평가 분할과 PLY 두 개를 검증했다. [결과](runs/co3dv2_toybus_reconstruct24/per_object.csv) · [PLY](runs/co3dv2_toybus_reconstruct24/toybus-24views-supersplat.zip)

Toybus SuperSplat 비교용 24뷰 복원을 준비했다. 기존과 같은 객체에서 24/40 분할과 초기 SfM 964점을 확인했다. 기본 3DGS와 최상위 6뷰·6,000 step NCSN의 보관 후보 128개를 추가하는 군만 비교한다. 두 군의 3DGS는 동일한 24장으로 학습한다. 사용자 GPU 실행 대기다. [실행기](experiments/sfm_ncsn/co3d_toybus_reconstruct24.py)

Toybus 기본 3DGS와 6뷰·6,000 step NCSN의 평가 174시점에 대해 같은 시점의 실제 사진과 렌더를 묶었다. ZIP을 풀고 `index.html`에서 버스와 시점을 고를 수 있다. [오프라인 비교 ZIP](artifacts/toybus-render-comparison/toybus-render-gallery.zip)

Toybus 렌더 비교 페이지의 GitHub Pages용 묶음을 준비했다. 같은 평가 시점의 참조 사진·기본 3DGS·6뷰 6,000 step 렌더와 `.nojekyll`이 들어 있다. 외부 배포는 사용자가 GitHub 저장소에 올리는 단계가 남았다. [게시용 ZIP](artifacts/toybus-render-comparison/toybus-github-pages.zip)

## Toybus 6·12·24뷰 GPU 학습량 비교 완료

체크포인트 12개와 GPU 렌더 96조건을 검증했다. 모든 군은 개발 객체 3대의 같은 6뷰로 복원했다. 6뷰·6,000 step의 전경 PSNR은 17.394 dB, 기본 대비 +0.569 dB(2/3 객체), 복셀 대비 +0.079 dB, 이동 길이 일치 무작위 대비 +0.283 dB였다. 복셀 대비 최고는 24뷰·3,600 step의 +0.543 dB였다. 독립 평가 객체의 성능은 미측정이다. [결과](runs/co3dv2_toybus_view_sweep/REPORT.md) · [ChatGPT 전달용 요약](CHATGPT_RESEARCH_SUMMARY.md)

3,600 step 재개 과정에서 수정한 카메라 로더는 사용자 GPU의 3,600/6,000 step 평가에서 정상 동작했다. [분할 검증](runs/co3dv2_toybus_view_sweep/render_resume_preflight.log)

## 이전 준비 기록 · Toybus 6·12·24뷰 GPU 비교

같은 105개 시퀀스에서 세 모델을 GPU로 처음부터 학습하는 실행기를 구성했다. 각 모델의 1,200/2,400/3,600/6,000 step 상태 저장, 동일 개발 6뷰 진단 및 58뷰 렌더 평가를 지원한다. CLI와 기존 학습 입력을 확인했다. [실행기](experiments/sfm_ncsn/co3d_toybus_view_sweep.py)

## 2026-11-24 · Toybus 6·12·24뷰의 1,200 step CPU 비교 완료

세 뷰 조건의 공통 소스 105개(기존 15, 추가 90)를 사용했다. 개발 객체의 미관측 참조 커버리지는 학습 6/12/24뷰에서 5.898/5.912/5.955%였고, 노이즈 예측 차이는 작았다. 동일 600회 GPU 체크포인트로 분기할 24조건의 입력을 검증했다. GPU 실행은 대기다. [결과](runs/co3dv2_toybus_nested_views_1200/REPORT.md)

## 2026-11-24 · Toybus 확대 후보 감사 완료

추가 188개 가운데 91개가 6뷰와 참조점 기준을 통과했다. 기존 15개와 합친 106개는 중첩 6·12·24뷰 학습의 입력 후보이며, 세 뷰 수의 공통 세트를 구성 중이다. [감사 결과](runs/co3dv2_toybus_training_expansion_audit/REPORT.md) · [뷰 비교 프로토콜](runs/co3dv2_toybus_nested_views_1200/REPRODUCE.md)

## 2026-11-24 · Toybus 연장 학습 GPU 완료

기존 E1 600회에서 분기한 GPU 15조건과 샘플 재채점 45쌍을 확인했다. 6,000회는 1,200회보다 세 객체 모두 PSNR이 낮았으며 평균 −0.145 dB였다. 동일 이동량 무작위보다 평균 +0.071 dB 및 +0.00666 SSIM이었다. [상세 결과](runs/co3dv2_toybus_score_continuation/REPORT.md) · [GPU 감사](runs/co3dv2_toybus_score_continuation/gpu/completion_audit.json)

## 2026-11-24 · Toybus 조건부 NCSN 연장 학습 완료

기존 1,200회 CPU 학습을 가중치와 기록 손실까지 정확히 재현해 Adam·난수 상태를 이어 사용했다. 3,000/6,000/12,000회 체크포인트를 저장하고 개발 객체 3개에서 조건 대조 및 배치를 확인했다. 장기 학습에서 개발 MSE가 증가했다. 개발 기하·조건 지표 기준 연장 후보 6,000회를 고르고 기존 E1의 600회 상태를 복원하는 GPU 15조건을 준비했다. 사용자 GPU 실행 대기다. [결과 및 재현](runs/co3dv2_toybus_score_continuation/REPORT.md)

## 2026-11-24 · Toybus 기존 1,200-step 모델 진단

3개 개발 객체에서 큰 노이즈의 MSE 개선을 측정했다. 미관측 참조점의 σ=.12는 1.00916→.97895였다. 올바른 SfM과 다른 객체 SfM을 비교하면 후보 recall/precision 차이는 +0.007/+0.217%p였다. 학습량 확대 비교는 미실행이다. [진단 보고서](runs/co3dv2_toybus_followup_123/E1_score_audit/REPORT.md)

같은 날 후속 1번 GPU 12조건을 모두 확인했다. N−V 평균 +0.303 dB, N−D −0.026 dB이며 N−D SSIM은 +0.00502였다. 2·3번은 보류 상태다. [실험 보고서](runs/co3dv2_toybus_followup_123/REPORT.md)

## 2026-11-24 · Toybus 개선 1번 CPU 확인, GPU 렌더 대기

원래 복셀 위에서 V/N/D의 후보 seed 0·1·2를 비교했다. N−V의 미관측 참조 recall/추가점 precision은 +0.100/+1.563%p, N−D는 +0.136/+0.521%p였다. 저장 좌표로 기하 지표와 길이 일치를 재확인했다. 사용자가 GPU에서 seed 0의 12개 렌더 조건을 실행한 뒤 N−V/N−D를 확인한다. 2·3번은 보류 상태다. [결과 및 실행 명령](runs/co3dv2_toybus_followup_123/REPORT.md)

ChatGPT 전달용 [연구 요약](CHATGPT_RESEARCH_SUMMARY.md) 상단에 최신 Toybus GPU 검증 및 Kitchen·Bonsai 완료 결과를 반영했다.

## 2026-11-24 · CO3Dv2 toybus coverage/NCSN 렌더 완료

RTX A5000 15조건(3개 개발 객체 × A/V/C/N/D, seed 0)을 완료하고 완료 포인터·카메라 분할·58개 뷰·최종 PLY/렌더를 확인했다. 독립 재채점 45쌍은 저장 PSNR/SSIM과 정확히 일치했다. 객체 균등 평균 NCSN−coverage voxel −0.039 dB, NCSN−기존 voxel −0.116 dB, NCSN−동일 길이 random −0.207 dB. 기하 참조에서 N은 원래 voxel보다 낮았고 coverage voxel보다 소폭 높았다. 현재 파일럿은 NCSN 렌더 이득을 뒷받침하지 않는다. [결과](runs/co3dv2_toybus_shape_score_gpu_20261124/REPORT.md) · [감사](runs/co3dv2_toybus_shape_score_gpu_20261124/completion_audit.json)



## 2026-11-23 · 최종 통제 실험 GPU 검증 및 보고 완료

FNVAL-20261123의 E1 두 모델, E2/E3 각 24개 조건을 모두 완료했다. 통합 결과는 보관 32행과 신규 48행이다. Kitchen 단일 모델은 이동량 일치 Random 대비 +0.608 ± 0.218 dB로 사전 기준을 통과했다. 다중 모델은 +0.142 ± 0.124 dB로 평균 +0.15 dB 기준에 미달했다. 두 모델 모두 초기 8뷰의 평균 렌더링 손실은 증가했다. Bonsai 831점 조건의 8/32/128/255뷰 보정 효과는 +0.281/−0.034/−0.053/+0.062 dB였다. 계획된 신규 실험은 모두 종료했다. [최종 보고서](runs/final_ncsn_validation_20261123/FINAL_REPORT.md) · [정량표](runs/final_ncsn_validation_20261123/FINAL_RESULTS.csv) · [완료 로그](runs/final_ncsn_validation_20261123/audit/gpu_m1wqbbc3/completion.json)


## 2026-11-23 · 최종 통제 실험 CPU 완료, 사용자 GPU 실행 대기

FNVAL-20261123의 CPU 준비와 보관 32행 감사, 두 Kitchen NCSN 체크포인트 및 6개 matched 초기화, Bonsai 831점 고정 중첩 분할을 검증했다. 보관 seed 0의 Kitchen on/off와 Bonsai seed 0·1·2의 B 좌표를 행별로 재현했다. Kitchen 6개 대조의 길이 최대 오차는 1.52×10⁻⁶ 월드 단위였다. 세 실험의 집계와 그림 생성은 별도의 합성 입력으로 검사했다.

새 CUDA 결과는 E1 0/2 모델, E2 0/24 학습, E3 0/24 학습이다. 이 셸의 `nvidia-smi` 통신 실패와 torch CUDA false를 확인했다. 사용자가 GPU 터미널에서 `experiments/sfm_ncsn/final_validation.py gpu`를 실행하면 E1→E2→E3 순으로 진행된다. 완료 후 저장된 결과와 실패 로그를 확인한다. 보관 결과·성공 및 실패 렌더를 포함한 논문 형식 보고서는 신규 GPU 측정 상태를 명시한다. [GPU 실행과 재시작](runs/final_ncsn_validation_20261123/REPRODUCE.md) · [보고서](runs/final_ncsn_validation_20261123/FINAL_REPORT.md) · [감사](runs/final_ncsn_validation_20261123/audit/REPORT.md)

## 최종 세 실험 · RTX A5000 검증 완료

Bonsai 고정-scale 255-view에서 원본은 25.9140 dB / 0.85847, λ=.025/.05/.10/.25는 각각 25.8512/25.8766/25.7539/25.5710 dB였다. 약한 강도에서 손실이 작아졌고 B는 어느 강도에서도 원본을 넘지 못했다. 기존 재계산-scale λ=.25의 24.8688 dB는 역사적 대조다.

Kitchen 8뷰→35뷰 seed 0에서 원본/Bonsai Score-on/Score-off는 16.3505/16.6111/16.5482 dB였다. Score-on 이득은 원본 대비 +0.261 dB, Score-off 대비 +0.063 dB였고 원본 대비 뷰별 ΔPSNR 중앙값은 −0.064 dB였다. Kitchen dense teacher와 추가 학습 RGB는 쓰지 않았고 전체 장면 등록 pose는 사용했다. 다중 장면 Score-on/동일 조건 Score-off/예산 일치 Bonsai 단독은 16.6973/16.8780/16.7838 dB였다. 다중 장면 score가 두 대조군을 능가한다는 증거는 없다. Kitchen 추가 seed, 다른 대상 장면, 독립 기하 GT 및 LPIPS는 미검증이다. [기말 통합 분석](docs/FINAL_NCSN_SUITE.md) · [통합 실행](runs/ncsn-final-summary-g6onwhjq/REPORT.md)

## 최종 세 실험 · 통제 조건과 CPU 검증

보관 255-view λ=0의 원본 25.9140 dB / 0.85847은 재사용한다. 보관 λ=0.25의 24.8688 dB / 0.81628은 보정 후 이웃 거리로 scale을 다시 계산했으므로 역사적 대조로 둔다. 새 sweep은 같은 SfM 점 및 RGB에서 초기 속성을 계산한 뒤 XYZ만 교체한다. CPU의 λ=.025/.05/.10/.25 평균 이동은 각각 약 0.0243/0.0486/0.0972/0.2431 월드 단위다.

Kitchen에서 8-view SIFT 875점을 만들었고 35개 평가 뷰를 고정했다. 보관 전체 장면 카메라 pose를 사용하고 Kitchen의 전체 COLMAP 점군·Dense Teacher 및 추가 학습 RGB는 배제한다. Bonsai 전이의 score-on/off를 CPU에서 준비했다. 다중 장면 실험은 Bonsai·Counter·Room의 8-view 입력으로 정의한 프레임과 균형 DSM 스모크를 검증했다. 실제 공급원 Counter·Room teacher 학습 및 Kitchen GPU 지표는 새 실행에서 확인한다. [CPU 통합표](runs/ncsn-final-summary-5fc9e5n_/REPORT.md) · [GPU 명령](experiments/sfm_ncsn/README.md#최종-세-실험-실행)

## 장면 간 NCSN 보정 일반화 가설 · 설계 보류

장면 간 일반화는 별도 가설로 보류했다. Bonsai→Kitchen 파일럿과 1개·3개 소스 장면을 비교하는 본 검증, 대상 8뷰 기반 좌표 정규화 및 대상 dense teacher 배제 조건을 기록했다. [검증 설계](docs/RESEARCH_LOG.md#장면-간-ncsn-보정-일반화-가설--설계-보류)

## Bonsai 255-view SfM + NCSN · GPU 비교 준비

A와 B는 원본 SfM 206,613점 및 RGB를 공유하고 B만 λ=0.25로 XYZ를 보정한다. 두 군은 같은 255뷰를 1,000회 최적화한다. C는 보관된 동일 255뷰 1,000회 체크포인트의 Gaussian과 optimizer를 복원한 뒤 1,000회 더 학습한다. CPU에서 255/37 분할, 두 PLY와 보관 체크포인트를 검증했다. 보정된 점은 129,422개였다. 현재 셸의 CUDA 미검출로 GPU 결과는 미측정이다. [CPU 준비](runs/bonsai-sfm-ncsn-dense-7ny1ejz2/results.json) · [실행 안내](experiments/sfm_ncsn/README.md#bonsai-255-view-품질-검증)

## 2026-11-23 · 동일 teacher ablation GPU 검증 완료

Bonsai 8/37뷰, 1,000회, 동일 SfM 831점·RGB에서 A~E의 seed 0·1·2를 모두 완료했다. B의 3-seed 평균은 15.306 dB / 0.46963으로 모든 seed에서 PSNR·SSIM이 가장 높았다. 평균 짝지은 ΔPSNR ± 표본 SD는 B−A +0.854 ± 0.408, B−C +0.432 ± 0.339, B−D +0.766 ± 0.544, B−E +0.430 ± 0.235 dB다. C도 A보다 평균 +0.422 dB였고, B−C의 새 seed 0 차이는 +0.041 dB로 보관 +1.247 dB보다 작았다. B는 37뷰 중 36뷰에서 최소 한 seed에, 15뷰에서 세 seed 모두 A를 앞섰다. [최종 보고서](runs/bonsai-teacher-ablation-p9xduab4/REPORT.md) · [seed 통계](runs/bonsai-teacher-ablation-p9xduab4/seed_statistics.csv)

평균 학습 벽시계 시간은 A/B 18.71/19.07초, B의 좌표 보정은 0.10초였다. A와 B 모두 세 seed의 첫 14 dB 스냅샷은 250회다. D/E의 평균 이동은 약 0.074로 B의 0.185와 차이가 있다. D/E의 보정 시간에는 38.93초의 teacher PLY 로드·검색 준비가 포함된다. 모든 군은 전체 장면 COLMAP 포즈를 공유하고, teacher는 동일 Bonsai의 추가 RGB 247장을 사용했다. 실제 표면 오차, 다른 장면 일반화 및 준비 비용을 포함한 속도 우위는 미검증이다.

## 2026-11-23 · 동일 teacher 기반 최종 ablation 준비

보관 A/B/C 최종 렌더 111쌍을 재채점해 보고값을 재현했다. 동일 SfM 시작 831점·RGB와 포즈, 평가 원본 픽셀, 학습 명령 및 optimizer를 확인했다. D는 전체 teacher의 최근접점, E는 최근접 8점 평균으로 이동한다. B의 행별 이동량을 목표로 하고 최대 0.95 보간으로 제한했다. seed 0 평균 이동은 B/D/E 0.1875/0.0749/0.0740 월드 단위였다. D/E 이동량이 B와 다른 행은 각각 300/307개로, 이후 렌더 차이를 좌표 방향 단독 효과로 해석할 수 없다.

seed 0·1·2의 A~E CPU 초기화를 완료했다. 이번 셸에 CUDA 장치가 없어 새 3DGS 렌더 결과는 미측정이다. GPU 실행은 새 경로에서 seed 0의 A~E부터 순차 실행한다. [CPU 및 보관 감사 보고서](runs/bonsai-teacher-ablation-fbigss7q/REPORT.md) · [GPU 실행 안내](experiments/sfm_ncsn/README.md#최종-teacher-ablation-및-seed-반복)

## 2026-11-23 · SfM + NCSN 초기 위치 보정

Bonsai 동일 831점 비교에서 λ=0.25의 B는 A보다 +0.920 dB, C보다 +1.247 dB였다. GPU seed 0의 다섯 군을 완료했다. 다음 비교는 같은 255-view teacher 점군을 직접 활용한 위치 보정과 seed 반복이다. [실행 안내](experiments/sfm_ncsn/README.md) · [결과와 해석](experiments/sfm_ncsn/SEED0_REPORT.md)

## 2026-11-23 · Bonsai Gradient Agreement GPU 검증 완료

`bonsai-prior-schedule-qwb20xh5/gpu-1iz34_aq`에서 r=1·r=2 각각 G0~G3의 1,000-iteration RTX A5000 실행을 완료했다. 원래 Prior(G1) 대비 Hard/Soft의 평균 ΔPSNR은 r=1 +0.765/+0.378 dB, r=2 −0.235/−0.347 dB였다. r=2 DSCF5653은 G1 13.117 dB에서 Hard 5.790, Soft 7.390 dB로 하락했다. r=1의 새 G1–G0 차이는 −0.332 dB로 보관 A1–A0의 +0.518 dB와 부호가 달랐다. 원인과 seed 간 일반화는 미검증이다. [결과와 해석](docs/GRADIENT_AGREEMENT.md) · [GPU 결과](runs/bonsai-prior-schedule-qwb20xh5/gpu-1iz34_aq/comparison.json)

## 2026-11-23 · 최종 RTX A5000 검증 완료

자연 초기화 및 831점 통제의 Known-pose Sparse 비교와 r=1/r=2의 A0~A3 1,000-iteration 비교를 완료했다. B0 PSNR은 자연 14.912 dB, 통제 14.865 dB로 각 NCSN보다 높았다. A1은 A0 대비 r=1 +0.518 dB, r=2 +0.106 dB로 이번 seed에서 평균 PSNR이 가장 높았다. r=2 A3는 DSCF5653을 6.839→12.943 dB로 회복했으나 전체 평균은 −0.071 dB였다. 첫 실제 topology 변화는 전 조건에서 iteration 600에 관측됐다. seed 1·2, 색상 통제 및 독립 기하 GT는 미실행이다. [최종 보고서](docs/FINAL_BONSAI_VALIDATION.md) · [GPU 산출물 출처](runs/bonsai-final-report-szyjfok3/sources.json)

## 2026-11-23 · Bonsai 위치 Prior 적용 시점 Ablation

- 보관 Guided는 r=1·r=2 모두 10~500에서 10 iteration 간격으로 50회 적용했다. 첫 density 호출은 600이며 적용 구간 내 clone·split·prune은 없었다. 최초 실제 행 변화의 정확한 iteration은 보관 로그로 확인할 수 없다. [감사와 결과표](docs/PRIOR_SCHEDULE.md)
- 기본 A0~A3 총 8군을 같은 r의 고정 PLY·Ray·checkpoint로 준비했다. A3는 590까지 59회로 기존 50회와 별개다. CPU 대리 손실·스케줄과 보관 평가 재채점이 통과했다. [실행 계획](runs/bonsai-prior-schedule-07avgr4m/plan.json) · [CPU 스모크](runs/NCSN-refinement-smoke-i_dvaz6k/results.json)
- 현재 셸에서 CUDA를 감지하지 못해 새 렌더 학습은 시작하지 않았다. GPU에서 30-step r=2 스모크 후 seed 0의 1,000-step 파일럿을 실행하고, 대표 조건만 seed 1·2로 반복한다. A4는 Ray 행 계승 확인 전까지 보류하고 λ 비교는 timing 이득 및 validation 평가가 가능해진 뒤 수행한다. [GPU 실행과 분석](README.md#ncsn-위치-prior-적용-시점-ablation)


## 현재 상태 · 2026-11-22

- 기존 37뷰 평가 렌더의 카메라 매핑, PSNR, 오차 지도를 확인했다. Guided r=2 최악 하락은 DSCF5653의 −5.182 dB였고 픽셀의 96.0%에서 절대 오차가 증가했다. [요약](runs/bonsai-guided-analysis-7s0aeyc5/summary.json) · [최악 뷰](runs/bonsai-guided-analysis-7s0aeyc5/worst/comparison.png)
- 8장 전용 Known-pose SIFT로 B0 대안 831점을 준비했다. B1과 NCSN의 원래 4,096점 및 831점 대응 설정을 검증했다. COLMAP 바이너리 부재로 Train-only SfM은 시작되지 않았다. [준비 설정](runs/bonsai-sparse-colmap-v0a4qti7/config.json) · [실패 기록](runs/bonsai-sparse-colmap-iflcpnt5/failure.json)
- CUDA가 보이는 터미널에서 30 iteration r=2 계측 스모크를 먼저 실행한다. 이어서 B0 1,000 iteration 자연·점 수 통제 대조 및 r=1/r=2 1,000 iteration 계측을 실행한다. CPU 스모크는 통과했다. GPU 계측, 다중 seed, 독립 GT 기하, 12·24뷰는 미실행이다. [실행 방법](README.md#rendering-guided-실패-분석) · [CPU 스모크](runs/NCSN-refinement-smoke-pjsn8j9b/results.json)

## 현재 상태 · 2026-11-21

**Bonsai 8뷰 Score-off·Adaptive 및 Teacher 출처 대조의 RTX A5000 실행을 완료했다.** 13개 군의 최종 체크포인트·PLY와 37뷰 평가 파일 및 지표를 검증했다. [Score-off·Adaptive 결과](runs/bonsai-refinement-073tmril/gpu-d09i4u9i/comparison.json) · [Teacher 출처 결과](runs/bonsai-teacher-source-8xee2abd/gpu-9eu9cluu/comparison.json)

- 세 NCSN의 Score-on은 대응 Score-off 대비 평균 PSNR·SSIM이 높았다. Adaptive의 렌더링 차이는 작아 여러 seed에서 재확인이 필요하다.
- Known-pose 8장 타깃 두 군은 B1 대비 향상됐다. 같은 비율에서 dense 타깃은 sparse 타깃보다 평균 PSNR·SSIM이 높았다.
- Rendering-guided GPU 파일럿을 완료했다. 동일 초기점의 prior-off 대비 r=1은 +0.309 dB, r=2는 −0.282 dB였다. Sparse COLMAP 기준선, 다중 seed, density control 비활성 대조, 12·24뷰와 독립 GT 기하 평가가 남아 있다. [Guided 결과](runs/bonsai-render-guided-g0fu_7ct/gpu-t6m7vbte/comparison.json) [최신 연구 요약](CHATGPT_RESEARCH_SUMMARY.md) · [실험 기록](docs/EXPERIMENT_LOG.md#2026-11-21--8뷰-rtx-a5000-렌더링-결과)

## 상태 요약 · 2026-11-20

**RTX A5000 실험 환경, 합성 3DGS 검증, 실제 장면 데이터 준비까지 완료했다. Mip-NeRF 360 `bonsai` 단축 B0의 GPU 학습과 평가 렌더 저장까지 완료했다.**

| 단계 | 상태 | 확인한 내용 |
| --- | --- | --- |
| 연구 명세 및 기록 체계 | 완료 | 명세서를 기준으로 작업 지침, 연구·실험·이슈 기록을 유지한다. |
| GPU와 Python | 완료 | 사용자 터미널의 RTX A5000에서 PyTorch 2.14.0+cu130 순전파·역전파 통과. 사전 설치 NumPy 1.21.5는 프로세스 단위로 선택한다. |
| 공식 3DGS 의존성 | 완료 | 고정 버전의 공식 소스, rasterizer 렌더링·역전파, simple-knn 거리, PLY 입출력을 검증했다. |
| 합성 스모크 테스트 | 완료 | 64×64, 학습 7뷰·평가 2뷰, seed 0, 20 iterations. 초기·최종 49점, PSNR 17.52996 dB, SSIM 0.698857. checkpoint와 두 렌더를 확인했다. |
| 실제 장면 데이터 | 완료 | `data/mipnerf360/bonsai`의 축소 이미지 292장과 COLMAP 카메라·점군 파일을 확보했다. 모든 이미지 이름이 COLMAP 등록과 일치했고 초기 SfM 점은 206,613개다. |
| 실제 장면 B0 | 단축 실행 완료 | `bonsai` 1,000회 학습. 37개 평가 렌더 평균 PSNR 25.77975 dB, SSIM 0.858391. |
| NCSN | 등방성 B1/E1 렌더링 비교 완료 | 네 잡음 수준에서 합성 점군 RMSE 감소. bonsai 내 좌표·RGB 대조도 완료했다. sparse-view B1/E1 렌더링을 완료했다. 8뷰 E1/E2 GPU 평가에서 r=2의 렌더링 개선은 일관되지 않았다. 255뷰 E1/E2는 초기화 산출물까지 확인했다. |

합성 스모크 수치는 실행 경로 검증에만 사용한다. LPIPS는 미측정이다. GPU 명령은 RTX A5000이 보이는 사용자 터미널에서 실행한다. Codex 셸의 NVIDIA 장치 접근 문제는 여전히 열려 있다. [합성 실행 결과](runs/B0-smoke-sfqpzqpi/results.json) · [공식 소스 매니페스트](vendor/gaussian-splatting/SOURCE_MANIFEST.json)


## 2026-11-19

- 완료한 작업으로 연구 명세 검토, 경로·기존 파일·실행 환경 점검, 연구 및 실험 기록 체계 구축이 있다.
- 현재 단계는 구현 전 준비다. 가우시안 중심 초기화와 E1/E2 비교는 설계 상태이며, Baseline 로컬 실행 환경 확인이 대기 중이다.
- 주요 진입 문서는 [명세서](NCSN_3DGS_RESEARCH_SPEC.md), [작업 지침](AGENTS.md), [실행 준비 안내](README.md)다. 구현 파일 및 학습·평가 실행 명령은 아직 없다.
- 실제 실행한 점검 명령은 `pwd`, `rg --files --hidden -g '!.git'`, `hostname`, `nvidia-smi`, `find /dev -maxdepth 1 -name 'nvidia*'`, `nvcc --version`, 기본 Python의 `importlib.util.find_spec`을 통한 모듈 탐색, `ls -1 /home/20223154/Datasets`이다.
- 마지막 정상 확인 범위는 명세서 읽기와 Python 3.10.12 및 CUDA 컴파일러 13.0.88 실행까지다. `nvidia-smi`는 통신에 실패했고 PyTorch는 기본 Python에서 찾을 수 없었다. [ISS-001 및 ISS-002](docs/ISSUES.md)
- 요청 경로 `/home/20223154/Notebooks/dlpc.4136/NCSN_3DGS_RESEARCH_SPEC`와 실제 작업에 사용한 `/home/20223154/NCSN_3DGS_RESEARCH_SPEC`는 앞선 `stat` 점검에서 같은 디렉터리로 확인했다.

## 2026-11-19 · PyTorch 및 CUDA 검증

- 사용자 노트북 터미널의 `nvidia-smi`는 정상 동작했다. RTX A5000 1장(24,564 MiB), 드라이버 615.71.09, CUDA UMD 13.4, `nvcc` 13.0.88이 확인됐다. 동일 호스트 이름의 Codex 셸에서 별도로 실행한 `nvidia-smi -L`은 드라이버 통신에 실패했다. `/dev/nvidiactl`, `/dev/nvidia0`, `/dev/nvidia-uvm`은 이 셸에서 보이지 않았다.
- Codex 셸에서 `zsh -f -c` 안에 `source /etc/profile.d/python.sh`, `pyenv pytorch-2.14.0-cuda13.0-py3.10`을 실행해 Python 환경을 활성화하고 torch를 import했다. Python 3.10.12, PyTorch 2.14.0+cu130 및 빌드 CUDA 13.0까지 확인했다.
- 프로젝트 내 [점검 스크립트](scripts/check_torch_cuda.py)를 `/usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/python -I -B -u scripts/check_torch_cuda.py`로 실행했다. 종료 코드는 1이며, CUDA 0개로 텐서 생성에 실패했다. NumPy 2.2.6에서 배열 변환 실패도 확인했다. 시작 시 `_distutils_hack` 누락 경고가 있었으나 torch import는 완료됐다.
- 외부 데이터셋 디렉터리를 탐색하거나 의존성을 설치하지 않았다. B0 학습과 렌더링은 환경 검증을 기다리고 있다. [환경 점검 기록](docs/EXPERIMENT_LOG.md#env-001--pytorch-cuda-점검) · [이슈 기록](docs/ISSUES.md)

## 2026-11-19 · Codex GPU 장치 접근 진단

Codex 셸의 `/dev`는 별도 tmpfs 마운트다. `/proc/driver/nvidia/version`에서 커널 드라이버 615.71.09를 읽었으며, `/dev/nvidiactl`, `/dev/nvidia0`, `/dev/nvidia-uvm`을 읽기 전용으로 열면 모두 ENOENT가 반환됐다. `nvidia-smi -L`은 실패했다. 직접 확인한 차단 지점은 Codex에서 보이는 장치 노드의 부재이며, 어느 격리 계층에서 장치 노드를 제외했는지는 미확인이다. 이 세션은 샌드박스 외부 실행 승인을 지원하지 않는다.

기존 Python, CUDA 및 패키지는 변경하지 않았다. 사용자 터미널의 CUDA 연산과 B0는 검증 대기 중이다.

## 2026-11-19 · 사용자 터미널 CUDA 연산 통과

- 사용자가 같은 프로젝트의 점검 스크립트를 실행했다. PyTorch 2.14.0+cu130, CUDA 장치 1개(RTX A5000), 순전파 14.0, 역전파 [2.0, 4.0, 6.0]을 확인했다. NumPy 2.2.6의 배열 변환은 실패했으며 시작 시 `_distutils_hack` 누락 경고도 재현됐다.
- 사용자 터미널과 Codex 셸의 마운트 네임스페이스는 각각 `mnt:[4026535501]`, `mnt:[4026536182]`였다. 사용자 터미널에는 `/dev/nvidiactl`과 `/dev/nvidia-uvm`이 있었고 두 셸 모두 `/dev/nvidia0`는 없었다. 사용자 터미널에서 CUDA 연산은 통과했다. 도구가 표시하는 논리 장치 `cuda:0`만으로 장치 노드 이름을 추정할 수 없다.
- 현재 상태는 사용자 터미널 CUDA 통과, Codex GPU 접근 미해결, NumPy 변환 실패 재현이다. B0와 rasterizer는 미실행 상태다. [실행 기록](docs/EXPERIMENT_LOG.md#env-002--사용자-터미널-pytorch-cuda-점검)


## 2026-11-19 · 기존 NumPy로 배열 호환성 확인

- 사전 설치 환경의 패키지 메타데이터에 NumPy 1.21.5와 2.2.6이 모두 보였다. PyTorch 환경의 Python을 `-I -B -u`로 실행하고, 1.21.5의 설치 경로를 import 동안만 우선해 `torch.from_numpy(...).numpy().sum().item()` 결과 6.0을 확인했다.
- 다음 실행은 GPU가 보이는 사용자 터미널에서 같은 프로세스에 NumPy 1.21.5를 먼저 로드한 뒤 `scripts/check_torch_cuda.py`로 CUDA와 NumPy를 통합 검증하는 것이다. 시스템 설정이나 설치에는 변경이 없다.
- 공식 3DGS의 `train.py`, `render.py`, `metrics.py` 실행 경로를 확인했다. B0를 실제 실행하려면 프로젝트 내 원본 코드 및 CUDA 확장과 작은 COLMAP 장면이 필요하다. CUDA 13.0에서 확장의 호환성은 미검증이다.

## 2026-11-19 · 통합 점검 및 B0 준비

- 사용자 터미널에서 PyTorch CUDA 순전파·역전파와 NumPy 1.21.5 왕복이 모두 통과했다(ENV-004). 설치나 설정 변경은 없었다.
- Codex 셸에서 `scripts/check_cuda_compiler.cu`를 `nvcc -arch=sm_86`으로 빌드했다. 실행은 GPU 장치 부재로 실패했다(ENV-005). GPU 터미널에서 실행 시 기대값은 42다.
- 공식 3DGS 소스와 CUDA 확장이 프로젝트에 없다. Codex 셸의 GitHub 소스 접근은 프록시 이름 해석 오류로 실패했다. [ISS-006](docs/ISSUES.md#iss-006--공식-3dgs-확장-미확보)

## 2026-11-19 · 사용자 터미널 컴파일러 검증

- 사용자 터미널에서 CUDA 커널이 42를 반환했고 GitHub codeload의 HTTP 200을 확인했다(ENV-006).
- [소스 확보 스크립트](scripts/fetch_3dgs_sources.py)를 작성했다. 공식 3DGS 및 필요한 하위 모듈의 커밋을 조회해 아카이브를 받고, 버전과 SHA-256을 `vendor/gaussian-splatting/SOURCE_MANIFEST.json`에 기록한다. 로컬 fixture에서 압축 해제와 경로 이탈 거부를 확인했다. Codex 셸 다운로드는 프록시 이름 해석 오류로 실행되지 않았다.

## 2026-11-19 · 공식 rasterizer 빌드 완료

- 공식 3DGS와 의존 소스 4개를 확보했다. [소스 매니페스트](vendor/gaussian-splatting/SOURCE_MANIFEST.json)
- [빌드 스크립트](scripts/build_3dgs_rasterizer.sh)로 CUDA 13.0.88과 PyTorch 2.14.0+cu130 대상 확장을 프로젝트에 빌드했다. ccache 비활성화 및 `--pre-include cstdint`로 오류를 처리했다. 로그는 `build/3dgs/rasterizer/build-cuda13.log`에 있다.
- [GPU 검사](scripts/check_3dgs_rasterizer.py)는 Codex에서 확장 import까지 진행했고 CUDA 텐서 생성에서 중단됐다. RTX A5000에서 검사 결과는 대기 중이다. B0 학습은 미실행이다.

## 2026-11-19 · RTX A5000 rasterizer 및 simple-knn 빌드

- RTX A5000에서 rasterizer 순전파·역전파를 확인했다. 반경 6, 이미지 합계 18.556015014648438, 불투명도 gradient 23.195030212402344였다(ENV-008).
- simple-knn을 프로젝트 `build/3dgs/simple-knn`에 빌드하고 `distCUDA2`를 import했다(ENV-009). GPU 거리 계산은 미실행이다.
- [의존성 검사](scripts/check_3dgs_dependencies.py)는 PLY 왕복과 CUDA 최근접 이웃 거리 계산을 확인한다. `plyfile` 1.0.3 wheel 다운로드는 Codex 프록시 오류로 차단됐다. B0 학습은 미실행이다.

## 2026-11-19 · B0 합성 장면 준비 완료

- ENV-010에서 PLY 왕복 및 RTX A5000 simple-knn CUDA 거리를 확인했다.
- [B0 smoke 러너](scripts/run_b0_smoke.py)를 작성했다. 공식 로더에서 49점, 7학습/2평가 뷰를 검증했다. CPU 테스트 입력으로 PLY 검사와 PSNR·SSIM 요약을 검증했다. 합성 점은 프로그램으로 제공하며 SfM을 실행한 결과는 아니다.
- 마지막 정상 실행은 Codex의 준비 모드 및 사용자 GPU의 기존 의존성 검사다. B0 훈련과 실제 held-out 평가는 아직 대기 중이다.

## 2026-11-19 · 첫 GPU B0 실행 실패 및 카메라 초기화 수정

- 사용자 실행 `runs/B0-smoke-yjlhc7wu`에서 카메라 및 점군 로드는 성공했다. 학습 카메라 초기화 중 CUDA 역행렬이 `libmagma.so.2`를 찾지 못해 첫 iteration 전에 중단됐다.
- `vendor/gaussian-splatting/scene/cameras.py`의 `Camera`에서 동일한 float32 world-view 행렬을 CPU에서 역변환한 뒤 중심을 GPU로 옮기도록 변경했다. 렌더링에 쓰는 world-view 및 투영은 GPU에 둔다. 기존 환경에 패키지를 추가하지 않았다. 재실행 config에 카메라 소스 해시를 기록한다.
- CPU에서 CUDA 전송만 모의 처리한 카메라 생성 테스트를 실행했다. 회전, 이동, 오프셋, 스케일을 적용한 중심이 기존 역행렬 식 및 독립적인 기하 계산과 일치했다. RTX A5000 재실행, 체크포인트, 최종 PLY와 지표 검증은 대기 중이다.

## 2026-11-19 · 첫 B0 GPU 스모크 통과

- 마지막 정상 실행은 RTX A5000의 `python -I -B -u scripts/run_b0_smoke.py`다. `runs/B0-smoke-sfqpzqpi`에서 20 iterations, checkpoint·PLY 및 두 평가 뷰를 확인했다. 가우시안은 49개에서 49개, 저장 렌더 평가 PSNR 17.52996 dB 및 SSIM 0.698857이었다. [결과](runs/B0-smoke-sfqpzqpi/results.json)
- MAGMA 카메라 초기화 문제는 해결됐고 실패 실행은 보존했다. `_distutils_hack` 시작 경고는 계속 표시되지만 실행은 완료됐다.

## 2026-11-19 · bonsai B0 단축 실행 준비

- [실행 스크립트](scripts/run_b0_bonsai.py)의 `--prepare-only`를 실행했다. 공식 로더에서 학습 255뷰와 평가 37뷰, 초기 206,613점을 확인했다. run별 COLMAP 입력 해시와 정확한 뷰 목록이 저장됐다. [준비 설정](runs/B0-bonsai-pilot-9mw9pxve/config.json)
- 변경 사항은 1,000회 pilot 러너와 공통 지표 함수의 반복 수 및 평가 뷰 수 인자다. 원본 데이터에는 쓰지 않았다. GPU 실행은 Codex에서 장치가 보이지 않아 미실행 상태다.

## 2026-11-19 · bonsai 단축 B0 완료

- 마지막 정상 실행은 사용자 GPU 터미널에서 `python -I -B -u scripts/run_b0_bonsai.py`다. checkpoint, PLY, 렌더·원본 37쌍 및 요약 JSON을 확인했다. 초기 206,613점, 최종 326,050점, 학습 45.698초였다. [실행 결과](runs/B0-bonsai-pilot-nk7zmog6/results.json)

## 2026-11-19 · 등방성 r=1 toy 검사

- NumPy에서 σ=0.1 예시로 잡음과 DSM의 r=1 동등성을 확인했다(TOY-ISO-001). 모델 학습은 아직 없다. [실험 기록](docs/EXPERIMENT_LOG.md)

## 2026-11-19 · 등방성 toy 학습 통과

- CPU에서 `python -I -B -u scripts/run_ncsn_isotropic_toy.py` 실행. 합성 학습 점 4,096개, 검증 점 16,384개, 네 σ, 3,000 steps. 독립 표본 좌표 RMSE가 네 σ에서 모두 감소했다. 체크포인트 재로드로 모든 평가 지표를 재현했다. [결과](runs/NCSN-iso-toy-oks1pa8_/results.json)

## 2026-11-19 · bonsai 카메라 기하 검증

- [기하 모듈](ncsn/geometry.py)을 추가했다. `python -B -u scripts/check_bonsai_geometry.py` 실행이 통과했다. 실제 관측 1,024개에서 재투영 중앙값 0.198픽셀, 95백분위 0.606픽셀, ray 최대 오차 4.48e-16이었다. 합성 경계·깊이 mask도 확인했다. [결과](runs/geometry-bonsai-1da9n94q/results.json)

## 2026-11-19 · bonsai 이미지 조건 등방성 pilot 완료

- PyTorch CPU에서 `python -I -B -u scripts/run_ncsn_bonsai_pilot.py`를 실행했다. 공식 B0 PLY의 별도 중심 2,048점에서 비교했다. 투영 RGB 조건의 좌표 전용 대비 RMSE 감소율은 작은 σ에서 +0.19%, +0.17%, 큰 σ에서 −0.45%, −1.45%였다. 두 모델은 모두 noisy 입력 대비 개선됐다. [결과](runs/NCSN-iso-bonsai-9ptcvz6h/results.json)
- [이미지 특징 모듈](ncsn/image_features.py)은 COLMAP pixel center, bilinear interpolation, 집계와 무효 입력 처리를 작은 배열에서 검사했다. 이미지 조건 pilot의 checkpoint 2개와 비중첩 점 ID를 확인했다.

## 연구 진행 요약 및 다음 실험

- **실제 장면 B0 완료.** 원본 3DGS를 `bonsai` 학습 뷰 255장과 1,000회 최적화로 실행했다. 평가 뷰 37장 평균 PSNR 25.78 dB, SSIM 0.8584다. [B0 결과](runs/B0-bonsai-pilot-nk7zmog6/results.json)
- **등방성 좌표 복원 검증 완료.** 합성 Gaussian에서 네 표준편차 모두 보정 RMSE가 감소했다. 실제 `bonsai` teacher 점군에 합성 교란을 가한 pilot에서 좌표 전용 모델은 입력보다 약 2.2~26.0% 낮은 RMSE를 보였다. 투영 RGB 추가 효과는 좌표 전용 대비 +0.19%에서 −1.45%로 일관되지 않았다. [합성 결과](runs/NCSN-iso-toy-oks1pa8_/results.json) · [실제 점군 결과](runs/NCSN-iso-bonsai-9ptcvz6h/results.json)
- **실제 연결 전.** 기존 NCSN 실험의 입력은 교란한 teacher 중심이었다. NCSN으로 새 초기 점군을 생성해 3DGS를 학습한 결과는 아직 없다. 실제 관측에서 3D 위치 정확도, sparse-view 렌더링 및 등방성 대 비등방성 개선 폭도 미측정이다.

## 다음 작업 · 등방성 초기화 B1 대 E1

**질문.** 같은 초기 후보를 사용할 때 등방성 score가 가우시안 중심 배치를 바꿔 sparse-view 3DGS 렌더링을 개선하는가?

| 군 | 입력 중심 | 확인할 효과 |
| --- | --- | --- |
| B1 | 관측 범위에서 공통 seed로 생성한 후보 XYZ | 랜덤 초기화 기준 |
| E1 | 동일 후보 XYZ에 등방성 NCSN의 위치 탐색 적용 | 학습된 중심 배치의 효과 |

1. 최초 `bonsai` 연결 검증은 B0 학습 분할에서 고른 8뷰를 입력으로, 기존 37뷰를 평가로 쓰는 구성을 제안한다. 후보 개수, seed, 색상 부여 정책, 크기·회전·불투명도 초기화 규칙, 렌더링 해상도, 후속 iteration 및 ADC 설정을 양 군에 동일하게 적용한다. 초기 크기가 점 간 거리로 달라질 수 있으므로 규칙과 실제 초기 점 수를 모두 기록한다.
2. 먼저 NCSN 샘플링의 시작 후보가 학습한 최대 잡음 수준에서 다룰 수 있는 범위인지 검사한다. 생성 점군의 유한성, 경계 밖 점, 중복·밀집, 초기·최종 점 수와 입력 화면 커버리지를 기록한다. 이후 두 점군을 같은 RTX A5000 3DGS 런처에 넣어 held-out PSNR·SSIM과 실행 시간을 비교한다.
3. 기존 `bonsai` checkpoint를 쓰는 경우 동일 장면의 dense-view teacher를 학습에 사용한 연결 검증으로 기록한다. 일반화 검정에서는 평가 장면을 NCSN 사전 학습에서 분리한다. 새 scene normalization·후보 범위 및 sparse SfM 점은 허용된 입력에서 계산한다.
4. sparse SfM B0는 생성에 사용한 뷰를 확인하고 별도로 맞춘다. 등방성 연결 검증 이후 E1과 E2의 총 잡음 에너지와 다른 조건을 맞춰 비등방성 효과를 비교한다. 뷰 목록, 후보 개수, 샘플러와 학습 반복 수는 실행 전 config에 확정한다.

## 2026-11-19 · 전체 장면 B1/E1 준비 완료

- [비교 런처](scripts/run_bonsai_isotropic_comparison.py)를 작성했다. `--prepare-only`에서 B1/E1 초기 점 각 4,096개를 생성해 공식 로더로 학습 8뷰·평가 37뷰 및 점군을 확인했다. [설정](runs/bonsai-B1-E1-e7lfa7ky/config.json)
- RTX A5000 터미널에서 `python -I -B -u scripts/run_bonsai_isotropic_comparison.py --run-id bonsai-B1-E1-e7lfa7ky`를 실행하면 고정한 준비 폴더에서 각 1,000회 학습하고 결과를 새 `gpu-*` 폴더에 저장한다. Codex 셸은 CUDA 장치 접근이 불가해 GPU 실행은 대기 중이다.

## 2026-11-19 · 전체 장면 B1/E1 GPU 실행 완료

- 두 모델 각각 1,000회 학습, 평가 37뷰와 산출물 확인. B1 PSNR 11.90043 dB, SSIM 0.371151, E1 PSNR 12.30163 dB, SSIM 0.384731. [비교 결과](runs/bonsai-B1-E1-e7lfa7ky/gpu-1negyayk/comparison.json)
- 이어서 카메라 방향에 따른 E2의 noise 설계와 검증을 수행한다. E1과 동일한 초기 후보·학습 예산 및 총 잡음 에너지를 유지한다. score-off 대조는 sampler 내 학습된 score의 기여를 확인하는 별도 비교로 남아 있다.

## 2026-11-19 · 비등방성 r=2 초기화 준비 완료

- [비교 런처](scripts/run_bonsai_anisotropic_comparison.py)로 r=1/2 NCSN을 CPU에서 각각 학습했다. 두 모델은 같은 ray 입력 구조와 난수를 사용했다. trace 일치, 공통 후보·ray, 동일 학습/평가 분할, 모델과 초기 점군의 저장을 확인했다. [설정과 진단](runs/bonsai-E1-E2-_ztddng4/config.json)
- 사용자 RTX A5000 터미널에서 `python -I -B -u scripts/run_bonsai_anisotropic_comparison.py --run-id bonsai-E1-E2-_ztddng4`를 실행하면 양쪽을 각각 1,000회 학습하여 37뷰의 E2−E1 결과를 저장한다. 현재 GPU 실험은 미실행이다.

## 2026-11-19 · 비등방성 r=2 전체 장면 평가 완료

- RTX A5000에서 동일 8학습·37평가 뷰의 두 모델을 각각 1,000회 학습했다. E2−E1 평균 PSNR +0.02362 dB, SSIM −0.001085. 두 체크포인트와 PLY, 평가 렌더, 지표를 검증했다. [결과](runs/bonsai-E1-E2-_ztddng4/gpu-re_o2g9l/comparison.json)
- 후속 작업은 동일 설정의 seed 반복과 score-off 대조다. 재실행 전에 이전 성공 실행을 보존하고, 독립 장면·실제 좌표 오차 검증은 별도 계획으로 유지한다.

## 2026-11-20 · 255뷰 E1/E2 준비 완료

- `bonsai-E1-E2-b0-views-b6fanuh1`에서 두 NCSN 모델과 초기 점군을 만들고, B0와 동일한 학습 255뷰·평가 37뷰, 780×520, 공통 초기 후보 4,096개를 확인했다. [실험 설정](runs/bonsai-E1-E2-b0-views-b6fanuh1/config.json)
- Codex 셸에는 CUDA 장치가 없어 후속 학습과 렌더링이 대기 중이다. RTX A5000 사용자 터미널의 기존 PyTorch 환경에서 `python -I -B -u scripts/run_bonsai_anisotropic_comparison.py --run-id bonsai-E1-E2-b0-views-b6fanuh1`를 실행한다. 새 `gpu-*` 폴더의 모델·37개 평가 렌더와 `comparison.json`을 확인하고 실험 기록을 갱신한다. [실행 안내](README.md#b0와-같은-255뷰에서-e1e2-비교)

## 2026-11-20 · 결과 파일 확인

- `bonsai-E1-E2-b0-views-b6fanuh1`에서 초기점과 NCSN 체크포인트를 확인했다. 255뷰 E1/E2의 후속 GPU 산출물은 작업공간에서 발견되지 않았다. 사용자 실행의 결과 경로를 확보하면 E1/E2의 체크포인트와 37개 평가 뷰, 비교 지표를 대조한다. [실험 기록](docs/EXPERIMENT_LOG.md#2026-11-20--255뷰-e1e2-산출물-및-기존-렌더-영상-확인)
- 기존 255뷰 B0 및 8뷰 E2 미리보기 영상 두 개의 전체 디코딩을 확인했다. [255뷰 B0 영상](runs/B0-bonsai-pilot-nk7zmog6/heldout-preview.mp4) · [8뷰 E2 영상](runs/bonsai-E1-E2-_ztddng4/gpu-re_o2g9l/E2-anisotropic-r2/heldout-preview.mp4)

## 2026-11-21 · NCSN 위치 보정 확장

- 좌표 전용 등방성 및 r=1·r=2 고정 ray 모델의 초기 중심과 기존 GPU 렌더 지표를 CPU에서 재현했다. 파라미터·좌표 역전파와 Adaptive 이동 검사를 통과했다. [스모크 결과](runs/NCSN-refinement-smoke-ch6zb0as/results.json)
- Score-off와 Adaptive 8개 군의 초기 점군 준비는 `bonsai-refinement-073tmril`에 있다. 알려진 포즈에서 8장 RGB 타깃과 255장 teacher 타깃을 비교하는 별도 준비는 `bonsai-teacher-source-8xee2abd`다. [실행 명령](README.md#rtx-a5000에서-렌더링-평가)
- Codex 셸 CUDA는 접근할 수 없어 사용자 RTX A5000 터미널에서 두 ID를 실행한다. GPU 출력 경로를 확보하면 같은 37뷰의 PSNR·SSIM 차이, 최종 Gaussian 수와 학습 비용을 확인한다. Rendering-guided는 gradient 두 번 적용을 피하는 detached target 설계를 문서화했다. [구현 점검 및 설계](docs/POSITION_REFINEMENT.md)

## 2026-11-21 · Score-off, Adaptive 및 Teacher 출처 GPU 결과 확보

- 사용자 RTX A5000에서 두 8-view 파일럿을 완료했다. 13개 군의 checkpoint, PLY, 37뷰 렌더·GT 인덱스와 JSON 집계를 확인했다. [Score-off·Adaptive](runs/bonsai-refinement-073tmril/gpu-d09i4u9i/comparison.json) · [Teacher 출처](runs/bonsai-teacher-source-8xee2abd/gpu-9eu9cluu/comparison.json) · [비교표](docs/EXPERIMENT_LOG.md#2026-11-21--8뷰-rtx-a5000-렌더링-결과)
- Learned drift의 이득을 매칭된 Score-off 대비 확인했다. Known-pose sparse 타깃으로도 B1 대비 향상됐으며 dense 타깃의 평균값이 더 높았다. Adaptive의 차이는 작고 초기 PLY가 동일한 두 GPU 실행에서도 B1 지표가 달랐다. 다중 seed, density control 비활성 대조, 12·24뷰, 독립 GT 기하 및 Rendering-guided 구현은 대기 중이다.

## 2026-11-21 · Sparse COLMAP 기준선과 Rendering-guided 준비

- Known-pose COLMAP 비교 런처와 별도 Train-only mapper 진입점을 추가했다. 현재 셸은 COLMAP 바이너리 부재와 CUDA 장치 부재로 실제 실행이 막혔다. CPU에서 모의 COLMAP 점군을 공식 3DGS 씬으로 읽고 초기 수 통제 분기를 검증했다.
- Rendering-guided는 기존 Adam의 한 번의 step을 사용하는 CPU 검사까지 통과했다. GPU 준비 ID는 `bonsai-render-guided-g0fu_7ct`다. Uniform/Shuffle Gate 및 거부 통계의 CPU 준비 ID는 `bonsai-refinement-8b_5575h`다. [정확한 실행 명령](README.md#8뷰-colmap-기준선-및-rendering-guided-파일럿)

## 2026-11-21 · Rendering-guided GPU 파일럿 완료

RTX A5000에서 두 guided 군의 50개 위치 prior 기록을 확인했다. 대응 prior-off 대비 r=1은 평균 PSNR +0.309 dB, r=2는 −0.282 dB였다. 새 COLMAP 기준선 산출물은 아직 없으며 다중 seed와 독립 GT 기하 평가도 대기 중이다. [비교 결과](runs/bonsai-render-guided-g0fu_7ct/gpu-t6m7vbte/comparison.json) · [검증 기록](docs/EXPERIMENT_LOG.md#2026-11-21--rendering-guided-gpu-파일럿)

## 2026-11-23 · Gradient Agreement

G0~G3 계획과 CPU 검증을 완료했다. Codex 셸 CUDA 미검출로 GPU 실행은 RTX A5000 노트북 터미널을 사용한다. [현재 상태 및 실행 경로](docs/GRADIENT_AGREEMENT.md)

## 2026-11-23 · 후속 CPU 진단 자료 통합

홈 디렉터리의 진단 자료를 프로젝트로 이관하고 후속 연구 검토를 루트 연구 요약에 반영했다. 이관한 스크립트를 프로젝트 루트에서 CPU로 실행했으며 새 metrics.json과 NPZ 6개가 보관된 cpu-03과 바이트 단위로 일치했다. 점별 이동량을 맞춘 Kitchen 대조와 오브젝트 전이 검증은 제안 단계다. [연구 요약](CHATGPT_RESEARCH_SUMMARY.md) · [재현 명령](ncsn-diagnosis/REPRODUCE.md)

## 국소 기하 기반 8뷰 SfM 위치 보정 · GPU 파일럿 입력 준비

Bonsai known-pose CPU에서 보관 SIFT 831점을 재현했다. 185점의 A/B 교차 재투영 개선 중앙값은 0.1977 px였고 133점이 보정 기준을 통과했다. A 원본/B 참조/C 점별 이동량 일치 무작위 입력을 공식 로더에서 검증했다. RTX A5000 사용자 실행이 다음 단계이며 새 렌더 결과는 미측정이다. [상세 인계 및 정확한 GPU 명령](docs/SPARSE_GEOMETRY_REFINEMENT_HANDOFF.md) · [CPU 보고서](docs/SPARSE_GEOMETRY_REFINEMENT_REPORT.md)

## 국소 기하 기반 8뷰 SfM 위치 보정 · GPU seed 0 완료

참조 보정은 최종 평균에서 원본 대비 +0.1655 dB 및 +0.00384 SSIM, 길이 일치 무작위 대비 +0.2202 dB였다. 원본 대비 20/37뷰가 하락했고 500회까지 평균 이득은 확인되지 않았다. 반복 기준을 통과해 seed 1·2 입력을 CPU에서 검증했다. [결과](docs/SPARSE_GEOMETRY_REFINEMENT_REPORT.md) · [GPU 반복 명령](docs/SPARSE_GEOMETRY_REFINEMENT_HANDOFF.md)

## 동일 트랙 참조 보정 · GPU 3-seed 반복 완료

참조군의 최종 평균은 원본 대비 +0.135 ± 0.273 dB, 길이 일치 무작위 대비 +0.083 ± 0.122 dB였다. Seed 2는 두 대조군보다 낮았다. 방향 이득의 일관성은 확인되지 않았다. 다음은 기존 뷰별 결과의 CPU 진단이다. [결과](docs/SPARSE_GEOMETRY_REFINEMENT_REPORT.md)

## NCSN-guided Gaussian densification · CPU 검증 완료

보관 체크포인트에서 256개 후보의 좌표 변환, 방향 대조의 행별 이동량 일치, Adam 상태 및 RNG·카메라 큐를 확인했다. 공통 600회 분기와 seed 0 렌더 파일럿은 사용자 RTX A5000에서 실행한다. [GPU 명령과 출력 경로](docs/NCSN_GUIDED_DENSIFICATION_REPORT.md)

## NCSN densification · 600회 체크포인트 오류 수정

공통 600회 GPU 체크포인트 저장 후 NumPy 학습률 로드 오류로 중단됐다. 저장 시 Python float로 변환해 CPU에서 재로딩을 검증했다. 기존 실제 600회 상태의 후보 256개도 CPU 기준을 통과했다. [사용자 GPU 배치 명령](docs/NCSN_GUIDED_DENSIFICATION_REPORT.md)

## NCSN densification · GPU seed 0 완료 및 반복 보류

재실행의 네 군이 완료됐다. Score군은 중간점보다 −0.0197 dB, 점별 길이 일치 무작위보다 −0.3749 dB였고 SSIM도 두 대조군보다 낮았다. 사전 기준에 따라 seed 1·2 보류. 같은 설정의 추가 GPU 실행은 대기 중인 작업에 없다. [보고서](docs/NCSN_GUIDED_DENSIFICATION_REPORT.md)

## NCSN densification 후속 · 중간점 opacity 대조 준비

기존 공통 600회 checkpoint와 후보를 재사용한다. 신규 점 256개 중 114개의 opacity를 낮추는 단일 변경과 원래 후보 행의 생존 계측을 CPU에서 확인했다. GPU 실행은 사용자 터미널에서 진행한다. [실행 지침](docs/NCSN_GUIDED_DENSIFICATION_REPORT.md)

## NCSN densification 후속 · 중간점 opacity 대조 완료

초기 alpha 0.05 상한은 원래 중간점보다 +0.6587 dB 및 +0.00909 SSIM으로 회복했고, 원래 추가점의 최종 prune 후 생존 수는 92→108개였다. 기본군 대비 −0.4348 dB가 남았다. 다음은 alpha를 고정한 신규 scale 단일 대조다. [후속 실측](docs/NCSN_GUIDED_DENSIFICATION_REPORT.md#후속-gpu-결과--seed-0-완료)

## NCSN densification 후속 · 신규 점 scale 절반 대조 준비

B′의 초기 alpha 0.05 조건을 고정하고 신규 scale만 절반으로 줄이는 세 군의 입력을 CPU 검증했다. [GPU 실행 안내](docs/NCSN_GUIDED_DENSIFICATION_REPORT.md#후속-진단--신규-중간점-scale-절반)

## NCSN densification 후속 · 신규 점 scale 절반 대조 완료

Scale 절반은 동일 alpha 상한군보다 −0.1844 dB, −0.00514 SSIM이고 원래 추가점 최종 생존은 115→78이었다. 다음은 alpha 상한과 원래 scale을 고정한 입력 뷰 오차 기반 후보 선택 대조다. [실측](runs/midpoint-scale-gpu-seed0/results.json)

## NCSN densification 후속 · 8뷰/32뷰 비교 준비

기존 8뷰를 포함한 32뷰 분할, 기존 831점, 공통 평가 37뷰와 8뷰 기준 extent의 CPU 검증을 마쳤다. 각 뷰 수의 600회 공통 상태에서 기본과 opacity 제한 중간점을 비교한다. [실행 안내](docs/NCSN_GUIDED_DENSIFICATION_REPORT.md#후속-진단--bonsai-8뷰와-32뷰)

## NCSN densification 후속 · 8뷰/32뷰 seed 0 완료

중간점−기본 효과는 8뷰 −0.3242 dB, 32뷰 +0.1686 dB였다. 32−8 차이는 +0.4928 dB다. 32뷰 SSIM은 기본 대비 −0.00042였다. 반복의 우선순위는 같은 분할과 1,000회 예산에서 seed 1·2의 paired 차이 재현이다. [실측](runs/midpoint-view-count-gpu-seed0/results.json)

## 장면 분리 상대 위치 보정 · CPU 판정 완료

Bonsai·Counter·Room의 참조 채택은 133/62/135점이다. 장면마다 나머지 두 장면으로 학습한 국소 회귀는 무보정보다 RMSE를 줄인 경우가 0/3이었다. 계획 기준 미충족으로 Conditional NCSN과 Kitchen·GPU 평가를 보류했다. [실험 및 남은 검증](docs/SOURCE_ONLY_NCSN_REFINEMENT.md)

## 미학습 실외 장면 검증 · CPU 준비 완료

사용자 요청에 따라 `outdoor_ncsn_transfer_20261123`의 Garden·Bicycle·Stump 데이터와 짝지은 초기화를 준비했다. Tanks and Temples 공식 ZIP은 이 셸의 DNS 제한으로 확보하지 못했다. 실외 18조건의 학습은 사용자 CUDA 터미널에서 실행한다. [실행 안내](README.md#mip-nerf-360-미학습-실외-장면-검증)

## Tanks and Temples Training 확장 · 학습 이미지 확보 대기

공식 Training 7장면을 기존 3소스에 추가해 C를 학습하고, Garden·Bicycle·Stump에서 기존 3DGS(A) 및 소스 확대 전 NCSN(B)과 비교한다. 기존 teacher 3개 해시와 평가 분할을 검증했다. 다운로드는 이 셸의 프록시 DNS 실패로 차단됐다. 데이터 확보 후 카메라/이미지 매핑 및 teacher 구축이 남아 있다. [재현](runs/tandt_ncsn_training_expansion_20261123/REPRODUCE.md)

## Tanks and Temples · 21장면 CPU 검증 및 B 학습 완료

이전 다운로드 차단은 NerfBaselines 배포로 해소했다. 공식 Training 7장면의 teacher 로더와 전체 21장면의 8뷰 분할을 검증했으며, 통제 B의 재학습과 Family의 세 seed 추론을 완료했다. 사용자 CUDA 터미널에서 `tandt_expansion.py fit`으로 7개 teacher와 C를 만든 뒤 `tandt_expansion.py evaluate`로 17개 평가 장면의 153조건을 실행한다. 현재 C와 신규 GPU 성능 수치는 미측정이다. [상태](runs/tandt_ncsn_training_expansion_20261123/STATUS.json) · [실행 명령](runs/tandt_ncsn_training_expansion_20261123/REPRODUCE.md)

## 2026-11-24 · Tanks and Temples C 학습 완료, 평가 진행 중단 상태

공식 Training 7개 teacher 및 10개 소스 NCSN C의 체크포인트를 확인했다. A/B/C 평가 153조건 중 48개 성공 포인터가 있으며 Garden·Bicycle·Stump·Family·Francis는 3개 seed, Horse는 seed 0까지 완료됐다. 최종 CSV 집계는 대기 중이다. 사용자 GPU 터미널에서 기존 파일로 `tandt_expansion.py evaluate`를 다시 실행하면 완료한 arm을 재사용한다. [GPU 실행 안내](runs/tandt_ncsn_training_expansion_20261123/REPRODUCE.md)

## 2026-11-24 · Tanks and Temples 평가 재개 오류 해결

Horse seed 0의 SSIM 재채점 오류를 재현했고, 동일 Graphdeco CPU SSIM으로 확인하는 검증 경로를 추가했다. 48개 완료 arm의 PSNR·SSIM 뷰별 집계와 짝지은 카메라 순서를 확인하고 Horse seed 0의 PNG, checkpoint, 초기 속성을 재검증했다. [중간 결과](runs/tandt_ncsn_training_expansion_20261123/interim_per_scene.csv) · [실행 안내](runs/tandt_ncsn_training_expansion_20261123/REPRODUCE.md)

## 2026-11-24 · Tanks and Temples 설계 감사 완료

48/153개 GPU 결과와 B/C 학습 자료를 CPU에서 검사했다. 완료 비교군의 초기 속성과 분할은 일치했다. C−B는 고정 점·업데이트 예산의 소스 재배분을 포함하며 C−A는 Langevin 잡음을 포함한 초기 보정 전체의 효과다. 평가 프로토콜과 기존 결과를 유지했다. [방법 감사](runs/tandt_ncsn_training_expansion_20261123/METHOD_AUDIT.md)

## CO3Dv2 toybus · 다운로드 대기

범주 내 객체 전이의 다운로드와 준비·학습·평가 코드를 준비했다. CPU 합성 자료에서 두 NDC 정의, 전경 지표와 실제 SIFT 및 장면 로더를 확인했다. 이 셸의 프록시 DNS 차단으로 공식 ZIP은 미확보다. [실행 명령](runs/co3dv2_toybus_transfer/REPRODUCE.md)

## 2026-11-24 · CO3Dv2 toybus 기존 XYZ 보정 실험 저장

사용자 요청에 따라 현재 실험을 재개할 수 있도록 설정·검증 상태·명령을 Markdown에 저장했다. ZIP 000의 공식 체크섬 일치와 ZIP 001의 `.part`를 확인했다. 실물 데이터 CPU 준비와 GPU 모델·평가는 대기다. 사용자가 재개를 요청하면 ZIP 3개의 현재 상태를 먼저 확인한 뒤 준비 → teacher/NCSN 학습 → A/B 평가 순서로 이어간다. [재개 기록](runs/co3dv2_toybus_transfer/RESUME.md)

## 2026-11-24 · CO3Dv2 toybus 실물 CPU 준비 및 감사 완료

공식 ZIP 세 개의 SHA-256이 모두 일치했다. 학습 16·검증 4·평가 8개 시퀀스를 준비하고 객체 및 뷰 분리, 카메라·RGB·마스크 매칭, SfM 초기 속성을 재확인했다. 평가 객체당 입력 8뷰, 홀드아웃 40–41뷰, 초기점 32–440개다. Codex 셸의 PyTorch 2.14.0+cu130에서 렌더러 및 kNN 모듈을 불러왔지만 CUDA 장치는 보이지 않았다. 사용자 GPU 터미널의 `fit` 및 `evaluate`로 NCSN 학습과 48개 비교 조건을 실행한다. [검증](runs/co3dv2_toybus_transfer/prepare_audit.json) · [GPU 실행](runs/co3dv2_toybus_transfer/REPRODUCE.md)

## 2026-11-24 · CO3Dv2 toybus A/B 48조건 완료

사용자 RTX A5000에서 teacher 20개, NCSN과 평가 48개 조건을 완료했다. 객체·seed·뷰 집계, A/B 시작점 수와 비-XYZ 속성, 카메라 순서, 체크포인트 해시 및 렌더 PNG 144장을 검증했다. 미학습 객체 8개 평균의 B−A는 전경 PSNR −0.012 dB, 전경 SSIM −0.00171이었다. 후속 형상 prior는 별도 계획으로 문서화되어 있다. [감사](runs/co3dv2_toybus_transfer/completion_audit.json) · [형상 prior 검토](SHAPE_PRIOR_FEASIBILITY_REPORT.md)

## 2026-11-24 · CO3Dv2 toybus 6뷰 형상 prior CPU 완료

별도 실험 `co3dv2_toybus_shape_prior_cpu_20261124`의 3개 개발 검증 시퀀스에서 voxel과 템플릿이 미관측 참조 recall 및 추가점 precision의 무작위 대비 기준을 통과했다. 사용자 GPU 터미널에서 실행할 12조건의 입력을 실제 Graphdeco 씬 로더에서 확인했다. 미실행 단계는 600회 공통 체크포인트에서 분기한 렌더 평가다. [결과와 GPU 명령](runs/co3dv2_toybus_shape_prior_cpu_20261124/REPORT.md)

## 2026-11-24 · CO3Dv2 toybus 6뷰 형상 prior GPU 완료

RTX A5000의 3개 개발 시퀀스 × 4군 × seed 0을 검증했다. Voxel의 전경 PSNR은 원본 대비 +0.3268 dB, 동일 128점 무작위 대비 +0.1091 dB였고 전경 SSIM은 양쪽 대비 하락했다. 추가 모델과 독립 객체 반복은 미실행이다. [렌더 결과](runs/co3dv2_toybus_shape_prior_cpu_20261124/REPORT.md#gpu-렌더-결과--seed-0) · [감사](runs/co3dv2_toybus_shape_prior_gpu_20261124/completion_audit.json)

## 2026-11-24 · CO3Dv2 toybus 커버리지 가중·NCSN CPU 실험 완료

36조건의 기하 지표와 이동 거리 일치를 확인했다. 조건부 NCSN은 가중 후보를 일부 개선했고 기존 voxel의 평균에는 미치지 못했다. 공통 분기 렌더 15조건 입력을 CPU에서 검증했다. 사용자 GPU 실행과 평가 실측이 남았다. [결과와 명령](runs/co3dv2_toybus_shape_score_cpu_20261124/REPORT.md)

## 2026-11-24 · Toybus Experiment 1 Oracle CPU 검증 완료

개발 객체별 참조 12,288 XYZRGB와 128 후보, 보관 공통 600회 상태, 6/58 카메라 분할 및 보호·계보 추적 합성 검사를 확인했다. GPU 0/12, 렌더링과 실제 보호 이벤트는 pending이다. 다음은 사용자가 GPU 터미널에서 12조건을 실행하고 `completion_audit.json`과 `summary.csv`를 공유하면 출력 경로 및 결과를 교차 검증하는 작업이다. Experiment 2는 보류다. [결과 경로](runs/co3dv2_toybus_oracle_xyzrgb_exp1/REPORT.md) · [사용자 GPU 명령](runs/co3dv2_toybus_oracle_xyzrgb_exp1/REPRODUCE.md)

## 2026-11-24 · Toybus Experiment 1 GPU 완료 및 검증

RTX A5000의 12조건, 저장 렌더 1,914건, 모델과 계보 대응을 독립 검증했다. 평균 전경 PSNR 차이는 A2−A1 +.734 dB, A3−A2 −.049 dB, A4−A3 −.024 dB, A4−A1 +.662 dB다. 실제 보호는 두 객체에서 원래 삽입된 행 한 개씩에 적용됐다. LPIPS는 가중치 미확보로 미측정이다. 128개가 부족했다는 근거는 얻지 못했다. Experiment 2는 보류하고, 후속 검증이 필요하면 동일 128개의 입력 기반 후보와 A2를 비교한다. [보고서](runs/co3dv2_toybus_oracle_xyzrgb_exp1/REPORT.md) · [독립 감사](runs/co3dv2_toybus_oracle_xyzrgb_exp1/postrun_audit/verify_artifacts.log)

## 2026-11-24 · Toybus Experiment 1-B CPU 준비 완료

1-A 공통 600회 상태에서 18조건을 다시 실행할 실행기를 준비했다. 객체별 128점 B2/B3 생성, B4/B5 원본 배열, 통제 속성 및 A/A 초기 동일성, 사진측량 참조 점수 18행을 확인했다. GPU 0/18, 다음 단계는 사용자 GPU 터미널 실행이다. 완료 후 `analyze`로 저장 렌더를 재채점하고 B5 반복 변동 및 객체별 차이를 검증한다. Experiment 2는 판단 대기다. [실행 및 재검증](runs/co3dv2_toybus_oracle_placement_exp1b/REPRODUCE.md)

## 2026-11-25 · Experiment 1-B 단축 명령 추가

기본 경로는 프로젝트 루트에서 `bash scripts/run_toybus_placement.sh`로 실행한다. `--check`로 CPU 경로 검증을 마쳤다. 사용자 GPU 실행과 이후 `analyze`는 대기다. [재현 안내](runs/co3dv2_toybus_oracle_placement_exp1b/REPRODUCE.md)

## 2026-11-25 · Experiment 1-B GPU 완료 및 CPU 검증

사용자 GPU에서 18조건을 저장했다. 집계에서 발생한 SciPy 호환성 오류는 새 분석 진입점으로 복구했다. GPU 재실행 없이 저장 렌더 2,958장을 재채점하고 모델·계보·객체 균등 집계의 일치를 확인했다. 무작위 대비 Oracle 평균 PSNR +.241 dB는 426 객체를 제외하면 −.194 dB이고 절대 A/A는 .219~.463 dB다. Experiment 2를 보류했다. [최종 해석](runs/co3dv2_toybus_oracle_placement_exp1b/INTERPRETATION.md) · [완료 감사](runs/co3dv2_toybus_oracle_placement_exp1b/completion_audit.json)

## 2026-11-25 · E1-3 CPU 분석 및 검증 완료

174개 평가 카메라, 렌더 4,872장, 최종 모델 및 계보 30조건을 검증했다. Unseen 품질 기준은 77 객체만 통과했고 tight/primary/relaxed 공통 unseen 뷰는 426의 한 장이었다. 재분류한 Oracle 후보에는 확정 unseen 행이 없었다. Far 전경 Oracle−Random은 두 반복에서 −.027/+.026 dB다. GPU 추가 계산 없이 완료했으며 E2는 보류다. 후속 판단에는 실제 미관측 표면을 식별할 수 있는 평가 커버리지가 필요하다. [해석](runs/co3dv2_toybus_visibility_exp1c/INTERPRETATION.md) · [완료 감사](runs/co3dv2_toybus_visibility_exp1c/completion_audit.json)

## 2026-11-25 · Toybus E2 모델 설계 및 데이터 감사 완료

105개 보관 입력 및 참조, 95/10 제안 분할, 잠금 평가 8개, 실제 6뷰 삼각측량 세 표본과 대체 조합을 검증했다. 단일 anchor의 부족 기하 타깃으로 XYZ 128개를 직접 생성하는 최소 설계와 E3 검토 기준을 작성했다. 검토 후 기존 SIFT 경로에서 실제 관측 픽셀·RGB를 보관하고 CPU smoke를 구현한다. E2 모델 구현 및 GPU 학습은 미실행이다. [모델 설계](E2_MODEL_DESIGN.md)

## 2026-11-25 · Toybus E2 구현 및 CPU 검증 완료

승인된 고정 6뷰에서 Train 95/Validation 10/개발 진단 3과 잠금 Test 8개를 유지했다. Test 한 객체는 SfM 10점으로 입력 단계 실패였다. E2 Test 참조를 열지 않았다. 94,275 파라미터의 XYZ score 모델과 네 비교군의 128점 평가 경로를 구현했다. 실제 CPU 샘플과 체크포인트 검증을 완료했다. 다음 작업은 사용자 GPU 터미널의 20 update smoke다. 이 터미널에서는 CUDA 13.0 PyTorch 빌드를 확인했으며 NVIDIA 드라이버에는 접근할 수 없었다. 본 학습·기하 평가·E3는 미실행이다. [실행 및 재개 명령](E2_IMPLEMENTATION_REPORT.md#gpu-실행-및-복구) · [CPU 검증](runs/co3dv2_toybus_e2/cpu_validation/validation.json)

## 2026-11-25 · Toybus E2 GPU Validation 결과 확인

사용자가 RTX A5000에서 smoke와 C/D 6,000 step, Validation을 완료했다. 체크포인트와 120개 제안 파일 해시를 검증했다. 22건은 공통 필터 후 128점 미달이며 수치 오류는 0건이다. 핵심 비교는 유효 6객체에서 D−C recall +0.179%p, D−Voxel −0.507%p였다. 사전 E3 기준은 미충족이다. 잠금 Test와 E3는 미실행이다. [평가 및 판단](E2_IMPLEMENTATION_REPORT.md#gpu-파일럿-결과--validation)

## 2026-11-25 · Toybus E2 동결 체크포인트 통합 진단

Validation 10개에서 필터 193행, CPU 153 draw 궤적 1,989행, 조건·DSM 4,110행을 검증했다. 타깃 정의와 동일한 128점 참조의 기하 통과율은 96.82%였다. Conditional은 작은 σ에서 표면 접근이 정체됐으며 보관 GPU 첫 draw raw precision은 2.53%였다. 조건 사용은 관측됐으나 Conditional의 Validation DSM은 모든 σ에서 Unconditional보다 높았다. H2가 가장 유력한 직접 원인이며 sampler와 score의 인과는 미분리다. GPU 원본 궤적의 점별 재현은 드라이버 미접근으로 대기다. 잠금 Test·새 학습·E3는 미실행이다. [결과](runs/co3dv2_toybus_e2_failure_analysis/REPORT.md) · [재현](runs/co3dv2_toybus_e2_failure_analysis/REPRODUCE.md)

## 2026-11-25 · Toybus E2 Score 및 ALD 샘플링 원인 분리

Validation 10개×3 seed의 score, 조건 교체, 국소 ALD를 CPU에서 완료했다. σ≈0.159의 시작 거리 0.12166은 단일 denoising 0.08827, stochastic 16 최종 0.15355, drift 16 최종 0.08367이었다. 세 시작 σ에서 drift가 stochastic 16보다 10/10 객체에서 표면 거리를 줄였다. 근거리 진단은 ALD 설정 문제를 더 강하게 지지한다. 낮은 σ의 score 이득은 작고 독립 노이즈 전체 경로의 원인은 남아 있다. 64회, 잠금 Test, 추가 학습과 E3는 미실행이다. [보고서](runs/co3dv2_toybus_e2_local_denoising/REPORT.md) · [재현](runs/co3dv2_toybus_e2_local_denoising/REPRODUCE.md)

## 2026-11-25 · Toybus E2 최종 ALD 검증 완료 및 연구 종료

동일한 독립 노이즈와 σ≈0.267297까지의 공유 경로에서 후기 5레벨의 확률항만 대조했다. CPU Validation 30 seed 쌍과 120 draw 쌍을 완료했다. 보관 CPU stochastic 84 draw와 bitwise 일치했다. 필터 후 평균 거리 1.30526→1.27090이었고 완전한 7개 객체의 부족 recall 증가량은 +0.005%p였다. 128점 충족은 두 방식 모두 같은 24/30이었다. Voxel 및 기존 E3 기준에 미달했다. E2 샘플러 실험은 종료했고 잠금 Test, 추가 학습 및 E3는 미실행이다. [최종 결과](runs/co3dv2_toybus_e2_ald_final/REPORT.md)

## 2026-11-25 · Toybus E2-NORM CPU 진단 완료

Train 95와 Validation 10의 6뷰에서 기존, Ray, Ray+수직 프레임을 비교했다. Validation 공통 단위 Chamfer는 0.7351/1.5649/1.6065였다. Ray 계열은 1뷰 제외 scale 안정성을 높였으나 참조 중심 오차를 약 두 배로 늘렸다. 세 방식의 역변환, 재투영, CPU DSM/ALD 및 기존 좌표 평가 smoke를 검증했다. 기존 E2를 유지하고 재학습을 보류했다. 잠금 Test와 E3는 미실행이다. [결정 및 재현](E2_NORMALIZATION_REPORT.md)

## 2026-11-26 · 24-view Oracle geometry GPU 재개 준비

첫 사용자 GPU 실행은 첫 C arm의 stage parent 누락으로 training 시작 전에 중단됐다. 완료 stage pointer는 없었다. `co3d_oracle_geometry_step1.py`에서 C/E arm 디렉터리를 `checked_stage()` 호출 전에 생성하도록 수정했고 runner hash 및 재현 문서를 갱신했다. 기록된 PyTorch 환경에서 syntax와 CLI help를 확인했다. 동일한 `runs/co3dv2_toybus_oracle_geometry_step1_ready` 출력으로 GPU 명령을 재실행하면 된다. 5개 신규 조건의 렌더 결과와 지표는 아직 pending이다. [복구 안내](runs/co3dv2_toybus_oracle_geometry_step1_ready/REPRODUCE.md)

## 2026-11-26 · 24-view geometry GPU 재개: 초기 속성 helper 수정

두 번째 사용자 GPU 시도는 407/C 초기 속성 단계에서 종료됐다. 가져온 E1-2 helper가 B5 후보 및 모든 placement arm을 가정했지만 신규 고정 NPZ는 B2/B3/B5만 제공한다. C 학습은 시작되지 않았고 실패 attempt는 보존했다. 신규 runner의 helper runtime arm 목록을 B3/B5 기반으로 제한하면서 공통 속성 검사를 유지했고, 준비 checkpoint/후보 NPZ를 이용한 CPU 검사를 통과했다. runner SHA-256을 config에 반영했다. 같은 GPU 명령으로 재시도한다. [복구 안내](runs/co3dv2_toybus_oracle_geometry_step1_ready/REPRODUCE.md)

## 2026-11-26 · 24-view geometry GPU 재개: checkpoint camera state 정렬

세 번째 사용자 GPU 시도는 `ForkControl.start()`에서 camera order/exposure mapping 검사에 걸렸다. 같은 6개 입력 카메라를 유지하면서 공통 checkpoint의 `camera_order` 및 `exposure_mapping`을 기준으로 실행 시 장면 상태를 정렬하는 hook을 신규 runner에 추가했다. camera name set과 mapping 범위를 검사하고 CPU synthetic 검증을 통과했다. 실패 attempt는 보존했으며 완료 pointer는 없다. runner hash와 재현 문서를 갱신했으니 같은 GPU 명령으로 다시 시도한다. [복구 안내](runs/co3dv2_toybus_oracle_geometry_step1_ready/REPRODUCE.md)

## 2026-11-26 · 24-view geometry camera split 원인 수정

최신 GPU 로그에서 Scene이 55개 train camera를 반환해 체크포인트 정렬 hook이 의도대로 거부했다. 원인은 기존 E1 runner에서 쓰던 `sceneLoadTypeCallbacks`의 `readColmapSceneInfo(llffhold=0)` patch 누락이며, 기본 vendor callback은 전체 scene에 LLFF holdout을 적용한다. 신규 runner는 C 학습 및 새 E 렌더의 Scene 생성 때 명시적으로 해당 callback을 사용한다. 407의 images/test.txt를 CPU 점검해 64개 중 held-out 58개, train 6개가 config와 일치함을 확인했다. 기존 prepare를 다시 실행하지 않고 GPU 명령만 재시도한다. [복구 기록](runs/co3dv2_toybus_oracle_geometry_step1_ready/REPRODUCE.md)

## 2026-11-26 · Oracle geometry STEP 1 공통 평가 분할 수정

`attempt_y4xx61p7`에서 C의 6뷰 카메라 순서와 exposure는 checkpoint에 일치했다. 평가 함수가 장면의 기존 58개 held-out 카메라와 이번 40개 target을 비교하면서 601회 최적화 전에 중단됐다. C용 loader가 기존 6/58 분할을 검증하고 공통 40장만 평가 카메라로 전달하도록 고쳤다. 기존 fork 검사를 사용하며 E의 24/40 분할도 검증했다. 세 객체의 CPU 검사 통과 후 사용자 GPU 재개 대기다. [재현](runs/co3dv2_toybus_oracle_geometry_step1_ready/REPRODUCE.md)

## 2026-11-26 · Oracle geometry STEP 1 GPU 완료 및 CPU 검증

RTX A5000에서 C 3조건과 E 2조건을 완료했다. 공통 40뷰에서 C−A +0.431 dB, C−B +0.018 dB(1/3 객체), C−D −0.315 dB였다. 최대 개선 객체를 빼면 C−B는 −0.157 dB였다. E−A는 +6.601 dB였다. 최종 렌더 720장, C 추가 진단 렌더 240장 및 실제 카메라 순서, 체크포인트와 계보를 CPU로 대조했다. 이번 설정에서 풍부한 SfM 후보가 같은 수의 Random보다 일관되게 유용하다는 근거를 얻지 못했다. [보고서](runs/co3dv2_toybus_oracle_geometry_step1_ready/REPORT.md) · [완료 감사](runs/co3dv2_toybus_oracle_geometry_step1_ready/postrun_audit.json)

## 24뷰 SfM 후보 상한 제거 비교

Oracle과 Random에 객체별 366/453/403점을 넣는 CPU 준비 및 기존 128점 배열 대조를 완료했다. 사용자 GPU에서 6조건 실행 대기다. [보고서](runs/co3dv2_toybus_oracle_geometry_full/REPORT.md)

전체 후보 비교의 GPU 6조건과 출력 검증을 완료했다. Oracle은 최종 기하에서 세 객체 모두 우수했고 Random 대비 평균 +0.259 dB였다. 최대 개선 객체 제외 시 +0.032 dB였다. [결과](runs/co3dv2_toybus_oracle_geometry_full/REPORT.md)

## E2 · 24뷰 SfM analytic Score 증류 CPU smoke

기존 95/10 중첩 뷰를 확인했다. Train 104에서 deficit 497점, 증류/DSM 각 8회 학습 및 공통 ALD 3군의 CPU smoke를 완료했다. 전체 105객체 타깃 준비와 GPU 본 학습이 남았다. [보고서](runs/co3dv2_toybus_e2_oracle_score/REPORT.md)
