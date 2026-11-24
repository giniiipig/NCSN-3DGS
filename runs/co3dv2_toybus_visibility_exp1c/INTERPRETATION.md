# E1-3 · 해석 및 E2 판단

**E2는 보류한다.** 현재 자료에서 실제 미관측 위치와 RGB 생성의 유용성을 세 개발 객체에 걸쳐 판단할 수 없다. 후보 설계와 평가 자료 모두에서 미관측 표면을 확인할 증거가 제한됐다.

## 마스크가 허용하는 결론

primary 기준에서 407/426/77 객체의 전경 중 visible 또는 unseen으로 확정 가능한 비율은 9.54%/23.13%/28.32%였다. unseen 256픽셀 이상을 확보한 평가 뷰는 각각 0/5/8개다. 77 객체만 사전 정의한 품질 기준을 통과했다. tight 기준에서는 각각 0/1/0개, relaxed는 0/6/11개였다. 세 threshold 모두에서 비교 가능한 unseen 뷰는 426 객체의 한 뷰뿐이다. 모든 unseen 영역에서 영역 내부 SSIM 창이 부족해 SSIM은 미측정이다. Visible SSIM도 407/426/77 객체에서 각각 0/30/21뷰만 측정할 수 있었다.

기존 A2/A3/A4 및 B5의 Oracle 위치는 동일한 참조 행에 대응한다. 새 기준으로는 객체별 128개 중 visible 5/27/49개, unseen 0/0/0개, ambiguous 123/101/79개였다. 기존 3D 기준은 같은 후보 중 94/40/40개를 unseen으로 기록했다. 깊이 증거가 불확실한 후보를 따로 남기는 이번 기준에서는 Oracle이 확실한 미관측 표면에 배치됐다고 확인할 수 없다. 이 결과는 이전 후보가 실제로 관측됐음을 뜻하지 않는다. [마스크 및 임계값](visibility_mask_audit.csv) · [후보별 계보 통계](gaussian_attribute_analysis.csv)

## 가설별 결과

- **H1 · 무작위 추가.** Visible 표본에서 B2−B1은 세 객체 각각 +0.113/+0.049/+0.005 dB였고 평균 +0.056 dB였다. 관측 표본에서도 개선 신호는 있었지만 작았다. 전체 전경의 평균 +0.446 dB를 관측 영역의 이득이라고 해석할 수 없다.
- **H2 · Oracle 위치.** 일부 unseen 표본에서 B5−Random의 평균은 +0.167 dB였지만 같은 집계에서 B5-repeat−Random은 −0.327 dB였다. 품질을 통과한 77 객체에서 두 값은 −0.241/−1.063 dB였다. 426 객체의 5뷰에서는 +0.575/+0.408 dB로 두 실행이 개선됐지만 사전 뷰 수 기준에 미달했다. 77 객체의 Oracle−Voxel도 +0.342에서 반복 시 −0.480 dB로 부호가 바뀌었다.
- **H3 · Oracle 색.** Unseen 부분 표본에서 A3−A2의 최종 평균은 +0.005 dB였다. 두 객체는 +0.131와 −0.121 dB로 반대 방향이었다. 77 객체에서 Oracle RGB의 초기 이득은 최종까지 유지되지 않았다. 사진측량 RGB를 만든 원본 뷰 목록은 기록되어 있지 않고, 후보 참조의 전경 필터에는 평가 뷰가 포함됐다.
- **H4 · 최적화 전후.** A3−A2는 전체 전경에서 +0.018→−0.049 dB, visible 표본에서 +0.016→−0.095 dB, 소수 unseen 표본에서 +0.013→+0.005 dB였다. 전경과 visible에서 RGB 초기화의 상대 이득이 감소했지만 미관측 색 정보가 소실됐다고 특정할 수 없다. A4−A3의 최종 unseen 부분 평균은 +0.124 dB였고, 426과 77 객체에서 각각 −0.155와 +0.402 dB였다. 기존 A/A 차이와 희소한 가시성 표본을 고려하면 보호 단독 효과로 해석하기 어렵다.
- **H5 · A/A 변동.** B5-repeat−B5의 unseen 절대 차이는 426에서 0.167 dB, 77에서 0.822 dB였다. 품질을 통과한 77 객체에서 이 차이는 B5−Random과 B5−Voxel의 절대 차이보다 컸다. 반복은 한 쌍이며 분산 추정치로 사용할 수 없다. [짝지은 비교](paired_region_comparison.csv) · [전후 차이](insertion_vs_final.csv) · [A/A](aa_region_reproducibility.csv)

## 각도 대체 분석

Far 시점 전체 전경에서 Random−Vanilla는 +0.446 dB, Oracle−Random은 −0.027 dB, 반복 Oracle−Random은 +0.026 dB였다. Oracle−Voxel은 두 Oracle 실행에서 +0.267/+0.319 dB였고, RGB 초기화 A3−A2는 −0.011 dB였다. Oracle−Random은 두 실행 모두 426 객체에서 양수, 다른 두 객체에서 음수였다. 카메라 중심 위치를 이용한 각도 구간은 실제 픽셀 가시성과 별개의 진단이다. 각 카메라의 최근접 입력 위치 거리도 감사에 남겼다. [각도 및 위치 감사](camera_proxy_audit.csv) · [구간별 집계](paired_region_summary.csv)

## 추적과 렌더 기여

최종 PLY, checkpoint 텐서 및 lineage 배열 30조건의 행을 맞췄다. 후보의 초기 가시성 분류를 저장했고 정확한 origin과 generation으로 이동·opacity·scale·SH DC와 생존을 집계했다. 원래 Oracle 후보 중 unseen으로 확정된 행이 없어 visible과 unseen의 최적화 변화를 수치로 비교할 수 없다. 계보 제거 렌더에서 426 객체의 B5 전체 모델은 제거 모델보다 unseen 부분 점수가 +0.980 dB 높았고 77 객체에서는 −0.203 dB였다. 이 비교는 공동 최적화된 모델 내부에서 행을 제거했을 때의 관측이다. [속성 변화](gaussian_attribute_analysis.csv) · [제거 렌더](lineage_removal_region_metrics.csv)

조건부 XYZ나 XYZRGB 학습 중 어느 것도 이번 결과로 선택하기 어렵다. 연구를 이어간다면 새 GPU 반복보다 먼저 실제 미관측 표면을 식별할 수 있는 평가 자료와 여러 객체에 걸친 커버리지를 확보하는 것이 우선이다. 이번 E1-3에는 새 GPU 연산이 필요하지 않았다.

[전체 보고서](REPORT.md) · [검증 로그](cpu_run.log) · [완료 감사](completion_audit.json)
