# Bonsai NCSN Gradient Agreement

## 최종 RTX A5000 결과

`bonsai-prior-schedule-qwb20xh5/gpu-1iz34_aq`에서 1,000 iterations, seed 0, 8장 학습·37장 평가의 G0~G3를 각 r에서 완료했다. G0에는 Prior가 없었고 G1~G3는 iteration 10, 20, 30, 40, 50에 적용했다. 첫 Gaussian 추가·삭제는 모든 군에서 iteration 600이었다. 아래 Gaussian 수는 평가 렌더에 사용된 마지막 PLY 기준이다. [GPU 실행 설정](../runs/bonsai-prior-schedule-qwb20xh5/gpu-1iz34_aq/config.json) · [GPU 지표](../runs/bonsai-prior-schedule-qwb20xh5/gpu-1iz34_aq/comparison.json)

| r | 방법 | 평균 PSNR | 평균 SSIM | 최종 Gaussian | DSCF5653 PSNR |
|---|---|---:|---:|---:|---:|
| 1 | G0 | 12.009 | 0.38082 | 7,275 | 11.438 |
| 1 | G1 | 11.678 | 0.37813 | 7,163 | 6.866 |
| 1 | G2 Hard | **12.443** | **0.38459** | 7,236 | 13.642 |
| 1 | G3 Soft | 12.056 | 0.38180 | 7,267 | 11.957 |
| 2 | G0 | 12.145 | 0.38083 | 7,519 | 10.597 |
| 2 | G1 | **12.481** | **0.38469** | 7,427 | 13.117 |
| 2 | G2 Hard | 12.246 | 0.38254 | 7,388 | 5.790 |
| 2 | G3 Soft | 12.134 | 0.37961 | 7,366 | 7.390 |

| r | G1 대비 Gate | 평균 ΔPSNR | 중앙 ΔPSNR | 하위 5% | 최악 ΔPSNR | 개선 뷰 |
|---|---|---:|---:|---:|---:|---:|
| 1 | G2 Hard | +0.765 | +0.356 | −0.392 | −0.544 | 25/37 |
| 1 | G3 Soft | +0.378 | +0.062 | −0.980 | −2.048 | 21/37 |
| 2 | G2 Hard | −0.235 | −0.085 | −0.985 | −7.328 | 17/37 |
| 2 | G3 Soft | −0.347 | −0.063 | −2.641 | −5.727 | 15/37 |

- **r=1에서만 가설을 지지했다.** Hard Gate의 평균과 하위 5%가 Soft Gate보다 높았다. G1의 G0 대비 최악 하락 뷰 DSCF5685는 G1 4.875 dB에서 Hard 8.043, Soft 9.037 dB로 각각 회복했다. G0 값은 10.033 dB였다. 고정 분석 뷰 DSCF5653는 G1 6.866→Hard 13.642 dB였다.
- **r=2에서 기존 Prior가 가장 높았다.** Hard는 Soft보다 평균과 하위 5%가 높았으나 최악 하락폭은 더 컸다. G1의 G0 대비 최악 하락 뷰 DSCF5701은 G1 11.000 dB에서 Soft 13.224로 회복했고 Hard는 10.137이었다. 반대로 DSCF5653은 G1 13.117에서 Hard 5.790, Soft 7.390 dB로 하락했다. 최악 사례에 대한 결론은 어떤 뷰와 기준을 사용하는지에 따라 달라진다.
- **Gradient와 Adam 이동.** G1의 음수 cosine 비율 step 중앙값은 r=1 69.1%, r=2 65.6%였다. Hard가 적용한 행 비율 중앙값은 27.2%·31.0%였고 Soft의 전체 행 평균 가중치 중앙값은 0.127·0.148이었다. 유효 Prior gradient norm은 감소했지만 step별 평균 Adam 변위의 중앙값은 r=1에서 G1/G2/G3 각각 약 0.000666/0.000694/0.000708, r=2에서 0.000684/0.000702/0.000714 월드 단위였다. 이 비교에서 term을 줄였더라도 총 XYZ 이동량은 줄지 않았다. 충돌률·변위·Densification 중 하나를 품질 변화의 원인으로 특정할 수 없다.
- **재현성.** 새 r=1 G1의 G0 대비 평균은 −0.332 dB로 보관 A1의 +0.518 dB와 부호가 달랐다. 시작 PLY·스케줄·seed·최적화 설정을 대조했고 G1은 원래의 동일한 Prior 손실을 사용했다. 실험 간 결과 차이의 원인은 분리하지 못했다. 결과는 이번 단일 실행의 대응 비교로 해석한다. seed 반복, magnitude-matched 제어 및 독립 기하 GT는 수행하지 않았다.



[비교 CSV](../runs/bonsai-gradient-agreement-analysis-0ct2ehsq/comparison.csv) · [37뷰 CSV](../runs/bonsai-gradient-agreement-analysis-0ct2ehsq/per_view.csv) · [PSNR·SSIM PDF](../runs/bonsai-gradient-agreement-analysis-0ct2ehsq/render_metrics.pdf) · [가중치·cosine PDF](../runs/bonsai-gradient-agreement-analysis-0ct2ehsq/gradient_distributions.pdf) · [r=2 DSCF5653 PDF](../runs/bonsai-gradient-agreement-analysis-0ct2ehsq/r2-DSCF5653.pdf)

## 기존 학습 경로와 변경점

매 활성 step에서 현재 중심과 고정 Ray를 동결 NCSN에 입력한다. 기존 정규화 및 clipping을 거친 뒤 `target = detach(xyz + delta)`를 만든다. 렌더 손실의 XYZ gradient는 같은 순전파에서 `autograd.grad(render_loss, xyz, retain_graph=True)`로 얻는다. Prior가 유도하는 원래 gradient는 `λ/N × (xyz − target)`다. G2/G3는 두 gradient에 각각 음의 부호를 붙인 하강 방향을 비교한다. [기존 Prior와 계측](POSITION_REFINEMENT.md) · [학습 루프](../vendor/gaussian-splatting/train.py)

| 조건 | 활성 iteration | 행별 가중치 |
|---|---|---|
| G0 | 없음 | Prior 생략 |
| G1 | 10·20·30·40·50 | 항상 1, 기존 손실 그대로 |
| G2 | G1과 동일 | 유효한 cosine ≥ 0이면 1, 그 외 0 |
| G3 | G1과 동일 | 유효한 cosine을 [0,1]에 clamp, 그 외 0 |

두 gradient norm 중 하나라도 `1e-12` 이하면 방향을 정의하지 않는다. G2/G3는 이 행의 가중치를 0으로 하고 cosine 통계에서 제외한다. 가중치는 현재 gradient에서 계산한 detached 상수로 취급한다. 행별 제곱 오차에 곱하며 분모는 전체 Gaussian 수 `N`으로 유지한다. 따라서 xyz에 전달되는 Prior gradient는 `weight × λ/N × (xyz − target)`이다. 합산 손실 backward 뒤 Adam을 한 번만 실행한다. 가중치 0인 행에도 렌더 gradient 및 이전 moment가 작동할 수 있다. 별도 위치 업데이트를 추가하지 않았다. 모든 활성 step은 iteration 600의 첫 density 호출보다 앞에 있고 기존 학습 루프의 데이터 행 보호를 사용한다. [구현](../scripts/run_bonsai_render_guided.py)

## 검증과 보관 A1 분석

- CPU 스모크에서 평행·반대·직교·cosine 0.6·작은 렌더 gradient·영인 Prior gradient, mask shape·dtype·device 검증, 가중치 0인 행의 렌더 gradient 보존, 기존 Adam moment와 변수 업데이트를 확인했다. [CPU 결과](../runs/NCSN-refinement-smoke-j2ovzh0z/results.json)
- 같은 초기 PLY·checkpoint·고정 Ray, seed 0, 8/37 뷰, optimizer 설정 및 기본 density control을 확인했다. 기존 A0/A1 보관 실행의 입력 PLY와 설정도 해시로 대조했다. 같은 seed에서도 기존 GPU 재실행의 결과 차이가 있었으므로 G0와 G1을 이번 비교에서 함께 재측정한다. [계획 및 보관 비교 감사](../runs/bonsai-prior-schedule-qwb20xh5/plan.json)
- 보관 A1 NPZ의 동일 iteration gradient를 고정한 채 Gate 가중치를 다시 계산했다. 전체 행 중 적용 비율의 step 중앙값은 r=1 약 27.1%, r=2 31.1%였다. Soft 가중치의 전체 행 평균을 step 중앙값으로 집계하면 각각 0.126, 0.147이었다. 이 재계산은 당시 상태의 선택 특성만 나타낸다. 새 Gaussian 위치, Adam 이동과 평가 뷰 회복은 실제 Gate 학습으로 측정한다. [보관 replay CSV](../runs/bonsai-gradient-agreement-analysis-vl8e_tpl/archived_gate_replay.csv) · [분포 그래프](../runs/bonsai-gradient-agreement-analysis-vl8e_tpl/gradient_distributions.pdf)

## GPU 실행 및 평가

Codex 셸은 CUDA를 감지하지 못해 스모크가 학습 전에 종료됐다. RTX A5000에서 스모크의 G1/G2/G3 각 10·20 iteration에 NPZ가 기록되고 G0의 Prior 로그가 비어 있는지 분석기로 확인한다. 전체 실행은 r=1·r=2 각각 1,000 iterations를 학습한다. `GPU comparison:` 경로 아래 `config.json`, `comparison.json`, 모델별 `results.json`, `position_prior.jsonl`, `position_diagnostics/*.npz`를 보존한다. [Codex 실행 로그](../runs/bonsai-prior-schedule-qwb20xh5/local-smoke-launch.log) · [GPU 명령](../README.md#bonsai-gradient-agreement)

분석기는 G2/G3를 G0와 G1 각각에 대해 비교해 PSNR·SSIM, 37뷰 차이, 중앙값·5번째 백분위·최악 뷰, 실제 Adam 변위, cosine 및 가중치 분포를 출력한다. DSCF5653과 G1의 실제 최악 하락 뷰에서 같은 GT와 오차 눈금으로 G0~G3를 비교한다. 기준을 충족한 GPU 결과로 이득과 안정성을 판단한다. 현재 보관 자료에서 확인된 것은 Gradient 충돌과 가중치 분포이며, 기하 정확도와 특정 뷰에 대한 인과 효과는 검증 범위 밖이다.

G2·G3는 적용 행의 선택과 유효 Prior 크기를 함께 바꾼다. 두 Gate가 성능을 개선하는 경우에도 방향에 따른 선택 효과와 전반적인 Prior 약화의 효과는 이 네 군에서 분리되지 않는다. 변위와 cosine은 학습 뷰의 같은 step에서 측정하며, 특정 held-out 픽셀의 변화에 인과적으로 귀속할 수 없다.

## RTX A5000 스모크 결과

`gpu-pmw2ijzc`에서 r=2 G0~G3를 30 iterations 동안 완료했다. G0는 Prior 파일을 생성하지 않았고, G1/G2/G3는 각각 iteration 10·20에 4,096행의 NPZ를 기록했다. 독립 계산으로 cosine·가중치와 최종 Prior gradient를 대조했다. Hard Gate가 적용한 행은 38.7%·50.8%였고 Soft Gate의 전체 행 평균 가중치는 0.181·0.281이었다. 30-iteration 결과는 실행과 계측 검증에 사용한다. [스모크 GPU 비교](../runs/bonsai-prior-schedule-qwb20xh5/gpu-pmw2ijzc/comparison.json)

스모크의 비교표, 37뷰 CSV, gradient 분포와 실패 뷰 렌더도 분석기로 생성했다. [스모크 보고서](../runs/bonsai-gradient-agreement-analysis-jmyp3lpp/REPORT.md) · [가중치와 변위 CSV](../runs/bonsai-gradient-agreement-analysis-jmyp3lpp/gradient_statistics.csv)
