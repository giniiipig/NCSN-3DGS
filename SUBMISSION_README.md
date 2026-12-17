# 메타버스컴퓨팅 제출용 코드

[시연 영상 보기 (YouTube)](https://youtu.be/-ocHEVk5ePs)

같은 6개 입력에서 NCSN이 관측되지 않은 버스 후면의 외관이나 3D 형상 후보를 만드는 실험이다. 이 브랜치의 `rear_shape_toy/toybus_real_oracle/`에는 보고서의 실험 코드와 직접 호출하는 보조 스크립트만 넣었다.

| 보고서 | 진입 스크립트 |
| --- | --- |
| 4.1 노란 버스 571의 외관 배치 | `audit_571_final_matched_comparison.py`, `render_571_ncsn_candidate_demo.py` |
| 4.2 합성 버스의 3D 형상 | `audit_synthetic_bus.py` |
| 4.3 실제 442의 형상 및 결합 | `audit_442_paper_pilots.py`, `audit_442_shape_vs_render.py` |
| 4.4 442와 빨간 버스 420의 가림 보정 | `audit_442_shared_cov.py`, `audit_442_alpha_only_followup.py`, `audit_420_alpha_transfer.py` |

## 실행 범위와 준비물

- 보고서의 진입 스크립트와 여기서 직접 또는 간접 호출하는 카메라·좌표 정렬·렌더링 도우미만 남겼다. 파일명에 `426`이 들어 있어도 최종 실험에서 공통 도우미로 불러오는 코드는 포함했다.
- Python 3.10 환경과 [requirements.txt](requirements.txt)의 패키지가 필요하다. GPU 실행에는 설치 환경과 맞는 CUDA용 PyTorch가 필요하다.
- 일부 스크립트는 기존 Windows 작업 폴더 `~/Documents/Toybus-Rear-NCSN`를 기준으로 입력을 찾는다. 다른 위치라면 스크립트의 `ROOT`를 환경에 맞춰 바꿔야 한다.
- 실제 장면과 합성 실험의 일부 초기화에는 별도로 확보한 CO3Dv2 Toybus 아카이브(`repo/data/co3dv2/`), 공통 렌더 도우미가 읽는 426 재현 아카이브(`roof426/426_59617_115270_repro.zip`), 단계별 복원·학습 산출물이 필요하다. 저장소는 실험 코드 스냅샷이며, 이 파일들 없이는 처음부터 재현할 수 없다.

데이터셋, 모델 체크포인트, 가상 환경, 실험 로그와 중간 렌더, 제출 PDF 및 영상 파일은 포함하지 않았다.
