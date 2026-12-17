# 메타버스컴퓨팅 제출용 코드

[시연 영상 보기 (YouTube)](https://youtu.be/-ocHEVk5ePs)

같은 6개 입력에서 NCSN이 관측되지 않은 버스 후면의 외관이나 3D 형상 후보를 만드는 실험이다. 이 브랜치의 `rear_shape_toy/toybus_real_oracle/`에는 보고서의 실험 코드와 직접 호출하는 보조 스크립트만 넣었다.

| 보고서 | 진입 스크립트 |
| --- | --- |
| 4.1 노란 버스 571의 외관 배치 | `audit_571_final_matched_comparison.py`, `render_571_ncsn_candidate_demo.py` |
| 4.2 합성 버스의 3D 형상 | `audit_synthetic_bus.py` |
| 4.3 실제 442의 형상 및 결합 | `audit_442_paper_pilots.py`, `audit_442_shape_vs_render.py` |
| 4.4 442와 빨간 버스 420의 가림 보정 | `audit_442_shared_cov.py`, `audit_442_alpha_only_followup.py`, `audit_420_alpha_transfer.py` |

실험 환경은 Python 3.10, PyTorch, NumPy, SciPy, Pillow였다. 원래 실험 폴더 구조에서 실행했으며, 실제 장면의 평가는 별도로 구한 CO3Dv2 입력 및 기존 복원 결과(`pretrained_adaptation/`의 단계별 파일)가 필요하다. 합성 실험 코드도 기존 프로젝트의 카메라·렌더 도우미를 불러온다. 따라서 이 브랜치는 실행 코드의 제출용 스냅샷이며, 데이터 없이 바로 실행되는 독립 설치본은 아니다.

데이터셋, 모델 체크포인트, 가상 환경, 중간 산출물과 보고서/영상은 넣지 않았다.
