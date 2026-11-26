# NCSN 기반 3D Gaussian Splatting 연구 아카이브

희소 뷰 3DGS에서 NCSN을 이용한 기존 SfM 위치 보정과 신규 Gaussian 중심 생성을 검증한 저장소다. **실험을 찾으려면 [RESEARCH_INDEX.md](RESEARCH_INDEX.md)에서 시작한다.** 각 행에서 연구 질문, 비교군, 실행 코드, 결과·체크포인트 위치, 판정과 다음 실험을 확인할 수 있다.

| 연구 | 범위 |
|---|---|
| [과거 연구](RESEARCH_INDEX.md#과거-연구) | Bonsai/Kitchen의 SfM 위치 보정, ray 공분산, 렌더 prior, densification, 장면 전이 |
| [선행 연구](RESEARCH_INDEX.md#선행-연구) | Toybus 범주 prior, Voxel 후보 보정, 6·12·24뷰 학습 소스 |
| [본 연구](RESEARCH_INDEX.md#본-연구) | Toybus Conditional NCSN 직접 생성, Oracle Score 증류, 최종 E, Geometry Gate 및 탐색 렌더링 |
| [보조 연구](RESEARCH_INDEX.md#보조-연구) | Oracle 위치·색상 삽입, 가시성 재평가, 24뷰 SfM 후보의 효용 |
| [실패 원인 분석](RESEARCH_INDEX.md#실패-원인-분석) | Score와 ALD, 입력 정규화, 단일 객체 fit, 학습 좌표 범위의 근거 |

[현재 상태와 인계](HANDOFF.md) · [실행 ID로 찾기](docs/RUN_REGISTRY.md) · [기존 실행 명령과 환경](LEGACY_RUNBOOK.md) · [연구 명세](NCSN_3DGS_RESEARCH_SPEC.md)
