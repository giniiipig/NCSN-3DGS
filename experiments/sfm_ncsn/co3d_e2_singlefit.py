"""Single-object fit test for the frozen Toybus E2 Conditional NCSN architecture."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/sfm_ncsn"))

import numpy as np
import torch
from scipy.spatial import cKDTree

from co3d_e2_data import checked, encode_input, read
from co3d_e2_eval import batch_condition
from co3d_e2_basic_distribution import metrics, oracle_score, sha256 as hash_file
from final_validation import file_record, write_json
from ncsn.conditional_points import (
    ConditionalPointScore, SIGMAS, STEPS_PER_LEVEL, STEP_FACTOR,
    noise_loss, score_from_noise,
)

OBJECT = "104_12348_21852"
K = 128
BATCH = 8
LR = 0.001
UPDATES = 6000
SAVE_EVERY = 1200
MODEL_SEED = 0
DATA_SEED = 3
PROBE_SEED = 901
SEEDS = (0, 1, 2)
THRESHOLD = 0.08
MANIFEST = ROOT / "runs/co3dv2_toybus_e2/data_manifest.json"
E2_PROTOCOL = ROOT / "runs/co3dv2_toybus_e2/protocol.json"
OLD_CONDITIONAL_CHECKPOINT = ROOT / "runs/co3dv2_toybus_e2/training/conditional/step_6000.pth"
BASIC_RUN = ROOT / "runs/co3dv2_toybus_e2_basic_distribution"
OUT_DEFAULT = ROOT / "runs/co3dv2_toybus_e2_singlefit"

PRE_REGISTERED_GATES = {
    "score_learning": {
        "endpoint_step": 6000,
        "dsm_vs_zero": "At least 9 of 12 sigma levels have lower fixed-probe epsilon MSE than step 0, and mean MSE over the four smallest sigmas is lower than step 0.",
        "small_sigma_denoising": "Mean single-denoise distance gain over the four smallest sigmas is positive at step 6000.",
    },
    "generation": {
        "reference": "Existing single-object Oracle ALD from basic_distribution, reused without regeneration.",
        "mean_metrics": {
            "generated_to_target_mean_max": 0.036202111725334045,
            "precision_min": 0.9817708333333334,
            "recall_min": 0.17966798883502277,
            "f_score_min": 0.3037285713596845,
            "chamfer_l1_max": 0.19714166214055248,
        },
        "seed_consistency": "At least 2 of 3 seeds have generated-to-target mean distance no greater than the existing Oracle ALD mean across seeds.",
    },
    "interpretation": "Both score-learning and generation gates are required to claim single-object distribution learning and generation capability. Gates are fixed before training and are diagnostics, not evidence of cross-object generalization.",
}


def check(ok: bool, message: str):
    if not ok:
        raise RuntimeError(message)


def csv_write(path: Path, rows: list[dict]):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def csv_read(path: Path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def checked_npz(entry):
    path = ROOT / entry["path"]
    check(file_record(path) == entry, f"Input digest mismatch: {path}")
    return path


def load_inputs():
    manifest = read(MANIFEST)
    rows = [r for r in manifest["splits"]["train"] if r["object"] == OBJECT]
    check(len(rows) == 1 and rows[0]["status"] == "ok", "Registered object is not a valid Train anchor")
    entry = rows[0]
    obs_path = checked_npz(entry["observation"])
    target_path = checked_npz(entry["target"])
    with np.load(obs_path) as z:
        scene = {k: z[k] for k in z.files}
    with np.load(target_path) as z:
        target = z["target"].astype(np.float32)
    check(scene["xyz"].shape == (entry["point_count"], 3), "Unexpected sparse XYZ shape")
    check(target.shape == (entry["target_count"], 3) == (2269, 3), "Unexpected target pool shape")
    check(np.isfinite(scene["xyz"]).all() and np.isfinite(target).all(), "Nonfinite input coordinates")
    return manifest, entry, scene, target, obs_path, target_path


def frozen_oracle():
    p = BASIC_RUN / "frozen_samples.npz"
    c = BASIC_RUN / "ald_trajectories.csv"
    d = BASIC_RUN / "direct_generation.csv"
    check(p.is_file() and c.is_file() and d.is_file(), "Basic-distribution oracle artifacts are missing")
    with np.load(p) as z:
        samples = {k: z[k].astype(np.float32) for k in z.files}
    check(len(samples) == 12, "Unexpected frozen basic-distribution sample schema")
    for seed in SEEDS:
        for arm in ("initial_noise", "oracle_ald", "target_direct"):
            arr = samples[f"seed_{seed}_{arm}"]
            check(arr.shape == (K, 3) and np.isfinite(arr).all(), f"Invalid reused {arm}, seed={seed}")
    return samples, csv_read(c), csv_read(d)


def build_identity(entry, scene, target, obs_path, target_path):
    model_source = ROOT / "ncsn/conditional_points.py"
    runner = Path(__file__).resolve()
    protocol = read(E2_PROTOCOL)
    expected = {"steps": UPDATES, "batch": BATCH, "lr": LR, "seed": MODEL_SEED,
                "data_noise_seed": DATA_SEED, "sigmas": list(SIGMAS),
                "ald_steps": STEPS_PER_LEVEL, "ald_step_factor": STEP_FACTOR, "K": K,
                "evaluation_seeds": list(SEEDS)}
    for key, value in expected.items():
        check(protocol[key] == value, f"Locked E2 setting mismatch at {key}")
    return {
        "experiment": "co3dv2_toybus_e2_singlefit",
        "object": OBJECT,
        "condition": entry["condition"],
        "input_views": entry["views"],
        "sparse_point_count": int(len(scene["xyz"])),
        "target_count": int(len(target)),
        "target_definition": "Existing E2 target pool: reference points >=0.12 normalized distance from SfM, deduplicated at 0.045 voxel.",
        "model_source_sha256": hash_file(model_source),
        "runner_sha256": hash_file(runner),
        "support_source_sha256": {
            str(path.relative_to(ROOT)): hash_file(path)
            for path in (ROOT / "experiments/sfm_ncsn/co3d_e2_data.py",
                         ROOT / "experiments/sfm_ncsn/co3d_e2_eval.py",
                         ROOT / "experiments/sfm_ncsn/co3d_e2_basic_distribution.py")
        },
        "previous_conditional_checkpoint": file_record(OLD_CONDITIONAL_CHECKPOINT),
        "manifest_sha256": hash_file(MANIFEST),
        "protocol_sha256": hash_file(E2_PROTOCOL),
        "observation": file_record(obs_path),
        "target": file_record(target_path),
        "basic_distribution_oracle": {
            "samples_sha256": hash_file(BASIC_RUN / "frozen_samples.npz"),
            "trajectories_sha256": hash_file(BASIC_RUN / "ald_trajectories.csv"),
            "direct_samples_sha256": hash_file(BASIC_RUN / "direct_generation.csv"),
        },
        "architecture": "ConditionalPointScore(conditional=True), unchanged from E2",
        "optimizer": "Adam",
        "batch_size": BATCH,
        "learning_rate": LR,
        "updates": UPDATES,
        "checkpoint_steps": [0, 1200, 2400, 3600, 4800, 6000],
        "model_seed": MODEL_SEED,
        "data_target_noise_seed": DATA_SEED,
        "sigma_schedule": list(SIGMAS),
        "ald_steps_per_level": STEPS_PER_LEVEL,
        "ald_step_factor": STEP_FACTOR,
        "generation_count": K,
        "evaluation_seeds": list(SEEDS),
        "distance_threshold": THRESHOLD,
        "filtering": False,
        "test_accessed": False,
        "validation_accessed": False,
        "e3_run": False,
    }


def new_output(path: Path):
    check(path.resolve().is_relative_to(ROOT / "runs") and path.resolve() != ROOT / "runs",
          "Output must be a dedicated directory under project runs/")
    if path.exists():
        check(not any(path.iterdir()), f"Refusing to overwrite non-empty experiment output {path}")
    else:
        path.mkdir(parents=True)
    return path.resolve()


def preregistered_config(identity):
    return {
        "experiment": "E2 single-object score learning and generation ability",
        "identity": identity,
        "criteria_locked_before_training": PRE_REGISTERED_GATES,
        "prior_results_used_to_set_criteria": {
            "target_direct": {"precision": 1.0, "recall": 0.2732481269281622,
                              "f_score": 0.4292133823271503, "chamfer_l1": 0.13443720810590973,
                              "generated_to_target_mean": 0.0},
            "cached_oracle_ald": {"precision": 0.9817708333333334, "recall": 0.17966798883502277,
                                  "f_score": 0.3037285713596845, "chamfer_l1": 0.19714166214055248,
                                  "generated_to_target_mean": 0.036202111725334045},
            "old_mult-object_conditional": {"precision": 0.028645833333333332,
                                            "recall": 0.004113412663434699,
                                            "f_score": 0.007077639320903262,
                                            "chamfer_l1": 1.8302834820963525,
                                            "generated_to_target_mean": 1.3310706614228633},
        },
        "notes": [
            "Target-direct precision and generated-to-target distance are tautological because the sample is drawn from and scored against the same finite pool.",
            "Oracle uses the target pool directly and is a pointwise marginal score; NCSN predicts the point-set joint score.",
            "This is a deliberate single-object fit, not a generalization test.",
        ],
    }


def preflight(output: Path):
    manifest, entry, scene, target, obs_path, target_path = load_inputs()
    samples, oracle_trace, direct = frozen_oracle()
    identity = build_identity(entry, scene, target, obs_path, target_path)
    output = new_output(output)
    config = preregistered_config(identity)
    write_json(output / "config.json", config)

    torch.set_num_threads(1)
    torch.manual_seed(MODEL_SEED)
    model = ConditionalPointScore(conditional=True).cpu().train()
    target_tensor = torch.from_numpy(target)
    cond_np = encode_input(scene)
    condition = batch_condition([cond_np] * BATCH, "cpu")
    rng = torch.Generator(device="cpu").manual_seed(DATA_SEED)
    chosen = torch.stack([torch.randperm(len(target_tensor), generator=rng)[:K] for _ in range(BATCH)])
    clean = target_tensor[chosen]
    sigma = torch.full((BATCH,), float(SIGMAS[7]))
    eps = torch.randn(clean.shape, generator=rng)
    before = scene["xyz"].copy()
    loss = noise_loss(model, clean, sigma, eps, condition)
    check(torch.isfinite(loss), "CPU preflight DSM is nonfinite")
    loss.backward()
    grad_norm = float(torch.sqrt(sum((p.grad.detach().square().sum() for p in model.parameters() if p.grad is not None))))
    check(math.isfinite(grad_norm) and grad_norm > 0, "CPU preflight gradient is missing or invalid")
    check(np.array_equal(before, scene["xyz"]), "Input SfM coordinates were modified")
    probe = samples["seed_0_initial_noise"].copy()
    check(np.array_equal(probe, samples["seed_0_initial_noise"]), "Cached initial noise changed")
    check(len([r for r in oracle_trace if r["arm"] == "oracle"]) == len(SEEDS) * len(SIGMAS),
          "Cached oracle trajectory row count mismatch")
    check(len(direct) == 9, "Cached direct/oracle result table changed")
    report = {
        "status": "CPU_PREFLIGHT_PASSED_GPU_PENDING",
        "object": OBJECT,
        "sparse_xyz_shape": list(scene["xyz"].shape),
        "target_shape": list(target.shape),
        "condition_shapes": {name: list(getattr(condition, name).shape) for name in condition._fields},
        "model_parameters": int(sum(p.numel() for p in model.parameters())),
        "cpu_forward_backward": {"loss": float(loss.detach()), "gradient_norm": grad_norm,
                                 "finite": True, "optimizer_update_performed": False},
        "reused_oracle": {"artifact": str((BASIC_RUN / "frozen_samples.npz").relative_to(ROOT)),
                          "sha256": identity["basic_distribution_oracle"]["samples_sha256"],
                          "seeds": list(SEEDS), "point_count_each": K},
        "input_unchanged": True,
        "test_validation_e3_accessed": False,
        "training_performed": False,
    }
    write_json(output / "preflight.json", report)
    write_json(output / "SUMMARY.json", {"status": report["status"], "results": None,
                                          "criteria_locked": PRE_REGISTERED_GATES,
                                          "reason": "GPU training and checkpoint evaluation have not run."})
    write_pending_report(output, config, report)
    write_reproduce(output)
    print(json.dumps(report, indent=2), flush=True)


def write_pending_report(output: Path, config: dict, preflight_record: dict):
    txt = f'''# E2 단일 객체 NCSN 학습 능력 검증

## 상태

CPU 사전 검증 통과. GPU smoke, 6,000-update 학습, 6개 checkpoint 평가 및 실제 결과는 **pending**이다. 이 문서는 GPU 평가 완료 후 같은 runner가 실측 결과로 갱신한다.

## 목적과 가설

다중 객체 조건부 학습의 어려움을 제거하고 기존 E2 Conditional NCSN이 하나의 고정 Toybus deficit target 분포에서 Score field를 적합하고 독립 Gaussian Noise로부터 신규 128점을 생성하는지 검증한다. 이는 의도적인 단일 객체 fit 실험이며 객체 일반화 검증이 아니다.

## 사전 선택 객체 및 데이터

E2 basic_distribution에서 결과를 확인한 뒤 고른 것이 아니라, 해당 Oracle 진단의 사전등록 객체 `{OBJECT}`를 그대로 사용한다. 동일한 anchor 6-view 조건과 고정 E2 정규화를 유지한다. SfM 입력 {preflight_record['sparse_xyz_shape'][0]}점, 실제 기존 Deficit Target Pool {preflight_record['target_shape'][0]}점이다. 타깃은 입력 SfM 최근접 거리가 0.12 이상인 참조점을 0.045 voxel로 deduplicate한 배열이다. 사진측량 reference proxy이며 독립 표면 GT가 아니다.

## 방법 및 통제

ConditionalPointScore 구조·RGB/SfM/카메라 조건, DSM, Adam lr=0.001, batch=8, 초기화 seed=0, target/noise stream seed=3, 6,000 updates, σ 6→0.02의 기존 12 levels, ALD 16 updates/level 및 step factor 0.1을 유지한다. 바꾸는 요인은 학습 객체 수(95개에서 1개)다. Checkpoint는 0/1200/2400/3600/4800/6000에 저장한다.

기존 Oracle ALD와 target-direct seed 0/1/2 결과를 그대로 재사용한다. 새 Conditional ALD도 기존 frozen 초기 Gaussian과 CPU noise stream으로 같은 초기점 및 z 난수를 재생한다. 모든 점수는 필터링 전, target pool을 기준으로 계산한다.

## 결과 확인 전에 고정한 판정 기준

전체 기준은 `config.json`의 `criteria_locked_before_training`에 기록했다. Score 학습은 step 0 대비 DSM ε-MSE가 12개 중 최소 9개 σ에서 낮아지고, 가장 작은 네 σ 평균도 낮아지며, 6000-step 단일 denoising의 가장 작은 네 σ 평균 거리 개선이 양수여야 한다. 생성 gate는 6000-step 3-seed 평균이 사전 측정 Oracle 평균(거리 ≤0.0362021, Precision ≥0.981771, Recall ≥0.179668, F-score ≥0.303729, Chamfer L1 ≤0.197142)을 모두 만족하고, 세 seed 중 2개 이상에서 생성→target 거리가 Oracle seed 평균 이하인 경우다. 두 gate가 모두 통과해야 단일 객체 Score 학습과 직접 생성의 증거로 판정한다. 이는 일반화나 3DGS 성능 기준이 아니다.

Target 직접표본은 같은 유한 pool에서 추출·평가해 Precision 1 및 생성→target 거리 0이 정의상 발생한다. 따라서 이 수치는 분포를 완벽하게 재현하는 독립 baseline이 아니라 finite-pool reference다. Oracle은 target을 직접 쓰는 점별 marginal score이고 NCSN은 joint point-set score이므로 그 차이는 학습 오차와 같지 않다.

## CPU 사전 검증

Forward/backward, finite loss 및 비영 gradient, condition tensor shape, input SfM 불변성, source/target/checkpoint 해시, frozen Oracle 산출물 schema와 0.08 기준을 확인했다. CPU optimizer update는 하지 않았다. 결과는 `preflight.json`에 기록한다.

## GPU 결과

**Pending.** 아직 측정 결과가 없다. 체크포인트별 DSM·Score, ALD 생성 및 기준 gate는 사용자 GPU 실행 후 평가한다.

## 재현 및 결과 해석

실행 명령은 `REPRODUCE.md`에 있다. 단일 객체 성공은 다중 객체 성능이나 Validation/Test 일반화를 의미하지 않는다. 생성 실패 시 Score fit 부족, condition 경로 차이, Oracle joint/marginal 정의 차이를 결과와 함께 구분하며 추가 학습 또는 E3는 이 실험 범위 밖이다.
'''
    (output / "REPORT.md").write_text(txt)


def write_reproduce(output: Path):
    text = f'''# E2 singlefit 재현

## 1. GPU 환경 및 smoke

```bash
cd {ROOT}
source /usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/activate
export PYTHONPATH=/usr/lib/python3/dist-packages
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLCONFIGDIR=/tmp/e2-singlefit-mpl
set -o pipefail
PYTHON=/usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/python
OUT=runs/co3dv2_toybus_e2_singlefit
nvidia-smi
"$PYTHON" -B -u experiments/sfm_ncsn/co3d_e2_singlefit.py gpu-smoke --output "$OUT" --device cuda 2>&1 | tee "$OUT/gpu_smoke.log"
```

## 2. 학습

```bash
"$PYTHON" -B -u experiments/sfm_ncsn/co3d_e2_singlefit.py train --output "$OUT" --device cuda 2>&1 | tee "$OUT/train.log"
```

중단된 경우 같은 명령에 `--resume`을 붙인다. 마지막 저장 checkpoint(0/1200 간격)에서 모델·Adam·전용 데이터/noise RNG를 복원한다. 완성된 6000-step 학습은 재시작을 막는다.

## 3. checkpoint 평가

```bash
"$PYTHON" -B -u experiments/sfm_ncsn/co3d_e2_singlefit.py evaluate --output "$OUT" --device cuda 2>&1 | tee "$OUT/evaluate.log"
```

이 평가는 CUDA NCSN 추론을 사용하지만 데이터 구축·학습은 반복하지 않는다. 기존 Oracle ALD 표본/궤적을 입력 해시 확인 후 재사용한다. 결과 파일 및 gate는 `SUMMARY.json`, `REPORT.md`, `score_diagnostics.csv`, `ald_trajectories.csv`, `direct_generation.csv`, `checkpoint_summary.csv`, `trajectory_points.npz`, `figures/`에 기록한다.

## 파일 무결성 및 잠금 범위

입력 conditional checkpoint `runs/co3dv2_toybus_e2/training/conditional/step_6000.pth`는 학습에 사용하지 않는다. 새 초기 모델은 seed 0에서 처음부터 생성한다. Train 객체 1개의 기존 condition/target만 로드하며 Validation, 잠금 Test, E3는 접근하지 않는다. 매 단계의 identity와 checkpoint SHA-256을 저장한다.
'''
    (output / "REPRODUCE.md").write_text(text)


def preflight_only(args):
    output = args.output if args.output.is_absolute() else ROOT / args.output
    preflight(output)


def save_checkpoint(path: Path, model, optimizer, rng, step, identity, elapsed):
    state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
             "data_rng": rng.get_state(), "torch_rng": torch.get_rng_state(),
             "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
             "step": int(step), "identity": identity, "elapsed_s": float(elapsed)}
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def sampled_batch(target_tensor, condition, rng, device):
    rows, conditions = [], []
    for _ in range(BATCH):
        ids = torch.randperm(len(target_tensor), generator=rng)[:K]
        rows.append(target_tensor[ids])
        conditions.append(condition)
    clean = torch.stack(rows).to(device)
    cond = batch_condition(conditions, device)
    sigma_ids = torch.randint(len(SIGMAS), (BATCH,), generator=rng)
    sigma = torch.tensor(SIGMAS, dtype=clean.dtype, device=device)[sigma_ids.to(device)]
    eps = torch.randn(clean.shape, generator=rng).to(device)
    return clean, cond, sigma, eps


def one_update(model, optimizer, target_tensor, condition, rng, device):
    clean, cond, sigma, eps = sampled_batch(target_tensor, condition, rng, device)
    optimizer.zero_grad(set_to_none=True)
    loss = noise_loss(model, clean, sigma, eps, cond)
    check(bool(torch.isfinite(loss)), "Nonfinite DSM loss during update")
    loss.backward()
    grad_sq = sum(p.grad.detach().square().sum() for p in model.parameters() if p.grad is not None)
    check(bool(torch.isfinite(grad_sq)) and float(grad_sq) > 0, "Invalid model gradient")
    optimizer.step()
    return float(loss.detach()), float(torch.sqrt(grad_sq.detach()))


def load_training_data():
    _, entry, scene, target, _, _ = load_inputs()
    return entry, scene, target, encode_input(scene)


def gpu_smoke(output: Path, device: torch.device):
    check(device.type == "cuda", "gpu-smoke requires CUDA")
    check((output / "preflight.json").is_file(), "Run CPU preflight before GPU smoke")
    smoke_dir = output / "gpu_smoke"
    check(not smoke_dir.exists(), "gpu_smoke output already exists; refusing overwrite")
    smoke_dir.mkdir()
    torch.set_num_threads(1)
    torch.manual_seed(MODEL_SEED)
    model = ConditionalPointScore(conditional=True).to(device).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    _, _, target, cond_np = load_training_data()
    target_tensor = torch.from_numpy(target)
    cond = cond_np
    rng = torch.Generator(device="cpu").manual_seed(DATA_SEED)
    identity = {"kind": "separate_20_update_smoke", "model_seed": MODEL_SEED,
                "data_seed": DATA_SEED, "model_sha256": hash_file(ROOT / "ncsn/conditional_points.py")}
    save_checkpoint(smoke_dir / "step_0.pth", model, optimizer, rng, 0, identity, 0.)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    log = []
    for step in range(1, 21):
        loss, grad = one_update(model, optimizer, target_tensor, cond, rng, device)
        row = {"step": step, "dsm": loss, "gradient_norm": grad, "elapsed_s": perf_counter() - start}
        log.append(row)
        print(json.dumps(row), flush=True)
    save_checkpoint(smoke_dir / "step_20.pth", model, optimizer, rng, 20, identity, perf_counter() - start)
    write_json(smoke_dir / "complete.json", {
        "status": "complete", "updates": 20, "finite": True, "checkpoint_steps": [0, 20],
        "elapsed_s": perf_counter() - start, "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device), "log": log,
    })


def train(output: Path, device: torch.device, resume=False):
    check(device.type == "cuda", "The 6000-update fit must be run in the user's CUDA terminal")
    check((output / "preflight.json").is_file(), "Run CPU preflight first")
    check((output / "gpu_smoke/complete.json").is_file(), "Complete GPU smoke before training")
    train_dir = output / "checkpoints"
    train_dir.mkdir(exist_ok=True)
    complete_path = output / "training_complete.json"
    check(not complete_path.exists(), "Training is already complete")
    _, entry, scene, target, _, _ = load_inputs()
    _, oracle_trace, _ = frozen_oracle()
    identity = read(output / "config.json")["identity"]
    torch.set_num_threads(1)
    torch.manual_seed(MODEL_SEED)
    model = ConditionalPointScore(conditional=True).to(device).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    rng = torch.Generator(device="cpu").manual_seed(DATA_SEED)
    last, elapsed_before = 0, 0.
    if resume:
        paths = sorted(train_dir.glob("step_*.pth"), key=lambda p: int(p.stem.split("_")[1]))
        check(bool(paths), "No checkpoint is available for resume")
        state = torch.load(paths[-1], map_location="cpu", weights_only=True)
        check(state["identity"] == identity, "Checkpoint identity mismatch")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        rng.set_state(state["data_rng"])
        if state.get("torch_rng") is not None:
            torch.set_rng_state(state["torch_rng"])
        if device.type == "cuda" and state.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        last, elapsed_before = int(state["step"]), float(state["elapsed_s"])
    else:
        check(not any(train_dir.glob("step_*.pth")), "Partial training exists; use --resume")
        save_checkpoint(train_dir / "step_0.pth", model, optimizer, rng, 0, identity, 0.)
    _, _, target, cond_np = load_training_data()
    target_tensor = torch.from_numpy(target)
    start = perf_counter()
    rows_since_log = []
    log_path = output / "training_progress.jsonl"
    mode = "a" if resume else "w"
    with log_path.open(mode, buffering=1) as stream:
        if resume:
            stream.write(json.dumps({"event": "resume", "from_step": last}) + "\n")
        for step in range(last + 1, UPDATES + 1):
            loss, grad = one_update(model, optimizer, target_tensor, cond_np, rng, device)
            rows_since_log.append(loss)
            if step == last + 1 or step % 100 == 0 or step == UPDATES:
                row = {"step": step, "mean_dsm_since_log": float(np.mean(rows_since_log)),
                       "last_gradient_norm": grad, "elapsed_s": elapsed_before + perf_counter() - start}
                stream.write(json.dumps(row) + "\n")
                print(json.dumps(row), flush=True)
                rows_since_log.clear()
            if step % SAVE_EVERY == 0:
                elapsed = elapsed_before + perf_counter() - start
                p = train_dir / f"step_{step}.pth"
                save_checkpoint(p, model, optimizer, rng, step, identity, elapsed)
                record = {"step": step, "path": str(p.relative_to(ROOT)),
                          "sha256": hash_file(p), "bytes": p.stat().st_size}
                with (output / "checkpoint_manifest.jsonl").open("a", buffering=1) as cf:
                    cf.write(json.dumps(record) + "\n")
    elapsed = elapsed_before + perf_counter() - start
    complete = {"status": "complete", "step": UPDATES, "elapsed_s": elapsed,
                "model_parameters": sum(p.numel() for p in model.parameters()),
                "device": torch.cuda.get_device_name(device),
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
                "checkpoint_steps": [0, 1200, 2400, 3600, 4800, 6000],
                "checkpoints": [{"path": str(p.relative_to(ROOT)), "sha256": hash_file(p), "bytes": p.stat().st_size}
                                for p in sorted(train_dir.glob("step_*.pth"), key=lambda q: int(q.stem.split("_")[1]))]}
    write_json(complete_path, complete)
    print(json.dumps(complete, indent=2), flush=True)


def stable_noise_stream(seed: int, cached_initial: np.ndarray, device):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x0 = torch.randn((1, K, 3), generator=gen) * SIGMAS[0]
    check(np.array_equal(x0[0].numpy(), cached_initial), f"Seed {seed} initial noise differs from cached Oracle run")
    z_rows = []
    for _ in SIGMAS:
        z_rows.append([torch.randn((1, K, 3), generator=gen) for _ in range(STEPS_PER_LEVEL)])
    return x0.to(device), z_rows


@torch.inference_mode()
def generate_checkpoint(model, condition, target, cached, seed, device, checkpoint_step):
    x, z_rows = stable_noise_stream(seed, cached[f"seed_{seed}_initial_noise"], device)
    encoded = model.encode(condition)
    means = torch.from_numpy(target.astype(np.float32)).to(device)
    snapshots = {f"step_{checkpoint_step}_seed_{seed}_initial": x[0].detach().cpu().numpy()}
    metric_rows, score_rows = [], []
    for level_i, sigma_value in enumerate(SIGMAS):
        sigma = x.new_full((1,), float(sigma_value))
        for z in z_rows[level_i]:
            z = z.to(device)
            eps_hat = model.predict(x, sigma, encoded)
            x = x + .5 * (STEP_FACTOR * sigma.reshape(1, 1, 1).square()) * score_from_noise(eps_hat, sigma) + math.sqrt(STEP_FACTOR) * sigma.reshape(1, 1, 1) * z
        x_np = x[0].detach().cpu().numpy().astype(np.float32)
        snapshots[f"step_{checkpoint_step}_seed_{seed}_sigma_{level_i:02d}"] = x_np
        row = {"checkpoint_step": checkpoint_step, "seed": seed, "arm": "singlefit_ncsn",
               "level_index": level_i, "sigma": float(sigma_value), **metrics(x_np, target)}
        metric_rows.append(row)

        # Compare both vector fields at exactly the same endpoint coordinates.
        ncsn_score = score_from_noise(model.predict(x, sigma, encoded), sigma)
        oracle = oracle_score(x, float(sigma_value), means)
        cosine = torch.nn.functional.cosine_similarity(ncsn_score, oracle, dim=-1)
        score_rows.append({
            "checkpoint_step": checkpoint_step, "seed": seed, "level_index": level_i,
            "sigma": float(sigma_value), "location": "same NCSN ALD endpoint coordinates",
            "score_cosine_mean": float(cosine.mean()),
            "ncsn_score_norm_mean": float(torch.linalg.vector_norm(ncsn_score, dim=-1).mean()),
            "oracle_score_norm_mean": float(torch.linalg.vector_norm(oracle, dim=-1).mean()),
            "sigma_ncsn_score_norm_mean": float((sigma * torch.linalg.vector_norm(ncsn_score, dim=-1)).mean()),
            "sigma_oracle_score_norm_mean": float((sigma * torch.linalg.vector_norm(oracle, dim=-1)).mean()),
        })
    return metric_rows, score_rows, snapshots


@torch.inference_mode()
def score_probe(model, condition, target):
    rng = torch.Generator(device="cpu").manual_seed(PROBE_SEED)
    target_cpu = torch.from_numpy(target.astype(np.float32))
    ids = torch.randperm(len(target_cpu), generator=rng)[:K]
    clean = target_cpu[ids].unsqueeze(0)
    eps = torch.randn(clean.shape, generator=rng)
    encoded = model.encode(batch_condition([condition], next(model.parameters()).device))
    device = next(model.parameters()).device
    clean, eps = clean.to(device), eps.to(device)
    rows = []
    means = torch.from_numpy(target.astype(np.float32)).to(device)
    for sigma_value in SIGMAS:
        sigma = clean.new_full((1,), float(sigma_value))
        noisy = clean + sigma.reshape(1, 1, 1) * eps
        pred = model.predict(noisy, sigma, encoded)
        oracle = oracle_score(noisy, float(sigma_value), means)
        oracle_eps = -sigma.reshape(1, 1, 1) * oracle
        zero = torch.zeros_like(eps)
        rows.append({
            "checkpoint_step": int(getattr(model, "_audit_step", -1)),
            "sigma": float(sigma_value),
            "ncsn_epsilon_mse_per_coordinate": float((pred - eps).square().mean()),
            "ncsn_dsm_loss_sum_xyz": float((pred - eps).square().sum(-1).mean()),
            "zero_epsilon_mse_per_coordinate": float((zero - eps).square().mean()),
            "oracle_epsilon_mse_per_coordinate": float((oracle_eps - eps).square().mean()),
            "ncsn_vs_oracle_epsilon_mse": float((pred - oracle_eps).square().mean()),
            "ncsn_oracle_score_cosine": float(torch.nn.functional.cosine_similarity(
                score_from_noise(pred, sigma).reshape(-1, 3), oracle.reshape(-1, 3), dim=-1).mean()),
            "ncsn_score_norm_mean": float(torch.linalg.vector_norm(score_from_noise(pred, sigma), dim=-1).mean()),
            "oracle_score_norm_mean": float(torch.linalg.vector_norm(oracle, dim=-1).mean()),
            "sigma_ncsn_score_norm_mean": float((sigma * torch.linalg.vector_norm(score_from_noise(pred, sigma), dim=-1)).mean()),
            "sigma_oracle_score_norm_mean": float((sigma * torch.linalg.vector_norm(oracle, dim=-1)).mean()),
            "single_denoise_distance_gain": float(cKDTree(target).query(noisy[0].cpu().numpy())[0].mean()
                - cKDTree(target).query((noisy - sigma.reshape(1,1,1)*pred)[0].cpu().numpy())[0].mean()),
        })
    return rows


def evaluate(output: Path, device: torch.device):
    check((output / "training_complete.json").is_file(), "Complete 6000-update training before evaluation")
    check(not (output / "evaluation_complete.json").exists(), "Evaluation already completed; refusing overwrite")
    manifest, entry, scene, target, _, _ = load_inputs()
    cached, cached_trace, cached_direct = frozen_oracle()
    condition_np = encode_input(scene)
    condition = batch_condition([condition_np], device)
    completed = read(output / "training_complete.json")
    checkpoint_records = completed["checkpoints"]
    expected_steps = [0, 1200, 2400, 3600, 4800, 6000]
    check([int(Path(r["path"]).stem.split("_")[1]) for r in checkpoint_records] == expected_steps,
          "Checkpoint endpoints are incomplete or out of order")
    score_rows, trajectory_rows, direct_rows = [], [], []
    snapshots = {}
    cached_oracle_metrics = [r for r in cached_direct if r["arm"] == "oracle_ald"]
    cached_target_metrics = [r for r in cached_direct if r["arm"] == "target_direct"]
    for row in cached_oracle_metrics + cached_target_metrics:
        direct_rows.append({"checkpoint_step": "cached", **row})
    for row in cached_trace:
        if row["arm"] == "oracle":
            trajectory_rows.append({"checkpoint_step": "cached_oracle", **row})
    target_tensor = torch.from_numpy(target)
    for record in checkpoint_records:
        path = ROOT / record["path"]
        check(hash_file(path) == record["sha256"], f"Checkpoint SHA mismatch: {path}")
        state = torch.load(path, map_location="cpu", weights_only=True)
        step = int(state["step"])
        check(state["identity"] == read(output / "config.json")["identity"], "Checkpoint identity mismatch")
        model = ConditionalPointScore(conditional=True).to(device)
        model.load_state_dict(state["model"])
        model.eval()
        model._audit_step = step
        score_rows.extend(score_probe(model, condition_np, target))
        for seed in SEEDS:
            rows, path_scores, point_arrays = generate_checkpoint(model, condition, target, cached, seed, device, step)
            trajectory_rows.extend(rows)
            score_rows.extend(path_scores)
            snapshots.update(point_arrays)
            final = point_arrays[f"step_{step}_seed_{seed}_sigma_{len(SIGMAS)-1:02d}"]
            direct_rows.append({"checkpoint_step": step, "object": OBJECT, "seed": seed,
                                "arm": "singlefit_ncsn", "point_count": len(final), **metrics(final, target)})
        print(f"Evaluated checkpoint step {step}", flush=True)

    out = output
    csv_write(out / "score_diagnostics.csv", score_rows)
    csv_write(out / "ald_trajectories.csv", trajectory_rows)
    csv_write(out / "direct_generation.csv", direct_rows)
    np.savez_compressed(out / "trajectory_points.npz", **snapshots)
    checkpoint_rows = []
    for step in expected_steps:
        rs = [r for r in direct_rows if r.get("checkpoint_step") == step]
        sc = [r for r in score_rows if r.get("checkpoint_step") == step and "ncsn_epsilon_mse_per_coordinate" in r]
        tr = [r for r in trajectory_rows if r.get("checkpoint_step") == step]
        four_small = sorted(float(x["sigma"]) for x in sc)[:4]
        # SIGMAS descend, so use the last four entries of the ordered schedule.
        small_sigmas = set(float(x) for x in SIGMAS[-4:])
        small_score = [r for r in sc if float(r["sigma"]) in small_sigmas]
        checkpoint_rows.append({
            "checkpoint_step": step,
            **{f"mean_{key}": float(np.mean([float(r[key]) for r in rs])) for key in
               ("precision", "recall", "f_score", "chamfer_l1", "generated_to_target_mean", "radius_rms", "pairwise_nn_mean")},
            "seed_distance_le_oracle_mean": sum(float(r["generated_to_target_mean"]) <= PRE_REGISTERED_GATES["generation"]["mean_metrics"]["generated_to_target_mean_max"] for r in rs),
            "mean_small_sigma_epsilon_mse": float(np.mean([float(r["ncsn_epsilon_mse_per_coordinate"]) for r in small_score])),
            "mean_small_sigma_denoise_gain": float(np.mean([float(r["single_denoise_distance_gain"]) for r in small_score])),
            "score_probe_levels_better_than_zero": sum(float(r["ncsn_epsilon_mse_per_coordinate"]) < float(r["zero_epsilon_mse_per_coordinate"]) for r in sc),
            "ald_levels": len(tr) // len(SEEDS),
        })
    csv_write(out / "checkpoint_summary.csv", checkpoint_rows)
    result = compute_gates(checkpoint_rows, score_rows, direct_rows)
    write_json(out / "SUMMARY.json", result)
    make_figures(out, target, scene["xyz"], snapshots, checkpoint_rows, score_rows, cached)
    write_final_report(out, result, checkpoint_rows, score_rows, trajectory_rows, direct_rows)
    write_json(out / "evaluation_complete.json", {
        "status": "complete", "checkpoint_count": len(checkpoint_records),
        "trajectory_rows": len(trajectory_rows), "score_rows": len(score_rows),
        "direct_generation_rows": len(direct_rows),
        "trajectory_point_arrays": len(snapshots),
        "checkpoint_hashes": [r["sha256"] for r in checkpoint_records],
        "cached_oracle_sha256": read(out / "config.json")["identity"]["basic_distribution_oracle"]["samples_sha256"],
        "test_validation_e3_accessed": False,
    })
    print(json.dumps({"status": result["status"], "gates": result["gates"]}, indent=2), flush=True)


def compute_gates(checkpoint_rows, score_rows, direct_rows):
    by_step = {int(r["checkpoint_step"]): r for r in checkpoint_rows}
    zero_rows = [r for r in score_rows if r.get("checkpoint_step") == 0 and "ncsn_epsilon_mse_per_coordinate" in r]
    final_rows = [r for r in score_rows if r.get("checkpoint_step") == UPDATES and "ncsn_epsilon_mse_per_coordinate" in r]
    step0_by_sigma = {float(r["sigma"]): r for r in zero_rows}
    final_by_sigma = {float(r["sigma"]): r for r in final_rows}
    sigma_improved = [s for s in SIGMAS if final_by_sigma[float(s)]["ncsn_epsilon_mse_per_coordinate"] <
                      step0_by_sigma[float(s)]["ncsn_epsilon_mse_per_coordinate"]]
    small = [float(s) for s in SIGMAS[-4:]]
    mean0 = float(np.mean([step0_by_sigma[s]["ncsn_epsilon_mse_per_coordinate"] for s in small]))
    mean6k = float(np.mean([final_by_sigma[s]["ncsn_epsilon_mse_per_coordinate"] for s in small]))
    mean_gain = float(np.mean([final_by_sigma[s]["single_denoise_distance_gain"] for s in small]))
    score_gate = len(sigma_improved) >= 9 and mean6k < mean0 and mean_gain > 0
    final_summary = by_step[UPDATES]
    gates = PRE_REGISTERED_GATES["generation"]["mean_metrics"]
    generation_gate = (
        final_summary["mean_generated_to_target_mean"] <= gates["generated_to_target_mean_max"] and
        final_summary["mean_precision"] >= gates["precision_min"] and
        final_summary["mean_recall"] >= gates["recall_min"] and
        final_summary["mean_f_score"] >= gates["f_score_min"] and
        final_summary["mean_chamfer_l1"] <= gates["chamfer_l1_max"] and
        final_summary["seed_distance_le_oracle_mean"] >= 2
    )
    return {
        "experiment": "co3dv2_toybus_e2_singlefit",
        "status": "complete",
        "object": OBJECT,
        "training_updates": UPDATES,
        "checkpoint_steps": [int(r["checkpoint_step"]) for r in checkpoint_rows],
        "score_learning_diagnostics": {"sigma_levels_better_than_step0": len(sigma_improved),
                                        "improved_sigmas": list(map(float, sigma_improved)),
                                        "small_sigma_mean_mse_step0": mean0,
                                        "small_sigma_mean_mse_step6000": mean6k,
                                        "small_sigma_mean_denoise_gain_step6000": mean_gain},
        "gates": {"score_learning": bool(score_gate), "generation_matches_cached_oracle": bool(generation_gate),
                  "single_object_capability_confirmed": bool(score_gate and generation_gate)},
        "criteria_locked_before_training": PRE_REGISTERED_GATES,
        "checkpoint_summary": checkpoint_rows,
        "direct_samples_reference_note": "Target direct is sampled from and scored against the same finite target pool; its precision=1 and generated-to-target distance=0 are tautological.",
        "oracle_comparison_note": "Oracle score is pointwise marginal over target rows, while NCSN predicts a joint point-set score; the difference is not pure estimation error.",
        "generalization": "not tested; one Train object only",
        "validation_test_e3_accessed": False,
    }


def make_figures(output, target, sparse, snapshots, summaries, score_rows, cached):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = output / "figures"
    fig_dir.mkdir(exist_ok=True)
    final_step, first_step = UPDATES, 0
    oracle = {f"seed_{s}_oracle_ald": cached[f"seed_{s}_oracle_ald"] for s in SEEDS}
    clouds = [("Target pool", target), ("Sparse SfM", sparse),
              ("Oracle seed0", oracle["seed_0_oracle_ald"]),
              ("NCSN step0 seed0", snapshots[f"step_{first_step}_seed_0_sigma_{len(SIGMAS)-1:02d}"]),
              ("NCSN step6000 seed0", snapshots[f"step_{final_step}_seed_0_sigma_{len(SIGMAS)-1:02d}"])]
    allp = np.concatenate([p for _, p in clouds])
    lo, hi = np.quantile(allp, [.005, .995], axis=0)
    fig = plt.figure(figsize=(16, 10))
    for r, (a, b) in enumerate(((0, 1), (0, 2), (1, 2))):
        for c, (name, pts) in enumerate(clouds):
            ax = fig.add_subplot(3, len(clouds), r * len(clouds) + c + 1)
            ax.scatter(pts[:, a], pts[:, b], s=2 if name == "Target pool" else 6,
                       alpha=.45 if name == "Target pool" else .75)
            ax.set_xlim(lo[a], hi[a]); ax.set_ylim(lo[b], hi[b]); ax.set_aspect("equal", adjustable="box")
            ax.set_title(f"{name} · {'XYZ'[a]}{'XYZ'[b]}"); ax.grid(alpha=.15)
    fig.tight_layout(); fig.savefig(fig_dir / "point_clouds.png", dpi=150); plt.close(fig)

    xs = [int(r["checkpoint_step"]) for r in summaries]
    fig, axs = plt.subplots(2, 2, figsize=(11, 8))
    for ax, key, title in zip(axs.flat, ("mean_generated_to_target_mean", "mean_precision", "mean_recall", "mean_f_score"),
                              ("Generated→target mean", "Precision @ 0.08", "Recall @ 0.08", "F-score @ 0.08")):
        ax.plot(xs, [float(r[key]) for r in summaries], marker="o", label="single-object NCSN")
        ax.set_title(title); ax.set_xlabel("Training update"); ax.grid(alpha=.25)
    axs[0,0].axhline(PRE_REGISTERED_GATES["generation"]["mean_metrics"]["generated_to_target_mean_max"], color="r", linestyle="--", label="cached Oracle mean")
    axs[0,1].axhline(PRE_REGISTERED_GATES["generation"]["mean_metrics"]["precision_min"], color="r", linestyle="--", label="cached Oracle mean")
    axs[1,0].axhline(PRE_REGISTERED_GATES["generation"]["mean_metrics"]["recall_min"], color="r", linestyle="--", label="cached Oracle mean")
    for ax in axs.flat: ax.legend()
    fig.tight_layout(); fig.savefig(fig_dir / "generation_by_checkpoint.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6))
    for step in (0, 1200, 2400, 3600, 4800, 6000):
        rows = [r for r in score_rows if r.get("checkpoint_step") == step and "ncsn_epsilon_mse_per_coordinate" in r]
        if rows:
            ax.plot([float(r["sigma"]) for r in rows], [float(r["ncsn_epsilon_mse_per_coordinate"]) for r in rows], marker="o", label=str(step))
    ax.set_xscale("log"); ax.set_yscale("log"); ax.invert_xaxis()
    ax.set_xlabel("sigma"); ax.set_ylabel("epsilon MSE per coordinate"); ax.grid(alpha=.25); ax.legend(title="updates")
    fig.tight_layout(); fig.savefig(fig_dir / "score_by_sigma.png", dpi=150); plt.close(fig)


def write_final_report(output, summary, checkpoint_rows, score_rows, trace_rows, direct_rows):
    # Replace the pending status section with measured results while preserving the frozen design.
    config = read(output / "config.json")
    preflight_record = read(output / "preflight.json")
    write_pending_report(output, config, preflight_record)
    path = output / "REPORT.md"
    text = path.read_text()
    table = ["| Updates | dist mean | P | R | F | Chamfer L1 | small-σ ε-MSE | small-σ denoise gain |",
             "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in checkpoint_rows:
        table.append(f"| {r['checkpoint_step']} | {r['mean_generated_to_target_mean']:.5f} | {r['mean_precision']:.4f} | {r['mean_recall']:.4f} | {r['mean_f_score']:.4f} | {r['mean_chamfer_l1']:.5f} | {r['mean_small_sigma_epsilon_mse']:.4f} | {r['mean_small_sigma_denoise_gain']:.5f} |")
    final = summary["checkpoint_summary"][-1]
    score_gate = summary["gates"]["score_learning"]
    gen_gate = summary["gates"]["generation_matches_cached_oracle"]
    measured = f'''## GPU 결과

GPU 학습과 6개 checkpoint 평가를 완료했다. 최종 gate: Score learning `{score_gate}`, Oracle 기준 직접 생성 `{gen_gate}`, 둘 다 통과 `{summary['gates']['single_object_capability_confirmed']}`.

{chr(10).join(table)}

6000-step noise-level score probe 및 Oracle same-coordinate 비교는 `score_diagnostics.csv`; 실제 ALD 궤적과 수준별 기하는 `ald_trajectories.csv`; seed별 최종 및 cached reference 결과는 `direct_generation.csv`에 있다. 동일 좌표 범위 점군과 checkpoint 곡선은 `figures/`에 기록했다.

Score-learning gate의 MSE 개선 sigma 수는 {summary['score_learning_diagnostics']['sigma_levels_better_than_step0']}/12이며 가장 작은 네 sigma 평균 ε-MSE는 step 0 {summary['score_learning_diagnostics']['small_sigma_mean_mse_step0']:.6f}, step 6000 {summary['score_learning_diagnostics']['small_sigma_mean_mse_step6000']:.6f}이다. 작은 네 σ 평균 denoise 거리 개선은 {summary['score_learning_diagnostics']['small_sigma_mean_denoise_gain_step6000']:.6f}이다.

## 실측 결과 해석

{('두 사전 정의 gate를 통과했다. 이는 이 한 Train 객체의 분포 적합과 ALD 생성 능력을 지지하지만 다중 객체 일반화는 입증하지 않는다.' if score_gate and gen_gate else '사전 정의한 두 gate 중 일부 또는 모두를 통과하지 못했다. gate 미달을 사후 조정하지 않는다. DSM 변화와 직접 생성 지표를 분리해, score가 학습되었지만 ALD 생성이 미달인지 또는 score fit 자체가 미달인지 보고한다.')}

Oracle는 target pool을 알고 있는 pointwise marginal mixture이며 NCSN은 joint point-set score다. 같은 좌표에서 score cosine/norm은 이 차이를 포함하므로 단독으로 학습 오차를 의미하지 않는다. 평가도 같은 Train target pool을 기준으로 한 단일 객체 진단이다.
'''
    text = text.replace("## GPU 결과\n\n**Pending.** 아직 측정 결과가 없다. 체크포인트별 DSM·Score, ALD 생성 및 기준 gate는 사용자 GPU 실행 후 평가한다.\n", measured)
    path.write_text(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("preflight", "gpu-smoke", "train", "evaluate"))
    parser.add_argument("--output", type=Path, default=OUT_DEFAULT)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    output = args.output if args.output.is_absolute() else ROOT / args.output
    if args.phase == "preflight":
        preflight(output)
        return
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Run this phase in the user's GPU terminal.")
    if args.phase == "gpu-smoke":
        gpu_smoke(output, device)
    elif args.phase == "train":
        train(output, device, resume=args.resume)
    elif args.phase == "evaluate":
        evaluate(output, device)


if __name__ == "__main__":
    main()
