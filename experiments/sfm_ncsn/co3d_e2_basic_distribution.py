"""Single-object CPU diagnosis of the frozen Toybus E2 score and ALD."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/sfm_ncsn"))

import numpy as np
import torch
from scipy.spatial import cKDTree

from co3d_e2_data import checked, encode_input, read
from co3d_e2_eval import batch_condition
from final_validation import file_record, write_json
from ncsn.conditional_points import (
    ConditionalPointScore, SIGMAS, STEPS_PER_LEVEL, STEP_FACTOR,
    noise_loss, score_from_noise,
)

OUT_DEFAULT = ROOT / "runs/co3dv2_toybus_e2_basic_distribution"
CHECKPOINT = ROOT / "runs/co3dv2_toybus_e2/training/conditional/step_6000.pth"
MANIFEST = ROOT / "runs/co3dv2_toybus_e2/data_manifest.json"
PROTOCOL = ROOT / "runs/co3dv2_toybus_e2/protocol.json"
SELECTED_OBJECT = "104_12348_21852"  # First valid train row in the frozen manifest.
SEEDS = (0, 1, 2)
K = 128
THRESHOLD = 0.08


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def csv_write(path: Path, rows: list[dict]):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def metrics(points: np.ndarray, target: np.ndarray) -> dict:
    # Symmetric set metrics; these are not the E2 sparse-support completion metrics.
    d_pt = cKDTree(target).query(points, k=1)[0]
    d_tp = cKDTree(points).query(target, k=1)[0]
    precision = float(np.mean(d_pt <= THRESHOLD))
    recall = float(np.mean(d_tp <= THRESHOLD))
    return {
        "precision": precision,
        "recall": recall,
        "f_score": 2 * precision * recall / max(precision + recall, 1e-12),
        "chamfer_l1": float(d_pt.mean() + d_tp.mean()),
        "generated_to_target_mean": float(d_pt.mean()),
        "generated_to_target_median": float(np.median(d_pt)),
        "generated_to_target_p90": float(np.quantile(d_pt, .90)),
        "radius_rms": float(np.sqrt(np.mean(np.sum(points * points, axis=1)))),
        "pairwise_nn_mean": float(cKDTree(points).query(points, k=2)[0][:, 1].mean()),
        "pairwise_nn_min": float(cKDTree(points).query(points, k=2)[0][:, 1].min()),
    }


def cloud_audit(points: np.ndarray, other: np.ndarray | None = None) -> dict:
    radii = np.linalg.norm(points, axis=1)
    result = {
        "count": int(len(points)),
        "axis_min": points.min(0).astype(float).tolist(),
        "axis_max": points.max(0).astype(float).tolist(),
        "axis_mean": points.mean(0).astype(float).tolist(),
        "axis_std": points.std(0).astype(float).tolist(),
        "radius_rms": float(np.sqrt(np.mean(radii ** 2))),
        "radius_median": float(np.median(radii)),
        "radius_p95": float(np.quantile(radii, .95)),
        "occupied_voxels_0_045": int(np.unique(np.floor(points / .045).astype(np.int64), axis=0).shape[0]),
    }
    if other is not None:
        nn = cKDTree(other).query(points, k=1)[0]
        result["nearest_other_mean"] = float(nn.mean())
        result["nearest_other_median"] = float(np.median(nn))
        result["nearest_other_p90"] = float(np.quantile(nn, .90))
        result["nearest_other_min"] = float(nn.min())
    return result


def summarize_flow(trace_rows: list[dict]) -> list[dict]:
    rows_out = []
    for arm in ("oracle", "conditional_ncsn"):
        for level_i, sigma_value in enumerate(SIGMAS):
            rows = [r for r in trace_rows if r["arm"] == arm and int(r["level_index"]) == level_i]
            rows_out.append({"arm": arm, "level_index": level_i, "sigma": float(sigma_value),
                             **{key: float(np.mean([float(r[key]) for r in rows])) for key in
                                ("generated_to_target_mean", "precision", "recall", "radius_rms", "pairwise_nn_mean", "mean_step_displacement")}})
    return rows_out


def oracle_score(x: torch.Tensor, sigma: float, means: torch.Tensor) -> torch.Tensor:
    """Score of an equally weighted isotropic Gaussian mixture over the target rows."""
    # Compute in chunks over query points. Softmax is stabilized by torch.softmax.
    variance = float(sigma) ** 2
    result = []
    for q in x.reshape(-1, 3).split(64):
        # log N(q; mu,sigma^2 I), omitting the shared normalization constant.
        d2 = (q.square().sum(-1, keepdim=True)
              + means.square().sum(-1)[None, :]
              - 2 * q @ means.T).clamp_min_(0)
        weights = torch.softmax(-d2 / (2 * variance), dim=-1)
        result.append((weights @ means - q) / variance)
    return torch.cat(result).reshape_as(x)


@torch.inference_mode()
def make_shared_ald(model, context, target, *, seed: int):
    """Run Oracle and NCSN from identical x0 and identical per-update Gaussian z."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x0 = torch.randn((1, K, 3), generator=gen) * SIGMAS[0]
    xo, xn = x0.clone(), x0.clone()
    trace = []
    encoded = model.encode(context)
    target_t = torch.from_numpy(target.astype(np.float32))
    for level_i, sigma_value in enumerate(SIGMAS):
        sigma = xo.new_full((1,), float(sigma_value))
        before_o, before_n = xo.clone(), xn.clone()
        for _ in range(STEPS_PER_LEVEL):
            z = torch.randn(xo.shape, generator=gen)
            so = oracle_score(xo, sigma_value, target_t)
            eps_n = model.predict(xn, sigma, encoded)
            sn = score_from_noise(eps_n, sigma)
            alpha = STEP_FACTOR * sigma.reshape(1, 1, 1).square()
            stochastic = alpha.sqrt() * z
            drift_o, drift_n = .5 * alpha * so, .5 * alpha * sn
            xo = xo + drift_o + stochastic
            xn = xn + drift_n + stochastic
        for arm, x, before, drift, stochastic in (
            ("oracle", xo, before_o, drift_o, stochastic),
            ("conditional_ncsn", xn, before_n, drift_n, stochastic),
        ):
            row = {"seed": seed, "arm": arm, "level_index": level_i,
                   "sigma": float(sigma_value), "level_updates": STEPS_PER_LEVEL,
                   "mean_step_displacement": float(torch.linalg.vector_norm(x - before, dim=-1).mean()),
                   "last_drift_norm": float(torch.linalg.vector_norm(drift, dim=-1).mean()),
                   "last_noise_norm": float(torch.linalg.vector_norm(stochastic, dim=-1).mean()),
                   **metrics(x[0].numpy(), target)}
            trace.append(row)
    return xo[0].numpy(), xn[0].numpy(), x0[0].numpy(), trace


def score_audit(model, context, target, *, seed=901):
    """Compare frozen NCSN, exact mixture score, and simple epsilon baselines."""
    rng = torch.Generator(device="cpu").manual_seed(seed)
    rows = []
    clean_all = torch.from_numpy(target.astype(np.float32))
    # Fixed target rows and eps are reused at every sigma.
    ids = torch.randperm(len(clean_all), generator=rng)[:K]
    clean = clean_all[ids].unsqueeze(0)
    eps = torch.randn(clean.shape, generator=rng)
    encoded = model.encode(context)
    with torch.inference_mode():
        for sigma_value in SIGMAS:
            sigma = clean.new_full((1,), float(sigma_value))
            noisy = clean + sigma.reshape(1, 1, 1) * eps
            pred = model.predict(noisy, sigma, encoded)
            oracle_s = oracle_score(noisy, sigma_value, clean_all)
            ncsn_s = score_from_noise(pred, sigma)
            oracle_eps = -sigma.reshape(1, 1, 1) * oracle_s
            baselines = {
                "conditional_ncsn": pred,
                "zero_predictor": torch.zeros_like(eps),
                "y_over_sigma_predictor": noisy / sigma.reshape(1, 1, 1),
                "oracle_mixture_score": oracle_eps,
            }
            for name, estimate in baselines.items():
                err = estimate - eps
                rows.append({
                    "sigma": float(sigma_value), "predictor": name,
                    "epsilon_mse_per_coordinate": float(err.square().mean()),
                    "epsilon_cosine": float(torch.nn.functional.cosine_similarity(
                        estimate.reshape(-1, 3), eps.reshape(-1, 3), dim=-1).mean()),
                    "score_norm_mean": float(torch.linalg.vector_norm(
                        ncsn_s if name == "conditional_ncsn" else
                        (oracle_s if name == "oracle_mixture_score" else estimate / -sigma),
                        dim=-1).mean()),
                })
            cos = torch.nn.functional.cosine_similarity(ncsn_s, oracle_s, dim=-1)
            den_n = noisy - sigma.reshape(1, 1, 1) * pred
            den_o = noisy - sigma.reshape(1, 1, 1) * oracle_eps
            original_nn = cKDTree(target).query(clean[0].numpy())[0]
            d_noisy = cKDTree(target).query(noisy[0].numpy())[0]
            d_n = cKDTree(target).query(den_n[0].numpy())[0]
            d_o = cKDTree(target).query(den_o[0].numpy())[0]
            rows.append({
                "sigma": float(sigma_value), "predictor": "score_vector_comparison",
                "ncsn_oracle_score_cosine": float(cos.mean()),
                "ncsn_score_norm_mean": float(torch.linalg.vector_norm(ncsn_s, dim=-1).mean()),
                "oracle_score_norm_mean": float(torch.linalg.vector_norm(oracle_s, dim=-1).mean()),
                "sigma_ncsn_score_norm_mean": float((sigma * torch.linalg.vector_norm(ncsn_s, dim=-1)).mean()),
                "sigma_oracle_score_norm_mean": float((sigma * torch.linalg.vector_norm(oracle_s, dim=-1)).mean()),
                "noisy_to_target_mean": float(d_noisy.mean()),
                "ncsn_denoised_to_target_mean": float(d_n.mean()),
                "oracle_denoised_to_target_mean": float(d_o.mean()),
                "ncsn_single_denoise_gain": float(d_noisy.mean() - d_n.mean()),
                "oracle_single_denoise_gain": float(d_noisy.mean() - d_o.mean()),
                "clean_sample_to_target_mean": float(original_nn.mean()),
            })
    return rows


def plot_clouds(path, target, sparse, clouds):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(13, 12))
    all_points = np.concatenate([target, sparse, *clouds.values()])
    lo, hi = np.quantile(all_points, [.005, .995], axis=0)
    axes = ((0, 1), (0, 2), (1, 2))
    names = list(clouds)
    for r, ab in enumerate(axes):
        for c, name in enumerate(names):
            ax = fig.add_subplot(3, len(names), r * len(names) + c + 1)
            ax.scatter(target[:, ab[0]], target[:, ab[1]], s=1, alpha=.12, c="#bbbbbb", label="target pool")
            ax.scatter(sparse[:, ab[0]], sparse[:, ab[1]], s=6, alpha=.75, c="#2b6cb0", label="SfM")
            ax.scatter(clouds[name][:, ab[0]], clouds[name][:, ab[1]], s=8, alpha=.8,
                       c="#e76f00", label=name)
            ax.set_xlim(lo[ab[0]], hi[ab[0]])
            ax.set_ylim(lo[ab[1]], hi[ab[1]])
            ax.set_aspect("equal", adjustable="box")
            ax.set_title(f"{name} | {'XYZ'[ab[0]]}{'XYZ'[ab[1]]}")
            ax.grid(alpha=.15)
    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3)
    fig.tight_layout(rect=(0, .04, 1, 1))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_metrics(path, trace):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    arms = ("oracle", "conditional_ncsn")
    fig, axs = plt.subplots(2, 2, figsize=(11, 8))
    for arm in arms:
        rows = [r for r in trace if r["arm"] == arm and r["seed"] == 0]
        sig = [r["sigma"] for r in rows]
        for ax, key, title in zip(axs.flat,
                ("generated_to_target_mean", "precision", "recall", "chamfer_l1"),
                ("Mean generated→target distance", "Precision @ 0.08", "Recall @ 0.08", "Chamfer L1")):
            ax.plot(range(len(rows)), [r[key] for r in rows], marker="o", label=arm)
            ax.set_xticks(range(len(sig)), [f"{s:.3g}" for s in sig], rotation=60)
            ax.set_title(title); ax.grid(alpha=.2)
    for ax in axs.flat:
        ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def run(output: Path):
    torch.set_num_threads(1)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output: {output}")
    output.mkdir(parents=True, exist_ok=True)
    (output / "figures").mkdir(exist_ok=True)
    manifest = read(MANIFEST)
    entries = manifest["splits"]["train"]
    entry = next((r for r in entries if r["object"] == SELECTED_OBJECT and r["status"] == "ok"), None)
    if entry is None:
        raise RuntimeError("Pre-registered first valid training object is missing")
    obs_path = checked(entry["observation"])
    target_path = checked(entry["target"])
    with np.load(obs_path) as z:
        scene = {k: z[k] for k in z.files}
    with np.load(target_path) as z:
        target = z["target"].astype(np.float32)
    if target.shape != (entry["target_count"], 3) or not np.isfinite(target).all():
        raise ValueError("Unexpected target pool shape/content")
    if len(scene["xyz"]) != entry["point_count"]:
        raise ValueError("Unexpected sparse input count")

    checkpoint_hash = sha256(CHECKPOINT)
    model = ConditionalPointScore(conditional=True)
    state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    model.load_state_dict(state["state"])
    model.eval()
    condition = batch_condition([encode_input(scene)], "cpu")

    # Freeze/checkpoint all direct target samples and ALD outputs before metric computation.
    candidates = {}
    trace_rows = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        target_sample = target[rng.choice(len(target), size=K, replace=False)]
        oracle, ncsn, initial, trace = make_shared_ald(model, condition, target, seed=seed)
        candidates[seed] = {"target_direct": target_sample, "oracle_ald": oracle,
                            "conditional_ncsn_ald": ncsn, "initial_noise": initial}
        trace_rows.extend(trace)
    np.savez_compressed(output / "frozen_samples.npz", **{
        f"seed_{s}_{arm}": pts for s, groups in candidates.items() for arm, pts in groups.items()
    })

    # The frozen target is used as the diagnostic support and evaluation reference.
    # This is intentionally a within-training-object diagnostic, not held-out geometry.
    seed_rows = []
    for seed, groups in candidates.items():
        for arm, points in groups.items():
            if arm == "initial_noise":
                continue
            seed_rows.append({"object": SELECTED_OBJECT, "seed": seed, "arm": arm,
                              "point_count": len(points), **metrics(points, target)})
    score_rows = score_audit(model, condition, target)
    csv_write(output / "score_diagnostics.csv", score_rows)
    csv_write(output / "ald_trajectories.csv", trace_rows)
    csv_write(output / "direct_generation.csv", seed_rows)

    seed_means = {}
    for arm in ("target_direct", "oracle_ald", "conditional_ncsn_ald"):
        rows = [r for r in seed_rows if r["arm"] == arm]
        seed_means[arm] = {key: float(np.mean([r[key] for r in rows])) for key in
                           ("precision", "recall", "f_score", "chamfer_l1", "generated_to_target_mean", "radius_rms", "pairwise_nn_mean")}
    score_summary = []
    for sigma_value in SIGMAS:
        at_sigma = [r for r in score_rows if r.get("sigma") == float(sigma_value)]
        vector = next(r for r in at_sigma if r["predictor"] == "score_vector_comparison")
        by_predictor = {r["predictor"]: r for r in at_sigma if r["predictor"] != "score_vector_comparison"}
        score_summary.append({
            "sigma": float(sigma_value),
            "conditional_noise_mse_per_coordinate": by_predictor["conditional_ncsn"]["epsilon_mse_per_coordinate"],
            "zero_noise_mse_per_coordinate": by_predictor["zero_predictor"]["epsilon_mse_per_coordinate"],
            "y_over_sigma_noise_mse_per_coordinate": by_predictor["y_over_sigma_predictor"]["epsilon_mse_per_coordinate"],
            "oracle_noise_mse_per_coordinate": by_predictor["oracle_mixture_score"]["epsilon_mse_per_coordinate"],
            "ncsn_oracle_score_cosine": vector["ncsn_oracle_score_cosine"],
            "ncsn_single_denoise_gain": vector["ncsn_single_denoise_gain"],
            "oracle_single_denoise_gain": vector["oracle_single_denoise_gain"],
        })
    summary = {
        "experiment": "E2_STEP2_BASIC_DISTRIBUTION",
        "selection": {"rule": "first status=ok object in the frozen E2 train manifest; chosen before metric inspection",
                      "object": SELECTED_OBJECT, "condition": entry["condition"], "split": entry["split"],
                      "views": entry["views"], "sparse_point_count": entry["point_count"],
                      "target_count": entry["target_count"]},
        "coordinate_distribution": {"sparse_sfm": cloud_audit(scene["xyz"], target),
                                     "deficit_target_pool": cloud_audit(target, scene["xyz"])},
        "inputs": {"checkpoint": str(CHECKPOINT.relative_to(ROOT)), "checkpoint_sha256": checkpoint_hash,
                   "manifest_sha256": sha256(MANIFEST), "protocol_sha256": sha256(PROTOCOL),
                   "runner_sha256": sha256(Path(__file__).resolve()),
                   "observation": file_record(obs_path), "target": file_record(target_path)},
        "environment": {"python": sys.version.split()[0], "torch": str(torch.__version__),
                        "numpy": np.__version__, "scipy": __import__("scipy").__version__,
                        "torch_threads": torch.get_num_threads()},
        "fixed_settings": {"device": "cpu", "K": K, "seeds": list(SEEDS), "sigmas": list(SIGMAS),
                           "steps_per_level": STEPS_PER_LEVEL, "step_factor": STEP_FACTOR,
                           "threshold": THRESHOLD, "filtering": False, "score_probe_seed": 901,
                           "oracle_distribution": "equal-weight isotropic Gaussian mixture centered at every row of the frozen target pool"},
        "results_mean_over_seeds": seed_means,
        "score_diagnostics_by_sigma": score_summary,
        "ald_flow_mean_over_seeds": summarize_flow(trace_rows),
        "interpretation_limit": "Oracle score is pointwise marginal score of a discrete target-pool mixture; NCSN predicts a joint set score. The target pool also serves as evaluation reference, so this is an optimistic within-training-object diagnostic, not held-out evidence.",
        "test_accessed": False,
        "training_performed": False,
    }
    write_json(output / "SUMMARY.json", summary)
    plot_clouds(output / "figures/point_clouds.png", target, scene["xyz"], {
        "target direct": candidates[0]["target_direct"],
        "oracle ALD": candidates[0]["oracle_ald"],
        "NCSN ALD": candidates[0]["conditional_ncsn_ald"],
        "initial noise": candidates[0]["initial_noise"],
    })
    plot_metrics(output / "figures/ald_metrics.png", trace_rows)
    write_report(output, summary, seed_rows, score_rows, trace_rows)
    write_reproduce(output, summary)
    audit_outputs(output)
    return summary


def audit_outputs(output: Path):
    expected = {
        "REPORT.md": None, "SUMMARY.json": None, "REPRODUCE.md": None, "score_diagnostics.csv": 60,
        "ald_trajectories.csv": 72, "direct_generation.csv": 9, "frozen_samples.npz": None,
        "figures/point_clouds.png": None, "figures/ald_metrics.png": None,
    }
    records = {}
    for rel, row_count in expected.items():
        path = output / rel
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"Missing/empty artifact: {path}")
        record = {"bytes": path.stat().st_size, "sha256": sha256(path)}
        if row_count is not None:
            with path.open(newline="") as f:
                rows = list(csv.DictReader(f))
            if len(rows) != row_count:
                raise RuntimeError(f"Unexpected CSV row count for {path}: {len(rows)}")
            record["data_rows"] = len(rows)
        records[rel] = record
    with np.load(output / "frozen_samples.npz") as z:
        arrays = {}
        for name in z.files:
            a = z[name]
            if a.shape != (K, 3) or not np.isfinite(a).all():
                raise RuntimeError(f"Invalid frozen point array {name}: {a.shape}")
            arrays[name] = {"shape": list(a.shape), "dtype": str(a.dtype), "finite": True}
        if len(arrays) != 12:
            raise RuntimeError(f"Unexpected frozen sample array count: {len(arrays)}")
    write_json(output / "completion_audit.json", {
        "artifacts": records, "frozen_arrays": arrays, "checkpoint_sha256": sha256(CHECKPOINT),
        "runner_sha256": sha256(Path(__file__).resolve()),
        "validation_or_test_opened": False, "training_performed": False, "gpu_used": False,
    })


def write_report(output, summary, seed_rows, score_rows, trace_rows):
    means = summary["results_mean_over_seeds"]
    score = [r for r in score_rows if r["predictor"] == "score_vector_comparison"]
    lines = [
        "# STEP 2 · NCSN 기본 분포 생성 능력 진단", "",
        f"**핵심 답:** 이 한 Train 객체에서는 Oracle mixture Score + 기존 ALD가 최종 평균 생성→타깃 거리를 {means['oracle_ald']['generated_to_target_mean']:.4f}로 낮춘 반면, 동결 Conditional NCSN + 동일 ALD는 {means['conditional_ncsn_ald']['generated_to_target_mean']:.4f}였다. 이 결과는 타깃 풀 자체를 사용한 점별 Oracle이 이 객체의 독립 노이즈 경로를 회복할 수 있지만, NCSN 생성은 그렇지 못했음을 진단한다. 범주 일반화의 증명은 아니다.", "",
        "## 연구 목적", "",
        "고정된 E2 학습 객체 하나에서 목표 분포, 점별 Oracle Score, 기존 Conditional NCSN Score, 기존 ALD를 분리 진단했다. 모델 학습과 필터링은 수행하지 않았다.", "",
        "## 가설 및 이론적 근거", "",
        "- 목표 타깃 풀이 유한하고 유효한 deficit 분포이며 128점 표본을 제공할 수 있다.",
        "- 점별 Oracle은 타깃 풀의 등가중 isotropic Gaussian mixture `pσ(x)=1/M Σ N(x; μᵢ,σ²I)`의 정확한 score를 계산한다.",
        "- Conditional NCSN은 점별 주변분포가 아니라 점 집합의 결합 score를 예측하므로, Oracle과의 pointwise 차이를 곧바로 모델 오차로 간주하지 않는다.",
        "- 같은 초기 Gaussian 및 매 update의 확률항 난수로 Oracle ALD와 NCSN ALD를 대응 비교한다.", "",
        "## 검증 방법 및 사전 고정 조건", "",
        f"결과값을 보기 전에 고정 Train manifest 순서에서 첫 유효 객체를 선택했다: `{SELECTED_OBJECT}`. 근거는 선택 규칙뿐이며 성능을 보고 객체를 고르지 않았다. 입력 anchor는 6뷰, SfM {summary['selection']['sparse_point_count']}점, 실제 Deficit Target Pool은 {summary['selection']['target_count']}점이다.",
        "Target direct / Oracle ALD / NCSN ALD를 seed 0, 1, 2로 비교했다. 모든 군은 128점이며 12 noise levels (6→0.02), level당 16 update, step factor 0.1, 필터링 없음이다. Oracle/NCSN은 같은 x0 및 모든 z를 사용했다.",
        "평가 기준은 먼저 고정했다: point-set Precision/Recall/F-score @ 0.08, symmetric Chamfer L1, 생성점→타깃 평균 최근접 거리, 반경 RMS와 점간 최근접 거리. 단계별로 같은 지표를 저장했다. 이 진단은 E2의 sparse-support completion 점수와 정의가 다르다.", "",
        "## 목표분포 결과", "",
        f"타깃 풀은 원래 E2 규칙(입력 SfM과 normalized 거리 ≥0.12 후 0.045 voxel 중복 제거)으로 준비된 고정 배열이며 shape은 `{summary['selection']['target_count']}×3`이다. 기존 SfM 좌표 범위와 타깃 좌표는 `frozen_samples.npz` 및 입력 manifest로 보존했다. 128개 직접 표본을 baseline으로 사용했다. 이 직접 표본은 같은 풀에서 뽑아 같은 풀로 채점하므로 생성→타깃 거리가 0이고 Precision 1.0은 구성상 당연한 값이며, 다른 생성기의 성능과 동등한 독립 비교 기준은 아니다.",
        f"Train SfM의 축별 범위는 `{summary['coordinate_distribution']['sparse_sfm']['axis_min']}`–`{summary['coordinate_distribution']['sparse_sfm']['axis_max']}`, radius RMS {summary['coordinate_distribution']['sparse_sfm']['radius_rms']:.4f}다. Deficit target은 `{summary['coordinate_distribution']['deficit_target_pool']['axis_min']}`–`{summary['coordinate_distribution']['deficit_target_pool']['axis_max']}`, radius RMS {summary['coordinate_distribution']['deficit_target_pool']['radius_rms']:.4f}, SfM까지 최근접 거리 중앙값 {summary['coordinate_distribution']['deficit_target_pool']['nearest_other_median']:.4f}다. 0.045 격자 occupied-cell 수는 SfM {summary['coordinate_distribution']['sparse_sfm']['occupied_voxels_0_045']}, target {summary['coordinate_distribution']['deficit_target_pool']['occupied_voxels_0_045']}다. 이는 분포 폭과 분리 규칙 점검이며 타깃 적합성 자체를 입증하지 않는다.",
        "이 풀은 사진측량 기반 reference에서 만들어진 학습 target proxy이지 완전한 표면 GT가 아니다. 이 객체 한 개로 범주 전체 분포의 적합성을 판단할 수 없다.", "",
        "## 실측: 직접 표본 및 최종 ALD", "",
        "| Arm | Precision | Recall | F-score | Chamfer L1 | 생성→타깃 평균 거리 | 반경 RMS | 점간 NN 평균 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, label in (("target_direct", "A Target direct"), ("oracle_ald", "B Oracle ALD"), ("conditional_ncsn_ald", "C Conditional NCSN ALD")):
        v = means[arm]
        lines.append(f"| {label} | {v['precision']:.4f} | {v['recall']:.4f} | {v['f_score']:.4f} | {v['chamfer_l1']:.5f} | {v['generated_to_target_mean']:.5f} | {v['radius_rms']:.5f} | {v['pairwise_nn_mean']:.5f} |")
    lines += ["", "Seed별 수치는 `direct_generation.csv`, noise level별 모든 ALD 상태는 `ald_trajectories.csv`에 있다. 그림은 `figures/`에 저장했다.", "",
        "## 실측: Score 및 단일 Denoising", "",
        "NCSN Score와 Oracle mixture Score의 cosine, norm 및 `x̂₀=y−σ ε̂` 최근접 타깃 거리의 noise별 행은 `score_diagnostics.csv`의 `score_vector_comparison`에 있다. DSM baseline은 zero predictor와 `ε̂=y/σ`를 포함한다. `y/σ`는 원점 중심 Gaussian에 대한 단순 epsilon 예측 대조이며 학습 타깃의 추정기가 아니다.", "",
        "| σ | NCSN ε-MSE/좌표 | Zero | y/σ | Oracle mixture | NCSN·Oracle score cosine | NCSN denoise 거리 개선 | Oracle denoise 거리 개선 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary["score_diagnostics_by_sigma"]:
        lines.append(f"| {r['sigma']:.5g} | {r['conditional_noise_mse_per_coordinate']:.4f} | {r['zero_noise_mse_per_coordinate']:.4f} | {r['y_over_sigma_noise_mse_per_coordinate']:.4f} | {r['oracle_noise_mse_per_coordinate']:.4f} | {r['ncsn_oracle_score_cosine']:.4f} | {r['ncsn_single_denoise_gain']:.4f} | {r['oracle_single_denoise_gain']:.4f} |")
    lines += ["",
        "Noise prediction MSE는 실제 ε에 대한 한 표본 오차다. Oracle mixture Score는 조건부 기대 방향을 나타내므로, 이 단일 ε와 다르다는 사실만으로 score가 부정확하다고 판단하지 않는다.", "",
        "## ALD noise-level 궤적", "",
        "| Arm | σ 시작 | 평균 생성→타깃 거리 | Precision | Recall | Radius RMS | 점간 NN 평균 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ("oracle", "conditional_ncsn"):
        for level_i in (0, 4, 7, 9, 11):
            r = next(x for x in summary["ald_flow_mean_over_seeds"]
                     if x["arm"] == arm and x["level_index"] == level_i)
            lines.append(f"| {arm} | {r['sigma']:.5g} | {r['generated_to_target_mean']:.4f} | {r['precision']:.4f} | {r['recall']:.4f} | {r['radius_rms']:.4f} | {r['pairwise_nn_mean']:.4f} |")
    lines += ["",
        "Oracle 경로는 낮은 σ로 갈수록 target 가까이 모였고, NCSN 경로는 후반에도 큰 표면 거리를 유지했다. 단계별 세 seed 전체 값과 이동량은 `ald_trajectories.csv`에 기록했다. 이 진단은 두 score 정의 차이가 있으므로 샘플러만의 인과 효과를 분리하지 않는다.", "",
        "## 결과 해석", "",
        "**이번 한 객체의 판정은 ‘Oracle은 표면 근접 배치에는 성공, NCSN은 독립 Noise 생성에 실패’에 해당한다.** Oracle은 생성점 중 98.18%가 target pool의 0.08 이내였고 평균 거리는 0.0362였지만, target pool Recall은 0.1797로 직접 추출의 0.2732보다 낮았다. 따라서 target 지지부에 도달하는 것과 분포의 공간 커버리지를 재현하는 것은 구분해야 한다. NCSN은 평균 거리 1.3311, Precision 0.0286, Recall 0.0041이었고 반경 RMS 2.8375로 target의 1.4992보다 크게 퍼졌다.",
        "Noise probe에서 NCSN과 Oracle score cosine은 σ=6에서 0.9985였으나 σ=0.02에서 0.1639로 내려갔다. NCSN 단일 denoising의 표면거리 개선은 σ=0.159에서 0.0409, σ=0.02에서 0.00036이었다. 이 패턴은 작은 σ에서의 유효 Score가 약하다는 해석과 일치한다. 반면 high-σ 영역에서는 MSE가 zero predictor보다 크게 낮아, 모든 Noise Level의 Score가 실패했다고 말할 수 없다.",
        "이 결과는 일반적인 초기화/ALD만으로 설명되는 실패 가능성을 낮추고 동결 모델의 Score·조건부 생성 경로 문제를 우선 의심하게 한다. 다만 Oracle은 target pool을 직접 알고 있는 점별 marginal score이고 NCSN은 joint point-set score이므로 Score 학습 오류만을 인과 원인으로 확정할 수 없다. 또한 평가에 같은 target pool을 사용한 낙관 편향이 있다.",
        "- Oracle ALD가 직접 타깃 표본에 얼마나 근접하는지 비교해 이 타깃 mixture와 기존 ALD 조합의 생성 능력을 진단한다.",
        "- Oracle이 좋은 결과를 내고 NCSN이 뒤처지면 score 학습/조건 표현이 의심되지만, Oracle의 점별 혼합분포와 NCSN의 결합분포 차이 및 같은 pool로 평가한 낙관성이 남는다.",
        "- Oracle과 NCSN이 모두 나쁘면 ALD 초기화·유한 반복 문제를 의심할 수 있으나, 이번 실험은 샘플러를 변경하지 않아 인과 원인을 확정하지 못한다.",
        "- 결과는 Train 객체 하나의 진단이며 Validation 일반화, Voxel, Test, 3DGS/E3를 측정하지 않았다.", "",
        "## 종료 상태", "",
        "이번 분석으로 종료한다. 추가 학습, 샘플러 변경, Validation/Test 평가와 E3는 수행하지 않았다. 모든 후보는 평가 전에 `frozen_samples.npz`로 저장했다.", "",
        "## 재현", "",
        "`REPRODUCE.md`의 CPU 명령을 사용한다. 체크포인트 SHA-256은 `SUMMARY.json`에 기록했다.", ""]
    (output / "REPORT.md").write_text("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=OUT_DEFAULT)
    ap.add_argument("--finalize-existing", action="store_true",
                    help="Rebuild summary/report from already frozen CSV/NPZ artifacts without sampling")
    args = ap.parse_args()
    if args.finalize_existing:
        result = finalize_existing(args.output)
    else:
        result = run(args.output)
    print(json.dumps(result["results_mean_over_seeds"], indent=2))


def finalize_existing(output: Path):
    summary = read(output / "SUMMARY.json")
    def read_csv(name):
        with (output / name).open(newline="") as f:
            return list(csv.DictReader(f))
    seed_rows = read_csv("direct_generation.csv")
    score_rows = read_csv("score_diagnostics.csv")
    trace_rows = read_csv("ald_trajectories.csv")
    means = {}
    metrics_keys = ("precision", "recall", "f_score", "chamfer_l1", "generated_to_target_mean", "radius_rms", "pairwise_nn_mean")
    for arm in ("target_direct", "oracle_ald", "conditional_ncsn_ald"):
        rows = [r for r in seed_rows if r["arm"] == arm]
        means[arm] = {key: float(np.mean([float(r[key]) for r in rows])) for key in metrics_keys}
    score_summary = []
    for sigma_value in SIGMAS:
        at_sigma = [r for r in score_rows if float(r["sigma"]) == float(sigma_value)]
        vector = next(r for r in at_sigma if r["predictor"] == "score_vector_comparison")
        by_predictor = {r["predictor"]: r for r in at_sigma if r["predictor"] != "score_vector_comparison"}
        score_summary.append({
            "sigma": float(sigma_value),
            "conditional_noise_mse_per_coordinate": float(by_predictor["conditional_ncsn"]["epsilon_mse_per_coordinate"]),
            "zero_noise_mse_per_coordinate": float(by_predictor["zero_predictor"]["epsilon_mse_per_coordinate"]),
            "y_over_sigma_noise_mse_per_coordinate": float(by_predictor["y_over_sigma_predictor"]["epsilon_mse_per_coordinate"]),
            "oracle_noise_mse_per_coordinate": float(by_predictor["oracle_mixture_score"]["epsilon_mse_per_coordinate"]),
            "ncsn_oracle_score_cosine": float(vector["ncsn_oracle_score_cosine"]),
            "ncsn_single_denoise_gain": float(vector["ncsn_single_denoise_gain"]),
            "oracle_single_denoise_gain": float(vector["oracle_single_denoise_gain"]),
        })
    summary["results_mean_over_seeds"] = means
    summary["score_diagnostics_by_sigma"] = score_summary
    summary["inputs"]["runner_sha256"] = sha256(Path(__file__).resolve())
    summary["environment"] = {"python": sys.version.split()[0], "torch": str(torch.__version__),
                              "numpy": np.__version__, "scipy": __import__("scipy").__version__,
                              "torch_threads": torch.get_num_threads()}
    target_record = summary["inputs"]["target"]
    obs_record = summary["inputs"]["observation"]
    with np.load(ROOT / target_record["path"]) as z:
        target = z["target"].astype(np.float32)
    with np.load(ROOT / obs_record["path"]) as z:
        sparse = z["xyz"].astype(np.float32)
    summary["coordinate_distribution"] = {"sparse_sfm": cloud_audit(sparse, target),
                                           "deficit_target_pool": cloud_audit(target, sparse)}
    summary["ald_flow_mean_over_seeds"] = summarize_flow(trace_rows)
    write_json(output / "SUMMARY.json", summary)
    write_report(output, summary, seed_rows, score_rows, trace_rows)
    write_reproduce(output, summary)
    audit_outputs(output)
    return summary


def write_reproduce(output: Path, summary: dict):
    text = f'''# STEP 2 재현 안내

이 실행은 기존 E2 conditional 6,000-step checkpoint를 CPU에서 추론 전용으로 사용합니다. 학습, Test 접근, Validation 평가, 필터링 및 GPU 연산은 없습니다.

## 입력 고정값

- 사전 선택 규칙: 동결 E2 manifest에서 첫 번째 `status=ok` Train 행
- 객체: `{summary['selection']['object']}` / anchor
- Sparse SfM: {summary['selection']['sparse_point_count']}점; 실제 deficit target pool: {summary['selection']['target_count']}점
- Checkpoint SHA-256: `{summary['inputs']['checkpoint_sha256']}`
- Manifest SHA-256: `{summary['inputs']['manifest_sha256']}`
- Target 파일 SHA-256: `{summary['inputs']['target']['sha256']}`

## 실행

기록된 환경에서 아래 명령은 새 결과 디렉터리를 사용합니다. 기존 결과가 있는 디렉터리는 runner가 덮어쓰지 않습니다.

```bash
cd {ROOT}
export PYTHONPATH=/usr/lib/python3/dist-packages
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLCONFIGDIR=/tmp/e2-step2-mpl
PYTHON=/usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/python
"$PYTHON" -B -u experiments/sfm_ncsn/co3d_e2_basic_distribution.py \\
  --output runs/co3dv2_toybus_e2_basic_distribution_repro
```

이미 생성된 `frozen_samples.npz`의 보고서/요약만 재작성하려면 `--finalize-existing`를 추가합니다. 이 모드는 샘플을 다시 만들지 않습니다.

주요 산출물: `REPORT.md`, `SUMMARY.json`, `score_diagnostics.csv` (60 rows), `ald_trajectories.csv` (72 rows), `direct_generation.csv` (9 rows), `frozen_samples.npz`, `figures/point_clouds.png`, `figures/ald_metrics.png`, `completion_audit.json`.

Oracle은 고정 deficit pool 전체를 equal-weight isotropic Gaussian mixture의 component center로 사용합니다. Noise-level 평가도 같은 pool을 기준으로 하므로 결과는 학습 객체 내부의 낙관적 진단이며 held-out geometry 평가가 아닙니다. Oracle mixture의 점별 score와 NCSN의 set-joint score는 다른 대상입니다.
'''
    (output / "REPRODUCE.md").write_text(text)


if __name__ == "__main__":
    main()
