"""Analyze completed G0–G3 training or replay gate weights on archived A1 gradients."""

import argparse
from pathlib import Path
import sys
from tempfile import mkdtemp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_bonsai_final import render_panel
from analyze_bonsai_prior_schedule import FOCUS, save_figure, verify_traces, write_csv
from analyze_bonsai_render_guided import analyze, load_report, read_trace
from run_b0_smoke import ROOT
from run_bonsai_prior_schedule import AGREEMENT_SCHEDULES, ARCHIVED_A1
from run_bonsai_refinement_comparison import read_config, write_json
from run_bonsai_render_guided import DIRECTION_NORM_MIN


def expected_weights(np, render, prior, policy):
    r_norm, p_norm = np.linalg.norm(render, axis=1), np.linalg.norm(prior, axis=1)
    valid = (r_norm > DIRECTION_NORM_MIN) & (p_norm > DIRECTION_NORM_MIN)
    cosine = np.full(r_norm.shape, np.nan, dtype=render.dtype)
    cosine[valid] = ((render[valid] / r_norm[valid, None]) * (prior[valid] / p_norm[valid, None])).sum(1).clip(-1, 1)
    weight = {"original": np.ones_like(cosine), "hard": valid & (cosine >= 0),
              "soft": np.where(valid, cosine.clip(0, 1), 0)}[policy].astype(cosine.dtype)
    return cosine, valid, weight, r_norm, p_norm


def gradient_rows(np, directory, label, policy, *, replay=False):
    rows, distribution = [], []
    for event in read_trace(directory / "position_prior.jsonl"):
        with np.load(directory / event["details"]) as data:
            render = data["render_grad_world"]
            # Reconstruct the ungated gradient directly from the logged target displacement (lambda=1).
            raw = -data["delta_target_world"] / len(render)
            cosine, valid, weight, r_norm, p_norm = expected_weights(np, render, raw, policy)
            effective = p_norm * weight
            if not replay:
                np.testing.assert_array_equal(data["valid_direction"], valid)
                np.testing.assert_allclose(data["cosine"], cosine, atol=3e-7)
                # Floating-point rounding at the hard zero boundary can vary across tensor backends.
                stable = ~valid | (np.abs(cosine) > 3e-7) | (policy != "hard")
                np.testing.assert_allclose(data["gate_weight"][stable], weight[stable], atol=3e-7)
                weight = data["gate_weight"]
                np.testing.assert_allclose(data["prior_grad_world"], raw * weight[:, None], atol=1e-10)
                effective = data["prior_grad_norm"]
            rows.append({
                "mode": label, "iteration": event["iteration"], "view": event["train_view"], "rows": len(render),
                "valid": int(valid.sum()), "applied_fraction": float(((weight > 0) & (p_norm > 0)).mean()),
                "negative_valid_fraction": float((cosine[valid] < 0).mean()) if valid.any() else None,
                "mean_cosine": float(np.mean(cosine[valid])) if valid.any() else None,
                "median_cosine": float(np.median(cosine[valid])) if valid.any() else None,
                "mean_render_grad_norm": float(r_norm.mean()), "mean_raw_prior_grad_norm": float(p_norm.mean()),
                "mean_effective_prior_grad_norm": float(effective.mean()), "mean_gate_weight": float(weight.mean()),
                "mean_adam_xyz_move": None if replay else float(data["adam_move_norm_world"].mean()),
            })
            distribution.append((cosine[valid], weight))
    return rows, distribution


def gradient_plot(np, plt, output, distributions):
    fig, axes = plt.subplots(len(distributions), 2, squeeze=False, figsize=(10, 2.5 * len(distributions)), layout="constrained")
    for (label, values), (left, right) in zip(distributions.items(), axes):
        cosine, weights = (np.concatenate(column) for column in zip(*values))
        left.hist(cosine, bins=np.linspace(-1, 1, 21))
        right.hist(weights, bins=np.linspace(0, 1, 21))
        left.set(title=label, xlabel="Cosine for valid rows", ylabel="Gaussian-step count")
        right.set(title=label, xlabel="Prior weight", ylabel="Gaussian-step count")
    save_figure(fig, output, "gradient_distributions")
    plt.close(fig)


def score_plot(plt, output, scores, ratios):
    fig, axes = plt.subplots(len(ratios), 2, squeeze=False, figsize=(8, 3 * len(ratios)), layout="constrained")
    for ratio, row in zip(ratios, axes):
        for ax, field in zip(row, ("PSNR", "SSIM")):
            labels = tuple(AGREEMENT_SCHEDULES)
            ax.plot(labels, [scores[f"{name}-r{ratio}"][field] for name in labels], "o-")
            ax.set(title=f"r={ratio}", ylabel="PSNR (dB)" if field == "PSNR" else "SSIM")
    save_figure(fig, output, "render_metrics")
    plt.close(fig)


def analyze_gpu(np, plt, attempt, output):
    config = read_config(attempt)
    if not (attempt / "comparison.json").is_file() or not read_config(attempt.parent).get("agreement_experiment"):
        raise ValueError("Expected a completed GPU agreement experiment")
    iters = config["iterations"]
    ratios = sorted({spec["ray_ratio"] for spec in config["schedule_by_mode"].values()})
    scores, gradients, distributions, metrics, per_view, failures = {}, [], {}, [], [], []
    cameras = {}
    for ratio in ratios:
        for name, policy in AGREEMENT_SCHEDULES.items():
            mode = f"{name}-r{ratio}"
            model = attempt / mode
            report, views, _ = load_report(model, iters)
            spec = config["schedule_by_mode"][mode]
            details, trace, prior = verify_traces(np, model, config, spec, report)
            sequence = [row["train_view"] for row in trace]
            if sequence != cameras.setdefault(ratio, sequence):
                raise ValueError(f"Different training view order for {mode}")
            if set(views) != set(config["held_out_views"]):
                raise ValueError(f"Incorrect split for {mode}")
            scores[mode] = {key: report[key] for key in ("PSNR", "SSIM")}
            if policy:
                rows, distributions[mode] = gradient_rows(np, model, mode, policy)
                gradients.extend(rows)
            baselines = {"G0": ("—",), "G1": ("G0",), "G2": ("G0", "G1"), "G3": ("G0", "G1")}
            for baseline in baselines[name]:
                row = {"mode": mode, "baseline": baseline, **scores[mode], "prior_iterations": len(prior),
                       "final_gaussians": report["final_gaussians"], "first_topology_change": details["first_topology_change"],
                       "focus_PSNR": views[FOCUS][1]["PSNR"]}
                if name == "G0":
                    metrics.append(dict(row, mean_delta_PSNR=None, median_delta_PSNR=None, p05_delta_PSNR=None,
                                        worst_delta_PSNR=None, mean_delta_SSIM=None, improved_views=None, worst_view=None))
                    continue
                folder = output / f"{mode}-vs-{baseline}"
                folder.mkdir()
                summary, rows = analyze(np, attempt, folder, ratio, None, pair=(f"{baseline}-r{ratio}", mode),
                                        focus_view=FOCUS, treatment=mode, baseline=f"{baseline}-r{ratio}")
                psnr, ssim = (summary["metrics"][field] for field in ("PSNR", "SSIM"))
                metrics.append(dict(row, mean_delta_PSNR=psnr["delta"]["mean"], median_delta_PSNR=psnr["delta"]["median"],
                                    p05_delta_PSNR=psnr["delta"]["p05"], worst_delta_PSNR=psnr["delta"]["min"],
                                    mean_delta_SSIM=ssim["delta"]["mean"], improved_views=psnr["improved_views"],
                                    worst_view=summary["selected_views"]["worst"]["input_view"]))
                per_view.extend({"mode": mode, "baseline": baseline, **view} for view in rows)
        prior_worst = next(row["worst_view"] for row in metrics if row["mode"] == f"G1-r{ratio}")
        variants = [(name, attempt, f"{name}-r{ratio}") for name in AGREEMENT_SCHEDULES]
        for view in dict.fromkeys((FOCUS, prior_worst)):
            render_panel(np, plt, output, f"r{ratio}-{Path(view).stem}", variants, with_errors=True, view=view)
            matched = {row["mode"].split("-")[0]: row for row in per_view
                       if row["mode"].endswith(f"-r{ratio}") and row["baseline"] == "G0" and row["input_view"] == view}
            failures.append({"ratio": ratio, "view": view, "G1_worst_vs_G0": view == prior_worst,
                             "G0_PSNR": matched["G1"]["PSNR_base"],
                             **{f"{name}_PSNR": row["PSNR_guided"] for name, row in matched.items()}})

    write_csv(output / "comparison.csv", metrics)
    write_csv(output / "per_view.csv", per_view)
    write_csv(output / "gradient_statistics.csv", gradients)
    write_csv(output / "failure_views.csv", failures)
    gradient_plot(np, plt, output, distributions)
    score_plot(plt, output, scores, ratios)
    write_json(output / "experiment.json", {"attempt": str(attempt), **config})
    lines = [f"# Gradient agreement on Bonsai ({iters} iterations)", "", f"GPU attempt {attempt.name}.",
             "", "| Mode | Reference | PSNR | SSIM | Mean ΔPSNR | P05 ΔPSNR | Worst ΔPSNR |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for row in metrics:
        values = [row[key] for key in ("PSNR", "SSIM", "mean_delta_PSNR", "p05_delta_PSNR", "worst_delta_PSNR")]
        cells = " | ".join(f"{value:.4f}" if value is not None else "—" for value in values)
        lines.append(f"| {row['mode']} | {row['baseline']} | {cells} |")
    for ratio in ratios:
        candidates = [row for row in metrics if row["mode"].endswith(f"-r{ratio}") and row["baseline"] == "G1"]
        best_mean = max(candidates, key=lambda row: row["mean_delta_PSNR"])
        best_tail = max(candidates, key=lambda row: row["p05_delta_PSNR"])
        lines.extend(("", f"- r={ratio} best gate by mean ΔPSNR vs G1 was {best_mean['mode']} "
                      f"({best_mean['mean_delta_PSNR']:+.3f} dB). Best gate by P05 ΔPSNR was "
                      f"{best_tail['mode']} ({best_tail['p05_delta_PSNR']:+.3f} dB)."))
    lines.extend(("", "Negative cosine uses the same-step ungated descent directions. Adam movement includes its moment history.",
                  "The experiment measures novel-view rendering on one scene and seed.", "",
                  "[View-level metrics](per_view.csv) · [Gradient statistics](gradient_statistics.csv) · [Failure views](failure_views.csv)"))
    (output / "REPORT.md").write_text("\n".join(lines) + "\n")


def main():
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempt", type=Path, nargs="?", help="Omit to replay archived A1 gradients only")
    args = parser.parse_args()
    output = Path(mkdtemp(dir=ROOT / "runs", prefix="bonsai-gradient-agreement-analysis-"))
    if args.attempt:
        analyze_gpu(np, plt, args.attempt.resolve(), output)
    else:
        results, distributions = [], {}
        for ratio in (1, 2):
            for policy in ("hard", "soft"):
                label = f"Archived A1 r={ratio} {policy} replay"
                rows, distributions[label] = gradient_rows(np, ARCHIVED_A1 / f"A1-r{ratio}", label, policy, replay=True)
                results.extend(rows)
        write_csv(output / "archived_gate_replay.csv", results)
        gradient_plot(np, plt, output, distributions)
        write_json(output / "experiment.json", {"source": str(ARCHIVED_A1), "kind": "frozen_gradient_replay",
                                                "gpu_gate_training": False})
    print(f"Analysis complete: {output}", flush=True)


if __name__ == "__main__":
    main()
