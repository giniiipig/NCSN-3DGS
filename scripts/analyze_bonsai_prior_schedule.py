"""Audit the archived schedule or report completed timing experiments from saved outputs."""

import argparse
import csv
import json
from pathlib import Path
import sys
from tempfile import mkdtemp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_bonsai_render_guided import ARCHIVE, analyze, describe, load_report, read_trace, trace_summary
from run_b0_smoke import ROOT
from run_bonsai_anisotropic_comparison import STEP_FACTOR
from run_bonsai_render_guided import PAIRINGS, prior_iterations
from run_bonsai_prior_schedule import optimization_options
from run_bonsai_refinement_comparison import read_config, sha256, write_json

FOCUS = "DSCF5653.JPG"


def archive_audit(attempt, config, plan):
    opt, events = optimization_options(config["iterations"])
    settings = plan["prior"]
    expected = prior_iterations(settings, config["iterations"])
    if not events or expected[-1] >= events[0] or config["density_control"] != "upstream default":
        raise ValueError("The archived schedule is inconsistent with its configured density settings")
    modes = {}
    for guided, base in PAIRINGS.items():
        observed = [row["iteration"] for row in read_trace(attempt / guided / "position_prior.jsonl")]
        hashes = [sha256(attempt / mode / "input.ply") for mode in (guided, base)]
        if observed != expected or hashes[0] != hashes[1]:
            raise ValueError(f"Archived schedule or initial inputs differ for {guided}")
        modes[guided] = {"observed_prior_iterations": observed, "first": observed[0], "last": observed[-1],
                         "updates": len(observed), "same_input_ply_sha256": hashes[0]}
    return {
        "archive": str(attempt), "optimization_options_from_upstream_defaults": opt,
        "first_densification_call_from_config_and_loop": events[0], "scheduled_density_calls": events,
        "first_nonempty_clone_split_prune": None,
        "topology_changes_during_prior": False,
        "note": "The complete trace has one row per applied Adam prior update. The first possible topology change "
                "is the first density call. The archive has no per-event counts to verify the first nonempty mutation.",
        "prior": settings, "world_displacement_cap": settings["max_normalized_delta"] * plan["normalization_scale"],
        "step_factor": STEP_FACTOR, "modes": modes,
    }


def verify_traces(np, directory, config, spec, report):
    prior = read_trace(directory / "position_prior.jsonl")
    training = read_trace(directory / "training_trace.jsonl")
    density = read_trace(directory / "densification.jsonl")
    actual = [row["iteration"] for row in prior]
    if actual != spec["expected_prior_iterations"] or actual != [
            row["iteration"] for row in training if row["prior_active"]]:
        raise ValueError(f"Prior steps differ from plan for {directory}")
    if [row["iteration"] for row in training] != list(range(1, config["iterations"] + 1)):
        raise ValueError(f"Incomplete training trace for {directory}")
    if [row["iteration"] for row in density] != config["expected_densification_iterations"]:
        raise ValueError(f"Density events differ from plan for {directory}")
    if sha256(directory / "input.ply") != spec["initial_ply_sha256"]:
        raise ValueError(f"Training read a different PLY for {directory}")
    if training[-1]["gaussian_count"] != report["final_gaussians"]:
        raise ValueError(f"Final rendered PLY count differs from training trace for {directory}")
    for row in prior:
        if not (directory / row["details"]).is_file():
            raise ValueError(f"Missing per-Gaussian arrays for {directory} at {row['iteration']}")
    for row in density:
        added = row["cloned"] + row["split_children"]
        removed = row["split_parents_removed"] + row["pruned"]
        step = row["iteration"]
        if (added - removed != row["after"] - row["before"]
                or row["before"] != training[step - 1]["gaussian_count"]
                or (step < len(training) and row["after"] != training[step]["gaussian_count"])):
            raise ValueError(f"Density counts do not reconcile for {directory} at {step}")
    windows = {}
    for first, last in ((1, 50), (51, 200), (201, 500), (501, 599), (600, config["iterations"])):
        rows = [row for row in prior if first <= row["iteration"] <= last]
        fields = ("render_grad_mean_norm", "prior_grad_mean_norm", "position_direction_cosine_mean",
                  "opposed_direction_fraction", "prior_to_render_grad_ratio_median", "adam_move_mean_world")
        if rows:
            windows[f"{first}-{last}"] = {
                "steps": len(rows),
                **{key: describe(np, values) for key in fields
                   if (values := [row[key] for row in rows if row.get(key) is not None])},
            }
    return {"actual_prior_iterations": actual, "density_events": density, "gradient_windows": windows,
            "first_topology_change": next((row["iteration"] for row in density
                                           if any(row[key] for key in ("cloned", "split_children", "pruned"))), None),
            "added": sum(row["cloned"] + row["split_children"] for row in density),
            "removed": sum(row["split_parents_removed"] + row["pruned"] for row in density),
            "count_after_last_training_iteration": (density[-1]["after"] if density else training[-1]["gaussian_count"]),
            "gradient_trace": trace_summary(np, directory)}, training, prior


def save_figure(fig, output, name):
    for extension in ("png", "pdf"):
        fig.savefig(output / f"{name}.{extension}", dpi=180, bbox_inches="tight")


def plots(np, output, deltas, traces, density):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if deltas:
        fig, axis = plt.subplots(figsize=(7.5, 4.1), layout="constrained")
        for mode, values in deltas.items():
            axis.plot(np.sort(values), 100 * np.arange(1, len(values) + 1) / len(values), label=mode)
        axis.axvline(0, color="black", lw=.8)
        axis.set(xlabel="PSNR change vs. initialization only (dB)", ylabel="Evaluation views at or below change (%)")
        axis.legend(fontsize="small")
        save_figure(fig, output, "view_psnr_distribution")
        plt.close(fig)
    if traces:
        have_ratios = any("prior_to_render_grad_ratio_median" in row for _, prior in traces.values() for row in prior)
        fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True, layout="constrained")
        for mode, (training, prior) in traces.items():
            if prior:
                steps = [row["iteration"] for row in prior]
                line, = axes[0].plot(steps, [row["opposed_direction_fraction"] for row in prior], label=mode)
                ratios = ([row.get("prior_to_render_grad_ratio_median") for row in prior] if have_ratios
                          else [row["prior_grad_mean_norm"] / max(row["render_grad_mean_norm"], 1e-12) for row in prior])
                axes[1].plot(steps, ratios, color=line.get_color())
        if any(prior for _, prior in traces.values()):
            axes[0].set(ylabel="Opposed directions (fraction)")
            axes[1].set(xlabel="Training iteration",
                        ylabel="Median per-Gaussian gradient ratio" if have_ratios else "Ratio of mean gradient norms")
            axes[0].legend(fontsize="small")
            save_figure(fig, output, "position_gradients")
        plt.close(fig)

    training_traces = {mode: training for mode, (training, _) in traces.items() if training}
    if training_traces:
        fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True, layout="constrained")
        for mode, rows in training_traces.items():
            steps = [row["iteration"] for row in rows]
            width = min(25, len(rows))
            for axis, metric in zip(axes, ("PSNR", "SSIM", "gaussian_count")):
                values = [row[metric] for row in rows]
                if metric == "gaussian_count":
                    axis.step(steps, values, where="post", label=mode)
                else:
                    means = np.convolve(values, np.ones(width) / width, mode="valid")
                    axis.plot(steps[width - 1:], means, label=mode)
        axes[0].set(ylabel=f"Train PSNR ({width}-step mean, dB)")
        axes[1].set(ylabel=f"Train SSIM ({width}-step mean)")
        axes[2].set(xlabel="Training iteration", ylabel="Gaussian count (pre-step)")
        axes[0].legend(fontsize="small", ncol=2)
        save_figure(fig, output, "training_curves")
        plt.close(fig)
    if any(density.values()):
        fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True, layout="constrained")
        for mode, events in density.items():
            steps = [event["iteration"] for event in events]
            for axis, metric in zip(axes, ("PSNR", "SSIM")):
                changes = [event["quality_after"][metric] - event["quality_before"][metric] for event in events]
                axis.plot(steps, changes, ".-", label=mode)
        for axis in axes:
            axis.axhline(0, color="black", lw=.8)
        axes[0].set(ylabel="Held-out PSNR change (dB)")
        axes[1].set(xlabel="Densification iteration", ylabel="Held-out SSIM change")
        axes[0].legend(fontsize="small", ncol=2)
        save_figure(fig, output, "densification_quality")
        plt.close(fig)


def mode_row(mode, config, report, focus, steps, stats=None, details=None):
    psnr = stats["PSNR"] if stats else {}
    delta = psnr.get("delta", {})
    return {
        "mode": mode, "seed": config["seed"], "iterations": config["iterations"],
        "PSNR": report["PSNR"], "SSIM": report["SSIM"],
        "PSNR_mean_delta": delta.get("mean"), "PSNR_median_delta": delta.get("median"),
        "PSNR_p05_delta": delta.get("p05"), "PSNR_worst_delta": delta.get("min"),
        "PSNR_improved_views": psnr.get("improved_views"),
        "SSIM_improved_views": stats["SSIM"]["improved_views"] if stats else None,
        "focus_view": FOCUS, "focus_PSNR": focus["PSNR"], "focus_SSIM": focus["SSIM"],
        "initial_gaussians": report["initial_gaussians"], "final_gaussians_rendered": report["final_gaussians"],
        "first_prior": steps[0] if steps else None, "last_prior": steps[-1] if steps else None,
        "prior_updates": len(steps),
        "gaussians_added": details["added"] if details else None,
        "gaussians_removed": details["removed"] if details else None,
        "first_topology_change": details["first_topology_change"] if details else None,
    }


def write_csv(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze_attempt(np, attempt, output, archived):
    output.mkdir()
    config = read_config(attempt)
    plan = read_config(attempt.parent)
    if archived:
        audit = archive_audit(attempt, config, plan)
        write_json(output / "archive_schedule_audit.json", audit)
        modes = {base: {"ray_ratio": int(guided[-1]), "schedule": "A0"} for guided, base in PAIRINGS.items()}
        modes.update({guided: {"ray_ratio": int(guided[-1]), "schedule": "legacy"} for guided in PAIRINGS})
        bases = {int(guided[-1]): base for guided, base in PAIRINGS.items()}
    else:
        modes = config["schedule_by_mode"]
        bases = {spec["ray_ratio"]: mode for mode, spec in modes.items() if spec["schedule"] == "A0"}
    results, deltas, traces, summaries, density = [], {}, {}, {}, {}
    for mode, spec in modes.items():
        directory = attempt / mode
        report, by_view, _ = load_report(directory, config["iterations"])
        if set(by_view) != set(plan["held_out_views"]):
            raise ValueError(f"Results do not cover the configured split for {directory}")
        if archived:
            details, training = None, []
            prior = read_trace(directory / "position_prior.jsonl")
        else:
            details, training, prior = verify_traces(np, directory, config, spec, report)
            density[mode] = details["density_events"]
        traces[mode] = (training, prior)
        base = bases.get(spec["ray_ratio"])
        stats = None
        if base is not None and base != mode:
            pair_output = output / mode
            pair_output.mkdir()
            summary, per_view = analyze(np, attempt, pair_output, spec["ray_ratio"], None,
                                        pair=(base, mode), focus_view=FOCUS, treatment=mode)
            stats = summary["metrics"]
            deltas[mode] = [row["PSNR_delta"] for row in per_view]
        row = mode_row(mode, config, report, by_view[FOCUS][1],
                       [event["iteration"] for event in prior], stats, details)
        summaries[mode] = {"metrics": row, "position_prior_iterations": [event["iteration"] for event in prior],
                           "diagnostics": details, "gradient_trace": trace_summary(np, directory)}
        results.append(row)
    write_csv(output / "schedule_metrics.csv", results)
    write_json(output / "summary.json", {"source": str(attempt), "archived": archived, "modes": summaries})
    plots(np, output, deltas, traces, density)
    return config, results


def aggregate_seeds(np, attempts, output):
    grouped = {}
    for config, rows in attempts:
        shared = tuple(config[key] for key in ("optimization", "training_views", "held_out_views",
                                               "code_sha256", "initial_centers_sha256", "gpu", "torch", "numpy"))
        for row in rows:
            spec = config["schedule_by_mode"][row["mode"]]
            protocol, by_seed = grouped.setdefault(row["mode"], ((spec, shared), {}))
            seed = config["seed"]
            if protocol != (spec, shared) or seed in by_seed:
                raise ValueError(f"Cannot aggregate mismatched conditions or duplicate seed {seed} for {row['mode']}")
            by_seed[seed] = row
    values = []
    for mode, (_, by_seed) in grouped.items():
        if len(by_seed) < 2:
            continue
        row = {"mode": mode, "seeds": ",".join(map(str, sorted(by_seed))), "n": len(by_seed)}
        for metric in ("PSNR", "SSIM", "PSNR_mean_delta", "focus_PSNR", "focus_SSIM", "final_gaussians_rendered"):
            samples = [value[metric] for value in by_seed.values()]
            if all(sample is not None for sample in samples):
                row[f"{metric}_mean"] = float(np.mean(samples))
                row[f"{metric}_sd_sample"] = float(np.std(samples, ddof=1))
            else:
                row[f"{metric}_mean"] = row[f"{metric}_sd_sample"] = None
        values.append(row)
    if values:
        write_csv(output / "seed_statistics.csv", values)


def main():
    import numpy as np

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempts", type=Path, nargs="*", help="Completed schedule runs; omit to audit the archived GPU runs")
    args = parser.parse_args()
    output = Path(mkdtemp(dir=ROOT / "runs", prefix="bonsai-prior-analysis-"))
    print(f"Analysis: {output}", flush=True)
    reports = []
    for index, attempt in enumerate(args.attempts or [ARCHIVE]):
        attempt = attempt.resolve()
        reports.append(analyze_attempt(np, attempt, output / f"{index + 1}-{attempt.name}", archived=not args.attempts))
    if len(reports) > 1:
        aggregate_seeds(np, reports, output)


if __name__ == "__main__":
    main()
