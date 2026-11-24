"""Export report artifacts from archived Bonsai results and optional completed final GPU attempts."""

import argparse
from pathlib import Path
import sys
from tempfile import mkdtemp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_bonsai_prior_schedule import FOCUS, analyze_attempt, save_figure, write_csv
from analyze_bonsai_render_guided import ARCHIVE, analyze, load_report, read_rgb
from run_b0_smoke import ROOT
from run_bonsai_refinement_comparison import read_config, sha256, write_json

REFERENCE = ROOT / "runs/bonsai-refinement-073tmril"
LABELS = {"B1-random": "B1 random", "E2-ray-isotropic": "E1 NCSN r=1",
          "E3-ray-anisotropic-r2": "E2 NCSN r=2", "guided-r1": "Guided r=1", "guided-r2": "Guided r=2"}


def pipeline(plt, output):
    fig, ax = plt.subplots(figsize=(11, 3.2), layout="constrained")
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    nodes = {
        "rgb": (.09, .50, "8 training RGBs\nKnown COLMAP poses"),
        "sift": (.33, .79, "SIFT triangulation\nColored Gaussian centers"),
        "random": (.33, .25, "Random Gaussian\ncenters"),
        "ncsn": (.54, .25, "NCSN position\nrefinement"),
        "train": (.72, .58, "3DGS optimization\nOptional position prior"),
        "render": (.92, .58, "Novel-view rendering\n37 held-out views"),
    }
    for first, last in (("rgb", "sift"), ("rgb", "random"), ("sift", "train"), ("random", "train"),
                        ("random", "ncsn"), ("ncsn", "train"), ("train", "render")):
        x, y, _ = nodes[first]
        x2, y2, _ = nodes[last]
        ax.annotate("", (x2, y2), (x, y), arrowprops={"arrowstyle": "->", "color": "#416979",
                                                    "shrinkA": 31, "shrinkB": 35})
    for x, y, label in nodes.values():
        ax.text(x, y, label, ha="center", va="center", fontsize=10,
                bbox={"boxstyle": "round,pad=.5", "fc": "#edf4f6", "ec": "#416979"})
    save_figure(fig, output, "figure1_pipeline")
    plt.close(fig)


def render_panel(np, plt, output, filename, variants, *, with_errors=False, view=FOCUS):
    loaded = []
    for label, attempt, mode in variants:
        _, by_view, render_dir = load_report(attempt / mode, read_config(attempt)["iterations"])
        name, row = by_view[view]
        target = read_rgb(render_dir / "gt" / name)
        actual = read_rgb(render_dir / "renders" / name)
        if loaded and not np.array_equal(target, loaded[0][3]):
            raise ValueError("Comparison requires the same ground truth")
        loaded.append((label, row, actual, target))
    count = len(loaded) + 1
    fig, axes = plt.subplots(2 if with_errors else 1, count, squeeze=False, figsize=(3 * count, 5 if with_errors else 2.7),
                             layout="constrained")
    axes[0, 0].imshow(loaded[0][3])
    axes[0, 0].set_title(view + "\nGround truth")
    for index, (label, row, actual, target) in enumerate(loaded, start=1):
        axes[0, index].imshow(actual)
        axes[0, index].set_title(f"{label}\n{row['PSNR']:.3f} dB · {row['SSIM']:.3f} SSIM")
        if with_errors:
            axes[1, index].imshow(np.abs(actual.astype(np.float32) - target).mean(axis=-1) / 255, cmap="gray", vmin=0, vmax=1)
            axes[1, index].set_title("Absolute error [0, 1]")
    for ax in axes.flat:
        ax.axis("off")
    save_figure(fig, output, filename)
    plt.close(fig)


def sparse_table(np, output, attempts):
    rows, natural = [], None
    provenance = read_config(REFERENCE)["provenance"]
    for attempt in attempts:
        run = read_config(attempt)
        results = run["modes"]
        if not (attempt / "comparison.json").is_file() or run["iterations"] != 1000 or run["seed"] != 0:
            raise ValueError(f"Expected a completed 1000-iteration seed-0 sparse comparison: {attempt}")
        if run["density_control"] != "upstream default" or not run.get("core_only"):
            raise ValueError(f"Expected default density control and --core-only: {attempt}")
        arm = run["sparse_arm"]
        baseline = results[0]
        prepared = read_config(attempt.parent)
        if arm == "natural":
            if natural is not None:
                raise ValueError("Provide one natural arm")
            natural = (attempt, results)
        for mode in results:
            report, views, _ = load_report(attempt / mode, run["iterations"])
            inputs = run["initial_inputs"][mode]
            if set(views) != set(prepared["held_out_views"]) or sha256(attempt / mode / "input.ply") != inputs["initial_ply_sha256"]:
                raise ValueError(f"Prepared inputs differ for {mode}")
            if mode != baseline:
                path = output / f"{arm}-{mode}"
                path.mkdir()
                analyze(np, attempt, path, 1, None, pair=(baseline, mode), focus_view=FOCUS,
                        treatment=LABELS[mode.removesuffix("-count-matched")], baseline="B0 Sparse SIFT")
            rows.append({
                "arm": arm, "mode": mode, "train_views": len(prepared["training_views"]), "seed": run["seed"],
                "initial_count": report["initial_gaussians"], "final_count": report["final_gaussians"],
                "PSNR": report["PSNR"], "SSIM": report["SSIM"], "LPIPS": report.get("LPIPS"),
                "training_seconds": report["training_seconds"], "peak_training_memory_bytes": report["peak_training_memory_bytes"],
                "pose": prepared["pose_protocol"], "teacher": inputs["teacher"],
                "teacher_training_views": provenance["teacher_training_view_count"] if inputs["teacher"] else None,
                "initial_ply": inputs["initial_ply"], "distinct_initial_rgb_colors": inputs["distinct_rgb_colors"],
            })
    if rows:
        write_csv(output / "table1_sparse_comparison.csv", rows)
    return natural


def schedule_plot(plt, output, archive, new):
    fig, axis = plt.subplots(figsize=(7, 4.4), layout="constrained")
    for ratio, color in ((1, "#246399"), (2, "#a04437")):
        previous = next(row for row in archive if row["mode"] == f"guided-r{ratio}")
        axis.scatter(previous["prior_updates"], previous["PSNR_mean_delta"], marker="D", facecolors="none",
                     edgecolors=color, label=f"r={ratio} archived pair", zorder=3)
        rows = sorted((row for row in new if row["mode"].endswith(f"-r{ratio}")), key=lambda r: r["prior_updates"])
        if rows:
            axis.plot([row["prior_updates"] for row in rows],
                      [0 if row["first_prior"] is None else row["PSNR_mean_delta"] for row in rows],
                      ".-", color=color, label=f"r={ratio} schedule ablation")
    axis.axhline(0, color="#888888", lw=.8)
    axis.set(xlabel="Applied Prior updates", ylabel="PSNR change vs. initialization only (dB)")
    axis.legend(fontsize=9)
    save_figure(fig, output, "figure3_schedule_vs_psnr")
    plt.close(fig)


def main():
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sparse", type=Path, action="append", default=[], help="Completed sparse GPU attempt; repeat for both arms")
    parser.add_argument("--schedule", type=Path, help="Completed full seed-0 schedule attempt")
    args = parser.parse_args()
    output = Path(mkdtemp(dir=ROOT / "runs", prefix="bonsai-final-report-"))
    print(f"Report artifacts: {output}", flush=True)
    pipeline(plt, output)
    _, archive = analyze_attempt(np, ARCHIVE, output / "archived_guided", archived=True)
    natural = sparse_table(np, output, [attempt.resolve() for attempt in args.sparse])
    new = []
    if args.schedule:
        attempt = args.schedule.resolve()
        cfg = read_config(attempt)
        expected = {f"A{index}-r{ratio}" for index in range(4) for ratio in (1, 2)}
        if not ((attempt / "comparison.json").is_file() and cfg["iterations"] == 1000 and cfg["seed"] == 0
                and cfg["density_control"] == "upstream default" and set(cfg["modes"]) == expected):
            raise ValueError("Expected the completed seed-0 1000-iteration A0–A3 schedule study")
        _, new = analyze_attempt(np, attempt, output / "new_schedule", archived=False)
        write_csv(output / "table2_prior_schedule.csv", new)
        for ratio in (1, 2):
            render_panel(np, plt, output, f"figure4_schedule_failure_r{ratio}",
                         [(f"A{i} r={ratio}", attempt, f"A{i}-r{ratio}") for i in range(4)], with_errors=True)
    if natural:
        attempt, modes = natural
        variants = [("B0 Sparse SIFT", attempt, modes[0])]
        variants += [(LABELS[mode], attempt, mode) for mode in modes[1:] if mode != "B1-random"]
        variants += [("Archived Guided r=2", ARCHIVE, "guided-r2")]
        render_panel(np, plt, output, "figure2_sparse_qualitative", variants)
    render_panel(np, plt, output, "figure4_archived_failure_r2",
                 [("Initialization only r=2", ARCHIVE, "E3-ray-anisotropic-r2"),
                  ("Archived Guided r=2", ARCHIVE, "guided-r2")], with_errors=True)
    schedule_plot(plt, output, archive, new)
    write_json(output / "sources.json", {"archived_guided": str(ARCHIVE),
                                        "sparse_attempts": [str(path.resolve()) for path in args.sparse],
                                        "schedule_attempt": str(args.schedule.resolve()) if args.schedule else None,
                                        "archive_points_are_within_archive_pairs": True})


if __name__ == "__main__":
    main()
