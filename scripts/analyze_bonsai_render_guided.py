"""Pair saved renders by camera and report held-out losses and pixel errors on CPU."""

import argparse
import csv
import json
from pathlib import Path
import sys
from tempfile import mkdtemp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_b0_smoke import ROOT
from run_bonsai_isotropic_comparison import write_json
from run_bonsai_render_guided import PAIRINGS

ARCHIVE = ROOT / "runs/bonsai-render-guided-g0fu_7ct/gpu-t6m7vbte"


def load_report(directory, iterations):
    report = json.loads((directory / "results.json").read_text())
    rows = report["per_view"]
    by_view = {metrics["input_view"]: (name, metrics) for name, metrics in rows.items()}
    if not by_view or len(by_view) != len(rows):
        raise ValueError(f"Missing or duplicate camera names in {directory}")
    return report, by_view, directory / "test" / f"ours_{iterations}"


def read_rgb(path):
    import numpy as np
    from PIL import Image

    with Image.open(path) as image:
        return np.array(image.convert("RGB"))


def describe(np, values):
    values = np.asarray(values)
    p05, p10, p25, median, p90 = np.quantile(values, [.05, .10, .25, .50, .90]).tolist()
    return {"mean": float(values.mean()), "median": median, "std_population": float(values.std()),
            "p05": p05, "p10": p10, "p25": p25, "p90": p90,
            "min": float(values.min()), "max": float(values.max())}


def error_maps(np, base, guided, target):
    return tuple(np.abs(actual.astype(np.float32) - target) / 255 for actual in (base, guided))


def save_panel(np, directory, base, guided, target, errors, treatment="Rendering-guided", baseline="Initialization only"):
    from PIL import Image, ImageDraw

    directory.mkdir()
    height, width, _ = target.shape
    panels = (("Ground truth", target), (baseline, base), (treatment, guided),
              (f"Absolute error - {baseline}", np.rint(errors[0].mean(-1) * 255).astype(np.uint8)),
              (f"Absolute error - {treatment}", np.rint(errors[1].mean(-1) * 255).astype(np.uint8)))
    grid = Image.new("RGB", (3 * width, 2 * (height + 24)), "white")
    draw = ImageDraw.Draw(grid)
    for index, (label, array) in enumerate(panels):
        x, y = (index % 3) * width, (index // 3) * (height + 24)
        panel = Image.fromarray(array)
        panel.save(directory / f"{index + 1:02d}-{label.lower().replace(' - ', '-').replace(' ', '-')}.png")
        grid.paste(panel.convert("RGB"), (x, y + 24))
        draw.text((x + 8, y + 5), label, fill="black")
    draw.text((2 * width + 8, height + 29), "Error maps use the same 0-1 RGB mean scale.", fill="black")
    grid.save(directory / "comparison.png")


def read_trace(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []


def trace_summary(np, directory):
    path = directory / "position_prior.jsonl"
    rows = read_trace(path)
    if not rows:
        return None
    fields = ("render_grad_mean_norm", "prior_grad_mean_norm", "prior_delta_mean_world",
              "position_direction_cosine_mean", "opposed_direction_fraction", "adam_move_mean_world", "cap_fraction",
              "prior_to_render_grad_ratio_median", "render_rgb_loss_before_adam", "render_rgb_loss_after_adam",
              "fixed_target_prior_loss_before_adam", "fixed_target_prior_loss_after_adam")
    return {"source": str(path), "steps": len(rows), "first_iteration": rows[0]["iteration"],
            "last_iteration": rows[-1]["iteration"], "has_per_gaussian_arrays": "details" in rows[0],
            "iterations": [row["iteration"] for row in rows],
            "direction_norm_min": rows[0].get("direction_norm_min", 0.),
            "step_statistics": {key: describe(np, values) for key in fields
                                if (values := [row[key] for row in rows if row.get(key) is not None])}}


def analyze(np, attempt, output, ray_ratio, masks, *, pair=None, focus_view=None, treatment=None,
            baseline="Initialization only"):
    from PIL import Image

    guided_mode = f"guided-r{ray_ratio}"
    config = json.loads((attempt / "config.json").read_text())
    prepare_config = json.loads((attempt.parent / "config.json").read_text())
    iterations = config["iterations"]
    base_mode, guided_mode = pair or (PAIRINGS[guided_mode], guided_mode)
    base_report, base_rows, base_dir = load_report(attempt / base_mode, iterations)
    guided_report, guided_rows, guided_dir = load_report(attempt / guided_mode, iterations)
    if set(base_rows) != set(guided_rows) or set(base_rows) != set(prepare_config["held_out_views"]):
        raise ValueError("Saved metrics do not cover the same configured held-out cameras")

    def images(view):
        base_name, _ = base_rows[view]
        guided_name, _ = guided_rows[view]
        target = read_rgb(base_dir / "gt" / base_name)
        if not np.array_equal(target, read_rgb(guided_dir / "gt" / guided_name)):
            raise ValueError(f"Ground truth differs between reports for {view}")
        base = read_rgb(base_dir / "renders" / base_name)
        guided = read_rgb(guided_dir / "renders" / guided_name)
        if base.shape != target.shape or guided.shape != target.shape:
            raise ValueError(f"Render dimensions differ for {view}")
        return base, guided, target

    rows = []
    for view in sorted(base_rows):
        base_name, base_metrics = base_rows[view]
        guided_name, guided_metrics = guided_rows[view]
        base, guided, target = images(view)
        errors = error_maps(np, base, guided, target)
        row = {"input_view": view, "base_render": base_name, "guided_render": guided_name}
        for metric in ("PSNR", "SSIM", "LPIPS"):
            a, b = (metrics.get(metric) for metrics in (base_metrics, guided_metrics))
            if (a is None or b is None) and metric != "LPIPS":
                raise ValueError(f"Missing {metric} for {view}")
            row.update({f"{metric}_base": a, f"{metric}_guided": b,
                        f"{metric}_delta": b - a if a is not None and b is not None else None})
        for metric, error in zip((base_metrics, guided_metrics), errors, strict=True):
            mse = np.mean(error ** 2, dtype=np.float64)
            psnr = -10 * np.log10(mse) if mse else float("inf")
            np.testing.assert_allclose(psnr, metric["PSNR"], rtol=1e-6, atol=1e-6,
                                       err_msg=f"Saved render PSNR mismatch for {view}")
        diff = errors[1].mean(-1) - errors[0].mean(-1)
        row.update(mae_base=float(errors[0].mean()), mae_guided=float(errors[1].mean()),
                   mae_delta=float(diff.mean()), worse_pixel_fraction=float((diff > 1e-7).mean()))
        if masks:
            with Image.open(masks / f"{Path(view).stem}.png") as image:
                foreground = np.array(image.convert("L")) > 127
            if foreground.shape != diff.shape:
                raise ValueError(f"Foreground mask dimensions differ for {view}")
            for name, mask in (("foreground", foreground), ("background", ~foreground)):
                row[f"{name}_pixels"] = int(mask.sum())
                row[f"{name}_mae_delta"] = float(diff[mask].mean()) if mask.any() else None
        rows.append(row)
    rows.sort(key=lambda row: row["PSNR_delta"])
    statistics = {}
    for metric in ("PSNR", "SSIM", "LPIPS"):
        if any(row[f"{metric}_delta"] is None for row in rows):
            continue
        statistics[metric] = {side: describe(np, [row[f"{metric}_{side}"] for row in rows])
                              for side in ("base", "guided", "delta")}
        for side, report in (("base", base_report), ("guided", guided_report)):
            if report.get(metric) is not None:
                np.testing.assert_allclose(statistics[metric][side]["mean"], report[metric], atol=1e-7, rtol=1e-7)
        values = [row[f"{metric}_delta"] for row in rows]
        statistics[metric]["improved_views"] = sum(value < 0 if metric == "LPIPS" else value > 0 for value in values)
    mean = statistics["PSNR"]["delta"]["mean"]
    selected = {"worst": rows[0], "best": rows[-1],
                "near_mean_delta": min(rows, key=lambda row: abs(row["PSNR_delta"] - mean)),
                "near_zero_delta": min(rows, key=lambda row: abs(row["PSNR_delta"]))}
    if focus_view is not None:
        selected["focus"] = next(row for row in rows if row["input_view"] == focus_view)
    with (output / "per_view.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for name, row in selected.items():
        base, guided, target = images(row["input_view"])
        save_panel(np, output / name, base, guided, target, error_maps(np, base, guided, target),
                   treatment=treatment or "Rendering-guided", baseline=baseline)
    summary = {
        "attempt": str(attempt), "base": base_mode, "guided": guided_mode, "iterations": iterations,
        "evaluation_view_count": len(rows), "metrics": statistics, "selected_views": selected,
        "foreground_masks": str(masks) if masks else None,
        "position_prior_trace": trace_summary(np, attempt / guided_mode),
    }
    write_json(output / "summary.json", summary)
    return summary, rows


def main():
    import numpy as np

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", type=Path, default=ARCHIVE)
    parser.add_argument("--ray-ratio", type=int, choices=(1, 2), default=2)
    parser.add_argument("--foreground-masks", type=Path, help="Optional 8-bit masks named <input-view stem>.png")
    args = parser.parse_args()
    output = Path(mkdtemp(dir=ROOT / "runs", prefix="bonsai-guided-analysis-"))
    print(f"Analysis: {output}", flush=True)
    analyze(np, args.attempt.resolve(), output, args.ray_ratio, args.foreground_masks)


if __name__ == "__main__":
    main()
