"""Run the final controlled dense ablation and two independent Kitchen transfer experiments."""

import argparse
from contextlib import redirect_stderr, redirect_stdout, nullcontext
import json
from pathlib import Path
import shlex
import sys
from tempfile import mkdtemp
from time import perf_counter
import traceback
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from run import (ROOT, SOURCE, cached_lpips, configure_local_dependencies, distribution, optimization_options,
                 read_config, render_panel, run_upstream, save_figure, score_lpips, sha256, summarize,
                 write_csv, write_json)

DENSE = ROOT / "runs/bonsai-sfm-ncsn-dense-x84oldnt"
DENSE_MODES = {0.: "A-sfm", .025: "lambda-0.025", .05: "lambda-0.05",
               .10: "lambda-0.10", .25: "lambda-0.25"}
ITERATIONS = 1000


def json_file(path):
    return json.loads(path.read_text())


def fixed_centers(np, torch, original, expected):
    from scene.gaussian_model import GaussianModel

    create = GaussianModel.create_from_pcd

    def initialize(model, cloud, cameras, scale):
        np.testing.assert_array_equal(cloud.points, expected)
        create(model, cloud._replace(points=original), cameras, scale)
        with torch.no_grad():
            model._xyz.copy_(torch.as_tensor(cloud.points, device=model._xyz.device, dtype=model._xyz.dtype))
        if not model._xyz.requires_grad:
            raise RuntimeError("XYZ should be trainable after initialization")

    return patch.object(GaussianModel, "create_from_pcd", initialize)


def train(np, torch, arm, config, *, freeze_scale_from=None, reader=None, teacher_only=False):
    from scene import sceneLoadTypeCallbacks

    model = arm / "model"
    args = ("-s", arm / "scene", "-m", model, "-i", "images_4", "--eval", "-r", 1,
            "--data_device", "cpu", "--disable_viewer", "--seed", config["seed"],
            "--iterations", ITERATIONS, "--test_iterations", -1, "--save_iterations", ITERATIONS,
            "--checkpoint_iterations", ITERATIONS)
    scene_patch = patch.dict(sceneLoadTypeCallbacks, {"Colmap": reader}) if reader else nullcontext()
    property_patch = fixed_centers(np, torch, *freeze_scale_from) if freeze_scale_from else nullcontext()
    torch.cuda.empty_cache()
    start = perf_counter()
    with scene_patch, property_patch:
        run_upstream("train.py", args)
    torch.cuda.synchronize()
    training_seconds = perf_counter() - start
    checkpoint = model / f"chkpnt{ITERATIONS}.pth"
    if not checkpoint.is_file():
        raise RuntimeError(f"Missing checkpoint: {checkpoint}")
    if teacher_only:
        return training_seconds
    start = perf_counter()
    with patch.dict(sceneLoadTypeCallbacks, {"Colmap": reader}) if reader else nullcontext():
        run_upstream("render.py", ("-m", model, "--iteration", ITERATIONS, "--skip_train"))
    report = summarize(model, np, iterations=ITERATIONS, held_out_count=len(config["held_out_views"]))
    for key, name in zip(sorted(report["per_view"]), config["held_out_views"], strict=True):
        report["per_view"][key]["input_view"] = name
    try:
        criterion = cached_lpips(torch)
        if criterion is not None:
            score_lpips(np, torch, criterion, model, ITERATIONS, report)
    except (OSError, RuntimeError) as error:
        print(f"LPIPS unavailable: {error}", flush=True)
        report["LPIPS"] = None
        for row in report["per_view"].values():
            row.pop("LPIPS", None)
    report.update(training_seconds=training_seconds, render_metrics_seconds=perf_counter() - start,
                  checkpoint=str(checkpoint.relative_to(ROOT)))
    write_json(model / "results.json", report)
    print(f"{arm.name}: {report['PSNR']:.4f} dB / {report['SSIM']:.5f} SSIM", flush=True)
    return report


def audit_dense(np):
    from plyfile import PlyData

    config = read_config(DENSE)
    results = json_file(DENSE / "results.json")
    if (results["status"] != "completed" or config["seed"] != 0 or config["phase1_iterations"] != ITERATIONS
            or config["lambda"] != .25 or config["initial_gaussians"] != 206613
            or len(config["training_views"]) != 255 or len(config["held_out_views"]) != 37
            or config["optimization"]["A-sfm"] != optimization_options(ITERATIONS)[0]
            or config["optimization"]["B-sfm-ncsn"] != config["optimization"]["A-sfm"]
            or sha256(SOURCE / "scene/gaussian_model.py") != read_config(ROOT / "runs/bonsai-sfm-ncsn-p4zjul6p")[
                "code_sha256"]["vendor/gaussian-splatting/scene/gaussian_model.py"]
            or sha256(SOURCE / "train.py") != config["code_sha256"]["train.py"]
            or sha256(SOURCE / "render.py") != config["code_sha256"]["render.py"]):
        raise ValueError("Archived dense experiment differs from the intended controls")
    path_a = DENSE / "A-sfm/scene/sparse/0/points3D.ply"
    path_b = DENSE / "B-sfm-ncsn/scene/sparse/0/points3D.ply"
    for path, field, mode in ((path_a, "original_ply_sha256", "A-sfm"),
                              (path_b, "adjusted_ply_sha256", "B-sfm-ncsn")):
        if sha256(path) != config[field] or sha256(DENSE / mode / "model/input.ply") != config[field]:
            raise ValueError(f"Archive PLY changed: {path}")
        saved = results["modes"][mode]
        if [row["input_view"] for _, row in sorted(saved["per_view"].items())] != config["held_out_views"]:
            raise ValueError("Archive evaluation split differs")
    cloud_a, cloud_b = [PlyData.read(path, mmap=False)["vertex"].data for path in (path_a, path_b)]
    for name in cloud_a.dtype.names:
        if name not in "xyz":
            np.testing.assert_array_equal(cloud_a[name], cloud_b[name])
    original = np.column_stack([cloud_a[axis] for axis in "xyz"])
    with np.load(DENSE / "displacement.npz") as archive:
        np.testing.assert_array_equal(original, archive["original_xyz"])
        endpoint = archive["endpoint_xyz"]
        np.testing.assert_array_equal(original + .25 * (endpoint - original), archive["adjusted_xyz"])
        np.testing.assert_array_equal(np.column_stack([cloud_b[axis] for axis in "xyz"]), archive["adjusted_xyz"])
    return config, results, original, endpoint


def dense(np, torch, run, gpu):
    from plyfile import PlyData
    from scene.dataset_readers import readColmapSceneInfo

    config, archived, original, endpoint = audit_dense(np)
    config = {**config, "iterations": ITERATIONS, "lambda_sweep": list(DENSE_MODES),
              "archive_directory": str(DENSE.relative_to(ROOT)),
              "reuse": {"lambda_0": "Archived stock SfM, equivalent fixed-scale initialization",
                        "lambda_0.25": "Historical comparison only; stock initialization recomputed scale"}}
    write_json(run / "config.json", config)
    write_json(run / "archive_audit.json", {"status": "verified", "old_lambda_0.25_comparable": False,
               "reason": "GaussianModel.create_from_pcd computes distCUDA2 from adjusted XYZ",
               "historical_baseline": {key: archived["modes"]["A-sfm"][key] for key in ("PSNR", "SSIM")},
               "historical_lambda_0.25": {key: archived["modes"]["B-sfm-ncsn"][key] for key in ("PSNR", "SSIM")}})
    (run / "A-sfm").symlink_to(DENSE / "A-sfm", target_is_directory=True)
    metrics = {"A-sfm": archived["modes"]["A-sfm"]}
    metrics["A-sfm"]["training_seconds"] = metrics["A-sfm"]["stage_3dgs_training_wall_seconds"]
    records = {}
    for strength, mode in DENSE_MODES.items():
        start = perf_counter()
        xyz = original if strength == 0 else original + strength * (endpoint - original)
        replay_seconds = perf_counter() - start
        shift = np.linalg.norm(xyz - original, axis=1)
        records[mode] = {"lambda": strength, "movement_world": distribution(np, shift),
                         "cached_endpoint_interpolation_seconds": replay_seconds,
                         "archived_endpoint_sampling_cpu_seconds": config["correction_cpu_seconds"] if strength else 0.,
                         "initial_gaussians": len(xyz)}
        if not strength:
            continue
        arm = run / mode
        scene = arm / "scene"
        source = DENSE / "A-sfm/scene/sparse/0"
        sparse = scene / "sparse/0"
        sparse.mkdir(parents=True)
        (scene / "images_4").symlink_to((DENSE / "A-sfm/scene/images_4").resolve(), target_is_directory=True)
        for name in ("cameras.bin", "images.bin", "points3D.bin"):
            (sparse / name).symlink_to((source / name).resolve())
        cloud = PlyData.read(source / "points3D.ply", mmap=False)
        for axis, values in zip("xyz", xyz.T, strict=True):
            cloud["vertex"].data[axis] = values
        cloud.write(sparse / "points3D.ply")
        loaded = readColmapSceneInfo(str(scene), "images_4", "", True, False)
        if ([camera.image_name for camera in loaded.train_cameras] != config["training_views"]
                or [camera.image_name for camera in loaded.test_cameras] != config["held_out_views"]):
            raise ValueError("Dense loader split changed")
        np.testing.assert_array_equal(loaded.point_cloud.points, xyz)
        records[mode]["initial_ply_sha256"] = sha256(sparse / "points3D.ply")
        write_json(arm / "config.json", {"iterations": ITERATIONS, **records[mode]})
        if gpu:
            metrics[mode] = train(np, torch, arm, config, freeze_scale_from=(original, xyz))
    report(np, run, config, records, metrics, gpu)


def report(np, run, config, records, metrics, gpu):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = []
    baseline = next(iter(records))
    contrasts = {}
    for mode, record in records.items():
        movement = record["movement_world"]
        row = {"arm": mode, "lambda": record.get("lambda"), "initial_gaussians": record["initial_gaussians"],
               **{f"distance_{key}": movement[key] for key in ("mean", "median", "max")},
               "correction_cpu_seconds": record.get("sampling_seconds",
                                                      record.get("archived_endpoint_sampling_cpu_seconds", 0.))}
        result = metrics.get(mode, {})
        row.update({key: result.get(key) for key in ("PSNR", "SSIM", "LPIPS", "final_gaussians", "training_seconds")})
        rows.append(row)
        if gpu and mode != baseline:
            contrasts[mode] = {key: metrics[mode][key] - metrics[baseline][key] for key in ("PSNR", "SSIM")}
    write_csv(run / "comparison.csv", rows)
    if gpu:
        views = []
        for filename, entry in sorted(metrics[baseline]["per_view"].items()):
            line = {"view": entry["input_view"]}
            for mode, result in metrics.items():
                view = result["per_view"][filename]
                if view["input_view"] != entry["input_view"]:
                    raise ValueError("Evaluation order differs")
                for key in ("PSNR", "SSIM"):
                    line[f"{mode}_{key}"] = view[key]
                    line[f"{mode}_delta_{key}"] = view[key] - entry[key]
            views.append(line)
        write_csv(run / "per_view.csv", views)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
        dense_grid = all(row["lambda"] is not None for row in rows)
        for ax, key in zip(axes, ("PSNR", "SSIM")):
            x = [row["lambda"] if dense_grid else row["arm"] for row in rows]
            ax.plot(x, [row[key] for row in rows], "o-")
            ax.set(ylabel=key, xlabel="Lambda" if dense_grid else "Initialization")
            if not dense_grid:
                ax.tick_params(axis="x", labelrotation=25)
        save_figure(fig, run, "render_metrics")
        plt.close(fig)
        variants = [(mode, run / mode, "model") for mode in metrics]
        reference = next(mode for mode in records if mode != baseline)
        views.sort(key=lambda row: row[f"{reference}_delta_PSNR"])
        for label, index in (("worst", 0), ("median", len(views)//2), ("best", -1)):
            render_panel(np, plt, run, f"render_{label}", variants, with_errors=True, view=views[index]["view"])
    write_json(run / "results.json", {"status": "completed" if gpu else "cpu_prepared",
                                      "records": records, "metrics": metrics, "contrasts_vs_sfm": contrasts})
    lines = ["# " + run.name, "", "## 실제 측정", "",
             "| 군 | 평균 이동 | PSNR | SSIM | 최종 Gaussian | 3DGS 학습 초 |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for row in rows:
        details = [str(row[key]) if row[key] is not None else "미측정"
                   for key in ("PSNR", "SSIM", "final_gaussians", "training_seconds")]
        lines.append(f"| {row['arm']} | {row['distance_mean']:.5f} | {' | '.join(details)} |")
    lines += ["", "[설정과 정보 의존성](config.json) · [비교 CSV](comparison.csv)",
              "", "평가 뷰 지표는 렌더 품질에 한정한다. 독립 기하 GT는 평가하지 않았다. "
                  "LPIPS는 로컬 가중치로 계산할 수 있는 경우에만 CSV에 기록한다."]
    if config.get("reuse"):
        lines += ["", "λ=0.25의 보관값은 재계산 scale을 사용했다. 고정 scale sweep에서 해당 군을 별도로 학습한다. "
                      "λ는 평가 전에 모두 지정했다. 별도 validation 없는 강도 비교 결과다."]
    if gpu:
        lines += ["", "[뷰별 차이](per_view.csv) · [정량 그래프](render_metrics.pdf) · [대표 렌더 및 오차](render_median.pdf)"]
    (run / "REPORT.md").write_text("\n".join(lines) + "\n")


def integrated(batch, runs, failures):
    lines = ["# NCSN + 3DGS 통합 실험", "", "| 실험 | 군 | PSNR | SSIM | LPIPS | 초기 Gaussian | 최종 Gaussian |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for name, run in runs.items():
        comparison = run / "comparison.csv"
        if not comparison.is_file():
            lines.append(f"| {name} | 준비 또는 실행 실패 | — | — | — | — | — |")
            continue
        import csv
        with comparison.open() as stream:
            for row in csv.DictReader(stream):
                values = [row[key] or "미측정" for key in
                          ("arm", "PSNR", "SSIM", "LPIPS", "initial_gaussians", "final_gaussians")]
                lines.append(f"| {name} | {' | '.join(values)} |")
    lines += ["", "## 연구 질문", ""]
    for name, left, right, question in (
        ("dense", "lambda-0.025", "A-sfm", "RQ1. Dense 입력에서 약한 보정"),
        ("transfer", "B-bonsai-legacy", "C-score-off", "RQ2. Bonsai→Kitchen score 기여"),
        ("multi", "C-multi-score-on", "E-matched-bonsai", "RQ3. 학습 예산을 맞춘 다중 장면 효과"),
    ):
        if name not in runs or not (runs[name] / "results.json").is_file():
            lines.append(f"- {question} · 새 GPU 결과 없음.")
            continue
        output = json_file(runs[name] / "results.json")
        measured = output["metrics"]
        if output["status"] != "completed":
            lines.append(f"- {question} · CPU 준비 단계. 새 GPU 결과 없음.")
            continue
        if name == "dense":
            deltas = {mode: measured[mode]["PSNR"] - measured[right]["PSNR"] for mode in DENSE_MODES.values()
                      if mode != right}
            outcome = ", ".join(f"{mode} {value:+.3f} dB" for mode, value in deltas.items())
        else:
            outcome = f"{left} − {right} {measured[left]['PSNR']-measured[right]['PSNR']:+.3f} dB"
            controls = ("A-sfm", "D-multi-score-off") if name == "multi" else ("A-sfm",)
            outcome += ", " + ", ".join(
                f"{left} − {mode} {measured[left]['PSNR']-measured[mode]['PSNR']:+.3f} dB" for mode in controls)
        lines.append(f"- {question} · {outcome}.")
    lines += ["", "기존 Bonsai 8-view의 보정군은 같은 장면의 255-view teacher에 의존했다. "
              "8/255-view는 SfM 입력 품질과 점 수도 달라 이미지 수의 인과 효과를 분리할 수 없다. "
              "Kitchen 결과는 지정한 장면·seed 및 알려진 포즈 조건에 한정한다. 독립 표면 GT는 미평가다.", ""]
    for name, run in runs.items():
        filename = "REPORT.md" if (run / "REPORT.md").is_file() else "failure.json"
        lines.append(f"- [{name} 실행](../{run.name}/{filename})")
    (batch / "REPORT.md").write_text("\n".join(lines) + "\n")
    write_json(batch / "results.json", {"runs": {name: str(run.relative_to(ROOT)) for name, run in runs.items()},
                                       "failures": failures})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiments", nargs="*", choices=("dense", "transfer", "multi"))
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    chosen = args.experiments or ["dense", "transfer", "multi"]
    if args.seed != 0 and "dense" in chosen:
        parser.error("The dense audit and archived endpoint use seed 0")
    np = configure_local_dependencies()
    import torch
    from final_transfer import transfer

    torch.set_num_threads(1)
    if not args.prepare_only and not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. Use --prepare-only or execute from the RTX A5000 terminal.")
    batch = Path(mkdtemp(dir=ROOT / "runs", prefix="ncsn-final-summary-"))
    failures = []
    runs = {}
    for name in chosen:
        run = Path(mkdtemp(dir=ROOT / "runs", prefix=f"ncsn-final-{name}-"))
        runs[name] = run
        print(f"{name}: {run}", flush=True)
        with (run / "run.log").open("x", buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
            print(shlex.join([sys.executable, "-I", "-B", "-u", *sys.argv]), flush=True)
            try:
                if name == "dense":
                    dense(np, torch, run, not args.prepare_only)
                else:
                    transfer(np, torch, run, not args.prepare_only, name, args.seed,
                             previous=runs.get("transfer") if name == "multi" else None)
            except Exception as error:
                traceback.print_exc()
                write_json(run / "failure.json", {"error": str(error)})
                failures.append(f"{name}: {error}")
        print(f"{name}: {run / ('failure.json' if (run / 'failure.json').exists() else 'REPORT.md')}", flush=True)
        integrated(batch, runs, failures)
    print(f"Integrated report: {batch / 'REPORT.md'}", flush=True)
    if failures:
        raise SystemExit("\n".join(failures))


if __name__ == "__main__":
    main()
