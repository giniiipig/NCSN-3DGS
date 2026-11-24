"""Test SfM + NCSN with all 255 Bonsai training views and compare checkpoint continuation."""

import argparse
from contextlib import nullcontext, redirect_stderr, redirect_stdout
import json
from pathlib import Path
import shlex
import shutil
import sys
from tempfile import mkdtemp
from time import perf_counter
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parent))

from run import (
    BASE, CHECKPOINT, DATA, DENSE_B0, ITERATIONS, METRICS, ROOT, SOURCE, RAY_RUN, SCORE_RUN,
    configure_local_dependencies, distribution, load_cameras, optimization_options, read_config,
    render_panel, run_upstream, sample, save_figure, sha256, summarize, teacher_provenance,
    write_csv, write_json,
)

A, B, C = "A-sfm", "B-sfm-ncsn", "C-continue-teacher"
LABELS = {A: "SfM (A)", B: "SfM + NCSN (B)", C: "Continue teacher (C)"}
LAMBDA = 0.25
SEED = 0
DENSE = DENSE_B0.parent
CHECKPOINT_PATH = DENSE / "model" / f"chkpnt{ITERATIONS}.pth"


def checkpoint_globals(np, torch):
    # The project's teacher checkpoint stores a NumPy scalar as spatial_lr_scale.
    return torch.serialization.safe_globals([
        np.core.multiarray.scalar, np.dtype, type(np.dtype("float32")), type(np.dtype("float64")),
    ])


def prepare(np, torch, run):
    from plyfile import PlyData
    from scene.dataset_readers import readColmapSceneInfo
    from threadpoolctl import threadpool_limits

    dense, score, legacy = map(read_config, (DENSE, SCORE_RUN, BASE))
    train, test = dense["training_views"], dense["held_out_views"]
    support_views = score["views"]
    if ((len(train), len(test)) != (255, 37) or len(set(train + test)) != 292
            or not set(support_views) <= set(train) or test != legacy["held_out_views"]
            or support_views != legacy["training_views"] or dense["iterations"] != ITERATIONS
            or dense["seed"] != SEED or dense["image_sizes_wh"] != [[780, 520]]):
        raise ValueError("Dense and sparse archives do not match the expected Bonsai protocol")
    for filename, expected in dense["colmap_sha256"].items():
        if sha256(DATA / "sparse/0" / filename) != expected:
            raise ValueError(f"COLMAP input differs from the 255-view archive: {filename}")

    provenance = teacher_provenance(score, read_config(RAY_RUN), legacy, support_views, test, sha256(CHECKPOINT))
    with checkpoint_globals(np, torch):
        params, step = torch.load(CHECKPOINT_PATH, map_location="cpu", mmap=True, weights_only=True)
    checkpoint_points, xyz_dimensions = params[1].shape
    if step != ITERATIONS or xyz_dimensions != 3 or checkpoint_points <= 0 or not params[10]["state"]:
        raise ValueError("Archived continuation checkpoint has unexpected iteration, points or optimizer state")
    provenance.update(
        teacher_3dgs_train_rgb_outside_dense_target=0,
        teacher_evaluation_rgb_overlap=0,
        point_input_protocol="Provided full-scene COLMAP points and poses; all 292 images were registered",
        score_checkpoint=str(CHECKPOINT.relative_to(ROOT)),
        continuation_checkpoint=str(CHECKPOINT_PATH.relative_to(ROOT)),
    )
    source = DENSE / "scene/sparse/0/points3D.ply"
    initial_hash = sha256(source)
    if initial_hash != sha256(DENSE / "model/input.ply"):
        raise ValueError("The dense baseline did not train on the archived initialization")
    cloud = PlyData.read(source, mmap=False)
    points = cloud["vertex"].data
    xyz = np.column_stack([points[axis] for axis in "xyz"])
    if len(xyz) != 206_613 or not np.isfinite(xyz).all():
        raise ValueError("Unexpected initial point cloud")
    _, _, cameras = load_cameras(support_views)
    with threadpool_limits(limits=1, user_api="blas"):
        endpoint, accepted, trace, seconds = sample(
            np, torch, xyz, cameras, np.asarray(legacy["bounds_world"]), score, SEED, True
        )
    adjusted = xyz + LAMBDA * (endpoint - xyz)
    distances = np.linalg.norm(adjusted - xyz, axis=1)
    np.testing.assert_array_equal(adjusted[~accepted.any(axis=0)], xyz[~accepted.any(axis=0)])
    np.savez_compressed(run / "displacement.npz", original_xyz=xyz, adjusted_xyz=adjusted,
                        endpoint_xyz=endpoint, accepted=accepted, displacement_world=distances)
    rgb_names = ("red", "green", "blue")
    initial_rgb = np.column_stack([points[name] for name in rgb_names])
    for mode in (A, B):
        scene = run / mode / "scene"
        sparse = scene / "sparse/0"
        sparse.mkdir(parents=True)
        (scene / "images_4").symlink_to(DATA / "images_4", target_is_directory=True)
        for filename in dense["colmap_sha256"]:
            (sparse / filename).symlink_to(DATA / "sparse/0" / filename)
        destination = sparse / "points3D.ply"
        if mode == A:
            shutil.copyfile(source, destination)
        else:
            for axis, values in zip("xyz", adjusted.T, strict=True):
                points[axis] = values
            cloud.write(destination)
        loaded = readColmapSceneInfo(str(scene), "images_4", "", True, False)
        if ([cam.image_name for cam in loaded.train_cameras] != train
                or [cam.image_name for cam in loaded.test_cameras] != test):
            raise ValueError(f"Different official loader split in {mode}")
        np.testing.assert_array_equal(loaded.point_cloud.points, xyz if mode == A else adjusted)
        vertices = PlyData.read(destination, mmap=False)["vertex"].data
        np.testing.assert_array_equal(np.column_stack([vertices[name] for name in rgb_names]), initial_rgb)
    config = {
        "training_views": train, "held_out_views": test, "image_resolution": [780, 520],
        "initial_gaussians": len(xyz), "seed": SEED, "lambda": LAMBDA,
        "source_colmap_sha256": dense["colmap_sha256"], "original_ply_sha256": initial_hash,
        "adjusted_ply_sha256": sha256(run / B / "scene/sparse/0/points3D.ply"),
        "provenance": provenance, "proposal_frustum_views": support_views,
        "sampler": legacy["sampler"], "bounds_world": legacy["bounds_world"], "acceptance_trace": trace,
        "sigma_normalized": score["sigma_normalized"],
        "normalization_center_world": score["normalization_center_world"],
        "normalization_scale_world": score["normalization_scale_world"],
        "moved_points": int((distances > 0).sum()), "displacement_world": distribution(np, distances),
        "correction_cpu_seconds": seconds,
        "phase1_iterations": ITERATIONS, "continued_checkpoint_iteration": ITERATIONS,
        "continued_checkpoint_gaussians": checkpoint_points,
        "continued_final_iteration": 2 * ITERATIONS,
        "optimization": {A: optimization_options(ITERATIONS)[0], B: optimization_options(ITERATIONS)[0],
                         C: optimization_options(2 * ITERATIONS)[0]},
        "continuation_limit": "Stock restore resets RNG and camera queue. The checkpoint is saved after densification, whereas the displayed iteration-1000 PLY is saved before densification.",
        "archived_reference": json.loads((DENSE / "results.json").read_text()),
        "archived_ncsn_both_models_fit_seconds": json.loads((SCORE_RUN / "results.json").read_text())[
            "training_seconds_both_models"],
        "cuda_available": torch.cuda.is_available(), "torch": torch.__version__, "numpy": np.__version__,
        "code_sha256": {path.name: sha256(path) for path in
                        (Path(__file__), Path(__file__).with_name("run.py"), SOURCE / "train.py", SOURCE / "render.py")},
    }
    write_json(run / "config.json", config)
    print(f"Verified 255/37 split and {len(xyz)} common initial points, {config['moved_points']} moved", flush=True)
    return config


def train(np, torch, run, mode, config):
    arm = run / mode
    arm.mkdir(exist_ok=True)
    scene = run / (A if mode == C else mode) / "scene"
    model = arm / "model"
    iteration = 2 * ITERATIONS if mode == C else ITERATIONS
    continuation = ("--start_checkpoint", CHECKPOINT_PATH) if mode == C else ()
    write_json(arm / "config.json", {"iterations": iteration, "seed": SEED, "command_extra": list(map(str, continuation))})
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    with checkpoint_globals(np, torch) if mode == C else nullcontext():
        run_upstream("train.py", (
            "-s", scene, "-m", model, "-i", "images_4", "--eval", "-r", 1, "--data_device", "cpu",
            "--disable_viewer", "--seed", SEED, "--iterations", iteration, "--test_iterations", -1,
            "--save_iterations", iteration, "--checkpoint_iterations", iteration, *continuation,
        ))
    torch.cuda.synchronize()
    training_seconds = perf_counter() - start
    memory = torch.cuda.max_memory_allocated()
    checkpoint = model / f"chkpnt{iteration}.pth"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    start = perf_counter()
    run_upstream("render.py", ("-m", model, "--iteration", iteration, "--skip_train"))
    result = summarize(model, np, iterations=iteration, held_out_count=len(config["held_out_views"]))
    for filename, view in zip(sorted(result["per_view"]), config["held_out_views"], strict=True):
        result["per_view"][filename]["input_view"] = view
    result.update(
        seed=SEED, final_iteration=iteration, stage_3dgs_training_wall_seconds=training_seconds,
        render_and_metrics_seconds=perf_counter() - start, peak_training_memory_bytes=memory,
        correction_cpu_seconds=config["correction_cpu_seconds"] if mode == B else 0.,
        checkpoint=str(checkpoint.relative_to(run)),
        dependency={A: "Full-scene COLMAP inputs", B: "Full-scene COLMAP and same-255-view teacher NCSN",
                    C: "Full-scene COLMAP and archived same-255-view 3DGS checkpoint"}[mode],
    )
    write_json(model / "results.json", result)
    print(f"{mode}: {result['PSNR']:.4f} dB, {result['SSIM']:.5f} SSIM", flush=True)
    return result


def export(np, run, config, reports):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = []
    for filename, row in reports[A]["per_view"].items():
        line = {"image": row["input_view"]}
        for mode, result in reports.items():
            view = result["per_view"][filename]
            if view["input_view"] != line["image"]:
                raise ValueError("Per-view ordering differs")
            line.update({f"{mode}_{key}": view[key] for key in METRICS})
        line["B_minus_A_PSNR"] = line[f"{B}_PSNR"] - line[f"{A}_PSNR"]
        rows.append(line)
    write_csv(run / "per_view.csv", rows)
    contrasts = {f"{left}_minus_{right}": {key: reports[left][key] - reports[right][key] for key in METRICS}
                 for left, right in ((B, A), (B, C), (C, A))}
    counts = sum(row["B_minus_A_PSNR"] > 0 for row in rows)
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    ordered = sorted(row["B_minus_A_PSNR"] for row in rows)
    ax.bar(range(1, len(ordered) + 1), ordered)
    ax.set(xlabel="Held-out views ordered by PSNR change", ylabel="B − A PSNR (dB)")
    save_figure(fig, run, "per_view_psnr_delta")
    plt.close(fig)
    variants = [(LABELS[mode], run / mode, "model") for mode in reports]
    for label, index in (("worst", 0), ("median", len(rows) // 2), ("best", -1)):
        view = sorted(rows, key=lambda row: row["B_minus_A_PSNR"])[index]["image"]
        render_panel(np, plt, run, f"render_{label}", variants, with_errors=True, view=view)
    write_json(run / "results.json", {"status": "completed", "contrasts": contrasts,
                                     "B_improved_views_vs_A": counts, "modes": reports})
    lines = ["# Bonsai 255-view SfM + NCSN", "", "| 군 | PSNR (dB) | SSIM | Gaussian 수 | 이번 3DGS 학습 (초) |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for mode, result in reports.items():
        lines.append(f"| {LABELS[mode]} | {result['PSNR']:.4f} | {result['SSIM']:.5f} | "
                     f"{result['final_gaussians']} | {result['stage_3dgs_training_wall_seconds']:.3f} |")
    lines += ["", f"B−A PSNR {contrasts[f'{B}_minus_{A}']['PSNR']:+.4f} dB. "
                   f"B−C PSNR {contrasts[f'{B}_minus_{C}']['PSNR']:+.4f} dB. B가 A를 앞선 뷰 {counts}/37.",
              "", f"CPU 보정은 {config['correction_cpu_seconds']:.3f}초였다. B와 C는 보관 teacher의 첫 "
                  "1,000회에 의존한다. C는 그 체크포인트를 1,000회 더 학습했다. B에는 NCSN 사전 fit도 "
                  "필요했다. 추가 3DGS iteration 수는 같으며 총비용이 정확히 일치하는 설정은 아니다.",
              "", "모든 군은 전체 장면에서 얻은 COLMAP 모델을 공유한다. B와 C의 teacher는 "
                  "실험 대상과 같은 Bonsai의 255개 RGB에서 학습됐고, 이 집합과 평가 RGB 37장의 교집합은 0장이다. "
                  "렌더 평가는 seed 0에 한정한다."]
    (run / "REPORT.md").write_text("\n".join(lines) + "\n")


def execute(args, run):
    np = configure_local_dependencies()
    import torch

    torch.set_num_threads(1)
    if not args.prepare_only and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Use the RTX A5000 terminal.")
    config = prepare(np, torch, run)
    if args.prepare_only:
        write_json(run / "results.json", {"status": "initializations_prepared",
                                         "rendering_evaluation_complete": False,
                                         "moved_points": config["moved_points"],
                                         "displacement_world": config["displacement_world"],
                                         "correction_cpu_seconds": config["correction_cpu_seconds"]})
        return
    reports = {mode: train(np, torch, run, mode, config) for mode in (A, B, C)}
    export(np, run, config, reports)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    run = Path(mkdtemp(dir=ROOT / "runs", prefix="bonsai-sfm-ncsn-dense-"))
    print(f"Run: {run}", flush=True)
    with (run / "run.log").open("x", buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
        print(shlex.join([sys.executable, "-I", "-B", "-u", *sys.argv]), flush=True)
        try:
            execute(args, run)
        except Exception as error:
            traceback.print_exc()
            write_json(run / "failure.json", {"error": str(error)})
            failure = str(error)
        else:
            failure = None
    if failure is not None:
        raise SystemExit(f"{failure} See {run / 'run.log'}")
    print(f"Results: {run / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
