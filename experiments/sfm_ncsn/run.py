"""Compare SfM, SfM + NCSN and paired score-off on Bonsai."""

import argparse
from contextlib import redirect_stderr, redirect_stdout
from functools import partial
import json
from pathlib import Path
import shlex
import sys
from tempfile import mkdtemp
from time import perf_counter
import traceback
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from analyze_bonsai_prior_schedule import save_figure, write_csv
from analyze_bonsai_final import render_panel
from run_b0_smoke import ROOT, SOURCE, configure_local_dependencies, run_upstream, summarize
from run_bonsai_isotropic_comparison import (
    DATA, DENSE_B0, ITERATIONS, SCORE_RUN, STEPS_PER_LEVEL, STEP_FACTOR,
    check_scene, frustum_counts, make_scene, write_json,
)
from run_bonsai_prior_schedule import optimization_options
from run_bonsai_refinement_comparison import BASE, RAY_RUN, load_cameras, read_config, sha256, teacher_provenance
from run_bonsai_sparse_colmap import SIFT_BASELINE

SPARSE = ROOT / "runs/bonsai-sparse-colmap-v0a4qti7"
ARCHIVE = SPARSE / "gpu-18iewz_8"
CHECKPOINT = SCORE_RUN / "coordinates_only.pth"
STEPS = (100, 250, 500, 750, 1000)
TARGET_PSNR = 14.0
A, B, C, MID, FULL = "A-sfm", "B-sfm-ncsn", "C-score-off", "B-lambda-0.50", "B-lambda-1.00"
STRENGTH = {A: 0.0, B: 0.25, C: 0.25, MID: 0.50, FULL: 1.0}
LABEL = {A: "SfM (A)", B: "SfM + NCSN (B, 0.25)", C: "Score-off (C, 0.25)",
         MID: "SfM + NCSN (0.50)", FULL: "SfM + NCSN (1.00)"}
METRICS = ("PSNR", "SSIM")
SOURCE_FILES = ("cameras.txt", "images.txt", "test.txt")


def distribution(np, values):
    return {"mean": float(np.mean(values)), **dict(zip(
        ("min", "median", "p90", "p95", "max"), np.percentile(values, [0, 50, 90, 95, 100]).tolist()
    ))} if len(values) else None


def read_cloud(np, path):
    from plyfile import PlyData
    rows = PlyData.read(path, mmap=False)["vertex"].data
    xyz = np.column_stack([rows[name] for name in "xyz"])
    rgb = np.column_stack([rows[name] for name in ("red", "green", "blue")])
    return xyz, rgb


def verified_inputs(np, read_scene):
    from PIL import Image

    sparse, score, legacy = map(read_config, (SPARSE, SCORE_RUN, BASE))
    train, test = sparse["training_views"], sparse["held_out_views"]
    if len(set(train)) != 8 or len(train) != 8 or len(set(test)) != 37 or len(test) != 37 or set(train) & set(test):
        raise ValueError("Expected the original disjoint 8/37 split")
    if train != score["views"] or train != legacy["training_views"] or test != legacy["held_out_views"]:
        raise ValueError("Input split differs from the legacy score experiment")
    if sparse["iterations_each"] != ITERATIONS or STEPS[-1] != ITERATIONS:
        raise ValueError("Training budgets differ")
    camera_hashes = {name: sha256(DATA / "sparse/0" / name) for name in sparse["full_scene_pose_sha256"]}
    if camera_hashes != sparse["full_scene_pose_sha256"]:
        raise ValueError("COLMAP files differ from the SfM source")
    hashes = {}
    for name in train + test:
        image = DATA / "images_4" / name
        hashes[name] = sha256(image)
        if name in train and hashes[name] != sparse["input_sha256"][name]:
            raise ValueError(f"The archived SfM RGB differs for {name}")
        with Image.open(image) as rgb:
            if rgb.size != tuple(sparse["image_resolution"]):
                raise ValueError(f"Unexpected image resolution for {name}")
    pcd = SPARSE / SIFT_BASELINE / "scene"
    cloud_path = pcd / "sparse/0/points3D.ply"
    original, rgb = read_cloud(np, cloud_path)
    np.testing.assert_array_equal(check_scene(read_scene, pcd, train, test, count=831), original)
    with np.load(SPARSE / "triangulation.npz") as data:
        np.testing.assert_array_equal(original, data["xyz"])
        np.testing.assert_array_equal(rgb, data["rgb"])
        observation_views = data["observations"][:, (0, 2)]
    if not np.isfinite(original).all():
        raise ValueError("Nonfinite coordinates in archived cloud")
    checkpoint_hash = sha256(CHECKPOINT)
    provenance = teacher_provenance(score, read_config(RAY_RUN), legacy, train, test, checkpoint_hash)
    dense = read_config(DENSE_B0.parent)
    if (provenance["teacher_training_view_count"] != 255 or len(provenance["teacher_additional_views"]) != 247
            or test != dense["held_out_views"]):
        raise ValueError("Unexpected teacher provenance")
    sampler = legacy["sampler"]
    if (sampler["steps_per_level"], sampler["step_factor_times_sigma_squared"], sampler["seed"]) != (
        STEPS_PER_LEVEL, STEP_FACTOR, 1
    ):
        raise ValueError("Sampler constants differ from the legacy run")
    provenance.update(
        point_and_rgb_protocol=sparse["point_protocol"],
        score_checkpoint=str(CHECKPOINT.relative_to(ROOT)), score_checkpoint_sha256=checkpoint_hash,
        original_ply=str(cloud_path.relative_to(ROOT)), original_ply_sha256=sha256(cloud_path),
        triangulation_npz_sha256=sha256(SPARSE / "triangulation.npz"),
        image_sha256=hashes,
        independent_ground_truth="No independent registered depth or mesh identified in the project",
    )
    archived_cost = {
        "known_pose_sift_point_generation_seconds": sparse["triangulation_seconds"],
        "full_scene_pose_registration_seconds": None,
        "teacher_3dgs_training_wall_seconds": json.loads(
            (DENSE_B0.parent / "results.json").read_text())["training_seconds"],
        "ncsn_training_both_models_wall_seconds": json.loads(
            (SCORE_RUN / "results.json").read_text())["training_seconds_both_models"],
        "coordinate_ncsn_only_training_seconds": None,
        "coordinate_ncsn_feature_preparation_seconds": None,
    }
    return original, rgb, observation_views, train, test, score, np.asarray(legacy["bounds_world"]), provenance, archived_cost


def sample(np, torch, original, cameras, bounds, score_config, seed, use_score, *, checkpoint=CHECKPOINT):
    """Legacy E1 Langevin step with seed-specific paired diffusion draws."""
    from run_ncsn_isotropic_toy import ToyScoreNetwork

    start = perf_counter()
    model = None
    if use_score:
        with torch.random.fork_rng(devices=[]):
            model = ToyScoreNetwork(feature_dim=7)
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        model.eval()
    center = torch.tensor(score_config["normalization_center_world"], dtype=torch.float32)
    scale = score_config["normalization_scale_world"]
    coordinates = (torch.from_numpy(original) - center) / scale
    features = torch.zeros(len(original), 7)
    generator = torch.Generator(device="cpu").manual_seed(seed + 1)
    accepted_steps = []
    trace = []
    lower, upper = bounds
    with torch.inference_mode():
        for level in sorted(score_config["sigma_normalized"], reverse=True):
            sigma = torch.full((len(original), 1), level)
            h = STEP_FACTOR * level**2
            for step in range(STEPS_PER_LEVEL):
                drift = 0.
                if model is not None:
                    drift = (h / 2) * (-model(coordinates, sigma, features) / sigma)
                proposal = coordinates + drift + h**0.5 * torch.randn(coordinates.shape, generator=generator)
                world = (proposal * scale + center).numpy()
                in_box = ((world >= lower) & (world <= upper)).all(axis=1)
                visible = frustum_counts(np, world, cameras) >= 2
                valid = in_box & visible & np.isfinite(world).all(axis=1)
                coordinates[torch.from_numpy(valid)] = proposal[torch.from_numpy(valid)]
                accepted_steps.append(valid)
                trace.append({"sigma": level, "step": step + 1, "h": h, "acceptance": float(valid.mean())})
        end = (coordinates * scale + center).numpy()
    accepted_steps = np.stack(accepted_steps)
    end[~accepted_steps.any(axis=0)] = original[~accepted_steps.any(axis=0)]
    return end, accepted_steps, trace, perf_counter() - start


def geometry(np, original, xyz, cameras, observations, bounds, grid_min, grid_width):
    shifts, source_views_lost = [], 0
    for index, camera in enumerate(cameras):
        involved = (observations == index).any(axis=1)
        before, _, valid_before = camera.project(original[involved])
        after, _, valid_after = camera.project(xyz[involved])
        if not valid_before.all():
            raise ValueError("An original SfM row is invalid in its source view")
        shifts.extend(np.linalg.norm(after[valid_after] - before[valid_after], axis=1))
        source_views_lost += int((~valid_after).sum())
    movement = np.linalg.norm(xyz - original, axis=1)
    cells = np.floor((xyz - grid_min) / grid_width).astype(np.int64)
    _, counts = np.unique(cells, axis=0, return_counts=True)
    pairwise = np.linalg.norm(xyz[:, None] - xyz[None, :], axis=2)
    np.fill_diagonal(pairwise, np.inf)
    return {
        "distance_world": distribution(np, movement),
        "distance_moved_rows_only_world": distribution(np, movement[movement > 0]),
        "unmoved_rows": int((movement == 0).sum()),
        "outside_legacy_box": int((~((xyz >= bounds[0]) & (xyz <= bounds[1])).all(axis=1)).sum()),
        "under_two_training_frusta": int((frustum_counts(np, xyz, cameras) < 2).sum()),
        "original_sift_source_view_projections_lost": source_views_lost,
        "original_sift_source_view_projected_shift_px": distribution(np, shifts),
        "occupied_grid_cells": len(counts),
        "maximum_points_per_occupied_cell": int(counts.max()),
        "top_10_occupied_cells_point_fraction": float(np.sort(counts)[-10:].sum() / len(xyz)),
        "nearest_neighbor_distance_world": distribution(np, pairwise.min(axis=1)),
        "mean_xyz_world": xyz.mean(axis=0).tolist(),
    }


def prepare_modes(np, torch, run, seed, modes, inputs, camera_data, read_scene):
    original, _, _, _, _, score, bounds, provenance, _ = inputs
    _, _, cameras = camera_data
    directory = run / f"seed-{seed}"
    directory.mkdir(exist_ok=True)
    endpoints = {}
    if B in modes:
        endpoints["on"] = sample(np, torch, original, cameras, bounds, score, seed, True)
    elif MID in modes or FULL in modes:
        with np.load(directory / B / "sampler.npz") as replay:
            times = read_config(directory / B)["initialization"]
            endpoints["on"] = (replay["endpoint_xyz"], replay["accepted"], times["trace"], times["sampling_seconds"])
    if C in modes:
        endpoints["off"] = sample(np, torch, original, cameras, bounds, score, seed, False)

    for mode in modes:
        strength = STRENGTH[mode]
        if mode == A:
            endpoint = xyz = original
            accepted, trace, seconds = np.empty((0, len(original)), dtype=bool), [], 0.
        else:
            endpoint, accepted, trace, seconds = endpoints["off" if mode == C else "on"]
            xyz = endpoint if strength == 1 else original + strength * (endpoint - original)
        dependencies = {
            "pose": provenance["pose_protocol"],
            "point_rgb": provenance["point_and_rgb_protocol"],
            "score": provenance["score_protocol"] if mode not in (A, C) else "No learned score",
            "teacher_reference": provenance["teacher"] if mode != A else None,
            "teacher_derived_normalization_and_world_noise": mode != A,
        }
        initialization = {"lambda": strength, "sampling_seconds": seconds, "trace": trace,
                          "paired_diffusion_seed": seed + 1 if mode != A else None}
        save_initialization(np, directory / mode, mode, LABEL[mode], seed, inputs, camera_data,
                            read_scene, xyz, endpoint, accepted, initialization, dependencies)


def save_initialization(np, directory_mode, mode, label, seed, inputs, camera_data, read_scene,
                        xyz, endpoint, accepted, initialization, dependencies, *, extra_arrays=None):
    original, rgb, observations, train, test, _, bounds, provenance, _ = inputs
    intrinsics, registered, cameras = camera_data
    original_path = ROOT / provenance["original_ply"]
    grid_min = bounds[0]
    grid_width = (bounds[1] - grid_min) / 16
    start = perf_counter()
    scene = directory_mode / "scene"
    make_scene(scene, xyz, intrinsics, registered, train, test, colors=rgb)
    ply = scene / "sparse/0/points3D.ply"
    if mode == A:
        ply.write_bytes(original_path.read_bytes())
    parsed = check_scene(read_scene, scene, train, test, count=len(original))
    np.testing.assert_array_equal(parsed, xyz)
    _, actual_rgb = read_cloud(np, ply)
    np.testing.assert_array_equal(actual_rgb, rgb)
    for name in SOURCE_FILES:
        generated = scene / "sparse/0" / name
        archived = original_path.parent / name
        if sha256(generated) != sha256(archived):
            raise ValueError(f"Scene calibration or split changed for {mode}: {name}")
    np.savez_compressed(directory_mode / "sampler.npz", original_xyz=original, final_xyz=parsed,
                        endpoint_xyz=endpoint, accepted=accepted, rgb=rgb,
                        displacement_world=np.linalg.norm(parsed - original, axis=1), **(extra_arrays or {}))
    initialization_seconds = perf_counter() - start
    write_json(directory_mode / "config.json", {
        "method": label, "seed": seed, "initial_gaussians": len(original),
        "initial_ply_sha256": sha256(ply), "initialization": {
            **initialization, "scene_preparation_seconds": initialization_seconds,
        },
        "information_dependencies": dependencies,
        "geometry": geometry(np, original, parsed, cameras, observations, bounds, grid_min, grid_width),
    })
    print(f"Prepared seed {seed} {mode} ({len(parsed)} points)", flush=True)


def plot_geometry(np, plt, seed_dir, labels=LABEL):
    clouds, displacement = {}, {}
    for mode in labels:
        path = seed_dir / mode / "sampler.npz"
        if path.is_file():
            with np.load(path) as points:
                clouds[mode] = points["final_xyz"]
                displacement[mode] = points["displacement_world"]
    fig = plt.figure(figsize=(4.4 * len(clouds), 4.4), layout="constrained")
    all_xyz = np.concatenate(list(clouds.values()))
    lower, upper = all_xyz.min(axis=0), all_xyz.max(axis=0)
    for index, (mode, xyz) in enumerate(clouds.items(), 1):
        ax = fig.add_subplot(1, len(clouds), index, projection="3d")
        ax.scatter(*xyz.T, s=2.5, alpha=.6)
        ax.set(xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]), zlim=(lower[2], upper[2]),
               xlabel="X", ylabel="Y", zlabel="Z", title=labels[mode])
        ax.set_box_aspect(upper - lower)
        ax.view_init(elev=22, azim=-65)
    save_figure(fig, seed_dir, "point_clouds")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4.3), layout="constrained")
    csv_rows = [{"row": i, **{mode: distances[i] for mode, distances in displacement.items()}}
                for i in range(len(clouds[A]))]
    write_csv(seed_dir / "displacement.csv", csv_rows)
    for mode, distances in displacement.items():
        sorted_distances = np.sort(distances)
        ax.step(sorted_distances, np.arange(1, len(distances) + 1) / len(distances), where="post", label=labels[mode])
    ax.set(xlabel="Displacement from SfM (COLMAP world units)", ylabel="Empirical cumulative fraction")
    ax.legend()
    save_figure(fig, seed_dir, "displacement")
    plt.close(fig)


def score_lpips(np, torch, criterion, model, iteration, report):
    from PIL import Image

    directory = model / "test" / f"ours_{iteration}"

    def as_tensor(path):
        with Image.open(path) as image:
            pixels = np.array(image.convert("RGB"))
        return torch.from_numpy(pixels).permute(2, 0, 1)[None].cuda().float() / 127.5 - 1

    with torch.inference_mode():
        for filename, row in report["per_view"].items():
            row["LPIPS"] = criterion(as_tensor(directory / "renders" / filename),
                                     as_tensor(directory / "gt" / filename)).item()
    report["LPIPS"] = sum(row["LPIPS"] for row in report["per_view"].values()) / len(report["per_view"])


def cached_lpips(torch):
    cache = Path(torch.hub.get_dir()) / "checkpoints"
    if not all((cache / name).is_file() for name in ("alexnet-owt-7be5be79.pth", "alex.pth")):
        return None
    from lpipsPyTorch import LPIPS

    return LPIPS("alex", "0.1").cuda().eval()


def train_mode(np, torch, seed_dir, mode, seed, test, read_scene, archived_cost, criterion):
    from scene import Scene, sceneLoadTypeCallbacks
    from scene.gaussian_model import GaussianModel

    arm = seed_dir / mode
    config = read_config(arm)
    source = arm / "scene"
    model = arm / "model"
    elapsed = {}
    milestone_wall = {}
    setup, save = GaussianModel.training_setup, Scene.save
    excluded = 0.
    optimization_start = None

    def timed_setup(gaussians, options):
        nonlocal optimization_start
        setup(gaussians, options)
        torch.cuda.synchronize()
        optimization_start = perf_counter()

    def timed_save(scene, iteration):
        nonlocal excluded
        torch.cuda.synchronize()
        now = perf_counter()
        elapsed[iteration] = now - optimization_start - excluded
        milestone_wall[iteration] = now - wall_start
        save(scene, iteration)
        torch.cuda.synchronize()
        excluded += perf_counter() - now

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    with patch.dict(sceneLoadTypeCallbacks, {"Colmap": read_scene}):
        wall_start = perf_counter()
        with patch.object(GaussianModel, "training_setup", timed_setup), patch.object(Scene, "save", timed_save):
            run_upstream("train.py", (
                "-s", source, "-m", model, "-i", "images_4", "--eval", "-r", 1, "--data_device", "cpu",
                "--disable_viewer", "--seed", seed, "--iterations", ITERATIONS, "--test_iterations", -1,
                "--save_iterations", *STEPS, "--checkpoint_iterations", ITERATIONS,
            ))
        torch.cuda.synchronize()
        training_wall = perf_counter() - wall_start
        peak_memory = torch.cuda.max_memory_allocated()
        checkpoint = model / f"chkpnt{ITERATIONS}.pth"
        if not checkpoint.is_file() or set(elapsed) != set(STEPS):
            raise ValueError("Training failed to produce the planned snapshots and checkpoint")

        evaluation_start = perf_counter()
        convergence = []
        for iteration in STEPS:
            run_upstream("render.py", ("-m", model, "--iteration", iteration, "--skip_train"))
            result = summarize(model, np, iterations=iteration, held_out_count=len(test))
            for filename, view in zip(sorted(result["per_view"]), test, strict=True):
                result["per_view"][filename]["input_view"] = view
            if criterion is not None and iteration == ITERATIONS:
                score_lpips(np, torch, criterion, model, iteration, result)
            row = {"iteration": iteration, "optimization_seconds": elapsed[iteration],
                   "training_wall_seconds_to_snapshot": milestone_wall[iteration],
                   **{key: result[key] for key in METRICS}, "gaussians": result["final_gaussians"]}
            convergence.append(row)
            write_json(model / f"results-{iteration}.json", {**result, **row,
                       "information_dependencies": config["information_dependencies"]})
        evaluation_seconds = perf_counter() - evaluation_start

    init = config["initialization"]
    inference = init["sampling_seconds"]
    startup = inference + init["scene_preparation_seconds"]
    sfm = archived_cost["known_pose_sift_point_generation_seconds"]
    first_hit = next((row for row in convergence if row["PSNR"] >= TARGET_PSNR), None)
    result.update(
        seed=seed, initial_gaussians=config["initial_gaussians"], convergence=convergence,
        information_dependencies=config["information_dependencies"],
        checkpoint=str(checkpoint.relative_to(arm)), peak_training_memory_bytes=peak_memory,
        timing={
            "optimization_wall_seconds": elapsed[ITERATIONS],
            "3dgs_training_wall_seconds": training_wall,
            "inference_or_score_off_seconds": inference,
            "scene_preparation_seconds": init["scene_preparation_seconds"],
            "render_and_metrics_seconds": evaluation_seconds,
            "reused_inputs_to_trained_model_seconds": startup + training_wall,
            "reused_inputs_to_evaluated_model_seconds": startup + training_wall + evaluation_seconds,
            "estimated_known_pose_sift_to_trained_model_seconds": sfm + startup + training_wall,
        },
        psnr_target_db=TARGET_PSNR,
        first_sampled_target_iteration=first_hit["iteration"] if first_hit else None,
        first_sampled_target_optimization_seconds=first_hit["optimization_seconds"] if first_hit else None,
        first_sampled_target_seconds_after_reused_sfm=(startup + first_hit["training_wall_seconds_to_snapshot"]
                                                      if first_hit else None),
    )
    write_json(model / "results.json", result)
    return result


def report_seed(np, plt, seed_dir, reports, *, labels=LABEL, panel_modes=(A, B, C),
                pairs=((B, A), (C, A), (B, C), (MID, A), (FULL, A)), representative=False):
    modes = list(reports)
    rows = []
    for mode, result in reports.items():
        rows.append({"mode": mode, **{key: result[key] for key in (*METRICS, "LPIPS", "final_gaussians")},
                     **result["timing"], "first_sampled_target_iteration": result["first_sampled_target_iteration"],
                     "first_sampled_target_optimization_seconds": result["first_sampled_target_optimization_seconds"],
                     "first_sampled_target_seconds_after_reused_sfm": result["first_sampled_target_seconds_after_reused_sfm"]})
    write_csv(seed_dir / "comparison.csv", rows)
    for key in METRICS:
        fig, ax = plt.subplots(figsize=(7, 4.3), layout="constrained")
        for mode, result in reports.items():
            points = result["convergence"]
            ax.plot([row["iteration"] for row in points], [row[key] for row in points],
                    "o-", label=labels[mode])
        if key == "PSNR":
            ax.axhline(TARGET_PSNR, ls=":", color="gray", lw=1)
        ax.set(xlabel="3DGS iteration", ylabel="Mean PSNR (dB)" if key == "PSNR" else "Mean SSIM")
        ax.legend()
        save_figure(fig, seed_dir, f"convergence_{key.lower()}")
        plt.close(fig)

    views = []
    for filename, row in reports[A]["per_view"].items():
        view = row["input_view"]
        line = {"view": view}
        for mode, result in reports.items():
            recorded = result["per_view"][filename]
            if recorded["input_view"] != view:
                raise ValueError("View order differs across arms")
            for key in (*METRICS, "LPIPS"):
                line[f"{mode}_{key}"] = recorded.get(key)
        views.append(line)
    write_csv(seed_dir / "per_view.csv", views)

    def delta(row):
        return row[f"{B}_PSNR"] - row[f"{A}_PSNR"]

    strongest = max(views, key=delta)
    weakest = min(views, key=delta)
    panels = {"first_fixed_view": views[0]["view"], "largest_B_minus_A": strongest["view"],
              "smallest_B_minus_A": weakest["view"]}
    if representative:
        median_delta = float(np.median([delta(row) for row in views]))
        panels["representative"] = min(views, key=lambda row: abs(delta(row) - median_delta))["view"]
    # Use the existing view panel exporter with its expected run and model layout.
    write_json(seed_dir / "config.json", {"iterations": ITERATIONS})
    variants = [(labels[mode], seed_dir, f"{mode}/model") for mode in panel_modes if mode in reports]
    for name, view in panels.items():
        render_panel(np, plt, seed_dir, f"render_{name}", variants, view=view, with_errors=True)
    contrasts = {f"{mode}_minus_{baseline}": {key: reports[mode][key] - reports[baseline][key] for key in METRICS}
                 for mode, baseline in pairs
                 if mode in modes and baseline in modes}
    cost_contrasts = {
        key: reports[B]["timing"][key] - reports[A]["timing"][key]
        for key in ("optimization_wall_seconds", "reused_inputs_to_trained_model_seconds",
                    "reused_inputs_to_evaluated_model_seconds")
    }
    per_iteration_ab = [
        {"iteration": left["iteration"], **{key: right[key] - left[key] for key in METRICS}}
        for left, right in zip(reports[A]["convergence"], reports[B]["convergence"], strict=True)
    ]
    return {"contrasts": contrasts, "B_minus_A_cost_seconds": cost_contrasts,
            "render_panels": panels, "B_minus_A_by_iteration": per_iteration_ab,
            "extreme_B_minus_A_views": [{"view": row["view"], "delta_psnr": delta(row)}
                                       for row in (strongest, weakest)],
            "views_improved_B_vs_A_PSNR": sum(delta(row) > 0 for row in views),
            "modes": {mode: {key: value for key, value in result.items() if key != "per_view"}
                      for mode, result in reports.items()}}


def summarize_seeds(np, comparisons):
    rows = []
    for mode in next(iter(comparisons.values()))["modes"]:
        runs = [comparison["modes"][mode] for comparison in comparisons.values()]
        for key in (*METRICS, "LPIPS", "final_gaussians", "reused_inputs_to_trained_model_seconds"):
            values = [result[key] if key in result else result["timing"][key] for result in runs]
            values = [value for value in values if value is not None]
            rows.append({"arm": mode, "metric": key, "seeds": len(values),
                         "mean": float(np.mean(values)) if values else None,
                         "sample_sd": float(np.std(values, ddof=1)) if len(values) > 1 else None})
    for contrast in next(iter(comparisons.values()))["contrasts"]:
        for key in METRICS:
            values = [comparison["contrasts"][contrast][key] for comparison in comparisons.values()]
            rows.append({"arm": contrast, "metric": key, "seeds": len(values), "mean": float(np.mean(values)),
                         "sample_sd": float(np.std(values, ddof=1)) if len(values) > 1 else None})
    return rows


def run_experiment(args, run):
    import platform

    np = configure_local_dependencies()
    import torch
    from scene.dataset_readers import readColmapSceneInfo

    torch.set_num_threads(1)
    read_scene = partial(readColmapSceneInfo, llffhold=0)
    total_start = perf_counter()
    inputs = verified_inputs(np, read_scene)
    _, _, _, train, test, score, bounds, provenance, archived_cost = inputs
    camera_data = load_cameras(train)
    costs = {
        "historical_reference_seconds": archived_cost,
        "historical_timers": "Original runs and hardware; NCSN fit time covers two models",
        "cold_start_end_to_end": None,
        "cold_start_limit": "Full-scene COLMAP runtime and coordinate-only NCSN fit runtime unavailable",
        "online_timers": "Cached assets; scene preparation, sampler, training, rendering and metrics measured separately",
        "optimization_timing": "Wall clock from optimizer setup to each PLY save, excluding earlier PLY save durations",
        "shared_preflight_seconds": perf_counter() - total_start,
    }
    optimization, density = optimization_options(ITERATIONS)
    cuda = torch.cuda.is_available()
    config = {
        "command": shlex.join([sys.executable, "-I", "-B", "-u", *sys.argv]),
        "seed_order": args.seeds, "mode_order": [A, B] + ([] if args.ab_only else [C, MID, FULL]),
        "strength": STRENGTH, "strength_definition": "SfM + lambda * (sampler endpoint - SfM)",
        "primary_strength_selection": "Fixed at 0.25 before held-out rendering",
        "training_views": train, "held_out_views": test, "resolution": [780, 520], "initial_gaussians_each": 831,
        "iterations": ITERATIONS, "evaluation_iterations": STEPS, "psnr_target_db": TARGET_PSNR,
        "target_clock": "First sampled checkpoint at or above target; no interpolation",
        "optimization": optimization, "expected_densification_iterations": density,
        "initialization": "Identical ordered 8-bit RGB. Stock SH, rotation, opacity and nearest-neighbor scale rules.",
        "sampler": {
            "score": "-epsilon_theta(y, sigma, zero_features) / sigma",
            "step": "y_next = y + (h/2)*score + sqrt(h)*z; C disables score drift only",
            "h_over_sigma_squared": STEP_FACTOR, "steps_per_sigma": STEPS_PER_LEVEL,
            "sigma_levels": sorted(score["sigma_normalized"], reverse=True), "bounds_world": bounds.tolist(),
            "boundary_rule": "Reject proposals outside legacy box or fewer than two in-frame positive-depth training views; retain original start rows",
            "normalization_center_world": score["normalization_center_world"],
            "normalization_scale_world": score["normalization_scale_world"],
        },
        "provenance": provenance, "costs": costs,
        "archive_comparison_for_context_only": str((ARCHIVE / "comparison.json").relative_to(ROOT)),
        "torch": torch.__version__, "numpy": np.__version__, "platform": platform.platform(),
        "cuda_available": cuda, "gpu": torch.cuda.get_device_name() if cuda else None,
        "code_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in
                        (Path(__file__).resolve(), SOURCE / "train.py", SOURCE / "render.py",
                         SOURCE / "scene/gaussian_model.py")},
    }
    write_json(run / "config.json", config)
    if not args.prepare_only and not cuda:
        raise RuntimeError("CUDA is unavailable. 3DGS training and rendering did not start.")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    criterion = None
    lpips_status = "Preparation only"
    if not args.prepare_only:
        try:
            criterion = cached_lpips(torch)
            lpips_status = "AlexNet v0.1 at final iteration" if criterion is not None else "Local weights unavailable"
        except (OSError, RuntimeError) as error:
            lpips_status = f"Could not initialize LPIPS: {error}"
        print(f"LPIPS: {lpips_status}", flush=True)
    comparisons = {}
    for seed in args.seeds:
        seed_dir = run / f"seed-{seed}"
        reports = {}
        for modes in ([A, B], [] if args.ab_only else [C, MID, FULL]):
            if not modes:
                continue
            prepare_modes(np, torch, run, seed, modes, inputs, camera_data, read_scene)
            if args.prepare_only:
                continue
            for mode in modes:
                reports[mode] = train_mode(np, torch, seed_dir, mode, seed, test, read_scene, archived_cost, criterion)
                print(f"seed {seed} {mode}: {reports[mode]['PSNR']:.5f} dB, {reports[mode]['SSIM']:.5f} SSIM",
                      flush=True)
            if A in modes:
                write_json(seed_dir / "AB_pilot.json", {
                    "information_dependencies": {mode: reports[mode]["information_dependencies"] for mode in modes},
                    "B_minus_A": {key: reports[B][key] - reports[A][key] for key in METRICS},
                    "mode_results": {mode: str((seed_dir / mode / "model/results.json").relative_to(run))
                                     for mode in modes},
                })
        plot_geometry(np, plt, seed_dir)
        if reports:
            comparisons[str(seed)] = report_seed(np, plt, seed_dir, reports)
            write_json(seed_dir / "comparison.json", comparisons[str(seed)])

    aggregate = summarize_seeds(np, comparisons) if comparisons else []
    if aggregate:
        write_csv(run / "seed_statistics.csv", aggregate)
    write_json(run / "results.json", {
        "status": "initializations_prepared" if args.prepare_only else "completed",
        "rendering_evaluation_complete": not args.prepare_only,
        "provenance": provenance, "comparisons": comparisons, "seed_aggregate": aggregate, "costs": costs,
        "lpips": lpips_status,
        "geometry": {str(seed): {mode: read_config(run / f"seed-{seed}" / mode)["geometry"]
                                 for mode in config["mode_order"]} for seed in args.seeds},
        "session_wall_seconds": perf_counter() - total_start,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--ab-only", action="store_true", help="Stop at the primary A/B comparison")
    parser.add_argument("--prepare-only", action="store_true", help="Build and analyze the initializations on CPU")
    args = parser.parse_args()
    if any(seed < 0 or seed >= 2**32 for seed in args.seeds) or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use unique seeds in the range 0 to 2**32 - 1")

    run = Path(mkdtemp(dir=ROOT / "runs", prefix="bonsai-sfm-ncsn-"))
    print(f"Run: {run}", flush=True)
    with (run / "run.log").open("x", buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
        print(shlex.join([sys.executable, "-I", "-B", "-u", *sys.argv]), flush=True)
        try:
            run_experiment(args, run)
        except Exception as error:
            traceback.print_exc()
            write_json(run / "failure.json", {"error": str(error)})
            failure = str(error)
        else:
            failure = None
    if failure:
        raise SystemExit(f"{failure} See {run / 'run.log'}")
    print(f"Results: {run / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
