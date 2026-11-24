"""Compare random and isotropic NCSN initialization on sparse-view bonsai."""

import argparse
from functools import partial
import hashlib
import json
from pathlib import Path
import runpy
import sys
from tempfile import mkdtemp
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_b0_smoke import ROOT, SOURCE, configure_local_dependencies, run_upstream, summarize
sys.path.insert(0, str(ROOT))

DATA = ROOT / "data/mipnerf360/bonsai"
DENSE_B0 = ROOT / "runs/B0-bonsai-pilot-nk7zmog6/config.json"
SCORE_RUN = ROOT / "runs/NCSN-iso-bonsai-9ptcvz6h"
MODES = ("B1-random", "E1-isotropic")
COUNT = 4_096
ITERATIONS = 1_000
STEPS_PER_LEVEL = 8
STEP_FACTOR = 0.15
SEED = 0


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def frustum_counts(np, points, cameras):
    return np.sum([cam.project(points)[2] for cam in cameras], axis=0)


def random_candidates(np, cameras):
    centers = np.stack([cam.center for cam in cameras])
    axes = np.stack([cam.rotation[2] for cam in cameras])
    projectors = np.eye(3) - axes[:, :, None] * axes[:, None, :]
    focus = np.linalg.lstsq(projectors.sum(0), (projectors @ centers[..., None]).sum(0),
                           rcond=None)[0].ravel()
    radius = 0.65 * np.median(np.linalg.norm(centers - focus, axis=1))
    if not np.isfinite(radius) or radius <= 0:
        raise RuntimeError("Invalid bounds derived from training cameras")
    lower, upper = focus - radius, focus + radius
    rng = np.random.default_rng(SEED)
    pool = rng.uniform(lower, upper, size=(COUNT * 16, 3))
    points = pool[frustum_counts(np, pool, cameras) >= 2][:COUNT]
    if len(points) != COUNT:
        raise RuntimeError("Insufficient random candidates inside at least two training frusta")
    return points.astype(np.float32), lower, upper


def sample_e1(np, torch, points, cameras, lower, upper, ncsn_config, *, use_score=True):
    from run_ncsn_isotropic_toy import ToyScoreNetwork

    checkpoint = SCORE_RUN / "coordinates_only.pth"
    if use_score:
        model = ToyScoreNetwork(feature_dim=7)
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        model.eval()
    center = torch.tensor(ncsn_config["normalization_center_world"], dtype=torch.float32)
    scale = ncsn_config["normalization_scale_world"]
    coordinates = (torch.from_numpy(points) - center) / scale
    zero_features = torch.zeros(len(points), 7)
    rng = torch.Generator().manual_seed(SEED + 1)
    trace = []
    with torch.no_grad():
        for level in sorted(ncsn_config["sigma_normalized"], reverse=True):
            sigma = torch.full((len(points), 1), level)
            h = STEP_FACTOR * level ** 2
            accepted = 0
            for _ in range(STEPS_PER_LEVEL):
                drift = 0.
                if use_score:
                    score = -model(coordinates, sigma, zero_features) / sigma
                    drift = (h / 2) * score
                diffusion = h ** 0.5 * torch.randn(coordinates.shape, generator=rng)
                proposal = coordinates + drift + diffusion
                world = (proposal * scale + center).numpy()
                inside = ((world >= lower) & (world <= upper)).all(axis=1)
                visible = frustum_counts(np, world, cameras) >= 2
                valid = torch.from_numpy(inside & visible & np.isfinite(world).all(axis=1))
                coordinates[valid] = proposal[valid]
                accepted += int(valid.sum())
            trace.append({"sigma": level, "proposal_acceptance": accepted / (len(points) * STEPS_PER_LEVEL)})
    return (coordinates * scale + center).numpy(), trace, checkpoint if use_score else None


def describe(np, points, cameras, lower, upper):
    if len(points) != COUNT or not np.isfinite(points).all():
        raise RuntimeError("Invalid initial point cloud")
    valid = frustum_counts(np, points, cameras)
    in_bounds = ((points >= lower) & (points <= upper)).all(axis=1)
    if not in_bounds.all() or (valid < 2).any():
        raise RuntimeError("Candidate outside the configured initial support")
    cells = np.floor(16 * (points - lower) / (upper - lower)).astype(np.int32).clip(0, 15)
    return {
        "point_count": len(points),
        "exact_duplicates": len(points) - len(np.unique(points, axis=0)),
        "occupied_grid_cells_out_of_4096": len(np.unique(cells, axis=0)),
        "mean_valid_training_views": float(valid.mean()),
    }


def make_scene(scene, points, intrinsics, registered, train, test, *, colors=None, data=DATA):
    sparse = scene / "sparse/0"
    sparse.mkdir(parents=True)
    images = scene / "images_4"
    images.mkdir()
    names = sorted(train + test)
    camera_ids = sorted({registered[name].camera_id for name in names})
    (sparse / "cameras.txt").write_text("".join(
        f"{cam.id} {cam.model} {cam.width} {cam.height} "
        + " ".join(map(str, cam.params)) + "\n"
        for cam in (intrinsics[camera_id] for camera_id in camera_ids)
    ))
    with (sparse / "images.txt").open("w") as out:
        for name in names:
            image = registered[name]
            pose = " ".join(map(str, (*image.qvec, *image.tvec)))
            out.write(f"{image.id} {pose} {image.camera_id} {name}\n\n")
            (images / name).symlink_to(data / "images_4" / name)
    (sparse / "test.txt").write_text("\n".join(test) + "\n")
    if colors is None:
        colors = [(128, 128, 128)] * len(points)
    with (sparse / "points3D.txt").open("w") as out:
        for index, ((x, y, z), (r, g, b)) in enumerate(zip(points, colors, strict=True), 1):
            out.write(f"{index} {x:.10g} {y:.10g} {z:.10g} {int(r)} {int(g)} {int(b)} 0\n")


def check_scene(read_scene, scene, train, test, *, count=COUNT):
    loaded = read_scene(str(scene), "images_4", "", True, False)
    if (
        [cam.image_name for cam in loaded.train_cameras] != train
        or [cam.image_name for cam in loaded.test_cameras] != test
        or loaded.point_cloud is None
        or len(loaded.point_cloud.points) != count
    ):
        raise RuntimeError(f"Unexpected pose split or point cloud in {scene}")
    return loaded.point_cloud.points


def prepare(np, torch, run, read_scene):
    from PIL import Image
    from ncsn.geometry import PinholeCamera

    torch.set_num_threads(1)
    dense = json.loads(DENSE_B0.read_text())
    ncsn_config = json.loads((SCORE_RUN / "config.json").read_text())
    train, test = sorted(ncsn_config["views"]), sorted(dense["held_out_views"])
    if len(train) != 8 or len(test) != 37 or not set(train) <= set(dense["training_views"]) or set(train) & set(test):
        raise RuntimeError("The proposed training and evaluation split is incompatible with B0")
    loader = runpy.run_path(str(SOURCE / "scene/colmap_loader.py"))
    intrinsics = loader["read_intrinsics_binary"](DATA / "sparse/0/cameras.bin")
    registered = {im.name: im for im in loader["read_extrinsics_binary"](
        DATA / "sparse/0/images.bin").values()}
    cameras = []
    for name in train:
        image = registered[name]
        with Image.open(DATA / "images_4" / name) as rgb:
            cameras.append(PinholeCamera.from_colmap(intrinsics[image.camera_id], image, rgb.size))

    start = perf_counter()
    b1, lower, upper = random_candidates(np, cameras)
    e1, trace, checkpoint = sample_e1(np, torch, b1, cameras, lower, upper, ncsn_config)
    preparation_seconds = perf_counter() - start
    for mode, points in zip(MODES, (b1, e1)):
        scene = run / mode / "scene"
        make_scene(scene, points, intrinsics, registered, train, test)
        parsed = check_scene(read_scene, scene, train, test)
        np.testing.assert_allclose(parsed, points, rtol=1e-6, atol=1e-7)
    np.savez(run / "initial_centers.npz", B1=b1, E1=e1)
    displacement = np.linalg.norm(e1 - b1, axis=1)
    config = {
        "test_type": "same-scene teacher integration pilot",
        "training_views": train, "held_out_views": test,
        "initial_count_each": COUNT, "iterations_each": ITERATIONS, "seed": SEED,
        "images": "images_4", "additional_resolution_factor": 1, "data_device": "cpu",
        "optimizer": "upstream default", "initial_rgb_8bit": [128, 128, 128],
        "candidate_rule": "uniform camera-derived cube, at least two positive-depth in-frame views",
        "bounds_world": [lower.tolist(), upper.tolist()],
        "score_checkpoint": str(checkpoint.relative_to(ROOT)),
        "score_checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "score_teacher": ncsn_config["teacher"],
        "score_normalization_center": ncsn_config["normalization_center_world"],
        "score_normalization_scale": ncsn_config["normalization_scale_world"],
        "sampler": {"method": "bounded annealed Langevin", "steps_per_level": STEPS_PER_LEVEL,
                    "step_factor_times_sigma_squared": STEP_FACTOR, "seed": SEED + 1,
                    "trace": trace},
        "initial_preparation_seconds": preparation_seconds,
        "initial_diagnostics": {mode: describe(np, points, cameras, lower, upper)
                                for mode, points in zip(MODES, (b1, e1))},
        "e1_median_displacement_world": float(np.median(displacement)),
    }
    write_json(run / "config.json", config)
    print(json.dumps({key: config[key] for key in ("initial_diagnostics", "e1_median_displacement_world")},
                     indent=2), flush=True)


def train_and_compare(np, torch, run, read_scene, *, modes=MODES, delta_key="E1_minus_B1",
                      pairs=None, disable_density_control=False, prior_factories=None, iterations=None,
                      position_diagnostics=False, seed=SEED, experiment_config=None, experiment_trace_factory=None):
    import scene

    config = json.loads((run / "config.json").read_text())
    iterations = config.get("iterations_each", ITERATIONS) if iterations is None else iterations
    train, test = config["training_views"], config["held_out_views"]
    b0_path = config.get("b0_reference_results")
    if b0_path:
        b0 = json.loads((ROOT / b0_path).read_text())
        b0_views = [b0["per_view"][name]["input_view"] for name in sorted(b0["per_view"])]
        if b0_views != test:
            raise RuntimeError("The B0 result uses a different evaluation split")
    scenes = {mode: run / mode / "scene" for mode in modes}
    counts = config.get("initial_gaussians_by_mode")
    for mode, path in scenes.items():
        check_scene(read_scene, path, train, test, count=COUNT if counts is None else counts[mode])
    attempt = Path(mkdtemp(dir=run, prefix="gpu-"))
    print(f"GPU comparison: {attempt}", flush=True)
    density_args = ("--densify_until_iter", 0) if disable_density_control else ()
    if pairs is not None:
        write_json(attempt / "config.json", {
            "prepared_run": run.name, "modes": modes, "iterations": iterations,
            "seed": seed, "position_diagnostics": position_diagnostics,
            "training_views": train, "held_out_views": test,
            "initial_gaussians_by_mode": {mode: COUNT if counts is None else counts[mode] for mode in modes}, "density_control": "disabled" if disable_density_control else "upstream default",
            "torch": torch.__version__, "numpy": np.__version__,
            "gpu": torch.cuda.get_device_name(),
            **(experiment_config or {}),
        })
    previous_reader = scene.sceneLoadTypeCallbacks["Colmap"]
    scene.sceneLoadTypeCallbacks["Colmap"] = read_scene
    metrics = {}
    try:
        for mode, source in scenes.items():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            start = perf_counter()
            model = attempt / mode
            prior = None if not prior_factories or mode not in prior_factories else prior_factories[mode](model)
            trace = experiment_trace_factory(model) if experiment_trace_factory else None
            run_upstream("train.py", (
                "-s", source, "-m", model, "-i", "images_4", "--eval", "-r", 1,
                "--data_device", "cpu", "--disable_viewer", "--iterations", iterations,
                "--test_iterations", iterations, "--save_iterations", iterations,
                "--checkpoint_iterations", iterations,
                "--seed", seed, *density_args,
            ), init_globals={"position_prior": prior, "experiment_trace": trace})
            torch.cuda.synchronize()
            seconds = perf_counter() - start
            memory = torch.cuda.max_memory_allocated()
            checkpoint = model / f"chkpnt{iterations}.pth"
            if not checkpoint.is_file():
                raise RuntimeError(f"Checkpoint missing: {checkpoint}")
            run_upstream("render.py", ("-m", model, "--iteration", iterations, "--skip_train"))
            report = summarize(model, np, iterations=iterations, held_out_count=len(test))
            for name, rgb in zip(sorted(report["per_view"]), test):
                report["per_view"][name]["input_view"] = rgb
            report.update(checkpoint=str(checkpoint.relative_to(attempt)),
                          training_seconds=seconds, peak_training_memory_bytes=memory)
            if counts is not None:
                report["initial_gaussians"] = counts[mode]
            write_json(model / "results.json", report)
            metrics[mode] = {key: value for key, value in report.items() if key != "per_view"}
    except Exception as error:
        if pairs is not None:
            write_json(attempt / "failure.json", {"mode": mode, "error": repr(error)})
        raise
    finally:
        scene.sceneLoadTypeCallbacks["Colmap"] = previous_reader
    comparisons = {delta_key: (modes[1], modes[0])} if pairs is None else pairs
    result = {"gpu": torch.cuda.get_device_name(), "results": metrics}
    for label, (treatment, reference) in comparisons.items():
        result[label] = {key: metrics[treatment][key] - metrics[reference][key] for key in ("PSNR", "SSIM")}
    if b0_path:
        result["B0_reference"] = {
            "results_path": b0_path,
            **{key: b0[key] for key in ("PSNR", "SSIM", "LPIPS", "final_gaussians")},
        }
        result["minus_B0"] = {
            mode: {key: metrics[mode][key] - b0[key] for key in ("PSNR", "SSIM")}
            for mode in modes
        }
    write_json(attempt / "comparison.json", result)
    print(json.dumps(result, indent=2), flush=True)
    print(f"Comparison results: {attempt / 'comparison.json'}", flush=True)
    return attempt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--run-id", help="Reuse a prepared comparison from runs/")
    args = parser.parse_args()
    if args.run_id and (args.prepare_only or Path(args.run_id).name != args.run_id
                        or not args.run_id.startswith("bonsai-B1-E1-")):
        parser.error("--run-id must name a prepared bonsai-B1-E1 run")
    np = configure_local_dependencies()
    import torch
    from scene.dataset_readers import readColmapSceneInfo

    if not args.prepare_only and not torch.cuda.is_available():
        raise SystemExit("Run the GPU comparison in the RTX A5000 notebook terminal.")
    read_scene = partial(readColmapSceneInfo, llffhold=0)
    if args.run_id:
        run = ROOT / "runs" / args.run_id
    else:
        run = Path(mkdtemp(dir=ROOT / "runs", prefix="bonsai-B1-E1-"))
        print(f"Preparing comparison: {run}", flush=True)
        prepare(np, torch, run, read_scene)
    if not args.prepare_only:
        train_and_compare(np, torch, run, read_scene)


if __name__ == "__main__":
    main()
