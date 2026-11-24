"""Prepare and run the fixed 2026-11-23 final validation suite."""

from argparse import ArgumentParser
from contextlib import redirect_stderr, redirect_stdout
from functools import partial
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parent))

from final_transfer import FILES, Frame, frame_from_input, initialization
from final_suite import json_file
from run import (CHECKPOINT, DATA, ROOT, SCORE_RUN, SOURCE, STEP_FACTOR, STEPS, STEPS_PER_LEVEL,
                 configure_local_dependencies, load_cameras, make_scene, optimization_options,
                 read_config, sample, sha256, verified_inputs, write_json)
from run_bonsai_isotropic_comparison import frustum_counts

OUTPUT = ROOT / "runs/final_ncsn_validation_20261123"
KITCHEN = ROOT / "runs/ncsn-final-transfer-l2b2jwaz"
MULTI = ROOT / "runs/ncsn-final-multi-nxu3qlkn"
DENSE = ROOT / "runs/ncsn-final-dense-yn10dv7d"
TEACHER = ROOT / "runs/bonsai-teacher-ablation-p9xduab4"
DENSIFICATION = ROOT / "runs/guided-densification-gpu-seed0-retry-20261123-181617-98603"
MODEL_PATHS = {"single_scene": CHECKPOINT, "multi_scene": MULTI / "priors/multi/score.pth"}
MODEL_NAMES = {
    "single_scene": (KITCHEN, "B-bonsai-legacy", "C-score-off"),
    "multi_scene": (MULTI, "C-multi-score-on", "D-multi-score-off"),
}
E1 = "E1_gradient_alignment"
E2 = "E2_matched_random"
E3 = "E3_view_count"
SEEDS = (0, 1, 2)
COUNTS = (8, 32, 128, 255)
TOLERANCE = 2e-6
RANDOM_TRIALS = 512


def relative(path):
    return str(path.relative_to(ROOT))


def file_record(path):
    return {"path": relative(path), "sha256": sha256(path)}


def environment(np, torch):
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    smi = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True)
    cuda = torch.cuda.is_available()
    manifest = json_file(SOURCE / "SOURCE_MANIFEST.json")
    return {
        "command": [sys.executable, *sys.argv], "host": platform.node(),
        "project_git_commit": commit.stdout.strip() if commit.returncode == 0 else None,
        "git_diagnostic": commit.stderr.strip() or None, "vendor_manifest": manifest,
        "python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__,
        "cuda_build": torch.version.cuda, "cuda_available": cuda,
        "gpu": torch.cuda.get_device_name(0) if cuda else None,
        "nvidia_smi": (smi.stdout + smi.stderr).strip(),
    }


def nested_views(registered, original, test):
    names = sorted(registered)
    positions = {name: i for i, name in enumerate(names)}
    eligible = set(names) - set(test)
    chosen = set(original)
    if len(eligible) != 255 or len(chosen) != 8 or not chosen <= eligible or len(set(test)) != 37:
        raise ValueError("Unexpected Bonsai camera inventory")
    splits = {8: sorted(chosen)}
    while len(chosen) < 255:
        def separation(name):
            offsets = [abs(positions[name] - positions[other]) for other in chosen]
            return min(min(delta, len(names) - delta) for delta in offsets)

        chosen.add(max(sorted(eligible - chosen), key=separation))
        if len(chosen) in COUNTS:
            splits[len(chosen)] = sorted(chosen)
    return splits


def matched_random(np, original, on, seed, feasible=None):
    """Sample unit Gaussian directions; reject final points outside the optional geometry."""
    displacement = on.astype(np.float64) - original
    length = np.linalg.norm(displacement, axis=1)
    rng = np.random.default_rng(seed)
    random_xyz = original.copy()
    moved = length > 0
    eligible = moved if feasible is None else moved & feasible(on)
    pending = np.flatnonzero(eligible)
    accepted_trial = np.zeros(len(on), dtype=np.int32)
    for trial in range(1, (RANDOM_TRIALS if feasible else 1) + 1):
        if not len(pending):
            break
        direction = rng.standard_normal((len(pending), 3))
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        candidate = (original[pending] + length[pending, None] * direction).astype(original.dtype)
        valid = np.ones(len(candidate), dtype=bool) if feasible is None else feasible(candidate)
        accepted_trial[pending[valid]] = trial
        random_xyz[pending[valid]] = candidate[valid]
        pending = pending[~valid]
    common = accepted_trial > 0
    matched_on = np.where(common[:, None], on, original)
    actual_length = np.linalg.norm(random_xyz.astype(np.float64) - original, axis=1)
    expected_length = np.where(common, length, 0)
    error = np.abs(actual_length - expected_length)
    if not np.isfinite(random_xyz).all() or error.max() > TOLERANCE:
        raise ValueError("Random displacement length control failed")
    if (actual_length[common] == 0).any() or (actual_length[~common] != 0).any():
        raise ValueError("Random and Score-on movement masks differ")
    if feasible is None and not np.array_equal(common, moved):
        raise ValueError("Unconstrained random failed to match all moving rows")
    return matched_on, random_xyz, common, accepted_trial, {
        "original_moving_rows": int(moved.sum()), "matched_moving_rows": int(common.sum()),
        "rejected_score_endpoint_rows": int((moved & ~eligible).sum()),
        "random_search_exhausted_rows": int(len(pending)),
        "max_world_length_error": float(error.max()), "random_seed": seed,
    }


def kitchen_inputs(np, reader):
    from PIL import Image
    from ncsn.geometry import PinholeCamera
    from scene.colmap_loader import read_extrinsics_binary, read_intrinsics_binary

    config, multi_config = read_config(KITCHEN), read_config(MULTI)
    data = KITCHEN / "data/kitchen"
    scene = KITCHEN / "A-sfm/scene"
    poses = data / "sparse/0"
    intrinsics = read_intrinsics_binary(poses / FILES[0])
    registered = {row.name: row for row in read_extrinsics_binary(poses / FILES[1]).values()}
    train, test = config["training_views"], config["held_out_views"]
    audit_keys = ("training_views", "held_out_views", "target_image_sha256", "target_pose_sha256",
                  "target_frame", "archived_bonsai_checkpoint_sha256", "optimization")
    if (any(config[key] != multi_config[key] for key in audit_keys) or len(set(train)) != 8
            or len(set(test)) != 35 or set(train) & set(test) or test != sorted(registered)[::8]):
        raise ValueError("Kitchen archive protocols differ")
    if config["target_pose_sha256"] != {name: sha256(poses / name) for name in FILES}:
        raise ValueError("Kitchen registered pose hash differs")

    def image_path(name):
        return data / "images_4" / name

    for name in train + test:
        if sha256(image_path(name)) != config["target_image_sha256"][name]:
            raise ValueError(f"Kitchen RGB differs for {name}")
    cameras = []
    for name in train:
        image = registered[name]
        with Image.open(image_path(name)) as jpg:
            cameras.append(PinholeCamera.from_colmap(intrinsics[image.camera_id], image, jpg.size))
    with np.load(KITCHEN / "initial_sfm.npz") as saved, np.load(MULTI / "initial_sfm.npz") as other:
        xyz, rgb = saved["xyz"], saved["rgb"]
        np.testing.assert_array_equal(xyz, other["xyz"])
        np.testing.assert_array_equal(rgb, other["rgb"])
    frame = verified_frame(np, xyz, cameras, config["target_frame"])
    if xyz.shape != (875, 3):
        raise ValueError("Kitchen point count or canonical frame differs")
    verify_scene(np, reader, scene, train, test, xyz, rgb)
    return {"xyz": xyz, "rgb": rgb, "cameras": cameras, "frame": frame}, scene, config


def verified_frame(np, xyz, cameras, archived):
    observed = frame_from_input(np, xyz, cameras).config()
    for key in archived:
        np.testing.assert_allclose(observed[key], archived[key], rtol=0, atol=1e-12)
    return Frame(np.asarray(archived["center_world"]), archived["scale_world"],
                 np.asarray(archived["world_to_canonical_rotation"]))


def verify_scene(np, reader, scene, train, test, xyz, rgb):
    parsed = reader(str(scene), "images_4", "", True, False)
    if ([camera.image_name for camera in parsed.train_cameras] != train
            or [camera.image_name for camera in parsed.test_cameras] != test):
        raise ValueError(f"Camera order or split mismatch: {scene}")
    np.testing.assert_array_equal(parsed.point_cloud.points, xyz)
    np.testing.assert_array_equal(np.rint(parsed.point_cloud.colors * 255).astype(np.uint8), rgb)
    return float(parsed.nerf_normalization["radius"])


def prepare(np, torch, root, reader):
    start = perf_counter()
    target, kitchen, kitchen_config = kitchen_inputs(np, reader)
    original, rgb, _, train, test, score, bounds, bonsai_provenance, _ = verified_inputs(np, reader)
    intrinsics, registered, cameras = load_cameras(train)
    frame = verified_frame(np, original, cameras, kitchen_config["source_frames"]["bonsai"])
    if sha256(CHECKPOINT) != kitchen_config["archived_bonsai_checkpoint_sha256"]:
        raise ValueError("Archived single-scene checkpoint hash mismatch")
    source_config = read_config(MODEL_PATHS["multi_scene"].parent)
    if source_config["sources"] != ["bonsai", "counter", "room"]:
        raise ValueError("Unexpected multi-scene checkpoint provenance")

    train_k, test_k = kitchen_config["training_views"], kitchen_config["held_out_views"]
    kitchen_original = target["xyz"]
    k_extent = verify_scene(np, reader, kitchen, train_k, test_k, kitchen_original, target["rgb"])
    for label, checkpoint in MODEL_PATHS.items():
        source = {"frame": frame} if label == "single_scene" else None

        def to_sampler(world):
            canonical = target["frame"].canonical(world)
            return frame.world(canonical) if source else canonical

        for seed in SEEDS:
            on, on_record = initialization(np, torch, target, seed, use_score=True,
                                           source=source, checkpoint=checkpoint)
            off, off_record = initialization(np, torch, target, seed, use_score=False,
                                             source=source, checkpoint=checkpoint)
            if seed == 0:
                archived, *groups = MODEL_NAMES[label]
                for group, points in zip(groups, (on, off), strict=True):
                    with np.load(archived / group / "positions.npz") as prior:
                        np.testing.assert_array_equal(prior["original"], kitchen_original)
                        np.testing.assert_array_equal(prior["adjusted"], points)
                probe_seed = 1000
                _, random_e1, _, _, stats = matched_random(np, kitchen_original, on, probe_seed)
                directory = root / E1 / label
                np.savez_compressed(directory / "positions.npz", original=kitchen_original, rgb=target["rgb"],
                                    score_on_raw=on, random_xyz=random_e1)
                write_json(directory / "initialization.json", {"seed": 0, **on_record, **stats})
            lower, upper = np.asarray(on_record["sampling_bounds"])

            def feasible(world):
                mapped = to_sampler(world)
                return (((mapped >= lower) & (mapped <= upper)).all(axis=1)
                        & (frustum_counts(np, world, target["cameras"]) >= 2))

            matching_start = perf_counter()
            b, d, common, attempts, stats = matched_random(np, kitchen_original, on, 1000 + seed, feasible)
            if not common.any():
                raise ValueError(f"Matched random has no moving rows: {label}/{seed}")
            directory = root / E2 / label / f"seed_{seed}"
            np.savez_compressed(directory / "positions.npz", A=kitchen_original, B=b, C=off, D=d,
                                rgb=target["rgb"], score_on_raw=on, common_moving=common,
                                accepted_random_trial=attempts)
            write_json(directory / "initialization.json", {
                "seed": seed, "score_on": on_record, "score_off": off_record,
                "geometry": "Sampler-coordinate box and at least two input frusta at final XYZ",
                "max_direction_trials": RANDOM_TRIALS, **stats,
                "random_matching_seconds": perf_counter() - matching_start,
            })

    splits = nested_views(registered, train, test)
    dense_train = read_config(DENSE)["training_views"]
    if splits[255] != dense_train:
        raise ValueError("255-view training set differs from archived non-evaluation views")
    for seed in SEEDS:
        endpoint, accepted, trace, seconds = sample(np, torch, original, cameras, bounds, score, seed, True)
        adjusted = original + .25 * (endpoint - original)
        with np.load(TEACHER / f"seed-{seed}/B-sfm-ncsn/sampler.npz") as archived:
            np.testing.assert_array_equal(archived["final_xyz"], adjusted)
        directory = root / E3 / "initializations" / f"seed_{seed}"
        directory.mkdir(parents=True)
        np.savez_compressed(directory / "positions.npz", A=original, B=adjusted, rgb=rgb, accepted=accepted)
        write_json(directory / "initialization.json", {
            "seed": seed, "diffusion_seed": seed + 1, "sampling_seconds": seconds, "lambda": .25, "trace": trace,
        })

    paths = {}
    for count, views in splits.items():
        scene = root / E3 / f"views_{count}" / "scene"
        make_scene(scene, original, intrinsics, registered, views, test, colors=rgb)
        extent = verify_scene(np, reader, scene, views, test, original, rgb)
        paths[count] = {"scene": relative(scene), "ply": file_record(scene / "sparse/0/points3D.ply"),
                        "training_views": views, "native_scene_extent": extent}
    bonsai_hashes = {name: sha256(DATA / "images_4" / name) for name in splits[255] + test}
    for name, digest in bonsai_provenance["image_sha256"].items():
        if bonsai_hashes[name] != digest:
            raise ValueError(f"Bonsai RGB differs for {name}")
    write_json(root / "config.json", {
        "status": "cpu_preparation_verified", "preparation_seconds": perf_counter() - start,
        "checkpoints": {label: file_record(path) for label, path in MODEL_PATHS.items()},
        "code": code_manifest(), "multi_scene_dsm": source_config, "seeds": SEEDS,
        "prepared_files": prepared_manifest(root),
        "sampler": {"sigma": score["sigma_normalized"], "steps_per_level": STEPS_PER_LEVEL,
                    "step_factor_times_sigma_squared": STEP_FACTOR, "weak_interpolation_lambda": .25,
                    "legacy_bonsai_normalization": {key: score[key] for key in
                      ("normalization_center_world", "normalization_scale_world")},
                    "bonsai_sampler_bounds_world": bounds.tolist()},
        "training": {"iterations": STEPS[-1], "snapshots": STEPS, "resolution_flag": 1,
                     "camera_image_device": "cpu", "optimizer": optimization_options(STEPS[-1])[0],
                     "eval_metric_input": "8-bit RGB rounded as Graphdeco render.py"},
        "kitchen": {"scene": relative(kitchen), "training_views": train_k, "held_out_views": test_k,
                    "fixed_extent": k_extent, "point_count": 875, "image_sha256": kitchen_config["target_image_sha256"],
                    "pose_sha256": kitchen_config["target_pose_sha256"], "target_frame": target["frame"].config(),
                    "source_frame": frame.config(),
                    "resolution": [target["cameras"][0].width, target["cameras"][0].height]},
        "bonsai": {"splits": paths, "held_out_views": test, "fixed_extent": paths[8]["native_scene_extent"],
                   "point_count": 831, "image_sha256": bonsai_hashes, "provenance": bonsai_provenance,
                   "pose_sha256": {name: sha256(DATA / "sparse/0" / name) for name in FILES},
                   "resolution": [cameras[0].width, cameras[0].height]},
    })


def prepared_manifest(root):
    paths = [
        path for folder in (E1, E2, E3) for path in sorted((root / folder).rglob("*"))
        if path.is_file() and (path.name in {"positions.npz", "initialization.json"} or
                               path.parent.name == "0" and path.suffix in {".txt", ".ply"})
    ]
    paths.extend(KITCHEN / "A-sfm/scene/sparse/0" / name for name in
                 ("cameras.txt", "images.txt", "test.txt", "points3D.ply"))
    return {relative(path): sha256(path) for path in paths}


def code_manifest():
    base = Path(__file__).resolve().parent
    paths = [base / name for name in ("final_validation.py", "final_validation_gpu.py", "final_validation_report.py",
                                     "run.py", "final_transfer.py")]
    paths.extend(SOURCE / name for name in ("train.py", "render.py", "scene/__init__.py", "scene/gaussian_model.py",
                                           "arguments/__init__.py", "gaussian_renderer/__init__.py"))
    paths.extend(sorted((ROOT / "build/3dgs").glob("*/lib.*/*/_C*.so")))
    return {relative(path): sha256(path) for path in paths}


def input_fingerprint(config):
    """Allow reporting changes without silently mixing training protocols on a retry."""
    immutable = {key: value for key, value in config.items() if key != "preparation_seconds"}
    return hashlib.sha256(json.dumps(immutable, sort_keys=True).encode()).hexdigest()


def directories(root):
    for name in ("audit", "figures", f"{E1}/figures", f"{E2}/figures", f"{E3}/figures"):
        (root / name).mkdir(parents=True, exist_ok=True)
    for label in MODEL_NAMES:
        (root / E1 / label).mkdir()
        for seed in SEEDS:
            (root / E2 / label / f"seed_{seed}").mkdir(parents=True)
    for count in COUNTS:
        for seed in SEEDS:
            (root / E3 / f"views_{count}/seed_{seed}").mkdir(parents=True)


def cpu_check(np, root):
    from final_validation_gpu import gradients
    from final_validation_report import paired_rows

    original = np.zeros((3, 3), dtype=np.float32)
    on = np.array([[1, 0, 0], [2, 0, 0], [0, 0, 0]], dtype=np.float32)
    b, d, mask, _, _ = matched_random(np, original, on, 1000, lambda x: np.linalg.norm(x, axis=1) < 1.5)
    np.testing.assert_array_equal(mask, [True, False, False])
    np.testing.assert_allclose(np.linalg.norm(b, axis=1), np.linalg.norm(d, axis=1), atol=1e-7)
    grad = np.array([[-1., 0., 0.], [2., 0., 0.], [0., 0., 0.]])
    values, summary = gradients(np, grad, on)
    np.testing.assert_array_equal(values["valid_cosine"], [True, True, False])
    np.testing.assert_array_equal(values["cosine"][:2], [1., -1.])
    np.testing.assert_equal(summary["first_order_delta"], 3.)

    def arm(p, q):
        return {"convergence": [{"PSNR": (p + q) / 2, "SSIM": .5, "gaussians": 3}],
                "per_view": {"v1": {"PSNR": p, "SSIM": .5}, "v2": {"PSNR": q, "SSIM": .5}},
                "training_seconds": 1., "evaluation_seconds": 1., "post_final_density_gaussians": 3}

    row, views = paired_rows(np, "fixture", 8, 0, {"A": arm(2., 1.), "B": arm(1., 4.)}, ("A",))
    np.testing.assert_equal(row["B_minus_A_PSNR"], 1.)
    np.testing.assert_equal(row["B_minus_A_improved_fraction"], .5)
    np.testing.assert_equal([view["B_minus_A_PSNR"] for view in views], [-1., 3.])
    write_json(root / "audit/cpu_checks.json", {
        "synthetic_checks": ["common mask when an endpoint is infeasible", "per-point length control",
                             "gradient cosine sign and first-order sum", "paired per-view and mean deltas"],
        "observed_checks": ["Kitchen seed-0 on/off XYZ replay for both checkpoints",
                            "Kitchen length and masks for both checkpoints and all three seeds",
                            "Bonsai all three seed B XYZ replay and nested held-out disjoint cameras"],
    })


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "gpu", "report"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    np = configure_local_dependencies()
    import torch
    from scene.dataset_readers import readColmapSceneInfo
    from final_validation_report import audit, publish

    torch.set_num_threads(1)
    root = args.output.resolve()
    if root.parent != ROOT / "runs":
        parser.error("Use a run directory immediately under runs/")
    reader = partial(readColmapSceneInfo, llffhold=0)
    if args.action == "gpu" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Run GPU phase in the user GPU terminal.")
    if args.action == "prepare":
        root.mkdir()
        directories(root)
        (root / "REPRODUCE.md").write_text(Path(__file__).with_name("final_validation_reproduce.md").read_text())
    elif not (root / "config.json").is_file():
        parser.error("Successful CPU preparation is required.")
    try:
        if args.action == "prepare":
            with (root / "audit/prepare.log").open("x", buffering=1) as log:
                with redirect_stdout(log), redirect_stderr(log):
                    write_json(root / "audit/environment.json", environment(np, torch))
                    prepare(np, torch, root, reader)
                    cpu_check(np, root)
                    audit(np, torch, root)
        if args.action == "gpu":
            from final_validation_gpu import run_gpu
            run_gpu(np, torch, root, reader)
        publish(np, root)
    except (Exception, KeyboardInterrupt):
        with (root / "failures.log").open("a") as log:
            log.write(f"\n{args.action} ({sys.argv!r})\n{traceback.format_exc()}")
        raise
    print(f"{args.action} finished: {root}", flush=True)


if __name__ == "__main__":
    sys.modules["final_validation"] = sys.modules[__name__]
    main()
