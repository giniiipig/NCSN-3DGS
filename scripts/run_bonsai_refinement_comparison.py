"""Replay the 8-view teacher-assisted pilot and prepare score-off and adaptive ablations."""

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
from run_b0_smoke import ROOT, SOURCE, configure_local_dependencies
from run_bonsai_anisotropic_comparison import (
    BASE, COUNT, DATA, DENSE_B0, ITERATIONS, SCORE_RUN, SEED, STEPS_PER_LEVEL, STEP_FACTOR,
    anchor_rays, check_covariance, check_scene, describe, generate, make_scene,
)
from run_bonsai_isotropic_comparison import sample_e1, train_and_compare, write_json

RAY_RUN = ROOT / "runs/bonsai-E1-E2-_ztddng4"
PREFIX = "bonsai-refinement-"
MODES = ("B1-random", "E1-isotropic", "E2-ray-isotropic", "E3-ray-anisotropic-r2",
         "score-off-r1", "score-off-r2", "E4-adaptive-isotropic", "E5-adaptive-anisotropic-r2")
PAIRS = {
    "E1_minus_B1": (MODES[1], MODES[0]),
    "E1_minus_score_off_r1": (MODES[1], MODES[4]),
    "E2_minus_score_off_r1": (MODES[2], MODES[4]),
    "E3_minus_score_off_r2": (MODES[3], MODES[5]),
    "score_off_r1_minus_B1": (MODES[4], MODES[0]),
    "score_off_r2_minus_B1": (MODES[5], MODES[0]),
    "E3_minus_E2": (MODES[3], MODES[2]),
    "E4_minus_E2": (MODES[6], MODES[2]),
    "E5_minus_E3": (MODES[7], MODES[3]),
    "E5_minus_E4": (MODES[7], MODES[6]),
}
GATE_CONTROLS = ("uniform-gate-r1", "shuffle-gate-r1", "uniform-gate-r2", "shuffle-gate-r2")


def read_config(directory):
    return json.loads((directory / "config.json").read_text())


def sha256(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def teacher_provenance(pilot, ray_config, base, train, test, checkpoint):
    dense = read_config(DENSE_B0.parent)
    teacher = ROOT / pilot["teacher"]
    expected_hash = sha256(teacher)
    if (ray_config["score_training"]["teacher"] != pilot["teacher"]
            or expected_hash != pilot["teacher_sha256"]
            or expected_hash != ray_config["score_training"]["teacher_sha256"]
            or checkpoint != base["score_checkpoint_sha256"]):
        raise RuntimeError("Legacy teacher or coordinate checkpoint differs from the recorded source")
    if not set(train) <= set(dense["training_views"]) or set(test) & set(dense["training_views"]):
        raise RuntimeError("Dense teacher and sparse splits differ from the expected provenance")
    camera_hashes = {name: sha256(DATA / "sparse/0" / name) for name in ("cameras.bin", "images.bin")}
    if any(dense["colmap_sha256"][name] != value for name, value in camera_hashes.items()):
        raise RuntimeError("Camera data differs from the full-scene COLMAP input")
    return {
        "pose_protocol": "known poses from full-scene COLMAP",
        "full_scene_pose_sha256": camera_hashes,
        "score_protocol": "same-scene dense-view teacher assisted",
        "teacher": pilot["teacher"], "teacher_sha256": expected_hash,
        "teacher_training_view_count": len(dense["training_views"]),
        "teacher_additional_views": sorted(set(dense["training_views"]) - set(train)),
        "teacher_training_and_held_out_rgb_overlap": [],
        "score_off_dependency": "no learned score; teacher-derived world noise scale retained for pairing",
        "adaptive_dependency": "training camera geometry and initial candidate only",
        "teacher_source_ablation": "separate known-pose protocol in run_bonsai_teacher_comparison.py",
    }


def quantiles(np, values):
    return dict(zip(("min", "p25", "median", "p75", "max"),
                    np.quantile(values, [0, .25, .5, .75, 1]).tolist()))


def load_cameras(train):
    from PIL import Image
    from ncsn.geometry import PinholeCamera

    loader = runpy.run_path(str(SOURCE / "scene/colmap_loader.py"))
    intrinsics = loader["read_intrinsics_binary"](DATA / "sparse/0/cameras.bin")
    registered = {im.name: im for im in loader["read_extrinsics_binary"](DATA / "sparse/0/images.bin").values()}
    cameras = []
    for name in train:
        image = registered[name]
        with Image.open(DATA / "images_4" / name) as rgb:
            cameras.append(PinholeCamera.from_colmap(intrinsics[image.camera_id], image, rgb.size))
    return intrinsics, registered, cameras


def prepare(np, torch, run, read_scene, adaptive_strength, *, gate_controls=False):
    from ncsn.geometry import bearing_confidence
    from run_ncsn_isotropic_toy import ToyScoreNetwork

    torch.set_num_threads(1)
    base, ray_config, pilot = map(read_config, (BASE, RAY_RUN, SCORE_RUN))
    train, test = base["training_views"], base["held_out_views"]
    if (len(train) != 8 or len(test) != 37 or set(train) & set(test)
            or ray_config["training_views"] != train or ray_config["held_out_views"] != test
            or ray_config["seed"] != SEED or base["seed"] != SEED
            or ray_config["iterations_each"] != ITERATIONS or base["iterations_each"] != ITERATIONS
            or ray_config["initial_count_each"] != COUNT or base["initial_count_each"] != COUNT
            or sha256(BASE / "initial_centers.npz") != ray_config["candidate_sha256"]):
        raise RuntimeError("Legacy comparisons must share the expected data and budget")
    for config in (base, ray_config):
        sampler = config["sampler"]
        if (sampler["steps_per_level"] != STEPS_PER_LEVEL
                or sampler["step_factor_times_sigma_squared"] != STEP_FACTOR or sampler["seed"] != SEED + 1):
            raise RuntimeError("Legacy sampler settings differ from the extension")
    lower, upper = bounds = np.asarray(base["bounds_world"])
    center = np.asarray(ray_config["normalization_center"], dtype=np.float32)
    scale, levels = ray_config["normalization_scale"], ray_config["sigma_normalized"]
    if (scale != pilot["normalization_scale_world"] or levels != pilot["sigma_normalized"]
            or not np.array_equal(center, np.asarray(pilot["normalization_center_world"], dtype=np.float32))
            or not np.array_equal(bounds, ray_config["bounds_world"])):
        raise RuntimeError("Legacy sampling supports differ")
    checkpoints = {
        MODES[1]: SCORE_RUN / "coordinates_only.pth",
        MODES[2]: RAY_RUN / "E1-isotropic-matched.pth",
        MODES[3]: RAY_RUN / "E2-anisotropic-r2.pth",
    }
    checkpoint_hashes = {mode: sha256(path) for mode, path in checkpoints.items()}
    provenance = teacher_provenance(pilot, ray_config, base, train, test, checkpoint_hashes[MODES[1]])

    intrinsics, registered, cameras = load_cameras(train)
    with np.load(BASE / "initial_centers.npz") as saved, np.load(RAY_RUN / "initial_centers.npz") as ray_saved:
        points = saved["B1"]
        rays = torch.from_numpy(anchor_rays(np, points, cameras))
        np.testing.assert_array_equal(points, ray_saved["B1"])
        np.testing.assert_array_equal(rays.numpy(), ray_saved["anchor_rays"])
        expected = {MODES[1]: saved["E1"], MODES[2]: ray_saved["E1-isotropic-matched"],
                    MODES[3]: ray_saved["E2-anisotropic-r2"]}
    confidence = bearing_confidence(points, cameras)
    gate = (1 - adaptive_strength * confidence).astype(np.float32)
    modes = MODES + GATE_CONTROLS if gate_controls else MODES
    pairs = PAIRS.copy()
    if gate_controls:
        uniform = np.full_like(gate, gate.mean(dtype=np.float64))
        shuffled = np.random.default_rng(SEED + 10).permutation(gate)
        for adaptive, controls in zip(MODES[6:], (GATE_CONTROLS[:2], GATE_CONTROLS[2:])):
            pairs.update({f"{adaptive}_minus_{control}": (adaptive, control) for control in controls})
    quartiles = np.argsort(confidence, kind="stable").reshape(4, -1)

    def sample_coordinate(use_score):
        start = perf_counter()
        xyz, trace, _ = sample_e1(np, torch, points, cameras, lower, upper, pilot, use_score=use_score)
        return xyz, trace, perf_counter() - start

    def sample(model, ratio, gate=None):
        start = perf_counter()
        xyz, trace = generate(np, torch, model, ratio, points, cameras, rays, center, scale, bounds, levels,
                              gate=gate, diagnostics=gate_controls)
        return xyz, trace, perf_counter() - start

    generated = {MODES[0]: (points, [], 0.), MODES[1]: sample_coordinate(True)}
    coordinate_off = sample_coordinate(False)
    for ratio, original, off, adaptive in ((1., MODES[2], MODES[4], MODES[6]),
                                           (2., MODES[3], MODES[5], MODES[7])):
        model = ToyScoreNetwork(feature_dim=3)
        model.load_state_dict(torch.load(checkpoints[original], map_location="cpu", weights_only=True))
        generated[original] = sample(model, ratio)
        generated[off] = sample(None, ratio)
        generated[adaptive] = sample(model, ratio, gate)
        if gate_controls:
            offset = 0 if ratio == 1. else 2
            generated[GATE_CONTROLS[offset]] = sample(model, ratio, uniform)
            generated[GATE_CONTROLS[offset + 1]] = sample(model, ratio, shuffled)
    # The same r=1 noise-only path is the control for both isotropic checkpoints.
    np.testing.assert_array_equal(coordinate_off[0], generated[MODES[4]][0])
    if any(row["proposal_acceptance"] != ray_row["proposal_acceptance"]
           for row, ray_row in zip(coordinate_off[1], generated[MODES[4]][1], strict=True)):
        raise RuntimeError("The isotropic score-off samplers disagree on proposal acceptance")

    diagnostics = {}
    for mode in modes:
        xyz, trace, seconds = generated[mode]
        if mode in expected:
            np.testing.assert_allclose(xyz, expected[mode], rtol=1e-6, atol=2e-6)
        scene = run / mode / "scene"
        make_scene(scene, xyz, intrinsics, registered, train, test)
        np.testing.assert_allclose(check_scene(read_scene, scene, train, test), xyz, rtol=1e-6, atol=1e-7)
        displacement = np.linalg.norm(xyz - points, axis=1)
        diagnostics[mode] = {
            **describe(np, xyz, cameras, lower, upper),
            "sampling_seconds": seconds, "sampler_trace": trace,
            "displacement_world": quantiles(np, displacement),
            "displacement_median_by_ascending_confidence_quartile_world":
                np.median(displacement[quartiles], axis=1).tolist(),
            "displacement_mean_by_ascending_confidence_quartile_world":
                np.mean(displacement[quartiles], axis=1).tolist(),
        }
        if mode in expected:
            diagnostics[mode]["max_abs_difference_from_legacy_world"] = float(np.max(np.abs(xyz - expected[mode])))
    np.savez(run / "initial_centers.npz", confidence=confidence, gate=gate, anchor_rays=rays.numpy(),
             **{mode: generated[mode][0] for mode in modes})
    config = {
        "modes": modes, "comparison_pairs": pairs, "training_views": train, "held_out_views": test,
        "seed": SEED, "iterations_each": ITERATIONS, "initial_count_each": COUNT,
        "image_resolution": [780, 520], "initial_rgb_8bit": [128, 128, 128],
        "environment": {"python": sys.version.split()[0], "torch": torch.__version__, "numpy": np.__version__,
                        "cpu_threads": torch.get_num_threads(), "cuda_visible": torch.cuda.is_available()},
        "initial_candidates": str((BASE / "initial_centers.npz").relative_to(ROOT)),
        "initial_candidates_sha256": ray_config["candidate_sha256"],
        "provenance": provenance,
        "checkpoints": {mode: {"path": str(path.relative_to(ROOT)), "sha256": checkpoint_hashes[mode]}
                        for mode, path in checkpoints.items()},
        "adaptive_checkpoint_modes": {MODES[6]: MODES[2], MODES[7]: MODES[3]},
        "sampler": ray_config["sampler"], "noise_ratios": [1, 2], "sigma_normalized": levels,
        "bounds_world": bounds.tolist(), "normalization_center": center.tolist(), "normalization_scale": scale,
        "adaptive": {"strength": adaptive_strength, "gate": "1 - strength * bearing confidence",
                     "confidence": "min/max eigenvalue of the sum of bearing projectors weighted by inverse squared range",
                     "confidence_quantiles": quantiles(np, confidence), "gate_quantiles": quantiles(np, gate)},
    }
    if gate_controls:
        config["adaptive"]["controls"] = {"uniform_gate": float(uniform[0]), "shuffle_seed": SEED + 10}
    write_json(run / "config.json", config)
    write_json(run / "results.json", {
        "status": "cpu_preparation_complete", "covariance_checks": check_covariance(torch),
        "matched_isotropic_score_off": True, "diagnostics": diagnostics,
        "rendering": "pending", "independent_geometry_reference": "unavailable",
    })
    print(f"Prepared {len(modes)} groups. CPU results: {run / 'results.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    phase = parser.add_mutually_exclusive_group(required=True)
    phase.add_argument("--prepare-only", action="store_true")
    phase.add_argument("--run-id", help="Train/evaluate a prepared refinement run in a new GPU directory")
    parser.add_argument("--adaptive-strength", type=float, help="Gate strength for preparation, in [0, 1] (default: 1)")
    parser.add_argument("--gate-controls", action="store_true", help="Prepare matched uniform and shuffled gate controls")
    parser.add_argument("--disable-density-control", action="store_true", help="GPU ablation with density control off")
    args = parser.parse_args()
    if args.run_id and (Path(args.run_id).name != args.run_id or not args.run_id.startswith(PREFIX)):
        parser.error("--run-id must name a prepared bonsai-refinement run")
    if args.adaptive_strength is not None and (not args.prepare_only or not 0 <= args.adaptive_strength <= 1):
        parser.error("--adaptive-strength requires --prepare-only and a value in [0, 1]")
    if args.disable_density_control and args.prepare_only:
        parser.error("--disable-density-control requires --run-id")
    if args.gate_controls and not args.prepare_only:
        parser.error("--gate-controls requires --prepare-only")
    np = configure_local_dependencies()
    import torch
    from scene.dataset_readers import readColmapSceneInfo

    read_scene = partial(readColmapSceneInfo, llffhold=0)
    if args.prepare_only:
        run = Path(mkdtemp(dir=ROOT / "runs", prefix=PREFIX))
        print(f"Preparing comparison: {run}", flush=True)
        try:
            prepare(np, torch, run, read_scene, 1. if args.adaptive_strength is None else args.adaptive_strength,
                    gate_controls=args.gate_controls)
        except Exception as error:
            write_json(run / "failure.json", {"stage": "preparation", "torch": torch.__version__,
                                              "numpy": np.__version__, "error": repr(error)})
            raise
    else:
        run = ROOT / "runs" / args.run_id
        config = read_config(run)
        if tuple(config["modes"]) not in (MODES, MODES + GATE_CONTROLS):
            raise SystemExit("The prepared run uses different experiment groups.")
        if not torch.cuda.is_available():
            raise SystemExit("Run the GPU comparison in the RTX A5000 notebook terminal.")
        train_and_compare(np, torch, run, read_scene, modes=config["modes"], pairs=config["comparison_pairs"],
                          disable_density_control=args.disable_density_control)


if __name__ == "__main__":
    main()
