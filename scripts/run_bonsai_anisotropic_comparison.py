"""Prepare and compare trace-matched isotropic and ray-anisotropic 3DGS initialization."""

import argparse
from functools import partial
import hashlib
import json
import math
from pathlib import Path
import runpy
import sys
from tempfile import mkdtemp
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_b0_smoke import ROOT, SOURCE, configure_local_dependencies
from run_bonsai_isotropic_comparison import (
    COUNT, DATA, DENSE_B0, ITERATIONS, SCORE_RUN, SEED, STEPS_PER_LEVEL, STEP_FACTOR,
    check_scene, describe, frustum_counts, make_scene, train_and_compare, write_json,
)
from run_ncsn_bonsai_pilot import BATCH_SIZE, LEARNING_RATE, STEPS, TRAIN_NOISE_REPEATS

sys.path.insert(0, str(ROOT))
BASE = ROOT / "runs/bonsai-B1-E1-e7lfa7ky"
MODES = ("E1-isotropic-matched", "E2-anisotropic-r2")
RATIOS = (1.0, 2.0)
PREFIX = "bonsai-E1-E2-"
B0_VIEWS_PREFIX = PREFIX + "b0-views-"


def axis_scales(ratio):
    perpendicular = math.sqrt(3 / (ratio ** 2 + 2))
    return ratio * perpendicular, perpendicular


def shape_noise(vectors, rays, ratio):
    """Multiply row vectors by the symmetric square root of A."""
    parallel, perpendicular = axis_scales(ratio)
    return perpendicular * vectors + (parallel - perpendicular) * (vectors * rays).sum(-1, keepdim=True) * rays


def check_covariance(torch):
    eye = torch.eye(3, dtype=torch.float64)
    direction = torch.tensor([[1., 2., 3.]], dtype=eye.dtype)
    direction /= direction.norm(dim=-1, keepdim=True)
    torch.testing.assert_close(shape_noise(eye, direction, 1.0), eye, rtol=0, atol=0)
    root = shape_noise(eye, direction, 2.0)
    covariance = root @ root.T
    torch.testing.assert_close(covariance.trace(), eye.trace())
    torch.testing.assert_close(torch.linalg.eigvalsh(covariance),
                               torch.tensor([0.5, 0.5, 2.0], dtype=eye.dtype))

    rng = torch.Generator().manual_seed(0)
    noise = torch.randn(100_000, 3, generator=rng, dtype=eye.dtype)
    shaped = shape_noise(noise, direction, 2.0)
    observed = shaped.T @ shaped / len(shaped)
    torch.testing.assert_close(observed, covariance, rtol=0, atol=0.025)
    return {
        "isotropic_identity": True, "theoretical_trace_r2": covariance.trace().item(),
        "empirical_trace_r2": observed.trace().item(),
        "empirical_max_covariance_error": (observed - covariance).abs().max().item(),
    }


def anchor_rays(np, anchors, cameras):
    """Assign each anchor to the least off-axis visible camera, with a fallback."""
    best_rank = np.full(len(anchors), -np.inf)
    rays = np.empty_like(anchors, dtype=np.float64)
    for camera in cameras:
        forward = camera.rotation[2]
        directions = anchors - camera.center
        magnitude = np.linalg.norm(directions, axis=-1, keepdims=True)
        directions = np.divide(
            directions, magnitude, out=np.broadcast_to(forward, directions.shape).copy(),
            where=magnitude > 0,
        )
        rank = (directions * forward).sum(axis=-1) + 3 * camera.project(anchors)[2]
        better = rank > best_rank
        best_rank[better] = rank[better]
        rays[better] = directions[better]
    np.testing.assert_allclose(np.linalg.norm(rays, axis=-1), 1)
    return rays.astype(np.float32)


def teacher_training_points(np, pilot):
    from plyfile import PlyData

    teacher = ROOT / pilot["teacher"]
    vertices = PlyData.read(teacher, mmap=False)["vertex"].data
    with np.load(SCORE_RUN / "point_ids.npz") as ids:
        return np.column_stack([vertices[key][ids["train"]] for key in "xyz"])


def fit_models(np, torch, points, cameras, center, scale, levels):
    from run_ncsn_isotropic_toy import ToyScoreNetwork

    generator = np.random.default_rng(SEED + 1)
    clean = (points - center) / scale
    shape = (TRAIN_NOISE_REPEATS, len(points), 3)
    anchors = clean[None, :, :] + max(levels) * generator.standard_normal(shape, dtype=np.float32)
    rays = torch.from_numpy(anchor_rays(np, anchors.reshape(-1, 3) * scale + center, cameras))
    clean = torch.from_numpy(np.broadcast_to(clean, shape).reshape(-1, 3).copy())
    levels = torch.tensor(levels, dtype=torch.float32)
    rng = torch.Generator().manual_seed(SEED + 3)
    torch.manual_seed(SEED)
    first = ToyScoreNetwork(feature_dim=3)
    second = ToyScoreNetwork(feature_dim=3)
    second.load_state_dict(first.state_dict())
    models = (first, second)
    optimizers = [torch.optim.Adam(model.parameters(), lr=LEARNING_RATE) for model in models]
    losses = [0., 0.]
    for step in range(STEPS):
        index = torch.randint(len(clean), (BATCH_SIZE,), generator=rng)
        sigma = levels[torch.randint(len(levels), (BATCH_SIZE, 1), generator=rng)]
        epsilon = torch.randn((BATCH_SIZE, 3), generator=rng)
        x0, d = clean[index], rays[index]
        for i, (model, optimizer, ratio) in enumerate(zip(models, optimizers, RATIOS)):
            noisy = x0 + sigma * shape_noise(epsilon, d, ratio)
            loss = (model(noisy, sigma, d) - epsilon).square().sum(-1).mean()
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite whitened DSM for r={ratio}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if step >= STEPS - 100:
                losses[i] += loss.item() / 100
    return models, losses


def generate(np, torch, model, ratio, points, cameras, rays, center, scale, bounds, levels,
             *, gate=None, diagnostics=False):
    """Sample with a fixed ray and optional mobility per initial candidate. Model None disables drift."""
    rng = torch.Generator().manual_seed(SEED + 1)
    lower, upper = bounds
    coordinate = torch.from_numpy((points - center) / scale)
    trace = []
    if model is not None:
        model.eval()
    if gate is not None:
        gate = torch.as_tensor(gate, dtype=coordinate.dtype)
        if gate.shape != (len(points),) or not ((gate >= 0) & (gate <= 1)).all():
            raise ValueError("gate must contain one finite value in [0, 1] per candidate")
        gate = gate[:, None]
        noise_gate = gate.sqrt()
    with torch.no_grad():
        for level in sorted(levels, reverse=True):
            h = STEP_FACTOR * level ** 2
            sigma = torch.full((len(points), 1), level)
            accepted = 0
            rejected_box = rejected_frustum = 0
            drift_norm = noise_norm = 0.
            for _ in range(STEPS_PER_LEVEL):
                drift = 0.
                if model is not None:
                    epsilon_hat = model(coordinate, sigma, rays)
                    # A score = -sqrt(A) epsilon_hat / sigma for whitened DSM.
                    drift = -(h / 2) * shape_noise(epsilon_hat, rays, ratio) / sigma
                noise = torch.randn(coordinate.shape, generator=rng)
                diffusion = math.sqrt(h) * shape_noise(noise, rays, ratio)
                if gate is not None:
                    drift = drift * gate
                    diffusion = diffusion * noise_gate
                proposal = coordinate + drift + diffusion
                world = (proposal * scale + center).numpy()
                in_bounds = ((world >= lower) & (world <= upper)).all(axis=1)
                visible = frustum_counts(np, world, cameras) >= 2
                valid = torch.from_numpy(in_bounds & visible)
                if diagnostics:
                    rejected_box += int((~in_bounds).sum())
                    rejected_frustum += int((in_bounds & ~visible).sum())
                    if model is not None:
                        drift_norm += drift.norm(dim=1).mean().item()
                    noise_norm += diffusion.norm(dim=1).mean().item()
                coordinate[valid] = proposal[valid]
                accepted += int(valid.sum())
            proposals = len(points) * STEPS_PER_LEVEL
            row = {"sigma": level, "proposal_acceptance": accepted / proposals}
            if diagnostics:
                row.update(box_rejection=rejected_box / proposals, frustum_rejection_inside_box=rejected_frustum / proposals,
                           proposed_drift_mean_norm_world=scale * drift_norm / STEPS_PER_LEVEL,
                           proposed_noise_mean_norm_world=scale * noise_norm / STEPS_PER_LEVEL)
            trace.append(row)
    return (coordinate * scale + center).numpy(), trace


def prepare(np, torch, run, read_scene, *, match_b0_views=False):
    from PIL import Image
    from ncsn.geometry import PinholeCamera

    torch.set_num_threads(1)
    covariance_check = check_covariance(torch)
    base = json.loads((BASE / "config.json").read_text())
    pilot = json.loads((SCORE_RUN / "config.json").read_text())
    train, test = base["training_views"], base["held_out_views"]
    if match_b0_views:
        b0 = json.loads(DENSE_B0.read_text())
        full_train = b0["training_views"]
        if (len(full_train) != 255 or len(test) != 37 or test != b0["held_out_views"]
                or not set(train) <= set(full_train) or set(full_train) & set(test)
                or b0["iterations"] != ITERATIONS or b0["seed"] != SEED):
            raise RuntimeError("The B0 reference is incompatible with the prepared comparison")
        for name in ("cameras.bin", "images.bin"):
            path = DATA / "sparse/0" / name
            if hashlib.sha256(path.read_bytes()).hexdigest() != b0["colmap_sha256"][name]:
                raise RuntimeError(f"Current camera data differs from the B0 reference: {path}")
        train = full_train
    with np.load(BASE / "initial_centers.npz") as saved:
        points = saved["B1"]
    lower, upper = np.asarray(base["bounds_world"])
    center = np.asarray(pilot["normalization_center_world"], dtype=np.float32)
    scale = pilot["normalization_scale_world"]
    levels = pilot["sigma_normalized"]
    loader = runpy.run_path(str(SOURCE / "scene/colmap_loader.py"))
    intrinsics = loader["read_intrinsics_binary"](DATA / "sparse/0/cameras.bin")
    registered = {im.name: im for im in loader["read_extrinsics_binary"](
        DATA / "sparse/0/images.bin").values()}
    cameras = []
    for name in train:
        image = registered[name]
        with Image.open(DATA / "images_4" / name) as rgb:
            cameras.append(PinholeCamera.from_colmap(intrinsics[image.camera_id], image, rgb.size))
    rays = torch.from_numpy(anchor_rays(np, points, cameras))
    start = perf_counter()
    models, losses = fit_models(np, torch, teacher_training_points(np, pilot), cameras, center, scale, levels)
    training_seconds = perf_counter() - start

    generated = {}
    diagnostics = {}
    for mode, ratio, model, loss in zip(MODES, RATIOS, models, losses):
        xyz, trace = generate(np, torch, model, ratio, points, cameras, rays, center, scale,
                              (lower, upper), levels)
        scene = run / mode / "scene"
        make_scene(scene, xyz, intrinsics, registered, train, test)
        np.testing.assert_allclose(check_scene(read_scene, scene, train, test), xyz, rtol=1e-6, atol=1e-7)
        generated[mode] = xyz
        diagnostics[mode] = {
            **describe(np, xyz, cameras, lower, upper), "ratio": ratio,
            "sampler_trace": trace, "mean_whitened_dsm_last_100_steps": loss,
        }
        torch.save(model.state_dict(), run / f"{mode}.pth")
    np.savez(run / "initial_centers.npz", B1=points, anchor_rays=rays.numpy(), **generated)

    config = {
        "training_views": train, "held_out_views": test,
        "initial_count_each": COUNT, "iterations_each": ITERATIONS, "seed": SEED,
        "score_training": {
            "teacher": pilot["teacher"], "teacher_sha256": pilot["teacher_sha256"],
            "point_ids": str((SCORE_RUN / "point_ids.npz").relative_to(ROOT)),
            "training_anchor": "teacher point plus independent isotropic jitter of sigma_max; fixed per context",
            "training_contexts_per_point": TRAIN_NOISE_REPEATS,
            "network_inputs": "normalized XYZ, log sigma, fixed unit camera ray",
            "widths": [64, 64], "Adam_lr": LEARNING_RATE,
            "steps": STEPS, "batch_size": BATCH_SIZE, "seconds_both_models": training_seconds,
        },
        "initial_candidates": str((BASE / "initial_centers.npz").relative_to(ROOT)),
        "candidate_sha256": hashlib.sha256((BASE / "initial_centers.npz").read_bytes()).hexdigest(),
        "anchor_rule": "least off-axis visible training camera, best-forward fallback; fixed throughout sampling",
        "bounds_world": [lower.tolist(), upper.tolist()],
        "sigma_normalized": levels, "normalization_center": center.tolist(), "normalization_scale": scale,
        "sampler": {"steps_per_level": STEPS_PER_LEVEL, "step_factor_times_sigma_squared": STEP_FACTOR,
                    "seed": SEED + 1, "reject_outside_bounds_or_fewer_than_two_valid_views": True},
        "covariance_checks": covariance_check, "diagnostics": diagnostics,
    }
    if match_b0_views:
        config.update(
            test_type="same-scene teacher pilot with B0 training and held-out views",
            b0_reference_results=str(DENSE_B0.with_name("results.json").relative_to(ROOT)),
            colmap_sha256={name: b0["colmap_sha256"][name] for name in ("cameras.bin", "images.bin")},
        )
    write_json(run / "config.json", config)
    print(json.dumps({"covariance_checks": covariance_check, "diagnostics": diagnostics}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--run-id")
    parser.add_argument("--match-b0-views", action="store_true",
                        help="Prepare a new run with B0's 255 training views and 37 held-out views")
    args = parser.parse_args()
    if args.run_id and (args.prepare_only or args.match_b0_views or Path(args.run_id).name != args.run_id
                        or not args.run_id.startswith(PREFIX)):
        parser.error("--run-id must name a prepared bonsai-E1-E2 run")

    np = configure_local_dependencies()
    import torch
    from scene.dataset_readers import readColmapSceneInfo

    if not args.prepare_only and not torch.cuda.is_available():
        raise SystemExit("Run the GPU comparison in the RTX A5000 notebook terminal.")
    read_scene = partial(readColmapSceneInfo, llffhold=0)
    if args.run_id:
        run = ROOT / "runs" / args.run_id
    else:
        prefix = B0_VIEWS_PREFIX if args.match_b0_views else PREFIX
        run = Path(mkdtemp(dir=ROOT / "runs", prefix=prefix))
        print(f"Preparing comparison: {run}", flush=True)
        prepare(np, torch, run, read_scene, match_b0_views=args.match_b0_views)
    if not args.prepare_only:
        train_and_compare(np, torch, run, read_scene, modes=MODES, delta_key="E2_minus_E1")


if __name__ == "__main__":
    main()
