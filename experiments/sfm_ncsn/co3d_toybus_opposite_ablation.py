"""Isolate range, count, scale and opacity on the mirrored Toybus 426 side."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import torch

from co3d_e2_data import cameras_from_arrays
from co3d_toybus_opposite_completion import (
    CASE, FIELDS, FIRST_PASS, GEOMETRY, HEIGHT, LATERAL, LENGTH, MIN_DEPTH_VIEWS, NOVELTY, ROOT,
    SIDE_BUDGET, SIDE_OPACITY, SIDE_SCALE, SYMMETRY_AXIS, append_gaussians, baseline_inputs, cameras,
    configure_local_dependencies, context, frozen_model, read, sha256, silhouette_support, spread, write,
)
from co3d_toybus_side_completion import render_comparison

MIRROR_RUN = ROOT / "runs/co3dv2_toybus_opposite_completion_426"
WIDE_HEIGHT = (.06, .90)
WIDE_LENGTH = (.06, .86)
LARGE_SCALE = .12
HIGH_OPACITY = .35
ARMS = {
    "base_128": ("reference", SIDE_SCALE, SIDE_OPACITY),
    "wide_128": ("wide", SIDE_SCALE, SIDE_OPACITY),
    "dense_256": ("dense", SIDE_SCALE, SIDE_OPACITY),
    "large_scale": ("reference", LARGE_SCALE, SIDE_OPACITY),
    "high_opacity": ("reference", SIDE_SCALE, HIGH_OPACITY),
}


def reflected_pool(ctx, pool, existing, height, length):
    body = ctx.body.normal(pool["xyz"])
    x, y, z = body.T
    ids = np.flatnonzero(
        (LATERAL[0] <= x) & (x <= LATERAL[1])
        & (height[0] <= y) & (y <= height[1])
        & (length[0] <= z) & (z <= length[1])
        & (pool["support"].sum(axis=1) >= MIN_DEPTH_VIEWS)
    )
    local = body[ids].copy()
    local[:, 0] = 2 * SYMMETRY_AXIS - local[:, 0]
    points = ctx.body.canonical(local)
    seen, conflict = silhouette_support(points, ctx, cameras_from_arrays(ctx.scene))
    clearance = cKDTree(existing).query(points)[0] >= NOVELTY
    eligible = (seen >= MIN_DEPTH_VIEWS) & ~conflict & clearance
    return points[eligible], ids[eligible]


def choose_points(ctx, pool, existing, height, length):
    points, ids = reflected_pool(ctx, pool, existing, height, length)
    if len(points) < SIDE_BUDGET:
        raise ValueError(f"Only {len(points)} mirrored candidates passed the input checks")
    chosen = spread(points, existing, SIDE_BUDGET)
    distance, indices = cKDTree(points).query(chosen)
    np.testing.assert_allclose(distance, 0, atol=1e-10, rtol=0)
    return chosen, pool["rgb"][ids[indices]]


def read_reference(ctx, first_hash):
    config = read(MIRROR_RUN / "config.json")
    path = MIRROR_RUN / "mirrored_points.npz"
    digest = sha256(path)
    if (config["object"], config["input_views"], config["sources"], config["selected_sha256"],
        config["first_pass_sha256"]) != (CASE, ctx.names, ctx.sources, digest, first_hash):
        raise ValueError("The 128-point reference does not match the frozen 426 data")
    with np.load(path) as data:
        return data["opposite"], data["rgb"], digest


def prepare(output):
    ctx = context(GEOMETRY)
    pool, side, _, _, first_hash = baseline_inputs(ctx, FIRST_PASS)
    reference, reference_rgb, reference_hash = read_reference(ctx, first_hash)
    existing = np.concatenate((ctx.scene["xyz"], ctx.rear, side))
    wide, wide_rgb = choose_points(ctx, pool, existing, WIDE_HEIGHT, WIDE_LENGTH)
    extra, extra_rgb = choose_points(ctx, pool, np.concatenate((existing, reference)), HEIGHT, LENGTH)
    dense = np.concatenate((reference, extra))
    dense_rgb = np.concatenate((reference_rgb, extra_rgb))
    output.mkdir(parents=True, exist_ok=False)
    candidates = output / "candidates.npz"
    np.savez_compressed(candidates, wide=wide, wide_rgb=wide_rgb, dense=dense, dense_rgb=dense_rgb)
    write(output / "config.json", dict(
        object=CASE, input_views=ctx.names, sources=ctx.sources, reference_sha256=reference_hash,
        first_pass_sha256=first_hash, candidates_sha256=sha256(candidates), variants=ARMS,
        reference_bounds=dict(height=HEIGHT, length=LENGTH, lateral=LATERAL),
        wide_bounds=dict(height=WIDE_HEIGHT, length=WIDE_LENGTH, lateral=LATERAL),
        candidate_spacing=NOVELTY, nested_density=True, locked_test_opened=False,
    ))
    for name, xyz in (("reference", reference), ("wide", wide), ("dense", dense)):
        _, y, z = ctx.body.normal(xyz).T
        print(f"{name}: {len(xyz)} points, height {y.min():.3f}..{y.max():.3f}, length {z.min():.3f}..{z.max():.3f}")


def render_ablation(prepared, output):
    ctx = context(GEOMETRY)
    _, side, side_rgb, previous, first_hash = baseline_inputs(ctx, FIRST_PASS)
    reference, reference_rgb, reference_hash = read_reference(ctx, first_hash)
    config = read(prepared / "config.json")
    candidates = prepared / "candidates.npz"
    if (config["object"], config["sources"], config["reference_sha256"], config["first_pass_sha256"],
        config["candidates_sha256"]) != (CASE, ctx.sources, reference_hash, first_hash, sha256(candidates)):
        raise ValueError("Ablation inputs differ from the frozen 426 scene")
    with np.load(candidates) as data:
        point_sets = {arm: (data[arm], data[f"{arm}_rgb"]) for arm in ("wide", "dense")}
    point_sets["reference"] = reference, reference_rgb
    if point_sets["wide"][0].shape != (SIDE_BUDGET, 3) or point_sets["dense"][0].shape != (2 * SIDE_BUDGET, 3):
        raise ValueError("Incorrect point budgets for range and density")
    for array, archived in zip(point_sets["dense"], point_sets["reference"], strict=True):
        np.testing.assert_array_equal(array[:SIDE_BUDGET], archived)

    train, test, pipe, degree = cameras(ctx.info, ctx.renderer)
    if set(train) != set(ctx.names) or set(test) != set(ctx.info["split"]["test"]):
        raise ValueError("Render camera split differs from the frozen archive")
    fixed = frozen_model(ctx.info["checkpoint"], degree)
    rear = append_gaussians(fixed, ctx.frame.world(ctx.rear), ctx.frame.scale,
                            normalized_scale=SIDE_SCALE, opacity=SIDE_OPACITY, rgb=previous["rear_rgb"])
    baseline = append_gaussians(rear, ctx.frame.world(side), ctx.frame.scale,
                                normalized_scale=SIDE_SCALE, opacity=SIDE_OPACITY, rgb=side_rgb)
    models = {"first_pass": baseline}
    for arm, (geometry, scale, opacity) in ARMS.items():
        xyz, rgb = point_sets[geometry]
        modeled = append_gaussians(baseline, ctx.frame.world(xyz), ctx.frame.scale,
                                   normalized_scale=scale, opacity=opacity, rgb=rgb)
        for field in FIELDS:
            original = getattr(baseline, field)
            torch.testing.assert_close(getattr(modeled, field)[:len(original)], original, atol=0, rtol=0)
        models[arm] = modeled
    output.mkdir(parents=True, exist_ok=False)
    picks = render_comparison(ctx, output, train, test, pipe, models)
    if picks != previous["heldout_views"]:
        raise ValueError("The comparison used different evaluation camera poses")
    write(output / "completion.json", dict(
        status="complete", object=CASE, input_views=ctx.names, heldout_views=picks,
        first_pass_attributes_preserved=True, rear_points=len(ctx.rear), initial_side_points=len(side),
        candidates_sha256=config["candidates_sha256"], reference_sha256=reference_hash,
        point_counts={arm: len(model._xyz) - len(baseline._xyz) for arm, model in models.items()},
        variants=ARMS, gap_mask_reference="first_pass", optimized=False, locked_test_opened=False,
    ))
    print(f"Rendered {len(models)} settings on the same four evaluation and six input cameras.")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "render"))
    parser.add_argument("--prepared", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.phase == "prepare":
        prepare(args.output)
    else:
        if args.prepared is None:
            parser.error("The render phase requires --prepared")
        if not torch.cuda.is_available():
            parser.error("Use the GPU terminal for the render phase")
        configure_local_dependencies()
        torch.cuda.set_device(0)
        render_ablation(args.prepared, args.output)
