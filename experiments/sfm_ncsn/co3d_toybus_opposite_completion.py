"""Test bilateral completion of Toybus 426 from the input-supported side panel."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import torch

from co3d_e2_data import cameras_from_arrays
from co3d_toybus_rear_layout import spread
from co3d_toybus_side_completion import (
    CASE, FIELDS, GEOMETRY, MIN_DEPTH_VIEWS, NOVELTY, ROOT, SIDE_BUDGET, SIDE_OPACITY, SIDE_SCALE,
    append_gaussians, cameras, context, frozen_model, read, render_pair, sha256, write,
)
from final_validation import configure_local_dependencies

FIRST_PASS = ROOT / "runs/co3dv2_toybus_side_completion_426"
LATERAL = (.90, 1.08)
HEIGHT = (.16, .80)
LENGTH = (.22, .84)
SYMMETRY_AXIS = .50


def baseline_inputs(ctx, first_pass):
    pool_path = first_pass / "side_candidates.npz"
    selection_path = first_pass / "render" / "selection.npz"
    config = read(first_pass / "config.json")
    complete = read(first_pass / "render" / "completion.json")
    if (config["object"], config["input_views"], config["sources"], config["candidate_sha256"]) != (
            CASE, ctx.names, ctx.sources, sha256(pool_path)):
        raise ValueError("The first-pass candidates do not match the frozen 426 inputs")
    if (complete["status"] != "complete" or complete["object"] != CASE or complete["input_views"] != ctx.names
            or not complete["rear_fields_preserved"] or complete["rear_count"] != len(ctx.rear)
            or complete["side_scale"] != SIDE_SCALE or complete["side_opacity"] != SIDE_OPACITY):
        raise ValueError("Expected the completed, unchanged first-pass rear and side geometry")
    with np.load(pool_path) as source, np.load(selection_path) as selected:
        pool = dict(source)
        ids, extra, colors = (selected[k] for k in ("candidate_ids", "xyz", "rgb"))
        np.testing.assert_array_equal(extra, pool["xyz"][ids])
        np.testing.assert_array_equal(colors, pool["rgb"][ids])
    if len(extra) != complete["side_count"] or len(np.unique(ids)) != len(ids):
        raise ValueError("The first-pass Gaussian insertion count differs from the render")
    return pool, extra, colors, complete, sha256(selection_path)


def silhouette_support(points, ctx, views):
    world = ctx.frame.world(points)
    inside_count = np.zeros(len(points), dtype=np.uint8)
    conflicts = np.zeros(len(points), dtype=bool)
    for camera, mask in zip(views, ctx.scene["masks"], strict=True):
        pixels, depths, inside = camera.project(world)
        indices = np.flatnonzero(inside)
        u, v = np.floor(pixels[indices]).astype(int).T
        foreground = mask[v, u]
        inside_count[indices] += foreground
        conflicts[indices[~foreground]] = True
        conflicts |= depths <= 0
    return inside_count, conflicts


def reflect_side_points(ctx, pool, existing, input_cameras, *, source_side=1, length=LENGTH, allow_shortfall=False):
    body = ctx.body.normal(pool["xyz"])
    x, y, z = body.T
    lateral = x if source_side == 1 else 1. - x
    source_ids = np.flatnonzero(
        (LATERAL[0] <= lateral) & (lateral <= LATERAL[1]) &
        (HEIGHT[0] <= y) & (y <= HEIGHT[1]) &
        (length[0] <= z) & (z <= length[1]) &
        (pool["support"].sum(1) >= MIN_DEPTH_VIEWS)
    )
    reflected = body[source_ids].copy()
    reflected[:, 0] = 2 * SYMMETRY_AXIS - reflected[:, 0]
    candidates = ctx.body.canonical(reflected)
    seen, conflict = silhouette_support(candidates, ctx, input_cameras)
    separated = cKDTree(existing).query(candidates)[0] >= NOVELTY
    eligible = np.flatnonzero((seen >= MIN_DEPTH_VIEWS) & ~conflict & separated)
    if not len(eligible) or (not allow_shortfall and len(eligible) < SIDE_BUDGET):
        raise ValueError(f"Only {len(eligible)} reflected candidates remain after input checks")
    # Spread the paint-bearing samples across the wall instead of ranking by input-view opacity.
    chosen = spread(candidates[eligible], existing, SIDE_BUDGET, allow_shortfall=allow_shortfall)
    if not len(chosen):
        raise ValueError("No reflected candidates preserve minimum spacing")
    distance, index = cKDTree(candidates[eligible]).query(chosen)
    np.testing.assert_allclose(distance, 0, rtol=0, atol=1e-10)
    indices = eligible[index]
    sources = source_ids[indices]
    if len(np.unique(sources)) != len(chosen):
        raise ValueError("Duplicate reflected samples")
    stats = dict(source_candidates=len(source_ids), silhouette_conflicts=int(conflict.sum()), eligible=len(eligible))
    return chosen, sources, seen[indices], stats


def prepare(geometry, first_pass, output):
    ctx = context(geometry)
    pool, side, _, _, first_pass_sha256 = baseline_inputs(ctx, first_pass)
    input_cameras = cameras_from_arrays(ctx.scene)
    camera_centers = np.stack([camera.center for camera in input_cameras])
    input_lateral = ctx.body.normal(ctx.frame.canonical(camera_centers))[:, 0]
    if not np.all(input_lateral > 1.):
        raise ValueError("This 426 pilot expects all six input cameras on the source side")
    existing = np.concatenate((ctx.scene["xyz"], ctx.rear, side))
    chosen, sources, seen, stats = reflect_side_points(ctx, pool, existing, input_cameras)
    output.mkdir(parents=True, exist_ok=False)
    selection = output / "mirrored_points.npz"
    np.savez_compressed(selection, opposite=chosen, source_ids=sources, rgb=pool["rgb"][sources],
                        source_confirmations=pool["support"][sources], input_silhouette_views=seen)
    write(output / "config.json", dict(
        object=CASE, input_views=ctx.names, sources=ctx.sources, selected_sha256=sha256(selection),
        first_pass_sha256=first_pass_sha256, symmetry_lateral=SYMMETRY_AXIS, source_lateral=LATERAL,
        source_height=HEIGHT, source_length=LENGTH, source_confirmation_min=MIN_DEPTH_VIEWS,
        silhouette_support_min=MIN_DEPTH_VIEWS, candidate_spacing=NOVELTY, input_lateral=input_lateral.tolist(),
        **stats,
        selected=len(chosen), scale=SIDE_SCALE, opacity=SIDE_OPACITY,
        color="RGB sampled from matching locations on the observed side",
        validation_reference_opened=False, locked_test_opened=False,
    ))
    print(f"Prepared {len(chosen)} bilateral-prior points from {stats['eligible']} eligible candidates.", flush=True)


def render_opposite(geometry, first_pass, prepared, output):
    ctx = context(geometry)
    _, side, side_colors, previous, first_pass_sha256 = baseline_inputs(ctx, first_pass)
    config = read(prepared / "config.json")
    selection = prepared / "mirrored_points.npz"
    if (config["object"], config["input_views"], config["sources"], config["selected_sha256"],
        config["first_pass_sha256"]) != (CASE, ctx.names, ctx.sources, sha256(selection), first_pass_sha256):
        raise ValueError("The mirror selection or first-pass baseline does not match the frozen 426 data")
    with np.load(selection) as data:
        reflected, colors = data["opposite"], data["rgb"]
    if reflected.shape != (SIDE_BUDGET, 3) or colors.shape != reflected.shape:
        raise ValueError("Unexpected mirrored candidate budget")
    train, test, pipe, degree = cameras(ctx.info, ctx.renderer)
    if set(train) != set(ctx.names) or set(test) != set(ctx.info["split"]["test"]):
        raise ValueError("Render camera split differs from the frozen archive")
    fixed = frozen_model(ctx.info["checkpoint"], degree)
    rear = append_gaussians(fixed, ctx.frame.world(ctx.rear), ctx.frame.scale, normalized_scale=.08,
                            opacity=.20, rgb=previous["rear_rgb"])
    baseline = append_gaussians(rear, ctx.frame.world(side), ctx.frame.scale, normalized_scale=SIDE_SCALE,
                                opacity=SIDE_OPACITY, rgb=side_colors)
    combined = append_gaussians(baseline, ctx.frame.world(reflected), ctx.frame.scale, normalized_scale=SIDE_SCALE,
                                opacity=SIDE_OPACITY, rgb=colors)
    count = len(baseline._xyz)
    for field in FIELDS:
        torch.testing.assert_close(getattr(baseline, field), getattr(combined, field)[:count], atol=0, rtol=0)
    output.mkdir(parents=True, exist_ok=False)
    picks = render_pair(ctx, output, train, test, pipe, baseline, combined, ("first_pass", "mirrored_side"))
    if picks != previous["heldout_views"]:
        raise ValueError("The comparison used different evaluation camera poses")
    write(output / "completion.json", dict(
        status="complete", object=CASE, input_views=ctx.names, heldout_views=picks,
        rear_preserved=len(ctx.rear), first_side_preserved=len(side), mirrored_added=len(reflected),
        first_pass_attributes_preserved=True, selection_sha256=config["selected_sha256"],
        visual_prior="bilateral reflection of the observed 426 side",
        validation_reference_opened=False, locked_test_opened=False, optimized=False,
    ))
    print(f"Retained {len(ctx.rear)} rear and {len(side)} first-pass points, added {len(reflected)} mirrored points.",
          flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "render"))
    parser.add_argument("--geometry", type=Path, default=GEOMETRY)
    parser.add_argument("--first-pass", type=Path, default=FIRST_PASS)
    parser.add_argument("--prepared", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.phase == "prepare":
        prepare(args.geometry, args.first_pass, args.output)
    else:
        if args.prepared is None:
            parser.error("The render phase requires --prepared")
        if not torch.cuda.is_available():
            parser.error("Use the GPU terminal for the render phase")
        configure_local_dependencies()
        torch.cuda.set_device(0)
        render_opposite(args.geometry, args.first_pass, args.prepared, args.output)
