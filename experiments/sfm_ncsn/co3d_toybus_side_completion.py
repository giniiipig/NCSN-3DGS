"""Add six-view-supported side Gaussians while preserving Toybus 426's colored rear."""
from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree
import torch

from co3d_e2_data import K, NOVELTY, ROOT, checked, file_record, frame_from_arrays, read
from co3d_toybus_mvs_coverage import (
    DEPTH_TOLERANCE, PATCH, PLANES, REPROJECTION_TOLERANCE, SIZE, backproject, depth_support, input_depth_maps,
)
from co3d_toybus_rear_completion import inputs, load_observation, save_csv, write
from co3d_toybus_rear_layout import CASE, aligned_body
from co3d_toybus_rear_render import (
    ARCHIVE, FIELDS, REAR_BAND, admission, append_gaussians, cameras, frozen_model, images, input_body_color,
    pick_cameras,
)
from final_validation import configure_local_dependencies, sha256

SIDE_BUDGET = K
SIDE_SCALE = .08
SIDE_OPACITY = .20
GAP_ALPHA = .50
MIN_DEPTH_VIEWS = 3
SIDE_LATERAL_LIMITS = (.28, .72)
SIDE_HEIGHT_LIMITS = (.06, .90)
GEOMETRY = ROOT / "runs/co3dv2_toybus_rear_coverage_426_reconstructed"


def context(geometry):
    geometry = geometry.resolve()
    gate = admission(geometry)
    if gate["cases"] != [CASE] or gate["case_gates"][CASE]["added"] != K:
        raise ValueError("Expected the admitted Toybus 426 128-point rear")
    _, validation = inputs()
    scene = load_observation(validation[CASE])
    archive = read(ARCHIVE)
    info = archive["render_inputs"][CASE]
    names = scene["views"].tolist()
    if names != gate["case_gates"][CASE]["input_views"] or names != info["split"]["train"] or len(set(names)) != 6:
        raise ValueError("Toybus 426 input split differs from the archived six views")
    coordinates = geometry / f"{CASE}_frozen.npz"
    with np.load(coordinates) as saved:
        np.testing.assert_array_equal(saved["observed"], scene["xyz"])
        rear = saved["A_layout"]
    orientation = geometry / "orientation.json"
    return SimpleNamespace(
        scene=scene, info=info, names=names, rear=rear, data=ROOT / info["data"],
        frame=frame_from_arrays(scene), body=aligned_body(read(orientation)[CASE]),
        sources=dict(coordinates=file_record(coordinates), orientation=file_record(orientation),
                     observation=validation[CASE]["observation"]),
        renderer=read(checked(archive["archived"]["renderer"])),
    )


def side_candidates(ctx, depth_cameras, maps):
    colors = []
    for name in ctx.names:
        with Image.open(ctx.data / "images_4" / name) as image:
            colors.append(np.asarray(image.convert("RGB")))
    outcome = dict(xyz=[], support=[], pixels=[], rgb=[], error=[])
    counts = []
    existing = cKDTree(np.concatenate((ctx.scene["xyz"], ctx.rear)))
    for i, (camera, depth) in enumerate(zip(depth_cameras, maps, strict=True)):
        v, u = np.nonzero(depth)
        pixels = np.column_stack((u, v)) + .5
        world = backproject(camera, pixels, depth[v, u])
        canonical = ctx.frame.canonical(world)
        x, y, z = ctx.body.normal(canonical).T
        side = ((x <= SIDE_LATERAL_LIMITS[0]) | (x >= SIDE_LATERAL_LIMITS[1]))
        inside_body = ((x >= -.12) & (x <= 1.12) & (y >= SIDE_HEIGHT_LIMITS[0]) &
                       (y <= SIDE_HEIGHT_LIMITS[1]) & (z >= -.12) & (z < REAR_BAND))
        eligible = side & inside_body & (existing.query(canonical)[0] >= NOVELTY)
        world, canonical, pixels = world[eligible], canonical[eligible], pixels[eligible]
        support, errors = depth_support(world, camera, pixels, depth_cameras, maps, ctx.frame.scale)
        counts_with_source = support.sum(axis=1) + 1
        valid = counts_with_source >= MIN_DEPTH_VIEWS
        support[valid, i] = True
        canonical, support, world = canonical[valid], support[valid], world[valid]
        locations = np.zeros((len(world), len(ctx.names), 2), dtype=np.int32)
        sampled_colors = np.full((len(world), len(ctx.names), 3), np.nan, dtype=np.float32)
        for j, (view, rgb) in enumerate(zip(depth_cameras, colors, strict=True)):
            present = support[:, j]
            uv, _, visible = view.project(world[present])
            if not visible.all():
                raise ValueError("A depth-supported point left its input frame")
            uv = np.floor(uv * np.array(rgb.shape[:2][::-1]) / SIZE).astype(np.int32)
            locations[present, j] = uv
            sampled_colors[present, j] = rgb[uv[:, 1], uv[:, 0]] / 255.
        outcome["xyz"].append(canonical)
        outcome["support"].append(support)
        outcome["pixels"].append(locations)
        outcome["rgb"].append(np.nanmedian(sampled_colors, axis=1))
        outcome["error"].append(errors[valid] / (counts_with_source[valid] - 1))
        counts.append(dict(view=ctx.names[i], raw=len(v), in_side_and_spaced=int(eligible.sum()),
                           three_view_candidates=int(valid.sum())))
    candidates = {key: np.concatenate(values) for key, values in outcome.items()}
    if not len(candidates["xyz"]) or not all(np.isfinite(value).all() for value in candidates.values()):
        raise ValueError("No finite three-view candidates in the Toybus side bounds")
    return candidates, counts


def prepare(geometry, output):
    ctx = context(geometry)
    cv2.setNumThreads(2)
    depth_cameras, _, maps, bounds = input_depth_maps(ctx.scene, ctx.data)
    candidates, counts = side_candidates(ctx, depth_cameras, maps)
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "side_candidates.npz", **candidates)
    write(output / "config.json", dict(
        object=CASE, input_views=ctx.names, sources=ctx.sources, source_checkpoint=ctx.info["checkpoint"],
        candidate_sha256=sha256(output / "side_candidates.npz"), count=len(candidates["xyz"]),
        depth_size=SIZE, depth_planes=PLANES, patch=PATCH, depth_intervals=bounds,
        depth_tolerance=DEPTH_TOLERANCE, reprojection_tolerance=REPROJECTION_TOLERANCE,
        min_depth_views=MIN_DEPTH_VIEWS, min_spacing=NOVELTY, rear_band_excluded=REAR_BAND,
        side_lateral_limits=SIDE_LATERAL_LIMITS, side_height_limits=SIDE_HEIGHT_LIMITS, counts=counts,
        validation_reference_opened=False, locked_test_opened=False,
    ))
    print(f"Prepared {len(candidates['xyz'])} depth-supported side candidates from the six input views.", flush=True)


def select_side(pool, input_alphas):
    support = pool["support"]
    priority = np.zeros(len(support), dtype=np.float32)
    gap_count = np.zeros(len(support), dtype=np.int32)
    for i, alpha in enumerate(input_alphas):
        gap = np.where(alpha < GAP_ALPHA, 1 - alpha, 0).astype(np.float32)
        local_gap = cv2.boxFilter(gap, -1, (7, 7))
        visible = support[:, i]
        u, v = pool["pixels"][visible, i].T
        hole = gap[v, u] > 0
        gap_count[visible] += hole
        priority[visible] += local_gap[v, u] * hole
    eligible = np.flatnonzero(gap_count > 0)
    order = eligible[np.lexsort((eligible, pool["error"][eligible], -support.sum(1)[eligible],
                                 -gap_count[eligible], -priority[eligible]))]
    neighbor = cKDTree(pool["xyz"])
    suppressed = np.zeros(len(pool["xyz"]), dtype=bool)
    chosen = []
    for index in order:
        if suppressed[index]:
            continue
        chosen.append(index)
        if len(chosen) == SIDE_BUDGET:
            break
        suppressed[neighbor.query_ball_point(pool["xyz"][index], NOVELTY)] = True
    return np.asarray(chosen, dtype=int), gap_count, priority


def side_views(test, frame, body, source_side=1):
    orientation = body.record()
    picks = pick_cameras(test, frame, orientation)
    centers = np.stack([cam.camera_center.cpu().numpy() for cam in test.values()])
    offsets = (body.normal(frame.canonical(centers)) - .5)[:, [0, 2]]
    lateral = source_side * offsets[:, 0] / np.linalg.norm(offsets, axis=1).clip(min=1e-8)
    for index in np.argsort(lateral, kind="stable"):
        name = tuple(test)[index]
        if lateral[index] > -.5:
            break
        if name not in picks.values():
            picks["opposite_side"] = name
            break
    return picks


def measurements(view, arm, foreground, baseline, result, truth):
    _, old_alpha = baseline
    rgb, alpha = result
    gaps = foreground & (old_alpha < GAP_ALPHA)
    keep = foreground & (old_alpha >= GAP_ALPHA)
    return dict(
        view=view, arm=arm, gap_pixels=int(gaps.sum()), baseline_covered_pixels=int(keep.sum()),
        gap_alpha=float(alpha[gaps].mean()) if gaps.any() else None,
        gap_reaches_half=float((alpha[gaps] >= GAP_ALPHA).mean()) if gaps.any() else None,
        gap_rgb_mae=float(np.abs(rgb - truth)[gaps].mean()) if gaps.any() else None,
        background_alpha_change=float((alpha - old_alpha)[~foreground].mean()) if (~foreground).any() else None,
        covered_rgb_change=float(np.abs(rgb - baseline[0])[keep].mean()) if keep.any() else None,
    )


def render_comparison(ctx, output, train, test, pipe, models, baseline_inputs=None, *, source_side=1):
    baseline_model = next(iter(models.values()))
    picks = side_views(test, ctx.frame, ctx.body, source_side)
    for filename, views in (("heldout_views", picks), ("input_views", {name: name for name in ctx.names})):
        rows = []
        panel = Image.new("RGB", (240 * len(models), 180 * len(views)), "white")
        text = ImageDraw.Draw(panel)
        for index, (label, name) in enumerate(views.items()):
            camera = train[name] if name in train else test[name]
            if baseline_inputs is not None and name in baseline_inputs:
                baseline = baseline_inputs[name]
            else:
                baseline = images(camera, baseline_model, pipe)
            with Image.open(ctx.data / "masks" / name) as mask:
                foreground = np.asarray(mask.convert("L")) >= 128
            with Image.open(ctx.data / "images_4" / name) as image:
                truth = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.
            if truth.shape != baseline[0].shape or foreground.shape != baseline[1].shape:
                raise ValueError(f"Expected aligned RGB, mask and render for {name}")
            for column, (arm, model) in enumerate(models.items()):
                result = baseline if column == 0 else images(camera, model, pipe)
                rows.append(dict(camera=label, **measurements(name, arm, foreground, baseline, result, truth)))
                png = Image.fromarray(np.rint(result[0].clip(0, 1) * 255).astype(np.uint8))
                if filename == "heldout_views":
                    png.save(output / f"{arm}_{name}")
                panel.paste(png.resize((240, 155)), (240 * column, 180 * index + 22))
                text.text((240 * column + 4, 180 * index + 4), f"{label} / {arm}", fill="black")
        panel.save(output / f"{filename}.png")
        save_csv(output / f"{filename}.csv", rows)
    return picks


def render_pair(ctx, output, train, test, pipe, baseline_model, added_model, arm_names, baseline_inputs=None):
    models = dict(zip(arm_names, (baseline_model, added_model), strict=True))
    return render_comparison(ctx, output, train, test, pipe, models, baseline_inputs)


def render_side(geometry, prepared, output):
    ctx = context(geometry)
    config = read(prepared / "config.json")
    pool_file = prepared / "side_candidates.npz"
    if (config["object"], config["input_views"], config["sources"], config["candidate_sha256"]) != (
            CASE, ctx.names, ctx.sources, sha256(pool_file)):
        raise ValueError("The side candidate archive differs from the frozen 426 scene")
    with np.load(pool_file) as data:
        pool = dict(data)
    if len(pool["xyz"]) != config["count"] or not np.all(pool["support"].sum(axis=1) >= MIN_DEPTH_VIEWS):
        raise ValueError("Invalid side candidate evidence")
    train, test, pipe, degree = cameras(ctx.info, ctx.renderer)
    if set(train) != set(ctx.names) or set(test) != set(ctx.info["split"]["test"]):
        raise ValueError("Render camera split differs from the frozen archive")
    fixed = frozen_model(ctx.info["checkpoint"], degree)
    paint, samples = input_body_color(ctx.data, ctx.names)
    rear = append_gaussians(fixed, ctx.frame.world(ctx.rear), ctx.frame.scale, normalized_scale=.08,
                            opacity=.20, rgb=paint)
    baseline_inputs = {name: images(train[name], rear, pipe) for name in ctx.names}
    ids, gap_count, priority = select_side(pool, [baseline_inputs[name][1] for name in ctx.names])
    points = pool["xyz"][ids]
    if len(points) and (
        cKDTree(np.concatenate((ctx.scene["xyz"], ctx.rear))).query(points)[0].min() < NOVELTY
        or (len(points) > 1 and cKDTree(points).query(points, k=2)[0][:, 1].min() < NOVELTY)
    ):
        raise ValueError("Selected points violate minimum spacing")
    combined = append_gaussians(rear, ctx.frame.world(points), ctx.frame.scale, normalized_scale=SIDE_SCALE,
                                opacity=SIDE_OPACITY, rgb=pool["rgb"][ids]) if len(ids) else rear
    count = len(rear._xyz)
    for field in FIELDS:
        torch.testing.assert_close(getattr(rear, field), getattr(combined, field)[:count], atol=0, rtol=0)

    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "selection.npz", candidate_ids=ids, xyz=points, rgb=pool["rgb"][ids],
                        confirmed_inputs=pool["support"][ids], gap_inputs=gap_count[ids], priority=priority[ids])
    picks = render_pair(ctx, output, train, test, pipe, rear, combined,
                        ("rear_only", "rear_and_side"), baseline_inputs)
    write(output / "completion.json", dict(
        status="complete" if len(ids) else "no_observed_side_gap", object=CASE,
        input_views=ctx.names, heldout_views=picks, rear_count=len(ctx.rear), rear_rgb=paint,
        rear_color_inputs=samples, rear_fields_preserved=True, side_count=len(ids), side_budget=SIDE_BUDGET,
        supported_pool=len(pool["xyz"]), pool_with_input_gap=int(np.count_nonzero(gap_count)),
        side_scale=SIDE_SCALE, side_opacity=SIDE_OPACITY, gap_alpha_threshold=GAP_ALPHA,
        validation_reference_opened=False, locked_test_opened=False, optimized=False,
    ))
    print(f"Added {len(ids)} side points; retained all {len(ctx.rear)} colored rear points.", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "render"))
    parser.add_argument("--geometry", type=Path, default=GEOMETRY)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, help="CPU output containing the six-view depth candidates")
    args = parser.parse_args()
    if args.phase == "prepare":
        prepare(args.geometry, args.output)
    else:
        if args.prepared is None:
            parser.error("The render phase requires --prepared")
        if not torch.cuda.is_available():
            parser.error("Use the GPU terminal for the render phase")
        configure_local_dependencies()
        torch.cuda.set_device(0)
        render_side(args.geometry, args.prepared, args.output)
