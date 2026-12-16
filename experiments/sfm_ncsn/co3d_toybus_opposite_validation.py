"""Apply the Toybus bilateral side-completion pilot across the fixed Validation split."""
from argparse import ArgumentParser
import csv
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree

from co3d_e2_data import ROOT, cameras_from_arrays, checked, frame_from_arrays, read
from co3d_toybus_mvs_coverage import input_depth_maps
from co3d_toybus_opposite_completion import reflect_side_points
from co3d_toybus_rear_completion import fit_body, inputs, load_observation, save_csv, write
from co3d_toybus_rear_layout import CASE, aligned_body
from co3d_toybus_rear_render import ARCHIVE, FIELDS, append_gaussians, cameras, frozen_model, images
from co3d_toybus_side_completion import (
    MIN_DEPTH_VIEWS, NOVELTY, SIDE_BUDGET, SIDE_OPACITY, SIDE_SCALE, render_comparison, select_side, side_candidates,
    side_views,
)
from final_validation import configure_local_dependencies, sha256

HULL_FITS = ((.42, 27), (.70, 35), (1.10, 45))
CENTRAL_LENGTH = (.22, .78)


def context(name, entry, archive):
    scene = load_observation(entry)
    info = archive["render_inputs"][name]
    views = scene["views"].tolist()
    if views != info["split"]["train"] or len(set(views)) != 6:
        raise ValueError(f"Fixed six-view split mismatch for {name}")
    return SimpleNamespace(
        scene=scene, info=info, names=views, frame=frame_from_arrays(scene), data=ROOT / info["data"],
        rear=np.empty((0, 3)), renderer=read(checked(archive["archived"]["renderer"])),
    )


def choose_body(scene):
    trials = []
    for padding, resolution in HULL_FITS:
        try:
            body = fit_body(scene, hull_padding=padding, grid_resolution=resolution)
        except ValueError as exc:
            trials.append(dict(padding=padding, error=str(exc)))
            continue
        trials.append(dict(padding=padding, clipped=body.hull_clipped, axis_ratio=body.long_axis_ratio,
                           sfm_axis_agreement=body.axis_agreement))
        # Front/rear sign reliability is unnecessary for side-to-side reflection of a central panel.
        if not body.hull_clipped and body.long_axis_ratio >= 1.35 and body.axis_agreement >= .65:
            return body, trials
    return None, trials


def identify_source_side(ctx, input_cameras):
    centers = np.stack([cam.center for cam in input_cameras])
    lateral = ctx.body.normal(ctx.frame.canonical(centers))[:, 0]
    left, right = lateral < 0., lateral > 1.
    if right.sum() >= MIN_DEPTH_VIEWS and left.sum() <= 1:
        return 1, right, lateral
    if left.sum() >= MIN_DEPTH_VIEWS and right.sum() <= 1:
        return -1, left, lateral
    return 0, np.zeros(len(lateral), dtype=bool), lateral


def cpu_camera_picks(ctx, direction):
    from scene.colmap_loader import read_extrinsics_text

    source = ROOT / ctx.info["scene"] / "sparse" / "0" / "images.txt"
    poses = {row.name: row for row in read_extrinsics_text(source).values()}
    test = {}
    for name in ctx.info["split"]["test"]:
        pose = poses[name]
        center = -pose.qvec2rotmat().T @ pose.tvec
        test[name] = SimpleNamespace(camera_center=torch.from_numpy(center))
    return side_views(test, ctx.frame, ctx.body, direction)


def prepare_case(name, entry, archive, out):
    ctx = context(name, entry, archive)
    report = dict(object=name, views=ctx.names)
    ctx.body, report["visual_hull_trials"] = choose_body(ctx.scene)
    if ctx.body is None:
        return dict(report, status="not_admitted", reason="No stable, unclipped input-only body axis")

    input_cameras = cameras_from_arrays(ctx.scene)
    direction, source_views, lateral = identify_source_side(ctx, input_cameras)
    report.update(camera_lateral=lateral.tolist(), source_views=[v for v, keep in zip(ctx.names, source_views,
                   strict=True) if keep])
    if not direction:
        return dict(report, status="not_admitted", reason="Inputs do not establish a predominantly observed side")
    picks = cpu_camera_picks(ctx, direction)
    if "opposite_side" not in picks:
        return dict(report, status="not_admitted", reason="Archived evaluation contains no opposite-side camera")

    depth_cameras, _, maps, _ = input_depth_maps(ctx.scene, ctx.data)
    try:
        pool, support_counts = side_candidates(ctx, depth_cameras, maps)
    except ValueError as exc:
        return dict(report, status="not_admitted", reason=str(exc))
    lateral_points = ctx.body.normal(pool["xyz"])[:, 0]
    on_source = (lateral_points > .5) if direction == 1 else (lateral_points < .5)
    supported = (pool["support"][:, source_views].sum(axis=1) >= MIN_DEPTH_VIEWS) & on_source
    pool = {key: value[supported] for key, value in pool.items()}
    report.update(source_pool=len(pool["xyz"]), depth_views=support_counts, evaluation=picks)
    try:
        reflected, source_ids, seen, stats = reflect_side_points(
            ctx, pool, ctx.scene["xyz"], input_cameras, source_side=direction, length=CENTRAL_LENGTH,
            allow_shortfall=True,
        )
    except ValueError as exc:
        return dict(report, status="not_admitted", reason=str(exc))
    case_out = out / name
    case_out.mkdir()
    np.savez_compressed(case_out / "side_pool.npz", **pool)
    np.savez_compressed(case_out / "mirror.npz", xyz=reflected, rgb=pool["rgb"][source_ids],
                        source_ids=source_ids, silhouette_views=seen)
    write(case_out / "config.json", dict(
        object=name, input_views=ctx.names, orientation=ctx.body.record(), source_side=direction,
        observation=entry["observation"], checkpoint=ctx.info["checkpoint"], evaluation=picks,
        pool_sha256=sha256(case_out / "side_pool.npz"), mirror_sha256=sha256(case_out / "mirror.npz"),
        mirror_count=len(reflected), mirror_budget=SIDE_BUDGET,
        **stats,
    ))
    reason = "" if len(reflected) == SIDE_BUDGET else "Reached spacing limit below the 128-point budget"
    return dict(report, status="prepared", reason=reason, mirrored_candidates=len(reflected))


def prepare(out):
    configure_local_dependencies()
    cv2.setNumThreads(2)
    _, validation = inputs()
    archive = read(ARCHIVE)
    out.mkdir(parents=True, exist_ok=False)
    cases = []
    for name, entry in validation.items():
        if name == CASE:
            result = dict(object=name, status="manual_426_reference", reason="Archived manual-alignment pilot")
        else:
            print(f"Preparing {name}", flush=True)
            result = prepare_case(name, entry, archive, out)
        cases.append(result)
        print(f"{name}: {result['status']} {result['reason']}", flush=True)
    write(out / "preparation.json", dict(
        status="complete", object_count=len(validation), objects=list(validation), cases=cases,
        hull_fits=HULL_FITS, central_length=CENTRAL_LENGTH,
        validation_reference_opened=False, locked_test_opened=False,
    ))
    save_csv(out / "preparation.csv", [
        dict(object=r["object"], status=r["status"], reason=r["reason"], source_pool=r.get("source_pool"),
             mirrored_count=r.get("mirrored_candidates")) for r in cases
    ])


def render_case(name, entry, archive, prepared, output):
    ctx = context(name, entry, archive)
    path = prepared / name
    config = read(path / "config.json")
    if (config["object"], config["input_views"], config["observation"], config["checkpoint"],
        config["pool_sha256"], config["mirror_sha256"]) != (
            name, ctx.names, entry["observation"], ctx.info["checkpoint"], sha256(path / "side_pool.npz"),
            sha256(path / "mirror.npz")):
        raise ValueError(f"Prepared inputs changed for {name}")
    ctx.body = aligned_body(config["orientation"])
    with np.load(path / "side_pool.npz") as saved:
        pool = dict(saved)
    with np.load(path / "mirror.npz") as saved:
        mirror, mirror_rgb = saved["xyz"], saved["rgb"]
    if (mirror.shape != (config["mirror_count"], 3) or mirror_rgb.shape != mirror.shape
            or not 0 < len(mirror) <= SIDE_BUDGET):
        raise ValueError(f"Unexpected mirror budget for {name}")
    train, test, pipe, degree = cameras(ctx.info, ctx.renderer)
    if set(train) != set(ctx.names) or set(test) != set(ctx.info["split"]["test"]):
        raise ValueError(f"Unexpected camera split for {name}")
    picks = side_views(test, ctx.frame, ctx.body, config["source_side"])
    if picks != config["evaluation"]:
        raise ValueError(f"Unexpected evaluation cameras for {name}")
    fixed = frozen_model(ctx.info["checkpoint"], degree)
    original_inputs = [images(train[view], fixed, pipe)[1] for view in ctx.names]
    index, _, _ = select_side(pool, original_inputs)
    existing = np.concatenate((ctx.scene["xyz"], pool["xyz"][index]))
    if np.any(cKDTree(existing).query(mirror)[0] < NOVELTY):
        raise ValueError(f"Reflected and observed placements overlap for {name}")
    observed = append_gaussians(fixed, ctx.frame.world(pool["xyz"][index]), ctx.frame.scale,
                                normalized_scale=SIDE_SCALE, opacity=SIDE_OPACITY, rgb=pool["rgb"][index]) if len(index) else fixed
    reflected = append_gaussians(observed, ctx.frame.world(mirror), ctx.frame.scale,
                                 normalized_scale=SIDE_SCALE, opacity=SIDE_OPACITY, rgb=mirror_rgb)
    for key in FIELDS:
        original = getattr(observed, key)
        torch.testing.assert_close(getattr(reflected, key)[:len(original)], original, atol=0, rtol=0)
    case_out = output / name
    case_out.mkdir()
    np.savez_compressed(case_out / "selection.npz", observed_indices=index, observed=pool["xyz"][index],
                        mirror=mirror, mirror_rgb=mirror_rgb)
    render_comparison(ctx, case_out, train, test, pipe, {"observed_side": observed, "mirrored_side": reflected},
                      source_side=config["source_side"])
    with (case_out / "heldout_views.csv").open() as stream:
        rows = {row["arm"]: row for row in csv.DictReader(stream) if row["camera"] == "opposite_side"}
    with (case_out / "input_views.csv").open() as stream:
        input_change = [float(row["covered_rgb_change"]) for row in csv.DictReader(stream)
                        if row["arm"] == "mirrored_side" and row["covered_rgb_change"]]
    before, after = rows["observed_side"], rows["mirrored_side"]
    return dict(evaluation_view=picks["opposite_side"], observed_count=len(index), reflected_count=len(mirror),
                mirror_budget_filled=len(mirror) == SIDE_BUDGET,
                gap_pixels=before["gap_pixels"], alpha_before=before["gap_alpha"], alpha_after=after["gap_alpha"],
                rgb_mae_before=before["gap_rgb_mae"], rgb_mae_after=after["gap_rgb_mae"],
                background_alpha_change=after["background_alpha_change"],
                input_rgb_change=mean(input_change) if input_change else None)


def render(prepared, out):
    _, validation = inputs()
    archive = read(ARCHIVE)
    plan = read(prepared / "preparation.json")
    if plan["status"] != "complete" or plan["objects"] != list(validation):
        raise ValueError("Expected a full audit of the fixed Validation split")
    out.mkdir(parents=True, exist_ok=False)
    summaries = []
    for row in plan["cases"]:
        name = row["object"]
        result = dict(object=name, status=row["status"], reason=row["reason"])
        if row["status"] == "prepared":
            print(f"Rendering {name}", flush=True)
            result.update(render_case(name, validation[name], archive, prepared, out), status="complete")
        summaries.append(result)
    fields = dict.fromkeys(key for row in summaries for key in row)
    save_csv(out / "summary.csv", [dict.fromkeys(fields) | row for row in summaries])
    write(out / "completion.json", dict(status="complete", cases=summaries, audit_count=len(summaries),
                                       completed=sum(row["status"] == "complete" for row in summaries),
                                       locked_test_opened=False))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "render"))
    parser.add_argument("--prepared", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.phase == "prepare":
        prepare(args.output)
    else:
        if args.prepared is None:
            parser.error("The render phase requires --prepared")
        if not torch.cuda.is_available():
            parser.error("Use the GPU terminal to render the admitted cases")
        configure_local_dependencies()
        torch.cuda.set_device(0)
        render(args.prepared, args.output)
