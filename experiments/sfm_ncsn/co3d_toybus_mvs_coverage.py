"""Measure 6-view plane-sweep MVS coverage on the fixed Toybus audit objects."""
from argparse import ArgumentParser
import csv
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from co3d_e2_data import (
    DEFICIT, K, NOVELTY, ROOT, THRESHOLD, cameras_from_arrays, checked, frame_from_arrays, read,
)
from final_validation import write_json

OBJECTS = {
    "416_57423_111044": (0, 78),
    "121_14149_27577": (1, 1488),
    "606_94821_190480": (15, 621),
}
SOURCE = ROOT / "runs/co3dv2_toybus_e2_oracle_score"
SIZE = (320, 240)
PLANES = 160
PATCH = (7, 7)
DEPTH_TOLERANCE = 0.03  # Canonical distance in camera depth.
REPROJECTION_TOLERANCE = 2.0  # Pixels at SIZE.


def calibration(camera):
    # The repository's continuous pixel coordinates use i+0.5 for array index i.
    return np.array([[camera.focal[0], 0, camera.principal_point[0] - .5],
                     [0, camera.focal[1], camera.principal_point[1] - .5],
                     [0, 0, 1]])


def backproject(camera, pixels, depths):
    xy = (pixels - camera.principal_point) / camera.focal
    local = np.column_stack((xy * depths[:, None], depths))
    return (local - camera.translation) @ camera.rotation


def box_mean(image):
    return cv2.boxFilter(image, -1, PATCH, borderType=cv2.BORDER_CONSTANT)


def sweep_depth(index, images, masks, cameras, known, scale):
    camera = cameras[index]
    relative_depth = camera.project(known)[1]
    lo, hi = np.quantile(relative_depth[relative_depth > 0], [.02, .98])
    near, far = max(lo - .2 * scale, .05 * scale), hi + .2 * scale
    depths = 1 / np.linspace(1 / near, 1 / far, PLANES)
    target, target_mask = images[index], masks[index]
    target_mean = box_mean(target)
    target_var = box_mean(target**2) - target_mean**2
    target_valid = (box_mean(target_mask) > .999) & (target_var > 1e-6)
    inverse_k = np.linalg.inv(calibration(camera))
    source_views = []
    for source_index, source in enumerate(cameras):
        if index == source_index:
            continue
        relative_rotation = source.rotation @ camera.rotation.T
        shift = source.translation - relative_rotation @ camera.translation
        source_k = calibration(source)
        base = source_k @ relative_rotation @ inverse_k
        offset = np.outer(source_k @ shift, inverse_k[2])
        source_views.append((base, offset, images[source_index], masks[source_index]))

    best_cost = np.full(target.shape, np.inf, dtype=np.float32)
    best_depth = np.zeros(target.shape, dtype=np.float32)
    warp_flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    for depth in depths:
        best = np.full(target.shape, np.inf, dtype=np.float32)
        second = best.copy()
        for base, offset, image, mask in source_views:
            homography = base + offset / depth
            warped = cv2.warpPerspective(image, homography, SIZE, flags=warp_flags)
            valid = cv2.warpPerspective(mask, homography, SIZE, flags=warp_flags)
            source_mean = box_mean(warped)
            source_var = box_mean(warped**2) - source_mean**2
            cov = box_mean(target * warped) - target_mean * source_mean
            score = cov / np.sqrt(np.maximum(target_var * source_var, 1e-12))
            cost = np.where(target_valid & (box_mean(valid) > .999) & (source_var > 1e-6),
                            1 - np.clip(score, -1, 1), np.inf)
            second = np.minimum(second, np.maximum(best, cost))
            best = np.minimum(best, cost)
        mean_cost = (best + second) / 2
        better = mean_cost < best_cost
        best_cost[better] = mean_cost[better]
        best_depth[better] = depth
    return best_depth, (float(near), float(far))


def depth_support(points, source, pixels, cameras, depths, scale):
    confirmed = np.zeros((len(points), len(cameras)), dtype=bool)
    depth_error_sum = np.zeros(len(points))
    for i, camera in enumerate(cameras):
        if camera is source:
            continue
        uv, z, inside = camera.project(points)
        ids = np.flatnonzero(inside)
        u, v = np.floor(uv[ids]).astype(int).T
        measured = depths[i][v, u]
        error = np.abs(z[ids] - measured) / scale
        valid = (measured > 0) & (error <= DEPTH_TOLERANCE)
        ids = ids[valid]
        centers = np.column_stack((u[valid], v[valid])) + .5
        back = backproject(camera, centers, measured[valid])
        reprojected, _, in_source = source.project(back)
        agreed = in_source & (
            np.linalg.norm(reprojected - pixels[ids], axis=1) <= REPROJECTION_TOLERANCE
        )
        confirmed[ids[agreed], i] = True
        depth_error_sum[ids[agreed]] += error[valid][agreed]
    return confirmed, depth_error_sum


def depth_agreement(points, source, pixels, cameras, depths, scale):
    confirmed, depth_error_sum = depth_support(points, source, pixels, cameras, depths, scale)
    votes = confirmed.sum(axis=1, dtype=np.uint8)
    return votes, np.divide(depth_error_sum, votes, out=np.full(len(points), np.inf), where=votes > 0)


def load_priority(directory, names, input_dir, masks):
    if directory is None:
        return None
    priorities = []
    for name, foreground in zip(names, masks, strict=True):
        render = cv2.imread(str(directory / "rgb" / name), cv2.IMREAD_GRAYSCALE)
        truth = cv2.imread(str(input_dir / "images_4" / name), cv2.IMREAD_GRAYSCALE)
        alpha = np.load(directory / "alpha" / Path(name).with_suffix(".npy"))
        if render is None or truth is None or render.shape != truth.shape or alpha.shape != truth.shape:
            raise ValueError(f"Expected aligned Voxel input-view RGB and alpha for {name}")
        if not np.isfinite(alpha).all() or alpha.min() < 0 or alpha.max() > 1:
            raise ValueError(f"Expected alpha in [0, 1] for {name}")
        size = (truth.shape[1], truth.shape[0])
        foreground = cv2.resize(foreground, size, interpolation=cv2.INTER_NEAREST) > 0
        dark_gap = (truth.astype(np.float32) - render) / 255
        priority = np.where(foreground & (alpha < .5), np.maximum(dark_gap, 0) * (1 - alpha), 0)
        priorities.append(cv2.resize(priority, SIZE, interpolation=cv2.INTER_AREA))
    return priorities


def input_depth_maps(scene, input_dir):
    names = scene["views"].tolist()
    frame = frame_from_arrays(scene)
    cameras = []
    for camera in cameras_from_arrays(scene):
        ratio = np.array(SIZE) / [camera.width, camera.height]
        cameras.append(replace(camera, focal=camera.focal * ratio,
                               principal_point=camera.principal_point * ratio,
                               width=SIZE[0], height=SIZE[1]))
    images, masks = [], []
    for name, mask, camera in zip(names, scene["masks"], cameras_from_arrays(scene), strict=True):
        image = cv2.imread(str(input_dir / "images_4" / name), cv2.IMREAD_GRAYSCALE)
        if image is None or image.shape != mask.shape or image.shape != (camera.height, camera.width):
            raise ValueError(f"Image, mask and calibration disagree for {name}")
        images.append(cv2.resize(image.astype(np.float32) / 255, SIZE, interpolation=cv2.INTER_AREA))
        masks.append(cv2.resize(mask.astype(np.float32), SIZE, interpolation=cv2.INTER_NEAREST))
    maps, bounds = [], []
    for i in range(len(cameras)):
        depth, interval = sweep_depth(i, images, masks, cameras, scene["world"], frame.scale)
        maps.append(depth)
        bounds.append(interval)
        print(f"{names[i]}: {np.count_nonzero(depth)} depth candidates", flush=True)
    return cameras, masks, maps, bounds


def run(out, input_render, object_id):
    config = read(SOURCE / "coverage_ablation_render/config.json")
    manifest = read(checked(config["archived"]["manifest"]))
    entry = next(row for row in manifest["objects"] if row["object"] == object_id)
    info = config["render_inputs"][object_id]
    with np.load(checked(entry["observation"])) as data:
        scene = dict(data)
    names = scene["views"].tolist()
    if names != info["split"]["train"] or names != entry["views"] or len(set(names)) != 6:
        raise ValueError("Expected the six fixed input views")
    with np.load(checked(config["archived"]["proposals"][object_id])) as data:
        voxel = data["voxel"]
    if voxel.shape != (K, 3):
        raise ValueError("Expected the frozen 128 Voxel points")
    frame = frame_from_arrays(scene)
    input_dir = ROOT / info["data"]
    cameras, masks, maps, bounds = input_depth_maps(scene, input_dir)
    priorities = load_priority(input_render, names, input_dir, masks)

    candidates, supports, errors, scores, sources = [], [], [], [], []
    for i, (depth, camera) in enumerate(zip(maps, cameras, strict=True)):
        v, u = np.nonzero(depth)
        pixels = np.column_stack((u, v)) + .5
        points = backproject(camera, pixels, depth[v, u])
        votes, error = depth_agreement(points, camera, pixels, cameras, maps, frame.scale)
        candidates.append(frame.canonical(points))
        supports.append(votes)
        errors.append(error)
        scores.append(priorities[i][v, u] if priorities is not None else np.zeros(len(v)))
        sources.append(np.full(len(v), i))
    xyz, votes, errors, priority, source_id = map(np.concatenate, (candidates, supports, errors, scores, sources))
    if len(xyz) == 0 or not np.isfinite(xyz).all() or len(np.unique(source_id)) != 6:
        raise ValueError("Expected finite depth candidates from all six views")
    known = scene["xyz"]
    scene_distance = cKDTree(np.concatenate((known, voxel))).query(xyz)[0]
    eligible = np.flatnonzero((votes >= 2) & (scene_distance >= NOVELTY))
    order = eligible[np.lexsort((eligible, errors[eligible], -votes[eligible].astype(int), -priority[eligible]))]
    tree = cKDTree(xyz)
    suppressed = np.zeros(len(xyz), dtype=bool)
    spaced = []
    for i in order:
        if not suppressed[i]:
            spaced.append(i)
            suppressed[tree.query_ball_point(xyz[i], NOVELTY)] = True
    spaced = np.asarray(spaced, dtype=int)
    stages = {
        "voxel128": np.empty(0, dtype=int),
        "all_six_view_depth_candidates": np.arange(len(xyz)),
        "depth_consistent_two_views": np.flatnonzero(votes >= 1),
        "depth_consistent_three_views": np.flatnonzero(votes >= 2),
        "away_from_sfm_and_voxel": eligible,
        "mutual_spacing": spaced,
        "selected_up_to_128": spaced[:K],
    }

    # Freeze all candidate positions and stage memberships before opening the scoring reference.
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out / "candidates.npz", voxel=voxel, mvs=xyz, votes=votes, depth_error=errors,
                        priority=priority, source_view=source_id, **stages)
    with np.load(checked(entry["target"])) as ref:
        target = ref["target"]
    deficit = target[cKDTree(known).query(target)[0] >= DEFICIT]
    base_hit = cKDTree(np.concatenate((known, voxel))).query(deficit)[0] <= THRESHOLD
    if (int(base_hit.sum()), len(deficit)) != OBJECTS[object_id]:
        raise ValueError(f"Voxel audit diverged from archived coverage: {base_hit.sum()}/{len(deficit)}")

    rows, hit_masks = [], {}
    for stage, ids in stages.items():
        hit = cKDTree(np.concatenate((known, voxel, xyz[ids]))).query(deficit)[0] <= THRESHOLD
        hit_masks[stage] = hit
        rows.append(dict(stage=stage, additional_points=len(ids), covered=int(hit.sum()),
                         total=len(deficit), coverage=float(hit.mean())))
    np.savez_compressed(out / "reference_hits.npz", deficit=deficit, **hit_masks)
    with (out / "coverage.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(out / "config.json", dict(object=object_id, views=names, size=SIZE, planes=PLANES, patch=PATCH,
                                        camera_depth_intervals=bounds, depth_tolerance=DEPTH_TOLERANCE,
                                        reprojection_tolerance=REPROJECTION_TOLERANCE, deficit=DEFICIT,
                                        spacing=NOVELTY, coverage_radius=THRESHOLD, budget=K,
                                        input_render_priority=input_render is not None))
    print((out / "coverage.csv").read_text(), end="")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--object", choices=tuple(OBJECTS), default=next(iter(OBJECTS)))
    parser.add_argument("--input-render", type=Path, help="Archived Voxel input views with rgb/ PNG and alpha/ NPY files")
    args = parser.parse_args()
    cv2.setNumThreads(2)
    run(args.output, args.input_render, args.object)
