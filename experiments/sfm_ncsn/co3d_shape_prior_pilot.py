"""CPU toybus pilot for adding surface points from a category shape prior."""

from argparse import ArgumentParser
from contextlib import ExitStack
import csv
import gzip
from io import BytesIO
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

from co3d_toybus import (
    OUTPUT as TRANSFER, ROOT, SIZE, configure_local_dependencies, open_parts,
    read_member, select_frames, sift_points, write_json,
)
from final_transfer import frame_from_input
from final_validation import file_record

VIEWS = 6
MIN_SFM = 32
COUNT = 128
PROPOSALS = 8192
REFERENCE_POINTS = 12_288
GRID = 48
SPACING = .045
THRESHOLD = .08
SEEDS = (0, 1, 2)


def load_object(record):
    from scene.colmap_loader import read_extrinsics_text, read_intrinsics_text
    from ncsn.geometry import PinholeCamera

    folder = TRANSFER / "objects" / record["instance"]
    sparse = folder / "scene/sparse/0"
    intrinsics = read_intrinsics_text(sparse / "cameras.txt")
    poses = {r.name: r for r in read_extrinsics_text(sparse / "images.txt").values()}
    names = sorted(record["training"])
    cameras = {name: PinholeCamera.from_colmap(intrinsics[poses[name].camera_id], poses[name], SIZE)
               for name in names}
    return folder / "data", names, cameras


def load_mask(path):
    from PIL import Image
    import numpy as np

    with Image.open(path) as image:
        return np.asarray(image) >= 128


def choose_inputs(np, data, names, cameras):
    # Try fixed clips in chronological order at these offsets. Choice is made using
    # pose directions and accepted input tracks only, before loading reference data.
    attempts = []
    for offset in (0, 1, 2, 3):
        start = offset * len(names) // 4
        for window in (14, 19):
            clip = names[start:start + window]
            if len(clip) < 12:
                continue
            inputs = select_frames(clip, VIEWS)
            views = [cameras[name] for name in inputs]
            forward = np.stack([cam.rotation[2] for cam in views])
            degrees = float(np.rad2deg(np.arccos(np.clip(forward @ forward.T, -1, 1))).max())
            if not 12 <= degrees <= 115:
                attempts.append({"inputs": inputs, "angular_span_deg": degrees, "status": "camera span"})
                continue
            masks = [load_mask(data / "masks" / name) for name in inputs]
            xyz, rgb, _, observations, *_ = sift_points(np, inputs, views, data=data)
            good = np.ones(len(xyz), dtype=bool)
            for i, (view, mask) in enumerate(zip(views, masks)):
                subset = (observations[:, (0, 2)] == i).any(axis=1)
                uv, _, valid = view.project(xyz[subset])
                if not valid.all():
                    raise ValueError("SIFT observation outside its matched camera")
                u, v = np.floor(uv).astype(int).T
                good[subset] &= mask[v, u]
            xyz, rgb = xyz[good], rgb[good]
            attempts.append({"inputs": inputs, "angular_span_deg": degrees, "foreground_sfm": len(xyz)})
            if len(xyz) >= MIN_SFM:
                return (xyz, rgb, views, masks, inputs, attempts), attempts
    return None, attempts


def depth_buffer(np, camera, xyz, radius):
    from scipy.ndimage import minimum_filter

    pix, depth, valid = camera.project(xyz)
    u, v = np.floor(pix[valid]).astype(int).T
    buffer = np.full((camera.height, camera.width), np.inf)
    np.minimum.at(buffer, (v, u), depth[valid])
    return minimum_filter(buffer, size=2 * radius + 1)


def reference(np, members, seq, data, names, cameras, rng):
    from plyfile import PlyData

    path = seq["point_cloud"]["path"]
    vertices = PlyData.read(BytesIO(read_member(members, path)))["vertex"].data
    points = np.column_stack([vertices[k] for k in "xyz"])
    points = points[np.isfinite(points).all(axis=1)]
    projections = select_frames(names, 12)
    # Use the extra source/reference camera masks only for cleaning the dense
    # reference. This function is never called with a target before proposals exist.
    pool = points[rng.choice(len(points), min(48_000, len(points)), replace=False)]
    votes = np.zeros(len(pool), dtype=np.int16)
    seen = np.zeros_like(votes)
    for name in projections:
        mask = load_mask(data / "masks" / name)
        xy, _, valid = cameras[name].project(pool)
        u, v = np.floor(xy[valid]).astype(int).T
        seen[valid] += 1
        votes[valid] += mask[v, u]
    kept = pool[(seen >= 2) & (votes >= .90 * seen)]
    if len(kept) < 1024:
        raise ValueError(f"Insufficient foreground reference points for {path}: {len(kept)}")
    # Stable per-voxel deduplication reduces photogrammetry sampling-density bias.
    scale = np.linalg.norm(np.quantile(kept, .95, axis=0) - np.quantile(kept, .05, axis=0))
    _, ids = np.unique(np.floor(kept / (scale / 160)).astype(np.int64), axis=0, return_index=True)
    if len(ids) > REFERENCE_POINTS:
        ids = rng.choice(ids, REFERENCE_POINTS, replace=False)
    return kept[ids]


def geometric_support(np, world, observed, cameras, masks, scale):
    from scipy.ndimage import maximum_filter

    valid = np.ones(len(world), dtype=bool)
    for camera, mask in zip(cameras, masks):
        pix, z, in_frame = camera.project(world)
        u, v = np.floor(pix[in_frame]).astype(int).T
        silhouette = maximum_filter(mask, size=5)
        sparse_depth = depth_buffer(np, camera, observed, radius=2)[v, u]
        valid[in_frame] &= silhouette[v, u] & (z[in_frame] >= np.where(
            np.isfinite(sparse_depth), sparse_depth - THRESHOLD * scale, -np.inf))
    return valid


def align_template(np, cloud, observed):
    from scipy.spatial import cKDTree

    # Template selection uses one-sided observed-to-template distance. A small
    # bounded translation allows for differences in the sparse point centroid.
    tree = cKDTree(cloud)
    shift = np.zeros(3)
    for _ in range(6):
        _, nearest = tree.query(observed - shift)
        target_shift = np.median(observed - cloud[nearest], axis=0)
        shift = np.clip(target_shift, -.25, .25)
    cost = float(np.median(tree.query(observed - shift)[0]))
    return cost, shift


def select_points(np, candidates, observed, frame, box, cameras, masks, depth):
    from itertools import product
    from scipy.ndimage import maximum_filter
    from scipy.spatial import cKDTree

    lo, hi = box
    feasible = ((candidates >= lo) & (candidates <= hi)).all(axis=1)
    feasible &= depth.query(candidates)[0] >= SPACING
    possible = candidates[feasible]
    valid = geometric_support(np, frame.world(possible), observed, cameras, masks, frame.scale)
    possible = possible[valid]
    cells = {}
    selected = []
    offsets = list(product((-1, 0, 1), repeat=3))
    for point in possible:
        cell = tuple(np.floor(point / SPACING).astype(int))
        if any(np.linalg.norm(point - prior) < SPACING for offset in offsets
               for prior in cells.get(tuple(a+b for a, b in zip(cell, offset)), ())):
            continue
        cells.setdefault(cell, []).append(point)
        selected.append(point)
        if len(selected) == COUNT:
            break
    return np.asarray(selected).reshape(-1, 3), len(possible)


def propose(np, observed, frame, cameras, masks, templates, rng):
    from scipy.ndimage import gaussian_filter
    from scipy.spatial import cKDTree

    known = frame.canonical(observed)
    lo, hi = np.quantile(known, (.02, .98), axis=0)
    margin = .50 * np.maximum(hi - lo, .50)
    lo, hi = lo - margin, hi + margin
    grid = np.zeros((GRID,) * 3)
    ranked = []
    for name, cloud in templates.items():
        cost, shift = align_template(np, cloud, known)
        ranked.append((cost, name, shift))
        indexed = np.floor((cloud-lo) / (hi-lo) * GRID).astype(int)
        inside = indexed[((indexed >= 0) & (indexed < GRID)).all(axis=1)]
        if len(inside):
            np.add.at(grid, tuple(inside.T), 1 / len(cloud))
    cost, name, shift = min(ranked, key=lambda x: (x[0], x[1]))
    density = gaussian_filter(grid, .8).ravel()
    if density.sum() <= 0:
        raise ValueError("No prior surface inside the common input-only bounds")
    cells = rng.choice(len(density), PROPOSALS, p=density / density.sum())
    voxel = lo + (np.stack(np.unravel_index(cells, grid.shape), axis=-1)
                  + rng.random((PROPOSALS, 3))) / GRID * (hi-lo)
    template = templates[name]
    hypotheses = {
        "R": rng.uniform(lo, hi, (PROPOSALS, 3)),
        "V": voxel,
        "T": template[rng.integers(len(template), size=PROPOSALS)] + shift
             + rng.normal(0., .012, (PROPOSALS, 3)),
    }
    result = {}
    accepted = {}
    distance = cKDTree(known)
    for label, candidates in hypotheses.items():
        result[label], accepted[label] = select_points(
            np, candidates, observed, frame, (lo, hi), cameras, masks, distance)
    return result, {"geometrically_eligible": accepted, "template": name, "template_cost": cost,
                    "template_translation": shift.tolist(), "bounds": [lo.tolist(), hi.tolist()]}


def reference_visibility(np, points, cameras, scale):
    visible = np.zeros(len(points), dtype=bool)
    uncertain = np.zeros_like(visible)
    for camera in cameras:
        xy, z, in_frame = camera.project(points)
        u, v = np.floor(xy[in_frame]).astype(int).T
        front = depth_buffer(np, camera, points, radius=2)[v, u]
        residual = z[in_frame] - front
        visible[in_frame] |= np.abs(residual) <= THRESHOLD * scale
        uncertain[in_frame] |= ~np.isfinite(front) | (residual < -THRESHOLD * scale)
    return visible, ~visible & ~uncertain, ~visible & uncertain


def metrics(np, surface, observed, additional, missing):
    from scipy.spatial import cKDTree

    all_points = np.concatenate((observed, additional))
    surface_tree = cKDTree(surface)
    accuracy = surface_tree.query(all_points)[0]
    coverage = cKDTree(all_points).query(surface)[0]
    precision = float((accuracy <= THRESHOLD).mean())
    recall = float((coverage <= THRESHOLD).mean())
    return {"chamfer_l1": float(accuracy.mean() + coverage.mean()),
            "precision": precision, "recall": recall,
            "f_score": 2 * precision * recall / max(precision + recall, np.finfo(float).eps),
            "unseen_recall": float((coverage[missing] <= THRESHOLD).mean()) if missing.any() else None,
            "added_precision": float((surface_tree.query(additional)[0] <= THRESHOLD).mean())
            if len(additional) else None}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    np = configure_local_dependencies()
    import cv2

    cv2.setNumThreads(1)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    archive_manifest = TRANSFER / "config.json"
    split = json.loads(archive_manifest.read_text())["objects"]
    fit_names = {row["instance"] for row in split["train"]}
    validation_names = {row["instance"] for row in split["validation"]}
    test_names = {row["instance"] for row in split["test"]}
    if fit_names & validation_names or (fit_names | validation_names) & test_names:
        raise ValueError("Object split overlap")
    manifest = {"views": VIEWS, "min_sfm": MIN_SFM, "count": COUNT, "proposals": PROPOSALS,
                "grid": GRID, "spacing": SPACING, "threshold": THRESHOLD, "seeds": list(SEEDS),
                "source_manifest": file_record(archive_manifest), "code": file_record(Path(__file__).resolve()),
                "reserved_test": sorted(test_names), "source": {}, "validation": {}}
    rows = []
    templates = {}
    with ExitStack() as stack:
        members = open_parts(stack)
        sequences = json.loads(gzip.decompress(read_member(members, "toybus/sequence_annotations.jgz")))
        by_name = {row["sequence_name"]: row for row in sequences}
        chosen = []
        for split_name in ("train", "validation"):
            out_key = "source" if split_name == "train" else "validation"
            for row in split[split_name]:
                name = row["instance"]
                data, all_names, cameras = load_object(row)
                selected, attempts = choose_inputs(np, data, all_names, cameras)
                entry = manifest[out_key][name] = {"input_attempts": attempts}
                if selected is None:
                    entry["status"] = "No six-view clip passed input quality"
                    print(out_key, name, entry["status"], flush=True)
                    continue
                observed, _, views, masks, inputs, _ = selected
                frame = frame_from_input(np, observed, views)
                entry.update(input=inputs, heldout=sorted(set(all_names)-set(inputs)),
                             points=len(observed), frame=frame.config())
                if split_name == "train":
                    ref = reference(np, members, by_name[name], data, all_names, cameras,
                                    np.random.default_rng(121))
                    source = frame.canonical(ref)
                    templates[name] = source[np.random.default_rng(122).permutation(len(ref))[:4096]]
                    entry["reference_points"] = len(ref)
                else:
                    chosen.append((name, data, all_names, cameras, selected, frame))
                entry["status"] = "selected"
                print(out_key, name, len(observed), flush=True)
                if len(chosen) == 3:
                    break
        write_json(output / "config.json", manifest)
        if len(templates) < 3 or len(chosen) != 3:
            raise ValueError(f"Insufficient eligible inputs: {len(templates)} source, {len(chosen)} validation")
        for name, data, all_names, cameras, selected, frame in chosen:
            observed, colors, views, masks, _, _ = selected
            target = output / name
            target.mkdir()
            candidates = {}
            source_ids = {}
            np.savez_compressed(target / "observed.npz", xyz=observed, rgb=colors)
            for seed in SEEDS:
                candidates[seed], source_ids[seed] = propose(
                    np, observed, frame, views, masks, templates, np.random.default_rng(seed))
                np.savez_compressed(target / f"seed_{seed}_proposals.npz",
                                    **{k: frame.world(v) for k, v in candidates[seed].items()})
            write_json(target / "selection.json", source_ids)

            # Target reference is first opened here, after all candidate files exist.
            ref = reference(np, members, by_name[name], data, all_names, cameras, np.random.default_rng(130))
            visible, missing, ambiguous = reference_visibility(np, ref, views, frame.scale)
            np.savez_compressed(target / "evaluation_reference.npz", xyz=ref,
                                visible=visible, unseen=missing, ambiguous=ambiguous)
            canonical = frame.canonical(observed)
            surface = frame.canonical(ref)
            for seed, group in candidates.items():
                fixed = all(len(v) == COUNT for v in group.values())
                for label, xyz in {"A": np.empty((0, 3)), **group}.items():
                    rows.append({"object": name, "seed": seed, "arm": label, "added": len(xyz),
                                 "equal_budget": fixed, "reference": len(ref), "reference_unseen": int(missing.sum()),
                                 "reference_ambiguous": int(ambiguous.sum()),
                                 **metrics(np, surface, canonical, xyz, missing)})
            print("scored", name, "reference/unseen", len(ref), int(missing.sum()), flush=True)
    with (output / "per_seed.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    diffs = {}
    by_key = {(r["object"], r["seed"], r["arm"]): r for r in rows}
    for name, *_ in chosen:
        diffs[name] = {}
        for method in ("V", "T"):
            pairs = [(by_key[name, s, method], by_key[name, s, "R"]) for s in SEEDS]
            if not all(a["equal_budget"] and a["reference_unseen"] >= 64 for a, b in pairs):
                continue
            diffs[name][method] = {metric: mean(a[metric] - b[metric] for a, b in pairs)
                                   for metric in ("unseen_recall", "added_precision", "f_score")}
    gate = {mode: sum(mode in record and record[mode]["unseen_recall"] > 0
                      and record[mode]["added_precision"] >= 0 for record in diffs.values()) >= 2
            for mode in ("V", "T")}
    summary = {"deltas_vs_random": diffs, "geometry_gate": gate, "wall_seconds": perf_counter() - start}
    write_json(output / "results.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
