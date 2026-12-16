"""Audit 24/48-view deficit references on a fixed Train-only Toybus pilot."""

from argparse import ArgumentParser
from contextlib import ExitStack
from functools import partial
import gzip
import json
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter

import co3d_e2_oracle_score as base
from co3d_e2_data import DEFICIT, THRESHOLD, frame_from_arrays, target_pool
from co3d_shape_prior_pilot import reference
from co3d_toybus import materialize, read_member
from co3d_visibility_analysis_exp1c import (
    AMBIGUOUS, MODES, UNSEEN, VISIBLE, archive_view, classify, project_depth, reduce_status, stable_mask,
)
from run_bonsai_teacher_comparison import SIFT_FEATURES
from scipy.spatial import cKDTree


np, cv2 = base.np, base.cv2
OUT = base.OUT / "reference_view_audit_24_48"
QUANTILES = (.25, .50, .75)
REGIONS = {"visible": VISIBLE, "unseen": UNSEEN, "ambiguous": AMBIGUOUS}


def view_directions(frames, center, members):
    directions = {}
    for name, data in sorted(frames.items()):
        view = data["viewpoint"]
        if not view or data["image"]["path"] not in members or data["mask"]["path"] not in members:
            continue
        offset = -np.asarray(view["R"]) @ np.asarray(view["T"]) - center
        directions[name] = offset / np.linalg.norm(offset)
    return directions


def nearest_angles(directions, views):
    cosines = np.stack(list(directions.values())) @ np.stack([directions[v] for v in views]).T
    return np.degrees(np.arccos(np.clip(cosines.max(axis=1), -1., 1.)))


def select_pilot(entries, frames, members):
    ranked = []
    for entry in entries:
        name = entry["object"]
        with np.load(base.checked(entry["observation"])) as saved:
            directions = view_directions(frames[name], saved["center"], members)
        angles = nearest_angles(directions, entry["views24"])
        ranked.append((float(np.quantile(angles, .90)), name, entry))
    ranked.sort(key=lambda item: (item[0], item[1]))
    return [(q, ranked[round(q * (len(ranked) - 1))][2]) for q in QUANTILES]


def prepare_nested(stage, entry, frames, directions, members):
    for folder in ("images_4", "masks"):
        (stage / folder).mkdir()
    prepare = partial(materialize, np, members)
    original = entry["views24"]
    prepared = {v: prepare(frames[v], stage, i) for i, v in enumerate(original, 1)}
    pending = [v for v in directions if v not in prepared]
    sift = cv2.SIFT_create(nfeatures=SIFT_FEATURES)
    rejected = {}
    while len(prepared) < 48 and pending:
        best = min(pending, key=lambda v: (max(directions[v] @ directions[k] for k in prepared), v))
        pending.remove(best)
        try:
            record = prepare(frames[best], stage, len(prepared) + 1)
        except ValueError as error:
            if str(error).startswith("Too little visible foreground:"):
                rejected[best] = "foreground_too_small"
            elif str(error) == "Principal point is outside the image":
                rejected[best] = "principal_point_outside"
            else:
                raise
            continue
        gray = cv2.imread(str(stage / "images_4" / best), cv2.IMREAD_GRAYSCALE)
        _, descriptors = sift.detectAndCompute(gray, None)
        if descriptors is None or len(descriptors) < 2:
            rejected[best] = "too_few_sift_features"
            continue
        prepared[best] = record
    if len(prepared) != 48:
        raise ValueError(f"Insufficient eligible views: {entry['object']}")
    return prepared, rejected


def extract_surface(result, cameras, masks, frame):
    points, _, tracks, _ = result
    keep = np.ones(len(points), dtype=bool)
    for i, (camera, mask) in enumerate(zip(cameras, masks, strict=True)):
        selected = (tracks[:, (0, 2)] == i).any(axis=1)
        uv, _, inside = camera.project(points[selected])
        if not inside.all():
            raise ValueError("Triangulated match is outside a source view")
        u, v = np.floor(uv).astype(int).T
        keep[selected] &= mask[v, u]
    return frame.canonical(points[keep]).astype(np.float32)


def depth_visibility(points, depths, scale):
    statuses = []
    for camera, depth, stable in depths:
        z, measured, confidence, outside = project_depth(np, points, camera, depth, stable)
        statuses.append(classify(np, z, measured, confidence, outside, scale, MODES["primary"]))
    return reduce_status(np, np.stack(statuses))


def audit_one(out, entry, frames, seq, members):
    obj = entry["object"]
    with np.load(base.checked(entry["observation"])) as obs:
        known, original_world, seen = obs["xyz"], obs["world"], obs["seen"]
        frame = frame_from_arrays(obs)
    directions = view_directions(frames, frame.center, members)
    with TemporaryDirectory(prefix="toybus_ref48_") as tmp:
        stage = Path(tmp)
        prepared, rejected = prepare_nested(stage, entry, frames, directions, members)
        views = list(prepared)
        cameras = [item[3] for item in prepared.values()]
        masks = [item[4] for item in prepared.values()]
        depths, depth_rows = [], []
        for i, view in enumerate(entry["views"]):
            camera = prepared[view][3]
            _, fg, depth, info = archive_view(np, cv2, members, frames[view], camera,
                                              stage / "images_4" / view, stage / "masks" / view)
            if depth is None:
                depth = np.zeros_like(fg, dtype=np.float32)
            stable = stable_mask(np, cv2, depth, fg, frame.scale)
            z, measured, valid, _ = project_depth(np, original_world[seen[:, i]], camera, depth, stable)
            error = abs(z[valid] - measured[valid]) / frame.scale
            depth_rows.append(dict(object=obj, view=view, status=info["status"], stable_pixels=int(stable.sum()),
                                   matched_sfm=int(valid.sum()), within_0_08=float((error <= .08).mean()) if len(error) else None))
            depths.append((camera, depth, stable))
        probe = reference(np, members, seq, stage, entry["views24"], dict(zip(views, cameras, strict=True)),
                          np.random.default_rng(130))
        print(f"{obj}: planned 48 nested views, matching camera pairs", flush=True)
        results = base.triangulate_training_images(np, cv2, views, cameras, data=stage,
                                                  view_subsets={24: range(24), 48: range(48)})
        clouds = {size: extract_surface(result, cameras, masks, frame) for size, result in results.items()}

    pools = {size: target_pool(cloud, known) for size, cloud in clouds.items()}
    if any(not len(pool) for pool in pools.values()):
        raise ValueError(f"Empty deficit target: {obj}")
    with np.load(base.checked(entry["target"])) as saved:
        archived = saved["target"]
    labels = {size: depth_visibility(frame.world(pool), depths, frame.scale) for size, pool in pools.items()}
    probe_xyz = frame.canonical(probe)
    use = cKDTree(known).query(probe_xyz)[0] >= DEFICIT
    probe_xyz, probe = probe_xyz[use], probe[use]
    probe_labels = depth_visibility(probe, depths, frame.scale)
    covered = {size: cKDTree(pool).query(probe_xyz)[0] <= THRESHOLD for size, pool in pools.items()}
    new = cKDTree(pools[24]).query(pools[48])[0] > THRESHOLD
    rows = []
    for region, code in REGIONS.items():
        use = probe_labels == code
        rows.append(dict(object=obj, region=region, target24=int((labels[24] == code).sum()),
                         target48=int((labels[48] == code).sum()), new48=int((new & (labels[48] == code)).sum()),
                         probe_count=int(use.sum()), covered24=int((use & covered[24]).sum()),
                         covered48=int((use & covered[48]).sum()),
                         gained=int((use & covered[48] & ~covered[24]).sum()),
                         lost=int((use & covered[24] & ~covered[48]).sum())))
    np.savez_compressed(out / f"{obj}.npz", sfm24=clouds[24], sfm48=clouds[48], target24=pools[24],
                        target48=pools[48], labels24=labels[24], labels48=labels[48], new48=new,
                        probe=probe_xyz, probe_labels=probe_labels, covered24=covered[24], covered48=covered[48])
    report = dict(object=obj, sfm24=len(clouds[24]), sfm48=len(clouds[48]), target24=len(pools[24]),
                  target48=len(pools[48]), new48=int(new.sum()), archived24=len(archived),
                  archived24_exact=bool(np.array_equal(archived, pools[24])),
                  nearest_angle_p90_24=float(np.quantile(nearest_angles(directions, views[:24]), .90)),
                  nearest_angle_p90_48=float(np.quantile(nearest_angles(directions, views), .90)))
    base.write_json(out / f"{obj}.json", {**report, "views24": views[:24], "views48": views,
                                         "rejected_frames": rejected})
    return report, rows, depth_rows


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    out = parser.parse_args().output.resolve()
    cv2.setNumThreads(1)
    started = perf_counter()
    manifest_path = base.OUT / "manifest.json"
    entries = [entry for entry in base.read(manifest_path)["objects"] if entry["split"] == "train"]
    if len(entries) != 95:
        raise ValueError("Unexpected fixed Train split")
    out.mkdir(parents=True, exist_ok=False)
    with ExitStack() as stack:
        members = base.open_parts(stack)
        frames = base.archive_metadata(members, {entry["object"] for entry in entries})
        pilot = select_pilot(entries, frames, members)
        selected = {entry["object"] for _, entry in pilot}
        seqs = {row["sequence_name"]: row for row in json.loads(gzip.decompress(read_member(
            members, "toybus/sequence_annotations.jgz"))) if row["sequence_name"] in selected}
        base.write_json(out / "config.json", dict(split="train", objects=[entry["object"] for _, entry in pilot],
            selection_quantiles=list(QUANTILES), manifest=base.file_record(manifest_path),
            runner=base.file_record(Path(__file__).resolve()), cv2=cv2.__version__, numpy=np.__version__,
            deficit_threshold=DEFICIT, coverage_threshold=THRESHOLD, visibility_thresholds=list(MODES["primary"]),
            depth_convention="archived MVS axial depth; unknown depth retained as ambiguous",
            probe="common CO3D PLY foreground-filtered with existing 24 views, deficit only"))
        summary, regions, depths = [], [], []
        for _, entry in pilot:
            obj = entry["object"]
            stats, region_rows, depth_rows = audit_one(out, entry, frames[obj], seqs[obj], members)
            summary.append(stats)
            regions.extend(region_rows)
            depths.extend(depth_rows)
            print(f"{obj}: {stats['target24']} -> {stats['target48']} deficit targets", flush=True)
    base.csv_rows(out / "objects.csv", summary)
    base.csv_rows(out / "visibility.csv", regions)
    base.csv_rows(out / "depth_audit.csv", depths)
    base.write_json(out / "completion.json", {"status": "complete", "objects": len(summary),
                                              "mean_new48": mean(row["new48"] for row in summary),
                                              "seconds": perf_counter() - started})


if __name__ == "__main__":
    main()
