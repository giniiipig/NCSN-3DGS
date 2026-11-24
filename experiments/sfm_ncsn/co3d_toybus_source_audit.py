"""Count eligible additional Toybus sources using the fixed six-view protocol."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import gzip
import json
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from co3d_shape_followup import triangulate
from co3d_shape_prior_pilot import reference
from co3d_toybus import (
    FRAMES_PER_TEACHER, OUTPUT as TRANSFER, ROOT, SIZE, calibrated_camera,
    configure_local_dependencies, materialize, open_parts, read_member, select_frames,
)
from final_transfer import frame_from_input
from final_validation import file_record, write_json
from final_validation_report import write_table

STATE = {}
FIT = ROOT / "runs/co3dv2_toybus_score_continuation/cpu/training.json"


def annotations(members, path):
    return json.loads(gzip.decompress(read_member(members, path)))


def assess(np, seq, frames, name):
    import cv2
    from ncsn.geometry import PinholeCamera

    members = STATE["members"]
    row = {"sequence": name, "status": "", "detail": "", "registered_frames": len(frames),
           "attempted_clips": 0, "sfm_points": None, "angular_span_deg": None,
           "reference_points": None, "horizontal_capture_span_deg": None,
           "reference_extent_ratio": None, "input_views": ""}
    if len(frames) < 16:
        return dict(row, status="too_few_registered_frames")
    path = (seq.get("point_cloud") or {}).get("path")
    if path not in members:
        return dict(row, status="missing_reference")
    dense = select_frames(frames, min(FRAMES_PER_TEACHER, len(frames)))
    with TemporaryDirectory(prefix="toybus_check_") as tmp:
        folder = Path(tmp)
        (folder/"images_4").mkdir()
        (folder/"masks").mkdir()
        cameras = {}
        masks = set()
        materialized = {}
        rejected = {}
        points = None
        for offset in range(4):
            start = offset * len(dense) // 4
            for window in (14, 19):
                clip = dense[start:start+window]
                if len(clip) < 12:
                    continue
                chosen = select_frames(clip, 6)
                views = []
                try:
                    for item in chosen:
                        idx = item["frame_number"]
                        if idx in rejected:
                            raise ValueError(rejected[idx])
                        if idx not in materialized:
                            try:
                                filename, _, _, cam, _ = materialize(np, members, item, folder, idx)
                            except (ValueError, AssertionError) as error:
                                rejected[idx] = str(error)
                                raise ValueError(str(error)) from error
                            materialized[idx] = filename
                            cameras[filename] = cam
                            masks.add(filename)
                        views.append(materialized[idx])
                    row["attempted_clips"] += 1
                    xyz, view_cameras = triangulate(np, folder, views, cameras)
                    if xyz is None:
                        continue
                    frame = frame_from_input(np, xyz, view_cameras)
                except (ValueError, RuntimeError) as error:
                    row["detail"] = str(error)
                    continue
                points = xyz
                forward = np.stack([camera.rotation[2] for camera in view_cameras])
                row.update(sfm_points=len(xyz), input_views=" ".join(views),
                           angular_span_deg=float(np.rad2deg(np.arccos(
                               np.clip(forward @ forward.T, -1, 1))).max()))
                break
            if points is not None:
                break
        if points is None:
            return dict(row, status="six_view_sfm_failed")
        dense_names = [f"{f['frame_number']:06d}.png" for f in dense]
        ref_names = select_frames(dense_names, 12)
        by_name = dict(zip(dense_names, dense, strict=True))
        try:
            for filename in ref_names:
                if filename in masks:
                    continue
                item = by_name[filename]
                hw = tuple(item["image"]["size"])
                img = cv2.imdecode(np.frombuffer(read_member(members, item["mask"]["path"]), np.uint8),
                                   cv2.IMREAD_GRAYSCALE)
                if img is None or img.shape != hw:
                    raise ValueError(f"Invalid reference mask for {filename}")
                rot, trans, focal, affine = calibrated_camera(np, item["viewpoint"], hw)
                mask = cv2.warpAffine(img, affine, SIZE, flags=cv2.INTER_NEAREST)
                if (mask >= 128).sum() < 64:
                    raise ValueError(f"Too little reference foreground for {filename}")
                if not cv2.imwrite(str(folder/"masks"/filename), mask):
                    raise OSError(f"Failed writing {filename}")
                cameras[filename] = PinholeCamera(rot, trans, focal, np.asarray(SIZE)/2, *SIZE)
            cloud = reference(np, members, seq, folder, dense_names, cameras, np.random.default_rng(121))
        except (ValueError, AssertionError) as error:
            return dict(row, status="reference_filter_failed", detail=str(error))
        row["reference_points"] = len(cloud)
        if len(cloud) < 4096:
            return dict(row, status="insufficient_reference_points", detail="4096 points required")
        bounds = np.quantile(frame.canonical(cloud), (.05, .95), axis=0)
        extent = bounds[1]-bounds[0]
        centers = np.asarray([cameras[v].center for v in ref_names])
        canonical = frame.canonical(centers)
        angles = np.sort(np.arctan2(canonical[:, 2], canonical[:, 0]))
        max_gap = np.max(np.diff(np.r_[angles, angles[0]+2*np.pi]))
        return dict(row, status="eligible", detail="", reference_extent_ratio=float(extent.min()/extent.max()),
                    horizontal_capture_span_deg=float(360-np.rad2deg(max_gap)))


def worker_init(sequences, by_name):
    import cv2
    cv2.setNumThreads(1)
    stack = ExitStack()
    STATE.update(stack=stack, members=open_parts(stack), sequences=sequences, by_name=by_name)


def run(name):
    import numpy as np
    frames = sorted(STATE["by_name"].get(name, []), key=lambda f: f["frame_number"])
    return assess(np, STATE["sequences"].get(name, {}), frames, name)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    configure_local_dependencies()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    original = set(json.loads(FIT.read_text())["source_sequences"])
    transfer = json.loads((TRANSFER/"config.json").read_text())["objects"]
    dev = {row["instance"] for row in transfer["validation"]}
    with ExitStack() as stack:
        members = open_parts(stack)
        splits = json.loads(read_member(members, "toybus/set_lists/set_lists_fewview_dev.json"))
        train = {row[0] for row in splits["train"]}
        test = {row[0] for key in ("val", "test") for row in splits[key]}
        assert not train & test and original <= train and dev <= train and not original & dev
        remaining = train-original-dev
        data = annotations(members, "toybus/sequence_annotations.jgz")
        sequences = {row["sequence_name"]: row for row in data}
        by_name = defaultdict(list)
        for item in annotations(members, "toybus/frame_annotations.jgz"):
            name = item["sequence_name"]
            if (name in remaining and item.get("viewpoint") and item.get("mask")
                    and all(item[k]["path"] in members for k in ("image", "mask"))):
                by_name[name].append(item)
        signatures = defaultdict(list)
        for name in train | test:
            path = (sequences.get(name, {}).get("point_cloud") or {}).get("path")
            if path in members:
                _, entry = members[path]
                signatures[entry.CRC, entry.file_size].append((name, path))
        exact_duplicates = []
        for matches in signatures.values():
            if len(matches) > 1:
                candidates = defaultdict(list)
                from hashlib import sha256
                for name, path in matches:
                    candidates[sha256(read_member(members, path)).hexdigest()].append(name)
                exact_duplicates.extend(sorted(group) for group in candidates.values() if len(group) > 1)
    cfg = {"official_train": len(train), "official_evaluation_excluded": len(test),
           "prior_training": sorted(original), "development_excluded": sorted(dev),
           "additional_candidates": sorted(remaining), "reference_minimum": 4096,
           "exact_ply_duplicates": sorted(exact_duplicates), "code": file_record(Path(__file__).resolve())}
    write_json(out/"config.json", cfg)
    ordered = sorted(remaining)
    rows = []
    with ProcessPoolExecutor(max_workers=2, mp_context=get_context("fork"), initializer=worker_init,
                             initargs=(sequences, by_name)) as workers:
        for row in workers.map(run, ordered):
            rows.append(row)
            if len(rows) % 5 == 0 or len(rows) == len(ordered):
                write_table(out/"per_sequence.csv", rows)
                print(f"{len(rows)}/{len(ordered)}", dict(Counter(r["status"] for r in rows)), flush=True)
    qualified = [r["sequence"] for r in rows if r["status"] == "eligible"]
    write_json(out/"results.json", {"total": len(rows), "statuses": dict(Counter(r["status"] for r in rows)),
               "qualified": qualified, "with_original_15": len(original)+len(qualified),
               "exact_ply_duplicates": sorted(exact_duplicates), "wall_seconds": perf_counter()-started})


if __name__ == "__main__":
    main()
