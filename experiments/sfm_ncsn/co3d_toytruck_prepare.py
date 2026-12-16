"""Prepare a Train-only Toytruck pilot with the Toybus E2 input and target builders."""

from argparse import ArgumentParser
from collections import defaultdict
from contextlib import ExitStack
import gzip
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import co3d_e2_data as data
import co3d_e2_oracle_score as oracle
from co3d_toybus import DATA, FRAMES_PER_TEACHER, materialize, select_frames
import cv2
import numpy as np


OUT = data.ROOT / "runs/co3dv2_toytruck_data_pilot"


def prepare_object(out, name, frames, members):
    names = sorted(frames)
    dense = select_frames(names, min(FRAMES_PER_TEACHER, len(names)))
    errors = []
    observation = None
    for offset in range(4):
        start = offset * len(dense) // 4
        for window in (14, 19):
            clip = dense[start:start + window]
            if len(clip) < 12:
                continue
            views = select_frames(clip, 6)
            try:
                observation = data.capture_observation(members, frames, views)
            except (ValueError, RuntimeError, AssertionError, cv2.error) as exc:
                errors.append(str(exc))
                continue
            break
        if observation is not None:
            break
    if observation is None:
        raise ValueError(f"No usable six-view anchor: {errors}")

    directions = {view: np.asarray(frames[view]["viewpoint"]["R"], dtype=float)[:, 2] for view in dense}
    expanded = list(views)
    remaining = set(dense) - set(views)
    rejected = {}
    with TemporaryDirectory(prefix="toytruck_e2_reference_") as temp:
        stage = Path(temp)
        (stage / "images_4").mkdir()
        (stage / "masks").mkdir()
        while len(expanded) < 24 and remaining:
            view = min(remaining, key=lambda v: (max(directions[v] @ directions[a] for a in expanded), v))
            remaining.remove(view)
            try:
                materialize(np, members, frames[view], stage, frames[view]["frame_number"])
            except (ValueError, AssertionError, cv2.error) as exc:
                rejected[view] = str(exc)
                continue
            expanded.append(view)
    if len(expanded) != 24:
        raise ValueError(f"Fewer than 24 valid reference views: {rejected}")
    path = out / "observations" / f"{name}.npz"
    np.savez_compressed(path, **observation)
    entry = dict(object=name, split="train", views=views, observation=data.file_record(path))
    span = np.rad2deg(np.arccos(np.clip(min(directions[a] @ directions[b] for a in views for b in views), -1, 1)))
    return dict(oracle.build_target(entry, sorted(expanded), frames, members, out / "targets"),
                category="toytruck", point_count=len(observation["xyz"]), anchor_span_deg=float(span),
                rejected_reference_views=rejected)


def run(out, limit):
    paths = sorted(DATA.glob("toytruck_*.zip"))
    if DATA / "toytruck_000.zip" not in paths or len(paths) < 2:
        raise FileNotFoundError("Expected Toytruck metadata and at least one image archive")
    out.mkdir(parents=True, exist_ok=False)
    for folder in ("observations", "targets"):
        (out / folder).mkdir()
    cv2.setNumThreads(1)
    with ExitStack() as stack:
        members = {}
        for path in paths:
            archive = stack.enter_context(ZipFile(path))
            for item in archive.infolist():
                if item.is_dir() or not item.filename.startswith("toytruck/"):
                    continue
                old = members.get(item.filename)
                if old and (old[1].CRC, old[1].file_size) != (item.CRC, item.file_size):
                    raise ValueError(f"Conflicting archive member: {item.filename}")
                members[item.filename] = (archive, item)
        split_bytes = data.read_member(members, "toytruck/set_lists/set_lists_fewview_dev.json")
        split = json.loads(split_bytes)
        train = {row[0] for row in split["train"]}
        if train & {row[0] for label in ("val", "test") for row in split[label]}:
            raise ValueError("Toytruck Train and held-out sequences overlap")
        annotation_bytes = data.read_member(members, "toytruck/frame_annotations.jgz")
        frames = defaultdict(dict)
        for row in json.loads(gzip.decompress(annotation_bytes)):
            name = row["sequence_name"]
            if (name in train and row["viewpoint"] and row["mask"]
                    and all(row[key]["path"] in members for key in ("image", "mask"))):
                frames[name][f"{row['frame_number']:06d}.png"] = row
        eligible = sorted((name for name in frames if len(frames[name]) >= 24),
                          key=lambda name: sha256(f"toytruck-e2-train:{name}".encode()).hexdigest())
        if len(eligible) < limit:
            raise ValueError(f"Only {len(eligible)} sequences with 24 available frames")
        selected = eligible[:limit]
        data.write_json(out / "config.json", dict(
            archive_names=[path.name for path in paths], train_count=len(train), available_count=len(eligible),
            selected=selected, official_split_sha256=sha256(split_bytes).hexdigest(),
            frame_annotations_sha256=sha256(annotation_bytes).hexdigest(),
            runner=data.file_record(Path(__file__).resolve()), scope="preprocessing pilot, no model trained"))
        rows = []
        for name in selected:
            try:
                rows.append(dict(prepare_object(out, name, frames[name], members), status="ok"))
            except (ValueError, RuntimeError, AssertionError, cv2.error) as exc:
                rows.append(dict(object=name, split="train", status="failed", reason=str(exc)))
                print(f"{name}: {exc}", flush=True)
        data.write_json(out / "manifest.json", dict(objects=rows))
        successes = sum(r["status"] == "ok" for r in rows)
        data.write_json(out / "completion.json", dict(selected=len(selected), prepared=successes))
        print(f"Prepared {successes}/{len(selected)}: {out}", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--limit", type=int, default=3)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    run(args.output.resolve(), args.limit)


if __name__ == "__main__":
    main()
