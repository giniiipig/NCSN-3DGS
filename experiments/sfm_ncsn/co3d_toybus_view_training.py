"""Train Toybus conditional NCSN on nested six, twelve and twenty-four view SfM."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import csv
from functools import partial
import json
from multiprocessing import get_context
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from unittest.mock import patch

import co3d_shape_prior_render as renderer
import co3d_score_continue as continuation
from co3d_shape_prior_pilot import SEEDS, load_mask, reference
from co3d_shape_prior_score import FIT_STEPS, SIGMAS, fit, matched, refine
from co3d_toybus import FRAMES_PER_TEACHER, ROOT, materialize, open_parts, read_member, select_frames
from co3d_toybus_source_audit import annotations
from co3d_voxel_direction import BASE
from final_transfer import frame_from_input
from final_validation import file_record, write_json
from final_validation_report import write_table

VIEWS = (6, 12, 24)
ARMS = ("A", "V", "N6", "R6", "N12", "R12", "N24", "R24")
STATE = {}
ORIGINAL_RENDER_RUNNER = "9aec6d27f173ba19e20c86f298771ed9808f270b250f97f78763f0d2d04a3627"


def initialize(frames, sequences, sources):
    import cv2
    cv2.setNumThreads(1)
    stack = ExitStack()
    STATE.update(frames=frames, sequences=sequences, sources=sources,
                 stack=stack, members=open_parts(stack))


def prepare_object(name):
    import cv2
    import numpy as np
    from run_bonsai_teacher_comparison import triangulate_training_images

    frames = STATE["frames"][name]
    dense = select_frames(frames, min(FRAMES_PER_TEACHER, len(frames)))
    def frame_name(item):
        return f"{item['frame_number']:06d}.png"

    by_name = {frame_name(item): item for item in dense}
    anchor = STATE["sources"][name]
    if len(anchor) != 6 or not set(anchor) <= by_name.keys():
        return {"name": name, "status": "anchored six-view clip missing"}, None
    around = select_frames(list(by_name), 12)
    with TemporaryDirectory(prefix="toybus_view_training_") as temp:
        folder = Path(temp)
        for sub in ("images_4", "masks"):
            (folder / sub).mkdir()
        cameras, masks, rejected = {}, {}, {}

        def get_view(view):
            if view not in cameras and view not in rejected:
                item = by_name[view]
                try:
                    actual, _, _, camera, mask = materialize(
                        np, STATE["members"], item, folder, item["frame_number"])
                    if actual != view:
                        raise ValueError("Frame name mismatch")
                    cameras[view], masks[view] = camera, mask
                except (ValueError, AssertionError) as error:
                    rejected[view] = str(error)
            return view in cameras

        if not all(get_view(view) for view in dict.fromkeys([*anchor, *around])):
            return {"name": name, "status": "invalid original or reference camera", "rejected": rejected}, None
        names = list(anchor)
        remaining = sorted(set(by_name)-set(anchor))
        # Greedily enlarge angular support using only calibrated camera directions.
        forwards = {view: np.asarray(by_name[view]["viewpoint"]["R"], dtype=float)[:, 2]
                    for view in by_name}
        while len(names) < 24 and remaining:
            view = min(remaining, key=lambda v: (max(forwards[v] @ forwards[a] for a in names), v))
            remaining.remove(view)
            if get_view(view):
                names.append(view)
        if len(names) < 24:
            return {"name": name, "status": "fewer than 24 usable inputs", "rejected": rejected}, None

        chosen = {count: sorted(names[:count]) for count in VIEWS}
        ordered = chosen[24]
        subsets = {count: [i for i, view in enumerate(ordered) if view in chosen[count]] for count in VIEWS}
        views = [cameras[view] for view in ordered]
        try:
            triangulations = triangulate_training_images(np, cv2, ordered, views, data=folder, view_subsets=subsets)
        except RuntimeError as error:
            return {"name": name, "status": "nested triangulation failed", "detail": str(error)}, None
        observations = {}
        for count, (xyz, _, matches, _) in triangulations.items():
            good = np.ones(len(xyz), dtype=bool)
            for i in subsets[count]:
                hit = (matches[:, (0, 2)] == i).any(axis=1)
                uv, _, inside = views[i].project(xyz[hit])
                if not inside.all():
                    raise ValueError("Triangulated track escaped its own image")
                u, v = np.floor(uv).astype(int).T
                good[hit] &= masks[ordered[i]][v, u]
            observations[count] = xyz[good]
        counts = {count: len(xyz) for count, xyz in observations.items()}
        if min(counts.values()) < 32:
            return {"name": name, "status": "fewer than 32 points in a nested input", "points": counts}, None
        frame = frame_from_input(np, observations[6], [cameras[v] for v in chosen[6]])
        ref = reference(np, STATE["members"], STATE["sequences"][name], folder, list(by_name),
                        cameras, np.random.default_rng(121))
        clean = frame.canonical(ref[np.random.default_rng(122).permutation(len(ref))[:4096]])
        if len(clean) != 4096:
            return {"name": name, "status": "too few reference points", "reference_points": len(ref)}, None
        observed = []
        for count in VIEWS:
            xyz = observations[count]
            ids = np.random.default_rng(200).choice(len(xyz), 128, replace=len(xyz) < 128)
            observed.append(frame.canonical(xyz[ids]))
        return {"name": name, "status": "eligible", "views": chosen, "points": counts,
                "reference_points": len(ref), "frame": frame.config()}, (observed, clean)


def prepare_data(np, out, audit):
    out.mkdir(parents=True, exist_ok=False)
    counts = continuation.read_json(audit / "results.json")
    scan = continuation.read_json(audit / "config.json")
    sources = {row["sequence"]: row["input_views"].split()
               for row in csv.DictReader((audit / "per_sequence.csv").open()) if row["status"] == "eligible"}
    if set(sources) != set(counts["qualified"]):
        raise ValueError("Scan result and per-sequence audit differ")
    legacy = continuation.read_json(BASE / "config.json")
    sources.update({name: legacy["source"][name]["input"] for name in scan["prior_training"]})
    if set(sources) & set(scan["development_excluded"]):
        raise ValueError("Development data entered the training pool")
    with ExitStack() as stack:
        members = open_parts(stack)
        sequences = {r["sequence_name"]: r for r in annotations(members, "toybus/sequence_annotations.jgz")}
        frames = defaultdict(list)
        for item in annotations(members, "toybus/frame_annotations.jgz"):
            if (item["sequence_name"] in sources and item.get("viewpoint") and item.get("mask")
                    and all(item[k]["path"] in members for k in ("image", "mask"))):
                frames[item["sequence_name"]].append(item)
        for rows in frames.values():
            rows.sort(key=lambda item: item["frame_number"])
        split = json.loads(read_member(members, "toybus/set_lists/set_lists_fewview_dev.json"))
        if not set(sources) <= {row[0] for row in split["train"]}:
            raise ValueError("Non-training sequence in source array")
    reports, obs, clean = [], [], []
    with ProcessPoolExecutor(max_workers=2, mp_context=get_context("fork"), initializer=initialize,
                             initargs=(frames, sequences, sources)) as workers:
        for report, arrays in workers.map(prepare_object, sorted(sources)):
            reports.append(report)
            if arrays is not None:
                x, y = arrays
                obs.append(x)
                clean.append(y)
            print(len(reports), len(obs), report["name"], report["status"], flush=True)
    if len(obs) < 15:
        raise ValueError("Too few shared training sequences")
    original = set(scan["prior_training"])
    eligible = {r["name"] for r in reports if r["status"] == "eligible"}
    np.savez_compressed(out / "training_arrays.npz", observed=np.asarray(obs, dtype=np.float32),
                        clean=np.asarray(clean, dtype=np.float32))
    write_json(out / "data.json", {"sources": reports, "eligible": sorted(eligible),
              "original_count": len(eligible & original), "additional_count": len(eligible-original),
              "audit": file_record(audit / "results.json")})


def compare(np, torch, source, out):
    out.mkdir(parents=True, exist_ok=False)
    if FIT_STEPS != 1200:
        raise ValueError("Expected the fixed 1,200-step fit")
    with np.load(source / "training_arrays.npz") as saved:
        observations, target = saved["observed"], saved["clean"]
    models = {}
    for i, count in enumerate(VIEWS):
        models[count], trace = fit(torch, observations[:, i].copy(), target)
        torch.save(models[count].state_dict(), out / f"model_{count}views_1200.pth")
        write_json(out / f"loss_{count}views.json", trace)
    evaluate_models(np, torch, source, out, models, FIT_STEPS)


def evaluate_models(np, torch, source, out, models, steps):
    prior, _, dev = continuation.records(np)
    rows, losses = [], []
    for name, values in dev.items():
        metadata, rec, frame, world, context, ref, unseen = values
        observed = frame.canonical(world)
        from co3d_shape_prior_pilot import load_object
        data, _, view_map = load_object(metadata)
        cameras = [view_map[v] for v in rec["input"]]
        masks = [load_mask(data / "masks" / v) for v in rec["input"]]
        selection = continuation.read_json(BASE / name / "selection.json")
        folder = out / name
        folder.mkdir()
        with np.load(BASE / name / "observed.npz") as saved:
            np.savez_compressed(folder / "observed.npz", **dict(saved))
        rng = np.random.default_rng(519)
        panels = {region: continuation.fixed_noise(np, torch, cloud, rng, 8192)
                  for region, cloud in (("all", ref), ("unseen", ref[unseen]))}
        contexts = [("correct", name, context), ("removed", name, context)]
        contexts += [("wrong", donor, item[4]) for donor, item in dev.items() if donor != name]
        for count, model in models.items():
            for region, (xyz, eps) in panels.items():
                zero = float(eps.square().mean())
                for sigma in SIGMAS:
                    for label, donor, partial_np in contexts:
                        with torch.inference_mode(), continuation.context_mask(model, label):
                            mse = continuation.noise_mse(torch, model, xyz, eps, sigma, partial_np)
                        losses.append({"training_views": count, "object": name, "region": region, "sigma": sigma,
                                       "condition": label, "donor": donor, "mse": mse,
                                       "zero_mse": zero, "normalized_mse": mse/zero})
        for seed in SEEDS:
            with np.load(BASE / name / f"seed_{seed}_proposals.npz") as stored:
                original = stored["V"]
            base = frame.canonical(original)
            proposals = {"V": original}
            box = np.asarray(selection[str(seed)]["bounds"])
            rows.append({**continuation.placement_row(np, steps, name, seed, "voxel",
                         ref, unseen, observed, base, base, 0.), "training_views": 0, "donor": ""})
            for count, model in models.items():
                for label, donor, partial_np in contexts:
                    with continuation.context_mask(model, label):
                        moved = refine(np, torch, model, base, partial_np)
                    y, rand = matched(np, np.random.default_rng(100+seed), base, moved,
                                      world, frame, cameras, masks, box)
                    error = float(np.max(np.abs(np.linalg.norm(y-base, axis=1)-np.linalg.norm(rand-base, axis=1))))
                    rows.append({**continuation.placement_row(np, steps, name, seed, label,
                                 ref, unseen, observed, base, y, error), "training_views": count, "donor": donor})
                    if label == "correct":
                        proposals[f"N{count}"], proposals[f"R{count}"] = frame.world(y), frame.world(rand)
                        rows.append({**continuation.placement_row(np, steps, name, seed, "random",
                                     ref, unseen, observed, base, rand, error), "training_views": count, "donor": ""})
            np.savez_compressed(folder / f"seed_{seed}_proposals.npz", **proposals)
    if any(r["duplicate_point_fraction"] or r["below_min_spacing_fraction"] for r in rows):
        raise ValueError("Unexpected duplicate or spacing error")
    write_table(out / "placement.csv", rows)
    write_table(out / "noise.csv", losses)
    keys = ("unseen_recall", "unseen_added_precision", "added_precision", "mean_move")
    summary = {count: {group: {k: mean(row[k] for row in rows if row["training_views"] == count
                  and row["condition"] == group) for k in keys} for group in ("correct", "wrong", "removed", "random")}
               for count in VIEWS}
    write_json(out / "results.json", {"geometry_gate": {"fixed_gpu_comparison": True},
                                     "by_training_views": summary})
    write_json(out / "config.json", {"validation": {n: prior["validation"][n] for n in dev},
               "training": file_record(source / "data.json"), "training_views": VIEWS,
               "evaluation_views": 6, "step": steps})


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("data", "compare", "prepare", "gpu"))
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    np = renderer.configure_local_dependencies()
    import cv2
    import torch

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    out = args.output.resolve()
    if args.phase != "gpu" and args.source is None:
        parser.error(f"{args.phase} requires --source")
    if args.phase == "data":
        prepare_data(np, out, args.source.resolve())
    elif args.phase == "compare":
        compare(np, torch, args.source.resolve(), out)
    else:
        from scene.dataset_readers import readColmapSceneInfo
        reader = partial(readColmapSceneInfo, llffhold=0)
        with patch.object(renderer, "ARMS", ARMS), patch.object(continuation, "ARMS", ARMS):
            if args.phase == "prepare":
                continuation.prepare_gpu(np, torch, args.source.resolve(), out, reader)
                cfg = continuation.read_json(out / "config.json")
                cfg["runner"] = file_record(Path(__file__).resolve())
                write_json(out / "config.json", cfg)
            else:
                if not torch.cuda.is_available():
                    parser.error("Run from the user GPU terminal")
                cfg = continuation.read_json(out / "config.json")
                runner = file_record(Path(__file__).resolve())
                prior_runner = {**runner, "sha256": ORIGINAL_RENDER_RUNNER}
                if cfg["runner"] not in (runner, prior_runner) or cfg["arms"] != list(ARMS):
                    raise ValueError("Runner or arms changed")
                renderer.gpu(np, torch, out, reader)


if __name__ == "__main__":
    main()
