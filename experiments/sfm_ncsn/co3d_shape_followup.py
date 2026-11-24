"""CPU source expansion and paired Toybus proposal/3DGS evaluation."""

from argparse import ArgumentParser
from collections import defaultdict
from contextlib import ExitStack
from functools import partial
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import co3d_shape_prior_render as renderer
from co3d_shape_prior_pilot import (
    COUNT, GRID, PROPOSALS, SEEDS, THRESHOLD, depth_buffer,
    load_mask, load_object, metrics, reference, select_points,
)
from co3d_shape_prior_score import FIT_STEPS, SIGMAS, data_frame, fit, matched, refine, score_model, source_arrays
from co3d_toybus import OUTPUT as TRANSFER, ROOT, materialize, open_parts, read_member, select_frames
from final_transfer import frame_from_input
from final_validation import file_record, write_json
from final_validation_report import write_table

BASE = ROOT / "runs/co3dv2_toybus_shape_prior_cpu_20261124"
FORK_RUN = ROOT / "runs/co3dv2_toybus_shape_prior_gpu_20261124"
OLD = ROOT / "runs/co3dv2_toybus_shape_score_cpu_20261124"
ARMS = ("A", "V", "N", "D", "L", "M", "W", "C", "G")


def read_json(path):
    return json.loads(path.read_text())


def encoded(np, xyz):
    return xyz[np.random.default_rng(200).choice(len(xyz), 128, replace=len(xyz) < 128)]


def expanded_source(np, members, sequence, frames):
    """Extract only the frames needed to form three distinct six-view inputs."""
    if len(frames) < 36:
        raise ValueError("Fewer than 36 registered frames")
    clips = np.array_split(np.arange(len(frames)), 3)
    wanted = {i for clip in clips for i in select_frames(clip.tolist(), 6)}
    ref_indices = select_frames(list(range(len(frames))), 12)
    wanted.update(ref_indices)
    with TemporaryDirectory(prefix="toybus_source_") as temp:
        data = Path(temp)
        for folder in ("images_4", "masks"):
            (data / folder).mkdir()
        cameras = {}
        by_index = {}
        rejected = []
        for i in sorted(wanted):
            try:
                name, _, _, camera, _ = materialize(np, members, frames[i], data, i + 1)
            except (ValueError, KeyError) as error:
                rejected.append({"frame": frames[i]["frame_number"], "reason": str(error)})
                continue
            cameras[name] = camera
            by_index[i] = name
        names = [by_index[i] for i in ref_indices if i in by_index]
        if len(names) != 12:
            raise ValueError("Fewer than twelve usable reference masks")
        inputs = []
        for clip in clips:
            choices = select_frames(clip.tolist(), 6)
            if any(i not in by_index for i in choices):
                continue
            # choose_inputs selects six frames from longer clips. Apply the
            # same pose span and foreground criteria to these preselected six.
            clip_names = [by_index[i] for i in choices]
            xyz, views = triangulate(np, data, clip_names, cameras)
            if xyz is not None:
                inputs.append((xyz, views, clip_names))
        if not inputs:
            raise ValueError("No usable six-view observation")
        ref = reference(np, members, sequence, sorted(names), cameras, np.random.default_rng(121))
        return inputs, ref, sorted(names), rejected


def triangulate(np, data, names, cameras):
    from co3d_toybus import sift_points

    views = [cameras[name] for name in names]
    forward = np.stack([cam.rotation[2] for cam in views])
    span = np.rad2deg(np.arccos(np.clip(forward @ forward.T, -1, 1))).max()
    if not 12 <= span <= 115:
        return None, views
    xyz, _, _, matches, *_ = sift_points(np, names, views, data=data)
    keep = np.ones(len(xyz), dtype=bool)
    for i, (view, name) in enumerate(zip(views, names)):
        hit = (matches[:, (0, 2)] == i).any(axis=1)
        pix, _, inside = view.project(xyz[hit])
        if not inside.all():
            raise ValueError("A triangulated track escaped its matching frame")
        u, v = np.floor(pix).astype(int).T
        keep[hit] &= load_mask(data / "masks" / name)[v, u]
    xyz = xyz[keep]
    return (xyz if len(xyz) >= 32 else None), views


def prepare_sources(np, out, previous, split):
    old_obs, old_surfaces = source_arrays(np, previous, split)
    old_names = [r["instance"] for r in split["train"]
                 if previous["source"][r["instance"]]["status"] == "selected"]
    observations = list(old_obs)
    surfaces = list(old_surfaces)
    groups = {name: [i] for i, name in enumerate(old_names)}
    assert len(groups) == len(old_obs)
    manifest = {name: {"original_input": previous["source"][name]["input"]}
                for name in old_names}
    held_out = {r["instance"] for key in ("validation", "test") for r in split[key]}
    with ExitStack() as stack:
        members = open_parts(stack)
        official = json.loads(read_member(members, "toybus/set_lists/set_lists_fewview_dev.json"))
        official_train = {row[0] for row in official["train"]}
        official_test = {row[0] for key in ("val", "test") for row in official[key]}
        assert set(groups) <= official_train and not (set(groups) & held_out)
        assert not official_train & official_test
        eligible = official_train - held_out
        seq = {row["sequence_name"]: row for row in json.loads(gzip.decompress(
            read_member(members, "toybus/sequence_annotations.jgz")))}
        frames = defaultdict(list)
        for frame in json.loads(gzip.decompress(read_member(members, "toybus/frame_annotations.jgz"))):
            if (frame["sequence_name"] in eligible and frame.get("viewpoint") and frame.get("mask")
                    and frame["image"]["path"] in members and frame["mask"]["path"] in members):
                frames[frame["sequence_name"]].append(frame)
        for name in sorted(eligible):
            entry = manifest.setdefault(name, {})
            sequence = seq.get(name, {})
            cloud_path = (sequence.get("point_cloud") or {}).get("path")
            try:
                if cloud_path not in members:
                    raise ValueError("No archived reconstructed cloud")
                inputs, ref, reference_views, rejected = expanded_source(
                    np, members, sequence, sorted(frames[name], key=lambda f: f["frame_number"]))
                if len(ref) < 4096:
                    raise ValueError(f"Only {len(ref)} unique reference points, need 4096")
            except ValueError as error:
                entry["expansion_rejected"] = str(error)
                print("source filtered", name, error, flush=True)
                continue
            entry.update(reference_masks=reference_views, rejected_frames=rejected, new_inputs=[])
            ref = ref[np.random.default_rng(122).permutation(len(ref))[:4096]]
            for xyz, views, names in inputs:
                if names == entry.get("original_input"):
                    continue
                try:
                    frame = frame_from_input(np, xyz, views)
                except ValueError as error:
                    rejected.append({"inputs": names, "reason": str(error)})
                    continue
                groups.setdefault(name, []).append(len(observations))
                observations.append(encoded(np, frame.canonical(xyz)))
                surfaces.append(frame.canonical(ref))
                entry["new_inputs"].append({"frames": names, "sfm_points": len(xyz), "frame": frame.config()})
            print("source", name, len(groups.get(name, [])), flush=True)
    if len(groups) <= len(old_names) or sum(map(len, groups.values())) <= len(groups):
        raise ValueError("Need additional independent sequences and multiple clips")
    write_json(out / "sources.json", {"official_train_count": len(official_train),
                                     "reserved": sorted(held_out | official_test),
                                     "eligible_considered": len(eligible), "sequences": manifest,
                                     "context_ids": groups, "original_sequences": old_names})
    np.savez_compressed(out / "training_arrays.npz", observations=np.asarray(observations, np.float32),
                        surfaces=np.asarray(surfaces, np.float32))


def coverage_pair(np, rng, points, parents, surfaces, frame, views, masks, box):
    from scipy.ndimage import gaussian_filter
    from scipy.spatial import cKDTree

    lo, hi = box
    grid = np.zeros((GRID,) * 3)
    for cloud in surfaces:
        indices = np.floor((cloud-lo) / (hi-lo) * GRID).astype(int)
        indices = indices[((indices >= 0) & (indices < GRID)).all(axis=1)]
        np.add.at(grid, tuple(indices.T), 1 / len(cloud))
    density = gaussian_filter(grid, .8).ravel()
    cells = rng.choice(len(density), PROPOSALS, p=density / density.sum())
    pool = lo + (np.stack(np.unravel_index(cells, grid.shape), -1)
                 + rng.random((PROPOSALS, 3))) / GRID * (hi-lo)
    deficit = .1 + .9 * np.clip(cKDTree(frame.canonical(parents)).query(pool)[0] / .35, 0, 1)
    world = frame.world(pool)
    evidence = np.zeros(len(pool), dtype=int)
    for camera, mask in zip(views, masks):
        pix, z, in_frame = camera.project(world)
        u, v = np.floor(pix[in_frame]).astype(int).T
        front = depth_buffer(np, camera, points, radius=3)[v, u]
        evidence[in_frame] += mask[v, u] & (np.abs(z[in_frame]-front) <= THRESHOLD * frame.scale)
    # Both ranks share the pool and the random draw. Missing depth stays eligible.
    priority = rng.exponential(size=len(pool)) / deficit
    factor = .5 + .5 * np.minimum(evidence / 2, 1.)
    observed = cKDTree(frame.canonical(points))
    output = {}
    for arm, order in (("C", priority), ("G", priority / factor)):
        output[arm], _ = select_points(np, pool[np.argsort(order)], points, frame, box, views, masks, observed)
        if len(output[arm]) != COUNT:
            raise ValueError(f"{arm} failed to fill the shared 128-point budget")
    return output


def region_metrics(np, ref, parents, added, target):
    from scipy.spatial import cKDTree

    unsupported = cKDTree(parents).query(ref)[0] > THRESHOLD
    seen_sparse = target["visible"] & unsupported
    unseen_sparse = target["unseen"] & unsupported
    add_tree = cKDTree(added) if len(added) else None
    coverage = add_tree.query(ref)[0] if add_tree is not None else np.full(len(ref), np.inf)
    result = {}
    for label, region in (("visible_sparse", seen_sparse), ("occluded_sparse", unseen_sparse)):
        result[f"{label}_ref_count"] = int(region.sum())
        result[f"{label}_new_recall"] = (
            float((coverage[region] <= THRESHOLD).mean()) if region.any() else None)
    return result


def heldout_dsm(np, torch, ref, models, correct, wrong):
    rng = np.random.default_rng(519)
    coords = torch.as_tensor(ref[rng.integers(len(ref), size=(8, 512))], dtype=torch.float32)
    noise = torch.as_tensor(rng.normal(size=coords.shape), dtype=torch.float32)
    result = []
    for level in SIGMAS:
        sigma = torch.full((*coords.shape[:2], 1), level)
        noisy = coords + sigma * noise
        with torch.inference_mode():
            for label in ("N", "L", "M", "W"):
                ctx = torch.as_tensor(wrong if label == "W" else correct, dtype=torch.float32)
                ctx = ctx.unsqueeze(0).expand(len(coords), -1, -1)
                prediction = models["M" if label == "W" else label](noisy, sigma, ctx)
                result.append({"arm": label, "sigma": level,
                               "noise_mse": float((prediction-noise).square().sum(-1).mean())})
        result.append({"arm": "zero", "sigma": level, "noise_mse": float(noise.square().sum(-1).mean())})
    return result


def evaluate(np, torch, out, previous, split):
    started = perf_counter()
    source = read_json(out / "sources.json")
    old_count = len(source["original_sequences"])
    groups = list(source["context_ids"].values())
    with np.load(out / "training_arrays.npz") as arrays:
        observations, surfaces = arrays["observations"], arrays["surfaces"]
    old = score_model(torch).eval()
    old.load_state_dict(torch.load(OLD / "conditional_score.pth", map_location="cpu", weights_only=True))
    one = np.array([items[0] for items in groups])
    multi = np.array([items + [-1] * (max(map(len, groups)) - len(items)) for items in groups])
    models = {"N": old}
    traces = {}
    for arm, indexes in (("L", None), ("M", multi)):
        if arm == "L":
            model, trace = fit(torch, observations[one], surfaces[one])
        else:
            model, trace = fit(torch, observations, surfaces, context_ids=indexes)
        models[arm], traces[arm] = model, trace
        torch.save(model.state_dict(), out / f"model_{arm}.pth")
        print("trained", arm, trace[-1], flush=True)
    chosen = {name: rec for name, rec in previous["validation"].items() if rec["status"] == "selected"}
    contexts, observations_by_object = {}, {}
    for name, rec in chosen.items():
        with np.load(BASE / name / "observed.npz") as saved:
            observations_by_object[name] = saved["xyz"], saved["rgb"]
        contexts[name] = encoded(np, data_frame(np, rec).canonical(observations_by_object[name][0]))
    wrong_contexts = dict(zip(sorted(chosen), sorted(chosen)[1:] + sorted(chosen)[:1]))
    rows, dsm = [], []
    for old_record in split["validation"]:
        name = old_record["instance"]
        if name not in chosen:
            continue
        record = chosen[name]
        frame = data_frame(np, record)
        data, _, camera_map = load_object(old_record)
        masks = [load_mask(data / "masks" / view) for view in record["input"]]
        cameras = [camera_map[view] for view in record["input"]]
        folder = out / name
        folder.mkdir()
        points, colors = observations_by_object[name]
        np.savez_compressed(folder / "observed.npz", xyz=points, rgb=colors)
        selections = read_json(BASE / name / "selection.json")
        pointer = read_json(FORK_RUN / name / "completed.json")
        parent_path = ROOT / pointer["attempt"] / "common.pth"
        state = torch.load(parent_path, map_location="cpu", weights_only=True)
        if state["iteration"] != 600:
            raise ValueError("Expected archived input-only 600-step parent")
        parents = state["gaussian"][1].detach().numpy()
        write_json(folder / "provenance.json", {"coverage_checkpoint": file_record(parent_path),
                                                "wrong_condition": wrong_contexts[name]})
        pending = {}
        for seed in SEEDS:
            box = np.asarray(selections[str(seed)]["bounds"])
            with np.load(BASE / name / f"seed_{seed}_proposals.npz") as prior:
                base = frame.canonical(prior["V"])
            proposals = {"V": base}
            for label in ("N", "L", "M", "W"):
                context = contexts[wrong_contexts[name] if label == "W" else name]
                moved = refine(np, torch, models["M" if label == "W" else label], base, context)
                proposals[label], random = matched(np, np.random.default_rng(seed+100), base, moved,
                                                   points, frame, cameras, masks, box)
                if label == "N":
                    proposals["D"] = random
            proposals.update(coverage_pair(np, np.random.default_rng(seed), points, parents,
                                           surfaces[:old_count], frame, cameras, masks, box))
            if any(value.shape != (COUNT, 3) or not np.isfinite(value).all() for value in proposals.values()):
                raise ValueError("Invalid proposal shape or coordinates")
            np.savez_compressed(folder / f"seed_{seed}_proposals.npz",
                                **{key: frame.world(xyz) for key, xyz in proposals.items()})
            pending[seed] = proposals
        # The evaluation reference is used only after all proposals are saved.
        with np.load(BASE / name / "evaluation_reference.npz") as target:
            ref = frame.canonical(target["xyz"])
            observed = frame.canonical(points)
            parent_coords = frame.canonical(parents)
            dsm.extend({"object": name, **r} for r in heldout_dsm(
                np, torch, ref, models, contexts[name], contexts[wrong_contexts[name]]))
            for seed, proposals in pending.items():
                for arm in ARMS:
                    xyz = proposals.get(arm, np.empty((0, 3)))
                    rows.append({"object": name, "seed": seed, "arm": arm, "added": len(xyz),
                                 "moved_from_voxel": int((xyz != proposals["V"]).any(axis=1).sum())
                                 if arm in {"N", "D", "L", "M", "W"} else None,
                                 **metrics(np, ref, observed, xyz, target["unseen"]),
                                 **region_metrics(np, ref, parent_coords, xyz, target)})
        print("scored", name, flush=True)
    write_table(out / "per_seed.csv", rows)
    write_table(out / "heldout_dsm.csv", dsm)
    write_json(out / "config.json", {"validation": chosen, "wrong_contexts": wrong_contexts,
                                    "code": file_record(Path(__file__)),
                                    "old_model": file_record(OLD / "conditional_score.pth"),
                                    "score_code": file_record(Path(refine.__code__.co_filename).resolve()),
                                    "source_manifest": file_record(out / "sources.json"),
                                    "models": {arm: file_record(out / f"model_{arm}.pth") for arm in ("L", "M")},
                                    "fit_steps": FIT_STEPS, "sigmas": SIGMAS,
                                    "original_fit_sequences": old_count, "expanded_sequences": len(groups),
                                    "expanded_contexts": len(observations), "seed": list(SEEDS),
                                    "protocol": "V/N/D direction; N/L/M/W training and context; C/G view evidence"})
    write_json(out / "results.json", {"geometry_gate": {"run_all_preregistered_arms": True},
                                     "fit_trace": traces, "wall_seconds": perf_counter()-started})


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("sources", "evaluate", "prepare", "gpu"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    np = renderer.configure_local_dependencies()
    import cv2
    import torch
    from scene.dataset_readers import readColmapSceneInfo

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    output = args.output.resolve()
    previous = read_json(BASE / "config.json")
    split = read_json(TRANSFER / "config.json")["objects"]
    if args.phase == "sources":
        output.mkdir(parents=True, exist_ok=False)
        prepare_sources(np, output, previous, split)
    elif args.phase == "evaluate":
        evaluate(np, torch, output, previous, split)
    else:
        reader = partial(readColmapSceneInfo, llffhold=0)
        with patch.object(renderer, "ARMS", ARMS):
            if args.phase == "prepare":
                if args.source is None:
                    parser.error("prepare requires --source")
                output.mkdir(parents=True, exist_ok=False)
                renderer.prepare(np, args.source.resolve(), output, reader)
                config = read_json(output / "config.json")
                config.update(arms=list(ARMS), runner=file_record(Path(__file__)))
                write_json(output / "config.json", config)
            else:
                if not torch.cuda.is_available():
                    parser.error("Run GPU phase in the user CUDA terminal")
                config = read_json(output / "config.json")
                if config["arms"] != list(ARMS) or config["runner"] != file_record(Path(__file__)):
                    raise ValueError("Runner or comparison groups changed after preparation")
                renderer.gpu(np, torch, output, reader)


if __name__ == "__main__":
    main()
