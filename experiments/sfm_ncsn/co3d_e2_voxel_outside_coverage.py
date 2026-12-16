"""Test a separate Voxel budget for locations outside all six input images."""

from argparse import ArgumentParser
import csv
from pathlib import Path
from statistics import mean, median
from time import perf_counter
import traceback
from unittest.mock import patch

from scipy.spatial import cKDTree

import co3d_e2_render_attribute_warmup as archive
from ncsn.conditional_points import langevin_step


prior, base, render, np, torch = archive.prior, archive.base, archive.render, archive.np, archive.torch
swap, ev, gate = prior.swap, prior.ev, prior.gate
OUT = base.OUT / "voxel_outside_coverage"
OUTSIDE_BUDGET = 32
DRAW_SIZE = 16384
GEOMETRY_ARMS = ("voxel", "conditional", "regional_voxel", "regional_unrestricted", "regional_constrained")
RENDER_ARMS = ("voxel", "conditional", "regional_voxel", "regional_constrained")
CONTRASTS = (("regional_voxel", "voxel"), ("regional_unrestricted", "regional_voxel"),
             ("regional_constrained", "regional_unrestricted"), ("regional_constrained", "regional_voxel"),
             ("regional_constrained", "conditional"), ("regional_constrained", "voxel"))
METRICS = ("outside_recall", "in_frame_recall", "outside_reference_distance", "candidate_precision")


def outside(points, frame, cameras):
    world = frame.world(points)
    return ~np.any([camera.project(world)[2] for camera in cameras], axis=0)


def regional_start(start, known, box, weights, frame, cameras, seed):
    start_outside = outside(start, frame, cameras)
    deficit = max(0, OUTSIDE_BUDGET - int(start_outside.sum()))
    if not deficit or weights is None:
        return start.copy(), start_outside, 0
    lo, hi = box
    rng = np.random.default_rng(seed)
    cells = rng.choice(len(weights), DRAW_SIZE, p=weights)
    grid_shape = (ev.GRID,) * 3
    offsets = np.stack(np.unravel_index(cells, grid_shape), axis=1) + rng.random((DRAW_SIZE, 3))
    raw = (lo + offsets / ev.GRID * (hi - lo)).astype(np.float32)
    # Keep the original Voxel spacing rules and avoid all archived candidates.
    raw = raw[cKDTree(start).query(raw)[0] >= ev.NOVELTY]
    accepted = []
    ev.select_batch(raw, cKDTree(known), accepted, lambda x: outside(x, frame, cameras))
    count = min(deficit, len(accepted))
    updated = start.copy()
    if count:
        updated[np.flatnonzero(~start_outside)[-count:]] = accepted[:count]
    return updated, outside(updated, frame, cameras), count


def eligible_updates(points, box, weights, frame, cameras):
    lo, hi = box
    region = np.isfinite(points).all(axis=1) & ((points >= lo) & (points < hi)).all(axis=1)
    region &= np.linalg.norm(points, axis=1) <= ev.MAX_NORM
    if region.any():
        idx = np.flatnonzero(region)
        cells = np.floor((points[idx] - lo) / (hi - lo) * ev.GRID).astype(np.int64).clip(0, ev.GRID - 1)
        if weights is not None:
            region[idx] &= weights[np.ravel_multi_index(cells.T, (ev.GRID,) * 3)] > 0
        region[idx] &= outside(points[idx], frame, cameras)
    return region


def constrained_drift(model, context, initial, protected, box, weights, frame, cameras):
    points = initial
    sigma = initial.new_full((1,), swap.SIGMA)
    zero = torch.zeros_like(initial)
    ids = np.flatnonzero(protected)
    tensor_ids = torch.as_tensor(ids, device=initial.device)
    rejected = 0
    for _ in range(swap.refinement.STEPS):
        updated = langevin_step(points, model.predict(points, sigma, context), sigma, zero)
        if len(ids):
            valid = eligible_updates(updated[0, tensor_ids].cpu().numpy(), box, weights, frame, cameras)
            blocked = tensor_ids[torch.as_tensor(~valid, device=initial.device)]
            updated[0, blocked] = points[0, blocked]
            rejected += len(blocked)
        points = updated
    return points[0].cpu().numpy(), rejected


def inputs():
    archived, render_inputs, renderer, entries = archive.prepare_inputs()
    cfg_path = swap.OUT / "config.json"
    cfg = base.read(cfg_path)
    done = base.read(swap.OUT / "completion.json")
    records_path = swap.OUT / "frozen_proposals.json"
    records = {(row["object"], row["seed"]): row for row in base.read(records_path)}
    expected = {(name, seed) for name in entries for seed in ev.SEEDS}
    if (done["status"] != "complete" or done["conditions"] != len(expected) or set(records) != expected
            or cfg["manifest"] != archived["manifest"] or cfg["seeds"] != list(ev.SEEDS)
            or cfg["steps"] != swap.refinement.STEPS or cfg["sigma"] != swap.SIGMA or cfg["stochastic_term"] != 0):
        raise ValueError("Expected the completed, paired Voxel and E coordinates")
    base.checked(cfg["checkpoint"])
    manifests = base.read(base.checked(cfg["manifest"]))["objects"]
    train_refs = [row["target"] for row in manifests if row["split"] == "train"]
    if len(train_refs) != 95:
        raise ValueError("Expected 95 Train targets to construct the Voxel density")
    config = dict(manifest=cfg["manifest"], checkpoint=cfg["checkpoint"], split="validation",
                  geometry_arms=list(GEOMETRY_ARMS), render_arms=list(RENDER_ARMS), render_seed=prior.RENDER_SEED,
                  point_count=ev.K, outside_budget=OUTSIDE_BUDGET, draw_size=DRAW_SIZE, seeds=list(ev.SEEDS),
                  sigma=swap.SIGMA, steps=swap.refinement.STEPS, stochastic_term=0,
                  candidate_source=base.file_record(records_path), train_voxel_sources=train_refs,
                  prior_render=archived["source"], baselines=archived["baselines"], render_inputs=render_inputs,
                  renderer=archived["renderer"], runner=base.file_record(Path(__file__).resolve()))
    return config, renderer, entries, records


def load_starts(config, entries, records):
    train_points = []
    for record in config["train_voxel_sources"]:
        with np.load(base.checked(record)) as saved:
            train_points.append(saved["target"])
    batches = {}
    for name, entry in entries.items():
        with np.load(base.checked(entry["observation"])) as saved:
            scene = dict(saved)
        np.testing.assert_array_equal(scene["views"], entry["views"])
        frame, cameras = ev.frame_from_arrays(scene), ev.cameras_from_arrays(scene)
        known = scene["xyz"]
        box = ev.input_box(known)
        weights = ev.voxel_density(box, train_points)
        for seed in ev.SEEDS:
            record = records[name, seed]
            with (np.load(base.checked(record["file"])) as previous,
                  np.load(base.checked(record["voxel"])) as original):
                points = dict(voxel=previous["voxel"], conditional=previous["correct"])
                np.testing.assert_array_equal(points["voxel"], original["xyz"])
            draw = ev.draw_seed(name, "reserved_outside_voxel", seed, 0)
            updated, protected, count = regional_start(points["voxel"], known, box, weights, frame, cameras, draw)
            if count > OUTSIDE_BUDGET or (count and protected.sum() > OUTSIDE_BUDGET):
                raise ValueError(f"Invalid allocation for {name}/{seed}")
            points["regional_voxel"] = updated
            batches[name, seed] = (scene, frame, cameras, box, weights, points, protected, count)
    return batches


@torch.inference_mode()
def freeze_proposals(out, config, batches, device):
    model = gate.model(base.checked(config["checkpoint"]), conditional=True, state_key="model", expected_arm="E", device=device)
    folder = out / "proposals"
    folder.mkdir(exist_ok=True)
    proposals, contexts = [], {}
    for (name, seed), (scene, frame, cameras, box, weights, seed_points, protected, added) in batches.items():
        if name not in contexts:
            contexts[name] = model.encode(ev.batch_condition([ev.encode_input(scene)], device))
        context = contexts[name]
        points = dict(seed_points)
        initial = torch.from_numpy(points["regional_voxel"]).unsqueeze(0).to(device)
        points["regional_unrestricted"] = swap.drift(model, context, initial)
        points["regional_constrained"], rejected = constrained_drift(model, context, initial, protected, box, weights, frame, cameras)
        if (any(x.shape != (ev.K, 3) or x.dtype != np.float32 or not np.isfinite(x).all() for x in points.values())
                or not outside(points["regional_constrained"][protected], frame, cameras).all()):
            raise ValueError(f"Invalid or unprotected coordinates for {name}/{seed}")
        path = folder / f"{name}_seed{seed}.npz"
        np.savez_compressed(path, protected=protected, **points)
        proposals.append(dict(object=name, seed=seed, file=base.file_record(path), replaced=added,
                               reserved=int(protected.sum()), rejected_updates=rejected,
                               reserved_outside_unrestricted=int(outside(points["regional_unrestricted"][protected], frame, cameras).sum())))
    base.write_json(out / "frozen_proposals.json", proposals)
    return proposals


def compare(rows, entries, seeds, metrics):
    grouped = {(r["object"], r["seed"], r["arm"]): r for r in rows}
    methods = {row["arm"] for row in rows}
    output = []
    for arm, control in CONTRASTS:
        if arm not in methods or control not in methods:
            continue
        for key in metrics:
            pairs = []
            for name in entries:
                a, b = ([grouped[name, seed, method][key] for seed in seeds] for method in (arm, control))
                if all(x is not None for x in (*a, *b)):
                    pairs.append((mean(a), mean(b)))
            if not pairs:
                continue
            changes = [a - b for a, b in pairs]
            sign = -1 if key.endswith("distance") else 1
            output.append(dict(arm=arm, baseline=control, metric=key, objects=len(pairs),
                               arm_mean=mean(p[0] for p in pairs), baseline_mean=mean(p[1] for p in pairs),
                               mean_delta=mean(changes), median_delta=median(changes),
                               wins=sum(sign * x > 0 for x in changes), ties=sum(x == 0 for x in changes)))
    return output


def score_geometry(out, entries, batches, proposals):
    refs = {}
    for name, entry in entries.items():
        scene, frame, cameras, *_ = batches[name, ev.SEEDS[0]]
        with np.load(base.checked(entry["target"])) as saved:
            target = saved["target"]
        target = target[cKDTree(scene["xyz"]).query(target)[0] >= ev.DEFICIT]
        refs[name] = target, outside(target, frame, cameras)
    rows, seeds_for_render = [], {}
    for record in proposals:
        name, seed = record["object"], record["seed"]
        frame, cameras = batches[name, seed][1:3]
        target, is_outside = refs[name]
        if seed == prior.RENDER_SEED:
            seeds_for_render[name] = record["file"]
        with np.load(base.checked(record["file"])) as saved:
            for arm in GEOMETRY_ARMS:
                points = saved[arm]
                distance = cKDTree(points).query(target)[0]
                hits = distance <= ev.THRESHOLD
                rows.append(dict(object=name, seed=seed, arm=arm, count=len(points),
                                 outside_points=int(outside(points, frame, cameras).sum()),
                                 outside_targets=int(is_outside.sum()),
                                 outside_recall=float(hits[is_outside].mean()) if is_outside.any() else None,
                                 in_frame_recall=float(hits[~is_outside].mean()) if (~is_outside).any() else None,
                                 outside_reference_distance=float(distance[is_outside].mean()) if is_outside.any() else None,
                                 candidate_precision=float((cKDTree(target).query(points)[0] <= ev.THRESHOLD).mean())))
    base.csv_rows(out / "geometry.csv", rows)
    base.csv_rows(out / "geometry_paired.csv", compare(rows, entries, ev.SEEDS, METRICS))
    return seeds_for_render


def render_comparison(out, config, renderer, entries, proposals, fingerprint):
    run_stage = render.checked_stage

    def reuse_or_run(directory, key, execute):
        name, arm = directory.parent.name, directory.name
        if arm in ("voxel", "conditional"):
            return base.checked(config["baselines"][name][arm]).parent
        return run_stage(directory, key, execute)

    with (patch.object(prior, "ARMS", RENDER_ARMS), patch.object(prior, "compare", new=compare),
          patch.object(render, "checked_stage", new=reuse_or_run)):
        return prior.evaluate_render(out, config, renderer, entries, proposals, fingerprint)


def compare_outside_reference_views(out, config, entries, batches):
    from co3d_e2_data import PinholeCamera, SIZE
    from scene.colmap_loader import read_extrinsics_text, read_intrinsics_text

    panels = out / "outside_reference_comparisons"
    panels.mkdir(exist_ok=True)
    with (out / "render_per_view.csv").open() as stream:
        rendered = {(r["object"], r["arm"], r["view"]): r for r in csv.DictReader(stream)}
    selected, rows = [], []
    with patch.object(render, "ARMS", RENDER_ARMS):
        for name, entry in entries.items():
            scene, frame, cameras, *_ = batches[name, prior.RENDER_SEED]
            with np.load(base.checked(entry["target"])) as saved:
                target = saved["target"]
            target = target[cKDTree(scene["xyz"]).query(target)[0] >= ev.DEFICIT]
            world = frame.world(target[outside(target, frame, cameras)])
            info = config["render_inputs"][name]
            sparse = base.ROOT / info["scene"] / "sparse/0"
            poses = {pose.name: pose for pose in read_extrinsics_text(sparse / "images.txt").values()}
            intrinsics = read_intrinsics_text(sparse / "cameras.txt")
            directory = base.ROOT / info["data"]
            votes = {}
            for view in info["split"]["test"]:
                pose = poses[view]
                camera = PinholeCamera.from_colmap(intrinsics[pose.camera_id], pose, SIZE)
                pixels, _, in_frame = camera.project(world)
                u, v = np.floor(pixels[in_frame]).astype(int).T
                foreground = render.oracle.load_mask(directory / "masks" / view)
                votes[view] = int(foreground[v, u].sum())
            top = sorted((view for view in votes if votes[view] > 0), key=lambda v: (-votes[v], v))[:10]
            if not top:
                continue
            paths = {}
            for arm in RENDER_ARMS:
                if arm in ("voxel", "conditional"):
                    paths[arm] = base.checked(config["baselines"][name][arm]).parent
                else:
                    completed = out / name / arm / "completed.json"
                    paths[arm] = base.ROOT / base.read(completed)["attempt"]
                rows.append(dict(object=name, arm=arm, seed=prior.RENDER_SEED, n_views=len(top),
                                 **{m: mean(float(rendered[name, arm, v][m]) for v in top) for m in prior.RENDER_METRICS}))
            selected.extend(dict(object=name, view=view, outside_reference_projections=votes[view]) for view in top)
            render.panel(panels / f"{name}.png", directory, paths, top[:3])
    if selected:
        base.csv_rows(out / "outside_reference_views.csv", selected)
        base.csv_rows(out / "render_outside_reference_paired.csv",
                      compare(rows, sorted({r["object"] for r in rows}), (prior.RENDER_SEED,), prior.RENDER_METRICS))
    return len(selected)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--check-inputs", action="store_true", help="Calculate candidate availability from archived inputs")
    parser.add_argument("--geometry-only", action="store_true", help="End after scoring the frozen proposals")
    args = parser.parse_args()
    out = args.output.resolve()
    if out == base.ROOT / "runs" or not out.is_relative_to(base.ROOT / "runs"):
        parser.error("Use a dedicated output directory below runs/")
    if not args.check_inputs and not torch.cuda.is_available():
        parser.error("Run the comparison in the user GPU terminal")
    cfg, renderer, entries, records = inputs()
    batches = load_starts(cfg, entries, records)
    counts = [int(batch[6].sum()) for batch in batches.values()]
    print(f"Verified {len(counts)} starts; outside quota reached in {sum(n >= OUTSIDE_BUDGET for n in counts)}; "
          f"reserved points per condition {min(counts)}–{max(counts)}", flush=True)
    if args.check_inputs:
        return
    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    cfg.update(gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__), cuda=torch.version.cuda)
    out.mkdir(parents=True, exist_ok=True)
    config_path = out / "config.json"
    if config_path.exists() and base.read(config_path) != cfg:
        parser.error("Existing run settings differ. Use a fresh output directory.")
    if not config_path.exists():
        base.write_json(config_path, cfg)
    started = perf_counter()
    stage = "geometry"
    try:
        proposals = freeze_proposals(out, cfg, batches, torch.device("cuda", 0))
        pending = score_geometry(out, entries, batches, proposals)
        print(f"Geometry complete: {out / 'geometry_paired.csv'}", flush=True)
        if args.geometry_only:
            base.write_json(out / "geometry_completion.json", dict(status="complete", conditions=len(proposals)))
            return
        stage = "render"
        count, views = render_comparison(out, cfg, renderer, entries, pending, render.oracle.sha256(config_path))
        stage = "outside reference view scoring"
        selected_views = compare_outside_reference_views(out, cfg, entries, batches)
        base.write_json(out / "completion.json", dict(status="complete", geometry_conditions=len(proposals),
                                                       render_arms=count, render_views=views, selected_outside_views=selected_views,
                                                       seconds=perf_counter() - started))
    except BaseException:
        (out / "failure.log").write_text(traceback.format_exc())
        base.write_json(out / "completion.json", dict(status="failed", stage=stage, seconds=perf_counter() - started))
        raise
    print(f"Complete: {out / 'render_paired.csv'}", flush=True)


if __name__ == "__main__":
    main()
