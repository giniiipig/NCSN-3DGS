"""Coverage-weighted toybus placement and conditional coordinate DSM CPU pilot."""

from argparse import ArgumentParser
from contextlib import ExitStack
import csv
import gzip
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

from co3d_shape_prior_pilot import (
    COUNT, GRID, PROPOSALS, SEEDS, SPACING, geometric_support, load_mask, load_object,
    metrics, reference, select_points,
)
from co3d_toybus import OUTPUT as TRANSFER, ROOT, configure_local_dependencies, open_parts, read_member
from final_transfer import Frame
from final_validation import file_record, write_json

SIGMAS = (.12, .06, .03, .015)
FIT_STEPS = 1200
DRIFT = .35
MAX_MOVE = .12
GROUPS = ("V", "C", "N", "D")


def data_frame(np, record):
    f = record["frame"]
    return Frame(np.asarray(f["center_world"]), f["scale_world"], np.asarray(f["world_to_canonical_rotation"]))


def observation(np, old, record, frame, load_input_data):
    if load_input_data:
        from co3d_toybus import sift_points
        data, _, cameras = load_object(old)
        inputs = record["input"]
        masks = [load_mask(data / "masks" / name) for name in inputs]
        cameras = [cameras[name] for name in inputs]
        xyz, _, _, matches, *_ = sift_points(np, inputs, cameras, data=data)
        good = np.ones(len(xyz), dtype=bool)
        for j, (view, mask) in enumerate(zip(cameras, masks)):
            hit = (matches[:, (0, 2)] == j).any(axis=1)
            uv, _, inside = view.project(xyz[hit])
            if not inside.all():
                raise ValueError("A source track escaped its verified camera")
            u, v = np.floor(uv).astype(int).T
            good[hit] &= mask[v, u]
        xyz = xyz[good]
        if len(xyz) != record["points"]:
            raise ValueError("Fixed source view tracks changed")
        return frame.canonical(xyz)
    raise ValueError("Expected input data")


def source_arrays(np, previous, split):
    obs, surfaces = [], []
    with ExitStack() as stack:
        members = open_parts(stack)
        seq = json.loads(gzip.decompress(read_member(members, "toybus/sequence_annotations.jgz")))
        by_name = {s["sequence_name"]: s for s in seq}
        for old in split["train"]:
            name = old["instance"]
            record = previous["source"][name]
            if record["status"] != "selected":
                continue
            frame = data_frame(np, record)
            observed = observation(np, old, record, frame, True)
            data, names, views = load_object(old)
            ref = reference(np, members, by_name[name], data, names, views, np.random.default_rng(121))
            cloud = frame.canonical(ref)
            obs.append(observed[np.random.default_rng(200).choice(len(observed), 128, replace=len(observed) < 128)])
            surfaces.append(cloud[np.random.default_rng(122).permutation(len(ref))[:4096]])
            print("source", name, len(observed), len(ref), flush=True)
    return np.asarray(obs, dtype=np.float32), np.asarray(surfaces, dtype=np.float32)


def score_model(torch):
    from torch import nn

    class ConditionalScore(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Sequential(nn.Linear(3, 64), nn.SiLU(), nn.Linear(64, 32))
            self.score = nn.Sequential(nn.Linear(36, 64), nn.SiLU(), nn.Linear(64, 64),
                                       nn.SiLU(), nn.Linear(64, 3))

        def forward(self, xyz, sigma, partial):
            context = self.encoder(partial).amax(dim=1).unsqueeze(1)
            return self.score(torch.cat((xyz, sigma.log(), context.expand(-1, xyz.shape[1], -1)), -1))

    return ConditionalScore()


def fit(torch, observed, surfaces, *, context_ids=None):
    torch.manual_seed(0)
    model = score_model(torch)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    rng = torch.Generator().manual_seed(3)
    obs, clean = map(torch.from_numpy, (observed, surfaces))
    levels = torch.tensor(SIGMAS)
    candidates = torch.as_tensor(context_ids) if context_ids is not None else None
    trace = []
    for step in range(1, FIT_STEPS+1):
        ids = torch.randint(len(clean), (6,), generator=rng)
        idx = torch.randint(clean.shape[1], (6, 128), generator=rng)
        contexts = ids
        if candidates is not None:
            choices = torch.rand((len(ids),), generator=rng)
            valid_counts = (candidates[ids] >= 0).sum(dim=1)
            contexts = candidates[ids, (choices * valid_counts).long()]
        target = clean[contexts[:, None], idx]
        sigma = levels[torch.randint(len(levels), (6, 128, 1), generator=rng)]
        noise = torch.randn(target.shape, generator=rng)
        loss = (model(target + sigma * noise, sigma, obs[contexts]) - noise).square().sum(-1).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite DSM loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step == 1 or step % 200 == 0:
            trace.append({"step": step, "train_dsm": loss.item()})
    return model.eval(), trace


def coverage_candidates(np, rng, observed, parents, surfaces, frame, views, masks, box):
    from scipy.ndimage import gaussian_filter
    from scipy.spatial import cKDTree

    lo, hi = box
    grid = np.zeros((GRID,) * 3)
    for surface in surfaces:
        idx = np.floor((surface-lo) / (hi-lo) * GRID).astype(int)
        idx = idx[((idx >= 0) & (idx < GRID)).all(axis=1)]
        np.add.at(grid, tuple(idx.T), 1 / len(surface))
    density = gaussian_filter(grid, .8).ravel()
    cells = np.flatnonzero(density > 0)
    centers = lo + (np.stack(np.unravel_index(cells, grid.shape), -1) + .5) / GRID * (hi-lo)
    occupied = cKDTree(frame.canonical(parents)).query(centers)[0]
    deficit = .1 + .9 * np.clip(occupied / .35, 0., 1.)
    weights = density[cells] * deficit
    selection = rng.choice(cells, PROPOSALS, p=weights / weights.sum())
    proposals = lo + (np.stack(np.unravel_index(selection, grid.shape), -1)
                      + rng.random((PROPOSALS, 3))) / GRID * (hi-lo)
    return select_points(np, proposals, observed, frame, box, views, masks,
                         cKDTree(frame.canonical(observed)))[0]


def refine(np, torch, model, coords, observed):
    target = torch.from_numpy(coords.astype(np.float32))
    partial = torch.from_numpy(observed.astype(np.float32))[None]
    with torch.inference_mode():
        value = target[None].clone()
        for level in SIGMAS:
            sigma = torch.full((*value.shape[:2], 1), level)
            value -= DRIFT * sigma * model(value, sigma, partial)
    shift = value.numpy()[0] - target.numpy()
    scale = np.minimum(1., MAX_MOVE / np.maximum(np.linalg.norm(shift, axis=1), 1e-12))
    return coords + shift * scale[:, None]


def matched(np, rng, base, score, observed, frame, cameras, masks, box):
    from scipy.spatial import cKDTree

    length = np.linalg.norm(score-base, axis=-1)
    e = rng.standard_normal((COUNT, 32, 3))
    random = base[:, None, :] + e / np.linalg.norm(e, axis=2, keepdims=True) * length[:, None, None]
    lo, hi = box
    tree = cKDTree(frame.canonical(observed))

    def feasible(xyz):
        return (((xyz >= lo) & (xyz <= hi)).all(axis=1)
                & (tree.query(xyz)[0] >= SPACING)
                & geometric_support(np, frame.world(xyz), observed, cameras, masks, frame.scale))

    score_ok = feasible(score)
    random_ok = feasible(random.reshape(-1, 3)).reshape(COUNT, 32)
    n, d = base.copy(), base.copy()
    for i in np.flatnonzero(score_ok):
        other = np.arange(COUNT) != i
        if np.min(np.linalg.norm(n[other]-score[i], axis=1)) < SPACING:
            continue
        for candidate in random[i, random_ok[i]]:
            if np.min(np.linalg.norm(d[other]-candidate, axis=1)) >= SPACING:
                n[i], d[i] = score[i], candidate
                break
    np.testing.assert_allclose(np.linalg.norm(n-base, axis=1), np.linalg.norm(d-base, axis=1),
                               rtol=0, atol=1e-12)
    return n, d


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    np = configure_local_dependencies()
    import cv2
    import torch

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    start = perf_counter()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    earlier = ROOT / "runs/co3dv2_toybus_shape_prior_cpu_20261124"
    gpu = ROOT / "runs/co3dv2_toybus_shape_prior_gpu_20261124"
    previous = json.loads((earlier / "config.json").read_text())
    split = json.loads((TRANSFER / "config.json").read_text())["objects"]
    used = {name for name, r in previous["validation"].items() if r["status"] == "selected"}
    if used & {o["instance"] for o in (*split["train"], *split["test"])}:
        raise ValueError("Target object in source or reserved test list")
    observed, surfaces = source_arrays(np, previous, split)
    model, history = fit(torch, observed, surfaces)
    torch.save(model.state_dict(), out / "conditional_score.pth")
    previous.update({"base_run": file_record(earlier / "config.json"),
                     "code": file_record(Path(__file__).resolve()), "fit_steps": FIT_STEPS,
                     "sigmas": SIGMAS, "drift": DRIFT, "total_move_cap": MAX_MOVE})
    write_json(out / "config.json", previous)
    rows = []
    for old in split["validation"]:
        name = old["instance"]
        if name not in used:
            continue
        record = previous["validation"][name]
        frame = data_frame(np, record)
        data, _, cameras = load_object(old)
        masks = [load_mask(data / "masks" / view) for view in record["input"]]
        views = [cameras[view] for view in record["input"]]
        proof = json.loads((gpu / name / "completed.json").read_text())
        attempt = ROOT / proof["attempt"]
        checkpoint = attempt / "common.pth"
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["iteration"] != 600:
            raise ValueError("Expected the input-only 600-step model")
        parent = state["gaussian"][1].detach().numpy()
        base_path = earlier / name
        folder = out / name
        folder.mkdir()
        with np.load(base_path / "observed.npz") as saved:
            points = saved["xyz"]
            np.savez_compressed(folder / "observed.npz", xyz=points, rgb=saved["rgb"])
        inputs = frame.canonical(points)
        encoded = inputs[np.random.default_rng(200).choice(len(points), 128, replace=len(points) < 128)]
        selection = json.loads((base_path / "selection.json").read_text())
        pending = []
        for seed in SEEDS:
            bounds = np.asarray(selection[str(seed)]["bounds"])
            with np.load(base_path / f"seed_{seed}_proposals.npz") as prior:
                v = frame.canonical(prior["V"])
            c = coverage_candidates(np, np.random.default_rng(seed), points, parent, surfaces, frame, views, masks, bounds)
            if len(c) != COUNT:
                raise ValueError(f"{name} seed {seed}: matched coverage budget failed ({len(c)})")
            n, d = matched(np, np.random.default_rng(100+seed), c, refine(np, torch, model, c, encoded),
                           points, frame, views, masks, bounds)
            proposals = dict(zip(GROUPS, (v, c, n, d)))
            np.savez_compressed(folder / f"seed_{seed}_proposals.npz",
                                **{key: frame.world(xyz) for key, xyz in proposals.items()})
            pending.append((seed, proposals, int(np.any(n != c, axis=1).sum())))
        write_json(folder / "provenance.json", {"coverage_checkpoint": file_record(checkpoint)})
        # Development surface is not read until every proposal for this object is saved.
        with np.load(base_path / "evaluation_reference.npz") as target:
            ref, unseen = frame.canonical(target["xyz"]), target["unseen"]
        for seed, proposals, moved in pending:
            for label, xyz in proposals.items():
                rows.append({"object": name, "seed": seed, "arm": label, "added": len(xyz),
                             "paired_moved": moved, **metrics(np, ref, inputs, xyz, unseen)})
        print("scored", name, "moved", [p[2] for p in pending], flush=True)
    with (out / "per_seed.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    by_object = {name: {arm: {m: mean(r[m] for r in rows if r["object"] == name and r["arm"] == arm)
                              for m in ("unseen_recall", "added_precision", "f_score", "chamfer_l1")}
                        for arm in GROUPS} for name in sorted(used)}
    def passes(method, controls):
        return sum(all(values[method]["unseen_recall"] > values[base]["unseen_recall"]
                       and values[method]["added_precision"] >= values[base]["added_precision"]
                       for base in controls) for values in by_object.values()) >= 2
    result = {"by_object": by_object, "geometry_gate": {"coverage": passes("C", ["V"]),
                                                        "ncsn": passes("N", ["C", "D"])},
              "train_dsm": history, "checkpoint": file_record(out / "conditional_score.pth"),
              "wall_seconds": perf_counter() - start}
    write_json(out / "results.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
