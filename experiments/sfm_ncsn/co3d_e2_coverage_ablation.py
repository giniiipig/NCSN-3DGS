"""Compare the E2 DSM objective with and without a deficit coverage term."""

from argparse import ArgumentParser
from pathlib import Path
from statistics import mean

import co3d_e2_eval as ev
import co3d_e2_final_e_gate as gate
import co3d_e2_score_domain as domain
from co3d_e2_paired_start import BRANCH_LEVEL
from co3d_e2_voxel_refinement import STEPS, placements
import numpy as np
from scipy.spatial import cKDTree
import torch


base = domain.base
ARMS = ("voxel", "dsm", "dsm_coverage")
BANDWIDTH = base.SIGMAS[BRANCH_LEVEL]
WEIGHT = 0.1
METRICS = ("deficit_recall", "generated_precision", "deficit_distance_mean")


def coverage_loss(noisy, prediction, levels, pools):
    """Use reference-to-candidate distances at the inference branch bandwidth."""
    losses = []
    for index, (sigma, pool) in enumerate(zip(levels, pools, strict=True)):
        if sigma == BANDWIDTH:
            estimate = noisy[index] - sigma * prediction[index]
            reference = torch.as_tensor(pool, device=noisy.device, dtype=noisy.dtype)
            distances = torch.cdist(reference, estimate, compute_mode="donot_use_mm_for_euclid_dist")
            losses.append(distances.amin(dim=1).square().mean() / sigma**2)
    if not losses:
        return prediction.new_zeros(())
    return WEIGHT * torch.stack(losses).mean()


def fixed_budget(start, moved, known, supported):
    """Propose ordered replacements, retaining an original point on rejection."""
    tree = cKDTree(known)
    if not np.isfinite(moved).all() or moved.shape != start.shape:
        raise ValueError("Invalid moved candidates")
    mask = (np.linalg.norm(moved, axis=1) <= ev.MAX_NORM) & (tree.query(moved)[0] >= ev.NOVELTY)
    valid = np.flatnonzero(mask)
    mask[valid] = supported(moved[valid]) if len(valid) else False
    result = start.copy()
    for i in np.flatnonzero(mask):
        distances = np.linalg.norm(result - moved[i], axis=1)
        distances[i] = np.inf
        if distances.min() >= ev.NOVELTY:
            result[i] = moved[i]
    return result


@torch.inference_mode()
def evaluate(out, entries, voxel, device, *, arms=ARMS, checkpoint_paths=None, model_arm="E", frozen_placements=None):
    frozen_placements = {} if frozen_placements is None else frozen_placements
    if checkpoint_paths is None:
        checkpoint_paths = {arm: out / arm / "E" / f"step_{base.STEPS}.pth" for arm in arms[1:]}
    models = {
        arm: gate.model(checkpoint_paths[arm], conditional=True, state_key="model",
                        expected_arm=arm if model_arm is None else model_arm, device=device)
        for arm in arms[1:] if arm not in frozen_placements
    }
    proposals = []
    known = {}
    for entry in entries:
        name = entry["object"]
        with np.load(base.checked(entry["observation"])) as saved:
            scene = dict(saved)
        np.testing.assert_array_equal(scene["views"], entry["views"])
        known[name] = scene["xyz"]
        frame, cameras = ev.frame_from_arrays(scene), ev.cameras_from_arrays(scene)
        inputs = ev.batch_condition([ev.encode_input(scene)], device)
        contexts = {arm: model.encode(inputs) for arm, model in models.items()}

        def supported(points):
            return ev.geometric_support(np, frame.world(points), scene["world"], cameras, scene["masks"], frame.scale)

        for seed in ev.SEEDS:
            with np.load(base.checked(voxel[name, seed])) as saved:
                start = saved["xyz"]
            if start.shape != (ev.K, 3) or not np.isfinite(start).all():
                raise ValueError(f"Invalid Voxel start: {name}/{seed}")
            points = {"voxel": start}
            for arm, records in frozen_placements.items():
                with np.load(base.checked(records[name, seed])) as saved:
                    np.testing.assert_array_equal(start, saved["voxel"])
                    points[arm] = saved[arm]
                if points[arm].shape != (ev.K, 3) or not np.isfinite(points[arm]).all():
                    raise ValueError(f"Invalid archived candidates: {name}/{seed}/{arm}")
            for arm, model in models.items():
                moved = placements(model, contexts[arm], start, name, seed, device)[0]["voxel_e24"]
                points[arm] = fixed_budget(start, moved, known[name], supported)
            path = out / f"{name}_seed{seed}.npz"
            np.savez_compressed(path, **points)
            proposals.append(dict(object=name, seed=seed, file=base.file_record(path)))
    base.write_json(out / "frozen_proposals.json", proposals)

    targets = {}
    for entry in entries:
        with np.load(base.checked(entry["target"])) as saved:
            targets[entry["object"]] = saved["target"]
    rows, per_object = [], []
    for record in proposals:
        name, seed = record["object"], record["seed"]
        with np.load(base.checked(record["file"])) as saved:
            for arm in arms:
                points = saved[arm]
                if points.shape != (ev.K, 3):
                    raise ValueError(f"Candidate budget differs: {name}/{seed}/{arm}")
                rows.append(dict(object=name, seed=seed, arm=arm, n_added=len(points),
                                 moved=int(np.any(points != saved["voxel"], axis=1).sum()),
                                 **ev.geometry(known[name], targets[name], points)))
    names = list(targets)
    for name in names:
        for arm in arms:
            group = [r for r in rows if r["object"] == name and r["arm"] == arm]
            if {r["seed"] for r in group} != set(ev.SEEDS):
                raise ValueError(f"Incomplete Validation seeds: {name}/{arm}")
            per_object.append(dict(object=name, arm=arm, **{m: mean(r[m] for r in group) for m in METRICS}))
    index = {(r["object"], r["arm"]): r for r in per_object}
    contrasts = []
    for baseline in arms[:2]:
        for metric in METRICS:
            deltas = [index[n, arms[-1]][metric] - index[n, baseline][metric] for n in names]
            direction = -1 if metric == "deficit_distance_mean" else 1
            contrasts.append(dict(baseline=baseline, metric=metric, objects=len(deltas),
                                  delta=mean(deltas), wins=sum(direction*d > 0 for d in deltas),
                                  exclude_best=mean(sorted(deltas, key=lambda d: direction*d)[:-1])))
    base.csv_rows(out / "per_seed.csv", rows)
    base.csv_rows(out / "per_object.csv", per_object)
    base.csv_rows(out / "paired_comparison.csv", contrasts)
    checks = {(row["baseline"], row["metric"]): row for row in contrasts}
    supported = all(
        checks[baseline, "deficit_recall"]["delta"] > 0
        and checks[baseline, "deficit_recall"]["exclude_best"] > 0
        and checks[baseline, "deficit_recall"]["wins"] > len(names) / 2
        and checks[baseline, "generated_precision"]["delta"] >= 0
        for baseline in arms[:2]
    )
    return len(rows), supported


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=base.OUT / "coverage_ablation")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("Run in the user GPU terminal with CUDA available.")
    out = args.output.resolve()
    if out.exists():
        parser.error("Use a fresh output directory.")
    torch.set_num_threads(1)
    manifest_path = base.OUT / "manifest.json"
    manifest = base.file_record(manifest_path)
    config = base.read(gate.OUT / "config.json")
    original = base.read(domain.OUT / "config.json")
    train = base.datasets(base.OUT, "train")
    entries = [e for e in base.read(manifest_path)["objects"] if e["split"] == "validation"]
    names = [e["object"] for e in entries]
    source = gate.OUT / "frozen_proposals.json"
    voxel = {(r["object"], r["seed"]): r["proposal"] for r in base.read(source)
             if r["arm"] == "deficit_voxel"}
    if (len(train) != 95 or len(set(names)) != 10 or names != config["objects"]
            or config["manifest"] != manifest or original["manifest"] != manifest
            or config["protocol"] != base.PROTOCOL or original["protocol"] != base.PROTOCOL
            or set(voxel) != {(name, seed) for name in names for seed in ev.SEEDS}):
        raise ValueError("Expected the frozen E2 Train/Validation protocol")
    base.checked(config["proposal_filter"])
    trajectories, radius, seeds, files = domain.frozen_inputs({name for name, _, _ in train})
    if files != original["frozen_inputs"]:
        raise ValueError("E2 training trajectories differ")
    out.mkdir(parents=True)
    base.write_json(out / "config.json", dict(
        protocol=base.PROTOCOL, manifest=manifest, trajectories=files, voxel=base.file_record(source),
        runner=base.file_record(Path(__file__).resolve()), training=base.file_record(Path(domain.__file__).resolve()),
        coverage_weight=WEIGHT, coverage_sigma=BANDWIDTH, steps=base.STEPS, drift_steps=STEPS,
        budget=ev.K, split="validation", test_opened=False, gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__), cuda=torch.version.cuda))
    stage = "train"
    try:
        for arm, auxiliary in (("dsm", None), ("dsm_coverage", coverage_loss)):
            print(f"Training {arm}", flush=True)
            (out / arm).mkdir()
            domain.train(out / arm, "E", train, trajectories, radius, seeds, coverage_loss=auxiliary)
        stage = "validation"
        rows, supported = evaluate(out, entries, voxel, torch.device(domain.DEVICE))
    except BaseException:
        base.write_json(out / "completion.json", dict(status="failed", stage=stage))
        raise
    base.write_json(out / "completion.json", dict(
        status="complete", rows=rows, exploratory_coverage_criteria_met=supported))
    print(f"Results: {out / 'paired_comparison.csv'}", flush=True)


if __name__ == "__main__":
    main()
