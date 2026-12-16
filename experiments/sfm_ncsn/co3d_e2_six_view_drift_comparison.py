"""Compare three frozen E samplers and Deficit Voxel in actual six-view inference."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import mean
from time import perf_counter

import co3d_e2_eval as ev
import co3d_e2_final_e_gate as gate
from co3d_e2_paired_start import BRANCH_LEVEL
from ncsn.conditional_points import SIGMAS, STEPS_PER_LEVEL, langevin_step

import numpy as np
import torch
from scipy.spatial import cKDTree


base = gate.base
OUT = base.OUT / "six_view_drift_comparison"
E_ARMS = ("E_stochastic16", "E_drift16", "E_drift24")
ARMS = (*E_ARMS, "deficit_voxel")
CONTRASTS = (("E_drift24", "deficit_voxel"), ("E_drift24", "E_drift16"),
             ("E_drift16", "E_stochastic16"), ("E_stochastic16", "deficit_voxel"))
METRICS = ("deficit_recall", "generated_precision", "generated_to_ref_mean", "generated_to_ref_p90")
DISTANCES = {"generated_to_ref_mean", "generated_to_ref_p90"}
PANELS = ("raw_first128", "matched_accepted", "full128")


def sample_variants(score_model, context, seed, device):
    rng = torch.Generator(device=device).manual_seed(seed)
    common = torch.randn((1, ev.K, 3), device=device, generator=rng) * SIGMAS[0]
    zero = torch.zeros_like(common)
    for level in range(BRANCH_LEVEL):
        width = common.new_full((1,), SIGMAS[level])
        for _ in range(STEPS_PER_LEVEL):
            noise = torch.randn(common.shape, device=device, generator=rng)
            common = langevin_step(common, score_model.predict(common, width, context), width, noise)

    width = common.new_full((1,), SIGMAS[BRANCH_LEVEL])
    original = drift = common
    for _ in range(STEPS_PER_LEVEL):
        noise = torch.randn(common.shape, device=device, generator=rng)
        original = langevin_step(original, score_model.predict(original, width, context), width, noise)
        drift = langevin_step(drift, score_model.predict(drift, width, context), width, zero)
    extended = drift
    for _ in range(24 - STEPS_PER_LEVEL):
        extended = langevin_step(extended, score_model.predict(extended, width, context), width, zero)

    states = dict(zip(E_ARMS, (original, drift, extended), strict=True))
    # Extra deterministic updates consume no draws from the shared CUDA stream.
    for sigma in SIGMAS[BRANCH_LEVEL + 1:]:
        width = common.new_full((1,), sigma)
        for _ in range(STEPS_PER_LEVEL):
            noise = torch.randn(common.shape, device=device, generator=rng)
            for arm, points in states.items():
                states[arm] = langevin_step(points, score_model.predict(points, width, context), width, noise)
    return {arm: points[0].cpu().numpy() for arm, points in states.items()}


def generate_candidates(score_model, scene, name, device):
    context = score_model.encode(ev.batch_condition([ev.encode_input(scene)], device))
    tree = cKDTree(scene["xyz"])
    frame = ev.frame_from_arrays(scene)
    cameras = ev.cameras_from_arrays(scene)

    def supported(points):
        return ev.geometric_support(np, frame.world(points), scene["world"], cameras, scene["masks"], frame.scale)

    for seed in ev.SEEDS:
        kept = {arm: [] for arm in E_ARMS}
        audits = {arm: [] for arm in E_ARMS}
        raw = {}
        for draw in range(ev.DRAWS):
            proposals = sample_variants(score_model, context, ev.draw_seed(name, "anchor", seed, draw), device)
            if not all(points.shape == (ev.K, 3) and np.isfinite(points).all() for points in proposals.values()):
                raise FloatingPointError(f"Invalid generated points: {name}, seed {seed}, draw {draw}")
            if draw == 0:
                raw = proposals
            for arm, points in proposals.items():
                if len(kept[arm]) < ev.K:
                    audit = ev.select_batch(points, tree, kept[arm], supported)
                    audits[arm].append(dict(draw=draw, **audit))
            if all(len(points) == ev.K for points in kept.values()):
                break
        accepted = {arm: np.asarray(points, dtype=np.float32).reshape(-1, 3) for arm, points in kept.items()}
        yield seed, raw, accepted, audits


def evaluate(rows, objects):
    groups = defaultdict(list)
    for row in rows:
        if row["status"] == "ok":
            groups[row["panel"], row["object"], row["arm"]].append(row)
    complete = {key: value for key, value in groups.items() if {r["seed"] for r in value} == set(ev.SEEDS)}
    object_rows = [dict(panel=panel, object=obj, arm=arm, **{
        metric: mean(r[metric] for r in value) for metric in METRICS})
        for (panel, obj, arm), value in complete.items()]
    index = {(r["panel"], r["object"], r["arm"]): r for r in object_rows}
    comparisons = []
    for panel in PANELS:
        for arm, baseline in CONTRASTS:
            pairs = [(index[panel, obj, arm], index[panel, obj, baseline]) for obj in objects
                     if (panel, obj, arm) in index and (panel, obj, baseline) in index]
            for metric in METRICS:
                left, right = [a[metric] for a, _ in pairs], [b[metric] for _, b in pairs]
                differences = [a - b for a, b in zip(left, right, strict=True)]
                improvements = sorted(-delta if metric in DISTANCES else delta for delta in differences)
                comparisons.append(dict(panel=panel, arm=arm, baseline=baseline, metric=metric,
                                        paired_objects=len(pairs), arm_mean=mean(left) if left else None,
                                        baseline_mean=mean(right) if right else None,
                                        delta=mean(differences) if differences else None,
                                        wins=sum(delta > 0 for delta in improvements),
                                        improvement_excluding_best=mean(improvements[:-1]) if len(pairs) > 1 else None))
    return object_rows, comparisons


@torch.inference_mode()
def run(out, device):
    started = perf_counter()
    frozen_config = base.read(gate.OUT / "config.json")
    gate_record = base.file_record(gate.OUT / "gate.json")
    if (base.read(gate.OUT / "completion.json")["status"] != "complete"
            or frozen_config["protocol"] != base.PROTOCOL or frozen_config["split"] != "validation"):
        raise ValueError("Expected the completed, fixed Validation geometry gate")
    base.checked(frozen_config["proposal_filter"])
    manifest = base.read(base.checked(frozen_config["manifest"]))
    entries = [entry for entry in manifest["objects"] if entry["split"] == "validation"]
    objects = [e["object"] for e in entries]
    if len(objects) != 10 or objects != frozen_config["objects"] or len(set(objects)) != 10:
        raise ValueError("Unexpected Validation objects")
    checkpoint = base.checked(frozen_config["models"]["conditional_E"])
    score_model = gate.model(checkpoint, conditional=True, state_key="model", expected_arm="E", device=device)
    frozen_path = gate.OUT / "frozen_proposals.json"
    voxels = {(r["object"], r["seed"]): r for r in base.read(frozen_path) if r["arm"] == "deficit_voxel"}
    if set(voxels) != {(obj, seed) for obj in objects for seed in ev.SEEDS}:
        raise ValueError("Incomplete frozen Deficit Voxel candidates")

    out.mkdir(parents=True, exist_ok=False)
    base.write_json(out / "config.json", dict(
        split="validation", objects=objects, protocol=base.PROTOCOL, arms=list(ARMS), checkpoint=frozen_config["models"]["conditional_E"],
        manifest=frozen_config["manifest"], gate=gate_record, voxel_source=base.file_record(frozen_path),
        proposal_filter=frozen_config["proposal_filter"], runner=base.file_record(Path(__file__).resolve()),
        gpu=torch.cuda.get_device_name(device), torch=str(torch.__version__), cuda=torch.version.cuda,
        branch_sigma=SIGMAS[BRANCH_LEVEL], total_updates=dict(zip(E_ARMS, (192, 192, 200), strict=True)),
        shared_suffix_noise=True, initial="independent Gaussian in the 6-view normalized coordinates",
        reference_used_for_proposals=False, test_opened=False))

    frozen, known_by_object = [], {}
    for entry in entries:
        name = entry["object"]
        with np.load(base.checked(entry["observation"])) as data:
            scene = dict(data)
        np.testing.assert_array_equal(scene["views"], entry["views"])
        known_by_object[name] = scene["xyz"]
        for seed, raw, accepted, audits in generate_candidates(score_model, scene, name, device):
            voxel = voxels[name, seed]
            with np.load(base.checked(voxel["proposal"])) as saved:
                raw["deficit_voxel"], accepted["deficit_voxel"] = saved["raw"][:ev.K], saved["xyz"]
            if raw["deficit_voxel"].shape != (ev.K, 3) or accepted["deficit_voxel"].shape != (ev.K, 3):
                raise ValueError(f"Invalid frozen Voxel budget: {name}, seed {seed}")
            path = out / f"{name}_seed{seed}.npz"
            np.savez_compressed(path, **{f"raw_{k}": v for k, v in raw.items()},
                                **{f"accepted_{k}": v for k, v in accepted.items()})
            frozen.append(dict(object=name, seed=seed, file=base.file_record(path), audits=audits,
                               voxel=voxel["proposal"]))
        print(f"Frozen 6-view candidates: {name}", flush=True)
    base.write_json(out / "frozen_proposals.json", frozen)

    # Read the held-out reference coordinates only after every candidate is frozen.
    targets, rows = {}, []
    for entry in entries:
        with np.load(base.checked(entry["target"])) as data:
            targets[entry["object"]] = data["target"]
    for record in frozen:
        name, seed = record["object"], record["seed"]
        with np.load(base.checked(record["file"])) as saved:
            budget = min(len(saved[f"accepted_{arm}"]) for arm in ARMS)
            for arm in ARMS:
                accepted = saved[f"accepted_{arm}"]
                for panel, points in zip(PANELS, (saved[f"raw_{arm}"], accepted[:budget], accepted), strict=True):
                    status = "ok"
                    if panel == "full128" and len(points) != ev.K:
                        status = "shortfall"
                    elif not len(points):
                        status = "empty"
                    row = dict(panel=panel, object=name, seed=seed, arm=arm, scored_count=len(points),
                               accepted_count=len(accepted), status=status)
                    if status == "ok":
                        row.update(ev.geometry(known_by_object[name], targets[name], points))
                    rows.append(row)
    object_rows, comparisons = evaluate(rows, objects)
    base.csv_rows(out / "per_seed.csv", rows)
    base.csv_rows(out / "per_object.csv", object_rows)
    base.csv_rows(out / "paired_comparison.csv", comparisons)
    base.checked(gate_record)
    fills = {arm: sum(row["status"] == "ok" for row in rows if row["arm"] == arm and row["panel"] == "full128")
             for arm in ARMS}
    base.write_json(out / "completion.json", dict(status="complete", conditions=len(frozen), rows=len(rows),
                                                  filled_128=fills, seconds=perf_counter() - started))
    print(f"Complete: {out / 'paired_comparison.csv'}", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("Run real six-view inference in the GPU terminal with CUDA available.")
    run(args.output.resolve(), torch.device("cuda", torch.cuda.current_device()))


if __name__ == "__main__":
    main()
