"""Compare correct and swapped Toybus E conditions on the same frozen Voxel starts."""

from argparse import ArgumentParser
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import numpy as np
import torch

import co3d_e2_voxel_refinement as refinement
from ncsn.conditional_points import SIGMAS, STEP_FACTOR, langevin_step


base, ev, gate = refinement.base, refinement.ev, refinement.gate
OUT = base.OUT / "voxel_e_condition_swap"
SIGMA = SIGMAS[refinement.BRANCH_LEVEL]
ARMS = ("voxel", "correct", "swapped")
METRICS = ("deficit_recall", "generated_precision", "generated_to_ref_mean")
# Within each seed, each Validation object supplies the wrong condition once.
DONOR_OFFSETS = {0: 1, 1: 4, 2: 7}


def drift(model, context, initial):
    sigma = initial.new_full((1,), SIGMA)
    zero = torch.zeros_like(initial)
    points = initial
    for _ in range(refinement.STEPS):
        points = langevin_step(points, model.predict(points, sigma, context), sigma, zero)
    return points[0].cpu().numpy()


@torch.inference_mode()
def run(out, device):
    started = perf_counter()
    source = refinement.OUT
    config = base.read(source / "config.json")
    archived = base.read(source / "frozen_proposals.json")
    if (base.read(source / "completion.json")["status"] != "complete"
            or config["split"] != "validation" or config["seeds"] != list(ev.SEEDS)
            or (config["steps"], config["sigma"], config["step_factor"], config["stochastic_term"])
            != (refinement.STEPS, SIGMA, STEP_FACTOR, 0)):
        raise ValueError("Expected the completed Validation Voxel refinement experiment")
    base.checked(config["gate"])
    manifest = base.read(base.checked(config["manifest"]))
    entries = {entry["object"]: entry for entry in manifest["objects"] if entry["split"] == "validation"}
    names = list(entries)
    records = {(row["object"], row["seed"]): row for row in archived}
    expected = {(name, seed) for name in names for seed in ev.SEEDS}
    if (len(names) != 10 or names != config["objects"] or len(archived) != len(expected)
            or set(records) != expected or set(DONOR_OFFSETS) != set(ev.SEEDS)):
        raise ValueError("Unexpected Validation object and seed grid")

    model = gate.model(base.checked(config["checkpoint"]), conditional=True,
                       state_key="model", expected_arm="E", device=device)
    known, contexts = {}, {}
    for name, entry in entries.items():
        observation, _, known[name] = base.observations(entry)
        contexts[name] = model.encode(ev.batch_condition([observation], device))

    out.mkdir(parents=True, exist_ok=False)
    base.write_json(out / "config.json", dict(
        split="validation", objects=names, seeds=list(ev.SEEDS), arms=list(ARMS), point_count=ev.K,
        steps=refinement.STEPS, sigma=SIGMA, step_factor=STEP_FACTOR, stochastic_term=0,
        donor_offsets=DONOR_OFFSETS, checkpoint=config["checkpoint"], manifest=config["manifest"],
        source=base.file_record(source / "frozen_proposals.json"),
        runner=base.file_record(Path(__file__).resolve()),
        gpu=torch.cuda.get_device_name(device), torch=str(torch.__version__), cuda=torch.version.cuda,
        scored_before_filter=True, reference_used_for_proposals=False, primary_metric="deficit_recall"))

    frozen = []
    for index, name in enumerate(names):
        for seed in ev.SEEDS:
            record = records[name, seed]
            with np.load(base.checked(record["voxel"])) as data:
                voxel = data["xyz"]
            with np.load(base.checked(record["file"])) as previous:
                np.testing.assert_array_equal(voxel, previous["raw_voxel"])
            donor = names[(index + DONOR_OFFSETS[seed]) % len(names)]
            initial = torch.from_numpy(voxel).unsqueeze(0).to(device)
            placements = dict(voxel=voxel, correct=drift(model, contexts[name], initial),
                              swapped=drift(model, contexts[donor], initial))
            for arm, points in placements.items():
                if points.shape != (ev.K, 3) or points.dtype != np.float32 or not np.isfinite(points).all():
                    raise ValueError(f"Invalid coordinates for {name}/{seed}/{arm}")
            path = out / f"{name}_seed{seed}.npz"
            np.savez_compressed(path, **placements)
            frozen.append(dict(object=name, seed=seed, donor=donor, voxel=record["voxel"],
                               file=base.file_record(path)))
        print(f"Frozen conditions: {name}", flush=True)
    base.write_json(out / "frozen_proposals.json", frozen)

    targets = {}
    for name, entry in entries.items():
        with np.load(base.checked(entry["target"])) as data:
            targets[name] = data["target"]
    rows = []
    for record in frozen:
        name, seed, donor = (record[key] for key in ("object", "seed", "donor"))
        with np.load(base.checked(record["file"])) as points:
            for arm in ARMS:
                coords = points[arm]
                metrics = ev.geometry(known[name], targets[name], coords)
                if metrics["deficit_recall"] is None:
                    raise ValueError(f"No deficit points to score: {name}")
                rows.append(dict(object=name, seed=seed, arm=arm, scored_count=len(coords),
                                 condition_object={"voxel": "", "correct": name, "swapped": donor}[arm],
                                 mean_displacement=float(np.linalg.norm(coords - points["voxel"], axis=1).mean()),
                                 **metrics))
    base.csv_rows(out / "per_seed.csv", rows)

    object_rows = []
    comparisons = []
    paired = {(row["object"], row["seed"], row["arm"]): row for row in rows}
    for arm, control in (("correct", "swapped"), ("correct", "voxel"), ("swapped", "voxel")):
        for metric in METRICS:
            metric_rows = []
            for name in names:
                a, b = (mean(paired[name, seed, key][metric] for seed in ev.SEEDS) for key in (arm, control))
                metric_rows.append(dict(object=name, arm=arm, baseline=control, metric=metric,
                                        arm_mean=a, baseline_mean=b, delta=a - b))
            object_rows.extend(metric_rows)
            differences = [row["delta"] for row in metric_rows]
            sign = -1 if metric == "generated_to_ref_mean" else 1
            comparisons.append(dict(arm=arm, baseline=control, metric=metric, paired_objects=len(names),
                                    arm_mean=mean(row["arm_mean"] for row in metric_rows),
                                    baseline_mean=mean(row["baseline_mean"] for row in metric_rows),
                                    mean_delta=mean(differences), median_delta=median(differences),
                                    wins=sum(sign * delta > 0 for delta in differences),
                                    ties=sum(delta == 0 for delta in differences)))
    base.csv_rows(out / "per_object.csv", object_rows)
    base.csv_rows(out / "paired_comparison.csv", comparisons)
    base.write_json(out / "completion.json", dict(status="complete", conditions=len(frozen),
                                                  rows=len(rows), seconds=perf_counter() - started))
    print(f"Complete: {out / 'paired_comparison.csv'}", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT, help="New output directory inside the repository")
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(base.ROOT):
        parser.error("The output directory must be inside the repository.")
    if not torch.cuda.is_available():
        parser.error("Run this comparison in the GPU terminal with CUDA available.")
    run(output, torch.device("cuda", torch.cuda.current_device()))


if __name__ == "__main__":
    main()
