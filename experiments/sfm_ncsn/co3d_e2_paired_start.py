"""Compare two starting point sets with the frozen Toybus E checkpoint on CUDA."""

from argparse import ArgumentParser
from pathlib import Path
from statistics import mean
from time import perf_counter

import co3d_e2_oracle_score as base
from co3d_e2_eval import THRESHOLD, draw_seed
from co3d_e2_final_e_gate import OUT as GATE, model
from ncsn.conditional_points import SIGMAS, STEPS_PER_LEVEL, STEP_FACTOR, langevin_step

import numpy as np
import torch


OUT = base.OUT / "paired_start_diagnostic"
BRANCH_LEVEL = 5  # Start of sigma ~= 0.449, after five unchanged levels.
ARMS = ("independent_path", "reference_near")
FIELDS = ("mean_distance", "p90_distance", "precision", "deficit_recall")


def measure(points, reference):
    if not torch.isfinite(points).all():
        raise FloatingPointError("Nonfinite generated coordinates")
    distances = torch.cdist(points[0], reference, compute_mode="donot_use_mm_for_euclid_dist")
    generated = distances.amin(dim=1)
    covered = distances.amin(dim=0)
    values = (generated.mean(), torch.quantile(generated, .90),
              (generated <= THRESHOLD).float().mean(), (covered <= THRESHOLD).float().mean())
    return dict(zip(FIELDS, (float(value) for value in values), strict=True))


def paired_paths(score_model, context, reference, name, seed, device):
    seed_independent = draw_seed(name, "anchor", seed, 0)
    rng = torch.Generator(device=device).manual_seed(seed_independent)
    paths = {"independent_path": torch.randn((1, base.K, 3), device=device, generator=rng) * SIGMAS[0]}
    records, coordinates = [], {}
    for level, sigma in enumerate(SIGMAS):
        if level == BRANCH_LEVEL:
            probe_seed = draw_seed(name, "paired_start_reference", seed, 0)
            probe = torch.Generator(device=device).manual_seed(probe_seed)
            count = len(reference)
            if count >= base.K:
                indices = torch.randperm(count, device=device, generator=probe)[:base.K]
            else:
                indices = torch.randint(count, (base.K,), device=device, generator=probe)
            clean = reference[indices]
            eps = torch.randn(clean.shape, device=device, generator=probe)
            paths["reference_near"] = (clean + sigma * eps).unsqueeze(0)
            for arm, points in paths.items():
                records.append(dict(object=name, seed=seed, arm=arm, stage="start", level=level,
                                    sigma=sigma, **measure(points, reference)))
                coordinates[f"{arm}_start"] = points[0].cpu().numpy()
        width = paths["independent_path"].new_full((1,), sigma)
        for _ in range(STEPS_PER_LEVEL):
            noise = torch.randn((1, base.K, 3), device=device, generator=rng)
            for arm, points in paths.items():
                prediction = score_model.predict(points, width, context)
                paths[arm] = langevin_step(points, prediction, width, noise)
        if level >= BRANCH_LEVEL:
            stage = "final" if level == len(SIGMAS) - 1 else "level_end"
            for arm, points in paths.items():
                records.append(dict(object=name, seed=seed, arm=arm, stage=stage, level=level,
                                    sigma=sigma, **measure(points, reference)))
                if stage == "final":
                    coordinates[f"{arm}_final"] = points[0].cpu().numpy()
    return records, coordinates


@torch.inference_mode()
def run(out, device):
    gate_config = base.read(GATE / "config.json")
    gate_record = base.file_record(GATE / "gate.json")
    manifest = base.checked(gate_config["manifest"])
    checkpoint = base.checked(gate_config["models"]["conditional_E"])
    gate_protocol = gate_config["protocol"]
    if (gate_protocol["sigmas"] != list(SIGMAS) or gate_protocol["ald_steps"] != STEPS_PER_LEVEL
            or gate_protocol["ald_step_factor"] != STEP_FACTOR or gate_protocol["K"] != base.K
            or gate_protocol["threshold"] != THRESHOLD):
        raise ValueError("Sampler or metric settings differ from the frozen gate")
    seeds = gate_protocol["evaluation_seeds"]
    dataset = base.datasets(manifest.parent, "validation")
    objects = [name for name, _, _ in dataset]
    if len(objects) != 10 or objects != gate_config["objects"] or seeds != [0, 1, 2]:
        raise ValueError("Unexpected fixed Validation grid")
    score_model = model(checkpoint, conditional=True, state_key="model", expected_arm="E", device=device)

    out.mkdir(parents=True, exist_ok=False)
    base.write_json(out / "config.json", dict(
        split="validation", objects=objects, seeds=seeds,
        checkpoint=gate_config["models"]["conditional_E"], manifest=gate_config["manifest"],
        gate=gate_record, runner=base.file_record(Path(__file__).resolve()),
        torch=str(torch.__version__), cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(device),
        protocol=gate_protocol, branch_level=BRANCH_LEVEL, branch_sigma=SIGMAS[BRANCH_LEVEL],
        branch_stage="before first update at branch sigma", shared_noise=True,
        subset="one raw draw of 128 candidates per arm and seed", test_opened=False))

    started = perf_counter()
    rows = []
    for name, item, pool in dataset:
        context = score_model.encode(base.batch_condition([item], device))
        reference = torch.from_numpy(pool).to(device)
        for seed in seeds:
            pair_rows, coordinates = paired_paths(score_model, context, reference, name, seed, device)
            rows.extend(pair_rows)
            np.savez_compressed(out / f"{name}_seed{seed}.npz", **coordinates)
        print(f"{name}: {len(seeds)} paired starts complete", flush=True)

    base.csv_rows(out / "per_level.csv", rows)
    paired = []
    for name in objects:
        for seed in seeds:
            values = {(r["arm"], r["stage"]): r for r in rows
                      if r["object"] == name and r["seed"] == seed and r["stage"] in ("start", "final")}
            row = dict(object=name, seed=seed)
            for field in FIELDS:
                for arm in ARMS:
                    for stage in ("start", "final"):
                        row[f"{arm}_{stage}_{field}"] = values[arm, stage][field]
                row[f"near_minus_independent_final_{field}"] = (
                    values["reference_near", "final"][field] - values["independent_path", "final"][field])
            paired.append(row)
    base.csv_rows(out / "paired.csv", paired)
    averages = {k: mean(row[k] for row in paired) for k in paired[0] if k not in ("object", "seed")}
    base.checked(gate_record)
    base.write_json(out / "summary.json", {"pairs": len(paired), "means": averages})
    base.write_json(out / "completion.json", {"status": "complete", "pairs": len(paired),
                                             "seconds": perf_counter() - started})
    print(f"Complete: {out / 'summary.json'}", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("Run this diagnostic in the GPU terminal with CUDA available.")
    run(args.output.resolve(), torch.device("cuda", torch.cuda.current_device()))


if __name__ == "__main__":
    main()
