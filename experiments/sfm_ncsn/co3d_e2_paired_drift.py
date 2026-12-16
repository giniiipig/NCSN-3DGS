"""Measure the stochastic ALD term at the saved Toybus E reference-near starts."""

from argparse import ArgumentParser
import csv
from pathlib import Path
from statistics import mean
from time import perf_counter

import co3d_e2_oracle_score as base
from co3d_e2_eval import THRESHOLD, draw_seed
from co3d_e2_final_e_gate import model
from co3d_e2_paired_start import FIELDS, OUT as START_OUT, measure
from ncsn.conditional_points import SIGMAS, STEPS_PER_LEVEL, STEP_FACTOR, langevin_step

import numpy as np
import torch


OUT = base.OUT / "paired_drift_diagnostic"


def evolve(score_model, context, initial, sigma, prior_draws, name, seed):
    rng = torch.Generator(device=initial.device).manual_seed(draw_seed(name, "anchor", seed, 0))
    # Skip the initial independent draw and updates before the saved branch.
    for _ in range(prior_draws):
        torch.randn(initial.shape, device=initial.device, generator=rng)
    width = initial.new_full((1,), sigma)
    zero = torch.zeros_like(initial)
    original = drift = initial
    for _ in range(STEPS_PER_LEVEL):
        noise = torch.randn(initial.shape, device=initial.device, generator=rng)
        original = langevin_step(original, score_model.predict(original, width, context), width, noise)
        drift = langevin_step(drift, score_model.predict(drift, width, context), width, zero)
    return original, drift


@torch.inference_mode()
def run(out, device):
    previous = base.read(START_OUT / "config.json")
    if (previous["split"] != "validation" or not previous["shared_noise"] or previous["test_opened"]
            or base.read(START_OUT / "completion.json")["status"] != "complete"):
        raise ValueError("Requires a completed, shared-noise Validation source run")
    protocol = previous["protocol"]
    branch = previous["branch_level"]
    sigma = previous["branch_sigma"]
    if (branch != 5 or sigma != SIGMAS[branch] or protocol["sigmas"] != list(SIGMAS)
            or protocol["ald_steps"] != STEPS_PER_LEVEL or protocol["ald_step_factor"] != STEP_FACTOR
            or protocol["K"] != base.K or protocol["threshold"] != THRESHOLD):
        raise ValueError("Saved sampler or metric settings differ")
    base.checked(previous["runner"])
    base.checked(previous["gate"])
    manifest = base.checked(previous["manifest"])
    checkpoint = base.checked(previous["checkpoint"])
    dataset = base.datasets(manifest.parent, "validation")
    seeds = previous["seeds"]
    objects = [name for name, _, _ in dataset]
    if len(objects) != 10 or objects != previous["objects"] or seeds != [0, 1, 2]:
        raise ValueError("Unexpected fixed Validation grid")
    with (START_OUT / "per_level.csv").open() as stream:
        stored = {(row["object"], int(row["seed"])): row for row in csv.DictReader(stream)
                  if row["arm"] == "reference_near" and row["stage"] == "level_end"
                  and int(row["level"]) == branch}
    if set(stored) != {(name, seed) for name in objects for seed in seeds}:
        raise ValueError("The stochastic branch comparison rows are incomplete")
    score_model = model(checkpoint, conditional=True, state_key="model", expected_arm="E", device=device)
    starts = {(name, seed): base.file_record(START_OUT / f"{name}_seed{seed}.npz")
              for name in objects for seed in seeds}

    out.mkdir(parents=True, exist_ok=False)
    base.write_json(out / "config.json", dict(
        split="validation", objects=objects, seeds=seeds, checkpoint=previous["checkpoint"],
        manifest=previous["manifest"], gate=previous["gate"], source=base.file_record(START_OUT / "config.json"),
        source_metrics=base.file_record(START_OUT / "per_level.csv"), starts=list(starts.values()),
        runner=base.file_record(Path(__file__).resolve()), gpu=torch.cuda.get_device_name(device),
        torch=str(torch.__version__), cuda=torch.version.cuda, branch_sigma=sigma, steps=STEPS_PER_LEVEL,
        point_count=base.K, step_factor=STEP_FACTOR, threshold=THRESHOLD, test_opened=False))
    started = perf_counter()
    pairs = []
    for name, item, pool in dataset:
        context = score_model.encode(base.batch_condition([item], device))
        reference = torch.from_numpy(pool).to(device)
        for seed in seeds:
            with np.load(base.checked(starts[name, seed])) as archive:
                positions = archive["reference_near_start"]
            if positions.shape != (base.K, 3) or positions.dtype != np.float32:
                raise ValueError(f"Invalid saved start: {name}/{seed}")
            initial = torch.from_numpy(positions).unsqueeze(0).to(device)
            stochastic, drift = evolve(score_model, context, initial, sigma,
                                        1 + branch * STEPS_PER_LEVEL, name, seed)
            before = measure(initial, reference)
            control = measure(stochastic, reference)
            changed = measure(drift, reference)
            row = dict(object=name, seed=seed)
            for field in FIELDS:
                row.update({f"start_{field}": before[field], f"stochastic_{field}": control[field],
                            f"drift_{field}": changed[field],
                            f"drift_minus_stochastic_{field}": changed[field] - control[field],
                            f"stochastic_replay_error_{field}": control[field] - float(stored[name, seed][field])})
            pairs.append(row)
            np.savez_compressed(out / f"{name}_seed{seed}.npz", start=positions,
                                stochastic=stochastic[0].cpu().numpy(), drift=drift[0].cpu().numpy())
        print(f"{name}: {len(seeds)} paired branches complete", flush=True)

    base.csv_rows(out / "paired.csv", pairs)
    means = {key: mean(row[key] for row in pairs) for key in pairs[0] if key not in ("object", "seed")}
    max_replay_error = {field: max(abs(row[f"stochastic_replay_error_{field}"]) for row in pairs)
                        for field in FIELDS}
    base.checked(previous["gate"])
    base.write_json(out / "summary.json", {"pairs": len(pairs), "means": means,
                                         "max_abs_stochastic_replay_error": max_replay_error})
    base.write_json(out / "completion.json", {"status": "complete", "pairs": len(pairs),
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
