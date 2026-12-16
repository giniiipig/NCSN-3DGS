"""Measure Toybus E's score-only trajectories at fixed numbers of updates."""

from argparse import ArgumentParser
from pathlib import Path
from statistics import mean
from time import perf_counter

import co3d_e2_oracle_score as base
from co3d_e2_eval import THRESHOLD
from co3d_e2_final_e_gate import model
from co3d_e2_paired_drift import OUT as DRIFT_OUT
from co3d_e2_paired_start import BRANCH_LEVEL, FIELDS, measure
from ncsn.conditional_points import SIGMAS, STEPS_PER_LEVEL, STEP_FACTOR, langevin_step

import numpy as np
import torch


OUT = base.OUT / "drift_steps_diagnostic"
SNAPSHOTS = (0, STEPS_PER_LEVEL, 24, 32, 48, 64)


def checkpoints(score_model, context, initial, sigma):
    points = initial
    width = points.new_full((1,), sigma)
    zero = torch.zeros_like(points)
    previous = 0
    for step in SNAPSHOTS:
        for _ in range(previous, step):
            points = langevin_step(points, score_model.predict(points, width, context), width, zero)
        yield step, points
        previous = step


@torch.inference_mode()
def run(out, device):
    source_config = DRIFT_OUT / "config.json"
    source = base.read(source_config)
    completion = base.read(DRIFT_OUT / "completion.json")
    if (completion["status"] != "complete" or completion["pairs"] != 30
            or source["split"] != "validation" or source["test_opened"]
            or source["branch_sigma"] != SIGMAS[BRANCH_LEVEL] or source["steps"] != STEPS_PER_LEVEL
            or source["step_factor"] != STEP_FACTOR or source["point_count"] != base.K
            or source["threshold"] != THRESHOLD):
        raise ValueError("The previous drift experiment differs from the fixed protocol")
    sigma = source["branch_sigma"]
    base.checked(source["runner"])
    base.checked(source["gate"])
    manifest = base.checked(source["manifest"])
    checkpoint = base.checked(source["checkpoint"])
    dataset = base.datasets(manifest.parent, "validation")
    seeds = source["seeds"]
    objects = [name for name, _, _ in dataset]
    if len(objects) != 10 or objects != source["objects"] or seeds != [0, 1, 2]:
        raise ValueError("Unexpected fixed Validation grid")
    score_model = model(checkpoint, conditional=True, state_key="model", expected_arm="E", device=device)
    starts = {(name, seed): base.file_record(DRIFT_OUT / f"{name}_seed{seed}.npz")
              for name in objects for seed in seeds}

    out.mkdir(parents=True, exist_ok=False)
    base.write_json(out / "config.json", dict(
        split="validation", objects=objects, seeds=seeds, checkpoint=source["checkpoint"],
        manifest=source["manifest"], gate=source["gate"], source=base.file_record(source_config),
        starts=list(starts.values()), runner=base.file_record(Path(__file__).resolve()),
        gpu=torch.cuda.get_device_name(device), torch=str(torch.__version__), cuda=torch.version.cuda,
        sigma=sigma, snapshots=list(SNAPSHOTS), stochastic_term=0, step_factor=STEP_FACTOR,
        point_count=base.K, threshold=THRESHOLD, test_opened=False))
    started = perf_counter()
    rows, replay_errors = [], []
    for name, item, pool in dataset:
        context = score_model.encode(base.batch_condition([item], device))
        reference = torch.from_numpy(pool).to(device)
        for seed in seeds:
            with np.load(base.checked(starts[name, seed])) as saved:
                initial = torch.from_numpy(saved["start"]).unsqueeze(0).to(device)
                old_16 = torch.from_numpy(saved["drift"]).unsqueeze(0).to(device)
            if initial.shape != (1, base.K, 3) or initial.dtype != torch.float32 or old_16.shape != initial.shape:
                raise ValueError(f"Invalid saved coordinates: {name}/{seed}")
            coordinates = {}
            for step, points in checkpoints(score_model, context, initial, sigma):
                rows.append(dict(object=name, seed=seed, step=step, **measure(points, reference)))
                coordinates[f"step_{step}"] = points[0].cpu().numpy()
                if step == STEPS_PER_LEVEL:
                    replay_errors.append(float((points - old_16).abs().max()))
            np.savez_compressed(out / f"{name}_seed{seed}.npz", **coordinates)
        print(f"{name}: {len(seeds)} trajectories complete", flush=True)

    base.csv_rows(out / "per_step.csv", rows)
    by_step = {step: {field: mean(row[field] for row in rows if row["step"] == step) for field in FIELDS}
               for step in SNAPSHOTS}
    base.csv_rows(out / "summary_by_step.csv", [dict(step=step, **metrics) for step, metrics in by_step.items()])
    base.checked(source["gate"])
    base.write_json(out / "summary.json", {"trajectories": len(replay_errors), "by_step": by_step,
                                         "max_abs_step16_coordinate_replay_error": max(replay_errors)})
    base.write_json(out / "completion.json", {"status": "complete", "trajectories": len(replay_errors),
                                             "rows": len(rows), "seconds": perf_counter() - started})
    print(f"Complete: {out / 'summary_by_step.csv'}", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("Run this diagnostic in the GPU terminal with CUDA available.")
    run(args.output.resolve(), torch.device("cuda", torch.cuda.current_device()))


if __name__ == "__main__":
    main()
