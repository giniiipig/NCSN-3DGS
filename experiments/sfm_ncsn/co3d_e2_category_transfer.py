"""Compare Toybus-only and Toybus+Toytruck training on frozen Toybus Validation."""

from argparse import ArgumentParser
from pathlib import Path

import co3d_e2_coverage_ablation as coverage
from co3d_e2_final_e_gate import OUT as GATE
import numpy as np
import torch


base, ev = coverage.base, coverage.ev
OUT = base.OUT / "category_transfer"
TRUCK = base.ROOT / "runs/co3dv2_toytruck_train10"
ARMS = ("voxel", "bus_only", "bus_truck")


def inputs(truck_dir):
    manifest_path = base.OUT / "manifest.json"
    manifest = base.read(manifest_path)
    bus = base.datasets(base.OUT, "train")
    entries = [r for r in manifest["objects"] if r["split"] == "validation"]
    cfg = base.read(GATE / "config.json")
    source = GATE / "frozen_proposals.json"
    voxel = {(r["object"], r["seed"]): r["proposal"] for r in base.read(source)
             if r["arm"] == "deficit_voxel"}
    if (cfg["manifest"] != base.file_record(manifest_path) or cfg["protocol"] != base.PROTOCOL
            or len(bus) != 95 or len(entries) != 10 or [r["object"] for r in entries] != cfg["objects"]
            or set(voxel) != {(r["object"], seed) for r in entries for seed in ev.SEEDS}):
        raise ValueError("Toybus training or Validation differs from the frozen protocol")
    truck_cfg = base.read(truck_dir / "config.json")
    receipts = base.read(truck_dir / "manifest.json")["objects"]
    prepared = base.read(truck_dir / "completion.json")
    truck = []
    accepted = [r for r in receipts if r["status"] == "ok"]
    if (len(receipts) != 10 or [r["object"] for r in receipts] != truck_cfg["selected"]
            or prepared != {"selected": 10, "prepared": len(accepted)}
            or not 8 <= len(accepted) <= 10
            or len({r["object"] for r in receipts}) != 10
            or {r["object"] for r in accepted} & {r["object"] for r in manifest["objects"]}):
        raise ValueError("Expected at least 8 usable sequences from the 10-truck Train cohort")
    for row in accepted:
        if row["split"] != "train" or row["category"] != "toytruck":
            raise ValueError("Unexpected added sequence split or category")
        condition, _, _ = base.observations(row)
        with np.load(base.checked(row["target"])) as saved:
            pool = saved["target"]
            if (saved["views"].tolist() != row["views24"] or len(row["views24"]) != 24
                    or not set(row["views"]) <= set(row["views24"])
                    or pool.shape != (row["target_count"], 3) or not len(pool)
                    or pool.dtype != np.float32 or not np.isfinite(pool).all()):
                raise ValueError(f"Invalid added target: {row['object']}")
        truck.append((row["object"], condition, pool))
    return bus, truck, entries, voxel, source


def train(out, arm, dataset, device, receipt):
    torch.manual_seed(base.PROTOCOL["seed"])
    samples = torch.Generator().manual_seed(base.PROTOCOL["data_noise_seed"])
    noise = torch.Generator().manual_seed(base.PROTOCOL["data_noise_seed"] + 1)
    model = base.ConditionalPointScore(conditional=True).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=base.LR)
    folder = out / arm
    folder.mkdir()
    losses = []
    bus_draws = truck_draws = 0
    for step in range(1, base.STEPS + 1):
        indices = torch.randint(len(dataset), (base.BATCH,), generator=samples).tolist()
        bus_draws += sum(i < 95 for i in indices)
        truck_draws += sum(i >= 95 for i in indices)
        batch = [dataset[i] for i in indices]
        pools = [pool for _, _, pool in batch]
        clean, eps = map(torch.stack, zip(*(base.noisy_sample(pool, noise, device) for pool in pools)))
        levels = [base.SIGMAS[i] for i in torch.randint(len(base.SIGMAS), (base.BATCH,), generator=noise).tolist()]
        sigma = clean.new_tensor(levels)
        y = clean + sigma[:, None, None] * eps
        condition = base.batch_condition([row[1] for row in batch], device)
        optimizer.zero_grad(set_to_none=True)
        prediction = model(y, sigma, condition)
        dsm = (prediction - eps).square().sum(-1).mean()
        auxiliary = coverage.coverage_loss(y, prediction, levels, pools)
        total = dsm + auxiliary
        if not torch.isfinite(total):
            raise ValueError(f"Nonfinite loss: {arm}/{step}")
        total.backward()
        optimizer.step()
        losses.append(dict(step=step, dsm=float(dsm.detach()), weighted_coverage=float(auxiliary.detach()),
                           total=float(total.detach()), bus_draws=bus_draws, truck_draws=truck_draws))
        if step == 1 or step % base.INTERVAL == 0 or step == base.STEPS:
            base.csv_rows(folder / "loss.csv", losses)
            torch.save(dict(model=model.state_dict(), step=step, arm=arm, config=receipt),
                       folder / f"step_{step}.pth")
            print(f"{arm} {step}/{base.STEPS}: DSM {losses[-1]['dsm']:.5f}", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--truck-data", type=Path, default=TRUCK)
    parser.add_argument("--check-inputs", action="store_true")
    args = parser.parse_args()
    if not args.check_inputs and not torch.cuda.is_available():
        parser.error("Run training in the user GPU terminal with CUDA available")
    truck_dir = args.truck_data.resolve()
    bus, truck, entries, voxel, source = inputs(truck_dir)
    print(f"Verified Train {len(bus)} buses + {len(truck)} trucks; Validation {len(entries)} buses", flush=True)
    if args.check_inputs:
        return
    device = torch.device("cuda", 0)
    torch.set_num_threads(1)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    cfg = out / "config.json"
    base.write_json(cfg, dict(
        manifest=base.file_record(base.OUT / "manifest.json"), trucks=base.file_record(truck_dir / "manifest.json"),
        voxel=base.file_record(source), runner=base.file_record(Path(__file__).resolve()),
        objective_helper=base.file_record(Path(coverage.__file__).resolve()),
        protocol=base.PROTOCOL, objective="Gaussian noise DSM plus coverage; no ALD paths",
        coverage_weight=coverage.WEIGHT, coverage_sigma=coverage.BANDWIDTH, steps=base.STEPS,
        batch=base.BATCH, train_objects=dict(bus_only=len(bus), bus_truck=len(bus) + len(truck)),
        budget=ev.K, split="validation", test_opened=False, gpu=torch.cuda.get_device_name(device)))
    stage = "train"
    try:
        for arm, dataset in zip(ARMS[1:], (bus, bus + truck), strict=True):
            train(out, arm, dataset, device, base.file_record(cfg))
        checkpoints = {arm: out / arm / f"step_{base.STEPS}.pth" for arm in ARMS[1:]}
        stage = "validation"
        rows, supported = coverage.evaluate(out, entries, voxel, device, arms=ARMS,
                                            checkpoint_paths=checkpoints, model_arm=None)
    except BaseException:
        base.write_json(out / "completion.json", dict(status="failed", stage=stage))
        raise
    base.write_json(out / "completion.json", dict(status="complete", rows=rows, exploratory_geometry_criteria_met=supported))


if __name__ == "__main__":
    main()
