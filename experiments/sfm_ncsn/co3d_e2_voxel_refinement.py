"""Compare frozen Deficit Voxel starts, E drift, and distance-matched random motion."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import mean
from time import perf_counter

import co3d_e2_eval as ev
import co3d_e2_final_e_gate as gate
from co3d_e2_paired_start import BRANCH_LEVEL
from ncsn.conditional_points import SIGMAS, STEP_FACTOR, langevin_step

import numpy as np
import torch
from scipy.spatial import cKDTree


base = gate.base
OUT = base.OUT / "voxel_e_refinement_comparison"
STEPS = 24
ARMS = ("voxel", "voxel_e24", "voxel_random_matched")
CONTRASTS = (("voxel_e24", "voxel"), ("voxel_e24", "voxel_random_matched"), ("voxel_random_matched", "voxel"))
PANELS = ("before_refilter128", "matched_after_filter", "full128_after_filter")
METRICS = ("deficit_recall", "generated_precision", "generated_to_ref_mean", "generated_to_ref_p90")


def placements(score_model, context, start, name, seed, device):
    initial = torch.from_numpy(start).unsqueeze(0).to(device)
    width = initial.new_full((1,), SIGMAS[BRANCH_LEVEL])
    zero = torch.zeros_like(initial)
    refined = initial
    for _ in range(STEPS):
        refined = langevin_step(refined, score_model.predict(refined, width, context), width, zero)
    lengths = torch.linalg.vector_norm(refined - initial, dim=-1, keepdim=True)
    rng = torch.Generator(device=device).manual_seed(ev.draw_seed(name, "voxel_e24_random_direction", seed, 0))
    directions = torch.nn.functional.normalize(torch.randn(initial.shape, device=device, generator=rng), dim=-1)
    control = initial + lengths * directions
    error = float((torch.linalg.vector_norm(control - initial, dim=-1, keepdim=True) - lengths).abs().max())
    if not torch.isfinite(refined).all() or not torch.isfinite(control).all() or error > 1e-5:
        raise FloatingPointError(f"Invalid displacement match: {name}, seed {seed}")
    candidates = dict(zip(ARMS, (start, refined[0].cpu().numpy(), control[0].cpu().numpy()), strict=True))
    return candidates, dict(step=STEPS, mean_displacement=float(lengths.mean()), max_length_error=error)


def summarize(rows, objects):
    groups = defaultdict(list)
    for row in rows:
        if row["status"] == "ok":
            groups[row["panel"], row["object"], row["arm"]].append(row)
    by_object = {key: {metric: mean(row[metric] for row in group) for metric in METRICS}
                 for key, group in groups.items() if {r["seed"] for r in group} == set(ev.SEEDS)}
    object_rows = [dict(panel=p, object=o, arm=a, **vals) for (p, o, a), vals in by_object.items()]
    comparisons = []
    for panel in PANELS:
        for arm, baseline in CONTRASTS:
            pairs = [(by_object[panel, obj, arm], by_object[panel, obj, baseline]) for obj in objects
                     if (panel, obj, arm) in by_object and (panel, obj, baseline) in by_object]
            for metric in METRICS:
                left = [a[metric] for a, _ in pairs]
                right = [b[metric] for _, b in pairs]
                differences = [a - b for a, b in zip(left, right, strict=True)]
                direction = -1 if metric in ("generated_to_ref_mean", "generated_to_ref_p90") else 1
                comparisons.append(dict(panel=panel, arm=arm, baseline=baseline, metric=metric,
                                        paired_objects=len(pairs), arm_mean=mean(left) if pairs else None,
                                        baseline_mean=mean(right) if pairs else None,
                                        delta=mean(differences) if pairs else None,
                                        wins=sum(direction * delta > 0 for delta in differences)))
    return object_rows, comparisons


@torch.inference_mode()
def run(out, device):
    started = perf_counter()
    config = base.read(gate.OUT / "config.json")
    gate_record = base.file_record(gate.OUT / "gate.json")
    if (base.read(gate.OUT / "completion.json")["status"] != "complete"
            or config["protocol"] != base.PROTOCOL or config["split"] != "validation"):
        raise ValueError("Expected the completed Validation geometry gate")
    base.checked(config["proposal_filter"])
    manifest = base.read(base.checked(config["manifest"]))
    validation = [entry for entry in manifest["objects"] if entry["split"] == "validation"]
    objects = [entry["object"] for entry in validation]
    if len(objects) != 10 or len(set(objects)) != 10 or objects != config["objects"]:
        raise ValueError("Unexpected fixed Validation objects")
    checkpoint = base.checked(config["models"]["conditional_E"])
    score_model = gate.model(checkpoint, conditional=True, state_key="model", expected_arm="E", device=device)
    source = gate.OUT / "frozen_proposals.json"
    voxel = {(r["object"], r["seed"]): r["proposal"] for r in base.read(source) if r["arm"] == "deficit_voxel"}
    if set(voxel) != {(name, seed) for name in objects for seed in ev.SEEDS}:
        raise ValueError("Incomplete frozen Deficit Voxel grid")

    out.mkdir(parents=True, exist_ok=False)
    base.write_json(out / "config.json", dict(
        split="validation", objects=objects, seeds=list(ev.SEEDS), arms=list(ARMS), steps=STEPS,
        sigma=SIGMAS[BRANCH_LEVEL], step_factor=STEP_FACTOR, stochastic_term=0,
        checkpoint=config["models"]["conditional_E"], manifest=config["manifest"], gate=gate_record,
        source=base.file_record(source), proposal_filter=config["proposal_filter"], runner=base.file_record(Path(__file__).resolve()),
        gpu=torch.cuda.get_device_name(device), torch=str(torch.__version__), cuda=torch.version.cuda,
        start="frozen accepted Deficit Voxel coordinates in original order", random_control="pointwise matched net displacement",
        reference_used_for_proposals=False, test_opened=False))

    frozen, known_by_object = [], {}
    for entry in validation:
        name = entry["object"]
        with np.load(base.checked(entry["observation"])) as data:
            scene = dict(data)
        np.testing.assert_array_equal(scene["views"], entry["views"])
        frame, cameras = ev.frame_from_arrays(scene), ev.cameras_from_arrays(scene)
        known_by_object[name] = scene["xyz"]
        tree = cKDTree(scene["xyz"])
        context = score_model.encode(ev.batch_condition([ev.encode_input(scene)], device))

        def supported(points):
            return ev.geometric_support(np, frame.world(points), scene["world"], cameras, scene["masks"], frame.scale)

        for seed in ev.SEEDS:
            with np.load(base.checked(voxel[name, seed])) as data:
                start = data["xyz"]
            if start.shape != (ev.K, 3) or start.dtype != np.float32 or not np.isfinite(start).all():
                raise ValueError(f"Expected 128 finite starting points: {name}, seed {seed}")
            raw, motion = placements(score_model, context, start, name, seed, device)
            accepted, audits = {}, {}
            for arm, points in raw.items():
                kept = []
                audits[arm] = ev.select_batch(points, tree, kept, supported)
                accepted[arm] = np.asarray(kept, dtype=np.float32).reshape(-1, 3)
            path = out / f"{name}_seed{seed}.npz"
            np.savez_compressed(path, **{f"raw_{arm}": points for arm, points in raw.items()},
                                **{f"accepted_{arm}": points for arm, points in accepted.items()})
            frozen.append(dict(object=name, seed=seed, file=base.file_record(path),
                               voxel=voxel[name, seed], motion=motion, audits=audits))
        print(f"Frozen Voxel refinements: {name}", flush=True)
    base.write_json(out / "frozen_proposals.json", frozen)

    targets, rows = {}, []
    for entry in validation:
        with np.load(base.checked(entry["target"])) as saved:
            targets[entry["object"]] = saved["target"]
    for record in frozen:
        name, seed = record["object"], record["seed"]
        with np.load(base.checked(record["file"])) as saved:
            budget = min(len(saved[f"accepted_{arm}"]) for arm in ARMS)
            for arm in ARMS:
                accepted = saved[f"accepted_{arm}"]
                for panel, points in zip(PANELS, (saved[f"raw_{arm}"], accepted[:budget], accepted), strict=True):
                    status = "ok"
                    if panel == "full128_after_filter" and len(points) != ev.K:
                        status = "shortfall"
                    elif not len(points):
                        status = "empty"
                    row = dict(panel=panel, object=name, seed=seed, arm=arm, scored_count=len(points),
                               accepted_count=len(accepted), status=status)
                    if status == "ok":
                        row.update(ev.geometry(known_by_object[name], targets[name], points))
                    rows.append(row)
    object_rows, comparisons = summarize(rows, objects)
    base.csv_rows(out / "per_seed.csv", rows)
    base.csv_rows(out / "per_object.csv", object_rows)
    base.csv_rows(out / "paired_comparison.csv", comparisons)
    base.checked(gate_record)
    fills = {arm: sum(row["status"] == "ok" for row in rows if row["arm"] == arm and row["panel"] == PANELS[2])
             for arm in ARMS}
    base.write_json(out / "completion.json", dict(
        status="complete", conditions=len(frozen), rows=len(rows), filled_128=fills,
        max_length_error=max(row["motion"]["max_length_error"] for row in frozen), seconds=perf_counter() - started))
    print(f"Complete: {out / 'paired_comparison.csv'}", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("Run the Voxel/E refinement comparison in the GPU terminal with CUDA available.")
    run(args.output.resolve(), torch.device("cuda", torch.cuda.current_device()))


if __name__ == "__main__":
    main()
