"""Train E without observations and compare three fixed-count Voxel initializations."""

from argparse import ArgumentParser
from functools import partial
from hashlib import sha256
from pathlib import Path
from statistics import mean, median
from time import perf_counter
import traceback
from unittest.mock import patch

import co3d_e2_exploratory_render as render
import co3d_e2_score_domain as domain
import co3d_e2_voxel_condition_swap as swap
from co3d_e2_render_drift_preview import archived_stage
from co3d_e2_data import frame_from_arrays
from co3d_toybus import select_frames


base, ev, gate = swap.base, swap.ev, swap.gate
np, torch = render.np, render.torch
OUT = base.OUT / "voxel_condition_training"
ARMS = ("voxel", "unconditional", "conditional")
RENDER_SEED = 0
RENDER_METRICS = ("PSNR_fg", "SSIM_fg")


def prepare_inputs():
    swap_path = swap.OUT / "config.json"
    swap_config = base.read(swap_path)
    training_path = gate.DOMAIN / "config.json"
    training_config = base.read(training_path)
    render_path = render.OUT / "config.json"
    renderer = base.read(render_path)
    recovery = base.read(render.OUT / "recovery.json")
    fingerprint = render.oracle.sha256(render_path)
    manifest = swap_config["manifest"]
    if (any(base.read(path / "completion.json")["status"] != "complete"
            for path in (swap.OUT, gate.DOMAIN, render.OUT))
            or training_config["protocol"] != base.PROTOCOL or training_config["arm"] != "E"
            or training_config["manifest"] != manifest or renderer["manifest"] != manifest
            or swap_config["split"] != "validation" or not swap_config["scored_before_filter"]
            or swap_config["reference_used_for_proposals"] or swap_config["point_count"] != base.K
            or swap_config["seeds"] != list(ev.SEEDS)
            or (swap_config["steps"], swap_config["sigma"], swap_config["stochastic_term"])
            != (swap.refinement.STEPS, swap.SIGMA, 0)
            or recovery["stage_config_sha256"] != fingerprint):
        raise ValueError("Archived E training, Voxel evaluation, or rendering protocol differs")
    for record in (training_config["training_helper"], swap_config["checkpoint"],
                   renderer["gate_preserved"], recovery["runner"], *training_config["frozen_inputs"].values()):
        base.checked(record)
    entries = {row["object"]: row for row in base.read(base.checked(manifest))["objects"]
               if row["split"] == "validation"}
    if len(entries) != 10 or list(entries) != swap_config["objects"] or list(entries) != renderer["objects"]:
        raise ValueError("Expected the same ten Validation objects")
    source_path = swap.OUT / "frozen_proposals.json"
    sources = base.read(source_path)
    grid = {(row["object"], row["seed"]) for row in sources}
    if len(sources) != 30 or grid != {(name, seed) for name in entries for seed in ev.SEEDS}:
        raise ValueError("Incomplete frozen Voxel starts")
    for row in sources:
        base.checked(row["file"])
        base.checked(row["voxel"])

    render_inputs = {}
    for name, entry in entries.items():
        base.checked(entry["observation"])
        base.checked(entry["target"])
        archive = render.OUT / name
        setup, common, vanilla = (archived_stage(archive / stage, fingerprint)
                                  for stage in ("input", "common", "vanilla"))
        split = base.read(setup / "scene.json")
        shared = base.read(common / "common.json")
        if (split["train"] != sorted(entry["views"]) or set(split["test"]) & set(entry["views24"])
                or not split["test"] or len(split["test"]) != len(set(split["test"]))
                or set(shared["training_views"]) != set(split["train"])):
            raise ValueError(f"Unexpected archived camera split: {name}")
        native = base.read(vanilla / "metrics.json")["artifacts"]["density_rng"]
        base.checked(shared["checkpoint"])
        base.checked(native)
        data = setup / "data"
        if not all((data / sub / view).is_file() for sub in ("images_4", "masks") for view in split["test"]):
            raise ValueError(f"Missing archived evaluation images: {name}")
        render_inputs[name] = dict(split=split, scene=str((setup / "scene").relative_to(base.ROOT)),
                                   data=str(data.relative_to(base.ROOT)), checkpoint=shared["checkpoint"], native=native)

    config = dict(protocol=base.PROTOCOL, manifest=manifest, training_config=base.file_record(training_path),
                  condition_swap_config=base.file_record(swap_path), conditional_checkpoint=swap_config["checkpoint"],
                  frozen_candidates=base.file_record(source_path), renderer=base.file_record(render_path),
                  runner=base.file_record(Path(__file__).resolve()), drift_runner=base.file_record(Path(swap.__file__)),
                  arms=list(ARMS), seeds=list(ev.SEEDS), render_seed=RENDER_SEED, render_inputs=render_inputs,
                  point_count=base.K, steps=swap_config["steps"], sigma=swap.SIGMA, stochastic_term=0,
                  conditional_reuse="frozen correct-condition coordinates from completed E comparison",
                  unconditional="same E training with ConditionalPointScore(conditional=False)", split="validation")
    return config, training_config, renderer, entries, sources


def train_prior(folder, training_config):
    dataset = base.datasets(base.OUT, "train")
    train_names = {name for name, _, _ in dataset}
    if len(dataset) != 95 or len(train_names) != 95:
        raise ValueError("Expected the same 95 Train objects used for E")
    paths, radius, seeds, files = domain.frozen_inputs(train_names)
    if files != training_config["frozen_inputs"]:
        raise ValueError("Training inputs differ from the archived E run")
    # Keep the archived training function, including every data/noise draw and update.
    model_class = base.ConditionalPointScore
    with (patch.object(base, "ConditionalPointScore", new=lambda *, conditional: model_class(conditional=False)),
          patch.object(base, "batch_condition", new=lambda items, device: None)):
        domain.train(folder, "E", dataset, paths, radius, seeds)


@torch.inference_mode()
def evaluate_geometry(out, model, entries, sources, device):
    proposals = []
    folder = out / "proposals"
    folder.mkdir(exist_ok=True)
    for row in sources:
        name, seed = row["object"], row["seed"]
        with (np.load(base.checked(row["file"])) as archived,
              np.load(base.checked(row["voxel"])) as original):
            voxel, conditional = archived["voxel"], archived["correct"]
            np.testing.assert_array_equal(voxel, original["xyz"])
        start = torch.from_numpy(voxel).unsqueeze(0).to(device)
        points = dict(voxel=voxel, unconditional=swap.drift(model, None, start), conditional=conditional)
        if any(x.shape != (base.K, 3) or not np.isfinite(x).all() for x in points.values()):
            raise ValueError(f"Expected 128 finite points: {name}/{seed}")
        path = folder / f"{name}_seed{seed}.npz"
        np.savez_compressed(path, **points)
        proposals.append(dict(object=name, seed=seed, file=base.file_record(path), source=row["file"]))
    base.write_json(out / "frozen_proposals.json", proposals)

    rows, render_proposals = [], {}
    known, targets = {}, {}
    for name, entry in entries.items():
        with np.load(base.checked(entry["observation"])) as observation:
            known[name] = observation["xyz"]
        with np.load(base.checked(entry["target"])) as reference:
            targets[name] = reference["target"]
    for row in proposals:
        name, seed = row["object"], row["seed"]
        if seed == RENDER_SEED:
            render_proposals[name] = row["file"]
        with np.load(base.checked(row["file"])) as data:
            for arm in ARMS:
                rows.append(dict(object=name, seed=seed, arm=arm, points=base.K,
                                 **ev.geometry(known[name], targets[name], data[arm])))
    base.csv_rows(out / "geometry.csv", rows)
    base.csv_rows(out / "geometry_paired.csv", compare(rows, entries, ev.SEEDS, swap.METRICS))
    return render_proposals


def compare(rows, entries, seeds, metrics):
    paired = {(row["object"], row["seed"], row["arm"]): row for row in rows}
    comparisons = []
    for arm, control in (("conditional", "unconditional"), ("conditional", "voxel"), ("unconditional", "voxel")):
        for metric in metrics:
            left = [mean(paired[name, seed, arm][metric] for seed in seeds) for name in entries]
            right = [mean(paired[name, seed, control][metric] for seed in seeds) for name in entries]
            delta = [a - b for a, b in zip(left, right, strict=True)]
            sign = -1 if metric == "generated_to_ref_mean" else 1
            comparisons.append(dict(arm=arm, baseline=control, metric=metric, paired_objects=len(delta),
                                    arm_mean=mean(left), baseline_mean=mean(right), mean_delta=mean(delta),
                                    median_delta=median(delta), wins=sum(sign * d > 0 for d in delta),
                                    ties=sum(d == 0 for d in delta)))
    return comparisons


def evaluate_render(out, config, renderer, entries, proposals, config_fingerprint):
    from scene import sceneLoadTypeCallbacks
    from scene.dataset_readers import readColmapSceneInfo

    rows, per_view = [], []
    comparisons = out / "comparisons"
    comparisons.mkdir(exist_ok=True)
    reader = partial(readColmapSceneInfo, llffhold=0)
    with patch.dict(sceneLoadTypeCallbacks, {"Colmap": reader}), patch.object(render, "ARMS", ARMS):
        for name, entry in entries.items():
            info = config["render_inputs"][name]
            split, data = info["split"], base.ROOT / info["data"]
            test = split["test"]
            state = render.oracle.load_common(torch, base.checked(info["checkpoint"]), "cpu")
            replay = render.oracle.checkpoint_audit(np, torch, state, split["train"], split["extent"])["continuation_order"]
            native = render.oracle.load_common(torch, base.checked(info["native"]), "cpu")
            if list(native) != renderer["schedule"]["density"]:
                raise ValueError(f"Archived density replay differs: {name}")
            with np.load(base.checked(entry["observation"])) as observation:
                frame = frame_from_arrays(observation)
            record = dict(scene=info["scene"], checkpoint=info["checkpoint"], scale=frame.scale, continuation_order=replay)
            targets = {view: (render.pixels(np, data / "images_4" / view),
                              render.oracle.load_mask(data / "masks" / view)) for view in test}
            with np.load(base.checked(proposals[name])) as local:
                world = {arm: frame.world(local[arm]).astype(np.float32) for arm in ARMS}
            paths = {}
            for arm, points in world.items():
                directory = out / name / arm
                directory.mkdir(parents=True, exist_ok=True)
                # Bind recovery to actual coordinate bytes, independent of NPZ wrapper metadata.
                fingerprint = sha256(config_fingerprint.encode() + points.tobytes()).hexdigest()
                stage = render.checked_stage(directory, fingerprint, lambda path:
                    render.render_arm(path, arm, record, renderer, targets, None, native, points))
                paths[arm] = stage
                result = base.read(stage / "metrics.json")
                final = [row for row in result["per_view"] if row["stage"] == "final"]
                if ([row["view"] for row in final] != test or result["fork"] != info["checkpoint"]
                        or result["append_counts"][1] - result["append_counts"][0] != base.K):
                    raise ValueError(f"Render view list, checkpoint, or insertion count differs: {name}/{arm}")
                with np.load(base.checked(result["candidate_file"])) as used:
                    np.testing.assert_array_equal(used["B3"], points)
                role = dict(object=name, seed=RENDER_SEED, arm=arm)
                per_view.extend(dict(role, **row) for row in final)
                rows.append(dict(role, inserted=base.K, final_gaussians=result["survival"][-1]["total_gaussians"],
                                 **{metric: mean(row[metric] for row in final) for metric in RENDER_METRICS}))
            render.panel(comparisons / f"{name}.png", data, paths, select_frames(test, min(3, len(test))))
    base.csv_rows(out / "render_per_view.csv", per_view)
    base.csv_rows(out / "render_per_object.csv", rows)
    base.csv_rows(out / "render_paired.csv", compare(rows, entries, (RENDER_SEED,), RENDER_METRICS))
    return len(rows), len(per_view)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--check-inputs", action="store_true", help="Check archived inputs without running the experiment")
    args = parser.parse_args()
    out = args.output.resolve()
    if out == base.ROOT / "runs" or not out.is_relative_to(base.ROOT / "runs"):
        parser.error("Use a dedicated directory below runs/")
    if not args.check_inputs and not torch.cuda.is_available():
        parser.error("Run training and rendering in the GPU terminal")
    config, training_config, renderer, entries, sources = prepare_inputs()
    print(f"Verified archived inputs for {len(entries)} Validation objects and {len(sources)} Voxel starts", flush=True)
    if args.check_inputs:
        return

    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    device = torch.device("cuda", 0)
    config.update(gpu=torch.cuda.get_device_name(device), torch=str(torch.__version__), cuda=torch.version.cuda)
    out.mkdir(parents=True, exist_ok=True)
    config_path = out / "config.json"
    if config_path.exists() and base.read(config_path) != config:
        parser.error("An existing run uses different inputs or settings. Choose a fresh output directory.")
    if not config_path.exists():
        base.write_json(config_path, config)
    fingerprint = render.oracle.sha256(config_path)
    started = perf_counter()
    stage = "train"
    try:
        directory = out / "train"
        directory.mkdir(exist_ok=True)
        checkpoint_run = render.checked_stage(directory, fingerprint, lambda folder: train_prior(folder, training_config))
        checkpoint = base.checkpoint(checkpoint_run, "E", base.STEPS)
        model = gate.model(checkpoint, conditional=False, state_key="model", expected_arm="E", device=device)
        stage = "geometry"
        proposals = evaluate_geometry(out, model, entries, sources, device)
        print(f"Geometry complete: {out / 'geometry_paired.csv'}", flush=True)
        stage = "render"
        arms, views = evaluate_render(out, config, renderer, entries, proposals, fingerprint)
        base.write_json(out / "completion.json", dict(status="complete", checkpoint=base.file_record(checkpoint),
                                                       geometry_conditions=len(sources), render_arms=arms,
                                                       render_views=views, seconds=perf_counter() - started))
    except BaseException:
        (out / "failure.log").write_text(traceback.format_exc())
        base.write_json(out / "completion.json", dict(status="failed", stage=stage, seconds=perf_counter() - started))
        raise
    print(f"Complete: {out / 'render_paired.csv'}", flush=True)


if __name__ == "__main__":
    main()
