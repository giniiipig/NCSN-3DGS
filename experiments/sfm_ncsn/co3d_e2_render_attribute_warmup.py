"""Fit new Gaussian attributes before unlocking centers, with paired Voxel and E controls."""

from argparse import ArgumentParser
from functools import partial
from hashlib import sha256
from pathlib import Path
from statistics import mean, median
from time import perf_counter
import traceback
from unittest.mock import patch

import co3d_e2_voxel_condition_training as prior
from co3d_e2_render_drift_preview import archived_stage


base, render, np, torch = prior.base, prior.render, prior.np, prior.torch
OUT = base.OUT / "voxel_attribute_warmup"
FROZEN_THROUGH = 699
PLACEMENTS = ("voxel", "conditional")
ARMS = ("voxel_joint", "voxel_warmup", "conditional_joint", "conditional_warmup")


def mask_inserted_xyz(gradient, start):
    if gradient.is_sparse:
        raise ValueError("Center warmup requires dense Adam gradients")
    masked = gradient.clone()
    masked[start:] = 0
    return masked


class AttributeWarmup(render.RenderControl):
    def start(self, scene, model, options):
        result = super().start(scene, model, options)
        begin, end = self.counts
        xyz = model.get_xyz
        if (result[0] != render.oracle.FORK or end - begin != base.K or len(xyz) != end
                or type(model.optimizer) is not torch.optim.Adam):
            raise ValueError("Expected 128 appended rows at the common fork with dense Adam")
        group, = (g for g in model.optimizer.param_groups if g["name"] == "xyz")
        if group["params"][0] is not xyz or group["weight_decay"] != 0:
            raise ValueError("Unexpected position parameter or Adam weight decay")
        self.xyz_moments(model)
        self.xyz_parameter = xyz
        self.existing_xyz = xyz[:begin].detach().clone()
        self.attribute_start = {name: getattr(model, attr)[begin:].detach().clone()
                                for name, attr in render.placement.FIELDS.items() if name != "xyz"}
        self.masked_backwards = 0

        def mask(gradient):
            self.masked_backwards += 1
            return mask_inserted_xyz(gradient, begin)

        self.xyz_hook = xyz.register_hook(mask)
        return result

    def xyz_moments(self, model):
        state = model.optimizer.state[model.get_xyz]
        for key in ("exp_avg", "exp_avg_sq"):
            if state[key].shape != model.get_xyz.shape or torch.count_nonzero(state[key][self.counts[0]:]).item():
                raise ValueError(f"Nonzero or invalid Adam {key} for frozen XYZ rows")

    def after_step(self, iteration, scene, model, stack, indices):
        if iteration <= FROZEN_THROUGH:
            begin, end = self.counts
            if (model.get_xyz is not self.xyz_parameter or len(model.get_xyz) != end
                    or not torch.equal(model.get_xyz[begin:], self.initial_xyz)
                    or self.masked_backwards != iteration - render.oracle.FORK):
                raise ValueError(f"Inserted center or row changed during warmup at {iteration}")
            if iteration == FROZEN_THROUGH:
                self.xyz_moments(model)
                self.xyz_hook.remove()
                self.xyz_parameter = None
                changed = {name: int((getattr(model, render.placement.FIELDS[name])[begin:] != initial)
                                     .flatten(1).any(1).sum()) for name, initial in self.attribute_start.items()}
                base.write_json(self.folder / "warmup_audit.json", dict(
                    first_iteration=render.oracle.FORK + 1, last_iteration=iteration,
                    release_iteration=iteration + 1, frozen_rows=end - begin,
                    masked_backwards=self.masked_backwards, max_xyz_change=0.0,
                    changed_attribute_rows=changed,
                    existing_xyz_moved_rows=int((model.get_xyz[:begin] != self.existing_xyz).any(1).sum())))
        return super().after_step(iteration, scene, model, stack, indices)


def prepare_inputs():
    source = prior.OUT
    source_config = source / "config.json"
    fingerprint = render.oracle.sha256(source_config)
    config = base.read(source_config)
    done = base.read(source / "completion.json")
    renderer = base.read(base.checked(config["renderer"]))
    base.checked(config["runner"])
    if (done["status"] != "complete" or done["render_arms"] != 30 or done["render_views"] != 1200
            or config["split"] != "validation" or config["render_seed"] != prior.RENDER_SEED
            or config["point_count"] != base.K or min(renderer["schedule"]["density"]) != FROZEN_THROUGH + 1
            or renderer["optimization"]["optimizer_type"] != "default"):
        raise ValueError("Expected the completed fixed-count Validation comparison")
    entries = {row["object"]: row for row in base.read(base.checked(config["manifest"]))["objects"]
               if row["split"] == "validation"}
    source_grid = {row["object"]: row["file"] for row in base.read(source / "frozen_proposals.json")
                   if row["seed"] == config["render_seed"]}
    if len(entries) != 10 or set(entries) != set(config["render_inputs"]) or set(entries) != set(source_grid):
        raise ValueError("Unexpected Validation objects or render seed")

    baselines = {}
    for name, entry in entries.items():
        info = config["render_inputs"][name]
        split = info["split"]
        if (split["train"] != sorted(entry["views"]) or len(set(split["test"])) != len(split["test"])
                or len(split["test"]) != 40 or set(split["test"]) & set(entry["views24"])):
            raise ValueError(f"Archived train or evaluation views differ: {name}")
        base.checked(info["checkpoint"])
        base.checked(info["native"])
        with (np.load(base.checked(source_grid[name])) as saved,
              np.load(base.checked(entry["observation"])) as observed):
            frame = prior.frame_from_arrays(observed)
            baselines[name] = {}
            for placement in PLACEMENTS:
                world = frame.world(saved[placement]).astype(np.float32)
                if world.shape != (base.K, 3) or not np.isfinite(world).all():
                    raise ValueError(f"Expected 128 finite starting positions: {name}/{placement}")
                key = sha256(fingerprint.encode() + world.tobytes()).hexdigest()
                attempt = archived_stage(source / name / placement, key)
                baselines[name][placement] = base.file_record(attempt / "metrics.json")
    recorded = dict(source=base.file_record(source_config), renderer=config["renderer"],
                    proposals=source_grid, baselines=baselines, manifest=config["manifest"],
                    arms=list(ARMS), render_seed=config["render_seed"], split="validation",
                    fork=render.oracle.FORK, frozen_through=FROZEN_THROUGH, end=render.oracle.END,
                    runner=base.file_record(Path(__file__).resolve()))
    return recorded, config["render_inputs"], renderer, entries


def arm_scores(path, info, points):
    result = base.read(path / "metrics.json")
    final = [row for row in result["per_view"] if row["stage"] == "final"]
    if ([row["view"] for row in final] != info["split"]["test"] or result["fork"] != info["checkpoint"]
            or result["append_counts"][1] - result["append_counts"][0] != base.K):
        raise ValueError(f"Unexpected evaluation views, common fork or insert count: {path}")
    with np.load(base.checked(result["candidate_file"])) as used:
        np.testing.assert_array_equal(used["B3"], points)
    return result, final


def summarize(rows, entries):
    indexed = {(row["object"], row["arm"]): row for row in rows}
    controls = (("conditional_warmup", "conditional_joint"), ("voxel_warmup", "voxel_joint"),
                ("conditional_warmup", "voxel_warmup"), ("conditional_warmup", "voxel_joint"),
                ("conditional_joint", "voxel_joint"))
    output = []
    for arm, baseline in controls:
        for metric in prior.RENDER_METRICS:
            left = [indexed[obj, arm][metric] for obj in entries]
            right = [indexed[obj, baseline][metric] for obj in entries]
            delta = [a - b for a, b in zip(left, right, strict=True)]
            output.append(dict(arm=arm, baseline=baseline, metric=metric, objects=len(delta),
                               arm_mean=mean(left), baseline_mean=mean(right), mean_delta=mean(delta),
                               median_delta=median(delta), wins=sum(d > 0 for d in delta),
                               ties=sum(d == 0 for d in delta)))
    return output


def run(out, cfg, inputs, renderer, entries, fingerprint):
    from scene import sceneLoadTypeCallbacks
    from scene.dataset_readers import readColmapSceneInfo

    reader = partial(readColmapSceneInfo, llffhold=0)
    comparisons = out / "comparisons"
    comparisons.mkdir(exist_ok=True)
    rows, per_view = [], []
    with (patch.dict(sceneLoadTypeCallbacks, {"Colmap": reader}), patch.object(render, "ARMS", ARMS),
          patch.object(render, "RenderControl", AttributeWarmup)):
        for name, entry in entries.items():
            info = inputs[name]
            split, data = info["split"], base.ROOT / info["data"]
            state = render.oracle.load_common(torch, base.checked(info["checkpoint"]), "cpu")
            native = render.oracle.load_common(torch, base.checked(info["native"]), "cpu")
            if list(native) != renderer["schedule"]["density"]:
                raise ValueError(f"Archived density replay differs: {name}")
            replay = render.oracle.checkpoint_audit(np, torch, state, split["train"], split["extent"])["continuation_order"]
            with (np.load(base.checked(entry["observation"])) as observed,
                  np.load(base.checked(cfg["proposals"][name])) as proposals):
                frame = prior.frame_from_arrays(observed)
                world = {p: frame.world(proposals[p]).astype(np.float32) for p in PLACEMENTS}
            record = dict(scene=info["scene"], checkpoint=info["checkpoint"], scale=frame.scale, continuation_order=replay)
            targets = {view: (render.pixels(np, data / "images_4" / view),
                              render.oracle.load_mask(data / "masks" / view)) for view in split["test"]}
            paths = {}
            for placement, points in world.items():
                joint_arm, warm_arm = f"{placement}_joint", f"{placement}_warmup"
                joint = base.checked(cfg["baselines"][name][placement]).parent
                archived, old_scores = arm_scores(joint, info, points)
                directory = out / name / warm_arm
                directory.mkdir(parents=True, exist_ok=True)
                key = sha256(fingerprint.encode() + points.tobytes()).hexdigest()
                warm = render.checked_stage(directory, key, lambda path:
                    render.render_arm(path, warm_arm, record, renderer, targets, None, native, points))
                updated, new_scores = arm_scores(warm, info, points)
                audit = base.read(warm / "warmup_audit.json")
                if (archived["initial_sha256"] != updated["initial_sha256"]
                        or archived["training_order"] != updated["training_order"]
                        or audit["max_xyz_change"] != 0.0 or audit["frozen_rows"] != base.K
                        or audit["last_iteration"] != FROZEN_THROUGH):
                    raise ValueError(f"Paired input or warmup audit differs: {name}/{placement}")
                paths.update({joint_arm: joint, warm_arm: warm})
                for arm, result, scores in ((joint_arm, archived, old_scores), (warm_arm, updated, new_scores)):
                    rows.append(dict(object=name, arm=arm, inserted=base.K,
                                     final_gaussians=result["survival"][-1]["total_gaussians"],
                                     original_survival=result["survival"][-1]["original_survival_fraction"],
                                     **{metric: mean(row[metric] for row in scores) for metric in prior.RENDER_METRICS}))
                    per_view.extend(dict(object=name, arm=arm, **row) for row in scores)
            render.panel(comparisons / f"{name}.png", data, paths,
                         prior.select_frames(split["test"], min(3, len(split["test"]))))
    base.csv_rows(out / "render_per_view.csv", per_view)
    base.csv_rows(out / "render_per_object.csv", rows)
    base.csv_rows(out / "render_paired.csv", summarize(rows, entries))
    return len(rows), len(per_view)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--check-inputs", action="store_true", help="Verify archived inputs without GPU training")
    args = parser.parse_args()
    out = args.output.resolve()
    if out == base.ROOT / "runs" or not out.is_relative_to(base.ROOT / "runs"):
        parser.error("Use a dedicated output directory below runs/")
    if not args.check_inputs and not torch.cuda.is_available():
        parser.error("Run in the user GPU terminal")
    cfg, inputs, renderer, entries = prepare_inputs()
    print(f"Verified {len(entries)} objects and {len(entries) * len(PLACEMENTS)} archived baseline renders", flush=True)
    if args.check_inputs:
        return

    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    cfg.update(gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__), cuda=torch.version.cuda)
    out.mkdir(parents=True, exist_ok=True)
    config_path = out / "config.json"
    if config_path.exists() and base.read(config_path) != cfg:
        parser.error("Existing run settings differ. Use a fresh output directory.")
    if not config_path.exists():
        base.write_json(config_path, cfg)
    started = perf_counter()
    try:
        count, views = run(out, cfg, inputs, renderer, entries, render.oracle.sha256(config_path))
        base.write_json(out / "completion.json", dict(status="complete", arms=count,
                                                       new_arms=count // 2, views=views,
                                                       seconds=perf_counter() - started))
    except BaseException:
        (out / "failure.log").write_text(traceback.format_exc())
        base.write_json(out / "completion.json", dict(status="failed", seconds=perf_counter() - started))
        raise
    print(f"Complete: {out / 'render_paired.csv'}", flush=True)


if __name__ == "__main__":
    main()
