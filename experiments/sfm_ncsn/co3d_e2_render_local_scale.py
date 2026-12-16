"""Compare fixed and neighbor-based initial Gaussian scales with joint optimization."""

from argparse import ArgumentParser
from pathlib import Path
from statistics import mean, median
from time import perf_counter
import traceback
from unittest.mock import patch

from scipy.spatial import cKDTree

import co3d_e2_render_attribute_warmup as archived


prior, base, render, np, torch = archived.prior, archived.base, archived.render, archived.np, archived.torch
OUT = base.OUT / "voxel_local_scale"
NEIGHBORS = 3
BASE_SCALE = 0.04
SCALE_LIMITS = (0.02, 0.08)
ARMS = ("voxel_fixed_scale", "voxel_local_scale", "conditional_fixed_scale", "conditional_local_scale")


def neighbor_spacing(existing, candidates):
    points = np.concatenate((existing, candidates), axis=0)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) <= NEIGHBORS or not np.isfinite(points).all():
        raise ValueError("Expected finite centers and three neighbors per inserted point")
    distances, indices = cKDTree(points).query(candidates, k=NEIGHBORS + 1)
    self_indices = len(existing) + np.arange(len(candidates))
    # Exclude the query row by index even when two coordinates coincide.
    nearest = np.sort(np.where(indices == self_indices[:, None], np.inf, distances), axis=1)[:, :NEIGHBORS]
    return np.sqrt(np.mean(np.square(nearest), axis=1))


def render_with_local_scale(folder, arm, record, cfg, targets, perceptual, native, xyz, voxel_xyz, base_renderer):
    original = render.placement.initial_attributes

    def initialize(array_module, state, frame_scale, candidates):
        attributes = original(array_module, state, frame_scale, candidates)
        np.testing.assert_array_equal(attributes["B3"]["xyz"], xyz)
        np.testing.assert_array_equal(attributes["B5"]["xyz"], xyz)
        existing = state["gaussian"][1].detach().cpu().numpy()
        baseline_spacing = float(np.median(neighbor_spacing(existing, voxel_xyz)))
        if not np.isfinite(baseline_spacing) or baseline_spacing <= 0:
            raise ValueError("Expected positive median Voxel neighbor spacing")
        spacing = neighbor_spacing(existing, xyz)
        raw = BASE_SCALE * spacing / baseline_spacing
        sizes = np.clip(raw, *SCALE_LIMITS)
        world_log_scale = np.repeat(np.log(sizes * frame_scale)[:, None], 3, axis=1).astype(np.float32)
        if not np.isfinite(world_log_scale).all() or world_log_scale.shape != xyz.shape:
            raise ValueError("Invalid scale initialization")
        original_log_scale = attributes["B3"]["scaling"].copy()
        for key in ("B3", "B5", "B5-repeat"):
            attributes[key]["scaling"] = world_log_scale.copy()
        np.savez_compressed(folder / "scale_initialization.npz", xyz=xyz, scale_normalized=sizes,
                            unclipped_scale_normalized=raw, world_log_scale=world_log_scale,
                            fixed_world_log_scale=original_log_scale, neighbor_spacing=spacing,
                            voxel_median_neighbor_spacing=baseline_spacing)
        return attributes

    with patch.object(render.placement, "initial_attributes", new=initialize):
        base_renderer(folder, arm, record, cfg, targets, perceptual, native, xyz)


def compare(rows, entries, seeds, metrics):
    indexed = {(row["object"], row["arm"]): row for row in rows}
    contrasts = (("conditional_local_scale", "conditional_fixed_scale"), ("voxel_local_scale", "voxel_fixed_scale"),
                 ("conditional_local_scale", "voxel_local_scale"), ("conditional_local_scale", "voxel_fixed_scale"),
                 ("conditional_fixed_scale", "voxel_fixed_scale"))
    result = []
    for arm, baseline in contrasts:
        for metric in metrics:
            left = [indexed[obj, arm][metric] for obj in entries]
            right = [indexed[obj, baseline][metric] for obj in entries]
            delta = [a - b for a, b in zip(left, right, strict=True)]
            result.append(dict(arm=arm, baseline=baseline, metric=metric, objects=len(delta),
                               arm_mean=mean(left), baseline_mean=mean(right), mean_delta=mean(delta),
                               median_delta=median(delta), wins=sum(d > 0 for d in delta),
                               ties=sum(d == 0 for d in delta)))
    return result


def run(out, cfg, renderer, entries, fingerprint):
    candidate_dir = out / "proposals"
    candidate_dir.mkdir(exist_ok=True)
    proposals = {}
    voxel_starts = {}
    for name, record in cfg["proposals"].items():
        with (np.load(base.checked(record)) as saved,
              np.load(base.checked(entries[name]["observation"])) as observed):
            candidates = {arm: saved[arm.split("_", 1)[0]] for arm in ARMS}
            frame = prior.frame_from_arrays(observed)
            voxel_starts[name] = frame.world(saved["voxel"]).astype(np.float32)
        path = candidate_dir / f"{name}.npz"
        np.savez_compressed(path, **candidates)
        proposals[name] = base.file_record(path)

    run_stage = render.checked_stage
    render_arm = render.render_arm

    def scale_arm(folder, arm, record, config, targets, perceptual, native, xyz):
        # The existing render entry point still performs ordinary joint optimization.
        name = folder.parent.parent.name
        render_with_local_scale(folder, arm, record, config, targets, perceptual, native, xyz,
                                voxel_starts[name], render_arm)

    def replay_or_run(directory, key, execute):
        arm = directory.name
        name = directory.parent.name  # <object>/<arm>
        placement = arm.split("_", 1)[0]
        fixed_file = base.checked(cfg["baselines"][name][placement])
        if arm.endswith("_fixed_scale"):
            return fixed_file.parent
        stage = run_stage(directory, key, execute)
        fixed = base.read(fixed_file)
        local = base.read(stage / "metrics.json")
        if (fixed["restored_state"] != local["restored_state"] or fixed["training_order"] != local["training_order"]
                or not (stage / "scale_initialization.npz").is_file()):
            raise ValueError(f"Paired render state or scale audit differs: {name}/{arm}")
        return stage

    with (patch.object(prior, "ARMS", ARMS), patch.object(prior, "compare", new=compare),
          patch.object(render, "checked_stage", new=replay_or_run), patch.object(render, "render_arm", new=scale_arm)):
        return prior.evaluate_render(out, cfg, renderer, entries, proposals, fingerprint)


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

    archived_cfg, inputs, renderer, entries = archived.prepare_inputs()
    cfg = {key: archived_cfg[key] for key in ("source", "renderer", "proposals", "baselines", "manifest", "render_seed", "split")}
    cfg.update(render_inputs=inputs, arms=list(ARMS), base_normalized_scale=BASE_SCALE,
               scale_limits=list(SCALE_LIMITS), neighbors=NEIGHBORS, scale_reference="per-object Voxel median spacing",
               joint_optimization=True, runner=base.file_record(Path(__file__).resolve()),
               render_runner=base.file_record(Path(prior.__file__).resolve()))
    print(f"Verified {len(entries)} objects and {len(entries) * 2} baseline renders", flush=True)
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
        count, views = run(out, cfg, renderer, entries, render.oracle.sha256(config_path))
        base.write_json(out / "completion.json", dict(status="complete", arms=count, new_arms=count // 2,
                                                       views=views, seconds=perf_counter() - started))
    except BaseException:
        (out / "failure.log").write_text(traceback.format_exc())
        base.write_json(out / "completion.json", dict(status="failed", seconds=perf_counter() - started))
        raise
    print(f"Complete: {out / 'render_paired.csv'}", flush=True)


if __name__ == "__main__":
    main()
