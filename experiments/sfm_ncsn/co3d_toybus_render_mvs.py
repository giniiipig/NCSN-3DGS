"""Compare Voxel and MVS additions using the archived six-view 3DGS protocol."""
from argparse import ArgumentParser
from functools import partial
from hashlib import sha256
from os.path import relpath
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from scipy.spatial.distance import pdist

import co3d_e2_voxel_condition_training as previous
import co3d_e2_voxel_outside_coverage as regional
from co3d_e2_data import K, NOVELTY, frame_from_arrays
from co3d_toybus import select_frames

base, render, np, torch = previous.base, previous.render, previous.np, previous.torch
SOURCE = base.ROOT / "runs/co3dv2_toybus_mvs_vs_e2_128"
RENDER_ARCHIVE = base.OUT / "coverage_ablation_render/config.json"
OBJECTS = ("416_57423_111044", "121_14149_27577", "606_94821_190480")
COUNTS = {"voxel128": K, "voxel256": 2 * K, "voxel128_mvs128": 2 * K}
CONTRASTS = (("voxel128_mvs128", "voxel256"), ("voxel128_mvs128", "voxel128"),
             ("voxel256", "voxel128"))


def prepare():
    archive = base.read(RENDER_ARCHIVE)
    renderer = base.read(base.checked(archive["archived"]["renderer"]))
    manifest = base.read(base.checked(archive["archived"]["manifest"]))
    entries = {row["object"]: row for row in manifest["objects"] if row["split"] == "validation"}
    result = {}
    sources = {}
    for name in OBJECTS:
        entry = entries[name]
        info = archive["render_inputs"][name]
        split = info["split"]
        if (split["train"] != entry["views"] or len(set(split["train"])) != 6
                or len(set(split["test"])) != 40 or set(split["test"]) & set(entry["views24"])):
            raise ValueError(f"Unexpected archived camera split: {name}")
        state = render.oracle.load_common(torch, base.checked(info["checkpoint"]), "cpu")
        continuation = render.oracle.checkpoint_audit(
            np, torch, state, split["train"], split["extent"]
        )["continuation_order"]
        native = render.oracle.load_common(torch, base.checked(info["native"]), "cpu")
        if list(native) != renderer["schedule"]["density"]:
            raise ValueError(f"Archived density schedule differs: {name}")
        data = base.ROOT / info["data"]
        if not (base.ROOT / info["scene"]).is_dir() or any(
                not (data / directory / view).is_file()
                for directory in ("images_4", "masks") for view in (*split["train"], *split["test"])):
            raise ValueError(f"Archived scene, images or masks missing: {name}")
        with np.load(base.checked(entry["observation"])) as observation:
            frame = frame_from_arrays(observation)
            np.testing.assert_array_equal(observation["views"], split["train"])
        with (np.load(SOURCE / f"{name}.npz") as selection,
              np.load(base.checked(archive["archived"]["proposals"][name])) as baseline):
            voxel = selection["voxel"]
            np.testing.assert_array_equal(voxel, baseline["voxel"])
            local = dict(voxel128=voxel,
                         voxel256=np.concatenate((voxel, selection["extra_voxel"])),
                         voxel128_mvs128=np.concatenate((voxel, selection["extra_mvs_gap"])))
        for arm, points in local.items():
            if (points.shape != (COUNTS[arm], 3) or not np.isfinite(points).all()
                    or pdist(points).min() < NOVELTY):
                raise ValueError(f"Invalid frozen placements: {name}/{arm}")
        result[name] = (info, continuation, native, frame, local)
        sources[name] = base.file_record(SOURCE / f"{name}.npz")
        print(f"{name}: 6 input views, 40 evaluation views, {list(COUNTS.values())} points", flush=True)

    config = dict(source=base.file_record(RENDER_ARCHIVE), candidates=sources,
                  render_inputs={name: archive["render_inputs"][name] for name in OBJECTS},
                  split="validation", seed=previous.RENDER_SEED, inserted=COUNTS,
                  fork=render.oracle.FORK, end=render.oracle.END, primary_contrast=CONTRASTS[0],
                  runner=base.file_record(Path(__file__).resolve()))
    return config, renderer, result


def evaluate(out, renderer, prepared, config_fingerprint):
    from scene import sceneLoadTypeCallbacks
    from scene.dataset_readers import readColmapSceneInfo

    rows, per_view = [], []
    comparisons = out / "comparisons"
    comparisons.mkdir(exist_ok=True)
    reader = partial(readColmapSceneInfo, llffhold=0)
    with patch.dict(sceneLoadTypeCallbacks, {"Colmap": reader}), patch.object(render, "ARMS", tuple(COUNTS)):
        for name, (info, continuation, native, frame, local) in prepared.items():
            data = base.ROOT / info["data"]
            test = info["split"]["test"]
            targets = {view: (render.pixels(np, data / "images_4" / view),
                              render.oracle.load_mask(data / "masks" / view)) for view in test}
            record = dict(scene=info["scene"], checkpoint=info["checkpoint"], scale=frame.scale,
                          continuation_order=continuation)
            paths = {}
            for arm, points in local.items():
                world = frame.world(points).astype(np.float32)
                directory = out / name / arm
                directory.mkdir(parents=True, exist_ok=True)
                fingerprint = sha256(config_fingerprint.encode() + world.tobytes()).hexdigest()
                stage = render.checked_stage(directory, fingerprint, lambda path:
                    render.render_arm(path, arm, record, renderer, targets, None, native, world))
                paths[arm] = stage
                result = base.read(stage / "metrics.json")
                final = [row for row in result["per_view"] if row["stage"] == "final"]
                inserted = result["append_counts"][1] - result["append_counts"][0]
                if ([row["view"] for row in final] != test or result["fork"] != info["checkpoint"]
                        or inserted != COUNTS[arm]):
                    raise ValueError(f"Unexpected render checkpoints, cameras or insertion count: {name}/{arm}")
                with np.load(base.checked(result["candidate_file"])) as saved:
                    np.testing.assert_array_equal(saved["B3"], world)
                role = dict(object=name, seed=previous.RENDER_SEED, arm=arm)
                per_view.extend(dict(role, **row) for row in final)
                rows.append(dict(role, inserted=inserted, final_gaussians=result["survival"][-1]["total_gaussians"],
                                 **{key: mean(row[key] for row in final) for key in previous.RENDER_METRICS}))
            render.panel(comparisons / f"{name}.png", data, paths, select_frames(test, 3))
    if (len(rows), len(per_view)) != (len(OBJECTS) * len(COUNTS), 40 * len(OBJECTS) * len(COUNTS)):
        raise ValueError("Incomplete render trial")
    with patch.object(regional, "CONTRASTS", CONTRASTS):
        paired = regional.compare(rows, OBJECTS, (previous.RENDER_SEED,), previous.RENDER_METRICS)
    base.csv_rows(out / "render_per_view.csv", per_view)
    base.csv_rows(out / "render_per_object.csv", rows)
    base.csv_rows(out / "render_paired.csv", paired)
    base.write_json(out / "completion.json", {"status": "complete", "render_arms": len(rows),
                                             "render_views": len(per_view)})


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("/tmp/toybus-mvs-render"))
    parser.add_argument("--check-inputs", action="store_true")
    args = parser.parse_args()
    target = args.output.resolve()
    if target in (Path("/tmp"), base.ROOT / "runs") or not (
            target.is_relative_to(Path("/tmp")) or target.is_relative_to(base.ROOT / "runs")):
        parser.error("Use a dedicated output directory under /tmp or runs")
    if not args.check_inputs and not torch.cuda.is_available():
        parser.error("Run the 3DGS trial in the user GPU terminal")
    torch.set_num_threads(1)
    config, renderer, prepared = prepare()
    if args.check_inputs:
        print("CPU input audit passed.", flush=True)
        return
    torch.cuda.set_device(0)
    config.update(gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__), cuda=torch.version.cuda)
    # Keep paths relative to the repository for the archived render helpers.
    out = base.ROOT / relpath(target, base.ROOT)
    out.mkdir(parents=True, exist_ok=True)
    config_path = out / "config.json"
    if config_path.exists():
        if base.read(config_path) != config:
            raise ValueError("Existing configuration differs. Use a fresh output directory.")
    else:
        base.write_json(config_path, config)
    evaluate(out, renderer, prepared, render.oracle.sha256(config_path))
    print(f"Results: {target / 'render_paired.csv'}", flush=True)


if __name__ == "__main__":
    main()
