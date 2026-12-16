"""Render stored 16- and 24-step reference-near points for one Toybus object."""

from argparse import ArgumentParser
from functools import partial
from pathlib import Path
from statistics import mean
from time import perf_counter
from unittest.mock import patch

import co3d_e2_exploratory_render as render
from co3d_e2_data import frame_from_arrays
from co3d_e2_drift_steps import OUT as STEPS_OUT


base, np, torch = render.base, render.np, render.torch
OUT = base.OUT / "drift_24_render_preview"
OBJECT = "426_59617_115270"
SEED = 0
SNAPSHOTS = {"16-step drift": 16, "24-step drift": 24}
PANEL_VIEWS = ("000027.png", "000073.png", "000132.png", "000197.png")


def archived_stage(path, fingerprint):
    pointer = base.read(path / "completed.json")
    attempt = base.ROOT / pointer["attempt"]
    if pointer["input_fingerprint"] != fingerprint or attempt.parent != path or not attempt.is_dir():
        raise ValueError(f"Archived render stage differs: {path}")
    return attempt


def run(out, reader):
    from scene import sceneLoadTypeCallbacks

    sweep = base.read(STEPS_OUT / "config.json")
    sweep_done = base.read(STEPS_OUT / "completion.json")
    former = base.read(render.OUT / "config.json")
    recovery = base.read(render.OUT / "recovery.json")
    former_hash = render.oracle.sha256(render.OUT / "config.json")
    if (sweep_done["status"] != "complete" or sweep["split"] != "validation" or sweep["test_opened"]
            or sweep["stochastic_term"] != 0 or sweep["sigma"] != base.SIGMAS[5]
            or not set(SNAPSHOTS.values()) <= set(sweep["snapshots"])
            or OBJECT not in sweep["objects"] or SEED not in sweep["seeds"]
            or sweep["manifest"] != former["manifest"] or sweep["gate"] != former["gate_preserved"]
            or former_hash != recovery["stage_config_sha256"]):
        raise ValueError("Expected the completed Validation drift sweep and archived render")
    base.checked(sweep["runner"])
    base.checked(sweep["gate"])
    base.checked(recovery["runner"])
    manifest = base.read(base.checked(sweep["manifest"]))
    entry = next(row for row in manifest["objects"] if row["object"] == OBJECT and row["split"] == "validation")
    archive = render.OUT / OBJECT
    setup = archived_stage(archive / "input", former_hash)
    common = archived_stage(archive / "common", former_hash)
    shared = base.read(common / "common.json")
    scene, data = setup / "scene", setup / "data"
    split = base.read(setup / "scene.json")
    test = split["test"]
    if (split["train"] != sorted(entry["views"]) or set(test) & set(entry["views24"])
            or not set(PANEL_VIEWS) <= set(test) or set(shared["training_views"]) != set(split["train"])):
        raise ValueError("Archived training or held-out cameras differ")
    state = render.oracle.load_common(torch, base.checked(shared["checkpoint"]), "cpu")
    replay = render.oracle.checkpoint_audit(np, torch, state, split["train"], split["extent"])["continuation_order"]
    with np.load(base.checked(entry["observation"])) as observed:
        frame = frame_from_arrays(observed)
    snapshot_path = STEPS_OUT / f"{OBJECT}_seed{SEED}.npz"
    with np.load(snapshot_path) as saved:
        local = {arm: saved[f"step_{step}"] for arm, step in SNAPSHOTS.items()}
    if any(points.shape != (base.K, 3) or not np.isfinite(points).all() for points in local.values()):
        raise ValueError("Expected 128 finite raw coordinates for both snapshots")
    world = {arm: frame.world(points).astype(np.float32) for arm, points in local.items()}
    record = dict(scene=str(scene.relative_to(base.ROOT)), checkpoint=shared["checkpoint"],
                  scale=frame.scale, continuation_order=replay)
    targets = {view: (render.pixels(np, data / "images_4" / view),
                      render.oracle.load_mask(data / "masks" / view)) for view in test}

    out.mkdir(parents=True, exist_ok=True)
    config_path = out / "config.json"
    config = dict(object=OBJECT, seed=SEED, train=split["train"], held_out=test, panel_views=list(PANEL_VIEWS),
                  coordinate_source=base.file_record(snapshot_path), common_checkpoint=shared["checkpoint"],
                  renderer_config=base.file_record(render.OUT / "config.json"),
                  runner=base.file_record(Path(__file__).resolve()), gpu=torch.cuda.get_device_name(0),
                  torch=str(torch.__version__), candidates_per_arm=base.K, reference_near_start=True,
                  scope="raw snapshots inserted at 600, reference-assisted Validation preview", test_opened=False)
    if config_path.is_file():
        if base.read(config_path) != config:
            raise ValueError("Use a fresh --output for a different preview configuration")
    else:
        base.write_json(config_path, config)
    fingerprint = render.oracle.sha256(config_path)

    def arm_result(directory, label, native, xyz):
        directory.mkdir(exist_ok=True)
        return render.checked_stage(directory, fingerprint,
                                    lambda path: render.render_arm(path, label, record, former, targets, None, native, xyz))

    with patch.dict(sceneLoadTypeCallbacks, {"Colmap": reader}):
        vanilla = arm_result(out / "vanilla", "Vanilla", None, None)
        native = render.oracle.load_common(torch, vanilla / "density_rng.pth", "cpu")
        if list(native) != former["schedule"]["density"]:
            raise ValueError("Incompatible Vanilla density-control replay")
        paths = {"Vanilla": vanilla}
        for arm, points in world.items():
            paths[arm] = arm_result(out / f"step_{SNAPSHOTS[arm]}", arm, native, points)

    rows, per_view = [], []
    for arm, path in paths.items():
        metrics = base.read(path / "metrics.json")
        expected_count = 0 if arm == "Vanilla" else base.K
        final = [row for row in metrics["per_view"] if row["stage"] == "final"]
        if ([row["view"] for row in final] != test
                or metrics["append_counts"][1] - metrics["append_counts"][0] != expected_count):
            raise ValueError(f"Mismatched render views or point count: {arm}")
        rows.append(dict(arm=arm, inserted=expected_count, views=len(final),
                         PSNR_fg=mean(row["PSNR_fg"] for row in final),
                         SSIM_fg=mean(row["SSIM_fg"] for row in final)))
        per_view.extend(dict(arm=arm, **row) for row in final)

    with patch.object(render, "ARMS", tuple(paths)):
        render.panel(out / "comparison.png", data, paths, PANEL_VIEWS)
    base.csv_rows(out / "summary.csv", rows)
    base.csv_rows(out / "per_view.csv", per_view)
    base.checked(sweep["gate"])
    return len(per_view)


def main():
    from scene.dataset_readers import readColmapSceneInfo

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    out = parser.parse_args().output.resolve()
    if out == base.ROOT / "runs" or not out.is_relative_to(base.ROOT / "runs"):
        parser.error("Use a dedicated output directory below runs/")
    if not torch.cuda.is_available():
        parser.error("Run this render in the GPU terminal with CUDA available.")
    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    started = perf_counter()
    count = run(out, partial(readColmapSceneInfo, llffhold=0))
    base.write_json(out / "completion.json", dict(status="complete", rows=count, seconds=perf_counter() - started))
    print(f"Complete: {out / 'comparison.png'}", flush=True)


if __name__ == "__main__":
    main()
