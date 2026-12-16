"""Render E survivors with and without restoring rejected Voxel positions."""

from argparse import ArgumentParser
from functools import partial
from pathlib import Path
from statistics import mean
from time import perf_counter
from unittest.mock import patch

import co3d_e2_exploratory_render as render
import co3d_e2_render_drift_preview as preview
from co3d_e2_data import NOVELTY, frame_from_arrays
from co3d_e2_voxel_refinement import OUT as REFINEMENT
from scipy.spatial import cKDTree


base, np, torch = render.base, render.np, render.torch
OUT = base.OUT / "voxel_e_addback_render"
OBJECT = preview.OBJECT
SEEDS = (0, 1, 2)
LABELS = {"kept": "E survivors", "restored": "E survivors + original"}


def rejected_indices(raw, kept):
    """Match the accepted subsequence in the filter's original traversal order."""
    accepted = np.zeros(len(raw), dtype=bool)
    next_kept = 0
    for index, point in enumerate(raw):
        if next_kept == len(kept):
            break
        if np.array_equal(point, kept[next_kept]):
            accepted[index] = True
            next_kept += 1
    if next_kept != len(kept):
        raise ValueError("Filtered coordinates differ from the original ordering")
    return np.flatnonzero(~accepted)


def make_candidates(frozen, frame):
    seed = frozen["seed"]
    with np.load(base.checked(frozen["file"])) as data:
        original = data["raw_voxel"]
        moved = data["raw_voxel_e24"]
        kept = data["accepted_voxel_e24"]
    with np.load(base.checked(frozen["voxel"])) as old:
        np.testing.assert_array_equal(original, old["xyz"])
    if (original.shape != (base.K, 3) or moved.shape != original.shape or not 0 < len(kept) < base.K
            or not all(np.isfinite(array).all() for array in (original, moved, kept))):
        raise ValueError(f"Expected finite candidates and some rejected points: seed {seed}")
    rejected = rejected_indices(moved, kept)
    restored = original[rejected]
    overlaps = int((cKDTree(kept).query(restored)[0] < NOVELTY).sum())
    local = dict(kept=kept, restored=np.concatenate((kept, restored)))
    world = {arm: frame.world(points).astype(np.float32) for arm, points in local.items()}
    np.testing.assert_array_equal(world["restored"][:len(kept)], world["kept"])
    return world, dict(seed=seed, kept=len(kept), added_back=len(restored), restored_total=base.K,
                       added_back_within_spacing_of_kept=overlaps, rejected_indices=rejected.tolist())


def run(out, reader):
    from scene import sceneLoadTypeCallbacks

    ref = base.read(REFINEMENT / "config.json")
    ref_done = base.read(REFINEMENT / "completion.json")
    former = base.read(render.OUT / "config.json")
    recovery = base.read(render.OUT / "recovery.json")
    saved_preview = base.read(preview.OUT / "config.json")
    former_hash = render.oracle.sha256(render.OUT / "config.json")
    if (ref_done["status"] != "complete" or ref["split"] != "validation" or ref["test_opened"]
            or ref["reference_used_for_proposals"] or ref["manifest"] != former["manifest"]
            or ref["gate"] != former["gate_preserved"] or former_hash != recovery["stage_config_sha256"]
            or base.read(preview.OUT / "completion.json")["status"] != "complete"
            or saved_preview["object"] != OBJECT):
        raise ValueError("Expected completed Validation refinement and rendering archives")
    base.checked(ref["runner"])
    base.checked(ref["gate"])
    base.checked(recovery["runner"])
    base.checked(saved_preview["renderer_config"])
    base.checked(saved_preview["runner"])

    manifest = base.read(base.checked(ref["manifest"]))
    entry = next(e for e in manifest["objects"] if e["object"] == OBJECT and e["split"] == "validation")
    archived = render.OUT / OBJECT
    setup = preview.archived_stage(archived / "input", former_hash)
    common = preview.archived_stage(archived / "common", former_hash)
    shared = base.read(common / "common.json")
    scene, data = setup / "scene", setup / "data"
    split = base.read(setup / "scene.json")
    test = split["test"]
    if (split["train"] != sorted(entry["views"]) or set(test) & set(entry["views24"])
            or not set(preview.PANEL_VIEWS) <= set(test) or set(shared["training_views"]) != set(split["train"])
            or shared["checkpoint"] != saved_preview["common_checkpoint"] or test != saved_preview["held_out"]):
        raise ValueError("The archived checkpoint or camera split differs")
    state = render.oracle.load_common(torch, base.checked(shared["checkpoint"]), "cpu")
    replay = render.oracle.checkpoint_audit(np, torch, state, split["train"], split["extent"])["continuation_order"]
    vanilla = preview.archived_stage(preview.OUT / "vanilla", render.oracle.sha256(preview.OUT / "config.json"))
    native_path = vanilla / "density_rng.pth"
    native = render.oracle.load_common(torch, native_path, "cpu")
    if list(native) != former["schedule"]["density"]:
        raise ValueError("Incompatible density control replay")
    with np.load(base.checked(entry["observation"])) as observed:
        frame = frame_from_arrays(observed)
    frozen_path = REFINEMENT / "frozen_proposals.json"
    frozen = {row["seed"]: row for row in base.read(frozen_path) if row["object"] == OBJECT}
    prepared = {seed: make_candidates(frozen[seed], frame) for seed in SEEDS}
    record = dict(scene=str(scene.relative_to(base.ROOT)), checkpoint=shared["checkpoint"],
                  scale=frame.scale, continuation_order=replay)
    targets = {view: (render.pixels(np, data / "images_4" / view), render.oracle.load_mask(data / "masks" / view))
               for view in test}

    out.mkdir(parents=True, exist_ok=True)
    config_path = out / "config.json"
    config = dict(object=OBJECT, seeds=list(SEEDS), train=split["train"], held_out=test,
                  common_checkpoint=shared["checkpoint"], native_rng=base.file_record(native_path),
                  renderer_config=base.file_record(render.OUT / "config.json"),
                  coordinate_manifest=base.file_record(frozen_path), coordinate_files=[frozen[s]["file"] for s in SEEDS],
                  runner=base.file_record(Path(__file__).resolve()), gpu=torch.cuda.get_device_name(0),
                  torch=str(torch.__version__), restore_rule="append all original rejected positions; retain every survivor",
                  scope="Validation render pilot from 600 to 1000", test_opened=False)
    if config_path.is_file():
        if base.read(config_path) != config:
            raise ValueError("Use a fresh --output for a different preview configuration")
    else:
        base.write_json(config_path, config)
    fingerprint = render.oracle.sha256(config_path)
    base.write_json(out / "restoration_audit.json", [audit for _, audit in prepared.values()])

    pairs, per_view = [], []
    with patch.dict(sceneLoadTypeCallbacks, {"Colmap": reader}), patch.object(render, "ARMS", tuple(LABELS.values())):
        for seed, (world, audit) in prepared.items():
            paths, scores = {}, {}
            for arm, label in LABELS.items():
                directory = out / f"seed_{seed}" / arm
                directory.mkdir(parents=True, exist_ok=True)
                points = world[arm]
                path = render.checked_stage(directory, fingerprint, lambda path:
                    render.render_arm(path, label, record, former, targets, None, native, points))
                paths[label] = path
                result = base.read(path / "metrics.json")
                final = [row for row in result["per_view"] if row["stage"] == "final"]
                if [row["view"] for row in final] != test or result["append_counts"][1] - result["append_counts"][0] != len(points):
                    raise ValueError(f"Mismatched render views or point count: seed {seed}, {arm}")
                scores[arm] = {key: mean(row[key] for row in final) for key in ("PSNR_fg", "SSIM_fg")}
                per_view.extend(dict(seed=seed, arm=arm, **row) for row in final)
            render.panel(out / f"comparison_seed{seed}.png", data, paths, preview.PANEL_VIEWS)
            pairs.append(dict(seed=seed, kept_count=audit["kept"], restored_count=base.K,
                              added_back=audit["added_back"], kept_PSNR_fg=scores["kept"]["PSNR_fg"],
                              restored_PSNR_fg=scores["restored"]["PSNR_fg"],
                              delta_PSNR_fg=scores["restored"]["PSNR_fg"] - scores["kept"]["PSNR_fg"],
                              kept_SSIM_fg=scores["kept"]["SSIM_fg"], restored_SSIM_fg=scores["restored"]["SSIM_fg"],
                              delta_SSIM_fg=scores["restored"]["SSIM_fg"] - scores["kept"]["SSIM_fg"]))

    base.csv_rows(out / "paired.csv", pairs)
    base.csv_rows(out / "per_view.csv", per_view)
    base.write_json(out / "summary.json", {key: mean(row[key] for row in pairs) for key in pairs[0] if key != "seed"})
    base.checked(ref["gate"])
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
    print(f"Complete: {out / 'paired.csv'}", flush=True)


if __name__ == "__main__":
    main()
