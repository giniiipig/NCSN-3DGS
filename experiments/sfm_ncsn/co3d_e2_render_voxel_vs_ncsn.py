"""Render Deficit Voxel candidates against their filtered E-refined positions."""

from argparse import ArgumentParser
from functools import partial
from pathlib import Path
from statistics import mean
from time import perf_counter
from unittest.mock import patch

import co3d_e2_exploratory_render as render
import co3d_e2_render_drift_preview as preview
import co3d_e2_voxel_refinement as refinement
from co3d_e2_data import frame_from_arrays


base, np, torch = render.base, render.np, render.torch
OUT = base.OUT / "voxel_vs_ncsn_render"
OBJECT = preview.OBJECT
SEEDS = (0, 1, 2)
ARMS = ("voxel", "voxel_e24")
LABELS = {"voxel": "Deficit Voxel", "voxel_e24": "Voxel + NCSN E (filtered)"}


def load_candidates(frozen, frame):
    candidates, audit = {}, []
    for seed in SEEDS:
        record = frozen[seed]
        with np.load(base.checked(record["file"])) as saved:
            voxel = saved["accepted_voxel"]
            moved = saved["accepted_voxel_e24"]
            raw_voxel = saved["raw_voxel"]
            raw_refined = saved["raw_voxel_e24"]
        with np.load(base.checked(record["voxel"])) as original:
            np.testing.assert_array_equal(raw_voxel, original["xyz"])
        if (voxel.shape != (base.K, 3) or raw_voxel.shape != (base.K, 3)
                or raw_refined.shape != raw_voxel.shape):
            raise ValueError(f"Expected {base.K} raw and accepted Voxel points: seed {seed}")
        if (moved.ndim != 2 or moved.shape[1] != 3 or not 0 < len(moved) <= base.K
                or not all(np.isfinite(points).all() for points in (voxel, moved, raw_voxel, raw_refined))):
            raise ValueError(f"Expected finite filtered candidates: seed {seed}")

        def verify_subsequence(raw, accepted, arm):
            pos = 0
            for point in raw:
                if pos < len(accepted) and np.array_equal(point, accepted[pos]):
                    pos += 1
            if pos != len(accepted):
                raise ValueError(f"Accepted points are not an ordered subset: seed {seed}, {arm}")

        verify_subsequence(raw_voxel, voxel, "voxel")
        verify_subsequence(raw_refined, moved, "voxel_e24")
        record_audit = record["audits"]
        if (record_audit["voxel"]["accepted"] != len(voxel)
                or record_audit["voxel_e24"]["accepted"] != len(moved)):
            raise ValueError(f"Filtered point counts disagree with the saved audit: seed {seed}")
        audit.append(dict(seed=seed, voxel_count=len(voxel), voxel_e_count=len(moved),
                          removed_by_e_filter=base.K-len(moved),
                          mean_raw_ncsn_displacement=float(np.linalg.norm(raw_refined-raw_voxel, axis=1).mean())))
        candidates[seed] = {"voxel": frame.world(voxel).astype(np.float32),
                            "voxel_e24": frame.world(moved).astype(np.float32)}
    return candidates, audit


def run(out, reader):
    from scene import sceneLoadTypeCallbacks

    ref = base.read(refinement.OUT / "config.json")
    done = base.read(refinement.OUT / "completion.json")
    prior_render = base.read(render.OUT / "config.json")
    recovery = base.read(render.OUT / "recovery.json")
    saved_preview = base.read(preview.OUT / "config.json")
    prior_hash = render.oracle.sha256(render.OUT / "config.json")
    if (done["status"] != "complete" or ref["split"] != "validation" or ref["test_opened"]
            or ref["reference_used_for_proposals"] or prior_hash != recovery["stage_config_sha256"]
            or base.read(preview.OUT / "completion.json")["status"] != "complete"
            or saved_preview["object"] != OBJECT):
        raise ValueError("Expected completed Validation proposals and archived render setup")
    for item in (ref["runner"], ref["gate"], recovery["runner"],
                 saved_preview["renderer_config"], saved_preview["runner"]):
        base.checked(item)

    manifest = base.read(base.checked(ref["manifest"]))
    entry = next(row for row in manifest["objects"]
                 if row["object"] == OBJECT and row["split"] == "validation")
    archived = render.OUT / OBJECT
    setup = preview.archived_stage(archived / "input", prior_hash)
    common = preview.archived_stage(archived / "common", prior_hash)
    shared = base.read(common / "common.json")
    scene, data = setup / "scene", setup / "data"
    split = base.read(setup / "scene.json")
    if (split["train"] != sorted(entry["views"]) or set(split["test"]) & set(entry["views24"])
            or not set(preview.PANEL_VIEWS) <= set(split["test"])
            or shared["checkpoint"] != saved_preview["common_checkpoint"]
            or split["test"] != saved_preview["held_out"]):
        raise ValueError("Archived checkpoint or camera split differs from the prior preview")

    native_stage = preview.archived_stage(
        preview.OUT / "vanilla", render.oracle.sha256(preview.OUT / "config.json"))
    native_path = native_stage / "density_rng.pth"
    native = render.oracle.load_common(torch, native_path, "cpu")
    if list(native) != prior_render["schedule"]["density"]:
        raise ValueError("Incompatible density-control replay")
    with np.load(base.checked(entry["observation"])) as observed:
        frame = frame_from_arrays(observed)
    frozen = {row["seed"]: row for row in base.read(refinement.OUT / "frozen_proposals.json")
              if row["object"] == OBJECT}
    candidates, audit = load_candidates(frozen, frame)

    setup_record = dict(scene=str(scene.relative_to(base.ROOT)), checkpoint=shared["checkpoint"],
                        scale=frame.scale,
                        continuation_order=render.oracle.checkpoint_audit(
                            np, torch, render.oracle.load_common(torch, base.checked(shared["checkpoint"]), "cpu"),
                            split["train"], split["extent"])["continuation_order"])
    targets = {view: (render.pixels(np, data / "images_4" / view),
                      render.oracle.load_mask(data / "masks" / view)) for view in split["test"]}

    out.mkdir(parents=True, exist_ok=True)
    config = dict(object=OBJECT, split="validation", seeds=list(SEEDS), arms=list(ARMS),
                  labels=LABELS, train=split["train"], held_out=split["test"],
                  point_count=base.K, steps=ref["steps"], sigma=ref["sigma"],
                  stochastic_term=0, common_checkpoint=shared["checkpoint"],
                  native_rng=base.file_record(native_path),
                  refinement_config=base.file_record(refinement.OUT / "config.json"),
                  coordinate_manifest=base.file_record(refinement.OUT / "frozen_proposals.json"),
                  renderer_config=base.file_record(render.OUT / "config.json"),
                  runner=base.file_record(Path(__file__).resolve()), gpu=torch.cuda.get_device_name(0),
                  torch=str(torch.__version__), test_opened=False,
                  comparison="accepted Deficit Voxel candidates versus accepted 24-step E-refined candidates",
                  filter_applied=True,
                  point_counts="Voxel retains 128; E-refined arm uses the points accepted by the same geometry filter",
                  scope="single-object Validation rendering pilot, common 600-step checkpoint continued to 1000")
    config_path = out / "config.json"
    if config_path.exists() and base.read(config_path) != config:
        previous = base.read(config_path)
        previous_runner = previous.get("runner", {})
        if (previous_runner.get("path") != config["runner"]["path"]
                or previous != dict(config, runner=previous_runner)):
            raise ValueError("Existing configuration differs; use a fresh --output directory")
        base.write_json(out / "runner_revision_audit.json", dict(
            previous_runner=previous_runner, current_runner=config["runner"],
            compatible_change="Only the post-render inserted-point-count assertion was corrected from fixed 128 to the actual filtered candidate count; render inputs and procedure are unchanged.",
            seed_0_attempts_reused=True))
        config = previous
    elif not config_path.exists():
        base.write_json(config_path, config)
    fingerprint = render.oracle.sha256(config_path)
    base.write_json(out / "candidate_audit.json", audit)

    per_view, paired = [], []
    with patch.dict(sceneLoadTypeCallbacks, {"Colmap": reader}), patch.object(render, "ARMS", ARMS):
        for seed in SEEDS:
            paths, scores = {}, {}
            for arm in ARMS:
                folder = out / f"seed_{seed}" / arm
                folder.mkdir(parents=True, exist_ok=True)
                xyz = candidates[seed][arm]
                stage = render.checked_stage(folder, fingerprint, lambda path:
                    render.render_arm(path, LABELS[arm], setup_record, prior_render,
                                      targets, None, native, xyz))
                paths[arm] = stage
                result = base.read(stage / "metrics.json")
                final = [row for row in result["per_view"] if row["stage"] == "final"]
                if ([row["view"] for row in final] != split["test"]
                        or result["append_counts"][1] - result["append_counts"][0] != len(xyz)):
                    raise ValueError(f"Unexpected view list or point count for seed {seed}/{arm}")
                scores[arm] = {key: mean(row[key] for row in final)
                               for key in ("PSNR_fg", "SSIM_fg")}
                per_view.extend(dict(seed=seed, arm=arm, **row) for row in final)
            render.panel(out / f"comparison_seed{seed}.png", data, paths, preview.PANEL_VIEWS)
            paired.append(dict(seed=seed, point_count=base.K,
                               voxel_PSNR_fg=scores["voxel"]["PSNR_fg"],
                               voxel_e24_PSNR_fg=scores["voxel_e24"]["PSNR_fg"],
                               delta_PSNR_fg=scores["voxel_e24"]["PSNR_fg"]-scores["voxel"]["PSNR_fg"],
                               voxel_SSIM_fg=scores["voxel"]["SSIM_fg"],
                               voxel_e24_SSIM_fg=scores["voxel_e24"]["SSIM_fg"],
                               delta_SSIM_fg=scores["voxel_e24"]["SSIM_fg"]-scores["voxel"]["SSIM_fg"]))

    base.csv_rows(out / "paired.csv", paired)
    base.csv_rows(out / "per_view.csv", per_view)
    base.write_json(out / "summary.json", {key: mean(row[key] for row in paired)
                                           for key in paired[0] if key != "seed"})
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
        parser.error("Run this rendering comparison in the GPU terminal with CUDA available.")
    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    started = perf_counter()
    count = run(out, partial(readColmapSceneInfo, llffhold=0))
    base.write_json(out / "completion.json", dict(status="complete", rows=count,
                                                   seconds=perf_counter()-started))
    print(f"Complete: {out / 'paired.csv'}", flush=True)


if __name__ == "__main__":
    main()
