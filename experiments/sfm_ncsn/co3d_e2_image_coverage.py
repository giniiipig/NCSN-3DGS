"""Train E2 with a soft silhouette objective and evaluate held-out 3DGS renders."""

from argparse import ArgumentParser
from hashlib import sha256
from os.path import relpath
from pathlib import Path
from unittest.mock import patch
import traceback

import co3d_e2_coverage_ablation as coverage
import co3d_e2_audit_render_alpha as alpha_audit
import co3d_e2_render_coverage_ablation as previous
from co3d_e2_render_drift_preview import archived_stage
import cv2
import numpy as np
import torch


base, ev, domain = coverage.base, coverage.ev, coverage.domain
prior, render, regional = previous.prior, previous.render, previous.regional
ARMS = ("voxel", "dsm_coverage", "image_coverage")
CONTRASTS = (("image_coverage", "dsm_coverage"), ("image_coverage", "voxel"), ("dsm_coverage", "voxel"))
SIZE = (640, 480)
SAMPLES = 128
SIGMA_PX = 8.0
WEIGHT = 0.1


def sample_pixels(scene, name):
    rng = np.random.default_rng(ev.draw_seed(name, "image-coverage-train-samples", 0, 0))
    result = []
    for camera, mask in zip(ev.cameras_from_arrays(scene), scene["masks"], strict=True):
        if mask.shape != (SIZE[1], SIZE[0]):
            raise ValueError(f"Unexpected mask size: {name}")
        uv, _, inside = camera.project(scene["world"])
        occupied = np.zeros(mask.shape, np.uint8)
        u, v = np.floor(uv[inside]).astype(int).T
        occupied[v, u] = 1
        if occupied.any():
            distance = cv2.distanceTransform(1 - occupied, cv2.DIST_L2, 5)
            missing = np.clip(distance / (2 * SIGMA_PX), 0, 1)
        else:
            missing = np.ones(mask.shape, dtype=np.float32)
        border = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5)
        foreground = np.argwhere(mask)
        background = np.argwhere((~mask) & (border <= 3 * SIGMA_PX))
        if not len(foreground) or not len(background):
            result.append((np.zeros((SAMPLES, 2)), np.zeros((SAMPLES, 2)), np.zeros(SAMPLES), 0.0))
            continue
        y, x = foreground[rng.choice(len(foreground), SAMPLES, replace=len(foreground) < SAMPLES)].T
        by, bx = background[rng.choice(len(background), SAMPLES, replace=len(background) < SAMPLES)].T
        result.append((np.stack((x, y), axis=-1) + 0.5, np.stack((bx, by), axis=-1) + 0.5,
                       0.25 + 0.75 * missing[y, x], 1.0))
    return tuple(np.asarray(x, dtype=np.float32) for x in zip(*result, strict=True))


def projected_alpha(points, rotation, translation, focal, principal, pixels):
    camera = torch.einsum("bvij,bkj->bvki", rotation, points) + translation[:, :, None]
    z = camera[..., 2]
    # Convert from E2's normalized image coordinates to pixel coordinates.
    projected = (camera[..., :2] / z.clamp_min(0.01)[..., None] * focal[:, :, None]
                 + principal[:, :, None]) * points.new_tensor(SIZE)
    delta = pixels[:, :, :, None] - projected[:, :, None]
    d2 = delta.square().sum(dim=-1)
    strengths = 0.5 * torch.exp(-d2 / (2 * SIGMA_PX**2)) * (z[:, :, None] > 0.01)
    return -torch.expm1(torch.log1p(-strengths).sum(dim=-1))


def image_objective(samples):
    def loss(y, prediction, levels, condition, names):
        selected = [i for i, width in enumerate(levels) if width == coverage.BANDWIDTH]
        if not selected:
            return prediction.new_zeros(())
        fg, bg, weight, usable = (torch.as_tensor(np.stack(rows), device=y.device)
                          for rows in zip(*(samples[names[i]] for i in selected), strict=True))
        # This estimate depends on E2's predicted noise, so the image loss trains E2.
        estimate = y[selected] - coverage.BANDWIDTH * prediction[selected]
        alpha = projected_alpha(estimate, *(getattr(condition, key)[selected] for key in
                                           ("camera_R", "camera_T", "focal", "principal")),
                                torch.cat((fg, bg), dim=2))
        foreground, background = alpha.split(SAMPLES, dim=2)
        foreground_loss = ((1 - foreground) * weight).sum() / weight.sum().clamp_min(1)
        background_loss = (background.mean(dim=2) * usable).sum() / usable.sum().clamp_min(1)
        return WEIGHT * (foreground_loss + background_loss)

    return loss


def inputs():
    manifest_path = base.OUT / "manifest.json"
    manifest = base.file_record(manifest_path)
    objects = base.read(manifest_path)["objects"]
    train_entries = [r for r in objects if r["split"] == "train"]
    validation = [r for r in objects if r["split"] == "validation"]
    train = base.datasets(base.OUT, "train")
    old_cfg = base.read(previous.SOURCE / "config.json")
    archived, renderer, render_entries, _ = previous.inputs()
    old_render_cfg = previous.OUT / "config.json"
    if (old_cfg["manifest"] != manifest or old_cfg["protocol"] != base.PROTOCOL or old_cfg["test_opened"]
            or (old_cfg["steps"], old_cfg["coverage_weight"], old_cfg["coverage_sigma"])
            != (base.STEPS, coverage.WEIGHT, coverage.BANDWIDTH)
            or len(train) != 95 or len(validation) != 10 or set(render_entries) != {r["object"] for r in validation}
            or base.read(previous.OUT / "completion.json")["status"] != "complete"):
        raise ValueError("Expected the completed E2+3D coverage experiment and frozen split")
    cv2.setNumThreads(1)
    samples = {}
    for row in train_entries:
        with np.load(base.checked(row["observation"])) as saved:
            np.testing.assert_array_equal(saved["views"], row["views"])
            samples[row["object"]] = sample_pixels(saved, row["object"])
    trajectory, radius, seeds, ref = domain.frozen_inputs(set(samples))
    if ref != old_cfg["trajectories"] or set(samples) != {name for name, _, _ in train}:
        raise ValueError("E2 training paths or observations differ from the earlier comparison")
    frozen = {(r["object"], r["seed"]): r["file"]
              for r in base.read(previous.SOURCE / "frozen_proposals.json")}
    checkpoints = {(r["object"], r["seed"]): r["proposal"]
                   for r in base.read(coverage.gate.OUT / "frozen_proposals.json") if r["arm"] == "deficit_voxel"}
    if set(frozen) != set(checkpoints) or len(frozen) != 30:
        raise ValueError("Incomplete frozen Validation proposals")
    replay = {}
    old_fingerprint = render.oracle.sha256(old_render_cfg)
    for name, entry in render_entries.items():
        with (np.load(base.checked(frozen[name, prior.RENDER_SEED])) as saved,
              np.load(base.checked(entry["observation"])) as observation):
            world = ev.frame_from_arrays(observation).world(saved["dsm_coverage"]).astype(np.float32)
        stage = archived_stage(previous.OUT / name / "dsm_coverage",
                               sha256(old_fingerprint.encode() + world.tobytes()).hexdigest())
        replay[name] = base.file_record(stage / "metrics.json")
    archived.update(arms=list(ARMS), primary_contrast=list(CONTRASTS[0]), manifest=manifest,
                    runner=base.file_record(Path(__file__).resolve()), image_weight=WEIGHT,
                    pixel_sigma=SIGMA_PX, samples_per_class=SAMPLES, trajectories=ref,
                    training_helper=base.file_record(Path(domain.__file__).resolve()),
                    reused_e2_renders=replay, original_e2_render=base.file_record(old_render_cfg),
                    steps=base.STEPS, insertion_rule="fixed budget E2 drift and fallback")
    return (archived, renderer, render_entries, samples, train, validation, trajectory, radius, seeds,
            frozen, checkpoints)


def render_results(out, config, renderer, entries):
    manifest = base.read(out / "frozen_proposals.json")
    proposals = {r["object"]: r["file"] for r in manifest if r["seed"] == prior.RENDER_SEED}
    checked_stage = render.checked_stage

    def reuse_or_render(folder, fingerprint, run):
        name = folder.parent.name
        if folder.name == "voxel":
            return base.checked(config["archived"]["baselines"][name]["voxel"]).parent
        if folder.name == "dsm_coverage":
            return base.checked(config["reused_e2_renders"][name]).parent
        return checked_stage(folder, fingerprint, run)

    with (patch.object(prior, "ARMS", ARMS), patch.object(prior, "compare", regional.compare),
          patch.object(regional, "CONTRASTS", CONTRASTS), patch.object(render, "checked_stage", reuse_or_render)):
        return prior.evaluate_render(out, config, renderer, entries, proposals, render.oracle.sha256(out / "config.json"))


def audit_heldout_alpha(out, config, renderer, names):
    rows = []
    for name in names:
        info = config["render_inputs"][name]
        cameras, pipe, degree = alpha_audit.make_cameras(info, renderer)
        new_stage = base.ROOT / base.read(out / name / "image_coverage" / "completed.json")["attempt"]
        metrics_files = {
            "voxel": base.checked(config["archived"]["baselines"][name]["voxel"]),
            "dsm_coverage": base.checked(config["reused_e2_renders"][name]),
            "image_coverage": new_stage / "metrics.json",
        }
        for arm, path in metrics_files.items():
            model = alpha_audit.load_model(base.checked(base.read(path)["artifacts"]["checkpoint"]), degree)
            for view in info["split"]["test"]:
                _, alpha = alpha_audit.images(cameras[view], model, pipe)
                mask = render.oracle.load_mask(base.ROOT / info["data"] / "masks" / view)
                rows.append(dict(object=name, arm=arm, view=view, foreground_alpha=float(alpha[mask].mean()),
                                 foreground_low_alpha=float((alpha[mask] < 0.5).mean()),
                                 background_alpha=float(alpha[~mask].mean()) if (~mask).any() else None))
    base.csv_rows(out / "alpha_per_view.csv", rows)
    per_object = []
    for name in names:
        for arm in ARMS:
            selected = [r for r in rows if r["object"] == name and r["arm"] == arm]
            values = {}
            for key in ("foreground_alpha", "foreground_low_alpha", "background_alpha"):
                defined = [r[key] for r in selected if r[key] is not None]
                values[key] = float(np.mean(defined)) if defined else None
            per_object.append(dict(object=name, arm=arm, **values))
    base.csv_rows(out / "alpha_per_object.csv", per_object)
    return len(rows)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("/tmp/ncsn-e2-image-coverage"))
    parser.add_argument("--check-inputs", action="store_true")
    args = parser.parse_args()
    directory = args.output.resolve()
    if directory == Path("/tmp") or not directory.is_relative_to(Path("/tmp")):
        parser.error("Use a dedicated output directory under /tmp")
    if not args.check_inputs and not torch.cuda.is_available():
        parser.error("Run in the user GPU terminal")
    out = base.ROOT / relpath(directory, base.ROOT)
    config, renderer, entries, samples, train, validation, trajectory, radius, seeds, frozen, voxel = inputs()
    usable = sum(int(item[3].sum()) for item in samples.values())
    print(f"Checked {len(samples)} Train objects ({usable} usable mask views) and "
          f"{len(entries)} Validation objects.", flush=True)
    if args.check_inputs:
        name, encoded, pool = next(row for row in train if samples[row[0]][3].any())
        points = torch.from_numpy(pool[np.arange(ev.K) % len(pool)]).unsqueeze(0)
        prediction = torch.zeros_like(points, requires_grad=True)
        loss = image_objective(samples)(points, prediction, [coverage.BANDWIDTH],
                                        base.batch_condition([encoded], "cpu"), [name])
        gradient, = torch.autograd.grad(loss, prediction)
        if not torch.isfinite(loss) or not torch.isfinite(gradient).all() or not gradient.abs().max() > 0:
            raise ValueError("Image coverage loss preflight produced no finite gradient")
        print(f"Train mask loss and gradient checked: {float(loss.detach()):.6f}.", flush=True)
        return
    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    config.update(gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__), cuda=torch.version.cuda)
    old = base.read(previous.OUT / "config.json")
    if any(config[key] != old[key] for key in ("gpu", "torch", "cuda")):
        parser.error("Reusing archived renders requires the same GPU model, Torch and CUDA")
    out.mkdir(parents=True, exist_ok=True)
    config_path = out / "config.json"
    if config_path.exists() and base.read(config_path) != config:
        parser.error("Existing configuration differs. Use a fresh output directory.")
    if not config_path.exists():
        base.write_json(config_path, config)
    stage = "train"
    try:
        checkpoint = out / "E" / f"step_{base.STEPS}.pth"
        if not checkpoint.exists():
            domain.train(out, "E", train, trajectory, radius, seeds, coverage_loss=coverage.coverage_loss,
                         image_loss=image_objective(samples))
        stage = "geometry"
        scored, geometry_criteria = coverage.evaluate(
            out, validation, voxel, torch.device(domain.DEVICE), arms=ARMS,
            checkpoint_paths={"image_coverage": checkpoint}, frozen_placements={"dsm_coverage": frozen})
        stage = "render"
        arms, views = render_results(out, config, renderer, entries)
        stage = "alpha"
        alpha_rows = audit_heldout_alpha(out, config, renderer, entries)
        if (scored, arms, views, alpha_rows) != (90, 30, 1200, 1200):
            raise ValueError("Incomplete geometry or rendering grid")
    except BaseException:
        (out / "failure.log").write_text(traceback.format_exc())
        base.write_json(out / "completion.json", dict(status="failed", stage=stage))
        raise
    base.write_json(out / "completion.json", dict(status="complete", geometry_rows=scored, render_arms=arms,
                                                   render_views=views, alpha_rows=alpha_rows,
                                                   geometry_criteria=geometry_criteria))
    print(f"Results: {directory / 'render_paired.csv'}", flush=True)


if __name__ == "__main__":
    main()
