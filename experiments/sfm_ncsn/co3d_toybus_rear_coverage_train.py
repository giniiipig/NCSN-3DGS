"""Reconstruct the Toybus 426 rear-view coverage pilot from the archived protocol."""
from argparse import ArgumentParser
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.ndimage import distance_transform_edt
import torch

from co3d_e2_data import ROOT, archive_metadata, checked, encode_input, file_record, frame_from_arrays, read
from co3d_e2_eval import batch_condition
from co3d_e2_final_e_gate import model
from co3d_toybus import SIZE, calibrated_camera, materialize, open_parts
from co3d_toybus_rear_completion import (
    BUDGET, CHECKPOINT, LIMIT, NOISE, SEAM, SEEDS, TRAIN_STEPS, Residual, allowed,
    bounded_replace, fit_body, in_rear, inputs, label_score, load_observation, metrics, save_csv, write,
)
from co3d_toybus_rear_landmark_alignment import PILOT_FITS
from co3d_toybus_rear_layout import CASE, CAP_POINTS, aligned_body, candidate_surfaces, spread
from co3d_toybus_rear_render import admission
from final_validation import configure_local_dependencies
from ncsn.conditional_points import langevin_step
from ncsn.geometry import PinholeCamera

LAYOUT = ROOT / "runs/co3dv2_toybus_rear_layout_426"
TRAIN_COUNT = 8
SAMPLES = 256
SCALE = .08
OPACITY = .20
BACKGROUND_WEIGHT = .25
OVERLAP_WEIGHT = .10
DSM_WEIGHT = .10
MIN_SPACING = .045
RUN_SEED = 16


@dataclass
class Screen:
    camera: object
    pixels: torch.Tensor
    fixed_alpha: torch.Tensor


@dataclass
class TrainingCase:
    name: str
    points: torch.Tensor
    condition: object
    tangent: torch.Tensor
    screens: list
    target: np.ndarray
    views: list


def camera_pair(cameras, input_views, frame, body):
    names = sorted(set(cameras) - set(input_views))
    if len(names) < 2:
        return None
    centers = body.normal(frame.canonical(np.stack([cameras[name].center for name in names])))
    plane = centers[:, [0, 2]] - .5
    plane /= np.linalg.norm(plane, axis=1, keepdims=True).clip(min=1e-9)
    lateral, rear = np.abs(plane[:, 0]), plane[:, 1]
    rear_ids = np.flatnonzero(rear >= .75)
    oblique_ids = np.flatnonzero((rear >= .25) & (rear < .75))
    if not len(rear_ids) or not len(oblique_ids):
        return None
    rear_id = rear_ids[rear[rear_ids].argmax()]
    oblique_id = oblique_ids[(.65 * lateral[oblique_ids] + .76 * rear[oblique_ids]).argmax()]
    return [names[rear_id], names[oblique_id]]


def training_layout(scene, body):
    cap, returns = candidate_surfaces().values()
    seam_grid = returns[np.isclose(returns[:, 2], returns[:, 2].min())].copy()
    seam_grid[:, 2] = SEAM - .01
    seam_grid = body.canonical(seam_grid).astype(np.float32)
    seam_grid = seam_grid[allowed(seam_grid, scene, body)]
    if not len(seam_grid):
        raise ValueError("No eligible connection ring")
    first = seam_grid[np.argmin(np.linalg.norm(seam_grid - scene["xyz"].mean(0), axis=1))]
    seam = np.concatenate((first[None], spread(seam_grid, first[None], 50)))
    cap, returns = (body.canonical(pool).astype(np.float32) for pool in (cap, returns))
    cap = spread(cap[allowed(cap, scene, body)], seam, CAP_POINTS)
    returns = spread(returns[allowed(returns, scene, body)], np.concatenate((seam, cap)),
                     BUDGET - len(seam) - len(cap))
    return np.concatenate((seam, cap, returns))


def tangent_planes(points, body):
    normalized = body.normal(points)
    normal = np.zeros_like(points)
    offset = normalized[:, :2] - [.5, .53]
    normal[:, :2] = offset / np.maximum(np.linalg.norm(offset, axis=1, keepdims=True), 1e-8)
    cap = normalized[:, 2] >= .988
    normal[cap] = [0., 0., 1.]
    normal = normal.astype(np.float32) @ body.axes.astype(np.float32)
    project = np.eye(3, dtype=np.float32)[None] - normal[:, :, None] * normal[:, None, :]
    project[normalized[:, 2] <= SEAM] = 0
    return torch.from_numpy(project)


def constrain(start, proposed, tangent):
    delta = torch.einsum("kij,bkj->bki", tangent, proposed - start)
    length = torch.linalg.vector_norm(delta, dim=-1, keepdim=True)
    return start + delta * (LIMIT / length.clamp_min(LIMIT))


def splat_alpha(points, camera, pixels):
    rotation, translation, focal, center, scale = camera
    local = points @ rotation.T + translation
    depth = local[:, 2]
    safe_depth = depth.clamp_min(.01)
    uv = local[:, :2] * focal / safe_depth[:, None] + center
    radius = (scale * focal / safe_depth[:, None]).clamp_min(1.)
    d2 = ((pixels[:, None] - uv[None]) / radius[None]).square().sum(-1)
    alpha = OPACITY * torch.exp(-.5 * d2) * (depth > .01)
    return -torch.expm1(torch.log1p(-alpha).sum(-1))


def screen_for(camera, mask, observed, scale, rng):
    foreground = np.argwhere(mask)
    background = np.argwhere(~mask & (distance_transform_edt(~mask) <= 24))
    if not len(foreground) or not len(background):
        raise ValueError("Missing foreground or boundary background samples")
    pixels = torch.from_numpy(np.concatenate([
        group[rng.choice(len(group), SAMPLES, replace=len(group) < SAMPLES), ::-1]
        for group in (foreground, background)
    ]).astype(np.float32) + .5)
    projection = tuple(torch.as_tensor(x, dtype=torch.float32) for x in (
        camera.rotation, camera.translation, camera.focal, camera.principal_point, SCALE * scale,
    ))
    fixed = splat_alpha(torch.from_numpy(observed.astype(np.float32)), projection, pixels)
    return Screen(projection, pixels, fixed)


def prepare_train(train):
    rng = np.random.default_rng(RUN_SEED)
    rows = []
    with ExitStack() as stack:
        members = open_parts(stack)
        metadata = archive_metadata(members, set(train))
        for name, entry in sorted(train.items()):
            scene = load_observation(entry)
            frame = frame_from_arrays(scene)
            try:
                body = fit_body(scene)
            except ValueError:
                continue
            frames = metadata[name]
            cameras = {}
            for view in entry["views24"]:
                meta = frames[view]
                rotation, translation, focal, _ = calibrated_camera(np, meta["viewpoint"], meta["image"]["size"])
                cameras[view] = PinholeCamera(rotation, translation, focal, np.asarray(SIZE) / 2, *SIZE)
            views = camera_pair(cameras, entry["views"], frame, body)
            if views is None:
                continue
            try:
                start = training_layout(scene, body)
            except ValueError:
                continue
            with np.load(checked(entry["target"])) as target_file:
                full = target_file["sfm24"]
            target = full[in_rear(body.normal(full))].astype(np.float32)
            if len(target) < 10:
                continue
            screens = []
            with TemporaryDirectory(prefix="toybus-rear-mask-") as temp:
                stage = Path(temp)
                (stage / "images_4").mkdir()
                (stage / "masks").mkdir()
                for index, view in enumerate(views, 1):
                    filename, _, _, camera, mask = materialize(np, members, frames[view], stage, index)
                    if filename != view:
                        raise ValueError(f"Unexpected mask view: {filename}")
                    screens.append(screen_for(camera, mask, scene["world"], frame.scale, rng))
            rows.append(TrainingCase(name, torch.from_numpy(start)[None], batch_condition([encode_input(scene)]),
                                     tangent_planes(start, body), screens, target, views))
            print(f"Train {len(rows)}/{TRAIN_COUNT} {name} {views}", flush=True)
            if len(rows) == TRAIN_COUNT:
                return rows
    raise ValueError(f"Only {len(rows)} Train objects support the paired rear projection protocol")


def coverage(points, case, frame):
    world = points[0] @ frame[0] + frame[1]
    losses = []
    for screen in case.screens:
        alpha = splat_alpha(world, screen.camera, screen.pixels)
        missing = (1. - screen.fixed_alpha[:SAMPLES]) * (1. - alpha[:SAMPLES])
        leakage = (1. - screen.fixed_alpha[SAMPLES:]) * alpha[SAMPLES:]
        losses.append(missing.mean() + BACKGROUND_WEIGHT * leakage.mean())
    distance = torch.pdist(points[0])
    overlap = ((MIN_SPACING - distance).clamp_min(0.) / MIN_SPACING).square().sum() / BUDGET
    return torch.stack(losses).mean() + OVERLAP_WEIGHT * overlap


def score_proposal(score, context, points, jitter):
    noisy = points + NOISE[0] * jitter
    for width in NOISE:
        sigma = points.new_tensor([width])
        for _ in range(4):
            noisy = langevin_step(noisy, score.predict(noisy, sigma, context), sigma, torch.zeros_like(noisy))
    return noisy


def fit(rows, train, out):
    frozen = model(CHECKPOINT, conditional=True, state_key="model", expected_arm="E", device="cpu")
    residual = Residual()
    residual.load_state_dict(torch.load(PILOT_FITS / "residual.pth", map_location="cpu", weights_only=True))
    score = deepcopy(frozen).requires_grad_(False)
    score.load_state_dict(torch.load(PILOT_FITS / "rear_score_short_pilot.pth", map_location="cpu", weights_only=True))
    for module in (score.generated_global, score.head):
        module.requires_grad_(True)
    residual_opt = torch.optim.Adam(residual.parameters(), lr=.002)
    score_opt = torch.optim.Adam((p for p in score.parameters() if p.requires_grad), lr=.0004)
    rng = torch.Generator().manual_seed(RUN_SEED)
    schedule = np.random.default_rng(RUN_SEED)
    frames = {}
    contexts = {}
    for case in rows:
        frame = frame_from_arrays(load_observation(train[case.name]))
        frames[case.name] = tuple(torch.as_tensor(x, dtype=torch.float32) for x in
                                  (frame.axes * frame.scale, frame.center))
        with torch.no_grad():
            contexts[case.name] = score.encode(case.condition)
    trace = []
    for step, index in enumerate(np.concatenate([schedule.permutation(len(rows))
                                                 for _ in range(TRAIN_STEPS // len(rows))])):
        case = rows[index]
        points, context = case.points, contexts[case.name]
        frame = frames[case.name]
        proposal = constrain(points, points + residual(frozen, points, case.condition), case.tangent)
        b_loss = coverage(proposal, case, frame)
        residual_opt.zero_grad()
        b_loss.backward()
        residual_opt.step()

        jitter = torch.randn(points.shape, generator=rng)
        proposal = constrain(points, score_proposal(score, context, points, jitter), case.tangent)
        c_projection = coverage(proposal, case, frame)
        width = NOISE[step % len(NOISE)]
        noisy = points + width * jitter
        target = -width * label_score(noisy, width, case.target)
        dsm = (score.predict(noisy, points.new_tensor([width]), context) - target).square().mean()
        c_loss = c_projection + DSM_WEIGHT * dsm
        score_opt.zero_grad()
        c_loss.backward()
        score_opt.step()
        values = [x.detach().item() for x in (b_loss, c_projection, dsm, c_loss)]
        if not np.isfinite(values).all():
            raise FloatingPointError(f"Nonfinite training objective at step {step + 1}")
        trace.append(dict(zip(("step", "object", "mlp_projection", "ncsn_projection", "ncsn_dsm", "ncsn_total"),
                              (step + 1, case.name, *values), strict=True)))
        if (step + 1) % 20 == 0:
            print(f"Step {step+1}/{TRAIN_STEPS}: MLP {values[0]:.5f}, NCSN {values[1]:.5f}", flush=True)
    save_csv(out / "training.csv", trace)
    torch.save(residual.state_dict(), out / "residual.pth")
    torch.save(score.state_dict(), out / "ncsn.pth")
    return frozen, residual.eval(), score.eval()


@torch.inference_mode()
def freeze(out, entry, gate, models):
    orientation = read(LAYOUT / "orientation.json")
    body = aligned_body(orientation[CASE])
    scene = load_observation(entry)
    filename = f"{CASE}_frozen.npz"
    with np.load(LAYOUT / filename) as data:
        observed, original, start = (data[key] for key in ("observed", "A", "A_layout"))
    np.testing.assert_array_equal(observed, scene["xyz"])
    seam = body.normal(start)[:, 2] <= SEAM
    if start.shape != (BUDGET, 3) or int(seam.sum()) != gate["case_gates"][CASE]["seam"]:
        raise ValueError("The archived layout has a different budget or seam mask")
    points = torch.from_numpy(start)[None]
    tangent = tangent_planes(start, body)
    condition = batch_condition([encode_input(scene)])
    frozen, residual, score = models

    def admitted(prediction):
        position = constrain(points, prediction, tangent)[0].numpy()
        result = bounded_replace(start, position, scene, body)
        np.testing.assert_array_equal(result[seam], start[seam])
        return result

    arms = dict(A=original, A_layout=start,
                B_layout=admitted(points + residual(frozen, points, condition)))
    context = score.encode(condition)
    for seed in SEEDS:
        jitter = torch.randn(points.shape, generator=torch.Generator().manual_seed(seed))
        arms[f"C_seed{seed}_layout"] = admitted(score_proposal(score, context, points, jitter))
    np.savez_compressed(out / filename, observed=observed, **arms)
    write(out / "orientation.json", orientation)

    with np.load(checked(entry["target"])) as target:
        full = target["sfm24"]
    reference = full[in_rear(body.normal(full))]
    save_csv(out / "comparison.csv", [
        dict(arm=arm, **metrics(xyz, reference, scene, body),
             moved_from_layout=int(np.any(xyz != start, axis=1).sum()))
        for arm, xyz in arms.items()
    ])
    write(out / "completion.json", dict(gate, validation_reference_opened_after_freeze=True,
                                        models="reconstructed Toybus rear screen coverage pilot"))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    if out.exists():
        parser.error("Use a new output directory")
    torch.set_num_threads(1)
    torch.manual_seed(RUN_SEED)
    configure_local_dependencies()
    gate = admission(LAYOUT)
    train, validation = inputs()
    rows = prepare_train(train)
    out.mkdir(parents=True, exist_ok=False)
    write(out / "config.json", dict(
        source="reconstruction from archived experiment notes", steps=TRAIN_STEPS, seed=RUN_SEED,
        score_inference_seeds=SEEDS, budget=BUDGET, minimum_spacing=MIN_SPACING, movement_limit=LIMIT,
        foreground_samples=SAMPLES, background_samples=SAMPLES, scale=SCALE, opacity=OPACITY,
        background_weight=BACKGROUND_WEIGHT, overlap_weight=OVERLAP_WEIGHT, dsm_weight=DSM_WEIGHT,
        models={path.name: file_record(path) for path in
                (CHECKPOINT, PILOT_FITS / "residual.pth", PILOT_FITS / "rear_score_short_pilot.pth")},
        training=[dict(object=row.name, input_views=train[row.name]["views"], loss_views=row.views) for row in rows],
        validation=CASE, validation_views=validation[CASE]["views"], locked_test_opened=False,
    ))
    freeze(out, validation[CASE], gate, fit(rows, train, out))
    print((out / "comparison.csv").read_text(), end="")


if __name__ == "__main__":
    main()
