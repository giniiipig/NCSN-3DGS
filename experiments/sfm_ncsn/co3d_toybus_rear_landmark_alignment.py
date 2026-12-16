"""Input-only, manually landmarked rear-template baseline for Toybus 426."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import torch

from co3d_e2_data import ROOT, cameras_from_arrays, checked, frame_from_arrays
from co3d_e2_final_e_gate import model
from co3d_toybus_rear_completion import (
    ATTACH_RADIUS, CHECKPOINT, SEAM, Body, Residual, allowed, fit_body, in_rear, index_template,
    inputs, load_observation, load_train, metrics, panel, place_template, refine, save_csv,
    use_template, write,
)

OBJECT = "426_59617_115270"
VIEWS = ("000016.png", "000023.png", "000032.png", "000042.png")
PILOT_FITS = ROOT / "runs/co3dv2_toybus_rear_completion_pilot/failure_diagnostic"
# Manual (u, v) readings from the calibrated 640x480 input images, in VIEWS order.
LANDMARKS = {
    "front_wheel": ((216, 289), (196, 296), (143, 309), (135, 234)),
    "rear_wheel": ((455, 159), (451, 183), (440, 235), (412, 236)),
    "front_roof_near": ((272, 127), (244, 148), (193, 183), (169, 143)),
    "rear_roof_near": ((568, 11), (582, 43), (583, 109), (561, 132)),
    "front_roof_far": ((163, 59), (159, 68), (142, 104), (176, 59)),
}


def triangulate(cameras, pixels):
    rays = np.stack([camera.pixel_rays(np.array([pixel]))[0]
                     for camera, pixel in zip(cameras, pixels, strict=True)])
    centers = np.stack([camera.center for camera in cameras])
    normal = np.eye(3) - rays[:, :, None] * rays[:, None, :]
    point = np.linalg.solve(normal.sum(0), (normal @ centers[:, :, None]).sum(0)[:, 0])
    reprojections = [camera.project([point]) for camera in cameras]
    if not all(valid.item() for _, _, valid in reprojections):
        raise ValueError("A triangulated landmark leaves its source image")
    projected = np.concatenate([uv for uv, _, _ in reprojections])
    errors = np.linalg.norm(projected - pixels, axis=1)
    separation = np.degrees(np.arccos(np.clip((rays @ rays.T).min(), -1, 1)))
    if np.sqrt(np.mean(errors**2)) > 7 or errors.max() > 12 or separation < 5:
        raise ValueError("Landmark fails the input reprojection or parallax check")
    return point, dict(reprojections=projected.tolist(), error_px=errors.tolist(),
                       rms_px=float(np.sqrt(np.mean(errors**2))), max_ray_angle_deg=float(separation))


def unit(vector):
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm < 1e-6:
        raise ValueError("Degenerate body landmark direction")
    return vector / norm


def align(scene):
    frame = frame_from_arrays(scene)
    cameras = dict(zip(scene["views"], cameras_from_arrays(scene), strict=True))
    marks, audit = {}, {}
    for name, pixels in LANDMARKS.items():
        world, report = triangulate([cameras[view] for view in VIEWS], pixels)
        marks[name] = frame.canonical(world)
        audit[name] = dict(pixels=pixels, canonical=marks[name].tolist(), **report)
    front, rear = marks["front_wheel"], marks["rear_wheel"]
    front_roof, rear_roof, far_roof = (marks[k] for k in
                                      ("front_roof_near", "rear_roof_near", "front_roof_far"))
    rear_axis = unit(unit(rear - front) + unit(rear_roof - front_roof))
    side = front_roof - far_roof
    lateral = unit(side - (side @ rear_axis) * rear_axis)
    up = unit(np.cross(rear_axis, lateral))
    if up[1] < 0:
        up = -up
    axes = np.stack((lateral, up, rear_axis))
    np.testing.assert_allclose(axes @ axes.T, np.eye(3), atol=1e-7)
    observed = scene["xyz"] @ axes.T
    top = np.mean(np.stack((front_roof, rear_roof, far_roof)) @ up)
    bottom = min(np.quantile(observed[:, 1], .04), min(front @ up, rear @ up))
    low = np.array([far_roof @ lateral, bottom, np.quantile(observed[:, 2], .02)])
    high = np.array([np.mean(np.stack((front_roof, rear_roof)) @ lateral), top, rear_roof @ rear_axis])
    if (high <= low).any():
        raise ValueError("Input landmarks do not define an ordered body box")
    cap = frame.canonical(np.stack([c.center for c in cameras.values()])) @ axes.T
    cap_facing = int((cap[:, 2] > high[2]).sum())
    audit["axes"] = axes.tolist()
    audit["dimensions"] = (high-low).tolist()
    audit["wheel_vs_roof_angle_deg"] = float(np.degrees(np.arccos(np.clip(
        unit(rear-front) @ unit(rear_roof-front_roof), -1, 1))))
    audit["cameras_beyond_rear_end"] = cap_facing
    # The explicit front/rear wheel labels supply the sign, without a camera-side proxy.
    body = Body(axes, low, high-low, 0., 0., 0., cap_facing, False, False)
    return body, audit


def run(out, diagnostic):
    try:
        out.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        raise SystemExit(f"Output already exists: {out}. Use a new directory.") from None
    train, validation = inputs()
    scene = load_observation(validation[OBJECT])
    body, audit = align(scene)
    np.testing.assert_allclose(body.canonical(body.normal(scene["xyz"])), scene["xyz"], atol=1e-6)
    train_bodies = {name: fit_body(load_observation(entry)) for name, entry in train.items()}
    donor, _ = load_train(train, train_bodies)
    points, density, names = use_template(body, donor, index_template(donor), OBJECT)
    if set(names)-set(train) or OBJECT in names:
        raise ValueError("Template donors must be drawn only from Train")
    start = place_template(points, density, scene, body)
    norms = body.normal(start)
    seam = norms[:, 2] <= SEAM
    distance = cKDTree(scene["xyz"]).query(start)[0]
    anchor = seam & (distance <= ATTACH_RADIUS)
    roof = norms[:, 1] >= .78
    side = norms[:, 0] >= .78
    roof_anchor, side_anchor = int((roof & anchor).sum()), int((side & anchor).sum())
    status = dict(object=OBJECT, added=len(start), train_donors=len(names), input_views=scene["views"].tolist(),
                  seam=len(start[seam]), anchors=int(anchor.sum()), roof_anchors=roof_anchor, side_anchors=side_anchor,
                  attach_radius=ATTACH_RADIUS,
                  nearest_seam_distance=float(distance[seam].min()) if seam.any() else None,
                  pass_geometry=bool(len(start) >= 16 and anchor.sum() >= 3 and roof_anchor and side_anchor),
                  manual_landmarks=True, validation_reference_opened=False, locked_test_opened=False)
    audit["views"] = VIEWS
    write(out/"input_landmarks.json", audit)
    write(out/"seam_audit.json", status)
    np.savez_compressed(out/"baseline.npz", observed=scene["xyz"], template=start, normalized_template=norms,
                        attached=anchor)
    panel(out/"baseline.png", body, scene["xyz"], {"A aligned template": start})
    print(status, flush=True)
    if not diagnostic or not status["pass_geometry"]:
        return
    frozen = model(CHECKPOINT, conditional=True, state_key="model", expected_arm="E", device="cpu")
    score = model(CHECKPOINT, conditional=True, state_key="model", expected_arm="E", device="cpu")
    score.load_state_dict(torch.load(PILOT_FITS / "rear_score_short_pilot.pth", map_location="cpu",
                                     weights_only=True))
    residual = Residual().eval()
    residual.load_state_dict(torch.load(PILOT_FITS / "residual.pth", map_location="cpu", weights_only=True))
    groups = refine(scene, body, start, frozen, residual, score)
    for name, xyz in groups.items():
        np.testing.assert_array_equal(xyz[seam], start[seam])
        if len(xyz) != len(start) or not allowed(xyz, scene, body).all():
            raise ValueError(f"Refinement violated the shared geometry rules: {name}")
    np.savez_compressed(out/f"{OBJECT}_frozen.npz", observed=scene["xyz"], **groups)
    write(out/"orientation.json", {OBJECT: dict(body.record(), semantic_rear_verified=True,
                                                semantic_cue="front and rear wheel tracks")})
    # Score only after the common baseline and all model proposals have been frozen.
    with np.load(checked(validation[OBJECT]["target"])) as saved:
        full = saved["sfm24"]
    reference = full[in_rear(body.normal(full))]
    save_csv(out/"comparison.csv", [dict(object=OBJECT, arm=name, **metrics(xyz, reference, scene, body))
                                    for name, xyz in groups.items()])
    panel(out/"comparison.png", body, scene["xyz"], groups, reference)
    write(out/"completion.json", dict(status="complete_geometry", pilot=OBJECT, cases=[OBJECT],
                                      case_gates={OBJECT: status}, failure_panels_only=False,
                                      locked_test_opened=False, validation_reference_opened_after_freeze=True,
                                      models="reused 80-update CPU pilot fits"))
    print((out/"comparison.csv").read_text(),end="")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--diagnostic", action="store_true", help="Compare A/B/C after a passed alignment audit")
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.output, args.diagnostic)
