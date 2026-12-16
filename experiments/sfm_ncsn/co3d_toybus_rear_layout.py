"""Redistribute Toybus 426's frozen template points onto a connected rear surface."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from co3d_e2_data import ROOT, read
from co3d_toybus_rear_completion import BUDGET, NOVELTY, SEAM, Body, allowed, inputs, load_observation, panel, write

CASE = "426_59617_115270"
BASELINE = ROOT / "runs/co3dv2_toybus_rear_landmark_426"
CAP_POINTS = 43
REAR_BAND = .86


def candidate_surfaces():
    # Rounded rectangular cross-section in the input-aligned body frame.
    center = np.array([.5, .53])
    core = np.array([.34, .31])
    radius = .12
    x, y = np.meshgrid(np.linspace(.04, .96, 31), np.linspace(.10, .96, 31))
    xy = np.column_stack((x.ravel(), y.ravel()))
    cap = xy[np.linalg.norm(np.maximum(np.abs(xy - center) - core, 0), axis=1) <= radius + 1e-8]
    cap = np.column_stack((cap, np.full(len(cap), .99)))

    sides = []
    for lateral, height in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
        angles = np.linspace(0., np.pi / 2, 10)
        arc = center + np.array([lateral, height]) * (
            core + radius * np.column_stack((np.cos(angles), np.sin(angles)))
        )
        sides.append(arc)
        edge = arc[-1] if lateral == height else arc[0]
        opposite = ((2 * center[0] - edge[0], edge[1]) if lateral == height
                    else (edge[0], 2 * center[1] - edge[1]))
        sides.append(np.linspace(edge, opposite, 20)[1:-1])
    perimeter = np.concatenate(sides)
    depth = np.linspace(SEAM + .01, .985, 22)
    returns = np.column_stack((np.tile(perimeter, (len(depth), 1)), np.repeat(depth, len(perimeter))))
    return {"rear_panel": cap, "perimeter_returns": returns}


def aligned_body(aligned):
    keys = ("axes", "lo", "span", "heading_margin", "long_axis_ratio", "axis_agreement",
            "cap_facing_views", "sign_uncertain", "hull_clipped")
    return Body(**{key: np.asarray(aligned[key]) if key in keys[:3] else aligned[key] for key in keys})


def spread(pool, anchors, count, *, allow_shortfall=False):
    distance = cKDTree(anchors).query(pool)[0]
    selected = []
    for _ in range(count):
        best = int(np.argmax(distance))
        if distance[best] < NOVELTY:
            if allow_shortfall:
                break
            raise ValueError(f"Only {len(selected)}/{count} candidates maintain {NOVELTY} clearance")
        selected.append(pool[best])
        distance = np.minimum(distance, np.linalg.norm(pool - pool[best], axis=1))
    return np.asarray(selected).reshape(-1, 3)


def run(out):
    gate = read(BASELINE / "completion.json")
    case_gate = gate["case_gates"][CASE]
    if not case_gate["pass_geometry"] or gate["locked_test_opened"]:
        raise ValueError("Expected the admitted 426 input-only alignment")
    _, validation = inputs()
    scene = load_observation(validation[CASE])
    with np.load(BASELINE / f"{CASE}_frozen.npz") as source:
        original, observed = source["A"], source["observed"]
    np.testing.assert_array_equal(observed, scene["xyz"])
    orientation = read(BASELINE / "orientation.json")
    body = aligned_body(orientation[CASE])
    depth = body.normal(original)[:, 2]
    seam = depth <= SEAM
    if len(original) != BUDGET or int(seam.sum()) != case_gate["seam"]:
        raise ValueError("Saved template does not match the admitted budget and seam")

    anchors = original[seam]
    layout = original.copy()
    audit = {}
    additions = []
    for (region, samples), count in zip(candidate_surfaces().items(),
                                        (CAP_POINTS, BUDGET - len(anchors) - CAP_POINTS), strict=True):
        points = body.canonical(samples).astype(original.dtype)
        eligible = points[allowed(points, scene, body)]
        if len(eligible) < count:
            raise ValueError(f"{region}: {len(eligible)} eligible candidates for {count} slots")
        picked = spread(eligible, anchors, count)
        additions.append(picked)
        anchors = np.concatenate((anchors, picked))
        audit[region] = dict(generated=len(points), eligible=len(eligible), selected=len(picked))
    layout[~seam] = np.concatenate(additions)
    np.testing.assert_array_equal(layout[seam], original[seam])
    if (np.any(body.normal(layout[~seam])[:, 2] <= SEAM)
            or not allowed(layout, scene, body).all()):
        raise ValueError("Proposed layout failed the common input filters or moved across the seam")
    minimum_clearance = float(cKDTree(layout).query(layout[~seam], k=2)[0][:, 1].min())
    if minimum_clearance < NOVELTY:
        raise ValueError("Redistributed points overlap other insertions")

    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out / f"{CASE}_frozen.npz", observed=observed, A=original, A_layout=layout)
    panel(out / "layout_panel.png", body, observed, {"A": original, "A_layout": layout})
    write(out / "orientation.json", orientation)
    write(out / "layout_audit.json", dict(
        object=CASE, input_views=case_gate["input_views"], observed=len(observed), budget=BUDGET,
        seam_preserved=int(seam.sum()), regions=audit, min_reallocated_clearance=minimum_clearance,
        rear_band_min=REAR_BAND, rear_band_counts={"A": int((depth >= REAR_BAND).sum()),
                                                  "A_layout": int((body.normal(layout)[:, 2] >= REAR_BAND).sum())},
        validation_reference_opened=False, locked_test_opened=False,
    ))
    write(out / "completion.json", dict(
        status="complete_geometry", pilot=CASE, cases=[CASE], case_gates={CASE: case_gate},
        failure_panels_only=False, locked_test_opened=False, validation_reference_opened_after_freeze=False,
        geometry="same seam plus deterministic rear surface placement", models="none",
    ))
    print(f"Saved {CASE} geometry and layout audit to {out}")


def refine_layout(source, out):
    import torch

    from co3d_e2_data import checked
    from co3d_e2_final_e_gate import model
    from co3d_toybus_rear_completion import CHECKPOINT, LIMIT, Residual, in_rear, metrics, refine, save_csv
    from co3d_toybus_rear_landmark_alignment import PILOT_FITS

    torch.set_num_threads(1)
    gate = read(source / "completion.json")
    if not gate["case_gates"][CASE]["pass_geometry"] or gate["locked_test_opened"]:
        raise ValueError("Expected an admitted layout without locked test access")
    _, validation = inputs()
    entry = validation[CASE]
    scene = load_observation(entry)
    orientation = read(source / "orientation.json")
    body = aligned_body(orientation[CASE])
    archive_name = f"{CASE}_frozen.npz"
    with np.load(source / archive_name) as data:
        observed, original, start = (data[k] for k in ("observed", "A", "A_layout"))
    np.testing.assert_array_equal(observed, scene["xyz"])
    frozen = model(CHECKPOINT, conditional=True, state_key="model", expected_arm="E", device="cpu")
    score = model(CHECKPOINT, conditional=True, state_key="model", expected_arm="E", device="cpu")
    score.load_state_dict(torch.load(PILOT_FITS / "rear_score_short_pilot.pth",
                                     map_location="cpu", weights_only=True))
    residual = Residual().eval()
    residual.load_state_dict(torch.load(PILOT_FITS / "residual.pth", map_location="cpu", weights_only=True))
    groups = {"A": original, **{f"{name}_layout": points for name, points in
                               refine(scene, body, start, frozen, residual, score).items()}}
    seam = body.normal(start)[:, 2] <= SEAM
    for name, points in groups.items():
        np.testing.assert_array_equal(points[seam], start[seam])
        if len(points) != BUDGET or not allowed(points, scene, body).all():
            raise ValueError(f"Unmatched budget or invalid candidate: {name}")
        if name != "A" and np.linalg.norm(points - start, axis=1).max() > LIMIT + 1e-6:
            raise ValueError(f"Refinement exceeded its movement bound: {name}")

    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out / archive_name, observed=observed, **groups)
    write(out / "orientation.json", orientation)
    panel(out / "layout_refinement_panel.png", body, observed, groups)
    # Validation geometry is opened only after all candidate arms are saved.
    with np.load(checked(entry["target"])) as data:
        full = data["sfm24"]
    reference = full[in_rear(body.normal(full))]
    save_csv(out / "comparison.csv", [
        dict(arm=name, **metrics(points, reference, scene, body),
             moved_from_layout=int(np.any(points != start, axis=1).sum()))
        for name, points in groups.items()
    ])
    write(out / "completion.json", dict(
        gate, validation_reference_opened_after_freeze=True,
        models="diagnostic reuse of 80-update rear pilot fits; no training on the new layout",
    ))
    print((out / "comparison.csv").read_text(), end="")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--refine-from", type=Path, help="Apply the archived B/C pilot fits to a frozen layout")
    args = parser.parse_args()
    if args.refine_from is None:
        run(args.output)
    else:
        refine_layout(args.refine_from, args.output)
