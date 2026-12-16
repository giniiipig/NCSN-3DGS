"""Render admitted rear-completion candidates over the frozen 600-step 3DGS scene."""
from argparse import ArgumentParser
from copy import copy
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

from co3d_e2_data import ROOT, checked, frame_from_arrays, read
from co3d_e2_exploratory_render import oracle
from co3d_e2_audit_render_alpha import images
from co3d_toybus_rear_completion import PILOT, SEEDS, inputs, save_csv, write
from final_validation import configure_local_dependencies

ARCHIVE = ROOT / "runs/co3dv2_toybus_e2_oracle_score/coverage_ablation_render/config.json"
FIELDS = ("_xyz", "_features_dc", "_features_rest", "_scaling", "_rotation", "_opacity")
COVERAGE_VARIANTS = {
    "A_original": (.04, .05),
    "A_opacity": (.04, .20),
    "A_scale": (.08, .05),
    "A_scale_opacity": (.08, .20),
}
REAR_BAND = .86
SURFACE_VARIANTS = {
    "A_iso_08": (.08, .08),
    "A_flat_08": (.08, .02),
    "A_iso_12": (.12, .12),
    "A_flat_12": (.12, .02),
}


def admission(geometry):
    gate = read(geometry / "completion.json")
    if gate["status"] != "complete_geometry" or gate["failure_panels_only"]:
        raise ValueError("Geometry admission failed. No 3DGS render was started.")
    if gate["locked_test_opened"]:
        raise ValueError("The replay must use the locked-test-free experiment")
    return gate


def cameras(info, config):
    from arguments import ModelParams, PipelineParams
    from scene.dataset_readers import readColmapSceneInfo
    from utils.camera_utils import cameraList_from_camInfos

    parser = ArgumentParser()
    mp, pp = ModelParams(parser), PipelineParams(parser)
    params = parser.parse_args(["-s", str(ROOT / info["scene"]), *config["scene_flags"]])
    model, pipe = mp.extract(params), pp.extract(params)
    scene = readColmapSceneInfo(str(ROOT / info["scene"]), model.images, model.depths, model.eval,
                               model.train_test_exp, llffhold=0)
    if config["white_background"] or config["train_test_exp"]:
        raise ValueError("Expected original black-background, no-exposure rendering")
    return ({c.image_name: c for c in cameraList_from_camInfos(scene.train_cameras, 1, model,
                                                              scene.is_nerf_synthetic, False)},
            {c.image_name: c for c in cameraList_from_camInfos(scene.test_cameras, 1, model,
                                                             scene.is_nerf_synthetic, True)},
            pipe, model.sh_degree)


def frozen_model(checkpoint, degree):
    from scene import GaussianModel

    state = oracle.load_common(torch, checked(checkpoint), "cpu")
    if state["iteration"] != oracle.FORK:
        raise ValueError("Expected common 600-step 3DGS checkpoint")
    captures = state["gaussian"]
    result = GaussianModel(degree)
    result.active_sh_degree = captures[0]
    for field, tensor in zip(FIELDS, captures[1:7], strict=True):
        setattr(result, field, tensor.cuda())
    return result


def append_gaussians(original, world, scale, *, normalized_scale=.04, opacity=.05, rotation_wxyz=None,
                     rgb=(.5, .5, .5)):
    from utils.sh_utils import RGB2SH

    result = copy(original)
    base = [getattr(original, name) for name in FIELDS]
    xyz = base[0].new_tensor(world)
    count = len(xyz)
    if rotation_wxyz is None:
        rotation = xyz.new_zeros((count, 4))
        rotation[:, 0] = 1
    else:
        rotation = xyz.new_tensor(rotation_wxyz)
        if rotation.shape != (count, 4) or not torch.allclose(rotation.norm(dim=1), xyz.new_ones(count)):
            raise ValueError("Expected a unit quaternion for each added Gaussian")
    scales = xyz.new_tensor(normalized_scale).broadcast_to((count, 3))
    if not torch.isfinite(scales).all() or not (scales > 0).all():
        raise ValueError("Added Gaussian scales must be positive and finite")
    colors = xyz.new_tensor(rgb)
    if colors.shape not in ((3,), (count, 3)):
        raise ValueError("Expected a common RGB triplet or one triplet per added point")
    if not torch.isfinite(colors).all() or not ((0 <= colors) & (colors <= 1)).all():
        raise ValueError("Expected finite RGB in [0, 1]")
    if colors.ndim == 2:
        colors = colors[:, None, :]
    colors = colors.broadcast_to((count, *base[1].shape[1:]))
    additions = [xyz, RGB2SH(colors),
                 xyz.new_zeros((count, *base[2].shape[1:])),
                 (scales * scale).log(),
                 rotation, xyz.new_full((count, 1), opacity).logit()]
    for name, start, added in zip(FIELDS, base, additions, strict=True):
        setattr(result, name, torch.cat((start, added)))
        if not torch.equal(getattr(result, name)[:len(start)], start):
            raise ValueError(f"Existing 3DGS rows changed: {name}")
    return result


def input_body_color(data, views):
    """Estimate the yellow paint from masked input pixels, weighting each view equally."""
    samples = {}
    for view in views:
        with Image.open(data / "images_4" / view) as image:
            rgb = np.asarray(image.convert("RGB"))
            hue, saturation, value = np.asarray(image.convert("HSV")).transpose(2, 0, 1)
        with Image.open(data / "masks" / view) as image:
            foreground = np.asarray(image.convert("L")) >= 128
        if foreground.shape != hue.shape:
            raise ValueError(f"Input RGB and mask size differ: {view}")
        paint = foreground & (20 <= hue) & (hue <= 49) & (saturation >= 100) & (value >= 100)
        if int(paint.sum()) < 100:
            raise ValueError(f"Too few yellow body pixels in input view: {view}")
        samples[view] = dict(pixels=int(paint.sum()), median_rgb_255=np.median(rgb[paint], axis=0).tolist())
    color = np.median([sample["median_rgb_255"] for sample in samples.values()], axis=0)
    return (color / 255.).tolist(), samples


def pick_cameras(test, frame, body):
    axes = np.asarray(body["axes"])
    xyz = np.stack([camera.camera_center.cpu().numpy() for camera in test.values()])
    normalized = frame.canonical(xyz) @ axes.T
    centered = normalized - (np.asarray(body["lo"])+.5*np.asarray(body["span"]))
    xy = centered[:, [0, 2]]
    xy /= np.linalg.norm(xy, axis=1, keepdims=True).clip(min=1e-8)
    choice = {}
    for label, target in (("rear", [0., 1.]), ("oblique", [.65, .76]), ("seam", [1., 0.])):
        score = xy @ target
        for i in np.argsort(-score, kind="stable"):
            key = tuple(test)[i]
            if key not in choice.values():
                choice[label] = key
                break
    return choice


def coverage_measure(foreground, before_alpha, alpha):
    holes = foreground & (before_alpha < .10)
    background = ~foreground
    return dict(initial_low_alpha_pixels=int(holes.sum()),
                initial_low_alpha_mean=float(before_alpha[holes].mean()) if holes.any() else None,
                final_low_alpha_region_mean=float(alpha[holes].mean()) if holes.any() else None,
                low_alpha_region_reaches_half=float((alpha[holes] >= .5).mean()) if holes.any() else None,
                background_alpha_change=float((alpha-before_alpha)[background].mean()) if background.any() else None)


def rear_footprints(local, frame, body):
    from scipy.spatial.transform import Rotation

    axes = np.asarray(body["axes"])
    depth = ((local @ axes[2]) - body["lo"][2]) / body["span"][2]
    band = depth >= REAR_BAND
    if not band.any():
        raise ValueError("The fixed template has no points in its rear band")
    lateral, normal = axes[[0, 2]] @ frame.axes
    matrix = np.column_stack((lateral, np.cross(normal, lateral), normal))
    np.testing.assert_allclose(matrix.T @ matrix, np.eye(3), atol=1e-6)
    xyzw = Rotation.from_matrix(matrix).as_quat()
    rotations = np.tile([1., 0., 0., 0.], (len(local), 1))
    rotations[band] = xyzw[[3, 0, 1, 2]]
    return band, rotations


def run(geometry, out, *, coverage_audit=False, surface_audit=False, layout_audit=False, color_audit=False):
    gate = admission(geometry)
    _, val = inputs()
    archive = read(ARCHIVE)
    renderer = read(checked(archive["archived"]["renderer"]))
    orientation = read(geometry / "orientation.json")
    cases = [name for name in gate["cases"] if gate["case_gates"][name]["pass_geometry"]]
    if gate.get("pilot", PILOT) not in cases:
        raise ValueError("Pilot must pass input geometry before 3DGS rendering")
    out.mkdir(parents=True, exist_ok=False)
    audit = coverage_audit or surface_audit or layout_audit or color_audit
    rows, coverage, chosen, rear_counts = [], [], {}, {}
    color_inputs = {}
    for name in cases:
        info = archive["render_inputs"][name]
        with np.load(checked(val[name]["observation"])) as data:
            frame = frame_from_arrays(data)
            observed = data["xyz"]
        with np.load(geometry / f"{name}_frozen.npz") as data:
            np.testing.assert_array_equal(data["observed"], observed)
            template = data["A"]
            arms = {key: frame.world(data[key]) for key in data.files if key != "observed"}
        if len({len(points) for points in arms.values()}) != 1:
            raise ValueError("Unmatched insertion budgets")
        if layout_audit:
            layout_order = ("A", "A_layout")
            refinement_order = (*layout_order, "B_layout", *(f"C_seed{seed}_layout" for seed in SEEDS))
            if set(arms) == set(refinement_order):
                layout_order = refinement_order
            elif set(arms) != set(layout_order):
                raise ValueError("Layout audit requires the paired archive or every B/C refinement arm")
        train, test, pipe, degree = cameras(info, renderer)
        if set(train) != set(info["split"]["train"]) or set(test) != set(info["split"]["test"]):
            raise ValueError("Render camera split differs from the frozen archive")
        picks = pick_cameras(test, frame, orientation[name])
        chosen[name] = picks
        fixed = frozen_model(info["checkpoint"], degree)
        if color_audit:
            if "A_layout" not in arms:
                raise ValueError("The color audit requires the frozen A_layout geometry")
            input_views = gate["case_gates"][name]["input_views"]
            if set(input_views) != set(train):
                raise ValueError("The color sample must come from the frozen input views")
            color, samples = input_body_color(ROOT / info["data"], input_views)
            color_inputs[name] = dict(rgb=color, views=samples)
            models = {"before": fixed, **{
                arm: append_gaussians(fixed, arms["A_layout"], frame.scale, normalized_scale=.08, opacity=.20,
                                      rgb=rgb)
                for arm, rgb in (("neutral", (.5, .5, .5)), ("body_color", color))
            }}
        elif layout_audit:
            models = {"before": fixed, **{
                arm: append_gaussians(fixed, arms[arm], frame.scale, normalized_scale=.08, opacity=.20)
                for arm in layout_order
            }}
        elif surface_audit:
            band, rotations = rear_footprints(template, frame, orientation[name])
            rear_counts[name] = int(band.sum())
            models = {"before": fixed}
            for arm, (tangent, depth) in SURFACE_VARIANTS.items():
                scales = np.full((len(template), 3), .08)
                scales[band] = [tangent, tangent, depth]
                models[arm] = append_gaussians(fixed, arms["A"], frame.scale, normalized_scale=scales,
                                               opacity=.20, rotation_wxyz=rotations if tangent != depth else None)
        elif coverage_audit:
            models = {"before": fixed, **{
                arm: append_gaussians(fixed, arms["A"], frame.scale, normalized_scale=scale, opacity=opacity)
                for arm, (scale, opacity) in COVERAGE_VARIANTS.items()
            }}
        else:
            models = {"before": fixed, **{arm: append_gaussians(fixed, xyz, frame.scale) for arm, xyz in arms.items()}}
        order = (*picks.values(), *train)
        canvas = Image.new("RGB", (200*len(models), 174*len(picks)), "white")
        label = ImageDraw.Draw(canvas)
        for row, view in enumerate(order):
            camera = (train if view in train else test)[view]
            before_rgb, before_alpha = images(camera, fixed, pipe)
            if audit and view in test:
                with Image.open(ROOT / info["data"] / "masks" / view) as mask:
                    foreground = np.array(mask.convert("L")) >= 128
                if foreground.shape != before_alpha.shape:
                    raise ValueError(f"Foreground mask and render size disagree: {name}/{view}")
            for col, (arm, model) in enumerate(models.items()):
                rgb, alpha = (before_rgb, before_alpha) if arm == "before" else images(camera, model, pipe)
                if color_audit and arm == "neutral":
                    neutral_alpha = alpha
                if color_audit and arm == "body_color":
                    np.testing.assert_allclose(alpha, neutral_alpha, rtol=0, atol=1e-6)
                if view in train:
                    visible = before_alpha >= .5
                    rows.append(dict(object=name, arm=arm, view=view, preserved_pixels=int(visible.sum()),
                                     observed_rgb_change=float(np.abs(rgb-before_rgb)[visible].mean()) if visible.any() else None))
                    continue
                if audit:
                    result = coverage_measure(foreground, before_alpha, alpha)
                    if color_audit:
                        holes = foreground & (before_alpha < .10)
                        channel_means = rgb[holes].mean(axis=0).tolist() if holes.any() else [None] * 3
                        result.update(zip(("low_alpha_red", "low_alpha_green", "low_alpha_blue"), channel_means,
                                          strict=True))
                    coverage.append(dict(object=name, view=view, arm=arm, **result))
                png = Image.fromarray(np.rint(rgb.clip(0, 1)*255).astype(np.uint8))
                png.save(out / f"{name}_{arm}_{view}")
                canvas.paste(png.resize((200, 150)), (200*col,174*row+22))
                label.text((200*col+5,174*row+3), f"{arm} / {view}", fill="black")
        canvas.save(out/f"{name}_camera_panel.png")
    save_csv(out/"observed_view_change.csv", rows)
    attrs = dict(added_rgb=.5, added_opacity=.05, added_normalized_scale=.04)
    if color_audit:
        save_csv(out/"color_audit.csv", coverage)
        attrs = dict(neutral_rgb=[.5, .5, .5], body_color_inputs=color_inputs, fixed_geometry_arm="A_layout",
                     added_opacity=.20, added_normalized_scale=.08, neutral_and_body_alpha_matched=True)
    elif layout_audit:
        save_csv(out/"layout_audit.csv", coverage)
        attrs = dict(added_rgb=.5, added_opacity=.20, added_normalized_scale=.08)
    elif surface_audit:
        save_csv(out/"surface_audit.csv", coverage)
        attrs = dict(added_rgb=.5, fixed_geometry_arm="A", opacity=.20, rear_band_min=REAR_BAND,
                     rear_adjusted_points=rear_counts, outside_band_scale=.08, surface_variants={
                         arm: dict(tangent_scale=tangent, normal_scale=depth)
                         for arm, (tangent, depth) in SURFACE_VARIANTS.items()
                     })
    elif coverage_audit:
        save_csv(out/"coverage_audit.csv", coverage)
        attrs = dict(added_rgb=.5, fixed_geometry_arm="A", coverage_variants={
            arm: dict(normalized_scale=scale, opacity=opacity)
            for arm, (scale, opacity) in COVERAGE_VARIANTS.items()
        })
    write(out/"completion.json", dict(status="complete", views=chosen, optimized=False,
                                     case_gates=gate["case_gates"], **attrs))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    audit = parser.add_mutually_exclusive_group()
    audit.add_argument("--coverage-audit", action="store_true", help="Keep template XYZ fixed and vary opacity and scale")
    audit.add_argument("--surface-audit", action="store_true", help="Keep A fixed and flatten only the rear-band splats")
    audit.add_argument("--layout-audit", action="store_true", help="Compare layouts and saved refinements with identical attributes")
    audit.add_argument("--color-audit", action="store_true", help="Render A_layout in neutral gray and the sampled input body color")
    args = parser.parse_args()
    admission(args.geometry)
    if not torch.cuda.is_available():
        parser.error("Use the GPU terminal for admitted 3DGS renders")
    configure_local_dependencies()
    torch.cuda.set_device(0)
    run(args.geometry, args.output, coverage_audit=args.coverage_audit,
        surface_audit=args.surface_audit, layout_audit=args.layout_audit, color_audit=args.color_audit)
