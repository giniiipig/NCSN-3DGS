"""Separate projected opacity from appearance in saved E2+coverage renders."""

from argparse import ArgumentParser
from copy import copy
from pathlib import Path
from tempfile import TemporaryDirectory

import co3d_e2_render_coverage_ablation as previous
from PIL import Image, ImageDraw


base, render, np, torch = previous.base, previous.render, previous.np, previous.torch
OBJECTS = ("406_54420_105669", "416_57423_111044")
ARMS = ("voxel", "dsm_coverage")
LUMA = np.array((0.2126, 0.7152, 0.0722), dtype=np.float32)
PANELS = {
    OBJECTS[0]: ("000073.png", "000069.png", "000089.png"),
    OBJECTS[1]: ("000002.png", "000101.png", "000201.png"),
}


def sources():
    config, renderer, _, _ = previous.inputs()
    result = {}
    archived = base.read(previous.OUT / "config.json")
    if (base.read(previous.OUT / "completion.json")["status"] != "complete"
            or archived["render_inputs"] != config["render_inputs"]
            or archived["archived"]["renderer"] != config["archived"]["renderer"]):
        raise ValueError("Archived E2 renders do not match the frozen protocol")
    for name in OBJECTS:
        info = config["render_inputs"][name]
        stages = {"voxel": base.checked(config["archived"]["baselines"][name]["voxel"]).parent}
        stages["dsm_coverage"] = base.ROOT / base.read(previous.OUT / name / "dsm_coverage" / "completed.json")["attempt"]
        history = {}
        for arm, folder in stages.items():
            metrics = base.read(folder / "metrics.json")
            views = [row["view"] for row in metrics["per_view"] if row["stage"] == "final"]
            if (views != info["split"]["test"] or metrics["fork"] != info["checkpoint"]
                    or metrics["append_counts"][1] - metrics["append_counts"][0] != base.K):
                raise ValueError(f"Incompatible archived renders: {name}/{arm}")
            history[arm] = (folder, base.checked(metrics["artifacts"]["checkpoint"]))
        if not set(PANELS[name]) <= set(info["split"]["test"]):
            raise ValueError(f"Unexpected panel views: {name}")
        result[name] = (info, history)
    return renderer, result


def make_cameras(info, renderer):
    from arguments import ModelParams, PipelineParams
    from scene.dataset_readers import readColmapSceneInfo
    from utils.camera_utils import cameraList_from_camInfos

    parser = ArgumentParser()
    model_args, pipe_args = ModelParams(parser), PipelineParams(parser)
    scene_path = base.ROOT / info["scene"]
    args = parser.parse_args(["-s", str(scene_path), *renderer["scene_flags"]])
    dataset, pipe = model_args.extract(args), pipe_args.extract(args)
    scene = readColmapSceneInfo(str(scene_path), dataset.images, dataset.depths, dataset.eval,
                               dataset.train_test_exp, llffhold=0)
    cams = cameraList_from_camInfos(scene.test_cameras, 1, dataset, scene.is_nerf_synthetic, True)
    result = {cam.image_name: cam for cam in cams}
    if set(result) != set(info["split"]["test"]) or renderer["white_background"] or renderer["train_test_exp"]:
        raise ValueError("Expected the original black-background, no-exposure evaluation")
    return result, pipe, dataset.sh_degree


def read_state(checkpoint):
    # These locally generated, digest-checked checkpoints contain a NumPy scalar in their optimizer metadata.
    types = [np.core.multiarray.scalar, np.dtype, type(np.dtype("float64")), type(np.dtype("float32"))]
    with torch.serialization.safe_globals(types):
        state, step = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if step != render.oracle.END:
        raise ValueError(f"Expected the final 3DGS checkpoint: {checkpoint}")
    return state


def load_model(checkpoint, degree):
    from scene import GaussianModel

    state = read_state(checkpoint)
    g = GaussianModel(degree)
    g.active_sh_degree = state[0]
    for field, value in zip(("_xyz", "_features_dc", "_features_rest", "_scaling", "_rotation", "_opacity"),
                            state[1:7], strict=True):
        setattr(g, field, value.cuda())
    return g


@torch.inference_mode()
def images(cam, gaussians, pipe):
    from train import SPARSE_ADAM_AVAILABLE, render as splat
    from utils.sh_utils import RGB2SH

    bg = gaussians.get_xyz.new_zeros(3)
    rgb = splat(cam, gaussians, pipe, bg, separate_sh=SPARSE_ADAM_AVAILABLE)["render"]
    # Unit-white splat colors over black return the accumulated opacity per pixel.
    white = copy(gaussians)
    white._features_dc = RGB2SH(torch.ones_like(gaussians.get_features_dc))
    white._features_rest = torch.zeros_like(gaussians.get_features_rest)
    alpha = splat(cam, white, pipe, bg, separate_sh=SPARSE_ADAM_AVAILABLE)["render"]
    if not torch.isfinite(rgb).all() or not torch.isfinite(alpha).all():
        raise ValueError("Nonfinite RGB or alpha")
    torch.testing.assert_close(alpha[0], alpha[1])
    torch.testing.assert_close(alpha[0], alpha[2])
    return rgb.permute(1, 2, 0).cpu().numpy(), alpha[0].cpu().numpy()


def measure(name, view, region, mask, gt, rgb, alpha, color):
    pixels = int(mask.sum())
    if not pixels:
        return dict(object=name, view=view, region=region, pixels=0)
    a0, a1 = (alpha[arm][mask] for arm in ARMS)
    l0, l1 = (rgb[arm][mask] @ LUMA for arm in ARMS)
    both = (a0 >= 0.05) & (a1 >= 0.05)
    row = dict(object=name, view=view, region=region, pixels=pixels,
               voxel_alpha=float(a0.mean()), e2_alpha=float(a1.mean()),
               voxel_luma=float(l0.mean()), e2_luma=float(l1.mean()), gt_luma=float((gt[mask] @ LUMA).mean()),
               voxel_low_alpha=int((a0 < 0.5).sum()), e2_low_alpha=int((a1 < 0.5).sum()),
               decomposed_pixels=int(both.sum()), decomposed_luma_delta_sum=None,
               alpha_luma_delta_sum=None, appearance_luma_delta_sum=None)
    if both.any():
        f0, f1 = (color[arm][mask][both] for arm in ARMS)
        contribution = ((a1[both] - a0[both]) * (f0 + f1) / 2).sum()
        appearance = ((f1 - f0) * (a0[both] + a1[both]) / 2).sum()
        change = (l1[both] - l0[both]).sum()
        np.testing.assert_allclose(contribution + appearance, change, atol=0.01, rtol=1e-5)
        row.update(decomposed_luma_delta_sum=float(change), alpha_luma_delta_sum=float(contribution),
                   appearance_luma_delta_sum=float(appearance))
    return row


def panel(out, name, tiles):
    labels = ("Reference", "Voxel RGB", "E2+coverage RGB", "Voxel alpha", "E2+coverage alpha")
    canvas = Image.new("RGB", (1100, 187 * len(tiles)), (22, 22, 22))
    pen = ImageDraw.Draw(canvas)
    resampling = getattr(Image, "Resampling", Image)
    for i, (view, arrays) in enumerate(tiles.items()):
        for j, (label, array) in enumerate(zip(labels, arrays, strict=True)):
            x, y = 220 * j, 187 * i
            pen.text((x + 4, y + 4), f"{label} | {view[:-4]}", fill="white")
            item = Image.fromarray((array.clip(0, 1) * 255).round().astype(np.uint8)).convert("RGB")
            canvas.paste(item.resize((220, 165), resampling.LANCZOS), (x, y + 20))
    canvas.save(out / f"{name}.jpg", quality=89)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("/tmp/ncsn-alpha-audit"))
    parser.add_argument("--check-inputs", action="store_true")
    args = parser.parse_args()
    out = args.output.resolve()
    if out == Path("/tmp") or not out.is_relative_to(Path("/tmp")):
        parser.error("Use a dedicated output directory under /tmp")
    if not args.check_inputs and not torch.cuda.is_available():
        parser.error("Run in the user GPU terminal")
    renderer, inputs = sources()
    print("Verified archived checkpoints and 40 held-out views for both arms of both objects.", flush=True)
    if args.check_inputs:
        for _, history in inputs.values():
            for _, checkpoint in history.values():
                read_state(checkpoint)
        print("Deserialized all four final checkpoints with weights_only enabled.", flush=True)
        with TemporaryDirectory(prefix="ncsn-alpha-panel-check-") as temp:
            rgb = np.zeros((4, 6, 3), dtype=np.float32)
            alpha = np.zeros(rgb.shape[:2], dtype=np.float32)
            panel(Path(temp), "example", {"000001.png": (rgb, rgb, rgb, alpha, alpha)})
            with Image.open(Path(temp) / "example.jpg") as image:
                if image.size != (1100, 187):
                    raise ValueError("Panel preflight output size differs")
        print("Saved and reopened an RGB/alpha panel with the installed Pillow.", flush=True)
        return
    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=True)
    base.write_json(out / "config.json", dict(
        source=base.file_record(previous.OUT / "config.json"),
        runner=base.file_record(Path(__file__).resolve()),
        models={name: {arm: base.file_record(checkpoint) for arm, (_, checkpoint) in history.items()}
                for name, (_, history) in inputs.items()},
        bright_reference_threshold=0.5, voxel_luma_gap=0.20, min_decomposition_alpha=0.05,
        gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__), cuda=torch.version.cuda))
    rows, max_rgb_difference = [], 0
    for name, (info, history) in inputs.items():
        cams, pipe, sh_degree = make_cameras(info, renderer)
        models = {arm: load_model(checkpoint, sh_degree) for arm, (_, checkpoint) in history.items()}
        data = base.ROOT / info["data"]
        tiles = {}
        for view in info["split"]["test"]:
            gt = render.pixels(np, data / "images_4" / view).astype(np.float32) / 255
            mask = render.oracle.load_mask(data / "masks" / view)
            rgb, alpha, color = {}, {}, {}
            for arm, model in models.items():
                rgb[arm], alpha[arm] = images(cams[view], model, pipe)
                saved = render.pixels(np, history[arm][0] / "final" / view).astype(int)
                rerender = (rgb[arm] * 255).round().astype(int)
                difference = np.abs(saved - rerender)
                max_rgb_difference = max(max_rgb_difference, int(difference.max()))
                if difference.max() > 2 or difference.mean() > 0.05:
                    raise ValueError(f"RGB replay differs from the original: {name}/{arm}/{view}")
                color[arm] = (rgb[arm] @ LUMA) / alpha[arm].clip(min=0.05)
            dark_bright = mask & ((gt @ LUMA) >= 0.5) & ((gt @ LUMA) - (rgb["voxel"] @ LUMA) >= 0.20)
            for label, region in (("foreground", mask), ("bright_underpredicted_by_voxel", dark_bright)):
                rows.append(measure(name, view, label, region, gt, rgb, alpha, color))
            if view in PANELS[name]:
                tiles[view] = (gt, rgb["voxel"], rgb["dsm_coverage"], alpha["voxel"], alpha["dsm_coverage"])
        base.csv_rows(out / "per_view.csv", rows)
        panel(out, name, {view: tiles[view] for view in PANELS[name]})
    summaries = []
    for name in OBJECTS:
        for region in ("foreground", "bright_underpredicted_by_voxel"):
            group = [r for r in rows if r["object"] == name and r["region"] == region and r["pixels"]]
            count = sum(r["pixels"] for r in group)
            weighted = {key: sum(r["pixels"] * r[key] for r in group) / count
                        for key in ("voxel_alpha", "e2_alpha", "voxel_luma", "e2_luma", "gt_luma")} if count else {}
            summaries.append(dict(object=name, region=region, views=len(group), pixels=count, **weighted,
                                  voxel_low_alpha_pixels=sum(r["voxel_low_alpha"] for r in group),
                                  e2_low_alpha_pixels=sum(r["e2_low_alpha"] for r in group),
                                  decomposed_pixels=sum(r["decomposed_pixels"] for r in group),
                                  alpha_luma_delta_sum=sum(r["alpha_luma_delta_sum"] or 0 for r in group),
                                  appearance_luma_delta_sum=sum(r["appearance_luma_delta_sum"] or 0 for r in group)))
    base.csv_rows(out / "summary.csv", summaries)
    base.write_json(out / "completion.json", dict(status="complete", views=80, rows=len(rows),
                                                   max_archived_rgb_difference=max_rgb_difference))
    print(f"Results: {out / 'summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
