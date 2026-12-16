"""Compare input residual selection with random selection of frozen E2 moves."""

from argparse import ArgumentParser
from hashlib import sha256
from os.path import relpath
from pathlib import Path
from unittest.mock import patch

import co3d_e2_render_coverage_ablation as previous
from scipy.ndimage import uniform_filter


base, render, np, torch = previous.base, previous.render, previous.np, previous.torch
prior, regional = previous.prior, previous.regional
ARMS = ("voxel", "random_moves", "residual_moves")
CONTRASTS = (("residual_moves", "random_moves"), ("residual_moves", "voxel"), ("random_moves", "voxel"))
MOVE_COUNT = 16
OBJECT_COUNT = 3


def projected_points(voxel, full, observed):
    ev = prior.ev
    frame = ev.frame_from_arrays(observed)
    start, end = frame.world(voxel), frame.world(full)
    # A selected moved point must be compatible with either location of all other slots.
    distances = np.linalg.norm(full[:, None] - voxel[None, :, :], axis=-1)
    np.fill_diagonal(distances, np.inf)
    eligible = np.any(full != voxel, axis=1) & (distances.min(axis=1) >= ev.NOVELTY)
    locations = []
    visible = np.zeros(len(voxel), dtype=int)
    for camera, mask in zip(ev.cameras_from_arrays(observed), observed["masks"], strict=True):
        x, _, seen_x = camera.project(start)
        y, _, seen_y = camera.project(end)
        ids = np.flatnonzero(seen_x & seen_y)
        u, v = np.floor(x[ids]).astype(int).T
        s, t = np.floor(y[ids]).astype(int).T
        inside = mask[v, u] & mask[t, s]
        ids = ids[inside]
        visible[ids] += 1
        locations.append((ids, u[inside], v[inside], s[inside], t[inside]))
    return np.flatnonzero(eligible & (visible >= 2)), visible, locations


@torch.inference_mode()
def input_residuals(info, renderer):
    from arguments import ModelParams, PipelineParams
    from scene import GaussianModel
    from scene.dataset_readers import readColmapSceneInfo
    from train import SPARSE_ADAM_AVAILABLE, render as splat
    from utils.camera_utils import cameraList_from_camInfos

    parser = ArgumentParser()
    model_args, pipe_args = ModelParams(parser), PipelineParams(parser)
    scene_path = base.ROOT / info["scene"]
    args = parser.parse_args(["-s", str(scene_path), *renderer["scene_flags"]])
    dataset, pipe = model_args.extract(args), pipe_args.extract(args)
    scene = readColmapSceneInfo(str(scene_path), dataset.images, dataset.depths, dataset.eval,
                               dataset.train_test_exp, llffhold=0)
    cameras = cameraList_from_camInfos(scene.train_cameras, 1, dataset, scene.is_nerf_synthetic, False)
    if [camera.image_name for camera in cameras] != info["split"]["train"]:
        raise ValueError("Residual cameras differ from the archived six inputs")
    state = render.oracle.load_common(torch, base.checked(info["checkpoint"]), "cpu")
    if state["iteration"] != render.oracle.FORK:
        raise ValueError("Unexpected fork checkpoint")
    gaussians = GaussianModel(dataset.sh_degree)
    names = ("_xyz", "_features_dc", "_features_rest", "_scaling", "_rotation", "_opacity")
    gaussians.active_sh_degree = state["gaussian"][0]
    for name, value in zip(names, state["gaussian"][1:7], strict=True):
        setattr(gaussians, name, value.cuda())
    bg = gaussians.get_xyz.new_full((3,), float(dataset.white_background))
    residuals = []
    for camera in cameras:
        image = splat(camera, gaussians, pipe, bg, separate_sh=SPARSE_ADAM_AVAILABLE)["render"]
        truth = camera.original_image[:3].cuda()
        error = (image.clamp(0, 1) - truth).abs().mean(0).cpu().numpy()
        if not np.isfinite(error).all():
            raise ValueError("Nonfinite input render residual")
        residuals.append(error)
    return residuals


def select_points(voxel, full, observed, projection, errors, name):
    eligible, visible, locations = projection
    scores = np.zeros(len(voxel), dtype=float)
    for error, mask, (ids, x, y, u, v) in zip(errors, observed["masks"], locations, strict=True):
        if error.shape != mask.shape:
            raise ValueError("Residual image size differs from calibrated input")
        local = uniform_filter(error * mask, size=9) / np.maximum(uniform_filter(mask.astype(float), size=9), 1e-6)
        scores[ids] += local[v, u] - local[y, x]
    scores /= visible.clip(min=1)
    ranked = eligible[np.lexsort((eligible, -scores[eligible]))][:MOVE_COUNT]
    seed = prior.ev.draw_seed(name, "selective-displacement-control", prior.RENDER_SEED, 0)
    random = np.random.default_rng(seed).choice(eligible, size=MOVE_COUNT, replace=False)
    points, audit = {}, []
    for label, ids in (("random_moves", random), ("residual_moves", ranked)):
        xyz = voxel.copy()
        xyz[ids] = full[ids]
        separation = np.linalg.norm(xyz[:, None] - xyz[None, :, :], axis=-1)
        np.fill_diagonal(separation, np.inf)
        if (np.any(separation.min(axis=1)[ids] < prior.ev.NOVELTY)
                or np.any(xyz != voxel, axis=1).sum() != MOVE_COUNT):
            raise ValueError(f"Invalid move count or spacing: {name}/{label}")
        audit.extend(dict(object=name, arm=label, index=int(i), residual_gain=float(scores[i]),
                          shared_input_views=int(visible[i]), distance=float(np.linalg.norm(full[i] - voxel[i])))
                     for i in ids)
        points[label] = xyz
    return dict(voxel=voxel, **points), audit


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("/tmp/ncsn-selective-displacement"))
    parser.add_argument("--check-inputs", action="store_true")
    args = parser.parse_args()
    directory = args.output.resolve()
    if directory == Path("/tmp") or not directory.is_relative_to(Path("/tmp")):
        parser.error("Use an output directory under /tmp")
    if not args.check_inputs and not torch.cuda.is_available():
        parser.error("Run in the user GPU terminal")
    out = base.ROOT / relpath(directory, base.ROOT)
    config, renderer, full_entries, old_proposals = previous.inputs()
    names = sorted(full_entries, key=lambda n: sha256(f"selective-displacement-v1:{n}".encode()).hexdigest())
    entries = {name: full_entries[name] for name in names[:OBJECT_COUNT]}
    batches = {}
    for name, entry in entries.items():
        with np.load(base.checked(old_proposals[name])) as data:
            voxel, full = data["voxel"], data["dsm_coverage"]
        with np.load(base.checked(entry["observation"])) as data:
            observed = dict(data)
        np.testing.assert_array_equal(observed["views"], config["render_inputs"][name]["split"]["train"])
        projection = projected_points(voxel, full, observed)
        if len(projection[0]) < MOVE_COUNT:
            raise ValueError(f"Only {len(projection[0])} compatible moves for {name}")
        batches[name] = voxel, full, observed, projection
        print(f"{name}: {len(projection[0])} eligible moves", flush=True)
    if args.check_inputs:
        return

    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    old = base.read(previous.OUT / "config.json")
    config.update(arms=list(ARMS), objects=list(entries), primary_contrast=list(CONTRASTS[0]),
                  moves=MOVE_COUNT, runner=base.file_record(Path(__file__).resolve()),
                  gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__), cuda=torch.version.cuda)
    if any(config[key] != old[key] for key in ("gpu", "torch", "cuda")):
        parser.error("Reusing archived renders requires the same GPU model, Torch and CUDA")
    out.mkdir(parents=True, exist_ok=True)
    config_path = out / "config.json"
    if config_path.exists() and base.read(config_path) != config:
        parser.error("Existing configuration differs. Use a fresh output directory")
    if not config_path.exists():
        base.write_json(config_path, config)
    proposals, audit = {}, []
    for name, (voxel, full, observed, projection) in batches.items():
        errors = input_residuals(config["render_inputs"][name], renderer)
        points, rows = select_points(voxel, full, observed, projection, errors, name)
        path = out / f"{name}.npz"
        np.savez_compressed(path, **points)
        proposals[name] = base.file_record(path)
        audit.extend(rows)
    base.csv_rows(out / "selection_audit.csv", audit)
    base.write_json(out / "frozen_proposals.json", proposals)
    checked_stage = render.checked_stage

    def reuse_or_render(folder, fingerprint, run):
        if folder.name == "voxel":
            return base.checked(config["archived"]["baselines"][folder.parent.name]["voxel"]).parent
        return checked_stage(folder, fingerprint, run)

    with (patch.object(prior, "ARMS", ARMS), patch.object(prior, "compare", regional.compare),
          patch.object(regional, "CONTRASTS", CONTRASTS), patch.object(render, "checked_stage", reuse_or_render)):
        count, views = prior.evaluate_render(out, config, renderer, entries, proposals, render.oracle.sha256(config_path))
    if count != 3 * OBJECT_COUNT or views != 40 * count:
        raise ValueError("Incomplete paired rendering grid")
    base.write_json(out / "completion.json", dict(status="complete", render_arms=count, render_views=views))
    print(f"Results: {directory / 'render_paired.csv'}", flush=True)


if __name__ == "__main__":
    main()
