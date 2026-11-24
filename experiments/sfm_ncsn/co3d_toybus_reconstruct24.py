"""Compare the 24-image Toybus baseline with the best archived NCSN proposals."""

from argparse import ArgumentParser
from functools import partial
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile, ZIP_DEFLATED

import co3d_shape_prior_render as renderer
from co3d_shape_prior_pilot import load_mask, load_object
from co3d_toybus import OUTPUT as TRANSFER, ROOT, make_scene, sift_points, verify_scene
from final_validation import file_record, write_json
from co3d_score_continue import read_json

NAME = "407_55021_106540"
SWEEP = ROOT / "runs/co3dv2_toybus_view_sweep"
OUT = ROOT / "runs/co3dv2_toybus_reconstruct24"
ARMS = ("A", "N6")


def prepare(np, out, reader):
    from scene.colmap_loader import read_extrinsics_text, read_intrinsics_text

    sweep = read_json(SWEEP / "render_6000/config.json")["objects"][NAME]
    source = TRANSFER / "objects" / NAME
    data, names, cameras = load_object(read_json(source / "config.json"))
    training = list(sweep["train"])
    available = set(names) - set(training)
    forward = {name: cameras[name].rotation[2] for name in names}
    while len(training) < 24:
        selected = min(available, key=lambda n: (max(forward[n] @ forward[p] for p in training), n))
        training.append(selected)
        available.remove(selected)
    training, test = sorted(training), sorted(available)
    if len(test) != 40 or set(training) & set(test) or not set(sweep["train"]) <= set(training):
        raise ValueError("Unexpected 24/40 split")
    views = [cameras[name] for name in training]
    points, colors, _, matches, *_ = sift_points(np, training, views, data=data)
    keep = np.ones(len(points), dtype=bool)
    for index, (name, camera) in enumerate(zip(training, views, strict=True)):
        hit = (matches[:, (0, 2)] == index).any(axis=1)
        pix, _, inside = camera.project(points[hit])
        if not inside.all():
            raise ValueError("Triangulated points escaped their registered view")
        u, v = np.floor(pix).astype(int).T
        keep[hit] &= load_mask(data / "masks" / name)[v, u]
    points, colors = points[keep], colors[keep]
    if len(points) < 32 or not np.isfinite(points).all():
        raise ValueError("Insufficient finite 24-view starting points")
    prior = ROOT / sweep["proposal"]["path"]
    if file_record(prior) != sweep["proposal"]:
        raise ValueError("Archived best proposals have changed")
    with np.load(prior) as archived:
        proposals = archived["N6"]
    if proposals.shape != (128, 3) or not np.isfinite(proposals).all():
        raise ValueError("Invalid archived NCSN candidates")
    out.mkdir(parents=True, exist_ok=False)
    proposal = out / "positions.npz"
    np.savez_compressed(proposal, N6=proposals)
    sparse = source / "scene/sparse/0"
    intr = read_intrinsics_text(sparse / "cameras.txt")
    poses = {cam.name: cam for cam in read_extrinsics_text(sparse / "images.txt").values()}
    scene = out / NAME / "scene"
    make_scene(scene, points, intr, poses, training, test, colors=colors, data=data)
    verify_scene(np, reader, scene, training, test, points, colors)
    write_json(out / "config.json", {"objects": {NAME: {"train": training, "test": test,
                "frame_scale": sweep["frame_scale"], "proposal": file_record(proposal)}},
                "arms": list(ARMS), "sfm_points": len(points), "seed": 0, "fork": 600, "end": 1000,
                "archive_proposal": sweep["proposal"], "proposal_input_views": sweep["train"],
                "runner": file_record(Path(__file__).resolve())})
    print(f"Prepared one object, 24 train / 40 test, {len(points)} starting SfM points.")


def package(out):
    pointer = read_json(out / NAME / "completed.json")
    attempt = ROOT / pointer["attempt"]
    target = out / "toybus-24views-supersplat.zip"
    with ZipFile(target, "w", ZIP_DEFLATED) as z:
        for arm, name in (("A", "baseline-3dgs-24views"), ("N6", "ncsn-6000-reconstruction-24views")):
            ply = attempt / arm / "model/point_cloud/iteration_1000/point_cloud.ply"
            z.write(ply, f"{name}.ply")
    print(target)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "gpu"))
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    np = renderer.configure_local_dependencies()
    import cv2
    import torch
    from scene.dataset_readers import readColmapSceneInfo
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    reader = partial(readColmapSceneInfo, llffhold=0)
    out = args.output.resolve()
    if args.phase == "prepare":
        prepare(np, out, reader)
    else:
        if not torch.cuda.is_available():
            parser.error("Run the GPU phase in the user CUDA terminal")
        cfg = read_json(out / "config.json")
        if cfg["arms"] != list(ARMS) or cfg["runner"] != file_record(Path(__file__).resolve()):
            raise ValueError("Runner or comparison groups changed")
        with patch.object(renderer, "ARMS", ARMS):
            renderer.gpu(np, torch, out, reader)
        package(out)


if __name__ == "__main__":
    main()
