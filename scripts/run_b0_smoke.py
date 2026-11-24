"""Run a short official 3DGS smoke test on generated COLMAP-format inputs."""

import argparse
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import runpy
import sys
from tempfile import mkdtemp
from time import perf_counter


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "vendor/gaussian-splatting"
ITERATIONS = 20
RESOLUTION = 64
FOCAL = 48.0
VIEW_COUNT = 9


def make_scene(scene):
    from PIL import Image, ImageDraw

    images = scene / "images"
    sparse = scene / "sparse/0"
    images.mkdir(parents=True)
    sparse.mkdir(parents=True)
    center = RESOLUTION / 2
    (sparse / "cameras.txt").write_text(
        f"1 PINHOLE {RESOLUTION} {RESOLUTION} {FOCAL} {FOCAL} {center} {center}\n"
    )
    points = [
        (i * 0.2, j * 0.2, 2.5 + 0.1 * math.cos(i + j), (115 + i * 30, 115 + j * 30, 170))
        for i in range(-3, 4) for j in range(-3, 4)
    ]
    (sparse / "points3D.txt").write_text("".join(
        f"{index} {x:.9f} {y:.9f} {z:.9f} {r} {g} {b} 0\n"
        for index, (x, y, z, (r, g, b)) in enumerate(points, 1)
    ))

    poses = []
    for index in range(VIEW_COUNT):
        camera_x = (index - 4) * 0.075
        name = f"view_{index:02d}.png"
        poses.append(f"{index + 1} 1 0 0 0 {-camera_x:.6f} 0 0 1 {name}\n\n")
        image = Image.new("RGB", (RESOLUTION, RESOLUTION))
        draw = ImageDraw.Draw(image)
        for x, y, z, color in points:
            u = center + FOCAL * (x - camera_x) / z
            v = center + FOCAL * y / z
            draw.ellipse((u - 1.5, v - 1.5, u + 1.5, v + 1.5), fill=color)
        image.save(images / name)
    (sparse / "images.txt").write_text("".join(poses))
    return len(points)


def configure_local_dependencies():
    wheel = ROOT / "vendor/wheels/plyfile-1.0.3-py3-none-any.whl"
    sha256 = "66255dca882553f1fcd0c01fd8444bb4c6cf3965c7659106bf7c6c1ac6793a08"
    if not wheel.is_file() or hashlib.sha256(wheel.read_bytes()).hexdigest() != sha256:
        raise SystemExit(f"Missing or invalid PLY wheel: {wheel}")

    distro = next((dist for dist in importlib.metadata.distributions(name="numpy")
                   if dist.version == "1.21.5"), None)
    if distro is None:
        raise SystemExit("Preinstalled NumPy 1.21.5 was not found")
    sys.path.insert(0, str(distro.locate_file("")))
    try:
        import numpy as np
    finally:
        sys.path.pop(0)
    if np.__version__ != "1.21.5":
        raise RuntimeError(f"Unexpected NumPy version: {np.__version__}")

    libraries = []
    for extension, module in (("rasterizer", "diff_gaussian_rasterization"),
                              ("simple-knn", "simple_knn")):
        builds = list((ROOT / "build/3dgs" / extension).glob(f"lib.*/{module}/_C*.so"))
        if len(builds) != 1:
            raise SystemExit(f"Expected one compiled {extension}; found {len(builds)}")
        libraries.append(builds[0].parents[1])
    sys.path[:0] = [str(path) for path in (SOURCE, wheel, *libraries)]
    return np


def run_upstream(script, arguments, *, init_globals=None):
    argv, stdout = sys.argv, sys.stdout
    sys.argv = [str(SOURCE / script), *map(str, arguments)]
    print("Upstream:", *sys.argv, flush=True)
    try:
        runpy.run_path(sys.argv[0], run_name="__main__", init_globals=init_globals)
    finally:
        sys.argv, sys.stdout = argv, stdout


def summarize(model, np, *, iterations=ITERATIONS, held_out_count=2):
    from PIL import Image
    from plyfile import PlyData
    import torch
    from utils.image_utils import psnr
    from utils.loss_utils import ssim

    cloud = model / "point_cloud" / f"iteration_{iterations}" / "point_cloud.ply"
    vertices = PlyData.read(cloud, mmap=False)["vertex"].data
    if not len(vertices) or not all(np.isfinite(vertices[key]).all() for key in "xyz"):
        raise RuntimeError("Final PLY has missing or nonfinite centers")

    test = model / "test" / f"ours_{iterations}"
    renders = sorted((test / "renders").glob("*.png"))
    targets = sorted((test / "gt").glob("*.png"))
    if len(renders) != held_out_count or [p.name for p in renders] != [p.name for p in targets]:
        raise RuntimeError(f"Expected {held_out_count} matched held-out render/GT pairs")

    def image_tensor(path):
        with Image.open(path) as image:
            pixels = np.array(image.convert("RGB"))
        return torch.from_numpy(pixels).permute(2, 0, 1).contiguous().float()[None] / 255.0

    per_view = {}
    for render, target in zip(renders, targets):
        actual, expected = image_tensor(render), image_tensor(target)
        per_view[render.name] = {
            "PSNR": psnr(actual, expected).item(),
            "SSIM": ssim(actual, expected).item(),
        }
    return {
        "final_gaussians": len(vertices),
        "ply": str(cloud.relative_to(model)),
        "per_view": per_view,
        **{key: sum(view[key] for view in per_view.values()) / len(per_view)
           for key in ("PSNR", "SSIM")},
        "LPIPS": None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    np = configure_local_dependencies()

    import torch

    if not args.prepare_only and not torch.cuda.is_available():
        raise SystemExit("Run this command in the RTX A5000 notebook terminal.")

    runs = ROOT / "runs"
    runs.mkdir(exist_ok=True)
    run = Path(mkdtemp(dir=runs, prefix="B0-smoke-"))
    scene, model = run / "scene", run / "model"
    initial_count = make_scene(scene)
    parameters = {
        "iterations": ITERATIONS, "resolution": RESOLUTION, "seed": 0,
        "initial_gaussians": initial_count,
        "training_views": [f"view_{i:02d}.png" for i in range(1, VIEW_COUNT - 1)],
        "held_out_views": ["view_00.png", "view_08.png"],
        "input": "generated COLMAP-format fixture with known points",
        "optimizer": "upstream default", "numpy": np.__version__,
        "camera_source_sha256": hashlib.sha256((SOURCE / "scene/cameras.py").read_bytes()).hexdigest(),
        "torch": torch.__version__, "cuda_build": torch.version.cuda,
    }
    (run / "config.json").write_text(json.dumps(parameters, indent=2) + "\n")
    print(f"B0 smoke run: {run}", flush=True)

    from scene.dataset_readers import readColmapSceneInfo

    loaded = readColmapSceneInfo(str(scene), images=None, depths="", eval=True, train_test_exp=False)
    if (
        loaded.point_cloud is None
        or len(loaded.point_cloud.points) != initial_count
        or [cam.image_name for cam in loaded.train_cameras] != parameters["training_views"]
        or [cam.image_name for cam in loaded.test_cameras] != parameters["held_out_views"]
    ):
        raise RuntimeError("Upstream loader returned unexpected fixture data or view split")
    print(f"COLMAP fixture verified: {initial_count} points, 7 training views, 2 held-out views")
    if args.prepare_only:
        return

    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    run_upstream("train.py", (
        "-s", scene, "-m", model, "--eval", "-r", 1, "--disable_viewer",
        "--iterations", ITERATIONS, "--test_iterations", ITERATIONS,
        "--save_iterations", ITERATIONS, "--checkpoint_iterations", ITERATIONS,
    ))
    torch.cuda.synchronize()
    checkpoint = model / f"chkpnt{ITERATIONS}.pth"
    if not checkpoint.is_file():
        raise RuntimeError(f"Training did not save the expected checkpoint: {checkpoint}")
    training_seconds = perf_counter() - start
    peak_training_memory_bytes = torch.cuda.max_memory_allocated()
    run_upstream("render.py", ("-m", model, "--iteration", ITERATIONS, "--skip_train"))
    results = summarize(model, np)
    results.update(
        checkpoint=str(checkpoint.relative_to(run)),
        gpu=torch.cuda.get_device_name(),
        training_seconds=training_seconds,
        peak_training_memory_bytes=peak_training_memory_bytes,
    )
    summary = json.dumps(results, indent=2, allow_nan=False)
    (run / "results.json").write_text(summary + "\n")
    print(summary, flush=True)


if __name__ == "__main__":
    main()
