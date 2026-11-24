"""Run a shortened official 3DGS benchmark on Mip-NeRF 360 bonsai."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from tempfile import mkdtemp
from time import perf_counter

# Python's isolated mode omits the script directory.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_b0_smoke import ROOT, SOURCE, configure_local_dependencies, run_upstream, summarize


DATA = ROOT / "data/mipnerf360/bonsai"
IMAGE_DIR = "images_4"
PILOT_ITERATIONS = 1_000


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def prepare(run):
    from PIL import Image
    from scene.colmap_loader import read_extrinsics_binary
    from scene.dataset_readers import readColmapSceneInfo

    scene = run / "scene"
    sparse = scene / "sparse/0"
    sparse.mkdir(parents=True)
    (scene / IMAGE_DIR).symlink_to(DATA / IMAGE_DIR, target_is_directory=True)
    # Keep upstream's generated points3D.ply in this run.
    source_hashes = {}
    for filename in ("cameras.bin", "images.bin", "points3D.bin"):
        original = DATA / "sparse/0" / filename
        source_hashes[filename] = hashlib.sha256(original.read_bytes()).hexdigest()
        (sparse / filename).symlink_to(original)

    cameras = read_extrinsics_binary(str(sparse / "images.bin"))
    names = sorted(camera.name for camera in cameras.values())
    images = scene / IMAGE_DIR
    if len(names) != 292 or set(names) != {p.name for p in images.iterdir() if p.is_file()}:
        raise RuntimeError("Expected all 292 registered bonsai images in images_4")

    evaluation = names[::8]
    evaluation_set = set(evaluation)
    training = [name for name in names if name not in evaluation_set]
    loaded = readColmapSceneInfo(str(scene), images=IMAGE_DIR, depths="", eval=True,
                                 train_test_exp=False)
    if (
        [camera.image_name for camera in loaded.train_cameras] != training
        or [camera.image_name for camera in loaded.test_cameras] != evaluation
        or loaded.point_cloud is None
        or len(loaded.point_cloud.points) != 206_613
    ):
        raise RuntimeError("Official loader returned an unexpected split or initial point cloud")

    dimensions = set()
    for name in names:
        with Image.open(images / name) as image:
            dimensions.add(image.size)
    return scene, {
        "dataset": str(DATA.relative_to(ROOT)),
        "images": IMAGE_DIR,
        "image_sizes_wh": sorted(dimensions),
        "colmap_sha256": source_hashes,
        "training_views": training,
        "held_out_views": evaluation,
        "initial_gaussians": len(loaded.point_cloud.points),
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
    run = Path(mkdtemp(dir=runs, prefix="B0-bonsai-pilot-"))
    print(f"B0 bonsai run: {run}", flush=True)
    scene, inputs = prepare(run)
    model = run / "model"
    iterations = PILOT_ITERATIONS
    manifest = json.loads((SOURCE / "SOURCE_MANIFEST.json").read_text())
    config = {
        **inputs,
        "phase": "prepare-only" if args.prepare_only else "pilot",
        "seed": 0,
        "iterations": iterations,
        "additional_resolution_factor": 1,
        "data_device": "cpu",
        "optimizer": "upstream default",
        "initialization": "provided COLMAP reconstruction",
        "split": "sorted filenames, every eighth starting with index 0 held out",
        "upstream_revision": manifest["."]["revision"],
        "camera_source_sha256": hashlib.sha256((SOURCE / "scene/cameras.py").read_bytes()).hexdigest(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "cuda_build": torch.version.cuda,
    }
    write_json(run / "config.json", config)
    print(f"Verified {len(inputs['training_views'])} training views, "
          f"{len(inputs['held_out_views'])} held-out views and "
          f"{inputs['initial_gaussians']} initial points", flush=True)
    if args.prepare_only:
        return

    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    run_upstream("train.py", (
        "-s", scene, "-m", model, "-i", IMAGE_DIR, "--eval", "-r", 1,
        "--data_device", "cpu", "--disable_viewer", "--iterations", iterations,
        "--test_iterations", iterations, "--save_iterations", iterations,
        "--checkpoint_iterations", iterations,
    ))
    torch.cuda.synchronize()
    training_seconds = perf_counter() - start
    peak_training_memory_bytes = torch.cuda.max_memory_allocated()
    checkpoint = model / f"chkpnt{iterations}.pth"
    if not checkpoint.is_file():
        raise RuntimeError(f"Expected checkpoint missing: {checkpoint}")

    run_upstream("render.py", ("-m", model, "--iteration", iterations, "--skip_train"))
    results = summarize(model, np, iterations=iterations,
                        held_out_count=len(inputs["held_out_views"]))
    for render_name, image_name in zip(sorted(results["per_view"]), inputs["held_out_views"]):
        results["per_view"][render_name]["input_view"] = image_name
    results.update(
        checkpoint=str(checkpoint.relative_to(run)),
        gpu=torch.cuda.get_device_name(),
        training_seconds=training_seconds,
        peak_training_memory_bytes=peak_training_memory_bytes,
    )
    output = run / "results.json"
    write_json(output, results)
    print(json.dumps({key: value for key, value in results.items() if key != "per_view"}, indent=2))
    print(f"Full results: {output}", flush=True)


if __name__ == "__main__":
    main()
