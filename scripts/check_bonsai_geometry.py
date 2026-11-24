"""Verify projection and rays against registered bonsai COLMAP feature tracks."""

import json
from pathlib import Path
import runpy
import struct
import sys
from tempfile import mkdtemp

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ncsn.geometry import PinholeCamera

PILOT = ROOT / "runs/B0-bonsai-pilot-nk7zmog6/config.json"
DATA = ROOT / "data/mipnerf360/bonsai"
LOADER = ROOT / "vendor/gaussian-splatting/scene/colmap_loader.py"


def read_tracked_points(path, wanted):
    """Read the point IDs discarded by the official 3DGS point-cloud loader."""
    xyz = {}
    header = struct.Struct("<QdddBBBdQ")
    with path.open("rb") as stream:
        point_count, = struct.unpack("<Q", stream.read(8))
        for _ in range(point_count):
            point_id, x, y, z, *attributes = header.unpack(stream.read(header.size))
            if point_id in wanted:
                xyz[point_id] = (x, y, z)
                if len(xyz) == len(wanted):
                    break
            stream.seek(attributes[-1] * 8, 1)
    if xyz.keys() != wanted:
        raise RuntimeError("Some feature tracks reference missing 3D points")
    return xyz


def check_mask():
    camera = PinholeCamera(np.eye(3), np.zeros(3), np.array([2., 2.]),
                           np.array([2., 2.]), 4, 4)
    points = [[0, 0, 1], [-1, 0, 1], [1, 0, 1], [0, 1, 1], [0, 0, 0], [0, 0, -1]]
    pixels, _, valid = camera.project(points)
    np.testing.assert_array_equal(valid, [True, True, False, False, False, False])
    np.testing.assert_allclose(pixels[:2], [[2, 2], [0, 2]])
    np.testing.assert_array_equal(np.isnan(pixels[-2:]), True)


def main():
    check_mask()
    split = json.loads(PILOT.read_text())
    train = split["training_views"]
    selected_views = [train[i] for i in np.linspace(0, len(train) - 1, 8, dtype=int)]
    assert not set(selected_views) & set(split["held_out_views"])

    loader = runpy.run_path(str(LOADER))
    sparse = DATA / "sparse/0"
    intrinsics = loader["read_intrinsics_binary"](sparse / "cameras.bin")
    images = loader["read_extrinsics_binary"](sparse / "images.bin")
    images_by_name = {image.name: image for image in images.values()}
    rng = np.random.default_rng(0)
    samples = {}
    for name in selected_views:
        image = images_by_name[name]
        valid_tracks = np.flatnonzero(image.point3D_ids >= 0)
        samples[name] = rng.choice(valid_tracks, size=128, replace=False)

    wanted = {int(images_by_name[name].point3D_ids[i])
              for name, indices in samples.items() for i in indices}
    tracked = read_tracked_points(sparse / "points3D.bin", wanted)
    residuals = []
    max_ray_error = 0.0
    in_frame_count = 0
    for name, indices in samples.items():
        image = images_by_name[name]
        model = intrinsics[image.camera_id]
        with Image.open(DATA / "images_4" / name) as img:
            size = img.size
        camera = PinholeCamera.from_colmap(model, image, size)
        points = np.array([tracked[point_id] for point_id in image.point3D_ids[indices]])
        pixels, depth, in_frame = camera.project(points)
        if not (depth > 0).all():
            raise RuntimeError(f"Tracked points are behind camera {name}")
        in_frame_count += int(in_frame.sum())
        observed = image.xys[indices] * (np.array(size) / [model.width, model.height])
        residuals.extend(np.linalg.norm(pixels - observed, axis=1))

        directions = points - camera.center
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        error = np.linalg.norm(camera.pixel_rays(pixels) - directions, axis=1)
        max_ray_error = max(max_ray_error, float(error.max()))

    results = {
        "views": selected_views,
        "seed": 0,
        "matches": len(residuals),
        "positive_depth_matches": len(residuals),
        "in_frame_matches": in_frame_count,
        "reprojection_median_pixels": float(np.median(residuals)),
        "reprojection_p95_pixels": float(np.percentile(residuals, 95)),
        "max_ray_direction_l2": max_ray_error,
        "boundary_mask_passed": True,
    }
    results["passed"] = (results["reprojection_median_pixels"] < 1.0
                         and results["reprojection_p95_pixels"] < 2.0
                         and max_ray_error < 1e-10)
    run = Path(mkdtemp(dir=ROOT / "runs", prefix="geometry-bonsai-"))
    summary = json.dumps(results, indent=2, allow_nan=False)
    (run / "results.json").write_text(summary + "\n")
    print(f"Results: {run / 'results.json'}\n{summary}")
    if not results["passed"]:
        raise SystemExit("Geometry check exceeded numerical tolerances.")


if __name__ == "__main__":
    main()
