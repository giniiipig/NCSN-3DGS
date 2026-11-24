"""Exercise project-local PLY I/O and the official simple-knn CUDA extension."""

import hashlib
import importlib.metadata as metadata
import io
from pathlib import Path
import sys


def main():
    root = Path(__file__).resolve().parents[1]
    wheel = root / "vendor/wheels/plyfile-1.0.3-py3-none-any.whl"
    if not wheel.is_file():
        raise SystemExit(f"PLY wheel missing: {wheel}")

    expected_sha256 = "66255dca882553f1fcd0c01fd8444bb4c6cf3965c7659106bf7c6c1ac6793a08"
    if hashlib.sha256(wheel.read_bytes()).hexdigest() != expected_sha256:
        raise SystemExit(f"Unexpected SHA-256 for {wheel}")

    numpy_dist = next(
        (dist for dist in metadata.distributions(name="numpy") if dist.version == "1.21.5"),
        None,
    )
    if numpy_dist is None:
        raise SystemExit("Preinstalled NumPy 1.21.5 was not found")
    sys.path.insert(0, str(numpy_dist.locate_file("")))
    try:
        import numpy as np
    finally:
        sys.path.pop(0)
    if np.__version__ != numpy_dist.version:
        raise RuntimeError(f"Unexpected NumPy version: {np.__version__}")

    sys.path.insert(0, str(wheel))
    from plyfile import PlyData, PlyElement

    vertices = np.array([(1.0, 2.0, 3.0)], dtype=[(axis, "f4") for axis in "xyz"])
    buffer = io.BytesIO()
    PlyData([PlyElement.describe(vertices, "vertex")]).write(buffer)
    buffer.seek(0)
    np.testing.assert_array_equal(PlyData.read(buffer)["vertex"].data, vertices)
    print(f"PLY round trip passed with NumPy {np.__version__}", flush=True)

    libraries = list((root / "build/3dgs/simple-knn").glob("lib.*/simple_knn/_C*.so"))
    if len(libraries) != 1:
        raise SystemExit(f"Expected one compiled simple-knn extension; found {len(libraries)}")
    sys.path.insert(0, str(libraries[0].parents[1]))
    import torch
    from simple_knn._C import distCUDA2

    points = torch.tensor(
        [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]], device="cuda:0",
    )
    actual = distCUDA2(points)
    expected = torch.tensor([1.0, 5.0 / 3.0, 5.0 / 3.0, 5.0 / 3.0], device=points.device)
    torch.testing.assert_close(actual, expected)
    print(f"simple-knn passed on {torch.cuda.get_device_name(points.device)}: {actual.tolist()}")


if __name__ == "__main__":
    main()
