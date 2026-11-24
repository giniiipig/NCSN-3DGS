"""Evaluate aligned 3D centers against independent reference surface samples."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_b0_smoke import ROOT
from run_bonsai_refinement_comparison import sha256


def load_xyz(path):
    if path.suffix.lower() == ".npy":
        xyz = np.load(path, allow_pickle=False)
    elif path.suffix.lower() == ".ply":
        wheel = ROOT / "vendor/wheels/plyfile-1.0.3-py3-none-any.whl"
        if hashlib.sha256(wheel.read_bytes()).hexdigest() != "66255dca882553f1fcd0c01fd8444bb4c6cf3965c7659106bf7c6c1ac6793a08":
            raise RuntimeError("Unexpected vendored PLY reader hash")
        sys.path.insert(0, str(wheel))
        from plyfile import PlyData

        ply = PlyData.read(path)
        if any(element.name == "face" and element.count for element in ply.elements):
            raise ValueError("Sample the mesh surface uniformly before passing it as a reference cloud")
        xyz = np.column_stack([ply["vertex"][key] for key in "xyz"])
    else:
        raise ValueError(f"Expected an XYZ .npy array or an unmeshed .ply point cloud: {path}")
    if xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) == 0 or not np.isfinite(xyz).all():
        raise ValueError(f"Expected a nonempty, finite XYZ array: {path}")
    return xyz


def distances(before, after, reference, threshold, paired):
    reference_tree = cKDTree(reference)
    results = {}
    errors = []
    for phase, centers in (("before", before), ("after", after)):
        point_errors = reference_tree.query(centers)[0]
        errors.append(point_errors)
        coverage_errors = cKDTree(centers).query(reference)[0]
        results[phase] = {
            "center_count": len(centers),
            "center_to_reference_sample_mean": float(point_errors.mean()),
            "center_to_reference_sample_median": float(np.median(point_errors)),
            "center_to_reference_sample_p90": float(np.quantile(point_errors, .9)),
            "reference_sample_coverage_at_threshold": float((coverage_errors <= threshold).mean()),
        }
    if paired:
        if before.shape != after.shape:
            raise ValueError("Paired movement requires matching row counts and original row identities")
        movement = np.linalg.norm(after - before, axis=1)
        results["paired"] = {
            "movement_median": float(np.median(movement)),
            "movement_mean": float(movement.mean()),
            "distance_delta_median": float(np.median(errors[1] - errors[0])),
            "fraction_strictly_closer_to_reference": float((errors[1] < errors[0]).mean()),
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "reference", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--threshold", type=float, required=True, help="Coverage radius in the common coordinate unit")
    parser.add_argument("--paired", action="store_true", help="Rows retain their original identities after correction")
    args = parser.parse_args()
    if not np.isfinite(args.threshold) or args.threshold <= 0:
        parser.error("--threshold must be positive and finite")
    clouds = {name: getattr(args, name) for name in ("before", "after", "reference")}
    results = distances(*(load_xyz(path) for path in clouds.values()), args.threshold, args.paired)
    report = {"inputs": {name: {"path": str(path), "sha256": sha256(path)} for name, path in clouds.items()},
              "coverage_threshold": args.threshold, "coordinate_protocol": "prealigned inputs; no fitted transform",
              **results}
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
