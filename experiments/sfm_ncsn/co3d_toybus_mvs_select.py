"""Select the Toybus MVS insertion budget by covering supported gaps."""
from argparse import ArgumentParser
import csv
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist, pdist

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "runs/co3dv2_toybus_mvs_coverage_416"
ARCHIVE = ROOT / "runs/co3dv2_toybus_e2_oracle_score/coverage_ablation_render/config.json"


def read(path):
    return json.loads(path.read_text())


def select(points, votes, existing, config):
    distances = cKDTree(existing).query(points)[0]
    # The archived spacing is the minimum eligible distance. Gaps at or
    # beyond the existing SfM deficit distance receive the full novelty weight.
    minimum, deficit = config["spacing"], config["deficit"]
    if not np.all(distances >= minimum):
        raise ValueError("Frozen candidates violate the existing-point spacing rule")
    novelty = np.clip((distances - minimum) / (deficit - minimum), 0, 1)
    weights = novelty * votes / (len(config["views"]) - 1)
    tree = cKDTree(points)
    neighbors = tree.sparse_distance_matrix(tree, config["coverage_radius"], output_type="coo_matrix")
    adjacency = csr_matrix((np.ones(neighbors.nnz), (neighbors.row, neighbors.col)),
                           shape=neighbors.shape)

    selected, gains = [], []
    available = np.ones(len(points), dtype=bool)
    for _ in range(config["budget"]):
        scores = adjacency @ weights
        scores[~available] = -np.inf
        # Keep the original depth ranking as the deterministic tie-breaker.
        best = int(np.argmax(scores))
        selected.append(best)
        gains.append(float(scores[best]))
        available[best] = False
        weights[adjacency.indices[adjacency.indptr[best]:adjacency.indptr[best + 1]]] = 0
    return np.asarray(selected), gains


def run(out, source, voxel256_path):
    config = read(source / "config.json")
    archive = read(ARCHIVE)
    manifest = read(ROOT / archive["archived"]["manifest"]["path"])
    entry = next(row for row in manifest["objects"] if row["object"] == config["object"])
    with np.load(ROOT / entry["observation"]["path"]) as observation:
        known = observation["xyz"]
        np.testing.assert_array_equal(observation["views"], config["views"])
    with np.load(source / "candidates.npz") as frozen:
        voxel = frozen["voxel"]
        pool = frozen["mutual_spacing"]
        points = frozen["mvs"][pool]
        votes = frozen["votes"][pool]
        np.testing.assert_array_equal(frozen["selected_up_to_128"], pool[:config["budget"]])
    if len(pool) < config["budget"] or np.any(votes < 2):
        raise ValueError("Expected enough candidates confirmed by at least three views")

    chosen, gains = select(points, votes, np.concatenate((known, voxel)), config)
    baseline = np.arange(config["budget"])
    if np.unique(chosen).size != config["budget"] or pdist(points[chosen]).min() < config["spacing"]:
        raise ValueError("Selected candidates are not unique or spaced")
    groups = dict(depth_rank=points[baseline], supported_gap_rank=points[chosen])
    if voxel256_path is not None:
        with np.load(voxel256_path) as reconstructed:
            np.testing.assert_array_equal(reconstructed["voxel128"], voxel)
            doubled = reconstructed["voxel256"]
        budget = config["budget"]
        if doubled.shape != (2 * budget, 3) or not np.isfinite(doubled).all():
            raise ValueError("Expected 128 original and 128 additional Voxel points")
        np.testing.assert_array_equal(doubled[:budget], voxel)
        extra = doubled[budget:]
        if (pdist(extra).min() < config["spacing"]
                or cKDTree(np.concatenate((known, voxel))).query(extra)[0].min() < config["spacing"]):
            raise ValueError("Additional Voxel candidates violate the archived spacing")
        groups = dict(extra_voxel=extra, **groups)
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out / "selection.npz", gap_rank=pool[chosen], depth_rank=pool[baseline],
                        gap_xyz=points[chosen], depth_xyz=points[baseline], marginal_gain=gains,
                        **({"extra_voxel_xyz": groups["extra_voxel"]} if voxel256_path is not None else {}))
    # The 24-view reference is first accessed after the selection is frozen.
    with np.load(source / "reference_hits.npz") as targets:
        reference = targets["deficit"]
        archived_hits = targets["selected_up_to_128"]
    rows = []
    for label, selected in groups.items():
        scene = np.concatenate((known, voxel, selected))
        hit = cdist(reference, scene).min(axis=1) <= config["coverage_radius"]
        if label == "depth_rank":
            np.testing.assert_array_equal(hit, archived_hits)
        rows.append(dict(method=label, inserted=len(selected), covered=int(hit.sum()), total=len(reference),
                         newly_covered_vs_depth_rank=int((hit & ~archived_hits).sum()),
                         lost_vs_depth_rank=int((archived_hits & ~hit).sum())))
    with (out / "coverage.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out / "config.json").write_text(json.dumps(dict(
        source=str(source.resolve().relative_to(ROOT) if source.resolve().is_relative_to(ROOT) else source),
        object=config["object"], budget=config["budget"],
        pool_size=len(pool), novelty_min=config["spacing"], novelty_full=config["deficit"],
        neighborhood_radius=config["coverage_radius"], min_depth_votes=2,
        ranking="Greedy maximum uncovered neighborhood weight (depth votes times existing-point novelty)",
        **({"extra_voxel": "128 archived-rule seed-0 reconstruction candidates"} if voxel256_path else {}),
    ), indent=2) + "\n")
    print((out / "coverage.csv").read_text(), end="")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=SOURCE, help="Completed six-view MVS audit directory")
    parser.add_argument("--voxel256", type=Path, help="Frozen 128-point Voxel baseline plus 128 reconstructed points")
    args = parser.parse_args()
    run(args.output, args.source, args.voxel256)
