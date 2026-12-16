"""Evaluate independently generated E proposals in the weakly observed MVS budget."""
from argparse import ArgumentParser
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist, pdist

from ncsn.geometry import PinholeCamera

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "runs/co3dv2_toybus_e2_oracle_score"
PLACEMENTS = ROOT / "runs/co3dv2_toybus_mvs_vs_e2_128"
OBJECTS = ("416_57423_111044", "121_14149_27577", "606_94821_190480")
RESERVE = 32


def read(path):
    return json.loads(path.read_text())


def checked(record):
    path = ROOT / record["path"]
    if sha256(path.read_bytes()).hexdigest() != record["sha256"]:
        raise ValueError(f"Archived input differs: {path}")
    return path


def projections(observation, config, saved):
    width, height = config["size"]
    ratio = np.array([width / 640, height / 480])
    cameras = [PinholeCamera(rotation, translation, focal * ratio, principal * ratio, width, height)
               for rotation, translation, focal, principal in zip(
                   observation["camera_R"], observation["camera_T"], observation["focal"],
                   observation["principal"], strict=True)]
    scale, axes, center = float(observation["scale"]), observation["axes"], observation["center"]
    points = (saved["mvs"] * scale) @ axes + center
    source_ids, votes = saved["source_view"], saved["votes"]
    depth_maps = []
    for i, camera in enumerate(cameras):
        source = points[(source_ids == i) & (votes >= 2)]
        uv, depth, valid = camera.project(source)
        u, v = np.floor(uv[valid]).astype(int).T
        if not valid.all() or len(np.unique(v * width + u)) != len(u):
            raise ValueError("Saved MVS candidates must project uniquely into their source image")
        image = np.zeros((height, width))
        image[v, u] = depth
        depth_maps.append(image)

    def evidence(candidates):
        world = (candidates * scale) @ axes + center
        status = np.zeros((len(candidates), len(cameras)), dtype=int)
        for i, (camera, depth_map) in enumerate(zip(cameras, depth_maps, strict=True)):
            uv, depth, in_image = camera.project(world)
            status[~in_image, i] = 3  # Outside the field of view or behind the camera.
            ids = np.flatnonzero(in_image)
            u, v = np.floor(uv[ids]).astype(int).T
            observed = depth_map[v, u]
            difference = (depth[ids] - observed) / scale
            known = observed > 0
            close = np.abs(difference) <= config["depth_tolerance"]
            status[ids[known & close], i] = 1
            status[ids[known & (difference > config["depth_tolerance"])], i] = 2
            status[ids[known & (difference < -config["depth_tolerance"])], i] = -1
        return status

    return evidence


def allocate(pool, evidence, occupied, count, spacing):
    eligible = ~(np.isin(evidence, (1, -1))).any(axis=1)
    indices = np.flatnonzero(eligible)
    behind = (evidence[indices] == 2).sum(axis=1)
    distance = cKDTree(occupied).query(pool[indices])[0]
    selected = []
    for _ in range(count):
        valid = distance >= spacing
        if not valid.any():
            break
        remaining = np.flatnonzero(valid)
        ranked = np.lexsort((indices[remaining], -distance[remaining], -behind[remaining]))
        best = remaining[ranked[0]]
        selected.append(indices[best])
        distance = np.minimum(distance, np.linalg.norm(pool[indices] - pool[indices[best]], axis=1))
    return pool[np.asarray(selected, dtype=int)], int(eligible.sum())


def run(out):
    manifest = {row["object"]: row for row in read(SOURCE / "manifest.json")["objects"]}
    ref_files = read(SOURCE / "final_e_geometry_gate/frozen_proposals.json")
    e_proposals = {row["object"]: row["proposal"] for row in ref_files
                   if row["seed"] == 0 and row["arm"] == "conditional_E"}
    out.mkdir(exist_ok=False, parents=True)
    batches = []
    audit = []
    for name in OBJECTS:
        short = name.split("_")[0]
        mvs = ROOT / "runs" / f"co3dv2_toybus_mvs_coverage_{short}"
        config = read(mvs / "config.json")
        entry = manifest[name]
        with np.load(checked(entry["observation"])) as data:
            observed = dict(data)
        np.testing.assert_array_equal(observed["views"], config["views"])
        with np.load(mvs / "candidates.npz") as saved:
            evidence = projections(observed, config, saved)
        with np.load(checked(e_proposals[name])) as saved:
            independent_e = saved["xyz"]
        with np.load(PLACEMENTS / f"{name}.npz") as saved:
            voxel, extra_voxel, gap = (saved[key] for key in ("voxel", "extra_voxel", "extra_mvs_gap"))
        known = observed["xyz"]
        budget = config["budget"]
        e_status, voxel_status = evidence(independent_e), evidence(extra_voxel)
        # Match the reserve in both controls. If either pool cannot supply 32, retain more of the same MVS prefix.
        for slots in range(RESERVE, -1, -1):
            prefix = gap[:budget-slots]
            existing = np.concatenate((known, voxel, prefix))
            e, e_eligible = allocate(independent_e, e_status, existing, slots, config["spacing"])
            v, v_eligible = allocate(extra_voxel, voxel_status, existing, slots, config["spacing"])
            if len(e) == len(v) == slots:
                break
        groups = {"mvs128": gap, "shared_mvs_plus_voxel": np.concatenate((prefix, v)),
                  "shared_mvs_plus_e": np.concatenate((prefix, e))}
        for points in groups.values():
            if len(points) != budget or pdist(np.concatenate((voxel, points))).min() < config["spacing"]:
                raise ValueError("Selection violates the common budget or minimum spacing")
            if cKDTree(known).query(points)[0].min() < config["spacing"]:
                raise ValueError("Selection overlaps the archived SfM points")
        np.savez_compressed(out / f"{name}.npz", voxel=voxel, shared_mvs=prefix,
                            e_selected=e, voxel_selected=v, **groups)
        audit.append(dict(object=name, matched_reserve=slots, shared_mvs=len(prefix),
                          e_weak_pool=e_eligible, voxel_weak_pool=v_eligible,
                          e_selected_occluded_evidence=int((evidence(e) == 2).any(axis=1).sum()),
                          voxel_selected_occluded_evidence=int((evidence(v) == 2).any(axis=1).sum())))
        batches.append((name, config, known, voxel, evidence, groups))

    # References are opened after each object's full selection has been frozen.
    rows = []
    for name, config, known, voxel, evidence, groups in batches:
        with np.load(checked(manifest[name]["target"])) as saved:
            reference = saved["target"]
        ref = reference[cKDTree(known).query(reference)[0] >= config["deficit"]]
        status = evidence(ref)
        supported = (status == 1).any(axis=1)
        contradicted = (status == -1).any(axis=1)
        strict = np.isin(status, (2, 3)).all(axis=1)
        subsets = {"all": np.ones(len(ref), dtype=bool), "depth_supported": supported,
                   "weak_no_agreement_or_conflict": ~(supported | contradicted),
                   "occluded_or_outside_in_all_views": strict}
        for method, added in groups.items():
            hit = cdist(ref, np.concatenate((voxel, added))).min(axis=1) <= config["coverage_radius"]
            for area, mask in subsets.items():
                rows.append(dict(object=name, method=method, region=area,
                                 covered=int((hit & mask).sum()), total=int(mask.sum())))
    for filename, table in (("allocation.csv", audit), ("coverage.csv", rows)):
        with (out / filename).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
        print((out / filename).read_text(), end="")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
