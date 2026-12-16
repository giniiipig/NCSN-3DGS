"""CPU audit of whether frozen conditional-score moves approach deficit references."""

import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import co3d_e2_data as ev

RUN = ROOT / "runs/co3dv2_toybus_e2_oracle_score/voxel_outside_coverage"
ARMS = ("regional_voxel", "regional_unrestricted", "regional_constrained")
EPS = 1e-9


def outside(points, frame, cameras):
    world = frame.world(points)
    return ~np.any([camera.project(world)[2] for camera in cameras], axis=0)


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows to write: {path}")
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    manifest = json.loads((ROOT / "runs/co3dv2_toybus_e2_oracle_score/manifest.json").read_text())
    val = {row["object"]: row for row in manifest["objects"] if row["split"] == "validation"}
    proposals = json.loads((RUN / "frozen_proposals.json").read_text())
    if len(val) != 10 or len(proposals) != 30:
        raise ValueError(f"Unexpected audit scope: {len(val)} objects and {len(proposals)} proposals")

    raw_rows = []
    # Each item's nearest reference is selected from the fixed start point. The
    # same correspondence is retained after movement to expose score direction.
    # A second nearest-neighbor distance after movement measures point-set support.
    for name, item in val.items():
        obs_path = ROOT / item["observation"]["path"]
        target_path = ROOT / item["target"]["path"]
        with np.load(obs_path) as z:
            scene = dict(z)
        frame, cameras = ev.frame_from_arrays(scene), ev.cameras_from_arrays(scene)
        with np.load(target_path) as z:
            refs = z["target"]
        refs = refs[cKDTree(scene["xyz"]).query(refs)[0] >= ev.DEFICIT]
        ref_tree = cKDTree(refs)
        ref_out = outside(refs, frame, cameras)

        for record in (p for p in proposals if p["object"] == name):
            with np.load(ROOT / record["file"]["path"]) as z:
                starts = z["regional_voxel"]
                candidate_out = outside(starts, frame, cameras)
                d0, nn = ref_tree.query(starts)
                nearest_ref_out = ref_out[nn]
                bins = np.where(d0 <= .08, "le_0.08", np.where(d0 <= .20, "0.08_0.20",
                        np.where(d0 <= .40, "0.20_0.40", "gt_0.40")))
                for arm in ARMS:
                    moved = z[arm]
                    moved_outside = outside(moved, frame, cameras)
                    d_fixed = np.linalg.norm(moved - refs[nn], axis=1)
                    d_best, _ = ref_tree.query(moved)
                    delta = moved - starts
                    move_norm = np.linalg.norm(delta, axis=1)
                    if arm == "regional_voxel":
                        # Keep the unchanged control exactly zero despite float32 roundoff.
                        d_fixed = d0.copy()
                        d_best = d0.copy()
                        move_norm[:] = 0
                    toward = refs[nn] - starts
                    toward_norm = np.linalg.norm(toward, axis=1)
                    cosine = np.divide((delta * toward).sum(axis=1), move_norm * toward_norm,
                                       out=np.full(len(starts), np.nan), where=(move_norm * toward_norm) > 0)
                    for i in range(len(starts)):
                        raw_rows.append(dict(object=name, seed=record["seed"], arm=arm, point=i,
                            start_screen="outside" if candidate_out[i] else "inside",
                            end_screen="outside" if moved_outside[i] else "inside",
                            nearest_reference_screen="outside" if nearest_ref_out[i] else "inside",
                            start_nn_bin=bins[i], start_nn_distance=float(d0[i]),
                            frozen_nn_distance_after=float(d_fixed[i]),
                            best_reference_distance_after=float(d_best[i]),
                            frozen_nn_delta=float(d_fixed[i] - d0[i]),
                            best_distance_delta=float(d_best[i] - d0[i]),
                            movement_norm=float(move_norm[i]), toward_cosine=float(cosine[i])))

    write_csv(RUN / "movement_point_audit.csv", raw_rows)
    groups = {}
    for row in raw_rows:
        key = (row["arm"], row["start_screen"], row["nearest_reference_screen"], row["start_nn_bin"])
        groups.setdefault(key, {}).setdefault(row["object"], []).append(row)
    summary = []
    for (arm, start_screen, ref_screen, distance_bin), objects in sorted(groups.items()):
        object_stats = []
        for name, rows in objects.items():
            cos_values = [r["toward_cosine"] for r in rows if np.isfinite(r["toward_cosine"])]
            candidate_cos_values = [float(r["toward_cosine"]) for r in rows
                                    if r["toward_cosine"] != "nan"]
            object_stats.append(dict(
                n=len(rows), d0=np.mean([r["start_nn_distance"] for r in rows]),
                fixed=np.mean([r["frozen_nn_distance_after"] for r in rows]),
                best=np.mean([r["best_reference_distance_after"] for r in rows]),
                fixed_delta=np.mean([r["frozen_nn_delta"] for r in rows]),
                best_delta=np.mean([r["best_distance_delta"] for r in rows]),
                fixed_win=np.mean([r["frozen_nn_delta"] < -EPS for r in rows]),
                best_win=np.mean([r["best_distance_delta"] < -EPS for r in rows]),
                cosine=np.mean(candidate_cos_values) if candidate_cos_values else np.nan,
                movement=np.mean([r["movement_norm"] for r in rows])))
        def macro(field):
            return float(np.mean([obj[field] for obj in object_stats]))
        summary.append(dict(arm=arm, start_screen=start_screen, nearest_reference_screen=ref_screen,
            start_nn_bin=distance_bin, objects=len(object_stats), candidates=sum(x["n"] for x in object_stats),
            start_distance=macro("d0"), frozen_nn_after=macro("fixed"), best_reference_after=macro("best"),
            frozen_nn_delta=macro("fixed_delta"), best_distance_delta=macro("best_delta"),
            frozen_nn_improved_objects=sum(x["fixed_delta"] < -EPS for x in object_stats),
            best_distance_improved_objects=sum(x["best_delta"] < -EPS for x in object_stats),
            frozen_nn_improved_fraction=macro("fixed_win"), best_distance_improved_fraction=macro("best_win"),
            movement_toward_cosine=macro("cosine"), mean_movement=macro("movement")))
    write_csv(RUN / "movement_summary.csv", summary)
    screen_groups = {}
    for row in raw_rows:
        key = (row["arm"], row["start_screen"], row["end_screen"], row["nearest_reference_screen"])
        screen_groups.setdefault(key, {}).setdefault(row["object"], []).append(row)
    screen_summary = []
    for (arm, start_screen, end_screen, ref_screen), objects in sorted(screen_groups.items()):
        stats = []
        for rows in objects.values():
            cosine_values = [float(r["toward_cosine"]) for r in rows if r["toward_cosine"] != "nan"]
            stats.append(dict(
                candidates=len(rows), start=np.mean([float(r["start_nn_distance"]) for r in rows]),
                fixed=np.mean([float(r["frozen_nn_distance_after"]) for r in rows]),
                best=np.mean([float(r["best_reference_distance_after"]) for r in rows]),
                fixed_delta=np.mean([float(r["frozen_nn_delta"]) for r in rows]),
                best_delta=np.mean([float(r["best_distance_delta"]) for r in rows]),
                fixed_win=np.mean([float(r["frozen_nn_delta"]) < -EPS for r in rows]),
                best_win=np.mean([float(r["best_distance_delta"]) < -EPS for r in rows]),
                cosine=np.mean(cosine_values) if cosine_values else np.nan,
                movement=np.mean([float(r["movement_norm"]) for r in rows])))
        def macro(field):
            values = [x[field] for x in stats if not np.isnan(x[field])]
            return float(np.mean(values)) if values else float("nan")
        screen_summary.append(dict(arm=arm, start_screen=start_screen, end_screen=end_screen,
            nearest_reference_screen=ref_screen, objects=len(stats), candidates=sum(x["candidates"] for x in stats),
            start_distance=macro("start"), frozen_nn_distance_after=macro("fixed"),
            best_reference_distance_after=macro("best"), frozen_nn_delta=macro("fixed_delta"),
            best_distance_delta=macro("best_delta"), frozen_nn_improved_objects=sum(x["fixed_delta"] < -EPS for x in stats),
            best_distance_improved_objects=sum(x["best_delta"] < -EPS for x in stats),
            frozen_nn_improved_fraction=macro("fixed_win"), best_distance_improved_fraction=macro("best_win"),
            movement_toward_cosine=macro("cosine"), mean_movement=macro("movement")))
    write_csv(RUN / "movement_screen_summary.csv", screen_summary)
    print(f"Wrote {len(raw_rows)} point rows and {len(summary)} distance-bin plus "
          f"{len(screen_summary)} screen-stratified summaries to {RUN}")


if __name__ == "__main__":
    main()
