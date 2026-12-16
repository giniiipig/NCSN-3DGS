"""Compare frozen MVS additions with a CPU replay of the E2 128-point addition."""
from argparse import ArgumentParser
import csv
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

import co3d_e2_eval as ev
from co3d_e2_coverage_ablation import fixed_budget
from co3d_e2_final_e_gate import model
from co3d_e2_voxel_refinement import placements
from co3d_e2_data import ROOT, checked, read
from final_validation import file_record, write_json

SOURCE = ROOT / "runs/co3dv2_toybus_e2_oracle_score"
OBJECTS = {
    "416_57423_111044": (0, 0, 126),
    "121_14149_27577": (1, 12, 115),
    "606_94821_190480": (15, 34, 124),
}


@torch.inference_mode()
def run(out, voxel_dir):
    archive = read(SOURCE / "coverage_ablation_render/config.json")
    objects = read(checked(archive["archived"]["manifest"]))["objects"]
    frozen = {entry["object"]: entry["file"]
              for entry in read(checked(archive["candidate_manifest"])) if entry["seed"] == 0}
    checkpoint = SOURCE / "coverage_ablation/dsm_coverage/E/step_6000.pth"
    score = model(checkpoint, conditional=True, state_key="model", expected_arm="E", device="cpu")

    out.mkdir(parents=True, exist_ok=False)
    batches = []
    audit = []
    for name, (base_count, voxel_count, original_moved) in OBJECTS.items():
        short = name.split("_")[0]
        mvs = ROOT / "runs" / f"co3dv2_toybus_mvs_coverage_{short}"
        entry = next(row for row in objects if row["object"] == name)
        with np.load(checked(entry["observation"])) as data:
            scene = dict(data)
        np.testing.assert_array_equal(scene["views"], read(mvs / "config.json")["views"])
        with np.load(voxel_dir / f"reconstructed_voxel256_{name}.npz") as data:
            voxel, doubled = data["voxel128"], data["voxel256"]
        with np.load(checked(frozen[name])) as data:
            np.testing.assert_array_equal(voxel, data["voxel"])
            archived_e2 = data["dsm_coverage"]
        np.testing.assert_array_equal(voxel, doubled[:ev.K])
        extra = doubled[ev.K:]
        frame, cameras = ev.frame_from_arrays(scene), ev.cameras_from_arrays(scene)

        def supported(points):
            return ev.geometric_support(np, frame.world(points), scene["world"], cameras,
                                        scene["masks"], frame.scale)

        known = scene["xyz"]
        protected = np.concatenate((known, voxel))
        context = score.encode(ev.batch_condition([ev.encode_input(scene)], "cpu"))
        raw = placements(score, context, extra, name, 0, "cpu")[0]["voxel_e24"]
        e2 = fixed_budget(extra, raw, protected, supported)
        moved = int(np.any(extra != e2, axis=1).sum())
        if moved != original_moved:
            raise ValueError(f"{name}: replay moved {moved}; original GPU audit recorded {original_moved}")
        # A separate archived GPU run used the same E2 model and placement code on the first 128 points.
        original_raw = placements(score, context, voxel, name, 0, "cpu")[0]["voxel_e24"]
        check = fixed_budget(voxel, original_raw, known, supported)
        np.testing.assert_allclose(check, archived_e2, rtol=0, atol=1e-5)
        audit.append(dict(object=name, extra_moved=moved, raw_base_replay_max_abs=float(np.abs(check-archived_e2).max())))
        with np.load(mvs / "supported_gap_selection/selection.npz") as data:
            gap, depth = data["gap_xyz"], data["depth_xyz"]
        if any(x.shape != (ev.K, 3) for x in (extra, e2, gap, depth)):
            raise ValueError("Expected 128 points per insertion arm")
        np.savez_compressed(out / f"{name}.npz", voxel=voxel, extra_voxel=extra, extra_e2=e2,
                            extra_mvs_depth=depth, extra_mvs_gap=gap, archived_e2_only=archived_e2)
        batches.append((entry, protected, known, base_count, voxel_count, extra, e2, depth, gap, archived_e2))

    # Load scoring references after all candidate coordinates are frozen.
    rows = []
    for entry, protected, known, base_count, voxel_count, extra, e2, depth, gap, archived_e2 in batches:
        with np.load(checked(entry["target"])) as data:
            target = data["target"]
        reference = target[cKDTree(known).query(target)[0] >= ev.DEFICIT]
        for method, base, additions in (
            ("voxel128", protected, extra[:0]),
            ("voxel128_plus_voxel128", protected, extra),
            ("voxel128_plus_e2_128", protected, e2),
            ("voxel128_plus_mvs_depth128", protected, depth),
            ("voxel128_plus_mvs_gap128", protected, gap),
            ("e2_128_without_voxel_addition", known, archived_e2),
            ("mvs_gap128_without_voxel_addition", known, gap),
        ):
            hit = cKDTree(np.concatenate((base, additions))).query(reference)[0] <= ev.THRESHOLD
            covered = int(hit.sum())
            expected = {"voxel128": base_count, "voxel128_plus_voxel128": voxel_count}
            if covered != expected.get(method, covered):
                raise ValueError(f"{entry['object']}: archived Voxel control differs")
            rows.append(dict(object=entry["object"], method=method,
                             total_new_points=len(base)-len(known)+len(additions),
                             covered=covered, total=len(reference)))
    with (out / "coverage.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(out / "config.json", dict(checkpoint=file_record(checkpoint), device="cpu",
                                        seed=0, e2_steps=24, coverage_radius=ev.THRESHOLD,
                                        deficit=ev.DEFICIT, replay_audit=audit))
    print((out / "coverage.csv").read_text(), end="")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--voxel-dir", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.output, args.voxel_dir)
