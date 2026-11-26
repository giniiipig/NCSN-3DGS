"""Compare all spaced 24-view SfM candidates with a count-matched Random arm."""

from argparse import ArgumentParser
from functools import partial
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import co3d_oracle_geometry_step1 as step
import co3d_oracle_placement_exp1b as placement
import co3d_oracle_xyzrgb as oracle
import co3d_shape_prior_pilot as pilot
import co3d_shape_prior_render as attributes

SOURCE = step.RUNS / "co3dv2_toybus_oracle_geometry_step1_ready"
OUTPUT = step.RUNS / "co3dv2_toybus_oracle_geometry_full"


def geometry(np, frame, reference, xyz):
    empty = np.empty((0, 3))
    result = pilot.metrics(np, frame.canonical(reference), frame.canonical(xyz),
                           empty, np.zeros(len(reference), dtype=bool))
    return {key: result[key] for key in ("precision", "recall", "chamfer_l1", "f_score")}


def inputs(np, torch, record):
    state = step.load_common(torch, step.read_checked(record["checkpoint"]), "cpu")
    return state, state["gaussian"][1].detach().numpy()


def prepare(np, torch, out, config, reader):
    from scipy.spatial import cKDTree

    step.check(np, torch, SOURCE, reader)
    config["source_config"] = step.file_record(SOURCE / "config.json")
    config["runner"] = step.file_record(Path(__file__).resolve())
    config.pop("candidate_count", None)
    config["arms"] = ["Oracle", "Random"]
    prepared, rows = {}, []
    for name, record in config["objects"].items():
        state, parents = inputs(np, torch, record)
        frame = step.data_frame(np, record)
        observed, rich = [np.load(step.read_checked(record[key]))["xyz"]
                          for key in ("sfm6_file", "sfm24_file")]
        data = step.TRANSFER / "objects" / name / "data"
        _, _, camera_map = step.load_object({"instance": name, "training": record["train"]})
        cameras = [camera_map[v] for v in record["train"]]
        masks = [step.load_mask(data / "masks" / v) for v in record["train"]]
        rich_local = frame.canonical(rich)
        known = frame.canonical(observed)
        known_tree, parent_tree = cKDTree(known), cKDTree(frame.canonical(parents))
        pool = rich_local[known_tree.query(rich_local)[0] >= step.GAP]
        pool = pool[parent_tree.query(pool)[0] >= step.CHECKPOINT_GAP]
        pool = pool[np.argsort(-known_tree.query(pool)[0], kind="stable")]
        with patch.object(pilot, "COUNT", len(pool) + 1):
            selected, eligible = pilot.select_points(
                np, pool, observed, frame, (rich_local.min(0), rich_local.max(0)),
                cameras, masks, known_tree)
        count = len(selected)
        box = placement.bounds(np, known)
        random_pool = np.random.default_rng(config["seed"]).uniform(*box, size=(placement.PROPOSALS, 3))
        random_pool = random_pool[parent_tree.query(random_pool)[0] >= placement.CHECKPOINT_GAP]
        with patch.object(pilot, "COUNT", count):
            random, random_eligible = pilot.select_points(
                np, random_pool, observed, frame, box, cameras, masks, known_tree)
        step.require(count >= 128 and len(random) == count,
                     f"{name}: Random only yields {len(random)}/{count} from {random_eligible} eligible")
        arrays = {arm: frame.world(points).astype(np.float32)
                  for arm, points in (("Oracle", selected), ("Random", random))}
        with np.load(step.read_checked(record["candidates"])) as old:
            for arm, key in (("Oracle", "B3"), ("Random", "B2")):
                np.testing.assert_array_equal(arrays[arm][:128], old[key])
        reference = step.file_record(step.EXP1A / name / "reference_xyzrgb.npz")
        with np.load(step.read_checked(reference)) as saved:
            surface = saved["xyz"]
        for arm, xyz in arrays.items():
            step.require(np.isfinite(xyz).all() and len(np.unique(xyz, axis=0)) == count,
                         f"Invalid {name}/{arm} candidates")
            rows.extend({"object": name, "arm": arm, "stage": stage, "gaussians": len(cloud),
                         **geometry(np, frame, surface, cloud)} for stage, cloud in (
                             ("before", parents), ("inserted", np.concatenate((parents, xyz)))))
        with patch.object(attributes, "COUNT", count), patch.multiple(
            placement, COUNT=count, PLACEMENT=("B3", "B5"), ARMS=("B1", "B3", "B5-repeat")
        ):
            for xyz in arrays.values():
                attrs = placement.initial_attributes(np, state, record["scale"], {"B3": xyz, "B5": xyz})
                with patch.object(oracle, "COUNT", count):
                    oracle.verify_cpu_append(torch, state, attrs["B3"])
        prepared[name] = (record, arrays, reference)
        print(f"{name}: {count} per arm, Oracle eligible before spacing {eligible}, Random eligible {random_eligible}")
    out.mkdir(parents=True, exist_ok=False)
    for name, (record, arrays, reference) in prepared.items():
        folder = out / name
        folder.mkdir()
        record.update(count=len(arrays["Oracle"]), geometry_reference=reference, full_candidates={})
        for arm, xyz in arrays.items():
            path = folder / f"{arm}.npz"
            np.savez_compressed(path, B3=xyz, B5=xyz)
            record["full_candidates"][arm] = step.file_record(path)
    step.write_table(out / "geometry_preflight.csv", rows)
    step.write_json(out / "config.json", config)


def gpu(np, torch, out, reader):
    from final_validation_gpu import checked_stage
    from final_validation_report import read_table
    from scene import sceneLoadTypeCallbacks

    config = step.read_json(out / "config.json")
    step.read_checked(config["runner"])
    step.read_checked(config["source_config"])
    torch.cuda.set_device(0)
    runtime = step.environment(np, torch)
    perceptual, runtime["LPIPS"] = step.lpips_model(torch)
    step.write_json(out / "gpu_environment.json", runtime)
    fingerprint = ":".join((step.sha256(out / "config.json"), runtime["gpu"], str(torch.__version__)))
    geo = read_table(out / "geometry_preflight.csv")
    rows, per_view = [], []
    for name, base in config["objects"].items():
        targets = step.load_eval_views(np, name, base)
        replay = step.read_json(step.read_checked(base["cached_renders"]["A_6view_repeat"]["metrics"]))
        native = step.load_common(torch, step.read_checked(replay["artifacts"]["density_rng"]), "cpu")
        with np.load(step.read_checked(base["geometry_reference"])) as saved:
            reference = saved["xyz"]
        frame = step.data_frame(np, base)
        count = base["count"]
        for arm, candidates in base["full_candidates"].items():
            record = dict(base, candidates=candidates)
            folder = out / name / arm
            folder.mkdir(exist_ok=True)
            with patch.dict(sceneLoadTypeCallbacks, {"Colmap": step.common_evaluation_reader(reader, record)}), \
                    patch.multiple(placement, COUNT=count, PLACEMENT=("B3", "B5"),
                                   ARMS=("B1", "B3", "B5-repeat")), \
                    patch.object(oracle, "COUNT", count), patch.object(attributes, "COUNT", count):
                attempt = checked_stage(folder, fingerprint, lambda path: placement.train_arm(
                    np, torch, path, "B3", record, config, targets, perceptual, native))
                result = step.read_json(attempt / "metrics.json")
                placement.validate_arm(np, attempt, record, result, "B3", False, targets)
            with np.load(step.read_checked(result["artifacts"]["lineage"])) as cloud:
                xyz = cloud["xyz"]
            geo.append({"object": name, "arm": arm, "stage": "final", "gaussians": len(xyz),
                        **geometry(np, frame, reference, xyz)})
            final = [r for r in result["per_view"] if r["stage"] == "final"]
            survival = result["survival"][-1]
            rows.append({"object": name, "arm": arm, "inserted": count, "final_gaussians": len(xyz),
                         "original_survival": survival["original_survival_fraction"],
                         "lineage_survival": survival["lineage_survival_fraction"],
                         **{key: mean(r[key] for r in final) for key in ("PSNR_fg", "SSIM_fg")}})
            per_view.extend(dict(r, object=name, arm=arm) for r in result["per_view"])
    step.write_table(out / "geometry.csv", geo)
    step.write_table(out / "per_object.csv", rows)
    step.write_table(out / "per_view.csv", per_view)
    indexed = {(r["object"], r["arm"]): r for r in rows}
    pairs = [{"object": name, **{key: indexed[name, "Oracle"][key] - indexed[name, "Random"][key]
              for key in ("PSNR_fg", "SSIM_fg", "original_survival", "lineage_survival", "final_gaussians")}}
             for name in config["objects"]]
    step.write_table(out / "paired.csv", pairs)
    step.write_json(out / "completion_audit.json", {"status": "complete", "gpu_conditions": len(rows),
                    "oracle_minus_random_mean": {k: mean(r[k] for r in pairs) for k in pairs[0] if k != "object"}})


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "gpu"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    np = step.configure_local_dependencies()
    import torch
    from scene.dataset_readers import readColmapSceneInfo

    torch.set_num_threads(1)
    out = args.output.resolve()
    reader = partial(readColmapSceneInfo, llffhold=0)
    if args.phase == "prepare":
        prepare(np, torch, out, step.read_json(SOURCE / "config.json"), reader)
    else:
        step.require(torch.cuda.is_available(), "Run this phase in the user GPU terminal")
        gpu(np, torch, out, reader)


if __name__ == "__main__":
    main()
