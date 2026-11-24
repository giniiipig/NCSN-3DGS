"""Compare fixed voxel proposals with NCSN and distance-matched random directions."""

from argparse import ArgumentParser
from functools import partial
import json
from pathlib import Path
from unittest.mock import patch

import co3d_shape_prior_render as renderer
from co3d_shape_prior_pilot import COUNT, SEEDS, SPACING, load_mask, load_object, metrics
from co3d_shape_prior_score import data_frame, matched, refine, score_model
from co3d_toybus import OUTPUT as TRANSFER, ROOT
from final_validation import file_record, write_json
from final_validation_report import write_table

BASE = ROOT / "runs/co3dv2_toybus_shape_prior_cpu_20261124"
CHECKPOINT = ROOT / "runs/co3dv2_toybus_shape_score_cpu_20261124/conditional_score.pth"
ARMS = ("A", "V", "N", "D")


def read_json(path):
    return json.loads(path.read_text())


def cpu(np, torch, output):
    from scipy.spatial.distance import pdist

    output.mkdir(parents=True, exist_ok=False)
    earlier = read_json(BASE / "config.json")
    split = read_json(TRANSFER / "config.json")["objects"]
    chosen = {name: rec for name, rec in earlier["validation"].items() if rec["status"] == "selected"}
    if len(chosen) != 3 or not set(chosen) <= {r["instance"] for r in split["validation"]}:
        raise ValueError("Expected three development sequences")
    if set(chosen) & {r["instance"] for key in ("train", "test") for r in split[key]}:
        raise ValueError("Development objects overlap training or reserved evaluation")
    model = score_model(torch).eval()
    model.load_state_dict(torch.load(CHECKPOINT, map_location="cpu", weights_only=True))
    rows = []
    for record in split["validation"]:
        name = record["instance"]
        if name not in chosen:
            continue
        settings = chosen[name]
        frame = data_frame(np, settings)
        data, _, camera_map = load_object(record)
        cameras = [camera_map[view] for view in settings["input"]]
        masks = [load_mask(data / "masks" / view) for view in settings["input"]]
        folder = output / name
        folder.mkdir()
        with np.load(BASE / name / "observed.npz") as saved:
            points = saved["xyz"]
            np.savez_compressed(folder / "observed.npz", xyz=points, rgb=saved["rgb"])
        observed = frame.canonical(points)
        context_ids = np.random.default_rng(200).choice(len(points), 128, replace=len(points) < 128)
        selection = read_json(BASE / name / "selection.json")
        proposals = {}
        for seed in SEEDS:
            box = np.asarray(selection[str(seed)]["bounds"])
            source = BASE / name / f"seed_{seed}_proposals.npz"
            with np.load(source) as saved:
                original_world = saved["V"]
            voxel = frame.canonical(original_world)
            ncsn, random = matched(np, np.random.default_rng(100+seed), voxel,
                                   refine(np, torch, model, voxel, observed[context_ids]),
                                   points, frame, cameras, masks, box)
            lengths = np.linalg.norm(ncsn-voxel, axis=1)
            error = np.max(np.abs(lengths - np.linalg.norm(random-voxel, axis=1)))
            if error > 1e-12 or not np.array_equal(lengths > 1e-10,
                                                 np.linalg.norm(random-voxel, axis=1) > 1e-10):
                raise ValueError("Candidate movement lengths or feasible rows differ")
            for candidate in (voxel, ncsn, random):
                if candidate.shape != (COUNT, 3) or not np.isfinite(candidate).all():
                    raise ValueError("Invalid proposal coordinates")
                if pdist(candidate).min() < SPACING - 1e-10:
                    raise ValueError("Candidate spacing failed")
            np.savez_compressed(folder / f"seed_{seed}_proposals.npz", V=original_world,
                                N=frame.world(ncsn), D=frame.world(random))
            proposals[seed] = ((voxel, ncsn, random), int((lengths > 1e-10).sum()), float(error))
        with np.load(BASE / name / "evaluation_reference.npz") as target:
            ref = frame.canonical(target["xyz"])
            for seed, (groups, moved, error) in proposals.items():
                for arm, xyz in zip(ARMS, (np.empty((0, 3)), *groups), strict=True):
                    rows.append({"object": name, "seed": seed, "arm": arm, "added": len(xyz),
                                 "matched_moved": moved, "length_max_error": error,
                                 **metrics(np, ref, observed, xyz, target["unseen"])})
        print("scored", name, [row[1] for row in proposals.values()], flush=True)
    write_table(output / "per_seed.csv", rows)
    write_json(output / "config.json", {"validation": chosen, "checkpoint": file_record(CHECKPOINT),
                                       "source": file_record(BASE / "config.json"), "seeds": list(SEEDS),
                                       "runner": file_record(Path(__file__).resolve())})
    write_json(output / "results.json", {"geometry_gate": {"run_all_comparisons": True}})


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("cpu", "prepare", "gpu"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    np = renderer.configure_local_dependencies()
    import torch
    from scene.dataset_readers import readColmapSceneInfo

    torch.set_num_threads(1)
    out = args.output.resolve()
    if args.phase == "cpu":
        cpu(np, torch, out)
        return
    reader = partial(readColmapSceneInfo, llffhold=0)
    runner = file_record(Path(__file__).resolve())
    with patch.object(renderer, "ARMS", ARMS):
        if args.phase == "prepare":
            if args.source is None:
                parser.error("prepare requires --source")
            out.mkdir(parents=True, exist_ok=False)
            renderer.prepare(np, args.source.resolve(), out, reader)
            config = read_json(out / "config.json")
            config.update(arms=list(ARMS), runner=runner)
            write_json(out / "config.json", config)
        else:
            if not torch.cuda.is_available():
                parser.error("Run GPU phase in the user CUDA terminal")
            config = read_json(out / "config.json")
            if config["runner"] != runner or config["arms"] != list(ARMS):
                raise ValueError("Runner or comparison groups changed after preparation")
            renderer.gpu(np, torch, out, reader)


if __name__ == "__main__":
    main()
