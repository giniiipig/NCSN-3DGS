"""Evaluate held-out noise prediction and conditioning of a frozen Toybus score model."""

from argparse import ArgumentParser
import json
from pathlib import Path

import co3d_shape_prior_render as renderer
from co3d_shape_prior_pilot import SEEDS, load_mask, load_object, metrics
from co3d_shape_prior_score import SIGMAS, data_frame, matched, refine, score_model
from co3d_toybus import OUTPUT as TRANSFER
from co3d_voxel_direction import BASE, CHECKPOINT
from final_validation import ROOT, file_record, write_json
from final_validation_report import write_table


def noise_rows(np, torch, model, ref, unseen, contexts, target):
    rng = np.random.default_rng(519)
    for region, cloud in (("all", ref), ("unseen", ref[unseen])):
        coords = torch.as_tensor(cloud[rng.integers(len(cloud), size=(16, 512))], dtype=torch.float32)
        noise = torch.as_tensor(rng.normal(size=coords.shape), dtype=torch.float32)
        for level in SIGMAS:
            sigma = torch.full((*coords.shape[:2], 1), level)
            noisy = coords + sigma * noise
            yield {"object": target, "region": region, "sigma": level, "context": "zero_noise",
                   "noise_mse_per_coordinate": float(noise.square().mean())}
            for name, context in contexts.items():
                partial = torch.from_numpy(context).expand(len(coords), -1, -1)
                with torch.inference_mode():
                    prediction = model(noisy, sigma, partial)
                yield {"object": target, "region": region, "sigma": level, "context": name,
                       "noise_mse_per_coordinate": float((prediction-noise).square().mean())}


def evaluate(np, torch, output):
    manifest = json.loads((BASE / "config.json").read_text())
    records = {name: rec for name, rec in manifest["validation"].items() if rec["status"] == "selected"}
    split = json.loads((TRANSFER / "config.json").read_text())["objects"]
    if set(records) & {item["instance"] for key in ("train", "test") for item in split[key]}:
        raise ValueError("Object split overlap")
    model = score_model(torch).eval()
    model.load_state_dict(torch.load(CHECKPOINT, weights_only=True, map_location="cpu"))
    points, contexts = {}, {}
    for name, rec in records.items():
        with np.load(BASE / name / "observed.npz") as saved:
            points[name] = saved["xyz"]
        cloud = data_frame(np, rec).canonical(points[name])
        selected = np.random.default_rng(200).choice(len(cloud), 128, replace=len(cloud) < 128)
        contexts[name] = cloud[selected].astype(np.float32)

    e1 = ROOT / "runs/co3dv2_toybus_followup_123/E1_cpu"
    placement, noise = [], []
    for metadata in split["validation"]:
        name = metadata["instance"]
        if name not in records:
            continue
        rec = records[name]
        frame = data_frame(np, rec)
        observed = frame.canonical(points[name])
        data, _, camera_map = load_object(metadata)
        cameras = [camera_map[v] for v in rec["input"]]
        masks = [load_mask(data / "masks" / v) for v in rec["input"]]
        selection = json.loads((BASE / name / "selection.json").read_text())
        folder = output / name
        folder.mkdir()
        pending = {}
        for seed in SEEDS:
            with np.load(e1 / name / f"seed_{seed}_proposals.npz") as stored:
                base = frame.canonical(stored["V"])
                proposals = {"voxel": base, "random": frame.canonical(stored["D"])}
                for donor, context in contexts.items():
                    moved = refine(np, torch, model, base, context)
                    proposals[donor], _ = matched(np, np.random.default_rng(100+seed), base, moved,
                                                   points[name], frame, cameras, masks,
                                                   np.asarray(selection[str(seed)]["bounds"]))
                np.testing.assert_allclose(frame.world(proposals[name]), stored["N"], rtol=0, atol=1e-12)
                np.savez_compressed(folder / f"seed_{seed}_proposals.npz",
                                    **{arm: frame.world(xyz) for arm, xyz in proposals.items()})
                pending[seed] = proposals
        with np.load(BASE / name / "evaluation_reference.npz") as target:
            ref, unseen = frame.canonical(target["xyz"]), target["unseen"]
        noise.extend(noise_rows(np, torch, model, ref, unseen, contexts, name))
        for seed, proposals in pending.items():
            for arm, xyz in proposals.items():
                placement.append({"object": name, "seed": seed, "context": arm,
                                  "moved_points": int((np.linalg.norm(xyz-proposals["voxel"], axis=1) > 1e-10).sum()),
                                  **metrics(np, ref, observed, xyz, unseen)})
        print("verified", name, flush=True)
    write_table(output / "placement.csv", placement)
    write_table(output / "noise_prediction.csv", noise)
    write_json(output / "config.json", {"checkpoint": file_record(CHECKPOINT),
                                       "code": file_record(Path(__file__).resolve()),
                                       "reference": file_record(BASE / "config.json"),
                                       "placement": file_record(e1 / "config.json"), "noise_seed": 519,
                                       "noise_coordinates_per_region": 8192, "sigmas": SIGMAS,
                                       "candidate_seeds": list(SEEDS), "objects": sorted(records),
                                       "torch": torch.__version__, "numpy": np.__version__})


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    np = renderer.configure_local_dependencies()
    import torch

    torch.set_num_threads(1)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    evaluate(np, torch, output)


if __name__ == "__main__":
    main()
