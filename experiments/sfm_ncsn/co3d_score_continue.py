"""Reconstruct the Toybus training state and compare longer conditional score fits."""

from argparse import ArgumentParser
from contextlib import contextmanager
from functools import partial
import json
from pathlib import Path
from statistics import mean
from time import perf_counter
from unittest.mock import patch

import co3d_shape_prior_render as renderer
from co3d_shape_prior_pilot import SEEDS, SPACING, THRESHOLD, load_mask, load_object, metrics
from co3d_shape_prior_score import SIGMAS, data_frame, matched, refine, score_model, source_arrays
from co3d_toybus import OUTPUT as TRANSFER
from co3d_voxel_direction import BASE, CHECKPOINT
from final_validation import ROOT, environment, file_record, write_json
from final_validation_report import write_table

STEPS = (1200, 3000, 6000, 12000)
E1 = ROOT / "runs/co3dv2_toybus_followup_123"
ARMS = ("A", "V", "N", "L", "D")


def read_json(path):
    return json.loads(path.read_text())


def records(np):
    prior = read_json(BASE / "config.json")
    split = read_json(TRANSFER / "config.json")["objects"]
    dev = {}
    for metadata in split["validation"]:
        name = metadata["instance"]
        rec = prior["validation"][name]
        if rec["status"] != "selected":
            continue
        frame = data_frame(np, rec)
        with np.load(BASE / name / "observed.npz") as saved:
            world = saved["xyz"]
        local = frame.canonical(world)
        ids = np.random.default_rng(200).choice(len(local), 128, replace=len(local) < 128)
        with np.load(BASE / name / "evaluation_reference.npz") as saved:
            ref = frame.canonical(saved["xyz"])
            unseen = saved["unseen"]
        dev[name] = (metadata, rec, frame, world, local[ids].astype(np.float32), ref, unseen)
    reserved = {row["instance"] for row in split["test"]}
    train = {row["instance"] for row in split["train"]}
    if len(dev) != 3 or set(dev) & (reserved | train):
        raise ValueError("Development, source, or reserved evaluation split is invalid")
    return prior, split, dev


def fixed_noise(np, torch, cloud, seed, size):
    rng = np.random.default_rng(seed)
    xyz = torch.as_tensor(cloud[rng.integers(len(cloud), size=(size//512, 512))], dtype=torch.float32)
    eps = torch.as_tensor(rng.normal(size=xyz.shape), dtype=torch.float32)
    return xyz, eps


def noise_mse(torch, model, xyz, eps, level, partial):
    sigma = torch.full((*xyz.shape[:2], 1), level)
    context = torch.as_tensor(partial).expand(len(xyz), -1, -1)
    return float((model(xyz + sigma * eps, sigma, context) - eps).square().mean())


def fit(np, torch, out):
    out.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    prior, split, dev = records(np)
    obs_np, clean_np = source_arrays(np, prior, split)
    if obs_np.shape != (15, 128, 3) or clean_np.shape != (15, 4096, 3):
        raise ValueError("Rebuilt training tensors differ in size")
    torch.manual_seed(0)
    model = score_model(torch)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    rng = torch.Generator().manual_seed(3)
    obs, clean = map(torch.from_numpy, (obs_np, clean_np))
    levels = torch.tensor(SIGMAS)
    old = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    original = read_json(CHECKPOINT.parent / "results.json")
    original_trace = {r["step"]: r["train_dsm"] for r in original["train_dsm"]}
    train_panels = [(xyz, eps, context) for cloud, context in zip(clean_np, obs_np, strict=True)
                    for xyz, eps in [fixed_noise(np, torch, cloud, 520, 2048)]]
    dev_panels = [(xyz, eps, values[4]) for values in dev.values()
                  for xyz, eps in [fixed_noise(np, torch, values[5], 519, 8192)]]
    curves, losses, replay_losses = [], [], []
    for step in range(1, STEPS[-1]+1):
        ids = torch.randint(len(clean), (6,), generator=rng)
        idx = torch.randint(clean.shape[1], (6, 128), generator=rng)
        target = clean[ids[:, None], idx]
        sigma = levels[torch.randint(len(levels), (6, 128, 1), generator=rng)]
        noise = torch.randn(target.shape, generator=rng)
        loss = (model(target + sigma * noise, sigma, obs[ids]) - noise).square().sum(-1).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss at step {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        if step in original_trace:
            replay_losses.append(abs(loss.item() - original_trace[step]))
        if step == STEPS[0]:
            delta = max(float((v-old[k]).abs().max()) for k, v in model.state_dict().items())
            write_json(out / "replay.json", {"max_weight_abs_difference": delta,
                       "max_logged_loss_abs_difference": max(replay_losses),
                       "archived_keys": list(old), "optimizer": "Adam reconstructed by replay",
                       "rng": "Original seed and draw order replayed", "scheduler": None})
            if delta != 0 or max(replay_losses) != 0:
                raise ValueError("Replay did not exactly reproduce the archived state")
            model.load_state_dict(old)
            print("Verified exact archived 1200-step replay; continuing with reconstructed Adam and RNG", flush=True)
        if step % 300 == 0:
            with torch.inference_mode():
                row = {"step": step, "batch_dsm_300_mean": mean(losses),
                       "fixed_train_mse": mean(noise_mse(torch, model, x, e, s, c)
                                               for x, e, c in train_panels for s in SIGMAS),
                       "fixed_development_mse": mean(noise_mse(torch, model, x, e, s, c)
                                                     for x, e, c in dev_panels for s in SIGMAS)}
            curves.append(row)
            losses.clear()
        if step in STEPS:
            torch.save({"step": step, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "batch_rng": rng.get_state(), "torch_rng": torch.get_rng_state(), "scheduler": None},
                       out / f"step_{step}.pth")
            write_table(out / "loss_curve.csv", curves)
            print("saved", curves[-1], flush=True)
    write_json(out / "training.json", {"wall_seconds": perf_counter()-started,
               "environment": environment(np, torch), "original": file_record(CHECKPOINT),
               "source_sequences": [r["instance"] for r in split["train"]
                                    if prior["source"][r["instance"]]["status"] == "selected"],
               "sigmas": SIGMAS, "lr": .001, "shape": list(clean_np.shape), "steps": STEPS,
               "checkpoint_files": {str(step): file_record(out / f"step_{step}.pth") for step in STEPS}})


def suppress_context(module, inputs, output):
    return output * 0


def placement_row(np, step, name, seed, label, ref, unseen, observed, base, xyz, max_error):
    from scipy.spatial import cKDTree
    from scipy.spatial.distance import pdist

    lengths = np.linalg.norm(xyz-base, axis=1)
    distances = pdist(xyz)
    nearest = cKDTree(xyz).query(xyz, k=2)[0][:, 1]
    return {"step": step, "object": name, "seed": seed, "condition": label,
            **metrics(np, ref, observed, xyz, unseen),
            "unseen_added_precision": float((cKDTree(ref[unseen]).query(xyz)[0] <= THRESHOLD).mean()),
            "duplicate_point_fraction": float((nearest <= 1e-8).mean()),
            "below_min_spacing_fraction": float((nearest < SPACING-1e-10).mean()),
            "min_pair_distance": float(distances.min()),
            "mean_move": float(lengths.mean()), "median_move": float(np.median(lengths)),
            "p95_move": float(np.quantile(lengths, .95)), "max_move": float(lengths.max()),
            "moved_fraction": float((lengths > 1e-10).mean()), "matched_length_error": max_error}


def choose_checkpoint(rows, noise_rows):
    fields = ("unseen_recall", "added_precision", "unseen_added_precision", "mean_move")
    results = {}
    for step in STEPS:
        groups = {}
        for group in ("correct", "wrong", "removed", "random", "voxel"):
            selected = [r for r in rows if r["step"] == step and r["condition"] == group]
            groups[group] = {key: mean(r[key] for r in selected) for key in fields}
        correct = groups["correct"]
        results[step] = {"placement": groups,
                         "selection_scores": {
                             "coverage": correct["unseen_recall"],
                             "unseen_precision": correct["unseen_added_precision"],
                             "condition_coverage_gain": correct["unseen_recall"] - max(
                                 groups[g]["unseen_recall"] for g in ("wrong", "removed")),
                             "condition_precision_gain": correct["unseen_added_precision"] - max(
                                 groups[g]["unseen_added_precision"] for g in ("wrong", "removed")),
                         }}
        results[step]["noise_relative_mse"] = {
            region: {str(s): {g: mean(r["normalized_mse"] for r in noise_rows
                                    if r["step"] == step and r["region"] == region and r["sigma"] == s
                                    and r["condition"] == g) for g in ("correct", "wrong", "removed")}
                     for s in SIGMAS}
            for region in ("all", "unseen")}
    candidates = STEPS[1:]
    for step in candidates:
        scores = results[step]["selection_scores"]
        results[step]["rank_sum"] = sum(1 + sum(
            results[other]["selection_scores"][key] > value for other in candidates)
            for key, value in scores.items())
    selected = min(candidates, key=lambda step: (results[step]["rank_sum"], step))
    return selected, results


def evaluate(np, torch, out):
    out.mkdir(parents=True, exist_ok=False)
    prior, _, dev = records(np)
    fit_dir = out.parent / "cpu"
    rows, losses = [], []
    for name, values in dev.items():
        metadata, rec, frame, world, context, ref, unseen = values
        observed = frame.canonical(world)
        data, _, cams = load_object(metadata)
        masks = [load_mask(data / "masks" / view) for view in rec["input"]]
        cameras = [cams[view] for view in rec["input"]]
        selection = read_json(BASE / name / "selection.json")
        dest = out / name
        dest.mkdir()
        contexts = [("correct", name, context), ("removed", name, context)]
        contexts.extend(("wrong", donor, sample[4]) for donor, sample in dev.items() if donor != name)
        noise_rng = np.random.default_rng(519)
        panels = {region: fixed_noise(np, torch, cloud, noise_rng, 8192)
                  for region, cloud in (("all", ref), ("unseen", ref[unseen]))}
        with np.load(BASE / name / "observed.npz") as stored:
            np.savez_compressed(dest / "observed.npz", xyz=stored["xyz"], rgb=stored["rgb"])
        for step in STEPS:
            model = score_model(torch).eval()
            checkpoint = torch.load(fit_dir / f"step_{step}.pth", weights_only=True, map_location="cpu")
            model.load_state_dict(checkpoint["model"])
            for region, (xyz, eps) in panels.items():
                zero = float(eps.square().mean())
                for sigma in SIGMAS:
                    losses.append({"step": step, "object": name, "region": region, "sigma": sigma,
                                   "condition": "zero_noise", "donor": "", "mse": zero,
                                   "zero_mse": zero, "normalized_mse": 1.})
                    for label, donor, partial_np in contexts:
                        with torch.inference_mode(), context_mask(model, label):
                            mse = noise_mse(torch, model, xyz, eps, sigma, partial_np)
                        losses.append({"step": step, "object": name, "region": region, "sigma": sigma,
                                       "condition": label, "donor": donor, "mse": mse,
                                       "zero_mse": zero, "normalized_mse": mse/zero})
            for seed in SEEDS:
                box = np.asarray(selection[str(seed)]["bounds"])
                with np.load(E1 / "E1_cpu" / name / f"seed_{seed}_proposals.npz") as old:
                    base_world, old_world = old["V"], old["N"]
                base = frame.canonical(base_world)
                rows.append(dict(placement_row(np, step, name, seed, "voxel", ref, unseen, observed,
                                               base, base, 0.), donor=""))
                for label, donor, partial_np in contexts:
                    with context_mask(model, label):
                        moved = refine(np, torch, model, base, partial_np)
                    corrected, random = matched(np, np.random.default_rng(100+seed), base, moved,
                                                world, frame, cameras, masks, box)
                    err = float(np.max(np.abs(np.linalg.norm(corrected-base, axis=1)
                                              - np.linalg.norm(random-base, axis=1))))
                    rows.append(dict(placement_row(np, step, name, seed, label, ref, unseen, observed,
                                                   base, corrected, err), donor=donor))
                    if label == "correct":
                        rows.append(dict(placement_row(np, step, name, seed, "random", ref, unseen,
                                                       observed, base, random, err), donor=""))
                        if step == 1200:
                            np.testing.assert_allclose(frame.world(corrected), old_world, atol=1e-12, rtol=0)
                        np.savez_compressed(dest / f"step_{step}_seed_{seed}.npz",
                                            V=base_world, N=old_world, L=frame.world(corrected),
                                            D=frame.world(random))
        print("evaluated", name, flush=True)
    if any(r["below_min_spacing_fraction"] or r["duplicate_point_fraction"] for r in rows):
        raise ValueError("Duplicate or spacing condition failed")
    if len(rows) != len(STEPS) * len(dev) * len(SEEDS) * 6 or len(losses) != len(STEPS) * len(dev) * 2 * len(SIGMAS) * 5:
        raise ValueError("Missing diagnostic conditions")
    if any(not np.isfinite(r["normalized_mse"]) for r in losses):
        raise ValueError("Nonfinite noise diagnostic")
    write_table(out / "placement.csv", rows)
    write_table(out / "noise_prediction.csv", losses)
    selected, summary = choose_checkpoint(rows, losses)
    write_json(out / "selection.json", {"selected": selected, "by_step": summary,
               "criteria": "ascending rank sum over coverage, unseen precision and correct-minus-best-control gains for both; ties favor fewer steps",
               "checkpoint": file_record(fit_dir / f"step_{selected}.pth")})
    for name in dev:
        for seed in SEEDS:
            with np.load(out / name / f"step_{selected}_seed_{seed}.npz") as coords:
                np.savez_compressed(out / name / f"seed_{seed}_proposals.npz", **dict(coords))
    write_json(out / "config.json", {"validation": {name: r for name, r in prior["validation"].items()
                                                    if name in dev},
               "selection": file_record(out / "selection.json"), "seed_noise": 519,
               "candidate_seeds": SEEDS, "base": file_record(E1 / "E1_cpu/config.json"),
               "code": file_record(Path(__file__).resolve())})
    write_json(out / "results.json", {"geometry_gate": {"authorized_gpu_comparison": True}})
    print("selected", selected, flush=True)


@contextmanager
def context_mask(model, label):
    if label == "removed":
        with model.encoder.register_forward_hook(suppress_context):
            yield
    else:
        yield


def prepare_gpu(np, torch, cpu_source, out, reader):
    out.mkdir(parents=True, exist_ok=False)
    renderer.prepare(np, cpu_source, out, reader)
    cfg = read_json(out / "config.json")
    archive = E1 / "E1_gpu"
    previous = read_json(archive / "config.json")
    for name, record in cfg["objects"].items():
        for field in ("train", "test", "frame_scale"):
            if record[field] != previous["objects"][name][field]:
                raise ValueError(f"Archived fork has different {field} for {name}")
        pointer = read_json(archive / name / "completed.json")
        attempt = ROOT / pointer["attempt"]
        checkpoint, metrics_path = attempt / "common.pth", attempt / "metrics.json"
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if (state["iteration"] != 600 or state["cuda_rng"] is None
                or len(state["camera_order"]) != len(record["train"])
                or set(state["camera_order"]) != set(record["train"])):
            raise ValueError(f"Invalid archived camera or fork state for {name}")
        record["archived_fork"] = {"checkpoint": file_record(checkpoint), "metrics": file_record(metrics_path)}
        old_scene, new_scene = archive / name / "scene", out / name / "scene"
        for path in ("sparse/0/cameras.txt", "sparse/0/images.txt", "sparse/0/points3D.txt",
                     "sparse/0/test.txt", "sparse/0/points3D.ply"):
            if (old_scene/path).read_bytes() != (new_scene/path).read_bytes():
                raise ValueError(f"Scene mismatch {name}: {path}")
        for name_image in (*record["train"], *record["test"]):
            path = Path("images_4") / name_image
            if (old_scene/path).resolve() != (new_scene/path).resolve():
                raise ValueError(f"Image source differs for {name}: {path}")
    cfg.update(arms=list(ARMS), runner=file_record(Path(__file__).resolve()))
    write_json(out / "config.json", cfg)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fit", "evaluate", "prepare", "gpu"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    np = renderer.configure_local_dependencies()
    import cv2
    import torch

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    out = args.output.resolve()
    if args.phase == "fit":
        fit(np, torch, out)
    elif args.phase == "evaluate":
        evaluate(np, torch, out)
    else:
        from scene.dataset_readers import readColmapSceneInfo
        reader = partial(readColmapSceneInfo, llffhold=0)
        with patch.object(renderer, "ARMS", ARMS):
            if args.phase == "prepare":
                if args.source is None:
                    parser.error("prepare requires --source")
                prepare_gpu(np, torch, args.source.resolve(), out, reader)
            else:
                if not torch.cuda.is_available():
                    parser.error("Run the GPU phase in the user CUDA terminal")
                cfg = read_json(out / "config.json")
                if cfg["arms"] != list(ARMS) or cfg["runner"] != file_record(Path(__file__).resolve()):
                    raise ValueError("Runner or arms changed after preparation")
                renderer.gpu(np, torch, out, reader)


if __name__ == "__main__":
    main()
