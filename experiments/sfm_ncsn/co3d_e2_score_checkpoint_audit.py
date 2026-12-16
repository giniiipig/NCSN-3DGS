"""Audit frozen E checkpoints on Train/Validation without training or changing sampling."""

from argparse import ArgumentParser
import csv
import json
from pathlib import Path
import traceback
from time import perf_counter

import co3d_e2_eval as ev
import co3d_e2_score_domain as domain
from co3d_e2_score_domain import base, np, torch
from co3d_e2_data import cameras_from_arrays, encode_input, frame_from_arrays
from co3d_shape_prior_pilot import geometric_support
from ncsn.conditional_points import SIGMAS, langevin_step, score_from_noise
from scipy.spatial import cKDTree
import torch.nn.functional as F

ROOT = base.ROOT
RUN = domain.OUT.with_name("score_checkpoint_audit")
DOMAIN = RUN.parent / "score_domain_e"
STEPS = (1200, 2400, 3600, 4800, 6000)
GENERATION_SEEDS = tuple(domain.base.PROTOCOL["evaluation_seeds"])
QUERY_SEEDS = (0, 1, 2)
SPLITS = ("train", "validation")
DEVICE = "cuda"


def manifest_inputs():
    manifest_path = base.OUT / "manifest.json"
    manifest_ref = base.file_record(manifest_path)
    manifest = base.read(manifest_path)
    entries = {split: [row for row in manifest["objects"] if row["split"] == split]
               for split in SPLITS}
    if len(entries["train"]) != 95 or len(entries["validation"]) != 10:
        raise ValueError("Expected the locked 95 Train / 10 Validation split")
    e_config = base.read(DOMAIN / "config.json")
    if (base.read(DOMAIN / "completion.json")["status"] != "complete"
            or e_config["manifest"] != manifest_ref
            or e_config["protocol"] != base.PROTOCOL
            or e_config["arm"] != "E"):
        raise ValueError("The completed E checkpoint run does not match the locked protocol")
    records = {}
    for step in STEPS:
        path = DOMAIN / "E" / f"step_{step}.pth"
        record = base.file_record(path)
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state.get("step") != step or state.get("arm") != "E" or "model" not in state:
            raise ValueError(f"Unexpected checkpoint metadata: {path}")
        records[step] = record
    loss_path = DOMAIN / "E" / "loss.csv"
    restriction_path = DOMAIN / "E" / "restriction.csv"
    for path in (loss_path, restriction_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    return manifest_ref, entries, e_config, records, loss_path, restriction_path


def check_inputs():
    manifest_ref, entries, _, records, loss_path, restriction_path = manifest_inputs()
    print(json.dumps({
        "status": "inputs_valid",
        "manifest_sha256": manifest_ref["sha256"],
        "train_objects": len(entries["train"]),
        "validation_objects": len(entries["validation"]),
        "checkpoint_steps": list(records),
        "checkpoint_sha256": {str(k): v["sha256"] for k, v in records.items()},
        "loss_rows": sum(1 for _ in loss_path.open()) - 1,
        "restriction_rows": sum(1 for _ in restriction_path.open()) - 1,
        "cuda_available": torch.cuda.is_available(),
    }, indent=2))


def load_scene(entry):
    with np.load(base.checked(entry["observation"])) as saved:
        scene = dict(saved)
    np.testing.assert_array_equal(scene["views"], entry["views"])
    return scene


def load_model(record, step, device):
    state = torch.load(base.checked(record), map_location="cpu", weights_only=True)
    model = base.ConditionalPointScore(conditional=True).to(device).eval()
    model.load_state_dict(state["model"])
    if state["step"] != step or state["arm"] != "E":
        raise ValueError(f"Checkpoint changed while loading step {step}")
    return model


@torch.inference_mode()
def generate_levels(model, condition, seed, device):
    """Replay the repository sampler exactly and retain each sigma endpoint."""
    rng = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((1, base.K, 3), device=device, generator=rng) * SIGMAS[0]
    initial = x.clone()
    context = model.encode(condition)
    levels = []
    for width in SIGMAS:
        sigma = x.new_full((1,), width)
        before = x
        for _ in range(domain.STEPS_PER_LEVEL):
            z = torch.randn(x.shape, device=device, generator=rng)
            x = langevin_step(x, model.predict(x, sigma, context), sigma, z)
        if not torch.isfinite(x).all():
            raise FloatingPointError(f"Nonfinite generation at sigma={width}")
        levels.append(x[0].cpu().numpy().copy())
        print(f"    sigma={width:.6g} rms_move={float((x-before).square().mean().sqrt()):.6g}", end="\r")
    print("", flush=True)
    return initial[0].cpu().numpy(), np.stack(levels).astype(np.float32)


def filter_one_draw(scene, points):
    known = scene["xyz"]
    frame = frame_from_arrays(scene)
    cameras = cameras_from_arrays(scene)
    tree = cKDTree(known)

    def supported(xyz):
        return geometric_support(np, frame.world(xyz), scene["world"], cameras,
                                 scene["masks"], frame.scale)

    kept = []
    reasons = ev.select_batch(points, tree, kept, supported)
    return np.asarray(kept, dtype=np.float32).reshape(-1, 3), reasons


def freeze_generation(out, entries, records, device):
    proposals = []
    for step, record in records.items():
        model = load_model(record, step, device)
        folder = out / "proposals" / f"step_{step}"
        folder.mkdir(parents=True)
        for split in SPLITS:
            for entry in entries[split]:
                name = entry["object"]
                scene = load_scene(entry)
                condition = ev.batch_condition([encode_input(scene)], device)
                for seed in GENERATION_SEEDS:
                    sampler_seed = ev.draw_seed(name, "anchor", seed, 0)
                    initial, trajectory = generate_levels(model, condition, sampler_seed, device)
                    raw = trajectory[-1]
                    filtered, reasons = filter_one_draw(scene, raw)
                    path = folder / f"{name}_seed_{seed}.npz"
                    np.savez_compressed(path, initial=initial, trajectory=trajectory,
                                        raw=raw, filtered=filtered)
                    proposals.append(dict(split=split, object=name, seed=seed,
                        sampler_seed=sampler_seed, step=step, accepted=len(filtered),
                        filter_reasons=reasons, proposal=base.file_record(path)))
            print(f"Checkpoint {step}: froze {split} proposals", flush=True)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    base.write_json(out / "frozen_proposals.json", proposals)
    return proposals


def loss_windows(path):
    by_step = {}
    with path.open() as stream:
        for row in csv.DictReader(stream):
            by_step[int(row["step"])] = float(row["loss"])
    result = []
    for step in STEPS:
        row = {"step": step}
        for window in (100, 500):
            values = [by_step[k] for k in range(step-window+1, step+1) if k in by_step]
            row[f"loss_mean_last_{window}"] = float(np.mean(values)) if values else None
        result.append(row)
    return result


def validate_output_counts(out, entries):
    proposal_count = len(STEPS) * sum(len(entries[s]) for s in SPLITS) * len(GENERATION_SEEDS)
    object_checkpoint_count = len(STEPS) * sum(len(entries[s]) for s in SPLITS)
    expected = {
        "generation_per_object.csv": proposal_count * 2,
        "generation_summary.csv": len(STEPS) * len(SPLITS) * 2,
        "ald_trajectories.csv": proposal_count * len(SIGMAS),
        "score_diagnostics.csv": (proposal_count * len(SIGMAS)
                                  + object_checkpoint_count * len(SIGMAS) * len(QUERY_SEEDS)),
        "score_summary.csv": len(STEPS) * len(SPLITS) * len(SIGMAS) * 2,
        "loss_windows.csv": len(STEPS),
    }
    actual = {}
    for filename, count in expected.items():
        with (out / filename).open() as stream:
            actual[filename] = sum(1 for _ in csv.DictReader(stream))
        if actual[filename] != count:
            raise ValueError(f"Unexpected {filename} row count: {actual[filename]} != {count}")
    return actual


@torch.inference_mode()
def evaluate_frozen(out, entries, proposals, records, device):
    indexed = {(r["step"], r["object"], r["seed"]): r for r in proposals}
    gen_rows, path_rows, score_rows = [], [], []
    for step, record in records.items():
        model = load_model(record, step, device)
        for split in SPLITS:
            for entry in entries[split]:
                name = entry["object"]
                scene = load_scene(entry)
                condition_np = encode_input(scene)
                condition = ev.batch_condition([condition_np], device)
                context = model.encode(condition)
                with np.load(base.checked(entry["target"])) as saved:
                    pool = saved["target"]
                known_tree = cKDTree(scene["xyz"])
                seen_distance = known_tree.query(pool)[0]
                deficit = seen_distance >= ev.DEFICIT
                tree = cKDTree(pool)
                queries = {query_seed: [] for query_seed in QUERY_SEEDS}
                for query_seed in QUERY_SEEDS:
                    probe = torch.Generator().manual_seed(
                        ev.draw_seed(name, "score_checkpoint_audit", query_seed, 0))
                    for sigma in SIGMAS:
                        clean, eps = base.noisy_sample(pool, probe, device)
                        queries[query_seed].append((clean + sigma * eps).cpu().numpy())
                for seed in GENERATION_SEEDS:
                    proposal_record = indexed[step, name, seed]
                    with np.load(base.checked(proposal_record["proposal"])) as saved:
                        trajectory = saved["trajectory"]
                        raw, filtered = saved["raw"], saved["filtered"]
                    for source, points in (("raw", raw), ("filtered", filtered)):
                        metrics = ev.geometry(scene["xyz"], pool, points)
                        gen_rows.append(dict(split=split, object=name, seed=seed,
                            step=step, source=source, candidates=len(points),
                            filter_retention=(len(filtered)/len(raw)), **metrics))
                    for level, sigma in enumerate(SIGMAS):
                        ref_dist = tree.query(trajectory[level])[0]
                        deficit_dist = cKDTree(trajectory[level]).query(pool[deficit])[0]
                        path_rows.append(dict(split=split, object=name, seed=seed,
                            step=step, level=level, sigma=sigma,
                            target_distance_mean=float(ref_dist.mean()),
                            target_distance_median=float(np.median(ref_dist)),
                            target_distance_p90=float(np.quantile(ref_dist, .90)),
                            deficit_recall=float((deficit_dist <= ev.THRESHOLD).mean())))
                    for level, sigma in enumerate(SIGMAS):
                        sigma_tensor = torch.tensor([sigma], device=device)
                        generated = torch.as_tensor(trajectory[level], dtype=torch.float32,
                                                    device=device).unsqueeze(0)
                        generated_truth = base.oracle_score(generated, sigma, torch.as_tensor(pool, device=device))
                        generated_score = score_from_noise(model.predict(generated, sigma_tensor, context), sigma_tensor)
                        score_rows.append(dict(split=split, object=name, seed=seed,
                                step=step, level=level, sigma=sigma, coordinate_source="generated",
                                score_mse=float((generated_score-generated_truth).square().mean()),
                                cosine=float(F.cosine_similarity(generated_score, generated_truth, dim=-1).mean()),
                                score_norm=float(generated_score.norm(dim=-1).mean()),
                                oracle_score_norm=float(generated_truth.norm(dim=-1).mean()),
                                norm_ratio=float(generated_score.norm(dim=-1).mean()/generated_truth.norm(dim=-1).mean().clamp_min(1e-12))))
                for level, sigma in enumerate(SIGMAS):
                    sigma_tensor = torch.tensor([sigma], device=device)
                    for query_seed in QUERY_SEEDS:
                        xyz = torch.as_tensor(queries[query_seed][level], dtype=torch.float32,
                                              device=device).unsqueeze(0)
                        truth = base.oracle_score(xyz, sigma, torch.as_tensor(pool, device=device))
                        score = score_from_noise(model.predict(xyz, sigma_tensor, context), sigma_tensor)
                        score_rows.append(dict(split=split, object=name, seed=query_seed,
                            step=step, level=level, sigma=sigma, coordinate_source="noisy_target",
                            score_mse=float((score-truth).square().mean()),
                            cosine=float(F.cosine_similarity(score, truth, dim=-1).mean()),
                            score_norm=float(score.norm(dim=-1).mean()),
                            oracle_score_norm=float(truth.norm(dim=-1).mean()),
                            norm_ratio=float(score.norm(dim=-1).mean()/truth.norm(dim=-1).mean().clamp_min(1e-12))))
            print(f"Checkpoint {step}: reference scoring complete for {split}", flush=True)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    ev.csv_rows(out / "generation_per_object.csv", gen_rows)
    ev.csv_rows(out / "ald_trajectories.csv", path_rows)
    ev.csv_rows(out / "score_diagnostics.csv", score_rows)
    ev.csv_rows(out / "loss_windows.csv", loss_windows(DOMAIN / "E" / "loss.csv"))
    summary = []
    for step in STEPS:
        for split in SPLITS:
            for source in ("raw", "filtered"):
                q = [r for r in gen_rows if r["step"] == step and r["split"] == split and r["source"] == source]
                if not q:
                    continue
                fields = ("candidates", "filter_retention", "generated_precision", "deficit_recall",
                          "coverage_gain", "f_score", "chamfer_l1", "generated_to_ref_mean")
                summary.append(dict(step=step, split=split, source=source,
                    objects=len({r["object"] for r in q}), draws=len(q), **{
                    field: float(np.mean([float(r[field]) for r in q if r.get(field) not in (None, "")]))
                    if any(r.get(field) not in (None, "") for r in q) else None for field in fields}))
    ev.csv_rows(out / "generation_summary.csv", summary)
    score_groups = {}
    for row in score_rows:
        key = (row["split"], row["step"], row["level"], row["sigma"], row["coordinate_source"])
        score_groups.setdefault(key, {}).setdefault(row["object"], []).append(row)
    score_summary = []
    for (split, step, level, sigma, source), objects in sorted(score_groups.items()):
        object_rows = []
        for rows in objects.values():
            object_rows.append({field: float(np.mean([float(r[field]) for r in rows]))
                                for field in ("score_mse", "cosine", "score_norm", "oracle_score_norm", "norm_ratio")})
        score_summary.append(dict(split=split, step=step, level=level, sigma=sigma,
            coordinate_source=source, objects=len(object_rows), **{
                field: float(np.mean([r[field] for r in object_rows]))
                for field in ("score_mse", "cosine", "score_norm", "oracle_score_norm", "norm_ratio")}))
    ev.csv_rows(out / "score_summary.csv", score_summary)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RUN)
    parser.add_argument("--check-inputs", action="store_true",
                        help="Verify frozen checkpoints and split before GPU evaluation")
    parser.add_argument("--score-frozen", action="store_true",
                        help="Recompute DSM and geometry from already frozen proposals without resampling")
    args = parser.parse_args()
    manifest_ref, entries, e_config, records, loss_path, restriction_path = manifest_inputs()
    if args.check_inputs:
        check_inputs()
        return
    if not torch.cuda.is_available():
        parser.error("Run the checkpoint evaluation in the user CUDA terminal")
    if args.score_frozen:
        out = args.output.resolve()
        if out == ROOT / "runs" or not out.is_relative_to(ROOT / "runs") or not out.is_dir():
            parser.error("--score-frozen requires an existing dedicated output directory below runs/")
        if base.read(out / "completion.json").get("status") != "complete":
            parser.error("The original frozen-proposal run must be complete")
        config = base.read(out / "config.json")
        if config["manifest"] != manifest_ref or config["checkpoints"] != {
                str(k): v for k, v in records.items()}:
            parser.error("Frozen proposal provenance differs from current manifest/checkpoints")
        proposals = base.read(out / "frozen_proposals.json")
        expected = len(STEPS) * sum(len(entries[s]) for s in SPLITS) * len(GENERATION_SEEDS)
        if len(proposals) != expected:
            parser.error(f"Expected {expected} frozen proposals, found {len(proposals)}")
        for row in proposals:
            base.checked(row["proposal"])
        torch.set_num_threads(1)
        try:
            evaluate_frozen(out, entries, proposals, records, DEVICE)
            output_rows = validate_output_counts(out, entries)
        except BaseException:
            (out / "score_repair_failure.log").write_text(traceback.format_exc())
            raise
        repaired = {name: base.file_record(out / name) for name in (
            "score_diagnostics.csv", "score_summary.csv", "generation_per_object.csv",
            "generation_summary.csv", "ald_trajectories.csv", "loss_windows.csv")}
        base.write_json(out / "score_repair.json", dict(status="complete",
            runner=base.file_record(Path(__file__).resolve()),
            source_proposals=base.file_record(out / "frozen_proposals.json"),
            output_rows=output_rows, artifacts=repaired,
            note="Re-scored existing frozen proposals; no sampling or training was repeated."))
        print(f"Frozen proposal scoring repaired: {out}", flush=True)
        return
    out = args.output.resolve()
    if out == ROOT / "runs" or not out.is_relative_to(ROOT / "runs"):
        parser.error("Choose a dedicated output directory below runs/")
    if out.exists():
        parser.error("Output path already exists; use a fresh --output to preserve prior results")
    out.mkdir(parents=True)
    torch.set_num_threads(1)
    config = dict(manifest=manifest_ref, source_run=base.file_record(DOMAIN / "config.json"),
                  source_completion=base.file_record(DOMAIN / "completion.json"),
                  checkpoints={str(k): v for k, v in records.items()},
                  loss_source=base.file_record(loss_path), restriction_source=base.file_record(restriction_path),
                  runner=base.file_record(Path(__file__).resolve()), split_counts={k: len(v) for k,v in entries.items()},
                  generation_seeds=list(GENERATION_SEEDS), query_seeds=list(QUERY_SEEDS), sigmas=list(SIGMAS),
                  steps_per_level=domain.STEPS_PER_LEVEL, filter="single generated 128-point draw through locked input-only E2 filter",
                  reference_use="after every checkpoint proposal is frozen",
                  gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__), cuda=torch.version.cuda)
    base.write_json(out / "config.json", config)
    start = perf_counter()
    stage = "freeze generation"
    status = "failed"
    try:
        proposals = freeze_generation(out, entries, records, DEVICE)
        base.write_json(out / "frozen_proposals.json", proposals)
        stage = "post-freeze score and geometry evaluation"
        evaluate_frozen(out, entries, proposals, records, DEVICE)
        output_rows = validate_output_counts(out, entries)
        status = "complete"
    except BaseException:
        (out / "failure.log").write_text(traceback.format_exc())
        raise
    finally:
        base.write_json(out / "completion.json", dict(status=status, stage=stage,
                         seconds=perf_counter()-start,
                         proposals=len(list((out / "proposals").glob("step_*/*.npz")))))
    print(f"Complete: {out}", flush=True)


if __name__ == "__main__":
    main()
