"""Distill the pointwise 24-view SfM mixture score with the fixed Toybus E2 model."""

from argparse import ArgumentParser
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

from co3d_conditional_generation_e2 import (
    BATCH, DEFAULT, INTERVAL, K, LR, PROTOCOL, STEPS, batch_condition,
)
from co3d_e2_data import (
    anchor_plan, archive_metadata, checked, encode_input, frame_from_arrays,
    materialize, open_parts, read, target_pool,
)
from co3d_e2_basic_distribution import metrics, oracle_score
from co3d_e2_eval import csv_rows
from co3d_toybus import ROOT
from final_validation import file_record, write_json
from ncsn.conditional_points import ConditionalPointScore, SIGMAS, generate
from run_bonsai_teacher_comparison import triangulate_training_images

import cv2
import numpy as np
import torch

OUT = ROOT / "runs/co3dv2_toybus_e2_oracle_score"
ARMS = ("oracle_distill", "dsm")
SMOKE_OBJECT = "104_12348_21852"


def observations(entry):
    with np.load(checked(entry["observation"])) as scene:
        np.testing.assert_array_equal(scene["views"], entry["views"])
        return encode_input(scene), frame_from_arrays(scene), scene["xyz"]


def build_target(entry, views, frames, members, output):
    _, frame, known = observations(entry)
    with TemporaryDirectory(prefix="toybus_24view_") as path:
        stage = Path(path)
        (stage / "images_4").mkdir()
        (stage / "masks").mkdir()
        loaded = [materialize(np, members, frames[v], stage, frames[v]["frame_number"]) for v in views]
        if [r[0] for r in loaded] != views:
            raise ValueError("24-view image mismatch")
        cameras, masks = [r[3] for r in loaded], [r[4] for r in loaded]
        indices = list(range(len(views)))
        xyz, _, tracks, _ = triangulate_training_images(
            np, cv2, views, cameras, data=stage, view_subsets={24: indices})[24]
        good = np.ones(len(xyz), dtype=bool)
        for i, (camera, mask) in enumerate(zip(cameras, masks, strict=True)):
            hit = (tracks[:, (0, 2)] == i).any(axis=1)
            uv, _, inside = camera.project(xyz[hit])
            if not inside.all():
                raise ValueError("24-view track escaped source frame")
            u, v = np.floor(uv).astype(int).T
            good[hit] &= mask[v, u]
    surface = frame.canonical(xyz[good]).astype("f4")
    pool = target_pool(surface, known)
    if not len(pool) or not np.isfinite(pool).all():
        raise ValueError(f"Empty or invalid deficit target: {entry['object']}")
    path = output / f"{entry['object']}.npz"
    with path.with_suffix(".tmp").open("wb") as stream:
        np.savez_compressed(stream, target=pool, sfm24=surface, views=views)
    path.with_suffix(".tmp").replace(path)
    print(f"{entry['object']} {entry['split']}: 24-view {len(surface)}, deficit {len(pool)}", flush=True)
    return {**{k: entry[k] for k in ("object", "split", "views", "observation")},
            "views24": views, "target_count": len(pool), "target": file_record(path)}


def prepare(out, *, smoke):
    source = DEFAULT / "data_manifest.json"
    splits = read(source)["splits"]
    plan, _ = anchor_plan()
    entries = [e for split in ("train", "validation") for e in splits[split]
               if not smoke or e["object"] == SMOKE_OBJECT]
    counts = {s: sum(e["split"] == s for e in entries) for s in ("train", "validation")}
    if counts != ({"train": 1, "validation": 0} if smoke else {"train": 95, "validation": 10}):
        raise ValueError(f"Unexpected split: {counts}")
    out.mkdir(parents=True, exist_ok=True)
    identity = {"input": file_record(source), "runner": file_record(Path(__file__).resolve()),
                "model": file_record(ROOT / "ncsn/conditional_points.py"), "protocol": PROTOCOL,
                "smoke": smoke}
    signature = out / "protocol.json"
    if signature.exists() and read(signature) != identity:
        raise ValueError("Prepared input or protocol changed. Use a separate output.")
    write_json(signature, identity)
    rows = []
    with ExitStack() as stack:
        members = open_parts(stack)
        frames = archive_metadata(members, {e["object"] for e in entries})
        for entry in entries:
            name = entry["object"]
            source_plan = plan[name]
            views = source_plan["source"]["views"]["24"]
            if (source_plan["split"] != entry["split"] or len(set(views)) != 24
                    or entry["views"] != source_plan["views"] or not set(entry["views"]) <= set(views)):
                raise ValueError(f"Archived split or anchor mismatch: {name}")
            receipt = out / f"{name}.json"
            if receipt.exists():
                row = read(receipt)
                checked(row["target"])
            else:
                row = build_target(entry, views, frames[name], members, out)
                write_json(receipt, row)
            rows.append(row)
    write_json(out / "manifest.json", {"identity": identity, "objects": rows})


def datasets(out, split):
    manifest = read(out / "manifest.json")
    for key in ("input", "runner", "model"):
        checked(manifest["identity"][key])
    result = []
    for row in manifest["objects"]:
        if row["split"] == split:
            cond, _, _ = observations(row)
            with np.load(checked(row["target"])) as saved:
                result.append((row["object"], cond, saved["target"]))
    return result


def noisy_sample(pool, rng, device):
    # A short pool can still supply 128 target points from the same empirical law.
    index = (torch.randperm(len(pool), generator=rng)[:K] if len(pool) >= K
             else torch.randint(len(pool), (K,), generator=rng))
    clean = torch.from_numpy(pool[index.numpy()]).to(device)
    eps = torch.randn(clean.shape, generator=rng).to(device)
    return clean, eps


def oracle_noise(y, levels, pools):
    return torch.stack([-s * oracle_score(q, s, torch.as_tensor(pool, device=q.device))
                        for q, s, pool in zip(y, levels, pools, strict=True)])


def checkpoint(out, arm, step):
    return out / arm / f"step_{step}.pth"


def train(out, arm, device, steps, *, smoke=False):
    dataset = datasets(out, "train")
    if len(dataset) != (1 if smoke else 95):
        raise ValueError("Unexpected training object count")
    torch.manual_seed(PROTOCOL["seed"])
    rng = torch.Generator().manual_seed(PROTOCOL["data_noise_seed"])
    model = ConditionalPointScore(conditional=True).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    checkpoint(out, arm, steps).parent.mkdir(exist_ok=False)
    losses = []
    for step in range(1, steps + 1):
        batch = [dataset[i] for i in torch.randint(len(dataset), (BATCH,), generator=rng).tolist()]
        pools = [pool for _, _, pool in batch]
        clean, eps = map(torch.stack, zip(*(noisy_sample(pool, rng, device) for pool in pools)))
        levels = [SIGMAS[i] for i in torch.randint(len(SIGMAS), (BATCH,), generator=rng).tolist()]
        sigma = clean.new_tensor(levels)
        y = clean + sigma[:, None, None] * eps
        target = oracle_noise(y, levels, pools) if arm == "oracle_distill" else eps
        opt_input = batch_condition([item for _, item, _ in batch], device)
        optimizer.zero_grad(set_to_none=True)
        loss = (model(y, sigma, opt_input) - target).square().sum(-1).mean()
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite training loss")
        loss.backward()
        if step == 1:
            grads = [p.grad for p in model.parameters() if p.grad is not None]
            if not all(torch.isfinite(g).all() for g in grads) or not any(torch.any(g != 0) for g in grads):
                raise ValueError("Invalid training gradients")
        optimizer.step()
        losses.append({"step": step, "loss": float(loss.detach())})
        if step == 1 or step % INTERVAL == 0 or step == steps:
            print(f"{arm} step {step}: {losses[-1]['loss']:.6f}", flush=True)
            torch.save({"model": model.state_dict(), "step": step, "arm": arm,
                        "manifest": file_record(out / "manifest.json")}, checkpoint(out, arm, step))
            csv_rows(out / arm / "loss.csv", losses)


class AnalyticOracle:
    def __init__(self, pool, device):
        self.pool = torch.from_numpy(pool).to(device)

    def encode(self, condition):
        return None

    def predict(self, y, sigma, context):
        width = float(sigma[0])
        return -width * oracle_score(y, width, self.pool)


@torch.inference_mode()
def evaluate(out, device, steps, *, smoke=False):
    models = {}
    for arm in ARMS:
        model = ConditionalPointScore(conditional=True).to(device)
        state = torch.load(checkpoint(out, arm, steps), map_location=device, weights_only=True)
        if checked(state["manifest"]) != out / "manifest.json" or state["arm"] != arm or state["step"] != steps:
            raise ValueError("Checkpoint provenance mismatch")
        model.load_state_dict(state["model"])
        models[arm] = model.eval()
    score_rows, cloud_rows = [], []
    for split in (("train",) if smoke else ("train", "validation")):
        for name, item, pool in datasets(out, split):
            condition = batch_condition([item], device)
            rng = torch.Generator().manual_seed(17)
            comparator = AnalyticOracle(pool, device)
            for level in SIGMAS:
                clean, eps = noisy_sample(pool, rng, device)
                sigma = clean.new_tensor([level])
                y = (clean + level * eps)[None]
                truth = oracle_score(y, level, comparator.pool)
                norm = truth.norm(dim=-1)
                for arm, model in models.items():
                    predicted = -model(y, sigma, condition) / level
                    cosine = torch.nn.functional.cosine_similarity(predicted, truth, dim=-1)
                    score_rows.append({"split": split, "object": name, "arm": arm, "sigma": level,
                                       "score_mse": float((predicted-truth).square().mean()),
                                       "cosine": float(cosine.mean()),
                                       "norm_ratio": float(predicted.norm(dim=-1).mean()/norm.mean().clamp_min(1e-12))})
            if smoke or split == "validation":
                for seed in ((0,) if smoke else PROTOCOL["evaluation_seeds"]):
                    initial = None
                    for arm, model in {**models, "analytic_oracle": comparator}.items():
                        x, x0, _ = generate(model, condition, seed=seed, device=device)
                        if initial is not None:
                            torch.testing.assert_close(x0, initial, atol=0, rtol=0)
                        initial = x0
                        points = x[0].cpu().numpy()
                        if len(np.unique(points, axis=0)) != K:
                            raise ValueError("Collapsed or duplicate generation")
                        cloud_rows.append({"split": split, "object": name, "arm": arm,
                                           "seed": seed, **metrics(points, pool)})
                        np.save(out / f"{name}_{arm}_seed{seed}.npy", points)
    csv_rows(out / "score.csv", score_rows)
    csv_rows(out / "geometry.csv", cloud_rows)
    groups = {(r["split"], r["arm"], r["sigma"]) for r in score_rows}
    score_summary = []
    for split, arm, sigma in sorted(groups, key=lambda g: (g[0],g[1],-g[2])):
        rows = [r for r in score_rows if (r["split"],r["arm"],r["sigma"]) == (split,arm,sigma)]
        score_summary.append({"split": split, "arm": arm, "sigma": sigma, "objects": len(rows),
                              **{k: float(np.mean([r[k] for r in rows]))
                                 for k in ("score_mse","cosine","norm_ratio")}})
    csv_rows(out / "score_summary.csv", score_summary)
    write_json(out / "completion.json", {"status": "complete", "score_rows": len(score_rows),
                                         "geometry_rows": len(cloud_rows), "e3_gate": "not evaluated"})


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("smoke", "prepare", "train", "evaluate"))
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--arm", choices=ARMS)
    args = parser.parse_args()
    out = args.output.resolve()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    if args.phase == "smoke":
        out = out / "cpu_smoke"
        q = torch.tensor([[1., 2., 3.]], dtype=torch.float64)
        for sigma in SIGMAS:
            torch.testing.assert_close(oracle_score(q, sigma, torch.zeros_like(q)), -q / sigma**2)
        prepare(out, smoke=True)
        for arm in ARMS:
            train(out, arm, "cpu", 8, smoke=True)
        evaluate(out, "cpu", 8, smoke=True)
    elif args.phase == "prepare":
        prepare(out, smoke=False)
    elif args.phase == "train":
        if not args.arm or not torch.cuda.is_available():
            parser.error("train requires --arm and the user CUDA terminal")
        train(out, args.arm, "cuda", STEPS)
    else:
        if not torch.cuda.is_available():
            parser.error("evaluate requires the user CUDA terminal")
        evaluate(out, "cuda", STEPS)


if __name__ == "__main__":
    main()
