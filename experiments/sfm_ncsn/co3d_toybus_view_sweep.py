"""Run the fixed-6-view Toybus evaluation at four checkpoints of three GPU fits."""

from argparse import ArgumentParser
from functools import partial
from pathlib import Path
from statistics import mean
from tempfile import mkdtemp
from time import perf_counter
from unittest.mock import patch

import co3d_shape_prior_render as renderer
import co3d_score_continue as continuation
import co3d_toybus_view_training as nested
from co3d_shape_prior_score import SIGMAS, score_model
from final_validation import ROOT, environment, file_record, write_json
from final_validation_report import read_table, write_table

STEPS = (1200, 2400, 3600, 6000)
SOURCE = ROOT / "runs/co3dv2_toybus_nested_views_1200/data"
OUTPUT = ROOT / "runs/co3dv2_toybus_view_sweep"


def save_checkpoint(torch, path, step, model, optimizer, rng, trace):
    temp = path.with_suffix(".tmp")
    torch.save({"step": step, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "batch_rng": rng.get_state(), "cuda_rng": torch.cuda.get_rng_state(),
                "loss_trace": trace}, temp)
    temp.replace(path)


def load_checkpoint(torch, folder, step):
    checkpoint = torch.load(folder / f"step_{step}.pth", map_location="cpu", weights_only=True)
    if checkpoint["step"] != step:
        raise ValueError("Checkpoint step disagrees with its filename")
    return checkpoint


def fit_one(torch, folder, observed, clean):
    folder.mkdir(exist_ok=True)
    torch.manual_seed(0)
    model = score_model(torch).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    rng = torch.Generator().manual_seed(3)
    observations = torch.from_numpy(observed.copy()).cuda()
    surface = torch.from_numpy(clean).cuda()
    levels = torch.tensor(SIGMAS, device="cuda")
    completed = [step for step in STEPS if (folder / f"step_{step}.pth").is_file()]
    if completed != list(STEPS[:len(completed)]):
        raise ValueError(f"Checkpoint sequence is incomplete in {folder}")
    last, trace = 0, []
    if completed:
        last = completed[-1]
        state = load_checkpoint(torch, folder, last)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        rng.set_state(state["batch_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        trace = state["loss_trace"]
    window = []
    for step in range(last+1, STEPS[-1]+1):
        ids = torch.randint(len(clean), (6,), generator=rng)
        idx = torch.randint(clean.shape[1], (6, 128), generator=rng)
        sigma_ids = torch.randint(len(SIGMAS), (6, 128, 1), generator=rng)
        noise = torch.randn((6, 128, 3), generator=rng).cuda()
        ids, idx, sigma_ids = ids.cuda(), idx.cuda(), sigma_ids.cuda()
        target = surface[ids[:, None], idx]
        sigma = levels[sigma_ids]
        loss = (model(target + sigma * noise, sigma, observations[ids]) - noise).square().sum(-1).mean()
        current = float(loss.detach())
        if not float("-inf") < current < float("inf"):
            raise FloatingPointError(f"Nonfinite DSM loss at step {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        window.append(current)
        if step % 200 == 0:
            trace.append({"step": step, "batch_dsm_mean": mean(window)})
            window.clear()
        if step in STEPS:
            save_checkpoint(torch, folder / f"step_{step}.pth", step, model, optimizer, rng, trace)
            print(folder.name, "saved", step, flush=True)
    write_table(folder / "train_loss.csv", trace)


def fit_and_diagnose(np, torch, out):
    data = continuation.read_json(SOURCE / "data.json")
    prior, split, dev = continuation.records(np)
    forbidden = set(prior["validation"]) | {r["instance"] for r in split["test"]}
    if set(data["eligible"]) & forbidden:
        raise ValueError("Development or test object in training pool")
    with np.load(SOURCE / "training_arrays.npz") as saved:
        observed, clean = saved["observed"], saved["clean"]
    if observed.shape != (105, 3, 128, 3) or clean.shape != (105, 4096, 3):
        raise ValueError("Unexpected shared training data dimensions")
    if not np.isfinite(observed).all() or not np.isfinite(clean).all():
        raise ValueError("Training data contains nonfinite values")
    manifest = {"training_data": file_record(SOURCE / "training_arrays.npz"),
                "training_manifest": file_record(SOURCE / "data.json"), "objects": len(clean),
                "development": sorted(dev), "steps": list(STEPS), "views": list(nested.VIEWS),
                "training_seed": 0, "batch_seed": 3, "sigmas": list(SIGMAS), "lr": .001,
                "torch": torch.__version__, "cuda_build": torch.version.cuda,
                "gpu": torch.cuda.get_device_name(),
                "runner": file_record(Path(__file__).resolve()),
                "evaluation_code": file_record(Path(nested.__file__).resolve())}
    config = out / "config.json"
    if config.exists() and continuation.read_json(config) != manifest:
        raise ValueError("Output belongs to another training configuration")
    out.mkdir(parents=True, exist_ok=True)
    write_json(config, manifest)
    write_json(out / "gpu_environment.json", environment(np, torch))
    start = perf_counter()
    for i, views in enumerate(nested.VIEWS):
        fit_one(torch, out / f"views_{views}", observed[:, i], clean)
    report = []
    for step in STEPS:
        result = out / f"cpu_eval_{step}"
        if not result.exists():
            models = {}
            for count in nested.VIEWS:
                model = score_model(torch).eval()
                model.load_state_dict(load_checkpoint(torch, out / f"views_{count}", step)["model"])
                models[count] = model
            temporary = Path(mkdtemp(dir=out, prefix=f"eval_{step}_attempt_"))
            nested.evaluate_models(np, torch, SOURCE, temporary, models, step)
            temporary.rename(result)
            print("evaluated checkpoints at", step, flush=True)
        noise = read_table(result / "noise.csv")
        placement = continuation.read_json(result / "results.json")["by_training_views"]
        for views in nested.VIEWS:
            for condition, metrics in placement[str(views)].items():
                scores = [float(r["normalized_mse"]) for r in noise if r["condition"] == condition
                          and r["region"] == "unseen" and r["training_views"] == str(views)]
                report.append({"training_views": views, "step": step, "condition": condition,
                               **metrics, "unseen_normalized_mse": mean(scores) if scores else None})
    write_table(out / "checkpoint_comparison.csv", report)
    write_json(out / "fit_completed.json", {"checkpoints": len(STEPS) * len(nested.VIEWS),
                                           "wall_seconds": perf_counter()-start})


def render_steps(np, torch, out, steps):
    from scene.dataset_readers import readColmapSceneInfo

    reader = partial(readColmapSceneInfo, llffhold=0)
    rows = []
    with patch.object(renderer, "ARMS", nested.ARMS), patch.object(continuation, "ARMS", nested.ARMS):
        for step in steps:
            cpu_source, result = out / f"cpu_eval_{step}", out / f"render_{step}"
            if not (cpu_source / "results.json").is_file():
                raise ValueError(f"Run fit before rendering step {step}")
            if not result.exists():
                temporary = Path(mkdtemp(dir=out, prefix=f"render_{step}_attempt_"))
                # The existing renderer preparation creates its output directory.
                prepared = temporary / "prepared"
                continuation.prepare_gpu(np, torch, cpu_source, prepared, reader)
                prepared.rename(result)
                temporary.rmdir()
            renderer.gpu(np, torch, result, reader)
        for step in STEPS:
            path = out / f"render_{step}" / "per_object.csv"
            if path.is_file():
                rows.extend({"checkpoint_step": step, **r} for r in read_table(path))
    write_table(out / "render_comparison.csv", rows)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fit", "render"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--step", type=int, choices=STEPS)
    args = parser.parse_args()
    np = renderer.configure_local_dependencies()
    import cv2
    import torch

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    if not torch.cuda.is_available():
        parser.error("Run in the user GPU terminal with a visible CUDA device")
    if args.phase == "fit":
        if args.step is not None:
            parser.error("--step selects a render only")
        fit_and_diagnose(np, torch, args.output.resolve())
    else:
        render_steps(np, torch, args.output.resolve(), (args.step,) if args.step else STEPS)


if __name__ == "__main__":
    main()
