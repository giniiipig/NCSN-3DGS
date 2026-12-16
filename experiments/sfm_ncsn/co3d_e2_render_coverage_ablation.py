"""Render the frozen Voxel, DSM, and DSM+coverage Validation candidates."""

from argparse import ArgumentParser
from os.path import relpath
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import co3d_e2_render_attribute_warmup as archive
import co3d_e2_voxel_condition_training as prior
import co3d_e2_voxel_outside_coverage as regional


base, render, np, torch = prior.base, prior.render, prior.np, prior.torch
SOURCE = base.OUT / "coverage_ablation"
OUT = base.OUT / "coverage_ablation_render"
ARMS = ("voxel", "dsm", "dsm_coverage")
CONTRASTS = (("dsm_coverage", "dsm"), ("dsm_coverage", "voxel"), ("dsm", "voxel"))


def inputs(source_dir=SOURCE, arms=ARMS, contrasts=CONTRASTS):
    archived, render_inputs, renderer, entries = archive.prepare_inputs()
    source = base.read(source_dir / "config.json")
    done = base.read(source_dir / "completion.json")
    manifest = source_dir / "frozen_proposals.json"
    rows = base.read(manifest)
    expected = {(name, seed) for name in entries for seed in prior.ev.SEEDS}
    if (done["status"] != "complete" or done["rows"] != len(expected) * len(arms)
            or source["split"] != "validation" or source["test_opened"]
            or source["manifest"] != archived["manifest"] or source["budget"] != base.K
            or len(rows) != len(expected) or {(r["object"], r["seed"]) for r in rows} != expected):
        raise ValueError("Expected the complete frozen coverage Validation comparison")
    proposals = {r["object"]: r["file"] for r in rows if r["seed"] == prior.RENDER_SEED}
    for name, record in proposals.items():
        with (np.load(base.checked(record)) as saved,
              np.load(base.checked(archived["proposals"][name])) as previous):
            if set(saved.files) != set(arms) or any(
                    x.shape != (base.K, 3) or x.dtype != np.float32 or not np.isfinite(x).all()
                    for x in saved.values()):
                raise ValueError(f"Invalid frozen coordinates: {name}")
            np.testing.assert_array_equal(saved["voxel"], previous["voxel"])
    config = dict(
        split="validation", test_opened=False, arms=list(arms), seed=prior.RENDER_SEED, inserted=base.K,
        source=base.file_record(source_dir / "config.json"), candidate_manifest=base.file_record(manifest),
        archived=archived, render_inputs=render_inputs, primary_contrast=list(contrasts[0]),
        primary_metric="PSNR_fg", fork=render.oracle.FORK, end=render.oracle.END,
        runner=base.file_record(Path(__file__).resolve()))
    return config, renderer, entries, proposals


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--category-transfer", action="store_true", help="Render the bus-only and bus+truck models")
    parser.add_argument("--scratch", type=Path, help="Resume from --output and write remaining renders to a directory under /tmp")
    parser.add_argument("--check-inputs", action="store_true")
    args = parser.parse_args()
    source, arms, contrasts, default_out = SOURCE, ARMS, CONTRASTS, OUT
    if args.category_transfer:
        from co3d_e2_category_transfer import ARMS as category_arms, OUT as category_source

        source, arms = category_source, category_arms
        contrasts = (("bus_truck", "bus_only"), ("bus_truck", "voxel"), ("bus_only", "voxel"))
        default_out = OUT.with_name("category_transfer_render")
    archive_out = (args.output or default_out).resolve()
    if archive_out == base.ROOT / "runs" or not archive_out.is_relative_to(base.ROOT / "runs"):
        parser.error("Use a dedicated output directory below runs/")
    out = archive_out
    if args.scratch is not None:
        scratch = args.scratch.resolve()
        if scratch == Path("/tmp") or not scratch.is_relative_to(Path("/tmp")):
            parser.error("--scratch requires a dedicated directory under /tmp")
        out = base.ROOT / relpath(scratch, base.ROOT)
    if not args.check_inputs and not torch.cuda.is_available():
        parser.error("Run rendering in the user GPU terminal")
    config, renderer, entries, proposals = inputs(source, arms, contrasts)
    print(f"Verified {len(entries)} Validation objects: seed {prior.RENDER_SEED}, {base.K} points per arm", flush=True)
    if args.scratch is not None:
        archived_config = base.read(archive_out / "config.json")
        GPU_FIELDS = ("gpu", "torch", "cuda")
        ignored = ("runner", *GPU_FIELDS)
        if ({k: v for k, v in archived_config.items() if k not in ignored}
                != {k: v for k, v in config.items() if k not in ignored}):
            parser.error("Archived rendering configuration differs")
    if args.check_inputs:
        return
    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    config.update(gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__), cuda=torch.version.cuda)
    if args.scratch is not None:
        if any(config[key] != archived_config[key] for key in GPU_FIELDS):
            parser.error("Scratch recovery requires the same GPU model, Torch and CUDA configuration")
        config = archived_config
    out.mkdir(parents=True, exist_ok=True)
    path = out / "config.json"
    if path.exists() and base.read(path) != config:
        parser.error("Existing configuration differs. Use a fresh output directory.")
    if not path.exists():
        base.write_json(path, config)
    checked_stage = render.checked_stage

    def reuse_or_render(directory, fingerprint, run):
        name = directory.parent.name
        if directory.name == "voxel":
            return base.checked(config["archived"]["baselines"][name]["voxel"]).parent
        if args.scratch is not None:
            previous = archive_out / name / directory.name
            pointer = previous / "completed.json"
            if pointer.is_file() and pointer.stat().st_size:
                return checked_stage(previous, fingerprint, run)
        return checked_stage(directory, fingerprint, run)

    started = perf_counter()
    try:
        with (patch.object(prior, "ARMS", arms), patch.object(regional, "CONTRASTS", contrasts),
              patch.object(prior, "compare", regional.compare),
              patch.object(render, "checked_stage", reuse_or_render)):
            input_config = archive_out / "config.json" if args.scratch is not None else path
            count, views = prior.evaluate_render(out, config, renderer, entries, proposals, render.oracle.sha256(input_config))
        if count != len(entries) * len(arms) or views != 40 * count:
            raise ValueError("Incomplete paired rendering grid")
    except BaseException:
        base.write_json(out / "completion.json", dict(status="failed", seconds=perf_counter() - started))
        raise
    base.write_json(out / "completion.json", dict(status="complete", render_arms=count, render_views=views,
                                                   seconds=perf_counter() - started))
    print(f"Results: {out / 'render_paired.csv'}", flush=True)


if __name__ == "__main__":
    main()
