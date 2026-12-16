"""Compare half of the saved E2+coverage displacement with the full displacement."""

from argparse import ArgumentParser
from hashlib import sha256
from os.path import relpath
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import co3d_e2_render_coverage_ablation as previous
from co3d_e2_coverage_ablation import fixed_budget
from co3d_e2_render_drift_preview import archived_stage


base, render, np, torch = previous.base, previous.render, previous.np, previous.torch
prior, regional = previous.prior, previous.regional
ARMS = ("voxel", "half_e2_coverage", "dsm_coverage")
CONTRASTS = (("half_e2_coverage", "dsm_coverage"), ("half_e2_coverage", "voxel"),
             ("dsm_coverage", "voxel"))
FRACTION = 0.5


def prepare():
    config, renderer, entries, proposals = previous.inputs()
    reference_path = previous.OUT / "config.json"
    old = base.read(reference_path)
    status = base.read(previous.OUT / "completion.json")
    if (status["status"] != "complete" or status["render_arms"] != 30 or status["render_views"] != 1200
            or any(old[key] != config[key] for key in config if key != "runner")):
        raise ValueError("Expected the completed E2+coverage rendering comparison")
    source_hash = render.oracle.sha256(reference_path)
    frozen, originals, audit = {}, {}, []
    for name, entry in entries.items():
        with np.load(base.checked(proposals[name])) as saved:
            voxel, full = saved["voxel"], saved["dsm_coverage"]
        with np.load(base.checked(entry["observation"])) as saved:
            observed = dict(saved)
        np.testing.assert_array_equal(observed["views"], entry["views"])
        ev = prior.ev
        frame, cameras = ev.frame_from_arrays(observed), ev.cameras_from_arrays(observed)

        def supported(points):
            return ev.geometric_support(np, frame.world(points), observed["world"], cameras,
                                        observed["masks"], frame.scale)

        half = fixed_budget(voxel, voxel + FRACTION * (full - voxel), observed["xyz"], supported)
        frozen[name] = dict(zip(ARMS, (voxel, half, full), strict=True))
        delta = frame.world(full).astype(np.float32)
        fingerprint = sha256(source_hash.encode() + delta.tobytes()).hexdigest()
        full_stage = archived_stage(previous.OUT / name / "dsm_coverage", fingerprint)
        originals[name] = {
            "voxel": config["archived"]["baselines"][name]["voxel"],
            "dsm_coverage": base.file_record(full_stage / "metrics.json"),
        }
        audit.append(dict(object=name, seed=prior.RENDER_SEED, points=len(half),
                          full_moved=int(np.any(full != voxel, axis=1).sum()),
                          half_moved=int(np.any(half != voxel, axis=1).sum()),
                          full_distance=float(np.linalg.norm(full - voxel, axis=1).mean()),
                          half_distance=float(np.linalg.norm(half - voxel, axis=1).mean())))
    config.update(arms=list(ARMS), primary_contrast=list(CONTRASTS[0]), fraction=FRACTION,
                  runner=base.file_record(Path(__file__).resolve()), archived_full=base.file_record(reference_path),
                  reused_render_metrics=originals)
    return config, old, renderer, entries, frozen, audit


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("/tmp/ncsn-half-displacement-render"))
    parser.add_argument("--check-inputs", action="store_true")
    args = parser.parse_args()
    directory = args.output.resolve()
    if (not directory.is_relative_to(Path("/tmp")) or directory == Path("/tmp")):
        parser.error("Use a dedicated output directory under /tmp")
    if not args.check_inputs and not torch.cuda.is_available():
        parser.error("Run rendering in the user GPU terminal")
    out = base.ROOT / relpath(directory, base.ROOT)
    config, old, renderer, entries, frozen, audit = prepare()
    print(f"Verified {len(audit)} objects, mean moved half/full: "
          f"{mean(r['half_moved'] for r in audit):.1f}/{mean(r['full_moved'] for r in audit):.1f}", flush=True)
    if args.check_inputs:
        return
    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    config.update(gpu=torch.cuda.get_device_name(0), torch=str(torch.__version__), cuda=torch.version.cuda)
    if any(config[key] != old[key] for key in ("gpu", "torch", "cuda")):
        parser.error("Reusing archived renders requires the same GPU model, Torch and CUDA")
    out.mkdir(parents=True, exist_ok=True)
    config_path = out / "config.json"
    if config_path.exists() and base.read(config_path) != config:
        parser.error("Existing configuration differs. Use a fresh output directory")
    if not config_path.exists():
        base.write_json(config_path, config)
    proposals = {}
    for name, points in frozen.items():
        path = out / f"{name}.npz"
        np.savez_compressed(path, **points)
        proposals[name] = base.file_record(path)
    base.csv_rows(out / "candidate_audit.csv", audit)
    base.write_json(out / "frozen_proposals.json", proposals)
    checked_stage = render.checked_stage

    def reuse_or_render(folder, fingerprint, run):
        old_result = config["reused_render_metrics"][folder.parent.name].get(folder.name)
        if old_result is not None:
            return base.checked(old_result).parent
        return checked_stage(folder, fingerprint, run)

    with (patch.object(prior, "ARMS", ARMS), patch.object(prior, "compare", regional.compare),
          patch.object(regional, "CONTRASTS", CONTRASTS), patch.object(render, "checked_stage", reuse_or_render)):
        count, views = prior.evaluate_render(out, config, renderer, entries, proposals, render.oracle.sha256(config_path))
    if count != len(entries) * len(ARMS) or views != 40 * count:
        raise ValueError("Incomplete paired rendering grid")
    base.write_json(out / "completion.json", dict(status="complete", render_arms=count, render_views=views))
    print(f"Results: {directory / 'render_paired.csv'}", flush=True)


if __name__ == "__main__":
    main()
