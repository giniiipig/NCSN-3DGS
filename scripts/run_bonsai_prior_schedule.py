"""Prepare or run controlled Bonsai NCSN position-prior timing experiments."""

import argparse
from functools import partial
import json
from pathlib import Path
import sys
from tempfile import mkdtemp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_b0_smoke import ROOT, SOURCE, configure_local_dependencies
from run_bonsai_isotropic_comparison import check_scene, train_and_compare
from run_bonsai_render_guided import PAIRINGS, REFERENCE, make_prior_factories, prior_iterations
from run_bonsai_refinement_comparison import read_config, sha256, write_json

PREFIX = "bonsai-prior-schedule-"
LEGACY = ROOT / "runs/bonsai-render-guided-g0fu_7ct"
LEGACY_ATTEMPT = LEGACY / "gpu-t6m7vbte"
DEFAULT_SCHEDULES = ("A0", "A1", "A2", "A3")
AGREEMENT_SCHEDULES = {"G0": None, "G1": "original", "G2": "hard", "G3": "soft"}
ARCHIVED_A1 = ROOT / "runs/bonsai-prior-schedule-07avgr4m/gpu-svnkl8er"


def optimization_options(iterations, disabled=False):
    sys.path.insert(0, str(SOURCE))
    try:
        from arguments import OptimizationParams, first_densification_iteration
    finally:
        sys.path.pop(0)

    parser = argparse.ArgumentParser()
    params = OptimizationParams(parser)
    args = ["--iterations", str(iterations)]
    if disabled:
        args.extend(("--densify_until_iter", "0"))
    opt = params.extract(parser.parse_args(args))
    first = first_densification_iteration(opt)
    events = [] if first is None else list(range(first, min(opt.iterations, opt.densify_until_iter - 1) + 1,
                                                 opt.densification_interval))
    return vars(opt), events


def source_manifest(config):
    manifest = {}
    for guided, base in PAIRINGS.items():
        scene = REFERENCE / base / "scene"
        paths = [scene / "sparse/0" / name for name in ("points3D.ply", "cameras.txt", "images.txt", "test.txt")]
        paths.extend(scene / "images_4" / name for name in config["training_views"] + config["held_out_views"])
        manifest[guided] = {str(path.relative_to(scene)): sha256(path) for path in paths}
    return manifest


def verify_sources(config, np, read_scene):
    if source_manifest(config) != config["scene_sha256"]:
        raise RuntimeError("The prepared scene files no longer match the recorded hashes")
    rays = REFERENCE / "initial_centers.npz"
    if sha256(rays) != config["initial_centers_sha256"]:
        raise RuntimeError("The archived ray rows no longer match the recorded hash")
    with np.load(rays) as saved:
        np.testing.assert_allclose(np.linalg.norm(saved["anchor_rays"], axis=1), 1, atol=1e-6, rtol=0)
        for guided, base in PAIRINGS.items():
            path = ROOT / config["checkpoints"][guided]["path"]
            if sha256(path) != config["checkpoints"][guided]["sha256"]:
                raise RuntimeError(f"Checkpoint hash changed for {guided}")
            count = config["initial_gaussians_by_mode"][base]
            points = check_scene(read_scene, REFERENCE / base / "scene",
                                 config["training_views"], config["held_out_views"], count=count)
            if points.shape != saved["anchor_rays"].shape:
                raise RuntimeError(f"Ray and point counts differ for {guided}")
            np.testing.assert_array_equal(points, saved[base])


def prepare(run, np, read_scene, *, agreement=False):
    original = read_config(LEGACY)
    _, events = optimization_options(original["iterations_each"])
    config = {
        **original, "legacy_run": LEGACY.name, "scene_sha256": source_manifest(original),
        "schedules": {"A0": None, "A1": [1, 50], "A2": [1, 200], "A3": [1, events[0] - 1],
                      "legacy": [original["prior"].get("start", 1), original["prior"]["last"]]},
    }
    verify_sources(config, np, read_scene)
    if agreement:
        config["agreement_experiment"] = True
        config["schedules"] = {name: config["schedules"]["A0" if name == "G0" else "A1"]
                               for name in AGREEMENT_SCHEDULES}
    manifests = config["scene_sha256"]
    ply = "sparse/0/points3D.ply"
    if any(manifests["guided-r1"][name] != manifests["guided-r2"][name]
           for name in manifests["guided-r1"] if name != ply):
        raise RuntimeError("The camera or image files differ across ray ratios")
    for guided in PAIRINGS:
        if sha256(LEGACY_ATTEMPT / guided / "input.ply") != manifests[guided][ply]:
            raise RuntimeError(f"The prepared initial PLY differs from the archived run for {guided}")
    config["modes"] = []
    config["comparison_pairs"] = {}
    schedules = tuple(AGREEMENT_SCHEDULES) if agreement else DEFAULT_SCHEDULES
    for guided, base in PAIRINGS.items():
        ratio = guided[-1]
        for schedule in (*config["schedules"], "custom"):
            mode = f"{schedule}-r{ratio}"
            (run / mode).symlink_to(REFERENCE / base, target_is_directory=True)
            config["initial_gaussians_by_mode"][mode] = config["initial_gaussians_by_mode"][base]
            if schedule in schedules:
                config["modes"].append(mode)
    modes, pairs, opt, density = resolve_plan(config, schedules, (1, 2), original["iterations_each"], False, None)
    config["comparison_pairs"] = pairs
    if agreement:
        config["archive_audit"] = audit_a1(config, modes, opt)
    write_json(run / "config.json", config)
    write_json(run / "plan.json", {"status": "prepared", "seed": config["seed"], "optimization": opt,
                                   "expected_densification_iterations": density, "schedule_by_mode": modes,
                                   "comparison_pairs": pairs, "archive_audit": config.get("archive_audit")})


def audit_a1(config, modes, opt):
    archived = read_config(ARCHIVED_A1)
    for key in ("training_views", "held_out_views", "seed", "initial_centers_sha256"):
        if archived[key] != config[key]:
            raise RuntimeError(f"The A0/A1 archive differs in {key}")
    if archived["optimization"] != opt or archived["density_control"] != "upstream default":
        raise RuntimeError("The A0/A1 archive used different optimization settings")
    for ratio in (1, 2):
        for g, a in (("G0", "A0"), ("G1", "A1")):
            spec = modes[f"{g}-r{ratio}"]
            old = archived["schedule_by_mode"][f"{a}-r{ratio}"]
            for key in ("initial_ply_sha256", "checkpoint", "expected_prior_iterations"):
                if old[key] != spec[key]:
                    raise RuntimeError(f"The A0/A1 archive differs in {key} for {a}-r{ratio}")
            settings = None if spec["prior"] is None else {k: v for k, v in spec["prior"].items() if k != "agreement"}
            if settings != old["prior"] or sha256(ARCHIVED_A1 / f"{a}-r{ratio}" / "input.ply") != spec["initial_ply_sha256"]:
                raise RuntimeError(f"The A0/A1 archive differs in prior or fitted input for {a}-r{ratio}")
    return {"attempt": str(ARCHIVED_A1.relative_to(ROOT)), "matched_input_and_settings": True,
            "reuse_as_live_control": False}


def resolve_plan(config, schedules, ratios, iterations, disabled, custom):
    opt, events = optimization_options(iterations, disabled)
    ranges = dict(config["schedules"], custom=custom)
    modes, pairs = {}, {}
    for ratio in ratios:
        guided = f"guided-r{ratio}"
        for schedule in schedules:
            bounds = ranges[schedule]
            settings = None if bounds is None else dict(config["prior"], start=bounds[0], last=bounds[1])
            if config.get("agreement_experiment") and settings is not None:
                settings["agreement"] = AGREEMENT_SCHEDULES[schedule]
            steps = prior_iterations(settings, iterations)
            if schedule == "custom" and not steps:
                raise ValueError("The custom window contains no prior updates before training ends")
            if events and steps and steps[-1] >= events[0]:
                raise ValueError(f"{schedule} would apply prior at or after the first densification ({events[0]})")
            mode = f"{schedule}-r{ratio}"
            modes[mode] = {
                "schedule": schedule, "ray_ratio": ratio, "prior": settings, "expected_prior_iterations": steps,
                "initial_ply_sha256": config["scene_sha256"][guided]["sparse/0/points3D.ply"],
                "checkpoint": config["checkpoints"][guided],
                "initial_scene": str((REFERENCE / PAIRINGS[guided] / "scene").relative_to(ROOT)),
            }
            baselines = ("G0", "G1") if config.get("agreement_experiment") else ("A0",)
            for baseline in baselines:
                if schedule != baseline and baseline in schedules and (baseline != "G1" or schedule != "G0"):
                    pairs[f"{mode}_minus_{baseline}-r{ratio}"] = (mode, f"{baseline}-r{ratio}")
    return modes, pairs, opt, events


class ExperimentTrace:
    def __init__(self, directory, config):
        directory.mkdir(parents=True, exist_ok=False)
        self.training = directory / "training_trace.jsonl"
        self.density = directory / "densification.jsonl"
        for path in (self.training, self.density):
            path.touch(exist_ok=False)
        write_json(directory / "config.json", config)

    @staticmethod
    def append(path, row):
        with path.open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")

    def record_iteration(self, iteration, view, count, active, loss, psnr, ssim):
        self.append(self.training, {"iteration": iteration, "train_view": view, "gaussian_count": count,
                                    "prior_active": active, "render_loss": loss, "PSNR": psnr, "SSIM": ssim})

    def record_density(self, iteration, counts, before, after):
        self.append(self.density, {"iteration": iteration, **counts, "quality_before": before, "quality_after": after})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    phase = parser.add_mutually_exclusive_group(required=True)
    phase.add_argument("--prepare-only", action="store_true")
    phase.add_argument("--prepare-agreement", action="store_true", help="Prepare all four A1 gradient-agreement conditions")
    phase.add_argument("--run-id")
    parser.add_argument("--schedule", nargs="+", choices=(*DEFAULT_SCHEDULES, "legacy", "custom"))
    parser.add_argument("--prior-start", type=int, help="Inclusive first iteration for the custom schedule")
    parser.add_argument("--prior-last", type=int, help="Inclusive last iteration for the custom schedule")
    parser.add_argument("--ray-ratio", type=int, choices=(1, 2))
    parser.add_argument("--iterations", type=int, help="Truncate training for a GPU smoke test")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--disable-density-control", action="store_true",
                        help="Separate control; keeps the configured prior windows fixed")
    args = parser.parse_args()
    if (args.prepare_only or args.prepare_agreement) and (any(value is not None for value in (
            args.schedule, args.prior_start, args.prior_last, args.ray_ratio, args.iterations, args.seed))
            or args.disable_density_control):
        parser.error("Execution options require --run-id")
    if args.run_id and (Path(args.run_id).name != args.run_id or not args.run_id.startswith(PREFIX)):
        parser.error("--run-id must name a prepared timing experiment")
    schedules = args.schedule or DEFAULT_SCHEDULES
    if len(set(schedules)) != len(schedules):
        parser.error("Choose each schedule once")
    custom = None
    if "custom" in schedules:
        if args.prior_start is None or args.prior_last is None or not 1 <= args.prior_start <= args.prior_last:
            parser.error("Custom schedule requires 1 <= --prior-start <= --prior-last")
        custom = (args.prior_start, args.prior_last)
    elif args.prior_start is not None or args.prior_last is not None:
        parser.error("--prior-start and --prior-last require --schedule custom")
    if args.iterations is not None and args.iterations < 2:
        parser.error("--iterations must be at least 2")
    if args.seed is not None and not 0 <= args.seed < 2**32:
        parser.error("--seed must be a valid NumPy seed in [0, 2**32)")

    np = configure_local_dependencies()
    import torch
    from scene.dataset_readers import readColmapSceneInfo

    read_scene = partial(readColmapSceneInfo, llffhold=0)
    if args.prepare_only or args.prepare_agreement:
        run = Path(mkdtemp(dir=ROOT / "runs", prefix=PREFIX))
        prepare(run, np, read_scene, agreement=args.prepare_agreement)
        print(f"Prepared run: {run.name}")
        return

    run = ROOT / "runs" / args.run_id
    config = read_config(run)
    agreement = config.get("agreement_experiment", False)
    if agreement:
        if args.schedule or args.seed not in (None, 0) or args.disable_density_control:
            parser.error("The agreement study uses all G0–G3, seed 0 and default density control")
        schedules = tuple(AGREEMENT_SCHEDULES)
    iterations = config["iterations_each"] if args.iterations is None else args.iterations
    seed = config["seed"] if args.seed is None else args.seed
    ratios = (args.ray_ratio,) if args.ray_ratio else (1, 2)
    try:
        modes, pairs, opt, events = resolve_plan(config, schedules, ratios, iterations, args.disable_density_control, custom)
    except ValueError as error:
        parser.error(str(error))
    verify_sources(config, np, read_scene)
    for mode, spec in modes.items():
        source = run / mode / "scene"
        if source.resolve() != ROOT / spec["initial_scene"]:
            raise RuntimeError(f"Unexpected initial scene for {mode}")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable: input hashes, point/ray rows and the run plan passed; training did not start.")

    guided = {mode: f"guided-r{spec['ray_ratio']}" for mode, spec in modes.items() if spec["expected_prior_iterations"]}
    factories = make_prior_factories(np, torch, config, guided, diagnostics=True,
                                     settings_by_mode={mode: spec["prior"] for mode, spec in modes.items()})
    shared = {"optimization": opt, "expected_densification_iterations": events, "seed": seed,
              "training_views": config["training_views"], "held_out_views": config["held_out_views"],
              "initial_centers_sha256": config["initial_centers_sha256"],
              "code_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in (
                  SOURCE / "train.py", SOURCE / "scene/gaussian_model.py", SOURCE / "arguments/__init__.py",
                  SOURCE / "gaussian_renderer/__init__.py", Path(__file__).resolve(),
                  Path(__file__).with_name("run_bonsai_render_guided.py").resolve(),
                  Path(__file__).with_name("run_bonsai_isotropic_comparison.py").resolve(),
              )}}

    def make_trace(directory):
        return ExperimentTrace(directory, {**shared, **modes[directory.name]})

    attempt = train_and_compare(
        np, torch, run, read_scene, modes=tuple(modes), pairs=pairs, prior_factories=factories,
        iterations=iterations, disable_density_control=args.disable_density_control, seed=seed, position_diagnostics=True,
        experiment_config={**shared, "schedule_by_mode": modes}, experiment_trace_factory=make_trace,
    )
    analyzer = "analyze_bonsai_gradient_agreement.py" if agreement else "analyze_bonsai_prior_schedule.py"
    print(f"Analysis command: python -I -B scripts/{analyzer} {attempt}", flush=True)


if __name__ == "__main__":
    main()
