"""Test a frozen NCSN position prior with one ordinary 3DGS optimizer update."""

import argparse
from functools import partial
import json
from pathlib import Path
import sys
from tempfile import mkdtemp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_b0_smoke import ROOT, configure_local_dependencies
from run_bonsai_anisotropic_comparison import STEP_FACTOR, shape_noise
from run_bonsai_isotropic_comparison import train_and_compare, write_json
from run_bonsai_refinement_comparison import read_config, sha256

REFERENCE = ROOT / "runs/bonsai-refinement-073tmril"
PREFIX = "bonsai-render-guided-"
MODES = ("B1-random", "E2-ray-isotropic", "E3-ray-anisotropic-r2", "guided-r1", "guided-r2")
PAIRINGS = {MODES[3]: MODES[1], MODES[4]: MODES[2]}
DIRECTION_NORM_MIN = 1e-12
PILOT = {"weight": 1., "sigma": .10, "every": 10, "last": 500, "max_normalized_delta": .02}


def prior_iterations(settings, iterations):
    if settings is None:
        return []
    first, last, every = settings.get("start", 1), settings["last"], settings["every"]
    if not (1 <= first <= last and every >= 1):
        raise ValueError("Require 1 <= start <= last and every >= 1 for a position prior")
    return list(range(((first + every - 1) // every) * every, min(last, iterations - 1) + 1, every))


class PositionPrior:
    def __init__(self, torch, model, rays, center, scale, ratio, settings, trace, *, diagnostics=False):
        self.torch = torch
        self.model = model.eval().requires_grad_(False)
        self.rays, self.center, self.scale = rays, center, scale
        self.ratio, self.settings, self.trace = ratio, settings, trace
        self.diagnostics = diagnostics

    def active(self, iteration):
        return (self.settings.get("start", 1) <= iteration <= self.settings["last"]
                and iteration % self.settings["every"] == 0)

    def loss(self, xyz, iteration, *, render_grad=None):
        torch = self.torch
        if xyz.shape != self.rays.shape:
            raise RuntimeError("The Gaussian positions and frozen rays no longer correspond")
        if self.rays.device != xyz.device:
            self.model.to(xyz.device)
            self.rays = self.rays.to(xyz)
            self.center = self.center.to(xyz)
        level = self.settings["sigma"]
        with torch.no_grad():
            coordinates = (xyz.detach() - self.center) / self.scale
            sigma = xyz.new_full((len(xyz), 1), level)
            epsilon_hat = self.model(coordinates, sigma, self.rays)
            preconditioned = -shape_noise(epsilon_hat, self.rays, self.ratio) / sigma
            delta = (.5 * STEP_FACTOR * level ** 2 * self.scale) * preconditioned
            cap = self.settings["max_normalized_delta"] * self.scale
            if self.diagnostics:
                self.raw_delta = delta.clone()
                self.capped = delta.norm(dim=1) > cap
            delta *= cap / delta.norm(dim=1, keepdim=True).clamp_min(cap)
            self.before = xyz.detach().clone()
            self.target = (self.before + delta).detach()
            self.iteration = iteration
            self.agreement = self.settings.get("agreement")
            self.gate_weights = None
            if self.agreement is not None:
                if (render_grad is None or render_grad.shape != xyz.shape
                        or render_grad.device != xyz.device or render_grad.dtype != xyz.dtype):
                    raise RuntimeError("Gradient agreement requires the current XYZ rendering gradient")
                raw_prior = (self.settings["weight"] / len(xyz)) * (self.before - self.target)
                self.cosine, self.valid_direction = direction_cosine(torch, -render_grad, -raw_prior, DIRECTION_NORM_MIN)
                self.gate_weights = agreement_weights(torch, self.agreement, self.cosine, self.valid_direction)
        return self.fixed_target_loss(xyz)

    def fixed_target_loss(self, xyz):
        squared = (xyz - self.target).square().sum(-1)
        if self.agreement in ("hard", "soft"):
            squared = squared * self.gate_weights
        return .5 * self.settings["weight"] * squared.mean()

    def observe_gradient(self, xyz, *, render_grad=None, raster_active=None, train_view=None, render_loss=None):
        torch = self.torch
        with torch.no_grad():
            if xyz.grad is None:
                raise RuntimeError("Expected the accumulated gradient of the Gaussian centers")
            prior = (self.settings["weight"] / len(xyz)) * (self.before - self.target)
            ungated_prior_norm = prior.norm(dim=1)
            if self.agreement in ("hard", "soft"):
                prior = prior * self.gate_weights[:, None]
            render = xyz.grad - prior if render_grad is None else render_grad.detach()
            if not all(torch.isfinite(value).all() for value in (xyz.grad, prior, render)):
                raise RuntimeError(f"Nonfinite center gradient at iteration {self.iteration}")
            delta = self.target - self.before
            r_norm, p_norm, d_norm = (value.norm(dim=1) for value in (render, prior, delta))
            minimum = DIRECTION_NORM_MIN if self.diagnostics else 0.
            if self.agreement is not None:
                cosine, valid = self.cosine, self.valid_direction
            else:
                cosine, valid = direction_cosine(torch, -render, delta if self.diagnostics else -prior, minimum)
            valid_cosine = cosine[valid]
            self.row = {"iteration": self.iteration,
                        "render_grad_mean_norm": r_norm.mean().item(), "prior_grad_mean_norm": p_norm.mean().item(),
                        "prior_delta_mean_world": d_norm.mean().item(),
                        "position_direction_cosine_mean": valid_cosine.mean().item() if valid_cosine.numel() else None,
                        "opposed_direction_fraction": (valid_cosine < 0).float().mean().item() if valid_cosine.numel() else None}
            if self.diagnostics:
                if render_grad is None or raster_active is None or raster_active.shape != valid.shape:
                    raise RuntimeError("Detailed position diagnostics require render gradients and a raster mask")
                ratio = p_norm / (r_norm + DIRECTION_NORM_MIN)
                self.details = {"before_world": self.before, "delta_raw_world": self.raw_delta,
                                "delta_target_world": delta, "render_grad_world": render,
                                "prior_grad_world": prior, "render_grad_norm": r_norm,
                                "prior_grad_norm": p_norm, "delta_target_norm_world": d_norm,
                                "cosine": cosine, "valid_direction": valid, "cap_applied": self.capped,
                                "raster_active": raster_active, "fixed_rays": self.rays,
                                "prior_to_render_grad_norm_ratio": ratio}
                self.row.update(train_view=train_view, render_loss=render_loss, gaussian_count=len(xyz),
                                direction_norm_min=minimum, cap_fraction=self.capped.float().mean().item(),
                                prior_to_render_grad_ratio_median=ratio.quantile(.5).item())
                if self.agreement is not None:
                    self.details.update(gate_weight=self.gate_weights, ungated_prior_grad_norm=ungated_prior_norm)
                    self.row.update(agreement=self.agreement,
                                    applied_fraction=((self.gate_weights > 0) & (ungated_prior_norm > 0)).float().mean().item(),
                                    mean_gate_weight=self.gate_weights.mean().item(),
                                    position_direction_cosine_median=valid_cosine.quantile(.5).item() if valid_cosine.numel() else None)

    def observe_losses(self, before_rgb, after_rgb, before_prior, xyz):
        after_prior = self.fixed_target_loss(xyz).item()
        self.row.update(render_rgb_loss_before_adam=before_rgb, render_rgb_loss_after_adam=after_rgb,
                        fixed_target_prior_loss_before_adam=before_prior, fixed_target_prior_loss_after_adam=after_prior,
                        total_rgb_prior_loss_before_adam=before_rgb + before_prior,
                        total_rgb_prior_loss_after_adam=after_rgb + after_prior)

    def record_step(self, xyz):
        torch = self.torch
        with torch.no_grad():
            if not torch.isfinite(xyz).all():
                raise RuntimeError(f"Nonfinite Gaussian center after iteration {self.iteration}")
            move = xyz.detach() - self.before
            self.row["adam_move_mean_world"] = move.norm(dim=1).mean().item()
            if self.diagnostics:
                self.record_details(xyz.detach(), move)
        with self.trace.open("a") as stream:
            stream.write(json.dumps(self.row, allow_nan=False) + "\n")

    def record_details(self, xyz, move):
        import numpy as np

        data = self.details
        data.update(after_world=xyz, adam_move_world=move, adam_move_norm_world=move.norm(dim=1))
        for key, vector in (("delta_raw", data["delta_raw_world"]), ("delta_target", data["delta_target_world"]),
                            ("render_descent", -data["render_grad_world"]), ("adam_move", move)):
            parallel = (vector * self.rays).sum(dim=1, keepdim=True)
            data[f"{key}_ray_parallel_signed"] = parallel[:, 0]
            data[f"{key}_ray_perpendicular_norm"] = (vector - parallel * self.rays).norm(dim=1)
        arrays = {key: value.detach().cpu().numpy() for key, value in data.items()}
        valid = arrays["valid_direction"]
        raster = arrays["raster_active"]
        groups = {}
        for group, mask in (("all", np.ones_like(valid)), ("raster_active", raster), ("raster_inactive", ~raster)):
            cosine = arrays["cosine"][mask & valid]
            groups[group] = {"count": int(mask.sum()), "valid_count": len(cosine),
                             "near_zero_render_count": int((mask & (arrays["render_grad_norm"] <= DIRECTION_NORM_MIN)).sum()),
                             "near_zero_delta_count": int((mask & (arrays["delta_target_norm_world"] <= DIRECTION_NORM_MIN)).sum()),
                             "negative_fraction": float((cosine < 0).mean()) if len(cosine) else None,
                             "cosine_histogram": np.histogram(cosine, bins=np.linspace(-1, 1, 21))[0].tolist()}
        quantiles = {}
        for key, values in {"delta_raw_norm_world": np.linalg.norm(arrays["delta_raw_world"], axis=1),
                            **{k: v for k, v in arrays.items() if v.ndim == 1 and "norm" in k}}.items():
            quantiles[key] = np.quantile(values, [.1, .5, .9, 1.]).tolist()
        render_nonzero = arrays["render_grad_norm"] > DIRECTION_NORM_MIN
        ratios = arrays["prior_to_render_grad_norm_ratio"][render_nonzero]
        self.row["prior_to_render_grad_ratio_render_nonzero_quantiles"] = (
            np.quantile(ratios, [.1, .5, .9, 1.]).tolist() if len(ratios) else None)
        self.row.update(direction_groups=groups, norm_quantile_levels=[.1, .5, .9, 1.], norm_quantiles=quantiles)
        if self.agreement is not None:
            weights = arrays["gate_weight"]
            self.row.update(gate_weight_histogram=np.histogram(weights, bins=np.linspace(0, 1, 11))[0].tolist(),
                            undefined_direction_count=int((~valid).sum()),
                            near_zero_prior_grad_count=int((arrays["ungated_prior_grad_norm"] <= DIRECTION_NORM_MIN).sum()))
        directory = self.trace.parent / "position_diagnostics"
        directory.mkdir(exist_ok=True)
        path = directory / f"iter-{self.iteration:06d}.npz"
        with path.open("xb") as stream:
            np.savez_compressed(stream, **arrays)
        self.row["details"] = str(path.relative_to(self.trace.parent))


def direction_cosine(torch, render_descent, prior_descent, minimum):
    render_norm = render_descent.norm(dim=1)
    prior_norm = prior_descent.norm(dim=1)
    valid = (render_norm > minimum) & (prior_norm > minimum)
    cosine = render_descent.new_full(render_norm.shape, float("nan"))
    cosine[valid] = ((render_descent[valid] / render_norm[valid, None]) *
                     (prior_descent[valid] / prior_norm[valid, None])).sum(dim=1).clamp(-1, 1)
    return cosine, valid


def agreement_weights(torch, mode, cosine, valid):
    # An undefined direction carries no evidence of agreement.
    if mode == "original":
        return torch.ones_like(cosine)
    if mode == "hard":
        return (valid & (cosine >= 0)).to(cosine.dtype)
    if mode == "soft":
        return torch.where(valid, cosine.clamp(0, 1), 0)
    raise ValueError(f"Unknown gradient agreement mode {mode!r}")


def prepare(run):
    config = read_config(REFERENCE)
    checkpoints = {}
    for mode in MODES:
        source = PAIRINGS.get(mode, mode)
        (run / mode).symlink_to(REFERENCE / source, target_is_directory=True)
        if mode in PAIRINGS:
            checkpoint = config["checkpoints"][source]
            if sha256(ROOT / checkpoint["path"]) != checkpoint["sha256"]:
                raise RuntimeError(f"Checkpoint no longer matches the recorded hash for {mode}")
            checkpoints[mode] = checkpoint
    write_json(run / "config.json", {
        "training_views": config["training_views"], "held_out_views": config["held_out_views"],
        "seed": config["seed"], "iterations_each": config["iterations_each"],
        "initial_gaussians_by_mode": {mode: config["initial_count_each"] for mode in MODES},
        "normalization_center": config["normalization_center"], "normalization_scale": config["normalization_scale"],
        "modes": MODES, "comparison_pairs": {f"{k}_minus_{v}": [k, v] for k, v in PAIRINGS.items()},
        "reference": REFERENCE.name, "provenance": config["provenance"], "checkpoints": checkpoints,
        "initial_centers_sha256": sha256(REFERENCE / "initial_centers.npz"), "prior": PILOT,
    })


def make_prior_factories(np, torch, config, guided_modes, *, row_ids=None, diagnostics=False, settings_by_mode=None):
    from run_ncsn_isotropic_toy import ToyScoreNetwork

    if sha256(REFERENCE / "initial_centers.npz") != config["initial_centers_sha256"]:
        raise RuntimeError("The archived fixed rays have changed")
    with np.load(REFERENCE / "initial_centers.npz") as saved:
        rays = torch.from_numpy(saved["anchor_rays"] if row_ids is None else saved["anchor_rays"][row_ids])
    center = torch.tensor(config["normalization_center"], dtype=rays.dtype)

    def create_prior(mode, ratio, settings, directory):
        entry = config["checkpoints"][mode]
        path = ROOT / entry["path"]
        if sha256(path) != entry["sha256"]:
            raise RuntimeError(f"Checkpoint hash changed for {mode}")
        model = ToyScoreNetwork(feature_dim=3)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return PositionPrior(torch, model, rays, center, config["normalization_scale"], ratio, settings,
                             directory / "position_prior.jsonl", diagnostics=diagnostics)

    ratios = {"guided-r1": 1., "guided-r2": 2.}
    return {mode: partial(create_prior, original, ratios[original],
                          config["prior"] if settings_by_mode is None else settings_by_mode[mode])
            for mode, original in guided_modes.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    phase = parser.add_mutually_exclusive_group(required=True)
    phase.add_argument("--prepare-only", action="store_true")
    phase.add_argument("--run-id")
    parser.add_argument("--diagnostics", action="store_true", help="Store per-Gaussian diagnostics at active prior steps")
    parser.add_argument("--ray-ratio", type=int, choices=(1, 2), help="Run only one prior-on/off pair")
    parser.add_argument("--iterations", type=int, help="Override the configured 1000 iterations for a smoke run")
    parser.add_argument("--disable-density-control", action="store_true")
    args = parser.parse_args()
    if args.run_id and (Path(args.run_id).name != args.run_id or not args.run_id.startswith(PREFIX)):
        parser.error("--run-id must name a prepared rendering-guided run")
    if args.iterations is not None and args.iterations < 2:
        parser.error("--iterations must be at least 2")
    if args.prepare_only:
        if args.diagnostics or args.ray_ratio or args.iterations or args.disable_density_control:
            parser.error("Execution options require --run-id")
        run = Path(mkdtemp(dir=ROOT / "runs", prefix=PREFIX))
        prepare(run)
        print(f"Prepared run: {run.name}")
        return
    np = configure_local_dependencies()
    import torch
    from scene.dataset_readers import readColmapSceneInfo

    if not torch.cuda.is_available():
        raise SystemExit("Run 3DGS in the RTX A5000 notebook terminal.")
    run = ROOT / "runs" / args.run_id
    config = read_config(run)
    modes = config["modes"]
    if args.ray_ratio:
        guided = f"guided-r{args.ray_ratio}"
        modes = (PAIRINGS[guided], guided)
    pairs = {key: pair for key, pair in config["comparison_pairs"].items() if set(pair) <= set(modes)}
    selected_guided = {mode: mode for mode in PAIRINGS if mode in modes}
    factories = make_prior_factories(np, torch, config, selected_guided, diagnostics=args.diagnostics)
    train_and_compare(np, torch, run, partial(readColmapSceneInfo, llffhold=0), modes=modes,
                      pairs=pairs, prior_factories=factories, iterations=args.iterations,
                      disable_density_control=args.disable_density_control, position_diagnostics=args.diagnostics)


if __name__ == "__main__":
    main()
