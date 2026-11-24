"""CPU checks for legacy NCSN backpropagation and the adaptive sampler."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory, mkdtemp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_b0_smoke import ROOT, configure_local_dependencies, summarize
from run_bonsai_anisotropic_comparison import (
    STEPS_PER_LEVEL, STEP_FACTOR, check_covariance, generate, shape_noise,
)
from run_bonsai_refinement_comparison import BASE, RAY_RUN, SCORE_RUN, read_config, write_json


def check_backward(torch, points, rays):
    from run_ncsn_isotropic_toy import ToyScoreNetwork

    results = {}
    for path, feature_dim, ratio in (
        (SCORE_RUN / "coordinates_only.pth", 7, 1.),
        (RAY_RUN / "E1-isotropic-matched.pth", 3, 1.),
        (RAY_RUN / "E2-anisotropic-r2.pth", 3, 2.),
    ):
        model = ToyScoreNetwork(feature_dim=feature_dim)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        features = rays if feature_dim == 3 else torch.zeros(len(points), 7)
        rng = torch.Generator().manual_seed(9)
        sigma = torch.tensor([.02, .05, .10, .20]).repeat(len(points) // 4)[:, None]
        noise = torch.randn(points.shape, generator=rng)
        noisy = (points + sigma * shape_noise(noise, rays, ratio)).requires_grad_()
        prediction = model(noisy, sigma, features)
        loss = (prediction - noise).square().sum(-1).mean()
        loss.backward()
        gradients = [noisy.grad, *(p.grad for p in model.parameters())]
        assert all(grad is not None and torch.isfinite(grad).all() for grad in gradients)
        assert all(grad.norm() > 0 for grad in gradients)
        results[path.stem] = {"DSM": loss.item(), "input_gradient_norm": noisy.grad.norm().item()}
    return results


def check_sampling(np, torch):
    from ncsn.geometry import PinholeCamera, bearing_confidence

    def camera(center):
        return PinholeCamera(np.eye(3), -np.asarray(center), np.array([64., 64.]),
                             np.array([32., 32.]), 64, 64)

    point = np.array([[0., 0., 5.]], dtype=np.float32)
    left, right = camera([-1., 0., 0.]), camera([1., 0., 0.])
    assert bearing_confidence(point, [left, left])[0] < 1e-12
    assert bearing_confidence(point, [left, right])[0] > 0

    class VisibleCamera:
        def project(self, points):
            return None, None, np.ones(len(points), dtype=bool)

    class ConstantNoise(torch.nn.Module):
        def forward(self, points, sigma, rays):
            return torch.ones_like(points)

    xyz = np.zeros((3, 3), dtype=np.float32)
    rays = torch.tensor([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
    center = np.zeros(3, dtype=np.float32)
    bounds = np.array([[-100.] * 3, [100.] * 3])
    cameras = [VisibleCamera(), VisibleCamera()]
    gate = np.array([0., .25, 1.], dtype=np.float32)
    sigma = .2
    h = STEP_FACTOR * sigma ** 2

    for ratio in (1., 2.):
        def sample(model, gate=None):
            points, trace = generate(np, torch, model, ratio, xyz, cameras, rays, center, 1.,
                                     bounds, [sigma], gate=gate)
            assert all(row["proposal_acceptance"] == 1 for row in trace)
            assert np.isfinite(points).all()
            return points

        diffusion = sample(None)
        adaptive_diffusion = sample(None, gate)
        baseline = sample(ConstantNoise())
        adaptive = sample(ConstantNoise(), gate)
        # Closed-form drift from A @ score with score = -A**(-1/2) @ 1 / sigma.
        expected_drift = (-STEPS_PER_LEVEL * h / (2 * sigma)
                          * shape_noise(torch.ones_like(rays), rays, ratio)).numpy()
        np.testing.assert_allclose(baseline - diffusion, expected_drift, atol=2e-7)
        np.testing.assert_allclose(adaptive_diffusion, diffusion * np.sqrt(gate[:, None]), atol=2e-7)
        np.testing.assert_allclose(adaptive - adaptive_diffusion, expected_drift * gate[:, None], atol=2e-7)
        np.testing.assert_array_equal(baseline, sample(ConstantNoise(), np.ones(3)))
        np.testing.assert_array_equal(adaptive[0], xyz[0])
    return {"ratios": [1, 2], "gate_values": gate.tolist(), "analytic_drift_and_diffusion": "passed",
            "bearing_conditioning": "passed"}


def check_render_guided(np, torch):
    from run_bonsai_render_guided import DIRECTION_NORM_MIN, PILOT, PositionPrior, REFERENCE
    from run_ncsn_isotropic_toy import ToyScoreNetwork

    config = read_config(REFERENCE)
    results = {}
    with np.load(REFERENCE / "initial_centers.npz") as arrays, TemporaryDirectory() as directory:
        rays = torch.from_numpy(arrays["anchor_rays"][:32])
        center = torch.tensor(config["normalization_center"])
        scale = config["normalization_scale"]
        for mode, ratio in (("E2-ray-isotropic", 1.), ("E3-ray-anisotropic-r2", 2.)):
            checkpoint = ROOT / config["checkpoints"][mode]["path"]
            model = ToyScoreNetwork(feature_dim=3)
            model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
            xyz = torch.nn.Parameter(torch.from_numpy(arrays[mode][:32].copy()))
            other = torch.nn.Parameter(torch.tensor(1.))
            optimizer = torch.optim.Adam([xyz, other], lr=1e-3)
            trace = Path(directory) / f"trace-{ratio}.jsonl"
            prior = PositionPrior(torch, model, rays, center, scale, ratio, PILOT, trace)
            assert prior.active(10) and not prior.active(510)
            surrogate_render_loss = (other * xyz.sum(dim=1)).square().mean()
            render_grad, other_grad = torch.autograd.grad(surrogate_render_loss, (xyz, other), retain_graph=True)
            position_loss = prior.loss(xyz, 10)
            assert not prior.target.requires_grad
            expected_grad = PILOT["weight"] * (xyz.detach() - prior.target) / len(xyz)
            assert torch.isfinite(expected_grad).all() and expected_grad.norm() > 0
            (surrogate_render_loss + position_loss).backward()
            torch.testing.assert_close(xyz.grad, render_grad + expected_grad)
            torch.testing.assert_close(other.grad, other_grad)
            assert all(parameter.grad is None and not parameter.requires_grad for parameter in model.parameters())
            prior.observe_gradient(xyz)
            optimizer.step()
            assert optimizer.state[xyz]["step"].item() == 1
            with torch.no_grad():
                prior.record_step(xyz)
            report = json.loads(trace.read_text())
            assert report["adam_move_mean_world"] > 0
            # Re-run on the same initial positions and check the optional per-row diagnostics.
            xyz_diag = torch.nn.Parameter(torch.from_numpy(arrays[mode][:32].copy()))
            diagnostic_trace = Path(directory) / f"ratio-{ratio}" / "position_prior.jsonl"
            diagnostic_trace.parent.mkdir()
            diagnostic = PositionPrior(torch, model, rays, center, scale, ratio, PILOT, diagnostic_trace,
                                       diagnostics=True)
            position_loss = diagnostic.loss(xyz_diag, 10)
            delta = diagnostic.target - diagnostic.before
            synthetic_gradient = delta.clone()
            synthetic_gradient[1] *= -1
            synthetic_gradient[2] = DIRECTION_NORM_MIN / 100
            synthetic_gradient[3] = 0
            surrogate_loss = (xyz_diag * synthetic_gradient).sum()
            render_grad, = torch.autograd.grad(surrogate_loss, xyz_diag, retain_graph=True)
            assert xyz_diag.grad is None
            (surrogate_loss + position_loss).backward()
            torch.testing.assert_close(xyz_diag.grad, render_grad - PILOT["weight"] * delta / len(delta))
            raster_active = torch.arange(len(delta)) < 16
            diagnostic.observe_gradient(xyz_diag, render_grad=render_grad, raster_active=raster_active,
                                        train_view="synthetic", render_loss=surrogate_loss.item())
            diag_optimizer = torch.optim.Adam([xyz_diag], lr=1e-3)
            diag_optimizer.step()
            with torch.no_grad():
                diagnostic.observe_losses(surrogate_loss.item(), (xyz_diag * synthetic_gradient).sum().item(),
                                          position_loss.item(), xyz_diag)
            diagnostic.record_step(xyz_diag)
            diag_report = json.loads(diagnostic_trace.read_text())
            with np.load(diagnostic_trace.parent / diag_report["details"]) as detail:
                np.testing.assert_array_equal(detail["valid_direction"][2:4], [False, False])
                np.testing.assert_allclose(detail["cosine"][:2], [-1, 1], atol=1e-6)
                np.testing.assert_array_equal(detail["render_grad_world"], render_grad.numpy())
                np.testing.assert_allclose(detail["prior_to_render_grad_norm_ratio"],
                                           detail["prior_grad_norm"] / (detail["render_grad_norm"] + DIRECTION_NORM_MIN))
                np.testing.assert_allclose(detail["after_world"] - detail["before_world"], detail["adam_move_world"])
                np.testing.assert_allclose(detail["delta_target_norm_world"] ** 2,
                                           detail["delta_target_ray_parallel_signed"] ** 2
                                           + detail["delta_target_ray_perpendicular_norm"] ** 2, atol=1e-7)
            assert diag_report["direction_groups"]["all"]["valid_count"] == 30
            assert diag_report["direction_groups"]["raster_active"]["valid_count"] == 14
            assert diag_optimizer.state[xyz_diag]["step"].item() == 1
            np.testing.assert_allclose(diag_report["fixed_target_prior_loss_after_adam"],
                                       .5 * PILOT["weight"] * (xyz_diag.detach() - diagnostic.target).square()
                                       .sum(-1).mean().item())
            results[mode] = {**report, "diagnostics_cpu": diag_report}
    return results


def check_prior_schedule(torch):
    from run_bonsai_prior_schedule import DEFAULT_SCHEDULES, LEGACY, optimization_options, resolve_plan, source_manifest
    from run_bonsai_render_guided import PositionPrior

    config = read_config(LEGACY)
    _, events = optimization_options(1000)
    config.update(schedules={"A0": None, "A1": [1, 50], "A2": [1, 200], "A3": [1, events[0] - 1],
                             "legacy": [1, config["prior"]["last"]]},
                  scene_sha256=source_manifest(config))
    schedules = (*DEFAULT_SCHEDULES, "legacy")
    plan, pairs, _, events = resolve_plan(config, schedules, (1, 2), 1000, False, None)
    assert events == [600, 700, 800, 900, 1000]
    assert len(pairs) == 8
    expected = {"A0": [], **{name: list(range(10, last + 1, 10)) for name, last in (
        ("A1", 50), ("A2", 200), ("A3", 590), ("legacy", 500))}}
    for mode, spec in plan.items():
        assert spec["expected_prior_iterations"] == expected[spec["schedule"]]
        assert spec["initial_ply_sha256"] == plan[f"A0-r{spec['ray_ratio']}"]["initial_ply_sha256"]
        if spec["prior"]:
            prior = PositionPrior(torch, torch.nn.Identity(), None, None, None, spec["ray_ratio"], spec["prior"], None)
            assert [step for step in range(1000) if prior.active(step)] == expected[spec["schedule"]]
    short, _, _, short_density = resolve_plan(config, ("A0", "A1"), (2,), 30, False, None)
    assert short["A1-r2"]["expected_prior_iterations"] == [10, 20] and short_density == []
    late, _, _, _ = resolve_plan(config, ("custom",), (1,), 1000, False, (511, 599))
    assert late["custom-r1"]["expected_prior_iterations"] == list(range(520, 600, 10))
    off, _, _, off_events = resolve_plan(config, schedules, (1, 2), 1000, True, None)
    assert off == plan and off_events == []
    try:
        resolve_plan(config, ("custom",), (1,), 1000, False, (590, 600))
    except ValueError as error:
        assert "first densification (600)" in str(error)
    else:
        raise AssertionError("The planner allowed a prior step during densification")
    return {"updates_by_schedule": expected, "density_iterations": events, "custom_and_safety_boundary": "passed"}


def check_gradient_agreement(torch):
    from run_bonsai_render_guided import DIRECTION_NORM_MIN, PILOT, PositionPrior

    class ConstantScore(torch.nn.Module):
        def forward(self, coordinates, sigma, rays):
            return -rays

    rays = torch.tensor([[1., 0., 0.]] * 6, dtype=torch.float64)
    rays[-1] = 0
    render_grad = torch.tensor([[-1., 0., 0.], [1., 0., 0.], [0., 1., 0.], [-3., 4., 0.],
                                [-DIRECTION_NORM_MIN / 2, 0., 0.], [-1., 0., 0.]], dtype=rays.dtype)
    expected = {"original": [1., 1., 1., 1., 1., 1.], "hard": [1., 0., 1., 1., 0., 0.],
                "soft": [1., 0., 0., .6, 0., 0.]}
    summary = {}
    for mode, weights in expected.items():
        xyz = torch.nn.Parameter(torch.zeros_like(rays))
        settings = dict(PILOT, agreement=mode, last=50)
        prior = PositionPrior(torch, ConstantScore(), rays, xyz.new_zeros(3), 1., 1., settings, None)
        assert prior.active(10) and not prior.active(51)
        optimize = torch.optim.Adam([xyz], lr=1e-3)
        control = torch.nn.Parameter(xyz.detach().clone())
        optimize_control = torch.optim.Adam([control], lr=1e-3)
        for parameter, optimizer in ((xyz, optimize), (control, optimize_control)):
            parameter.grad = torch.ones_like(parameter)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        render_loss = (xyz * render_grad).sum()
        render, = torch.autograd.grad(render_loss, xyz, retain_graph=True)
        pos_loss = prior.loss(xyz, 10, render_grad=render)
        (render_loss + pos_loss).backward()
        expected_weight = xyz.new_tensor(weights)
        torch.testing.assert_close(prior.gate_weights, expected_weight)
        torch.testing.assert_close(prior.cosine[:4], xyz.new_tensor([1., -1., 0., .6]))
        assert not prior.valid_direction[4:].any() and not prior.gate_weights.requires_grad
        raw = (prior.before - prior.target) / len(xyz)
        control.grad = render + raw * expected_weight[:, None]
        torch.testing.assert_close(xyz.grad, control.grad)
        torch.testing.assert_close(xyz.grad[expected_weight == 0], render[expected_weight == 0])
        optimize.step()
        optimize_control.step()
        torch.testing.assert_close(xyz, control)
        assert optimize.state[xyz]["step"].item() == 2
        for wrong in (render[:-1], render.float(), torch.empty_like(render, device="meta")):
            try:
                prior.loss(xyz, 10, render_grad=wrong)
            except RuntimeError as error:
                assert "current XYZ rendering gradient" in str(error)
            else:
                raise AssertionError("Misaligned XYZ rendering gradient accepted")
        summary[mode] = weights
    return {"weights": summary, "activation": [10, 20, 30, 40, 50],
            "zeroed_rows_match_render_only_gradient": True, "same_adam_step_with_existing_moments": True,
            "invalid_gradient_shape_dtype_device_rejected": True}


def check_legacy(np, torch, iso, ray):
    results = {}
    iso_run, ray_run = ROOT / "runs" / iso, ROOT / "runs" / ray
    for actual, original in ((iso_run, BASE), (ray_run, RAY_RUN)):
        with np.load(actual / "initial_centers.npz") as got, np.load(original / "initial_centers.npz") as saved:
            assert set(got.files) == set(saved.files)
            differences = {}
            for key in saved.files:
                np.testing.assert_allclose(got[key], saved[key], rtol=1e-6, atol=2e-6)
                differences[key] = float(np.max(np.abs(got[key] - saved[key])))
        results[actual.name] = {"center_max_abs_differences_world": differences}

    for directory, modes in (
        (BASE / "gpu-1negyayk", ("B1-random", "E1-isotropic")),
        (RAY_RUN / "gpu-re_o2g9l", ("E1-isotropic-matched", "E2-anisotropic-r2")),
    ):
        archived = json.loads((directory / "comparison.json").read_text())["results"]
        for mode in modes:
            metrics = summarize(directory / mode, np, iterations=1000, held_out_count=37)
            for key in ("PSNR", "SSIM", "final_gaussians"):
                np.testing.assert_allclose(metrics[key], archived[mode][key], rtol=1e-6, atol=1e-7)
            results[mode] = {key: metrics[key] for key in ("PSNR", "SSIM", "final_gaussians")}
    return results


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-preparations", nargs=2, metavar=("B1_E1_RUN", "RAY_RUN"),
                        help="Also compare fresh CPU preparation and rescore stored GPU renders")
    args = parser.parse_args()
    np = configure_local_dependencies()
    import torch

    torch.set_num_threads(1)
    with np.load(RAY_RUN / "initial_centers.npz") as saved:
        points, rays = (torch.from_numpy(saved[key][:32]) for key in ("B1", "anchor_rays"))
    config = read_config(RAY_RUN)
    points = (points - torch.tensor(config["normalization_center"])) / config["normalization_scale"]
    run = Path(mkdtemp(dir=ROOT / "runs", prefix="NCSN-refinement-smoke-"))
    print(f"Smoke run: {run}", flush=True)
    environment = {"python": sys.version.split()[0], "torch": torch.__version__, "numpy": np.__version__,
                   "cuda_visible": torch.cuda.is_available(), "device": "cpu", "threads": torch.get_num_threads()}
    try:
        results = {"forward_backward": check_backward(torch, points, rays),
                   "render_guided_cpu_surrogate": check_render_guided(np, torch),
                   "prior_schedule": check_prior_schedule(torch),
                   "gradient_agreement": check_gradient_agreement(torch),
                   "sampling": check_sampling(np, torch), "covariance": check_covariance(torch)}
        if args.legacy_preparations:
            results["legacy"] = check_legacy(np, torch, *args.legacy_preparations)
    except Exception as error:
        write_json(run / "results.json", {"status": "failed", "environment": environment, "error": repr(error)})
        raise
    write_json(run / "results.json", {"status": "passed", "environment": environment, **results})
    print(f"CPU checks passed: {run / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
