"""Fixed-initialization CUDA measurements using the existing Graphdeco training loop."""

from argparse import ArgumentParser
from contextlib import contextmanager, nullcontext, redirect_stderr, redirect_stdout
from functools import partial
import fcntl
from pathlib import Path
import shlex
from tempfile import mkdtemp
from time import perf_counter
from unittest.mock import patch

from final_validation import (COUNTS, E1, E2, E3, MODEL_NAMES, ROOT, SEEDS, SOURCE, STEPS,
                              code_manifest, environment, file_record, input_fingerprint,
                              json_file, relative, sha256, verify_scene, write_json)
from midpoint_view_count_pilot import fixed_extent_reader

ATTRIBUTES = ("_xyz", "_features_dc", "_features_rest", "_scaling", "_rotation", "_opacity")
EPSILON = 1e-12


def finite(torch, *tensors):
    if not torch.stack([torch.isfinite(tensor).all() for tensor in tensors]).all().item():
        raise FloatingPointError("Detected NaN or Inf in a tensor")


def options(scene_path, model_path):
    from arguments import ModelParams, OptimizationParams, PipelineParams

    parser = ArgumentParser()
    dataset = ModelParams(parser)
    optimization = OptimizationParams(parser)
    pipeline = PipelineParams(parser)
    args = parser.parse_args(["-s", str(scene_path), "-m", str(model_path), "-i", "images_4",
                              "--eval", "-r", "1", "--data_device", "cpu", "--iterations", str(STEPS[-1])])
    return dataset.extract(args), optimization.extract(args), pipeline.extract(args)


@contextmanager
def fixed_xyz(np, torch, original, rgb, adjusted, output, reference=None):
    from scene import GaussianModel

    create = GaussianModel.create_from_pcd

    def initialize(model, cloud, cameras, scale):
        np.testing.assert_array_equal(cloud.points, original)
        np.testing.assert_array_equal(np.rint(cloud.colors * 255).astype(np.uint8), rgb)
        create(model, cloud, cameras, scale)
        finite(torch, *(getattr(model, name) for name in ATTRIBUTES))
        with torch.no_grad():
            model._xyz.copy_(torch.as_tensor(adjusted, device=model._xyz.device))
        np.testing.assert_array_equal(model._xyz.detach().cpu().numpy(), adjusted)
        np.savez_compressed(output / "initial_attributes.npz", **{
            name: getattr(model, name).detach().cpu().numpy() for name in ATTRIBUTES
        })
        if reference is not None:
            verify_attributes(np, [reference, output / "initial_attributes.npz"])

    with patch.object(GaussianModel, "create_from_pcd", initialize):
        yield


def gradients(np, grad, displacement):
    norm_g = np.linalg.norm(grad, axis=-1)
    norm_d = np.linalg.norm(displacement, axis=-1)
    dot = (grad * displacement).sum(axis=-1)
    valid = (norm_g > EPSILON) & (norm_d > EPSILON)
    cosine = np.zeros_like(norm_g)
    cosine[valid] = np.clip(-dot[valid] / (norm_g[valid] * norm_d[valid]), -1., 1.)
    n = int(valid.sum())
    summary = {
        "valid_gradient_fraction": float((norm_g > EPSILON).mean()),
        "stationary_gaussian_fraction": float((norm_d <= EPSILON).mean()),
        "valid_cosine_count": n,
        "positive_fraction": float((cosine[valid] > 0).mean()) if n else None,
        "negative_fraction": float((cosine[valid] < 0).mean()) if n else None,
        "zero_fraction": float((cosine[valid] == 0).mean()) if n else None,
        "mean_cosine": float(cosine[valid].mean()) if n else None,
        "median_cosine": float(np.median(cosine[valid])) if n else None,
        "first_order_delta": float(dot.sum()),
        "movement_mean": float(norm_d.mean()), "movement_median": float(np.median(norm_d)),
        "gradient_norm_mean": float(norm_g.mean()), "gradient_norm_median": float(np.median(norm_g)),
    }
    return {"cosine": cosine, "valid_cosine": valid, "gradient_norm": norm_g,
            "displacement_norm": norm_d, "first_order_point": dot}, summary


def check_cameras(cameras, names, resolution):
    if [camera.image_name for camera in cameras] != names or any(
        [camera.image_width, camera.image_height] != resolution for camera in cameras
    ):
        raise ValueError("Camera order or resolution mismatch")


def measure_alignment(np, torch, root, output, reader, kitchen):
    import train as trainer
    from scene import GaussianModel, Scene, sceneLoadTypeCallbacks

    start = perf_counter()
    saved = {}
    for label in MODEL_NAMES:
        with np.load(root / E1 / label / "positions.npz") as arrays:
            saved[label] = dict(arrays)
    primary = saved["single_scene"]
    original, rgb = primary["original"], primary["rgb"]
    for arrays in saved.values():
        np.testing.assert_array_equal(original, arrays["original"])
        np.testing.assert_array_equal(rgb, arrays["rgb"])
    dataset, opt, pipe = options(ROOT / kitchen["scene"], output / "initial_scene")
    Path(dataset.model_path).mkdir()
    model = GaussianModel(dataset.sh_degree)
    with (patch.dict(sceneLoadTypeCallbacks, {"Colmap": reader}),
          fixed_xyz(np, torch, original, rgb, original, output)):
        scene = Scene(dataset, model, shuffle=False)

    cameras = scene.getTrainCameras()
    names = kitchen["training_views"]
    check_cameras(cameras, names, kitchen["resolution"])
    check_cameras(scene.getTestCameras(), kitchen["held_out_views"], kitchen["resolution"])
    bg = torch.zeros(3, device="cuda")

    def loss(camera):
        image = trainer.render(camera, model, pipe, bg, use_trained_exp=False,
                               separate_sh=trainer.SPARSE_ADAM_AVAILABLE)["render"]
        if camera.alpha_mask is not None:
            image = image * camera.alpha_mask.cuda()
        target = camera.original_image.cuda()
        l1 = trainer.l1_loss(image, target)
        ssim = trainer.training_ssim(image, target)
        value = (1 - opt.lambda_dssim) * l1 + opt.lambda_dssim * (1 - ssim)
        finite(torch, value)
        return value, l1, ssim

    grad, baseline = [], []
    for camera in cameras:
        value, l1, ssim = loss(camera)
        derivative, = torch.autograd.grad(value, model.get_xyz)
        finite(torch, derivative)
        grad.append(derivative.detach().cpu().numpy())
        baseline.append([value.item(), l1.item(), ssim.item()])
    grad = np.asarray(grad, dtype=np.float64)
    average = grad.mean(axis=0)
    all_gradients = np.concatenate([grad, average[None]], axis=0)
    comparison = {}
    for name, view_gradient in zip(names, grad, strict=True):
        _, summary = gradients(np, view_gradient, -average)
        comparison[name] = {**summary, "gradient_rmse_vs_mean": float(np.sqrt(
            np.mean((view_gradient - average)**2)))}
    matrix = grad.reshape(len(grad), -1)
    norms = np.linalg.norm(matrix, axis=1)
    denom = norms[:, None] * norms[None, :]
    pairwise = np.divide(matrix @ matrix.T, denom, where=denom > EPSILON, out=np.zeros_like(denom))
    write_json(output / "gradient_view_agreement.json", {
        "image_names": names, "per_view_vs_mean": comparison,
        "flattened_pairwise_cosine": np.clip(pairwise, -1, 1).tolist(),
    })

    base = np.asarray(baseline)
    results = {}
    for label, arrays in saved.items():
        folder = output / label
        folder.mkdir()
        result = {}
        for mode, endpoint in (("NCSN", arrays["score_on_raw"]), ("Random", arrays["random_xyz"])):
            displacement = endpoint.astype(np.float64) - original
            diagnostics = [gradients(np, g, displacement) for g in all_gradients]
            distribution = {key: np.stack([arrays[key] for arrays, _ in diagnostics]) for key in diagnostics[0][0]}
            np.savez_compressed(folder / f"{mode}_vectors.npz", xyz_original=original, xyz_end=endpoint,
                                gradient=all_gradients, displacement=displacement,
                                view_names=names + ["mean_8"], **distribution)
            conditions = []
            with torch.no_grad():
                for alpha in (0., .1, 1.):
                    coordinates = (original + alpha * displacement).astype(original.dtype)
                    model._xyz.copy_(torch.as_tensor(coordinates, device="cuda"))
                    values = np.asarray([[part.item() for part in loss(camera)] for camera in cameras])
                    if alpha == 0:
                        np.testing.assert_allclose(values, base, rtol=0, atol=2e-7)
                    change = values[:, 0] - base[:, 0]
                    conditions.append({
                        "alpha": alpha, "mean_loss": float(values[:, 0].mean()),
                        "mean_delta_loss": float(change.mean()),
                        "first_order_predicted_delta": alpha * diagnostics[-1][1]["first_order_delta"],
                        "per_view": {name: {"loss": float(row[0]), "l1": float(row[1]),
                                            "ssim": float(row[2]), "delta_loss": float(delta),
                                            "first_order_predicted_delta": alpha * diag["first_order_delta"]}
                                     for name, row, delta, (_, diag) in zip(names, values, change, diagnostics[:-1],
                                                                           strict=True)},
                    })
            result[mode] = {"gradient_alignment": {
                name: record for name, (_, record) in zip(names + ["mean_8"], diagnostics, strict=True)
            }, "loss": conditions}
        results[label] = result
    write_json(output / "alignment.json", {
        "seed": 0, "epsilon": EPSILON, "inputs": names, "loss": "0.8 L1 + 0.2 (1 - SSIM)",
        "ssim_implementation": "fused_ssim" if trainer.FUSED_SSIM_AVAILABLE else "Graphdeco torch SSIM",
        "seconds": perf_counter() - start, "results": results,
    })


class TrainingTrace:
    """Use the vendor's existing hooks to record camera order and check training state."""

    def __init__(self, torch, names, resolution):
        self.torch = torch
        self.names = names
        self.resolution = resolution
        self.views = []
        self.density = []

    def start(self, scene, model, opt):
        cameras = scene.getTrainCameras()
        if sorted(camera.image_name for camera in cameras) != self.names or any(
            [camera.image_width, camera.image_height] != self.resolution for camera in cameras
        ):
            raise ValueError("Unexpected training sample")
        return 0, cameras.copy(), list(range(len(cameras)))

    def density_rng(self, iteration):
        return nullcontext()

    def after_step(self, iteration, scene, model, stack, indices):
        parameters = [getattr(model, attr) for attr in ATTRIBUTES] + [model._exposure]
        finite(self.torch, *parameters)
        if not len(model.get_xyz):
            raise ValueError("Training removed every Gaussian")
        return False


def evaluate(np, torch, dataset, opt, pipe, reader, test, resolution, output):
    from gaussian_renderer import render
    from scene import Scene, GaussianModel, sceneLoadTypeCallbacks
    from train import SPARSE_ADAM_AVAILABLE
    from utils.image_utils import psnr
    from utils.loss_utils import ssim
    from PIL import Image

    start = perf_counter()
    model = GaussianModel(dataset.sh_degree, opt.optimizer_type)
    with patch.dict(sceneLoadTypeCallbacks, {"Colmap": reader}):
        scene = Scene(dataset, model, load_iteration=STEPS[0], shuffle=False)
    cameras = scene.getTestCameras()
    check_cameras(cameras, test, resolution)
    bg = torch.zeros(3, device="cuda")
    convergence, per_view = [], {}
    for iteration in STEPS:
        cloud = output / "model/point_cloud" / f"iteration_{iteration}" / "point_cloud.ply"
        if iteration != STEPS[0]:
            model.load_ply(str(cloud), False)
        finite(torch, *(getattr(model, name) for name in ATTRIBUTES))
        scores = []
        for index, camera in enumerate(cameras):
            image = render(camera, model, pipe, bg, use_trained_exp=False,
                           separate_sh=SPARSE_ADAM_AVAILABLE)["render"]
            finite(torch, image)
            # Graphdeco render.py uses torchvision.save_image with this round-to-byte rule.
            prediction = image.mul(255).add_(.5).clamp_(0, 255).to(torch.uint8)
            target = camera.original_image[:3].cuda().mul(255).add_(.5).clamp_(0, 255).to(torch.uint8)
            pred_float = prediction.float().div_(255).contiguous()
            target_float = target.float().div_(255).contiguous()
            pair = torch.stack((psnr(pred_float[None], target_float[None]).mean(), ssim(pred_float, target_float)))
            finite(torch, pair)
            scores.append(pair)
            if iteration == STEPS[-1]:
                folder = output / "model/test" / f"ours_{iteration}"
                filename = f"{index:05d}.png"
                for name, pixels in (("renders", prediction), ("gt", target)):
                    directory = folder / name
                    directory.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(pixels.permute(1, 2, 0).cpu().numpy()).save(directory / filename)
                peak, structural = pair.tolist()
                per_view[camera.image_name] = {"PSNR": peak, "SSIM": structural, "filename": filename}
        average = torch.stack(scores).double().mean(dim=0).tolist()
        convergence.append({"iteration": iteration, "PSNR": average[0], "SSIM": average[1],
                            "gaussians": len(model.get_xyz), "ply": file_record(cloud)})
    return convergence, per_view, perf_counter() - start


def train_arm(np, torch, output, scene, original, rgb, adjusted, seed, reader, train, test, resolution, reference):
    import train as trainer
    from scene import sceneLoadTypeCallbacks
    from utils.general_utils import safe_state
    from guided_densification import tensors_from_capture

    dataset, opt, pipe = options(scene, output / "model")
    log_writer = trainer.training_report
    trace = TrainingTrace(torch, train, resolution)

    def checked_loss(writer, iteration, l1, loss, l1_function, elapsed, tests, scene, *render_args):
        model = scene.gaussians
        gradients = [getattr(model, key).grad for key in ATTRIBUTES]
        finite(torch, loss, *(grad for grad in gradients if grad is not None))
        return log_writer(writer, iteration, l1, loss, l1_function, elapsed, tests, scene, *render_args)

    torch.cuda.empty_cache()
    start = perf_counter()
    with (patch.dict(sceneLoadTypeCallbacks, {"Colmap": reader}),
          patch.object(trainer, "training_report", checked_loss),
          fixed_xyz(np, torch, original, rgb, adjusted, output, reference)):
        stream = trainer.sys.stdout
        try:
            safe_state(False, seed)
            trainer.training(dataset, opt, pipe, [], list(STEPS), [STEPS[-1]], None, -1, fork_control=trace)
        finally:
            trainer.sys.stdout = stream
    torch.cuda.synchronize()
    training_seconds = perf_counter() - start
    if len(trace.views) != STEPS[-1] or set(trace.views) != set(train):
        raise ValueError("Incomplete or mismatched training camera trace")
    checkpoint = output / "model" / f"chkpnt{STEPS[-1]}.pth"
    allowed = [np.core.multiarray.scalar, np.dtype, type(np.dtype("float64"))]
    with torch.serialization.safe_globals(allowed):
        capture, iteration = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if iteration != STEPS[-1]:
        raise ValueError("Checkpoint iteration does not match")
    finite(torch, *tensors_from_capture(capture).values(), *capture[7:10])
    optimizer_state = capture[10]["state"]
    moments = [value for params in optimizer_state.values() for value in params.values()
               if isinstance(value, torch.Tensor)]
    finite(torch, *moments)
    with torch.no_grad(), torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
        convergence, per_view, evaluation_seconds = evaluate(np, torch, dataset, opt, pipe, reader,
                                                             test, resolution, output)
    write_json(output / "metrics.json", {
        "seed": seed, "training_seconds": training_seconds, "evaluation_seconds": evaluation_seconds,
        "settings": {"dataset": vars(dataset), "optimization": vars(opt), "pipeline": vars(pipe)},
        "camera_sequence": trace.views, "densification": trace.density, "convergence": convergence,
        "per_view": per_view, "checkpoint": file_record(checkpoint), "post_final_density_gaussians": len(capture[1]),
    })


def verify_attributes(np, paths, *, compare_views=False):
    with np.load(paths[0]) as baseline:
        for path in paths[1:]:
            with np.load(path) as current:
                for name in ATTRIBUTES if compare_views else ATTRIBUTES[1:]:
                    np.testing.assert_array_equal(baseline[name], current[name])


def checked_stage(directory, fingerprint, execute):
    pointer = directory / "completed.json"
    if pointer.exists():
        record = json_file(pointer)
        if record["input_fingerprint"] != fingerprint:
            raise ValueError(f"Existing GPU result uses another protocol: {directory}")
        return ROOT / record["attempt"]
    path = Path(mkdtemp(prefix="attempt_", dir=directory))
    print(f"Running {relative(path)}", flush=True)
    with (path / "run.log").open("x", buffering=1) as stream:
        with redirect_stdout(stream), redirect_stderr(stream):
            execute(path)
    write_json(pointer, {"attempt": relative(path), "input_fingerprint": fingerprint})
    return path


def verify_inputs(np, reader, root, config):
    if config["code"] != code_manifest():
        raise ValueError("Prepared source/extension hashes differ from the current files")
    for path, digest in config["prepared_files"].items():
        if sha256(ROOT / path) != digest:
            raise ValueError(f"Prepared scene or position file changed: {path}")
    for record in config["checkpoints"].values():
        if sha256(ROOT / record["path"]) != record["sha256"]:
            raise ValueError("Prepared NCSN checkpoint hash differs")
    kitchen, bonsai = config["kitchen"], config["bonsai"]
    with np.load(root / E1 / "single_scene/positions.npz") as saved:
        verify_scene(np, reader, ROOT / kitchen["scene"], kitchen["training_views"], kitchen["held_out_views"],
                     saved["original"], saved["rgb"])
    for scene in (kitchen, {**bonsai, "scene": bonsai["splits"]["255"]["scene"]}):
        for name, digest in scene["image_sha256"].items():
            if sha256(ROOT / scene["scene"] / "images_4" / name) != digest:
                raise ValueError(f"RGB content changed for {name}")
    previous = set()
    for count in COUNTS:
        scene = bonsai["splits"][str(count)]
        train = set(scene["training_views"])
        if len(train) != count or not previous < train or train & set(bonsai["held_out_views"]):
            raise ValueError(f"Bonsai {count}: split is not strictly nested and disjoint")
        previous = train
        for name in train | set(bonsai["held_out_views"]):
            path = ROOT / scene["scene"] / "images_4" / name
            if path.resolve() != (ROOT / bonsai["splits"]["255"]["scene"] / "images_4" / name).resolve():
                raise ValueError(f"Bonsai {count}: RGB target changed for {name}")


def run_gpu(np, torch, root, reader):
    config = json_file(root / "config.json")
    with (root / "gpu.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        start = perf_counter()
        log = Path(mkdtemp(prefix="gpu_", dir=root / "audit"))
        print(f"GPU invocation {relative(log)}", flush=True)
        write_json(log / "environment.json", environment(np, torch))
        verify_inputs(np, reader, root, config)
        # Persist an environment-specific fingerprint for comparable timings and retries.
        env = json_file(log / "environment.json")
        protocol = {**config, "gpu_runtime": {key: env[key] for key in ("torch", "cuda_build", "gpu", "numpy", "python")}}
        fingerprint = input_fingerprint(protocol)
        kitchen, bonsai = config["kitchen"], config["bonsai"]
        k_reader = partial(fixed_extent_reader, original_reader=reader, extent=kitchen["fixed_extent"])
        b_reader = partial(fixed_extent_reader, original_reader=reader, extent=bonsai["fixed_extent"])
        alignment = checked_stage(root / E1, fingerprint,
                                  lambda output: measure_alignment(np, torch, root, output, k_reader, kitchen))

        def run_pair(directory, scene, names, metadata, scene_reader, modes, seed, init_path, reference=None):
            with np.load(init_path) as saved:
                arrays = {key: saved[key] for key in ("A", "rgb", *modes[1:])}
            verify_scene(np, reader, scene, names, metadata["held_out_views"], arrays["A"], arrays["rgb"])
            paths = []
            for mode in modes:
                folder = directory / mode
                folder.mkdir(exist_ok=True)
                paths.append(checked_stage(folder, fingerprint, lambda output: train_arm(
                    np, torch, output, scene, arrays["A"], arrays["rgb"], arrays[mode], seed, scene_reader,
                    names, metadata["held_out_views"], metadata["resolution"], reference)))
                if reference is None:
                    reference = paths[-1] / "initial_attributes.npz"
            verify_attributes(np, [path / "initial_attributes.npz" for path in paths])
            records = [json_file(path / "metrics.json") for path in paths]
            if any(row["camera_sequence"] != records[0]["camera_sequence"] for row in records):
                raise ValueError("Paired camera sample orders differ")
            return paths

        kitchen_attributes = alignment / "initial_attributes.npz"
        for label in MODEL_NAMES:
            for seed in SEEDS:
                path = root / E2 / label / f"seed_{seed}"
                arms = run_pair(path, ROOT / kitchen["scene"], kitchen["training_views"], kitchen, k_reader,
                                ("A", "B", "C", "D"), seed, path / "positions.npz", kitchen_attributes)
                verify_attributes(np, [kitchen_attributes, *(arm / "initial_attributes.npz" for arm in arms)])
        reference = {}
        for count in COUNTS:
            split = bonsai["splits"][str(count)]
            for seed in SEEDS:
                directory = root / E3 / f"views_{count}/seed_{seed}"
                init_path = root / E3 / f"initializations/seed_{seed}/positions.npz"
                arms = run_pair(directory, ROOT / split["scene"], split["training_views"], bonsai, b_reader,
                                ("A", "B"), seed, init_path, reference.get((seed, "A")))
                for mode, arm in zip(("A", "B"), arms, strict=True):
                    attributes = arm / "initial_attributes.npz"
                    baseline = reference.setdefault((seed, mode), attributes)
                    verify_attributes(np, [baseline, attributes], compare_views=True)
        write_json(log / "completion.json", {
            "seconds": perf_counter() - start, "fingerprint": fingerprint,
            "command": shlex.join(env["command"]), "E1": 2, "E2": 24, "E3": 24,
        })
