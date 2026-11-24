"""Compare isotropic coordinate denoising with and without projected RGB on bonsai."""

import hashlib
import json
from pathlib import Path
import runpy
import sys
from tempfile import mkdtemp
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_b0_smoke import ROOT, SOURCE, configure_local_dependencies
sys.path.insert(0, str(ROOT))

B0 = ROOT / "runs/B0-bonsai-pilot-nk7zmog6"
DATA = ROOT / "data/mipnerf360/bonsai"
GEOMETRY = ROOT / "runs/geometry-bonsai-1da9n94q/results.json"
TRAIN_POINTS, TEST_POINTS = 4_096, 2_048
TRAIN_NOISE_REPEATS, TEST_NOISE_REPEATS = 8, 4
NOISE_LEVELS = (0.02, 0.05, 0.10, 0.20)
MODES = ("coordinates_only", "projected_rgb")
STEPS, BATCH_SIZE, LEARNING_RATE = 3_000, 256, 0.001


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def load_views(np):
    from PIL import Image
    from ncsn.geometry import PinholeCamera

    names = json.loads(GEOMETRY.read_text())["views"]
    split = json.loads((B0 / "config.json").read_text())
    if not set(names) <= set(split["training_views"]) or set(names) & set(split["held_out_views"]):
        raise ValueError("Conditioning views must come from the B0 training split")

    colmap = runpy.run_path(str(SOURCE / "scene/colmap_loader.py"))
    sparse = DATA / "sparse/0"
    intrinsics = colmap["read_intrinsics_binary"](sparse / "cameras.bin")
    images = colmap["read_extrinsics_binary"](sparse / "images.bin")
    by_name = {image.name: image for image in images.values()}
    views = []
    for name in names:
        image = by_name[name]
        with Image.open(DATA / "images_4" / name) as pixels:
            camera = PinholeCamera.from_colmap(intrinsics[image.camera_id], image, pixels.size)
            rgb = np.asarray(pixels.convert("RGB"), dtype=np.float32) / 255.0
        views.append((camera, rgb))
    return views, names


def perturb(np, torch, points, levels, repeats, seed, views, center, scale):
    from ncsn.image_features import aggregate_rgb

    rng = np.random.default_rng(seed)
    shape = (len(levels), repeats, len(points))
    clean = np.broadcast_to(points, (*shape, 3))
    sigma = np.broadcast_to(levels[:, None, None, None], (*shape, 1)).copy()
    noise = rng.standard_normal((*shape, 3), dtype=np.float32)
    noisy = clean + sigma * noise
    features = aggregate_rgb(noisy.reshape(-1, 3) * scale + center, views)
    features = features.reshape(*shape, -1)
    return tuple(torch.from_numpy(array) for array in (noisy, sigma, noise, features))


def train_models(torch, network, data):
    noisy, sigma, noise, features = (array.flatten(0, 2) for array in data)
    torch.manual_seed(0)
    control = network(feature_dim=features.shape[1])
    conditioned = network(feature_dim=features.shape[1])
    conditioned.load_state_dict(control.state_dict())
    models = dict(zip(MODES, (control, conditioned)))
    optimizers = {name: torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
                  for name, model in models.items()}
    generator = torch.Generator().manual_seed(3)
    loss_sums = dict.fromkeys(MODES, 0.0)
    for step in range(STEPS):
        indices = torch.randint(len(noisy), (BATCH_SIZE,), generator=generator)
        rgb = features[indices]
        for name, model, inputs in zip(MODES, models.values(), (torch.zeros_like(rgb), rgb)):
            optimizer = optimizers[name]
            prediction = model(noisy[indices], sigma[indices], inputs)
            loss = (prediction - noise[indices]).square().sum(-1).mean()
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite loss in {name}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if step >= STEPS - 100:
                loss_sums[name] += loss.item()
    return models, {name: value / 100 for name, value in loss_sums.items()}


def evaluate(np, torch, models, data, scale, view_count):
    noisy, sigma, noise, features = data
    rows = []
    with torch.no_grad():
        for index, value in enumerate(NOISE_LEVELS):
            x, std, epsilon, rgb = (array[index] for array in data)
            noisy_mse = (std * epsilon).square().mean().item()
            errors = {}
            for name, inputs in zip(MODES, (torch.zeros_like(rgb), rgb)):
                prediction = models[name].eval()(x, std, inputs)
                errors[name] = (std * (prediction - epsilon)).square().mean(dim=(0, 2)).numpy()
            control_mse = float(errors[MODES[0]].mean())
            rgb_mse = float(errors[MODES[1]].mean())
            control_rmse = np.sqrt(control_mse)
            rgb_rmse = np.sqrt(rgb_mse)
            rows.append({
                "sigma_normalized": value,
                "sigma_world": value * scale,
                "noisy_rmse_world": float(np.sqrt(noisy_mse) * scale),
                "coordinates_only_rmse_world": float(control_rmse * scale),
                "projected_rgb_rmse_world": float(rgb_rmse * scale),
                "rgb_reduction_vs_noisy_pct": float(100 * (1 - rgb_rmse / np.sqrt(noisy_mse))),
                "rgb_reduction_vs_coordinate_pct": float(100 * (1 - rgb_rmse / control_rmse)),
                "mean_valid_views": float(rgb[..., -1].mean().item() * view_count),
                "no_valid_views_pct": float((rgb[..., -1] == 0).float().mean().item() * 100),
            })
    return rows


def main():
    np = configure_local_dependencies()
    import torch
    from plyfile import PlyData
    from run_ncsn_isotropic_toy import ToyScoreNetwork

    torch.set_num_threads(1)
    teacher = B0 / "model/point_cloud/iteration_1000/point_cloud.ply"
    vertices = PlyData.read(teacher, mmap=False)["vertex"].data
    xyz = np.column_stack([vertices[axis] for axis in "xyz"])
    finite = np.flatnonzero(np.isfinite(xyz).all(axis=1))
    chosen = np.random.default_rng(0).choice(finite, TRAIN_POINTS + TEST_POINTS, replace=False)
    train_ids, test_ids = chosen[:TRAIN_POINTS], chosen[TRAIN_POINTS:]
    world_train = xyz[train_ids]
    center = np.median(world_train, axis=0)
    scale = float(np.median(np.linalg.norm(world_train - center, axis=1)))
    if not np.isfinite(scale) or scale <= 0:
        raise RuntimeError("Invalid point normalization scale")
    train_xyz, test_xyz = ((xyz[ids] - center) / scale for ids in (train_ids, test_ids))

    views, view_names = load_views(np)
    run = Path(mkdtemp(dir=ROOT / "runs", prefix="NCSN-iso-bonsai-"))
    config = {
        "device": "cpu", "torch": torch.__version__, "numpy": np.__version__,
        "teacher": str(teacher.relative_to(ROOT)),
        "teacher_sha256": hashlib.sha256(teacher.read_bytes()).hexdigest(),
        "point_split": "disjoint point IDs from one teacher PLY",
        "point_selection_seed": 0, "init_seed": 0, "train_noise_seed": 1,
        "test_noise_seed": 2, "batch_seed": 3,
        "train_points": TRAIN_POINTS, "test_points": TEST_POINTS,
        "train_noise_repeats_per_level": TRAIN_NOISE_REPEATS,
        "test_noise_repeats_per_level": TEST_NOISE_REPEATS,
        "normalization_center_world": center.tolist(), "normalization_scale_world": scale,
        "sigma_normalized": NOISE_LEVELS, "noise_ratio": 1,
        "views": view_names, "features": "projected RGB mean/variance and valid-view fraction",
        "model_hidden_widths": [64, 64], "steps_per_model": STEPS,
        "batch_size": BATCH_SIZE, "optimizer": "Adam", "lr": LEARNING_RATE,
    }
    print(f"Run: {run}", flush=True)
    write_json(run / "config.json", config)
    np.savez(run / "point_ids.npz", train=train_ids, test=test_ids)
    levels = np.asarray(NOISE_LEVELS, dtype=np.float32)
    start = perf_counter()
    train_data = perturb(np, torch, train_xyz, levels, TRAIN_NOISE_REPEATS, 1, views, center, scale)
    test_data = perturb(np, torch, test_xyz, levels, TEST_NOISE_REPEATS, 2, views, center, scale)
    preparation_seconds = perf_counter() - start
    start = perf_counter()
    models, losses = train_models(torch, ToyScoreNetwork, train_data)
    training_seconds = perf_counter() - start
    metrics = evaluate(np, torch, models, test_data, scale, len(views))
    for name, model in models.items():
        torch.save(model.state_dict(), run / f"{name}.pth")
    result = {"levels": metrics, "last_100_steps_dsm": losses,
              "feature_preparation_seconds": preparation_seconds,
              "training_seconds_both_models": training_seconds}
    write_json(run / "results.json", result)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
