"""Known-pose scene preparation, source-only DSM and controlled transfer initializations."""

from dataclasses import dataclass
from functools import partial
import json
from pathlib import Path
import shutil
from time import perf_counter
from zipfile import ZipFile

from final_suite import ITERATIONS, ROOT, json_file, report, train
from run import CHECKPOINT, DATA, DENSE_B0, SCORE_RUN, distribution, geometry, load_cameras, read_config, sample, sha256, write_json
from run_bonsai_isotropic_comparison import check_scene, make_scene
from run_bonsai_prior_schedule import optimization_options
from run_bonsai_sparse_colmap import sift_points
from run_ncsn_bonsai_pilot import BATCH_SIZE, LEARNING_RATE, NOISE_LEVELS, STEPS
from run_ncsn_isotropic_toy import ToyScoreNetwork

SOURCE_NAMES = ("bonsai", "counter", "room")
TARGET = "kitchen"
ARCHIVE = DATA.parent / "360_v2.zip"
STRENGTH = .25
TOTAL_TRAIN_POINTS = 4095
TOTAL_VALIDATION_POINTS = 1536
A, B, C = "A-sfm", "B-bonsai-legacy", "C-score-off"
MULTI_ON, MULTI_OFF, MATCHED = "C-multi-score-on", "D-multi-score-off", "E-matched-bonsai"
FILES = ("cameras.bin", "images.bin")


@dataclass
class Frame:
    center: object
    scale: float
    axes: object

    def canonical(self, world):
        return (world - self.center) @ self.axes.T / self.scale

    def world(self, canonical):
        return (canonical * self.scale) @ self.axes + self.center

    def config(self):
        return {"center_world": self.center.tolist(), "scale_world": self.scale,
                "world_to_canonical_rotation": self.axes.tolist()}


def frame_from_input(np, xyz, cameras):
    def unit(vector):
        norm = np.linalg.norm(vector)
        if not np.isfinite(norm) or norm < 1e-6:
            raise ValueError("Input cameras do not determine a stable canonical frame")
        return vector / norm

    center = np.median(xyz.astype(np.float64), axis=0)
    scale = float(np.median(np.linalg.norm(xyz - center, axis=1)))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid 8-view SfM scale")
    up = unit(-np.mean([cam.rotation[1] for cam in cameras], axis=0))
    view = cameras[0].center - center
    front = unit(view - (view @ up) * up)
    right = unit(np.cross(up, front))
    axes = np.stack([right, up, front])
    np.testing.assert_allclose(axes @ axes.T, np.eye(3), atol=1e-7)
    np.testing.assert_allclose(np.linalg.det(axes), 1., atol=1e-7)
    frame = Frame(center, scale, axes)
    np.testing.assert_allclose(frame.world(frame.canonical(xyz)), xyz, rtol=0, atol=1e-7)
    return frame


def extract(archive, name, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return
    with archive.open(name) as source, destination.open("xb") as output:
        shutil.copyfileobj(source, output)


def metadata(np, archive, workspace, name):
    from scene.colmap_loader import read_extrinsics_binary, read_intrinsics_binary

    if name == "bonsai":
        data = DATA
    else:
        data = workspace / name
        for filename in FILES:
            relative = f"sparse/0/{filename}"
            extract(archive, f"{name}/{relative}", data / relative)
    original = data / "sparse/0"
    intrinsics = read_intrinsics_binary(original / "cameras.bin")
    registered = {camera.name: camera for camera in read_extrinsics_binary(original / "images.bin").values()}
    names = sorted(registered)
    held_out = names[::8]
    dense_train = sorted(set(names) - set(held_out))
    train = (read_config(SCORE_RUN)["views"] if name == "bonsai"
             else [dense_train[i] for i in np.linspace(0, len(dense_train)-1, 8, dtype=int)])
    if len(set(train)) != 8 or not set(train) <= set(dense_train) or not held_out:
        raise ValueError(f"Invalid registered camera split: {name}")
    return data, intrinsics, registered, train, held_out, dense_train


def images(archive, name, data, names):
    for image in names:
        if Path(image).name != image:
            raise ValueError("Expected a flat image filename")
        if name != "bonsai":
            extract(archive, f"{name}/images_4/{image}", data / "images_4" / image)


def sparse_inputs(np, archive, workspace, name):
    from PIL import Image
    from ncsn.geometry import PinholeCamera

    data, intrinsics, registered, train_names, held_out, dense_train = metadata(np, archive, workspace, name)
    images(archive, name, data, train_names)
    cameras = []
    for view in train_names:
        image = registered[view]
        with Image.open(data / "images_4" / view) as jpg:
            cameras.append(PinholeCamera.from_colmap(intrinsics[image.camera_id], image, jpg.size))
    start = perf_counter()
    if name == "bonsai":
        with np.load(ROOT / "runs/bonsai-sparse-colmap-v0a4qti7/triangulation.npz") as original:
            xyz, rgb = original["xyz"], original["rgb"]
            observations = original["observations"]
        archived = read_config(ROOT / "runs/bonsai-sparse-colmap-v0a4qti7")
        if train_names != archived["training_views"]:
            raise ValueError("Archived Bonsai 8-view SfM split changed")
        triangulation = {"method": "reused SIFT from archived 8 views",
                         "seconds": archived["triangulation_seconds"]}
    else:
        xyz, rgb, errors, observations, proposals, version = sift_points(np, train_names, cameras, data=data)
        if len(xyz) < 8 or not np.isfinite(xyz).all():
            raise ValueError(f"{name} 8-view triangulation produced too few finite points")
        triangulation = {"method": "known-pose two-view SIFT", "seconds": perf_counter()-start,
                         "opencv": version, "pair_proposals": proposals,
                         "median_max_reprojection_error_px": float(np.median(errors))}
    frame = frame_from_input(np, xyz, cameras)
    return {"name": name, "data": data, "intrinsics": intrinsics, "registered": registered,
            "training_views": train_names, "held_out_views": held_out, "dense_training_views": dense_train,
            "cameras": cameras, "xyz": xyz, "rgb": rgb, "frame": frame, "observations": observations[:, (0, 2)],
            "triangulation": triangulation}


@dataclass
class MappedCamera:
    camera: object
    to_native_world: object

    def project(self, points):
        return self.camera.project(self.to_native_world(points))


def initialization(np, torch, target, seed, *, use_score, source=None, checkpoint=CHECKPOINT):
    original, frame = target["xyz"], target["frame"]
    if source is None:
        mapped = frame.canonical(original).astype(np.float32)
        inverse = frame.world
        config = {"sigma_normalized": NOISE_LEVELS, "normalization_center_world": [0., 0., 0.],
                  "normalization_scale_world": 1.}
    else:
        source_frame = source["frame"]
        mapped = source_frame.world(frame.canonical(original)).astype(np.float32)
        def inverse(points):
            return frame.world(source_frame.canonical(points))
        config = read_config(SCORE_RUN)
    cameras = [MappedCamera(camera, inverse) for camera in target["cameras"]]
    lo, hi = np.quantile(mapped, [0.01, .99], axis=0)
    margin = .5 * np.maximum(hi - lo, 1e-3)
    bounds = np.stack([lo-margin, hi+margin])
    proposal, accepted, trace, seconds = sample(np, torch, mapped, cameras, bounds, config, seed, use_score,
                                                 checkpoint=checkpoint)
    displacement = (inverse(proposal) - inverse(mapped)).astype(np.float32)
    xyz = original + STRENGTH * displacement
    np.testing.assert_array_equal(xyz[~accepted.any(axis=0)], original[~accepted.any(axis=0)])
    if not np.isfinite(xyz).all():
        raise ValueError("Transfer generated nonfinite points")
    record = {"lambda": STRENGTH, "sampling_seconds": seconds, "trace": trace,
              "sampling_frame": "proxy Bonsai world and archived teacher normalizer" if source else "input canonical",
              "sampling_bounds": bounds.tolist(), "checkpoint": str(checkpoint.relative_to(ROOT)) if use_score else None,
              "score_drift": use_score, "diffusion_seed": seed + 1}
    return xyz, record


def dense_teacher(np, torch, archive, run, context, seed):
    if context["name"] == "bonsai":
        dense = DENSE_B0.parent
        config = read_config(SCORE_RUN)
        path = ROOT / config["teacher"]
        if sha256(path) != config["teacher_sha256"]:
            raise ValueError("Bonsai teacher hash changed")
        return path, json_file(dense / "results.json")["training_seconds"]
    name = context["name"]
    data = context["data"]
    all_names = sorted(context["registered"])
    images(archive, name, data, all_names)
    extract(archive, f"{name}/sparse/0/points3D.bin", data / "sparse/0/points3D.bin")
    arm = run / "teachers" / name
    sparse = arm / "scene/sparse/0"
    sparse.mkdir(parents=True)
    for filename in (*FILES, "points3D.bin"):
        (sparse / filename).symlink_to(data / "sparse/0" / filename)
    (arm / "scene/images_4").symlink_to(data / "images_4", target_is_directory=True)
    config = {"seed": seed, "iterations": ITERATIONS, "training_views": context["dense_training_views"],
              "held_out_views": context["held_out_views"], "scene": name}
    write_json(arm / "config.json", config)
    seconds = train(np, torch, arm, config, teacher_only=True)
    return arm / "model/point_cloud" / f"iteration_{ITERATIONS}" / "point_cloud.ply", seconds


def pools(np, path, frame, train_count, validation_count, seed):
    from plyfile import PlyData

    points = PlyData.read(path, mmap="r")["vertex"].data
    xyz = np.column_stack([points[axis] for axis in "xyz"])
    eligible = np.flatnonzero(np.isfinite(xyz).all(axis=1))
    ids = np.random.default_rng(seed).choice(eligible, train_count+validation_count, replace=False)
    normalized = frame.canonical(xyz[ids]).astype(np.float32)
    return normalized[:train_count], normalized[train_count:], ids


def fit_dsm(torch, training, validation, steps=STEPS):
    levels = torch.tensor(NOISE_LEVELS, dtype=torch.float32)
    torch.manual_seed(0)
    network = ToyScoreNetwork(feature_dim=7)
    optimizer = torch.optim.Adam(network.parameters(), lr=LEARNING_RATE)
    gen = torch.Generator().manual_seed(3)
    valid_rng = torch.Generator().manual_seed(4)
    count = len(training)
    clean = torch.from_numpy(training).flatten(0, 1)
    side = len(training[0])
    valid = torch.from_numpy(validation).flatten(0, 1)
    valid_levels = levels.repeat_interleave(len(valid))[:, None]
    valid = valid.repeat(len(levels), 1)
    valid_noise = torch.randn(valid.shape, generator=valid_rng)
    zero = torch.zeros(BATCH_SIZE, 7)
    valid_zero = torch.zeros(len(valid), 7)
    start = perf_counter()
    trace = []
    for step in range(steps):
        # A rolling round robin gives each source the same count over consecutive batches.
        scene_ids = (torch.arange(BATCH_SIZE) + step * BATCH_SIZE) % count
        indices = scene_ids * side + torch.randint(side, (BATCH_SIZE,), generator=gen)
        sigma = levels[torch.randint(len(levels), (BATCH_SIZE,), generator=gen), None]
        epsilon = torch.randn((BATCH_SIZE, 3), generator=gen)
        prediction = network(clean[indices] + sigma * epsilon, sigma, zero)
        loss = (prediction - epsilon).square().sum(-1).mean()
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite source DSM training loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step == 0 or (step+1) % 250 == 0 or step + 1 == steps:
            with torch.no_grad():
                predicted_noise = network(valid + valid_levels * valid_noise, valid_levels, valid_zero)
                validation_loss = (predicted_noise-valid_noise).square().sum(-1).mean().item()
            trace.append({"step": step+1, "train_dsm": loss.item(), "source_validation_dsm": validation_loss})
    return network.eval(), trace, perf_counter()-start


def source_fit(np, torch, run, label, contexts, teachers):
    count = len(contexts)
    train, valid, ids = [], [], {}
    for context in contexts:
        name = context["name"]
        path, _ = teachers[name]
        x, y, rows = pools(np, path, context["frame"], TOTAL_TRAIN_POINTS//count,
                           TOTAL_VALIDATION_POINTS//count, 0)
        ids[name] = rows
        train.append(x)
        valid.append(y)
    network, trace, seconds = fit_dsm(torch, np.stack(train), np.stack(valid))
    output = run / "priors" / label
    output.mkdir(parents=True)
    path = output / "score.pth"
    torch.save(network.state_dict(), path)
    np.savez_compressed(output / "source_row_ids.npz", **ids)
    record = {"sources": list(ids), "source_teacher_sha256": {name: sha256(teachers[name][0]) for name in ids},
              "source_teacher_fit_seconds": {name: teachers[name][1] for name in ids},
              "train_points_total": TOTAL_TRAIN_POINTS, "validation_points_total": TOTAL_VALIDATION_POINTS,
              "train_points_per_source": TOTAL_TRAIN_POINTS//count, "steps": STEPS, "batch_size": BATCH_SIZE,
              "learning_rate": LEARNING_RATE, "fit_seconds": seconds, "loss_trace": trace,
              "validation": "disjoint point rows in source teachers, no Kitchen input"}
    write_json(output / "config.json", record)
    return path, record


def transfer(np, torch, run, gpu, experiment, seed, *, previous=None):
    from plyfile import PlyData
    from scene.dataset_readers import readColmapSceneInfo

    read_scene = partial(readColmapSceneInfo, llffhold=0)
    records, metrics, fitted = {}, {}, {}
    with ZipFile(ARCHIVE) as archive:
        start = perf_counter()
        target = sparse_inputs(np, archive, run / "data", TARGET)
        names = ("bonsai",) if experiment == "transfer" else SOURCE_NAMES
        sources = {name: sparse_inputs(np, archive, run / "data", name) for name in names}
        input_seconds = perf_counter() - start
        xyz, rgb = target["xyz"], target["rgb"]
        modes = {A: (xyz, {"lambda": 0., "sampling_seconds": 0.}),
                 B: initialization(np, torch, target, seed, use_score=True, source=sources["bonsai"])}
        if experiment == "transfer":
            modes[C] = initialization(np, torch, target, seed, use_score=False, source=sources["bonsai"])
        elif gpu:
            teachers = {name: dense_teacher(np, torch, archive, run, sources[name], seed) for name in names}
            multi, fitted["multi"] = source_fit(np, torch, run, "multi", list(sources.values()), teachers)
            single, fitted["matched_bonsai"] = source_fit(np, torch, run, "matched_bonsai", [sources["bonsai"]], teachers)
            modes[MULTI_ON] = initialization(np, torch, target, seed, use_score=True, checkpoint=multi)
            modes[MULTI_OFF] = initialization(np, torch, target, seed, use_score=False, checkpoint=multi)
            modes[MATCHED] = initialization(np, torch, target, seed, use_score=True, checkpoint=single)
        else:
            # Exercise the balanced DSM and canonical inference using source-only SfM fixtures.
            points = [src["frame"].canonical(src["xyz"][:40]).astype(np.float32) for src in sources.values()]
            fixture = np.stack([xyz[:32] for xyz in points])
            validation = np.stack([xyz[32:] for xyz in points])
            network, trace, seconds = fit_dsm(torch, fixture, validation, steps=2)
            smoke_path = run / "dsm_smoke_only.pth"
            torch.save(network.state_dict(), smoke_path)
            smoke_xyz, _ = initialization(np, torch, target, seed, use_score=True, checkpoint=smoke_path)
            write_json(run / "dsm_smoke.json", {"scope": "algorithm smoke using three source 8-view SfM fixtures",
                                               "target_inference_finite": bool(np.isfinite(smoke_xyz).all()),
                                               "steps": 2, "trace": trace, "seconds": seconds})
        # Target evaluation RGB is first opened after all available corrections and fits.
        images(archive, TARGET, target["data"], target["held_out_views"])

    config = {
        "experiment": experiment, "seed": seed, "iterations": ITERATIONS, "target": TARGET,
        "training_views": target["training_views"], "held_out_views": target["held_out_views"],
        "initial_gaussians": len(xyz), "optimization": optimization_options(ITERATIONS)[0],
        "pose_protocol": "Known-pose Sparse-view; provided full scene COLMAP intrinsics/extrinsics",
        "kitchen_point_inputs": "Eight training RGB only; full scene points3D.bin never read or extracted",
        "target_rgb_protocol": "Evaluation RGB read after correction and fitting, used only for 3DGS evaluation",
        "target_teacher": None, "target_frame": target["frame"].config(),
        "coordinate_rule": "median 8-view SfM origin, median radial distance scale, camera mean up and first camera horizontal direction",
        "source_frames": {name: context["frame"].config() for name, context in sources.items()},
        "source_input_views": {name: context["training_views"] for name, context in sources.items()},
        "source_dense_teacher_training_views": {name: context["dense_training_views"] for name, context in sources.items()},
        "target_image_sha256": {image: sha256(target["data"] / "images_4" / image)
                                for image in target["training_views"] + target["held_out_views"]},
        "target_pose_sha256": {name: sha256(target["data"] / "sparse/0" / name) for name in FILES},
        "archived_bonsai_checkpoint_sha256": sha256(CHECKPOINT),
        "legacy_dependency": "Bonsai 255-view teacher; archived normalization in proxy Bonsai coordinates",
        "legacy_archived_ncsn_both_models_fit_seconds": json_file(SCORE_RUN / "results.json")[
            "training_seconds_both_models"],
        "source_only_new_fits": fitted, "triangulation": target["triangulation"], "input_wall_seconds": input_seconds,
        "status_note": "Full multi-source DSM awaits source GPU teachers" if not gpu and experiment == "multi" else None,
    }
    write_json(run / "config.json", config)
    reuse = None
    if gpu and previous and (previous / "results.json").is_file():
        earlier = read_config(previous)
        checked = ("seed", "iterations", "training_views", "held_out_views", "target_image_sha256",
                   "target_pose_sha256", "target_frame", "archived_bonsai_checkpoint_sha256", "optimization")
        if all(earlier[key] == config[key] for key in checked):
            candidate = json_file(previous / "results.json")
            if candidate["status"] == "completed":
                reuse = candidate["metrics"]
    np.savez_compressed(run / "initial_sfm.npz", xyz=xyz, rgb=rgb, original_observations=target["observations"])
    lower, upper = np.quantile(xyz, [.01, .99], axis=0)
    width = np.maximum((upper - lower) / 16, 1e-6)
    for mode, (positions, record) in modes.items():
        arm = run / mode
        scene = arm / "scene"
        make_scene(scene, positions, target["intrinsics"], target["registered"], target["training_views"],
                   target["held_out_views"], colors=rgb, data=target["data"])
        parsed = check_scene(read_scene, scene, target["training_views"], target["held_out_views"], count=len(xyz))
        np.testing.assert_array_equal(parsed, positions)
        ply = scene / "sparse/0/points3D.ply"
        rows = PlyData.read(ply, mmap=False)["vertex"].data
        np.testing.assert_array_equal(np.column_stack([rows[name] for name in ("red", "green", "blue")]), rgb)
        diagnostic = geometry(np, xyz, positions, target["cameras"], target["observations"],
                              np.stack([lower, upper]), lower, width)
        movement = np.linalg.norm(positions - xyz, axis=1)
        np.savez_compressed(arm / "positions.npz", original=xyz, adjusted=positions, displacement_world=movement)
        records[mode] = {"iterations": ITERATIONS, "initial_gaussians": len(xyz),
                         "initial_ply_sha256": sha256(ply),
                         "movement_world": distribution(np, movement), "diagnostics": diagnostic, **record}
        if (reuse and mode in (A, B) and
                sha256(previous / mode / "model/input.ply") == records[mode]["initial_ply_sha256"]):
            records[mode]["reused_model"] = str((previous / mode / "model").relative_to(ROOT))
            (arm / "model").symlink_to(previous / mode / "model", target_is_directory=True)
            metrics[mode] = reuse[mode]
        write_json(arm / "config.json", records[mode])
        print(f"{mode}: prepared {len(xyz)} points", flush=True)
        if gpu and mode not in metrics:
            metrics[mode] = train(np, torch, arm, config, freeze_scale_from=(xyz, positions), reader=read_scene)
    report(np, run, config, records, metrics, gpu)
