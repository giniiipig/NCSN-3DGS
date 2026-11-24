"""Prepare eight-view sparse geometry and compare the known-pose baseline with existing NCSNs."""

import argparse
from functools import partial
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
from tempfile import mkdtemp
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_b0_smoke import ROOT, configure_local_dependencies
from run_bonsai_isotropic_comparison import COUNT, DATA, make_scene, check_scene, train_and_compare, write_json
from run_bonsai_refinement_comparison import load_cameras, read_config, sha256
from run_bonsai_render_guided import PAIRINGS, make_prior_factories

REFERENCE = ROOT / "runs/bonsai-refinement-073tmril"
PREFIX = "bonsai-sparse-colmap-"
BASELINE = "B0-sparse-known-pose"
REFERENCES = ("B1-random", "E1-isotropic", *PAIRINGS.values(), *PAIRINGS)
GUIDED_REFERENCE = ROOT / "runs/bonsai-render-guided-g0fu_7ct"
SIFT_BASELINE = "B0-sparse-known-pose-sift"
RESEARCH_IDS = {"B1-random": "B1", "E1-isotropic": "E1 (XYZ)",
                "E2-ray-isotropic": "E1 (Ray)", "E3-ray-anisotropic-r2": "E2",
                "guided-r1": "E5", "guided-r2": "E6"}
CORE = ("B1-random", *PAIRINGS.values())


def verify_comparison(np, run, config, modes, read_scene):
    from plyfile import PlyData

    reference = read_config(REFERENCE)
    train, test = config["training_views"], config["held_out_views"]
    for key in ("training_views", "held_out_views", "seed", "iterations_each"):
        if config[key] != reference[key]:
            raise RuntimeError(f"Sparse comparison differs from its reference in {key}")
    if any(sha256(DATA / "images_4" / name) != config["input_sha256"][name] for name in train):
        raise RuntimeError("The prepared training RGB files have changed")
    if any(sha256(DATA / "sparse/0" / name) != digest for name, digest in config["full_scene_pose_sha256"].items()):
        raise RuntimeError("The source COLMAP poses have changed")
    guided = read_config(GUIDED_REFERENCE)
    source = REFERENCE / "initial_centers.npz"
    if sha256(source) != guided["initial_centers_sha256"]:
        raise RuntimeError("The frozen initial centers or rays have changed")
    for mode in PAIRINGS:
        checkpoint = guided["checkpoints"][mode]
        if sha256(ROOT / checkpoint["path"]) != checkpoint["sha256"]:
            raise RuntimeError(f"Checkpoint hash changed for {mode}")
    matched_path = run / "matched_row_indices.npy"
    ids = np.load(matched_path) if any(mode.endswith("-count-matched") for mode in modes) else None
    if ids is not None and (ids.ndim != 1 or np.any(np.diff(ids) <= 0) or ids[0] < 0 or ids[-1] >= COUNT):
        raise RuntimeError("The matched indices must be sorted unique rows in the original 4096 points")
    manifest = {}
    with np.load(source) as centers:
        for mode in modes:
            scene = run / mode / "scene"
            count = config["initial_gaussians_by_mode"][mode]
            xyz = check_scene(read_scene, scene, train, test, count=count)
            expected_scene = run / modes[0] / "scene"
            files = ("sparse/0/cameras.txt", "sparse/0/images.txt", "sparse/0/test.txt")
            if any(sha256(scene / name) != sha256(expected_scene / name) for name in files):
                raise RuntimeError(f"Camera parameters differ for {mode}")
            if any((scene / "images_4" / name).resolve() != (DATA / "images_4" / name).resolve()
                   for name in train + test):
                raise RuntimeError(f"Image sources differ for {mode}")
            ply = scene / "sparse/0/points3D.ply"
            vertex = PlyData.read(ply, mmap=False)["vertex"].data
            rgb = np.stack([vertex[channel] for channel in ("red", "green", "blue")], axis=1)
            original = mode.removesuffix("-count-matched")
            if original in REFERENCES:
                rows = ids if mode.endswith("-count-matched") else slice(None)
                np.testing.assert_array_equal(xyz, centers[PAIRINGS.get(original, original)][rows])
                np.testing.assert_array_equal(rgb, np.full_like(rgb, 128))
                np.testing.assert_allclose(np.linalg.norm(centers["anchor_rays"][rows], axis=1), 1, atol=1e-6)
            elif original == SIFT_BASELINE:
                with np.load(run / "triangulation.npz") as points:
                    np.testing.assert_array_equal(xyz, points["xyz"].astype(xyz.dtype))
                    np.testing.assert_array_equal(rgb, points["rgb"])
            manifest[mode] = {
                "initial_ply": str(ply.relative_to(ROOT)), "initial_ply_sha256": sha256(ply),
                "initial_gaussians": count, "distinct_rgb_colors": len(np.unique(rgb, axis=0)),
                "teacher": reference["provenance"]["teacher"] if original in REFERENCES and original != "B1-random" else None,
            }
    return manifest


def run_colmap(executable, directory, command, *args):
    with (directory / f"{command}.log").open("x") as log:
        argv = [executable, command, *map(str, args)]
        log.write(repr(argv) + "\n")
        log.flush()
        subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, check=True)


def cpu_flag(executable, command, old, new):
    result = subprocess.run([executable, command, "-h"], text=True, capture_output=True, check=True)
    help_text = result.stdout + result.stderr
    for option in (new, old):
        if option in help_text:
            return option
    raise RuntimeError(f"{command} does not expose a recognized CPU option")


def extract_matches(executable, run, train, calibration):
    images = run / "sfm_images"
    images.mkdir()
    for name in train:
        (images / name).symlink_to(DATA / "images_4" / name)
    database = run / "database.db"
    extraction = cpu_flag(executable, "feature_extractor", "--SiftExtraction.use_gpu", "--FeatureExtraction.use_gpu")
    matching = cpu_flag(executable, "exhaustive_matcher", "--SiftMatching.use_gpu", "--FeatureMatching.use_gpu")
    camera_args = ["--ImageReader.single_camera", 1, "--ImageReader.camera_model",
                   "PINHOLE" if calibration else "SIMPLE_RADIAL"]
    if calibration:
        camera_args += ["--ImageReader.camera_params", ",".join(map(str, calibration))]
    run_colmap(executable, run, "feature_extractor", "--database_path", database, "--image_path", images,
               extraction, 0, *camera_args)
    with sqlite3.connect(database) as connection:
        rows = list(connection.execute("SELECT image_id, name, camera_id FROM images"))
    if len(rows) != len(train) or {row[1] for row in rows} != set(train):
        raise RuntimeError("COLMAP database images differ from the fixed training split")
    run_colmap(executable, run, "exhaustive_matcher", "--database_path", database, matching, 0)
    return database, images, rows


def write_pose_seed(seed, rows, registered, cameras, calibration):
    seed.mkdir()
    ids = {row[2] for row in rows}
    if len(ids) != 1 or len({(camera.width, camera.height) for camera in cameras}) != 1:
        raise RuntimeError("Expected the same pinhole calibration for all eight input images")
    camera = cameras[0]
    (seed / "cameras.txt").write_text(
        f"{next(iter(ids))} PINHOLE {camera.width} {camera.height} "
        + " ".join(map(str, calibration)) + "\n")
    with (seed / "images.txt").open("x") as stream:
        for image_id, name, camera_id in rows:
            image = registered[name]
            pose = " ".join(map(str, (*image.qvec, *image.tvec)))
            stream.write(f"{image_id} {pose} {camera_id} {name}\n\n")
    (seed / "points3D.txt").touch(exist_ok=False)


def sift_points(np, train, cameras, *, data=DATA, track_pixels=False):
    import cv2
    from PIL import Image
    from run_bonsai_teacher_comparison import triangulate_training_images

    xyz, errors, observations, proposals, *endpoints = triangulate_training_images(
        np, cv2, train, cameras, data=data, track_pixels=track_pixels)
    # Sample colors only from the two RGB files that generated each accepted point.
    rgb = np.zeros(xyz.shape, dtype=np.float64)
    for index, (name, camera) in enumerate(zip(train, cameras, strict=True)):
        seen = (observations[:, 0] == index) | (observations[:, 2] == index)
        if not seen.any():
            continue
        pixels, _, valid = camera.project(xyz[seen])
        if not valid.all():
            raise RuntimeError(f"Invalid reprojection of a triangulated point for {name}")
        with Image.open(data / "images_4" / name) as image:
            values = np.asarray(image.convert("RGB"))
        xy = np.floor(pixels).astype(int)
        rgb[seen] += values[xy[:, 1], xy[:, 0]]
    return xyz, np.rint(rgb / 2).astype(np.uint8), errors, observations, proposals, cv2.__version__, *endpoints


def prepare(np, executable, run, read_scene, train_only, *, known_pose_sift=False):
    from scene.colmap_loader import read_extrinsics_binary, read_intrinsics_binary, read_points3D_binary

    reference = read_config(REFERENCE)
    train, test = reference["training_views"], reference["held_out_views"]
    if not (len(set(train)) == len(train) == 8 and len(set(test)) == len(test) == 37
            and set(train).isdisjoint(test)):
        raise RuntimeError("Invalid training and evaluation split")
    config = {
        "training_views": train, "held_out_views": test, "seed": 0, "iterations_each": 1000,
        "input_sha256": {name: sha256(DATA / "images_4" / name) for name in train},
        "colmap_executable": executable,
        "pose_protocol": "train-only SfM" if train_only else "known pose (full-scene COLMAP)",
        "point_protocol": ("eight training RGB files; two-view SIFT triangulation" if known_pose_sift
                           else "eight training RGB files; COLMAP"),
        "image_resolution": [780, 520], "additional_resolution_factor": 1,
    }
    write_json(run / "input_config.json", config)
    output = run / "reconstruction"
    if not known_pose_sift:
        output.mkdir()
    if train_only:
        database, images, _ = extract_matches(executable, run, train, None)
        run_colmap(executable, run, "mapper", "--database_path", database, "--image_path", images,
                   "--output_path", output)
        components = []
        for path in sorted(output.glob("*/images.bin")):
            names = sorted(image.name for image in read_extrinsics_binary(path).values())
            points, _, _ = read_points3D_binary(path.with_name("points3D.bin"))
            if not set(names) <= set(train):
                raise RuntimeError("Train-only reconstruction contains unexpected images")
            components.append({"path": str(path.parent.relative_to(run)), "views": names, "points": len(points)})
        complete = [c for c in components if c["views"] == sorted(train) and c["points"] >= 2]
        write_json(run / "results.json", {"components": components, "full_registration": bool(complete),
                                         "evaluation": "pending held-out pose registration against frozen train model"})
        if not complete:
            raise RuntimeError("COLMAP did not reconstruct all eight training views in one component")
        return

    intrinsics, registered, cameras = load_cameras(train)
    start = perf_counter()
    if known_pose_sift:
        xyz, rgb, errors, observations, proposals, version = sift_points(np, train, cameras)
        np.savez_compressed(run / "triangulation.npz", xyz=xyz, rgb=rgb, observations=observations,
                            max_reprojection_error_px=errors)
        config.update(opencv=version, accepted_pairs_before_dedup=proposals,
                      median_max_reprojection_error_px=float(np.median(errors)) if len(errors) else None,
                      baseline_colors="mean of nearest RGB pixels at the two source reprojections")
    else:
        calibration = [*cameras[0].focal, *cameras[0].principal_point]
        for camera in cameras:
            np.testing.assert_allclose([*camera.focal, *camera.principal_point], calibration)
        database, images, rows = extract_matches(executable, run, train, calibration)
        seed = run / "known_pose_seed"
        write_pose_seed(seed, rows, registered, cameras, calibration)
        run_colmap(executable, run, "point_triangulator", "--database_path", database, "--image_path", images,
                   "--input_path", seed, "--output_path", output, "--clear_points", 1)
        output_images = {image.name: image for image in read_extrinsics_binary(output / "images.bin").values()}
        output_cameras = read_intrinsics_binary(output / "cameras.bin")
        if set(output_images) != set(train):
            raise RuntimeError("Triangulated model must contain exactly the eight training views")
        for name in train:
            actual, expected = output_images[name], registered[name]
            np.testing.assert_allclose(actual.qvec2rotmat(), expected.qvec2rotmat(), rtol=0, atol=1e-7)
            np.testing.assert_allclose(actual.tvec, expected.tvec, rtol=0, atol=1e-7)
            np.testing.assert_allclose(output_cameras[actual.camera_id].params, calibration, rtol=0, atol=1e-7)
        xyz, rgb, _ = read_points3D_binary(output / "points3D.bin")
        config.update(colmap_binary_sha256=sha256(Path(executable)), baseline_colors="COLMAP point colors")
    config["triangulation_seconds"] = perf_counter() - start
    baseline = SIFT_BASELINE if known_pose_sift else BASELINE
    matched = f"{baseline}-{COUNT}"
    if len(xyz) < 2 or not np.isfinite(xyz).all():
        raise RuntimeError("Sparse reconstruction has fewer than two points or contains nonfinite coordinates")
    counts = {baseline: len(xyz)}
    make_scene(run / baseline / "scene", xyz, intrinsics, registered, train, test, colors=rgb)
    if len(xyz) > COUNT:
        ids = np.sort(np.random.default_rng(0).choice(len(xyz), COUNT, replace=False))
        counts[matched] = COUNT
        make_scene(run / matched / "scene", xyz[ids], intrinsics, registered, train, test, colors=rgb[ids])
        np.save(run / "matched_row_indices.npy", ids)
    for mode, count in counts.items():
        check_scene(read_scene, run / mode / "scene", train, test, count=count)

    guided = read_config(GUIDED_REFERENCE)
    for key in ("training_views", "held_out_views", "seed", "iterations_each"):
        if guided[key] != config[key]:
            raise RuntimeError(f"Guided reference differs in {key}")
    for mode in REFERENCES:
        (run / mode).symlink_to(REFERENCE / PAIRINGS.get(mode, mode), target_is_directory=True)
        counts[mode] = COUNT
    natural_modes = (baseline, *REFERENCES)
    if len(xyz) >= COUNT:
        matched_modes = (matched if len(xyz) > COUNT else baseline, *REFERENCES)
    else:
        matched_references = tuple(f"{mode}-count-matched" for mode in REFERENCES)
        ids = np.sort(np.random.default_rng(0).choice(COUNT, len(xyz), replace=False))
        np.save(run / "matched_row_indices.npy", ids)
        with np.load(REFERENCE / "initial_centers.npz") as centers:
            for source, mode in zip(REFERENCES, matched_references, strict=True):
                make_scene(run / mode / "scene", centers[PAIRINGS.get(source, source)][ids], intrinsics, registered, train, test)
                check_scene(read_scene, run / mode / "scene", train, test, count=len(xyz))
                counts[mode] = len(xyz)
        matched_modes = (baseline, *matched_references)
    comparisons = {"natural": natural_modes, "matched": matched_modes}
    config.update(
        comparisons=comparisons, initial_gaussians_by_mode=counts,
        reference_run=REFERENCE.name, reference_score_protocol=reference["provenance"]["score_protocol"],
        matched_count_status=("exact in natural arm" if len(xyz) == COUNT else
                              "uniform sparse SfM point subsample without replacement" if len(xyz) > COUNT else
                              "shared uniform NCSN and B1 row subsample without replacement"),
        guided_reference_run=GUIDED_REFERENCE.name, research_ids={baseline: "B0", **RESEARCH_IDS},
        full_scene_pose_sha256={name: sha256(DATA / "sparse/0" / name) for name in ("images.bin", "cameras.bin")},
    )
    write_json(run / "config.json", config)
    print(f"Prepared {len(xyz)} points ({baseline}). Run ID: {run.name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    phase = parser.add_mutually_exclusive_group(required=True)
    phase.add_argument("--prepare-only", action="store_true")
    phase.add_argument("--train-only-sfm", action="store_true")
    phase.add_argument("--known-pose-sift", action="store_true", help="Prepare an OpenCV SIFT fallback without COLMAP")
    phase.add_argument("--run-id")
    parser.add_argument("--colmap", default="colmap")
    parser.add_argument("--count-matched", action="store_true")
    parser.add_argument("--core-only", action="store_true", help="Run only B0, B1 and the two ray NCSN initializations")
    parser.add_argument("--preflight", action="store_true", help="Verify prepared inputs on CPU without training")
    parser.add_argument("--disable-density-control", action="store_true")
    args = parser.parse_args()
    run_id = args.run_id
    if run_id and (Path(run_id).name != run_id or not run_id.startswith(PREFIX)):
        parser.error("--run-id must name a prepared sparse COLMAP comparison")
    if (args.disable_density_control or args.count_matched or args.core_only or args.preflight) and not run_id:
        parser.error("Execution options require --run-id")
    np = configure_local_dependencies()
    import torch
    from scene.dataset_readers import readColmapSceneInfo

    read_scene = partial(readColmapSceneInfo, llffhold=0)
    if run_id:
        run = ROOT / "runs" / run_id
        config = read_config(run)
        arm = "matched" if args.count_matched else "natural"
        modes = config["comparisons"][arm]
        if args.core_only:
            modes = [modes[0], *(mode for mode in modes[1:] if mode.removesuffix("-count-matched") in CORE)]
        manifest = verify_comparison(np, run, config, modes, read_scene) if (args.core_only or args.preflight) else None
        if args.preflight:
            import json
            print(json.dumps({"arm": arm, "cuda_available": torch.cuda.is_available(), "inputs": manifest}, indent=2))
            return
        if not torch.cuda.is_available():
            raise SystemExit("CUDA unavailable; sparse comparison training did not start.")
        pairs = {f"{mode}_minus_{modes[0]}": (mode, modes[0]) for mode in modes[1:]}
        factories = {}
        if "guided_reference_run" in config:
            selected_guided = {mode: mode.removesuffix("-count-matched") for mode in modes
                               if mode.removesuffix("-count-matched") in PAIRINGS}
            row_ids = (np.load(run / "matched_row_indices.npy")
                       if any(mode.endswith("-count-matched") for mode in selected_guided) else None)
            guided = read_config(ROOT / "runs" / config["guided_reference_run"])
            factories = make_prior_factories(np, torch, guided, selected_guided, row_ids=row_ids)
        train_and_compare(np, torch, run, read_scene, modes=modes, pairs=pairs, seed=config["seed"],
                          disable_density_control=args.disable_density_control, prior_factories=factories,
                          experiment_config={"sparse_arm": arm, "core_only": args.core_only, "initial_inputs": manifest})
        return
    run = Path(mkdtemp(dir=ROOT / "runs", prefix=PREFIX))
    print(f"Run: {run}", flush=True)
    try:
        executable = None if args.known_pose_sift else shutil.which(args.colmap)
        if not args.known_pose_sift and executable is None:
            raise FileNotFoundError(f"COLMAP executable unavailable: {args.colmap}")
        prepare(np, str(Path(executable).resolve()) if executable else None, run, read_scene,
                args.train_only_sfm, known_pose_sift=args.known_pose_sift)
    except Exception as error:
        protocol = ("train-only" if args.train_only_sfm else
                    "known-pose SIFT" if args.known_pose_sift else "known-pose COLMAP")
        failure = {"protocol": protocol, "error": str(error)}
        if isinstance(error, subprocess.CalledProcessError):
            failure.update(command=error.cmd, returncode=error.returncode)
        write_json(run / "failure.json", failure)
        raise


if __name__ == "__main__":
    main()
