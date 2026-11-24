"""Compare score training sources with fixed poses, candidate centers and noise scale."""

import argparse
from functools import partial
import itertools
from pathlib import Path
import sys
from tempfile import mkdtemp
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_bonsai_refinement_comparison import (
    BASE, DATA, ITERATIONS, RAY_RUN, SCORE_RUN, SEED, check_scene, describe, generate,
    load_cameras, make_scene, quantiles, read_config, sha256, teacher_provenance, write_json,
)
from run_b0_smoke import configure_local_dependencies, ROOT
from run_bonsai_anisotropic_comparison import (
    RATIOS, anchor_rays, fit_models, frustum_counts, teacher_training_points,
)
from run_bonsai_isotropic_comparison import train_and_compare

PREFIX = "bonsai-teacher-source-"
POINT_LIMIT = 4096
SIFT_FEATURES = 2500
MATCH_RATIO = .75
MAX_EPIPOLAR_DISTANCE = 2.
MAX_REPROJECTION = 1.5
MIN_PARALLAX_DEGREES = 2
MODES = ("B1-random", "dense-source-r1", "dense-source-r2", "sparse-source-r1", "sparse-source-r2")
PAIRS = {"dense_minus_sparse_r1": (MODES[1], MODES[3]), "dense_minus_sparse_r2": (MODES[2], MODES[4])}


def triangulate_training_images(np, cv2, train, cameras, *, data=DATA, view_subsets=None, track_pixels=False):
    from PIL import Image

    cv2.setNumThreads(1)
    cv2.setRNGSeed(SEED)
    sift = cv2.SIFT_create(nfeatures=SIFT_FEATURES)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    features = []
    calibration, projection = [], []
    for name, camera in zip(train, cameras):
        with Image.open(data / "images_4" / name) as image:
            keypoints, descriptors = sift.detectAndCompute(np.array(image.convert("L")), None)
        if descriptors is None or len(descriptors) < 2:
            raise RuntimeError(f"Insufficient features in {name}")
        pixels = np.array([keypoint.pt for keypoint in keypoints], dtype=np.float64) + .5
        features.append((pixels, descriptors))
        intrinsics = np.eye(3)
        intrinsics[:2, :2] = np.diag(camera.focal)
        intrinsics[:2, 2] = camera.principal_point
        calibration.append(intrinsics)
        projection.append(intrinsics @ np.column_stack((camera.rotation, camera.translation)))

    def ratio_matches(source, target, mask):
        return {pair[0].queryIdx: pair[0].trainIdx for pair in matcher.knnMatch(source, target, k=2, mask=mask)
                if len(pair) == 2 and pair[0].distance < MATCH_RATIO * pair[1].distance}

    proposals = []
    cosine_limit = np.cos(np.deg2rad(MIN_PARALLAX_DEGREES))
    for first, second in itertools.combinations(range(len(train)), 2):
        pixel_a, desc_a = features[first]
        pixel_b, desc_b = features[second]
        camera_a, camera_b = cameras[first], cameras[second]
        rotation = camera_b.rotation @ camera_a.rotation.T
        x, y, z = camera_b.translation - rotation @ camera_a.translation
        skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        fundamental = np.linalg.inv(calibration[second]).T @ skew @ rotation @ np.linalg.inv(calibration[first])
        homogeneous_a = np.column_stack((pixel_a, np.ones(len(pixel_a))))
        homogeneous_b = np.column_stack((pixel_b, np.ones(len(pixel_b))))
        lines_b = homogeneous_a @ fundamental.T
        lines_a = homogeneous_b @ fundamental
        residual = np.abs(lines_b @ homogeneous_b.T)
        threshold_a = MAX_EPIPOLAR_DISTANCE * np.linalg.norm(lines_a[:, :2], axis=1)
        threshold_b = MAX_EPIPOLAR_DISTANCE * np.linalg.norm(lines_b[:, :2], axis=1)
        mask = ((residual <= threshold_a) & (residual <= threshold_b[:, None])).astype(np.uint8)
        forward = ratio_matches(desc_a, desc_b, mask)
        backward = ratio_matches(desc_b, desc_a, np.ascontiguousarray(mask.T))
        matches = [(a, b) for a, b in forward.items() if backward.get(b) == a]
        if not matches:
            continue
        a, b = np.array(matches).T
        homogeneous = cv2.triangulatePoints(projection[first], projection[second], pixel_a[a].T, pixel_b[b].T).T
        finite = np.isfinite(homogeneous).all(axis=1) & (np.abs(homogeneous[:, 3]) > 1e-12)
        xyz = homogeneous[finite, :3] / homogeneous[finite, 3:]
        a, b = a[finite], b[finite]
        reproj_a, _, valid_a = cameras[first].project(xyz)
        reproj_b, _, valid_b = cameras[second].project(xyz)
        error = np.maximum(np.linalg.norm(reproj_a - pixel_a[a], axis=1),
                           np.linalg.norm(reproj_b - pixel_b[b], axis=1))
        cosines = (cameras[first].pixel_rays(pixel_a[a]) * cameras[second].pixel_rays(pixel_b[b])).sum(axis=1)
        good = valid_a & valid_b & (error <= MAX_REPROJECTION) & (cosines <= cosine_limit)
        for ia, ib, point, residual in zip(a[good], b[good], xyz[good], error[good]):
            proposals.append((float(residual), (first, int(ia)), (second, int(ib)), point))

    ranked = sorted(proposals, key=lambda item: item[0])

    def deduplicate(indices):
        # Greedy matching is repeated on just the camera pairs in each subset.
        # Observations keep the indices of the original camera list.
        used = set()
        sparse, errors, observations = [], [], []
        considered = 0
        for residual, a, b, point in ranked:
            if a[0] not in indices or b[0] not in indices:
                continue
            considered += 1
            if a in used or b in used:
                continue
            used.update((a, b))
            sparse.append(point)
            errors.append(residual)
            observations.append((a[0], a[1], b[0], b[1]))
        points = np.asarray(sparse, dtype=np.float32).reshape(-1, 3)
        ids = np.asarray(observations, dtype=int).reshape(-1, 4)
        result = points, np.asarray(errors), ids, considered
        if track_pixels:
            endpoints = np.asarray([[features[a][0][i], features[b][0][j]] for a, i, b, j in ids])
            return (*result, endpoints.reshape(-1, 2, 2))
        return result

    if view_subsets is None:
        return deduplicate(set(range(len(train))))
    return {key: deduplicate(set(indices)) for key, indices in view_subsets.items()}


def prepare(np, torch, cv2, run, read_scene):
    torch.set_num_threads(1)
    base, ray_config, pilot = map(read_config, (BASE, RAY_RUN, SCORE_RUN))
    train, test = base["training_views"], base["held_out_views"]
    if len(train) != 8 or len(test) != 37 or set(train) & set(test):
        raise RuntimeError("Expected disjoint legacy 8-view input and 37 evaluation views")
    provenance = teacher_provenance(pilot, ray_config, base, train, test,
                                    sha256(SCORE_RUN / "coordinates_only.pth"))
    intrinsics, registered, cameras = load_cameras(train)
    bounds = np.asarray(base["bounds_world"])
    lower, upper = bounds
    center = bounds.mean(axis=0).astype(np.float32)
    scale = float((upper - lower)[0] / 2)
    levels = pilot["sigma_normalized"]
    with np.load(BASE / "initial_centers.npz") as saved:
        points = saved["B1"]
    rays = torch.from_numpy(anchor_rays(np, points, cameras))

    start = perf_counter()
    sparse, errors, observations, pairs = triangulate_training_images(np, cv2, train, cameras)
    triangulation_seconds = perf_counter() - start
    dense = teacher_training_points(np, pilot)

    def supported(cloud):
        return (((cloud >= lower) & (cloud <= upper)).all(axis=1)
                & (frustum_counts(np, cloud, cameras) >= 2))

    sparse_mask, dense_mask = supported(sparse), supported(dense)
    print(f"Training targets inside support: sparse {int(sparse_mask.sum())}/{len(sparse)}, "
          f"dense {int(dense_mask.sum())}/{len(dense)}", flush=True)
    dense, sparse = dense[dense_mask], sparse[sparse_mask]
    count = min(POINT_LIMIT, len(dense), len(sparse))
    if count < 256:
        raise RuntimeError(f"Only {count} matched source points after filtering, need at least one full batch")
    rng = np.random.default_rng(SEED)
    dense_ids = rng.choice(len(dense), count, replace=False)
    sparse_ids = rng.choice(len(sparse), count, replace=False)
    np.savez(run / "training_targets.npz", dense=dense[dense_ids], sparse=sparse[sparse_ids],
             sparse_observations=observations[sparse_mask][sparse_ids],
             sparse_max_pixel_error=errors[sparse_mask][sparse_ids])
    diagnostics = {}
    generated = {MODES[0]: points}
    for source, targets, modes in (("dense", dense[dense_ids], MODES[1:3]),
                                   ("sparse", sparse[sparse_ids], MODES[3:5])):
        start = perf_counter()
        models, losses = fit_models(np, torch, targets, cameras, center, scale, levels)
        training_seconds = perf_counter() - start
        for mode, ratio, model, loss in zip(modes, RATIOS, models, losses):
            sample_start = perf_counter()
            xyz, trace = generate(np, torch, model, ratio, points, cameras, rays, center, scale, bounds, levels)
            sampling_seconds = perf_counter() - sample_start
            generated[mode] = xyz
            torch.save(model.state_dict(), run / f"{mode}.pth")
            diagnostics[mode] = {
                **describe(np, xyz, cameras, lower, upper), "ratio": ratio, "sampler_trace": trace,
                "training_seconds_for_source_pair": training_seconds, "sampling_seconds": sampling_seconds,
                "mean_whitened_dsm_last_100_steps": loss,
                "displacement_world": quantiles(np, np.linalg.norm(xyz - points, axis=1)),
            }
        print(f"Trained both ratios on {count} {source} targets in {training_seconds:.1f} seconds", flush=True)
    for mode, xyz in generated.items():
        scene = run / mode / "scene"
        make_scene(scene, xyz, intrinsics, registered, train, test)
        np.testing.assert_allclose(check_scene(read_scene, scene, train, test), xyz, rtol=1e-6, atol=1e-7)
    np.savez(run / "initial_centers.npz", anchor_rays=rays.numpy(), **generated)
    write_json(run / "config.json", {
        "modes": MODES, "comparison_pairs": PAIRS, "provenance": provenance,
        "training_views": train, "held_out_views": test, "seed": SEED, "iterations_each": ITERATIONS,
        "initial_count_each": len(points), "training_target_count_each": count,
        "densification": "upstream default", "image_resolution": [780, 520], "initial_rgb_8bit": [128] * 3,
        "normalization": "common camera-derived cube center and half-width",
        "normalization_center": center.tolist(), "normalization_scale": scale,
        "bounds_world": bounds.tolist(), "sigma_normalized": levels, "noise_ratios": RATIOS,
        "sampler": ray_config["sampler"],
        "score_training": {key: ray_config["score_training"][key] for key in (
            "widths", "Adam_lr", "steps", "batch_size", "training_contexts_per_point")},
        "dense_source": "same-scene 255-view 3DGS teacher subset",
        "sparse_source": "two-view SIFT triangulation from training RGB only, full-scene poses fixed",
        "sparse_source_image_sha256": {name: sha256(DATA / "images_4" / name) for name in train},
        "initial_candidates_sha256": sha256(BASE / "initial_centers.npz"),
        "triangulation": {"sift_features_per_view": SIFT_FEATURES, "match_ratio": MATCH_RATIO,
                          "max_symmetric_epipolar_distance_px": MAX_EPIPOLAR_DISTANCE,
                          "max_reprojection_px": MAX_REPROJECTION, "min_parallax_degrees": MIN_PARALLAX_DEGREES},
        "environment": {"python": sys.version.split()[0], "torch": torch.__version__, "numpy": np.__version__,
                        "opencv": cv2.__version__, "cuda_visible": torch.cuda.is_available()},
    })
    write_json(run / "results.json", {
        "status": "cpu_preparation_complete", "triangulation_seconds": triangulation_seconds,
        "accepted_feature_pairs_before_dedup": pairs, "sparse_points_before_support_filter": len(errors),
        "sparse_points_in_support": len(sparse), "dense_points_in_support": len(dense),
        "sparse_selected_max_reprojection_px": quantiles(np, errors[sparse_mask][sparse_ids]),
        "diagnostics": diagnostics, "rendering": "pending", "independent_geometry_reference": "unavailable",
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    phase = parser.add_mutually_exclusive_group(required=True)
    phase.add_argument("--prepare-only", action="store_true")
    phase.add_argument("--run-id", help="Train/evaluate a prepared teacher-source run in a new GPU directory")
    args = parser.parse_args()
    if args.run_id and (Path(args.run_id).name != args.run_id or not args.run_id.startswith(PREFIX)):
        parser.error("--run-id must name a prepared bonsai-teacher-source run")
    np = configure_local_dependencies()
    import torch
    from scene.dataset_readers import readColmapSceneInfo

    read_scene = partial(readColmapSceneInfo, llffhold=0)
    if args.prepare_only:
        import cv2

        run = Path(mkdtemp(dir=ROOT / "runs", prefix=PREFIX))
        print(f"Preparing comparison: {run}", flush=True)
        try:
            prepare(np, torch, cv2, run, read_scene)
        except Exception as error:
            write_json(run / "failure.json", {"stage": "preparation", "torch": torch.__version__,
                                              "numpy": np.__version__, "opencv": cv2.__version__, "error": repr(error)})
            raise
        print(f"CPU results: {run / 'results.json'}", flush=True)
    else:
        run = ROOT / "runs" / args.run_id
        config = read_config(run)
        if tuple(config["modes"]) != MODES:
            raise SystemExit("The prepared run uses different experiment groups.")
        if not torch.cuda.is_available():
            raise SystemExit("Run the GPU comparison in the RTX A5000 notebook terminal.")
        train_and_compare(np, torch, run, read_scene, modes=MODES, pairs=config["comparison_pairs"])


if __name__ == "__main__":
    main()
