"""Read archived Bonsai SfM and measure repeatability of track-based corrections."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import platform
import runpy
from time import perf_counter

import cv2
import numpy as np
from PIL import Image
import scipy
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from run_bonsai_sparse_colmap import sift_points
from run_bonsai_teacher_comparison import SIFT_FEATURES, SEED
from run_bonsai_refinement_comparison import DATA, sha256
from run_b0_smoke import ROOT, SOURCE
from ncsn.geometry import PinholeCamera


ARCHIVE = ROOT / 'runs/bonsai-sparse-colmap-v0a4qti7'
LIMITS = {
    'match_radius_px': 1.0, 'min_views_per_group': 3, 'min_parallax_deg': 2.0,
    'max_fit_median_px': 1.5, 'min_cosine': 0.5, 'min_gain_px': 0.10, 'min_moves': 50,
}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def describe(values):
    if not len(values):
        return None
    return dict(zip(('min', 'p25', 'median', 'p75', 'p95', 'max'),
                    np.percentile(values, [0, 25, 50, 75, 95, 100]).tolist()))


def input_lookup(training, registered, intrinsics, size, data=DATA):
    """Find unambiguous cross-detector associations in the same image."""
    lookup = []
    sift = cv2.SIFT_create(nfeatures=SIFT_FEATURES)
    cv2.setRNGSeed(SEED)
    for name in training:
        image = registered[name]
        calibration = intrinsics[image.camera_id]
        scale = np.asarray(size) / [calibration.width, calibration.height]
        with Image.open(data / 'images_4' / name) as rgb:
            keypoints, _ = sift.detectAndCompute(np.asarray(rgb.convert('L')), None)
        pixels = np.array([keypoint.pt for keypoint in keypoints], dtype=np.float64) + .5
        observed = image.point3D_ids >= 0
        xy = image.xys[observed] * scale
        ids = image.point3D_ids[observed]
        matches = cKDTree(xy).query_ball_point(pixels, LIMITS['match_radius_px'])
        unique = []
        for pixel, indices in zip(pixels, matches, strict=True):
            tracks = set(ids[indices])
            if len(tracks) != 1:
                unique.append((None, None, 'ambiguous' if tracks else 'no_pixel_match'))
            else:
                distance = np.linalg.norm(xy[indices] - pixel, axis=1).min()
                unique.append((int(tracks.pop()), float(distance), 'unique'))
        lookup.append((pixels, unique))
    return lookup


def project(point, rotations, translations, focal, principal):
    camera = rotations @ point + translations
    depth = camera[:, 2]
    safe_depth = np.where(np.abs(depth) > 1e-10, depth, 1e-10)
    return camera[:, :2] / safe_depth[:, None] * focal + principal, depth


def arrays(observations):
    cams, pixels = zip(*observations)
    return (np.array([cam.rotation for cam in cams]), np.array([cam.translation for cam in cams]),
            np.array([cam.focal for cam in cams]), np.array([cam.principal_point for cam in cams]),
            np.array(pixels))


def median_error(point, data):
    pixels, depth = project(point, *data[:-1])
    return float(np.median(np.linalg.norm(pixels - data[-1], axis=1))) if np.all(depth > 0) else None


def fit(data):
    rotations, translations, focal, principal, pixels = data
    rays = (pixels - principal) / focal
    projection = np.concatenate((rotations, translations[:, :, None]), axis=2)
    equations = rays[:, :, None] * projection[:, 2:3, :] - projection[:, :2, :]
    world_rays = np.einsum('ni,nij->nj', np.column_stack((rays, np.ones(len(rays)))), rotations)
    world_rays /= np.linalg.norm(world_rays, axis=1, keepdims=True)
    parallax = float(np.degrees(np.arccos(np.clip((world_rays @ world_rays.T).min(), -1, 1))))
    if parallax < LIMITS['min_parallax_deg']:
        return None, parallax, 'low_parallax'
    _, _, right = np.linalg.svd(equations.reshape(-1, 4), full_matrices=False)
    if abs(right[-1, 3]) < 1e-10:
        return None, parallax, 'dlt_at_infinity'
    initial = right[-1, :3] / right[-1, 3]

    def residual(point):
        projected, _ = project(point, rotations, translations, focal, principal)
        return (projected - pixels).ravel()

    result = least_squares(residual, initial, loss='soft_l1', f_scale=1., max_nfev=60)
    point = result.x
    center = rotations @ point + translations
    depth = center[:, 2]
    if not result.success or np.any(depth <= 0):
        return None, parallax, 'fit_or_cheirality'
    error = median_error(point, data)
    if error > LIMITS['max_fit_median_px']:
        return None, parallax, 'high_fit_error'
    jacobian = ((rotations[:, :2] - center[:, :2, None] / depth[:, None, None] * rotations[:, 2:3])
                * focal[:, :, None] / depth[:, None, None])
    smallest = np.linalg.svd(jacobian.reshape(-1, 3), compute_uv=False)[-1]
    if smallest <= 1e-10:
        return None, parallax, 'singular_uncertainty'
    return (point, error, float(1 / smallest)), parallax, 'fit'


def stage_one(output, scene='bonsai', data_override=None):
    started = perf_counter()
    is_bonsai = scene == 'bonsai'
    data = data_override or (DATA if is_bonsai else ROOT / 'runs/ncsn-final-multi-nxu3qlkn/data' / scene)
    info = json.loads((ARCHIVE / 'config.json').read_text()) if is_bonsai else {}
    model = data / 'sparse/0'
    loader = runpy.run_path(str(SOURCE / 'scene/colmap_loader.py'))
    intrinsics = loader['read_intrinsics_binary'](model / 'cameras.bin')
    registered = {image.name: image for image in loader['read_extrinsics_binary'](model / 'images.bin').values()}
    names = sorted(registered)
    if is_bonsai:
        training, held_out = info['training_views'], info['held_out_views']
    else:
        held_out = names[::8]
        pool = sorted(set(names) - set(held_out))
        training = [pool[i] for i in np.linspace(0, len(pool)-1, 8, dtype=int)]
    assert len(set(training)) == 8 and not set(training) & set(held_out)
    sizes = []
    cameras = []
    for name in training:
        image = registered[name]
        with Image.open(data / 'images_4' / name) as rgb:
            sizes.append(rgb.size)
        cameras.append(PinholeCamera.from_colmap(intrinsics[image.camera_id], image, sizes[-1]))
    size = sizes[0]
    if any(item != size for item in sizes):
        raise ValueError('Expected common image dimensions across training views')
    hashes = {name: sha256(data / 'images_4' / name) for name in training}
    pose_hashes = {path.name: sha256(path) for path in (model / 'cameras.bin', model / 'images.bin')}
    if is_bonsai:
        assert hashes == info['input_sha256'] and pose_hashes == info['full_scene_pose_sha256']
        assert size == tuple(info['image_resolution'])
    extra = sorted(set(registered) - set(training) - set(held_out))
    config = {
        'scene': scene, 'training_views': training, 'render_held_out_views': held_out,
        'eligible_reference_views': extra, 'data': str(data.relative_to(ROOT)),
        'archived_sparse': str((ARCHIVE / 'triangulation.npz').relative_to(ROOT)) if is_bonsai else None,
        'archived_sparse_sha256': sha256(ARCHIVE / 'triangulation.npz') if is_bonsai else None,
        'pose_sha256': pose_hashes, 'rgb_sha256': hashes,
        'script_sha256': sha256(Path(__file__)), 'limits': LIMITS, 'image_size': size,
        'environment': {'python': platform.python_version(), 'numpy': np.__version__,
                        'scipy': scipy.__version__, 'opencv': cv2.__version__},
        'protocol': 'Fixed full-scene pose; full-scene track associations for labels only; render held-out views excluded from fit',
    }
    write_json(output / 'config.json', config)
    xyz, rgb, regenerated_errors, observations, _, _ = sift_points(np, training, cameras, data=data)
    if is_bonsai:
        with np.load(ARCHIVE / 'triangulation.npz') as archive:
            for key, actual in (('xyz', xyz), ('rgb', rgb), ('observations', observations)):
                np.testing.assert_array_equal(actual, archive[key])
            np.testing.assert_allclose(regenerated_errors, archive['max_reprojection_error_px'], atol=1e-9, rtol=0)
    lookup = input_lookup(training, registered, intrinsics, size, data)
    # Save input features independently of which rows match the full-view labels.
    input_pixels = np.stack([np.stack([lookup[a][0][ia], lookup[b][0][ib]])
                             for a, ia, b, ib in observations])
    np.savez_compressed(output / 'input_geometry.npz', xyz=xyz, rgb=rgb,
                        observation_views=observations[:, (0, 2)], pixels=input_pixels,
                        max_error_px=regenerated_errors,
                        rotations=np.array([cam.rotation for cam in cameras]),
                        translations=np.array([cam.translation for cam in cameras]),
                        focal=np.array([cam.focal for cam in cameras]),
                        principal=np.array([cam.principal_point for cam in cameras]))
    rows = [{'row': index, 'status': 'unclassified'} for index in range(len(xyz))]
    candidates = {}
    pixel_errors = []
    for row, (a, ia, b, ib) in zip(rows, observations, strict=True):
        index = row['row']
        pixel_error = max(np.linalg.norm(cameras[view].project(xyz[index])[0] - lookup[view][0][key])
                          for view, key in ((a, ia), (b, ib)))
        pixel_errors.append(pixel_error)
        # The archived XYZ is float32; the archived reprojection was measured before rounding.
        if abs(pixel_error - regenerated_errors[index]) >= 1e-3:
            raise ValueError(f"Recovered SIFT observation disagrees at row {index}: "
                             f"{pixel_error:.7f} vs {regenerated_errors[index]:.7f} px")
        (id_a, dist_a, status_a), (id_b, dist_b, status_b) = lookup[a][1][ia], lookup[b][1][ib]
        row.update(input_view_a=training[a], input_view_b=training[b], match_a=status_a, match_b=status_b,
                   track_a=id_a, track_b=id_b, match_distance_a=dist_a, match_distance_b=dist_b)
        if id_a is None or id_b is None:
            row['status'] = 'ambiguous_pixel' if 'ambiguous' in (status_a, status_b) else 'no_pixel_match'
        elif id_a != id_b:
            row['status'] = 'different_tracks'
        else:
            candidates.setdefault(id_a, []).append((dist_a + dist_b, index))
    tracks = {}
    for track_id, entries in candidates.items():
        winner = min(entries)[1]
        tracks[track_id] = winner
        for _, index in entries:
            rows[index]['status'] = 'pending' if index == winner else 'duplicate_track'

    extra_observations = {track_id: [] for track_id in tracks}
    extra_cameras = {}
    for name in extra:
        image = registered[name]
        calibration = intrinsics[image.camera_id]
        camera = PinholeCamera.from_colmap(calibration, image, size)
        extra_cameras[name] = camera
        scale = np.asarray(size) / [calibration.width, calibration.height]
        counts = Counter(track for track in image.point3D_ids if track in tracks)
        for pixel, track in zip(image.xys, image.point3D_ids, strict=True):
            if counts[track] == 1:
                extra_observations[track].append((name, pixel * scale))

    reference_a = np.full_like(xyz, np.nan, dtype=np.float64)
    reference_b = np.full_like(reference_a, np.nan)
    corrected = xyz.copy()
    for track_id, index in tracks.items():
        row = rows[index]
        by_name = extra_observations[track_id]
        groups = (by_name[::2], by_name[1::2])
        row.update(track_id=track_id, extra_a=len(groups[0]), extra_b=len(groups[1]),
                   views_a=' '.join(name for name, _ in groups[0]), views_b=' '.join(name for name, _ in groups[1]))
        if min(map(len, groups)) < LIMITS['min_views_per_group']:
            row['status'] = 'insufficient_extra_views'
            continue
        a, b = [arrays([(extra_cameras[name], pixel) for name, pixel in group]) for group in groups]
        result_a, angle_a, status_a = fit(a)
        result_b, angle_b, status_b = fit(b)
        row.update(parallax_a=angle_a, parallax_b=angle_b, fit_a=status_a, fit_b=status_b)
        if result_a is None or result_b is None:
            row['status'] = 'reference_fit_rejected'
            continue
        (point_a, error_a, sigma_a), (point_b, error_b, sigma_b) = result_a, result_b
        original = xyz[index]
        before_a, before_b = median_error(original, a), median_error(original, b)
        cross_a, cross_b = median_error(point_b, a), median_error(point_a, b)
        if any(value is None for value in (before_a, before_b, cross_a, cross_b)):
            row['status'] = 'cross_cheirality_rejected'
            continue
        reference_a[index], reference_b[index] = point_a, point_b
        delta_a, delta_b = point_a - original, point_b - original
        norm_a, norm_b = map(float, (np.linalg.norm(delta_a), np.linalg.norm(delta_b)))
        gap = float(np.linalg.norm(point_a - point_b))
        cosine = float(np.clip(delta_a @ delta_b / (norm_a * norm_b), -1, 1)) if norm_a * norm_b else 0.
        gain_a, gain_b = before_a - cross_a, before_b - cross_b
        row.update(status='eligible', fit_error_a=error_a, fit_error_b=error_b, sigma_axis_a=sigma_a,
                   sigma_axis_b=sigma_b, move_a=norm_a, move_b=norm_b, ref_gap=gap, cosine=cosine,
                   original_on_a=before_a, original_on_b=before_b, b_on_a=cross_a, a_on_b=cross_b,
                   gain_a=gain_a, gain_b=gain_b, gain=(gain_a + gain_b) / 2)
        if min(gain_a, gain_b) > 0 and cosine >= LIMITS['min_cosine'] and gap < min(norm_a, norm_b):
            pooled = tuple(np.concatenate((part_a, part_b)) for part_a, part_b in zip(a, b, strict=True))
            joint, _, row['pooled_fit'] = fit(pooled)
            if joint is not None:
                corrected[index] = joint[0]
                row['status'] = 'accepted'

    eligible = [row for row in rows if 'gain' in row]
    accepted = [row for row in eligible if row['status'] == 'accepted']
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (output / 'tracks.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(output / 'positions.npz', original=xyz, rgb=rgb, reference_a=reference_a,
                        reference_b=reference_b, corrected=corrected, accepted=[row['row'] for row in accepted])
    gains = [row['gain'] for row in eligible]
    stats = {
        'total': len(rows), 'statuses': dict(Counter(row['status'] for row in rows)),
        'same_track_before_dedup': sum(map(len, candidates.values())), 'unique_tracks': len(tracks),
        'eligible': len(eligible), 'accepted': len(accepted),
        'both_directions_improved': sum(min(row['gain_a'], row['gain_b']) > 0 for row in eligible),
        'archived_keypoint_max_error_delta_px': float(np.max(np.abs(np.asarray(pixel_errors) - regenerated_errors))),
        'statistics': {key: describe([row[key] for row in eligible]) for key in (
            'original_on_a', 'original_on_b', 'b_on_a', 'a_on_b', 'gain', 'gain_a', 'gain_b',
            'ref_gap', 'cosine', 'move_a', 'move_b', 'sigma_axis_a', 'sigma_axis_b')},
        'accepted_movement': describe(np.linalg.norm((corrected - xyz)[[row['row'] for row in accepted]], axis=1)),
        'gate_pass': bool(len(accepted) >= LIMITS['min_moves'] and np.median(gains) >= LIMITS['min_gain_px']),
        'seconds': perf_counter() - started,
    }
    for key, thresholds in (('extra', (3, 5, 9, 1000)), ('parallax', (2, 5, 15, 180.001))):
        bins = []
        for lower, upper in zip(thresholds[:-1], thresholds[1:]):
            subset = [row for row in eligible if lower <= min(row[f'{key}_a'], row[f'{key}_b']) < upper]
            bins.append({'lower': lower, 'upper_exclusive': upper, 'count': len(subset),
                         'accepted': sum(row['status'] == 'accepted' for row in subset),
                         'gain': describe([row['gain'] for row in subset])})
        stats[f'by_min_{key}'] = bins
    write_json(output / 'results.json', stats)
    plot(output, xyz, eligible, accepted)
    print(json.dumps(stats, indent=2, allow_nan=False), flush=True)


def plot(output, xyz, eligible, accepted):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout='constrained')
    axes[0].hist([row['gain'] for row in eligible], bins=24)
    axes[0].axvline(0, color='black', linewidth=1)
    axes[0].set(xlabel='Cross-reprojection improvement (px)', ylabel='Eligible tracks')
    axes[1].scatter([min(row['move_a'], row['move_b']) for row in eligible],
                    [row['ref_gap'] for row in eligible], s=12, alpha=.6)
    upper = max(axes[1].get_xlim()[1], axes[1].get_ylim()[1])
    axes[1].plot([0, upper], [0, upper], color='black', linewidth=1)
    axes[1].set(xlabel='Smaller correction norm (world)', ylabel='A/B reference gap (world)')
    axes[2].scatter(xyz[:, 0], xyz[:, 2], s=6, alpha=.24, label='All input points')
    if accepted:
        moved = xyz[[row['row'] for row in accepted]]
        axes[2].scatter(moved[:, 0], moved[:, 2], s=10, label='Accepted')
    axes[2].legend(frameon=False)
    axes[2].set(xlabel='World X', ylabel='World Z', aspect='equal')
    fig.savefig(output / 'track_geometry.png', dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='New directory for this run')
    parser.add_argument('--scene', choices=('bonsai', 'counter', 'room', 'kitchen', 'bicycle', 'garden', 'stump', 'flowers', 'treehill'),
                        default='bonsai')
    parser.add_argument('--data', type=Path, help='Prepared scene data inside the project')
    args = parser.parse_args()
    output = args.output
    output.mkdir(exist_ok=False)
    try:
        stage_one(output, args.scene, args.data.resolve() if args.data else None)
    except Exception as error:
        write_json(output / 'failure.json', {'type': type(error).__name__, 'message': str(error)})
        raise
