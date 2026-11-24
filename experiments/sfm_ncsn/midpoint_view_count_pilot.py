"""Measure paired midpoint-insertion effects in nested Bonsai 8/32-view protocols."""

from argparse import ArgumentParser
import csv
from functools import partial
import json
from pathlib import Path
import traceback

from guided_densification import (ROOT, SOURCE_SCENE, configure_local_dependencies, gpu,
                                  load_common, midpoint_candidates, tensors_from_capture)
from midpoint_opacity_pilot import OPACITY_CAP, SOURCE_RUN
from run import load_cameras, make_scene, sha256, verified_inputs, write_csv, write_json


def nested_views(registered, train, test):
    """Fill gaps in the capture sequence with 24 deterministic additional views."""
    names = sorted(registered)
    positions = {name: i for i, name in enumerate(names)}
    eligible = set(names) - set(test)
    if len(train) != 8 or not set(train) <= eligible:
        raise ValueError('Expected eight training views disjoint from the evaluation views')
    chosen = set(train)
    while len(chosen) < 32:
        def separation(name):
            offsets = (abs(positions[name] - positions[other]) for other in chosen)
            return min(min(delta, len(names) - delta) for delta in offsets)

        chosen.add(max(sorted(eligible - chosen), key=separation))
    return sorted(chosen)


def fixed_extent_reader(*args, original_reader, extent, **kwargs):
    scene = original_reader(*args, **kwargs)
    return scene._replace(nerf_normalization={**scene.nerf_normalization, 'radius': extent})


def prepare(np, output, reader):
    original, rgb, _, train, test, _, bounds, provenance, _ = verified_inputs(np, reader)
    if len(test) != 37:
        raise ValueError('Expected 37 evaluation views')
    intrinsics, registered, cameras8 = load_cameras(train)
    train32 = nested_views(registered, train, test)
    if len(train32) != 32 or not set(train) < set(train32) or set(train32) & set(test):
        raise ValueError('Unexpected nested training/evaluation split')
    paths = {8: SOURCE_SCENE, 32: output / 'scene32'}
    make_scene(paths[32], original, intrinsics, registered, train32, test, colors=rgb)
    extent = None
    for count, names in ((8, train), (32, train32)):
        scene = reader(str(paths[count]), 'images_4', '', True, False)
        if ([cam.image_name for cam in scene.train_cameras] != names
                or [cam.image_name for cam in scene.test_cameras] != test):
            raise ValueError(f'Unexpected camera split in {count}-view scene')
        np.testing.assert_array_equal(scene.point_cloud.points, original)
        np.testing.assert_array_equal(np.rint(scene.point_cloud.colors * 255).astype(np.uint8), rgb)
        if count == 8:
            extent = float(scene.nerf_normalization['radius'])
    fixed_reader = partial(fixed_extent_reader, original_reader=reader, extent=extent)
    for path in paths.values():
        assert fixed_reader(str(path), 'images_4', '', True, False).nerf_normalization['radius'] == extent
    return paths, fixed_reader, {8: train, 32: train32}, test, cameras8, bounds, provenance, extent


def summarize_view_count(output, test):
    results, by_view = {}, {}
    for count in (8, 32):
        arm = output / f'views-{count}'
        results[count] = json.loads((arm / 'results.json').read_text())
        with (arm / 'per_view.csv').open() as csv_file:
            by_view[count] = list(csv.DictReader(csv_file))
        if [row['image'] for row in by_view[count]] != test:
            raise ValueError('Evaluation views differ across training view counts')
    interaction = {metric: results[32]['contrasts']['B-minus-A'][metric]
                   - results[8]['contrasts']['B-minus-A'][metric] for metric in ('PSNR', 'SSIM')}
    rows = []
    for row8, row32 in zip(by_view[8], by_view[32], strict=True):
        delta8 = float(row8['B-minus-A-PSNR'])
        delta32 = float(row32['B-minus-A-PSNR'])
        rows.append({'image': row8['image'], 'midpoint_minus_vanilla_8_dB': delta8,
                     'midpoint_minus_vanilla_32_dB': delta32, 'interaction_dB': delta32-delta8})
    write_csv(output / 'per_view.csv', rows)
    write_json(output / 'results.json', {
        'views': results, 'delta_at_32_minus_delta_at_8': interaction,
    })


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--cpu-check', action='store_true')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    np = configure_local_dependencies()
    import torch
    from scene.dataset_readers import readColmapSceneInfo

    torch.set_num_threads(1)
    if not args.cpu_check and not torch.cuda.is_available():
        parser.error('Run the GPU experiment in the user GPU terminal.')
    output = args.output.resolve()
    if not output.is_relative_to(ROOT / 'runs'):
        parser.error('Use a fresh output directory under runs/')
    output.mkdir(exist_ok=False)
    try:
        reader = partial(readColmapSceneInfo, llffhold=0)
        paths, reader, training, test, cameras8, bounds, provenance, extent = prepare(np, output, reader)
        write_json(output / 'config.json', {
            'seed': args.seed, 'initial_points': 831, 'training_views': training, 'held_out_views': test,
            'opacity_cap': OPACITY_CAP, 'candidate_count': 256, 'fixed_camera_extent': extent,
            'candidate_frustum_views': training[8], 'scene_paths': {n: str(p.relative_to(ROOT)) for n, p in paths.items()},
            'initial_ply_sha256': {n: sha256(p / 'sparse/0/points3D.ply') for n, p in paths.items()},
            'added_training_rgb_sha256': {name: sha256(paths[32] / 'images_4' / name)
                                          for name in sorted(set(training[32]) - set(training[8]))},
            'code_sha256': sha256(Path(__file__)), 'pose_protocol': provenance['pose_protocol'],
        })
        if args.cpu_check:
            state = load_common(torch, SOURCE_RUN / 'common-600.pth', 'cpu')
            _, _, _, edges, _, midpoint, _ = midpoint_candidates(
                np, torch, tensors_from_capture(state['gaussian']), cameras8, bounds)
            with np.load(SOURCE_RUN / 'candidates.npz') as archived:
                np.testing.assert_array_equal(midpoint, archived['midpoint'])
                np.testing.assert_array_equal(edges, archived['parents'])
            write_json(output / 'cpu_check.json', {'initial_cloud_and_nested_splits': 'passed',
                                                   'archived_midpoint_candidates_reproduced': len(edges)})
        else:
            for count in (8, 32):
                directory = output / f'views-{count}'
                directory.mkdir()
                print(f'Bonsai {count}-view pair', flush=True)
                gpu(np, torch, directory, args.seed, reader, None, bounds, cameras8, training[count], test,
                    scene_path=paths[count], midpoint_opacity_cap=OPACITY_CAP)
            summarize_view_count(output, test)
    except (Exception, KeyboardInterrupt):
        (output / 'failure.log').write_text(traceback.format_exc())
        raise
    print(f'Completed {output}', flush=True)


if __name__ == '__main__':
    main()
