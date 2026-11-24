"""Prepare or run the controlled Bonsai track-reference 3DGS pilot."""

import argparse
from contextlib import redirect_stderr, redirect_stdout
from functools import partial
import json
from pathlib import Path
from time import perf_counter
import traceback
from unittest.mock import patch

from run import (ROOT, configure_local_dependencies, load_cameras, make_scene, optimization_options,
                 read_cloud, run_upstream, sha256, summarize, write_csv, write_json, cached_lpips, score_lpips)
from final_suite import fixed_centers
from run_bonsai_isotropic_comparison import check_scene
from run_bonsai_prior_schedule import ExperimentTrace

ARMS = ('A-original', 'B-reference', 'C-random')
STEPS = (1, 100, 250, 500, 1000)


def prepare(np, stage_one, output, seed, reader):
    result = json.loads((stage_one / 'results.json').read_text())
    audit = json.loads((stage_one / 'config.json').read_text())
    if not result['gate_pass']:
        raise ValueError('Stage 1 did not meet the pilot criteria')
    train, test = audit['training_views'], audit['render_held_out_views']
    if len(set(train + test)) != 45 or set(audit['eligible_reference_views']) & set(train + test):
        raise ValueError('The 8/37/reference protocol is not disjoint')
    with np.load(stage_one / 'positions.npz') as saved:
        original, corrected, rgb, accepted = (saved[key] for key in ('original', 'corrected', 'rgb', 'accepted'))
    if len(original) != 831 or len(accepted) != result['accepted'] or not np.isfinite(corrected).all():
        raise ValueError('Stage 1 positions do not match the audited counts')
    moved = np.where(np.any(corrected != original, axis=1))[0]
    np.testing.assert_array_equal(np.sort(accepted), moved)
    lengths = np.linalg.norm(corrected.astype(np.float64) - original, axis=1)
    direction = np.random.default_rng(seed).normal(size=(len(moved), 3))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    randomized = original.copy()
    randomized[moved] = original[moved] + direction * lengths[moved, None]
    random_lengths = np.linalg.norm(randomized.astype(np.float64) - original, axis=1)
    np.testing.assert_allclose(random_lengths, lengths, rtol=0, atol=2e-6)
    intrinsics, registered, _ = load_cameras(train)
    arm_records = {}
    for arm, xyz in zip(ARMS, (original, corrected, randomized), strict=True):
        scene = output / arm / 'scene'
        make_scene(scene, xyz, intrinsics, registered, train, test, colors=rgb)
        np.testing.assert_array_equal(check_scene(reader, scene, train, test, count=len(original)), xyz)
        ply = scene / 'sparse/0/points3D.ply'
        _, stored_rgb = read_cloud(np, ply)
        np.testing.assert_array_equal(stored_rgb, rgb)
        arm_records[arm] = {'ply_sha256': sha256(ply), 'moved': int(np.any(xyz != original, axis=1).sum()),
                            'files': {name: sha256(scene / 'sparse/0' / name)
                                      for name in ('cameras.txt', 'images.txt', 'test.txt')}}
    if any(entry['files'] != arm_records[ARMS[0]]['files'] for entry in arm_records.values()):
        raise ValueError('Pilot pose or image split changed across arms')
    parameters, densification = optimization_options(STEPS[-1])
    write_csv(output / 'movement.csv', [
        {'row': index, 'reference_world': float(reference), 'random_world': float(random)}
        for index, (reference, random) in enumerate(zip(lengths, random_lengths, strict=True))])
    config = {
        'stage_one': str(stage_one.relative_to(ROOT)), 'positions_sha256': sha256(stage_one / 'positions.npz'),
        'training_views': train, 'held_out_views': test, 'seed': seed, 'steps': STEPS, 'arms': arm_records,
        'initial_gaussians': len(original), 'random_length_max_difference_world': float(np.max(abs(lengths - random_lengths))),
        'optimization': parameters, 'scheduled_densification': densification,
        'code_sha256': sha256(Path(__file__)),
    }
    write_json(output / 'prepared.json', config)


def run_arm(np, torch, arm, reader, original, config, criterion):
    from scene import sceneLoadTypeCallbacks

    scene, model = arm / 'scene', arm / 'model'
    expected, _ = read_cloud(np, scene / 'sparse/0/points3D.ply')
    trace = ExperimentTrace(arm / 'trace', {'seed': config['seed'], 'pose_protocol': 'known-pose'})
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    with patch.dict(sceneLoadTypeCallbacks, {'Colmap': reader}):
        with fixed_centers(np, torch, original, expected):
            run_upstream('train.py', (
                '-s', scene, '-m', model, '-i', 'images_4', '--eval', '-r', 1, '--data_device', 'cpu',
                '--disable_viewer', '--seed', config['seed'], '--iterations', STEPS[-1],
                '--test_iterations', -1, '--save_iterations', *STEPS, '--checkpoint_iterations', STEPS[-1],
            ), init_globals={'experiment_trace': trace})
        torch.cuda.synchronize()
        training_seconds = perf_counter() - started
        peak = torch.cuda.max_memory_allocated()
        convergence = []
        for step in STEPS:
            run_upstream('render.py', ('-m', model, '--iteration', step, '--skip_train'))
            result = summarize(model, np, iterations=step, held_out_count=len(config['held_out_views']))
            for name, view in zip(sorted(result['per_view']), config['held_out_views'], strict=True):
                result['per_view'][name]['image'] = view
            if step == STEPS[-1] and criterion is not None:
                try:
                    score_lpips(np, torch, criterion, model, step, result)
                except (OSError, RuntimeError) as error:
                    print(f'LPIPS unavailable: {error}', flush=True)
                    result['LPIPS'] = None
                    for item in result['per_view'].values():
                        item.pop('LPIPS', None)
            write_json(arm / f'view-metrics-{step}.json', result)
            convergence.append({'iteration': step, 'PSNR': result['PSNR'], 'SSIM': result['SSIM'],
                                'gaussians': result['final_gaussians']})
    first = json.loads(trace.training.read_text().splitlines()[0])
    checkpoint = model / f'chkpnt{STEPS[-1]}.pth'
    if first['iteration'] != 1 or not checkpoint.is_file():
        raise RuntimeError('Missing initial trace or final checkpoint')
    result.update(initial_training_view=first['train_view'], initial_training_loss=first['render_loss'],
                  training_seconds=training_seconds, peak_training_bytes=peak,
                  checkpoint=str(checkpoint.relative_to(ROOT)), convergence=convergence)
    write_json(arm / 'results.json', result)
    return result


def gpu(np, torch, prepared, output, reader):
    config = json.loads((prepared / 'prepared.json').read_text())
    if config['steps'] != list(STEPS):
        raise ValueError('Prepared and runner snapshots differ')
    original, _ = read_cloud(np, prepared / ARMS[0] / 'scene/sparse/0/points3D.ply')
    output.mkdir(exist_ok=False)
    config.update(prepared=str(prepared.relative_to(ROOT)), device=torch.cuda.get_device_name(0),
                  torch=torch.__version__, cuda=torch.version.cuda, runner_sha256=sha256(Path(__file__)))
    write_json(output / 'config.json', config)
    try:
        try:
            criterion = cached_lpips(torch)
        except (OSError, RuntimeError, ImportError):
            criterion = None
        results = {}
        for name in ARMS:
            scene = prepared / name / 'scene'
            record = config['arms'][name]
            expected_files = record['files'] | {'points3D.ply': record['ply_sha256']}
            if any(sha256(scene / 'sparse/0' / file) != digest for file, digest in expected_files.items()):
                raise ValueError(f'Prepared input changed for {name}')
            arm = output / name
            arm.mkdir()
            (arm / 'scene').symlink_to(scene.resolve(), target_is_directory=True)
            with (arm / 'run.log').open('x') as log, redirect_stdout(log), redirect_stderr(log):
                results[name] = run_arm(np, torch, arm, reader, original, config, criterion)
        if len({result['initial_training_view'] for result in results.values()}) != 1:
            raise ValueError('Paired arms did not begin with the same training view')
        base = results[ARMS[0]]
        rows = []
        for key, view in base['per_view'].items():
            row = {'image': view['image']}
            for arm, result in results.items():
                for metric in ('PSNR', 'SSIM'):
                    row[f'{arm}-{metric}'] = result['per_view'][key][metric]
                    row[f'{arm}-delta-{metric}'] = result['per_view'][key][metric] - view[metric]
            rows.append(row)
        write_csv(output / 'per_view.csv', rows)
        write_csv(output / 'convergence.csv', [
            {'arm': arm, **row} for arm, result in results.items() for row in result['convergence']])
        contrasts = {}
        for arm in ARMS[1:]:
            differences = [row[f'{arm}-delta-PSNR'] for row in rows]
            contrasts[arm] = {'delta_PSNR': results[arm]['PSNR'] - base['PSNR'],
                              'delta_SSIM': results[arm]['SSIM'] - base['SSIM'],
                              'worst_view_delta_PSNR': min(differences),
                              'degraded_view_fraction': sum(value < 0 for value in differences) / len(differences)}
        write_json(output / 'results.json', {
            'arms': {arm: {key: value for key, value in result.items() if key != 'per_view'}
                     for arm, result in results.items()},
            'contrasts_vs_A': contrasts, 'reference_delta_PSNR_vs_random': results[ARMS[1]]['PSNR'] - results[ARMS[2]]['PSNR'],
            'repeat_gate': (contrasts[ARMS[1]]['delta_PSNR'] >= .10
                            and results[ARMS[1]]['PSNR'] - results[ARMS[2]]['PSNR'] >= .10
                            and contrasts[ARMS[1]]['delta_SSIM'] >= 0),
        })
    except Exception:
        (output / 'failure.log').write_text(traceback.format_exc())
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--prepare-from', type=Path, help='Stage 1 output directory')
    source.add_argument('--gpu-from', type=Path, help='CPU-prepared Stage 2 input')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=0, help='Preparation seed, shared by all arms')
    args = parser.parse_args()
    np = configure_local_dependencies()
    import torch
    from scene.dataset_readers import readColmapSceneInfo

    torch.set_num_threads(1)
    reader = partial(readColmapSceneInfo, llffhold=0)
    output = args.output.resolve()
    if not output.is_relative_to(ROOT / 'runs'):
        parser.error('Use a fresh directory inside the project runs directory')
    if args.prepare_from is not None:
        output.mkdir(exist_ok=False)
        prepare(np, args.prepare_from.resolve(), output, args.seed, reader)
        print(f'Prepared {output}', flush=True)
    elif torch.cuda.is_available():
        gpu(np, torch, args.gpu_from.resolve(), output, reader)
        print(f'Completed {output}', flush=True)
    else:
        parser.error('CUDA unavailable. Run this command in the user GPU terminal.')
