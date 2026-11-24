"""Compare newborn midpoint opacity or scale from the completed Bonsai fork."""

from argparse import ArgumentParser
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from functools import partial
import json
from pathlib import Path
from time import perf_counter
import traceback
from unittest.mock import patch

from guided_densification import (END, FIELDS, FORK, ROOT, SOURCE_SCENE, ForkControl,
                                  configure_local_dependencies, load_common, run_upstream,
                                  sha256, summarize, write_csv, write_json)

SOURCE_RUN = ROOT / 'runs/guided-densification-gpu-seed0-retry-20261123-181617-98603'
ARMS = ('A-vanilla', 'B-midpoint', 'Bprime-opacity-cap')
SCALE_ARMS = ('A-vanilla', 'Bprime-opacity-cap', 'Bhalf-opacity-cap-scale-half')
OPACITY_CAP = .05
SCALE_FACTOR = .5


def load_inputs(np, source):
    checkpoint = source / 'common-600.pth'
    result = json.loads((source / 'results.json').read_text())
    config = json.loads((source / 'config.json').read_text())
    if sha256(checkpoint) != result['common_checkpoint_sha256'] or config['seed'] != 0:
        raise ValueError('Expected the completed seed-0 pilot checkpoint')
    with np.load(source / 'candidates.npz') as data:
        midpoint = {name: data['midpoint' if name == 'xyz' else name] for name in FIELDS}
    if not all(np.isfinite(v).all() and len(v) == 256 for v in midpoint.values()):
        raise ValueError('Unexpected midpoint candidates or attributes')
    # Adam stores opacity logits. Apply the bound in probability space via its logit.
    cap_logit = np.log(OPACITY_CAP / (1 - OPACITY_CAP))
    capped = dict(midpoint, opacity=np.minimum(midpoint['opacity'], cap_logit))
    changes = int(np.count_nonzero(capped['opacity'] != midpoint['opacity']))
    summary = {'source_run': str(source.relative_to(ROOT)), 'checkpoint_sha256': sha256(checkpoint),
               'candidates_sha256': sha256(source / 'candidates.npz'), 'opacity_cap': OPACITY_CAP,
               'candidate_count': len(midpoint['xyz']), 'opacity_changed': changes,
               'seed': config['seed'], 'training_views': config['training_views'],
               'held_out_views': config['held_out_views']}
    if not changes:
        raise ValueError('The opacity cap did not affect any candidate')
    return checkpoint, summary, (None, midpoint, capped)


def surviving_rows(mask, pruned):
    """Native split/clone appends untracked descendants before each prune."""
    if len(pruned) < len(mask):
        raise ValueError('Prune mask shorter than the tracked rows')
    extended = mask.new_zeros(pruned.shape)
    extended[:len(mask)] = mask
    return extended[~pruned]


class OpacityControl(ForkControl):
    def start(self, scene, model, options):
        state = super().start(scene, model, options)
        self.rows = model.get_xyz.new_zeros(len(model.get_xyz), dtype=self.torch.bool)
        before, _ = self.counts
        self.rows[before:] = True
        self.survival = []
        self.immediate = self.measure_training_views(scene, model, options)
        return state

    def measure_training_views(self, scene, model, options):
        from arguments import PipelineParams
        from train import SPARSE_ADAM_AVAILABLE, l1_loss, render, training_ssim

        torch = self.torch
        parser = ArgumentParser()
        params = PipelineParams(parser)
        pipe = params.extract(parser.parse_args([]))
        background = model.get_xyz.new_zeros(3)  # Same black background as the Bonsai runner.
        rows = {}
        with torch.no_grad():
            for camera in scene.getTrainCameras():
                image = render(camera, model, pipe, background, separate_sh=SPARSE_ADAM_AVAILABLE)['render']
                if camera.alpha_mask is not None:
                    image = image * camera.alpha_mask.cuda()
                expected = camera.original_image.cuda()
                l1 = l1_loss(image, expected).item()
                ssim = training_ssim(image, expected).item()
                rows[camera.image_name] = {'L1': l1, 'SSIM': ssim,
                                           'loss': (1 - options.lambda_dssim) * l1 + options.lambda_dssim * (1 - ssim)}
        return {'mean_loss': sum(entry['loss'] for entry in rows.values()) / len(rows), 'views': rows}

    @contextmanager
    def density_rng(self, iteration):
        before = int(self.rows.sum())
        with super().density_rng(iteration):
            yield
        self.survival.append({'iteration': iteration, 'before': before, 'after': int(self.rows.sum())})


def run(np, torch, output, checkpoint, summary, arms, proposals, reader):
    from scene import GaussianModel, sceneLoadTypeCallbacks

    device = torch.cuda.current_device()
    native = load_common(torch, SOURCE_RUN / 'vanilla-density-rng.pth', 'cpu')
    original_prune = GaussianModel.prune_points
    results, orders = {}, []
    started = perf_counter()
    for arm, points in zip(arms, proposals, strict=True):
        print(f'Training {arm}', flush=True)
        state = load_common(torch, checkpoint, 'cpu')
        if state['iteration'] != FORK or len(state['gaussian'][1]) != 1196:
            raise ValueError('Unexpected common fork state')
        control = OpacityControl(np, torch, checkpoint, device, state, points, native)

        def track_prune(model, prune_mask):
            control.rows = surviving_rows(control.rows, prune_mask)
            return original_prune(model, prune_mask)

        arm_dir = output / arm
        arm_dir.mkdir()
        model_dir = arm_dir / 'model'
        with (arm_dir / 'run.log').open('x') as log, redirect_stdout(log), redirect_stderr(log):
            with patch.dict(sceneLoadTypeCallbacks, {'Colmap': reader}):
                with patch.object(GaussianModel, 'prune_points', track_prune):
                    run_upstream('train.py', (
                        '-s', SOURCE_SCENE, '-m', model_dir, '-i', 'images_4', '--eval', '-r', 1, '--data_device', 'cpu',
                        '--disable_viewer', '--seed', summary['seed'], '--iterations', END, '--test_iterations', -1,
                        '--save_iterations', END, '--checkpoint_iterations', END,
                    ), init_globals={'fork_control': control})
                if len(control.views) != END - FORK or [e['iteration'] for e in control.density] != list(native):
                    raise ValueError('Continuation did not follow the archived schedule')
                if not (model_dir / f'chkpnt{END}.pth').is_file():
                    raise ValueError('Final checkpoint missing')
                run_upstream('render.py', ('-m', model_dir, '--iteration', END, '--skip_train'))
                metrics = summarize(model_dir, np, iterations=END, held_out_count=len(summary['held_out_views']))
        metrics.update(immediate=control.immediate, original_newborn_survival=control.survival,
                       native_density=control.density, append_counts=control.counts, camera_order=control.views)
        write_json(arm_dir / 'results.json', metrics)
        results[arm] = metrics
        orders.append(control.views)
    source_order = json.loads((SOURCE_RUN / arms[0] / 'training.json').read_text())['sampling_order']
    if any(order != source_order for order in orders):
        raise ValueError('Camera order differs from the source pilot')
    rows = []
    for file, view in zip(sorted(results[arms[0]]['per_view']), summary['held_out_views'], strict=True):
        row = {'image': view}
        for arm in arms:
            for metric in ('PSNR', 'SSIM'):
                row[f'{arm}-{metric}'] = results[arm]['per_view'][file][metric]
        rows.append(row)
    write_csv(output / 'per_view.csv', rows)
    trial, reference = arms[2].split('-')[0], arms[1].split('-')[0]
    comparisons = {f'{trial}-minus-{label}': {
        **{metric: results[arms[2]][metric] - results[name][metric] for metric in ('PSNR', 'SSIM')},
        'immediate_mean_loss': results[arms[2]]['immediate']['mean_loss'] - results[name]['immediate']['mean_loss'],
    }
        for label, name in zip(('A', reference), arms[:2], strict=True)}
    write_json(output / 'results.json', {
        'arms': {arm: {key: value for key, value in metrics.items() if key not in ('per_view', 'camera_order')}
                 for arm, metrics in results.items()},
        'contrasts': comparisons, 'exact_camera_order_match': True, 'total_seconds': perf_counter() - started,
    })


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cpu-check', action='store_true')
    parser.add_argument('--half-scale', action='store_true', help='Hold the opacity cap fixed and halve newborn scales')
    args = parser.parse_args()
    np = configure_local_dependencies()
    import torch
    from scene.dataset_readers import readColmapSceneInfo

    torch.set_num_threads(1)
    if not (args.cpu_check or torch.cuda.is_available()):
        parser.error('Run this command in the user GPU terminal.')
    output = args.output.resolve()
    if not output.is_relative_to(ROOT / 'runs'):
        parser.error('Use a fresh directory under runs/')
    output.mkdir(exist_ok=False)
    try:
        checkpoint, summary, proposals = load_inputs(np, SOURCE_RUN)
        arms = ARMS
        changed_field = 'opacity'
        if args.half_scale:
            arms = SCALE_ARMS
            changed_field = 'scaling'
            capped = proposals[2]
            # Model parameters are log standard deviations, with exp activation.
            smaller = dict(capped, scaling=capped['scaling'] + np.log(SCALE_FACTOR))
            proposals = (None, capped, smaller)
            summary.update(scale_factor=SCALE_FACTOR, scale_changed=len(smaller['scaling']))
        summary['arms'] = list(arms)
        write_json(output / 'config.json', summary)
        if args.cpu_check:
            state = load_common(torch, checkpoint, 'cpu')
            assert state['iteration'] == FORK and len(state['gaussian'][1]) == 1196
            assert all(np.array_equal(proposals[1][key], proposals[2][key])
                       for key in FIELDS if key != changed_field)
            if args.half_scale:
                np.testing.assert_allclose(np.exp(proposals[2]['scaling']),
                                           np.exp(proposals[1]['scaling']) * SCALE_FACTOR, rtol=1e-6)
            else:
                assert np.all(proposals[2]['opacity'] <= proposals[1]['opacity'])
            # Last two rows are new descendants; the sole tracked survivor must remain aligned.
            mask = torch.tensor([False, True, True])
            pruned = torch.tensor([False, True, False, False, True])
            assert surviving_rows(mask, pruned).tolist() == [False, True, False]
            write_json(output / 'cpu_check.json', {'status': 'passed', **summary})
        else:
            run(np, torch, output, checkpoint, summary, arms, proposals, partial(readColmapSceneInfo, llffhold=0))
    except (Exception, KeyboardInterrupt):
        (output / 'failure.log').write_text(traceback.format_exc())
        raise
    print(f'Completed {output}', flush=True)


if __name__ == '__main__':
    main()
