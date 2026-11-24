"""One-time midpoint insertion with paired pretrained coordinate score and random direction."""

from argparse import ArgumentParser
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from functools import partial
from pathlib import Path
import random
from time import perf_counter
import traceback
from unittest.mock import patch

from run import (ROOT, SOURCE, CHECKPOINT, configure_local_dependencies, distribution,
                 frustum_counts, load_cameras, optimization_options, run_upstream,
                 sha256, summarize, verified_inputs, write_csv, write_json)
from dense_bonsai import checkpoint_globals
from run_ncsn_isotropic_toy import ToyScoreNetwork
from run_bonsai_isotropic_comparison import STEP_FACTOR

FORK = 600
END = 1000
ARMS = ('A-vanilla', 'B-midpoint', 'C-score', 'D-random')
SOURCE_SCENE = ROOT / 'runs/bonsai-track-render-prep-seed0/A-original/scene'
CPU_FIXTURE = ROOT / 'runs/bonsai-track-render-gpu-seed0/A-original/model/chkpnt1000.pth'
FIELDS = dict(xyz='_xyz', f_dc='_features_dc', f_rest='_features_rest', opacity='_opacity',
              scaling='_scaling', rotation='_rotation')
STRENGTH = .25
CAP = .20


def nearest(torch, queries, parents, exclude_self=False):
    distances, indices = [], []
    for start in range(0, len(queries), 256):
        batch = queries[start:start+256]
        distance = torch.cdist(batch, parents, compute_mode='donot_use_mm_for_euclid_dist')
        if exclude_self:
            rows = torch.arange(len(batch))
            distance[rows, rows + start] = float('inf')
        values, rows = distance.min(dim=1)
        distances.append(values)
        indices.append(rows)
    return torch.cat(distances).numpy(), torch.cat(indices).numpy()


def midpoint_candidates(np, torch, tensors, cameras, bounds):
    xyz = tensors['xyz'].detach().cpu()
    if len(xyz) < 2 or not all(torch.isfinite(tensor).all() for tensor in tensors.values()):
        raise ValueError('Parent checkpoint has insufficient or nonfinite Gaussians')
    distance, neighbor = nearest(torch, xyz, xyz, True)
    positive = distance[distance > 0]
    if not len(positive):
        raise ValueError('All parent nearest-neighbor distances are zero')
    spacing = float(np.median(positive))
    floor = .10 * spacing
    edges = np.unique(np.sort(np.column_stack((np.arange(len(xyz)), neighbor)), axis=1), axis=0)
    world = xyz.numpy()
    gaps = np.linalg.norm(world[edges[:, 0]] - world[edges[:, 1]], axis=1)
    midpoint = world[edges].mean(axis=1)
    clearance, _ = nearest(torch, torch.from_numpy(midpoint), xyz)
    lower, upper = bounds
    margin = CAP * gaps[:, None]
    valid = ((gaps <= 4 * spacing) & (clearance >= floor)
             & ((midpoint - margin >= lower) & (midpoint + margin <= upper)).all(axis=1)
             & (frustum_counts(np, midpoint, cameras) >= 2))
    selected = []
    for idx in np.argsort(-gaps, kind='stable'):
        if valid[idx] and (not selected or np.min(np.linalg.norm(midpoint[selected] - midpoint[idx], axis=1)) >= floor):
            selected.append(idx)
            if len(selected) == 256:
                break
    if not selected:
        raise ValueError('No valid midpoint candidates')
    midpoint, edges, gaps = midpoint[selected], edges[selected], gaps[selected]
    attribute_rows = torch.as_tensor(edges[:, 0])
    attributes = {name: data.detach().cpu()[attribute_rows].numpy()
                  for name, data in tensors.items() if name != 'xyz'}
    return xyz, spacing, floor, edges, gaps, midpoint, attributes


def proposal(np, torch, tensors, cameras, score, bounds, seed, output):
    start = perf_counter()
    xyz, spacing, floor, edges, gaps, midpoint, attributes = midpoint_candidates(np, torch, tensors, cameras, bounds)
    world = xyz.numpy()
    lower, upper = bounds
    score_start = perf_counter()
    with torch.random.fork_rng(devices=[]):
        model = ToyScoreNetwork(feature_dim=7)
    model.load_state_dict(torch.load(CHECKPOINT, map_location='cpu', weights_only=True))
    model.eval()
    center = np.asarray(score['normalization_center_world'], dtype=np.float32)
    scale = float(score['normalization_scale_world'])
    sigma = min(score['sigma_normalized'])
    y = (midpoint - center) / scale
    np.testing.assert_allclose(y * scale + center, midpoint, atol=2e-6, rtol=0)
    with torch.inference_mode():
        epsilon = model(torch.from_numpy(y), torch.full((len(y), 1), sigma), torch.zeros(len(y), 7)).numpy()
    normal_score = -epsilon / sigma
    drift = STRENGTH * scale * (STEP_FACTOR * sigma**2 / 2) * normal_score
    if not np.isfinite(drift).all():
        raise ValueError('Nonfinite score displacement')
    length = np.linalg.norm(drift, axis=1)
    limited = drift * np.minimum(1., CAP * gaps / np.maximum(length, 1e-30))[:, None]
    score_xyz = (midpoint + limited).astype(np.float32)
    score_seconds = perf_counter() - score_start

    direction = np.random.default_rng(seed).normal(size=midpoint.shape)
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    random_xyz = (midpoint + direction * np.linalg.norm(score_xyz.astype(np.float64) - midpoint, axis=1)[:, None]).astype(np.float32)
    paired_valid = np.ones(len(midpoint), dtype=bool)
    for points in (score_xyz, random_xyz):
        paired_valid &= ((points >= lower) & (points <= upper)).all(axis=1)
        paired_valid &= (frustum_counts(np, points, cameras) >= 2) & np.isfinite(points).all(axis=1)
    score_xyz[~paired_valid] = midpoint[~paired_valid]
    random_xyz[~paired_valid] = midpoint[~paired_valid]
    moved = np.linalg.norm(score_xyz.astype(np.float64) - midpoint, axis=1)
    random_moved = np.linalg.norm(random_xyz.astype(np.float64) - midpoint, axis=1)
    np.testing.assert_allclose(moved, random_moved, atol=2e-6, rtol=0)
    if (moved > CAP * gaps + 2e-6).any():
        raise ValueError('Score displacement exceeded its per-edge cap')

    cells = np.unique(np.floor((world - lower) / spacing).astype(np.int64), axis=0)
    occupied = set(map(tuple, cells))
    coverage = {}
    for name, points in zip(ARMS[1:], (midpoint, score_xyz, random_xyz), strict=True):
        parent_distance, _ = nearest(torch, torch.from_numpy(points), xyz)
        if len(points) > 1:
            sibling_distance, _ = nearest(torch, torch.from_numpy(points), torch.from_numpy(points), True)
        else:
            sibling_distance = np.full(len(points), np.inf)
        voxel_ids = set(map(tuple, np.floor((points - lower) / spacing).astype(np.int64)))
        coverage[name] = {'nearest_parent_world': distribution(np, parent_distance),
                          'near_duplicate_fraction': float(np.mean(np.minimum(parent_distance, sibling_distance) < floor)),
                          'new_occupied_voxels': len(voxel_ids - occupied)}
    diagnostics = {
        'parent_count': len(xyz), 'candidate_count': len(midpoint), 'parent_spacing_world': spacing,
        'duplicate_threshold_world': floor, 'normalization_center_world': center.tolist(),
        'normalization_scale_world': scale, 'sigma_normalized': sigma, 'step_factor': STEP_FACTOR,
        'strength': STRENGTH, 'max_parent_gap_fraction': CAP,
        'score_normalized_norm': distribution(np, np.linalg.norm(normal_score, axis=1)),
        'score_world_norm': distribution(np, np.linalg.norm(normal_score / scale, axis=1)),
        'uncapped_movement_world': distribution(np, length), 'score_movement_world': distribution(np, moved),
        'random_movement_world': distribution(np, random_moved),
        'valid_moved': int((moved > 0).sum()), 'capped': int((length > CAP * gaps).sum()),
        'paired_rejections': int((~paired_valid).sum()), 'max_matched_distance_error_world': float(abs(moved-random_moved).max()),
        'score_seconds': score_seconds, 'candidate_pipeline_seconds': perf_counter() - start, 'coverage': coverage,
        'gate_pass': bool((moved > 0).sum() >= len(moved) / 2
                          and max(m['near_duplicate_fraction'] for m in coverage.values()) <= .05),
    }
    np.savez_compressed(output / 'candidates.npz', parents=edges, midpoint=midpoint, score_xyz=score_xyz,
                        random_xyz=random_xyz, normalized_score=normal_score, score_world=normal_score/scale,
                        parent_gap_world=gaps, paired_valid=paired_valid, **attributes)
    write_json(output / 'candidates.json', diagnostics)
    if not diagnostics['gate_pass']:
        raise RuntimeError('Candidate geometry did not meet the pre-registered safety/coverage checks')
    return {name: dict(xyz=points, **attributes)
            for name, points in zip(ARMS[1:], (midpoint, score_xyz, random_xyz), strict=True)}


def append_gaussians(torch, model, arrays):
    old_count = len(model.get_xyz)
    fields = {name: torch.as_tensor(data, device=model.get_xyz.device, dtype=model.get_xyz.dtype)
              for name, data in arrays.items()}
    parameters = model.cat_tensors_to_optimizer(fields)
    for name, attr in FIELDS.items():
        setattr(model, attr, parameters[name])
    for attr in ('max_radii2D', 'xyz_gradient_accum', 'denom'):
        value = getattr(model, attr)
        setattr(model, attr, torch.cat((value, value.new_zeros((len(arrays['xyz']), *value.shape[1:])))))
    return old_count, len(model.get_xyz)


def capture(np, torch, iteration, scene, model, stack, indices, device):
    gaussian = model.capture()
    numpy_state = np.random.get_state()
    # The NumPy-based scheduler can leave NumPy scalar LRs in Adam groups.
    gaussian_optimizer = gaussian[10]
    exposure_optimizer = model.exposure_optimizer.state_dict()
    for optimizer in (gaussian_optimizer, exposure_optimizer):
        for group in optimizer['param_groups']:
            group['lr'] = float(group['lr'])
    return {
        'iteration': iteration, 'gaussian': (*gaussian[:-1], float(gaussian[-1])),
        'exposure': model._exposure.detach().clone(), 'exposure_optimizer': exposure_optimizer,
        'exposure_mapping': model.exposure_mapping,
        'camera_order': [cam.image_name for cam in scene.getTrainCameras()],
        'camera_queue': [cam.image_name for cam in stack], 'camera_indices': indices.copy(),
        'python_rng': random.getstate(), 'numpy_rng': (numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]),
        'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state(device) if device is not None else None,
    }


class ForkControl:
    def __init__(self, np, torch, checkpoint, device, state=None, candidates=None, native_rng=None):
        self.np, self.torch, self.checkpoint, self.device = np, torch, checkpoint, device
        self.state, self.candidates = state, candidates
        self.views, self.density = [], []
        self.native_rng = {} if native_rng is None else native_rng
        self.replay_native_rng = native_rng is not None
        self.counts = None

    def start(self, scene, model, options):
        torch = self.torch
        cameras = scene.getTrainCameras().copy()
        if self.state is None:
            return 0, cameras, list(range(len(cameras)))
        state = self.state
        if [cam.image_name for cam in cameras] != state['camera_order'] or model.exposure_mapping != state['exposure_mapping']:
            raise RuntimeError('Camera order or exposure mapping differs from common checkpoint')
        gaussian = state['gaussian']
        if self.device is not None:
            device = torch.device('cuda', self.device)
            params = [torch.nn.Parameter(value.to(device)) for value in gaussian[1:7]]
            accumulators = [value.to(device) for value in gaussian[7:10]]
            gaussian = (gaussian[0], *params, *accumulators, *gaussian[10:])
        model.restore(gaussian, options)
        with torch.no_grad():
            model._exposure.copy_(state['exposure'])
            count = len(model.get_xyz)
            self.counts = ((count, count) if self.candidates is None
                           else append_gaussians(torch, model, self.candidates))
        model.exposure_optimizer.load_state_dict(state['exposure_optimizer'])
        numpy_state = state['numpy_rng']
        random.setstate(state['python_rng'])
        self.np.random.set_state((numpy_state[0], self.np.asarray(numpy_state[1], dtype=self.np.uint32), *numpy_state[2:]))
        torch.set_rng_state(state['torch_rng'].cpu())
        if self.device is not None:
            torch.cuda.set_rng_state(state['cuda_rng'].cpu(), self.device)
        camera_by_name = {c.image_name: c for c in cameras}
        return state['iteration'], [camera_by_name[name] for name in state['camera_queue']], state['camera_indices'].copy()

    @contextmanager
    def density_rng(self, iteration):
        torch = self.torch
        if self.state is None:
            yield
        elif not self.replay_native_rng:
            self.native_rng[iteration] = (torch.get_rng_state(),
                                          torch.cuda.get_rng_state(self.device) if self.device is not None else None)
            yield
        else:
            cpu, cuda = self.native_rng[iteration]
            with torch.random.fork_rng(devices=[self.device] if self.device is not None else []):
                torch.set_rng_state(cpu)
                if self.device is not None:
                    torch.cuda.set_rng_state(cuda, self.device)
                yield

    def after_step(self, iteration, scene, model, stack, indices):
        if self.state is not None or iteration != FORK:
            return False
        state = capture(self.np, self.torch, iteration, scene, model, stack, indices, self.device)
        self.torch.save(state, self.checkpoint)
        return True


def load_common(torch, path, device):
    return torch.load(path, map_location=device, weights_only=True)


def tensors_from_capture(captured):
    return dict(zip(('xyz', 'f_dc', 'f_rest', 'scaling', 'rotation', 'opacity'), captured[1:7], strict=True))


def cpu_check(np, torch, output, score, bounds, cameras):
    from scene import GaussianModel

    with checkpoint_globals(np, torch):
        captured, iteration = torch.load(CPU_FIXTURE, map_location='cpu', weights_only=True)
    tensors = tensors_from_capture(captured)
    candidates = proposal(np, torch, tensors, cameras, score, bounds, 0, output)
    model = GaussianModel(3)
    for name, attr in FIELDS.items():
        setattr(model, attr, torch.nn.Parameter(tensors[name].detach().clone()))
    groups = [{'params': [getattr(model, FIELDS[g['name']])], 'name': g['name']}
              for g in captured[10]['param_groups']]
    model.optimizer = torch.optim.Adam(groups)
    model.optimizer.load_state_dict(captured[10])
    for attr, data in zip(('max_radii2D', 'xyz_gradient_accum', 'denom'), captured[7:10], strict=True):
        setattr(model, attr, data.clone())
    moments = {g['name']: {key: value.clone() for key, value in model.optimizer.state[g['params'][0]].items()}
               for g in model.optimizer.param_groups}
    stats = {attr: getattr(model, attr).clone() for attr in ('max_radii2D', 'xyz_gradient_accum', 'denom')}
    before, after = append_gaussians(torch, model, candidates[ARMS[2]])
    for group in model.optimizer.param_groups:
        name = group['name']
        parameter = getattr(model, FIELDS[name])
        assert group['params'][0] is parameter and parameter.requires_grad
        torch.testing.assert_close(parameter[:before], tensors[name], rtol=0, atol=0)
        torch.testing.assert_close(parameter[before:], torch.from_numpy(candidates[ARMS[2]][name]), rtol=0, atol=0)
        for key, value in model.optimizer.state[parameter].items():
            if key == 'step':
                torch.testing.assert_close(value, moments[name][key])
            else:
                torch.testing.assert_close(value[:before], moments[name][key], rtol=0, atol=0)
                assert not value[before:].count_nonzero()
    for attr, values in stats.items():
        tensor = getattr(model, attr)
        torch.testing.assert_close(tensor[:before], values, rtol=0, atol=0)
        assert len(tensor) == after and not tensor[before:].count_nonzero()
    sum(parameter.square().mean() for group in model.optimizer.param_groups
        for parameter in group['params']).backward()
    model.optimizer.step()
    assert all(torch.isfinite(group['params'][0]).all() for group in model.optimizer.param_groups)
    rng_and_queue_check(np, torch, output)
    write_json(output / 'cpu_check.json', {'fixture': str(CPU_FIXTURE.relative_to(ROOT)), 'fixture_iteration': iteration,
                                         'parent_count': before, 'after_append': after, 'optimizer_groups_checked': list(FIELDS),
                                         'optimizer_step': 'passed', 'rng_and_queue': 'passed'})


def rng_and_queue_check(np, torch, output):
    from types import SimpleNamespace

    cameras = [SimpleNamespace(image_name=str(i)) for i in range(8)]
    scene = SimpleNamespace(getTrainCameras=lambda: cameras)
    exposure = torch.nn.Parameter(torch.ones(8, 3, 4))
    optimizer = torch.optim.Adam([exposure])
    exposure.sum().backward()
    optimizer.step()
    optimizer.param_groups[0]['lr'] = np.float64(optimizer.param_groups[0]['lr'])
    saved = SimpleNamespace(capture=lambda: (0, *((None,) * 9), optimizer.state_dict(), 1.),
                            _exposure=exposure, exposure_optimizer=optimizer,
                            exposure_mapping={c.image_name: i for i, c in enumerate(cameras)})
    path = output / 'cpu-fork-fixture.pth'
    torch.save(capture(np, torch, FORK, scene, saved, cameras[1:3], [1, 2], None), path)
    expected = (random.random(), np.random.random(), torch.rand(()))
    options = SimpleNamespace(iterations=END)
    observations = []
    native_rng = None
    for _ in range(2):
        state = load_common(torch, path, 'cpu')
        assert type(state['gaussian'][10]['param_groups'][0]['lr']) is float
        assert type(state['exposure_optimizer']['param_groups'][0]['lr']) is float
        fresh = torch.nn.Parameter(torch.zeros_like(exposure))
        model = SimpleNamespace(_exposure=fresh, exposure_optimizer=torch.optim.Adam([fresh]),
                                exposure_mapping=saved.exposure_mapping, get_xyz=torch.zeros(1, 3),
                                restore=lambda gaussian, opt: None)
        controller = ForkControl(np, torch, path, None, state, native_rng=native_rng)
        step, queue, indices = controller.start(scene, model, options)
        assert step == FORK and queue == cameras[1:3] and indices == [1, 2]
        torch.testing.assert_close(model._exposure, exposure)
        torch.testing.assert_close(model.exposure_optimizer.state[fresh], optimizer.state[exposure])
        assert (random.random(), np.random.random(), torch.rand(())) == expected
        if native_rng is not None:
            torch.rand(5)  # Replay must work even if the native RNG state has diverged.
        with controller.density_rng(700):
            observations.append(torch.rand(3))
        native_rng = controller.native_rng
    torch.testing.assert_close(*observations, rtol=0, atol=0)


def render_panels(directory, rows, contrasts):
    from PIL import Image, ImageDraw

    for label, field in contrasts.items():
        for endpoint, select in (('best', max), ('worst', min)):
            row = select(rows, key=lambda row: row[field])
            files = [('Ground truth', directory / ARMS[0] / 'model/test/ours_1000/gt' / row['file'])]
            files.extend((arm, directory / arm / 'model/test/ours_1000/renders' / row['file']) for arm in ARMS)
            panels = Image.new('RGB', (390 * len(files), 292), 'white')
            draw = ImageDraw.Draw(panels)
            for index, (name, path) in enumerate(files):
                with Image.open(path) as image:
                    thumb = image.convert('RGB')
                    thumb.thumbnail((390, 265))
                    panels.paste(thumb, (390 * index, 27))
                draw.text((390 * index + 5, 8), name, fill='black')
            panels.save(directory / f'{label}-{endpoint}-{row["image"]}.png')


def gpu(np, torch, directory, seed, reader, score, bounds, cameras, training, test,
        *, scene_path=SOURCE_SCENE, midpoint_opacity_cap=None):
    from scene import sceneLoadTypeCallbacks

    device = torch.cuda.current_device()
    checkpoint = directory / 'common-600.pth'
    start_total = perf_counter()
    arms = ARMS if midpoint_opacity_cap is None else ARMS[:2]
    def train(name, control):
        target = directory / name
        target.mkdir()
        model = target / 'model'
        started = perf_counter()
        with (target / 'run.log').open('x') as log, redirect_stdout(log), redirect_stderr(log):
            run_upstream('train.py', (
                '-s', scene_path, '-m', model, '-i', 'images_4', '--eval', '-r', 1, '--data_device', 'cpu',
                '--disable_viewer', '--seed', seed, '--iterations', END, '--test_iterations', -1,
                '--save_iterations', END, '--checkpoint_iterations', END,
            ), init_globals={'fork_control': control})
            torch.cuda.synchronize()
        elapsed = perf_counter() - started
        write_json(target / 'training.json', {'sampling_order': control.views, 'native_density': control.density,
                                              'append_counts': control.counts, 'training_seconds': elapsed})
        return elapsed

    with patch.dict(sceneLoadTypeCallbacks, {'Colmap': reader}):
        common = ForkControl(np, torch, checkpoint, device)
        common_seconds = train('common', common)
        if len(common.views) != FORK or [d['iteration'] for d in common.density] != [FORK]:
            raise ValueError('Unexpected common prefix or first native density event')
        state = load_common(torch, checkpoint, 'cpu')
        if state['iteration'] != FORK or state['cuda_rng'] is None:
            raise ValueError('Common training checkpoint is incomplete')
        digest = sha256(checkpoint)
        tensors = tensors_from_capture(state['gaussian'])
        if midpoint_opacity_cap is None:
            proposals = proposal(np, torch, tensors, cameras, score, bounds, seed, directory)
        else:
            _, spacing, floor, edges, gaps, midpoint, attributes = midpoint_candidates(np, torch, tensors, cameras, bounds)
            if len(midpoint) != 256:
                raise ValueError(f'Expected 256 matched-budget candidates, got {len(midpoint)}')
            alpha = midpoint_opacity_cap
            attributes['opacity'] = np.minimum(attributes['opacity'], np.log(alpha / (1 - alpha)))
            np.savez_compressed(directory / 'midpoint_candidates.npz', parents=edges, midpoint=midpoint,
                                parent_gap_world=gaps, **attributes)
            write_json(directory / 'midpoint_candidates.json', {
                'parent_count': len(tensors['xyz']), 'candidate_count': len(midpoint), 'opacity_cap': alpha,
                'parent_spacing_world': spacing, 'duplicate_threshold_world': floor,
            })
            proposals = {arms[1]: dict(xyz=midpoint, **attributes)}
        results, orders = {}, []
        native_rng = None
        for name in arms:
            print(f'Training {name} from the common iteration {FORK}', flush=True)
            if sha256(checkpoint) != digest:
                raise ValueError('Common checkpoint changed between arms')
            state = load_common(torch, checkpoint, 'cpu')
            controller = ForkControl(np, torch, checkpoint, device, state, proposals.get(name), native_rng)
            elapsed = train(name, controller)
            orders.append(controller.views)
            if native_rng is None:
                native_rng = controller.native_rng
                torch.save(native_rng, directory / 'vanilla-density-rng.pth')
            model = directory / name / 'model'
            if len(controller.views) != END - FORK or not (model / f'chkpnt{END}.pth').is_file():
                raise ValueError('Arm did not complete the continuation')
            if [event['iteration'] for event in controller.density] != list(native_rng):
                raise ValueError('Native density schedule differs from the vanilla arm')
            with (directory / name / 'run.log').open('a') as log, redirect_stdout(log), redirect_stderr(log):
                run_upstream('render.py', ('-m', model, '--iteration', END, '--skip_train'))
                result = summarize(model, np, iterations=END, held_out_count=len(test))
            for row, view in zip((result['per_view'][key] for key in sorted(result['per_view'])), test, strict=True):
                row['image'] = view
            result.update(training_seconds=elapsed, append_counts=controller.counts, native_density=controller.density)
            write_json(directory / name / 'results.json', result)
            results[name] = result
        if any(order != orders[0] for order in orders) or set(orders[0]) != set(training):
            raise ValueError('Continuation camera sampling differs between arms')

    rows = []
    for file in sorted(results[arms[0]]['per_view']):
        row = {'file': file, 'image': results[arms[0]]['per_view'][file]['image']}
        for name, result in results.items():
            for metric in ('PSNR', 'SSIM'):
                row[f'{name}-{metric}'] = result['per_view'][file][metric]
        if midpoint_opacity_cap is None:
            row['C-minus-B-PSNR'] = row[f'{arms[2]}-PSNR'] - row[f'{arms[1]}-PSNR']
            row['C-minus-D-PSNR'] = row[f'{arms[2]}-PSNR'] - row[f'{arms[3]}-PSNR']
        else:
            row['B-minus-A-PSNR'] = row[f'{arms[1]}-PSNR'] - row[f'{arms[0]}-PSNR']
        rows.append(row)
    write_csv(directory / 'per_view.csv', rows)
    if midpoint_opacity_cap is None:
        contrasts = {f'C-minus-{name[0]}': {metric: results[arms[2]][metric] - results[name][metric]
                                            for metric in ('PSNR', 'SSIM')} for name in (arms[1], arms[3])}
        render_panels(directory, rows, {name: f'{name}-PSNR' for name in contrasts})
    else:
        contrasts = {'B-minus-A': {metric: results[arms[1]][metric] - results[arms[0]][metric]
                                   for metric in ('PSNR', 'SSIM')}}
    write_json(directory / 'results.json', {
        'common_checkpoint_sha256': digest, 'common_training_seconds': common_seconds,
        'common_native_density': common.density, 'total_seconds': perf_counter() - start_total,
        'arms': {name: {k: v for k, v in result.items() if k != 'per_view'} for name, result in results.items()},
        'contrasts': contrasts, 'identical_camera_orders': True,
        'repeat_gate': all(d['PSNR'] >= .10 and d['SSIM'] >= 0 for d in contrasts.values()),
    })


def main():
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--cpu-check', action='store_true')
    modes.add_argument('--gpu', action='store_true')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    np = configure_local_dependencies()
    import torch
    from scene.dataset_readers import readColmapSceneInfo

    torch.set_num_threads(1)
    if args.gpu and not torch.cuda.is_available():
        parser.error('CUDA unavailable. Run the GPU command in the user GPU terminal.')
    output = args.output.resolve()
    if not output.is_relative_to(ROOT / 'runs'):
        parser.error('Use a fresh directory in project runs/')
    output.mkdir(exist_ok=False)
    try:
        reader = partial(readColmapSceneInfo, llffhold=0)
        original, rgb, _, training, test, score, bounds, provenance, _ = verified_inputs(np, reader)
        _, _, cameras = load_cameras(training)
        scene = reader(str(SOURCE_SCENE), 'images_4', '', True, False)
        np.testing.assert_array_equal(scene.point_cloud.points, original)
        np.testing.assert_array_equal(np.rint(scene.point_cloud.colors * 255).astype(np.uint8), rgb)
        assert [c.image_name for c in scene.train_cameras] == training and [c.image_name for c in scene.test_cameras] == test
        options, density = optimization_options(END)
        if not density or density[0] != FORK:
            raise ValueError('Intervention is no longer at the first native densification')
        write_json(output / 'config.json', {
            'seed': args.seed, 'iterations': END, 'fork_iteration': FORK, 'optimization': options,
            'training_views': training, 'held_out_views': test, 'provenance': provenance,
            'source_scene': str(SOURCE_SCENE.relative_to(ROOT)), 'torch': str(torch.__version__),
            'numpy': np.__version__, 'cuda_available': torch.cuda.is_available(),
            'gpu': torch.cuda.get_device_name(0) if args.gpu else None,
            'code_sha256': {p.name: sha256(p) for p in (Path(__file__), SOURCE / 'train.py')},
        })
        if args.gpu:
            gpu(np, torch, output, args.seed, reader, score, bounds, cameras, training, test)
        else:
            cpu_check(np, torch, output, score, bounds, cameras)
    except (Exception, KeyboardInterrupt):
        (output / 'failure.log').write_text(traceback.format_exc())
        raise
    print(f'Completed {output}', flush=True)


if __name__ == '__main__':
    main()
