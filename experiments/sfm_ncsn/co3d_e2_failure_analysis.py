"""Read-only diagnostics for the fixed Toybus E2 checkpoints and Validation split."""

import argparse
from collections import defaultdict
from pathlib import Path

from co3d_conditional_generation_e2 import ROOT, load_models

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree

from co3d_e2_data import TrainingData, cameras_from_arrays, check, checked, encode_input, frame_from_arrays, read, target_pool
from co3d_e2_eval import K, MAX_NORM, NOVELTY, SEEDS, THRESHOLD, batch_condition, csv_rows, diversity, draw_seed, geometry, select_batch
from co3d_shape_prior_pilot import THRESHOLD as DEPTH_TOL, depth_buffer, geometric_support
from final_validation import write_json
from ncsn.conditional_points import ConditionalPointScore, SIGMAS, STEPS_PER_LEVEL, generate, langevin_step

SOURCE = ROOT / 'runs/co3dv2_toybus_e2'
OUTPUT = ROOT / 'runs/co3dv2_toybus_e2_failure_analysis'
ARMS = ('conditional', 'unconditional')
LABELS = ('nonfinite', 'outside_norm', 'near_sfm', 'geometric_conflict', 'near_generated', 'accepted')


class Scene:
    def __init__(self, entry):
        self.name = entry['object']
        self.condition = entry['condition']
        with np.load(checked(entry['observation'])) as data:
            self.input = dict(data)
        with np.load(checked(entry['target'])) as data:
            self.reference = data['reference']
            self.target = data['target']
        self.known = self.input['xyz']
        self.tree = cKDTree(self.known)
        self.reference_tree = cKDTree(self.reference)
        self.frame = frame_from_arrays(self.input)
        self.cameras = cameras_from_arrays(self.input)
        self.support_maps = [(maximum_filter(mask, size=5), depth_buffer(np, cam, self.input['world'], radius=2))
                             for cam, mask in zip(self.cameras, self.input['masks'])]
        check(np.array_equal(self.target, target_pool(self.reference, self.known)), 'Validation target definition differs')
        self.encoded = encode_input(self.input)

    def support(self, points):
        world = self.frame.world(points)
        silhouette_fail = np.zeros(len(points), dtype=bool)
        depth_fail = silhouette_fail.copy()
        projected = silhouette_fail.copy()
        for cam, (mask, depth) in zip(self.cameras, self.support_maps):
            pixel, z, valid = cam.project(world)
            u, v = np.floor(pixel[valid]).astype(int).T
            near = depth[v, u]
            silhouette_fail[valid] |= ~mask[v, u].astype(bool)
            depth_fail[valid] |= z[valid] < np.where(np.isfinite(near), near - DEPTH_TOL * self.frame.scale, -np.inf)
            projected |= valid
        return silhouette_fail, depth_fail, projected

    def archived(self, seed, arm, files):
        base = SOURCE / 'evaluation_validation' / f'{self.name}__{self.condition}' / f'seed_{seed}' / arm
        path = checked(files[str(base.with_suffix('.npz').relative_to(ROOT))])
        audit = read(base.with_suffix('.json'))
        with np.load(path) as data:
            raw, final = data['raw'], data['xyz']
        successful = [row for row in audit['draws'] if 'failure' not in row]
        check(len(raw) == K * len(successful), f'Unexpected raw draw count {base}')
        keep = []
        for row, points in zip(successful, raw.reshape(-1, K, 3)):
            counts = select_batch(points, self.tree, keep, lambda x: geometric_support(
                np, self.frame.world(x), self.input['world'], self.cameras, self.input['masks'], self.frame.scale))
            check(all(counts[k] == row[k] for k in LABELS), f'Original filtering differs {base}')
        check(np.array_equal(np.asarray(keep, dtype=np.float32).reshape(-1, 3), final),
              f'Original final XYZ differ {base}')
        return audit, {row['draw']: points for row, points in zip(successful, raw.reshape(-1, K, 3))}


def filter_points(scene, points):
    """Same ordered rules, full rows counted without the final 128-point cap."""
    status = np.zeros(len(points), dtype=np.uint8)
    ids = np.flatnonzero(np.isfinite(points).all(axis=1))
    status[ids] = 1
    ids = ids[np.linalg.norm(points[ids], axis=1) <= MAX_NORM]
    status[ids] = 2
    ids = ids[scene.tree.query(points[ids])[0] >= NOVELTY]
    status[ids] = 3
    silhouette, depth, projected = scene.support(points[ids])
    detail = dict(silhouette_only=int(np.sum(silhouette & ~depth)),
                  depth_only=int(np.sum(depth & ~silhouette)), both=int(np.sum(depth & silhouette)),
                  no_in_frame_projection=int(np.sum(~projected)), geometry_input=len(ids))
    ids = ids[~(silhouette | depth)]
    status[ids] = 4
    # Independent raw draws and target pools use a spatial hash for greedy spacing.
    cells = defaultdict(list)
    offsets = [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)]
    for idx in ids:
        point = points[idx]
        x, y, z = np.floor(point / NOVELTY).astype(int)
        neighbors = [prior for i, j, k in offsets for prior in cells.get((x+i, y+j, z+k), ())]
        if neighbors and np.min(np.linalg.norm(np.asarray(neighbors) - point, axis=1)) < NOVELTY:
            continue
        cells[x, y, z].append(point)
        status[idx] = 5
    counts = np.bincount(status, minlength=len(LABELS))
    total = len(points)
    detail.update(dict(zip(LABELS, map(int, counts))), n=total)
    detail['geometric_pass_rate'] = (1 - counts[3]/detail['geometry_input']) if detail['geometry_input'] else None
    for idx, label in enumerate(LABELS):
        detail[f'{label}_fraction'] = float(counts[idx]/total) if total else None
        detail[f'{label}_stage_rate'] = float(counts[idx]/counts[idx:].sum()) if counts[idx:].sum() else None
    return detail, status


def describe(scene, points):
    audit, status = filter_points(scene, points)
    finite = points[np.isfinite(points).all(axis=1)]
    row = {**audit, **diversity(finite, scene.known), **geometry(scene.known, scene.reference, finite)}
    selected = points[status == 5]
    screened = geometry(scene.known, scene.reference, selected)
    row.update(filtered_precision=screened.get('generated_precision'),
               filtered_deficit_recall=screened['deficit_recall'])
    if len(finite) > 1:
        nn = cKDTree(finite).query(finite, k=2)[0][:, 1]
        row.update(nearest_mean=float(nn.mean()), nearest_median=float(np.median(nn)),
                   nearest_p90=float(np.quantile(nn, .9)))
    return row


def matched_reference(scene, points, status):
    near = np.zeros(len(points), dtype=bool)
    finite = status > 0
    near[finite] = scene.reference_tree.query(points[finite])[0] <= THRESHOLD
    return dict(within_reference=int(near.sum()),
                within_reference_geometry_rejected=int(np.sum(near & (status == 3))),
                within_reference_accepted=int(np.sum(near & (status == 5))))


@torch.inference_mode()
def trace(model, condition, seed, device):
    rng = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((1, K, 3), generator=rng, device=device) * SIGMAS[0]
    states = [x[0].cpu().numpy()]
    stats = [(None, None)]
    encoded = model.encode(condition)
    for sigma in SIGMAS:
        previous = x
        level = x.new_full((1,), sigma)
        for _ in range(STEPS_PER_LEVEL):
            z = torch.randn(x.shape, device=device, generator=rng)
            x = langevin_step(x, model.predict(x, level, encoded), level, z)
        check(bool(torch.isfinite(x).all()), f'Nonfinite ALD at sigma {sigma}')
        states.append(x[0].cpu().numpy())
        stats.append((float((x-previous).square().mean().sqrt()), float(x.abs().max())))
    return np.stack(states), stats


def stage_archive(scenes, files, output):
    rows = []
    maps = output / 'filter_maps'
    maps.mkdir(exist_ok=True)
    for scene in scenes:
        metrics, label = filter_points(scene, scene.target)
        expected = geometric_support(np, scene.frame.world(scene.target), scene.input['world'], scene.cameras,
                                     scene.input['masks'], scene.frame.scale)
        silhouette, depth, _ = scene.support(scene.target)
        check(np.array_equal(expected, ~(silhouette | depth)), 'Diagnostic geometry differs from E2')
        rows.append(dict(object=scene.name, group='reference_target', seed='', draw='', **metrics,
                         **matched_reference(scene, scene.target, label)))
        arrays = {'reference_target': scene.target, 'reference_target_status': label, 'sfm': scene.known}
        for seed in SEEDS:
            rng = np.random.default_rng(draw_seed(scene.name, scene.condition, seed, 0))
            sample = scene.target[rng.choice(len(scene.target), size=K, replace=False)]
            samples, sample_status = filter_points(scene, sample)
            rows.append(dict(object=scene.name, group='reference_target_128', seed=seed, draw=0, **samples,
                             **matched_reference(scene, sample, sample_status)))
        for arm in ARMS:
            for seed in SEEDS:
                _, draws = scene.archived(seed, arm, files)
                for draw, points in draws.items():
                    metrics, label = filter_points(scene, points)
                    metrics.update(geometry(scene.known, scene.reference, points))
                    metrics.update(matched_reference(scene, points, label))
                    rows.append(dict(object=scene.name, group=arm, seed=seed, draw=draw, **metrics))
                    arrays[f'{arm}_{seed}_{draw}'] = points
                    arrays[f'{arm}_{seed}_{draw}_status'] = label
        np.savez_compressed(maps / f'{scene.name}.npz', **arrays)
        print(f'H1 {scene.name} audited', flush=True)
    csv_rows(output / 'h1_filter_audit.csv', rows)


def tensor_for(scene, device):
    return batch_condition([scene.encoded], device)


@torch.inference_mode()
def dsm_rows(manifest, scenes, models, blocked, device):
    providers = {'train': TrainingData(manifest, 'train'), 'validation': TrainingData(manifest, 'validation')}
    for split, dataset in providers.items():
        rng = torch.Generator().manual_seed(17)
        for sigma in SIGMAS:
            for idx, entry in enumerate(manifest['splits'][split]):
                item, pool = dataset[idx][0]
                target = torch.from_numpy(pool[torch.randperm(len(pool), generator=rng)[:K].numpy()])[None]
                eps = torch.randn(target.shape, generator=rng).to(device)
                level = torch.tensor([sigma], device=device)
                y = target.to(device) + level[:, None, None] * eps
                idx_other = (idx + 1) % len(scenes)
                cond = batch_condition([item], device)
                predictions = {'correct': models['conditional'](y, level, cond),
                               'unconditional': models['unconditional'](y, level),
                               'zero': torch.zeros_like(eps)}
                if split == 'validation':
                    predictions['swapped'] = models['conditional'](y, level, tensor_for(scenes[idx_other], device))
                    predictions['blocked'] = blocked(y, level)
                for label, prediction in predictions.items():
                    yield dict(kind='dsm', split=split, object=entry['object'], sigma=sigma, variant=label,
                               donor=scenes[idx_other].name if label == 'swapped' else '',
                               dsm=float((prediction-eps).square().sum(-1).mean()))


def stage_replay(manifest, scenes, files, output, device):
    check((SOURCE / 'protocol.json').is_file(), 'Missing original frozen protocol')
    target = output / f'replay_{device.type}'
    check(not target.exists(), f'Replay already exists at {target}')
    models, records = load_models(SOURCE, device)
    blocked = ConditionalPointScore(conditional=False).to(device).eval()
    blocked.load_state_dict(models['conditional'].state_dict())
    target.mkdir()
    dsm = list(dsm_rows(manifest, scenes, models, blocked, device))
    print(f'H3 {device.type} DSM {len(dsm)} rows', flush=True)
    probe = scenes[0]
    probe_condition = tensor_for(probe, device)
    states, _ = trace(models['conditional'], probe_condition, 0, device)
    final, initial, _ = generate(models['conditional'], probe_condition, seed=0, device=device)
    check(np.array_equal(states[0], initial[0].cpu().numpy()) and np.array_equal(states[-1], final[0].cpu().numpy()),
          'Trace wrapper differs from production ALD')
    rows, variants, replay = [], [], []
    for idx, scene in enumerate(scenes):
        donor = scenes[(idx+1) % len(scenes)]
        correct, swapped = tensor_for(scene, device), tensor_for(donor, device)
        arrays = {}
        for seed in SEEDS:
            for arm, model in models.items():
                audit, original = scene.archived(seed, arm, files)
                for draw, archived in original.items():
                    noise = draw_seed(scene.name, scene.condition, seed, draw)
                    chain, movement = trace(model, correct if arm == 'conditional' else None, noise, device)
                    arrays[f'{arm}_{seed}_{draw}'] = chain
                    archived_trace = next(row['trace'] for row in audit['draws'] if row['draw'] == draw)
                    repeat = dict(object=scene.name, seed=seed, draw=draw, arm=arm,
                                  exact=bool(np.array_equal(chain[-1], archived)),
                                  close=bool(np.allclose(chain[-1], archived, atol=1e-5, rtol=1e-5)),
                                  final_rms=float(np.sqrt(np.mean((chain[-1]-archived)**2))),
                                  final_max_abs=float(np.max(np.abs(chain[-1]-archived))))
                    replay.append(repeat)
                    for level, points in enumerate(chain):
                        archived_level = archived_trace[level-1] if level else {}
                        rows.append(dict(object=scene.name, seed=seed, draw=draw, arm=arm, level=level,
                                         sigma=SIGMAS[level-1] if level else None, movement_rms=movement[level][0],
                                         archived_movement_rms=archived_level.get('rms_level_movement'),
                                         max_abs=movement[level][1], archived_max_abs=archived_level.get('max_abs'),
                                         **describe(scene, points)))
                    if arm != 'conditional' or draw != 0:
                        continue
                    variants.append(dict(kind='ald', split='validation', object=scene.name, variant='correct',
                                         seed=seed, shift_rms=0., **describe(scene, chain[-1])))
                    for label, variant_model, condition in (('swapped', model, swapped), ('blocked', blocked, None)):
                        changed, _ = trace(variant_model, condition, noise, device)
                        check(np.array_equal(chain[0], changed[0]), 'Condition study initial noises differ')
                        arrays[f'{label}_{seed}_0'] = changed
                        variants.append(dict(kind='ald', split='validation', object=scene.name, variant=label,
                                             seed=seed, donor=donor.name if label == 'swapped' else '',
                                             shift_rms=float(np.sqrt(np.mean((chain[-1]-changed[-1])**2))),
                                             **describe(scene, changed[-1])))
        np.savez_compressed(target / f'{scene.name}.npz', **arrays)
        print(f'H2/H3 {device.type} replay {scene.name}', flush=True)
    csv_rows(target / 'h2_ald_trace.csv', rows)
    csv_rows(target / 'h3_condition_diagnostics.csv', dsm + variants)
    csv_rows(target / 'replay_match.csv', replay)
    write_json(target / 'complete.json', dict(device=str(device), torch=str(torch.__version__),
                                             gpu=torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
                                             models=records, draws=len(replay), levels=len(SIGMAS) + 1,
                                             exact=sum(r['exact'] for r in replay), close=sum(r['close'] for r in replay)))


def read_csv(path):
    import csv
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def grouped(rows, fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[field] for field in fields)].append(row)
    return groups


def avg(values):
    return float(np.mean(values)) if values else None


def metric(rows, key):
    return avg([float(row[key]) for row in rows if row.get(key) not in ('', None)])


def object_average(rows, key):
    values = [metric(group, key) for group in grouped(rows, ('object',)).values()]
    return avg([x for x in values if x is not None])


def figures_for(scenes, output, replay, h2, h3):
    folder = output / 'figures' / replay.name
    folder.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(13, 6), constrained_layout=True)
    metrics = [('generated_to_ref_mean', 'Mean distance'), ('generated_to_ref_p90', 'Distance p90'),
               ('generated_precision', 'Generated precision'), ('deficit_recall', 'Deficit recall'),
               ('accepted_fraction', 'Common filter pass'), ('movement_rms', 'Level movement RMS')]
    for (key, title), ax in zip(metrics, axes.flat):
        for arm in ARMS:
            records = [r for r in h2 if r['arm'] == arm and r['draw'] == '0']
            by_level = grouped(records, ('level',))
            series = [object_average(by_level[(str(i),)], key) for i in range(len(SIGMAS)+1)]
            ax.plot(range(len(series)), series, 'o-', ms=3, label=arm)
        ax.set_title(title)
        ax.set_xticks([0, 1, 4, 7, 10, 12], ['init', '6', '1.27', '.267', '.056', '.02'])
        ax.set_xlabel('σ after level')
    axes[0, 0].legend()
    fig.suptitle(f'{replay.name} · all Validation objects, draw 0 and three seeds')
    fig.savefig(folder / 'ald_levels.png', dpi=150)
    plt.close(fig)

    dsm = [r for r in h3 if r['kind'] == 'dsm']
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True, sharey=True)
    for split, ax in zip(('train', 'validation'), axes):
        part = [r for r in dsm if r['split'] == split]
        for (name,), rs in grouped(part, ('variant',)).items():
            val = {float(sig): metric(rows, 'dsm') for (sig,), rows in grouped(rs, ('sigma',)).items()}
            ax.plot(SIGMAS, [val[s] for s in SIGMAS], 'o-', ms=3, label=name)
        ax.set_xscale('log')
        ax.invert_xaxis()
        ax.set_xlabel('σ')
        ax.set_title(split)
    axes[0].set_ylabel('DSM')
    axes[1].legend()
    fig.savefig(folder / 'dsm_by_sigma.png', dpi=150)
    plt.close(fig)

    for scene in (scenes[0], scenes[-1]):
        with np.load(replay / f'{scene.name}.npz') as data:
            fig = plt.figure(figsize=(13, 7), constrained_layout=True)
            for i, arm in enumerate(ARMS):
                chain = data[f'{arm}_0_0']
                for j, (level, title) in enumerate(((0, 'initial'), (4, 'σ=1.266'), (12, 'σ=.02'))):
                    ax = fig.add_subplot(2, 3, 3*i+j+1, projection='3d')
                    for points, color, size, alpha in ((scene.reference, 'gray', 1, .16),
                                                        (scene.known, 'C0', 7, .65),
                                                        (chain[level], 'C1', 9, .8)):
                        ax.scatter(*points.T, c=color, s=size, alpha=alpha)
                    limit = float(np.linalg.norm(chain[0], axis=1).max())
                    ax.set(xlim=(-limit, limit), ylim=(-limit, limit), zlim=(-limit, limit),
                           title=f'{arm} · {title}')
                    ax.set_box_aspect((1, 1, 1))
            fig.suptitle(f'{scene.name} · reference gray, SfM blue, generated orange')
            fig.savefig(folder / f'{scene.name}_ald_3d.png', dpi=150)
            plt.close(fig)
        with np.load(output / 'filter_maps' / f'{scene.name}.npz') as data:
            fig, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
            span = np.concatenate([data[key][:, :2] for key in
                                   ('reference_target', 'conditional_0_0', 'unconditional_0_0')])
            lo, hi = span.min(axis=0), span.max(axis=0)
            pad = .04 * (hi-lo)
            for group, key, ax in zip(('reference target', *ARMS),
                                      ('reference_target', 'conditional_0_0', 'unconditional_0_0'), axes):
                points, status = data[key], data[f'{key}_status']
                ax.scatter(*scene.known[:, [0, 1]].T, c='gray', alpha=.3, s=4)
                for code, text, color in ((3, 'geometry rejected', 'C3'), (5, 'accepted', 'C0'),
                                          (4, 'spacing rejected', 'C2')):
                    ax.scatter(*points[status == code][:, [0, 1]].T, c=color, s=5, label=text)
                ax.set(aspect='equal', title=group, xlabel='canonical X', ylabel='canonical Y',
                       xlim=(lo[0]-pad[0], hi[0]+pad[0]), ylim=(lo[1]-pad[1], hi[1]+pad[1]))
            axes[0].legend(fontsize=7)
            fig.savefig(folder / f'{scene.name}_filter_xy.png', dpi=150)
            plt.close(fig)


def analyze(scenes, output, device):
    import shutil
    replay = output / f'replay_{device}'
    check((replay / 'complete.json').is_file(), f'Incomplete replay: {replay}')
    h1 = read_csv(output / 'h1_filter_audit.csv')
    h2 = read_csv(replay / 'h2_ald_trace.csv')
    h3 = read_csv(replay / 'h3_condition_diagnostics.csv')
    for filename in ('h2_ald_trace.csv', 'h3_condition_diagnostics.csv'):
        shutil.copyfile(replay / filename, output / filename)
    audit = read(replay / 'complete.json')
    check(len(h2) == audit['draws'] * (len(SIGMAS)+1), 'Incomplete ALD trace rows')
    check(len(h3) == len(SIGMAS)*(95*3 + 10*5) + 10*len(SEEDS)*3, 'Incomplete condition diagnostics')
    baseline = read(SOURCE / 'evaluation_validation/summary.json')
    protocol = read(SOURCE / 'protocol.json')
    original = read_csv(SOURCE / 'evaluation_validation/per_seed.csv')
    all_arms = ('random', 'voxel', 'unconditional', 'conditional')
    success = {arm: {'ok': sum(r['status'] == 'ok' for r in rows), 'total': len(rows)}
               for arm in all_arms if (rows := [r for r in original if r['arm'] == arm])}
    filter_by_object = {}
    filter_summary = {}
    for group in ('reference_target', 'reference_target_128', *ARMS):
        rows = [row for row in h1 if row['group'] == group]
        objects = {}
        for (name,), selected in grouped(rows, ('object',)).items():
            fields = ('n', 'geometry_input', 'silhouette_only', 'depth_only', 'both', *LABELS,
                      'within_reference', 'within_reference_geometry_rejected', 'within_reference_accepted')
            totals = {k: sum(int(r[k]) for r in selected) for k in fields}
            totals['geometry_pass'] = 1 - totals['geometric_conflict'] / totals['geometry_input']
            totals['full_pass'] = totals['accepted'] / totals['n']
            objects[name] = totals
        filter_by_object[group] = objects
        filter_summary[group] = {k: avg([r[k] for r in objects.values()]) for k in ('geometry_pass', 'full_pass')}

    trace_keys = ('generated_to_ref_mean', 'generated_to_ref_median', 'generated_to_ref_p90', 'radius_rms',
                  'outside_input_box', 'deficit_recall', 'generated_precision', 'nearest_median', 'max_voxel_fraction',
                  'accepted_fraction', 'movement_rms', 'archived_movement_rms', 'filtered_precision',
                  'filtered_deficit_recall')
    level_summary, gpu_end = {}, {}
    for arm in ARMS:
        rows = [r for r in h2 if r['arm'] == arm and r['draw'] == '0']
        by_level = grouped(rows, ('level',))
        check(all(len(by_level[(str(i),)]) == 10*len(SEEDS) for i in range(len(SIGMAS)+1)),
              f'Incomplete draw-0 coverage for {arm}')
        level_summary[arm] = [{k: object_average(by_level[(str(level),)], k) for k in trace_keys}
                              for level in range(len(SIGMAS)+1)]
        stored = [r for r in h1 if r['group'] == arm and r['draw'] == '0']
        gpu_end[arm] = {k: object_average(stored, k) for k in ('generated_to_ref_mean', 'generated_precision',
                                                             'deficit_recall', 'accepted_fraction')}

    dsm = [r for r in h3 if r['kind'] == 'dsm']
    dsm_summary = {f'{split}/{variant}': {sigma: metric(rr, 'dsm')
                                             for (sigma,), rr in grouped(rows, ('sigma',)).items()}
                   for (split, variant), rows in grouped(dsm, ('split', 'variant')).items()}
    stored_dsm = {arm: read(SOURCE / 'training' / arm / 'complete.json')['validation_dsm'] for arm in ARMS}
    variants = [r for r in h3 if r['kind'] == 'ald']
    correct = {(r['object'], r['seed']): r for r in variants if r['variant'] == 'correct'}
    paired_conditions = {}
    for name in ('swapped', 'blocked'):
        alternative = [r for r in variants if r['variant'] == name]
        variant_dsm = {(r['object'], r['sigma']): float(r['dsm']) for r in dsm
                       if r['split'] == 'validation' and r['variant'] == name}
        differences_by_sigma = defaultdict(list)
        for r in dsm:
            if r['split'] == 'validation' and r['variant'] == 'correct':
                differences_by_sigma[r['sigma']].append(variant_dsm[r['object'], r['sigma']]-float(r['dsm']))
        differences = [v for values in differences_by_sigma.values() for v in values]
        def outcome(key):
            values = defaultdict(list)
            for r in alternative:
                before = correct[r['object'], r['seed']]
                values[r['object']].append(float(r[key]) - float(before[key]))
            per_object = {obj: avg(items) for obj, items in values.items()}
            return {'mean': avg(list(per_object.values())), 'positive_objects': sum(x>0 for x in per_object.values()),
                    'by_object': per_object}
        paired_conditions[name] = {'dsm_delta': avg(differences), 'dsm_positive_pairs': sum(x>0 for x in differences),
                                   'dsm_pairs': len(differences), 'shift_rms': object_average(alternative, 'shift_rms'),
                                   'dsm_delta_by_sigma': {sigma: avg(values)
                                                          for sigma, values in differences_by_sigma.items()},
                                   **{key: outcome(key) for key in ('generated_to_ref_mean', 'generated_precision',
                                                                    'deficit_recall', 'accepted_fraction')}}
    fig_args = (scenes, output, replay, h2, h3)
    figures_for(*fig_args)
    result = dict(status='complete', validation_objects=10, test_opened=False, replay=audit, original_success=success,
                  original_comparisons={k: {m: v[m] for m in ('deficit_recall', 'generated_precision')}
                                        for k, v in baseline['comparisons'].items()},
                  e3_gate=baseline['validation_e3_geometry_gate'], protocol=protocol,
                  h1=filter_summary, h1_by_object=filter_by_object, h2=level_summary, gpu_draw0_final=gpu_end,
                  h3_dsm=dsm_summary, original_gpu_dsm=stored_dsm, h3_conditions=paired_conditions,
                  sigmas=[None,*SIGMAS])
    write_json(output / 'SUMMARY.json', result)
    print(f'Analyzed {replay.name}: {len(h1)} filter rows, {len(h2)} trajectory rows, {len(h3)} condition rows',
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('archive', 'replay', 'analyze'))
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    output = args.output.resolve()
    runs = ROOT / 'runs'
    check(output.is_relative_to(runs) and output != runs
          and output.relative_to(runs).parts[0].startswith(OUTPUT.name),
          'Use a dedicated E2 failure-analysis directory under runs')
    if args.stage == 'replay' and args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable in this terminal')
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    manifest = read(SOURCE / 'data_manifest.json')
    entries = manifest['splits']['validation']
    check(len(entries) == 10 and all(x['split'] == 'validation' and x['status'] == 'ok' for x in entries),
          'Expected ten fixed Validation objects')
    scenes = [Scene(x) for x in entries]
    frozen = read(SOURCE / 'evaluation_validation/frozen_proposals.json')
    files = {x['path']: x for x in frozen['files']}
    if args.stage == 'archive':
        stage_archive(scenes, files, output)
    elif args.stage == 'replay':
        stage_replay(manifest, scenes, files, output, torch.device(args.device))
    else:
        analyze(scenes, output, args.device)


if __name__ == '__main__':
    main()
