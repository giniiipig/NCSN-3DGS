"""Evaluate input-only correction regressors on three scene-disjoint CPU folds."""

import argparse
import csv
import json
from pathlib import Path
import platform

import numpy as np
import torch

SCENES = ('bonsai', 'counter', 'room')
SEEDS = (0, 1, 2)
K = 12
STEPS = 150
WIDTH = 32
MIN_IMPROVEMENT_PCT = 2.0


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def unit(vectors):
    lengths = np.linalg.norm(vectors, axis=-1, keepdims=True)
    if np.any(lengths < 1e-8):
        raise ValueError('Degenerate camera-aligned basis')
    return vectors / lengths


def input_features(data):
    xyz = data['xyz'].astype(np.float64)
    views = data['observation_views']
    rotations = data['rotations'][views]
    translations = data['translations'][views]
    calibration = data['focal'][views]
    uv = (data['pixels'] - data['principal'][views]) / calibration
    rays = unit(np.einsum('nvi,nvij->nvj', np.concatenate((uv, np.ones_like(uv[..., :1])), axis=-1), rotations))
    z = unit(rays.sum(axis=1))
    camera_right = rotations[:, 0, 0]
    x = unit(camera_right - np.sum(camera_right * z, axis=1, keepdims=True) * z)
    y = np.cross(z, x)
    basis = np.stack((x, y, z), axis=1)
    parallax = np.arccos(np.clip(np.sum(rays[:, 0] * rays[:, 1], axis=1), -1, 1))
    camera_depth = np.einsum('nvi,ni->nv', rotations[:, :, 2], xyz) + translations[:, :, 2]

    offset = xyz[None, :, :] - xyz[:, None, :]
    distance = np.linalg.norm(offset, axis=-1)
    np.fill_diagonal(distance, np.inf)
    neighbors = np.argsort(distance, axis=1, kind='stable')[:, :K]
    if neighbors.shape[1] != K:
        raise ValueError('Insufficient neighbors for feature construction')
    knn_distance = np.take_along_axis(distance, neighbors, axis=1)
    local_scale = np.maximum(np.median(knn_distance, axis=1), 1e-6)
    neighbors_local = np.einsum('nki,nji->nkj', offset[np.arange(len(xyz))[:, None], neighbors], basis)
    neighbors_local /= local_scale[:, None, None]
    centered = neighbors_local - neighbors_local.mean(axis=1, keepdims=True)
    covariance = np.einsum('nki,nkj->nij', centered, centered) / K
    scene_centered = xyz - np.median(xyz, axis=0)
    scene_scale = max(np.median(np.linalg.norm(scene_centered, axis=1)), 1e-6)
    geometry = np.column_stack((
        parallax,
        data['max_error_px'] / calibration.mean(axis=(1, 2)),
        np.log(np.maximum(camera_depth / scene_scale, 1e-6)),
        np.einsum('nvi,nji->nvj', rays, basis).reshape(len(xyz), -1),
    ))
    local = np.column_stack((
        geometry, np.log(local_scale / scene_scale), knn_distance[:, (0, 2, -1)] / local_scale[:, None],
        neighbors_local.mean(axis=1), covariance[:, (0, 1, 2, 0, 0, 1), (0, 1, 2, 1, 2, 2)],
        np.linalg.eigvalsh(covariance),
    ))
    return xyz, basis, local_scale, {'xyz': scene_centered / scene_scale, 'observation': geometry, 'local': local}


def load_scene(directory):
    if not json.loads((directory / 'results.json').read_text())['gate_pass']:
        raise ValueError(f'Label stage did not pass for {directory.name}')
    with np.load(directory / 'input_geometry.npz') as data:
        xyz, basis, scales, features = input_features(data)
    with np.load(directory / 'positions.npz') as labels:
        np.testing.assert_array_equal(xyz, labels['original'])
        rows = np.sort(labels['accepted'].astype(int))
        world = labels['corrected'][rows] - xyz[rows]
    relative = np.einsum('ni,nji->nj', world, basis[rows]) / scales[rows, None]
    return {'features': features, 'rows': rows, 'world': world, 'relative': relative, 'basis': basis, 'scale': scales}


def fit_and_predict(name, sources, target):
    xs = np.concatenate([scene['features'][name][scene['rows']] for scene in sources])
    ys = np.concatenate([scene['relative'] for scene in sources])
    weight = np.concatenate([np.full(len(scene['rows']), 1 / len(scene['rows'])) for scene in sources])
    weight /= weight.mean()
    center = np.average(xs, axis=0, weights=weight)
    spread = np.sqrt(np.average((xs - center)**2, axis=0, weights=weight))
    spread = np.maximum(spread, 1e-5)
    normalization = max(float(np.sqrt(np.average(np.sum(ys**2, axis=1), weights=weight))), 1e-6)
    length_cap = float(np.quantile(np.linalg.norm(ys, axis=1), .95))
    xs = torch.tensor(np.clip((xs - center) / spread, -5, 5), dtype=torch.float32)
    ys = torch.tensor(ys / normalization, dtype=torch.float32)
    weight = torch.tensor(weight, dtype=torch.float32)
    evaluation = torch.tensor(np.clip((target['features'][name] - center) / spread, -5, 5), dtype=torch.float32)
    predictions = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = torch.nn.Sequential(torch.nn.Linear(xs.shape[1], WIDTH), torch.nn.SiLU(),
                                    torch.nn.Linear(WIDTH, WIDTH), torch.nn.SiLU(), torch.nn.Linear(WIDTH, 3))
        optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
        for _ in range(STEPS):
            optimizer.zero_grad()
            error = (model(xs) - ys).square().sum(dim=1)
            (error * weight).mean().backward()
            optimizer.step()
        with torch.no_grad():
            predictions.append(model(evaluation).numpy().astype(np.float64) * normalization)
    prediction = np.mean(predictions, axis=0)
    norm = np.linalg.norm(prediction, axis=1)
    prediction *= np.minimum(1, length_cap / np.maximum(norm, 1e-12))[:, None]
    return prediction, length_cap


def metrics(target, relative):
    rows = target['rows']
    prediction = np.einsum('ni,nij->nj', relative[rows] * target['scale'][rows, None], target['basis'][rows])
    expected = target['world']
    errors = np.linalg.norm(prediction - expected, axis=1)
    baseline = np.sqrt(np.mean(np.sum(expected**2, axis=1)))
    rms = float(np.sqrt(np.mean(errors**2)))
    return {'rmse_world': rms, 'mean_l2_world': float(errors.mean()),
            'rmse_improvement_pct_vs_zero': float(100 * (1 - rms / baseline)),
            'reference_rmse_normalized': float(np.sqrt(np.mean(np.sum((relative[rows] - target['relative'])**2, axis=1))))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('audit', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    scenes = {name: load_scene(args.audit / name) for name in SCENES}
    rows = []
    for target_name, target in scenes.items():
        source_names = [name for name in SCENES if name != target_name]
        sources = [scenes[name] for name in source_names]
        predictions = {'zero': np.zeros((len(target['basis']), 3))}
        for name in target['features']:
            predictions[name], _ = fit_and_predict(name, sources, target)
        world = {name: np.einsum('ni,nij->nj', values * target['scale'][:, None], target['basis'])
                 for name, values in predictions.items()}
        np.savez_compressed(args.output / f'{target_name}-world-corrections.npz', **world)
        for name, values in predictions.items():
            rows.append({'target': target_name, 'sources': source_names, 'method': name,
                         'reference_rows': len(target['rows']), **metrics(target, values)})
    local_wins = sum(row['rmse_improvement_pct_vs_zero'] >= MIN_IMPROVEMENT_PCT
                     for row in rows if row['method'] == 'local')
    local_beats_observation = sum(
        next(r['rmse_world'] for r in rows if r['target'] == scene and r['method'] == 'local')
        < next(r['rmse_world'] for r in rows if r['target'] == scene and r['method'] == 'observation')
        for scene in SCENES)
    write_json(args.output / 'results.json', {'results': rows, 'local_passed_scenes': local_wins,
                                            'local_beats_observation_scenes': local_beats_observation,
                                            'conditional_stage_gate': local_wins >= 2})
    write_json(args.output / 'config.json', {'scene_ids': SCENES, 'seeds': SEEDS, 'knn': K, 'width': WIDTH,
                                           'training_steps': STEPS, 'minimum_improvement_pct': MIN_IMPROVEMENT_PCT,
                                           'learning_rate': .002, 'weight_decay': .01, 'numpy': np.__version__,
                                           'torch': str(torch.__version__), 'python': platform.python_version(),
                                           'inference': 'mean of three source-trained regressors, source p95 displacement cap'})
    with (args.output / 'per_scene.csv').open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'Local correction cleared the threshold in {local_wins}/{len(SCENES)} scenes.', flush=True)


if __name__ == '__main__':
    main()
