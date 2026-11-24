"""Read archived NCSN and 3DGS artifacts and write CPU-only diagnostics."""
import argparse
import csv
import hashlib
import json
import runpy
from itertools import combinations
from pathlib import Path
import sys

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("project", type=Path)
parser.add_argument("output", type=Path, help="New directory for diagnostic results")
args = parser.parse_args()
root = args.project.resolve()
out = args.output
out.mkdir()
sys.path[:0] = [str(root / p) for p in (
    "scripts", "experiments/sfm_ncsn", "vendor/wheels/plyfile-1.0.3-py3-none-any.whl",
)]

import numpy as np
import torch
from PIL import Image
from plyfile import PlyData
from final_transfer import Frame
from run_ncsn_bonsai_pilot import NOISE_LEVELS
from run_ncsn_isotropic_toy import ToyScoreNetwork
from run_bonsai_render_guided import direction_cosine, DIRECTION_NORM_MIN

torch.set_num_threads(1)
runs = root / "runs"
multi = runs / "ncsn-final-multi-nxu3qlkn"
transfer = runs / "ncsn-final-transfer-l2b2jwaz"
legacy = runs / "NCSN-iso-bonsai-9ptcvz6h"
bonsai = runs / "bonsai-teacher-ablation-p9xduab4"
dense = runs / "ncsn-final-dense-yn10dv7d"


def read(path):
    return json.loads(path.read_text())


def fields(path, names):
    v = PlyData.read(path)["vertex"].data
    return np.column_stack([v[k] for k in names])


def dist(data):
    v = np.asarray(data)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {}
    return {"mean": float(v.mean()), **dict(zip(
        ("p05", "median", "p90", "p95", "p99", "max"),
        np.percentile(v, [5, 50, 90, 95, 99, 100]).tolist(),
    ))}


def model(path):
    net = ToyScoreNetwork(feature_dim=7)
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return net.eval()


def predict(net, x, sigma):
    return net(x, x.new_full((len(x), 1), sigma), x.new_zeros((len(x), 7)))


def dsm(net, grid, clean, noise):
    rows = {}
    for sigma, epsilon in zip(NOISE_LEVELS, noise):
        x = clean + sigma * epsilon
        prediction = predict(net, x, sigma)
        errors = (prediction-epsilon).square().sum(-1)
        relative = x.norm(dim=-1)
        inner = clean.norm(dim=-1) <= grid
        # Compute the final checkpoint gradient on this diagnostic batch.
        gradients = torch.autograd.grad(errors.mean(), tuple(net.parameters()))
        rows[str(sigma)] = {
            "dsm": errors.mean().item(),
            "null_dsm": epsilon.square().sum(-1).mean().item(),
            "global_checkpoint_parameter_grad_l2": float(torch.cat([g.ravel() for g in gradients]).norm()),
            "score_l2": dist(prediction.detach().norm(dim=-1).numpy()/sigma),
            "clean_inner_dsm": errors[inner].mean().item(),
            "clean_outer_dsm": errors[~inner].mean().item(),
            "n_inner": int(inner.sum()),
            "noisy_radius": dist(relative.numpy()),
        }
    return rows


def camera_rays(path, views, obs, xyz):
    centers = {Path(c["img_name"]).stem: c["position"] for c in read(path)}
    center = np.array([centers[Path(v).stem] for v in views])
    ray = xyz[:, None, :] - center[obs]
    return ray / np.linalg.norm(ray, axis=-1, keepdims=True)


def motion(key, xyz, rgb, arms, ray, networks, psnr_arms=None):
    results = {}
    arrays = {"xyz_initial": xyz, "rgb": rgb}
    if ray is not None:
        arrays["observation_rays"] = ray
    deltas = {}
    for label, adjusted in arms.items():
        d = adjusted.astype(np.float64) - xyz
        length = np.linalg.norm(d, axis=1)
        deltas[label] = d
        arrays[f"{label}_xyz"] = adjusted
        arrays[f"{label}_delta"] = d
        row = {"length": dist(length), "unmoved": int((length == 0).sum())}
        if ray is not None:
            para = np.einsum("nkj,nj->nk", ray, d)
            perp = np.linalg.norm(d[:, None, :] - para[:, :, None]*ray, axis=2)
            arrays[f"{label}_ray_parallel_signed"] = para
            arrays[f"{label}_ray_perp_norm"] = perp
            row.update(ray_parallel_signed=dist(para), ray_parallel_abs=dist(np.abs(para)),
                       ray_perp_norm=dist(perp))
        results[label] = row
    for name, (net, x) in networks.items():
        for sigma in NOISE_LEVELS:
            with torch.no_grad():
                scores = -predict(net, torch.from_numpy(x.astype(np.float32)), sigma).numpy()/sigma
            key_score = f"{name}_score_canonical_sigma_{sigma}"
            arrays[key_score] = scores
            results[key_score] = dist(np.linalg.norm(scores, axis=1))
    if psnr_arms:
        on, off = (deltas[arm] for arm in psnr_arms)
        l_on, l_off = np.linalg.norm(on, axis=1), np.linalg.norm(off, axis=1)
        cosine, valid = direction_cosine(torch, torch.from_numpy(on), torch.from_numpy(off), DIRECTION_NORM_MIN)
        results["paired_on_off"] = {
            "valid_cos_rows": int(valid.sum()), "cosine": dist(cosine[valid].numpy()),
            "negative_cos_fraction": float((cosine[valid] < 0).double().mean()),
            "absolute_length_gap": dist(np.abs(l_on-l_off)),
            "signed_length_gap": dist(l_on-l_off),
            "on_longer": int((l_on > l_off).sum()),
            "top10_absolute_length_gap_share":float(np.sort(np.abs(l_on-l_off))[-10:].sum()/np.abs(l_on-l_off).sum()),
            "net_difference_length": dist(np.linalg.norm(on-off, axis=1)),
            "length_pearson": float(np.corrcoef(l_on,l_off)[0,1]),
        }
    np.savez_compressed(out / f"{key}.npz", **arrays)
    return results


def render_psnr(arm):
    folder = arm / "model/test/ours_1000"
    values = []
    for png in sorted((folder / "renders").glob("*.png")):
        with Image.open(png) as img, Image.open(folder / "gt" / png.name) as gt:
            difference = (np.asarray(img.convert("RGB"), dtype=np.float32)
                          - np.asarray(gt.convert("RGB"), dtype=np.float32))/255.
        values.append(float(-10*np.log10(np.mean(difference**2))))
    assert values
    return values


def view_delta(path, on, off):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    values = np.array([float(r[f"{on}_PSNR"])-float(r[f"{off}_PSNR"]) for r in rows])
    return {"delta": dist(values), "best_view": rows[int(values.argmax())]["view"],
            "worst_view": rows[int(values.argmin())]["view"], "min": float(values.min()),
            "wins": int((values>0).sum()), "n": len(values)}


def canonical(xyz, cfg):
    return Frame(np.asarray(cfg["center_world"]), cfg["scale_world"],
                 np.asarray(cfg["world_to_canonical_rotation"])).canonical(xyz)


cfg = read(multi / "config.json")
lcfg = read(legacy / "config.json")
nets = {name: model(multi / "priors" / name / "score.pth") for name in ("multi", "matched_bonsai")}
nets["legacy"] = model(legacy / "coordinates_only.pth")
teachers = {"bonsai": root / lcfg["teacher"]}
teachers.update({scene: multi / "teachers" / scene / "model/point_cloud/iteration_1000/point_cloud.ply"
                 for scene in ("counter", "room")})
teachers_xyz = {scene: fields(path, "xyz") for scene, path in teachers.items()}
mdata = read(multi / "priors/multi/config.json")
for scene, p in teachers.items():
    assert hashlib.sha256(p.read_bytes()).hexdigest() == mdata["source_teacher_sha256"][scene]
report = {"teacher_counts": {s: {"total": len(v), "finite": int(np.isfinite(v).all(1).sum())}
                             for s,v in teachers_xyz.items()}}
rng = np.random.default_rng(20261123)
diagnostics = {}
for name, net in nets.items():
    prior = multi / "priors" / name
    config = lcfg if name == "legacy" else read(prior / "config.json")
    splits = {}
    ids_path = legacy / "point_ids.npz" if name == "legacy" else prior / "source_row_ids.npz"
    with np.load(ids_path) as file:
        for scene in config.get("sources", ["bonsai"]):
            all_xyz = teachers_xyz[scene]
            if name == "legacy":
                train, valid = file["train"], file["test"]
                normalized = (all_xyz-np.asarray(lcfg["normalization_center_world"]))/lcfg["normalization_scale_world"]
            else:
                train, valid = np.split(file[scene], [config["train_points_per_source"]])
                normalized = canonical(all_xyz, cfg["source_frames"][scene])
            assert not np.intersect1d(train, valid).size
            splits[scene] = {"train": normalized[train], "source_holdout": normalized[valid]}
    diagnostics[name] = {}
    for scene, split in splits.items():
        diagnostics[name][scene] = {}
        median_radius = np.median(np.linalg.norm(split["train"], axis=-1))
        for label, points in split.items():
            tiled = np.tile(points.astype(np.float32), (8, 1))
            eps = torch.from_numpy(rng.standard_normal((4,*tiled.shape), dtype=np.float32))
            diagnostics[name][scene][label] = dsm(net, median_radius, torch.from_numpy(tiled), eps)

with np.load(transfer / "initial_sfm.npz") as a, np.load(multi / "initial_sfm.npz") as b:
    for k in a.files:
        np.testing.assert_array_equal(a[k], b[k])
    xyz, color, obs = a["xyz"], a["rgb"], a["original_observations"]
target = canonical(xyz, cfg["target_frame"])
source_frame = cfg["source_frames"]["bonsai"]
proxy = (target*source_frame["scale_world"]) @ np.array(source_frame["world_to_canonical_rotation"]) + source_frame["center_world"]
legacy_target = (proxy-lcfg["normalization_center_world"])/lcfg["normalization_scale_world"]
tiled_eps = torch.from_numpy(rng.standard_normal((4,len(xyz)*8,3), dtype=np.float32))
for name, x in {"legacy": legacy_target, "multi": target, "matched_bonsai": target}.items():
    tiled = torch.from_numpy(np.tile(x.astype(np.float32), (8,1)))
    diagnostics[name]["kitchen_sparse_sfm"] = dsm(nets[name], np.median(np.linalg.norm(x,axis=-1)), tiled, tiled_eps)
report["dsm"] = diagnostics

# Replay the original fixed source-validation noise and flattened row ordering.
report["source_validation_replay"] = {}
for name in ("multi", "matched_bonsai"):
    with np.load(multi/"priors"/name/"source_row_ids.npz") as ids:
        prior_cfg = read(multi/"priors"/name/"config.json")
        count = prior_cfg["train_points_per_source"]
        holdout = [canonical(teachers_xyz[scene][ids[scene][count:]], cfg["source_frames"][scene])
                   for scene in prior_cfg["sources"]]
    points = torch.from_numpy(np.concatenate(holdout).astype(np.float32))
    levels = torch.tensor(NOISE_LEVELS).repeat_interleave(len(points))[:,None]
    points = points.repeat(len(NOISE_LEVELS),1)
    noise = torch.randn(points.shape, generator=torch.Generator().manual_seed(4))
    with torch.no_grad():
        residual = nets[name](points+levels*noise,levels,torch.zeros(len(points),7))-noise
        value = residual.square().sum(-1).mean().item()
    logged = prior_cfg["loss_trace"][-1]["source_validation_dsm"]
    np.testing.assert_allclose(value, logged, rtol=1e-6)
    report["source_validation_replay"][name] = {"recalculated":value,"logged":logged}

# Compare scene-specific empirical density gradients at shared Kitchen XYZ queries.
# A point outside both sampled supports gives an extrapolated KDE score, so exclude it.
report["empirical_source_score_conflict"] = {}
source_clouds = {}
for scene, world in teachers_xyz.items():
    rows = rng.choice(len(world), 16384, replace=False)
    source_clouds[scene] = canonical(world[rows], cfg["source_frames"][scene])
for sigma in (0.10, 0.20):
    gradients, supported = {}, {}
    for scene, cloud in source_clouds.items():
        vectors, valid = [], []
        for batch in np.array_split(target, 28):
            delta = cloud[None,:,:]-batch[:,None,:]
            d2 = np.einsum("ijk,ijk->ij",delta,delta)
            close = (d2 <= (2*sigma)**2).sum(-1)
            log_w = -d2/(2*sigma**2)
            weights = np.exp(log_w-log_w.max(axis=-1,keepdims=True))
            vectors.append(np.einsum("ij,ijk->ik",weights,delta)/weights.sum(axis=-1,keepdims=True)/sigma**2)
            valid.append(close>=8)
        gradients[scene] = torch.from_numpy(np.concatenate(vectors))
        supported[scene] = np.concatenate(valid)
    report["empirical_source_score_conflict"][str(sigma)] = {}
    for a,b in combinations(source_clouds,2):
        pair = supported[a] & supported[b]
        cosine, valid = direction_cosine(torch, gradients[a][pair], gradients[b][pair], DIRECTION_NORM_MIN)
        values = cosine[valid].numpy()
        report["empirical_source_score_conflict"][str(sigma)][f"{a}_vs_{b}"] = {
            "queries":len(target), "shared_support":int(valid.sum()), "cosine":dist(values),
            "negative_fraction":float((values<0).mean()) if len(values) else None,
        }

report["motion"] = {}
rays = camera_rays(transfer/"A-sfm/model/cameras.json", cfg["training_views"], obs, xyz)
for key, run, names, on, off, network_inputs in (
    ("kitchen_legacy", transfer, ("B-bonsai-legacy","C-score-off"), "B-bonsai-legacy","C-score-off",
     {"legacy": (nets["legacy"],legacy_target)}),
    ("kitchen_multi", multi, ("C-multi-score-on","D-multi-score-off","E-matched-bonsai"),
     "C-multi-score-on","D-multi-score-off", {"multi": (nets["multi"],target),
                                             "matched":(nets["matched_bonsai"],target)}),
):
    arms = {}
    for arm in names:
        with np.load(run / arm / "positions.npz") as data:
            np.testing.assert_array_equal(data["original"],xyz)
            arms[arm] = data["adjusted"]
        ply = run / arm / "scene/sparse/0/points3D.ply"
        np.testing.assert_array_equal(fields(ply, ("red","green","blue")),color)
        np.testing.assert_array_equal(fields(ply, "xyz"),arms[arm])
    report["motion"][key] = motion(key,xyz,color,arms,rays,network_inputs,(on,off))
    report["motion"][key]["per_view_on_minus_off"] = view_delta(run/"per_view.csv",on,off)
    report["motion"][key]["render_png_psnr_recheck"] = {
        arm: float(np.mean(render_psnr(run / arm))) for arm in names
    }

with np.load(runs / "bonsai-sparse-colmap-v0a4qti7/triangulation.npz") as a:
    xyz, color, obs = a["xyz"], a["rgb"], a["observations"][:,(0,2)]
for seed in range(3):
    seed_dir = bonsai / f"seed-{seed}"
    rays = camera_rays(seed_dir/"A-sfm/model/cameras.json",lcfg["views"],obs,xyz)
    arms = {}
    for arm in ("B-sfm-ncsn","C-score-off"):
        with np.load(seed_dir/arm/"sampler.npz") as data:
            np.testing.assert_array_equal(data["original_xyz"], xyz)
            np.testing.assert_array_equal(data["rgb"],color)
            arms[arm] = data["final_xyz"]
    key = f"bonsai_sparse_seed{seed}"
    x = (xyz-lcfg["normalization_center_world"])/lcfg["normalization_scale_world"]
    net_inputs = {"legacy":(nets["legacy"],x)} if seed == 0 else {}
    report["motion"][key] = motion(key,xyz,color,arms,rays,net_inputs,tuple(arms))

with np.load(runs/"bonsai-sfm-ncsn-dense-x84oldnt/displacement.npz") as data:
    xyz = data["original_xyz"]
    assert len(xyz) == 206613
    color = fields(runs/"B0-bonsai-pilot-nk7zmog6/model/input.ply", ("red","green","blue"))
    arms = {f"lambda-{strength:.3f}":fields(dense/f"lambda-{strength:.2f}"/"model/input.ply","xyz")
            for strength in (0.05,0.1,0.25)}
    arms["lambda-0.025"] = fields(dense/"lambda-0.025/model/input.ply","xyz")
    for arm, adjusted in arms.items():
        np.testing.assert_allclose(adjusted, xyz+float(arm.split("-")[1])*(data["endpoint_xyz"]-xyz), atol=2e-5)
    x = (xyz-lcfg["normalization_center_world"])/lcfg["normalization_scale_world"]
    colmap = runpy.run_path(str(root/"vendor/gaussian-splatting/scene/colmap_loader.py"))
    sparse = root/"data/mipnerf360/bonsai/sparse/0"
    images = colmap["read_extrinsics_binary"](sparse/"images.bin")
    training_views = set(read(dense/"config.json")["training_views"])
    centers = {i:-im.qvec2rotmat().T @ im.tvec for i,im in images.items() if im.name in training_views}
    read_bytes = colmap["read_next_bytes"]
    first_obs, track_xyz = [], []
    with (sparse/"points3D.bin").open("rb") as file:
        point_count, = read_bytes(file,8,"Q")
        for _ in range(point_count):
            values = read_bytes(file,51,"QdddBBBdQ")
            track_xyz.append(values[1:4])
            track_length = values[-1]
            entries = read_bytes(file,8*track_length,"ii"*track_length)
            first_obs.append(next((i for i in entries[::2] if i in centers),None))
    np.testing.assert_array_equal(np.asarray(track_xyz,dtype=np.float32),xyz)
    ray_centers = np.array([centers[i] if i is not None else [np.nan]*3 for i in first_obs])
    has_ray = np.isfinite(ray_centers).all(-1)
    rays = xyz - ray_centers
    rays /= np.linalg.norm(rays,axis=-1,keepdims=True)
    report["motion"]["bonsai_dense"] = motion("bonsai_dense",xyz,color,arms,rays[:,None,:],
                                            {"legacy":(nets["legacy"],x)})
    report["motion"]["bonsai_dense"]["ray_missing"] = int((~has_ray).sum())

gradient_run = runs / "bonsai-prior-schedule-qwb20xh5/gpu-1iz34_aq"
report["guided_gradient"] = {}
with (runs/"bonsai-gradient-agreement-analysis-0ct2ehsq/gradient_statistics.csv").open(newline="") as f:
    step_views = {(r["mode"],int(r["iteration"])):r["view"] for r in csv.DictReader(f)}
for label in ("G1-r1","G1-r2"):
    record = []
    for p in sorted((gradient_run/label/"position_diagnostics").glob("*.npz")):
        step = int(p.stem.split("-")[1])
        with np.load(p) as data:
            cosine, valid = direction_cosine(torch, -torch.from_numpy(data["render_grad_world"]),
                torch.from_numpy(data["delta_target_world"]), DIRECTION_NORM_MIN)
            np.testing.assert_allclose(cosine[valid].numpy(),data["cosine"][valid],atol=2e-6)
            record.append({"step":step, "train_view":step_views[label,step], "valid":int(valid.sum()),
                "negative_fraction":float((cosine[valid]<0).double().mean()),
                "cosine":dist(cosine[valid].numpy()),
                "render_gradient_l2":dist(data["render_grad_norm"]),
                "prior_gradient_l2":dist(data["prior_grad_norm"])})
    report["guided_gradient"][label] = record

(out/"metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
