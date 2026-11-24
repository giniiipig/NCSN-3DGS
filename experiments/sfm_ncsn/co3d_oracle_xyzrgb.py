"""Fixed CO3Dv2 Toybus Experiment 1: Oracle XYZ/RGB insertion and opacity protection."""

from argparse import ArgumentParser
from contextlib import ExitStack, contextmanager, redirect_stderr, redirect_stdout
from copy import copy
from functools import partial
import gzip
from io import BytesIO
import json
from pathlib import Path
import random
from statistics import mean
import sys
from time import perf_counter
import traceback
from unittest.mock import patch

from co3d_shape_prior_pilot import (
    COUNT, REFERENCE_POINTS, depth_buffer, geometric_support, load_mask, reference_visibility,
)
from co3d_shape_prior_render import new_attributes
from co3d_toybus import (
    OUTPUT as TRANSFER, ROOT, SIZE, configure_local_dependencies, masked_scores, open_parts,
    read_member, select_frames, verify_scene, write_json,
)
from final_validation import environment, file_record, sha256
from final_validation_gpu import checked_stage
from final_validation_report import pixels, write_table
from guided_densification import (
    END, FIELDS, FORK, ForkControl, append_gaussians, load_common, run_upstream, tensors_from_capture,
)
from midpoint_opacity_pilot import OpacityControl

RUNS = ROOT / "runs"
PRIOR = RUNS / "co3dv2_toybus_shape_prior_cpu_20261124"
FOLLOWUP = RUNS / "co3dv2_toybus_followup_123/E1_gpu"
SWEEP = RUNS / "co3dv2_toybus_view_sweep"
ARMS = ("A1", "A2", "A3", "A4")
CONTRASTS = {"geometry": ("A2", "A1"), "color": ("A3", "A2"),
             "protection": ("A4", "A3"), "total": ("A4", "A1")}
METRICS = ("PSNR_fg", "SSIM_fg", "LPIPS_fg_crop")
PROTECTION_END = 800
MIN_GAP = .015
RGB_FIELDS = ("red", "green", "blue")
ARCHIVE_REPORTS = (
    SWEEP / "REPORT.md", SWEEP / "REPRODUCE.md", FOLLOWUP.parent / "REPORT.md",
    FOLLOWUP.parent / "E1_score_audit/REPORT.md",
)
VENDOR = ROOT / "vendor/gaussian-splatting"
CODE_PATHS = tuple(Path(__file__).resolve().with_name(name + ".py") for name in (
    "co3d_shape_prior_pilot", "co3d_shape_prior_render", "co3d_shape_prior_score", "co3d_score_continue",
    "co3d_toybus_view_training", "co3d_toybus_view_sweep", "co3d_toybus", "guided_densification",
    "midpoint_opacity_pilot", "final_validation", "final_validation_gpu", "final_validation_report",
)) + tuple(VENDOR / path for path in (
    "scene/gaussian_model.py", "scene/dataset_readers.py", "scene/__init__.py", "train.py",
    "arguments/__init__.py", "utils/sh_utils.py", "gaussian_renderer/__init__.py",
))


def read_json(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_checked(record):
    path = ROOT / record["path"]
    require(sha256(path) == record["sha256"], f"File changed: {path}")
    return path


def schedule(options):
    density = [i for i in range(FORK + 1, END + 1)
               if options["densify_from_iter"] < i < options["densify_until_iter"]
               and i % options["densification_interval"] == 0]
    resets = [i for i in range(FORK + 1, min(END + 1, options["densify_until_iter"]))
              if i % options["opacity_reset_interval"] == 0]
    return {"density": density, "periodic_resets": resets, "opacity_threshold": .005,
            "size_pruning": [i for i in density if i > options["opacity_reset_interval"]]}


def checkpoint_audit(np, torch, state, train, extent):
    values = state["gaussian"]
    tensors = tensors_from_capture(values)
    n = len(tensors["xyz"])
    shapes = {"xyz": (n, 3), "f_dc": (n, 1, 3), "f_rest": (n, 15, 3),
              "scaling": (n, 3), "rotation": (n, 4), "opacity": (n, 1)}

    def tensor(t, shape):
        require(tuple(t.shape) == shape and t.dtype == torch.float32 and torch.isfinite(t).all(),
                f"Invalid checkpoint tensor, expected float32 {shape}, got {t.shape} {t.dtype}")

    def optimizer(opt, keys, *, inactive=False):
        groups = opt["param_groups"]
        require(len(groups) == len(keys), "Incorrect Adam group count")
        result = {}
        for group, key in zip(groups, keys, strict=True):
            require(group.get("name", key) == key and len(group["params"]) == 1
                    and np.isfinite(group["lr"]), f"Invalid Adam group {key}")
            entry = opt["state"].get(group["params"][0])
            if entry is None and inactive:
                result[key] = {"step": 0, "lr": group["lr"], "shape": list(keys[key]), "moments": "absent"}
                continue
            require(entry is not None, f"Missing Adam state for {key}")
            tensor(entry["exp_avg"], keys[key])
            tensor(entry["exp_avg_sq"], keys[key])
            require(0 < entry["step"].item() <= FORK, f"Invalid Adam step for {key}")
            result[key] = {"step": entry["step"].item(), "lr": group["lr"], "shape": list(keys[key])}
        return result

    require(state["iteration"] == FORK and values[0] == 0 and n > 0, "Wrong fork or SH degree")
    require(np.isclose(values[-1], extent, rtol=1e-7), "Checkpoint scene extent differs")
    for key, shape in shapes.items():
        tensor(tensors[key], shape)
    for t, shape in zip(values[7:10], ((n,), (n, 1), (n, 1)), strict=True):
        tensor(t, shape)
    order = train.copy()
    random.Random(0).shuffle(order)
    require(state["camera_order"] == order
            and state["exposure_mapping"] == {key: i for i, key in enumerate(order)},
            "Archived shuffled camera order or exposure mapping differs")
    require(state["camera_queue"] == [] and state["camera_indices"] == [],
            "Expected the 600th step to finish a full six-camera cycle")
    tensor(state["exposure"], (len(train), 3, 4))
    gaussian_adam = optimizer(values[10], {k: shapes[k] for k in FIELDS})
    exposure_adam = optimizer(state["exposure_optimizer"], {"exposure": (len(train), 3, 4)}, inactive=True)
    expected_exposure = torch.eye(3, 4).expand_as(state["exposure"])
    require(torch.equal(state["exposure"], expected_exposure) and not state["exposure_optimizer"]["state"],
            "Expected identity exposures and an inactive exposure optimizer (train_test_exp=False)")
    camera_rng = random.Random()
    camera_rng.setstate(state["python_rng"])
    queue = []
    continuation = []
    for _ in range(END - FORK):
        if not queue:
            queue = order.copy()
        continuation.append(queue.pop(camera_rng.randint(0, len(queue) - 1)))
    kind, numbers, *tail = state["numpy_rng"]
    np.random.RandomState().set_state((kind, np.asarray(numbers, dtype=np.uint32), *tail))
    torch.Generator(device="cpu").set_state(state["torch_rng"])
    cuda_rng = state["cuda_rng"]
    require(cuda_rng is not None and cuda_rng.ndim == 1 and cuda_rng.dtype == torch.uint8
            and bool(cuda_rng.any()), "CUDA RNG payload missing")
    return {"gaussian_shapes": shapes, "gaussian_adam": gaussian_adam, "exposure_adam": exposure_adam,
            "camera_order": order, "camera_queue": state["camera_queue"],
            "camera_indices": state["camera_indices"], "python_numpy_torch_rng_parse": "passed",
            "cuda_rng_bytes": len(cuda_rng), "scene_extent": extent, "continuation_order": continuation}


def camera_inputs(np, scene, views):
    from ncsn.geometry import PinholeCamera
    from scene.colmap_loader import read_extrinsics_text, read_intrinsics_text

    sparse = scene / "sparse/0"
    intr = read_intrinsics_text(sparse / "cameras.txt")
    poses = {p.name: p for p in read_extrinsics_text(sparse / "images.txt").values()}
    return {v: PinholeCamera.from_colmap(intr[poses[v].camera_id], poses[v], SIZE) for v in views}


def old_reference_indices(np, xyz, data, names, cameras):
    """Apply the legacy finite/foreground/voxel pipeline while retaining raw PLY row IDs."""
    rng = np.random.default_rng(130)
    finite = np.flatnonzero(np.isfinite(xyz).all(axis=1))
    rows = finite[rng.choice(len(finite), min(48_000, len(finite)), replace=False)]
    pool = xyz[rows]
    names = select_frames(names, 12)
    votes, seen = np.zeros(len(rows), dtype=np.int16), np.zeros(len(rows), dtype=np.int16)
    for name in names:
        mask = load_mask(data / "masks" / name)
        uv, _, valid = cameras[name].project(pool)
        u, v = np.floor(uv[valid]).astype(int).T
        seen[valid] += 1
        votes[valid] += mask[v, u]
    rows = rows[(seen >= 2) & (votes >= .90 * seen)]
    require(len(rows) >= 1024, f"Foreground reference too small: {len(rows)}")
    kept = xyz[rows]
    scale = np.linalg.norm(np.quantile(kept, .95, axis=0) - np.quantile(kept, .05, axis=0))
    require(np.isfinite(scale) and scale > 0, "Degenerate reference scale")
    _, ids = np.unique(np.floor(kept / (scale / 160)).astype(np.int64), axis=0, return_index=True)
    if len(ids) > REFERENCE_POINTS:
        ids = rng.choice(ids, REFERENCE_POINTS, replace=False)
    return rows[ids], names


def direct_colors(np, vertices):
    names = vertices.dtype.names
    columns = {key: {"dtype": str(vertices[key].dtype),
                     "range": [float(vertices[key].min()), float(vertices[key].max())]}
               for key in RGB_FIELDS if key in names}
    rgb = np.full((len(vertices), 3), np.nan, dtype=np.float32)
    valid = np.zeros(len(vertices), dtype=bool)
    if len(columns) == 3 and all(vertices[key].dtype == np.dtype("uint8") for key in RGB_FIELDS):
        colors = np.column_stack([vertices[key] for key in RGB_FIELDS])
        # A globally constant triplet provides no evidence of per-vertex appearance.
        if np.any(colors != colors[0]):
            rgb[:] = colors.astype(np.float32) / 255
            valid[:] = True
    return rgb, valid, columns


def estimate_colors(np, points, surface, data, cameras, scale):
    from scipy.ndimage import binary_erosion

    samples = np.full((len(cameras), len(points), 3), np.nan, dtype=np.float32)
    for i, (name, camera) in enumerate(cameras.items()):
        image = pixels(np, data / "images_4" / name)
        mask = load_mask(data / "masks" / name)
        require(image.shape == (camera.height, camera.width, 3) and mask.shape == image.shape[:2],
                f"Invalid projection raster size: {name}")
        uv, depth, valid = camera.project(points)
        u, v = np.floor(uv[valid]).astype(int).T
        front = depth_buffer(np, camera, surface, radius=2)[v, u]
        good = binary_erosion(mask, iterations=2)[v, u] & (np.abs(depth[valid] - front) <= .01 * scale)
        samples[i, np.flatnonzero(valid)[good]] = image[v[good], u[good]] / 255
    counts = np.isfinite(samples[..., 0]).sum(axis=0).astype(np.uint16)
    rgb = np.full((len(points), 3), np.nan, dtype=np.float32)
    uncertainty = np.full(len(points), np.nan, dtype=np.float32)
    observed = counts > 0
    if observed.any():
        values = samples[:, observed]
        med = np.nanmedian(values, axis=0)
        residual = np.sqrt(np.mean((values - med) ** 2, axis=-1))
        uncertainty[observed] = np.nanquantile(residual, .75, axis=0)
        rgb[observed] = med
    valid = (counts >= 3) & (uncertainty <= .12)
    rgb[~valid] = np.nan
    return rgb, valid, counts, uncertainty


def validate_reference(np, ref):
    n = len(ref["xyz"])
    valid = ref["valid_color"]
    fields = {"xyz": ((n, 3), "float32"), "rgb": ((n, 3), "float32"),
              "valid_color": ((n,), "bool"), "color_observation_count": ((n,), "uint16"),
              "color_uncertainty": ((n,), "float32"), "visible": ((n,), "bool"),
              "unseen": ((n,), "bool"), "ambiguous": ((n,), "bool")}
    for key, (shape, dtype) in fields.items():
        require(ref[key].shape == shape and ref[key].dtype == np.dtype(dtype),
                f"Invalid reference {key} shape/dtype")
    require(np.isfinite(ref["xyz"]).all() and np.isfinite(ref["rgb"][valid]).all()
            and np.isnan(ref["rgb"][~valid]).all()
            and ((ref["rgb"][valid] >= 0) & (ref["rgb"][valid] <= 1)).all()
            and np.isfinite(ref["color_uncertainty"][ref["color_observation_count"] > 0]).all()
            and np.isnan(ref["color_uncertainty"][ref["color_observation_count"] == 0]).all()
            and (ref["visible"].astype(int) + ref["unseen"] + ref["ambiguous"] == 1).all(),
            "Invalid reference values or visibility partition")
    require(np.unique(ref["ply_row"]).size == n, "Repeated raw PLY rows")


def export_reference(np, folder, ref, candidate):
    from PIL import Image, ImageDraw
    from plyfile import PlyData, PlyElement

    valid = ref["valid_color"]
    vertices = np.empty(int(valid.sum()), dtype=[(k, "f4") for k in "xyz"] +
                        [(k, "u1") for k in RGB_FIELDS])
    for k, values in zip("xyz", ref["xyz"][valid].T, strict=True):
        vertices[k] = values
    for k, values in zip(RGB_FIELDS, np.rint(ref["rgb"][valid] * 255).astype("u1").T, strict=True):
        vertices[k] = values
    PlyData([PlyElement.describe(vertices, "vertex")]).write(folder / "reference_xyzrgb.ply")
    image = Image.new("RGB", (900, 320), "#202020")
    draw = ImageDraw.Draw(image)
    for i, (a, b, z) in enumerate(((0, 1, 2), (0, 2, 1), (1, 2, 0))):
        xy = ref["xyz"][:, [a, b]]
        lo = xy.min(axis=0)
        zoom = 250 / max(xy.max(axis=0) - lo)
        coords = (xy - lo) * zoom
        coords[:, 1] = 265 - coords[:, 1]
        coords[:, 0] += 25 + i * 300
        draw.text((i * 300 + 25, 292), f"{'xyz'[a].upper()}{'xyz'[b].upper()}  |  candidate outline",
                  fill="white")
        for j in np.argsort(ref["xyz"][:, z]):
            x, y = coords[j]
            color = tuple(np.rint(ref["rgb"][j] * 255).astype(int)) if valid[j] else (100, 100, 100)
            draw.ellipse((x-1, y-1, x+1, y+1), fill=color)
        for x, y in coords[candidate]:
            draw.ellipse((x-3, y-3, x+3, y+3), outline="#ffffff")
    image.save(folder / "reference_preview.png")


def choose_candidates(np, ref, observed, parents, cameras, masks, scale, audit):
    from scipy.ndimage import maximum_filter
    from scipy.spatial import cKDTree

    xyz = ref["xyz"]
    # Reject foreground contradictions only for projections with local front-surface evidence.
    # An occluded point or one outside the input frusta is not rejected for a lack of support.
    conflict = np.zeros(len(xyz), dtype=bool)
    for camera, mask in zip(cameras, masks, strict=True):
        uv, depth, inside = camera.project(xyz)
        u, v = np.floor(uv[inside]).astype(int).T
        front = depth_buffer(np, camera, xyz, radius=2)[v, u]
        near_front = np.abs(depth[inside] - front) <= .02 * scale
        conflict[inside] |= near_front & ~maximum_filter(mask, size=5)[v, u]
    sfm_dist = cKDTree(observed).query(xyz)[0] / scale
    parent_dist = cKDTree(parents).query(xyz)[0] / scale
    gap = np.minimum(sfm_dist, parent_dist)
    eligible = ref["valid_color"] & ~conflict & (gap >= MIN_GAP)
    legacy = geometric_support(np, xyz, observed, cameras, masks, scale)
    audit.update(eligible=int(eligible.sum()), background_conflicts=int(conflict.sum()),
                 too_close_to_sfm_or_checkpoint=int((gap < MIN_GAP).sum()),
                 unseen_eligible=int((eligible & ref["unseen"]).sum()),
                 legacy_rejected_among_eligible_unseen=int((eligible & ref["unseen"] & ~legacy).sum()))
    pool = np.random.default_rng(0).permutation(np.flatnonzero(eligible))
    distance = gap[pool].copy()
    selected = []
    while len(selected) < COUNT and len(pool) and distance.max() >= MIN_GAP:
        row = pool[distance.argmax()]
        selected.append(row)
        distance = np.minimum(distance, np.linalg.norm(xyz[pool] - xyz[row], axis=1) / scale)
        distance[pool == row] = -1
    audit["selected"] = len(selected)
    require(len(selected) == COUNT, f"Only {len(selected)} separated candidates from {len(pool)} eligible rows")
    ids = np.array(selected, dtype=np.int64)
    chosen = xyz[ids]
    min_pair = cKDTree(chosen).query(chosen, k=2)[0][:, 1].min() / scale
    require(chosen.shape == (COUNT, 3) and np.unique(chosen, axis=0).shape == chosen.shape
            and min_pair >= MIN_GAP - 1e-7, "Invalid candidate budget or spacing")
    audit.update({k: int(ref[k][ids].sum()) for k in ("visible", "unseen", "ambiguous")})
    audit.update(min_pair_normalized=float(min_pair), min_sfm_distance_normalized=float(sfm_dist[ids].min()),
                 min_checkpoint_distance_normalized=float(parent_dist[ids].min()))
    return ids


def candidate_attributes(np, state, scale, candidates):
    from utils.sh_utils import RGB2SH, SH2RGB

    median = dict(new_attributes(np, tensors_from_capture(state["gaussian"]), scale), xyz=candidates["xyz"])
    colored = dict(median, f_dc=RGB2SH(candidates["rgb"])[:, None, :])
    protected = {k: v.copy() for k, v in colored.items()}
    require(all(a.dtype == np.float32 and np.isfinite(a).all() for a in colored.values()),
            "Non-finite insertion attributes")
    require(median["f_dc"].shape == colored["f_dc"].shape == (COUNT, 1, 3), "Incorrect SH layout")
    require(not np.array_equal(median["f_dc"], colored["f_dc"]), "Color arms have identical RGB")
    for key in median:
        np.testing.assert_array_equal(colored[key], protected[key])
        if key != "f_dc":
            np.testing.assert_array_equal(median[key], colored[key])
    np.testing.assert_allclose(SH2RGB(colored["f_dc"][:, 0]), candidates["rgb"], atol=6e-8, rtol=0)
    np.testing.assert_allclose(np.exp(colored["scaling"]) / scale, .04, rtol=2e-6)
    np.testing.assert_allclose(1 / (1 + np.exp(-colored["opacity"])), .05, rtol=2e-6)
    np.testing.assert_array_equal(colored["rotation"], np.tile([1, 0, 0, 0], (COUNT, 1)))
    require(not np.any(colored["f_rest"]), "Nonzero higher-order SH")
    return dict(zip(ARMS, (None, median, colored, protected), strict=True))


def verify_cpu_append(torch, state, arrays):
    from scene import GaussianModel

    model = GaussianModel(3)
    captured = state["gaussian"]
    old = tensors_from_capture(captured)
    for key, attr in FIELDS.items():
        setattr(model, attr, torch.nn.Parameter(old[key].detach().clone()))
    model.max_radii2D, model.xyz_gradient_accum, model.denom = (t.clone() for t in captured[7:10])
    model.optimizer = torch.optim.Adam([{"params": [getattr(model, attr)], "name": key}
                                         for key, attr in FIELDS.items()])
    model.optimizer.load_state_dict(captured[10])
    before, after = append_gaussians(torch, model, arrays)
    require(after - before == COUNT, "Append did not add exactly 128 rows")
    for group in model.optimizer.param_groups:
        key = group["name"]
        p = group["params"][0]
        require(p is getattr(model, FIELDS[key]) and torch.equal(p[:before], old[key])
                and torch.equal(p[before:], torch.from_numpy(arrays[key])), f"Append changed {key} rows")
        for moment in ("exp_avg", "exp_avg_sq"):
            archived_group = next(g for g in captured[10]["param_groups"] if g["name"] == key)
            old_moment = captured[10]["state"][archived_group["params"][0]][moment]
            new_moment = model.optimizer.state[p][moment]
            require(torch.equal(new_moment[:before], old_moment) and not new_moment[before:].any(),
                    f"Append changed {key} Adam state")


class Lineage:
    """Keep a candidate ID and generation aligned with the model's current row order."""

    def __init__(self, torch, xyz, first):
        self.torch = torch
        self.origin = torch.arange(len(xyz), device=xyz.device) - first
        self.origin.clamp_(min=-1)
        self.generation = torch.zeros_like(self.origin)

    def groups(self, mask):
        original = mask & (self.origin >= 0) & (self.generation == 0)
        descendant = mask & (self.origin >= 0) & (self.generation > 0)
        return {"normal": int((mask & (self.origin < 0)).sum()), "original": int(original.sum()),
                "descendant": int(descendant.sum())}

    def extend(self, mask, copies):
        torch = self.torch
        self.origin = torch.cat((self.origin, self.origin[mask].repeat(copies)))
        self.generation = torch.cat((self.generation, (self.generation[mask] + 1).repeat(copies)))

    def remove(self, mask):
        self.origin = self.origin[~mask]
        self.generation = self.generation[~mask]


def protection_mask(lineage, low_opacity, size, enabled):
    protected = low_opacity & ~size & (lineage.origin >= 0) & enabled
    return (low_opacity | size) & ~protected, protected


@contextmanager
def track_density(model_class, control):
    """Observe native clone and split, and filter only the final opacity prune."""
    clone = model_class.densify_and_clone
    split = model_class.densify_and_split
    prune = model_class.prune_points
    density = model_class.densify_and_prune
    reset = model_class.reset_opacity

    def event(kind, mask, copies=1):
        groups = control.lineage.groups(mask)
        control.events.append({"iteration": control.iteration, "event": kind,
                               **{key: value * copies for key, value in groups.items()}})

    splitting = None
    pruning = None

    def tracked_clone(model, grads, threshold, extent):
        if pruning is None:
            return clone(model, grads, threshold, extent)
        torch = control.torch
        mask = ((torch.norm(grads, dim=-1) >= threshold)
                & (model.get_scaling.max(dim=1).values <= model.percent_dense * extent))
        before = len(model.get_xyz)
        result = clone(model, grads, threshold, extent)
        require(len(model.get_xyz) == before + int(mask.sum()), "Native clone selection changed")
        event("clone_children", mask)
        control.lineage.extend(mask, 1)
        return result

    def tracked_split(model, grads, threshold, extent, N=2):
        nonlocal splitting
        if pruning is None:
            return split(model, grads, threshold, extent, N)
        splitting = (len(model.get_xyz), N)
        try:
            return split(model, grads, threshold, extent, N)
        finally:
            splitting = None

    def tracked_prune(model, native_mask):
        if pruning is None:
            return prune(model, native_mask)
        rows = control.lineage
        native_mask = native_mask.reshape(-1)
        if splitting is not None:
            before, copies = splitting
            selected = native_mask[:before]
            require(not native_mask[before:].any() and len(native_mask) == before + int(selected.sum()) * copies,
                    "Native split parent/child order changed")
            event("split_parent_replacement", selected)
            event("split_children", selected, copies)
            rows.extend(selected, copies)
            mask = native_mask
        else:
            min_opacity, extent, max_size = pruning
            low_opacity = model.get_opacity.reshape(-1) < min_opacity
            size = control.torch.zeros_like(low_opacity)
            if max_size:
                size = (model.max_radii2D > max_size) | (model.get_scaling.max(dim=1).values > .1 * extent)
            require(control.torch.equal(native_mask, low_opacity | size), "Native final prune predicate changed")
            enabled = control.arm == "A4" and FORK < control.iteration <= PROTECTION_END
            mask, protected = protection_mask(rows, low_opacity, size, enabled)
            event("opacity_pruned_without_size", low_opacity & ~size & mask)
            event("size_pruned_including_overlap", size & mask)
            event("opacity_and_size_overlap", low_opacity & size & mask)
            event("opacity_protected", protected)
        prune(model, mask)
        rows.remove(mask)
        require(len(model.get_xyz) == len(rows.origin), "Gaussian lineage misaligned after prune")

    def tracked_density(model, max_grad, min_opacity, extent, max_screen_size, radii):
        nonlocal pruning
        pruning = (min_opacity, extent, max_screen_size)
        try:
            return density(model, max_grad, min_opacity, extent, max_screen_size, radii)
        finally:
            pruning = None

    def tracked_reset(model):
        control.resets.append(control.iteration)
        return reset(model)

    with patch.multiple(model_class, densify_and_clone=tracked_clone, densify_and_split=tracked_split,
                        prune_points=tracked_prune, densify_and_prune=tracked_density,
                        reset_opacity=tracked_reset):
        yield


def tracking_test(torch):
    from types import SimpleNamespace

    class Fixture:
        percent_dense = .01

        def __init__(self):
            self.get_xyz = torch.arange(12).reshape(4, 3).float()
            self.get_scaling = torch.tensor([[.005], [.005], [.05], [.3]])
            self.get_opacity = torch.zeros((4, 1))
            self.max_radii2D = torch.zeros(4)

        def append(self, rows):
            for name in ("get_xyz", "get_scaling", "get_opacity", "max_radii2D"):
                t = getattr(self, name)
                setattr(self, name, torch.cat((t, t[rows])))

        def densify_and_clone(self, grads, threshold, extent):
            self.append([1])

        def densify_and_split(self, grads, threshold, extent, N=2):
            self.append([2, 2])
            self.prune_points(torch.arange(7) == 2)

        def prune_points(self, mask):
            for name in ("get_xyz", "get_scaling", "get_opacity", "max_radii2D"):
                setattr(self, name, getattr(self, name)[~mask])

        def densify_and_prune(self, max_grad, min_opacity, extent, max_screen_size, radii):
            self.densify_and_clone(torch.tensor([[0.], [1.], [1.], [0.]]), max_grad, extent)
            self.densify_and_split(None, max_grad, extent)
            self.prune_points((self.get_opacity[:, 0] < min_opacity) | (self.get_scaling[:, 0] > .1))

        def reset_opacity(self):
            pass

    for arm, iteration in (("A4", 601), ("A4", 800), ("A4", 801), ("A3", 700)):
        model = Fixture()
        control = SimpleNamespace(torch=torch, lineage=Lineage(torch, model.get_xyz, 1),
                                  events=[], resets=[], arm=arm, iteration=iteration)
        with track_density(Fixture, control):
            model.densify_and_prune(.5, .005, 1., 20, None)
        if arm == "A4" and iteration <= 800:
            assert control.lineage.origin.tolist() == [0, 0, 1, 1]
            assert control.lineage.generation.tolist() == [0, 1, 1, 1]
            assert model.get_xyz[:, 0].tolist() == [3, 3, 6, 6]
        else:
            assert len(control.lineage.origin) == 0
        events = {e["event"]: e for e in control.events}
        assert events["split_parent_replacement"]["original"] == 1
        assert events["size_pruned_including_overlap"]["original"] == 1
        assert events["opacity_pruned_without_size"]["normal"] == 1


def prepare(np, torch, output, reader):
    from arguments import OptimizationParams
    from plyfile import PlyData

    parser = ArgumentParser()
    params = OptimizationParams(parser)
    defaults = vars(params.extract(parser.parse_args([])))
    options = {**defaults, "iterations": END}
    archives = (PRIOR / "config.json", FOLLOWUP / "config.json", SWEEP / "render_1200/config.json",
                TRANSFER / "config.json")
    protected_files = [file_record(p) for p in (*archives, *ARCHIVE_REPORTS, *CODE_PATHS)]
    prior, followup, sweep, transfer = map(read_json, archives)
    objects = {k: v for k, v in prior["validation"].items() if v["status"] == "selected"}
    split = transfer["objects"]
    require(len(objects) == 3 and set(objects) == set(followup["objects"]) == set(sweep["objects"])
            and set(objects) <= {item["instance"] for item in split["validation"]}
            and not set(objects) & {item["instance"] for label in ("test", "train") for item in split[label]},
            "Unexpected development or reserved test split")
    tracking_test(torch)
    print("Synthetic clone, split, native prune, size precedence and protection boundary: passed")
    data_audit, candidate_audit, settings = {}, {}, {"seed": 0, "fork": FORK, "end": END, "count": COUNT,
        "opacity": .05, "normalized_scale": .04, "rotation": [1, 0, 0, 0], "higher_sh": 0,
        "minimum_normalized_gap": MIN_GAP, "protection": [FORK + 1, PROTECTION_END],
        "optimization": options, "schedule": schedule(options), "arms": list(ARMS),
        "objects": {}, "archive_manifests": [file_record(p) for p in (*archives, *ARCHIVE_REPORTS)],
        "code": [file_record(p) for p in CODE_PATHS]}
    with ExitStack() as stack:
        members = open_parts(stack)
        sequences = {row["sequence_name"]: row["point_cloud"]["path"] for row in json.loads(
            gzip.decompress(read_member(members, "toybus/sequence_annotations.jgz"))) if row["sequence_name"] in objects}
        for name, prior_record in objects.items():
            folder = output / name
            folder.mkdir()
            saved = followup["objects"][name]
            scene = FOLLOWUP / name / "scene"
            data = TRANSFER / "objects" / name / "data"
            train, test = sorted(prior_record["input"]), prior_record["heldout"]
            for manifest in (saved, sweep["objects"][name]):
                require(manifest["train"] == train and manifest["test"] == test, f"Camera split differs for {name}")
            require(len(set(train)) == len(train) == 6 and len(set(test)) == len(test) == 58
                    and not set(train) & set(test), f"Invalid split for {name}")
            scale = prior_record["frame"]["scale_world"]
            require(scale == saved["frame_scale"] == sweep["objects"][name]["frame_scale"], "Frame scale differs")
            observed = PRIOR / name / "observed.npz"
            with np.load(observed) as cloud:
                extent = verify_scene(np, reader, scene, train, test, cloud["xyz"], cloud["rgb"])
                xyz_sfm = cloud["xyz"]
            archived = sweep["objects"][name]["archived_fork"]
            checkpoint = read_checked(archived["checkpoint"])
            attempt = ROOT / read_json(FOLLOWUP / name / "completed.json")["attempt"]
            require(checkpoint == attempt / "common.pth" and read_checked(archived["metrics"]) == attempt / "metrics.json",
                    "Archived run pointer, object and checkpoint differ")
            history = read_json(attempt / "metrics.json")
            require(history["common_checkpoint"] == archived["checkpoint"] and history["identical_camera_order"]
                    and list(history["phases"]["A"]["per_view"]) == test
                    and [e["iteration"] for e in history["phases"]["A"]["density"]] == settings["schedule"]["density"],
                    "Archived hash, camera split or native densification schedule differs")
            state = load_common(torch, checkpoint, "cpu")
            check = checkpoint_audit(np, torch, state, train, extent)
            protected_files.extend((archived["checkpoint"], archived["metrics"]))

            views = sorted(train + test)
            cameras = camera_inputs(np, scene, views)
            vertices = PlyData.read(BytesIO(read_member(members, sequences[name])))["vertex"].data
            raw = np.column_stack([vertices[k] for k in "xyz"])
            rows, filter_views = old_reference_indices(np, raw, data, views, cameras)
            ref_xyz = raw[rows].astype(np.float32)
            input_cameras = [cameras[v] for v in train]
            visible, unseen, ambiguous = reference_visibility(np, ref_xyz, input_cameras, scale)
            with np.load(PRIOR / name / "evaluation_reference.npz") as old:
                np.testing.assert_array_equal(ref_xyz, old["xyz"])
                for key, array in zip(("visible", "unseen", "ambiguous"), (visible, unseen, ambiguous), strict=True):
                    np.testing.assert_array_equal(array, old[key])
            colors, valid, column_audit = direct_colors(np, vertices)
            raw_valid = int(valid.sum())
            rgb, valid = colors[rows], valid[rows]
            direct = valid.copy()
            counts, uncertainty = np.zeros(len(rows), dtype=np.uint16), np.full(len(rows), np.nan, dtype=np.float32)
            projected_views = []
            if not valid.all():
                missing = ~valid
                rgb[missing], valid[missing], counts[missing], uncertainty[missing] = estimate_colors(
                    np, ref_xyz[missing], ref_xyz, data, cameras, scale)
                projected_views = views
            ref = dict(xyz=ref_xyz, rgb=rgb, valid_color=valid, color_observation_count=counts,
                       color_uncertainty=uncertainty, visible=visible, unseen=unseen, ambiguous=ambiguous,
                       ply_row=rows, direct_ply_color=direct)
            validate_reference(np, ref)
            np.testing.assert_array_equal(ref["xyz"], raw[rows])
            np.testing.assert_array_equal(ref["rgb"][direct], colors[rows[direct]])
            ref_path = folder / "reference_xyzrgb.npz"
            np.savez_compressed(ref_path, **ref)
            entry = {"ply": sequences[name], "ply_vertices": len(vertices),
                     "ply_nonfinite_xyz": int((~np.isfinite(raw).all(axis=1)).sum()), "ply_color_columns": column_audit,
                     "ply_direct_valid": raw_valid, "ply_direct_valid_fraction": raw_valid / len(vertices),
                     "reference_rows": len(rows), "reference_valid_color": int(valid.sum()),
                     "direct_ply_rows": int(direct.sum()), "projected_views": projected_views,
                     "ply_color_source_views": "not recorded in vertex properties",
                     "foreground_filter_views": filter_views, "heldout_used_for_filter": sorted(set(filter_views) & set(test)),
                     "heldout_used_for_rgb_projection": sorted(set(projected_views) & set(test)),
                     "heldout_overlap_of_original_photogrammetry": "unknown",
                     "coordinate_and_visibility_match_to_archived_reference": True,
                     "checkpoint": check, "reference": file_record(ref_path),
                     "arrays": {k: {"shape": list(v.shape), "dtype": str(v.dtype),
                                    "finite": bool(np.isfinite(v).all())} for k, v in ref.items()}}
            data_audit[name] = entry
            write_json(output / "data_audit.json", data_audit)
            candidate_audit[name] = {}
            try:
                ids = choose_candidates(np, ref, xyz_sfm, state["gaussian"][1].detach().numpy(), input_cameras,
                                        [load_mask(data / "masks" / v) for v in train], scale, candidate_audit[name])
            finally:
                write_json(output / "candidate_audit.json", candidate_audit)
            candidate = {"xyz": ref_xyz[ids], "rgb": rgb[ids], "reference_row": ids, "ply_row": rows[ids]}
            candidate_path = folder / "oracle_candidates_seed0.npz"
            np.savez_compressed(candidate_path, **candidate)
            with np.load(candidate_path) as reloaded:
                for key in candidate:
                    np.testing.assert_array_equal(reloaded[key], candidate[key])
                np.testing.assert_array_equal(reloaded["xyz"], raw[reloaded["ply_row"]])
                np.testing.assert_array_equal(reloaded["rgb"], ref["rgb"][reloaded["reference_row"]])
                attrs = candidate_attributes(np, state, scale, reloaded)
                for arm in ARMS[1:]:
                    verify_cpu_append(torch, state, attrs[arm])
            export_reference(np, folder, ref, ids)
            files = [*sorted((scene / "sparse/0").glob("*")), observed]
            for v in views:
                image = scene / "images_4" / v
                mask = data / "masks" / v
                require(pixels(np, image).shape == (SIZE[1], SIZE[0], 3)
                        and load_mask(mask).shape == (SIZE[1], SIZE[0]) and load_mask(mask).any(),
                        f"Invalid RGB or mask for {name}/{v}")
                files.extend((image, mask))
            settings["objects"][name] = {"scene": str(scene.relative_to(ROOT)), "train": train, "test": test,
                "continuation_order": check["continuation_order"],
                "scale": scale, "checkpoint": archived["checkpoint"], "archived_metrics": archived["metrics"],
                "candidates": file_record(candidate_path), "files": [file_record(p) for p in files if p.is_file()]}
            print(f"{name}: {len(rows)} reference rows, {int(valid.sum())} valid colors, "
                  f'{COUNT} candidates ({candidate_audit[name]["unseen"]} unseen), {len(xyz_sfm)} input SfM points')
    settings["runner"] = file_record(Path(__file__).resolve())
    for record in protected_files:
        read_checked(record)
    print(f"Existing source, report, manifest and checkpoint hashes unchanged: {len(protected_files)} files")
    write_json(output / "config.json", settings)
    write_json(output / "cpu_audit.json", {"status": "passed", "objects": list(objects),
               "tracking": "passed", "sh_round_trip_and_arm_attribute_equality": "passed",
               "cpu_append_adam_rows": "passed", "existing_hashes_unchanged": len(protected_files),
               "gpu_executed": False})


def lpips_model(torch):
    """Use the vendored VGG LPIPS when both official weights are already cached."""
    from importlib.util import find_spec

    if find_spec("lpipsPyTorch") is None:
        return None, {"status": "unmeasured", "reason": "vendored LPIPS dependency unavailable"}
    cache = Path(torch.hub.get_dir()) / "checkpoints"
    weights = [cache / name for name in ("vgg16-397923af.pth", "vgg.pth")]
    missing = [p.name for p in weights if not p.is_file()]
    if missing:
        return None, {"status": "unmeasured", "reason": "official cached weights unavailable", "missing": missing}
    from lpipsPyTorch.modules.lpips import LPIPS

    model = LPIPS(net_type="vgg", version="0.1").eval().cuda()
    return model, {"status": "measured", "method": "VGG v0.1, black-masked foreground crop, [-1,1]",
                   "weights": {p.name: sha256(p) for p in weights}}


def load_eval_views(np, name, record):
    scene = ROOT / record["scene"]
    data = TRANSFER / "objects" / name / "data"
    return {v: (pixels(np, scene / "images_4" / v), load_mask(data / "masks" / v)) for v in record["test"]}


def score_view(np, torch, prediction, truth, mask, perceptual):
    psnr, ssim = masked_scores(np, prediction, truth, mask)
    value = None
    if perceptual is not None:
        ys, xs = np.where(mask)
        bounds = np.s_[ys.min():ys.max()+1, xs.min():xs.max()+1]
        foreground = mask[bounds][..., None]

        def crop(image):
            part = np.where(foreground, image[bounds], 0)
            h, w = part.shape[:2]
            part = np.pad(part, ((0, max(0, 32-h)), (0, max(0, 32-w)), (0, 0)))
            return torch.from_numpy(part).permute(2, 0, 1).unsqueeze(0).cuda().float() / 127.5 - 1

        value = perceptual(crop(prediction), crop(truth)).item()
        require(np.isfinite(value), "Nonfinite LPIPS")
    return dict(zip(METRICS, (psnr, ssim, value), strict=True))


class OracleControl(OpacityControl):
    def __init__(self, np, torch, checkpoint, device, state, candidates, native, arm, folder, targets, perceptual, cfg):
        super().__init__(np, torch, checkpoint, device, state, candidates, native)
        self.arm, self.folder, self.targets, self.perceptual, self.cfg = arm, folder, targets, perceptual, cfg
        self.events, self.resets, self.survival, self.per_view = [], [], [], []
        self.iteration = FORK
        self.started = None

    def start(self, scene, model, options):
        result = ForkControl.start(self, scene, model, options)
        require(vars(options) == self.cfg["optimization"], "Training optimizer options differ from preflight")
        self.lineage = Lineage(self.torch, model.get_xyz, self.counts[0])
        extras = 0 if self.candidates is None else COUNT
        require(self.counts[1] - self.counts[0] == extras, "Wrong number of inserted Gaussians")
        if extras:
            for key, attr in FIELDS.items():
                self.np.testing.assert_array_equal(getattr(model, attr)[-COUNT:].detach().cpu().numpy(),
                                                   self.candidates[key])
            self.initial_xyz = model.get_xyz.detach()[-COUNT:].clone()
        self.immediate = self.measure_training_views(scene, model, options)
        self.evaluate(scene, model, "immediate")
        self.snapshot(model, FORK)
        self.torch.cuda.synchronize()
        self.started = perf_counter()
        return result

    @contextmanager
    def density_rng(self, iteration):
        self.iteration = iteration
        with ForkControl.density_rng(self, iteration):
            yield

    def evaluate(self, scene, model, stage):
        from arguments import PipelineParams
        from torchvision.utils import save_image
        from train import SPARSE_ADAM_AVAILABLE, render

        parser = ArgumentParser()
        params = PipelineParams(parser)
        pipe = params.extract(parser.parse_args([]))
        cameras = {camera.image_name: camera for camera in scene.getTestCameras()}
        require(set(cameras) == set(self.targets) and len(cameras) == len(scene.getTestCameras()),
                "Runtime held-out camera split differs")
        output = self.folder / stage
        output.mkdir()
        with self.torch.no_grad():
            for name, (truth, mask) in self.targets.items():
                camera = cameras[name]
                expected = (camera.original_image[:3].permute(1, 2, 0) * 255).round().byte().cpu().numpy()
                self.np.testing.assert_array_equal(expected, truth)
                if len(model.get_xyz):
                    image = render(camera, model, pipe, model.get_xyz.new_zeros(3),
                                   separate_sh=SPARSE_ADAM_AVAILABLE)["render"]
                else:
                    image = self.torch.zeros_like(camera.original_image[:3])
                require(self.torch.isfinite(image).all(), f"Nonfinite render: {stage}/{name}")
                path = output / name
                save_image(image, path)
                prediction = pixels(self.np, path)
                self.per_view.append({"stage": stage, "view": name,
                    **score_view(self.np, self.torch, prediction, truth, mask, self.perceptual)})

    def snapshot(self, model, iteration):
        torch = self.torch
        lineage = self.lineage
        original = (lineage.origin >= 0) & (lineage.generation == 0)
        descendants = (lineage.origin >= 0) & (lineage.generation > 0)
        all_generated = original | descendants
        row = {"iteration": iteration, "total_gaussians": len(model.get_xyz),
               "original_survivors": int(original.sum()), "descendant_rows": int(descendants.sum()),
               "represented_candidate_lineages": int(lineage.origin[all_generated].unique().numel())}
        budget = self.counts[1] - self.counts[0]
        row["original_survival_fraction"] = row["original_survivors"] / budget if budget else None
        row["lineage_survival_fraction"] = row["represented_candidate_lineages"] / budget if budget else None
        opacity = model.get_opacity.detach().reshape(-1)
        for group, selector in (("original", original), ("descendant", descendants)):
            values = opacity[selector]
            quantiles = torch.quantile(values, opacity.new_tensor([0., .5, .9, 1.])).tolist() if len(values) else [None]*4
            for name, value in zip(("min", "median", "p90", "max"), quantiles, strict=True):
                row[f"{group}_opacity_{name}"] = value
        movement = None
        if budget:
            shift = model.get_xyz.detach()[all_generated] - self.initial_xyz[lineage.origin[all_generated]]
            movement = torch.linalg.vector_norm(shift, dim=1) / self.scale
        for group, selector in (("original", original), ("descendant", descendants)):
            values = movement[selector[all_generated]] if movement is not None else None
            row[f"{group}_displacement_normalized_median"] = (
                torch.quantile(values, .5).item() if values is not None and len(values) else None)
        self.survival.append(row)

    def after_step(self, iteration, scene, model, stack, indices):
        if iteration in self.cfg["schedule"]["density"]:
            self.snapshot(model, iteration)
        if iteration != END:
            return False
        self.torch.cuda.synchronize()
        self.training_seconds = perf_counter() - self.started
        # Upstream save occurs before final ADC. Save the same post-ADC model that is scored and tracked.
        model.save_ply(str(self.folder / "final_post_adc.ply"))
        self.evaluate(scene, model, "final")
        if self.candidates is not None:
            normal = self.lineage.origin < 0
            reduced = copy(model)
            for attribute in FIELDS.values():
                setattr(reduced, attribute, getattr(model, attribute).detach()[normal])
            self.evaluate(scene, reduced, "final_without_oracle_lineages")
        self.np.savez_compressed(self.folder / "final_lineage.npz",
                                origin=self.lineage.origin.cpu().numpy(),
                                generation=self.lineage.generation.cpu().numpy(),
                                xyz=model.get_xyz.detach().cpu().numpy(),
                                opacity=model.get_opacity.detach().cpu().numpy())
        return False


def contrast_values(left, right):
    return {metric: left[metric] - right[metric] if left[metric] is not None and right[metric] is not None else None
            for metric in METRICS}


def aggregates(rows):
    return {key: mean(r[key] for r in rows) if all(r[key] is not None for r in rows) else None for key in METRICS}


def compare_panels(output, targets):
    from PIL import Image, ImageDraw

    for name in list(targets)[::12]:
        thumb = (320, 240)
        panel = Image.new("RGB", (thumb[0] * 5, (thumb[1] + 22) * 2), "black")
        draw = ImageDraw.Draw(panel)
        for j, stage in enumerate(("immediate", "final")):
            y = j * (thumb[1]+22)
            panel.paste(Image.fromarray(targets[name][0]).resize(thumb), (0, y+22))
            draw.text((6, y+4), f"Reference | {stage}", fill="white")
            for i, arm in enumerate(ARMS, start=1):
                with Image.open(output / arm / stage / name) as image:
                    panel.paste(image.resize(thumb), (i*thumb[0], y+22))
                draw.text((i*thumb[0]+6, y+4), arm, fill="white")
        directory = output / "comparison"
        directory.mkdir(exist_ok=True)
        panel.save(directory / name)


def render_object(np, torch, output, name, record, config, perceptual):
    from scene import GaussianModel

    checkpoint = read_checked(record["checkpoint"])
    initial = load_common(torch, checkpoint, "cpu")
    with np.load(read_checked(record["candidates"])) as candidates:
        arrays = candidate_attributes(np, initial, record["scale"], candidates)
    targets = load_eval_views(np, name, record)
    native = None
    results = {}
    for label in ARMS:
        folder = output / label
        folder.mkdir()
        state = load_common(torch, checkpoint, "cpu")
        control = OracleControl(np, torch, checkpoint, torch.cuda.current_device(), state, arrays[label], native,
                                label, folder, targets, perceptual, config)
        control.scale = record["scale"]
        print(f"{name} {label}", flush=True)
        with (folder / "run.log").open("x", buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
            with track_density(GaussianModel, control):
                run_upstream("train.py", (
                    "-s", ROOT / record["scene"], "-m", folder / "model", "-i", "images_4", "--eval", "-r", 1,
                    "--data_device", "cpu", "--disable_viewer", "--seed", 0, "--iterations", END,
                    "--test_iterations", -1, "--save_iterations", -1, "--checkpoint_iterations", END,
                ), init_globals={"fork_control": control})
        if native is None:
            native = control.native_rng
            torch.save(native, output / "vanilla-density-rng.pth")
        require([e["iteration"] for e in control.density] == config["schedule"]["density"]
                and control.resets == config["schedule"]["periodic_resets"],
                "Observed native densification or opacity-reset schedule differs")
        require(control.views == record["continuation_order"],
                "Runtime continuation camera order mismatch")
        final = folder / "final_post_adc.ply"
        from plyfile import PlyData
        vertices = PlyData.read(final)["vertex"].data
        require(all(np.isfinite(vertices[k]).all() for k in vertices.dtype.names),
                f"Nonfinite saved Gaussian parameters: {final}")
        with np.load(folder / "final_lineage.npz") as lineage:
            np.testing.assert_array_equal(np.column_stack([vertices[k] for k in "xyz"]), lineage["xyz"])
        require(len(vertices) == control.survival[-1]["total_gaussians"]
                and (folder / "model" / f"chkpnt{END}.pth").is_file(), "Final model output differs")
        result = {"training_order": control.views, "training_seconds": control.training_seconds,
                  "immediate_input": control.immediate, "per_view": control.per_view,
                  "survival": control.survival, "pruning": control.events, "resets": control.resets,
                  "density": control.density, "append_counts": control.counts, "model": file_record(final)}
        write_json(folder / "metrics.json", result)
        results[label] = result
    compare_panels(output, targets)
    write_json(output / "metrics.json", {"arms": results, "checkpoint": record["checkpoint"],
                                        "candidates": record["candidates"]})


def report_text(config, data, candidates, summary=None, effects=None, lpips=None):
    lines = [
        "# Experiment 1 · Oracle Colored Gaussian Insertion", "",
        "## 가설과 통제", "",
        "- H1은 A2−A1에서 사진측량 참조 표면에 신규 Gaussian을 추가한 효과를 평가한다. "
        "위치와 Gaussian 개수의 합산 효과다.",
        "- H2는 A3−A2에서 동일 XYZ의 SH DC를 참조 RGB로 초기화한 효과를 평가한다.",
        "- H3는 A4−A3에서 동일 초기 속성의 신규 Gaussian 계보를 opacity pruning에서 일시적으로 보호한 효과를 평가한다.",
        "- A4−A1은 전체 삽입 정책의 합산 효과다.", "",
        "기존 Toybus 연구는 복셀 후보의 위치를 NCSN으로 보정하고 추가점에 동일한 SH DC를 부여했다. "
        "이번 파일럿은 사진측량 기반 XYZ와 행별 RGB를 직접 삽입한다.", "",
        f"개발 객체 3개, 학습 RGB 6뷰, 홀드아웃 58뷰, seed {config['seed']}. "
        f"보관 {FORK}회 공통 상태에서 {END}회까지 분기한다. A1은 외부 후보 없이 native ADC를 사용한다. "
        f"A2~A4는 동일한 후보 {COUNT}개, opacity .05, 정규화 scale .04, identity quaternion, "
        "higher-order SH 0을 사용한다. A2는 기존 Gaussian의 SH DC 중앙값을 사용한다. A3/A4는 RGB2SH를 사용한다.",
        "", "## 참조 및 후보 감사", "",
        "| 객체 | 원본 PLY 행 | 참조 유효색/전체 | 후보 visible/unseen/ambiguous | 평가와 겹친 전경 필터 뷰 |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, entry in data.items():
        cand = candidates[name]
        lines.append(f"| {name} | {entry['ply_vertices']} | {entry['reference_valid_color']}/{entry['reference_rows']} "
                     f"| {cand['visible']}/{cand['unseen']}/{cand['ambiguous']} "
                     f"| {len(entry['heldout_used_for_filter'])} |")
    lines += [
        "", "유한 XYZ를 샘플링하고 12뷰 전경 투표와 voxel 중복 제거를 적용했다. 원본 PLY 행 번호로 RGB를 결합했다. "
        "직접 색의 관측 수 0은 이 실험에서 재투영하지 않았음을 뜻하며, 색 불확실성은 미측정(NaN)이다. "
        "원본 사진측량이 사용한 뷰와 홀드아웃의 중복은 확인할 수 없다. 참조 필터에 사용한 평가 뷰 이름을 데이터 감사에 기록했다. "
        "이 결과는 개발 객체에 추가 관측을 활용한 Oracle 진단이며 공정한 sparse-view 점수 및 엄밀한 상한으로 해석할 수 없다.",
        "", "후보는 SfM과 600회 Gaussian 중심으로부터 정규화 거리 .015 이상을 요구하고, "
        "현재 후보와 관측점의 합집합에서 먼 참조점부터 선택했다. 입력 뷰에서 투영이 전경 실루엣과 충돌할 때 "
        "가까운 깊이의 표면 증거가 있는 경우만 제외했다. 미관측 후보의 legacy geometric_support 제거 수는 별도 감사에 있다.",
        "", "## 실행 기준과 한계", "",
        f"보호 구간은 {FORK+1}~{PROTECTION_END}회(포함)이며 native ADC는 {config['schedule']['density']}회에 호출된다. "
        "split parent는 교체하고 clone/split 후손은 원래 후보 ID를 상속한다. 크기 기준에 걸린 행은 보호하지 않는다. "
        "이 구간의 주기적 opacity reset은 0회다. CUDA RNG는 A1의 ADC 진입 상태를 재사용한다. "
        "토폴로지에 따른 난수 소비 차이가 남는다. 마지막 점수와 lineage는 1,000회 ADC 이후의 모델을 사용하며 "
        "기존 방식의 ADC 직전 PLY도 함께 보관한다.",
        "", "기존 방식과 같은 640×480 PNG의 전경 PSNR/SSIM을 묶어 객체별 평균 후 객체 균등 평균을 구한다. "
        "최종 모델에서 Oracle 계보를 제거한 별도 평가 복사본의 렌더로 기여도를 진단한다. "
        "미관측 픽셀별 평가는 사진측량 참조의 가시성과 픽셀 수준 가림을 독립 검증하기 어려워 생략했다.",
        "", "## 측정 결과", "",
    ]
    if summary is None:
        lines += ["**CPU 사전 검증 완료. GPU 0/12 조건, 렌더 지표와 보호 관측은 pending.**", "",
                  "Experiment 2 진행 판단은 paired 렌더 결과와 보호 이벤트 감사 후에 내린다."]
    else:
        lines += [f"LPIPS 상태: {lpips['status']} · {lpips.get('reason', lpips.get('method'))}.",
                  "", "| 최종 조건 또는 차이 | 전경 PSNR | 전경 SSIM | LPIPS |",
                  "|---|---:|---:|---:|"]

        def fmt(value):
            return f"{value:.5f}" if value is not None else "미측정"

        for row in summary:
            if row["stage"] == "final":
                lines.append("| " + " | ".join([row["label"], *(fmt(row[m]) for m in METRICS)]) + " |")
        lines += ["", "객체별 차이는 per_object.csv에 있다. 차이의 부호는 PSNR·SSIM이 양수, LPIPS가 음수일 때 개선이다.",
                  "", "### 보호 및 렌더 기여", "",
                  "| 객체 | A4 보호 ADC 호출 | A4 보호 행-이벤트 | A4 원행 / 계보 생존 | A4 제거 대조 ΔPSNR |",
                  "|---|---:|---:|---:|---:|"]
        for name, row in effects.items():
            lines.append(f"| {name} | {row['active_events']} | {row['saved_rows']} "
                         f"| {row['original_survival']:.1%} / {row['lineage_survival']:.1%} "
                         f"| {row['ablation_PSNR']:+.4f} |")
        lines += ["", "행-이벤트는 같은 행의 반복 보호를 포함한다. 보호 행이 0이면 H3의 보호 효과를 이 설정에서 분리할 수 없다. "
                  "제거 대조는 공동 최적화가 끝난 모델에서 계보를 삭제한 진단이다.",
                  "", "### Experiment 2 판단", ""]
        by_label = {r["label"]: r for r in summary if r["stage"] == "final"}
        color = by_label["delta_color"]["PSNR_fg"]
        total = by_label["delta_total"]["PSNR_fg"]
        if color > 0 and total > 0:
            lines.append("색 초기화와 전체 정책의 평균 PSNR이 상승했다. 객체별 차이와 SSIM/LPIPS, "
                         "계보 제거 효과를 함께 확인해 반복 실험의 필요성을 판단한다. Experiment 2 착수는 보류한다.")
        else:
            lines.append("색 초기화와 전체 정책의 평균 PSNR이 함께 상승하는 조건을 충족하지 않았다. "
                         "참조 품질, 삽입 수와 scale, opacity 및 최적화 시간의 가능성을 이번 결과만으로 구분할 수 없다. "
                         "Experiment 2 착수는 보류한다.")
    lines += ["", "[재현 방법](REPRODUCE.md) · [데이터 감사](data_audit.json) · [후보 감사](candidate_audit.json)"]
    return "\n".join(lines) + "\n"


def aggregate_results(config, results):
    per_view, per_object, survival, pruning, effects = [], [], [], [], {}
    for name, artifact in results.items():
        record = config["objects"][name]
        by_arm = {}
        for arm, result in artifact["arms"].items():
            meta = {"object": name, "arm": arm}
            for field, rows in (("per_view", per_view), ("survival", survival), ("pruning", pruning)):
                rows.extend(dict(meta, **r) for r in result[field])
            stages = ("immediate", "final") if arm == "A1" else ("immediate", "final", "final_without_oracle_lineages")
            by_arm[arm] = {}
            for stage in stages:
                view_rows = [r for r in result["per_view"] if r["stage"] == stage]
                require([r["view"] for r in view_rows] == record["test"], "Saved evaluation view order differs")
                row = {"object": name, "stage": stage, "label": arm, **aggregates(view_rows),
                       "training_seconds": result["training_seconds"] if stage == "final" else None,
                       "immediate_input_loss": result["immediate_input"]["mean_loss"] if stage == "immediate" else None}
                per_object.append(row)
                by_arm[arm][stage] = row
            if arm != "A1":
                row = {"object": name, "stage": "final_ablation_delta", "label": arm,
                       **contrast_values(by_arm[arm]["final"], by_arm[arm]["final_without_oracle_lineages"]),
                       "training_seconds": None, "immediate_input_loss": None}
                per_object.append(row)
                if arm == "A4":
                    protected = [e["original"] + e["descendant"] for e in result["pruning"]
                                 if e["event"] == "opacity_protected"]
                    effects[name] = {"active_events": sum(v > 0 for v in protected), "saved_rows": sum(protected),
                                     "original_survival": result["survival"][-1]["original_survival_fraction"],
                                     "lineage_survival": result["survival"][-1]["lineage_survival_fraction"],
                                     "ablation_PSNR": row["PSNR_fg"]}
        for stage in ("immediate", "final"):
            for label, (hi, lo) in CONTRASTS.items():
                per_object.append({"object": name, "stage": stage, "label": f"delta_{label}",
                                   **contrast_values(by_arm[hi][stage], by_arm[lo][stage]),
                                   "training_seconds": None, "immediate_input_loss": None})
    keys = dict.fromkeys((r["stage"], r["label"]) for r in per_object)
    summary = []
    for stage, label in keys:
        rows = [r for r in per_object if (r["stage"], r["label"]) == (stage, label)]
        require(len(rows) == len(config["objects"]), "Object count differs across metrics")
        summary.append({"stage": stage, "label": label, "object_count": len(rows), **aggregates(rows),
                        "training_seconds": mean(r["training_seconds"] for r in rows)
                        if all(r["training_seconds"] is not None for r in rows) else None,
                        "immediate_input_loss": mean(r["immediate_input_loss"] for r in rows)
                        if all(r["immediate_input_loss"] is not None for r in rows) else None})
    return {"per_view": per_view, "per_object": per_object, "summary": summary,
            "gaussian_survival": survival, "pruning_events": pruning}, effects


def gpu(np, torch, output, reader):
    from scene import sceneLoadTypeCallbacks

    torch.cuda.set_device(0)
    cfg = output / "config.json"
    config = read_json(cfg)
    require(read_json(output / "cpu_audit.json")["status"] == "passed", "CPU preparation incomplete")
    read_checked(config["runner"])
    for record in [*config["archive_manifests"], *config["code"]]:
        read_checked(record)
    for name, record in config["objects"].items():
        for item in [record["checkpoint"], record["archived_metrics"], record["candidates"], *record["files"]]:
            read_checked(item)
        print(f"Verified input hashes: {name}", flush=True)
    runtime = environment(np, torch)
    perceptual, lpips = lpips_model(torch)
    runtime["LPIPS"] = lpips
    write_json(output / "gpu_environment.json", runtime)
    fingerprint = ":".join([sha256(cfg), runtime["gpu"], str(torch.__version__), json.dumps(lpips, sort_keys=True)])
    results, attempts = {}, {}
    with patch.dict(sceneLoadTypeCallbacks, {"Colmap": reader}):
        for name, record in config["objects"].items():
            attempt = checked_stage(output / name, fingerprint, lambda folder: render_object(
                np, torch, folder, name, record, config, perceptual))
            artifact = read_json(attempt / "metrics.json")
            require(list(artifact["arms"]) == list(ARMS) and artifact["checkpoint"] == record["checkpoint"]
                    and artifact["candidates"] == record["candidates"], f"Invalid completed stage: {attempt}")
            for arm, saved in artifact["arms"].items():
                read_checked(saved["model"])
                require((attempt / arm / "final_lineage.npz").is_file()
                        and all((attempt / arm / r["stage"] / r["view"]).is_file() for r in saved["per_view"]),
                        f"Saved render or tracking file missing: {attempt}/{arm}")
            results[name] = artifact
            attempts[name] = file_record(attempt / "metrics.json")
    tables, effects = aggregate_results(config, results)
    for name, rows in tables.items():
        write_table(output / f"{name}.csv", rows)
    (output / "REPORT.md").write_text(report_text(config, read_json(output / "data_audit.json"),
        read_json(output / "candidate_audit.json"), tables["summary"], effects, lpips), encoding="utf-8")
    write_json(output / "completion_audit.json", {"status": "complete", "arms": 12, "objects": attempts,
        "camera_order_checked": True, "heldout_views_per_arm": 58, "lpips": lpips, "protection": effects,
        "rows": {k: len(v) for k, v in tables.items()},
        "csv": {k: file_record(output / f"{k}.csv") for k in tables}})
    print(f"Completed {output / 'completion_audit.json'}", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "gpu"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(RUNS):
        parser.error("Use a new experiment directory under runs/")
    np = configure_local_dependencies()
    import torch
    from scene.dataset_readers import readColmapSceneInfo

    torch.set_num_threads(1)
    reader = partial(readColmapSceneInfo, llffhold=0)
    if args.phase == "prepare":
        output.mkdir(parents=True, exist_ok=False)
        with (output / "cpu_preflight.log").open("x", buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
            try:
                print(f"CPU Python {sys.version.split()[0]} torch {torch.__version__} NumPy {np.__version__}")
                prepare(np, torch, output, reader)
                (output / "REPORT.md").write_text(report_text(read_json(output / "config.json"),
                    read_json(output / "data_audit.json"), read_json(output / "candidate_audit.json")), encoding="utf-8")
            except Exception:
                traceback.print_exc()
                raise
        print(f"CPU preflight passed: {output / 'cpu_preflight.log'}")
    else:
        if not torch.cuda.is_available():
            parser.error("Run gpu in the user CUDA terminal")
        gpu(np, torch, output, reader)


if __name__ == "__main__":
    main()
