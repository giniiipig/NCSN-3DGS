"""Controlled Toybus Gaussian placement and same-condition replay."""

from argparse import ArgumentParser
from collections import defaultdict
from contextlib import redirect_stderr, redirect_stdout
from functools import partial
from hashlib import sha256 as digest
import json
from pathlib import Path
from statistics import mean, median
import sys
import traceback
from unittest.mock import patch

from co3d_oracle_xyzrgb import (
    CODE_PATHS, COUNT, END, FIELDS, FORK, METRICS, PRIOR, ROOT, RUNS, TRANSFER,
    OracleControl, aggregates, camera_inputs, checkpoint_audit, configure_local_dependencies,
    environment, file_record, load_common, load_eval_views, load_mask, lpips_model,
    new_attributes, read_checked, read_json, require, schedule, sha256, tensors_from_capture,
    track_density, tracking_test, verify_cpu_append, write_json, write_table,
)
from co3d_shape_prior_pilot import PROPOSALS, SPACING, THRESHOLD, geometric_support, metrics, select_points
from co3d_shape_prior_score import data_frame
from co3d_toybus import masked_scores, verify_scene
from final_transfer import frame_from_input
from final_validation_gpu import checked_stage
from final_validation_report import pixels, read_table
from guided_densification import capture

EXP1A = RUNS / "co3dv2_toybus_oracle_xyzrgb_exp1"
VOXEL_GPU = RUNS / "co3dv2_toybus_shape_prior_gpu_20261124/config.json"
ARMS = ("B1", "B2", "B3", "B4", "B5", "B5-repeat")
METHODS = ("Vanilla", "Uniform random", "Input-only local midpoints", "Category voxel", "Oracle XYZ", "Oracle XYZ repeat")
PAIRS = (("B2", "B1"), ("B3", "B2"), ("B4", "B3"), ("B5", "B2"), ("B5", "B3"), ("B5", "B4"), ("B5-repeat", "B5"))
PLACEMENT = ("B2", "B3", "B4", "B5")
CHECKPOINT_GAP = .015
NEIGHBORS = 12
LOCAL_RADIUS_MULTIPLIER = 4


def bounds(np, observed):
    a, b = np.quantile(observed, (.02, .98), axis=0)
    margin = .5 * np.maximum(b - a, .5)
    return a - margin, b + margin


def midpoint_pool(np, known):
    from scipy.spatial import cKDTree

    # Connect local SfM neighbors and prioritize midpoints with no nearby SfM support.
    count = min(NEIGHBORS, len(known) - 1)
    require(count >= 1, "Too few SfM points to create midpoints")
    d, j = cKDTree(known).query(known, k=count + 1)
    radius = LOCAL_RADIUS_MULTIPLIER * np.median(d[:, -1])
    i = np.broadcast_to(np.arange(len(known))[:, None], j.shape)
    good = (d > 0) & (d <= radius)
    edges = np.unique(np.sort(np.column_stack((i[good], j[good])), axis=1), axis=0)
    points = known[edges].mean(axis=1)
    distance = cKDTree(known).query(points)[0]
    return points[np.argsort(-distance, kind="stable")], float(radius)


def generate_input_candidates(np, known, observed, parent_tree, frame, box, cameras, masks, audit):
    from scipy.spatial import cKDTree

    midpoint, radius = midpoint_pool(np, known)
    pools = {"B2": np.random.default_rng(0).uniform(*box, size=(PROPOSALS, 3)), "B3": midpoint}
    sfm_tree = cKDTree(known)
    audit["B3_local_radius_normalized"] = radius
    result = {}
    for arm, pool in pools.items():
        filtered = pool[parent_tree.query(pool)[0] >= CHECKPOINT_GAP]
        selected, feasible = select_points(np, filtered, observed, frame, box, cameras, masks, sfm_tree)
        audit[arm] = {"pool_rows": len(pool), "after_checkpoint_clearance": len(filtered),
                      "geometrically_eligible": feasible, "selected": len(selected)}
        require(len(selected) == COUNT, f"{arm} selected {len(selected)}/{COUNT} from {feasible} eligible points")
        result[arm] = frame.world(selected).astype(np.float32)
    return result


def candidate_diagnostics(np, world, frame, observed, parents, box, cameras, masks):
    from scipy.ndimage import maximum_filter
    from scipy.spatial import cKDTree

    require(world.shape == (COUNT, 3) and world.dtype == np.float32 and np.isfinite(world).all()
            and len(np.unique(world, axis=0)) == COUNT, "Invalid candidate shape, dtype, count or uniqueness")
    local = frame.canonical(world)
    np.testing.assert_allclose(frame.world(local), world, rtol=0, atol=2e-6)
    lo, hi = box
    inside = ((local >= lo) & (local <= hi)).all(axis=1)
    dd = {}
    for label, distance in (
            ("sfm", cKDTree(frame.canonical(observed)).query(local)[0]),
            ("checkpoint", cKDTree(frame.canonical(parents)).query(local)[0]),
            ("candidate_neighbor", cKDTree(local).query(local, k=2)[0][:, 1])):
        dd[label] = {"min": float(distance.min()), "median": float(np.median(distance)), "max": float(distance.max())}
    votes = np.zeros(COUNT, dtype=int)
    in_frame_count = np.zeros(COUNT, dtype=int)
    for camera, mask in zip(cameras, masks, strict=True):
        uv, _, in_frame = camera.project(world)
        u, v = np.floor(uv[in_frame]).astype(int).T
        votes[in_frame] += maximum_filter(mask, size=5)[v, u]
        in_frame_count[in_frame] += 1
    return {"count": COUNT, "shape": list(world.shape), "finite": True, "round_trip": True,
            "bounds_world": [world.min(0).tolist(), world.max(0).tolist()],
            "bounds_canonical": [local.min(0).tolist(), local.max(0).tolist()],
            "outside_input_box": int((~inside).sum()),
            "fails_legacy_geometric_support": int((~geometric_support(np, world, observed, cameras, masks, frame.scale)).sum()),
            "no_projection": int((in_frame_count == 0).sum()),
            "no_foreground_projection": int((votes == 0).sum()), "distances_normalized": dd}


def initial_attributes(np, state, scale, candidates):
    fixed = new_attributes(np, tensors_from_capture(state["gaussian"]), scale)
    arms = {"B1": None, **{arm: dict(fixed, xyz=candidates[arm]) for arm in PLACEMENT}}
    arms["B5-repeat"] = {k: v.copy() for k, v in arms["B5"].items()}
    for arm in ARMS[1:]:
        for key, value in arms[arm].items():
            require(value.dtype == np.float32 and np.isfinite(value).all() and len(value) == COUNT,
                    f"Invalid insertion attributes: {arm}/{key}")
            if key != "xyz" or arm == "B5-repeat":
                np.testing.assert_array_equal(value, arms["B5"][key])
    np.testing.assert_allclose(np.exp(fixed["scaling"]) / scale, .04, rtol=2e-6)
    np.testing.assert_allclose(1 / (1 + np.exp(-fixed["opacity"])), .05, rtol=2e-6)
    np.testing.assert_array_equal(fixed["rotation"], np.tile([1, 0, 0, 0], (COUNT, 1)))
    require(not np.any(fixed["f_rest"]), "Unexpected higher order SH")
    return arms


def export_candidates(np, folder, frame, box, observed, arrays, cameras, data, train):
    from PIL import Image, ImageDraw
    from plyfile import PlyData, PlyElement

    palette = [[155, 155, 155], [46, 206, 255], [255, 183, 48], [151, 112, 255], [68, 233, 135]]
    groups = [observed, *(arrays[arm] for arm in PLACEMENT)]
    xyz_rgb = np.empty(sum(map(len, groups)), dtype=[(k, "f4") for k in "xyz"] +
                       [(k, "u1") for k in ("red", "green", "blue")])
    for key, value in zip("xyz", np.concatenate(groups).T, strict=True):
        xyz_rgb[key] = value
    rgb = np.repeat(np.array(palette, dtype="u1"), list(map(len, groups)), axis=0)
    for key, value in zip(("red", "green", "blue"), rgb.T, strict=True):
        xyz_rgb[key] = value
    PlyData([PlyElement.describe(xyz_rgb, "vertex")]).write(folder / "candidates_by_method.ply")

    camera, view = cameras[len(train)//2], train[len(train)//2]
    image_path = data / "images_4" / view
    tile_size = (320, 240)
    sheet = Image.new("RGB", (tile_size[0]*len(groups), 480), "#202020")
    draw = ImageDraw.Draw(sheet)
    canonical = [frame.canonical(group) for group in groups]
    lo, hi = (b[[0, 2]] for b in box)
    zoom = min(278 / (hi[0] - lo[0]), 188 / (hi[1] - lo[1]))
    for i, (group, local, label, color) in enumerate(zip(groups, canonical, ARMS[:5], palette, strict=True)):
        with Image.open(image_path) as image:
            sheet.paste(image.resize(tile_size), (i*320, 0))
        uv, _, valid = camera.project(group)
        for x, y in uv[valid] / 2:
            draw.ellipse((x+i*320-2, y-2, x+i*320+2, y+2), fill=tuple(color))
        draw.text((i*320+8, 243), f"{label}  |  {view} / canonical X-Z input box", fill="white")
        for points, rgb2, size in ((canonical[0], palette[0], 1), (local, color, 2)):
            xy = points[:, (0, 2)]
            cropped = xy[((xy >= lo) & (xy <= hi)).all(1)]
            for x, y in (cropped - lo) * zoom:
                p, q = i*320 + 21 + x, 462 - y
                draw.ellipse((p-size, q-size, p+size, q+size), fill=tuple(rgb2))
    sheet.save(folder / "candidate_preview.png")


def cpu_geometry(np, config, output, notes):
    from scipy.spatial import cKDTree

    rows = []
    fingerprints = {name: read_checked(record["candidates"]) for name, record in config["objects"].items()}
    # All objects have four fixed, hashed candidate sets before the first reference is opened.
    for name, record in config["objects"].items():
        frame = data_frame(np, record)
        with np.load(read_checked(record["sfm"])) as cloud:
            known = frame.canonical(cloud["xyz"])
        with np.load(read_checked(record["reference"])) as ref:
            surface, unseen = frame.canonical(ref["xyz"]), ref["unseen"]
        with np.load(fingerprints[name]) as candidates:
            for arm in ARMS:
                group = frame.canonical(candidates[arm.removesuffix("-repeat")]) if arm != "B1" else np.empty((0, 3))
                scored = metrics(np, surface, known, group, unseen)
                distance = cKDTree(np.concatenate((known, group))).query(surface)[0]
                note = notes[name]["candidates"].get(arm.removesuffix("-repeat"))
                rows.append({"object": name, "arm": arm, "n_added": len(group), **scored,
                             "reference_coverage_p90_distance": float(np.quantile(distance, .9)),
                             "min_candidate_spacing": note["distances_normalized"]["candidate_neighbor"]["min"] if note else None,
                             "min_sfm_distance": note["distances_normalized"]["sfm"]["min"] if note else None,
                             "min_checkpoint_distance": note["distances_normalized"]["checkpoint"]["min"] if note else None})
    write_table(output / "cpu_geometry.csv", rows)
    return file_record(output / "cpu_geometry.csv")


def prepare(np, torch, output, reader):
    from arguments import OptimizationParams
    from scipy.spatial import cKDTree

    prior_path = PRIOR / "config.json"
    transfer_path = TRANSFER / "config.json"
    inputs = [EXP1A / f for f in ("config.json", "REPORT.md", "per_object.csv", "completion_audit.json",
                                 "postrun_audit/verify_artifacts.log", "data_audit.json")]
    source, _, _, completion, _, references = [read_json(p) if p.suffix == ".json" else p for p in inputs]
    require(completion["status"] == "complete" and completion["arms"] == 12, "Experiment 1-A is incomplete")
    for record in completion["objects"].values():
        read_checked(record)
    read_checked(completion["csv"]["per_object"])
    parser = ArgumentParser()
    opt = OptimizationParams(parser)
    options = vars(opt.extract(parser.parse_args(["--iterations", str(END)])))
    fixed = {"seed": 0, "fork": FORK, "end": END, "count": COUNT, "opacity": .05, "normalized_scale": .04,
             "rotation": [1, 0, 0, 0], "higher_sh": 0, "optimization": options, "schedule": schedule(options)}
    for k, value in fixed.items():
        require(source[k] == value, f"1-A differs from current protocol: {k} = {source.get(k)}")
    require(fixed["schedule"]["density"] == [700, 800, 900, 1000], "Unexpected ADC schedule")
    read_checked(source["runner"])
    prior = read_json(prior_path)
    voxel = read_json(VOXEL_GPU)
    split = read_json(transfer_path)["objects"]
    sources = {k for k, v in prior["source"].items() if v["status"] == "selected"}
    require(sources <= {r["instance"] for r in split["train"]}, "A voxel source is outside the training population")
    config = dict(fixed, arms=list(ARMS), scene_flags=["-i","images_4","--eval","-r","1","--data_device","cpu"],
                  white_background=False, train_test_exp=False, protection=False, prior_loss=False,
                  color="common 600-step SH DC median", ablation="final_without_candidate_lineages",
                  input_placement={"uniform_pool": PROPOSALS, "sfm_gap": SPACING, "candidate_gap": SPACING,
                                   "checkpoint_gap": CHECKPOINT_GAP, "midpoint_knn": NEIGHBORS,
                                   "midpoint_radius_multiplier": LOCAL_RADIUS_MULTIPLIER},
                  threshold=THRESHOLD, voxel_source_objects=sorted(sources),
                  sources=[file_record(p) for p in (*inputs, prior_path, transfer_path, VOXEL_GPU)],
                  code=[file_record(p) for p in (*CODE_PATHS, read_checked(source["runner"]), Path(__file__).resolve())],
                  objects={})
    objects = source["objects"]
    audit = {}
    require(len(objects) == 3 and set(objects) == set(voxel["objects"])
            and set(objects) <= {r["instance"] for r in split["validation"]}
            and not set(objects) & {r["instance"] for r in split["test"]}, "Wrong development objects")
    tracking_test(torch)
    for name, archive in objects.items():
        folder = output / name
        folder.mkdir()
        entry = audit[name] = {"candidates": {}}
        train, test = archive["train"], archive["test"]
        exp = prior["validation"][name]
        archived_voxel = voxel["objects"][name]
        require(exp["status"] == "selected" and train == sorted(exp["input"]) == archived_voxel["train"]
                and test == exp["heldout"] == archived_voxel["test"]
                and len(set(train)) == len(train) == 6 and len(set(test)) == len(test) == 58
                and not set(train) & set(test), f"Split differs from 1-A or Voxel archive: {name}")
        scene = ROOT / archive["scene"]
        observed_path = PRIOR / name / "observed.npz"
        with np.load(observed_path) as cloud:
            extent = verify_scene(np, reader, scene, train, test, cloud["xyz"], cloud["rgb"])
            observed = cloud["xyz"]
        data = TRANSFER / "objects" / name / "data"
        by_view = camera_inputs(np, scene, train)
        # Canonical orientation uses the original clip order, which is validated here.
        frame = data_frame(np, exp)
        rebuilt = frame_from_input(np, observed, [by_view[v] for v in exp["input"]])
        for k in ("center", "axes", "scale"):
            np.testing.assert_allclose(getattr(rebuilt, k), getattr(frame, k), rtol=0, atol=1e-10)
        require(frame.scale == archive["scale"] == archived_voxel["frame_scale"], "Stored canonical scales differ")
        cameras = [by_view[v] for v in train]
        masks = [load_mask(data / "masks" / v) for v in train]
        require(all(m.shape == (480,640) and m.any() for m in masks), "Invalid input masks")
        state = load_common(torch, read_checked(archive["checkpoint"]), "cpu")
        replay = checkpoint_audit(np, torch, state, train, extent)
        require(replay["continuation_order"] == archive["continuation_order"], "Archived replay order differs")
        parents = state["gaussian"][1].detach().numpy()
        known = frame.canonical(observed)
        box = bounds(np, known)
        entry["input_box_canonical"] = [b.tolist() for b in box]
        try:
            arrays = generate_input_candidates(np, known, observed, cKDTree(frame.canonical(parents)),
                                               frame, box, cameras, masks, entry["candidates"])
        finally:
            write_json(output / "candidate_audit.json", audit)
        # Reference data is absent from the signature and call of the B2/B3 generator.
        voxel_file = read_checked(archived_voxel["proposal"])
        require(voxel_file == PRIOR / name / "seed_0_proposals.npz", "Unexpected Voxel candidate provenance")
        selection_path = PRIOR / name / "selection.json"
        selection = read_json(selection_path)["0"]
        require(selection["template"] in sources, "Voxel template audit points outside source objects")
        np.testing.assert_allclose(selection["bounds"], box, atol=1e-10, rtol=0)
        with np.load(voxel_file) as archived:
            arrays["B4"] = archived["V"].astype(np.float32)
        oracle_file = read_checked(archive["candidates"])
        with np.load(oracle_file) as archived:
            arrays["B5"] = archived["xyz"]
        origins = {
            "B2": "local seed-0 uniform samples with 6-view SfM/frame, checkpoint centers and training masks",
            "B3": "local 12-NN midpoint edges of this object's 6-view SfM; 600-step clearance and training masks",
            "B4": "unmoved archived V candidates from source-only category voxel; target conditioning is 6-view",
            "B5": "exact Experiment 1-A oracle world XYZ; reference surface and extra foreground observation",
        }
        for arm, points in arrays.items():
            diag = candidate_diagnostics(np, points, frame, observed, parents, box, cameras, masks)
            entry["candidates"].setdefault(arm, {}).update(diag, provenance=origins[arm])
            d = diag["distances_normalized"]
            if arm in ("B2","B3"):
                require(not diag["outside_input_box"] and not diag["fails_legacy_geometric_support"]
                        and min(d["sfm"]["min"], d["candidate_neighbor"]["min"]) >= SPACING - 1e-6
                        and d["checkpoint"]["min"] >= CHECKPOINT_GAP - 1e-6, f"Filter failed: {name}/{arm}")
            if arm in ("B4","B5"):
                entry["candidates"][arm]["exact_archive_no_refilter"] = True
        entry["category_source_count"] = len(sources)
        entry["category_source_manifest"] = file_record(prior_path)
        path = folder / "placement_seed0.npz"
        np.savez_compressed(path, **arrays)
        with np.load(path) as saved, np.load(oracle_file) as oracle, np.load(voxel_file) as category:
            for arm in PLACEMENT:
                np.testing.assert_array_equal(saved[arm], arrays[arm])
            np.testing.assert_array_equal(saved["B4"], category["V"].astype(np.float32))
            np.testing.assert_array_equal(saved["B5"], oracle["xyz"])
            attrs = initial_attributes(np, state, frame.scale, saved)
            for arm in ARMS[1:]:
                verify_cpu_append(torch, state, attrs[arm])
        export_candidates(np, folder, frame, box, observed, arrays, cameras, data, train)
        config["objects"][name] = {**archive, "reference": references[name]["reference"],
            "oracle_source": archive["candidates"], "voxel_source": archived_voxel["proposal"],
            "voxel_selection": file_record(selection_path), "sfm": file_record(observed_path),
            "frame": exp["frame"], "candidates": file_record(path), "checkpoint_audit": replay}
        write_json(output / "candidate_audit.json", audit)
        print(f"{name}: fixed four sets with {COUNT} finite, unique world positions each", flush=True)
    config["cpu_geometry"] = cpu_geometry(np, config, output, audit)
    config["candidate_audit"] = file_record(output / "candidate_audit.json")
    for rec in [*config["sources"], *config["code"]]:
        read_checked(rec)
    write_json(output / "config.json", config)
    print("Candidate provenance, placement-only attributes, checkpoint replay, CPU append and synthetic lineage passed.", flush=True)
    return config


def state_digest(torch, value):
    """Hash tensor contents plus their type, shape and position in the nested state."""
    h = digest()

    def visit(item):
        if torch.is_tensor(item):
            x = item.detach().cpu().contiguous()
            h.update(json.dumps([str(x.dtype), list(x.shape)]).encode())
            h.update(x.numpy().tobytes())
        elif isinstance(item, dict):
            h.update(f"dict:{len(item)}:".encode())
            for key in sorted(item):
                visit(key)
                visit(item[key])
        elif isinstance(item, (tuple, list)):
            h.update(f"sequence:{len(item)}:".encode())
            for entry in item:
                visit(entry)
        else:
            h.update(json.dumps([item], allow_nan=False).encode())

    visit(value)
    return h.hexdigest()


class PlacementControl(OracleControl):
    def __init__(self, *args):
        super().__init__(*args)
        self.trace = []
        self.parameter_hashes = {}

    def start(self, scene, model, options):
        iteration, queue, indices = super().start(scene, model, options)
        current = capture(self.np, self.torch, iteration, scene, model, queue, indices, self.device)
        keys = ("python_rng","numpy_rng","torch_rng","cuda_rng","camera_order","camera_queue","camera_indices",
                "exposure","exposure_mapping","exposure_optimizer")
        self.restored = {key: state_digest(self.torch, current[key]) for key in keys}
        require(self.restored == {key: state_digest(self.torch, self.state[key]) for key in keys},
                "Restored runtime RNG, exposure or camera state differs from fork")
        self.initial_hash = state_digest(self.torch, current)
        self.parameter_hashes[str(iteration)] = self.hash_parameters(model)
        return iteration, queue, indices

    def hash_parameters(self, model):
        return state_digest(self.torch, (model.active_sh_degree, [getattr(model, k) for k in FIELDS.values()]))

    def after_step(self, iteration, scene, model, stack, indices):
        if iteration <= FORK + 5 or iteration % 25 == 0:
            self.parameter_hashes[str(iteration)] = self.hash_parameters(model)
        return super().after_step(iteration, scene, model, stack, indices)


def train_arm(np, torch, folder, arm, record, config, targets, perception, native):
    from arguments import ModelParams, OptimizationParams, PipelineParams
    from scene import GaussianModel
    import train
    from utils.general_utils import safe_state

    checkpoint = read_checked(record["checkpoint"])
    state = load_common(torch, checkpoint, "cpu")
    with np.load(read_checked(record["candidates"])) as candidates:
        initial = initial_attributes(np, state, record["scale"], candidates)
    control = PlacementControl(np, torch, checkpoint, torch.cuda.current_device(), state, initial[arm], native,
                               arm, folder, targets, perception, config)
    control.scale = record["scale"]
    parser = ArgumentParser()
    dataset, optimization, pipeline = ModelParams(parser), OptimizationParams(parser), PipelineParams(parser)
    args = parser.parse_args(["-s", str(ROOT / record["scene"]), "-m", str(folder / "model"),
                              *config["scene_flags"], "--iterations", str(END)])
    saved_dataset = dataset.extract(args)
    require(saved_dataset.white_background == config["white_background"]
            and saved_dataset.train_test_exp == config["train_test_exp"], "Unexpected background or exposure mode")
    report = train.training_report

    def collect(writer, iteration, l1, loss, *args, **kwargs):
        l1_value, loss_value = l1.item(), loss.item()
        require(np.isfinite([l1_value, loss_value]).all(), f"Nonfinite loss at {iteration}")
        control.trace.append({"iteration": iteration, "view": control.views[-1],
                              "l1": l1_value, "loss": loss_value})
        report(writer, iteration, l1, loss, *args, **kwargs)

    # A local observer records native training losses. Rendering, optimizer, and ADC remain upstream.
    safe_state(False, config["seed"])
    with track_density(GaussianModel, control), patch.object(train, "training_report", collect):
        train.training(saved_dataset, optimization.extract(args), pipeline.extract(args),
                       [-1], [END], [END], None, -1, fork_control=control)
    require(control.views == record["continuation_order"] == [r["view"] for r in control.trace]
            and [r["iteration"] for r in control.trace] == list(range(FORK+1, END+1)),
            "Native camera/loss replay differs")
    require([d["iteration"] for d in control.density] == config["schedule"]["density"] and not control.resets
            and all(not any(e[k] for k in ("normal","original","descendant")) for e in control.events
                    if e["event"] == "opacity_protected"), "Unexpected native ADC, opacity reset, or protection")
    model = folder / "final_post_adc.ply"
    final_state = folder / "model/chkpnt1000.pth"
    require(final_state.is_file(), "Missing final checkpoint")
    artifacts = {"ply": file_record(model), "checkpoint": file_record(final_state),
                 "lineage": file_record(folder / "final_lineage.npz")}
    write_table(folder / "training_trace.csv", control.trace)
    artifacts["trace"] = file_record(folder / "training_trace.csv")
    if arm == "B1":
        native_file = folder / "density_rng.pth"
        torch.save(control.native_rng, native_file)
        artifacts["density_rng"] = file_record(native_file)
    write_json(folder / "metrics.json", {"arm": arm, "training_order": control.views,
        "fork": record["checkpoint"], "candidate_file": record["candidates"] if arm != "B1" else None,
        "restored_state": control.restored, "initial_sha256": control.initial_hash,
        "parameter_hashes": control.parameter_hashes, "training_seconds": control.training_seconds,
        "immediate_input": control.immediate, "per_view": control.per_view,
        "survival": control.survival, "pruning": control.events, "density": control.density,
        "append_counts": control.counts, "artifacts": artifacts})


def comparison_images(out, name, attempts, config):
    from PIL import Image, ImageDraw

    folder = out / name / "comparison"
    folder.mkdir(exist_ok=True)
    record = config["objects"][name]
    for view in record["test"][::12]:
        images = [ROOT / record["scene"] / "images_4" / view, *(p / "final" / view for p in attempts.values())]
        canvas = Image.new("RGB", (320*len(images), 263), "#171717")
        labels = ImageDraw.Draw(canvas)
        for i, (label, path) in enumerate(zip(("Reference", *ARMS), images, strict=True)):
            with Image.open(path) as pred:
                canvas.paste(pred.resize((320,240)), (i*320,23))
            labels.text((i*320+8, 6), label, fill="white")
        canvas.save(folder / view)


def verify_inputs(config, *, training=False):
    for entry in [*config["code"], *config["sources"], config["cpu_geometry"], config["candidate_audit"]]:
        read_checked(entry)
    for record in config["objects"].values():
        keys = ("candidates","checkpoint","oracle_source","voxel_source","voxel_selection","sfm")
        for entry in [*(record[k] for k in keys), *(record["files"] if training else [])]:
            read_checked(entry)
    require(len(config["objects"]) == 3 and tuple(config["arms"]) == ARMS, "Unexpected preparation config")


def gpu(np, torch, output, reader):
    from scene import sceneLoadTypeCallbacks

    config = read_json(output / "config.json")
    verify_inputs(config, training=True)
    torch.cuda.set_device(0)
    runtime = environment(np, torch)
    perception, lpips = lpips_model(torch)
    runtime["LPIPS"] = lpips
    runtime["device_capability"] = list(torch.cuda.get_device_capability())
    hardware = {k: runtime[k] for k in ("gpu","torch","cuda_build","device_capability","nvidia_smi","LPIPS")}
    fingerprint = digest((sha256(output / "config.json") + json.dumps(hardware, sort_keys=True)).encode()).hexdigest()
    env = output / "gpu_environment.json"
    if env.exists():
        require(read_json(env)["fingerprint"] == fingerprint,
                "Existing attempts use a different GPU/software/LPIPS environment; prepare a fresh output")
    runtime["fingerprint"] = fingerprint
    write_json(env, runtime)
    with patch.dict(sceneLoadTypeCallbacks, {"Colmap": reader}):
        for name, record in config["objects"].items():
            targets = load_eval_views(np, name, record)
            attempts = {}
            native = None
            for arm in ARMS:
                print(f"{name} {arm}", flush=True)
                folder = output / name / arm
                folder.mkdir(exist_ok=True)
                attempt = checked_stage(folder, fingerprint, lambda path: train_arm(
                    np, torch, path, arm, record, config, targets, perception, native))
                attempts[arm] = attempt
                if arm == "B1":
                    saved = read_json(attempt / "metrics.json")
                    native = load_common(torch, read_checked(saved["artifacts"]["density_rng"]), "cpu")
                    require(list(native) == config["schedule"]["density"], "Native RNG replay schedule differs")
            comparison_images(output, name, attempts, config)
    analyze(np, output, rescore=False)


def validate_arm(np, attempt, record, saved, arm, rescore, targets):
    from plyfile import PlyData

    require(saved["arm"] == arm and saved["fork"] == record["checkpoint"]
            and saved["candidate_file"] == (None if arm == "B1" else record["candidates"])
            and saved["training_order"] == record["continuation_order"], "Mismatched GPU attempt")
    artifacts = {k: read_checked(v) for k, v in saved["artifacts"].items()}
    trace = read_table(artifacts["trace"])
    require([int(r["iteration"]) for r in trace] == list(range(FORK+1, END+1))
            and [r["view"] for r in trace] == record["continuation_order"], "Malformed training trace")
    require([r["iteration"] for r in saved["survival"]] == [FORK,700,800,900,END]
            and [r["iteration"] for r in saved["density"]] == [700,800,900,END], "Incorrect ADC steps")
    before, after = saved["append_counts"]
    require(after-before == (0 if arm == "B1" else COUNT), "Wrong added count")
    require(not any(r[k] for r in saved["pruning"] if r["event"] == "opacity_protected"
                    for k in ("normal","original","descendant")), "Protection unexpectedly applied")
    sizes = saved["survival"]
    for adc, left, right in zip(saved["density"], sizes[:-1], sizes[1:], strict=True):
        require(adc["before"] == left["total_gaussians"] and adc["after"] == right["total_gaussians"]
                and adc["after"] == adc["before"] + adc["cloned"] + adc["split_children"]
                - adc["split_parents_removed"] - adc["pruned"], "Incorrect ADC accounting")
    vertices = PlyData.read(artifacts["ply"])["vertex"].data
    with np.load(artifacts["lineage"]) as lineage:
        origin, gen = lineage["origin"], lineage["generation"]
        np.testing.assert_array_equal(lineage["xyz"], np.column_stack([vertices[k] for k in "xyz"]))
        require(np.isfinite(lineage["xyz"]).all() and np.isfinite(lineage["opacity"]).all()
                and ((origin >= -1) & (origin < COUNT) & (gen >= 0)).all(), "Invalid final lineage")
        generated = origin >= 0
        require(len(vertices) == sizes[-1]["total_gaussians"]
                and int((generated & (gen == 0)).sum()) == sizes[-1]["original_survivors"]
                and int((generated & (gen > 0)).sum()) == sizes[-1]["descendant_rows"]
                and len(np.unique(origin[generated])) == sizes[-1]["represented_candidate_lineages"],
                "Final lineage and survival differ")
        require(not generated.any() or arm != "B1", "B1 has inserted lineage")
    expected = ("immediate","final") if arm == "B1" else ("immediate","final","final_without_oracle_lineages")
    require(len(saved["per_view"]) == len(expected)*len(record["test"]), "Unexpected render row count")
    for stage in expected:
        rows = [r for r in saved["per_view"] if r["stage"] == stage]
        require([r["view"] for r in rows] == record["test"], f"Wrong evaluation views in {attempt}/{stage}")
        require({p.name for p in (attempt / stage).glob("*.png")} == set(record["test"]), "Missing or unexpected renders")
        if rescore:
            for row in rows:
                v = row["view"]
                target, mask = targets[v]
                result = masked_scores(np, pixels(np, attempt / stage / v), target, mask)
                np.testing.assert_allclose(result, (row["PSNR_fg"],row["SSIM_fg"]), rtol=0, atol=1e-10)
    return trace


def subtract(left, right):
    return {m: left[m] - right[m] if left[m] is not None and right[m] is not None else None for m in METRICS}


def aa_diagnostic(np, name, saved, summaries, traces, attempts, *, compare_pixels):
    a, b = (saved[k] for k in ("B5","B5-repeat"))
    ta, tb = (traces[k] for k in ("B5","B5-repeat"))
    require(a["initial_sha256"] == b["initial_sha256"] and a["restored_state"] == b["restored_state"],
            f"A/A started from a different restored state for {name}")
    require(list(a["parameter_hashes"]) == list(b["parameter_hashes"]), "A/A parameter probe steps differ")
    def first(items):
        return next(iter(items), None)

    dl = [float(y["loss"])-float(x["loss"]) for x,y in zip(ta,tb,strict=True)]
    where_loss = first(x["iteration"] for x, d in zip(ta,dl,strict=True) if d != 0)
    where_parameter = first(int(i) for i in a["parameter_hashes"] if a["parameter_hashes"][i] != b["parameter_hashes"][i])
    where_adc = first(x["iteration"] for x,y in zip(a["density"],b["density"],strict=True) if x != y)
    row = {"object": name, "identical_initial_state": True, "initial_sha256": a["initial_sha256"],
           "first_loss_difference": int(where_loss) if where_loss is not None else None,
           "first_sampled_parameter_difference": where_parameter, "first_adc_count_difference": where_adc,
           "mean_training_loss_delta": mean(dl), "max_absolute_training_loss_delta": max(map(abs,dl)),
           "final_gaussian_count_delta": b["survival"][-1]["total_gaussians"] - a["survival"][-1]["total_gaussians"],
           "final_parameter_sha256_equal": a["parameter_hashes"][str(END)] == b["parameter_hashes"][str(END)]}
    for stage in ("immediate","final"):
        row.update({f"{stage}_{m}_delta": v for m,v in subtract(summaries["B5-repeat"][stage],
                                                               summaries["B5"][stage]).items()})
        left = attempts["B5"] / stage
        right = attempts["B5-repeat"] / stage
        view_names = [r["view"] for r in a["per_view"] if r["stage"] == stage]
        row[f"{stage}_png_digest_matches"] = sum(sha256(left/v) == sha256(right/v) for v in view_names)
        if compare_pixels:
            absolute_sum, pixel_count, maximum = 0, 0, 0
            for v in view_names:
                diff = np.abs(pixels(np, left/v).astype("int16") - pixels(np, right/v).astype("int16"))
                absolute_sum += int(diff.sum())
                pixel_count += diff.size
                maximum = max(maximum, int(diff.max()))
            row[f"{stage}_pixel_mae_0_255"] = absolute_sum / pixel_count
            row[f"{stage}_pixel_max_0_255"] = maximum
    for k in ("cloned","split_children","split_parents_removed","pruned"):
        row[f"{k}_delta"] = sum(y[k]-x[k] for x,y in zip(a["density"],b["density"],strict=True))
    return row


def summary_rows(rows, aa):
    keys = dict.fromkeys((r["stage"],r["label"]) for r in rows)
    contrasts = {f"{hi}-{lo}" for hi,lo in PAIRS}
    result = []
    for stage,label in keys:
        group = [r for r in rows if (r["stage"],r["label"]) == (stage,label)]
        row = {"stage": stage, "label": label, "object_count": len(group), **aggregates(group)}
        require(len(group) == 3, "Expected a result from each object")
        for metric in METRICS:
            vals = [(r["object"],r[metric]) for r in group if r[metric] is not None]
            direction = -1 if metric.startswith("LPIPS") else 1
            best = max(vals, key=lambda x: direction*x[1]) if vals else None
            for stat, fn in (("median",median),("min",min),("max",max)):
                row[f"{metric}_{stat}"] = fn([v for _,v in vals]) if vals else None
            row[f"{metric}_better_objects"] = sum(direction*v > 0 for _,v in vals) if label in contrasts and vals else None
            row[f"{metric}_exclude_best"] = (
                mean(v for name,v in vals if name != best[0]) if label in contrasts and best and len(vals)>1 else None)
            row[f"{metric}_largest_improvement_object"] = best[0] if label in contrasts and best else None
            comparable = stage in ("final","immediate") and label in contrasts and label != "B5-repeat-B5"
            noise = [(v, aa[name][f"{stage}_{metric}_delta"]) for name,v in vals] if comparable else []
            row[f"{metric}_beyond_aa_objects"] = (sum(direction*v > abs(n) for v,n in noise if n is not None)
                                                   if noise else None)
        counts = [r["gaussian_count"] for r in group if r["gaussian_count"] is not None]
        row["gaussian_count_mean"] = mean(counts) if counts else None
        result.append(row)
    return result


def relationship(np, cpu_rows, gpu_rows):
    """Per-object Spearman associations across the four insertion methods."""
    from scipy.stats import rankdata

    geometry = {(r["object"],r["arm"]): r for r in cpu_rows}
    view = {(r["object"],r["label"]):r for r in gpu_rows if r["stage"] == "final"}
    output = []
    for name in dict.fromkeys(r["object"] for r in cpu_rows):
        row = {"object": name}
        for metric in ("chamfer_l1","f_score","unseen_recall","added_precision","gaussian_count"):
            if metric == "gaussian_count":
                predictor = [view[(name,arm)][metric] for arm in PLACEMENT]
            else:
                predictor = [float(geometry[(name,arm)][metric]) for arm in PLACEMENT]
            if metric == "chamfer_l1":
                predictor = [-v for v in predictor]
            for endpoint in ("PSNR_fg","SSIM_fg"):
                scores = [view[(name,arm)][endpoint] for arm in PLACEMENT]
                row[f"{metric}_vs_{endpoint}"] = (float(np.corrcoef(rankdata(predictor), rankdata(scores))[0,1])
                                                   if len(set(predictor))>1 and len(set(scores))>1 else None)
        output.append(row)
    return output


def analyze(np, output, *, rescore):
    config = read_json(output / "config.json")
    verify_inputs(config, training=rescore)
    runtime = read_json(output / "gpu_environment.json")
    complete = output / "completion_audit.json"
    previous = read_json(complete) if complete.exists() else None
    per_view, per_object, survival, pruning = [], [], [], []
    records, aa = {}, {}
    for name, record in config["objects"].items():
        targets = load_eval_views(np, name, record) if rescore else None
        attempts, saved, traces, summaries, records[name] = {}, {}, {}, {}, {}
        for arm in ARMS:
            pointer = output / name / arm / "completed.json"
            require(pointer.is_file(), f"GPU stage incomplete: {name}/{arm}")
            stage = read_json(pointer)
            require(stage["input_fingerprint"] == runtime["fingerprint"], "GPU environment fingerprint differs")
            attempt = ROOT / stage["attempt"]
            require(attempt.parent == pointer.parent, "Completed attempt points outside its arm")
            result_path = attempt / "metrics.json"
            if previous:
                require(result_path == read_checked(previous["attempts"][name][arm]), "Prior attempt result changed")
            records[name][arm] = file_record(result_path)
            item = read_json(result_path)
            traces[arm] = validate_arm(np, attempt, record, item, arm, rescore, targets)
            attempts[arm], saved[arm] = attempt, item
            per_view.extend(dict(r, object=name, arm=arm) for r in item["per_view"])
            survival.extend(dict(r, object=name, arm=arm) for r in item["survival"])
            pruning.extend(dict(r, object=name, arm=arm) for r in item["pruning"])
            summaries[arm] = {}
            for label in dict.fromkeys(r["stage"] for r in item["per_view"]):
                scores = aggregates([r for r in item["per_view"] if r["stage"] == label])
                summary = {"object": name, "stage": label, "label": arm, **scores,
                           "gaussian_count": item["survival"][-1]["total_gaussians"] if label == "final" else None,
                           "input_loss": item["immediate_input"]["mean_loss"] if label == "immediate" else None,
                           "training_seconds": item["training_seconds"] if label == "final" else None}
                summaries[arm][label] = summary
                per_object.append(summary)
            if arm != "B1":
                per_object.append({"object": name, "stage": "final_ablation_delta", "label": arm,
                    **subtract(summaries[arm]["final"],summaries[arm]["final_without_oracle_lineages"]),
                    "gaussian_count": None, "input_loss": None, "training_seconds": None})
        aa[name] = aa_diagnostic(np, name, saved, summaries, traces, attempts, compare_pixels=True)
        for stage in ("immediate","final"):
            for hi, lo in PAIRS:
                a, b = summaries[hi][stage], summaries[lo][stage]
                per_object.append({"object": name, "stage": stage, "label": f"{hi}-{lo}", **subtract(a,b),
                    "gaussian_count": a["gaussian_count"] - b["gaussian_count"] if stage=="final" else None,
                    "input_loss": a["input_loss"] - b["input_loss"] if stage=="immediate" else None,
                    "training_seconds": None})
        print(f"{name}: 6 GPU attempts verified" + (" and saved foreground metrics rescored" if rescore else ""), flush=True)
    summary = summary_rows(per_object,aa)
    relationships = relationship(np, read_table(output / "cpu_geometry.csv"), per_object)
    tables = {"per_view": per_view,"per_object": per_object,"summary": summary,"aa_reproducibility": list(aa.values()),
              "gaussian_survival": survival,"pruning_events": pruning,"geometry_render_relationship": relationships}
    for label,rows in tables.items():
        write_table(output / f"{label}.csv", rows)
    report = report_text(output, config, tables, runtime["LPIPS"])
    (output / "REPORT.md").write_text(report, encoding="utf-8")
    write_json(complete, {"status": "complete","arms": 18,"attempts": records,
        "LPIPS": runtime["LPIPS"],"independent_cpu_rescore": rescore or bool(previous and previous["independent_cpu_rescore"]),
        "rows": {k: len(rows) for k,rows in tables.items()},
        "csv": {k: file_record(output / f"{k}.csv") for k in tables}})
    print(f"Completed {complete}", flush=True)


def fmt(number, precision=4):
    return f"{number:.{precision}f}" if number is not None else "—"


def decide(summary):
    final = {r["label"]: r for r in summary if r["stage"] == "final"}
    oracle = [final[f"B5-{arm}"] for arm in ("B2","B3","B4")]
    aa = final["B5-repeat-B5"]
    if all(r["PSNR_fg_beyond_aa_objects"] >= 2 and r["PSNR_fg_exclude_best"] > 0
           and r["PSNR_fg"] > 2*max(abs(aa["PSNR_fg_min"]),abs(aa["PSNR_fg_max"])) for r in oracle):
        return ("Oracle 위치가 세 대조군보다 대체로 우수했다. 2/3 객체 이상에서 각 객체의 A/A 차이를 넘고 "
                "최대 개선 객체를 빼도 평균 PSNR 차이가 양수였다. 조건부 XYZ NCSN 직접 생성을 다음 실험으로 검토할 근거가 있다.")
    if oracle[2]["PSNR_fg_beyond_aa_objects"] < 2:
        return ("이 파일럿에서 Voxel 대비 Oracle의 일관된 PSNR 우위가 확인되지 않았다. "
                "동일 객체의 A/A 차이, 기하 지표, 최종 Gaussian 수를 바탕으로 기존 prior의 개선 여지를 먼저 평가한다.")
    if any(r["PSNR_fg_beyond_aa_objects"] < 2 for r in oracle[:2]):
        return ("무작위 또는 입력 기반 대조를 상대로 Oracle의 일관된 PSNR 우위가 확인되지 않았다. "
                "일부 개선은 점 추가와 단순 공간 보완으로 설명될 수 있으며 A/A 변동에 따른 불확실성이 남는다.")
    return ("Oracle 이득이 A/A 변동폭을 충분히 넘거나 객체 전반에 분포하는 조건을 모두 충족하지 않았다. "
            "객체별 비교와 실행 변동을 먼저 검토한다.")


def report_text(output, config, gpu=None, lpips=None):
    lines = [
        "# Experiment 1-B · Controlled Gaussian Placement Evaluation", "",
        "## 가설과 실제 설정", "",
        "H1은 같은 수의 초기 Gaussian에서 기하 기반 배치와 무작위 배치를 비교한다. H2는 참조 표면 위치와 입력 기반 및 "
        "범주별 Voxel 후보를 비교한다. H3는 방법 간 차이를 동일 B5 한 번의 반복 변동과 대조한다.", "",
        "| 실험군 | 위치 | 추가 초기 행 |", "|---|---|---:|",
    ]
    lines.extend(f"| {a} | {m} | {0 if a=='B1' else COUNT} |" for a,m in zip(ARMS,METHODS,strict=True))
    lines += [
        "", "Experiment 1-A의 6/58뷰 개발 객체 3개, 동일한 600회 상태, seed 0, 1,000회 종료 조건을 확인했다. "
        "A1/A2에 대응하는 B1/B5도 이번 실행의 GPU 결과를 사용한다. 색은 공통 상태 SH DC 중앙값, 정규화 scale .04, opacity .05, "
        "identity quaternion과 higher-order SH 0으로 고정했다. 700, 800, 900, 1,000회 native ADC와 보호·Prior Loss 비활성화를 적용한다. "
        "렌더와 추적은 최종 ADC 이후 상태를 사용한다.", "",
        "## 후보와 CPU 검증", "",
        "B2는 입력 SfM의 canonical 2–98% 분위수와 축별 반폭 여유로 정의한 공통 box에서 seed 0으로 8,192점을 균일 샘플링했다. "
        "B3는 같은 객체의 6뷰 SfM에서 최대 12개 근접 이웃으로 만든 고유 edge의 midpoint다. "
        "각 점의 12번째 이웃 거리 중앙값의 4배 이내 edge를 사용하고, 기존 SfM과 더 먼 midpoint부터 검토하여 국소 공백을 채운다. "
        "B2/B3에 같은 box와 foreground/depth 일관성 필터, SfM·후보 간 .045, 공통 Gaussian 중심과 .015의 정규화 최소 거리를 적용했다. "
        "카메라 안의 투영에 대해서만 기하 모순을 검사한다.", "",
        "B4는 원본 category Voxel 위치를 아카이브 SHA-256과 대조하고, B5는 1-A의 정확한 XYZ를 읽었다. B4/B5는 저장된 순서와 GPU float32 "
        "XYZ를 그대로 사용하며 공통 필터 통과 여부는 감사에 기록한다. B2~B4의 생성에는 현재 객체의 사진측량 참조나 평가 RGB를 사용하지 않았다. "
        "모든 후보 NPZ를 동결한 뒤 B1~B5-repeat을 참조점에 대조했다. B5의 참조에는 평가 뷰가 일부 겹치며, "
        "B5의 점별 precision은 같은 참조에서 샘플링한 결과다. 참조는 사진측량 기반이며 Oracle은 추가 관측을 사용한 진단군이다.", "",
        "체크포인트 해시, 옵티마이저와 RNG payload, 카메라 순서, original/descendant 추적 합성 테스트, "
        "비위치 초기 속성 일치 및 B5/B5-repeat 일치, CPU append의 Adam 행 보존을 확인했다.", "",
        "| 객체 | B5 공통 상자 밖 | B5 기존 기하 필터 불통과 | B2/B4에서 전경 투영 0회 |",
        "|---|---:|---:|---:|",
    ]
    diagnostics = read_json(output / "candidate_audit.json")
    for name in config["objects"]:
        values = diagnostics[name]["candidates"]
        oracle = values["B5"]
        lines.append(f"| {name} | {oracle['outside_input_box']} | {oracle['fails_legacy_geometric_support']} "
                     f"| {values['B2']['no_foreground_projection']}/{values['B4']['no_foreground_projection']} |")
    lines += ["", "전경에 투영할 수 없는 후보를 가시성만으로 제거하지 않았다. 후보 시각화의 하단은 공통 canonical 상자에 맞춰 확대했고 "
              "컬러 PLY에는 전체 점을 저장했다.", "",
        "| 방법 | Chamfer L1↓ | F-score↑ | Unseen recall↑ | Added precision↑ |",
        "|---|---:|---:|---:|---:|",
    ]
    cpu = read_table(output / "cpu_geometry.csv")
    for arm in ARMS[:-1]:
        group = [r for r in cpu if r["arm"] == arm]
        def geom(m):
            return mean(float(r[m]) for r in group) if all(r[m] for r in group) else None
        lines.append("| " + " | ".join([arm, *(fmt(geom(m)) for m in ("chamfer_l1","f_score","unseen_recall","added_precision"))]) + " |")
    lines += [
        "", "객체를 균등 가중했다. Chamfer는 입력 SfM+추가점과 참조의 양방향 평균 최근접 L1 거리 합이다. "
        "F-score와 recall/precision 거리는 기존과 같이 canonical 좌표 .08을 기준으로 판정했다. "
        "기하 점수와 렌더링 점수는 별도로 평가한다. [객체별 기하](cpu_geometry.csv) · [후보 감사](candidate_audit.json)", "",
        "## GPU 결과와 A/A", "",
    ]
    if gpu is None:
        lines += ["GPU 0/18조건. 학습 손실, 최종 렌더, 계보 추적, A/A 변동폭 및 Experiment 2 판단은 실행 대기다."]
    else:
        lines.append(f"LPIPS 상태는 {lpips['status']}이다. {lpips.get('reason', lpips.get('method',''))}.")
        lines += ["", "| 실험군 | 전경 PSNR | 전경 SSIM | LPIPS | 평균 최종 Gaussian 수 |",
                  "|---|---:|---:|---:|---:|"]
        for r in gpu["summary"]:
            if r["stage"] == "final" and r["label"] in ARMS:
                lines.append("| " + " | ".join([r["label"],*(fmt(r[m]) for m in METRICS),
                                                fmt(r["gaussian_count_mean"],1)]) + " |")
        lines += ["", "| 객체 | 비교 | ΔPSNR | ΔSSIM | ΔLPIPS | Δ최종 Gaussian 수 |",
                  "|---|---|---:|---:|---:|---:|"]
        labels = {f"{a}-{b}" for a,b in PAIRS}
        for r in gpu["per_object"]:
            if r["stage"] == "final" and r["label"] in labels:
                lines.append("| " + " | ".join([r["object"],r["label"],*(fmt(r[m]) for m in METRICS),
                                                str(r["gaussian_count"])]) + " |")
        lines += ["", "| 최종 비교 | 평균 ΔPSNR | 중앙값 | 범위 | 개선 객체 | 최대 개선 객체 제외 | A/A 초과 객체 |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for r in gpu["summary"]:
            if r["stage"] == "final" and r["label"] in labels:
                lines.append(f"| {r['label']} | {fmt(r['PSNR_fg'])} | {fmt(r['PSNR_fg_median'])} "
                             f"| {fmt(r['PSNR_fg_min'])} ~ {fmt(r['PSNR_fg_max'])} | {r['PSNR_fg_better_objects']}/3 "
                             f"| {fmt(r['PSNR_fg_exclude_best'])} | {r['PSNR_fg_beyond_aa_objects'] if r['PSNR_fg_beyond_aa_objects'] is not None else '—'} |")
        lines += ["", "| 객체 | 처음 다른 loss step | 처음 다른 parameter 검사 step | 처음 다른 ADC count step | 최종 동일 PNG |",
                  "|---|---:|---:|---:|---:|"]
        for r in gpu["aa_reproducibility"]:
            lines.append(f"| {r['object']} | {r['first_loss_difference'] or '—'} | "
                         f"{r['first_sampled_parameter_difference'] or '—'} | {r['first_adc_count_difference'] or '—'} "
                         f"| {r['final_png_digest_matches']}/58 |")
        lines += ["", "A/A는 동일 체크포인트, 후보 및 초기 상태에서 실행한 한 쌍이다. parameter 검사는 601~605회와 이후 25회마다 이루어지며 "
                  "초기 해시도 비교한다. 같은 seed로 남는 GPU 차이의 관측치이며 분산을 추정하기에는 반복 수가 부족하다. "
                  "A/A 초과 객체 수는 방법 개선량이 해당 객체의 절대 A/A 차이보다 큰 경우를 센다. "
                  "초기 128점은 통제했으며 최종 수는 ADC 경로의 영향을 받는다. 최종 Gaussian 수와 지표의 연관은 인과 효과를 추정하지 않는다. "
                  "기하·Gaussian 수와 렌더 점수의 객체별 Spearman 계수는 각 4개 배치군의 기술 통계다.", "",
                  "[집계](summary.csv) · [A/A 상세](aa_reproducibility.csv) · [기하 및 렌더 순위](geometry_render_relationship.csv) "
                  "· [후손 및 생존](gaussian_survival.csv) · [Pruning](pruning_events.csv)", "",
                  "## Experiment 2 판단", "", decide(gpu["summary"]),
                  "후속 학습은 연구 방향 협의 후 별도로 결정한다."]
    lines += ["", "[재현 방법](REPRODUCE.md) · [CPU 사전 검증](cpu_preflight.log)"]
    return "\n".join(lines)+"\n"


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare","gpu","analyze"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    require(output.is_relative_to(RUNS) and output != RUNS, "Use an experiment directory below runs/")
    np = configure_local_dependencies()
    import torch
    from scene.dataset_readers import readColmapSceneInfo

    torch.set_num_threads(1)
    reader = partial(readColmapSceneInfo, llffhold=0)
    if args.phase == "prepare":
        output.mkdir(parents=True, exist_ok=False)
        with (output / "cpu_preflight.log").open("x", buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
            try:
                print(f"CPU-only prepare: Python {sys.version.split()[0]}, NumPy {np.__version__}, Torch {torch.__version__}")
                config = prepare(np, torch, output, reader)
                (output / "REPORT.md").write_text(report_text(output, config), encoding="utf-8")
            except Exception:
                traceback.print_exc()
                raise
        print(f"CPU preparation passed: {output / 'cpu_preflight.log'}")
    elif args.phase == "gpu":
        require((output / "config.json").is_file(), f"Missing prepared config: {output / 'config.json'}")
        require(torch.cuda.is_available(), "Run gpu in the user CUDA terminal")
        gpu(np, torch, output, reader)
    else:
        analyze(np, output, rescore=True)


if __name__ == "__main__":
    main()
