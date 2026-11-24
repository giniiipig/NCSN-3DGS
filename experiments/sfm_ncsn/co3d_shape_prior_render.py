"""Prepare and render the 6-view toybus shape-prior pilot from a common 3DGS fork."""

from argparse import ArgumentParser
from contextlib import redirect_stderr, redirect_stdout
from functools import partial
import json
from pathlib import Path
from statistics import mean
from time import perf_counter
from unittest.mock import patch

from co3d_shape_prior_pilot import COUNT, load_mask
from co3d_toybus import (
    OUTPUT as TRANSFER, ROOT, SIZE, configure_local_dependencies, make_scene, masked_scores,
    verify_scene, write_json,
)
from final_validation import environment, file_record, sha256
from final_validation_gpu import checked_stage
from final_validation_report import pixels, write_table
from guided_densification import END, FORK, ForkControl, load_common, run_upstream, tensors_from_capture
from midpoint_opacity_pilot import OpacityControl, surviving_rows

ARMS = ("A", "R", "V", "T")


class RenderForkControl(ForkControl):
    def after_step(self, iteration, scene, model, stack, indices):
        stop = super().after_step(iteration, scene, model, stack, indices)
        if stop:
            scene.save(iteration)
        return stop


def prepare(np, source, output, reader):
    from scene.colmap_loader import read_extrinsics_text, read_intrinsics_text

    geometry = json.loads((source / "results.json").read_text())
    if not any(geometry["geometry_gate"].values()):
        raise ValueError("No shape prior passed the CPU geometry criterion")
    manifest = json.loads((source / "config.json").read_text())
    objects = {}
    for name, record in manifest["validation"].items():
        if record["status"] != "selected":
            continue
        train, test = sorted(record["input"]), record["heldout"]
        if len(train) != 6 or len(set(train)) != 6 or set(train) & set(test):
            raise ValueError(f"Invalid camera split {name}")
        source_folder = TRANSFER / "objects" / name
        sparse = source_folder / "scene/sparse/0"
        intr = read_intrinsics_text(sparse / "cameras.txt")
        poses = {cam.name: cam for cam in read_extrinsics_text(sparse / "images.txt").values()}
        obj = output / name
        obj.mkdir()
        with np.load(source / name / "observed.npz") as cloud:
            make_scene(obj / "scene", cloud["xyz"], intr, poses, train, test,
                       colors=cloud["rgb"], data=source_folder / "data")
            verify_scene(np, reader, obj / "scene", train, test, cloud["xyz"], cloud["rgb"])
        proposal = source / name / "seed_0_proposals.npz"
        with np.load(proposal) as candidates:
            if set(candidates.files) != set(ARMS[1:]) or not all(
                candidates[arm].shape == (COUNT, 3) and np.isfinite(candidates[arm]).all()
                for arm in ARMS[1:]
            ):
                raise ValueError(f"Expected {COUNT} valid positions per addition arm for {name}")
        objects[name] = {"train": train, "test": test, "frame_scale": record["frame"]["scale_world"],
                         "proposal": file_record(proposal)}
    if len(objects) != 3:
        raise ValueError("Expected three CPU development objects")
    write_json(output / "config.json", {"objects": objects, "seed": 0, "fork": FORK, "end": END,
                                       "extra_opacity": .05, "extra_scale_normalized": .04,
                                       "source": file_record(source / "config.json")})


def new_attributes(np, parents, frame_scale):
    shapes = {k: (COUNT, *v.shape[1:]) for k, v in parents.items() if k != "xyz"}
    arrays = {k: np.zeros(shape, dtype=np.float32) for k, shape in shapes.items()}
    # Constant input-derived median colour and footprint hold attributes fixed when testing positions.
    arrays["f_dc"][:] = np.median(parents["f_dc"].detach().numpy(), axis=0)
    arrays["scaling"][:] = np.log(.04 * frame_scale)
    arrays["rotation"][:, 0] = 1.
    arrays["opacity"][:] = np.log(.05 / .95)
    return arrays


def render_object(np, torch, out, scene, source_masks, reader, record):
    from scene import GaussianModel, sceneLoadTypeCallbacks

    device = torch.cuda.current_device()
    archived = record.get("archived_fork")
    checkpoint = ROOT / archived["checkpoint"]["path"] if archived else out / "common.pth"

    def train(folder, control, save_at):
        started = perf_counter()
        run_upstream("train.py", (
            "-s", scene, "-m", folder / "model", "-i", "images_4", "--eval", "-r", 1,
            "--data_device", "cpu", "--disable_viewer", "--seed", 0, "--iterations", END,
            "--test_iterations", -1, "--save_iterations", save_at, "--checkpoint_iterations", END,
        ), init_globals={"fork_control": control})
        torch.cuda.synchronize()
        return perf_counter() - started

    def render(folder, step):
        model = folder / "model"
        run_upstream("render.py", ("-m", model, "--iteration", step, "--skip_train"))
        path = model / "test" / f"ours_{step}"
        rows = {}
        for index, view in enumerate(record["test"]):
            filename = f"{index:05d}.png"
            target = pixels(np, scene / "images_4" / view)
            np.testing.assert_array_equal(pixels(np, path / "gt" / filename), target)
            prediction = pixels(np, path / "renders" / filename)
            mask = load_mask(source_masks / view)
            psnr, ssim = masked_scores(np, prediction, target, mask)
            rows[view] = {"PSNR_fg": psnr, "SSIM_fg": ssim}
        return rows

    backup = GaussianModel.prune_points
    phases, orders = {}, []
    with patch.dict(sceneLoadTypeCallbacks, {"Colmap": reader}):
        if archived:
            metrics_path = ROOT / archived["metrics"]["path"]
            if (sha256(checkpoint) != archived["checkpoint"]["sha256"]
                    or sha256(metrics_path) != archived["metrics"]["sha256"]):
                raise ValueError("Archived fork files changed after preparation")
            phases["FORK"] = json.loads(metrics_path.read_text())["phases"]["FORK"]
            if set(phases["FORK"]["per_view"]) != set(record["test"]):
                raise ValueError("Archived fork test cameras differ")
        else:
            common = RenderForkControl(np, torch, checkpoint, device)
            common_seconds = train(out / "common", common, -1)
            if len(common.views) != FORK or set(common.views) != set(record["train"]):
                raise ValueError("Wrong common 6-view training sequence")
            phases["FORK"] = {"training_seconds": common_seconds, "per_view": render(out / "common", FORK)}
        state = load_common(torch, checkpoint, "cpu")
        if state["iteration"] != FORK or state["cuda_rng"] is None:
            raise ValueError("Common GPU fork state is incomplete")
        attrs = new_attributes(np, tensors_from_capture(state["gaussian"]), record["frame_scale"])
        native = None
        proposal_file = ROOT / record["proposal"]["path"]
        if sha256(proposal_file) != record["proposal"]["sha256"]:
            raise ValueError("CPU proposal file changed after preparation")
        with np.load(proposal_file) as positions:
            for label in ARMS:
                arm = out / label
                arm.mkdir()
                arrays = None if label == "A" else dict(attrs, xyz=positions[label].astype(np.float32))
                control = OpacityControl(np, torch, checkpoint, device, load_common(torch, checkpoint, "cpu"),
                                         arrays, native)

                def track_prune(model, prune_mask):
                    control.rows = surviving_rows(control.rows, prune_mask)
                    return backup(model, prune_mask)

                with (arm / "run.log").open("x") as log, redirect_stdout(log), redirect_stderr(log):
                    with patch.object(GaussianModel, "prune_points", track_prune):
                        elapsed = train(arm, control, END)
                    per_view = render(arm, END)
                if native is None:
                    native = control.native_rng
                before, after = control.counts
                if after-before != (0 if label == "A" else COUNT) or len(control.views) != END-FORK:
                    raise ValueError("Arm point budget or continuation length differs")
                if [event["iteration"] for event in control.density] != list(native):
                    raise ValueError("Native densification schedule differs across arms")
                orders.append(control.views)
                phases[label] = {"training_seconds": elapsed, "per_view": per_view,
                                 "immediate_input": control.immediate,
                                 "new_rows_surviving_after_final_prune": int(control.rows.sum()),
                                 "gaussians_after_final_prune": len(control.rows), "density": control.density}
    if any(order != orders[0] for order in orders) or set(orders[0]) != set(record["train"]):
        raise ValueError("Continuation training views differ across arms")
    for result in phases.values():
        result.update({metric: mean(r[metric] for r in result["per_view"].values())
                       for metric in ("PSNR_fg", "SSIM_fg")})
    write_json(out / "metrics.json", {"phases": phases, "common_checkpoint": file_record(checkpoint),
                                     "identical_camera_order": True})


def gpu(np, torch, output, reader):
    cfg = output / "config.json"
    settings = json.loads(cfg.read_text())
    runtime = environment(np, torch)
    write_json(output / "gpu_environment.json", runtime)
    fingerprint = ":".join([sha256(cfg), sha256(Path(__file__)), runtime["gpu"], torch.__version__])
    rows = []
    for name, record in settings["objects"].items():
        obj = output / name
        masks = TRANSFER / "objects" / name / "data/masks"
        attempt = checked_stage(obj, fingerprint, lambda out: render_object(
            np, torch, out, obj / "scene", masks, reader, record))
        phases = json.loads((attempt / "metrics.json").read_text())["phases"]
        for label, item in phases.items():
            rows.append({"object": name, "arm": label,
                         **{m: item[m] for m in ("PSNR_fg", "SSIM_fg", "training_seconds")}})
    write_table(output / "per_object.csv", rows)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "gpu"))
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    np = configure_local_dependencies()
    import torch
    from scene.dataset_readers import readColmapSceneInfo

    torch.set_num_threads(1)
    reader = partial(readColmapSceneInfo, llffhold=0)
    output = args.output.resolve()
    if args.phase == "prepare":
        if args.source is None:
            parser.error("prepare requires --source")
        output.mkdir(parents=True, exist_ok=False)
        prepare(np, args.source.resolve(), output, reader)
    else:
        if not torch.cuda.is_available():
            parser.error("Run GPU phase in the user CUDA terminal")
        gpu(np, torch, output, reader)


if __name__ == "__main__":
    main()
