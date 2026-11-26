"""Exploratory 6-view 3DGS rendering from frozen final E gate proposals."""
from argparse import ArgumentParser
from collections import defaultdict
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from statistics import mean
from time import perf_counter
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile
import traceback

import co3d_e2_final_e_gate as inputs
import co3d_oracle_xyzrgb as oracle
import co3d_oracle_placement_exp1b as placement
import co3d_shape_prior_render as attributes
from co3d_e2_data import archive_metadata, frame_from_arrays
from co3d_toybus import make_scene, materialize, open_parts, select_frames, verify_scene
from final_validation_gpu import checked_stage
from final_validation_report import pixels
from co3d_shape_prior_pilot import metrics

base = inputs.base
np, torch = inputs.np, inputs.torch
GATE = inputs.OUT
OUT = base.OUT / "exploratory_e_render"
ARMS = ("vanilla", "random", "deficit_voxel", "conditional_E")
LEGACY_RUNNER_SHA256 = "69f4285a244a6d0b8bc36eb6e1d2491151c7ab236f66666487df56842a747b14"
SCENE_FLAGS = ("-i", "images_4", "--eval", "-r", "1", "--data_device", "cpu")


class RenderControl(placement.PlacementControl):
    def evaluate(self, scene, model, stage):
        if stage != "final_without_oracle_lineages":
            super().evaluate(scene, model, stage)


def prepare_scene(folder, entry, frames, members, reader):
    data = folder / "data"
    for sub in ("images_4", "masks"):
        (data / sub).mkdir(parents=True)
    train = sorted(entry["views"])
    excluded = set(entry["views24"])
    if len(set(train)) != 6 or len(excluded) != 24 or not set(train) <= excluded:
        raise ValueError("Invalid nested camera split")
    available = sorted(set(frames) - excluded)
    if not available:
        raise ValueError(f"No held-out evaluation images: {entry['object']}")
    desired = min(40, len(available))
    selected = select_frames(available, desired)
    intrinsics, poses, rejected = {}, {}, {}

    def load_frame(view):
        loaded, intr, pose, _, _ = materialize(np, members, frames[view], data, len(poses) + 1)
        if loaded != view:
            raise ValueError("Materialized view differs")
        intrinsics[intr.id] = intr
        poses[view] = pose

    for view in train:
        load_frame(view)
    test = []

    def try_evaluation_frame(view):
        try:
            load_frame(view)
        except ValueError as error:
            if not str(error).startswith("Too little visible foreground:"):
                raise
            rejected[view] = str(error)
            return False
        test.append(view)
        return True

    for view in selected:
        try_evaluation_frame(view)
    positions = {view: i for i, view in enumerate(available)}
    remaining = set(available) - set(selected)
    replacements = {}
    for missing in tuple(rejected):
        for view in sorted(remaining, key=lambda v: (abs(positions[v] - positions[missing]), v)):
            remaining.remove(view)
            if try_evaluation_frame(view):
                replacements[missing] = view
                break
    if not test:
        raise ValueError(f"No valid held-out evaluation images: {entry['object']}")
    test.sort()
    with np.load(base.checked(entry["observation"])) as saved:
        np.testing.assert_array_equal(saved["views"], train)
        xyz, rgb = saved["world"].astype(np.float32), saved["rgb"]
    scene = folder / "scene"
    make_scene(scene, xyz, intrinsics, poses, train, test, colors=rgb, data=data)
    extent = verify_scene(np, reader, scene, train, test, xyz, rgb)
    base.write_json(folder / "scene.json", {"train": train, "test": test, "extent": extent,
                                            "heldout_requested": desired, "rejected": rejected,
                                            "replacements": replacements})


def common_checkpoint(folder, scene, config):
    checkpoint = folder / "common.pth"
    control = oracle.ForkControl(np, torch, checkpoint, torch.cuda.current_device())
    started = perf_counter()
    oracle.run_upstream("train.py", (
        "-s", scene, "-m", folder / "model", *SCENE_FLAGS, "--disable_viewer",
        "--seed", config["seed"], "--iterations", oracle.END, "--test_iterations", -1,
        "--save_iterations", -1, "--checkpoint_iterations", oracle.END,
    ), init_globals={"fork_control": control})
    torch.cuda.synchronize()
    if len(control.views) != oracle.FORK or not checkpoint.is_file():
        raise ValueError("Common 600-step checkpoint incomplete")
    base.write_json(folder / "common.json", {"checkpoint": base.file_record(checkpoint),
                                            "seconds": perf_counter() - started,
                                            "training_views": control.views})


def render_arm(folder, arm, record, cfg, targets, perceptual, native, xyz):
    count = 0 if xyz is None else len(xyz)
    with ExitStack() as stack:
        stack.enter_context(patch.object(placement, "PlacementControl", RenderControl))
        if count:
            candidate = folder / "world_candidates.npz"
            np.savez_compressed(candidate, B3=xyz, B5=xyz)
            record = dict(record, candidates=base.file_record(candidate))
            stack.enter_context(patch.multiple(placement, COUNT=count, PLACEMENT=("B3", "B5"),
                                               ARMS=("B1", "B3", "B5-repeat")))
            stack.enter_context(patch.object(attributes, "COUNT", count))
            stack.enter_context(patch.object(oracle, "COUNT", count))
        else:
            # PlacementControl expects a candidate archive even for its no-insertion arm.
            candidate = folder / "empty.npz"
            np.savez_compressed(candidate, xyz=np.empty((0,3), dtype=np.float32))
            record = dict(record, candidates=base.file_record(candidate))
            stack.enter_context(patch.object(placement, "initial_attributes", return_value={"B1": None}))
        start = perf_counter()
        placement.train_arm(np, torch, folder, "B3" if count else "B1",
                            record, cfg, targets, perceptual, native)
        base.write_json(folder / "wall_time.json", {"seconds": perf_counter()-start})


def panel(path, data, arms, views):
    from PIL import Image, ImageDraw
    thumb = (240, 180)
    labels = ("Ground truth", *ARMS)
    header = 22
    canvas = Image.new("RGB", (len(labels)*thumb[0], len(views)*(thumb[1]+header)))
    draw = ImageDraw.Draw(canvas)
    for row, view in enumerate(views):
        images = [data / "images_4" / view, *(arms[a]/"final"/view for a in ARMS)]
        for col, (label, image) in enumerate(zip(labels, images, strict=True)):
            x,y = col*thumb[0],row*(thumb[1]+header)
            draw.text((x+4,y+3), f"{label} · {view}", fill="white")
            with Image.open(image) as img:
                canvas.paste(img.convert("RGB").resize(thumb), (x,y+header))
    canvas.save(path)


def run(out, reader):
    gate_record = base.file_record(GATE/"gate.json")
    if base.read(GATE/"completion.json")["status"] != "complete":
        raise ValueError("Frozen geometry evaluation is incomplete")
    gate_config = base.read(GATE/"config.json")
    manifest_path = base.checked(gate_config["manifest"])
    manifest = base.read(manifest_path)["objects"]
    val = {r["object"]:r for r in manifest if r["split"]=="validation"}
    if len(val) != 10 or list(val) != gate_config["objects"] or gate_config["protocol"] != base.PROTOCOL:
        raise ValueError("Validation object order or gate protocol differs")
    frozen = {(x["object"], x["seed"], x["arm"]):x["proposal"]
              for x in base.read(GATE/"frozen_proposals.json")}
    candidates = {}
    budgets = []
    for name in val:
        for seed in base.PROTOCOL["evaluation_seeds"]:
            groups = {}
            for arm in ARMS[1:]:
                with np.load(base.checked(frozen[name,seed,arm])) as pool:
                    xyz = pool["xyz"]
                if (xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz)>base.K
                        or not np.isfinite(xyz).all() or len(np.unique(xyz,axis=0))!=len(xyz)):
                    raise ValueError(f"Invalid frozen proposals: {name}/{seed}/{arm}")
                groups[arm] = xyz
            count = min(map(len,groups.values()))
            budgets.append(dict(object=name,seed=seed,matched=count,
                                **{f"available_{arm}":len(xyz) for arm,xyz in groups.items()}))
            candidates[name,seed] = {arm: xyz[:count] for arm,xyz in groups.items()}
    base.csv_rows(out/"candidate_budget.csv",budgets)
    from arguments import OptimizationParams
    parser = ArgumentParser()
    opt = OptimizationParams(parser)
    cfg = dict(seed=0, optimization=vars(opt.extract(parser.parse_args(["--iterations",str(oracle.END)]))),
               scene_flags=list(SCENE_FLAGS), white_background=False, train_test_exp=False)
    cfg["schedule"] = oracle.schedule(cfg["optimization"])
    perceptual, lpips = oracle.lpips_model(torch)
    runtime = oracle.environment(np,torch)
    config = dict(cfg, arms=list(ARMS), objects=list(val), split="validation", seeds=base.PROTOCOL["evaluation_seeds"],
                  fork=oracle.FORK, end=oracle.END, gate_preserved=gate_record,
                  geometry_gate_passed=base.read(GATE/"gate.json")["results"]["conditional_E"]["validation_e3_geometry_gate"],
                  frozen_proposals=base.file_record(GATE/"frozen_proposals.json"), manifest=gate_config["manifest"],
                  runner=base.file_record(Path(__file__).resolve()), gpu=runtime["gpu"], torch=runtime["torch"], LPIPS=lpips,
                  budget="prefix of each frozen accepted list, truncated to minimum per object/seed",
                  test="up to 40 evenly spaced sorted calibrated frames outside all 24 source views",
                  geometry="full Gaussian set versus fixed 24-view deficit target in original E2 canonical frame",
                  init=dict(rgb="common checkpoint SH DC median", normalized_scale=.04, opacity=.05,
                            rotation="identity", higher_SH=0))
    conf = out/"config.json"
    policy = "Skip only held-out frames below the foreground minimum and use the nearest unused valid frame outside the 24 inputs."
    if conf.exists():
        previous = base.read(conf)
        if previous != config:
            prior_runner = previous.get("runner", {})
            if (prior_runner.get("sha256") != LEGACY_RUNNER_SHA256
                    or previous != dict(config, runner=prior_runner)):
                raise ValueError("Existing configuration differs. Choose a fresh output.")
            # Existing stages used the same training protocol and passed the foreground
            # check. Retain their immutable config and completion fingerprints.
    else:
        base.write_json(conf,config)
    fingerprint = oracle.sha256(conf)
    base.write_json(out/"recovery.json", {"runner":config["runner"], "stage_config_sha256":fingerprint,
                                         "heldout_policy":policy})
    from scene import sceneLoadTypeCallbacks
    rows, renders, geo, splits, common_rows = [], [], [], [], []
    split_audit = {}
    comparisons = out/"comparisons"
    comparisons.mkdir(exist_ok=True)
    with ExitStack() as stack:
        members = open_parts(stack)
        frames = archive_metadata(members,set(val))
        stack.enter_context(patch.dict(sceneLoadTypeCallbacks, {"Colmap": reader}))
        for name,entry in val.items():
            root = out/name
            (root/"input").mkdir(parents=True,exist_ok=True)
            setup = checked_stage(root/"input",fingerprint,
                                  lambda p:prepare_scene(p,entry,frames[name],members,reader))
            scene,data = setup/"scene",setup/"data"
            split = base.read(setup/"scene.json")
            test = split["test"]
            split_audit[name] = split
            base.write_json(out/"evaluation_frames.json",split_audit)
            if set(test) & set(entry["views24"]):
                raise ValueError("Evaluation image overlaps the 24-view target inputs")
            splits.extend(dict(object=name,view=v,role=role) for role in ("train","test") for v in split[role])
            (root/"common").mkdir(exist_ok=True)
            common = checked_stage(root/"common",fingerprint,lambda p:common_checkpoint(p,scene,cfg))
            shared = base.read(common/"common.json")
            if set(shared["training_views"]) != set(split["train"]):
                raise ValueError("Unexpected common training cameras")
            common_rows.append({"object":name,"seconds":shared["seconds"]})
            state = oracle.load_common(torch,base.checked(shared["checkpoint"]),"cpu")
            replay = oracle.checkpoint_audit(np,torch,state,split["train"],split["extent"])["continuation_order"]
            with np.load(base.checked(entry["observation"])) as observed:
                frame = frame_from_arrays(observed)
            record = {"scene":str(scene.relative_to(base.ROOT)), "checkpoint":shared["checkpoint"],
                      "scale":frame.scale,"continuation_order":replay}
            targets = {v:(pixels(np,data/"images_4"/v),oracle.load_mask(data/"masks"/v)) for v in test}
            (root/"vanilla").mkdir(exist_ok=True)
            vanilla = checked_stage(root/"vanilla",fingerprint,
                                    lambda p:render_arm(p,"vanilla",record,cfg,targets,perceptual,None,None))
            native = oracle.load_common(torch,vanilla/"density_rng.pth","cpu")
            if list(native) != cfg["schedule"]["density"]:
                raise ValueError("Incompatible Vanilla ADC replay")
            results = {}
            for seed in config["seeds"]:
                paths = {"vanilla":vanilla}
                groups = candidates[name,seed]
                for arm, local in groups.items():
                    if not len(local):
                        # A zero common budget is equivalent to Vanilla for all arms.
                        paths[arm] = vanilla
                        continue
                    directory = root/f"seed_{seed}"/arm
                    directory.mkdir(parents=True,exist_ok=True)
                    xyz = frame.world(local).astype(np.float32)
                    paths[arm] = checked_stage(directory,fingerprint,lambda p:
                        render_arm(p,arm,record,cfg,targets,perceptual,native,xyz))
                results[seed] = paths
                panel(comparisons/f"{name}_seed{seed}.jpg",data,paths,
                      select_frames(test,min(3,len(test))))
            # Open 24-view reference coordinates only after this object's arm optimizations.
            with np.load(base.checked(entry["target"])) as saved:
                reference = saved["target"]
            initial = frame.canonical(state["gaussian"][1].detach().numpy())
            for seed, paths in results.items():
                for arm,path in paths.items():
                    result = base.read(path/"metrics.json")
                    local = (np.empty((0,3),np.float32) if arm=="vanilla" else candidates[name,seed][arm])
                    if result["append_counts"][1]-result["append_counts"][0] != len(local):
                        raise ValueError("Actual insertion count differs from frozen budget")
                    final = [r for r in result["per_view"] if r["stage"]=="final"]
                    if [r["view"] for r in final]!=test:
                        raise ValueError("Final evaluation view list differs")
                    last = result["survival"][-1]
                    role = dict(object=name,seed=seed,arm=arm)
                    for view in result["per_view"]:
                        renders.append(dict(role,**view))
                    rows.append(dict(role,inserted=len(local),final_gaussians=last["total_gaussians"],
                                     original_survival=last["original_survival_fraction"],
                                     lineage_survival=last["lineage_survival_fraction"],
                                     training_seconds=result["training_seconds"],
                                     arm_wall_seconds=base.read(path/"wall_time.json")["seconds"],
                                     reused_vanilla=path==vanilla,
                                     **{key:mean(r[key] for r in final) if all(r[key] is not None for r in final)
                                        else None for key in oracle.METRICS}))
                    with np.load(base.checked(result["artifacts"]["lineage"])) as lineage:
                        final_xyz = frame.canonical(lineage["xyz"])
                    # Derive the immediate cloud from the audited 600-step fork and exact appended rows.
                    appended = frame.canonical(frame.world(local).astype(np.float32))
                    for stage,xyz in (("immediate",np.concatenate((initial,appended))),("final",final_xyz)):
                        values = metrics(np,reference,xyz,np.empty((0,3)),np.zeros(len(reference),bool))
                        geo.append(dict(role,stage=stage,gaussians=len(xyz),
                                        **{k:values[k] for k in ("precision","recall","chamfer_l1","f_score")}))
    by_object = defaultdict(list)
    for row in rows:
        by_object[row["object"],row["arm"]].append(row)
    object_rows = []
    for (name,arm),rr in by_object.items():
        fields = (*oracle.METRICS,"final_gaussians","original_survival","lineage_survival")
        object_rows.append(dict(object=name,arm=arm,**{
            k:mean(r[k] for r in rr if r[k] is not None) if any(r[k] is not None for r in rr) else None
            for k in fields}))
    for filename, data in (("per_seed.csv",rows),("per_object.csv",object_rows),("per_view.csv",renders),
                           ("geometry.csv",geo),("splits.csv",splits),("common_time.csv",common_rows)):
        base.csv_rows(out/filename,data)
    base.checked(gate_record)
    return len(rows)


def main():
    from scene.dataset_readers import readColmapSceneInfo
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=OUT)
    out = parser.parse_args().output.resolve()
    if not out.is_relative_to(base.ROOT/"runs") or out == base.ROOT/"runs":
        parser.error("Use a dedicated output directory below runs/")
    if not torch.cuda.is_available():
        parser.error("Run in the user GPU terminal")
    out.mkdir(parents=True,exist_ok=True)
    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    started = perf_counter()
    status,count = "failed",0
    try:
        count = run(out,partial(readColmapSceneInfo,llffhold=0))
        status = "complete"
    except BaseException:
        (out/"failure.log").write_text(traceback.format_exc())
        raise
    finally:
        base.write_json(out/"completion.json",dict(status=status,rows=count,seconds=perf_counter()-started))
        with ZipFile(out/"rendering_analysis_bundle.zip","w",ZIP_DEFLATED) as pack:
            for path in sorted(out.iterdir()):
                if path.suffix in (".csv",".json",".log"):
                    pack.write(path,path.name)
            for path in sorted((out/"comparisons").glob("*.jpg")):
                pack.write(path,str(path.relative_to(out)))


if __name__=="__main__":
    main()
