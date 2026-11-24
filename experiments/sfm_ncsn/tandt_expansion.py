"""Train an expanded NCSN on Tanks and Temples Training and evaluate held-out scenes."""
from argparse import ArgumentParser
from functools import partial
from pathlib import Path
from statistics import mean, stdev
import shutil
import sys
import tarfile
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from final_transfer import ARCHIVE, fit_dsm, frame_from_input, initialization, pools, sparse_inputs
from final_suite import train as train_teacher
from final_validation import ROOT, SEEDS, configure_local_dependencies, environment, file_record, json_file, make_scene, sha256, verify_scene, write_json
from final_validation_gpu import checked_stage, train_arm
from final_validation_report import paired_rows, read_group, write_table
from outdoor_transfer import OUTPUT as OUTDOOR
from run_bonsai_sparse_colmap import sift_points

OUTPUT = ROOT / "runs/tandt_ncsn_training_expansion_20261123"
ARCHIVES = ROOT / "data/tanks_and_temples/nerfbaselines"
TRAINING = ("barn", "caterpillar", "church", "courthouse", "ignatius", "meetingroom", "truck")
TEST = ("family", "francis", "horse", "lighthouse", "m60", "panther", "playground", "train",
        "auditorium", "ballroom", "courtroom", "museum", "palace", "temple")
CAMERA_FILES = ("cameras.bin", "images.bin")


def unpack(name, destination, for_teacher):
    options = set(CAMERA_FILES) | ({"points3D.bin"} if for_teacher else set())
    archive_path = ARCHIVES / f"{name}_2down.tar.gz"
    with tarfile.open(archive_path, "r|gz") as archive:
        for member in archive:
            parts = Path(member.name).parts
            if not member.isfile() or len(parts) != 3 or parts[0] != name:
                continue
            _, kind, filename = parts
            if kind == "sparse" and filename in options:
                output = destination / "sparse/0" / filename
            elif kind == "images_2" and Path(filename).suffix.lower() in (".jpg", ".jpeg", ".png"):
                output = destination / "images_4" / filename
            else:
                continue
            output.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as source:
                if output.exists():
                    if output.stat().st_size != member.size:
                        raise ValueError(f"Incomplete existing source: {output}")
                    continue
                with output.open("xb") as stream:
                    shutil.copyfileobj(source, stream)


def context(np, data, train_names=None, original=None):
    from PIL import Image
    from ncsn.geometry import PinholeCamera
    from scene.colmap_loader import read_extrinsics_binary, read_intrinsics_binary

    sparse = data / "sparse/0"
    binary = (sparse / "images.bin").exists()
    if binary:
        intrinsics = read_intrinsics_binary(sparse / "cameras.bin")
        registered = {row.name: row for row in read_extrinsics_binary(sparse / "images.bin").values()}
    else:
        from scene.colmap_loader import read_extrinsics_text, read_intrinsics_text
        intrinsics = read_intrinsics_text(sparse / "cameras.txt")
        registered = {row.name: row for row in read_extrinsics_text(sparse / "images.txt").values()}
    names = sorted(registered)
    test = names[::8] if binary else (sparse / "test.txt").read_text().splitlines()
    eligible = sorted(set(names) - set(test))
    if len(eligible) < 8:
        raise ValueError(f"Too few registered images: {data}")
    train = train_names or [eligible[i] for i in np.linspace(0, len(eligible) - 1, 8, dtype=int)]
    if len(set(train)) != 8 or set(train) & set(test):
        raise ValueError(f"Invalid split: {data}")
    cameras, resolution = [], None
    for name in [*train, *test, *(sorted(set(eligible) - set(train)) if binary else [])]:
        image = registered[name]
        with Image.open(data / "images_4" / name) as rgb:
            if resolution is None:
                resolution = rgb.size
            if rgb.size != resolution:
                raise ValueError(f"Mixed resolution: {data} / {name}")
            if name in train:
                cameras.append(PinholeCamera.from_colmap(intrinsics[image.camera_id], image, rgb.size))
    if original is None:
        xyz, rgb, *_ = sift_points(np, train, cameras, data=data)
    else:
        xyz, rgb = original
    return {"xyz": xyz, "rgb": rgb, "cameras": cameras, "frame": frame_from_input(np, xyz, cameras),
            "intrinsics": intrinsics, "registered": registered, "train": train, "test": test, "dense": eligible,
            "resolution": list(resolution)}


def prepare(np, torch, reader):
    workspace = OUTPUT / "prepared"
    workspace.mkdir(exist_ok=True)
    for name in (*TRAINING, *TEST):
        folder = workspace / name
        done = folder / "config.json"
        if done.is_file():
            continue
        data = folder / "data"
        unpack(name, data, name in TRAINING)
        target = context(np, data)
        scene = folder / "scene"
        if name in TRAINING:
            # The benchmark package already contains undistorted images and COLMAP calibration.
            if not (data / "sparse/0/points3D.bin").is_file():
                raise FileNotFoundError(data / "sparse/0/points3D.bin")
            scene = data
        else:
            make_scene(scene, target["xyz"], target["intrinsics"], target["registered"],
                       target["train"], target["test"], colors=target["rgb"], data=data)
            verify_scene(np, reader, scene, target["train"], target["test"], target["xyz"], target["rgb"])
        np.savez_compressed(folder / "sfm.npz", xyz=target["xyz"], rgb=target["rgb"])
        write_json(done, {"scene": str(scene.relative_to(ROOT)), "raw": str(data.relative_to(ROOT)),
                          "train": target["train"], "test": target["test"], "dense": target["dense"],
                          "resolution": target["resolution"], "points": len(target["xyz"]),
                          "archive": file_record(ARCHIVES / f"{name}_2down.tar.gz")})
        print(f"{name}: {len(target['xyz'])} points; 8 input / {len(target['test'])} holdout", flush=True)
    write_json(workspace / "completion.json", {"training": TRAINING, "heldout": TEST,
                                               "environment": environment(np, torch)})


def prepared_context(np, name):
    directory = OUTPUT / "prepared" / name
    config = json_file(directory / "config.json")
    with np.load(directory / "sfm.npz") as pack:
        target = context(np, ROOT / config["raw"], config["train"], (pack["xyz"], pack["rgb"]))
    return config, target


def original_teachers(np, plan):
    teachers = {}
    with ZipFile(ARCHIVE) as archive:
        for name, item in plan["source_teachers"].items():
            path = ROOT / item["path"]
            if sha256(path) != item["sha256"]:
                raise ValueError(f"Teacher changed: {name}")
            frame = sparse_inputs(np, archive, OUTPUT / "source_inputs", name)["frame"]
            teachers[name] = path, frame
    return teachers


def fit_score(np, torch, label, teachers, fingerprint, settings):
    directory = OUTPUT / "models" / label
    directory.mkdir(parents=True, exist_ok=True)

    def fit(attempt):
        train, val, ids = [], [], {}
        for name, (path, frame) in teachers.items():
            a, b, rows = pools(np, path, frame, settings["train_points"] // len(teachers),
                               settings["validation_points"] // len(teachers), 0)
            train.append(a)
            val.append(b)
            ids[name] = rows
        network, trace, seconds = fit_dsm(torch, np.stack(train), np.stack(val), steps=settings["updates"])
        torch.save(network.state_dict(), attempt / "score.pth")
        np.savez_compressed(attempt / "source_ids.npz", **ids)
        write_json(attempt / "results.json", {"sources": {name: file_record(path)
                                                          for name, (path, _) in teachers.items()},
                                               "trace": trace, "seconds": seconds,
                                               "checkpoint": file_record(attempt / "score.pth")})

    return checked_stage(directory, fingerprint, fit)


def gpu(np, torch, reader, phase):
    if phase != "baseline" and not torch.cuda.is_available():
        raise SystemExit("This phase requires the user CUDA terminal.")
    plan = json_file(OUTPUT / "plan.json")
    models = OUTPUT / "models"
    models.mkdir(exist_ok=True)
    runtime = environment(np, torch)
    write_json(OUTPUT / f"{phase}_environment.json", runtime)
    cpu_fingerprint = ":".join((sha256(OUTPUT / "plan.json"), sha256(Path(__file__)), torch.__version__))
    fingerprint = cpu_fingerprint + ":" + str(runtime["gpu"])
    if phase in ("baseline", "fit"):
        teachers = original_teachers(np, plan)
        fit_score(np, torch, "B", teachers, cpu_fingerprint, plan["NCSN"])
        if phase == "baseline":
            return
        if not (OUTPUT / "prepared/completion.json").is_file():
            raise ValueError("Complete CPU scene preparation before fitting the expanded model")

        for name in TRAINING:
            config, target = prepared_context(np, name)
            directory = models / name
            directory.mkdir(exist_ok=True)

            def train_dense(attempt):
                scene = ROOT / config["scene"]
                (attempt / "scene").symlink_to(scene, target_is_directory=True)
                # Use every eighth registered view as a teacher holdout, matching original source teachers.
                def teacher_reader(*args, **kwargs):
                    from scene.dataset_readers import readColmapSceneInfo
                    return readColmapSceneInfo(*args, **kwargs, llffhold=8)
                train_teacher(np, torch, attempt, {"seed": 0}, reader=teacher_reader, teacher_only=True)

            attempt = checked_stage(directory, fingerprint, train_dense)
            teachers[name] = (attempt / "model/point_cloud/iteration_1000/point_cloud.ply", target["frame"])

        fit_score(np, torch, "C", teachers, fingerprint, plan["NCSN"])
        return

    from final_validation_report import pointer
    checkpoints = {label: pointer(models / label) / "score.pth" for label in ("B", "C")}
    fingerprint += ":" + ":".join(sha256(path) for path in checkpoints.values())
    outdoor = json_file(OUTDOOR / "config.json")["scenes"]
    rows, views = [], []
    for name in (*outdoor, *TEST):
        if name in outdoor:
            scene = OUTDOOR / name / "scene"
            config = outdoor[name]
            with np.load(ROOT / config["positions"]["0"]["path"]) as pack:
                target = context(np, scene, config["train"], (pack["A"], pack["rgb"]))
        else:
            config, target = prepared_context(np, name)
            scene = ROOT / config["scene"]
        xyz, rgb = target["xyz"], target["rgb"]
        for seed in SEEDS:
            directory = OUTPUT / "evaluation" / name / f"seed_{seed}"
            directory.mkdir(parents=True, exist_ok=True)
            positions = {"A": xyz}
            for mode, checkpoint in checkpoints.items():
                positions[mode], init = initialization(np, torch, target, seed, use_score=True,
                                                       checkpoint=checkpoint)
                write_json(directory / f"{mode}_initialization.json", init)
            reference = None
            test = config["test"]
            for mode, adjusted in positions.items():
                folder = directory / mode
                folder.mkdir(exist_ok=True)
                attempt = checked_stage(folder, fingerprint, lambda out: train_arm(
                    np, torch, out, scene, xyz, rgb, adjusted, seed, reader, config["train"], test,
                    config["resolution"], reference))
                if mode == "A":
                    reference = attempt / "initial_attributes.npz"
            _, arms = read_group(np, directory, ("A", "B", "C"), test, scene / "images_4")
            row, by_view = paired_rows(np, name, 8, seed, arms, ("A",))
            for metric in ("PSNR", "SSIM"):
                for baseline in ("A", "B"):
                    key = f"C_minus_{baseline}_{metric}"
                    row[key] = row[f"C_{metric}"] - row[f"{baseline}_{metric}"]
                    for view in by_view:
                        view[key] = view[f"C_{metric}"] - view[f"{baseline}_{metric}"]
            rows.append(row)
            views.extend(by_view)
    write_table(OUTPUT / "per_seed.csv", rows)
    write_table(OUTPUT / "per_view.csv", views)
    keys = [f"C_minus_{base}_{metric}" for base in ("A", "B") for metric in ("PSNR", "SSIM")]
    summary = []
    for scene in (*outdoor, *TEST):
        samples = [row for row in rows if row["study"] == scene]
        summary.append({"scene": scene, "dataset": "Mip-NeRF 360" if scene in outdoor else "Tanks and Temples",
                        **{f"{key}_{stat}": function([row[key] for row in samples])
                           for key in keys for stat, function in (("mean", mean), ("sd", stdev))}})
    write_table(OUTPUT / "per_scene.csv", summary)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "baseline", "fit", "evaluate"))
    args = parser.parse_args()
    np = configure_local_dependencies()
    import torch
    from scene.dataset_readers import readColmapSceneInfo
    torch.set_num_threads(1)
    reader = partial(readColmapSceneInfo, llffhold=0)
    if args.phase == "prepare":
        prepare(np, torch, reader)
    else:
        gpu(np, torch, reader, args.phase)


if __name__ == "__main__":
    main()
