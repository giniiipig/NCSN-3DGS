"""Evaluate the frozen Bonsai NCSN against original SfM on three held-out scenes."""
from argparse import ArgumentParser
from functools import partial
from pathlib import Path
import sys
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from final_transfer import ARCHIVE, initialization, sparse_inputs
from final_validation import (CHECKPOINT, DATA, ROOT, SEEDS, configure_local_dependencies,
                              environment, file_record, json_file, make_scene,
                              sha256, verify_scene, write_json)
from final_validation_gpu import checked_stage, train_arm
from final_validation_report import paired_rows, read_group, write_table

SCENES = ("garden", "bicycle", "stump")
OUTPUT = ROOT / "runs/outdoor_ncsn_transfer_20261123"


def prepare(np, torch, reader):
    OUTPUT.mkdir()
    scenes = {}
    with ZipFile(ARCHIVE) as archive:
        source = sparse_inputs(np, archive, DATA.parent, "bonsai")
        for name in SCENES:
            target = sparse_inputs(np, archive, DATA.parent, name)
            xyz, rgb = target["xyz"], target["rgb"]
            train, test = target["training_views"], target["held_out_views"]
            scene = OUTPUT / name / "scene"
            make_scene(scene, xyz, target["intrinsics"], target["registered"], train, test,
                       colors=rgb, data=target["data"])
            extent = verify_scene(np, reader, scene, train, test, xyz, rgb)
            sets = {}
            for seed in SEEDS:
                b, record = initialization(np, torch, target, seed, use_score=True, source=source)
                folder = OUTPUT / name / f"seed_{seed}"
                folder.mkdir()
                path = folder / "positions.npz"
                np.savez_compressed(path, A=xyz, B=b, rgb=rgb)
                write_json(folder / "initialization.json", record)
                sets[seed] = file_record(path)
            camera = target["cameras"][0]
            scenes[name] = {"train": train, "test": test, "extent": extent, "points": len(xyz),
                            "resolution": [camera.width, camera.height], "positions": sets,
                            "split_files": {f: sha256(scene / "sparse/0" / f) for f in
                                            ("cameras.txt", "images.txt", "test.txt", "points3D.ply")},
                            "images": {f: sha256(scene / "images_4" / f) for f in train + test}}
            print(f"{name}: {len(xyz)} SfM points, {len(train)} train / {len(test)} test", flush=True)
    write_json(OUTPUT / "config.json", {"checkpoint": file_record(CHECKPOINT), "lambda": .25, "scenes": scenes})
    write_json(OUTPUT / "cpu_environment.json", environment(np, torch))


def gpu(np, torch, reader):
    if not torch.cuda.is_available():
        raise SystemExit("Run gpu from the user CUDA terminal.")
    cfg = json_file(OUTPUT / "config.json")
    if file_record(CHECKPOINT) != cfg["checkpoint"]:
        raise ValueError("Frozen checkpoint differs")
    runtime = environment(np, torch)
    write_json(OUTPUT / "gpu_environment.json", runtime)
    fingerprint = sha256(OUTPUT / "config.json") + ":" + str(runtime["gpu"])
    rows, views = [], []
    for name, data in cfg["scenes"].items():
        scene = OUTPUT / name / "scene"
        for folder, key in (("sparse/0", "split_files"), ("images_4", "images")):
            if any(sha256(scene / folder / f) != h for f, h in data[key].items()):
                raise ValueError(f"{name} input changed")
        for seed, record in data["positions"].items():
            seed_folder = OUTPUT / name / f"seed_{seed}"
            path = ROOT / record["path"]
            if file_record(path) != record:
                raise ValueError(f"{name} seed {seed}: positions changed")
            with np.load(path) as pack:
                original, rgb = pack["A"], pack["rgb"]
                reference = None
                for mode in ("A", "B"):
                    folder = seed_folder / mode
                    folder.mkdir(exist_ok=True)
                    attempt = checked_stage(folder, fingerprint, lambda out: train_arm(
                        np, torch, out, scene, original, rgb, pack[mode], int(seed), reader,
                        data["train"], data["test"], data["resolution"], reference))
                    if mode == "A":
                        reference = attempt / "initial_attributes.npz"
            _, records = read_group(np, seed_folder, ("A", "B"), data["test"], scene / "images_4")
            row, by_view = paired_rows(np, name, 8, int(seed), records, ("A",))
            rows.append(row)
            views.extend(by_view)
    write_table(OUTPUT / "per_seed.csv", rows)
    write_table(OUTPUT / "per_view.csv", views)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "gpu"))
    args = parser.parse_args()
    np = configure_local_dependencies()
    import torch
    from scene.dataset_readers import readColmapSceneInfo

    torch.set_num_threads(1)
    reader = partial(readColmapSceneInfo, llffhold=0)
    (prepare if args.phase == "prepare" else gpu)(np, torch, reader)


if __name__ == "__main__":
    main()
