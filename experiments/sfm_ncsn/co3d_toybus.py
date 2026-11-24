"""CO3Dv2 toybus instance-held-out test of NCSN initial XYZ refinement."""

from argparse import ArgumentParser
from collections import defaultdict
from contextlib import ExitStack
from functools import partial
import gzip
import json
from pathlib import Path, PurePosixPath
from statistics import mean, stdev
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from final_suite import train as train_teacher
from final_transfer import fit_dsm, frame_from_input, initialization, pools
from final_validation import ROOT, SEEDS, configure_local_dependencies, environment, file_record, make_scene, sha256, verify_scene, write_json
from final_validation_gpu import checked_stage, train_arm
from final_validation_report import pixels, pointer, read_group, write_table
from run_bonsai_sparse_colmap import sift_points

DATA = ROOT / "data/co3dv2"
OUTPUT = ROOT / "runs/co3dv2_toybus_transfer"
SIZE = (640, 480)
OBJECTS = {"train": 16, "validation": 4, "test": 8}
POINTS_PER_OBJECT = 1360
FRAMES_PER_TEACHER = 64
MIN_SFM = 32


def open_parts(stack):
    members, signatures = {}, {}
    for i in range(3):
        path = DATA / f"toybus_{i:03d}.zip"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Run scripts/download_co3dv2_toybus.sh.")
        archive = stack.enter_context(ZipFile(path))
        for entry in archive.infolist():
            parts = PurePosixPath(entry.filename).parts
            if entry.is_dir() or not parts or parts[0] != "toybus":
                continue
            name = "/".join(parts)
            signature = (entry.CRC, entry.file_size)
            if name in signatures and signatures[name] != signature:
                raise ValueError(f"Conflicting CO3D entries: {name}")
            members[name], signatures[name] = (archive, entry), signature
    return members


def read_member(members, path):
    archive, entry = members[path]
    return archive.read(entry)


def select_frames(frames, count):
    if len(frames) < count:
        raise ValueError(f"Expected {count} frames, found {len(frames)}")
    if count == 1:
        return [frames[0]]
    return [frames[i * (len(frames) - 1) // (count - 1)] for i in range(count)]


def calibrated_camera(np, view, hw):
    """Convert CO3D row-vector extrinsics and NDC intrinsics to centered COLMAP."""
    h, w = hw
    flip = np.diag([-1., -1., 1.])
    rotation = flip @ np.asarray(view["R"], dtype=np.float64).T
    translation = flip @ np.asarray(view["T"], dtype=np.float64)
    coord_type = view.get("intrinsics_format", "ndc_norm_image_bounds")
    if coord_type == "ndc_isotropic":
        ndc_scale = np.full(2, min(w, h) / 2.)
    elif coord_type == "ndc_norm_image_bounds":
        ndc_scale = np.array([w, h]) / 2.
    else:
        raise ValueError(f"Unknown CO3D intrinsics: {coord_type}")
    input_center = np.array([w, h]) / 2. - ndc_scale * view["principal_point"]
    focal = ndc_scale * view["focal_length"]
    if not np.isfinite([*input_center, *focal, *translation]).all() or np.min(focal) <= 0:
        raise ValueError("Invalid camera calibration")
    np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-5)
    np.testing.assert_allclose(np.linalg.det(rotation), 1., atol=1e-5)
    half_output = np.array(SIZE) / 2.
    half_available = np.minimum(input_center, np.array([w, h]) - input_center)
    if np.min(half_available) <= 1:
        raise ValueError("Principal point is outside the image")
    factor = float(np.max(half_output / half_available))
    # OpenCV affine uses integer pixel centers, whereas COLMAP uses half-integer centers.
    shift = half_output - .5 - factor * (input_center - .5)
    affine = np.column_stack((np.eye(2) * factor, shift))
    return rotation, translation, focal * factor, affine


def materialize(np, members, frame, data, index):
    import cv2
    from ncsn.geometry import PinholeCamera
    from scene.colmap_loader import Camera, Image, rotmat2qvec

    source, mask_source = frame["image"], frame["mask"]
    hw = tuple(source["size"])
    read = lambda item, flag: cv2.imdecode(np.frombuffer(read_member(members, item["path"]), np.uint8), flag)
    image, mask = read(source, cv2.IMREAD_COLOR), read(mask_source, cv2.IMREAD_GRAYSCALE)
    if image is None or mask is None or image.shape[:2] != hw or mask.shape != hw:
        raise ValueError(f"CO3D RGB/mask dimensions disagree: {source['path']}")
    rot, trans, focal, affine = calibrated_camera(np, frame["viewpoint"], hw)
    rgb = cv2.warpAffine(image, affine, SIZE, flags=cv2.INTER_LINEAR)
    foreground = cv2.warpAffine(mask, affine, SIZE, flags=cv2.INTER_NEAREST) >= 128
    if foreground.sum() < 64:
        raise ValueError(f"Too little visible foreground: {source['path']}")
    rgb[~foreground] = 0
    filename = f"{frame['frame_number']:06d}.png"
    if (not cv2.imwrite(str(data / "images_4" / filename), rgb)
            or not cv2.imwrite(str(data / "masks" / filename), foreground.astype(np.uint8) * 255)):
        raise OSError(f"Could not save prepared frame {filename}")
    intrinsics = Camera(index, "PINHOLE", *SIZE, np.r_[focal, np.asarray(SIZE) / 2.])
    extrinsics = Image(index, rotmat2qvec(rot), trans, index, filename, np.empty((0, 2)), np.empty(0, dtype=int))
    pinhole = PinholeCamera.from_colmap(intrinsics, extrinsics, SIZE)
    np.testing.assert_allclose(pinhole.rotation, rot, atol=1e-6)
    return filename, intrinsics, extrinsics, pinhole, foreground


def prepare_object(np, reader, members, frames, name, split):
    from ncsn.geometry import PinholeCamera

    heldout = frames[::5] if split == "test" else []
    if split == "test" and len(heldout) < 8:
        raise ValueError("Need at least eight held-out views")
    heldout_ids = {f["frame_number"] for f in heldout}
    available = [f for f in frames if f["frame_number"] not in heldout_ids]
    train = select_frames(available, 8)
    dense = select_frames(available, min(FRAMES_PER_TEACHER, len(available))) if split != "test" else train
    all_frames = {f["frame_number"]: f for f in (*train, *dense, *heldout)}
    folder = OUTPUT / "objects" / name
    with TemporaryDirectory(dir=OUTPUT, prefix="stage_") as tmp:
        data = Path(tmp) / "data"
        (data / "images_4").mkdir(parents=True)
        (data / "masks").mkdir()
        records = {n: materialize(np, members, f, data, i)
                   for i, (n, f) in enumerate(sorted(all_frames.items()), 1)}
        train_ids = [f["frame_number"] for f in train]
        names, cameras, masks = zip(*[(records[i][0], records[i][3], records[i][4]) for i in train_ids])
        xyz, rgb, _, observations, *_ = sift_points(np, list(names), list(cameras), data=data)
        valid = np.ones(len(xyz), dtype=bool)
        for index, (cam, mask) in enumerate(zip(cameras, masks)):
            assert isinstance(cam, PinholeCamera)
            involved = (observations[:, (0, 2)] == index).any(axis=1)
            xy, _, visible = cam.project(xyz[involved])
            if not visible.all():
                raise ValueError("SIFT projection escaped its input image")
            u, v = np.floor(xy).astype(int).T
            valid[involved] &= mask[v, u]
        xyz, rgb = xyz[valid], rgb[valid]
        if len(xyz) < MIN_SFM:
            raise ValueError(f"Too few foreground triangulations: {len(xyz)}")
        frame = frame_from_input(np, xyz, cameras)
        folder.mkdir(parents=True)
        final_data = folder / "data"
        data.rename(final_data)
    train_names = sorted(records[f["frame_number"]][0] for f in dense)
    test_names = sorted(records[f["frame_number"]][0] for f in heldout)
    intrinsics = {r[1].id: r[1] for r in records.values()}
    registered = {r[0]: r[2] for r in records.values()}
    scene = folder / "scene"
    make_scene(scene, xyz, intrinsics, registered, train_names, test_names, colors=rgb, data=final_data)
    verify_scene(np, reader, scene, train_names, test_names, xyz, rgb)
    np.savez_compressed(folder / "sfm.npz", xyz=xyz, rgb=rgb,
                        camera_R=np.stack([c.rotation for c in cameras]),
                        camera_T=np.stack([c.translation for c in cameras]),
                        camera_focal=np.stack([c.focal for c in cameras]))
    config = {"instance": name, "split": split, "training": train_names, "heldout": test_names,
              "sparse_input": list(names), "frame": frame.config(), "points": len(xyz)}
    write_json(folder / "config.json", config)
    return config


def prepare(np, torch, reader):
    with ExitStack() as stack:
        members = open_parts(stack)
        frames = json.loads(gzip.decompress(read_member(members, "toybus/frame_annotations.jgz")))
        splits = json.loads(read_member(members, "toybus/set_lists/set_lists_fewview_dev.json"))
        registered = defaultdict(list)
        for frame in frames:
            if (frame.get("viewpoint") and frame.get("mask")
                    and frame["image"]["path"] in members and frame["mask"]["path"] in members):
                registered[frame["sequence_name"]].append(frame)
        train = {entry[0] for entry in splits["train"]}
        reserved = {entry[0] for entry in splits["val"]} | {entry[0] for entry in splits["test"]}
        if train & reserved:
            raise ValueError("Official few-view dev training sequences overlap evaluation sequences")
        rng = np.random.default_rng(0)
        shuffled = rng.permutation(sorted(train)).tolist()
        validation_count = OBJECTS["validation"]
        train_candidates = shuffled[:-validation_count]
        candidates = {"train": train_candidates,
                      "validation": shuffled[-validation_count:] + train_candidates[::-1],
                      "test": rng.permutation(sorted(reserved)).tolist()}
        OUTPUT.mkdir(exist_ok=True)
        accepted, excluded = {}, {}
        selected = set()
        for split, count in OBJECTS.items():
            accepted[split] = []
            for name in candidates[split]:
                # Validation backups use the same source-object preparation and quality gates.
                if name in selected or name in excluded:
                    continue
                available = sorted(registered[name], key=lambda f: f["frame_number"])
                if len(available) < (40 if split == "test" else 16):
                    excluded[name] = "Too few frames with RGB, camera and foreground mask"
                    continue
                cached = OUTPUT / "objects" / name / "config.json"
                try:
                    info = json.loads(cached.read_text()) if cached.exists() else prepare_object(
                        np, reader, members, available, name, split)
                except ValueError as error:
                    if (OUTPUT / "objects" / name).exists():
                        raise
                    excluded[name] = str(error)
                    print(f"Excluded {name}: {error}", flush=True)
                    continue
                if info["split"] != split:
                    raise ValueError(f"Prepared object {name} belongs to another split")
                accepted[split].append(info)
                selected.add(name)
                print(f"{split}: {name}, {info['points']} foreground SfM points", flush=True)
                if len(accepted[split]) == count:
                    break
            if len(accepted[split]) != count:
                write_json(OUTPUT / "prepare_incomplete.json", {"objects": accepted, "excluded": excluded})
                raise ValueError(f"Need {count} usable {split} objects, found {len(accepted[split])}")
    ids = [r["instance"] for group in accepted.values() for r in group]
    if len(ids) != len(set(ids)):
        raise ValueError("Prepared objects overlap splits")
    write_json(OUTPUT / "config.json", {"objects": accepted, "excluded": excluded, "resolution": SIZE,
                                       "protocol": "CO3Dv2 few-view dev object split; custom eight input views",
                                       "environment": environment(np, torch)})


def masked_scores(np, render, reference, mask):
    import cv2
    a, b = (values.astype(np.float64) / 255 for values in (render, reference))
    weights = cv2.getGaussianKernel(11, 1.5)

    def smooth(image):
        return cv2.sepFilter2D(image, -1, weights, weights, borderType=cv2.BORDER_CONSTANT)

    am, bm = smooth(a), smooth(b)
    xy, xx, yy = am * bm, am**2, bm**2
    ssim = (2*xy + .0001) * (2*(smooth(a*b) - xy) + .0009) / (
        (xx+yy+.0001) * (smooth(a*a)+smooth(b*b)-xx-yy+.0009))
    mse = np.mean((a[mask] - b[mask])**2)
    if not mask.any() or not np.isfinite(mse) or mse <= 0:
        raise ValueError("Foreground PSNR requires a nonempty mask and finite positive error")
    return float(-10*np.log10(mse)), float(ssim[mask].mean())


def gpu(np, torch, reader, phase):
    from PIL import Image
    if not torch.cuda.is_available():
        raise SystemExit("Run GPU phases from the user CUDA terminal.")
    manifest = OUTPUT / "config.json"
    config = json.loads(manifest.read_text())["objects"]
    runtime = environment(np, torch)
    write_json(OUTPUT / f"{phase}_environment.json", runtime)
    fingerprint = ":".join((sha256(manifest), sha256(Path(__file__)), str(runtime["gpu"]), torch.__version__))
    models = OUTPUT / "models"
    models.mkdir(exist_ok=True)

    def target(record):
        from ncsn.geometry import PinholeCamera
        folder = OUTPUT / "objects" / record["instance"]
        with np.load(folder / "sfm.npz") as data:
            xyz, rgb = data["xyz"], data["rgb"]
            cameras = [PinholeCamera(r, t, f, np.asarray(SIZE)/2, *SIZE)
                       for r,t,f in zip(data["camera_R"],data["camera_T"],data["camera_focal"],strict=True)]
        return {"xyz": xyz, "rgb": rgb, "cameras": cameras, "frame": frame_from_input(np, xyz, cameras)}

    if phase == "fit":
        from plyfile import PlyData

        datasets = {"train": [], "validation": []}
        teachers, sources = {}, []
        points_per_object = POINTS_PER_OBJECT
        for split, records in ((s, config[s]) for s in datasets):
            for record in records:
                name = record["instance"]
                directory = models / name
                directory.mkdir(exist_ok=True)

                def dense(attempt):
                    (attempt / "scene").symlink_to(OUTPUT / "objects" / name / "scene", target_is_directory=True)
                    train_teacher(np, torch, attempt, {"seed": 0}, reader=reader, teacher_only=True)

                attempt = checked_stage(directory, fingerprint, dense)
                path = attempt / "model/point_cloud/iteration_1000/point_cloud.ply"
                vertices = PlyData.read(path, mmap="r")["vertex"].data
                finite = np.isfinite(vertices["x"]) & np.isfinite(vertices["y"]) & np.isfinite(vertices["z"])
                points_per_object = min(points_per_object, int(finite.sum()))
                sources.append((split, path, target(record)["frame"]))
                teachers[name] = file_record(path)
        if points_per_object < MIN_SFM:
            raise ValueError("A source teacher has too few finite centers")
        for split, path, frame in sources:
            samples, _, _ = pools(np, path, frame, points_per_object, 0, 0)
            datasets[split].append(samples)

        def fit(attempt):
            model, trace, seconds = fit_dsm(torch, np.stack(datasets["train"]), np.stack(datasets["validation"]))
            torch.save(model.state_dict(), attempt / "score.pth")
            write_json(attempt / "results.json", {"trace": trace, "seconds": seconds, "teachers": teachers,
                "train_points": len(datasets["train"]) * points_per_object,
                "validation_points": len(datasets["validation"]) * points_per_object,
                "checkpoint": file_record(attempt / "score.pth")})

        directory = models / "ncsn"
        directory.mkdir(exist_ok=True)
        checked_stage(directory, fingerprint, fit)
        return

    trained = pointer(models / "ncsn")
    if trained is None:
        raise ValueError("Complete fit before evaluation")
    checkpoint = trained / "score.pth"
    fingerprint += ":" + sha256(checkpoint)
    rows, by_view = [], []
    for record in config["test"]:
        name = record["instance"]
        item = target(record)
        scene = OUTPUT / "objects" / name / "scene"
        masks = OUTPUT / "objects" / name / "data/masks"
        for seed in SEEDS:
            directory = OUTPUT / "evaluation" / name / f"seed_{seed}"
            adjusted, init = initialization(np, torch, item, seed, use_score=True, checkpoint=checkpoint)
            ref = None
            for mode, xyz in (("A", item["xyz"]), ("B", adjusted)):
                folder = directory / mode
                folder.mkdir(parents=True, exist_ok=True)
                attempt = checked_stage(folder, fingerprint, lambda out: train_arm(
                    np, torch, out, scene, item["xyz"], item["rgb"], xyz, seed, reader, record["training"],
                    record["heldout"], list(SIZE), ref))
                if mode == "A":
                    ref = attempt / "initial_attributes.npz"
            write_json(directory / "initialization.json", init)
            runs, arms = read_group(np, directory, ("A", "B"), record["heldout"], scene / "images_4")
            object_rows = []
            for view in record["heldout"]:
                with Image.open(masks/view) as image:
                    mask = np.asarray(image) >= 128
                truth = pixels(np, scene/"images_4"/view)
                row = {"object": name, "seed": seed, "view": view}
                for mode in ("A","B"):
                    score = arms[mode]["per_view"][view]
                    render = pixels(np,runs[mode]/"model/test/ours_1000/renders"/score["filename"])
                    row[f"{mode}_PSNR_fg"], row[f"{mode}_SSIM_fg"] = masked_scores(np,render,truth,mask)
                    row[f"{mode}_PSNR_full"], row[f"{mode}_SSIM_full"] = score["PSNR"], score["SSIM"]
                object_rows.append(row)
                by_view.append(row)
            scores = {key: mean(row[key] for row in object_rows) for key in object_rows[0] if key.startswith(("A_","B_"))}
            rows.append({"object": name, "seed": seed, **scores,
                         **{f"delta_{key[2:]}": scores["B_"+key[2:]] - scores[key] for key in scores if key.startswith("A_")}})
    write_table(OUTPUT / "per_seed.csv", rows)
    write_table(OUTPUT / "per_view.csv", by_view)
    summary = []
    for record in config["test"]:
        samples = [row for row in rows if row["object"] == record["instance"]]
        keys = [key for key in samples[0] if key.startswith("delta_")]
        summary.append({"object": record["instance"],
                        **{f"{key}_{label}": f(row[key] for row in samples)
                           for key in keys for label,f in (("mean",mean),("sd",stdev))}})
    write_table(OUTPUT / "per_object.csv", summary)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "fit", "evaluate"))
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
