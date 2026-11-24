"""Prepare input-only Toybus observations and separately scoped E2 targets."""

from collections import defaultdict
from contextlib import ExitStack
import gzip
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree
from torch.utils.data import Dataset

from co3d_toybus import ROOT, OUTPUT as TRANSFER, SIZE, materialize, open_parts, read_member, select_frames, sift_points
from co3d_shape_prior_pilot import load_mask, reference
from final_transfer import Frame, frame_from_input
from final_validation import file_record, write_json
from ncsn.geometry import PinholeCamera

ARCHIVE = ROOT / "runs/co3dv2_toybus_nested_views_1200/data"
DEV_ROOT = ROOT / "runs/co3dv2_toybus_oracle_xyzrgb_exp1"
DEFAULT = ROOT / "runs/co3dv2_toybus_e2"
K, N, V = 128, 256, 6
NOVELTY, DEFICIT, THRESHOLD = .045, .12, .08


def read(path):
    return json.loads(path.read_text())


def check(condition, message):
    if not condition:
        raise ValueError(message)


def checked(record):
    path = ROOT / record["path"]
    check(file_record(path) == record, f"File digest mismatch: {path}")
    return path


def frame_from_arrays(scene):
    return Frame(scene["center"], float(scene["scale"]), scene["axes"])


def cameras_from_arrays(scene):
    return [PinholeCamera(r, t, f, p, *SIZE) for r, t, f, p in zip(
        scene["camera_R"], scene["camera_T"], scene["focal"], scene["principal"], strict=True)]


def anchor_plan():
    sweep = read(ROOT / "runs/co3dv2_toybus_view_sweep/config.json")
    source = read(checked(sweep["training_manifest"]))
    archive = checked(sweep["training_data"])
    eligible = source["eligible"]
    records = {r["name"]: r for r in source["sources"] if r["status"] == "eligible"}
    check(list(records) == eligible and len(eligible) == 105, "Unexpected source row order")
    legacy = read(TRANSFER / "config.json")["objects"]
    dev = read(DEV_ROOT / "config.json")["objects"]
    val = set(sorted(eligible, key=lambda n: sha256(f"toybus-e2-val-v1:{n}".encode()).hexdigest())[:10])
    legacy_val = {r["instance"] for r in legacy["validation"]}
    test = {r["instance"]: r for r in legacy["test"]}
    check(len(test) == 8 and len(dev) == 3 and set(dev) <= legacy_val and
          not set(eligible) & (legacy_val | set(test)) and not legacy_val & set(test),
          "Object leakage across splits")
    plan = {n: {"split": "validation" if n in val else "train",
                "views": records[n]["views"]["6"], "archive_row": i, "source": records[n]}
            for i, n in enumerate(eligible)}
    plan.update({n: {"split": "development", "views": r["train"], "source": r} for n,r in dev.items()})
    for n,r in test.items():
        views = select_frames(r["sparse_input"], V)
        check(not set(views) & set(r["heldout"]), f"Test input and held-out overlap: {n}")
        plan[n] = {"split": "test", "views": views, "source": r}
    return plan, archive


def archive_metadata(members, names):
    frames = defaultdict(dict)
    for row in json.loads(gzip.decompress(read_member(members, "toybus/frame_annotations.jgz"))):
        name = row["sequence_name"]
        if name in names:
            frames[name][f"{row['frame_number']:06d}.png"] = row
    return frames


def capture_observation(members, frames, views):
    check(len(views) == len(set(views)) == V, "Expected six distinct views")
    with TemporaryDirectory(prefix="toybus_e2_") as temp:
        stage = Path(temp)
        (stage/"images_4").mkdir()
        (stage/"masks").mkdir()
        prepared = [materialize(np, members, frames[v], stage, i+1) for i,v in enumerate(views)]
        check([p[0] for p in prepared] == views, "Materialized views changed")
        cameras, masks = [r[3] for r in prepared], [r[4] for r in prepared]
        xyz, rgb, errors, tracks, _, _, endpoints = sift_points(
            np, views, cameras, data=stage, track_pixels=True)
        good = np.ones(len(xyz), bool)
        measured_error = np.zeros_like(errors)
        for column in (0, 1):
            for view, (camera, mask) in enumerate(zip(cameras, masks, strict=True)):
                hit = tracks[:, 2*column] == view
                uv, _, inside = camera.project(xyz[hit])
                check(inside.all(), "Triangulated match projects out of frame")
                u, v = np.floor(uv).astype(int).T
                good[hit] &= mask[v, u]
                measured_error[hit] = np.maximum(measured_error[hit],
                    np.linalg.norm(uv-endpoints[hit, column], axis=1))
        np.testing.assert_allclose(measured_error, errors, atol=.001, rtol=0)
        xyz, rgb, tracks, endpoints, errors = (x[good] for x in (xyz,rgb,tracks,endpoints,errors))
    check(len(xyz) >= 32, f"foreground SfM has {len(xyz)} points (minimum 32)")
    check(np.isfinite(xyz).all() and (tracks[:,0] != tracks[:,2]).all(), "Invalid observations")
    frame = frame_from_input(np, xyz, cameras)
    local = frame.canonical(xyz)
    np.testing.assert_allclose(frame.world(local), xyz, atol=2e-7, rtol=0)

    # Only these actual endpoints can set the observation mask.
    observe = np.zeros((len(xyz),V,7), np.float32)
    seen = np.zeros((len(xyz),V), bool)
    ray_dirs = np.zeros((len(xyz),2,3), np.float32)
    for column in (0, 1):
        for view, cam in enumerate(cameras):
            hit = tracks[:,2*column] == view
            uv = endpoints[hit,column]
            direction = cam.pixel_rays(uv) @ frame.axes.T
            ranges = np.linalg.norm(xyz[hit]-cam.center, axis=1)/frame.scale
            projection, _, _ = cam.project(xyz[hit])
            error = np.linalg.norm(projection-uv, axis=1)
            ray_dirs[hit,column] = direction
            observe[hit,view] = np.column_stack((direction,np.log(np.maximum(ranges,1e-6)),
                                                  uv/np.asarray(SIZE),error/1.5))
            seen[hit,view] = True
    check((seen.sum(1)==2).all() and np.isfinite(observe).all(), "Bad observed feature tensor")
    camera_R = np.stack([c.rotation for c in cameras])
    camera_T = np.stack([c.translation for c in cameras])
    focal = np.stack([c.focal for c in cameras])
    principal = np.stack([c.principal_point for c in cameras])
    rotations = camera_R @ frame.axes.T
    translations = (camera_R @ frame.center + camera_T) / frame.scale
    centers = frame.canonical(np.stack([c.center for c in cameras]))
    for i, camera in enumerate(cameras):
        uv, _, inside = camera.project(xyz)
        canon = PinholeCamera(rotations[i], translations[i], focal[i], principal[i], *SIZE)
        uv2, _, inside2 = canon.project(local)
        np.testing.assert_array_equal(inside, inside2)
        np.testing.assert_allclose(uv[inside], uv2[inside], atol=1e-7, rtol=0)
    return dict(views=np.array(views), world=xyz, xyz=local.astype(np.float32), rgb=rgb,
                tracks=tracks, endpoint_pixels=endpoints, errors=errors, observations=observe, seen=seen,
                parallax_cos=(ray_dirs[:,0]*ray_dirs[:,1]).sum(-1).clip(-1,1),
                center=frame.center, scale=np.array(frame.scale), axes=frame.axes,
                camera_R=camera_R, camera_T=camera_T, focal=focal, principal=principal,
                normalized_R=rotations.astype(np.float32), normalized_T=translations.astype(np.float32),
                camera_centers=centers.astype(np.float32), masks=np.asarray(masks))


def target_pool(surface, known):
    eligible = surface[cKDTree(known).query(surface)[0] >= DEFICIT]
    _, first = np.unique(np.floor(eligible / NOVELTY).astype(np.int64), axis=0, return_index=True)
    return eligible[first].astype(np.float32)


def prepare(output):
    import cv2

    cv2.setNumThreads(1)
    output.mkdir(parents=True, exist_ok=True)
    (output/"observations").mkdir(exist_ok=True)
    (output/"targets").mkdir(exist_ok=True)
    plan, archive = anchor_plan()
    started = perf_counter()
    parts = {k:[] for k in ("train","validation","development","test")}
    source = {
        "archive": file_record(archive),
        "archive_manifest": file_record(ARCHIVE/"data.json"),
        "transfer_manifest": file_record(TRANSFER/"config.json"),
        "old_test_evaluation": file_record(TRANSFER/"per_object.csv"),
        "old_model_selection_path": file_record(ROOT/"experiments/sfm_ncsn/co3d_toybus.py"),
        "old_test_role": "Historic 8-view A/B evaluation; fit uses train/validation only. Historical design influence cannot be excluded.",
        "e2_test_targets_opened": False,
        "builders": [file_record(Path(__file__).resolve()), *(file_record(ROOT/p) for p in
            ("scripts/run_bonsai_teacher_comparison.py", "scripts/run_bonsai_sparse_colmap.py",
             "experiments/sfm_ncsn/co3d_toybus.py"))],
    }
    signature = output/"preparation_source.json"
    if signature.exists():
        check(read(signature)==source, "Preparation sources changed; use a new output directory")
    else:
        write_json(signature,source)
    with np.load(archive) as old, ExitStack() as stack:
        members = open_parts(stack)
        frames = archive_metadata(members, plan)
        official = json.loads(read_member(members, "toybus/set_lists/set_lists_fewview_dev.json"))
        check(set(n for n,r in plan.items() if r["split"] in ("train","validation")) <= {r[0] for r in official["train"]}
              and set(n for n,r in plan.items() if r["split"]=="test") <= {r[0] for r in official["test"]},
              "Split differs from official Toybus assignments")
        for index,(name,record) in enumerate(plan.items(),1):
            split, views = record["split"], record["views"]
            entry = {"object":name,"condition":"anchor","split":split,"views":views}
            path = output/"observations"/f"{name}__anchor.npz"
            target = output/"targets"/f"{name}__anchor.npz"
            try:
                if not path.exists():
                    scene = capture_observation(members, frames[name], views)
                    tmp = path.with_suffix(".tmp.npz")
                    np.savez_compressed(tmp, **scene)
                    tmp.replace(path)
                with np.load(path) as scene:
                    check(scene["views"].tolist()==views, "Observation does not match anchor")
                    known = scene["xyz"]
                    entry.update(observation=file_record(path),point_count=len(known))
                    if "archive_row" in record:
                        i = record["archive_row"]
                        raw = record["source"]["frame"]
                        expected = record["source"]["points"]["6"]
                        check(len(known)==expected, f"Anchor count {len(known)} differs from {expected}")
                        ids = np.random.default_rng(200).choice(len(known),128,replace=len(known)<128)
                        np.testing.assert_allclose(known[ids], old["observed"][i,0], atol=2e-6, rtol=0)
                        old_frame = Frame(np.array(raw["center_world"]),raw["scale_world"],
                                          np.array(raw["world_to_canonical_rotation"]))
                        surface = frame_from_arrays(scene).canonical(old_frame.world(old["clean"][i])).astype(np.float32)
                        pool = target_pool(surface,known)
                        check(len(pool)>=K, f"Only {len(pool)} unique target voxels")
                        tmp = target.with_suffix(".tmp.npz")
                        np.savez_compressed(tmp,reference=surface, target=pool)
                        tmp.replace(target)
                        entry.update(target=file_record(target),target_count=len(pool))
                entry["status"] = "ok"
            except (ValueError, RuntimeError, AssertionError, KeyError) as exc:
                entry.update(status="failed",reason=f"{type(exc).__name__}: {exc}")
            parts[split].append(entry)
            print(f"{index}/{len(plan)} {split} {name} {entry['status']} {entry.get('reason','')}",flush=True)
    result = {"sources":source,"splits":parts,"preparation_seconds":perf_counter()-started}
    write_json(output/"data_manifest.json",result)
    return result


def deterministic_subset(points, tracks):
    # Keep geometry and track ID order stable under a permutation of the original rows.
    order = np.lexsort((*tracks.T[::-1], *points.T[::-1]))
    keep = np.r_[True,(points[order[1:]]!=points[order[:-1]]).any(axis=1)]
    order = order[keep]
    if len(order)<=N:
        return order
    cloud = points[order].astype(np.float64)
    dist = np.full(len(cloud),np.inf)
    selected = []
    for _ in range(N):
        best = int(dist.argmax())
        selected.append(order[best])
        np.minimum(dist,((cloud-cloud[best])**2).sum(axis=1),out=dist)
        dist[best] = -1
    return np.asarray(selected)


def encode_input(scene):
    ids = deterministic_subset(scene["xyz"],scene["tracks"])
    size = len(ids)
    seen = scene["seen"][ids]
    rays = scene["observations"][ids,:,:3].sum(1)
    norm = np.linalg.norm(rays,axis=1,keepdims=True)
    ray_valid = (norm[:,0] > 1e-6) & seen.any(1)
    rays = np.divide(rays,np.maximum(norm,1e-6))
    metrics = np.column_stack((seen.sum(1)/V,scene["parallax_cos"][ids],np.ones(size),seen.any(1)))
    pad = lambda array: np.pad(array,[(0,N-size),*((0,0) for _ in array.shape[1:])])
    emb = np.column_stack((scene["camera_centers"],scene["normalized_R"][:,:2].reshape(V,6),
                            scene["focal"]/SIZE,scene["principal"]/SIZE))
    return dict(xyz=pad(scene["xyz"][ids]), rgb=pad(scene["rgb"][ids].astype(np.float32)/127.5-1),
                observations=pad(scene["observations"][ids]), seen=pad(seen), point_features=pad(metrics.astype(np.float32)),
                ray_mean=pad(rays),ray_valid=pad(ray_valid), valid=np.arange(N)<size,
                cameras=emb.astype(np.float32), camera_R=scene["normalized_R"], camera_T=scene["normalized_T"],
                focal=(scene["focal"]/SIZE).astype(np.float32),
                principal=(scene["principal"]/SIZE).astype(np.float32))


class TrainingData(Dataset):
    """Index objects first, then any number of conditions of that object."""

    def __init__(self, manifest, split):
        check(split in ("train","validation"), "Training dataset cannot open test or development")
        by_object = defaultdict(list)
        for entry in manifest["splits"][split]:
            check(entry["split"]==split and entry["status"]=="ok", f"Unusable E2 observation: {entry}")
            with np.load(checked(entry["observation"])) as scene, np.load(checked(entry["target"])) as target:
                by_object[entry["object"]].append((encode_input(scene), target["target"]))
        expected = {"train":95,"validation":10}[split]
        check(len(by_object)==expected, "Fixed split is incomplete")
        self.objects = list(by_object.values())

    def __len__(self):
        return len(self.objects)

    def __getitem__(self, index):
        return self.objects[index]


def scoring_reference(entry, input_scene):
    if "target" in entry:
        with np.load(checked(entry["target"])) as data:
            return data["reference"]
    frame = frame_from_arrays(input_scene)
    name = entry["object"]
    if entry["split"]=="development":
        record = read(DEV_ROOT/"data_audit.json")[name]["reference"]
        with np.load(checked(record)) as data:
            return frame.canonical(data["xyz"])
    check(entry["split"]=="test", "Unknown reference split")
    # Access the locked reference only in the scoring phase, after proposals are frozen.
    legacy = next(r for r in read(TRANSFER/"config.json")["objects"]["test"] if r["instance"]==name)
    names = sorted(set(legacy["training"]+legacy["heldout"]))
    data = TRANSFER/"objects"/name/"data"
    from scene.colmap_loader import read_extrinsics_text, read_intrinsics_text
    sparse = data.parent/"scene/sparse/0"
    poses = {r.name:r for r in read_extrinsics_text(sparse/"images.txt").values()}
    calibration = read_intrinsics_text(sparse/"cameras.txt")
    camera = {n:PinholeCamera.from_colmap(calibration[poses[n].camera_id],poses[n],SIZE) for n in names}
    with ExitStack() as stack:
        members = open_parts(stack)
        seq = json.loads(gzip.decompress(read_member(members,"toybus/sequence_annotations.jgz")))
        meta = next(s for s in seq if s["sequence_name"]==name)
        return frame.canonical(reference(np,members,meta,data,names,camera,np.random.default_rng(130)))
