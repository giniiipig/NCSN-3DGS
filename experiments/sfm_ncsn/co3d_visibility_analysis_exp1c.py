"""CPU visibility masks and paired evaluation of the archived CO3Dv2 Toybus renders."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import gzip
from hashlib import sha256 as digest
import json
from math import log10
from pathlib import Path
from statistics import mean, median
import sys

from co3d_oracle_xyzrgb import camera_inputs, candidate_attributes, load_common, read_checked, require
from co3d_oracle_placement_exp1b import initial_attributes
from co3d_shape_prior_pilot import load_mask, reference_visibility
from co3d_toybus import (
    ROOT, OUTPUT as TRANSFER, SIZE, calibrated_camera, configure_local_dependencies,
    file_record, masked_scores, open_parts, read_member, write_json,
)
from final_validation_report import pixels, read_table, write_table

RUNS = ROOT / "runs"
INPUTS = {
    "E1-1": RUNS / "co3dv2_toybus_oracle_xyzrgb_exp1",
    "E1-2": RUNS / "co3dv2_toybus_oracle_placement_exp1b",
}
DEFAULT = RUNS / "co3dv2_toybus_visibility_exp1c"
ARMS = {"E1-1": ("A1", "A2", "A3", "A4"),
        "E1-2": ("B1", "B2", "B3", "B4", "B5", "B5-repeat")}
PAIRS = {"E1-1": (("A2", "A1"), ("A3", "A2"), ("A4", "A3"), ("A4", "A1")),
         "E1-2": (("B2", "B1"), ("B3", "B2"), ("B4", "B2"), ("B5", "B2"), ("B5", "B4"),
                  ("B5-repeat", "B5"), ("B5-repeat", "B2"), ("B5-repeat", "B4"))}
BACKGROUND, VISIBLE, UNSEEN, AMBIGUOUS, UNASSIGNED = range(5)
UNKNOWN, SEEN, OCCLUDED, OUTSIDE = range(4)
LABELS = {"visible": VISIBLE, "unseen": UNSEEN, "ambiguous": AMBIGUOUS, "unassigned": UNASSIGNED}
MODES = {"primary": (.04, .08), "tight": (.025, .10), "relaxed": (.06, .07)}
MIN_PIXELS = 256
MIN_SSIM = 128
MIN_REGION_VIEWS = 6
MIN_RELIABLE_FRACTION = .20
DEPTH_JUMP = .12
FRAME_MARGIN = 2
STAGES = ("immediate", "final", "final_without_oracle_lineages")


def census(np, output):
    configs = {block: json.loads((root / "config.json").read_text()) for block, root in INPUTS.items()}
    names = tuple(configs["E1-1"]["objects"])
    require(len(names) == 3 and set(names) == set(configs["E1-2"]["objects"]), "Different source objects")
    audit = {}
    records, views, camera_models = {}, {}, {}
    for block, root in INPUTS.items():
        config = configs[block]
        complete = json.loads((root / "completion_audit.json").read_text())
        require(complete["status"] == "complete" and complete["arms"] == 3*len(ARMS[block]), "Incomplete source")
        for value in complete["csv"].values():
            read_checked(value)
        provenance = [root / f for f in ("REPORT.md", "config.json", "per_object.csv", "per_view.csv",
                                        "completion_audit.json","gaussian_survival.csv","pruning_events.csv")]
        provenance += ([root / "postrun_audit/verify_artifacts.log", root / "data_audit.json"] if block=="E1-1"
                       else [root / f for f in ("INTERPRETATION.md","cpu_geometry.csv","aa_reproducibility.csv","cpu_postrun.log")])
        audit[block] = {"tables_and_reports": [file_record(f) for f in provenance],
                        "settings": {k: config[k] for k in ("seed","fork","end","count","opacity","normalized_scale","schedule")},
                        "arms": list(ARMS[block]), "objects": {}}
        expected = {}
        for row in read_table(root / "per_view.csv"):
            key = tuple(row[k] for k in ("object","arm","stage","view"))
            require(key not in expected, "Duplicate archived score")
            expected[key] = float(row["PSNR_fg"]), float(row["SSIM_fg"])
        records[block] = {}
        observed_keys = set()
        for name in names:
            item = config["objects"][name]
            common = configs["E1-1"]["objects"][name]
            require(all(item[k] == common[k] for k in ("scene","train","test","checkpoint","scale")),
                    "Incompatible camera or fork manifests")
            require(len(item["train"]) == len(set(item["train"])) == 6
                    and len(item["test"]) == len(set(item["test"])) == 58
                    and not set(item["train"]) & set(item["test"]), "Invalid split")
            if name not in views:
                for entry in item["files"]:
                    read_checked(entry)
                views[name] = common
                camera_models[name] = camera_inputs(np,ROOT/item["scene"],item["train"]+item["test"])
            checkpoint, candidate = read_checked(item["checkpoint"]), read_checked(item["candidates"])
            with np.load(candidate) as data:
                groups = {key: data[key] for key in (("xyz",) if block=="E1-1" else ("B2","B3","B4","B5"))}
                for a in groups.values():
                    require(a.shape == (128,3) and np.isfinite(a).all() and len(np.unique(a,axis=0)) == 128,
                            "Invalid archived candidates")
                if block == "E1-2":
                    with np.load(read_checked(common["candidates"])) as oracle:
                        np.testing.assert_array_equal(groups["B5"], oracle["xyz"])
            obj_audit = {"scene": item["scene"], "train": item["train"], "test": item["test"],
                         "common": item["checkpoint"], "candidate": item["candidates"], "conditions": {}}
            audit[block]["objects"][name] = obj_audit
            if block == "E1-1":
                parent = read_checked(complete["objects"][name]).parent
                pointer = json.loads((root / name / "completed.json").read_text())
                require(parent == ROOT / pointer["attempt"], "Source pointer differs")
                joint = json.loads((parent / "metrics.json").read_text())
            records[block][name] = {}
            for arm in ARMS[block]:
                if block == "E1-1":
                    path = parent / arm
                    entry = joint["arms"][arm]
                    model_record = entry["model"]
                else:
                    path = read_checked(complete["attempts"][name][arm]).parent
                    pointer = json.loads((root / name / arm / "completed.json").read_text())
                    require(path == ROOT / pointer["attempt"], "Source pointer differs")
                    entry = json.loads((path / "metrics.json").read_text())
                    model_record = entry["artifacts"]["ply"]
                    for artifact in entry["artifacts"].values():
                        read_checked(artifact)
                require(entry["training_order"] == item["continuation_order"], "Archived training order mismatch")
                require(read_checked(model_record) == path / "final_post_adc.ply", "Wrong archived model")
                stages = STAGES[:2] if arm in ("A1","B1") else STAGES
                require({r["stage"] for r in entry["per_view"]} == set(stages), "Wrong archived stages")
                for stage in stages:
                    rows = [r for r in entry["per_view"] if r["stage"]==stage]
                    require([r["view"] for r in rows] == item["test"], "Render camera keys or order differ")
                    require({f.name for f in (path/stage).glob("*.png")} == set(item["test"]), "Render inventory differs")
                    for r in rows:
                        key = name,arm,stage,r["view"]
                        require(expected[key] == (r["PSNR_fg"],r["SSIM_fg"]), "Archived view metrics differ")
                        observed_keys.add(key)
                final = path/"model/chkpnt1000.pth"
                cameras_json = path/"model/cameras.json"
                camera_rows = json.loads(cameras_json.read_text())
                camera_names = [r["img_name"] for r in camera_rows]
                require(camera_names == item["test"] + item["train"], "Saved renderer camera records differ")
                for data in camera_rows:
                    camera = camera_models[name][data["img_name"]]
                    require((data["width"],data["height"])==SIZE,"Unexpected renderer camera raster size")
                    np.testing.assert_allclose(data["position"],camera.center,rtol=0,atol=2e-6)
                    np.testing.assert_allclose(data["rotation"],camera.rotation.T,rtol=0,atol=2e-7)
                    np.testing.assert_allclose([data["fx"],data["fy"]],camera.focal,rtol=0,atol=1e-6)
                obj_audit["conditions"][arm] = {"path": str(path.relative_to(ROOT)), "model":model_record,
                    "final_checkpoint":file_record(final), "lineage":file_record(path/"final_lineage.npz"),
                    "stages": list(stages), "render_inventory": len(stages)*58}
                records[block][name][arm] = (path, stages)
            require(checkpoint.is_file(), "Missing common state")
        require(observed_keys == set(expected), "Extra archived view metrics")
        audit[block]["render_count"] = len(expected)
        audit[block]["render_view_evidence"] = (
            "explicit named metrics in order, renderer camera JSON, matched reconstructed original GT, "
            "full foreground PNG rescoring; runner also asserted camera tensor equals prepared original")
    write_json(output/"source_artifact_audit.json", audit)
    return configs, views, records, audit


def decode(np, cv2, members, path, mode):
    value = cv2.imdecode(np.frombuffer(read_member(members,path), np.uint8), mode)
    require(value is not None, f"Unable to decode {path}")
    return value


def archive_view(np, cv2, members, frame, camera, truth_path, mask_path):
    hw = tuple(frame["image"]["size"])
    rot, trans, focal, affine = calibrated_camera(np, frame["viewpoint"], hw)
    np.testing.assert_allclose(camera.rotation, rot, rtol=0, atol=1e-6)
    np.testing.assert_allclose(camera.translation, trans, rtol=0, atol=1e-8)
    np.testing.assert_allclose(camera.focal, focal, rtol=0, atol=1e-6)
    np.testing.assert_array_equal(camera.principal_point, np.asarray(SIZE)/2)
    source = decode(np, cv2, members, frame["image"]["path"], cv2.IMREAD_COLOR)
    fg = decode(np, cv2, members, frame["mask"]["path"], cv2.IMREAD_GRAYSCALE)
    require(source.shape[:2] == fg.shape == hw, "Original RGB/foreground raster mismatch")
    warp = lambda a, interpolation: cv2.warpAffine(a, affine, SIZE, flags=interpolation)
    foreground = warp(fg, cv2.INTER_NEAREST) >= 128
    np.testing.assert_array_equal(load_mask(mask_path), foreground)
    rgb = warp(source, cv2.INTER_LINEAR)[...,::-1].copy()
    rgb[~foreground] = 0
    np.testing.assert_array_equal(rgb, pixels(np, truth_path), err_msg=str(truth_path))
    attr = frame["depth"]
    fragment = {"image_hw": list(hw), "rotation_world_to_camera":rot.tolist(),
                "translation_world_to_camera":trans.tolist(), "focal_px":focal.tolist(),
                "principal_px":camera.principal_point.tolist()}
    if not attr or attr.get("path") not in members or attr.get("mask_path") not in members:
        return rgb, foreground, None, {**fragment, "status":"missing_depth_or_mask"}
    raw = decode(np, cv2, members, attr["path"], cv2.IMREAD_UNCHANGED)
    valid = decode(np, cv2, members, attr["mask_path"], cv2.IMREAD_GRAYSCALE) > 0
    fragment.update(depth_path=attr["path"], depth_mask_path=attr["mask_path"],
                    depth_hw=list(raw.shape), depth_mask_hw=list(valid.shape), scale_adjustment=attr["scale_adjustment"])
    if raw.dtype != np.uint16 or raw.shape != hw or valid.shape != hw:
        return rgb, foreground, None, {**fragment, "status":"unvalidated_depth_raster"}
    scale = float(attr["scale_adjustment"])
    require(np.isfinite(scale) and scale > 0, "Invalid depth annotation scale")
    raw = raw.view(np.float16).astype(np.float32) * scale
    valid &= np.isfinite(raw) & (raw>0)
    depth = warp(np.where(valid,raw,0), cv2.INTER_NEAREST)
    depth[~foreground] = 0
    return rgb, foreground, depth, {**fragment, "status":"decoded",
            "depth_valid_foreground": int((depth>0).sum()),
            "depth_foreground_median_world": float(np.median(depth[depth>0])) if (depth>0).any() else None}


def stable_mask(np, cv2, depth, foreground, scale):
    kernel = np.ones((3,3),np.uint8)
    fg_interior = cv2.erode(foreground.astype("u1"), np.ones((5,5),np.uint8), borderType=cv2.BORDER_CONSTANT,
                            borderValue=0).astype(bool)
    valid = (depth>0) & foreground
    stable = cv2.erode(valid.astype("u1"), kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    span = cv2.dilate(depth, kernel) - cv2.erode(depth, kernel)
    stable &= fg_interior & (span <= DEPTH_JUMP * scale)
    return stable


def project_depth(np, points, camera, depth, stable):
    uv, z, inside = camera.project(points)
    outside = (z <= 0) | ((uv < -FRAME_MARGIN) | (uv >= np.array(SIZE)+FRAME_MARGIN)).any(axis=1)
    u,v = np.floor(uv[inside]).astype(int).T
    measured = np.full(len(points), np.nan, dtype="f4")
    measured[inside] = depth[v,u]
    confidence = np.zeros(len(points), bool)
    confidence[inside] = stable[v,u]
    return z.astype("f4"), measured, confidence, outside


def classify(np, z, measured, stable, outside, scale, thresholds):
    visible, occluded = thresholds
    delta = (z-measured)/scale
    status = np.full(z.shape, UNKNOWN, dtype="u1")
    status[outside] = OUTSIDE
    status[stable & (np.abs(delta)<=visible)] = SEEN
    status[stable & (delta>=occluded)] = OCCLUDED
    return status


def reduce_status(np, status):
    visible = (status==SEEN).any(axis=0)
    unseen = ((status==OCCLUDED)|(status==OUTSIDE)).all(axis=0)
    return np.where(visible,VISIBLE,np.where(unseen,UNSEEN,AMBIGUOUS)).astype("u1")


def backproject(np, camera, u, v, z):
    xy = (np.column_stack((u+.5,v+.5))-camera.principal_point)/camera.focal
    local = np.column_stack((xy*z[:,None],z))
    return (local-camera.translation)@camera.rotation


def compare_reference_depth(np, world, camera, depth, stable, scale):
    """Compare the frontmost reference row at each projected pixel with archived axial depth."""
    uv,z,inside = camera.project(world)
    u,v = np.floor(uv[inside]).astype(int).T
    grid = np.full((SIZE[1],SIZE[0]), np.inf, dtype=np.float32)
    np.minimum.at(grid,(v,u),z[inside])
    both = stable & np.isfinite(grid)
    err = (grid[both]-depth[both])/scale
    return {"depth_reference_overlap":len(err),
            "depth_reference_signed_median_norm":float(np.median(err)) if len(err) else None,
            "depth_reference_abs_median_norm":float(np.median(abs(err))) if len(err) else None,
            "depth_reference_agree_within_0_08":float((abs(err)<=.08).mean()) if len(err) else None}


def dense_reference(np, members, meta, frame_cameras, frame_masks, xyz):
    from io import BytesIO
    from plyfile import PlyData

    raw = PlyData.read(BytesIO(read_member(members,meta["ply"])))["vertex"].data
    points = np.column_stack([raw[k] for k in "xyz"])
    require(np.isfinite(points).all(), "Nonfinite full reference")
    seen, votes = (np.zeros(len(points),dtype="u1") for _ in range(2))
    for view in meta["foreground_filter_views"]:
        uv, _, inside = frame_cameras[view].project(points)
        u,v = np.floor(uv[inside]).astype(int).T
        seen[inside] += 1
        votes[inside] += frame_masks[view][v,u]
    filtered = points[(seen>=2) & (votes>=.9*seen)]
    require(len(filtered)>=len(xyz), "Too few globally foreground-consistent reference points")
    return filtered, len(points)


def hybrid_depth(np, cv2, points, camera, foreground, depth, scale):
    """Prefer supported MVS pixels; fill exact projected PLY pixels on coherent surfaces."""
    uv,z,inside = camera.project(points)
    u,v = np.floor(uv[inside]).astype(int).T
    front = np.full(foreground.shape,np.inf,dtype="f4")
    np.minimum.at(front,(v,u),z[inside])
    front_valid = np.isfinite(front) & foreground
    front[~front_valid] = np.inf
    ones = np.ones((3,3),dtype="u1")
    inner = cv2.erode(foreground.astype("u1"), np.ones((5,5),np.uint8), borderType=cv2.BORDER_CONSTANT,
                      borderValue=0).astype(bool)
    count = cv2.filter2D(front_valid.astype("u1"),-1,ones,borderType=cv2.BORDER_CONSTANT)
    local_min = cv2.erode(front,ones)
    nearest_max = cv2.dilate(np.where(front_valid,front,0),ones)
    ply_stable = inner & front_valid & (count>=3) & ((nearest_max-local_min)<=DEPTH_JUMP*scale)
    if depth is None:
        depth = np.zeros_like(front)
    measured = (depth>0) & foreground
    mvs_stable = stable_mask(np,cv2,depth,foreground,scale)
    contradiction = measured & front_valid & (np.abs(front-depth)>.08*scale)
    mvs_stable &= ~(ply_stable & contradiction)
    ply_stable &= ~contradiction & ~mvs_stable
    covered = np.where(measured,depth,np.where(front_valid,front,0))
    # Every retained PLY value is the center pixel's nearest projected point.
    covered[ply_stable] = front[ply_stable]
    exact = mvs_stable|ply_stable
    # Only bridge small holes with same-depth neighbors in both the row and column.
    local = np.ones((5,5),dtype="u1")
    low = cv2.erode(np.where(exact,covered,np.inf),local)
    high = cv2.dilate(np.where(exact,covered,0),local)
    count5 = cv2.filter2D(exact.astype("f4"),-1,local,borderType=cv2.BORDER_CONSTANT)
    total5 = cv2.filter2D(np.where(exact,covered,0),-1,local,borderType=cv2.BORDER_CONSTANT)
    vertical = cv2.dilate(exact.astype("u1"),np.ones((5,1),dtype="u1")).astype(bool)
    horizontal = cv2.dilate(exact.astype("u1"),np.ones((1,5),dtype="u1")).astype(bool)
    fill = (inner & ~exact & ~contradiction & vertical & horizontal & (count5>=5)
            & ((high-low)<= .06*scale) & ((covered==0)|((covered>=low-.04*scale)&(covered<=high+.04*scale))))
    covered[fill] = total5[fill]/count5[fill]
    return covered, exact|fill, mvs_stable, ply_stable, int(contradiction.sum()), int(fill.sum())


def evidence(np, points, inputs, depth_maps, cameras):
    return tuple(np.stack(group) for group in zip(*(
        project_depth(np,points,cameras[v],*depth_maps[v][:2]) for v in inputs), strict=True))


def angles(np, point_cloud, frames, inputs, cameras):
    center = np.median(point_cloud,axis=0)
    def direction(v):
        vector = cameras[v].center-center
        return vector/np.linalg.norm(vector)
    train = np.stack([direction(v) for v in inputs])
    return {view: float(np.rad2deg(np.arccos(np.clip((train@direction(view)).max(),-1,1)))) for view in frames}


def masks_from_labels(np, labels, foreground):
    result = {name: labels==code for name,code in LABELS.items()}
    np.testing.assert_array_equal(sum(v.astype("u1") for v in result.values()),foreground)
    return result


def paint(np, rgb, labels):
    palette = np.array([[0,0,0],[25,125,255],[255,138,27],[158,158,158],[128,49,163]],dtype="u1")
    out = rgb.copy()
    inside = labels != BACKGROUND
    out[inside] = np.rint(rgb[inside]*.38+palette[labels[inside]]*.62).astype("u1")
    return out


def geometry_protocol():
    return {"classification": {"modes_visible_and_occluded_normalized":MODES,
            "depth_local_jump_norm":DEPTH_JUMP,"input_frame_border_margin_px":FRAME_MARGIN,
            "foreground_erosion_px":2,"ply_local_minimum_support_3x3":3,
            "local_fill_radius_px":2,"local_fill_min_sources":5,"local_fill_depth_span_norm":.06,
            "cross_sensor_agreement_norm":.08,"target_corroboration_norm":.08,
            "target_neighbor_views":2,"min_region_pixels":MIN_PIXELS,"min_ssim_centers":MIN_SSIM,
            "min_region_views_per_object":MIN_REGION_VIEWS,"min_reliable_fg_ratio_per_object":MIN_RELIABLE_FRACTION},
            "encoding": {str(BACKGROUND):"background", **{str(v):k for k,v in LABELS.items()}},
            "per_input_codes":{"0":"unknown","1":"seen","2":"occluded","3":"outside"},
            "proxy_degrees":[20,45],"proxy_definition":"min angle between rays from reference median to held-out and any input camera center",
            "foreground_score":"legacy SSIM map; visibility-region SSIM uses 11x11 fully internal windows",
            "depth_format_source":"https://github.com/facebookresearch/pytorch3d/blob/main/pytorch3d/implicitron/dataset/utils.py",
            "co3d_annotation_source":"https://github.com/facebookresearch/co3d/blob/main/co3d/dataset/data_types.py"}


def build_masks(np, cv2, output, views):
    from PIL import Image

    source = json.loads((INPUTS["E1-1"]/"data_audit.json").read_text())
    rows, quality, depth_audit, reference = [], {}, {}, {}
    with ExitStack() as stack:
        members = open_parts(stack)
        frames = {(r["sequence_name"], f"{r['frame_number']:06}.png"):r
                  for r in json.loads(gzip.decompress(read_member(members,"toybus/frame_annotations.jgz")))
                  if r["sequence_name"] in views}
        for name,record in views.items():
            folder = output/name
            (folder/"masks").mkdir(parents=True)
            (folder/"overlays").mkdir()
            scene, scale = ROOT/record["scene"],record["scale"]
            train,test = record["train"],record["test"]
            cameras = camera_inputs(np,scene,train+test)
            data = TRANSFER/"objects"/name/"data"
            is_fg, depths, truths = {}, {}, {}
            front, detail = {}, {}
            meta = source[name]
            reference[name] = meta["reference"]
            with np.load(read_checked(meta["reference"])) as ref:
                xyz = ref["xyz"]
                archive_legacy = np.stack((ref["visible"],ref["unseen"],ref["ambiguous"]))
            for view in train+test:
                paths = scene/"images_4"/view, data/"masks"/view
                truths[view],is_fg[view],depths[view],detail[view] = archive_view(
                    np,cv2,members,frames[name,view],cameras[view],*paths)
                if depths[view] is not None:
                    raw_stable = stable_mask(np,cv2,depths[view],is_fg[view],scale)
                    detail[view].update(compare_reference_depth(np,xyz,cameras[view],depths[view],raw_stable,scale))
                    detail[view]["direct_stable_depth_pixels"] = int(raw_stable.sum())
            # Axial Z must agree with projected world-space reference values in the registered raster.
            valid_by_view = [d for d in detail.values() if d.get("depth_reference_overlap",0)>=64]
            calibrated = (len(valid_by_view)>=12 and
                          median(abs(d["depth_reference_signed_median_norm"]) for d in valid_by_view)<=.08
                          and median(d["depth_reference_agree_within_0_08"] for d in valid_by_view)>=.45)
            cloud, raw_count = dense_reference(np,members,meta,cameras,is_fg,xyz)
            for view in train+test:
                result = hybrid_depth(np,cv2,cloud,cameras[view],is_fg[view],depths[view] if calibrated else None,scale)
                front[view] = result[:2]
                detail[view].update({"hybrid_mvs_pixels":int(result[2].sum()),
                    "hybrid_ply_pixels":int(result[3].sum()),"mvs_ply_disagreement_pixels":result[4],
                    "bounded_fill_pixels":result[5]})
            legacy = reference_visibility(np,xyz,[cameras[v] for v in train],scale)
            np.testing.assert_array_equal(np.stack(legacy),archive_legacy)
            z, measured, stable, outside = evidence(np,xyz,train,front,cameras)
            status = classify(np,z,measured,stable,outside,scale,MODES["primary"])
            ref_classes = reduce_status(np,status)
            np.savez_compressed(folder/"reference_visibility.npz", xyz=xyz, visible=ref_classes==VISIBLE,
                unseen=ref_classes==UNSEEN,ambiguous=ref_classes==AMBIGUOUS,
                visible_input_view_count=(status==SEEN).sum(axis=0).astype("u1"), per_input_status=status,
                per_input_projected_depth=z,per_input_surface_depth=measured,
                per_input_stable_depth=stable, per_input_normalized_residual=(z-measured)/scale,
                input_names=np.array(train),legacy_class=np.argmax(archive_legacy,axis=0)+1)
            np.testing.assert_array_equal((ref_classes>=VISIBLE)&(ref_classes<=AMBIGUOUS),True)
            near_angles = angles(np,xyz,test,train,cameras)
            for view in train+test:
                # Two closest evaluation camera centers corroborate target surfaces. No renderer depth is read.
                peers = sorted((v for v in test if v!=view),
                               key=lambda v: np.linalg.norm(cameras[v].center-cameras[view].center))[:2]
                foreground = is_fg[view]
                depth,safe = front[view]
                v,u = np.where(safe)
                points = backproject(np,cameras[view],u,v,depth[v,u])
                if len(points):
                    uv_check,depth_check,inside_check = cameras[view].project(points)
                    np.testing.assert_array_equal(inside_check,True)
                    np.testing.assert_allclose(uv_check,np.column_stack((u+.5,v+.5)),rtol=0,atol=1e-8)
                    np.testing.assert_allclose(depth_check,depth[v,u],rtol=0,atol=1e-8)
                z, d, good, _ = evidence(np,points,peers,front,cameras)
                corroborated = (good & (np.abs(z-d)<=.08*scale)).any(axis=0)
                v,u,points = v[corroborated],u[corroborated],points[corroborated]
                ez, ed, stable, outside = evidence(np,points,train,front,cameras)
                variants = {}
                for mode, thresholds in MODES.items():
                    statuses = classify(np,ez,ed,stable,outside,scale,thresholds)
                    labels = np.zeros(foreground.shape,dtype="u1")
                    labels[foreground] = UNASSIGNED
                    labels[foreground & (depth>0)] = AMBIGUOUS
                    labels[v,u] = reduce_status(np,statuses)
                    groups = masks_from_labels(np,labels,foreground)
                    variants[mode] = labels
                    if view in test:
                        h = digest(labels.tobytes()).hexdigest()
                        counts = {n:int(mask.sum()) for n,mask in groups.items()}
                        rows.append({"object":name,"view":view,"mode":mode,"foreground_pixels":int(foreground.sum()),
                                     **{f"{n}_pixels":k for n,k in counts.items()},
                                     **{f"{n}_ratio":k/int(foreground.sum()) for n,k in counts.items()},
                                     "corroborated_pixels":int(corroborated.sum()),"mask_sha256":h,
                                     "peer_views":" ".join(peers),"min_input_angle_deg":near_angles[view],
                                     "angle_proxy":"near" if near_angles[view]<20 else
                                         "intermediate" if near_angles[view]<45 else "far"})
                if view in test:
                    primary = masks_from_labels(np,variants["primary"],foreground)
                    np.savez_compressed(folder/"masks"/view.replace(".png",".npz"), **variants,foreground_mask=foreground,
                                        **{f"{k}_mask":v for k,v in primary.items()})
                Image.fromarray(paint(np,truths[view],variants["primary"])).save(folder/"overlays"/view)
            q = [r for r in rows if r["object"]==name and r["mode"]=="primary"]
            frac = sum(r["visible_pixels"]+r["unseen_pixels"] for r in q)/sum(r["foreground_pixels"] for r in q)
            support = {label:sum(r[f"{label}_pixels"]>=MIN_PIXELS for r in q) for label in ("visible","unseen")}
            passed = frac>=MIN_RELIABLE_FRACTION and min(support.values())>=MIN_REGION_VIEWS
            quality[name] = {"fg_reliable_ratio":frac,"eligible_views":support,"primary_pixel_gate":passed,
                             "raw_reference_points":raw_count,"filtered_reference_points":len(cloud),
                             "direct_mvs_axial_validated":calibrated, "depth_validation_views":len(valid_by_view),
                             "depth_reference_median_agree":median(d["depth_reference_agree_within_0_08"] for d in valid_by_view)
                                 if valid_by_view else None,
                             "reference_labels":{n:int((ref_classes==k).sum()) for n,k in LABELS.items()}}
            depth_audit[name] = detail
            print(f"{name}: reliable foreground {frac:.1%}, qualified visible/unseen {support}, gate {passed}",flush=True)
    write_table(output/"visibility_mask_audit.csv",rows)
    write_json(output/"visibility_quality.json",quality)
    write_json(output/"depth_camera_audit.json",depth_audit)
    return rows,quality,reference


def score_maps(np, cv2, prediction, truth, kernel, truth_filtered, truth_variance):
    a = prediction.astype(np.float64)/255
    am = cv2.sepFilter2D(a,-1,kernel,kernel,borderType=cv2.BORDER_CONSTANT)
    smooth = lambda value: cv2.sepFilter2D(value,-1,kernel,kernel,borderType=cv2.BORDER_CONSTANT)
    am2,bm2 = am**2,truth_filtered**2
    product = am*truth_filtered
    ssim = ((2*product+.0001)*(2*(smooth(a*truth)-product)+.0009) /
            ((am2+bm2+.0001)*(smooth(a*a)-am2+truth_variance+.0009)))
    absolute = abs(a-truth)
    return (absolute**2).mean(axis=-1), absolute.mean(axis=-1), ssim.mean(axis=-1)


def score_view_job(np, cv2, output, name, view, record, sources, audits, proxy):
    from PIL import Image

    folder = output/name
    with np.load(folder/"masks"/Path(view).with_suffix(".npz")) as archive:
        foreground = archive["foreground_mask"]
        variants = {k:archive[k] for k in MODES}
    y,x = np.where(foreground)
    h,w = foreground.shape
    # Five surrounding pixels preserve every 11x11 legacy SSIM window at foreground centers.
    bounds = np.s_[max(0,y.min()-5):min(h,y.max()+6),max(0,x.min()-5):min(w,x.max()+6)]
    truth_path = ROOT/record["scene"]/"images_4"/view
    truth = pixels(np,truth_path)[bounds].astype(np.float64)/255
    filt = cv2.getGaussianKernel(11,1.5)
    bm = cv2.sepFilter2D(truth,-1,filt,filt,borderType=cv2.BORDER_CONSTANT)
    bv = cv2.sepFilter2D(truth*truth,-1,filt,filt,borderType=cv2.BORDER_CONSTANT)-bm**2
    base = foreground[bounds]
    masks = {("foreground","foreground"):(base,base,audits["primary"]["mask_sha256"])}
    if proxy:
        masks[("camera_proxy",audits["primary"]["angle_proxy"])] = base,base,audits["primary"]["mask_sha256"]
    for mode,labels in variants.items():
        require(digest(labels.tobytes()).hexdigest()==audits[mode]["mask_sha256"],"Saved mask digest mismatch")
        m = masks_from_labels(np,labels,foreground)
        for region in ("visible","unseen","ambiguous"):
            inside = m[region][bounds]
            core = cv2.erode(inside.astype("u1"),np.ones((11,11),dtype="u1"),
                             borderType=cv2.BORDER_CONSTANT,borderValue=0).astype(bool)
            masks[mode,region] = inside,core,audits[mode]["mask_sha256"]
        # For sensitivity, hold the eligible camera list fixed across the three thresholds.
        for region in ("visible","unseen"):
            if all(audits[k][f"{region}_pixels"]>=MIN_PIXELS for k in MODES):
                masks[mode+"_common_views",region] = masks[mode,region]
    counts = {k:(int(mask.sum()),int(core.sum())) for k,(mask,core,_) in masks.items()}
    results, hashes = [], {}
    for block,cases in sources.items():
        for arm,(folder,stages,expected) in cases.items():
            for stage in stages:
                path = folder/stage/view
                content = path.read_bytes()
                hashes[block,arm,stage] = digest(content).hexdigest()
                with Image.open(path) as image:
                    require(image.mode=="RGB" and image.size==SIZE,f"Invalid archived RGB raster {path}")
                    prediction = np.array(image.crop((bounds[1].start,bounds[0].start,bounds[1].stop,bounds[0].stop)))
                sq,ab,ssim = score_maps(np,cv2,prediction,truth,filt,bm,bv)
                for (mode,region),(mask,core,mask_hash) in masks.items():
                    n,center_count = counts[mode,region]
                    error = float(sq[mask].mean()) if n>=MIN_PIXELS else None
                    psnr = float(-10*np.log10(error)) if error is not None and error>0 else None
                    sr = float(ssim[core].mean()) if center_count>=MIN_SSIM and n>=MIN_PIXELS else None
                    row = {"experiment":block,"object":name,"arm":arm,"stage":stage,"view":view,"mode":mode,
                           "region":region,"mask_sha256":mask_hash,"pixels":n,"ssim_centers":center_count,"PSNR":psnr,
                           "SSIM":sr,"MSE":error,"MAE":float(ab[mask].mean()) if error is not None else None,
                           "LPIPS":None,"psnr_status":"measured" if psnr is not None else
                               ("insufficient_pixels" if n<MIN_PIXELS else "zero_error"),
                           "ssim_status":"measured" if sr is not None else "insufficient_internal_centers"}
                    results.append(row)
                    if region=="foreground":
                        np.testing.assert_allclose([psnr,sr],expected[stage,view],atol=1e-10,rtol=0,
                                                   err_msg=str(path))
    return results,hashes


def evaluate(np,cv2,output,views,records,mask_rows,quality,audit):
    archived = {}
    for block, root in INPUTS.items():
        lookup = {(r["object"],r["arm"],r["stage"],r["view"]):(float(r["PSNR_fg"]),float(r["SSIM_fg"]))
                  for r in read_table(root/"per_view.csv")}
        archived[block] = lookup
    modes = defaultdict(dict)
    for row in mask_rows:
        modes[row["object"],row["view"]][row["mode"]] = row
    rows = []
    proxy = not all(x["primary_pixel_gate"] for x in quality.values())
    work = output/"score_progress"
    work.mkdir(exist_ok=True)
    runner_digest = file_record(Path(__file__).resolve())["sha256"]
    for name,item in views.items():
        paths = {}
        for block,cases in records.items():
            paths[block] = {arm:(path,stages,{(stage,v):archived[block][name,arm,stage,v]
                            for stage in stages for v in item["test"]}) for arm,(path,stages) in cases[name].items()}
        jobs = [(name,v,item,paths,modes[name,v]) for v in item["test"]]
        fingerprint = digest(json.dumps([runner_digest, proxy, file_record(output/"visibility_mask_audit.csv")["sha256"],
            [audit[b]["objects"][name] for b in INPUTS]],sort_keys=True).encode()).hexdigest()
        part = work/f"{name}.json"
        if part.is_file():
            stage = json.loads(part.read_text())
            require(stage["fingerprint"]==fingerprint,f"Score shard source differs: {part}")
        else:
            scored = []
            digests = defaultdict(digest)
            with ThreadPoolExecutor(max_workers=4) as executor:
                results = executor.map(lambda job:score_view_job(np,cv2,output,*job,proxy), jobs)
                for job,result in zip(jobs,results,strict=True):
                    view_rows, hashes = result
                    scored.extend(view_rows)
                    for key,value in hashes.items():
                        digests[key].update(f"{job[1]} {value}\n".encode())
            stage = {"fingerprint":fingerprint,"rows":scored,
                     "digests":[[*key,h.hexdigest()] for key,h in digests.items()]}
            temp = part.with_suffix(".tmp")
            write_json(temp,stage)
            temp.replace(part)
        rows.extend(stage["rows"])
        for block,arm,stage_name,h in stage["digests"]:
            audit[block]["objects"][name]["conditions"][arm].setdefault(
                "render_filename_sha256_manifest",{})[stage_name] = h
        print(f"{name}: 58 named held-out views region-scored and archived foreground reproduced",flush=True)
    require(sum(r["region"]=="foreground" for r in rows)==4872,"Incomplete rescoring")
    write_json(output/"source_artifact_audit.json",audit)
    write_table(output/"per_view_region_metrics.csv",rows)
    return rows,proxy


def aggregate_views(rows):
    def metric(k):
        data = [r[k] for r in rows if r[k] is not None]
        return mean(data) if data else None
    n = sum(r["pixels"] for r in rows if r["MSE"] is not None)
    # Counts weight pixels and each pixel's RGB channels are equally weighted.
    mse = sum(r["MSE"]*r["pixels"] for r in rows if r["MSE"] is not None)/n if n else None
    return {**{k:metric(k) for k in ("PSNR","SSIM","MSE","MAE","LPIPS")},"pooled_MSE":mse,
            "pooled_PSNR": -10*log10(mse) if mse else None,"valid_pixels":n,
            "valid_PSNR_views":sum(r["PSNR"] is not None for r in rows),
            "valid_SSIM_views":sum(r["SSIM"] is not None for r in rows),
            "excluded_PSNR_views":" ".join(r["view"] for r in rows if r["PSNR"] is None),
            "excluded_SSIM_views":" ".join(r["view"] for r in rows if r["SSIM"] is None)}


def grouped(rows,fields):
    out = defaultdict(list)
    for row in rows:
        out[tuple(row[key] for key in fields)].append(row)
    return out


def pooled_mix(rows):
    n = sum(r["valid_pixels"] for r in rows)
    mse = sum(r["pooled_MSE"]*r["valid_pixels"] for r in rows if r["pooled_MSE"] is not None)/n if n else None
    return {"all_objects_pixels":n,"all_objects_pooled_MSE":mse,
            "all_objects_pooled_PSNR":-10*log10(mse) if mse else None}


def descriptors(values,better):
    if not values:
        return dict(mean=None, median=None, minimum=None, maximum=None, improved=None,
                    exclude_best=None,best_object=None)
    scores = [v for _,v in values]
    i = max(range(len(values)),key=lambda i:better*scores[i])
    other = scores[:i]+scores[i+1:]
    return dict(mean=mean(scores),median=median(scores),minimum=min(scores),maximum=max(scores),
                improved=sum(better*v>0 for v in scores),exclude_best=mean(other) if other else None,
                best_object=values[i][0])


def make_tables(output, rows, quality):
    keys = ("experiment","object","mode","region","arm","stage")
    arm_groups = grouped(rows,keys)
    object_rows = []
    scores = {}
    for key,items in arm_groups.items():
        total = aggregate_views(items)
        entry = dict(zip(keys,key,strict=True),**total)
        entry["pixel_quality_gate"] = quality[key[1]]["primary_pixel_gate"] if key[2] not in ("foreground","camera_proxy") else None
        entry["primary_region_PSNR_eligible"] = entry["pixel_quality_gate"] and total["valid_PSNR_views"]>=MIN_REGION_VIEWS if entry["pixel_quality_gate"] is not None else None
        scores[key] = entry
        object_rows.append(entry)
    write_table(output/"per_object_region_metrics.csv",object_rows)
    summary = []
    for key, items in grouped(object_rows,("experiment","mode","region","arm","stage")).items():
        summary.append(dict(zip(("experiment","mode","region","arm","stage"),key,strict=True),
            eligible_objects=sum(r["PSNR"] is not None for r in items),
            primary_supported_objects=sum(bool(r["primary_region_PSNR_eligible"]) for r in items),
            **{metric: mean(r[metric] for r in items if r[metric] is not None)
               if any(r[metric] is not None for r in items) else None for metric in ("PSNR","SSIM","MSE","MAE","LPIPS")},
            **pooled_mix(items)))
    write_table(output/"region_summary.csv",summary)

    pairs, change, contribution = [], [], []
    for block,name,mode,region in dict.fromkeys(key[:4] for key in arm_groups):
        prefix = (block,name,mode,region)
        for hi,lo in PAIRS[block]:
            temporal = {}
            for stage in STAGES[:2]:
                h,l = scores[(*prefix,hi,stage)],scores[(*prefix,lo,stage)]
                a,b = arm_groups[(*prefix,hi,stage)],arm_groups[(*prefix,lo,stage)]
                require([(r["view"],r["mask_sha256"],r["psnr_status"],r["ssim_status"]) for r in a]
                        ==[(r["view"],r["mask_sha256"],r["psnr_status"],r["ssim_status"]) for r in b],
                        "Unmatched pair masks or eligibility")
                contrast = {"experiment":block,"object":name,"mode":mode,"region":region,
                            "comparison":f"{hi}-{lo}","stage":stage,"paired_views":h["valid_PSNR_views"],
                            "paired_SSIM_views":h["valid_SSIM_views"],"excluded_views":h["excluded_PSNR_views"],
                            "primary_region_eligible": h["primary_region_PSNR_eligible"]}
                for metric in ("PSNR","SSIM","MSE","MAE","pooled_PSNR","pooled_MSE"):
                    contrast[f"delta_{metric}"] = h[metric]-l[metric] if h[metric] is not None and l[metric] is not None else None
                pairs.append(contrast)
                temporal[stage] = contrast["delta_PSNR"],contrast["delta_SSIM"]
            initial, final = (temporal[k][0] for k in STAGES[:2])
            change.append({"experiment":block,"object":name,"mode":mode,"region":region,
                "comparison":f"{hi}-{lo}","immediate_delta_PSNR":initial,"final_delta_PSNR":final,
                "final_minus_immediate_delta":final-initial if final is not None and initial is not None else None,
                "immediate_delta_SSIM":temporal["immediate"][1],"final_delta_SSIM":temporal["final"][1],
                "PSNR_pattern":("unmeasured" if initial is None or final is None else
                    "A_initial_and_final_positive" if initial>0 and final>0 else
                    "B_initial_positive_final_negative_or_zero" if initial>0 else
                    "C_final_positive_only" if final>0 else "neither_positive")})
        for arm in ARMS[block][1:]:
            a,b = scores[(*prefix,arm,"final")],scores[(*prefix,arm,STAGES[-1])]
            contribution.append({"experiment":block,"object":name,"mode":mode,"region":region,"arm":arm,
                                 "paired_views":a["valid_PSNR_views"],
                                 **{f"full_minus_removed_{m}":a[m]-b[m] if a[m] is not None and b[m] is not None else None
                                    for m in ("PSNR","SSIM","MSE","MAE")}})
    write_table(output/"paired_region_comparison.csv",pairs)
    write_table(output/"insertion_vs_final.csv",change)
    write_table(output/"lineage_removal_region_metrics.csv",contribution)
    stats = []
    pfields = ("experiment","mode","region","stage","comparison")
    for key,items in grouped(pairs,pfields).items():
        row = dict(zip(pfields,key,strict=True))
        for metric in ("PSNR","SSIM","MSE","MAE","pooled_PSNR","pooled_MSE"):
            values = [(r["object"],r[f"delta_{metric}"]) for r in items if r[f"delta_{metric}"] is not None]
            if metric=="PSNR":
                row["objects_with_PSNR"] = len(values)
                row["quality_eligible_objects"] = sum(bool(r["primary_region_eligible"]) for r in items)
            row.update({f"{metric}_{label}":v for label,v in descriptors(values,-1 if metric.endswith(("MSE","MAE")) else 1).items()})
        stats.append(row)
    write_table(output/"paired_region_summary.csv",stats)

    aa = []
    fields = ("object","mode","region","stage")
    second = grouped([r for r in pairs if r["experiment"]=="E1-2"],fields)
    for key,items in second.items():
        group = {r["comparison"]:r for r in items}
        repeat = group["B5-repeat-B5"]
        row = dict(zip(fields,key,strict=True),paired_views=repeat["paired_views"],
                   primary_region_eligible=repeat["primary_region_eligible"])
        for metric in ("PSNR","SSIM"):
            noise = repeat[f"delta_{metric}"]
            row[f"repeat_minus_B5_{metric}"] = noise
            row[f"abs_AA_{metric}"] = abs(noise) if noise is not None else None
            for other in ("B2","B4"):
                left,right = (group[f"{arm}-{other}"][f"delta_{metric}"] for arm in ("B5","B5-repeat"))
                row[f"B5_minus_{other}_{metric}"] = left
                row[f"B5_repeat_minus_{other}_{metric}"] = right
                row[f"both_oracles_beat_{other}_beyond_AA_{metric}"] = (min(left,right)>abs(noise)
                    if all(v is not None for v in (left,right,noise)) else None)
        aa.append(row)
    write_table(output/"aa_region_reproducibility.csv",aa)
    return stats,aa


def load_final(np, torch, path):
    numpy_types = [np.core.multiarray.scalar, np.dtype, type(np.dtype("float64")), type(np.dtype("float32"))]
    with torch.serialization.safe_globals(numpy_types):
        state,iteration = torch.load(path,map_location="cpu",weights_only=True)
    require(iteration==1000 and len(state)==12, f"Invalid saved checkpoint {path}")
    return state


def candidate_labels(np, reference, points, scale, exact_rows=None):
    from scipy.spatial import cKDTree

    names = ("visible","unseen","ambiguous")
    labels = sum(reference[key].astype("u1")*LABELS[key] for key in names)
    if exact_rows is not None:
        np.testing.assert_array_equal(points,reference["xyz"][exact_rows])
        return labels[exact_rows]
    tree = cKDTree(reference["xyz"])
    support = tree.query_ball_point(points,.04*scale)
    result = np.full(len(points),UNASSIGNED,dtype="u1")
    for i,ids in enumerate(support):
        if ids:
            values = np.unique(labels[ids])
            result[i] = values[0] if len(values)==1 else AMBIGUOUS
    return result


def attributes(np, torch, output, configs, records):
    from plyfile import PlyData

    rows = []
    for name,record in configs["E1-1"]["objects"].items():
        scale = record["scale"]
        state = load_common(torch,read_checked(record["checkpoint"]),"cpu")
        with np.load(output/name/"reference_visibility.npz") as a:
            ref = {k:a[k] for k in ("xyz","visible","unseen","ambiguous")}
        with np.load(read_checked(record["candidates"])) as a:
            setup1 = candidate_attributes(np,state,scale,a)
            oracle_rows = a["reference_row"]
        with np.load(read_checked(configs["E1-2"]["objects"][name]["candidates"])) as b:
            setup2 = initial_attributes(np,state,scale,b)
        for block,setup in zip(INPUTS,(setup1,setup2),strict=True):
            for arm,(path,_) in records[block][name].items():
                vertices = PlyData.read(path/"final_post_adc.ply")["vertex"].data
                final = load_final(np,torch,path/"model/chkpnt1000.pth")
                xyz = np.column_stack([vertices[k] for k in "xyz"])
                np.testing.assert_array_equal(final[1].detach().numpy(),xyz)
                for fields, slot in (([f"f_dc_{i}" for i in range(3)],2),
                                     ([f"scale_{i}" for i in range(3)],4),
                                     (["opacity"],6)):
                    expected = final[slot].detach().numpy().reshape(len(xyz),len(fields))
                    np.testing.assert_array_equal(np.column_stack([vertices[k] for k in fields]),expected)
                with np.load(path/"final_lineage.npz") as lineage:
                    np.testing.assert_array_equal(lineage["xyz"],xyz)
                    origin,gen = lineage["origin"],lineage["generation"]
                    opacity = lineage["opacity"].reshape(-1)
                np.testing.assert_allclose(opacity,1/(1+np.exp(-vertices["opacity"])),rtol=1e-6,atol=1e-7)
                require(((origin>=-1)&(origin<128)&(gen>=0)).all(), "Invalid lineage IDs")
                if arm in ("A1","B1"):
                    require((origin==-1).all(),"Vanilla has inserted lineage")
                    continue
                initial = setup[arm]
                exact = arm in ("A2","A3","A4","B5","B5-repeat")
                cls = candidate_labels(np,ref,initial["xyz"],scale,oracle_rows if exact else None)
                dc = np.column_stack([vertices[f"f_dc_{i}"] for i in range(3)])
                logs = np.column_stack([vertices[f"scale_{i}"] for i in range(3)])
                for region,code in LABELS.items():
                    candidates = cls==code
                    for kind,group in (("original",gen==0),("descendant",gen>0),("all_lineage",np.ones_like(gen,bool))):
                        active = (origin>=0)&candidates[np.maximum(origin,0)]&group
                        ids = origin[active]
                        movement = np.linalg.norm(xyz[active]-initial["xyz"][ids],axis=1)/scale
                        distance_dc = np.linalg.norm(dc[active]-initial["f_dc"][ids,0,:],axis=1)
                        used = int(candidates.sum())
                        n_origins = len(np.unique(ids))
                        med = lambda a:float(np.median(a)) if len(a) else None
                        rows.append({"experiment":block,"object":name,"arm":arm,"initial_visibility":region,
                            "initial_label_basis":"exact_oracle_row" if exact else "unanimity_within_norm_0.04",
                            "final_row_kind":kind,"initial_candidates":used,"final_rows":len(ids),
                            "represented_original_ids":n_origins,"survival_fraction":n_origins/used if used else None,
                            "median_displacement_norm":med(movement),"initial_opacity":.05,
                            "median_final_opacity":med(opacity[active]),"initial_scale_norm":.04,
                            "median_final_geomean_scale_norm":med(np.exp(logs[active].mean(axis=1))/scale),
                            "median_SH_DC_L2_change":med(distance_dc)})
        print(f"{name}: verified post-ADC PLY/checkpoint tensors and lineage",flush=True)
    write_table(output/"gaussian_attribute_analysis.csv",rows)


def panels(np, output, views, records, rows):
    from PIL import Image, ImageDraw

    for name,record in views.items():
        eligible = [r for r in rows if r["object"]==name and r["mode"]=="primary"]
        ordered = sorted(eligible,key=lambda r:r["min_input_angle_deg"])
        set_of_views = dict.fromkeys(r["view"] for r in [ordered[0],ordered[len(ordered)//2],ordered[-1],
                                        max(ordered,key=lambda r:r["unseen_pixels"])])
        for block, listing in (("E1-1",("A1","A2","A3","A4")),("E1-2",("B1","B2","B3","B4","B5","B5-repeat"))):
            folder = output/name/"comparison"/block
            folder.mkdir(parents=True)
            width,height = 240,180
            for view in set_of_views:
                p = Image.new("RGB",(width*(len(listing)+2),2*(height+29)),"#222222")
                draw = ImageDraw.Draw(p)
                for j,stage in enumerate(STAGES[:2]):
                    base = j*(height+29)
                    labels = ("Original GT","Visibility",*listing)
                    paths = [ROOT/record["scene"]/"images_4"/view,output/name/"overlays"/view,
                             *(records[block][name][a][0]/stage/view for a in listing)]
                    for i,(label,path) in enumerate(zip(labels,paths,strict=True)):
                        with Image.open(path) as pic:
                            p.paste(pic.resize((width,height)),(i*width,base+27))
                        draw.text((i*width+7,base+7),f"{label} | {stage}",fill="white")
                p.save(folder/view)


def synthetic(np):
    # None of the uncertain depth cases may become unseen without independent positive evidence.
    z = np.array([[1.,2,2,.5,2,2],[2,2,2,2,2,2]])
    d = np.array([[1.,1,1,1,0,1],[1,1,1,1,1,1]])
    stable = np.array([[1,1,1,1,0,1],[1,1,0,1,1,0]],bool)
    outside = np.zeros_like(stable)
    outside[1,5] = True
    status = classify(np,z,d,stable,outside,1.,MODES["primary"])
    np.testing.assert_array_equal(reduce_status(np,status),[VISIBLE,UNSEEN,AMBIGUOUS,AMBIGUOUS,AMBIGUOUS,UNSEEN])
    np.testing.assert_array_equal(descriptors([("a",1),("b",2),("c",-1)],1)["exclude_best"],0)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=DEFAULT)
    parser.add_argument("--resume",action="store_true",help="Reuse completed visibility masks and scoring shards")
    args = parser.parse_args()
    output = args.output.resolve()
    require(output != RUNS and output.is_relative_to(RUNS),"Use a new output directory under runs/")
    np = configure_local_dependencies()
    import cv2
    import torch

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    if args.resume:
        require((output/"visibility_quality.json").is_file(),"Completed mask stage is required for --resume")
        require(json.loads((output/"visibility_config.json").read_text())==json.loads(json.dumps(geometry_protocol())),
                "Stored visibility protocol differs")
        require(not (output/"completion_audit.json").exists(),"Output is already complete")
    else:
        output.mkdir(parents=True,exist_ok=False)
    synthetic(np)
    config = {"experiment":"E1-3","source_blocks":{k:str(v.relative_to(ROOT)) for k,v in INPUTS.items()},
              "runner":file_record(Path(__file__).resolve()),"device":"CPU","python":sys.version.split()[0],
              "numpy":np.__version__,"opencv":cv2.__version__,"torch":str(torch.__version__),
              "final_phase":"archived after ADC at step 1000","initial_phase":"common at 600 with insertion applied before optimization",
              "standalone_600_baseline":"A1/B1 immediate", "midstage_png":"unavailable in both archives"}
    write_json(output/"config.json",config)
    write_json(output/"visibility_config.json",geometry_protocol())
    configs, views, records, audit = census(np,output)
    if args.resume:
        rows = read_table(output/"visibility_mask_audit.csv")
        for row in rows:
            for k in ("foreground_pixels","visible_pixels","unseen_pixels","ambiguous_pixels","unassigned_pixels","corroborated_pixels"):
                row[k] = int(row[k])
            row["min_input_angle_deg"] = float(row["min_input_angle_deg"])
        quality = json.loads((output/"visibility_quality.json").read_text())
        config["resumed_from_completed_masks"] = True
        write_json(output/"config.json",config)
    else:
        rows,quality,_ = build_masks(np,cv2,output,views)
    if not all((output/name/"comparison"/block).is_dir() for name in views for block in INPUTS):
        panels(np,output,views,records,rows)
    attributes(np,torch,output,configs,records)
    cache = Path(torch.hub.get_dir())/"checkpoints"
    required = [cache/k for k in ("vgg16-397923af.pth","vgg.pth")]
    require(not all(p.exists() for p in required),"Official weights available; use an explicitly configured CPU LPIPS pass")
    lpips = {"status":"unmeasured","missing_official_weights":[str(p) for p in required if not p.exists()]}
    result,proxy = evaluate(np,cv2,output,views,records,rows,quality,audit)
    stats,aa = make_tables(output,result,quality)
    report(output,quality,stats,aa,lpips,proxy)
    for block in audit.values():
        for source in block["tables_and_reports"]:
            read_checked(source)
    write_json(output/"completion_audit.json",{"status":"complete","cpu_only":True,"gpu_reused_render_count":4872,
        "views":174,"experiment_conditions":30,"masks_pass":all(q["primary_pixel_gate"] for q in quality.values()),
        "angle_proxy_used":proxy,"lpips":lpips,"scored_rows":len(result),
        "source_tables_unchanged":True,"outputs":[file_record(f) for f in sorted(output.glob("*.csv"))]})
    print(f"Complete: {output/'completion_audit.json'}",flush=True)


def report(output, quality, summaries, aa, lpips, proxy):
    def display(value, digits=3):
        return f"{value:+.{digits}f}" if value is not None else "미측정"

    def fmt_pair(row):
        return f"{display(row['PSNR_mean'])} / {display(row['SSIM_mean'],5)}"

    indexed = {(r["experiment"],r["mode"],r["region"],r["stage"],r["comparison"]):r for r in summaries}
    def get(block,mode,region,stage,contrast):
        return indexed.get((block,mode,region,stage,contrast),{})

    def psnr(block,contrast,region,stage="final",mode="primary"):
        return display(get(block,mode,region,stage,contrast).get("PSNR_mean"))

    lines = ["# E1-3 · Visibility-Aware Evaluation of Gaussian Insertion", "",
        "## 데이터 무결성과 평가 범위", "",
        "E1-1의 1,914장과 E1-2의 2,958장을 평가했다. 두 실험은 CO3Dv2 Toybus 개발 객체 3개와 같은 6/58뷰 및 "
        "600회 체크포인트를 사용했다. A군과 B군의 통제 비교는 각 실험 내에서 계산했다. "
        "원본 JPEG와 마스크를 기존 affine으로 재구성해 저장 평가 원본과 픽셀 단위로 맞췄다. "
        "각 렌더 PNG는 명시적인 뷰 이름과 저장 카메라 레코드로 대응시켰고 전경 점수를 재현했다. "
        "삽입 직후와 1,000회 ADC 이후 렌더를 사용했다. A1/B1의 삽입 직후는 공통 600회 상태이고 "
        "중간 시점 PNG는 아카이브에 없었다.", "",
        "## 표면 가시성 마스크", "",
        "CO3D의 float16 비트 패턴 depth PNG에 annotation scale을 곱하고 유효 depth mask를 적용했다. "
        "원본과 같은 최근접 affine을 적용한 뒤 카메라 Z와 참조점 투영을 대조했다. 깊이 단위는 CO3D world 단위다. "
        "깊이 표본이 희소한 경우 이전 12뷰 전경 투표를 통과한 원본 PLY에서 픽셀별 가장 가까운 표면을 사용했다. "
        "3×3 이웃 안정성, 2px 실루엣 여유, MVS/PLY 일치, 인접 홀드아웃 깊이 재투영으로 표면을 검사했다. "
        "작은 깊이 빈칸은 최대 2px 내 행·열 증거와 같은 깊이 범위를 요구했다. "
        "두 출처 모두 사진측량 기반이며 실제 표면의 독립 정답은 없다. "
        "모델 출력과 독립적으로 만든 뷰별 마스크를 모든 실험군에 재사용했다. "
        "Oracle RGB의 원본 사진측량 뷰 목록은 미기록이고, E1-1 참조 전경 필터에는 객체당 평가 10뷰가 포함됐다. "
        "[CO3D annotation](https://github.com/facebookresearch/co3d/blob/main/co3d/dataset/data_types.py) · "
        "[공식 depth decoder](https://github.com/facebookresearch/pytorch3d/blob/main/pytorch3d/implicitron/dataset/utils.py)", "",
        "입력 6뷰 중 한 뷰라도 깊이 차이가 정규화 .04 이내면 visible로 분류했다. "
        "모든 입력에서 검증된 가림(.08 이상 뒤쪽) 또는 여유 범위를 포함한 시야 밖이면 unseen으로 분류했다. "
        "깊이 모순, 희소 깊이 또는 실루엣 경계는 ambiguous에 남겼다. 평가 표면 깊이가 아예 남지 않은 전경은 unassigned다. "
        "민감도 조건의 visible/occluded 기준은 tight .025/.10, relaxed .06/.07이다. "
        "공통 유효 시점의 민감도 비교는 common_views가 붙은 행에 있다.", "",
        "| 객체 | 신뢰 분류 비율 | Visible 유효 뷰 | Unseen 유효 뷰 | 픽셀 품질 기준 |",
        "|---|---:|---:|---:|---|"]
    for name,item in quality.items():
        lines.append(f"| {name} | {item['fg_reliable_ratio']:.2%} | {item['eligible_views']['visible']}/58 "
                     f"| {item['eligible_views']['unseen']}/58 | {'통과' if item['primary_pixel_gate'] else '미달'} |")
    lines += ["", f"렌더 성능 확인 전에 영역당 {MIN_PIXELS}픽셀과 객체별 visible/unseen 각각 {MIN_REGION_VIEWS}뷰, "
              f"전경 중 {MIN_RELIABLE_FRACTION:.0%} 신뢰 분류 비율을 정했다. 전경은 보관 SSIM 계산을 재현했다. "
              f"영역 SSIM은 11×11 창이 내부에 모두 들어가는 중심점 {MIN_SSIM}개 이상에 한해 계산했다. "
              "객체별 점수는 유효 뷰 평균이고 주 결과는 객체 균등 평균이다. Pooled PSNR은 유효 픽셀의 MSE를 합산해 변환했다. "
              "같은 뷰와 마스크끼리 짝지었다. LPIPS는 공식 가중치가 캐시에 없어 미측정이다.", ""]
    if proxy:
        lines += ["세 객체를 모두 포괄하는 픽셀 기준에 미달해 Near/Intermediate/Far 대체 분석을 수행했다. "
                  "참조 중앙에서 평가 카메라 중심과 각 입력 카메라 중심을 향하는 방향 사이의 최소 각도를 썼다. "
                  "Near는 20도 미만, Intermediate는 20도 이상 45도 미만, Far는 45도 이상이다. "
                  "각도 구간은 시점 차이의 지표이며 각 점수는 해당 이미지의 전체 전경에서 계산했다.", ""]
    lines += ["## 짝지은 결과", "", "표의 값은 ΔPSNR(dB) / ΔSSIM이다. 픽셀 품질 기준에 미달한 객체의 영역 점수는 기술적 진단이다.", ""]
    for block in INPUTS:
        lines += [f"### {block}", "", "| 비교 | 최종 Foreground | 최종 Visible | 최종 Unseen | Unseen 객체 수 |",
                  "|---|---:|---:|---:|---:|"]
        for hi,lo in PAIRS[block]:
            pair = f"{hi}-{lo}"
            fg,vis,uv = (get(block,m,r,"final",pair) for m,r in
                         (("foreground","foreground"),("primary","visible"),("primary","unseen")))
            lines.append(f"| {pair} | {fmt_pair(fg)} | {fmt_pair(vis)} | {fmt_pair(uv)} "
                         f"| {uv['objects_with_PSNR']}/3 측정, {uv['quality_eligible_objects']} 품질 통과 |")
        lines.append("")
    lines += ["## 삽입 직후와 최종", "",
              "기록된 초기 loss와 held-out 품질을 구분했다. 같은 표본에서 배치군과 대조군의 차이를 두 시점에서 비교했다. "
              "델타 감소는 해당 품질 지표에서 상대 이득이 줄었음을 보여 주며, 색상 정보 소실의 인과 증거로는 제한적이다.", "",
              "| 비교 | 영역 | 직후 ΔPSNR | 최종 ΔPSNR |", "|---|---|---:|---:|"]
    for block,contrast in (("E1-1","A3-A2"),("E1-2","B5-B2"),("E1-2","B5-repeat-B2")):
        for mode,region in (("foreground","foreground"),("primary","visible"),("primary","unseen")):
            val = [psnr(block,contrast,region,stage,mode) for stage in STAGES[:2]]
            lines.append(f"| {contrast} | {region} | {val[0]} | {val[1]} |")
    if proxy:
        lines += ["","## 각도 대체 분석", "", "| 비교 | Near ΔPSNR | Intermediate ΔPSNR | Far ΔPSNR |",
                  "|---|---:|---:|---:|"]
        for block,contrast in (("E1-2","B2-B1"),("E1-2","B5-B2"),("E1-2","B5-repeat-B2"),
                               ("E1-2","B5-B4"),("E1-2","B5-repeat-B4"),("E1-2","B5-repeat-B5"),("E1-1","A3-A2")):
            lines.append(f"| {contrast} | "+" | ".join(
                psnr(block,contrast,r,mode="camera_proxy") for r in ("near","intermediate","far"))+" |")
        lines += ["", "각도 구간별 참여 객체 수는 [대비 집계](paired_region_summary.csv)에 기록했다."]
    lines += ["","## 영역별 A/A와 Gaussian 계보", "",
              "Oracle 두 실행이 각각 Random/Voxel 대비 좋은지, 두 효과가 같은 객체의 절대 A/A 차이보다 큰지 기록했다.", "",
              "| 객체 | Visible 절대 A/A dB | Unseen 절대 A/A dB |", "|---|---:|---:|"]
    for name in quality:
        vals = {r["region"]:r["abs_AA_PSNR"] for r in aa if r["object"]==name and r["mode"]=="primary"
                and r["stage"]=="final"}
        lines.append(f"| {name} | {display(vals.get('visible'))} | {display(vals.get('unseen'))} |")
    lines += ["", "최종 checkpoint·PLY와 저장한 계보 배열을 행 단위로 맞췄다. Oracle은 정확한 참조 행으로 초기 가시성을 연결했다. "
              "다른 배치는 정규화 .04 이내 참조 레이블이 일치할 때만 초기 가시성을 연결했다. 위치 근사는 초기 그룹 분류에만 쓰였고 "
              "최종 추적에는 저장된 origin/generation을 사용했다. 정규화 이동, opacity, 기하평균 scale, SH DC 변화와 생존율을 저장했다. "
              "보관된 계보 제외 렌더로 공동 최적화 이후 모델 내부에서 삭제의 효과를 진단했다.", "",
              "[뷰별 점수와 제외 사유](per_view_region_metrics.csv) · [객체별 점수](per_object_region_metrics.csv) · "
              "[Pooled 및 객체 균등 평균](region_summary.csv) · [대비](paired_region_summary.csv) · [A/A](aa_region_reproducibility.csv) · "
              "[초기 대비 최종](insertion_vs_final.csv) · [Gaussian 변화](gaussian_attribute_analysis.csv) · "
              "[계보 제거 렌더](lineage_removal_region_metrics.csv) · [시각화 및 재현](REPRODUCE.md) · [E2 판단](INTERPRETATION.md)"]
    conclusions = ["# E1-3 · 해석 및 E2 판단", "",
        "**E2는 보류한다.** " + (
            "세 개발 객체를 대표하는 신뢰할 만한 픽셀 수준 unseen 비교를 확보하지 못했다. "
            "부분 픽셀 결과는 품질 기준과 제외 시점을 함께 보존했다."
            if proxy else "효과의 부호와 크기의 객체 간 일치와 세부 민감도를 먼저 해석한다."), "",
        "- H1. Visible 표본에서 Random−Vanilla의 최종 ΔPSNR은 "
        f"{psnr('E1-2','B2-B1','visible')} dB였다. 표면 커버리지가 큰 객체와 작은 객체의 표본이 다르다.",
        "- H2. Unseen에서 Oracle−Random 및 Oracle−Voxel의 효과를 판단하려면 객체별 유효 픽셀과 A/A 차이를 함께 확인해야 한다.",
        "- H3/H4. RGB 초기화 A3−A2 전경 ΔPSNR은 "
        f"{psnr('E1-1','A3-A2','foreground','immediate','foreground')} dB에서 "
        f"{psnr('E1-1','A3-A2','foreground','final','foreground')} dB로 바뀌었다. "
        "전체 전경에서의 변화만으로 미관측 색상 유지 여부를 정할 수 없다.",
        "- H5. A/A 절대 차이는 같은 영역과 시점의 paired contrast와 함께 사용한다. 현재 반복은 한 쌍이다.", "",
        "[데이터와 결과](REPORT.md) · [편차 집계](paired_region_summary.csv)"]
    (output/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    (output/"INTERPRETATION.md").write_text("\n".join(conclusions)+"\n",encoding="utf-8")
    write_json(output/"lpips_audit.json",lpips)


if __name__=="__main__":
    main()
