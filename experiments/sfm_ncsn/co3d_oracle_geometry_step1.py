"""Prepare and run a controlled 6-view 3DGS test of 24-view SfM geometry."""

from argparse import ArgumentParser
from functools import partial
from pathlib import Path
import json
import hashlib
import random
import sys
import traceback
from contextlib import redirect_stdout, redirect_stderr
from time import perf_counter
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import co3d_oracle_placement_exp1b as placement
from co3d_oracle_xyzrgb import (
    ROOT, RUNS, TRANSFER, configure_local_dependencies, environment, file_record,
    load_common, load_eval_views, load_mask, lpips_model, read_checked, read_json,
    require, sha256, write_json, write_table,
)
from co3d_shape_prior_pilot import geometric_support, select_points
from co3d_shape_prior_score import data_frame
from co3d_shape_prior_pilot import load_object
from co3d_toybus import make_scene, sift_points, verify_scene
from final_transfer import frame_from_input

OUT_DEFAULT = RUNS / "co3dv2_toybus_oracle_geometry_step1_cpuverified"
DEV = ("407_55021_106540", "426_59654_115487", "77_7953_16424")
EXP1A = RUNS / "co3dv2_toybus_oracle_xyzrgb_exp1"
PLACEMENT = RUNS / "co3dv2_toybus_oracle_placement_exp1b"
RECON24 = RUNS / "co3dv2_toybus_reconstruct24"
FOLLOWUP = RUNS / "co3dv2_toybus_followup_123/E1_gpu"
SIXCPU = RUNS / "co3dv2_toybus_followup_123/E1_cpu"
VIEWS = 24
GAP = .045
CHECKPOINT_GAP = .015
COUNT = 128


def select_24(np, names, cameras, base_train, archived=None):
    if archived is not None:
        train = list(archived["train"])
        test = list(archived["test"])
        if len(train) != 24 or len(test) != 40 or not set(base_train) <= set(train):
            raise ValueError("Archived 24/40 view split is inconsistent")
        return train, test
    training = list(base_train)
    available = set(names) - set(training)
    forward = {name: cameras[name].rotation[2] for name in names}
    while len(training) < VIEWS:
        chosen = min(available, key=lambda n: (max(float(forward[n] @ forward[p]) for p in training), n))
        training.append(chosen)
        available.remove(chosen)
    train, test = sorted(training), sorted(available)
    if len(test) != 40 or set(train) & set(test):
        raise ValueError("Expected an evaluation split of exactly 40 unused views")
    return train, test


def choose_new24(np, xyz24_world, xyz6_world, parents_world, frame, cameras6, masks6):
    from scipy.spatial import cKDTree
    canonical24 = frame.canonical(xyz24_world)
    canonical6 = frame.canonical(xyz6_world)
    distance6 = cKDTree(canonical6).query(canonical24)[0]
    pool = canonical24[distance6 >= GAP]
    pool = pool[cKDTree(frame.canonical(parents_world)).query(pool)[0] >= CHECKPOINT_GAP]
    # Visit the least supported 24-view observations first, then let the established
    # spacing rule retain a spatially spread subset.
    pool = pool[np.argsort(-cKDTree(canonical6).query(pool)[0], kind="stable")]
    # Reuse the established input-mask/sparse-depth geometric support and .045
    # spacing rule. Reference points never enter the selection function.
    picked, feasible = select_points(np, pool, xyz6_world, frame,
                                    (canonical24.min(0), canonical24.max(0)),
                                    cameras6, masks6, cKDTree(canonical6))
    if len(picked) != COUNT:
        raise ValueError(f"24-view supported-deficit pool only yielded {len(picked)}/{COUNT} points; eligible={feasible}")
    return frame.world(picked).astype(np.float32), {
        "24_sfm_points_before_filters": int(len(xyz24_world)),
        "outside_6view_sfm_gap": int(len(xyz24_world)-int((distance6 >= GAP).sum())),
        "after_checkpoint_clearance": int(len(pool)), "geometrically_eligible": int(feasible),
        "selected": int(len(picked)), "normalized_6view_sfm_gap": GAP,
        "normalized_checkpoint_gap": CHECKPOINT_GAP, "normalized_candidate_gap": GAP,
    }


def cached_render_sources(name, common_record, placement_record, eval_views):
    """Audit reusable E1-1/E1-2 saved renders for the exact 40-view subset."""
    e1_pointer = read_json(EXP1A / name / "completed.json")
    e1_attempt = ROOT / e1_pointer["attempt"]
    e1_metrics_path = e1_attempt / "metrics.json"
    e1_metrics = read_json(e1_metrics_path)
    if e1_metrics["checkpoint"] != common_record["checkpoint"]:
        raise ValueError(f"E1-1 render checkpoint differs for {name}")
    if e1_metrics["candidates"] != common_record["candidates"]:
        raise ValueError(f"E1-1 Oracle candidate file differs for {name}")
    for arm in ("A1", "A2"):
        if e1_metrics["arms"][arm]["training_order"] != common_record["continuation_order"]:
            raise ValueError(f"E1-1 {arm} training order differs for {name}")
    e1b_runs = {}
    for old_arm in ("B1", "B2"):
        pointer = read_json(PLACEMENT / name / old_arm / "completed.json")
        attempt = ROOT / pointer["attempt"]
        metrics_path = attempt / "metrics.json"
        saved = read_json(metrics_path)
        if saved["fork"] != placement_record["checkpoint"] or saved["training_order"] != placement_record["continuation_order"]:
            raise ValueError(f"E1-2 {old_arm} fork or training order differs for {name}")
        e1b_runs[old_arm] = (attempt, metrics_path, saved)
    if e1b_runs["B2"][2]["candidate_file"] != placement_record["candidates"]:
        raise ValueError(f"E1-2 random candidate file differs for {name}")
    sources = {
        "A_6view": (e1_attempt / "A1/final", e1_metrics_path, "A1", e1_metrics["arms"]["A1"]["per_view"]),
        "D_photo_oracle128": (e1_attempt / "A2/final", e1_metrics_path, "A2", e1_metrics["arms"]["A2"]["per_view"]),
        "A_6view_repeat": (e1b_runs["B1"][0] / "final", e1b_runs["B1"][1], "B1", e1b_runs["B1"][2]["per_view"]),
        "B_random128": (e1b_runs["B2"][0] / "final", e1b_runs["B2"][1], "B2", e1b_runs["B2"][2]["per_view"]),
    }
    result = {}
    for label, (render_dir, metrics_path, source_arm, rows) in sources.items():
        listed = {r["view"] for r in rows if r.get("stage") in ("final", None)} if isinstance(rows, list) else set(rows)
        if not set(eval_views) <= listed:
            raise ValueError(f"Cached render does not cover the exact evaluation split: {name}/{label}")
        hashes = {}
        for view in eval_views:
            image = render_dir / view
            if not image.is_file():
                raise FileNotFoundError(image)
            hashes[view] = sha256(image)
        result[label] = {"source_arm":source_arm, "render_dir":str(render_dir.relative_to(ROOT)),
                         "metrics":file_record(metrics_path), "render_hashes":hashes}
    return result


def prepare(np, torch, out, reader):
    from scene.colmap_loader import read_extrinsics_text, read_intrinsics_text

    onea = read_json(EXP1A / "config.json")
    oneb = read_json(PLACEMENT / "config.json")
    r24 = read_json(RECON24 / "config.json")
    follow = read_json(FOLLOWUP / "config.json")
    require(set(onea["objects"]) == set(DEV) and set(oneb["objects"]) == set(DEV), "Development object manifest changed")
    require((onea["count"], onea["fork"], onea["end"]) == (COUNT, 600, 1000), "E1 insertion protocol differs")
    # This experiment is score-only RGB-independent: use the exact B2 random
    # positions and B5 photographic oracle from E1-2 as B and D.
    out.mkdir(parents=True, exist_ok=False)
    objects, audit = {}, {}
    cpu_geometry = []
    from scipy.spatial import cKDTree

    old24 = r24["objects"]["407_55021_106540"]
    for name in DEV:
        record6 = oneb["objects"][name]
        frame = data_frame(np, record6)
        source = TRANSFER / "objects" / name
        data, names, cameras = load_object({"instance": name, "training": sorted(
            p.name for p in (source / "data/images_4").glob("*.png"))})
        train24, test40 = select_24(np, names, cameras, record6["train"], old24 if name == "407_55021_106540" else None)
        if not set(record6["train"]) <= set(train24):
            raise ValueError("24-view training set lost one or more original input views")
        views24 = [cameras[v] for v in train24]
        xyz24, rgb24, _, tracks, *_ = sift_points(np, train24, views24, data=data)
        keep = np.ones(len(xyz24), dtype=bool)
        for index, (view, camera) in enumerate(zip(train24, views24, strict=True)):
            hit = (tracks[:, (0, 2)] == index).any(axis=1)
            uv, _, inside = camera.project(xyz24[hit])
            if not inside.all():
                raise ValueError(f"24-view triangulation projects outside registered image: {name}/{view}")
            u, v = np.floor(uv).astype(int).T
            keep[hit] &= load_mask(data / "masks" / view)[v, u]
        xyz24, rgb24 = xyz24[keep], rgb24[keep]
        if not np.isfinite(xyz24).all() or len(xyz24) < COUNT:
            raise ValueError(f"Insufficient finite foreground 24-view SfM points for {name}: {len(xyz24)}")

        with np.load(SIXCPU / name / "observed.npz") as cloud:
            xyz6, rgb6 = cloud["xyz"].astype(np.float32), cloud["rgb"]
        # Verify the saved 6-view observations and the reloaded 24-view cameras share world coordinates.
        np.testing.assert_allclose(frame.world(frame.canonical(xyz6)), xyz6, rtol=0, atol=2e-6)
        scene6 = FOLLOWUP / name / "scene"
        ckpt_info = follow["objects"][name]
        archived_fork = read_json(RUNS / "co3dv2_toybus_view_sweep/render_6000/config.json")["objects"][name]["archived_fork"]
        ckpt = read_checked(archived_fork["checkpoint"])
        state = load_common(torch, ckpt, "cpu")
        if state["iteration"] != 600:
            raise ValueError(f"Expected 600-step common checkpoint: {name}")
        parents = state["gaussian"][1].detach().cpu().numpy()
        six_cameras = [cameras[v] for v in record6["train"]]
        masks6 = [load_mask(data / "masks" / v) for v in record6["train"]]
        xyz_c, candidate_audit = choose_new24(np, xyz24, xyz6, parents, frame, six_cameras, masks6)
        with np.load(PLACEMENT / name / "placement_seed0.npz") as prev:
            xyz_b = prev["B2"].astype(np.float32)
            xyz_d = prev["B5"].astype(np.float32)
        arrays = {"B": xyz_b, "C": xyz_c, "D": xyz_d}
        for k, value in arrays.items():
            if value.shape != (COUNT, 3) or not np.isfinite(value).all():
                raise ValueError(f"Invalid {k} candidates for {name}: {value.shape}")
        if len(np.unique(xyz_c, axis=0)) != COUNT:
            raise ValueError(f"24-view candidate selection duplicated points for {name}")
        # D is the exact previous photographic Oracle, and all inserted arms
        # inherit exactly the same non-position Gaussian initialization.
        with np.load(EXP1A / name / "oracle_candidates_seed0.npz") as archive:
            np.testing.assert_array_equal(xyz_d, archive["xyz"])
        attrs = placement.initial_attributes(np, state, frame.scale,
            {"B2":xyz_b,"B3":xyz_c,"B4":xyz_c,"B5":xyz_d})
        for key in ("f_dc", "f_rest", "scaling", "rotation", "opacity"):
            np.testing.assert_array_equal(attrs["B2"][key], attrs["B3"][key])
            np.testing.assert_array_equal(attrs["B2"][key], attrs["B5"][key])
        np.testing.assert_allclose(np.exp(attrs["B2"]["scaling"])/frame.scale, .04, rtol=2e-6)
        np.testing.assert_allclose(1/(1+np.exp(-attrs["B2"]["opacity"])), .05, rtol=2e-6)

        folder = out / name
        folder.mkdir()
        np.savez_compressed(folder / "sfm6_xyzrgb.npz", xyz=xyz6, rgb=rgb6)
        np.savez_compressed(folder / "sfm24_xyzrgb.npz", xyz=xyz24.astype(np.float32), rgb=rgb24.astype(np.uint8))
        np.savez_compressed(folder / "candidates_world.npz", **arrays)
        base_candidates = folder / "candidates_base_keys.npz"
        np.savez_compressed(base_candidates, B2=xyz_b, B3=xyz_c, B5=xyz_d)
        with np.load(EXP1A / name / "reference_xyzrgb.npz") as reference:
            photo = reference["xyz"].astype(np.float32)
        c6, c24, cref = (frame.canonical(a) for a in (xyz6, xyz24, photo))
        d24_6 = cKDTree(c6).query(c24)[0]
        dref_6 = cKDTree(c6).query(cref)[0]
        dref_24 = cKDTree(c24).query(cref)[0]
        cpu_geometry.extend([
            {"object":name,"source":"SfM24_to_SfM6","n_source":len(c24),"n_support":int((d24_6 < .08).sum()),
             "support_fraction_at_0.08":float((d24_6 < .08).mean()),"nearest_median":float(np.median(d24_6)),
             "nearest_p90":float(np.quantile(d24_6,.9)),"normalized_threshold":.08},
            {"object":name,"source":"PhotoReference_to_SfM6","n_source":len(cref),"n_support":int((dref_6 < .08).sum()),
             "support_fraction_at_0.08":float((dref_6 < .08).mean()),"nearest_median":float(np.median(dref_6)),
             "nearest_p90":float(np.quantile(dref_6,.9)),"normalized_threshold":.08},
            {"object":name,"source":"PhotoReference_to_SfM24","n_source":len(cref),"n_support":int((dref_24 < .08).sum()),
             "support_fraction_at_0.08":float((dref_24 < .08).mean()),"nearest_median":float(np.median(dref_24)),
             "nearest_p90":float(np.quantile(dref_24,.9)),"normalized_threshold":.08},
        ])
        audit[name] = {"n_sfm6": int(len(xyz6)), "n_sfm24_foreground": int(len(xyz24)),
                       "n_photo_reference": int(len(photo)), "coordinate_frame_roundtrip_max_abs": float(np.max(np.abs(frame.world(frame.canonical(xyz24))-xyz24))),
                       "sfm24_to_sfm6_distance": {"median":float(np.median(d24_6)),"p90":float(np.quantile(d24_6,.9)),"within_0.08":float((d24_6<.08).mean()),"within_0.045":float((d24_6<.045).mean())},
                       "reference_support": {"photo_to_sfm6_within_0.08":float((dref_6<.08).mean()),"photo_to_sfm24_within_0.08":float((dref_24<.08).mean())},
                       "candidate_C": candidate_audit,
                       "shared_initial_attributes": {"non_xyz_equal_across_B_C_D":True,
                           "scale_normalized":.04,"opacity":.05,"rotation_identity":True,
                           "higher_order_sh_zero":bool(np.all(attrs["B2"]["f_rest"]==0))},
                       "candidate_hashes": {k: hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest() for k,v in arrays.items()},
                       "six_train": record6["train"], "twentyfour_train": train24,
                       "eval40": test40, "excluded_extra_train": sorted(set(train24)-set(record6["train"])),
                       "checkpoint": archived_fork["checkpoint"], "checkpoint_sha256": sha256(ckpt)}

        # Preserve 6-view base scene; prepare a separate 24-view COLMAP scene for E.
        sparse = source / "scene/sparse/0"
        intr = read_intrinsics_text(sparse / "cameras.txt")
        poses = {cam.name: cam for cam in read_extrinsics_text(sparse / "images.txt").values()}
        scene24 = folder / "scene24"
        make_scene(scene24, xyz24, intr, poses, train24, test40, colors=rgb24, data=data)
        verify_scene(np, reader, scene24, train24, test40, xyz24, rgb24)
        # Ensure the 40 evaluation images do not occur in the 24-view fit.
        if set(train24) & set(test40) or set(train24) | set(test40) != set(names):
            raise ValueError(f"Invalid non-overlapping 24/40 split for {name}")
        cached = cached_render_sources(name, onea["objects"][name], record6, test40)
        objects[name] = {**record6, "scene": str(scene6.relative_to(ROOT)), "scene24": str(scene24.relative_to(ROOT)),
                         "train": record6["train"], "train24": train24, "test": test40,
                         "continuation_order": record6["continuation_order"], "frame": record6["frame"],
                         "scale": frame.scale, "checkpoint": archived_fork["checkpoint"],
                         "frame_scale": frame.scale,
                         "candidate_file": file_record(folder / "candidates_world.npz"),
                         "candidates": file_record(base_candidates),
                         "sfm6_file": file_record(folder / "sfm6_xyzrgb.npz"),
                         "sfm24_file": file_record(folder / "sfm24_xyzrgb.npz"),
                         "cached_renders": cached,
                         "eval_overlap": 0}
        print(f"{name}: SfM6={len(xyz6)}, SfM24={len(xyz24)}, eligible 24-view candidates={candidate_audit['geometrically_eligible']}", flush=True)

    config = {"experiment": "Oracle geometry usefulness STEP 1", "seed": 0, "fork": 600, "end": 1000,
              "candidate_count": COUNT, "arms": ["A_6view", "B_random128", "C_sfm24_oracle128", "D_photo_oracle128", "E_24view_baseline"],
              "schedule": onea["schedule"], "optimization": onea["optimization"],
              "scene_flags":["-i","images_4","--eval","-r","1","--data_device","cpu"],
              "white_background":False,"train_test_exp":False,"protection":False,"prior_loss":False,
              "attributes": {"color": "common checkpoint SH DC median", "normalized_scale": .04,
                             "opacity": .05, "rotation": [1,0,0,0], "higher_sh": 0},
              "evaluation_protocol": "Same 40 held-out views per object; the extra 18 images used in 24-view SfM are excluded from all arms' evaluation.",
              "objects": objects, "sources": {"e1a": file_record(EXP1A / "config.json"),
              "e1b": file_record(PLACEMENT / "config.json"), "reconstruct24": file_record(RECON24 / "config.json")},
              "runner": file_record(Path(__file__).resolve())}
    write_json(out / "config.json", config)
    write_json(out / "candidate_audit.json", audit)
    write_table(out / "cpu_geometry.csv", cpu_geometry)
    write_json(out / "source_artifact_audit.json", {"status":"cpu_preflight_prepared", "objects":audit,
        "caveats":["Photogrammetry reference PLY source-view overlap with 40-view evaluation is unknown.",
                    "Reference cloud is a proxy, not independent geometry ground truth.",
                    "E1/E2 saved 58-view metrics cannot be directly reused because evaluation is reduced to the disjoint 40-view set."]})
    write_json(out / "gpu_environment.json", {"status":"pending_user_gpu_run"})
    (out / "REPORT.md").write_text(report_text(config, audit), encoding="utf-8")
    (out / "REPRODUCE.md").write_text(reproduce_text(out), encoding="utf-8")


def report_text(config, audit, *, gpu_complete=False):
    lines = ["# Oracle geometry usefulness — STEP 1", "",
        "## 현재 상태", "",
        ("GPU 조건과 공통 40뷰 평가를 완료했다." if gpu_complete else
         "CPU 사전 준비 결과만 기록했다. GPU 렌더와 평가 결과는 대기 중이다."), "",
        "기존 E1-1에서 photographic Oracle 위치 삽입 A2−A1은 평균 +0.734 dB였지만 개선의 약 96%가 객체 426에 집중됐다. E1-2의 Oracle−Random은 +0.241 dB였고 A/A 객체별 절대 차이는 0.219–0.463 dB였다. 기존 6/12/24-view sweep에서 24는 NCSN prior 사전학습 입력 수이고 3DGS 복원은 6뷰였으므로, 실제 풍부한 3DGS 기하 관측과 혼동하지 않는다. 기존 별도 24-view 3DGS baseline은 객체 407 한 개의 24/40 프로토콜뿐이며, 이번에는 그 exact-match E 렌더를 재사용한다.", "",
        "## 비교 설계", "",
        "A: 6뷰 Vanilla, B: 기존 E1-2 input-only Random 128, C: 24뷰 SfM의 6뷰 지원 부족점 128, "
        "D: E1-1 photographic Oracle 128, E: 24뷰 Vanilla 참고군. A-D는 6뷰의 동일 600-step checkpoint에서 1,000 step까지 분기한다. "
        "E는 24뷰 입력으로 별도 600-step 공통 상태를 만들고 1,000 step까지 진행하는 rich-observation 참고군이다.", "",
        "모든 arm은 객체별 동일한 40개 평가 뷰를 사용한다. 각 24-view SfM 구성에 쓰인 24장은 평가에서 제외했다. "
        "따라서 기존 58-view 전체 점수는 직접 재사용할 수 없다. 기존 사진측량 PLY의 원래 구축 시점은 확인되지 않아 D는 privileged-information 진단으로 해석한다.", "",
        "## CPU 데이터 감사", "",
        "| Object | 6-view SfM | 24-view foreground SfM | Photo reference | C eligible / selected | Eval views |", "|---|---:|---:|---:|---:|---:|"]
    for name, row in audit.items():
        lines.append(f"| {name} | {row['n_sfm6']} | {row['n_sfm24_foreground']} | {row['n_photo_reference']} | {row['candidate_C']['geometrically_eligible']} / {row['candidate_C']['selected']} | 40 |")
    lines += ["", "좌표계 검증은 6-view 공통 checkpoint, 6-view SfM, CO3D 카메라에서 새로 삼각측량한 24-view SfM을 객체별 E1 canonical frame으로 변환·역변환하여 수행한다. "
        "C 후보는 24-view SfM에서 기존 6-view SfM까지 정규화 거리 0.045 이상인 점을 대상으로 기존 6-view foreground/sparse-depth geometric support와 후보 간 최소 간격을 적용한다. "
        "참조 PLY는 후보 선택에 사용하지 않는다.", "",
        "| 거리 지원 진단 (canonical) |", "|---|",
    ]
    for name, row in audit.items():
        d = row["sfm24_to_sfm6_distance"]
        s = row["reference_support"]
        lines.append(f"| {name}: 24→6 median {d['median']:.4f}, p90 {d['p90']:.4f}; 24-view점 중 .08 이내 {d['within_0.08']:.1%}, photo→6 .08 support {s['photo_to_sfm6_within_0.08']:.1%}, photo→24 .08 support {s['photo_to_sfm24_within_0.08']:.1%} |")
    lines += ["", "## 평가의 한계", "",
        "24-view SfM은 사진측량 기반 위치이지 독립적인 표면 GT가 아니다. D의 photographic reference가 평가 프레임과 겹치는지 원본 PLY만으로 판별할 수 없다. "
        "기존 A/B/D 렌더는 source checkpoint, 후보, 학습 순서, 평가 이미지 및 이미지 해시를 검사한 뒤 같은 40뷰에서 재채점한다. E1-2 Vanilla 반복도 A/A 진단으로 재사용한다. "
        "24-view E는 A-D보다 많은 입력을 사용하는 참고 기준이다. "
        "CPU 감사와 후보 파일은 `candidate_audit.json`, `config.json` 및 객체별 NPZ에 있다.", ""]
    return "\n".join(lines)


def reproduce_text(out):
    return f"""# Reproduce — Oracle geometry STEP 1

## CPU preparation (completed)

```bash
cd {ROOT}
PYTHONPATH=/usr/lib/python3/dist-packages \\
  /usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/python -B -u \\
  experiments/sfm_ncsn/co3d_oracle_geometry_step1.py prepare \\
  --output {out.relative_to(ROOT)}
```

The prepare command verifies the archived 6-view common checkpoints, constructs/reuses the 24-view SfM scenes, selects the 24-view candidates, and records the non-overlapping 40-view evaluation split.

## GPU training/rendering (not run here)

The project policy requires running CUDA work in the user's GPU terminal. After verifying `nvidia-smi` and activating the recorded PyTorch environment:

```bash
cd {ROOT}
source /usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/activate
export PYTHONPATH=/usr/lib/python3/dist-packages
set -o pipefail
python -B -u experiments/sfm_ncsn/co3d_oracle_geometry_step1.py gpu \\
  --output {out.relative_to(ROOT)} \\
  2>&1 | tee -a {out.relative_to(ROOT)}_gpu.log
```

The GPU phase re-scores saved A (E1-1 A1), B (E1-2 B2), D (E1-1 A2), and a second A baseline (E1-2 B1) from their already saved renders after checkpoint/candidate/camera-order/render-hash checks. It trains only the new C candidate for each object from the existing 6-view 600-step checkpoint, plus missing E 24-view baselines for objects 426 and 77. The existing matching 407 E baseline is reused after exact split validation. Thus GPU work is five new 3DGS conditions rather than a rerun of all arms.

The GPU command runs the CPU input checks before training. Use the same command with `check` in place of `gpu` to verify the inputs on a CPU terminal. C loads the six original training cameras and the shared set of 40 evaluation cameras. The scene reader verifies the original 58 held-out names before dropping the 18 extra views used by the 24-view reconstruction.

Do not rerun `prepare` into a non-empty output directory. If a GPU attempt fails, preserve its attempt directory/log; use a fresh output path only if the config or execution environment changes.
"""


def common_evaluation_reader(reader, record):
    """Keep the original six input cameras and load only the 40 shared evaluation views."""
    def read_scene(*args, **kwargs):
        scene = reader(*args, **kwargs)
        test_by_name = {cam.image_name: cam for cam in scene.test_cameras}
        full_test = set(record["test"]) | (set(record["train24"]) - set(record["train"]))
        require([cam.image_name for cam in scene.train_cameras] == record["train"]
                and len(test_by_name) == len(scene.test_cameras) == 58
                and set(test_by_name) == full_test,
                f"Unexpected original 6/58 camera split: {record['scene']}")
        return scene._replace(test_cameras=[test_by_name[name] for name in record["test"]])

    return read_scene


def cached_24view_attempt(name, record):
    archived = read_json(RECON24 / "config.json")["objects"][name]
    require(archived["train"] == record["train24"] and archived["test"] == record["test"],
            f"Archived 24-view baseline split differs for {name}")
    pointer = read_json(RECON24 / name / "completed.json")
    return ROOT / pointer["attempt"]


def score_24view(np, attempt, targets):
    from co3d_toybus import masked_scores
    from final_validation_report import pixels

    metrics = read_json(attempt / "metrics.json")["phases"]["A"]
    require(list(metrics["per_view"]) == list(targets), f"24-view metric order differs: {attempt}")
    path = attempt / "A/model/test/ours_1000"
    results = {}
    for index, (view, (target, mask)) in enumerate(targets.items()):
        filename = f"{index:05d}.png"
        np.testing.assert_array_equal(pixels(np, path / "gt" / filename), target,
                                      err_msg=f"24-view ground truth differs: {attempt}/{view}")
        results[view] = masked_scores(np, pixels(np, path / "renders" / filename), target, mask)
    return metrics, results


def check(np, torch, out, reader):
    from arguments import OptimizationParams
    from final_validation_report import pixels
    from scene import sceneLoadTypeCallbacks

    config = read_json(out / "config.json")
    read_checked(config["runner"])
    for source in config["sources"].values():
        read_checked(source)
    parser = ArgumentParser()
    optimizer = OptimizationParams(parser)
    require(vars(optimizer.extract(parser.parse_args(["--iterations", str(config["end"])])))
            == config["optimization"], "Current 3DGS optimizer options differ from the prepared run")
    for name, record in config["objects"].items():
        train, train24, test = record["train"], record["train24"], record["test"]
        require(len(set(train)) == 6 and len(set(train24)) == 24 and len(set(test)) == 40
                and set(train) < set(train24) and not set(test) & set(train24),
                f"Invalid common evaluation split: {name}")
        with patch.dict(sceneLoadTypeCallbacks, {"Colmap": common_evaluation_reader(reader, record)}):
            scene6 = sceneLoadTypeCallbacks["Colmap"](str(ROOT / record["scene"]), "images_4", "", True, False)
        scene24 = reader(str(ROOT / record["scene24"]), "images_4", "", True, False)
        require([c.image_name for c in scene6.test_cameras] == test
                and [c.image_name for c in scene24.test_cameras] == test
                and [c.image_name for c in scene24.train_cameras] == train24,
                f"Runtime evaluation split differs: {name}")
        state = load_common(torch, read_checked(record["checkpoint"]), "cpu")
        order = [c.image_name for c in scene6.train_cameras]
        random.Random(config["seed"]).shuffle(order)
        require(state["iteration"] == config["fork"] and state["cuda_rng"] is not None
                and order == state["camera_order"]
                and state["exposure_mapping"] == {view: i for i, view in enumerate(order)},
                f"Checkpoint training order or exposure mapping differs: {name}")
        with np.load(read_checked(record["candidates"])) as candidates:
            attrs = c_initial_attributes(np, state, record["scale"], candidates)
        require(attrs["B3"]["xyz"].shape == (COUNT, 3), f"Wrong C candidate count: {name}")
        native_metrics = read_json(read_checked(record["cached_renders"]["A_6view_repeat"]["metrics"]))
        native = load_common(torch, read_checked(native_metrics["artifacts"]["density_rng"]), "cpu")
        require(list(native) == config["schedule"]["density"], f"Density replay schedule differs: {name}")
        targets = load_eval_views(np, name, record)
        for camera in scene24.test_cameras:
            target, mask = targets[camera.image_name]
            np.testing.assert_array_equal(pixels(np, Path(camera.image_path)), target)
            require(mask.shape == target.shape[:2] and mask.any(),
                    f"Invalid foreground mask: {name}/{camera.image_name}")
        if name == "407_55021_106540":
            score_24view(np, cached_24view_attempt(name, record), targets)
        print(f"PASS {name}: C 6 train/40 evaluation, E 24 train/40 evaluation, "
              "600-step checkpoint/exposure, 128 candidates, and density replay", flush=True)
    print("CPU input checks passed for all three objects.", flush=True)


# Preserve the E1-2 initializer checks. B5 is only used for its shared attribute check.
C_PLACEMENT = ("B3", "B5")
C_ARMS = ("B1", "B3", "B5-repeat")


def c_initial_attributes(np, state, scale, candidates):
    with patch.multiple(placement, PLACEMENT=C_PLACEMENT, ARMS=C_ARMS):
        return placement.initial_attributes(np, state, scale, candidates)


def gpu(np, torch, out, reader):
    check(np, torch, out, reader)
    config = read_json(out / "config.json")
    torch.cuda.set_device(0)
    runtime = environment(np, torch)
    perceptual, lpips = lpips_model(torch)
    runtime["LPIPS"] = lpips
    write_json(out / "gpu_environment.json", runtime)
    from final_validation_gpu import checked_stage
    from final_validation_report import pixels
    from co3d_toybus import masked_scores
    from scene import sceneLoadTypeCallbacks
    all_views, all_objects = [], []
    import co3d_shape_prior_render as ref_renderer
    for name, rec in config["objects"].items():
        targets = load_eval_views(np, name, rec)
        metric_rows, object_rows = [], []
        cached_metrics = {}
        for label in ("A_6view", "A_6view_repeat", "B_random128", "D_photo_oracle128"):
            entry = rec["cached_renders"][label]
            read_checked(entry["metrics"])
            render_dir = ROOT / entry["render_dir"]
            source_metrics = read_json(ROOT / entry["metrics"]["path"])
            if label in ("A_6view", "D_photo_oracle128"):
                arm_data = source_metrics["arms"][entry["source_arm"]]
                count = arm_data["survival"][-1]["total_gaussians"]
                seconds = arm_data["training_seconds"]
            else:
                count = source_metrics["survival"][-1]["total_gaussians"]
                seconds = source_metrics["training_seconds"]
            for view in rec["test"]:
                if sha256(render_dir / view) != entry["render_hashes"][view]:
                    raise ValueError(f"Cached render changed: {name}/{label}/{view}")
                prediction = pixels(np, render_dir / view)
                target, mask = targets[view]
                psnr, ssim = masked_scores(np, prediction, target, mask)
                metric_rows.append({"object":name,"arm":label,"view":view,"PSNR_fg":psnr,"SSIM_fg":ssim})
            vals = [r for r in metric_rows if r["arm"]==label]
            object_rows.append({"object":name,"arm":label,"PSNR_fg":float(np.mean([r["PSNR_fg"] for r in vals])),
                                "SSIM_fg":float(np.mean([r["SSIM_fg"] for r in vals])),
                                "final_gaussians":count,"training_seconds":seconds,"source":"cached_render_rescored"})
            cached_metrics[label] = entry["metrics"]

        # C is the only newly trained 6-view insertion arm. Replay the archived
        # E1-2 vanilla density RNG used by its paired Random arm.
        b1_metrics = read_json(ROOT / rec["cached_renders"]["A_6view_repeat"]["metrics"]["path"])
        native = load_common(torch, read_checked(b1_metrics["artifacts"]["density_rng"]), "cpu")
        arm_dir = out / name / "C"
        # checked_stage() creates attempt_* directly inside this directory.
        # Ensure the stage parent exists before entering it (fresh outputs do
        # not have per-object/arm directories yet).
        arm_dir.mkdir(parents=True, exist_ok=True)
        fingerprint = sha256(out / "config.json") + runtime["gpu"] + str(torch.__version__)
        c_reader = common_evaluation_reader(reader, rec)
        with patch.dict(sceneLoadTypeCallbacks, {"Colmap": c_reader}), patch.multiple(
            placement, PLACEMENT=C_PLACEMENT, ARMS=C_ARMS
        ):
            c_attempt = checked_stage(arm_dir, fingerprint, lambda stage: placement.train_arm(
                np, torch, stage, "B3", rec, config, targets, perceptual, native))
        c_saved = read_json(c_attempt / "metrics.json")
        c_final = [r for r in c_saved["per_view"] if r["stage"]=="final"]
        require([r["view"] for r in c_final] == rec["test"], f"Final C render split differs: {name}")
        for row in c_final:
            metric_rows.append({"object":name,"arm":"C_sfm24_oracle128","view":row["view"],
                                "PSNR_fg":row["PSNR_fg"],"SSIM_fg":row["SSIM_fg"]})
        object_rows.append({"object":name,"arm":"C_sfm24_oracle128",
            "PSNR_fg":float(np.mean([r["PSNR_fg"] for r in c_final])),
            "SSIM_fg":float(np.mean([r["SSIM_fg"] for r in c_final])),
            "final_gaussians":c_saved["survival"][-1]["total_gaussians"],
            "training_seconds":c_saved["training_seconds"],"source":"new_24view_sfm_candidate"})

        # E: use the archived exact-split result for 407; train only missing objects.
        if name == "407_55021_106540":
            e_attempt = cached_24view_attempt(name, rec)
        else:
            e_folder = out / name / "E"
            e_folder.mkdir(parents=True, exist_ok=True)
            proposal = out / name / "empty_e_proposal.npz"
            if not proposal.exists():
                np.savez_compressed(proposal, A=np.empty((0, 3), dtype=np.float32))
            e_record = {"train":rec["train24"],"test":rec["test"],"frame_scale":rec["scale"],
                        "proposal":file_record(proposal)}
            with patch.object(ref_renderer, "ARMS", ("A",)):
                e_attempt = checked_stage(e_folder, fingerprint + "-24view", lambda stage: ref_renderer.render_object(
                    np, torch, stage, ROOT / rec["scene24"], TRANSFER / "objects" / name / "data/masks", reader, e_record))
        e_source = file_record(e_attempt / "metrics.json")
        e_metrics, e_values = score_24view(np, e_attempt, targets)
        for view, (psnr, ssim) in e_values.items():
            metric_rows.append({"object":name,"arm":"E_24view_baseline","view":view,"PSNR_fg":psnr,"SSIM_fg":ssim})
        object_rows.append({"object":name,"arm":"E_24view_baseline",
            "PSNR_fg":float(np.mean([x[0] for x in e_values.values()])),"SSIM_fg":float(np.mean([x[1] for x in e_values.values()])),
            "final_gaussians":e_metrics["gaussians_after_final_prune"],"training_seconds":e_metrics.get("training_seconds"),
            "source":"cached_24view_render" if name=="407_55021_106540" else "new_24view_baseline"})
        all_views.extend(metric_rows)
        all_objects.extend(object_rows)
        write_json(out/name/"gpu_arms_complete.json",{"C_attempt":str(c_attempt),"E_metrics":e_source,
            "cached_render_metrics":cached_metrics})
    write_table(out / "per_view.csv", all_views)
    write_table(out / "per_object.csv", all_objects)
    # Paired object-level effects; E remains a separate rich-view reference.
    by_obj = {(r["object"],r["arm"]):r for r in all_objects}
    paired = []
    for name in config["objects"]:
        row = {"object":name}
        for label, left, right in (("B-A","B_random128","A_6view"),("C-A","C_sfm24_oracle128","A_6view"),
                                   ("C-B","C_sfm24_oracle128","B_random128"),("C-D","C_sfm24_oracle128","D_photo_oracle128")):
            for metric in ("PSNR_fg","SSIM_fg"):
                row[f"{label}_{metric}"] = by_obj[(name,left)][metric]-by_obj[(name,right)][metric]
        for metric in ("PSNR_fg","SSIM_fg"):
            row[f"A_repeat-A_{metric}"] = by_obj[(name,"A_6view_repeat")][metric]-by_obj[(name,"A_6view")][metric]
        paired.append(row)
    write_table(out / "paired_comparison.csv", paired)
    contrasts = (("B-A","B_random128","A_6view"),("C-A","C_sfm24_oracle128","A_6view"),
                 ("C-B","C_sfm24_oracle128","B_random128"),("C-D","C_sfm24_oracle128","D_photo_oracle128"))
    summary = {"status":"complete", "arm_object_equal_means":{}, "paired":{},
               "historic_e1_2_aa_psnr_abs_delta_range_db":[.2190421129,.4629379751],
               "note":"A_6view_repeat is rescored from the archived E1-2 vanilla run; the differences are one paired repeat, not an uncertainty interval."}
    for label in ("A_6view","A_6view_repeat","B_random128","C_sfm24_oracle128","D_photo_oracle128","E_24view_baseline"):
        summary["arm_object_equal_means"][label] = {
            metric:float(np.mean([r[metric] for r in all_objects if r["arm"]==label]))
            for metric in ("PSNR_fg","SSIM_fg")}
    for label, left, right in contrasts:
        values = {metric:{name:by_obj[(name,left)][metric]-by_obj[(name,right)][metric] for name in config["objects"]}
                  for metric in ("PSNR_fg","SSIM_fg")}
        summary["paired"][label] = {}
        for metric, per_object in values.items():
            best = max(per_object, key=per_object.get)
            summary["paired"][label][metric] = {"by_object":per_object,"mean":float(np.mean(list(per_object.values()))),
                "median":float(np.median(list(per_object.values()))),
                "positive_objects":sum(v>0 for v in per_object.values()),
                "exclude_max_improvement_object":best,
                "mean_excluding_max_improvement":float(np.mean([v for n,v in per_object.items() if n!=best]))}
    summary["aa_reproducibility"] = {metric:{name:by_obj[(name,"A_6view_repeat")][metric]-by_obj[(name,"A_6view")][metric]
        for name in config["objects"]} for metric in ("PSNR_fg","SSIM_fg")}
    write_json(out / "SUMMARY.json", summary)
    write_json(out / "completion_audit.json", {"status":"complete", "objects":list(config["objects"]),
        "arms_per_object":6,"new_gpu_conditions":5,"evaluation_views_per_object":40,"test_overlap_with_24view_train":0,
        "per_view":file_record(out / "per_view.csv"),"per_object":file_record(out / "per_object.csv"),
        "paired":file_record(out / "paired_comparison.csv"),"summary":file_record(out / "SUMMARY.json")})
    report = report_text(config, read_json(out / "candidate_audit.json"), gpu_complete=True) + "\n## GPU 결과\n\n"
    report += "| 비교 | ΔPSNR 평균 (dB) | 객체별 양수 | 최대 개선 객체 제외 평균 |\n|---|---:|---:|---:|\n"
    for label in ("B-A","C-A","C-B","C-D"):
        row = summary["paired"][label]["PSNR_fg"]
        report += f"| {label} | {row['mean']:.4f} | {row['positive_objects']}/3 | {row['mean_excluding_max_improvement']:.4f} ({row['exclude_max_improvement_object']} 제외) |\n"
    report += ("\n팔별 객체 균등 평균: " + "; ".join(f"{k} PSNR {v['PSNR_fg']:.4f} dB / SSIM {v['SSIM_fg']:.5f}"
        for k,v in summary["arm_object_equal_means"].items()) + ".\n\n"
        "A-repeat는 기존 E1-2 vanilla 결과를 같은 40뷰로 재채점한 단일 반복이다. 단일 A/A 차이는 분산 추정치가 아니며 GPU 비결정성의 한 기준이다. "
        "A/B/D 저장 렌더를 재사용했고 새 3DGS GPU 학습은 24-view C 세 조건과 24-view E 두 조건만 수행했다. E는 추가 관측 참고군이다.\n")
    (out / "REPORT.md").write_text(report, encoding="utf-8")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "check", "gpu"))
    parser.add_argument("--output", type=Path, default=OUT_DEFAULT)
    args = parser.parse_args()
    out = args.output.resolve()
    np = configure_local_dependencies()
    import torch
    from scene.dataset_readers import readColmapSceneInfo
    torch.set_num_threads(1)
    reader = partial(readColmapSceneInfo, llffhold=0)
    if args.phase == "prepare":
        with (out.parent / f"{out.name}_cpu_preflight.log").open("w", buffering=1) as log:
            with redirect_stdout(log), redirect_stderr(log):
                prepare(np, torch, out, reader)
        (out.parent / f"{out.name}_cpu_preflight.log").replace(out / "cpu_preflight.log")
    elif args.phase == "check":
        check(np, torch, out, reader)
    elif not torch.cuda.is_available():
        parser.error("GPU phase must run in the user's CUDA environment")
    else:
        gpu(np, torch, out, reader)


if __name__ == "__main__":
    main()
