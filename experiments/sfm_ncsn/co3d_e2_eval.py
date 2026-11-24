"""Matched proposal budgets, input-only selection, and reference-based metrics."""

from collections import defaultdict
from hashlib import sha256
from statistics import mean
import csv

import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from co3d_e2_data import K, THRESHOLD, NOVELTY, DEFICIT, checked, check, encode_input, read
from co3d_e2_data import cameras_from_arrays, frame_from_arrays, scoring_reference
from co3d_shape_prior_pilot import GRID, geometric_support
from final_validation import file_record, write_json
from ncsn.conditional_points import Condition, generate

ARMS = ("random","voxel","unconditional","conditional")
SEEDS = (0,1,2)
DRAWS = 4
MAX_NORM = 12.
METRICS = ("generated_precision","deficit_recall","coverage_gain","chamfer_l1","recall","f_score")


def batch_condition(items, device="cpu"):
    return Condition(*(torch.from_numpy(np.stack([item[key] for item in items])).to(device)
                       for key in Condition._fields))


def csv_rows(path, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def input_box(known):
    lo,hi = np.quantile(known,(.02,.98),axis=0)
    margin = .50*np.maximum(hi-lo,.50)
    return lo-margin,hi+margin


def voxel_density(box, surfaces):
    lo,hi = box
    grid = np.zeros((GRID,)*3)
    for surface in surfaces:
        cells = np.floor((surface-lo)/(hi-lo)*GRID).astype(np.int64)
        inside = ((cells>=0)&(cells<GRID)).all(1)
        np.add.at(grid,tuple(cells[inside].T),1/len(surface))
    weights = gaussian_filter(grid,.8).ravel()
    return weights/weights.sum() if weights.any() else None


def select_batch(points, known_tree, take, world_filter):
    reasons = {}
    finite = np.isfinite(points).all(1)
    reasons["nonfinite"] = int((~finite).sum())
    within = np.linalg.norm(points[finite],axis=1)<=MAX_NORM
    reasons["outside_norm"] = int((~within).sum())
    possible = points[finite][within]
    away = known_tree.query(possible)[0]>=NOVELTY
    reasons["near_sfm"] = int((~away).sum())
    possible = possible[away]
    supported = world_filter(possible)
    reasons["geometric_conflict"] = int((~supported).sum())
    reasons["near_generated"] = 0
    accepted = []
    for point in possible[supported]:
        if take and np.min(np.linalg.norm(np.asarray(take)-point,axis=1))<NOVELTY:
            reasons["near_generated"] += 1
            continue
        take.append(point)
        accepted.append(point)
        if len(take)==K:
            break
    reasons["accepted"] = len(accepted)
    return reasons


def draw_seed(name,condition,seed,draw):
    return int.from_bytes(sha256(f"{name}:{condition}:{seed}:{draw}".encode()).digest()[:8],"little") & ((1<<63)-1)


def propose(scene,name,condition,seed,arm,models,surfaces,device):
    known = scene["xyz"]
    original = sha256(scene["world"].tobytes()+known.tobytes()).digest()
    tree = cKDTree(known)
    box = input_box(known)
    lo,hi = box
    frame = frame_from_arrays(scene)
    cameras = cameras_from_arrays(scene)
    cond = batch_condition([encode_input(scene)],device) if arm=="conditional" else None
    weights = voxel_density(box,surfaces) if arm=="voxel" else None
    if arm=="voxel" and weights is None:
        return np.empty((0,3),np.float32), np.empty((0,3),np.float32), {"failure":"empty voxel support","draws":[]}

    def supported(points):
        return geometric_support(np,frame.world(points),scene["world"],cameras,scene["masks"],frame.scale)

    kept, raw, attempts = [], [], []
    for draw in range(DRAWS):
        value = draw_seed(name,condition,seed,draw)
        rng = np.random.default_rng(value)
        trace = []
        try:
            if arm=="random":
                points = rng.uniform(lo,hi,(K,3)).astype(np.float32)
            elif arm=="voxel":
                cells = rng.choice(len(weights),K,p=weights)
                points = (lo+(np.stack(np.unravel_index(cells,(GRID,)*3),axis=-1)+rng.random((K,3)))
                          /GRID*(hi-lo)).astype(np.float32)
            else:
                generated, _, trace = generate(models[arm],cond,seed=value,device=device)
                points = generated[0].detach().cpu().numpy()
        except FloatingPointError as exc:
            attempts.append({"draw":draw,"failure":str(exc),"trace":trace})
            continue
        raw.append(points)
        attempts.append({"draw":draw,**select_batch(points,tree,kept,supported),"trace":trace})
        if len(kept)==K:
            break
    check(original==sha256(scene["world"].tobytes()+known.tobytes()).digest(),"Input SfM changed")
    generated = np.asarray(kept,dtype=np.float32).reshape(-1,3)
    proposals = np.concatenate(raw) if raw else np.empty((0,3),np.float32)
    return generated,proposals,{"draws":attempts,"accepted":len(generated),
                                 "status":"ok" if len(generated)==K else "shortfall"}


def diversity(points, known):
    points = points[np.isfinite(points).all(1)]
    if len(points)==0:
        return {}
    dist = cKDTree(known).query(points)[0]
    nearest = cKDTree(points).query(points,k=2)[0][:,1] if len(points)>1 else np.array([np.inf])
    _, counts = np.unique(np.floor(points/NOVELTY).astype(np.int64),axis=0,return_counts=True)
    lo,hi = input_box(known)
    return {"count":len(points),"overlap_sfm":float((dist<NOVELTY).mean()),
            "near_duplicates":float((nearest<NOVELTY).mean()),
            "distinct":len(np.unique(points,axis=0)),"occupied_voxels":len(counts),
            "max_voxel_fraction":float(counts.max()/len(points)),
            "outside_input_box":float((((points<lo)|(points>hi)).any(1)).mean()),
            "radius_rms":float(np.sqrt(np.mean(np.sum(points**2,axis=1))))}


def geometry(known, reference, generated):
    completed = np.concatenate((known,generated))
    d_seen = cKDTree(known).query(reference)[0]
    d_all = cKDTree(completed).query(reference)[0]
    distances = cKDTree(reference).query(completed)[0]
    deficit = d_seen>=DEFICIT
    precision = float((distances<=THRESHOLD).mean())
    recall = float((d_all<=THRESHOLD).mean())
    rows = {"precision":precision,"recall":recall,"f_score":2*precision*recall/max(1e-12,precision+recall),
            "chamfer_l1":float(distances.mean()+d_all.mean()),"reference_to_completed_mean":float(d_all.mean()),
            "coverage_gain":float(recall-(d_seen<=THRESHOLD).mean()),"deficit_points":int(deficit.sum()),
            "deficit_recall":float((d_all[deficit]<=THRESHOLD).mean()) if deficit.any() else None,
            "deficit_distance_mean":float(d_all[deficit].mean()) if deficit.any() else None}
    if len(generated):
        distances = distances[-len(generated):]
        rows.update(generated_precision=float((distances<=THRESHOLD).mean()),
                    generated_to_ref_mean=float(distances.mean()),
                    generated_to_ref_median=float(np.median(distances)),
                    generated_to_ref_p90=float(np.quantile(distances,.90)))
    return rows


def visualize(path, known, reference, groups):
    from PIL import Image, ImageDraw
    clouds = {"sparse":known,"reference":reference,**groups}
    canvas = Image.new("RGB",(225*len(clouds),600),"#202020")
    draw = ImageDraw.Draw(canvas)
    full = np.concatenate([cloud for cloud in clouds.values() if len(cloud)])
    for row,axes in enumerate(((0,1),(2,1),(0,2))):
        bounds = full[:,axes]
        lo = bounds.min(0)
        zoom = 153/max((bounds.max(0)-lo).max(),1e-8)
        for j,(name, cloud) in enumerate(clouds.items()):
            draw.text((j*225+8,row*200+8),f"{name} | {'xyz'[axes[0]]}{'xyz'[axes[1]]}",fill="white")
            layers = [(cloud, "#eeeeee" if name=="reference" else "#8da0ab")]
            if name in groups:
                layers = [(known,"#8da0ab"),(cloud,"#fa993c")]
            for points,color in layers:
                for x,y in (points[:,axes]-lo)*zoom:
                    u,v = j*225+28+x,row*200+184-y
                    draw.ellipse((u-1,v-1,u+1,v+1),fill=color)
    canvas.save(path)


def summarize(rows, split):
    by_object = defaultdict(list)
    for row in rows:
        if row.get("status")=="ok":
            by_object[row["object"],row["arm"]].append(row)
    # Every anchor must have all three seeds to enter a paired object estimate.
    by_object = {key:value for key,value in by_object.items()
                 if {r["seed"] for r in value}==set(SEEDS) and len(value)==len(SEEDS)}
    stats, comparisons = [], {}
    for (name,arm),items in by_object.items():
        stats.append({"object":name,"arm":arm,**{
            m:mean(r[m] for r in items) if all(r.get(m) is not None for r in items) else None for m in METRICS}})
    lookup = {(r["object"],r["arm"]):r for r in stats}
    for a,b in (("unconditional","random"),("conditional","random"),("conditional","voxel"),
                ("conditional","unconditional")):
        values = {}
        for metric in METRICS:
            diffs = [(r["object"],r[metric]-lookup[r["object"],b][metric])
                     for r in stats if r["arm"]==a and (r["object"],b) in lookup
                     and r[metric] is not None and lookup[r["object"],b][metric] is not None]
            ordered = sorted(v for _,v in diffs)
            values[metric] = {"n":len(diffs),"mean":mean(ordered) if ordered else None,
                              "exclude_best":mean(ordered[:-1]) if len(ordered)>1 else None,
                              "positive":sum(v>0 for v in ordered),"by_object":dict(diffs)}
        comparisons[f"{a}-{b}"] = values
    gate = split=="validation" and all(r.get("status")=="ok" and r.get("numerical_failed_draws",0)==0 for r in rows)
    for baseline in ("voxel","unconditional"):
        pair = comparisons[f"conditional-{baseline}"]
        d,p = pair["deficit_recall"],pair["generated_precision"]
        gate = gate and d["n"]==p["n"]==10 and d["mean"]>=.02 and d["positive"]>=6 and d["exclude_best"]>0 and p["mean"]>=-.02
    r = comparisons["conditional-random"]["deficit_recall"]
    gate = bool(gate and r["n"]==10 and r["mean"]>=0)
    return stats,{"split":split,"comparisons":comparisons,"validation_e3_geometry_gate":gate,
                  "failed_rows":sum(r.get("status")!="ok" for r in rows)}


def evaluate(output, manifest, models, device, split, run_records):
    folder = output/f"evaluation_{split}"
    folder.mkdir(exist_ok=False)
    surfaces = []
    for entry in manifest["splits"]["train"]:
        check(entry["split"]=="train" and entry["status"]=="ok","Invalid voxel source")
        with np.load(checked(entry["target"])) as source:
            surfaces.append(source["reference"])
    pending, results = [], []
    for entry in manifest["splits"][split]:
        name,condition = entry["object"],entry["condition"]
        check(entry["split"]==split,"Evaluation split mismatch")
        if entry["status"]!="ok":
            results.extend({"object":name,"condition":condition,"arm":arm,"seed":seed,
                            "status":"input_failed","reason":entry["reason"]} for seed in SEEDS for arm in ARMS)
            continue
        with np.load(checked(entry["observation"])) as saved:
            scene = dict(saved)
        stage = folder/f"{name}__{condition}"
        stage.mkdir()
        for seed in SEEDS:
            seeds_dir = stage/f"seed_{seed}"
            seeds_dir.mkdir()
            for arm in ARMS:
                points,raw,audit = propose(scene,name,condition,seed,arm,models,surfaces,device)
                path = seeds_dir/f"{arm}.npz"
                np.savez_compressed(path,xyz=points,world=frame_from_arrays(scene).world(points),raw=raw)
                write_json(seeds_dir/f"{arm}.json",audit)
                pending.append((entry,scene,arm,seed,file_record(path)))
        print(f"Frozen {split} proposals: {name}/{condition}",flush=True)

    # References are accessed only after every proposal is saved and hashed.
    write_json(folder/"frozen_proposals.json",{"models":run_records,"files":[x[-1] for x in pending]})
    refs, visual = {}, {}
    for entry,scene,arm,seed,proposals in pending:
        name, condition = entry["object"],entry["condition"]
        key = name,condition
        if key not in refs:
            try:
                refs[key] = scoring_reference(entry,scene)
            except (ValueError,RuntimeError,KeyError,FileNotFoundError) as exc:
                refs[key] = str(exc)
        ref = refs[key]
        path = checked(proposals)
        with np.load(path) as data:
            points,raw = data["xyz"],data["raw"]
        trace = read(path.with_suffix(".json"))
        row = {"object":name,"condition":condition,"arm":arm,"seed":seed,"n_added":len(points),
               "status":"ok" if len(points)==K else "shortfall",
               "numerical_failed_draws":sum("failure" in step for step in trace["draws"]),
               **{f"raw_{k}":v for k,v in diversity(raw,scene["xyz"]).items()},
               **{f"final_{k}":v for k,v in diversity(points,scene["xyz"]).items()}}
        if isinstance(ref,str):
            row.update(status="reference_failed",reason=ref)
        elif len(points)==K:
            row.update(geometry(scene["xyz"],ref,points))
        results.append(row)
        if seed==0 and not isinstance(ref,str):
            g = visual.setdefault(key,{})
            g[arm] = points
            if len(g)==len(ARMS):
                visualize(folder/f"{name}__{condition}"/"preview.png",scene["xyz"],ref,g)
    object_stats, summary = summarize(results,split)
    csv_rows(folder/"per_seed.csv",results)
    csv_rows(folder/"per_object.csv",object_stats)
    for key,ref in refs.items():
        if not isinstance(ref,str):
            np.save(folder/f"{key[0]}__{key[1]}"/"scoring_reference.npy",ref,allow_pickle=False)
    write_json(folder/"summary.json",summary)
    return summary
