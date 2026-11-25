"""Frozen, paired E2 late-drift verification with an inference/evaluation boundary."""

import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import mean

from co3d_conditional_generation_e2 import ROOT, load_models

import numpy as np
import torch
from scipy.spatial import cKDTree

from co3d_e2_data import cameras_from_arrays, check, checked, encode_input, frame_from_arrays, read, scoring_reference
from co3d_e2_eval import (DRAWS, K, METRICS, SEEDS, batch_condition, csv_rows, diversity, draw_seed, geometry,
                          select_batch, summarize)
from co3d_shape_prior_pilot import geometric_support
from final_validation import file_record, write_json
from ncsn.conditional_points import SIGMAS, STEPS_PER_LEVEL, STEP_FACTOR, generate, langevin_step, score_from_noise

SOURCE = ROOT / "runs/co3dv2_toybus_e2"
OUTPUT = ROOT / "runs/co3dv2_toybus_e2_ald_final"
BRANCH = 7
ARMS = ("stochastic", "late_drift")
ALL_METRICS = (*METRICS, "generated_to_ref_mean", "outside_input_box", "radius_rms", "near_duplicates",
               "occupied_voxels", "max_voxel_fraction", "nearest_median", "nearest_min")
FILTER_FIELDS = ("nonfinite", "outside_norm", "near_sfm", "geometric_conflict", "near_generated", "accepted")


def fingerprint(array):
    return sha256(array.tobytes()).hexdigest()


@torch.inference_mode()
def paired_draw(model, context, seed, device):
    rng = torch.Generator(device=device).manual_seed(seed)
    initial = torch.randn((1, K, 3), device=device, generator=rng)*SIGMAS[0]
    paths = [[initial[0].cpu().numpy()] for _ in ARMS]
    moves = [[] for _ in ARMS]
    states = [initial, initial]
    for level, sigma in enumerate(SIGMAS):
        active = 1 if level < BRANCH else 2
        if level == BRANCH:
            states[1] = states[0].clone()
            check(torch.equal(states[0], states[1]), "Branch states differ")
        before = states.copy()
        step_totals = initial.new_zeros((active, 3))
        noise_level = initial.new_full((1,), sigma)
        alpha = STEP_FACTOR * noise_level.reshape(-1, 1, 1).square()
        for _ in range(STEPS_PER_LEVEL):
            shared_noise = torch.randn(initial.shape, device=device, generator=rng)
            for i in range(active):
                x = states[i]
                prediction = model.predict(x, noise_level, context)
                z = shared_noise if i == 0 else torch.zeros_like(shared_noise)
                states[i] = langevin_step(x, prediction, noise_level, z)
                drift = torch.linalg.vector_norm(.5*alpha*score_from_noise(prediction, noise_level), dim=-1)
                stochastic = torch.linalg.vector_norm(alpha.sqrt()*z, dim=-1)
                step_totals[i, 0] += drift.mean()
                step_totals[i, 1] += stochastic.mean()
                step_totals[i, 2] += (stochastic/(drift + 1e-12)).mean()
        for i in range(active):
            x = states[i]
            paths[i].append(x[0].cpu().numpy())
            stats = (step_totals[i]/STEPS_PER_LEVEL).cpu().numpy().tolist()
            stats.append(float(torch.linalg.vector_norm(x-before[i], dim=-1).mean()))
            moves[i].append(stats)
        if active == 1:
            paths[1].append(paths[0][-1])
            moves[1].append(moves[0][-1])
    states = np.asarray(paths)
    check(np.array_equal(states[0,:BRANCH+1], states[1,:BRANCH+1], equal_nan=True), "Prefix differs")
    return states, np.asarray(moves)


def observation(entry):
    with np.load(checked(entry["observation"])) as data:
        return dict(data)


def validation():
    manifest = read(SOURCE/"data_manifest.json")
    entries = manifest["splits"]["validation"]
    check(len(entries)==10 and all(r["split"]=="validation" and r["status"]=="ok" for r in entries),
          "Validation split changed")
    return entries


def proposals_for(entry, model, device, output):
    inp = observation(entry)
    name, condition = entry["object"], entry["condition"]
    frame, cams = frame_from_arrays(inp), cameras_from_arrays(inp)
    tree = cKDTree(inp["xyz"])
    cond = batch_condition([encode_input(inp)],device)
    with torch.inference_mode():
        context = model.encode(cond)

    def supported(points):
        return geometric_support(np, frame.world(points), inp["world"], cams, inp["masks"], frame.scale)

    result = []
    for seed in SEEDS:
        trace, moves, audits = [], [], []
        kept = [[], []]
        for draw in range(DRAWS):
            dseed = draw_seed(name, condition, seed, draw)
            xyz, displacement = paired_draw(model, context, dseed, device)
            trace.append(xyz)
            moves.append(displacement)
            arm_audits = {}
            for i, arm in enumerate(ARMS):
                end = xyz[i,-1]
                valid = bool(np.isfinite(xyz[i]).all())
                independent = select_batch(end, tree, [], supported) if valid else None
                consumed = len(kept[i]) < K
                running = select_batch(end, tree, kept[i], supported) if valid and consumed else None
                arm_audits[arm] = dict(numerically_valid=valid, consumed=consumed, independent=independent, running=running)
            audits.append(dict(draw=draw, rng_seed=dseed, initial_sha256=fingerprint(xyz[0,0]),
                               branch_sha256=fingerprint(xyz[0,BRANCH]), prefix_equal=True, **arm_audits))
            if not result and seed==SEEDS[0] and draw==0 and name=="111_13154_25988":
                original, initial, _ = generate(model, cond, seed=dseed, device=device)
                check(np.array_equal(initial[0].cpu().numpy(), xyz[0,0]) and
                      np.array_equal(original[0].cpu().numpy(), xyz[0,-1]), "Original stochastic sampler mismatch")
                baseline, _, _ = generate(model, cond, seed=dseed, device=device, sigmas=SIGMAS[:BRANCH])
                check(np.array_equal(baseline[0].cpu().numpy(), xyz[0,BRANCH]), "Original prefix mismatch")
        folder = output/"proposals"/name
        folder.mkdir(parents=True, exist_ok=True)
        path = folder/f"seed_{seed}.npz"
        selected = [np.asarray(k, dtype=np.float32).reshape(-1, 3) for k in kept]
        np.savez_compressed(path, xyz=trace, motion=moves, **dict(zip(ARMS, selected)))
        audit_path = path.with_suffix(".json")
        write_json(audit_path, audits)
        result.append(dict(object=name, seed=seed, observation=entry["observation"], coordinates=file_record(path),
                           audit=file_record(audit_path)))
    return result


def generate_all(output, device):
    path = output/"frozen_proposals.json"
    check(not path.exists(), f"Frozen candidates already exist at {path}")
    check((SOURCE/"protocol.json").is_file(), "Missing original frozen protocol")
    protocol = read(SOURCE/"protocol.json")
    check(protocol["sigmas"]==list(SIGMAS) and protocol["ald_steps"]==STEPS_PER_LEVEL
          and protocol["ald_step_factor"]==STEP_FACTOR and protocol["proposal_draws"]==DRAWS
          and protocol["K"]==K and protocol["evaluation_seeds"]==list(SEEDS) and len(SIGMAS)-BRANCH==5,
          "Original E2 protocol differs")
    models, checkpoints = load_models(SOURCE, device)
    records = []
    for entry in validation():
        records.extend(proposals_for(entry, models["conditional"], device, output))
        print(f"Frozen {entry['object']} ({len(records)} seed pairs)", flush=True)
    write_json(path, dict(device=str(device), torch=str(torch.__version__), branch_level=BRANCH,
                          train_protocol=file_record(SOURCE/"protocol.json"),
                          manifest=file_record(SOURCE/"data_manifest.json"), checkpoints=checkpoints,
                          reference_opened=False, original_sampler_probe="bitwise", files=records))


def csv_read(path):
    import csv
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def measure(known, reference, points):
    finite = points[np.isfinite(points).all(axis=1)]
    metrics = {**geometry(known, reference, finite), **diversity(finite, known)}
    if len(finite)>1:
        neighbors = cKDTree(finite).query(finite, k=2)[0][:,1]
        metrics.update(nearest_min=float(neighbors.min()),nearest_median=float(np.median(neighbors)))
    return metrics


def grouped(rows, fields):
    result = defaultdict(list)
    for row in rows:
        result[tuple(row[k] for k in fields)].append(row)
    return result


def values_mean(rows):
    return {metric: mean(r[metric] for r in rows if r.get(metric) is not None)
            for metric in ALL_METRICS if any(r.get(metric) is not None for r in rows)}


def object_rows(rows):
    out = []
    for (name,stage,arm), group in grouped(rows, ("object","stage","arm")).items():
        out.append(dict(object=name,stage=stage,arm=arm,seeds=len(group),successes=sum(r["status"]=="ok" for r in group),
                        n_points_mean=mean(r["n_points"] for r in group), **values_mean(group)))
    return out


def comparison(rows, stage, first="late_drift", second="stochastic", strict=False):
    selected = [r for r in rows if r["stage"]==stage and (not strict or r["status"]=="ok")]
    lookup = {(r["object"],r["seed"],r["arm"]):r for r in selected}
    paired = []
    for (name,seed,arm), r in lookup.items():
        if arm!=first or (name,seed,second) not in lookup:
            continue
        b = lookup[name,seed,second]
        paired.append(dict(object=name,seed=seed, **{
            k:r[k]-b[k] for k in ALL_METRICS if r.get(k) is not None and b.get(k) is not None}))
    per_object = {}
    for (name,), group in grouped(paired, ("object",)).items():
        if not strict or len(group)==len(SEEDS):
            per_object[name] = dict(n_seeds=len(group), **values_mean(group))
    return dict(n_objects=len(per_object), n_paired_rows=len(paired),
                n_seed_rows_in_included_objects=sum(r["n_seeds"] for r in per_object.values()),
                means=values_mean(list(per_object.values())),
                better_objects={k:sum((r[k]<0 if k in ("generated_to_ref_mean","chamfer_l1") else r[k]>0)
                                      for r in per_object.values() if k in r)
                                for k in (*METRICS,"generated_to_ref_mean")},
                by_object=per_object)


def archived_rows():
    path = SOURCE/"evaluation_validation"
    source = csv_read(path/"per_seed.csv")
    frozen = read(path/"frozen_proposals.json")
    files = {f["path"]:f for f in frozen["files"]}
    check(len(source)==120 and len(files)==120, "Original Validation evidence incomplete")
    for row in source:
        for name in (*METRICS,"generated_to_ref_mean","generated_to_ref_median","generated_to_ref_p90"):
            if name in row:
                row[name] = float(row[name]) if row[name] else None
        row["seed"] = int(row["seed"])
        row["n_points"] = int(row["n_added"])
        row["stage"] = "selected"
        row["numerical_failed_draws"] = int(row["numerical_failed_draws"])
        if row["arm"]=="conditional":
            row["arm"] = "original_gpu_conditional"
    return source, frozen["models"], files


def compare_original_cpu(path, object_name, seed, xyz):
    archived = path/f"{object_name}.npz"
    if not archived.is_file():
        return []
    with np.load(archived) as data:
        return [bool(np.array_equal(xyz[draw,0],data[key]))
                for draw in range(DRAWS) if (key:=f"conditional_{seed}_{draw}") in data.files]


def verify_selection(inp, xyz, finals, audit):
    frame, cams = frame_from_arrays(inp), cameras_from_arrays(inp)
    tree = cKDTree(inp["xyz"])

    def supported(points):
        return geometric_support(np, frame.world(points), inp["world"], cams, inp["masks"], frame.scale)

    for idx, arm in enumerate(ARMS):
        selected = []
        for draw in range(DRAWS):
            meta = audit[draw][arm]
            check(meta["consumed"]==(len(selected)<K), "Draw consumption differs")
            if meta["consumed"] and meta["numerically_valid"]:
                check(select_batch(xyz[draw,idx,-1],tree,selected,supported)==meta["running"],
                      "Original E2 filter replay differs")
        check(np.array_equal(np.asarray(selected,dtype=np.float32).reshape(-1,3),finals[idx]), "Selected XYZ differ")


def flow_rows(item, known, reference, xyz, movement):
    for draw in range(DRAWS):
        for idx, arm in enumerate(ARMS):
            for level in range(-1, len(SIGMAS)):
                points = xyz[draw,idx,level+1]
                if not np.isfinite(points).all():
                    yield dict(object=item["object"],seed=item["seed"],draw=draw,arm=arm,level=level,
                               finite=False,sigma=SIGMAS[level] if level>=0 else None)
                    continue
                stats = dict(zip(("score_drift_mean","noise_move_mean","mean_step_ratio","net_move_mean"),
                                 movement[draw,idx,level])) if level>=0 else {}
                yield dict(object=item["object"],seed=item["seed"],draw=draw,arm=arm,level=level,
                           finite=True,sigma=SIGMAS[level] if level>=0 else None,
                           branch_phase="shared" if level<BRANCH else "tail",
                           **stats, **measure(known,reference,points))


def draw_rows(item, audit, known, reference, xyz):
    for draw in audit:
        for i, arm in enumerate(ARMS):
            r = draw[arm]
            yield dict(object=item["object"],seed=item["seed"],draw=draw["draw"],arm=arm,
                       rng_seed=draw["rng_seed"], consumed=r["consumed"],numerically_valid=r["numerically_valid"],
                       **{f"independent_{k}":(r["independent"] or {}).get(k) for k in FILTER_FIELDS},
                       **{f"running_{k}":(r["running"] or {}).get(k) for k in FILTER_FIELDS},
                       **measure(known,reference,xyz[draw["draw"],i,-1]))


def figures(out, flow, pairs, preview):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    folder = out/"figures"
    folder.mkdir(exist_ok=True)
    grouped_flow = grouped([r for r in flow if r["finite"]],("arm","level"))
    fig, axes = plt.subplots(2,3,figsize=(12,7),constrained_layout=True)
    fields = (("generated_to_ref_mean","Mean reference distance"),("generated_precision","Precision"),
              ("deficit_recall","Deficit recall"),("score_drift_mean","Mean score drift"),
              ("noise_move_mean","Mean stochastic move"),("near_duplicates","Near-duplicate fraction"))
    for ax,(key,label) in zip(axes.flat,fields):
        for arm in ARMS:
            vals = [mean(items) if (items:=[r[key] for r in grouped_flow[arm,l] if key in r]) else None
                    for l in range(-1,len(SIGMAS))]
            ax.plot(range(len(vals)),vals,"o-",ms=3,label=arm)
        ax.axvline(BRANCH+.5,color=".6",ls="--")
        ax.set(title=label, xlabel="End of σ level",
               xticks=[0,1,4,7,8,12],xticklabels=["init","6","1.266",".267",".159",".02"])
    axes[0,0].legend()
    fig.suptitle("Independent-noise paired flow · all four draws")
    fig.savefig(folder/"ald_flow.png",dpi=150)
    plt.close(fig)

    fig,axes = plt.subplots(1,3,figsize=(12,4),constrained_layout=True)
    for ax, metric, label in zip(axes,("generated_to_ref_mean","generated_precision","deficit_recall"),
                                  ("Distance","Precision","Deficit recall")):
        names = list(pairs["by_object"])
        ax.barh(range(len(names)),[pairs["by_object"][o][metric] for o in names])
        ax.set(yticks=range(len(names)),yticklabels=[n.split("_")[0] for n in names],title=label,
               xlabel="Late drift − stochastic")
        ax.axvline(0,color=".5")
    fig.savefig(folder/"object_deltas.png",dpi=150)
    plt.close(fig)

    name, known, reference, xyz = preview
    fig = plt.figure(figsize=(13,5),constrained_layout=True)
    titles = ("Shared branch state","Final stochastic","Final late drift")
    panels = (xyz[0,BRANCH],xyz[0,-1],xyz[1,-1])
    span = np.concatenate((reference,*panels))
    lo,hi = span.min(axis=0),span.max(axis=0)
    mid,half = (lo+hi)/2,(hi-lo).max()/2
    for i,(label,points) in enumerate(zip(titles,panels)):
        ax = fig.add_subplot(1,3,i+1,projection="3d")
        ax.scatter(*reference.T,s=1,c=".6",alpha=.22)
        ax.scatter(*known.T,s=4,c="C0",alpha=.45)
        ax.scatter(*points.T,s=9,c="C1")
        ax.set(title=label,xlim=(mid[0]-half,mid[0]+half),ylim=(mid[1]-half,mid[1]+half),
               zlim=(mid[2]-half,mid[2]+half),box_aspect=(1,1,1))
    fig.suptitle(f"{name} · seed 0 · draw 0")
    fig.savefig(folder/"representative.png",dpi=150)
    plt.close(fig)


def evaluate(out):
    frozen = read(out/"frozen_proposals.json")
    entries = {e["object"]:e for e in validation()}
    items = frozen["files"]
    check(frozen["reference_opened"] is False and {(f["object"],f["seed"]) for f in items}
          =={(name,seed) for name in entries for seed in SEEDS} and len(items)==30, "Incomplete proposal freeze")
    for record in (frozen["manifest"],frozen["train_protocol"],*frozen["checkpoints"].values(),
                   *(f[key] for f in items for key in ("coordinates","audit","observation"))):
        checked(record)
    old, old_models, old_files = archived_rows()
    check(old_models==frozen["checkpoints"], "Original comparator checkpoint differs")
    hist_cpu = ROOT/"runs/co3dv2_toybus_e2_failure_analysis/replay_cpu"
    prior_cpu_matches = []
    rows,flow,draws = [],[],[]
    for item in items:
        name,seed = item["object"],item["seed"]
        entry = entries[name]
        known_input = observation(entry)
        known = known_input["xyz"]
        reference = scoring_reference(entry, known_input)
        old_ref = SOURCE/"evaluation_validation"/f"{name}__{entry['condition']}"/"scoring_reference.npy"
        check(np.array_equal(reference,np.load(old_ref)), "Original scoring reference differs")
        with np.load(checked(item["coordinates"])) as data:
            xyz,motion = data["xyz"],data["motion"]
            finals = [data[arm] for arm in ARMS]
        check(xyz.shape==(DRAWS,2,len(SIGMAS)+1,K,3) and
              np.array_equal(xyz[:,0,:BRANCH+1],xyz[:,1,:BRANCH+1],equal_nan=True), "Invalid shared paths")
        check(np.array_equal(motion[:,0,:BRANCH],motion[:,1,:BRANCH],equal_nan=True)
              and np.all(motion[:,1,BRANCH:,1]==0), "Motion does not respect shared prefix and drift-only tail")
        if frozen["device"]=="cpu":
            prior_cpu_matches.extend(compare_original_cpu(hist_cpu,name,seed,xyz))
        audit = read(checked(item["audit"]))
        check(len(audit)==DRAWS and all(fingerprint(xyz[d,0,0])==v["initial_sha256"] and
              fingerprint(xyz[d,0,BRANCH])==v["branch_sha256"] for d,v in enumerate(audit)), "Branch audit differs")
        verify_selection(known_input,xyz,finals,audit)
        flow.extend(flow_rows(item,known,reference,xyz,motion))
        draws.extend(draw_rows(item,audit,known,reference,xyz))
        if name==items[0]["object"] and seed==SEEDS[0]:
            preview = (name,known,reference,xyz[0])
        for i,arm in enumerate(ARMS):
            for stage,points in (("raw_draw0",xyz[0,i,-1]),("raw_all",xyz[:,i,-1].reshape(-1,3)),("selected",finals[i])):
                fails = sum(not d[arm]["numerically_valid"] and d[arm]["consumed"] for d in audit)
                rows.append(dict(object=name,seed=seed,arm=arm,stage=stage,n_points=len(points),
                                 status="ok" if (len(points)==K if stage=="selected" else np.isfinite(points).all()) else "shortfall",
                                 numerical_failed_draws=fails, **measure(known,reference,points)))
        for arm in ("random","voxel","unconditional","conditional"):
            npz = SOURCE/"evaluation_validation"/f"{name}__{entry['condition']}"/f"seed_{seed}"/f"{arm}.npz"
            checked(old_files[str(npz.relative_to(ROOT))])
        print(f"Scored {name} seed {seed}",flush=True)
    rows.extend(old)
    paired_lookup = {(r["object"],r["seed"],r["stage"]):r for r in rows if r["arm"]=="stochastic"}
    for row in rows:
        if row["arm"]=="late_drift":
            baseline = paired_lookup[row["object"],row["seed"],row["stage"]]
            row.update({f"delta_{k}":row[k]-baseline[k] for k in ALL_METRICS
                        if row.get(k) is not None and baseline.get(k) is not None})
            row["stochastic_status"] = baseline["status"]
    objs = object_rows(rows)
    for r in objs:
        if r["arm"]=="late_drift":
            base = next(q for q in objs if (q["object"],q["stage"],q["arm"])==(r["object"],r["stage"],"stochastic"))
            r.update({f"delta_{k}":r[k]-base[k] for k in ALL_METRICS if k in r and k in base})
            r["stochastic_successes"] = base["successes"]
    new = [r for r in rows if r["stage"]=="selected" and r["arm"] in ARMS]
    archived_baselines = [r for r in old if r["arm"] in ("random","voxel","unconditional")]
    gates = {}
    for arm in ARMS:
        candidates = [{**r,"arm":"conditional"} for r in new if r["arm"]==arm]
        _,gates[arm] = summarize(candidates+archived_baselines,"validation")
    pairings = {stage:comparison(rows,stage) for stage in ("raw_draw0","raw_all","selected")}
    pairings["selected_complete"] = comparison(rows,"selected",strict=True)
    absolute = {f"{stage}/{arm}":values_mean(group) for (stage,arm),group in grouped(objs,("stage","arm")).items()}
    complete_names = set(pairings["selected_complete"]["by_object"])
    complete_absolute = {arm:values_mean([r for r in objs if r["stage"]=="selected" and
                         r["arm"]==arm and r["object"] in complete_names]) for arm in ARMS}
    success = {arm:sum(r["status"]=="ok" for r in rows if r["stage"]=="selected" and r["arm"]==arm)
               for arm in (*ARMS,"random","voxel","unconditional","original_gpu_conditional")}
    series = {f"{arm}/{level}":{k:mean(v) for k in ("generated_to_ref_mean","generated_precision","deficit_recall",
               "coverage_gain","score_drift_mean","noise_move_mean","mean_step_ratio","net_move_mean")
               if (v:=[r[k] for r in part if r.get(k) is not None])}
              for (arm,level),part in grouped(flow,("arm","level")).items()}
    csv_rows(out/"per_seed.csv",rows)
    csv_rows(out/"per_object.csv",objs)
    csv_rows(out/"ald_flow.csv",flow)
    csv_rows(out/"draw_filter_audit.csv",draws)
    figures(out,flow,pairings["selected"],preview)
    write_json(out/"SUMMARY.json",dict(device=frozen["device"],n_objects=10,paired_seeds=30,paired_draws=120,
                  analysis_code=file_record(Path(__file__).resolve()),
                  archived_comparator_files=file_record(SOURCE/"evaluation_validation"/"frozen_proposals.json"),
                  checkpoint=frozen["checkpoints"]["conditional"],references_used_after_freeze=True,test_opened=False,
                  historical_cpu_stochastic_matches=dict(bitwise=sum(prior_cpu_matches),compared=len(prior_cpu_matches)),
                  selected_success=success,paired=pairings,absolute=absolute,selected_complete_absolute=complete_absolute,
                  flow=series,original_e3_gate_reused=gates,
                  historical_baselines_device="archived RTX A5000 outputs"))
    print("Scored and summarized 30 seed pairs with original E2 gate",flush=True)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("generate", "evaluate"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    out = args.output.resolve()
    check(out.is_relative_to(OUTPUT), "Use the dedicated final E2 directory or a child")
    torch.set_num_threads(1)
    if args.stage == "generate":
        if args.device == "cuda" and not torch.cuda.is_available():
            parser.error("No visible CUDA device")
        out.mkdir(parents=True, exist_ok=True)
        generate_all(out, torch.device(args.device))
    else:
        evaluate(out)


if __name__ == "__main__":
    main()
