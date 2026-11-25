"""Paired score and oracle-start ALD diagnostics for the frozen Toybus E2 models."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

from co3d_e2_failure_analysis import (
    ROOT, SOURCE, Scene, batch_condition, check, checked, csv_rows, describe, grouped, load_models,
    np, plt, read, read_csv, torch, write_json,
)
from co3d_e2_eval import K, SEEDS
from final_validation import file_record
from ncsn.conditional_points import SIGMAS, STEPS_PER_LEVEL, STEP_FACTOR, langevin_step, score_from_noise

OUTPUT = ROOT / "runs/co3dv2_toybus_e2_local_denoising"
STARTS = tuple(min(range(len(SIGMAS)), key=lambda i: abs(SIGMAS[i] - x)) for x in (.159, .449, 1.266))
MODELS = ("conditional", "unconditional")
SCORE_ARMS = ("correct", "swapped", "unconditional", "zero")
STATE = {}


def digest(array):
    return sha256(np.asarray(array).tobytes()).hexdigest()


def random_state(seed, stream, index=0):
    number = int.from_bytes(sha256(f"e2-local:{seed}:{stream}:{index}".encode()).digest()[:8], "little")
    return torch.Generator().manual_seed(number)


def inputs(scene, seeds, repeats):
    rows, eps, level_noise = [], [], []
    for seed in seeds:
        ids = torch.randperm(len(scene.target), generator=random_state(seed, "target"))[:K].numpy()
        rows.append(scene.target[ids])
        eps.append(torch.randn((K, 3), generator=random_state(seed, "perturbation")))
        level_noise.append(torch.stack([torch.randn((repeats, K, 3), generator=random_state(seed, "ald", i))
                                        for i in range(len(SIGMAS))]))
    return np.stack(rows), torch.stack(eps), torch.stack(level_noise, dim=2)


def point_metrics(scene, points, targets):
    distance = np.linalg.norm(points - targets, axis=-1)
    nn = scene.reference_tree.query(points)[0]
    return dict(correspondence_mean=float(distance.mean()), correspondence_rms=float(np.sqrt(np.mean(distance**2))),
                surface_mean=float(nn.mean()), surface_median=float(np.median(nn)),
                surface_p90=float(np.quantile(nn, .90)))


def measure_score(scene, target, eps, y, prediction, sigma):
    pred = prediction.cpu().numpy()
    wanted = eps.cpu().numpy()
    noisy = y.cpu().numpy()
    denoised = noisy - sigma * pred
    pre = point_metrics(scene, noisy, target)
    post = point_metrics(scene, denoised, target)
    divisor = np.linalg.norm(pred, axis=1) * np.linalg.norm(wanted, axis=1)
    valid = divisor > 0
    cos = np.einsum("ij,ij->i", pred, wanted)[valid] / divisor[valid]
    return dict(dsm=float(np.sum((pred - wanted)**2, axis=1).mean()),
                noise_cosine=float(cos.mean()) if len(cos) else None, cosine_defined=int(valid.sum()),
                score_magnitude=float(np.linalg.norm(score_from_noise(prediction[None], prediction.new_tensor([sigma]))[0]
                                                     .cpu().numpy(), axis=1).mean()),
                scaled_score_magnitude=float(np.linalg.norm(pred, axis=1).mean()),
                **{f"before_{k}": v for k,v in pre.items()}, **{f"after_{k}": v for k,v in post.items()},
                **{f"gain_{k}": pre[k]-post[k] for k in pre})


@torch.inference_mode()
def measure(scene, donor, models, seeds, configurations, device, pilot):
    highest_steps = max(steps for _, steps in configurations)
    target, eps, noise = inputs(scene, seeds, highest_steps)
    eps = eps.to(device)
    n = len(seeds)
    clean = torch.from_numpy(target).to(device)
    correct = models["conditional"].encode(batch_condition([scene.encoded]*n, device))
    swapped = models["conditional"].encode(batch_condition([donor.encoded]*n, device))
    score, conditions, endpoints, trajectory = [], [], [], []
    coords = {"reference_target": target, "perturbation": eps.cpu().numpy(), "seeds": np.array(seeds)}
    noise_digest = {seed: [digest(noise[i, :, j]) for i in range(len(SIGMAS))] for j, seed in enumerate(seeds)}
    for level, sigma in enumerate(SIGMAS):
        level_tensor = clean.new_full((n,), sigma)
        y = clean + sigma*eps
        reports = {}
        predictions = {
            "correct": models["conditional"].predict(y, level_tensor, correct),
            "swapped": models["conditional"].predict(y, level_tensor, swapped),
            "unconditional": models["unconditional"].predict(y, level_tensor, None),
            "zero": torch.zeros_like(y),
        }
        for arm, pred in predictions.items():
            for i, seed in enumerate(seeds):
                row = measure_score(scene, target[i], eps[i], y[i], pred[i], sigma)
                if pilot:
                    check(abs(row["after_correspondence_rms"]**2 - sigma**2*row["dsm"]) < 1e-4,
                          "Denoising and DSM identities differ")
                reports[arm, seed] = row
                score.append(dict(object=scene.name, seed=seed, level=level, sigma=sigma, variant=arm,
                                  donor=donor.name if arm=="swapped" else "",
                                  shared_start_sha256=digest(y[i].cpu()), **row))
        for seed in seeds:
            for other in ("swapped", "unconditional"):
                a, b = reports["correct", seed], reports[other, seed]
                fields = ("dsm", "noise_cosine", "after_surface_mean", "after_correspondence_mean")
                conditions.append(dict(object=scene.name, seed=seed, level=level, sigma=sigma, comparator=other,
                                       donor=donor.name if other=="swapped" else "",
                                       **{f"correct_minus_{k}":a[k]-b[k] for k in fields}))

    for start in STARTS:
        initial = clean + SIGMAS[start]*eps
        init_array = initial.cpu().numpy()
        coords[f"start_{start}"] = init_array
        for arm in MODELS:
            model = models[arm]
            context = correct if arm=="conditional" else None
            for sampler, steps in configurations:
                x = initial.clone()
                chain = [init_array]
                for level in range(start-1, len(SIGMAS)):
                    base = x
                    step_movement = np.zeros(n)
                    if level >= start:
                        level_tensor = x.new_full((n,), SIGMAS[level])
                        z_schedule = noise[level,:steps].to(device)
                        displacement = x.new_zeros((n,))
                        for step in range(steps):
                            z = z_schedule[step] if sampler=="stochastic" else torch.zeros_like(x)
                            next_x = langevin_step(x, model.predict(x, level_tensor, context), level_tensor, z)
                            displacement += torch.linalg.vector_norm(next_x-x, dim=-1).mean(-1)
                            x = next_x
                        step_movement = (displacement/steps).cpu().numpy()
                        check(bool(torch.isfinite(x).all()), f"{scene.name}/{arm}/{sampler}/{level}: nonfinite")
                        chain.append(x.cpu().numpy())
                    array = x.cpu().numpy()
                    movement = torch.linalg.vector_norm(x-base,dim=-1).mean(-1).cpu().numpy()
                    for i, seed in enumerate(seeds):
                        metrics = describe(scene, array[i])
                        row = dict(object=scene.name, seed=seed, model=arm, sampler=sampler, steps=steps,
                                   start_sigma=SIGMAS[start], start_level=start,
                                   stage="initial" if level < start else "level_end",
                                   level=level if level >= start else "", sigma=SIGMAS[level] if level >= start else "",
                                   initial_sha256=digest(init_array[i]),
                                   level_noise_sha256=noise_digest[seed][level] if level >= start else "",
                                   used_noise=sampler=="stochastic" and level >= start,
                                   mean_step_movement=float(step_movement[i]), mean_net_movement=float(movement[i]),
                                   **point_metrics(scene, array[i], target[i]), **metrics)
                        trajectory.append(row)
                        if level == len(SIGMAS)-1:
                            endpoints.append(row)
                coords[f"{arm}_{sampler}_{steps}_{start}"] = np.stack(chain)
        print(f"{scene.name} start sigma={SIGMAS[start]:.6f} complete", flush=True)
    return score, conditions, endpoints, trajectory, coords


def init_worker(device, out, seeds, configurations, pilot):
    torch.set_num_threads(1)
    manifest = read(SOURCE / "data_manifest.json")
    entries = manifest["splits"]["validation"]
    check(len(entries)==10 and all(e["split"]=="validation" and e["status"]=="ok" for e in entries),
          "Fixed Validation split differs")
    check((SOURCE / "protocol.json").is_file(), "Missing original protocol")
    models, records = load_models(SOURCE, device)
    STATE.update(entries=entries, models=models, records=records, device=device, out=out, seeds=seeds,
                 configurations=configurations, pilot=pilot)


def run_object(index):
    out, entries = STATE["out"], STATE["entries"]
    stage = out / entries[index]["object"]
    if (stage / "complete.json").is_file():
        return
    stage.mkdir(exist_ok=True)
    scene, donor = Scene(entries[index]), Scene(entries[(index+1)%len(entries)])
    measured = measure(scene, donor, STATE["models"], STATE["seeds"], STATE["configurations"],
                       STATE["device"], STATE["pilot"])
    for f, rows in zip(("score_diagnostics.csv","condition_comparison.csv","local_ald_results.csv","ald_trajectories.csv"),
                       measured[:4]):
        csv_rows(stage / f, rows)
    np.savez_compressed(stage / "coordinates.npz", **measured[-1], sfm=scene.known, reference=scene.reference)
    write_json(stage / "complete.json", {"object":scene.name,"donor":donor.name,"seeds":list(STATE["seeds"]),
                                        "observation":entries[index]["observation"],"target":entries[index]["target"]})


def run(args, device, out):
    pilot = args.phase=="smoke"
    seeds = (SEEDS[0],) if pilot else SEEDS
    configurations = (("stochastic",STEPS_PER_LEVEL),("drift",STEPS_PER_LEVEL),
                      ("stochastic",STEPS_PER_LEVEL*2))
    if args.include_64:
        configurations += (("stochastic",STEPS_PER_LEVEL*4),)
    init_args = (device, out, seeds, configurations, pilot)
    init_worker(*init_args)
    original = read(SOURCE / "protocol.json")
    check(original["sigmas"]==list(SIGMAS) and original["ald_steps"]==STEPS_PER_LEVEL
          and original["ald_step_factor"]==STEP_FACTOR, "Model and protocol settings differ")
    run_record = dict(device=str(device), torch=str(torch.__version__), numpy=np.__version__,
                      models=STATE["records"], sigmas=list(SIGMAS), starts=list(STARTS), seeds=list(seeds),
                      configurations=[list(x) for x in configurations], manifest=file_record(SOURCE/"data_manifest.json"),
                      protocol=file_record(SOURCE/"protocol.json"), code=file_record(Path(__file__).resolve()),
                      objects=[e["object"] for e in STATE["entries"][:1 if pilot else 10]], test_opened=False)
    path = out / "run.json"
    if path.exists():
        check(read(path)==run_record, "Existing run identity differs")
    else:
        write_json(path,run_record)
    indices = range(1 if pilot else 10)
    if args.workers>1 and not pilot:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker, initargs=init_args) as pool:
            list(pool.map(run_object, indices))
    else:
        for index in indices:
            run_object(index)
    print(f"Completed {len(run_record['objects'])} objects at {out}", flush=True)


def means(rows, fields):
    return {field: float(np.mean(numbers)) if (numbers := [
        float(r[field]) for r in rows if r.get(field) not in (None, "")]) else None
            for field in fields}


def reduce(rows, keys, fields):
    return [dict(zip(keys, labels), **means(items, fields)) for labels, items in grouped(rows, keys).items()]


def score_figures(score, condition, folder):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for arm in SCORE_ARMS:
        pts = sorted((x for x in score if x["variant"]==arm), key=lambda x: int(x["level"]))
        axes[0].plot(SIGMAS, [x["dsm"] for x in pts], "o-", label=arm)
        axes[1].plot(SIGMAS, [x["after_surface_mean"] for x in pts], "o-", label=arm)
    axes[0].set_ylabel("Noise MSE (XYZ sum)")
    axes[1].set_ylabel("Reference surface distance")
    for ax in axes:
        ax.set(xscale="log", xlabel="σ")
        ax.invert_xaxis()
        ax.legend()
    fig.savefig(folder/"score_and_single_denoise.png",dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for comparator in ("swapped","unconditional"):
        rows = sorted((r for r in condition if r["comparator"]==comparator), key=lambda r:int(r["level"]))
        for ax, field, label in zip(axes, ("correct_minus_dsm","correct_minus_after_surface_mean"),
                                    ("Noise MSE", "Reference surface distance")):
            ax.plot(SIGMAS,[r[field] for r in rows],"o-",label=f"correct − {comparator}")
            ax.set(xscale="log", xlabel="σ", ylabel=label)
            ax.axhline(0,color=".65")
    for ax in axes:
        ax.invert_xaxis()
        ax.legend()
    fig.savefig(folder/"condition_comparison.png",dpi=140)
    plt.close(fig)


def ald_figures(final, levels, out):
    folder = out/"figures"
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True, sharey=True)
    for model, ax in zip(MODELS,axes):
        rows = [r for r in final if r["model"]==model]
        for (sampler, steps), items in grouped(rows, ("sampler","steps")).items():
            items = sorted(items, key=lambda r:float(r["start_sigma"]))
            ax.plot([float(r["start_sigma"]) for r in items], [r["surface_mean"] for r in items],
                    "o-", label=f"{sampler} {steps}")
        ax.set(title=model,xlabel="Start σ",ylabel="Final surface distance")
        ax.legend()
    fig.savefig(folder/"ald_endpoints.png",dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(14, 7), constrained_layout=True)
    for start, pair in zip(STARTS,axes.T):
        rows = [r for r in levels if int(r["start_level"])==start and r["stage"]=="level_end"]
        for (model,sampler,steps), items in grouped(rows,("model","sampler","steps")).items():
            items = sorted(items,key=lambda r:int(r["level"]))
            sig = [SIGMAS[int(r["level"])] for r in items]
            pair[0].plot(sig,[r["mean_net_movement"] for r in items],".-",label=f"{model} {sampler} {steps}")
            pair[1].plot(sig,[r["generated_precision"] for r in items],".-")
        pair[0].set_title(f"Start σ {SIGMAS[start]:.3f}")
        for ax, label in zip(pair,("Level net movement","Precision")):
            ax.set(xscale="log",xlabel="σ",ylabel=label)
            ax.invert_xaxis()
    axes[0,-1].legend(fontsize=7)
    fig.savefig(folder/"ald_movement_and_precision.png",dpi=140)
    plt.close(fig)


def cloud_figure(out, representative):
    folder = out/"figures"
    start = STARTS[1]
    with np.load(out/representative/"coordinates.npz") as data:
        ref, sfm = data["reference"], data["sfm"]
        initial = data[f"start_{start}"][0]
        plots = [("Initial", initial),
                 ("Conditional stochastic 16", data[f"conditional_stochastic_{STEPS_PER_LEVEL}_{start}"][-1,0]),
                 ("Conditional drift 16", data[f"conditional_drift_{STEPS_PER_LEVEL}_{start}"][-1,0]),
                 ("Unconditional stochastic 16", data[f"unconditional_stochastic_{STEPS_PER_LEVEL}_{start}"][-1,0])]
        xyz = np.concatenate([ref,sfm,*[x for _,x in plots]])
        lo,hi=xyz.min(axis=0),xyz.max(axis=0)
        mid=(lo+hi)/2
        width=(hi-lo).max()/2
        fig = plt.figure(figsize=(12,8), constrained_layout=True)
        for i,(label, points) in enumerate(plots):
            ax = fig.add_subplot(2,2,i+1,projection="3d")
            ax.scatter(*ref.T,c="gray",alpha=.13,s=2,label="Reference")
            ax.scatter(*sfm.T,c="C0",alpha=.45,s=5,label="Sparse SfM")
            ax.scatter(*points.T,c="C1",s=9,label="Diagnostic points")
            ax.set(title=label,xlim=(mid[0]-width,mid[0]+width),
                   ylim=(mid[1]-width,mid[1]+width),zlim=(mid[2]-width,mid[2]+width))
            ax.set_box_aspect((1,1,1))
            if i==0:
                ax.legend(fontsize=8)
        fig.suptitle(f"{representative} · seed 0 · start σ={SIGMAS[start]:.3f}")
        fig.savefig(folder/"representative_3d.png",dpi=145)
        plt.close(fig)


def analyzes_pair(final, configs):
    pairs = {}
    for (model, start), rows in grouped(final,("model","start_sigma")).items():
        baseline = {(r["object"],r["seed"]):r for r in rows if r["sampler"]=="stochastic" and int(r["steps"])==STEPS_PER_LEVEL}
        for sampler, steps in configs:
            if (sampler,steps)==("stochastic",STEPS_PER_LEVEL):
                continue
            alternative = [r for r in rows if (r["sampler"], int(r["steps"]))==(sampler,steps)]
            fields = ("surface_mean","correspondence_mean","generated_precision","deficit_recall","accepted_fraction")
            by_object = reduce([dict(object=r["object"], **{
                k:float(r[k])-float(baseline[(r["object"],r["seed"])][k]) for k in fields}) for r in alternative],
                ("object",), fields)
            pairs[f"{model}/{start}/{sampler}_{steps}"] = dict(
                mean={k:float(np.mean([r[k] for r in by_object])) for k in fields},
                lower_surface_objects=sum(r["surface_mean"]<0 for r in by_object),
                by_object=by_object)
    return pairs


def audit_condition_frames(output, record):
    entries = read(SOURCE/"data_manifest.json")["splits"]["validation"]
    by_object = {row["object"]:row for row in entries}
    rows = []
    for name in record["objects"]:
        certificate = read(output/name/"complete.json")
        donor = certificate["donor"]
        row = {"object":name,"donor":donor}
        for label, obj in (("recipient",name),("donor",donor)):
            with np.load(checked(by_object[obj]["observation"])) as data:
                xyz = data["xyz"]
                row.update({f"{label}_sfm_count":len(xyz),
                            f"{label}_world_scale":float(data["scale"]),
                            f"{label}_canonical_sfm_rms":float(np.sqrt(np.mean(np.sum(xyz**2,axis=1)))),
                            f"{label}_canonical_camera_median_radius":float(np.median(
                                np.linalg.norm(data["camera_centers"],axis=1)))})
        rows.append(row)
    csv_rows(output/"condition_frame_audit.csv",rows)


def analyze(out):
    record = read(out/"run.json")
    check(len(record["objects"]) in (1,10), "Unexpected object count")
    n = len(record["objects"])*len(record["seeds"])
    configs = [tuple(c) for c in record["configurations"]]
    names = ("score_diagnostics.csv","condition_comparison.csv","local_ald_results.csv","ald_trajectories.csv")
    completed = [out/name for name in record["objects"]]
    check(all((p/"complete.json").is_file() for p in completed), "Incomplete per-object run")
    score, condition, final, trace = [sum((read_csv(p/name) for p in completed),[]) for name in names]
    check(len(score)==n*len(SIGMAS)*len(SCORE_ARMS) and len(condition)==n*len(SIGMAS)*2,
          "Incomplete DSM comparison")
    check(len(final)==n*len(STARTS)*len(configs)*len(MODELS)
          and len(trace)==n*sum(len(SIGMAS)-start+1 for start in STARTS)*len(configs)*len(MODELS),
          "Incomplete ALD comparison")
    for rows in grouped(score,("object","seed","level")).values():
        check(len({r["shared_start_sha256"] for r in rows})==1, "Unpaired score perturbations")
    for rows in grouped(trace,("object","seed","start_level","stage","level")).values():
        check(len(rows)==len(configs)*len(MODELS) and len({r["initial_sha256"] for r in rows})==1
              and len({r["level_noise_sha256"] for r in rows})==1, "Unpaired ALD initial coordinates or noise")
    for name, rows in zip(names, (score,condition,final,trace)):
        csv_rows(out/name,rows)
    audit_condition_frames(out,record)
    scores = ("dsm","noise_cosine","score_magnitude","scaled_score_magnitude",
              "before_correspondence_mean","after_correspondence_mean","gain_correspondence_mean",
              "before_surface_mean","after_surface_mean","gain_surface_mean")
    cond = ("correct_minus_dsm","correct_minus_noise_cosine","correct_minus_after_surface_mean",
            "correct_minus_after_correspondence_mean")
    ald = ("surface_mean","correspondence_mean","generated_precision","deficit_recall","radius_rms",
           "nearest_median","max_voxel_fraction","mean_step_movement","mean_net_movement",
           "accepted_fraction","geometric_pass_rate","outside_input_box")
    score_by = ("variant","level","sigma")
    cond_by = ("comparator","level","sigma")
    final_by = ("model","sampler","steps","start_sigma")
    level_by = (*final_by,"start_level","stage","level")
    ids = ("object",)
    for name, rows, fields, keys in (("score",score,scores,score_by),("condition",condition,cond,cond_by),
                                    ("local_ald",final,ald,final_by),("trajectory",trace,ald,level_by)):
        csv_rows(out/f"{name}_per_object.csv", reduce(rows,(*ids,*keys),fields))
    score_summary = reduce(score,score_by,scores)
    condition_summary = reduce(condition,cond_by,cond)
    final_summary = reduce(final,final_by,ald)
    initial_summary = reduce([r for r in trace if r["stage"]=="initial"],final_by,ald)
    level_summary = reduce(trace,level_by,ald)
    earlier_path = ROOT/"runs/co3dv2_toybus_e2_failure_analysis/SUMMARY.json"
    earlier = read(earlier_path) if earlier_path.is_file() else {}
    independent_noise = {arm: {"cpu": earlier["h2"][arm][-1], "archived_gpu": earlier["gpu_draw0_final"][arm]}
                         for arm in MODELS} if "h2" in earlier else {}
    folder = out/"figures"
    folder.mkdir(exist_ok=True)
    score_figures(score_summary,condition_summary,folder)
    ald_figures(final_summary,level_summary,out)
    cloud_figure(out,record["objects"][0])
    write_json(out/"SUMMARY.json",dict(run=record,analysis_code=file_record(Path(__file__).resolve()),
               row_counts=dict(zip(names,map(len,(score,condition,final,trace)))),
               shared_rng_verified=True,score=score_summary,condition=condition_summary,
               local_ald_final=final_summary,local_ald_initial=initial_summary,
               paired_ald_vs_stochastic16=analyzes_pair(final,configs),archived_independent_noise=independent_noise))
    print(f"Verified and summarized {n} paired object/seed conditions at {out}",flush=True)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("smoke", "run", "analyze"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--workers", type=int, choices=(1,2), default=1)
    parser.add_argument("--include-64", action="store_true")
    args = parser.parse_args()
    out = args.output.resolve()
    check(out.is_relative_to(OUTPUT), "Use the dedicated local-denoising directory or a child")
    if args.phase=="analyze":
        analyze(out)
        return
    if args.device=="cuda" and (not torch.cuda.is_available() or args.workers!=1):
        parser.error("CUDA inference requires a visible GPU and one worker")
    if args.phase=="smoke":
        out = out / "smoke"
    out.mkdir(parents=True, exist_ok=True)
    run(args, torch.device(args.device), out)


if __name__ == "__main__":
    main()
