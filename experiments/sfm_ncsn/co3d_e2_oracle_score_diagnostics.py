"""Export same-coordinate score diagnostics from frozen Toybus E2 checkpoints."""
import csv
import json
from pathlib import Path

import co3d_e2_oracle_score as base
from ncsn.conditional_points import SIGMAS, STEPS_PER_LEVEL, STEP_FACTOR, langevin_step, score_from_noise
from scipy.spatial import cKDTree
import numpy as np
import torch

OUT = base.OUT / "frozen_score_diagnostics"
SOURCES = ("noisy_target", "dsm_ald", "oracle_distill_ald", "analytic_oracle_ald")


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    models = {}
    paths = {arm: base.checkpoint(base.OUT, arm, 6000) for arm in base.ARMS}
    manifest = base.file_record(base.OUT / "manifest.json")
    for arm, path in paths.items():
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["manifest"] != manifest or state["arm"] != arm or state["step"] != 6000:
            raise ValueError(f"Checkpoint provenance mismatch: {path}")
        models[arm] = base.ConditionalPointScore(conditional=True).eval()
        models[arm].load_state_dict(state["model"])
    seeds = base.PROTOCOL["evaluation_seeds"]
    OUT.mkdir(exist_ok=False)
    base.write_json(OUT / "config.json", dict(
        manifest=manifest, checkpoints={k: base.file_record(v) for k,v in paths.items()},
        seeds=seeds, sigmas=list(SIGMAS), steps_per_level=STEPS_PER_LEVEL, step_factor=STEP_FACTOR,
        device="cpu", point_count=base.K, coordinate_frame="existing E2 canonical",
        ald_coordinate_stage="level end; initial separately recorded", cpu_rng_replay=True,
        target_distance="mean nearest-neighbor distance to deficit target pool",
        mse="mean squared score error per XYZ component",
        norm_ratio="mean predicted L2 norm / mean oracle L2 norm"))
    common = ["split","object","seed","level","sigma","coordinate_source","target_distance"]
    def writer(stream, fields):
        w = csv.DictWriter(stream, fields)
        w.writeheader()
        return w
    nscore = ntrace = 0
    with (OUT/"score_diagnostics.csv").open("w") as score_file, (OUT/"ald_trajectories.csv").open("w") as trace_file:
        scores = writer(score_file, common+["model","cosine_similarity","score_norm","oracle_score_norm","norm_ratio","score_mse"])
        traces = writer(trace_file, common+["xyz"])
        for split in ("train","validation"):
            for name, item, pool in base.datasets(base.OUT, split):
                cond = base.batch_condition([item]*len(seeds))
                contexts = {k:m.encode(cond) for k,m in models.items()}
                target = torch.from_numpy(pool)
                tree = cKDTree(pool)
                rngs = [torch.Generator().manual_seed(s) for s in seeds]
                probes = [torch.Generator().manual_seed(s) for s in seeds]
                x0 = torch.stack([torch.randn((base.K,3),generator=r) for r in rngs])*SIGMAS[0]
                paths = {key:x0.clone() for key in SOURCES[1:]}
                def record(key, x, level, sigma):
                    nonlocal nscore,ntrace
                    xyz = x.numpy()
                    ds = tree.query(xyz.reshape(-1,3))[0].reshape(len(seeds),-1).mean(1)
                    rows = [dict(zip(common,(split,name,seed,level,sigma,key,float(d))))
                            for seed,d in zip(seeds,ds,strict=True)]
                    for row, points in zip(rows,xyz,strict=True):
                        traces.writerow(dict(row,xyz=json.dumps(points.tolist(),separators=(",",":"))))
                        ntrace += 1
                    if level < 0:
                        return
                    truth = base.oracle_score(x,sigma,target)
                    width = x.new_full((len(seeds),),sigma)
                    oracle_norm = truth.norm(dim=-1).mean(1)
                    predictions = {k:score_from_noise(m.predict(x,width,contexts[k]),width)
                                   for k,m in models.items()}
                    predictions["analytic_oracle"] = truth
                    for model, pred in predictions.items():
                        cn = torch.nn.functional.cosine_similarity(pred,truth,dim=-1).mean(1)
                        sn = pred.norm(dim=-1).mean(1)
                        mse = (pred-truth).square().mean((1,2))
                        for i,row in enumerate(rows):
                            ratio = sn[i]/oracle_norm[i]
                            values = [float(t) for t in (cn[i],sn[i],oracle_norm[i],ratio,mse[i])]
                            if not np.isfinite(values).all():
                                raise ValueError(f"Nonfinite score: {name}/{key}/{level}/{model}")
                            scores.writerow(dict(row,model=model,**dict(zip(
                                ("cosine_similarity","score_norm","oracle_score_norm","norm_ratio","score_mse"),values))))
                            nscore += 1
                for key in paths:
                    record(key,x0,-1,SIGMAS[0])
                for level,sigma in enumerate(SIGMAS):
                    width = x0.new_full((len(seeds),),sigma)
                    clean,eps = map(torch.stack,zip(*(base.noisy_sample(pool,r,"cpu") for r in probes)))
                    record("noisy_target",clean+sigma*eps,level,sigma)
                    for _ in range(STEPS_PER_LEVEL):
                        z = torch.stack([torch.randn((base.K,3),generator=r) for r in rngs])
                        for key,x in paths.items():
                            arm = key.removesuffix("_ald")
                            noise = (-sigma*base.oracle_score(x,sigma,target) if arm=="analytic_oracle"
                                     else models[arm].predict(x,width,contexts[arm]))
                            paths[key] = langevin_step(x,noise,width,z)
                    for key,x in paths.items():
                        record(key,x,level,sigma)
                score_file.flush()
                trace_file.flush()
                print(split,name,ntrace,nscore,flush=True)
    expected = 105*len(seeds)
    assert ntrace == expected*(len(SIGMAS)*4+3) and nscore == expected*len(SIGMAS)*4*3
    base.write_json(OUT/"completion.json",dict(status="complete",score_rows=nscore,trajectory_rows=ntrace,
                                              files={k:base.file_record(OUT/k) for k in
                                                     ("score_diagnostics.csv","ald_trajectories.csv","config.json")}))

if __name__ == "__main__":
    main()
