"""Train B/C/D with wider score supervision and compare to the frozen A run."""

import argparse
import csv
from contextlib import ExitStack
import json
from pathlib import Path
from time import perf_counter
import traceback
from zipfile import ZIP_DEFLATED, ZipFile

import co3d_e2_oracle_score as base
from ncsn.conditional_points import STEPS_PER_LEVEL, langevin_step, score_from_noise
from scipy.spatial import cKDTree
import numpy as np
import torch

OUT = base.OUT / "score_domain"
FROZEN = base.OUT / "frozen_score_diagnostics"
ARMS = ("A", "B", "C", "D")
DEVICE = "cuda"


def frozen_inputs(train_names):
    completion = base.read(FROZEN / "completion.json")
    if completion["status"] != "complete":
        raise ValueError("Frozen diagnostics are incomplete")
    config = base.read(base.checked(completion["files"]["config.json"]))
    checkpoint = base.file_record(base.checkpoint(base.OUT, "oracle_distill", base.STEPS))
    if (config["checkpoints"]["oracle_distill"] != checkpoint
            or config["manifest"] != base.file_record(base.OUT / "manifest.json")
            or config["sigmas"] != list(base.SIGMAS)):
        raise ValueError("Frozen trajectory provenance differs")
    path = base.checked(completion["files"]["ald_trajectories.csv"])
    trajectories = {}
    with path.open() as stream:
        for row in csv.DictReader(stream):
            if row["split"] != "train":
                continue
            if row["object"] not in train_names:
                raise ValueError("Unknown Train object in trajectory file")
            if row["coordinate_source"] != "oracle_distill_ald":
                continue
            key = row["object"], int(row["seed"]), int(row["level"])
            if key in trajectories:
                raise ValueError(f"Duplicate trajectory {key}")
            xyz = torch.tensor(json.loads(row["xyz"]), dtype=torch.float32)
            if xyz.shape != (base.K, 3) or not torch.isfinite(xyz).all():
                raise ValueError(f"Invalid trajectory coordinates {key}")
            trajectories[key] = xyz
    expected = {(n,s,l) for n in train_names for s in config["seeds"] for l in range(-1,len(base.SIGMAS))}
    if set(trajectories) != expected:
        raise ValueError("Train trajectory grid is incomplete")
    # Fit a symmetric cube to each level's coordinate-wise maximum per point.
    # The initial independent noise is included in the first level's domain.
    radius = []
    for level in range(len(base.SIGMAS)):
        stages = (-1, 0) if level == 0 else (level,)
        values = torch.cat([x.abs().amax(-1) for (_,_,j),x in trajectories.items() if j in stages])
        radius.append(float(torch.quantile(values, .99)))
    if not np.isfinite(radius).all() or min(radius) <= 0:
        raise ValueError("Invalid Train-derived uniform bounds")
    return trajectories, radius, config["seeds"], completion["files"]


def restrict_path(coords, pool, tree, sigma):
    # Preserve every point slot and project only out-of-range rows toward
    # their nearest target. A small margin absorbs float32 rounding.
    xyz = coords.numpy()
    before, index = tree.query(xyz)
    far = before > 6 * sigma
    clipped = xyz.copy()
    nearest = pool[index[far]].astype(np.float64)
    clipped[far] = nearest + (xyz[far] - nearest) * ((6 - 1e-4) * sigma / before[far])[:, None]
    after = tree.query(clipped)[0]
    if not np.isfinite(after).all() or np.any(after > 6 * sigma):
        raise ValueError("E path exceeds d/sigma <= 6")
    return torch.from_numpy(clipped), before, after, far


def train(out, arm, dataset, trajectories, radius, seeds, *, coverage_loss=None, image_loss=None):
    torch.manual_seed(base.PROTOCOL["seed"])
    rng = torch.Generator().manual_seed(base.PROTOCOL["data_noise_seed"])
    mix = torch.Generator().manual_seed(base.PROTOCOL["data_noise_seed"])
    model = base.ConditionalPointScore(conditional=True).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=base.LR)
    directory = out / arm
    directory.mkdir()
    trees = {name: cKDTree(pool) for name, _, pool in dataset} if arm == "E" else {}
    with ExitStack() as stack:
        stream = stack.enter_context((directory / "loss.csv").open("w", buffering=1))
        if arm == "E":
            audit_stream = stack.enter_context((directory / "restriction.csv").open("w", buffering=1))
            audit = csv.writer(audit_stream)
            audit.writerow(("step", "object", "path_seed", "sigma", "changed_points",
                            "distance_before_mean", "distance_after_mean",
                            "d_over_sigma_before_max", "d_over_sigma_after_max",
                            "oracle_target_norm_before_mean", "oracle_target_norm_after_mean"))
        writer = csv.writer(stream)
        writer.writerow(("split", "arm", "step", "loss", "mixed_sets", "noisy_sets"))
        components = None
        if coverage_loss is not None or image_loss is not None:
            components = csv.writer(stack.enter_context((directory / "coverage_loss.csv").open("w", buffering=1)))
            header = ("step", "dsm", "weighted_coverage", "total")
            components.writerow(header if image_loss is None else (*header, "weighted_image_coverage"))
        for step in range(1,base.STEPS+1):
            batch = [dataset[i] for i in torch.randint(len(dataset),(base.BATCH,),generator=rng).tolist()]
            pools = [p for _,_,p in batch]
            clean, eps = map(torch.stack, zip(*(base.noisy_sample(p,rng,DEVICE) for p in pools)))
            indices = torch.randint(len(base.SIGMAS),(base.BATCH,),generator=rng).tolist()
            levels = [base.SIGMAS[i] for i in indices]
            sigma = clean.new_tensor(levels)
            noisy = clean+sigma[:,None,None]*eps
            y = noisy.clone()
            selected = torch.randperm(base.BATCH,generator=mix)[:base.BATCH//2].tolist()
            selected_set = set(selected)
            other = []
            for i in selected:
                if arm in ("C", "E"):
                    seed = seeds[int(torch.randint(len(seeds),(1,),generator=mix))]
                    original = trajectories[batch[i][0],seed,indices[i]]
                    if arm == "E":
                        name = batch[i][0]
                        width = levels[i]
                        restricted, before, after, far = restrict_path(original, pools[i], trees[name], width)
                        coords = restricted.to(DEVICE)
                        if step <= 10:
                            np.testing.assert_array_equal(restricted.numpy()[~far], original.numpy()[~far])
                        with torch.no_grad():
                            labels = base.oracle_noise(torch.stack((original.to(DEVICE), coords)),
                                                       [width, width], [pools[i], pools[i]])
                            norms = labels.norm(dim=-1).mean(dim=-1).tolist()
                            if not np.isfinite(norms).all():
                                raise ValueError(f"E step {step}: nonfinite Oracle label norm")
                        audit.writerow((step, name, seed, width, int(far.sum()), before.mean(), after.mean(),
                                        before.max()/width, after.max()/width, *norms))
                    else:
                        coords = original.to(DEVICE)
                else:
                    bound = max(radius) if arm == "B" else radius[indices[i]]
                    coords = (2*torch.rand((base.K,3),generator=mix)-1).to(DEVICE)*bound
                y[i] = coords
                other.append(coords)
            target = base.oracle_noise(y, levels, pools)
            condition = base.batch_condition([item for _,item,_ in batch],DEVICE)
            optimizer.zero_grad(set_to_none=True)
            pred = model(y,sigma,condition)
            if step <= 10:
                retained = [i for i in range(base.BATCH) if i not in selected_set]
                if (y.shape != target.shape or y.shape != pred.shape
                        or y.shape != (base.BATCH,base.K,3)
                        or not all(torch.isfinite(a).all() for a in (y,target,pred))
                        or not torch.equal(y[retained],noisy[retained])
                        or not torch.equal(y[selected],torch.stack(other))
                        or not torch.any(target != 0) or torch.equal(y[selected],noisy[selected])):
                    raise ValueError(f"{arm} step {step}: invalid shape, mixture or Oracle target")
                if arm not in ("C", "E"):
                    for i in selected:
                        bound = max(radius) if arm == "B" else radius[indices[i]]
                        if float(y[i].abs().max()) > bound + 1e-5:
                            raise ValueError(f"{arm} step {step}: coordinate outside configured domain")
                # Same target routine as A, checked separately for one row.
                width = levels[0]
                reference = -width*base.oracle_score(y[0],width,torch.as_tensor(pools[0],device=DEVICE))
                torch.testing.assert_close(target[0],reference)
            loss = (pred-target).square().sum(-1).mean()
            dsm = loss
            auxiliary = coverage_loss(y, pred, levels, pools) if coverage_loss is not None else loss.new_zeros(())
            image = image_loss(y, pred, levels, condition, [row[0] for row in batch]) if image_loss is not None else None
            if coverage_loss is not None:
                loss = loss + auxiliary
            if image is not None:
                loss = loss + image
            if not torch.isfinite(loss):
                raise ValueError(f"{arm} step {step}: nonfinite loss")
            loss.backward()
            if step <= 10:
                grads = [p.grad for p in model.parameters() if p.grad is not None]
                if not grads or not all(torch.isfinite(g).all() for g in grads) or not any(torch.any(g!=0) for g in grads):
                    raise ValueError(f"{arm} step {step}: invalid gradient")
            optimizer.step()
            value = float(loss.detach())
            writer.writerow(("train",arm,step,value,len(selected),base.BATCH-len(selected)))
            if components is not None:
                row = (step, float(dsm.detach()), float(auxiliary.detach()), value)
                components.writerow(row if image is None else (*row, float(image.detach())))
            if step <= 10 or step % 100 == 0:
                print(f"{arm} {step}/{base.STEPS} loss={value:.6f}",flush=True)
            if step % base.INTERVAL == 0 or step == base.STEPS:
                torch.save({"model":model.state_dict(),"step":step,"arm":arm},
                           directory / f"step_{step}.pth")


@torch.inference_mode()
def evaluate(out,datasets,a_paths, *, arms=ARMS):
    models = {}
    for arm in arms:
        path = (base.checkpoint(base.OUT,"oracle_distill",base.STEPS) if arm=="A"
                else out/arm/f"step_{base.STEPS}.pth")
        ckpt = torch.load(path,map_location=DEVICE,weights_only=True)
        if ckpt["step"] != base.STEPS or ckpt["arm"] != ("oracle_distill" if arm=="A" else arm):
            raise ValueError(f"Invalid checkpoint {path}")
        model = base.ConditionalPointScore(conditional=True).to(DEVICE).eval()
        model.load_state_dict(ckpt["model"])
        models[arm] = model
    scores, paths, geometry = [], [], []
    seeds = base.PROTOCOL["evaluation_seeds"]
    for split,dataset in datasets.items():
        for name,item,pool in dataset:
            condition = base.batch_condition([item],DEVICE)
            context = {k:m.encode(condition) for k,m in models.items()}
            means = torch.from_numpy(pool).to(DEVICE)
            tree = cKDTree(pool)
            def distance(x):
                return float(tree.query(x[0].cpu().numpy())[0].mean())
            for seed in seeds:
                rng = torch.Generator().manual_seed(seed)
                probe = torch.Generator().manual_seed(seed)
                initial = torch.randn((1,base.K,3),generator=rng)*base.SIGMAS[0]
                if "A" in arms:
                    torch.testing.assert_close(initial[0],a_paths[name,seed,-1],rtol=0,atol=0)
                initial = initial.to(DEVICE)
                points = {arm:initial.clone() for arm in arms if arm != "A"}
                for level,width in enumerate(base.SIGMAS):
                    sigma = initial.new_full((1,),width)
                    clean,eps = base.noisy_sample(pool,probe,DEVICE)
                    noisy = (clean+width*eps)[None]
                    for _ in range(STEPS_PER_LEVEL):
                        z = torch.randn(initial.shape,generator=rng).to(DEVICE)
                        for arm in (a for a in arms if a != "A"):
                            m = models[arm]
                            x = points[arm]
                            points[arm] = langevin_step(x,m.predict(x,sigma,context[arm]),sigma,z)
                    if "A" in arms:
                        points["A"] = a_paths[name,seed,level][None].to(DEVICE)
                    common = dict(split=split,object=name,seed=seed,level=level,sigma=width)
                    for arm,x in points.items():
                        if not torch.isfinite(x).all():
                            raise ValueError(f"Nonfinite ALD: {split}/{name}/{arm}/{level}")
                        paths.append(dict(common,arm=arm,target_distance=distance(x)))
                    for source,x in {"noisy_target":noisy,**points}.items():
                        truth = base.oracle_score(x,width,means)
                        truth_norm = truth.norm(dim=-1).mean()
                        for arm,m in models.items():
                            score = score_from_noise(m.predict(x,sigma,context[arm]),sigma)
                            norm = score.norm(dim=-1).mean()
                            scores.append(dict(common,arm=arm,coordinate_source=source,
                                               score_mse=float((score-truth).square().mean()),
                                               cosine_similarity=float(torch.nn.functional.cosine_similarity(score,truth,dim=-1).mean()),
                                               score_norm=float(norm),oracle_score_norm=float(truth_norm),
                                               norm_ratio=float(norm/truth_norm.clamp_min(1e-12))))
                for arm,x in points.items():
                    geometry.append(dict(split=split,object=name,seed=seed,arm=arm,
                                         **base.metrics(x[0].cpu().numpy(),pool)))
            print(f"Evaluation {split}/{name} complete",flush=True)
    for filename,rows in (("score_diagnostics.csv",scores),("ald_trajectories.csv",paths),("geometry.csv",geometry)):
        base.csv_rows(out/filename,rows)


def bundle(out):
    with ZipFile(out/"analysis_bundle.zip","w",compression=ZIP_DEFLATED) as archive:
        for name in ("geometry.csv","score_diagnostics.csv","ald_trajectories.csv",
                     "loss.csv","config.json","completion.json","failure.log","run.log"):
            path = out/name
            if path.is_file():
                archive.write(path,name)
        for name in ("geometry.csv","score_summary.csv","completion.json","oracle_distill/loss.csv"):
            path = base.OUT/name
            if path.is_file():
                archive.write(path,"baseline_original/"+name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=OUT)
    args = parser.parse_args()
    out = args.output.resolve()
    if not torch.cuda.is_available():
        parser.error("Run in the user CUDA terminal")
    out.mkdir(parents=True,exist_ok=True)
    if (out/"completion.json").exists() or any((out/k).exists() for k in ("B","C","D")):
        parser.error("Existing run data found. Use a fresh --output.")
    torch.set_num_threads(1)
    started = perf_counter()
    runs = {"A":{"status":"reused"}}
    stage = "prepare"
    try:
        train_data = base.datasets(base.OUT,"train")
        if len(train_data) != 95:
            raise ValueError("Expected fixed 95 Train objects")
        trajectories,radius,seeds,files = frozen_inputs({n for n,_,_ in train_data})
        base.write_json(out/"config.json",{
            "protocol":base.PROTOCOL,"manifest":base.file_record(base.OUT/"manifest.json"),
            "runner":base.file_record(Path(__file__).resolve()),"frozen_inputs":files,
            "A":base.file_record(base.checkpoint(base.OUT,"oracle_distill",base.STEPS)),
            "B":{"mixture":[.5,.5],"uniform_cube_half_extent":max(radius)},
            "C":{"mixture":[.5,.5],"source":"frozen A ALD Train-only level-end sets","seeds":seeds},
            "D":{"mixture":[.5,.5],"uniform_cube_half_extent_by_sigma":dict(zip(map(str,base.SIGMAS),radius))},
            "domain_rule":"Train frozen A level-end per-point L-infinity radius p99; include independent x0 at first level; B takes maximum across levels",
            "loss_target":"negative sigma times pointwise analytic Oracle score",
            "evaluation_checkpoint_step":base.STEPS,
            "evaluation_rng":"CPU seed replay paired with frozen A paths; B/C/D model and ALD on CUDA","e3_gate":"existing protocol retained; not evaluated"})
        for arm in ("B","C","D"):
            stage = arm
            start = perf_counter()
            runs[arm] = {"status":"running"}
            train(out,arm,train_data,trajectories,radius,seeds)
            runs[arm] = {"status":"complete","seconds":perf_counter()-start}
        stage = "evaluation"
        val = base.datasets(base.OUT,"validation")
        if len(val)!=10:
            raise ValueError("Expected fixed 10 Validation objects")
        val_names = {name for name,_,_ in val}
        eval_paths = dict(trajectories)
        with base.checked(files["ald_trajectories.csv"]).open() as stream:
            for row in csv.DictReader(stream):
                if (row["split"]=="validation" and row["object"] in val_names
                        and row["coordinate_source"]=="oracle_distill_ald"):
                    key = row["object"],int(row["seed"]),int(row["level"])
                    eval_paths[key] = torch.tensor(json.loads(row["xyz"]),dtype=torch.float32)
        evaluate(out,{"train":train_data,"validation":val},eval_paths)
        status = "complete"
    except BaseException:
        status = "failed"
        if stage in runs:
            runs[stage]["status"] = "failed"
        (out/"failure.log").write_text(traceback.format_exc())
        raise
    finally:
        loss_rows = []
        for arm in ARMS:
            path = (base.OUT/"oracle_distill/loss.csv" if arm=="A" else out/arm/"loss.csv")
            if path.exists():
                with path.open() as stream:
                    loss_rows.extend(dict(row,split="train",arm=arm) for row in csv.DictReader(stream))
        if loss_rows:
            base.csv_rows(out/"loss.csv",loss_rows)
        base.write_json(out/"completion.json",dict(status=status,stage=stage,
                                                  seconds=perf_counter()-started,arms=runs))
        bundle(out)


if __name__ == "__main__":
    main()
