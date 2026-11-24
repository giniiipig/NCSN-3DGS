"""Train and evaluate direct Toybus point generation with fixed E2 controls."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter
import json

from co3d_toybus import ROOT, configure_local_dependencies

configure_local_dependencies()

import numpy as np
import torch

from co3d_e2_data import DEFAULT, K, N, V, DEFICIT, NOVELTY, THRESHOLD, TrainingData, checked, check, prepare, read
from co3d_e2_eval import batch_condition, evaluate, SEEDS, DRAWS
from final_validation import file_record, write_json
from ncsn.conditional_points import ConditionalPointScore, SIGMAS, STEPS_PER_LEVEL, STEP_FACTOR, generate, noise_loss

STEPS, BATCH, LR = 6000,8,.001
INTERVAL = 1200
PROTOCOL = {"steps":STEPS,"batch":BATCH,"lr":LR,"optimizer":"Adam",
            "seed":0,"data_noise_seed":3,"schema_version":1,"sigmas":list(SIGMAS),
            "ald_steps":STEPS_PER_LEVEL,"ald_step_factor":STEP_FACTOR,
            "K":K,"N":N,"V":V,"novelty":NOVELTY,"deficit":DEFICIT,"threshold":THRESHOLD,
            "evaluation_seeds":list(SEEDS),"proposal_draws":DRAWS,
            "e3_gate":{"min_deficit_recall_gain":.02,"min_precision_gain":-.02,"min_object_wins":6,
                       "require_beyond_best_object":True,"require_complete_budget":True}}


def write_protocol(output):
    path = output/"protocol.json"
    if path.exists():
        check(read(path)==PROTOCOL,"Locked E2 protocol differs")
    else:
        write_json(path,PROTOCOL)
    return file_record(path)


def source_identity(output):
    files = [Path(__file__),Path(__file__).with_name("co3d_e2_data.py"),
             Path(__file__).with_name("co3d_e2_eval.py"),ROOT/"ncsn/conditional_points.py"]
    return {"data":file_record(output/"data_manifest.json"),"protocol":write_protocol(output),
            "model_and_pipeline":[file_record(p.resolve()) for p in files]}


def sample_batch(dataset,rng,count):
    selected = torch.randint(len(dataset),(count,),generator=rng).tolist()
    conditions, points = [], []
    for idx in selected:
        layouts = dataset[idx]
        select = int(torch.randint(len(layouts),(1,),generator=rng).item())
        item,pool = layouts[select]
        order = torch.randperm(len(pool),generator=rng)[:K].numpy()
        conditions.append(item)
        points.append(pool[order])
    return conditions,torch.from_numpy(np.stack(points))


def optimize_step(model,optimizer,dataset,rng,device,batch_size):
    cond,clean = sample_batch(dataset,rng,batch_size)
    sigma = torch.tensor(SIGMAS)[torch.randint(len(SIGMAS),(batch_size,),generator=rng)].to(device)
    eps = torch.randn(clean.shape,generator=rng).to(device)
    inputs = batch_condition(cond,device) if model.conditional else None
    optimizer.zero_grad(set_to_none=True)
    loss = noise_loss(model,clean.to(device),sigma,eps,inputs)
    check(torch.isfinite(loss).item(),"Nonfinite DSM loss")
    loss.backward()
    optimizer.step()
    return float(loss.detach())


@torch.inference_mode()
def validate_dsm(model,dataset,device):
    rng = torch.Generator().manual_seed(17)
    result = []
    for level in SIGMAS:
        values,zero = [], []
        for layouts in dataset:
            item, pool = layouts[0]
            rows = torch.randperm(len(pool),generator=rng)[:K].numpy()
            clean = torch.from_numpy(pool[rows])[None]
            eps = torch.randn(clean.shape,generator=rng)
            cond = batch_condition([item],device) if model.conditional else None
            loss = float(noise_loss(model,clean.to(device),torch.tensor([level],device=device),eps.to(device),cond))
            check(np.isfinite(loss),"Nonfinite validation DSM")
            values.append(loss)
            zero.append(float(eps.square().sum(-1).mean()))
        result.append({"sigma":level,"dsm":float(np.mean(values)),"zero_predictor":float(np.mean(zero))})
    return result


def save_state(path,model,optimizer,rng,step,identity,elapsed):
    tmp = path.with_suffix(".tmp")
    torch.save({"state":model.state_dict(),"optimizer":optimizer.state_dict(),"rng":rng.get_state(),
                "step":step,"identity":identity,"elapsed":elapsed},tmp)
    tmp.replace(path)


def train(output,arm,device,*,resume=False,smoke=False):
    manifest = read(output/"data_manifest.json")
    identity = {**source_identity(output),"arm":arm,"smoke":smoke,"torch":str(torch.__version__),
                "device":torch.cuda.get_device_name(device) if device.type=="cuda" else "CPU"}
    train_data = TrainingData(manifest,"train")
    validation = TrainingData(manifest,"validation")
    path = output/("gpu_smoke" if smoke else "training")/arm
    path.mkdir(parents=True,exist_ok=resume)
    check(not (path/"complete.json").exists(),f"Training already completed: {path}")
    torch.manual_seed(PROTOCOL["seed"])
    model = ConditionalPointScore(conditional=(arm=="conditional")).to(device)
    optimizer = torch.optim.Adam(model.parameters(),lr=LR)
    rng = torch.Generator().manual_seed(PROTOCOL["data_noise_seed"])
    last,old_elapsed = 0,0.
    if resume:
        states = sorted(path.glob("step_*.pth"),key=lambda p:int(p.stem.split("_")[1]))
        check(bool(states),"No checkpoint is available to resume")
        state = torch.load(states[-1],map_location="cpu",weights_only=True)
        check(state["identity"]==identity,"Model/data/protocol or device differs from saved run")
        model.load_state_dict(state["state"])
        optimizer.load_state_dict(state["optimizer"])
        rng.set_state(state["rng"])
        last,old_elapsed = state["step"],state["elapsed"]
    write_json(path/"identity.json",identity)
    if not resume:
        save_state(path/"step_0.pth",model,optimizer,rng,0,identity,0.)
    if device.type=="cuda":
        torch.cuda.reset_peak_memory_stats(device)
    end = 20 if smoke else STEPS
    check(last<=end,"Saved checkpoint is beyond the configured endpoint")
    started = perf_counter()
    times = []
    finished = last
    with (path/"progress.jsonl").open("a",buffering=1) as stream:
        if resume:
            stream.write(json.dumps({"event":"resume","checkpoint_step":last})+"\n")
        try:
            for step in range(last+1,end+1):
                value = optimize_step(model,optimizer,train_data,rng,device,BATCH)
                finished = step
                times.append(value)
                if step==last+1 or step%100==0 or step==end:
                    row = {"step":step,"mean_dsm":sum(times)/len(times),
                           "elapsed_s":old_elapsed+perf_counter()-started}
                    stream.write(json.dumps(row)+"\n")
                    print(arm,row,flush=True)
                    times.clear()
                if step%INTERVAL==0 or step==end:
                    save_state(path/f"step_{step}.pth",model,optimizer,rng,step,identity,
                               old_elapsed+perf_counter()-started)
        except KeyboardInterrupt:
            # The first interrupt can arrive inside an optimizer update. Keep the last atomic boundary.
            print(f"Interrupted after last observed update {finished}; resume from the latest saved interval.",flush=True)
            raise
    checkpoint = path/f"step_{end}.pth"
    result = {"identity":identity,"checkpoint":file_record(checkpoint),
              "training_elapsed_s":old_elapsed+perf_counter()-started,
              "parameters":sum(p.numel() for p in model.parameters()),
              "train_objects":len(train_data),"validation_objects":len(validation),
              "peak_allocated_bytes":torch.cuda.max_memory_allocated(device) if device.type=="cuda" else None,
              "peak_reserved_bytes":torch.cuda.max_memory_reserved(device) if device.type=="cuda" else None}
    model.eval()
    if smoke:
        inputs = batch_condition([train_data[0][0][0]],device) if model.conditional else None
        xyz,x0,trace = generate(model,inputs,seed=0,device=device)
        np.savez_compressed(path/"raw_sampling.npz",initial=x0.cpu().numpy(),xyz=xyz.cpu().numpy())
        result["ald"] = trace
    else:
        result["validation_dsm"] = validate_dsm(model,validation,device)
    write_json(path/"complete.json",result)
    print(f"Complete: {path/'complete.json'}",flush=True)


def load_models(output,device):
    models, records = {}, {}
    current = source_identity(output)
    for arm in ("unconditional","conditional"):
        completed = read(output/"training"/arm/"complete.json")
        identity = completed["identity"]
        check(identity["arm"]==arm and not identity["smoke"] and all(identity[k]==v for k,v in current.items()),
              "Completed checkpoint protocol differs")
        checkpoint = checked(completed["checkpoint"])
        state = torch.load(checkpoint,map_location="cpu",weights_only=True)
        check(state["step"]==STEPS and state["identity"]==identity,"Checkpoint is not fixed endpoint")
        check(all(np.isfinite(v["dsm"]) for v in completed["validation_dsm"]),"Nonfinite fixed-endpoint DSM audit")
        model = ConditionalPointScore(conditional=(arm=="conditional")).to(device)
        model.load_state_dict(state["state"])
        models[arm] = model.eval()
        records[arm] = completed["checkpoint"]
    return models,records


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("prepare","cpu-check","gpu-smoke","train","evaluate"))
    parser.add_argument("--output",type=Path,default=DEFAULT)
    parser.add_argument("--arm",choices=("unconditional","conditional"))
    parser.add_argument("--split",choices=("validation","development","test"),default="validation")
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    parser.add_argument("--resume",action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    check(output.is_relative_to(ROOT/"runs") and output!=ROOT/"runs","Use an experiment directory under runs")
    torch.set_num_threads(1)
    if args.phase=="prepare":
        prepare(output)
        write_protocol(output)
        return
    if args.phase=="cpu-check":
        from co3d_e2_smoke import smoke
        smoke(output)
        return
    if args.phase=="evaluate" and args.split=="test":
        check((output/"evaluation_validation/summary.json").is_file(),"Complete validation before opening test")
    device = torch.device(args.device)
    if device.type=="cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this terminal")
    if args.phase in ("train","gpu-smoke"):
        check(device.type=="cuda","Use cpu-check for CPU validation")
        if args.phase=="train" and args.arm is None:
            parser.error("train requires --arm")
        train(output,args.arm or "conditional",device,resume=args.resume,smoke=args.phase=="gpu-smoke")
    else:
        models,records = load_models(output,device)
        if args.split=="test":
            frozen = read(output/"evaluation_validation/frozen_proposals.json")
            check(frozen["models"]==records,"Test endpoints differ from evaluated validation models")
        print(evaluate(output,read(output/"data_manifest.json"),models,device,args.split,records),flush=True)


if __name__=="__main__":
    main()
