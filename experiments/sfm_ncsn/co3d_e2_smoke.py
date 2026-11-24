"""CPU checks for direct E2 generation. No locked reference or GPU is used."""

from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.spatial import cKDTree

from co3d_e2_data import K,N,V,TrainingData, read, checked, encode_input, frame_from_arrays, check
from co3d_e2_eval import batch_condition, diversity, geometry, propose, visualize, select_batch
from final_validation import write_json
from ncsn.conditional_points import ConditionalPointScore, Condition, SIGMAS, noise_loss, generate, langevin_step, score_from_noise


class GaussianScore:
    def encode(self, condition):
        return None

    def predict(self, xyz, sigma, context):
        sigma = sigma[:,None,None]
        return xyz*sigma/(.15**2+sigma.square())


def synthetic_input():
    n = 12
    xyz = torch.tensor([[1.,0.,0.],[-1.,0.,0.]])[:,None,:].expand(-1,n,-1).clone()
    xyz += torch.randn(xyz.shape,generator=torch.Generator().manual_seed(18))*.15
    camera = torch.zeros((2,V,13))
    camera[...,2] = -3
    r = torch.eye(3)[None,None].expand(2,V,3,3).clone()
    t = torch.zeros((2,V,3))
    t[...,2] = 3
    return Condition(xyz,xyz.clamp(-1,1),torch.zeros((2,n,V,7)),torch.zeros((2,n,V),dtype=torch.bool),
                     torch.zeros((2,n,4)),torch.zeros((2,n,3)),torch.zeros((2,n),dtype=torch.bool),
                     torch.ones((2,n),dtype=torch.bool),camera,r,t,torch.ones((2,V,2)),
                     torch.full((2,V,2),.5))


def forward_checks(model, inputs, x, sigma):
    before = model(x,sigma,inputs)
    check(before.shape == x.shape,"Bad model output")
    p = torch.arange(x.shape[1]-1,-1,-1)
    torch.testing.assert_close(model(x[:,p],sigma,inputs),before[:,p],atol=2e-6,rtol=1e-5)
    n = torch.arange(inputs.xyz.shape[1]-1,-1,-1)
    permute = {k:getattr(inputs,k)[:,n] for k in Condition._fields[:8]}
    v = torch.arange(V-1,-1,-1)
    permute.update({k:getattr(inputs,k)[:,v] for k in Condition._fields[8:]})
    permute["observations"] = permute["observations"][:,:,v]
    permute["seen"] = permute["seen"][:,:,v]
    torch.testing.assert_close(model(x,sigma,inputs._replace(**permute)),before,atol=2e-6,rtol=1e-5)
    color = inputs.rgb.detach().clone().requires_grad_()
    camera = inputs.cameras.detach().clone().requires_grad_()
    tracks = inputs.observations.detach().clone().requires_grad_()
    alternative = inputs._replace(rgb=color,cameras=camera,observations=tracks)
    out = model(x,sigma,alternative)
    gradients = torch.autograd.grad(out.square().mean(),(color,camera,tracks,
                        model.generated_edge[0].weight, model.generated_global[0].weight))
    influence = dict(zip(("rgb","camera","track","generated_local","generated_global"),
                         (float(x.abs().max()) for x in gradients),strict=True))
    check(min(influence.values())>0,"Missing conditional or generated interaction gradient")
    check(not torch.equal(before,model(x,sigma,inputs._replace(rgb=inputs.rgb+.5))),
          "Changed condition did not affect output")
    flipped = inputs._replace(rgb=inputs.rgb.masked_fill(~inputs.valid.unsqueeze(-1),993.),
                              xyz=inputs.xyz.masked_fill(~inputs.valid.unsqueeze(-1),771.),
                              observations=inputs.observations.masked_fill(~inputs.seen.unsqueeze(-1),541.))
    torch.testing.assert_close(model(x,sigma,flipped),before,atol=2e-6,rtol=1e-5)
    unconditional = ConditionalPointScore(conditional=False)
    unconditional.load_state_dict(model.state_dict())
    torch.testing.assert_close(unconditional(x,sigma,None),unconditional(x,sigma,alternative),atol=0,rtol=0)
    check(not hasattr(unconditional.encode(alternative),"inputs"),"Unconditional encoded observations")
    unconditional(x,sigma,alternative).square().mean().backward()
    check(all(p.grad is None for p in unconditional.camera.parameters()),"Unconditional updated camera encoder")
    rgb_off = ConditionalPointScore(use_rgb=False)
    rgb_off.load_state_dict(model.state_dict())
    torch.testing.assert_close(rgb_off(x,sigma,inputs),rgb_off(x,sigma,inputs._replace(rgb=inputs.rgb+.5)),atol=0,rtol=0)
    missing = inputs._replace(point_features=inputs.point_features.clone())
    missing.point_features[...,2] = 0
    torch.testing.assert_close(model(x,sigma,missing),model(x,sigma,missing._replace(rgb=inputs.rgb+.5)),atol=0,rtol=0)
    return influence


def synthetic_overfit(model,directory):
    rng = torch.Generator().manual_seed(37)
    inputs = synthetic_input()
    center = inputs.xyz.mean(1)[:,None,:]
    evaluate_cloud = center + torch.randn((2,K,3),generator=rng)*.13
    evaluate_sigma = torch.tensor([.4,.8])
    evaluate_eps = torch.randn(evaluate_cloud.shape,generator=rng)
    start = float(noise_loss(model,evaluate_cloud,evaluate_sigma,evaluate_eps,inputs).detach())
    optimizer = torch.optim.Adam(model.parameters(),lr=.002)
    curve = []
    for step in range(1,321):
        clean = center + torch.randn((2,K,3),generator=rng)*.13
        sigma = torch.tensor(SIGMAS)[torch.randint(len(SIGMAS),(2,),generator=rng)]
        eps = torch.randn(clean.shape,generator=rng)
        optimizer.zero_grad(set_to_none=True)
        loss = noise_loss(model,clean,sigma,eps,inputs)
        loss.backward()
        optimizer.step()
        if step==1 or step%40==0:
            curve.append({"step":step,"dsm":float(loss.detach())})
    end = float(noise_loss(model,evaluate_cloud,evaluate_sigma,evaluate_eps,inputs).detach())
    check(end<start*.70,"Synthetic small-data fit failed to reduce held-out perturbation loss")
    samples,initial,trace = generate(model.eval(),inputs,seed=41,device="cpu",batch=2)
    initial_error = float((initial-center).square().mean().sqrt())
    sample_error = float((samples-center).square().mean().sqrt())
    check(sample_error<initial_error*.60,"Learned ALD did not improve over the initial noise")
    reports = []
    for i in range(2):
        a = samples[i].numpy()
        report = diversity(a,inputs.xyz[i].numpy())
        check(report["distinct"]==K and report["occupied_voxels"]>=32 and report["max_voxel_fraction"]<.20
              and np.std(a,axis=0).min()>.02,"Synthetic sampler collapsed")
        visualize(directory/f"synthetic_{i}.png",inputs.xyz[i].numpy(),evaluate_cloud[i].numpy(),
                  {"initial noise":initial[i].numpy(),"learned ALD":a})
        reports.append(report)
    return {"initial_dsm":start,"final_dsm":end,"train_trace":curve,"ald_trace":trace,
            "initial_rms_to_center":initial_error,"final_rms_to_center":sample_error,"diversity":reports}


def smoke(output):
    from co3d_conditional_generation_e2 import optimize_step, save_state, write_protocol

    directory = output/"cpu_validation"
    directory.mkdir(exist_ok=False)
    write_protocol(output)
    started = perf_counter()
    torch.manual_seed(0)
    manifest = read(output/"data_manifest.json")
    by_split = {s:{r["object"] for r in group} for s,group in manifest["splits"].items()}
    check({s:len(v) for s,v in by_split.items()}=={"train":95,"validation":10,"development":3,"test":8},
          "Fixed split changed")
    check(sum(map(len,by_split.values()))==len(set().union(*by_split.values())),"Object crossing splits")
    check(not any("target" in r for r in manifest["splits"]["test"]),"Locked target was prepared")
    train_data = TrainingData(manifest,"train")
    validation = TrainingData(manifest,"validation")
    check(len(train_data)==95 and len(validation)==10,"Wrong dataset")
    selected = sorted(manifest["splits"]["train"],key=lambda r:r["point_count"])
    # Use only train/validation tensors for CPU tests.
    examples = [train_data[i][0][0] for i in (0,1)]
    cond = batch_condition(examples)
    check(cond.xyz.shape==(2,N,3) and cond.observations.shape==(2,N,V,7)
          and cond.cameras.shape==(2,V,13),"Wrong data loader shape")
    entry = selected[0]
    with np.load(checked(entry["observation"])) as data:
        scene = dict(data)
    np.testing.assert_allclose(frame_from_arrays(scene).world(scene["xyz"]),scene["world"],atol=2e-6,rtol=0)
    check(np.array_equal(scene["seen"].sum(1),np.full(len(scene["xyz"]),2)),"Wrong observed camera mask")
    check(torch.isfinite(cond.rgb).all() and cond.rgb.abs().max()<=1,"RGB range")
    snapshots = (scene["world"].copy(),scene["xyz"].copy())

    rng = torch.Generator().manual_seed(91)
    model = ConditionalPointScore()
    dummy = torch.randn((2,K,3),generator=rng)
    sigma = torch.tensor([.15,.75])
    gradients = forward_checks(model,cond,dummy,sigma)
    eps = torch.randn(dummy.shape,generator=rng)
    hat = model(dummy+sigma[:,None,None]*eps,sigma,cond)
    score = score_from_noise(hat,sigma)
    torch.testing.assert_close((sigma[:,None,None]*score+eps).square().sum(-1).mean(),
                               noise_loss(model,dummy,sigma,eps,cond))
    z = torch.randn(dummy.shape,generator=rng)
    alpha = .10*sigma[:,None,None]**2
    torch.testing.assert_close(langevin_step(dummy,hat,sigma,z),dummy+.5*alpha*score+alpha.sqrt()*z)
    diff = langevin_step(dummy,hat,sigma,z)-langevin_step(dummy,hat,sigma,torch.zeros_like(z))
    torch.testing.assert_close(diff,alpha.sqrt()*z)
    exact, noised, _ = generate(GaussianScore(),None,seed=91,device="cpu")
    check(exact.shape==(1,K,3) and exact.abs().max()<noised.abs().max(),"Analytic ALD failed")

    synthetic = synthetic_overfit(model,directory)
    real = ConditionalPointScore()
    optimizer = torch.optim.Adam(real.parameters(),lr=.001)
    subset = [train_data[i] for i in (0,1,2)]
    learning_rng = torch.Generator().manual_seed(104)
    losses = [optimize_step(real,optimizer,subset,learning_rng,"cpu",2) for _ in range(20)]
    save_state(directory/"cpu_smoke.pth",real,optimizer,learning_rng,20,{"scope":"CPU smoke"},0.)
    checkpoint = torch.load(directory/"cpu_smoke.pth",map_location="cpu",weights_only=True)
    restored = ConditionalPointScore()
    restored.load_state_dict(checkpoint["state"])
    restored_optimizer = torch.optim.Adam(restored.parameters(),lr=.001)
    restored_optimizer.load_state_dict(checkpoint["optimizer"])
    replay_rng = torch.Generator()
    replay_rng.set_state(checkpoint["rng"])
    a = optimize_step(real,optimizer,subset,learning_rng,"cpu",2)
    b = optimize_step(restored,restored_optimizer,subset,replay_rng,"cpu",2)
    check(a==b and all(torch.equal(x,y) for x,y in zip(real.parameters(),restored.parameters(),strict=True)),
          "Checkpoint optimizer/data-noise replay diverged")

    real_cond = batch_condition([encode_input(scene)])
    raw,initial,raw_trace = generate(restored.eval(),real_cond,seed=5,device="cpu")
    repeat,_,_ = generate(restored,real_cond,seed=5,device="cpu")
    torch.testing.assert_close(raw,repeat,rtol=0,atol=0)
    other_seed,_,_ = generate(restored,real_cond,seed=6,device="cpu")
    check(not torch.equal(raw,other_seed),"Independent seeds give the same sample")
    raw_np = raw[0].numpy()
    report = diversity(raw_np,scene["xyz"])
    check(report["distinct"]==K and report["occupied_voxels"]>=32 and report["max_voxel_fraction"]<.20
          and report["radius_rms"]<50,"Real-input sampling failed numerical or coarse collapse checks")
    np.savez_compressed(directory/"real_raw_sample.npz",xyz=raw_np,initial=initial[0].numpy())
    with np.load(checked(entry["target"])) as target:
        ref = target["reference"]
        # Validate all four proposal interfaces on one train object. Checkpoint quality is not evaluated.
        with np.load(checked(selected[1]["target"])) as other:
            source = [ref,other["reference"]]
    models = {"conditional":restored,"unconditional":ConditionalPointScore(conditional=False).eval()}
    # Exercise every proposal source behind the same filter. Shortfall from smoke weights is diagnostic.
    point_sets = {}
    attempts = {}
    for arm in ("random","voxel","unconditional","conditional"):
        placed,_,audit = propose(scene,entry["object"],"anchor",0,arm,models,source,"cpu")
        if arm in ("random","voxel"):
            check(len(placed)==K,f"Train smoke {arm} did not yield 128 points")
        if len(placed)>1:
            check(cKDTree(placed).query(placed,k=2)[0][:,1].min() >= .045-1e-6,"Generated duplicates")
        attempts[arm] = audit
        point_sets[arm] = placed
    # Locked references are not consumed. Check exact geometry expectations with a hand-built fixture.
    fixture_x = np.array([[0.,0.,0.]])
    fixture_r = np.array([[0.,0.,0.],[.30,0.,0.]])
    fixture_g = np.array([[.30,0.,0.]])
    result = geometry(fixture_x,fixture_r,fixture_g)
    check(result["deficit_recall"]==result["generated_precision"]==1 and result["chamfer_l1"]==0,
          "Reference metric fixture failed")
    held = []
    rejected = select_batch(np.array([[np.nan,0,0],[0,0,0],[1.,0,0],[1.,0,0]]),
                            cKDTree(fixture_x),held,lambda p:np.ones(len(p),bool))
    check(rejected["nonfinite"]==rejected["near_sfm"]==rejected["near_generated"]==rejected["accepted"]==1,
          "Common postfilter fixture failed")
    visualize(directory/"real_input_sample.png",scene["xyz"],ref,{**point_sets,"learned raw":raw_np})
    np.testing.assert_array_equal(scene["world"],snapshots[0])
    np.testing.assert_array_equal(scene["xyz"],snapshots[1])
    summary = {"status":"passed","parameters":sum(p.numel() for p in model.parameters()),
               "elapsed_s":perf_counter()-started,"split_objects":{s:len(v) for s,v in by_split.items()},
               "gradient_max":gradients,"synthetic":synthetic,
               "real_train_updates":len(losses),"real_train_loss":losses,"real_sample_diversity":report,
               "real_ald":raw_trace,"baseline_attempts":attempts,"checkpoint_replay":"bitwise",
               "test_geometry_opened":False,"train_object_for_sample":entry["object"]}
    write_json(directory/"validation.json",summary)
    print(f"CPU checks passed: {directory/'validation.json'}",flush=True)
