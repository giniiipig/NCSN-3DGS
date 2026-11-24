"""Set-equivariant XYZ noise prediction and stochastic direct generation."""

from typing import NamedTuple

import torch
from torch import nn

SIGMAS = tuple(6.0*(.02/6.0)**(i/11) for i in range(12))
STEPS_PER_LEVEL = 16
STEP_FACTOR = .10


def mlp(inputs, hidden, output):
    return nn.Sequential(nn.Linear(inputs,hidden), nn.SiLU(), nn.Linear(hidden,output))


class Condition(NamedTuple):
    xyz: torch.Tensor
    rgb: torch.Tensor
    observations: torch.Tensor
    seen: torch.Tensor
    point_features: torch.Tensor
    ray_mean: torch.Tensor
    ray_valid: torch.Tensor
    valid: torch.Tensor
    cameras: torch.Tensor
    camera_R: torch.Tensor
    camera_T: torch.Tensor
    focal: torch.Tensor
    principal: torch.Tensor


class EncodedCondition(NamedTuple):
    inputs: Condition
    camera_embedding: torch.Tensor
    point_embedding: torch.Tensor
    global_embedding: torch.Tensor


def masked_mean(x, valid, dim):
    return x.masked_fill(~valid.unsqueeze(-1), 0).sum(dim) / valid.sum(dim).unsqueeze(-1).clamp_min(1)


def masked_max(x, valid, dim):
    value = x.masked_fill(~valid.unsqueeze(-1), -torch.inf).amax(dim)
    return torch.where(valid.any(dim).unsqueeze(-1), value, 0)


def gather_rows(x, ids):
    batch = torch.arange(x.size(0),device=x.device)[:,None,None]
    return x[batch,ids]


def neighbors(query, source, valid, count, *, omit_self=False):
    """Resolve distance ties by geometry, and leave invalid neighbors masked."""
    with torch.no_grad():
        xyz = source.detach()
        order = torch.arange(xyz.size(1),device=xyz.device).expand(xyz.size(0),-1)
        for axis in (2,1,0):
            keys = xyz[:,:,axis].gather(1,order)
            order = order.gather(1,keys.argsort(dim=1,stable=True))
        sorted_source = xyz.gather(1,order.unsqueeze(-1).expand(-1,-1,3))
        distance = torch.cdist(query.detach(),sorted_source,compute_mode="donot_use_mm_for_euclid_dist")
        distance.masked_fill_(~valid.gather(1,order).unsqueeze(1), torch.inf)
        if omit_self:
            query_ids = torch.arange(query.size(1),device=query.device)[None,:,None]
            distance.masked_fill_(query_ids == order[:,None,:], torch.inf)
        idx = distance.argsort(dim=-1,stable=True)[...,:count]
        ids = order[:,None,:].expand(-1,query.size(1),-1).gather(-1,idx)
        return ids,distance.gather(-1,idx).isfinite()


class ConditionalPointScore(nn.Module):
    def __init__(self, *, conditional=True, use_rgb=True):
        super().__init__()
        self.conditional = conditional
        self.use_rgb = use_rgb
        self.camera = mlp(13,32,32)
        self.observation = mlp(39,32,32)
        self.point = mlp(42,64,64)
        self.global_condition = mlp(160,64,64)
        self.noise = mlp(9,32,32)
        self.query = mlp(35,64,64)
        self.sparse_edge = mlp(73,64,64)
        self.query_camera = mlp(37,32,32)
        self.fusion = mlp(256,64,64)
        self.generated_edge = mlp(68,64,64)
        self.generated_global = mlp(128,64,64)
        self.head = mlp(128,64,3)
        self.register_buffer("frequencies",torch.tensor([1.,2.,4.,8.]))

    def encode(self, inputs):
        if not self.conditional:
            return None
        if inputs is None:
            raise ValueError("Conditional inference requires input observations")
        valid = inputs.valid
        seen = inputs.seen & valid.unsqueeze(-1)
        cameras = self.camera(inputs.cameras)
        obs = inputs.observations.masked_fill(~seen.unsqueeze(-1),0)
        camera_context = cameras[:,None,:,:].expand(-1,obs.size(1),-1,-1)
        observed = masked_mean(self.observation(torch.cat((obs,camera_context),dim=-1)),seen,2)
        features = inputs.point_features.masked_fill(~valid.unsqueeze(-1),0)
        rgb_valid = valid & (features[...,2]>0)
        color = inputs.rgb.masked_fill(~rgb_valid.unsqueeze(-1),0)
        if not self.use_rgb:
            color = torch.zeros_like(color)
            no_color = torch.zeros_like(features[...,2:3])
            features = torch.cat((features[...,:2],no_color,features[...,3:]),dim=-1)
        clean_xyz = inputs.xyz.masked_fill(~valid.unsqueeze(-1),0)
        inputs = inputs._replace(xyz=clean_xyz,
            ray_mean=inputs.ray_mean.masked_fill(~valid.unsqueeze(-1),0),ray_valid=inputs.ray_valid & valid)
        points = self.point(torch.cat((clean_xyz,color,observed,features),dim=-1))
        pooled = torch.cat((masked_mean(points,valid,1),masked_max(points,valid,1),cameras.mean(1)),dim=-1)
        return EncodedCondition(inputs,cameras,points,self.global_condition(pooled))

    def sparse_features(self, xyz, context):
        c = context.inputs
        ids, valid = neighbors(xyz,c.xyz,c.valid,8)
        delta = xyz.unsqueeze(2)-gather_rows(c.xyz,ids)
        distance = torch.linalg.vector_norm(delta,dim=-1,keepdim=True)
        ray = gather_rows(c.ray_mean,ids)
        ray_valid = gather_rows(c.ray_valid,ids).unsqueeze(-1)
        dot = (delta * ray).sum(-1,keepdim=True)/distance.clamp_min(1e-6)
        edge = torch.cat((gather_rows(context.point_embedding,ids),delta,distance,ray,dot,ray_valid),dim=-1)
        return masked_max(self.sparse_edge(edge),valid,2)

    def camera_features(self, xyz, context):
        c = context.inputs
        delta = xyz[:,:,None,:]-c.cameras[:,None,:,:3]
        distance = torch.linalg.vector_norm(delta,dim=-1,keepdim=True).clamp_min(1e-6)
        camera_xyz = torch.einsum("bvij,bkj->bkvi",c.camera_R,xyz) + c.camera_T[:,None,:,:]
        z = camera_xyz[...,2:3]
        uv = camera_xyz[...,:2]/z.clamp_min(1e-6)*c.focal[:,None,:,:]+c.principal[:,None,:,:]
        visible = (z>0) & ((uv>=0)&(uv<1)).all(-1,keepdim=True)
        embeddings = context.camera_embedding[:,None,:,:].expand(-1,xyz.size(1),-1,-1)
        return self.query_camera(torch.cat((embeddings,delta/distance,distance.log(),visible),dim=-1)).mean(2)

    def predict(self, xyz, sigma, context):
        logs = sigma.reshape(-1,1).log()
        angles = logs*self.frequencies
        noise = self.noise(torch.cat((logs,angles.sin(),angles.cos()),dim=-1))
        noise = noise[:,None,:].expand(-1,xyz.size(1),-1)
        query = self.query(torch.cat((xyz,noise),dim=-1))
        if self.conditional:
            if context is None:
                raise ValueError("Encoded condition is missing")
            local = self.sparse_features(xyz,context)
            global_features = context.global_embedding[:,None,:].expand_as(query)
            camera = self.camera_features(xyz,context)
        else:
            local = global_features = torch.zeros_like(query)
            camera = torch.zeros_like(noise)
        fused = self.fusion(torch.cat((query,local,global_features,camera,noise),dim=-1))
        # Add local generated interactions to the approved global pooling path.
        valid = torch.ones_like(xyz[...,0],dtype=torch.bool)
        ids, neighbor_valid = neighbors(xyz,xyz,valid,8,omit_self=True)
        rel = xyz.unsqueeze(2)-gather_rows(xyz,ids)
        edge = torch.cat((gather_rows(fused,ids),rel,torch.linalg.vector_norm(rel,dim=-1,keepdim=True)),dim=-1)
        fused = fused + masked_mean(self.generated_edge(edge),neighbor_valid,2)
        shared = self.generated_global(torch.cat((fused.mean(1),fused.amax(1)),dim=-1))
        return self.head(torch.cat((fused,shared[:,None,:].expand_as(fused)),dim=-1))

    def forward(self, xyz, sigma, inputs=None):
        return self.predict(xyz,sigma,self.encode(inputs))


def noise_loss(model, clean, sigma, eps, condition=None):
    prediction = model(clean + sigma.reshape(-1,1,1)*eps,sigma,condition)
    return (prediction-eps).square().sum(dim=-1).mean()


def score_from_noise(prediction,sigma):
    return -prediction/sigma.reshape(-1,1,1)


def langevin_step(xyz, prediction, sigma, z, factor=STEP_FACTOR):
    alpha = factor*sigma.reshape(-1,1,1).square()
    return xyz + .5*alpha*score_from_noise(prediction,sigma) + alpha.sqrt()*z


@torch.inference_mode()
def generate(model, condition, *, seed, device, count=128, batch=1, sigmas=SIGMAS, steps=STEPS_PER_LEVEL):
    rng = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((batch,count,3),device=device,generator=rng)*sigmas[0]
    initial = x.clone()
    context = model.encode(condition)
    trace = []
    for level in sigmas:
        sigma = x.new_full((batch,),level)
        before = x
        for _ in range(steps):
            sample = torch.randn(x.shape,device=device,generator=rng)
            x = langevin_step(x,model.predict(x,sigma,context),sigma,sample)
        if not torch.isfinite(x).all():
            raise FloatingPointError(f"Nonfinite ALD cloud at sigma {level}")
        trace.append({"sigma":level,"max_abs":float(x.abs().max()),
                      "rms_level_movement":float((x-before).square().mean().sqrt())})
    return x,initial,trace
