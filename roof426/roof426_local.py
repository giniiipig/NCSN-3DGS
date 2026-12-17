import csv, hashlib, io, json, math, pathlib, sys, zipfile
import numpy as np
from PIL import Image, ImageDraw
import torch
from scipy.spatial.transform import Rotation
ROOT=pathlib.Path.home()/'Documents'/'Toybus-Rear-NCSN'
DIR=ROOT/'roof426'
ZIP=DIR/'426_59617_115270_repro.zip'
z=zipfile.ZipFile(ZIP)
cfg=json.loads(z.read('config.json'))
cfg3=cfg['original_3dgs']
raw=z.read(cfg3['checkpoint'])
assert hashlib.sha256(raw).hexdigest()==cfg3['source']['sha256']
c=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)
assert c['iteration']==600
deg,*a=c['gaussian'][:7]
xyz,dc,rest,scale,rot,alpha=(x.detach().numpy() for x in a)
assert xyz.shape==(750,3)
scale=np.exp(scale); rotmat=Rotation.from_quat(rot[:,[1,2,3,0]]).as_matrix()
alpha=1/(1+np.exp(-alpha[:,0]))
sh=np.concatenate((dc,rest),axis=1)
cov=(rotmat*scale[:,None,:]**2) @ np.swapaxes(rotmat,-1,-2)
cams={int(x[0]):list(map(float,x[2:])) for l in z.read(cfg['cameras']).decode().splitlines() if l.strip() and not l.startswith('#') for x in [l.split()]}
poses={x[9]: (Rotation.from_quat(np.array(x[1:5],float)[[1,2,3,0]]).as_matrix(),np.array(x[5:8],float),cams[int(x[8])]) for l in z.read(cfg['poses']).decode().splitlines() for x in [l.split()] if len(x)>=10 and x[9].endswith('.png')}

def read_png(name,mode='RGB'):
    return np.asarray(Image.open(io.BytesIO(z.read(name))).convert(mode),dtype=np.float32)/255

def inputs(view):
    return read_png(cfg['image_dir']+'/'+view),read_png(cfg['mask_dir']+'/'+view,'L')>=.5

def rgb_sh(r,t):
    n=xyz+t@r
    n=n/np.linalg.norm(n,axis=-1,keepdims=True)
    x,y,z=n.T; xx=x*x; yy=y*y; zz=z*z
    f=np.array([x*0+.28209479177387814,-.4886025119029199*y,.4886025119029199*z,-.4886025119029199*x,
       1.0925484305920792*x*y,-1.0925484305920792*y*z,.31539156525252005*(2*zz-xx-yy),
       -1.0925484305920792*x*z,.5462742152960396*(xx-yy),
       -.5900435899266435*y*(3*xx-yy),2.890611442640554*x*y*z,-.4570457994644658*y*(4*zz-xx-yy),
       .3731763325901154*z*(2*zz-3*xx-3*yy),-.4570457994644658*x*(4*zz-xx-yy),
       1.445305721320277*z*(xx-yy),-.5900435899266435*x*(xx-3*yy)]).T
    d=(deg+1)**2
    return np.maximum((sh[:,:d]*f[:,:d,None]).sum(1)+.5,0).astype('f')

def project(view,shrink=()):
    r,t,par=poses[view]
    w,h,fx,fy,cx,cy=par; w,h=int(w),int(h)
    assert (cx,cy)==(w/2,h/2)
    p=xyz@r.T+t
    zz=p[:,2]; norm=p[:,:2]/zz[:,None]
    f=np.array([fx,fy])
    mean=norm*f+[cx-.5,cy-.5]
    norm=np.clip(norm,-1.3*np.array([cx,cy])/f,1.3*np.array([cx,cy])/f)
    j=np.zeros((len(zz),2,3)); j[:,0,0]=fx/zz; j[:,1,1]=fy/zz
    j[:,:,2]=-norm*f/zz[:,None]; j=j@r
    v=j@cov@np.swapaxes(j,-1,-2)
    if len(shrink):v[list(shrink)]*=.25
    v+=.3*np.eye(2)
    return w,h,zz,mean,v,rgb_sh(r,t)

def render(view,rows=(),factor=1.,shrink=(),record=False):
    w,h,depth,mean,v,color=project(view,shrink)
    out=np.zeros((h,w,3),np.float32); tr=np.ones((h,w),np.float32); halted=np.zeros((h,w),bool)
    opacity=alpha.copy()
    if len(rows): opacity[list(rows)]*=factor
    inv=np.linalg.inv(v).astype('f')
    half=(v[:,0,0]+v[:,1,1])/2
    rad=np.ceil(3*np.sqrt(half+np.sqrt(np.maximum(.1,half**2-np.linalg.det(v))))).astype(int)
    layers=[]
    for i in np.argsort(depth,kind='stable'):
        if depth[i]<=.2 or opacity[i]<1/255:continue
        x,y=mean[i].astype('f'); d=rad[i]
        l,u=max(0,int((x-d)/16)*16),min(w,int((x+d+15)/16)*16)
        t,b=max(0,int((y-d)/16)*16),min(h,int((y+d+15)/16)*16)
        if l>=u or t>=b:continue
        sl=np.s_[t:b,l:u]; dx=np.arange(l,u,dtype='f')[None,:]-x;dy=np.arange(t,b,dtype='f')[:,None]-y
        m=inv[i]
        power=-.5*(m[0,0]*dx*dx+m[1,1]*dy*dy)-m[0,1]*dx*dy
        aa=np.minimum(.99,opacity[i]*np.exp(power))
        a=np.where((aa>=1/255)&(power<=0)&(~halted[sl]),aa,0)
        T=tr[sl]; new=T*(1-a)
        stop=new<1e-4
        halted[sl]|=stop
        a[stop]=0
        contribution=T*a
        if record and np.any(a): layers.append((int(i),sl,a.copy(),contribution.copy(),out[sl].copy()))
        out[sl]+=contribution[:,:,None]*color[i]
        T*=1-a
    return out,1-tr,layers,color

def metrics(result,inp,diag):
    rgb,al=result[:2]; gt,mask=inp; rgb=rgb.clip(0,1)
    roof_y=np.where(mask)[0].min(); yy=np.arange(mask.shape[0])[:,None]
    bg=~mask if not diag else (~mask & (yy<roof_y))
    roof=mask&(yy<roof_y+30)
    err=np.abs(rgb-gt).mean(-1)
    return dict(outside_alpha=float(al[bg].mean()),outside_rgb_mae=float(err[bg].mean()),
        roof_mae=float(err[roof].mean()),foreground_mae=float(err[mask].mean()),
        bright_upper_pixels=int(((rgb.mean(2)>.05)&bg).sum()) if diag else None)

def baseline():
    v=cfg['target_view']; q=render(v,record=True)
    ref=read_png(cfg3['reference_render']); err=q[0].clip(0,1)-ref
    psnr=-10*math.log10(max(float((err**2).mean()),1e-12))
    _,_,_,mean,cov2,_=project(v)
    row=int(np.argmin(((mean-[399.9,55.3])**2).sum(1)))
    print('BASELINE',psnr, 'mae',float(np.abs(err).mean()),'row',row,'mean',mean[row].tolist(),'alpha',alpha[row],'deg',deg,flush=True)
    assert psnr>=38 and np.linalg.norm(mean[row]-[399.9,55.3])<2 and abs(alpha[row]-.86)<.025, 'baseline or nominated row mismatch'
    return v,row,ref,q,psnr


def input_scores(train):
    scores=np.zeros(750)
    for v in train:
        gt,mask=inputs(v)
        rgb,al,layers,colors=render(v,record=True)
        e=np.abs(rgb.clip(0,1)-gt).mean(-1)
        for i,sl,a,ta,prefix in layers:
            free=(1-al[sl])*a/(1-a)
            inside=mask[sl]
            revised=prefix+(rgb[sl]-prefix-ta[...,None]*colors[i])/(1-a[...,None])
            delta=(np.abs(revised.clip(0,1)-gt[sl]).mean(-1)-e[sl])
            scores[i] += free[~inside].sum()/(~mask).sum()-max(0,float(delta[inside].sum()/mask.sum()))
    return scores/len(train)

def order(x):
    return np.argsort(-x,kind='stable')[:10]

def rank(x):
    from scipy.stats import rankdata
    return (rankdata(x)-1)/(len(x)-1)

@torch.inference_mode()
def hints():
    sys.path.insert(0,str(ROOT/'repo'))
    from ncsn.conditional_points import Condition,ConditionalPointScore,SIGMAS
    from scipy.stats import spearmanr
    spec=cfg['ncsn']
    d=z.read(spec['checkpoint'])
    assert hashlib.sha256(d).hexdigest()==spec['source']['sha256']
    c=torch.load(io.BytesIO(d),map_location='cpu',weights_only=True)
    assert c['arm']=='E' and c['step']==6000
    obs=z.read(spec['observation'])
    assert hashlib.sha256(obs).hexdigest()==spec['observation_source']['sha256']
    sc=np.load(io.BytesIO(obs),allow_pickle=False)
    assert list(sc['views'])==cfg['split']['input_views'] or [str(v).removesuffix('.png') for v in sc['views']]==[v.removesuffix('.png') for v in cfg['split']['input_views']]
    N,V=256,6; SIZE=(640,480)
    points,tracks=sc['xyz'],sc['tracks']
    idx=np.lexsort((*tracks.T[::-1],*points.T[::-1]))
    idx=idx[np.r_[True,(points[idx[1:]]!=points[idx[:-1]]).any(1)]]
    if len(idx)>N:
        cloud=points[idx].astype(np.float64); dist=np.full(len(cloud),np.inf); sel=[]
        for _ in range(N):
            b=int(dist.argmax());sel.append(idx[b]);np.minimum(dist,((cloud-cloud[b])**2).sum(1),out=dist);dist[b]=-1
        idx=np.array(sel)
    size=len(idx); seen=sc['seen'][idx]
    rays=sc['observations'][idx,:,:3].sum(1); norm=np.linalg.norm(rays,axis=1,keepdims=True)
    rv=(norm[:,0]>1e-6)&seen.any(1)
    feats=np.column_stack((seen.sum(1)/V,sc['parallax_cos'][idx],np.ones(size),seen.any(1))).astype('f')
    pad=lambda x:np.pad(x,[(0,N-size),*((0,0) for _ in x.shape[1:])])
    emb=np.column_stack((sc['camera_centers'],sc['normalized_R'][:,:2].reshape(V,6),sc['focal']/SIZE,sc['principal']/SIZE)).astype('f')
    vals=dict(xyz=pad(points[idx]),rgb=pad(sc['rgb'][idx].astype('f')/127.5-1),
        observations=pad(sc['observations'][idx]),seen=pad(seen),point_features=pad(feats),
        ray_mean=pad(rays/np.maximum(norm,1e-6)),ray_valid=pad(rv),valid=np.arange(N)<size,cameras=emb,
        camera_R=sc['normalized_R'],camera_T=sc['normalized_T'],focal=(sc['focal']/SIZE).astype('f'),principal=(sc['principal']/SIZE).astype('f'))
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    model=ConditionalPointScore(conditional=True).to(dev).eval()
    model.load_state_dict(c['model'],strict=True)
    cond=Condition(*(torch.from_numpy(vals[k][None]).to(dev) for k in Condition._fields))
    ctx=model.encode(cond)
    X=torch.as_tensor((xyz-sc['center'])@sc['axes'].T/float(sc['scale']),dtype=torch.float32,device=dev)
    out=[]
    for seed in (426,427):
        order_=np.random.default_rng(seed).permutation(len(X)); scores=np.empty(len(X))
        for start in range(0,len(X),128):
            ids=order_[start:start+128]; query=X[np.r_[ids,order_[:128-len(ids)]]][None]
            ps=[model.predict(query,query.new_full((1,),sig),ctx).norm(dim=-1)[0,:len(ids)].cpu().numpy() for sig in SIGMAS[-3:]]
            scores[ids]=np.mean(ps,axis=0)
        out.append(scores)
    return out, float(spearmanr(*out).statistic),dev

def make_panel(pics,fn):
    w,h=640,480
    board=Image.new('RGB',(w*3,(h+24)*math.ceil(len(pics)/3)), 'white')
    draw=ImageDraw.Draw(board)
    for i,(tag,a) in enumerate(pics):
        dx=i%3*w; dy=i//3*(h+24)
        draw.text((dx+5,dy+5),tag,fill='black')
        board.paste(Image.fromarray(np.uint8(a.clip(0,1)*255+.5)),(dx,dy+24))
    board.save(fn)

def run():
    v,row,ref,base,psnr=baseline()
    train=cfg['split']['input_views']
    evals=cfg['split']['evaluation_views']
    assert len(train)==6 and len(evals)==40 and not set(train)&set(evals)
    cand=input_scores(train)
    ii=order(cand)
    hh,stability,dev=hints()
    nn=order(rank(cand)+.25*rank(np.mean(hh,axis=0)))
    inds=[order(rank(cand)+.25*rank(x)) for x in hh]
    arms=[('base',(),1,()),('off',(row,),0,()),('op75',(row,),.75,()),('op50',(row,),.50,()),
          ('op25',(row,),.25,()),('scale50',(),1,(row,)),('input_only',ii,.5,()),('ncsn',nn,.5,())]
    files=DIR/'roof426_results_v1'
    summary=[]; pics=[('Saved GPU reference',ref)]
    for j,view in enumerate([v,*train,*(t for t in evals if t!=v)]):
        inp=inputs(view)
        sub='diagnostic' if view==v else 'input' if view in train else 'heldout'
        for tag,ids,fac,shrink in arms:
            rr=base if view==v and tag=='base' else render(view,ids,fac,shrink)
            summary.append(dict(view=view,split=sub,arm=tag,**metrics(rr,inp,view==v)))
            if view==v:pics.append((tag,rr[0]))
        if (j+1)%10==0:print('RENDERED',j+1,flush=True)
    diagnostics=next(m for m in summary if m['split']=='diagnostic' and m['arm']=='base')
    ks=('outside_alpha','outside_rgb_mae','roof_mae','foreground_mae')
    stats={}
    for group in ('diagnostic','input','heldout'):
        stats[group]={}
        for a0,*_ in arms:
            sub=[x for x in summary if x['split']==group and x['arm']==a0]
            stats[group][a0]={k:float(np.mean([x[k] for x in sub])) for k in ks}
    pair={k:np.array([m[k] for m in summary if m['split']=='heldout' and m['arm']=='ncsn'])-np.array([m[k] for m in summary if m['split']=='heldout' and m['arm']=='input_only']) for k in ks}
    paired={k:dict(mean=float(d.mean()),wins=int((d< -1e-7).sum()),losses=int((d>1e-7).sum()),n=len(d)) for k,d in pair.items()}
    result=dict(baseline_psnr=psnr,row=row,read_only_checkpoint=True,renderer='numpy matched to saved GPU render',
                input_rows=ii.tolist(),ncsn_rows=nn.tolist(),ncsn_device=dev,hint_spearman=stability,packing_overlap=len(set(inds[0])&set(inds[1])),
                diagnostic_counts={x['arm']:x['bright_upper_pixels'] for x in summary if x['split']=='diagnostic'},means=stats,paired_heldout=paired)
    print(json.dumps(result),flush=True)
    if '--save' in sys.argv:
        files.mkdir(exist_ok=False)
        with (files/'metrics.csv').open('x',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=summary[0]);w.writeheader();w.writerows(summary)
        with (files/'summary.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
        make_panel(pics,files/'diagnostic_panel.png')

if __name__=='__main__':
    run()
