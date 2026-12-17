"""571: refine existing Gaussian primitives only; no inserted roof points or roof-layer targets."""
from pathlib import Path
from scipy.ndimage import binary_dilation,distance_transform_edt
from scipy.spatial import ConvexHull
import torch
here=Path(__file__).resolve().parent
join0=(here/'audit_571_join_roof_body.py').read_text(encoding='utf8')
exec(join0[:join0.index('roofsrc=')])
exec(join0[join0.index('cams='):join0.index('arms=[];')])
assert len(side[0])>len(original[0])
S0=make(P,CS[1],A,V,side)
xyz0,clr0,alpha0,cov0=S0
nn=len(original[0]);loc=to_local(side[0][:nn]); hull=to_local(g['hull'])
yhigh=np.quantile(hull[:,1],.96)
# Broad band chosen from input visual hull alone, not from any previously added roof surface.
pref=(loc[:,1]>yhigh-.26*bw)&(loc[:,2]<z0-.06*bw)&(loc[:,2]>np.quantile(hull[:,2],.042))
ii=np.flatnonzero(pref)
assert len(ii)>=50,(yhigh,len(ii))
ROI=side[0][ii]
sources={k:lightcam(F0,k,400) for k in ids}
old={k:render(k,S0,ca) for k,(ca,_,_) in sources.items()}
torch.set_num_threads(1)
dv=torch.device('cuda');assert torch.cuda.is_available()
torch.manual_seed(254)
TT=lambda q:torch.as_tensor(q,dtype=torch.float32,device=dv)
x0,c0,a0,v0=map(TT,(xyz0,clr0,alpha0,cov0));ix=torch.as_tensor(ii,device=dv)
en,Qe=torch.linalg.eigh(v0[ix])
en=en.clamp_min(1e-7)
logs=torch.nn.Parameter(TT(np.zeros((len(ii),3))))
dp=torch.nn.Parameter(TT(np.zeros((len(ii),3))))
acol=torch.nn.Parameter(torch.logit(c0[ix].clamp(.002,.998)))
aop=torch.nn.Parameter(torch.logit(a0[ix].clamp(.002,.998)))
basis_t=TT(basis)
def current():
    d=torch.tanh(dp)@basis_t
    nv=(Qe*(en*torch.exp(2*logs.clamp(-.65,.54))).unsqueeze(1))@Qe.transpose(1,2)
    return (x0.index_copy(0,ix,x0[ix]+d*.065*bw),c0.index_copy(0,ix,acol.sigmoid()),
        a0.index_copy(0,ix,aop.sigmoid()),v0.index_copy(0,ix,nv))
def transform(X,V,cam):
    R,T,F,p=cam
    q=X@R.T+T
    z=q[:,2].clamp_min(.15)
    norm=q[:,:2]/z[:,None]
    uv=norm*F+p-.5
    m=norm.clamp(-1.5,1.5)
    zz=1/z
    o=torch.zeros_like(z)
    J=torch.stack((F[0]*zz,o,-m[:,0]*F[0]*zz,o,F[1]*zz,-m[:,1]*F[1]*zz),1).reshape(-1,2,3)@R
    cv=J@V@J.transpose(1,2)+.30*torch.eye(2,device=dv)
    vr,vc,vx=cv[:,0,0],cv[:,1,1],cv[:,0,1]
    inv=1/(vr*vc-vx**2).clamp_min(1e-6)
    return uv,z,cv,torch.stack((vc*inv,vr*inv,vx*inv),dim=1)
def candidates(X,V,ca,pix):
    with torch.no_grad():
        uv,z,cv,_=transform(X,V,ca); lim=torch.linalg.eigvalsh(cv)[:,1].clamp_min(.5)
        chunks=[]
        for pp in pix.split(512):
            ds=(pp[:,None]-uv[None]).square().sum(-1)
            ind=torch.topk(ds/(lim[None]+2.5),96,largest=False,dim=1).indices
            chunks.append(ind)
        return torch.cat(chunks,dim=0)
rng=np.random.default_rng(827)
D={}
for k,(ca,im,fg) in sources.items():
    roi=mask(ca,ROI); expanded=binary_dilation(roi,iterations=8)
    py,px=np.where(expanded); r0,a0r=old[k]
    if not len(px):continue
    sel=np.sort(rng.choice(len(px),min(5200,len(px)),replace=False))
    py,px=py[sel],px[sel]
    xy=TT(np.c_[px,py]); bcam=tuple(map(TT,ca[:4]))
    idxs=candidates(x0,v0,bcam,xy)
    rgb=np.where(fg[...,None],im,0)[py,px]; w=np.where(roi[py,px]&fg[py,px],1.,.23)
    D[k]=(bcam,xy,idxs,TT(rgb),TT(fg[py,px]),TT(w),TT(r0[py,px]))
assert len(D)==6
def pred(cam,xy,idx,params):
    X,C,AL,V=params
    uv,z,cv,p=transform(X,V,cam)
    order=torch.argsort(z[idx],dim=1)
    j=torch.gather(idx,1,order)
    df=xy[:,None]-uv[j]; u,v=df.unbind(2)
    e=p[j]
    aa=AL[j]*torch.exp(-.5*(u.square()*e[:,:,0]+v.square()*e[:,:,1]-2*u*v*e[:,:,2]).clamp(0,40))
    tr=(1-aa).cumprod(1)
    wt=aa*torch.cat((torch.ones_like(tr[:,:1]),tr[:,:-1]),1)
    return (wt[...,None]*C[j]).sum(1),1-tr[:,-1]
snap=[]
def score(body):
    b=make(P,CS[1],A,V,body)
    return {k:measures(ca,gt,fg,*render(k,b,ca),mask(ca,ROI),*old[k]) for k,(ca,gt,fg) in sources.items()}
def restore(p0):
    X,C,Aa,V=(q.detach().cpu().numpy() for q in p0)
    # Export fixed parts byte-identically, including colors that hit numerical bounds.
    zz=[q.copy() for q in side]
    for v,x in zip(zz,(X,C,Aa,V)):v[ii]=x[ii]
    return tuple(zz)
opt=torch.optim.Adam([dict(params=[dp],lr=.023),dict(params=[logs],lr=.0045),dict(params=[acol,aop],lr=.018)])
for t in range(1,421):
    k=ids[(t-1)%6];dcam,xy,idx,gt,fg,w,prior0=D[k]
    n=min(1250,len(xy));j=torch.randint(len(xy),(n,),device=dv)
    cur=current()
    pred0,aa=pred(dcam,xy[j],idx[j],cur)
    w0=w[j]
    e=(pred0-gt[j]).square().add(.0025).sqrt().mean(-1)
    off=(w0<.5).float()
    loss=(w0*e).mean()+.10*(w0*(aa-fg[j]).abs()).mean()+.10*(off*(pred0-prior0[j]).abs().mean(-1)).mean()
    loss+=.010*logs.square().mean()+.003*dp.square().mean()+.025*(aop.sigmoid()-a0[ix]).square().mean()
    opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    if t in (120,240,420):
        body=restore(current()); vals=score(body)
        gain=float(np.mean([v['before_mae']-v['roof_mae'] for v in vals.values() if v['roof_mae'] is not None]))
        detail=dict(step=t,source=vals,roi_gain=gain,passes=bool(max(v['spill'] for v in vals.values())<=.0012 and max(v['outside_change'] for v in vals.values())<=.003 and max(v['fore_mae']-v['before_fore'] for v in vals.values())<=.004))
        snap.append((detail,body));print('TRAIN',t,float(loss.detach()),gain,detail['passes'],flush=True)
    if t==120:
        # Refresh candidate lists after optimization moves/scales the existing primitives.
        with torch.no_grad():
            b=current()
            for k,(dcam,xy,idx,gt,fg,w,pr) in D.items():
                D[k]=(dcam,xy,candidates(b[0],b[3],dcam,xy),gt,fg,w,pr)
winner,model=max(snap,key=lambda x:(x[0]['passes'],x[0]['roi_gain']))
assert len(model[0])==len(side[0]) and all(np.array_equal(u[nn:],v[nn:]) for u,v in zip(model,side))
oldset=[make(P,c,A,V,side) for c in CS]; newset=[make(P,c,A,V,model) for c in CS]
np.savez_compressed(out/'no_roof_layer.npz',xyz=model[0],rgb=model[1],alpha=model[2],cov=model[3])
H={k:lightcam(F0,k,500) for k in [116,153,29,52,45]}
report={k:measures(ca,gt,fg,*render(k,newset[1],ca),mask(ca,ROI),*render(k,oldset[1],ca)) for k,(ca,gt,fg) in H.items()}
hc={k:H[k][0] for k in (29,52,45)}
results=dict(frames=ids,edited=len(ii),original_body_count=nn,added_roof_count=0,winner=winner,arms=[a for a,b in snap],
             held=report,split_before=readout(oldset,hc,0.),split_after=readout(newset,hc,0.))
(out/'no_roof_layer.json').write_text(json.dumps(results,indent=2),encoding='utf8')
np.savez_compressed(out/'no_roof_layer.npz',xyz=model[0],rgb=model[1],alpha=model[2],cov=model[3])
print('FINAL',json.dumps({k:v for k,v in results.items() if k!='arms'}),flush=True)
w,h=250,160
board=Image.new('RGB',(3*w,len(H)*h),'white');pen=ImageDraw.Draw(board)
for i,(k,(ca,gt,fg)) in enumerate(H.items()):
    yy,xx=np.where(fg); box=(max(0,xx.min()-8),max(0,yy.min()-8),min(fg.shape[1],xx.max()+9),min(fg.shape[0],yy.max()+9))
    for j,(tag,b) in enumerate([('Photo',None),('No layer / before',oldset[1]),('No layer / retrained',newset[1])]):
        im=gt if b is None else render(k,b,ca)[0]
        tile=Image.fromarray(np.uint8(im.clip(0,1)*255+.5)).crop(box);tile.thumbnail((w-6,h-22),Image.Resampling.LANCZOS)
        pen.text((j*w+6,i*h+5),f'{k:03} | {tag}',fill='black')
        board.paste(tile,(j*w+(w-tile.width)//2,i*h+20+(h-20-tile.height)//2))
board.save(last/'571_no_roof_layer.png')
