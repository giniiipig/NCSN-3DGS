"""571 wide-six differentiable 3D Gaussian training baseline (PyTorch, not official CUDA rasterizer)."""
from pathlib import Path
import time
import torch
import torch.nn.functional as tf
from scipy.ndimage import gaussian_filter,distance_transform_edt
here=Path(__file__).resolve().parent
exec((here/'audit_toybus_surface_bridges.py').read_text(encoding='utf-8').split(chr(10)+'report={}; panels=[]',1)[0])
from PIL import Image,ImageDraw
objects={
    '571':('571_83275_164649',[1,8,16,23,38,46],[53,90,128,165,202]),
    '442':('442_63442_125404',[1,10,18,27,36,45],[71,97,123,150,176]),
    '420':('420_58329_112923',[1,8,16,23,31,38],[46,83,128,165,202]),
}
selected=next((a.split('=',1)[1] for a in sys.argv if a.startswith('--scene=')),'571')
TARGET571,narrow,held=objects[selected]
assert TARGET571 not in {a[0] for a in split['test']}
F0={f['frame_number']:f for f in annotations if f['sequence_name']==TARGET571}
hide_rear='--rear-hidden' in sys.argv
if hide_rear:
    assert selected=='571'
    selected='571rearhidden'
    frozen=json.loads((dst/('trained'+selected)/'rear_hidden_manifest.json').read_text(encoding='utf-8'))
    assert frozen['scene']==TARGET571
    ids,held=frozen['inputs'],frozen['held']
    gg=scaffold([F0[k] for k in ids])
    X0,C0=baseline(F0,ids,gg);bw=gg['body_width']
elif TARGET571 in source:
    npz=np.load(out/(TARGET571+'_Wide_6.npz'))
    X0=npz['xyz'];C0=npz['rgb'];bw=float(npz['width']);ids=npz['frames'].tolist()
    assert ids==source[TARGET571]['Wide 6']['ids']
else:
    menus,_=select(F0,narrow,held)
    ids=menus['Wide 6'];g=scaffold([F0[k] for k in ids])
    X0,C0=baseline(F0,ids,g);bw=g['body_width']
assert not set(ids)&set(held)
print('SCENE',TARGET571,'TRAINING',ids,'EVAL',held,flush=True)
device=torch.device('cuda')
torch.manual_seed(1057)
rng=np.random.default_rng(1304)
def T(x):return torch.as_tensor(x,dtype=torch.float32,device=device)
def covar(s,q):
    a,b,c,d=tf.normalize(q,dim=1).unbind(1)
    R=torch.stack((1-2*(c*c+d*d),2*(b*c-a*d),2*(b*d+a*c),
                    2*(b*c+a*d),1-2*(b*b+d*d),2*(c*d-a*b),
                    2*(b*d-a*c),2*(c*d+a*b),1-2*(b*b+c*c)),1).reshape(-1,3,3)
    u=R*s.exp().unsqueeze(1)
    return u@u.transpose(1,2)
def camera(k):
    ca,gt,mask=lightcam(F0,k)
    R,t,f,p,(W,H)=ca
    yy,xx=np.where(mask); pad=20
    x1,x2=max(0,xx.min()-pad),min(W,xx.max()+pad+1)
    y1,y2=max(0,yy.min()-pad),min(H,yy.max()+pad+1)
    y,x=torch.meshgrid(torch.arange(y1,y2,device=device),torch.arange(x1,x2,device=device),indexing='ij')
    box=(x1,y1,x2,y2)
    return (T(R),T(t),T(f),T(p),x.float().flatten(),y.float().flatten(),
            T(gt[y1:y2,x1:x2]*mask[y1:y2,x1:x2,None]),T(mask[y1:y2,x1:x2]),box)
train={k:camera(k) for k in ids}
def splat(cam,para):
    R,t,f,p,x,y,gt,mask,box=cam
    X,S,Q,A,C=para
    cov=covar(S,Q)
    pp=X@R.T+t
    zz=pp[:,2].clamp_min(.1)
    uv0=pp[:,:2]/zz[:,None]
    uv=uv0*f+p-.5
    norm=uv0.clamp(-1.5,1.5)
    iz=1/zz
    o=torch.zeros_like(iz)
    J=torch.stack((f[0]*iz,o,-norm[:,0]*f[0]*iz,o,f[1]*iz,-norm[:,1]*f[1]*iz),1).reshape(-1,2,3)@R
    v=J@cov@J.transpose(1,2)+.3*torch.eye(2,device=device)
    v00,v11,v01=v[:,0,0],v[:,1,1],v[:,0,1]
    iv=1/(v00*v11-v01*v01).clamp_min(1e-5)
    ss=torch.argsort(zz)
    dx=x[None]-uv[ss,0,None];dy=y[None]-uv[ss,1,None]
    g=-.5*(dx.square()*(v11*iv)[ss,None]+dy.square()*(v00*iv)[ss,None]-2*dx*dy*(v01*iv)[ss,None])
    al=A.sigmoid()[ss,None]*g.clamp(-19,0).exp()
    tr=(1-al).cumprod(0)
    ww=torch.cat((torch.ones_like(tr[:1]),tr[:-1]),0)*al
    img=(ww.T@C.sigmoid()[ss]).reshape_as(gt)
    return img,(1-tr[-1]).reshape_as(mask)
def ssim(x,y):
    x=x.moveaxis(2,0)[None];y=y.moveaxis(2,0)[None]
    pool=lambda a:tf.avg_pool2d(a,7,stride=1,padding=3)
    a,b=pool(x),pool(y)
    v=(pool(x*x)-a*a).clamp_min(0);w=(pool(y*y)-b*b).clamp_min(0)
    z=pool(x*y)-a*b
    return ((2*a*b+.01**2)*(2*z+.03**2)/((a*a+b*b+.01**2)*(v+w+.03**2))).mean()
def params(arr):
    return [torch.nn.Parameter(v.detach().clone()) for v in arr]
P=params((T(X0),T(np.full((len(X0),3),np.log(.037*bw))),T(np.tile([1,0,0,0],(len(X0),1))),
          T(np.full(len(X0),np.log(.64/.36))),torch.logit(T(C0).clamp(.002,.998))))
def optim(p):
    return torch.optim.Adam([{'params':[a],'lr':lr} for a,lr in zip(p,(.0015*bw,.009,.012,.022,.019))])
optimizer=optim(P)
history=[]; snaps={}; t0=time.perf_counter(); gm=torch.zeros(len(X0),device=device)
def export(P):
    with torch.no_grad():
        arr=[P[0],P[4].sigmoid(),P[3].sigmoid(),covar(P[1],P[2])]
        return tuple(a.cpu().numpy().copy() for a in arr)
snaps['Initial splats']=export(P)
run=dst/('trained'+selected);run.mkdir(exist_ok=True)
if hide_rear: np.savez_compressed(run/'initial_rear_hidden.npz',xyz=X0,rgb=C0,width=bw,frames=ids)
for i in ([] if '--eval-only' in sys.argv else range(1,601)):
    k=ids[int(rng.integers(len(ids)))]; train_camera=train[k];gt,mask=train_camera[6:8]
    optimizer.zero_grad(set_to_none=True)
    rgb,alpha=splat(train_camera,P)
    loss=.8*(rgb-gt).abs().mean()+.2*(1-ssim(rgb,gt))+.10*(alpha-mask).abs().mean()
    loss.backward()
    with torch.no_grad():gm=.97*gm+.03*P[0].grad.norm(dim=1)
    optimizer.step()
    with torch.no_grad():P[1].clamp_(np.log(.004*bw),np.log(.14*bw));P[3].clamp_(-8,5)
    if i%100==0:
        v=float(loss.detach()); history.append([i,v,len(P[0])])
        print('TRAIN',i,v,len(P[0]),round(time.perf_counter()-t0,1),flush=True)
    if i in (200,400,600):
        snaps[f'Trained {i}']=export(P)
    if i in (200,400):
        # modest gradient-guided subdivision; same six images throughout.
        with torch.no_grad():
            a=P[3].sigmoid()
            keep=(a>.025)
            score=gm*(a>.10)
            j=torch.topk(score,max(1,min(round(.22*len(a)),240))).indices
            flag=torch.zeros_like(keep);flag[j]=True;keep &= ~flag
            x,s,q,al,c=P
            S=s[j].exp();axis=S.argmax(1)
            # Parent principal covariance direction is computed below.
            # offset along principal covariance direction of the parent's existing ellipsoid
            _,ev=torch.linalg.eigh(covar(s[j],q[j]))
            dp=ev[:,:,-1]*S.max(1).values[:,None]*.53
            na=torch.logit((1-torch.sqrt(1-a[j])).clamp(.025,.93))
            nP=[torch.cat((x[keep],x[j]+dp,x[j]-dp)),
                torch.cat((s[keep],s[j]-.24,s[j]-.24)),
                torch.cat((q[keep],q[j],q[j])),
                torch.cat((al[keep],na,na)),
                torch.cat((c[keep],c[j],c[j]))]
            P=params(nP);optimizer=optim(P);gm=torch.zeros(len(P[0]),device=device)
for label,s in snaps.items():
    if label=='Initial splats':continue
    np.savez_compressed(run/(label.lower().replace(' ','_')+'.npz'),xyz=s[0],rgb=s[1],alpha=s[2],cov=s[3],train_frames=ids)
if '--eval-only' in sys.argv:
    for i in (200,400,600):
        f=np.load(run/f'trained_{i}.npz')
        assert f['train_frames'].tolist()==ids
        snaps[f'Trained {i}']=tuple(f[k] for k in ('xyz','rgb','alpha','cov'))
if '--refit-rgb' in sys.argv:
    ns=globals().copy()
    solver=(here/'audit_toybus_rgb_opacity_refit.py').read_text(encoding='utf-8')
    exec("from scipy.sparse import coo_matrix,vstack\nfrom scipy.optimize import minimize\n"+solver[solver.index('def dr('):solver.index('def alpha_fit(')],ns)
    x0,c0,a0,cov0=snaps['Trained 600']
    ds,jj=cKDTree(X0).query(x0,k=4)
    ww=1/np.maximum(ds,.005*bw)**2
    prior=(C0[jj]*ww[...,None]).sum(1)/ww.sum(1)[:,None]
    prepare=[]
    for k in ids:
        ca,gt,fg=lightcam(F0,k)
        gy,gx=np.gradient(gaussian_filter(gt@np.array([.299,.587,.114]),.65))
        prepare.append((k,ca,gt,fg,np.clip(np.hypot(gy,gx)/.1,0,1)))
    cf,nit=ns['color_fit'](prior,(x0,prior,a0,cov0),prepare)
    snaps['600 + RGB refit']=(x0,cf,a0,cov0)
    np.savez_compressed(run/'trained_600_rgb_refit.npz',rgb=cf,train_frames=ids)
metrics={a:{} for a in snaps}; panels=[]
for k in ids+held:
    ca,gt,fg=lightcam(F0,k)
    er=distance_transform_edt(fg)>=4
    item={'CO3D photo':gt}
    for a,s in snaps.items():
        rgb,aa=render(k,s,ca)
        rgb=np.clip(rgb,0,1)
        d=metric(rgb,aa,gt,fg)
        d['interior_low_alpha']=float((aa[er]<.5).mean())
        d['foreground_psnr']=float(-10*np.log10(max(1e-10,float(((rgb[fg]-gt[fg])**2).mean()))))
        metrics[a][k]=d;item[a]=rgb
    if k in [ids[1],ids[3],*held]:
        y,x=np.where(fg);p=8;panels.append((k,item,(max(0,x.min()-p),max(0,y.min()-p),min(fg.shape[1],x.max()+p+1),min(fg.shape[0],y.max()+p+1))))
agg={a:{'train':mean([v[k] for k in ids]),'novel':mean([v[k] for k in held]),'by_frame':v,'n':len(snaps[a][0])} for a,v in metrics.items()}
(run/('trained'+selected+'_metrics.json')).write_text(json.dumps(dict(inputs=ids,held=held,history=history,metrics=agg),indent=2),encoding='utf-8')
print('SUMMARY',json.dumps({a:{b:m[b] for b in ('train','novel','n')} for a,m in agg.items()}),flush=True)
names=['CO3D photo','Initial splats','Trained 600','600 + RGB refit'] if '--refit-rgb' in sys.argv else ['CO3D photo','Initial splats','Trained 200','Trained 600']
w,h=355,191
fig=Image.new('RGB',(w*len(names),h*len(panels)),'white');pen=ImageDraw.Draw(fig)
for i,(k,item,box) in enumerate(panels):
    for j,name in enumerate(names):
        tile=Image.fromarray(np.uint8(item[name]*255+.5)).crop(box)
        scale=min((w-8)/tile.width,(h-25)/tile.height)
        tile=tile.resize((round(scale*tile.width),round(scale*tile.height)),Image.Resampling.BICUBIC)
        pen.text((w*j+7,h*i+7),f"{selected} / {k} {'input' if k in ids else 'novel'} | {name}",fill='black')
        fig.paste(tile,(w*j+(w-tile.width)//2,h*i+23+(h-23-tile.height)//2))
fig.save(run/('trained'+selected+('_rgb_comparison.png' if '--refit-rgb' in sys.argv else '_matched_views.png')))
