"""Evaluate input-only rear cap placement with matched PCN Gaussian budget."""
from pathlib import Path
import sys
here=Path(__file__).resolve().parent
leveled='--level' in sys.argv
sys.argv=[sys.argv[0],'--rear-hidden']
exec((here/'train_toybus571_6view_3dgs.py').read_text(encoding='utf-8').split(chr(10)+'device=torch.device',1)[0])
p=dst/'trained571rearhidden'
z=np.load(p/'trained_600.npz');q=np.load(p/'trained_600_rgb_refit.npz')
f=np.load(p/'pcn_ncsn'/'pcn_ncsn_added.npz')
saved=json.loads((p/'rear_hidden_manifest.json').read_text(encoding='utf-8'))
base=(z['xyz'],q['rgb'],z['alpha'],z['cov'])
pcn=(f['xyz'],f['rgb_pcn'],f['alpha'],f['cov'])
nn=len(pcn[0])
assert nn>100
g=scaffold([F0[k] for k in ids])
basis=g['basis'].copy();ct=g['origin']
if basis[2]@np.array(saved['rear_axis'])<0:basis[2]*=-1
if leveled:
    rights=np.array([cam(F0[k])[0][0] for k in ids])
    ev,uv=np.linalg.eigh(rights.T@rights)
    up=uv[:,0]
    if up@basis[1]<0:up=-up
    X=g['hull']-ct;X=X-(X@up)[:,None]*up
    _,uv2=np.linalg.eigh(X.T@X)
    axis=uv2[:,-1]
    if axis@basis[2]<0:axis=-axis
    side=normalize(np.cross(up,axis))
    print('UP ANGLE',np.degrees(np.arccos(np.clip(up@basis[1],-1,1))),'camera-right residual',np.sqrt(ev[0]/len(ids)),flush=True)
    basis=np.stack((side,up,axis))
stem='571_leveled_input_only_cap' if leveled else '571_input_only_cap'
to_local=lambda x:(x-ct)@basis.T
to_world=lambda x:x@basis+ct
vh=to_local(g['hull'])
zlo,zhi=np.quantile(vh[:,2],[.04,.96])
run_length=zhi-zlo
mid=vh[(vh[:,2]>zlo+.39*run_length)&(vh[:,2]<zlo+.69*run_length)]
lo,hi=np.quantile(mid[:,:2],[[.040,.14],[.96,.981]],axis=0) if False else (np.array([np.quantile(mid[:,0],.04),np.quantile(mid[:,1],.14)]),np.array([np.quantile(mid[:,0],.96),np.quantile(mid[:,1],.981)]))
refcenter=(lo+hi)/2
half=(hi-lo)/2
dist_masks=[]
for k in ids:
    fi=F0[k]
    mk=getmask(fi)
    dist_masks.append((cam(fi),distance_transform_edt(~mk),.005*min(mk.shape)))
def support(X):
    legal=np.ones(len(X),bool)
    for ca,dist,margin in dist_masks:
        uv,z=project(X,ca);x,y=np.rint(uv).astype(int).T
        vi=(z>0)&(x>=0)&(y>=0)&(x<dist.shape[1])&(y<dist.shape[0])
        legal &= vi
        ij=np.flatnonzero(vi)
        legal[ij] &= dist[y[ij],x[ij]]<=margin
    return legal
def grid(l,u,m,n):
    x,y=np.meshgrid(np.linspace(l[0],u[0],m),np.linspace(l[1],u[1],n))
    return np.stack([x.ravel(),y.ravel()],1)
cross=[]
for z0 in np.linspace(zhi-.22*run_length,zhi+.10*run_length,33):
    for v0 in (.95,.89,.83):
        for dx in (-.07,0,.07):
            for dy in (-.06,0,.06):
                cen=refcenter+half*[dx,dy]
                lo0,hi0=cen-half*v0,cen+half*v0
                gg=grid(lo0,hi0,16,16)
                legal=support(to_world(np.c_[gg,np.full(len(gg),z0)])).mean()
                if legal>=.98:
                    score=(z0-zlo)/run_length+.70*v0**2
                    cross.append((score,z0,lo0,hi0,legal))
assert cross,'no supported flat cap'
score,z0,plo,phi,conf=max(cross,key=lambda a:a[0])
ds=phi-plo; nx=int(np.ceil(np.sqrt(nn*ds[0]/ds[1])));ny=int(np.ceil(nn/nx))
UV=grid(plo,phi,nx,ny)
UV=UV[np.rint(np.linspace(0,len(UV)-1,nn)).astype(int)]
cap=to_world(np.c_[UV,np.full(nn,z0)])
assert len(cap)==nn
flat_color=np.ones_like(pcn[1])*pcn[1].mean(0)
panel=(cap,flat_color,pcn[2].copy(),pcn[3].copy())
rawpcn=(pcn[0],flat_color.copy(),pcn[2],pcn[3])
C4=np.asarray([plo,[phi[0],plo[1]],phi,[plo[0],phi[1]]])
corners=to_world(np.c_[C4,np.full(4,z0)])
mix=lambda b,a:tuple(np.concatenate((u,v)) for u,v in zip(b,a))
withpcn=mix(base,rawpcn);withpanel=mix(base,panel)
assert all(np.array_equal(a,b[:len(base[0])]) for a,b in zip(base,withpanel))
print('CAP',nn,'local depth',z0,'old rear z quantiles',np.quantile(to_local(pcn[0])[:,2],[.05,.5,.95]).tolist(),'cross',plo,phi,'mask agreement',conf,flush=True)
gates={}
for k in ids:
    ca,gt,mk=lightcam(F0,k)
    b,a=render(k,base,ca)
    g0,c=render(k,withpanel,ca)
    gates[k]={'drift':float(np.abs(g0-b)[mk].mean()),
              'outside_alpha_delta':float((c-a)[~mk].mean()),
              'mae_delta':float((np.abs(g0-gt)-np.abs(b-gt))[mk].mean())}
passed=all(v['drift']<.008 and v['outside_alpha_delta']<.0008 and v['mae_delta']<.003 for v in gates.values())
# Evaluation begins here. Manual polygons from the separate diagnostic, never used above.
detail=json.loads((p/'pcn_ncsn'/'571_actual_rear_diagnosis.json').read_text(encoding='utf-8'))
rows=[]
report={}
for ks,e in detail.items():
    k=int(ks);ca,gt,fg=lightcam(F0,k)
    poly=e['manual_polygon']
    m=Image.new('L',(fg.shape[1],fg.shape[0]));pen=ImageDraw.Draw(m);pen.polygon([tuple(x) for x in poly],fill=255)
    roi=(np.asarray(m)>0)&fg
    uv,zz=project(corners,ca[:4])
    mm=Image.new('L',(fg.shape[1],fg.shape[0]));ImageDraw.Draw(mm).polygon([tuple(x) for x in uv],fill=255)
    opaque=np.asarray(mm,dtype=np.float32)/255
    entry={'opaque_cap_roi_coverage':float(opaque[roi].mean()),'opaque_cap_spill':float(((opaque>.5)&~fg).sum()/fg.sum())}
    imgs=[gt,opaque[...,None]*flat_color[0]]
    for name,a in [('PCN alone',rawpcn),('Cap alone',panel),('Base',base),('PCN composite',withpcn),('Cap composite',withpanel)]:
        v,al=render(k,a,ca)
        imgs.append(v)
        entry[name]=dict(roi_alpha=float(al[roi].mean()),roi_strong=float((al[roi]>.5).mean()),
                         roi_mae=float(np.abs(v.clip(0,1)-gt)[roi].mean()),
                         spill=float(((al>.5)&~fg).sum()/fg.sum()))
    report[ks]=entry
    print(k,json.dumps(entry),flush=True)
    yy,xx=np.where(roi);pad=24
    rows.append((k,imgs,(max(0,xx.min()-pad),max(0,yy.min()-pad),min(fg.shape[1],xx.max()+pad+1),min(fg.shape[0],yy.max()+pad+1))))
W,H=225,181
cols=['CO3D photo','Opaque cap only','PCN splats only','Cap splats only','4 Baseline','5 PCN added','Cap added']
fig=Image.new('RGB',(W*len(cols),H*len(rows)),'white');pen=ImageDraw.Draw(fig)
for i,(k,ims,box) in enumerate(rows):
    for j,(lab,arr) in enumerate(zip(cols,ims)):
        tile=Image.fromarray(np.uint8(np.clip(arr,0,1)*255+.5)).crop(box)
        factor=min((W-5)/tile.width,(H-20)/tile.height)
        tile=tile.resize((round(tile.width*factor),round(tile.height*factor)),Image.Resampling.BICUBIC)
        pen.text((j*W+6,i*H+6),f'{k:03} | {lab}',fill='black')
        fig.paste(tile,(j*W+(W-tile.width)//2,i*H+21+(H-21-tile.height)//2))
out0=p/'pcn_ncsn'
fig.save(out0/(stem+'_comparison.png'))
(out0/(stem+'_metrics.json')).write_text(json.dumps({'mask_fit':conf,'n':nn,'input_gate':passed,'inputs':gates,'evaluation':report},indent=2),encoding='utf-8')
print('INPUT GUARD',passed,gates,flush=True)
