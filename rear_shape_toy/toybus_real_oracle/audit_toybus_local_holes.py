"""Selective hole filling. Uses only the original six RGB/masks for selection."""
from pathlib import Path
import json
import numpy as np
from scipy.ndimage import distance_transform_edt,minimum_filter
here=Path(__file__).resolve().parent
exec((here/'audit_toybus_density_vs_footprint.py').read_text(encoding='utf-8').split(chr(10)+"dst=out/'density_vs_footprint'",1)[0])
dst=out/'density_vs_footprint'
def display(v,arr,ca):
    X,C,alpha,sig=arr
    R,T,F,P,wh=ca
    rend.poses={v:(R,T,np.r_[wh,F,P])}
    rend.xyz=X;rend.alpha=alpha
    rend.cov=np.eye(3)[None]*sig[:,None,None]**2
    rend.sh=np.zeros((len(X),16,3),np.float32);rend.sh[:,0]=(C-.5)/.28209479177387814
    return rend.render(v)[:2]
report={};panels=[]
for sid,(_,held) in config.items():
    F={f['frame_number']:f for f in annotations if f['sequence_name']==sid}
    data=np.load(out/(sid+'_Wide_6.npz'))
    add=np.load(dst/(sid+'_added_splats.npz'))
    X,C=data['xyz'],data['rgb']; P=add['xyz']
    bw=float(data['width']);W=.037*bw
    ids=data['frames'].tolist()
    assert not set(ids)&set(held)
    b=(X,C,np.full(len(X),.64),np.full(len(X),W))
    wider=(*b[:3],b[3]*1.15)
    start=(*b[:3],b[3]*(1.075 if sid.startswith('442_') else 1.15))
    measurements=[]; score=np.zeros(len(P)); count=np.zeros(len(P),int)
    cmap=np.zeros((len(P),3)); weights=np.zeros(len(P))
    safe=np.ones(len(P),bool)
    for k in ids:
        ca,gt,fg=lightcam(F,k)
        _,aa=display(k,start,ca)
        w,h=ca[-1]
        U,z=project(P,ca[:4]);u,v=np.rint(U).astype(int).T
        U0,z0=project(X,ca[:4]);u0,v0=np.rint(U0).astype(int).T
        ok0=(z0>0)&(u0>=0)&(v0>=0)&(u0<w)&(v0<h)
        near=np.full(h*w,np.inf,dtype='f')
        np.minimum.at(near,v0[ok0]*w+u0[ok0],z0[ok0])
        near=minimum_filter(near.reshape(h,w),size=9)
        inside=distance_transform_edt(fg)
        j=np.flatnonzero((z>0)&(u>=0)&(v>=0)&(u<w)&(v<h))
        # No candidate center near an input silhouette boundary, even when occluded.
        margin=np.zeros(len(P));margin[j]=inside[v[j],u[j]]
        safe &= margin>=2.5
        depth=near[v[j],u[j]]
        visible=(depth<np.inf)&(np.abs(z[j]-depth)<.12*bw)
        j=j[visible]
        ax=aa[v[j],u[j]]
        valid=j[(ax<.70)&(ax>.035)]
        deficit=np.maximum(.72-aa[v[valid],u[valid]],0)
        score[valid]+=deficit;count[valid]+=1
        cmap[valid]+=gt[v[valid],u[valid]]*deficit[:,None]
        weights[valid]+=deficit
    strict=np.flatnonzero(safe&(count>=2)&(score>=.22))
    qualified=np.flatnonzero(safe&(count>=1)&(score>=.20))
    order=qualified[np.argsort(-score[qualified],kind='stable')]
    chosen=[]
    for j in order:
        if not chosen or np.min(np.linalg.norm(P[chosen]-P[j],axis=1))>=.032*bw:
            chosen.append(j)
        if len(chosen)>=round(len(X)*.35):break
    j=np.array(chosen,dtype=int)
    fresh=C[:0] if not len(j) else np.clip(cmap[j]/weights[j,None],0,1)
    aug=(np.concatenate((X,P[j])),np.concatenate((C,fresh)),np.r_[start[2],np.full(len(j),.42)],np.r_[start[3],np.full(len(j),.70*W)])
    assert np.array_equal(aug[0][:len(X)],X) and np.array_equal(aug[1][:len(X)],C)
    options={'Baseline':b,'Same size':start,'Local fill':aug}
    rec={tag:{'frames':{}} for tag in options}
    for k in held+ids:
        ca,gt,fg=lightcam(F,k)
        photos={'CO3D photo':gt}
        for tag,s in options.items():
            rgb,aa=display(k,s,ca)
            photos[tag]=rgb
            rec[tag]['frames'][k]=metric(rgb,aa,gt,fg)
        if k in (held[1],held[2],held[-1]):
            panels.append((sid,k,photos,rec))
    for tag in options:
        for bucket,keys in [('hold',held),('input',ids)]:
            rec[tag][bucket]=mean([rec[tag]['frames'][k] for k in keys])
    report[sid]=dict(candidates=len(P),qualified=len(qualified),two_input_qualified=len(strict),added=len(j),source_count=len(X),base_increase=.075 if sid.startswith('442_') else .15,results=rec)
    np.savez_compressed(dst/(sid+'_selective_hole_splats.npz'),xyz=P[j],rgb=fresh,opacity=.42,sigma=.70*W,source_scale=(1.075 if sid.startswith('442_') else 1.15))
    print(sid,'ADDED',len(j),'QUAL',len(qualified),json.dumps({tag:rec[tag]['hold'] for tag in rec}),flush=True)
w,h=365,244
cols=['CO3D photo','Baseline','Same size','Local fill']
canv=Image.new('RGB',(w*len(cols),h*len(panels)),'white');dd=ImageDraw.Draw(canv)
for i,(sid,k,photos,m) in enumerate(panels):
    for j,tag in enumerate(cols):
        suffix='' if tag not in m else f" | IoU {m[tag]['frames'][k]['iou']:.3f}"
        dd.text((j*w+6,i*h+7),f"{sid.split('_')[0]} / {k} | {tag}{suffix}",fill='black')
        tile=Image.fromarray(np.uint8(np.clip(photos[tag],0,1)*255+.5));tile.thumbnail((w-4,h-24))
        canv.paste(tile,(j*w+(w-tile.width)//2,i*h+22+(h-22-tile.height)//2))
canv.save(dst/'selective_hole_infill.png')
(dst/'selective_hole_infill_metrics.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
