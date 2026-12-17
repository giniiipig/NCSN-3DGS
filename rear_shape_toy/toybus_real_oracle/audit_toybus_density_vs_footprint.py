"""Change the number of surface Gaussians or their footprint, one at a time."""
from pathlib import Path
import json
import numpy as np
from scipy.spatial import cKDTree
here=Path(__file__).resolve().parent
exec((here/'audit_toybus_mask_robustness.py').read_text(encoding='utf-8').split(chr(10)+'report={}',1)[0])
def draw(view,sc,cam0):
    X,C,bw,sigma_mult=sc
    R,T,F,P,wh=cam0
    rend.poses={view:(R,T,np.r_[wh,F,P])}
    rend.xyz=X;rend.alpha=np.full(len(X),.64)
    rend.cov=np.repeat(np.eye(3)[None]*(.037*bw*sigma_mult)**2,len(X),axis=0)
    rend.sh=np.zeros((len(X),16,3),np.float32)
    rend.sh[:,0]=(C-.5)/.28209479177387814
    return rend.render(view)[:2]
def dense(F,ids,g,P,C):
    gg=dict(g,n=2*g['n']-1)
    xyz,D=projections(F,ids,gg)
    occupied=np.all(D<=.005,axis=0).reshape((gg['n'],)*3)
    shell=xyz[(occupied&~binary_erosion(occupied)).ravel()]
    d,ii=cKDTree(P).query(shell,k=4)
    coarse=g['half']*2/(g['n']-1)
    ok=(d[:,0]>.32*coarse)&(d[:,0]<=.89*coarse)
    shell=shell[ok];d=d[ok];ii=ii[ok]
    w=1/np.maximum(d,.01*coarse)**2
    newc=(C[ii]*w[...,None]).sum(1)/w.sum(1)[:,None]
    return np.vstack((P,shell)),np.vstack((C,newc)),coarse
dst=out/'density_vs_footprint';dst.mkdir(exist_ok=True)
size_only='--size-only' in sys.argv
tags=['Baseline','Size +7.5%','Size +15%'] if size_only else ['Baseline','Denser','Wider','Mixed']
stem='size_only_half_step' if size_only else 'density_vs_footprint'
report={}; panels=[]
for sid,(_,held) in config.items():
    F={f['frame_number']:f for f in annotations if f['sequence_name']==sid}
    ids=source[sid]['Wide 6']['ids'];assert not set(ids)&set(held)
    original=np.load(out/(sid+'_Wide_6.npz'))
    P,C,bw=original['xyz'],original['rgb'],float(original['width'])
    assert original['frames'].tolist()==ids
    if size_only:
        step=None
        sc={tag:(P,C,bw,f) for tag,f in zip(tags,[1.,1.075,1.15])}
    else:
        g=gridfit([F[k] for k in ids])
        pp,cc,step=dense(F,ids,g,P,C)
        assert np.array_equal(pp[:len(P)],P) and np.array_equal(cc[:len(P)],C)
        assert len(pp)>len(P)
        sc={'Baseline':(P,C,bw,1.),'Denser':(pp,cc,bw,1.),'Wider':(P,C,bw,1.15),'Mixed':(pp,cc,bw,1.15)}
    m={a:dict(n=len(s[0]),sigma=float(.037*bw*s[-1]),frames={}) for a,s in sc.items()}
    for k in held+ids:
        ca,gt,fg=lightcam(F,k)
        photos={'CO3D photo':gt}
        for tag,s in sc.items():
            rg,aa=draw(k,s,ca)
            m[tag]['frames'][k]=metric(rg,aa,gt,fg)
            photos[tag]=rg
        if k in (held[1],held[2],held[-1]):
            panels.append((sid,k,photos,m))
    for tag in m:
        ff=m[tag]['frames']
        m[tag]['heldout']=mean([ff[k] for k in held]);m[tag]['input']=mean([ff[k] for k in ids])
    assert abs(m['Baseline']['heldout']['iou']-source[sid]['Wide 6']['mean']['iou'])<1e-8
    report[sid]=dict(conditions=m,inputs=ids,heldout=held,coarse_grid_step=step)
    print(sid,json.dumps({a:{'n':p['n'],'sigma':p['sigma'],'heldout':p['heldout'],'input':p['input']} for a,p in m.items()}),flush=True)
    if not size_only: np.savez_compressed(dst/(sid+'_added_splats.npz'),xyz=pp[len(P):],rgb=cc[len(P):],sigma=.037*bw,wide_multiplier=1.15)
w,h=365,244
canvas=Image.new('RGB',(w*(1+len(tags)),h*len(panels)),'white');dd=ImageDraw.Draw(canvas)
for i,(sid,k,photos,m) in enumerate(panels):
    for j,tag in enumerate(['CO3D photo',*tags]):
        suffix='' if tag not in m else f" | {m[tag]['n']} splats | IoU {m[tag]['frames'][k]['iou']:.3f}"
        dd.text((j*w+6,i*h+7),f"{sid.split('_')[0]} / {k} | {tag}{suffix}",fill='black')
        tile=Image.fromarray(np.uint8(np.clip(photos[tag],0,1)*255+.5));tile.thumbnail((w-4,h-24))
        canvas.paste(tile,(j*w+(w-tile.width)//2,i*h+22+(h-22-tile.height)//2))
canvas.save(dst/(stem+'.png'))
(dst/(stem+'_metrics.json')).write_text(json.dumps(report,indent=2),encoding='utf-8')
print('DONE',flush=True)
