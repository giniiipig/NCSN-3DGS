"""Two fixed validation-pilot objects; narrow six, wide six, nested wide twelve."""
from pathlib import Path
import inspect,sys,json,gzip
import numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import binary_erosion,minimum_filter
h=Path(__file__).resolve().parent
ref=(h/'compare_wholebus.py').read_text(encoding='utf-8')
defs=ref.split('OD=np.array',1)[0].replace('    def from_body(p):return p@basis+cent','    return dict(basis=basis,origin=cent,body_width=float(hi[0]-lo[0]),hull=pts)')
exec(defs)
sys.path.insert(0,str(ROOT/'roof426'))
import roof426_local as rend
exec(inspect.getsource(rend.project).replace("    assert (cx,cy)==(w/2,h/2)\n",""),rend.__dict__)
rend.deg=0
config={
 '442_63442_125404':([1,10,18,27,36,45],[71,97,123,150,176]),
 '571_83275_164649':([1,8,16,23,38,46],[53,90,128,165,202]),
}
out=ROOT/'pretrained_adaptation'/'pcn_viewcount_audit';out.mkdir(exist_ok=True)
annotations=json.loads(gzip.decompress(content('toybus/frame_annotations.jgz')))
split=json.loads(content('toybus/set_lists/set_lists_fewview_dev.json'))
assert not set(config)&{x[0] for x in split['test']}
def lightcam(F,k,width=360):
    f=F[k];R,T,fo,pp=cam(f);H0,W0=f['image']['size']; hh=int(round(H0*width/W0))
    wh=(width,hh); scale=np.array([width/W0,hh/H0])
    gt=np.asarray(pic(f['image']['path']).convert('RGB').resize(wh),dtype=np.float32)/255
    fg=np.asarray(pic(f['mask']['path']).convert('L').resize(wh,Image.Resampling.NEAREST))>127
    return (R,T,fo*scale,pp*scale,wh),gt,fg
def baseline(F,ids,g):
    P=g['hull'];bw=g['body_width']
    step=[]
    for j in range(3):
        t=np.unique(P[:,j]);step.append(float(np.median(np.diff(t))))
    ix=np.rint((P-P.min(0))/step).astype(int)
    vol=np.zeros(ix.max(0)+1,bool);vol[tuple(ix.T)]=True
    P=P[(vol&~binary_erosion(vol))[tuple(ix.T)]]
    cw=np.zeros((len(P),3));sw=np.zeros(len(P))
    for k in ids:
        c,im,mk=lightcam(F,k,320); w0,h0=c[-1]
        proj,z=project(P,c[:4]);x,y=np.rint(proj).astype(int).T
        j=np.flatnonzero((x>=0)&(x<w0)&(y>=0)&(y<h0)&(z>0))
        j=j[mk[y[j],x[j]]]
        dep=np.full(h0*w0,np.inf,np.float32);np.minimum.at(dep,y[j]*w0+x[j],z[j])
        dep=minimum_filter(dep.reshape(h0,w0),size=5)
        j=j[z[j]<=dep[y[j],x[j]]+.055*bw]
        cw[j]+=im[y[j],x[j]];sw[j]+=1
    ix0=np.flatnonzero(sw>=1)
    p=P[ix0];rgb=cw[ix0]/sw[ix0,None]
    vx=np.floor((p-P.min(0))/(.045*bw)).astype(int)
    _,inv=np.unique(vx,axis=0,return_inverse=True)
    div=np.bincount(inv)
    center=np.stack([np.bincount(inv,weights=p[:,j])/div for j in range(3)],1)
    color=np.stack([np.bincount(inv,weights=rgb[:,j])/div for j in range(3)],1)
    return center,color
def show(view,sc,cam0):
    X,C,bw=sc
    R,T,F,P,wh=cam0
    rend.poses={view:(R,T,np.r_[wh,F,P])}
    rend.xyz=X;rend.alpha=np.full(len(X),.64)
    rend.cov=np.repeat(np.eye(3)[None]*(.037*bw)**2,len(X),axis=0)
    rend.sh=np.zeros((len(X),16,3),np.float32);rend.sh[:,0]=(C-.5)/.28209479177387814
    return rend.render(view)[:2]
def xyzsolve(ids,F):
    mats=[];ct=[]
    for k in ids:
        f=F[k];rr,t,fo,pp=cam(f)
        y,x=np.where(getmask(f));u=np.array([x.mean(),y.mean()])+.5
        ray=np.r_[(u-pp)/fo,1.]@rr;ray/=np.linalg.norm(ray)
        mats.append(np.eye(3)-np.outer(ray,ray));ct.append(-t@rr)
    mat=np.stack(mats)
    return np.linalg.solve(mat.sum(0),np.einsum('nij,nj->i',mat,np.array(ct)))
def select(F,narrow,held):
    center=xyzsolve(narrow,F)
    pool=[]
    for k in sorted(F):
        if k in held: continue
        q=F[k]
        try:
            mask=np.asarray(pic(q['mask']['path']).convert('L').resize((144,84)))>127
        except (FileNotFoundError,KeyError):continue
        y,x=np.where(mask)
        if len(x) and x.min()>1 and x.max()<142 and y.min()>1 and y.max()<82 and .015<mask.mean()<.64:
            pool.append(k)
    def direction(k):
        R,T,*_=cam(F[k]); rel=-T@R-center
        return rel/np.linalg.norm(rel)
    uv={k:direction(k) for k in set(pool)|set(narrow)}
    def occ(k,s):return (float(min(np.arccos(np.clip(uv[k]@uv[j],-1,1)) for j in s)), -k)
    P=[narrow[0]]
    for _ in range(11):
        P.append(max((k for k in pool if k not in P),key=lambda k:occ(k,P)))
    assert len(set(P))==12 and not set(P)&set(held)
    def stats(J):
        D0=np.stack([uv[k] for k in J])
        u=np.stack([uv[k] for k in pool])
        return {'max_pair_deg':float(np.degrees(np.arccos(np.clip(D0@D0.T,-1,1))).max()),
                'mean_camera_gap_deg':float(np.degrees(np.arccos(np.clip(u@D0.T,-1,1))).min(axis=1).mean())}
    return {'Narrow 6':narrow,'Wide 6':P[:6],'Wide 12':P},stats
report={}; frames={}
for sid,(narrow,held) in config.items():
    F={f['frame_number']:f for f in annotations if f['sequence_name']==sid}
    menus,angle=select(F,narrow,held)
    rec={}
    for key,viewlist in menus.items():
        print('START',sid,key,viewlist,angle(viewlist),flush=True)
        try:
            g=scaffold([F[k] for k in viewlist])
            pp,cc=baseline(F,viewlist,g); sz=float(g['body_width'])
            rec[key]=dict(n=len(pp),count=len(viewlist),ids=viewlist,hull=len(g['hull']),angular=angle(viewlist),sc=(pp,cc,sz))
        except (AssertionError,ValueError) as e:
            rec[key]=dict(status='initial hull failed',ids=viewlist,angular=angle(viewlist),error=str(e))
        print('BUILT',sid,key,{k:x for k,x in rec[key].items() if k!='sc'},flush=True)
    frames[sid]={}
    for v in held:
        c0,gt,fg=lightcam(F,v,360)
        vis={'CO3D photo':gt}
        for key,q in rec.items():
            if 'sc' not in q:continue
            rgb,aa=show(v,q['sc'],c0)
            m=aa>.5
            q.setdefault('heldout',{})[v]=dict(iou=float((m&fg).sum()/(m|fg).sum()),coverage=float(m[fg].mean()),
                spill=float((m&~fg).sum()/fg.sum()),rgb_mae=float(np.abs(rgb.clip(0,1)-gt)[fg].mean()))
            vis[key]=rgb.clip(0,1)
        frames[sid][v]=vis
    report[sid]={}
    for key,q in rec.items():
        sc=q.pop('sc',None)
        if sc is not None:
            q['mean']={m:float(np.mean([x[m] for x in q['heldout'].values()])) for m in ('iou','coverage','spill','rgb_mae')}
            np.savez_compressed(out/(sid+'_'+key.replace(' ','_')+'.npz'),xyz=sc[0],rgb=sc[1],width=sc[2],frames=q['ids'])
        report[sid][key]=q
    print('MEAN',sid,json.dumps({k:q.get('mean',q.get('status')) for k,q in rec.items()}),flush=True)
rows=[(sid,k) for sid,(_,hh) in config.items() for k in (hh[1],hh[2],hh[4])]
cols=['CO3D photo','Narrow 6','Wide 6','Wide 12']
W0,H0=365,248
canvas=Image.new('RGB',(W0*4,H0*len(rows)),'white');dd=ImageDraw.Draw(canvas)
for i,(sid,k) in enumerate(rows):
    for j,nm in enumerate(cols):
        key=sid.split('_')[0]
        d0=report[sid].get(nm,{}).get('heldout',{}).get(k,{}).get('iou')
        label=f'{key} | Frame {k} | {nm}'+(f' | IoU {d0:.3f}' if d0 is not None else '')
        dd.text((j*W0+6,i*H0+8),label,fill='black')
        im=frames[sid][k].get(nm)
        if im is None:continue
        a=Image.fromarray(np.uint8(im*255+.5));a.thumbnail((W0-4,H0-25))
        canvas.paste(a,(j*W0+(W0-a.width)//2,i*H0+23+(H0-25-a.height)//2))
canvas.save(out/'toybus_6_vs_12_same_camera.png')
(out/'toybus_6_vs_12_metrics.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print('DONE',flush=True)
