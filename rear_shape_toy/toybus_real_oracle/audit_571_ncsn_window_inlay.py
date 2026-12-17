"""Make NCSN window-layout differences readable by placing native 3D window glass and divider.
No held-out pixels are used to choose placement or opacity.
"""
from pathlib import Path
import sys,json
from scipy.ndimage import map_coordinates
here=Path(__file__).resolve().parent
source=(here/'render_571_ncsn_candidate_demo.py').read_text(encoding='utf-8')
exec(source[:source.index('def cam_at(')])
# scenes, par and exact accepted candidates from the already-delivered video.
# Give all variants the same sampling grid. Shapes and colors are decoded from the frozen NCSN samples.
bb=np.array([.12,.46]); tt=np.array([.88,.86])
GX,GY=np.meshgrid(np.linspace(bb[0],tt[0],59),np.linspace(bb[1],tt[1],31))
U=np.c_[GX.ravel(),GY.ravel()]
w1,h1=phi-plo
dx=w1*(tt[0]-bb[0])/58;dy=h1*(tt[1]-bb[1])/30
def covariance(mult):
    M=basis.T@np.diag([(mult*dx)**2,(mult*dy)**2,(.003*bw)**2])@basis
    return np.repeat(M[None],len(U),axis=0)
def layout(xy,v,m):
    return pattern(v,m,xy[:,0],xy[:,1])[0]
def pack(depth,alpha_,mult,select):
    X2=to_world(np.c_[plo+(phi-plo)*U,np.full(len(U),z0+depth*bw)])
    cols=[]; gate=[]
    for m,v in enumerate(par):
        _,ww,hh,yc,_,_,split,_,_=v
        x,y=U.T
        gg=layout(U,v,m)
        # Parent window rectangle support; even divider lies on the same full 3D facade.
        rect=band(x,.5-ww/2-.031,.5+ww/2+.031,.011)*band(y,yc-hh/2-.035,yc+hh/2+.035,.012)
        material=paint[None]*(1-gg[:,None])+np.array([.045,.053,.070])[None]*gg[:,None]
        opacity=rect*alpha_
        gate.append(opacity);cols.append(material)
    v=covariance(mult)
    return [mix(scene,(X2,c,a*select,v)) for scene,c,a in zip(scenes,cols,gate)],X2
def projection(ca,xy,dep):
    x=to_world(np.c_[plo+(phi-plo)*xy,np.full(len(xy),z0+dep*bw)])
    u,z=project(x,ca[:4]);return u
def pull(im,xy):
    return map_coordinates(im,[xy[:,1],xy[:,0]],order=1,mode='constant',cval=0)
def segment(v,L):
    _,ww,hh,yc,_,_,split,_,_=v
    # Matched horizontal profile: dark pane left/right vs center pillar.
    yy=np.linspace(yc-hh*.15,yc+hh*.15,10)
    def reg(xs):
        a,b=np.meshgrid(xs,yy);return np.c_[a.ravel(),b.ravel()]
    gap=max(.028,min(.12,float(L)))
    return reg(np.linspace(.5-gap*.28,.5+gap*.28,10)),reg(np.linspace(.5-.30*ww,.5-.16*ww,11)),reg(np.linspace(.5+.16*ww,.5+.30*ww,11))
GRAY=np.array([.299,.587,.114])
def readout(M, cams, depth):
    stats=[];GAP=par[1][6]
    for k,ca in cams.items():
        deltas=[];vals=[]
        for m in (0,1):
            rgb,_=render(k,M[m],ca)
            gray=rgb@GRAY
            c,l,r=segment(par[m],GAP)
            ys=[float(pull(gray,projection(ca,xx,depth)).mean()) for xx in (c,l,r)]
            vals.append(ys)
            deltas.append(ys[0]-(ys[1]+ys[2])/2)
        stats.append(dict(view=str(k),single_center_minus_side=deltas[0],twin_center_minus_side=deltas[1],twin_minus_single=deltas[1]-deltas[0],profile=vals))
    return stats
snap=readout(scenes,virt,0.)
def source_weight(models):
    risks=np.zeros((3,len(U)))
    for k,(ca,gt,fg,b,a) in front.items():
        for m,sc in enumerate(models):
            _,_,ll,_=dr(k,sc,ca)
            q=np.zeros(len(U));n0=len(scenes[m][0])
            for j,s0,op,tc,_ in ll:
                if j<n0:continue
                mask=fg[s0]
                q[j-n0]=(tc[mask].sum()+2.5*tc[~mask].sum())/max(1,int(fg.sum()))
            risks[m]=np.maximum(risks[m],q)
    r=risks.max(0)
    return r
summary=[];trials=[]
for depth_ in (0.,.025,.050):
    X,_=pack(depth_,.71,.79,1.)
    r=source_weight(X)
    rs=r[r>1.e-8]
    risk=np.clip(r/max(np.quantile(rs,.72),1.e-7),0,12) if len(rs) else r
    for lam in (1.25,3.5):
        f=np.exp(-lam*risk)
        for hyp in (.25,.48,.72):
            M,Px=pack(depth_,hyp,.79,f)
            # Keep color and input-silhouette checks identical to prior cases.
            # The renderer itself skips splats below this optical threshold. Drop them before guarded renders.
            M=[tuple(z[np.r_[np.ones(len(old[0]),bool),arm[2][len(old[0]):]>.006]] for z in arm) for old,arm in zip(scenes,M)]
            guards=[]
            for a in M:
                u0=guard(a); guards.append(u0)
                if not u0[1]: break
            if not all(t[1] for t in guards):
                summary.append(dict(depth=depth_,strength=hyp,attenuation=lam,passes=False,max_drift=np.max([z[0] for z in guards],0).tolist()))
                continue
            ss=readout(M,virt,depth_)
            # Candidate geometry is selected without withheld RGB, combine occupancy constraints and the change in split contrast.
            split=float(min(r0['twin_minus_single'] for r0 in ss))
            twin=float(min(r0['twin_center_minus_side'] for r0 in ss))
            score=.65*split+.35*twin-.13*depth_
            v=dict(depth=depth_,strength=hyp,attenuation=lam,passes=True,max_drift=np.max([z[0] for z in guards],0).tolist(),
                   readout=ss,score=score,source_hull_support=float(support(Px[f>.10]).mean()))
            summary.append(v);trials.append((v,M))
            print('WINDOW ARM',depth_,lam,hyp,round(split,4),round(twin,4),flush=True)
print('ARMS',len(summary),'PASS',len(trials),flush=True)
origscore=.65*min(q['twin_minus_single'] for q in snap)+.35*min(q['twin_center_minus_side'] for q in snap)
valid=[(v,M) for v,M in trials if v['source_hull_support']>=.95 and v['score']>origscore]
if valid:
    win0,M=max(valid,key=lambda q:q[0]['score'])
else:
    win0,M=None,scenes
print('WINDOW RESULT',json.dumps(dict(before=snap,selected=win0)),flush=True)
# Same-point regional probe on rear-held angles, read only after selection.
cams={}
for k in (29,52,45):
    assert k not in ids
    ca,gt,fg=lightcam(F0,k,500);cams[k]=ca
rs0=readout(scenes,cams,0.);rs1=readout(M,cams,0. if win0 is None else win0['depth'])
out0=last/'window_inlay';out0.mkdir(exist_ok=True)
info=dict(source=ids,held=list(cams),candidate_ids=idx,arms=summary,virtual_before=snap,selected=win0,held_before=rs0,held_after=rs1)
(out0/'metrics.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
print('WINDOW HELD',json.dumps(dict(before=rs0,after=rs1)),flush=True)
if win0:
    for m,sc in enumerate(M):
        n0=len(scenes[m][0])
        np.savez_compressed(out0/f'window_inlay_candidate_{m+1}.npz',xyz=sc[0][n0:],rgb=sc[1][n0:],alpha=sc[2][n0:],cov=sc[3][n0:])
w,h=210,162;rows0=[]
for k in (29,52,45):
    ca,gt,fg=lightcam(F0,k,500); rows0.append((f'Held {k:03}',ca,gt))
for k,ca in virt.items():
    rows0.append((f'Virtual {k:+}',ca,None))
vis0=[('Photo',None),('Before: single',scenes[0]),('Before: twin',scenes[1]),('After: single',M[0]),('After: twin',M[1]),('After: door',M[2])]
pane=Image.new('RGB',(w*len(vis0),h*len(rows0)),'white');pen=ImageDraw.Draw(pane)
for j,(label,ca,gt) in enumerate(rows0):
    vv,_=project(corners,ca[:4]);x,y=vv.T
    box=(max(0,int(x.min())-21),max(0,int(y.min())-20),min(ca[-1][0],int(x.max())+22),min(ca[-1][1],int(y.max())+21))
    for i,(tag,sc) in enumerate(vis0):
        pen.text((i*w+6,j*h+5),f'{label} | {tag}',fill='black')
        rgb=gt if sc is None else render(label,sc,ca)[0]
        if rgb is None:continue
        tile=Image.fromarray(np.uint8(np.clip(rgb,0,1)*255+.5)).crop(box)
        f=min((w-7)/tile.width,(h-22)/tile.height);tile=tile.resize((round(f*tile.width),round(f*tile.height)),Image.Resampling.BICUBIC)
        pane.paste(tile,(i*w+(w-tile.width)//2,j*h+20+(h-20-tile.height)//2))
pane.save(out0/'571_window_separation_comparison.png')
