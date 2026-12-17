"""Strict rear-hidden 571, native 3D Gaussian finish; geometry gate before diversity."""
from pathlib import Path
import sys
from scipy.ndimage import map_coordinates
from scipy.spatial.distance import pdist
from scipy.interpolate import RegularGridInterpolator
here=Path(__file__).resolve().parent
sys.argv=[sys.argv[0],'--level']
exec((here/'audit_571_input_only_rear_cap.py').read_text(encoding='utf-8').split(chr(10)+'gates={}',1)[0])
O=p/'pcn_ncsn'/'rear_completion_ablation';O.mkdir(exist_ok=True)
old=p/'pcn_ncsn'/'571_rear_opacity_guard_added.npz'
prior=np.load(old)
assert np.allclose(prior['xyz'],cap)
assert ids==[129,90,164,110,147,119]
front0={k:(*lightcam(F0,k),) for k in ids}
front={k:(ca,gt,m,*render(k,base,ca)) for k,(ca,gt,m) in front0.items()}
ax=basis[2];up=basis[1];side=basis[0];target=corners.mean(0)
virt={}
for ang in (-29,0,29):
    a=np.deg2rad(ang)
    v0=target+3.7*bw*(np.cos(a)*ax+np.sin(a)*side)+.12*bw*up
    zv=normalize(target-v0);xv=normalize(np.cross(zv,up));yv=np.cross(zv,xv)
    R=np.stack((xv,yv,zv));virt[ang]=(R,-R@v0,np.array([318.,318.]),np.array([185.,155.]),(370,310))
gold=base[1][(base[1][:,0]>.42)&(base[1][:,1]>.29)&(base[1][:,0]>1.5*base[1][:,2])]
assert len(gold)>15
paint=np.quantile(gold,.57,axis=0)
glass=paint*np.array([.28,.32,.47]); rubber=paint*np.array([.46,.48,.55]);lamp=np.array([.65,.11,.07])
def rgb_const(C,n):return np.repeat(C[None],n,axis=0)
def dr(k,S,ca):
    X,C,A,V=S; R,T,F,b,wh=ca
    rend.poses={k:(R,T,np.r_[wh,F,b])};rend.xyz=X;rend.alpha=A;rend.cov=V
    rend.sh=np.zeros((len(X),16,3),np.float32);rend.sh[:,0]=(C-.5)/.28209479177387814
    return rend.render(k,record=True)
def region(ca,inset=.14):
    ul=plo+(phi-plo)*inset;uu=phi-(phi-plo)*inset
    u=np.array([ul,[uu[0],ul[1]],uu,[ul[0],uu[1]]])
    q=to_world(np.c_[u,np.full(4,z0)])
    vv,_=project(q,ca[:4])
    a=Image.new('L',ca[-1]);ImageDraw.Draw(a).polygon([tuple(v) for v in vv],fill=255)
    return np.asarray(a)>0
def vis(k,sc,ca):
    rgb,aa,ll,c=dr(k,sc,ca)
    v=np.zeros_like(aa)
    for j,sl,arr,tc,_ in ll:
        if j>=len(base[0]):v[sl]+=tc
    return v
def guard(sc):
    m=[]
    for k,(ca,gt,fg,b,a) in front.items():
        x,y=render(k,sc,ca)
        # Source only: preserve observed pixels as well as foreground RGB error and outside alpha.
        m.append([np.abs(x-b)[fg].mean(),max(0,(y-a)[~fg].mean()),(np.abs(x-gt)-np.abs(b-gt))[fg].mean()])
    v=np.max(m,axis=0)
    return v.tolist(),bool((v<=np.array([.008,.0008,.003])).all())
def visibility(sc):
    q=[]
    for ang,ca in virt.items():
        r=region(ca)
        v=vis('virt'+str(ang),sc,ca)
        q.append([float(v[r].mean()),float((v[r]>=.45).mean())])
    return np.asarray(q)
def make(P,C,A,V,b0=base):return mix(b0,(P,C,A,V))
legacy=make(cap,rgb_const(paint,len(cap)),prior['alpha'],prior['cov'])
lguard,lp=guard(legacy);lvis=visibility(legacy)
print('LEGACY',lguard,lp,lvis.tolist(),flush=True)
W=float(phi[0]-plo[0]);H=float(phi[1]-plo[1])
UV0=grid(plo,phi,35,37)
P=to_world(np.c_[UV0,np.full(len(UV0),z0)])
u=(UV0-plo)/(phi-plo)
a0=.83*np.clip(np.min(np.c_[u,1-u],axis=1)/.13,.20,1.)
dx,dy=W/34,H/36
CV=basis.T@np.diag([(.74*dx)**2,(.74*dy)**2,(.005*bw)**2])@basis
V=np.repeat(CV[None],len(P),axis=0)
# Shared targeted attenuation for old rear points only if EACH source attributes negligible opacity to them.
risk0=np.zeros(len(base[0]))
for k,(ca,gt,fg,_,_) in front.items():
    _,_,layers,_=dr(k,base,ca)
    for j,sl,_,tc,_ in layers:risk0[j]=max(risk0[j],float(tc.sum()))
xyzlocal=to_local(base[0]); frac=(xyzlocal[:,:2]-plo)/(phi-plo)
eligible=(np.min(np.c_[frac,1-frac],axis=1)>=0)&(np.abs(xyzlocal[:,2]-z0)<.15*bw)&(risk0<1.8)
bc=(base[0],base[1],base[2]*np.where(eligible,.36,1.),base[3])
# First estimate where this new geometry would actually be visible in the given photographs.
risk=np.zeros(len(P))
for k,(ca,gt,fg,b,a) in front.items():
    _,_,layers,_=dr(k,make(P,rgb_const(paint,len(P)),a0,V),ca)
    q=np.zeros(len(P))
    for j,sl,op0,tc,_ in layers:
        if j<len(base[0]):continue
        inside=fg[sl]
        q[j-len(base[0])]=(tc[inside].sum()+2.6*tc[~inside].sum())/max(1,int(fg.sum()))
    risk=np.maximum(risk,q)
nz=risk[risk>1e-9]; sig=np.quantile(nz,.66)
risk=np.clip(risk/sig,0,8)
candidates=[]
for oldarm,b0 in [('fixed',base),('local trim',bc)]:
    for lam in (0,.35,.8,1.55,2.7):
        for fac in (1.,.78,.57):
            A=a0*np.exp(-lam*risk)*fac
            # Guard both body paint and a deliberately dark complete panel.
            # The dark panel is a stress test, not a possible generated bus.
            sc=make(P,rgb_const(paint,len(P)),A,V,b0)
            dark=make(P,rgb_const(glass,len(P)),A,V,b0)
            vg,ok=guard(sc);dg,dk=guard(dark)
            if not (ok and dk):
                candidates.append(dict(old=oldarm,lambda_=lam,factor=fac,pass_guard=False,guard=vg,dark_guard=dg))
                continue
            vv=visibility(sc)
            candidates.append(dict(old=oldarm,lambda_=lam,factor=fac,pass_guard=True,guard=vg,dark_guard=dg,vis=vv.tolist()))
passing=[q for q in candidates if q['pass_guard']]
contract={'scene':TARGET571,'sources':ids,'eval_after_freeze':held,'native_gaussians':True,'legacy_guard':lguard,
    'legacy_vis':lvis.tolist(),'eligible_old_trim':int(eligible.sum()),'candidates':candidates,
    'strong_new_layer_tc':.45,'gate_min_coverage_each_virtual_view':.50}
if not passing:
    (O/'metrics.json').write_text(json.dumps(contract,indent=2),encoding='utf-8')
    raise SystemExit('No dense geometry passes source preservation.')
winner=max(passing,key=lambda d:(min(a[1] for a in d['vis']),np.mean([a[0] for a in d['vis']]),d['old']=='fixed'))
print('WIN GEOMETRY',winner,flush=True)
b0=bc if winner['old']=='local trim' else base
A=a0*np.exp(-winner['lambda_']*risk)*winner['factor']
contract['winner']=winner
contract['geometry_pass']=bool(min(a[1] for a in winner['vis'])>=.5)
np.savez_compressed(O/'shared_cap.npz',xyz=P,alpha=A,cov=V,base_alpha=b0[2],paint=paint)
# A no-gate result is a diagnosis, not a successful completion. Still run the controlled render
# so we can separate lack of useful proposals from changes being suppressed by the geometry.
from heldout_ncsn_pilot import Net,sample,DEV
import torch
# Reuse the procedural teacher and checkpoint. No target 571 rear pixels or depth.
proc=(here/'rear426_layout_ncsn.py').read_text(encoding='utf-8')
exec(proc[proc.index("styles=("):proc.index("g0=torch.as_tensor")])
exec(proc[proc.index('def continuous_stats('):proc.index('bank=draw(feat,59427)')])
exec(proc[proc.index('def logistic('):proc.index('def rgbfor(')])
model=Net(9,2,True).to(DEV)
ck=here/'rear426_layout_ncsn'/'procedural_layout_score.pth'
model.load_state_dict(torch.load(ck,map_location=DEV,weights_only=True)['weights']);model.eval()
feat=np.array([np.clip((H/bw-.95)/.35,-1,1),np.clip((paint[1]/paint[0]-.72)/.25,-1,1)])
bank=draw(feat,91345,48)
UV=UV0.copy()
ux,uy=u.T
def decode(v,m,x=ux,y=uy):
    aa,bb,rr,uu,ee=pattern(v,m,x,y)
    return aa,bb,rr,uu,ee
def colors(v,m):
    g,l,r,t,e=decode(v,m)
    def blend(a,b,q):return a*(1-q[:,None])+b*q[:,None]
    out=rgb_const(paint,len(P))
    for col,weight in [(rubber,.66*r),(rubber,.48*t),(rubber,.72*e),(glass,.96*g),(lamp,.93*np.clip(2.4*l,0,1))]:
        out=blend(out,col,weight)
    return np.clip(out,0,1)
blank=make(P,rgb_const(paint,len(P)),A,V,b0)
blankviews={ang:render('blank'+str(ang),blank,ca)[0] for ang,ca in virt.items()}
# Predeclare a semantic survival test using rendered luminance and red chroma deltas
# in each projected 3D window/lamp footprint against an identical unpainted cap.
Ygray=np.array([.299,.587,.114])
atlas=np.c_[u,np.ones(len(u))]
def rendered_check(sc,vg,vl):
    out=[]
    for ang,ca in virt.items():
        rgb,a=render('candidate'+str(ang),sc,ca)
        delta=rgb-blankviews[ang]; uvp,_=project(P,ca[:4]); xx,yy=uvp.T
        win=map_coordinates(-(delta@Ygray),[yy,xx],order=1,mode='constant',cval=0)
        red=map_coordinates(delta[...,0]-.5*(delta[...,1]+delta[...,2]),[yy,xx],order=1,mode='constant',cval=0)
        fm=(vg>.55);fl=(vl>.22)
        w=float(win[fm].mean()) if fm.any() else 0.
        l=float(red[fl].mean()) if fl.any() else 0.
        # Continuously measured rendered masks, never inferred from latent IDs.
        out.append((w,l,np.r_[win>.105,red>.075]))
    return out
options={}; tally={}
for name in ('Mean','Gaussian','Procedural mixture','NCSN'):
    ZZ=bank[name][:1] if name=='Mean' else bank[name]
    modes,valid=continuous_stats(ZZ,feat)
    variants=[]
    for i,(v,m,ok) in enumerate(zip(ZZ,modes,valid)):
        sc=make(P,colors(v,m),A,V,b0);vguard,vok=guard(sc)
        gg,ll,*_=decode(v,m); marks=rendered_check(sc,gg,ll)
        seen=bool(min(t[0] for t in marks)>.105 and min(t[1] for t in marks)>.065)
        variants.append(dict(i=int(i),mode=int(m),prior_valid=bool(ok),pass_guard=vok,render_visible=seen,
            scores=[[float(t[0]),float(t[1])] for t in marks],_mask=marks[1][2]))
    kept=[x for x in variants if x['prior_valid'] and x['pass_guard'] and x['render_visible']]
    masks=np.stack([a['_mask'] for a in kept]) if kept else np.empty((0,2*len(P)),bool)
    dv=float(np.mean(pdist(masks.astype(bool),metric='jaccard'))) if len(masks)>1 else None
    select={}
    for a in kept:
        select.setdefault(a['mode'],a['i'])
    options[name]=(variants,select)
    tally[name]=dict(total=len(ZZ),valid=int(valid.sum()),guard=count_true if False else sum(a['pass_guard'] for a in variants),
       visible=sum(a['render_visible'] for a in variants),usable=len(kept),modes=sorted(select),
       rendered_pairwise_mask_distance=dv)
    print('LAYOUT',name,tally[name],flush=True)
    np.savez_compressed(O/(name.lower().replace(' ','_')+'_samples.npz'),parameters=ZZ,modes=modes,valid=valid)
contract['tally']=tally
contract['records']={name:[{k:v for k,v in q.items() if k!='_mask'} for q in xs] for name,(xs,_) in options.items()}
contract['model']='426 procedural-layout score checkpoint; synthetic bus-window and lamp grammar'
# Heldout rear RGB is only read here, after geometry and candidate decisions.
cols={'Base 3DGS':base,'Shared bare panel':blank}
for name in ('Procedural mixture','NCSN'):
    records,chosen=options[name]
    if not chosen:chosen={records[0]['mode']:0}
    for m,i in sorted(chosen.items()):
        tag=('NCSN' if name=='NCSN' else 'Template')+f' {m+1}'
        C=colors(bank[name][i],m);cols[tag]=make(P,C,A,V,b0)
photoids=[29,52,45]; assert not set(photoids)&set(ids)
metrics_actual={}
poly=json.loads((p/'pcn_ncsn'/'571_actual_rear_diagnosis.json').read_text(encoding='utf-8'))
viewrows=[]
for k in photoids:
    ca,gt,fg=lightcam(F0,k)
    mk=Image.new('L',ca[-1]);ImageDraw.Draw(mk).polygon([tuple(x) for x in poly[str(k)]['manual_polygon']],fill=255)
    roi=(np.asarray(mk)>0)&fg
    rg={}
    for name,sc in cols.items():
        x,y=render(k,sc,ca);rg[name]=x
    y,x=np.where(roi)
    box=(max(0,x.min()-16),max(0,y.min()-16),min(fg.shape[1],x.max()+17),min(fg.shape[0],y.max()+17))
    vv=vis(k,blank,ca)
    vl=vis(k,legacy,ca)
    metrics_actual[k]={'legacy_visible_layer_fraction':float((vl[roi]>=.45).mean()),
       'new_visible_layer_fraction':float((vv[roi]>=.45).mean()),
       'new_mean_layer_weight':float(vv[roi].mean())}
    viewrows.append((f'Held {k:03}',box,dict(rg,Photo=gt)))
for ang,ca in virt.items():
    im={name:render('demo'+str(ang),sc,ca)[0] for name,sc in cols.items()}
    xy,_=project(corners,ca[:4]);x,y=xy.T
    box=(max(0,int(x.min())-26),max(0,int(y.min())-26),min(ca[-1][0],int(x.max())+27),min(ca[-1][1],int(y.max())+27))
    viewrows.append((f'Virtual {ang:+}',box,im))
contract['actual_diagnostic']=metrics_actual
print('ACTUAL',json.dumps(metrics_actual),flush=True)
(O/'metrics.json').write_text(json.dumps(contract,indent=2),encoding='utf-8')
names=['Photo',*cols]
w,hh=170,155
board=Image.new('RGB',(w*len(names),hh*len(viewrows)),'white');pen=ImageDraw.Draw(board)
for j,(tag,box,items) in enumerate(viewrows):
    for i,name in enumerate(names):
        pen.text((i*w+4,j*hh+5),f'{tag} | {name}',fill='black')
        if name not in items:continue
        tile=Image.fromarray(np.uint8(np.clip(items[name],0,1)*255+.5)).crop(box)
        scale=min((w-5)/tile.width,(hh-20)/tile.height)
        tile=tile.resize((round(tile.width*scale),round(tile.height*scale)),Image.Resampling.BICUBIC)
        board.paste(tile,(i*w+(w-tile.width)//2,j*hh+18+(hh-18-tile.height)//2))
board.save(O/'571_rear_completion_comparison.png')
