"""426 roof spill: per-splat attribution, opacity vs direction-only covariance. Preserve texture layer."""
from pathlib import Path
import json,csv,hashlib
from PIL import Image,ImageDraw
from scipy.ndimage import distance_transform_edt,binary_erosion,binary_dilation
from scipy.spatial import ConvexHull
h=Path(__file__).resolve().parent
exec((h/'closure426_rear_seams.py').read_text(encoding='utf-8').split('guards={')[0])
out=h/'hidden426_spill_trim';out.mkdir(exist_ok=True)
hidden=h/'hidden426_detail'; q=hidden/'frozen_hidden_detail.npz'
meta0=json.loads((hidden/'summary.json').read_text())
assert hashlib.sha256(q.read_bytes()).hexdigest()==meta0['sha']
d=np.load(q,allow_pickle=False)
X0,A0,C0,S0=[d[k] for k in ('xyz','alpha','cov','sh')]
N=len(X0)
P,pa,cv=d['stamp_xyz'],d['stamp_alpha'],d['stamp_cov']
sr=np.zeros((len(P),16,3),np.float32);sr[:,0]=(d['rear_A']-.5)/.28209479177387814
X,A,C,S=np.r_[X0,P],np.r_[A0,pa],np.r_[C0,cv],np.r_[S0,sr]
B=w['body'](X0)
oid=np.arange(N)
bb=(world(np.eye(3))-world(np.zeros(3)))/unit
scene=(X,A,C,S)
ct=np.array([.5,.5,.65])
def nav(loc,look,wh=(440,320),focal=355):
    cam=world(np.asarray(loc));forward=world(np.asarray(look))-cam;forward/=np.linalg.norm(forward)
    right=np.cross(forward,bb[1]);right/=np.linalg.norm(right)
    R=np.array([right,np.cross(forward,right),forward]);return R,-cam@R.T,[*wh,focal,focal,wh[0]/2,wh[1]/2]
fit={'fit_rear':(.50,.74,L+2.75),'fit_side':(-3.7,.79,.49),
     'fit_oblique':(-2.78,1.62,L+2.0),'fit_overhead':(.22,4.8,1.01)}
virtual={'alt_rear':(.88,.62,L+2.62),'alt_oblique':(-2.5,1.03,L+1.68),
         'alt_side':(-3.81,.95,1.04),'alt_overhead':(-.32,4.75,1.43)}
for k,loc in {**fit,**virtual}.items():m.poses[k]=nav(loc,ct)
def render(v,arr,record=False):
    m.xyz,m.alpha,m.cov,m.sh=arr
    try:return m.render(v,record=record)
    finally:
        for k,z in original.items():setattr(m,k,z)
def project(v,P):
    R,T,K=m.poses[v];q=P@R.T+T
    return q[:,:2]/q[:,2,None]*K[2:4]+K[4:6]-.5
def polys(v,poly):
    K=m.poses[v][2]; uv=project(v,world(np.asarray(poly)))
    vv=ConvexHull(uv).vertices
    im=Image.new('L',(int(K[0]),int(K[1])));ImageDraw.Draw(im).polygon([tuple(a) for a in uv[vv]],fill=255)
    return np.asarray(im)>127
# Envelope derived from input alignment only. Protect the entire color-texture panels separately.
body_env=[[x,y,z] for x in (-.025,1.025) for y in (-.28,1.015) for z in (-.46,L+.042)]
body_env += [[x,y,z] for x in (.045,.98) for y in (-.18,.72) for z in (-1.22,-.46)]
roof=[[x,y,z] for x in (.01,.99) for y in (.83,1.01) for z in (-.5,L+.05)]
roof_inner=[[x,.98,z] for x in (.11,.91) for z in (-.32,L-.12)]
rear=[[x,y,L+.027] for x in (.08,.93) for y in (.20,.89)]
side=[[.03,y,z] for y in (.23,.87) for z in (-.13,L-.15)]
know={v:m.inputs(v) for v in train}
def regs(v,M=None):
    p0=polys(v,body_env) if M is None else M
    a=polys(v,roof)
    d1,nei=distance_transform_edt(~p0,return_indices=True)
    dt=distance_transform_edt(~a)
    # Exclude wheels/ground and unrelated bottom silhouette; include diagonal roof trails.
    k=(d1>=3.2)&(dt<=.25*p0.shape[0])
    if M is not None:
        top=np.full(p0.shape[1],p0.shape[0],dtype=float)
        arr=np.where(p0)
        np.minimum.at(top,arr[1],arr[0])
        y=np.arange(p0.shape[0])[:,None]
        k&=(y<=np.minimum(top[None,:]+.22*p0.shape[0],np.quantile(arr[0],.68)+.08*p0.shape[0]))
    protect=polys(v,roof_inner)|polys(v,rear)|polys(v,side)
    protect&=binary_erosion(p0,iterations=3)
    return k,protect,nei
bg=np.zeros(N); fg=np.zeros(N); votes=np.zeros(N,int); dirs=np.zeros((N,3,3)); fit0={}
for v in [*fit,*train]:
    ref,M=know[v] if v in know else (None,None)
    R,T,K=m.poses[v];g,s,near=regs(v,M)
    I,F,layers,_=render(v,scene,True)
    fit0[v]=(I,F,g,s,M,ref)
    local=np.zeros(N)
    for i,sl,a,c,_ in layers:
        # Lower side, wheels, and every new detail splat are immutable.
        if i>=N or B[i,1]<.55:continue
        b=g[sl]
        k=float(c[b].sum()/max(1,g.sum()))
        if k<=1e-9:continue
        fg[i]+=float(c[s[sl]].sum()/max(1,s.sum()))
        bg[i]+=k;local[i]=k
        yy,xx=np.where(b)
        yp=yy+sl[0].start;xp=xx+sl[1].start
        offs=np.column_stack(((xp-near[1,yp,xp])/K[2],(yp-near[0,yp,xp])/K[3]))
        off=(offs*c[b,None]).sum(axis=0)/max(1e-9,c[b].sum())
        uu=off@R[:2]
        if np.linalg.norm(uu)>1e-7:
            uu/=np.linalg.norm(uu); dirs[i]+=k*np.outer(uu,uu)
    if local.max()>1e-8:votes+=local>=.045*local.max()
    print('ATTR',v,float(F[g].mean()),int((local>0).sum()),flush=True)
    del layers
ratio=bg/np.maximum(bg+.52*fg,1e-9)
outside=(B[:,1]>1.015)|((B[:,1]>.65)&((B[:,0]<-.035)|(B[:,0]>1.045)|(B[:,2]>L+.065)))
valid=(votes>=2)&(A0>.005)&(B[:,1]>.55)&(bg>1e-7)
rank=(bg*np.maximum(.14,ratio)**1.2).argsort()[::-1]
af=[int(i) for i in rank if valid[i] and (outside[i] or ratio[i]>.76)][:14]
wf=[int(i) for i in rank if valid[i] and i not in af][:16]
assert af or wf
# Outside/outlier centers get weight reduction; centers on the body get width reduction in a measured leak direction.
axis={}
for i in wf:
    a,V=np.linalg.eigh(dirs[i]); t=V[:,-1] if a[-1]>1e-10 else bb[1]
    axis[i]=t
print('IDS',[(i,np.round(B[i],3).tolist(),round(ratio[i],3)) for i in af],[(i,np.round(B[i],3).tolist(),round(ratio[i],3)) for i in wf],flush=True)
def model(opa=1.,width=1.):
    ap=A.copy();cp=C.copy()
    if af:ap[af]*=opa
    for i in wf:
        # Gaussian congruence transform preserves SPD; position/orientation of the retained
        # footprint center stays fixed. Compensate with no opacity boost.
        z=np.eye(3)+(width-1)*np.outer(axis[i],axis[i]);cp[i]=z@C[i]@z.T
    assert np.array_equal(ap[N:],A[N:]) and np.array_equal(cp[N:],C[N:])
    return X,ap,cp,S
choices={'Baseline':(1.,1.)}
if af:choices.update({'Opacity mild':(.35,1.),'Opacity strong':(.08,1.)})
if wf:choices.update({'Width mild':(1.,.64),'Width strong':(1.,.40)})
if af and wf:choices.update({'Combined mild':(.35,.64),'Combined strong':(.08,.40)})
def evalvec(base0,I,F):
    I0,F0,g,s,M,G=base0
    outside0=float(F0[g].mean());outside1=float(F[g].mean())
    delta=float((F[s]<.3).mean()-(F0[s]<.3).mean())
    diff=float(F0[s].mean()-F[s].mean())
    mae=None if M is None else float(np.abs(I.clip(0,1)-G)[M].mean()-np.abs(I0.clip(0,1)-G)[M].mean())
    holes=None if M is None else float((F[M]<.3).mean()-(F0[M]<.3).mean())
    return dict(spill=outside1,base_spill=outside0,coverage_loss=delta,inside_alpha_loss=diff,mae_delta=mae,whole_holes_delta=holes)
fitres={}
for k,(a,c) in choices.items():
    arr=model(a,c); results={}
    for v,base0 in fit0.items():
        rr=base0[:2] if k=='Baseline' else render(v,arr)[:2]
        results[v]=evalvec(base0,*rr)
    fitres[k]=results
    print('FIT',k,round(np.mean([r['spill'] for r in results.values()]),6),flush=True)
def good(rows):
    return max(x['coverage_loss'] for x in rows.values())<=.002 and max(x['inside_alpha_loss'] for x in rows.values())<=.012 and max(x['mae_delta'] for x in rows.values() if x['mae_delta'] is not None)<=.0014 and max(x['whole_holes_delta'] for x in rows.values() if x['whole_holes_delta'] is not None)<=.0020
oknames=[k for k,v in fitres.items() if good(v)]
def loss(k):
    q=fitres[k]
    return .65*np.mean([q[v]['spill']/max(.0001,q[v]['base_spill']) for v in fit])+.35*np.mean([q[v]['spill']/max(.0001,q[v]['base_spill']) for v in train])
chosen=min(oknames,key=loss)
a0,c0=choices[chosen];_,asafe,csafe,_=model(a0,c0)
frozen=out/'frozen_trim.npz'
np.savez_compressed(frozen,xyz=X,alpha=asafe,covariance=csafe,sh=S,orig_alpha=A,orig_cov=C,opacity_ids=af,width_ids=wf,source_sha=meta0['sha'],count_original=N,setting=np.array([a0,c0]))
print('FROZEN',chosen,json.dumps(choices),flush=True)
# Novel cameras are rendered after fixing parameters. Earlier known diagnostic 132 is labeled separately.
E=list(dict.fromkeys(meta['tested_views']+['000132.png']))
assert not set(E)&set(train)
pan={}
audit={}
shown=list(dict.fromkeys(['Baseline',next((k for k in oknames if k.startswith('Opacity')), 'Baseline'),next((k for k in oknames if k.startswith('Width')), 'Baseline'),chosen]))
for v in [*virtual,*E]:
    if v in E:G,M=m.inputs(v)
    else:G=M=None
    r0,f0=render(v,scene)[:2]
    g,s,nea=regs(v,M)
    entry=(r0,f0,g,s,M,G)
    audit[v]={}; pics={}
    for k in list(dict.fromkeys([*shown,chosen])):
        I,F=(r0,f0) if k=='Baseline' else render(v,model(*choices[k]))[:2]
        audit[v][k]=evalvec(entry,I,F)
        audit[v][k]['spill_over_05']=float((F[g]>.05).mean())
        pics[k]=I
    if v in ['alt_rear','alt_oblique','alt_side','alt_overhead','000132.png']:
        if G is not None:pics['Reference']=G
        pan[v]=pics
    print('AUDIT',v,round(audit[v]['Baseline']['spill'],5),round(audit[v][chosen]['spill'],5),flush=True)
j=dict(choice=chosen,settings=choices,passed=oknames,opacity_ids=af,width_ids=wf,width_directions={k:a.tolist() for k,a in axis.items()},fit=fitres,
       audit=audit,frozen_sha=hashlib.sha256(frozen.read_bytes()).hexdigest(),
       scope='426 case study, six input silhouettes plus virtual envelope for selecting; actual previous evaluation images read only after freezing; detail stamp untouched; all xyz and SH fixed')
(out/'summary.json').write_text(json.dumps(j,indent=2),encoding='utf-8')
WID,HEI=355,262
im=Image.new('RGB',(WID*len(shown),HEI*len(pan)),'white');D0=ImageDraw.Draw(im)
for i,(v,rs) in enumerate(pan.items()):
    for j,k in enumerate(shown):
        x=j*WID;y=i*HEI;D0.text((x+6,y+4),v+' | '+k,fill='black');rr=Image.fromarray(np.uint8(rs[k].clip(0,1)*255+.5));rr.thumbnail((WID,HEI-22));im.paste(rr,(x+(WID-rr.width)//2,y+19))
im.save(out/'spill_comparison.jpg',quality=94)
print('FINISH',chosen,flush=True)
