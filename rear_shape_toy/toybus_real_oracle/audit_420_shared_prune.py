"""Common source-protected occluder ablation on the two frozen replacement rears."""
from pathlib import Path
from PIL import ImageFont
p=Path(__file__).resolve().parent
s=(p/'audit_420_rear_replacement_joined.py').read_text(encoding='utf8')
# Reuse the known registered cameras and renderer; no donor data or new geometry fitted.
exec(compile(s[:s.index('H0=to_local(g[')],str(p/'audit_420_rear_replacement_joined.py'),'exec'))
H0=to_local(g['hull'])
zlo,zhi=np.quantile(H0[:,2],[.03,.975]); xl,xh=np.quantile(H0[:,0],[.06,.94]); yl,yh=np.quantile(H0[:,1],[.13,.91])
zc=np.quantile(H0[(H0[:,1]>yl)&(H0[:,1]<yh)&(abs(H0[:,0]-(xl+xh)/2)<.40*(xh-xl)),2],.952)
replacement_code=(p/'audit_420_rear_replacement_joined.py').read_text(encoding='utf8')
cs=replacement_code[replacement_code.index('def rear_cam('):replacement_code.index('back={k:')]
exec(cs)
dest=root/'replacement_joined'
prev=json.loads((dest/'metrics.json').read_text())
d=np.load(dest/'replacement.npz')
def get(k):return tuple(d[k+'_'+c] for c in ('xyz','rgb','alpha','cov'))
fixed=get('fixed');n=len(fixed[0]);new={k:get(k) for k in ('upright','sloped')}
assert all(v['pass_all'] for v in prev['variants'].values()) and prev['inputs']==ids
cut=prev['cut']; oldz=to_local(fixed[0])[:,2]
def make(mult,name):
    rest=(fixed[0],fixed[1],fixed[2]*mult,fixed[3])
    return mix(rest,new[name])
def trace(q,ca,sc):
    rgb,a,l,_=dr(q,sc,ca); return rgb,a,l
full=np.ones(n)
sources={}
src_risk=np.zeros(n)
# Measure existing contribution from all six input cameras, taking the larger of both shapes.
for name in new:
    for k,(ca,gt,mask,_,_) in front.items():
        rgb,al,ls=trace('src'+str(k),ca,make(full,name))
        sources[(name,k)]=(rgb,al,mask)
        for j,sl,_,tc,_ in ls:
            if j>=n:continue
            m=mask[sl]
            src_risk[j]=max(src_risk[j],float(tc[m].sum())/max(1,int(mask.sum())))
# For each rear ray, accumulate the new patch behind each existing point, back to front.
# The screen weights approximate the patch visibility recovered by reducing the old opacity.
signal=np.zeros(n)
occupied={}
base_rr={}
for name in new:
    for k,ca in vc.items():
        rgb,al,ll=trace('before'+str(k),ca,make(full,name))
        base_rr[name,k]=(rgb,al)
        _,ap,lp=trace('patch'+str(k),ca,new[name])
        signal_patch=np.zeros_like(ap)
        for _,sl,_,tc,_ in lp:signal_patch[sl]+=tc
        occupied[name,k]=signal_patch
        behind=np.zeros_like(al)
        recovery=np.zeros(n)
        for j,sl,aa,tc,_ in reversed(ll):
            if j>=n:behind[sl]+=tc
            else:
                recovery[j]+=float((behind[sl]*(aa/(1-aa).clip(.025))*(signal_patch[sl]>.09)).sum())
        signal+=recovery/max(1,int((signal_patch>.09).sum()))
# Rear locality and low observed contribution are mandatory. Selection is common to both variants.
eligible=(oldz>cut-.16*bw)&(signal>1e-8)&(fixed[2]>.02)
risk_hard=src_risk<.00042
rank=signal/(.000010+src_risk)
order=np.flatnonzero(eligible&risk_hard)
order=order[np.argsort(rank[order])[::-1]]
print('CANDIDATES',len(order),'max_score',float(signal.max()),flush=True)
assert len(order)>4
roi={k:(np.maximum(occupied['upright',k],occupied['sloped',k])>.10) for k in vc}
def paired(frames):
    vals={}
    for k in vc:
        a=frames['upright',k][1]>.50;b=frames['sloped',k][1]>.50
        xy=roi[k]
        ax=float((a^b).sum()/max(1,(a|b).sum()))
        rr=float((a^b)[xy].sum()/max(1,(a|b)[xy].sum()))
        vals[str(k)]=dict(full=ax,rear=rr)
    return vals
def delta_region(frames):
    vals={}
    for k in vc:
        a=frames['upright',k][1];b=frames['sloped',k][1];mask=roi[k]
        vals[str(k)]=float(abs(a-b)[mask].mean()) if mask.any() else 0.
    return vals
before_cont={}
for name in new:
    vs=[]
    for k,ca in vc.items():
        _,al,ll=trace('mass'+str(k),ca,make(full,name))
        sig=sum(float(tc.sum()) for j,sl,aa,tc,_ in ll if j>=n)
        vs.append(sig/float(occupied[name,k].sum()))
    before_cont[name]=vs
base=paired(base_rr)
out=root/'prune_occluders';out.mkdir(exist_ok=True)
allruns=[]
for count,beta in [(24,0),(70,0),(150,0),(270,.22)]:
    take=order[:count]
    if len(take)<count and any(r[0]['n']==len(take) for r in allruns):continue
    mult=np.ones(n);mult[take]=beta
    checks={}
    for name in new:
        sc=make(mult,name); met,passed=guard(sc);dd=[]
        for k,(ca,t,mask,_,_) in front.items():
            rgb,al=render(k,sc,ca)
            oldrgb,oldal,_=sources[(name,k)]
            dd.append([float(abs(rgb-oldrgb)[mask].mean()),float(np.maximum(oldal[mask]-al[mask],0).mean())])
        checks[name]=dict(guard=passed,stats=met,max_source_change=np.max(dd,0).tolist())
    frames={}
    cov={}
    for name in new:
        gain=[]; holes=[]
        for k,ca in vc.items():
            rgb,al,ll=trace('after'+str(k),ca,make(mult,name))
            frames[name,k]=(rgb,al)
            gain.append(sum(float(tc.sum()) for j,sl,aa,tc,_ in ll if j>=n)/float(occupied[name,k].sum()))
            inside=occupied[name,k]>.45
            holes.append(float((al[inside]<.50).mean()-(base_rr[name,k][1][inside]<.50).mean()) if inside.any() else 0.)
        cov[name]=dict(retained=gain,excess_holes=holes)
    vv=paired(frames)
    safe=all(v['guard'] and v['max_source_change'][0]<=.003 and v['max_source_change'][1]<=.005 for v in checks.values())
    safe=safe and all(max(r['excess_holes'])<=.015 for r in cov.values())
    rec=dict(n=len(take),alpha_multiplier=beta,checks=checks,visible=cov,silhouette=vv,rear_alpha_delta=delta_region(frames),safe=safe)
    allruns.append((rec,mult,frames));print('ARM',json.dumps(rec),flush=True)
runs=[r for r in allruns if r[0]['safe']]
best=max(runs or allruns,key=lambda arm:np.mean([arm[0]['silhouette'][str(k)]['rear'] for k in (-78,-48,48,78)]))
res,mult,fv=best
gray=lambda sc:(sc[0],np.repeat([[.68,.69,.71]],len(sc[0]),axis=0),sc[2],sc[3])
fig=Image.new('RGB',(1200,850),'#f7f9fc')
dm=ImageDraw.Draw(fig)
ft=lambda n:ImageFont.truetype(r'C:\Windows\Fonts\segoeui.ttf',n)
dm.text((19,12),'420 | Removing shared rear occluders',font=ft(29),fill='#153552')
dm.text((19,55),f'Same two hidden shapes. {res["n"]} existing Gaussians attenuated on both. No NCSN retraining.',font=ft(16),fill='#405670')
for i,k in enumerate((-78,0,78)):
    ca=vc[k]
    q,z=project(to_world(H0[::5]),ca[:4]);x,y=q[z>0].T
    box=(max(0,int(x.min())-17),max(0,int(y.min())-17),min(ca[-1][0],int(x.max())+18),min(ca[-1][1],int(y.max())+18))
    for j,(name,pr) in enumerate([('upright',0),('sloped',0),('upright',1),('sloped',1)]):
        xx=j*300; yy=92+i*244
        sf=make(mult if pr else full,name)
        rgb,al=render(i,gray(sf),ca)
        im=Image.fromarray(np.uint8(rgb.clip(0,1)*255+.5)).crop(box)
        im.thumbnail((287,213))
        fig.paste(im,(xx+(300-im.width)//2,yy+26+(213-im.height)//2))
        dm.text((xx+13,yy),f'{name.capitalize()} | {"pruned" if pr else "before"} | {k:+} deg',font=ft(16),fill='#163552')
fig.save(out/'420_occluders.png')
(out/'metrics.json').write_text(json.dumps(dict(scene=TARGET571,inputs=ids,initial=base,initial_rear_alpha_delta=delta_region(base_rr),
  initial_contribution=before_cont,configurations=[q[0] for q in allruns],picked=res),indent=2))
np.savez_compressed(out/'shared_prune.npz',fixed_alpha_multiplier=mult,selected_ids=np.flatnonzero(mult<1),source_risk=src_risk,rear_blocking=signal)
print('DONE',json.dumps(res),flush=True)
