from pathlib import Path
from PIL import ImageFont
root0=Path(__file__).resolve().parent
code0=(root0/'audit_442_paper_pilots.py').read_text(encoding='utf8')
exec(compile(code0.split('# Experiment 2:')[0],str(root0/'audit_442_paper_pilots.py'),'exec'))
out0=OUT/'blind_blocker_recovery';out0.mkdir(exist_ok=True)
controls0={'Upright':np.zeros(6),'Sloped':np.array([0.,0.,0.,-.19,0.,.015])}
cases0={}; normals0={}; alones0={}
for name0,theta0 in controls0.items():
    loc0,nrm0=extract(raster(theta0))
    cases0[name0],normals0[name0]=candidate(loc0,nrm0)
cams0={83:actualcam(83),61:actualcam(61),0:actualcam(0)}
nold0=len(rest[0])
for name0,sc0 in cases0.items():
    for angle0,cam0 in cams0.items():
        _,alo0,_,_=dr('alone',tuple(q[nold0:] for q in sc0),cam0)
        alones0[name0,angle0]=alo0
risk0=np.zeros(nold0);score0=np.zeros(nold0)
for name0,sc0 in cases0.items():
    for key0,(ca0,gt0,fg0,*_) in front.items():
        _,_,ll0,_=dr('input',sc0,ca0)
        for j0,sl0,_,tc0,_ in ll0:
            if j0<nold0:risk0[j0]=max(risk0[j0],float(tc0[fg0[sl0]].sum())/max(1,fg0.sum()))
    for angle0,ca0 in cams0.items():
        _,aa0,ll0,_=dr('hidden',sc0,ca0)
        mask0=alones0[name0,angle0]>.1
        future0=np.zeros_like(aa0)
        for j0,sl0,la0,tc0,_ in reversed(ll0):
            if j0>=nold0:future0[sl0]+=tc0
            else:score0[j0]+=float((future0[sl0]*(la0/(1-la0).clip(.025))*mask0[sl0]).sum())/max(1,int(mask0.sum()))
loc_old0=to_local(rest[0])
x0,y0,z0loc=loc_old0.T
slab0=(z0loc>cut)&(x0>xl-.1*bw)&(x0<xh+.1*bw)&(y0>yl-.1*bw)&(y0<yh+.1*bw)&(rest[2]>.025)
ratio0=score0/(risk0+.000005)
print('POOLS',int(slab0.sum()),[(t,int(np.sum(slab0&(risk0<t))),int(np.sum(slab0&(risk0<t)&(score0>0)))) for t in [.000012,.00003,.0001,.0003,.001]],flush=True)
def assess0(off0):
    vis0={};pres0={};pix0={};dz0={};hole0={}; alpha0={}
    for name0,sc00 in cases0.items():
        aa0=sc00[2].copy();aa0[off0]=0
        sc0=(sc00[0],sc00[1],aa0,sc00[3])
        vec0,ok0=guard(sc0);pres0[name0]=dict(stats=vec0,pass_input=bool(ok0))
        for angle0,ca0 in cams0.items():
            rgb0=np.full_like(sc0[1],.62)
            rgb0[nold0:]=(.44+.44*np.maximum(0,normals0[name0]@normalize(np.array([.4,.8,.66]))))[:,None]*[.94,.97,1.]
            rgb0,aa1,ll0,_=dr('diag',(sc0[0],rgb0,aa0,sc0[3]),ca0)
            dep0=sc0[0]@ca0[0][2]+ca0[1][2]
            zmap0=np.zeros_like(aa1);nv0=np.zeros_like(aa1)
            for j0,sl0,_,tc0,_ in ll0:
                zmap0[sl0]+=dep0[j0]*tc0
                if j0>=nold0:nv0[sl0]+=tc0
            k0=(name0,angle0);alone0=alones0[k0]
            visible0=float(nv0.sum()/max(1e-8,alone0.sum()))
            hm0=alone0>.45
            hole0[k0]=float((aa1[hm0]<.5).mean()) if hm0.any() else 0.
            vis0[k0]=visible0;pix0[k0]=rgb0;dz0[k0]=zmap0/aa1.clip(1e-8);alpha0[k0]=aa1
    a0,b0=tuple(cases0);u0,v0=alpha0[a0,83]>.5,alpha0[b0,83]>.5
    roi0=(alones0[a0,0]>.30)&(alones0[b0,0]>.30)
    both0=(alpha0[a0,0]>.5)&(alpha0[b0,0]>.5)&roi0
    depth0=float(abs(dz0[a0,0][both0]-dz0[b0,0][both0]).mean()/bw) if both0.any() else 0.
    return dict(n=int(len(off0)),pass_input=int(sum(q['pass_input'] for q in pres0.values())),input=pres0,
        rear_visible=float(np.mean([vis0[k,0] for k in cases0])),rear_visible_by_shape={k:vis0[k,0] for k in cases0},
        mean_all_visible=float(np.mean(list(vis0.values()))),side_outline=float((u0^v0).sum()/max(1,(u0|v0).sum())),
        rear_depth=depth0,max_rear_holes=max(hole0[k,0] for k in cases0),common_depth_pixels=int(both0.sum())),pix0
base0,base_pix0=assess0(np.array([],int)); print('BEFORE',base0,flush=True)
def run0(cap0):
    elig0=np.flatnonzero(slab0&(risk0<cap0))
    rank0=elig0[np.argsort(-ratio0[elig0],kind='stable')]
    nz0=int((ratio0[rank0]>0).sum())
    banks0={};imgs0={};picked0=0
    for n0 in sorted({int(np.ceil(nz0*f0)) for f0 in [.25,.50,1.] if nz0}):
        banks0[n0],imgs0[n0]=assess0(rank0[:n0])
        print('TARGET',cap0,n0,banks0[n0],flush=True)
    feasible0=[n0 for n0,q0 in banks0.items() if q0['pass_input']==len(cases0) and q0['max_rear_holes']<=base0['max_rear_holes']+.015 and q0['rear_visible']>base0['rear_visible']+1e-6]
    if feasible0:picked0=max(feasible0,key=lambda k0:banks0[k0]['rear_visible'])
    # Keep fixed-count controls even when targeting fails: test the largest attempted arm then.
    match0=picked0 or max(banks0,default=0)
    r0=[];ri0=None
    if match0:
        for seed0 in (551,552,553):
            ix0=np.random.default_rng(seed0).permutation(elig0)[:match0]
            row0,im0=assess0(ix0)
            r0.append(row0)
            if ri0 is None:ri0=im0
    return dict(cap=cap0,eligible=len(elig0),positive=nz0,selected=picked0,match_count=match0,target=banks0,random=r0),imgs0.get(match0),ri0,rank0
strict0,strict_p0,rnd_p0,ord0=run0(.000012)
# Separate sensitivity check. This is not the synthetic-rule result.
relax0,rp0,rrp0,_=run0(.0003)
meta0=dict(scene=TARGET571,inputs=ids,cases=list(cases0),before=base0,strict=strict0,sensitivity=relax0)
(out0/'metrics.json').write_text(json.dumps(meta0,indent=2),encoding='utf8')
np.savez_compressed(out0/'ranking.npz',risk=risk0,blocking=score0,slab=slab0,strict_rank=ord0)
fig0=Image.new('RGB',(1240,915),'#f6f9fc');pg0=ImageDraw.Draw(fig0)
font0=lambda n0:ImageFont.truetype(r'C:\Windows\Fonts\segoeui.ttf',n0)
pg0.text((20,12),'Toybus 442 | Can we uncover two different 3D rear shapes?',font=font0(27),fill='#183249')
pg0.text((20,50),'Six observed views held fixed. Real reconstruction; two fixed, non-NCSN 3D candidates.',font=font0(17),fill='#405b70')
rows0=[('Before removal',base_pix0,base0)]
if rnd_p0 is not None:rows0.append(('Same-count random (seed 551)',rnd_p0,strict0['random'][0]))
if strict_p0 is not None:rows0.append(('Targeting: original cutoff',strict_p0,strict0['target'][strict0['match_count']]))
if rp0 is not None:rows0.append(('Targeting: relaxed cutoff (diagnostic)',rp0,relax0['target'][relax0['match_count']]))
for i0,(desc0,pics0,m0) in enumerate(rows0):
    yline0=84+i0*200
    pg0.text((20,yline0),f'{desc0} | Removed {m0["n"]} | Rear visibility {100*m0["rear_visible"]:.1f}% | Input pass {m0["pass_input"]}/2',font=font0(19),fill='#173b55')
    for j0,(name0,k0) in enumerate((('Upright',0),('Sloped',0),('Upright',83),('Sloped',83))):
        ca0=cams0[k0];xy0,de0=project(to_world(H0[::4]),ca0[:4]);xx0,yy0=xy0[de0>0].T
        crop0=(max(0,int(xx0.min())-10),max(0,int(yy0.min())-10),min(ca0[-1][0],int(xx0.max())+11),min(ca0[-1][1],int(yy0.max())+11))
        im0=Image.fromarray(np.uint8(pics0[name0,k0].clip(0,1)*255+.5)).crop(crop0)
        im0.thumbnail((285,143))
        offp0=j0*310
        pg0.text((offp0+20,yline0+27),f'{name0} / {k0} deg',font=font0(15),fill='#405b70')
        fig0.paste(im0,(offp0+155-im0.width//2,yline0+49))
fig0.save(out0/'442_blind_recovery.png')
print('DONE',out0,flush=True)