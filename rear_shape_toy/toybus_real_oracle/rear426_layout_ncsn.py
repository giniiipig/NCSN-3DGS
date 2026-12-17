"""Toybus 426 procedural style proof-of-concept: neural score learns a mixture, no manual label at inference."""
from pathlib import Path
import json,hashlib
from PIL import Image,ImageDraw
from scipy.ndimage import distance_transform_edt,binary_erosion,binary_dilation,label
from scipy.spatial import ConvexHull,distance
h=Path(__file__).resolve().parent
exec((h/'hidden426_roof_reseat.py').read_text(encoding='utf-8').split('height=B[:,1]')[0])
from heldout_ncsn_pilot import Net,denoise,scales,sample,levels,DEV
import torch
out=h/'rear426_layout_ncsn';out.mkdir(exist_ok=True)
f=h/'hidden426_roof_reseat'/'frozen_light_trim.npz'
d=np.load(f,allow_pickle=False)
X,A,C,S=[d[k] for k in ('xyz','alpha','cov','sh')]
original_fixed=(X,A,C,S)
hidden=h/'hidden426_detail'
dd=np.load(hidden/'frozen_hidden_detail.npz',allow_pickle=False)
ns=len(dd['xyz']);rearid=ns+np.flatnonzero(dd['stamp_isrear'])
assert np.array_equal(X[ns:],dd['stamp_xyz'])
BX=w['body'](X[rearid]);xx,yy=BX[:,0],BX[:,1]
palette=np.clip(S[rearid,0]*.28209479177387814+.5,0,1)
gold=palette[(palette[:,0]>.45)&(palette[:,1]>.35)&(palette[:,0]>1.4*palette[:,2])]
if len(gold)<=20:
    images=[m.inputs(v) for v in train]
    palette2=np.concatenate([im[mk] for im,mk in images],axis=0)
    gold=palette2[(palette2[:,0]>.40)&(palette2[:,1]>.24)&(palette2[:,0]>1.4*palette2[:,2])&(palette2[:,1]>.47*palette2[:,0])]
assert len(gold)>20
paint=np.quantile(gold,.56,axis=0);glass=paint*np.array([.39,.43,.65]);rubber=paint*np.array([.46,.48,.62])
lamp=np.array([.64,.14,.072])
# A procedural design grammar, with synthetic style labels used only for generating targets
# and grading. Score network never receives the style ID as a condition.
styles=('Wide window','Twin windows','Tall door window')
anchors=np.array([-1.,0.,1.])
prototype=np.array([
 [-1.,.670,.168,.704,.149,.421,.000,.342,.000],
 [0., .615,.232,.693,.146,.503,.105,.350,.043],
 [1., .352,.318,.656,.127,.462,.000,.299,.495]
])
sd=np.array([
 [.070,.034,.017,.021,.016,.022,0.,.023,0.],
 [.070,.028,.017,.019,.018,.022,.014,.018,.014],
 [.070,.026,.019,.018,.017,.020,0.,.018,.028]
])
# Thickness and height are normalized to body width. Synthetic condition contains normalized
# aspect and the observed color warmth, neither forces the style index.
def truth(cond,num,rng,labels=None):
    cond=np.broadcast_to(np.asarray(cond),(num,2))
    mode=rng.integers(0,3,size=num) if labels is None else np.asarray(labels)
    z=rng.normal(size=(num,9)).clip(-2.2,2.2)
    y=prototype[mode]+z*sd[mode]
    y[:,1]+=.06*cond[:,0];y[:,2]+= .020*cond[:,0]
    y[:,3]+=.017*cond[:,0]
    y[:,4]-=.018*cond[:,0]
    y[:,5]+=.015*cond[:,0]
    y[:,7]+=.024*cond[:,1]
    # Correlated width/height changes within a mode but no unconstrained mixtures.
    y[:,3]+=.14*(y[:,2]-prototype[mode,2])
    y[:,4]-=.10*(y[:,1]-prototype[mode,1])
    return y,mode
rng=np.random.default_rng(4262)
N=4500
F=rng.uniform(-1,1,size=(N,2))
Y,J=truth(F,N,rng)
norm=Y.mean(0);scale=Y.std(0).clip(.018)
g0=torch.as_tensor(F,device=DEV,dtype=torch.float32);y0=torch.as_tensor((Y-norm)/scale,device=DEV,dtype=torch.float32)
torch.manual_seed(822)
model=Net(9,2,True).to(DEV)
o=torch.optim.AdamW(model.parameters(),lr=.001)
ck=out/'procedural_layout_score.pth'
if ck.exists():
    model.load_state_dict(torch.load(ck,map_location=DEV,weights_only=True)['weights'])
for step in range(0 if ck.exists() else 2850):
    ii=torch.randint(N,(128,),device=DEV)
    c=g0[ii]; b=y0[ii]
    sig=levels[torch.randint(len(levels),(len(ii),1),device=DEV)]
    xt=b+sig*torch.randn_like(b)
    _,w0,_=scales(sig)
    loss=((denoise(model,xt,c,sig)-b)/w0).square().mean()
    o.zero_grad(set_to_none=True);loss.backward();o.step()
    if step==2100:o.param_groups[0]['lr']=.00045
    if step in (0,850,1749,2849):print('TRAIN',step,float(loss.detach()),flush=True)
model.eval()
torch.save(dict(weights=model.state_dict(),seed=822,procedural=True,train_layouts=N),out/'procedural_layout_score.pth')
feat=np.array([np.clip((H-.95)/.35,-1,1),np.clip((paint[1]/paint[0]-.72)/.25,-1,1)])
def continuous_stats(y,c):
    mode=np.abs(y[:,0,None]-anchors).argmin(-1)
    d=np.abs(y[:,0]-anchors[mode])
    mu,_=truth(c,len(y),np.random.default_rng(1),mode)
    # Exact same thresholds for Gaussian, procedural categorical baseline, NCSN.
    mu=prototype[mode].copy();mu[:,1]+=.06*c[0];mu[:,2]+=.02*c[0];mu[:,3]+=.017*c[0]+.14*(mu[:,2]-prototype[mode,2])
    mu[:,4]-=.018*c[0]+.10*(mu[:,1]-prototype[mode,1]);mu[:,5]+=.015*c[0];mu[:,7]+=.024*c[1]
    eff=np.maximum(sd[mode],.013); err=np.abs((y-mu)/eff)
    # Upper glass stays inside the panel, lamps clear the window and door, stripe doesn't cross glass.
    bottom=y[:,3]-y[:,2]/2;top=y[:,3]+y[:,2]/2
    ok=(d<.26)&(err[:,1:].max(1)<3.15)&(top<.887)&(bottom>.475)&(y[:,4]>.085)&(y[:,4]<.225)&(y[:,7]<bottom-.025)
    ok&=(y[:,4]+.043<.5-y[:,1]/2+.05)&((y[:,5]+.026<bottom+.023)|((.5-y[:,4])>y[:,1]/2+.018))
    return mode,ok
def draw(cond,seed,N=192):
    rng=np.random.default_rng(seed)
    ref,m=truth(cond,6000,rng)
    c=torch.as_tensor(cond,device=DEV,dtype=torch.float32)[None].repeat(N,1)
    z=sample(model,c,9,seed)*scale+norm
    # Gaussian baseline gets full joint covariance rather than convenient independent noise.
    gauss=rng.multivariate_normal(ref.mean(0),np.cov(ref.T)+np.eye(9)*1.e-7,size=N)
    a,_=truth(cond,N,rng)
    mu=np.tile(ref.mean(0),(N,1))
    return {'Mean':mu,'Gaussian':gauss,'Procedural mixture':a,'NCSN':z}
bank=draw(feat,59427)
test=[]
for c in [np.array([-.7,.50]),np.array([.68,-.43])]:
    d0=draw(c,669+int(c[0]*100),96)
    z={}
    for k,y in d0.items():
        styleids,ok=continuous_stats(y,c);z[k]=dict(valid=int(ok.sum()),counts=np.bincount(styleids[ok],minlength=3).tolist())
    test.append(dict(cond=c.tolist(),metrics=z))
def logistic(x):
    return .5+.5*np.tanh(x)
def band(x,a,b,k=.012):
    return logistic((x-a)/k)*logistic((b-x)/k)
def pattern(p,mode,x,y):
    d,wg,hg,yc,lx,ly,split,sty,door=p
    lateral=band(x,.50-wg/2,.50+wg/2,.014)
    vert=band(y,yc-hg/2,yc+hg/2,.015)
    glass0=vert*lateral
    if mode==1:glass0*=1-band(x,.50-split/2,.50+split/2,.008)
    ll=np.maximum.reduce([np.maximum(0,1-np.sqrt(((x-u)/.042)**2+((y-ly)/.035)**2)) for u in (lx,1-lx)])
    rr=band(y,sty-.012,sty+.009,.012)
    under=band(y,sty-.067,sty-.049,.013)
    if mode==2:
        outline=band(x,.5-door/2,.5+door/2,.010)*band(y,.205,.849,.014)
        area=band(x,.5-door/2+.016,.5+door/2-.016,.010)*band(y,.219,.833,.014)
        doortrace=np.clip(outline-area,0,1)
    else:doortrace=np.zeros_like(x)
    return glass0,ll,rr,under,doortrace
def rgbfor(p,mode):
    g,l,r,u,e=pattern(p,mode,xx,yy)
    base=paint*(1-.035)+np.zeros((len(xx),3))
    def blend(rgb,col,a):
        return rgb*(1-a[:,None])+col*a[:,None]
    a=blend(base,rubber,.66*r);a=blend(a,rubber,.48*u);a=blend(a,rubber,.80*e)
    a=blend(a,glass,.97*g);a=blend(a,lamp,.94*np.clip(2.4*l,0,1))
    if mode==2:
        handle=band(xx,.63,.695,.008)*band(yy,.342,.365,.008)
        a=blend(a,rubber,handle*.9)
    return a
count={};pre={}
for k,y in bank.items():
    styleids,ok=continuous_stats(y,feat)
    count[k]=dict(n=len(y),valid=int(ok.sum()),counts=np.bincount(styleids[ok],minlength=3).tolist())
    pre[k]=(styleids,ok)
    print('STYLE',k,count[k],flush=True)
# A mode-specific segmentation check, not just distinct seeds/IDs.
ux,uy=np.meshgrid(np.linspace(.085,.915,120),np.linspace(.19,.88,110))
def seg(a,m):
    g,l,r,u,e=pattern(a,m,ux,uy)
    return {'windows':(g>.54),'lamps':(l>.35),'door':(e>.30)}
pick={}
for k,(styleids,ok) in pre.items():
    p=[]
    for n in range(3):
        ids=np.flatnonzero((styleids==n)&ok)
        if len(ids):
            q=bank[k][ids];med=np.median(q,axis=0)
            p.append(int(ids[np.linalg.norm((q-med)/scale,axis=1).argmin()]))
    pick[k]=p
def delta_layout(aa,bb):
    qa=aa['windows'];qb=bb['windows']; ma=aa['door'];mb=bb['door']
    inter=(qa&qb).sum(); uni=(qa|qb).sum()
    return float(1-inter/max(1,uni)),bool(ma.any()!=mb.any())
K=bank['NCSN']; mode,ok=pre['NCSN']
pair=[]
for i,a in enumerate(pick['NCSN']):
    P=seg(K[a],mode[a]);cc,n=label(P['windows'])
    for b in pick['NCSN'][i+1:]:
        di,dr=delta_layout(P,seg(K[b],mode[b]))
        pair.append(dict(a=int(a),b=int(b),window_iou_distance=di,door_presence_diff=dr))
freeze=out/'frozen_layouts.npz'
np.savez_compressed(freeze,xyz=X,opacity=A,cov=C,base_sh=S,rear_indices=rearid,condition=feat,
                    **{k.replace(' ','_')+'_samples':x for k,x in bank.items()},
                    **{k.replace(' ','_')+'_valid':p[1] for k,p in pre.items()})
def valcam(pos,look,focal=377):
    return nav(pos,look,(435,360),focal)
VV={'Straight rear':(.50,.59,L+1.78),'Rear 3/4':(-1.15,.74,L+1.36)}
for name,loc in VV.items():m.poses[name]=valcam(loc,(.45,.54,L-.16))
train0={v:render(v,original_fixed)[:2] for v in train}
shs={};results={};show=[]
for j in pick['NCSN']:
    px=K[j];m0=int(mode[j]);sc0=S.copy();sc0[rearid,0]=(rgbfor(px,m0)-.5)/.28209479177387814
    assert np.array_equal(sc0[:ns],S[:ns]) and np.array_equal(sc0[np.setdiff1d(np.arange(len(X)),rearid)],S[np.setdiff1d(np.arange(len(X)),rearid)])
    tint=(X,A,C,sc0);grows=[]
    for v in train:
        I,F,*_=render(v,tint);b,b2=train0[v];G,M=know[v]
        assert np.array_equal(F,b2)
        err=float((np.abs(I.clip(0,1)-G)[M]-np.abs(b.clip(0,1)-G)[M]).mean())
        grows.append(err)
    pp=float(np.max(grows));ok1=bool(pp<=.0010)
    reports=dict(mode=styles[m0],max_input_rgb_delta=pp,alpha_identical=True,passed=ok1,params=px.tolist())
    results[str(j)]=reports
    shs[str(j)]=sc0
    show.append((styles[m0]+' | NCSN',tint,seg(px,m0)))
    print('RENDER',j,reports,flush=True)
np.savez_compressed(out/'frozen_render_styles.npz',**shs)
ww,hh=435,383
fig=Image.new('RGB',(ww*(1+len(show)),hh*len(VV)+280),'white');dq=ImageDraw.Draw(fig)
for x,(name,(X1,A1,C1,S1),pat) in enumerate([('Previous version',original_fixed,None),*show]):
    for y,k in enumerate(VV):
        im=render(k,(X1,A1,C1,S1))[0]
        dq.text((x*ww+8,y*hh+5),name+' | '+k,fill='black')
        a=Image.fromarray(np.uint8(im.clip(0,1)*255+.5));fig.paste(a,(x*ww,y*hh+20))
    if pat is not None:
        zz=np.tile(paint,(*uy.shape,1));zz[pat['windows']]=glass;zz[pat['lamps']]=lamp;zz[pat['door']]=rubber
        b=Image.fromarray(np.uint8(np.flipud(zz.clip(0,1))*255+.5));b=b.resize((290,254),Image.Resampling.NEAREST)
        dq.text((x*ww+8,hh*len(VV)+5),'Decoded rear layout',fill='black');fig.paste(b,(x*ww+72,hh*len(VV)+20))
fig.save(out/'layout_comparison.jpg',quality=95)
report=dict(scope='Procedural design grammar, synthetic supervision only; conditional NCSN tests sampling, not real rear distribution. Fixed 426 positions, covariances, alpha, side and roof. Explicit decoder, no style class given as input to NCSN, learned window/lamp layout not geometry.',
            synthetic_examples=N,styles=styles,condition=feat.tolist(),metrics=count,test_synthetic_conditions=test,selected=pick,pairwise=pair,train_guard=results,
            source_sha=hashlib.sha256(f.read_bytes()).hexdigest(),frozen_sha=hashlib.sha256(freeze.read_bytes()).hexdigest())
(out/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print('DONE',json.dumps(report),flush=True)
