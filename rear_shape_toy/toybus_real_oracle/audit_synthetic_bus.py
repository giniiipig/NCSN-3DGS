"""Synthetic ambiguity control using native Gaussian rendering; no CO3D shapes for training."""
from pathlib import Path
from PIL import ImageFont
from scipy.spatial.distance import cdist,pdist
p=Path(__file__).resolve().parent
src=(p/'audit_420_reconstruct_then_shape.py').read_text(encoding='utf8')
# Load only the existing renderer infrastructure; do not use real shape data in the experiment.
exec(compile(src[:src.index("root=O/'shape_stage'")],str(p/'audit_420_reconstruct_then_shape.py'),'exec'))
out=p/'synthetic_bus'
out.mkdir(exist_ok=True)
def unite(items):
    return tuple(np.concatenate([q[i] for q in items],axis=0) for i in range(4))
def points(x,n,step=.035,paint=.65):
    nn=n[:,:,None]*n[:,None,:]
    cov=(step*.77)**2*(np.eye(3)[None]-nn)+(.006**2)*nn
    sun=np.array([.4,.75,.55]);sun/=np.linalg.norm(sun)
    lam=.66+.36*np.maximum(n@sun,0.)
    c=paint*lam[:,None]*np.ones((len(x),3))
    return x,c,np.full(len(x),.88),cov
def shell(h):
    grid=lambda a,b,d:np.linspace(a,b,int(round((b-a)/d))+1)
    step=.032; q=[]
    lo,hi=-1.7,.86
    # Watertight front, top, floor and sides; rear cap always meets the same ring.
    for i,l,r,s,t,c,sign in [
        (0,.26,h,lo,hi,-.50,-1),(0,.26,h,lo,hi,.50,1),
        (1,-.50,.50,lo,hi,h,1),(1,-.50,.50,lo,hi,.26,-1),
        (2,-.50,.50,.26,h,lo,-1)]:
        x,y=np.meshgrid(grid(l,r,step),grid(s,t,step))
        idx=[k for k in range(3) if k!=i]
        qq=np.zeros((x.size,3)); qq[:,i]=c;qq[:,idx[0]]=x.ravel();qq[:,idx[1]]=y.ravel()
        n=np.zeros_like(qq);n[:,i]=sign
        q.append(points(qq,n,step=step))
    for sg in [-1,1]:
        for z0 in [-1.17,.49]:
            th,rr=np.meshgrid(np.linspace(0,2*np.pi,45,endpoint=False),np.linspace(0,.238,10))
            x=np.repeat(sg*.535,th.size)
            q0=np.c_[x,.26+rr.ravel()*np.cos(th.ravel()),z0+rr.ravel()*np.sin(th.ravel())]
            n=np.repeat([[sg,0,0]],len(q0),axis=0)
            q.append(points(q0,n,step=.040,paint=.23))
    return unite(q)
def smo(x):
    x=np.clip(x,0,1);return x*x*(3-2*x)
z0=.86
def design(x,y):
    t=smo(np.minimum(1-abs(x),1-abs(y))/.32)
    return np.stack([t,t*(-y),t*(1-x*x)*(1-y*y),t*x],axis=-1)
def cap(h,params):
    x,y=np.meshgrid(np.linspace(-1,1,33),np.linspace(-1,1,31))
    z=design(x,y)@params+z0
    xx=x*.5;yy=.26+.5*(y+1)*(h-.26)
    fy,fx=np.gradient(z,(h-.26)/30,1./32)
    n=np.stack([-fx,-fy,np.ones_like(fx)],-1)
    n/=np.linalg.norm(n,axis=-1,keepdims=True)
    return points(np.c_[xx.ravel(),yy.ravel(),z.ravel()],n.reshape(-1,3),step=.035)
def camera(deg,height,width=440):
    rad=np.deg2rad(deg);mid=np.array([0.,.58,-.24])
    eye=mid+np.array([np.sin(rad)*7.4,height,np.cos(rad)*7.4])
    az=normalize(mid-eye);ax=normalize(np.cross(az,[0,1,0]));ay=np.cross(az,ax)
    R=np.stack((ax,ay,az))
    return (R,-R@eye,np.array([width*1.15]*2),np.array([width/2,width*.365]),(width,int(width*.73)))
source_poses=[camera(deg,h,260) for deg,h in [(155,.18),(166,.55),(176,.31),(185,.47),(195,.25),(207,.48)]]
novel={v:camera(v,.32,390) for v in [-83,61,0,83]}
# Three different families can coexist with an unchanged body and observed frontal evidence.
names=['Upright','Sloped','Rounded']
mu0=np.array([[.255,0.,.000,0.],[.254,.205,.010,0.],[.139,.000,.298,0.]])
std=np.array([.013,.015,.016,.012])
heights=np.array([.97,1.075,1.18,1.285,1.39])
def source_for(h,body):
    # The training inputs come from the actual rendered 6-view body, not a style label.
    ims=[render('src'+str(i),body,ca) for i,ca in enumerate(source_poses)]
    feat=[]
    for (im,a) in ims:
        yy,xx=np.where(a>.5)
        w=xx.max()-xx.min()+1;h=yy.max()-yy.min()+1
        feat.append([np.log(w/h),float((a>.5).sum()/(w*h))])
    return np.r_[np.mean(feat,0),np.std(feat,0)],ims
bodies=[shell(h) for h in heights]
X=np.stack([source_for(h,b)[0] for h,b in zip(heights,bodies)])
xtuple=2;ht=heights[xtuple];body=bodies[xtuple];F0T,inputs=source_for(ht,body)
rng=np.random.default_rng(783)
size=3600
which=rng.integers(0,3,size);cidx=rng.integers(0,len(heights),size)
shape=mu0[which]+np.clip(rng.normal(size=(size,4)),-2.4,2.4)*std
shape[:,0]+=.045*(heights[cidx]-ht)
shape[:,2]+=.045*(heights[cidx]-ht)
zmu=shape.mean(0);zsd=shape.std(0).clip(.013)
fx=X.mean(0);fs=X.std(0).clip(.028)
tx=(F0T-fx)/fs
tt=lambda a:torch.as_tensor(a,device=DEV,dtype=torch.float32)
XS=tt(((X-fx)/fs)[cidx]);YS=tt((shape-zmu)/zsd)
torch.manual_seed(8393)
net=Net(4,4,True).to(DEV);opt=torch.optim.AdamW(net.parameters(),lr=.001)
for i in range(1700):
    ix=torch.randint(size,(128,),device=DEV)
    y=YS[ix];c=XS[ix]+.04*torch.randn_like(XS[ix])
    sig=levels[torch.randint(len(levels),(len(ix),1),device=DEV)]
    _,r,_=scales(sig);loss=((denoise(net,y+sig*torch.randn_like(y),c,sig)-y)/r).square().mean()
    opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    if i==1199:opt.param_groups[0]['lr']=.00045
    if i in (0,850,1699):print('TRAIN',i,float(loss.detach()),flush=True)
net.eval();N=96
rng2=np.random.default_rng(9914)
at_height=shape[cidx==xtuple]
banks={'NCSN':sample(net,tt(tx)[None].repeat(N,1),4,53112)*zsd+zmu,
       'Gaussian':rng2.multivariate_normal(at_height.mean(0),np.cov(at_height,rowvar=False),N),
       'Teacher resampling':at_height[rng2.choice(len(at_height),N)]}
gx,gy=np.meshgrid(np.linspace(-.96,.96,25),np.linspace(-.96,.96,25))
G=design(gx,gy).reshape(-1,4)
center=mu0@G.T
# Same enclosed geometric plausibility test across all three banks, using held procedural draws.
val_noise=np.clip(rng2.normal(size=(600,4)),-2.4,2.4)*std
val=val_noise@G.T
thr=float(np.quantile(np.abs(val).mean(1),.95))
print('PLAUSIBILITY_THRESHOLD',thr,flush=True)
def metrics(bank):
    fields=bank@G.T
    d=cdist(fields,center,'cityblock')/G.shape[0]
    mode=d.argmin(1)
    take=(d.min(1)<=thr)&(fields.min(1)>-.006)
    D=pdist(fields,'cityblock')/G.shape[0]
    dv=pdist(fields[take],'cityblock')/G.shape[0]
    return mode,take,d,dict(total=len(mode),matches=int(take.sum()),
        per_mode=np.bincount(mode[take],minlength=3).tolist(),median_shape_difference=float(np.median(D)),
        accepted_median=None if not len(dv) else float(np.median(dv)))
def measure(y):
    sc=unite([body,cap(ht,y)])
    err=[]
    for k,ca in enumerate(source_poses):
        im,aa=render('src_check'+str(k),sc,ca);b,a0=inputs[k];m=a0>.5
        err.append([float(abs(im-b)[m].mean()),float(((aa>.5)^(a0>.5)).sum()/max(1,((aa>.5)|(a0>.5)).sum()))])
    pics={k:render('novel'+str(k),sc,ca) for k,ca in novel.items()}
    src=np.max(err,axis=0)
    return pics,dict(source_rgb_change=float(src[0]),source_mask_xor=float(src[1]),pass_source=bool(src[0]<.003 and src[1]<.012))
controls={}; figs=[]
for i,y in enumerate(mu0):
    v,ob=measure(y);figs.append((f'Oracle | {names[i]}',v,y));controls[names[i]]=ob
print('ORACLES',json.dumps(controls),flush=True)
report={}
for k,vals in banks.items():
    ix,ok,d,r=metrics(vals)
    r['rendered']=[]
    if k!='Teacher resampling':
        for m in range(3):
            cand=np.flatnonzero(ok&(ix==m))
            if not len(cand):continue
            j=int(cand[np.argmin(d[cand,m])])
            v,ob=measure(vals[j])
            r['rendered'].append(dict(index=j,family=names[m],**ob))
            if k=='NCSN':figs.append((f'NCSN | {names[m]}',v,vals[j]))
    report[k]=r; print('BANK',k,r,flush=True)
def outlines(v0,v1):
    r={}
    for k in novel:
        a=v0[k][1]>.50;b=v1[k][1]>.50
        r[str(k)]=float((a^b).sum()/max(1,(a|b).sum()))
    return r
oracle_pair={names[i]+' vs '+names[j]:outlines(figs[i][1],figs[j][1]) for i,j in [(0,1),(0,2),(1,2)]}
sample_pair={figs[i][0]+' vs '+figs[j][0]:outlines(figs[i][1],figs[j][1]) for i in range(3,len(figs)) for j in range(3,i)}
(out/'metrics.json').write_text(json.dumps(dict(synthetic=True,no_real_training=True,source_angle_deg=[155,166,176,185,195,207],
      geometry_controls=controls,training_prior_based_tolerance=thr,arms=report,oracle_outline_xor=oracle_pair,ncsn_outline_xor=sample_pair),indent=2))
torch.save(dict(weights=net.state_dict(),feature_mean=fx,feature_scale=fs,shape_mean=zmu,shape_scale=zsd),out/'score.pth')
np.savez_compressed(out/'banks.npz',**{j.replace(' ','_'):a for j,a in banks.items()})
fig=Image.new('RGB',(1380,1010),'#f7f9fc');pen=ImageDraw.Draw(fig)
ft=lambda n:ImageFont.truetype(r'C:\Windows\Fonts\segoeui.ttf',n)
pen.text((16,11),'Synthetic bus | Can one set of six views support three rear shapes?',font=ft(27),fill='#21364c')
pen.text((17,51),'Grayscale native Gaussian renders. Identical front, sides, wheels and rear seam.',font=ft(16),fill='#41617e')
for i,(lab,rr,y) in enumerate(figs):
    xx=(i%3)*460; yy=91+(i//3)*442
    pen.text((xx+14,yy),lab,font=ft(20),fill='#173552')
    for j,k in enumerate((83,0)):
        im,a=rr[k];mask=a>.34;ty,tx=np.where(mask)
        th=Image.fromarray(np.uint8(im.clip(0,1)*255+.5)).crop((tx.min()-4,ty.min()-4,tx.max()+5,ty.max()+5))
        th.thumbnail((420,175))
        fig.paste(th,(xx+230-th.width//2,yy+33+j*188+(175-th.height)//2))
        pen.text((xx+15,yy+36+j*188),f'{k:+} deg',font=ft(13),fill='#49657b')
fig.save(out/'synthetic_rear_comparison.png')
print('DONE',json.dumps(dict(report=report,oracle=controls,oracle_pairs=oracle_pair,ncsn_pairs=sample_pair)),flush=True)
