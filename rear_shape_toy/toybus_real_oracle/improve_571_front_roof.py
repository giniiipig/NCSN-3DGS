"""Input-only front roof patch: minimum multiview photo disagreement, with local splats."""
from pathlib import Path
import sys
from scipy.ndimage import map_coordinates,gaussian_filter
here=Path(__file__).resolve().parent
sys.argv=[sys.argv[0],'--level']
exec((here/'audit_571_input_only_rear_cap.py').read_text(encoding='utf-8').split(chr(10)+'cross=[]',1)[0])
prev=np.load(p/'stabilized'/'571_split_rgb.npz')
assert prev['frames'].tolist()==ids
base=(prev['xyz'],prev['rgb'],prev['alpha'],prev['cov'])
old=to_local(base[0])
use=[129,110,147,119];assert all(i in ids for i in use)
source_photos={k:lightcam(F0,k,500) for k in use}
W0=float(2*half[0]); zz0=zlo+.095*run_length;zz1=zlo+.54*run_length
x0=refcenter[0]-.79*half[0];x1=refcenter[0]+.79*half[0]
x,z=np.meshgrid(np.linspace(x0,x1,46),np.linspace(zz0,zz1,70))
XZ=np.stack((x.ravel(),z.ravel()),axis=1)
test_XZ=XZ[::13]
reliable=vh[(vh[:,2]>=zz0)&(vh[:,2]<=zz1)&(np.abs(vh[:,0]-refcenter[0])<.76*half[0])]
ybase=np.quantile(reliable[:,1],.97)
def build_pts(XZ,dy,crown,slope):
    u=(XZ[:,0]-refcenter[0])/half[0]
    t=(XZ[:,1]-(zz0+zz1)/2)/(zz1-zz0)
    local=np.c_[XZ[:,0],ybase+dy-crown*u*u+slope*t,XZ[:,1]]
    return local,to_world(local)
def pulled(X,k):
    ca,rgb,fg=source_photos[k]
    uv,z=project(X,ca[:4]);u,v=uv.T
    vals=np.stack([map_coordinates(rgb[...,i],[v,u],order=1,mode='constant',cval=np.nan) for i in range(3)],1)
    ms=map_coordinates(distance_transform_edt(fg),[v,u],order=1,mode='constant',cval=0)
    safe=(ms>1.8)&np.isfinite(vals).all(1)&(z>0)
    return np.where(safe[:,None],vals,np.nan),safe
scores=[]
for offset in np.linspace(-.16,.08,13)*W0:
    for crown in np.array([.00,.025,.050,.075])*W0:
        for slope in np.array([-.025,0,.025])*W0:
            loc,P=build_pts(test_XZ,offset,crown,slope)
            res=[pulled(P,k) for k in use]
            vv=np.stack([a for a,b in res])
            ok=np.stack([b for a,b in res])
            pairs=[]
            for i in range(len(use)):
                for j in range(i+1,len(use)):
                    m=ok[i]&ok[j]
                    if m.any():pairs.append(np.abs(vv[i,m]-vv[j,m]).mean(1))
            if not pairs:continue
            valid=(ok.sum(0)>=2).mean()
            full=support(P).mean()
            if valid<.77 or full<.83:continue
            d=float(np.sort(np.concatenate(pairs))[:int(sum(map(len,pairs))*.90)].mean())
            score=d+.24*(1-full)+.14*(1-valid)+.08*abs(offset)/W0
            scores.append((score,offset,crown,slope,valid,full,d))
assert scores,'no supported roof patch'
s0,offset,crown,slope,val,full,d=min(scores)
loc,P=build_pts(XZ,offset,crown,slope)
res=[pulled(P,k) for k in use]
vv=np.stack([a for a,b in res]);valid=np.stack([b for a,b in res])
u=(loc[:,0]-refcenter[0])/half[0]
# Highest elevation source gets priority for the small black roof marking.
cam_ct=[]
for k in use:
    R,T,*_=source_photos[k][0];cam_ct.append(-T@R)
cv=np.stack(cam_ct)[:,None]-P
vcos=np.clip(np.einsum('vnc,c->vn',cv,basis[1])/np.linalg.norm(cv,axis=2),.04,1)
order=np.argsort(-vcos,axis=0)
srcn=np.argmax(valid[order,np.arange(len(P))[None]],axis=0)
best=order[srcn,np.arange(len(P))]
top=vv[best,np.arange(len(P))]
midcolor=np.median(np.concatenate([a[b] for a,b in res]),axis=0)
top=np.where(np.isfinite(top),top,midcolor)
safe=(valid.sum(0)>=2)&support(P)
xx,yy,zz=loc.T
edge=np.minimum.reduce([(xx-x0)/(x1-x0),(x1-xx)/(x1-x0),(zz-zz0)/(zz1-zz0),(zz1-zz)/(zz1-zz0)])
gate=(.50+.50*np.clip(edge/.10,0,1))
op=.59*gate
su=(x1-x0)/45*.86; sv=(zz1-zz0)/69*.86
CV=basis.T@np.diag([su**2,(.010*W0)**2,sv**2])@basis
new=(P[safe],top[safe],op[safe],np.repeat(CV[None],safe.sum(),axis=0))
mono=(new[0],np.broadcast_to(midcolor,new[1].shape),new[2],new[3])
def cat(a,b):return tuple(np.concatenate((x,y),axis=0) for x,y in zip(a,b))
px,py,pz=old.T
dist0=np.minimum.reduce([(px-x0)/(x1-x0),(x1-px)/(x1-x0),(pz-zz0)/(zz1-zz0),(zz1-pz)/(zz1-zz0)])
_,near=np.array([]),None
yroof=ybase+offset-crown*((px-refcenter[0])/half[0])**2+slope*(pz-(zz0+zz1)/2)/(zz1-zz0)
# Only attenuation of primitives whose centres are within the fixed patch and near its roof band.
cover=(py>yroof-.135*W0)&(py<yroof+.12*W0)
taper=np.clip(dist0/.075,0,1)*cover
old_cut=(base[0],base[1],base[2]*(1-.90*taper),base[3])
print('FIT roof',len(new[0]),int((taper>.02).sum()),'surface offset/crown/slope',offset,crown,slope,'mask',full,'photo disagreement',d,flush=True)
opt={'Before':base,'Add only':cat(base,new),'Replace':cat(old_cut,new)}
stats0={};imgs=[]
# Two evaluation frames were not in training. The ROI is the projected candidate surface, not hand-tuned to evaluation RGB.
for k in ids+[116,153]:
    ca,gt,fg=lightcam(F0,k)
    ua,az=project(new[0],ca[:4])
    wh=ca[-1]
    from scipy.spatial import ConvexHull
    ch=ConvexHull(ua)
    rrg=Image.new('L',wh);ImageDraw.Draw(rrg).polygon([tuple(a) for a in ua[ch.vertices]],fill=255)
    area=distance_transform_edt(np.asarray(rrg)>0)>=2
    m=area&fg; outside=fg&~(distance_transform_edt(~area)<=5)
    if m.sum()<25:continue
    ref,agr=render(k,base,ca)
    stats0[k]={};pics={'Photo':gt}
    gray=lambda im:im@np.array([.299,.587,.114])
    for key,s in opt.items():
        rgb,aa=render(k,s,ca)
        metrics0=dict(metric(rgb,aa,gt,fg),patch_rgb_mae=float(np.abs(rgb-gt)[m].mean()),
          patch_low_alpha=float((aa[m]<.5).mean()), unedited_rgb_change=float(np.abs(rgb-ref)[outside].mean()))
        stats0[k][key]=metrics0;pics[key]=rgb
        if key=='Before':pics['Before alpha']=np.repeat(aa[...,None],3,axis=2)
    pics['Roof geometry only']=render(k,mono,ca)[0]
    pics['Replace alpha']=np.repeat(render(k,opt['Replace'],ca)[1][...,None],3,axis=2)
    if k in [129,110,147,116,153]:
        yy,xx=np.where(m);pad=16
        box=(max(0,xx.min()-pad),max(0,yy.min()-pad),min(fg.shape[1],xx.max()+pad+1),min(fg.shape[0],yy.max()+pad+1))
        imgs.append((k,box,pics))
    print(k,json.dumps(stats0[k]),flush=True)
groups={'inputs':ids,'held_new':[116,153]}
agg={a:{m:mean([stats0[k][m] for k in kk if k in stats0]) for m in opt} for a,kk in groups.items()}
print('SUMMARY',json.dumps(agg),flush=True)
r0=p/'stabilized';r0.mkdir(exist_ok=True)
np.savez_compressed(r0/'571_front_roof_patch.npz',xyz=new[0],rgb=new[1],alpha=new[2],cov=new[3],old_alpha_scale=1-.9*taper)
(r0/'571_front_roof_metrics.json').write_text(json.dumps(dict(frames=stats0,summary=agg,patch_count=len(new[0]),fit=[float(x) for x in (s0,offset,crown,slope,val,full,d)]),indent=2),encoding='utf-8')
names=['Photo','Before','Before alpha','Roof geometry only','Add only','Replace','Replace alpha']
W,H=210,198
fo=Image.new('RGB',(W*len(names),H*len(imgs)),'white');pen=ImageDraw.Draw(fo)
for i,(k,box,mm) in enumerate(imgs):
    for j,tag in enumerate(names):
        ar=mm[tag]
        tile=Image.fromarray(np.uint8(np.clip(ar,0,1)*255+.5)).crop(box)
        c=min((W-7)/tile.width,(H-23)/tile.height);tile=tile.resize((round(c*tile.width),round(c*tile.height)),Image.Resampling.BICUBIC)
        pen.text((j*W+7,i*H+7),f'{k:03} | {tag}',fill='black')
        fo.paste(tile,(j*W+(W-tile.width)//2,i*H+22+(H-22-tile.height)//2))
fo.save(r0/'571_front_roof_comparison.png')
