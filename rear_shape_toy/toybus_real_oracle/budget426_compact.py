print('START',flush=True)
from heldout_ncsn_pilot import *
import sys
home=ROOT/'rear_shape_toy'/'toybus_real_oracle'
sys.path.insert(0,str(ROOT/'roof426'))
import roof426_local as m
a=(ROOT/'rear_shape_toy'/'compare_co3d426_repr.py').read_text(encoding='utf-8').split('import csv')[0]
w={'__name__':'reuse_input_alignment'}
exec(a,w)
print('Input alignment ready',flush=True)
basis,lo,W,dims,sc=[w[x] for x in ('axes','lo','width','ww','sc')]
frames=w['frames']; angle=w['angle']
train=m.cfg['split']['input_views']; allowed=set(m.cfg['split']['evaluation_views'])-{'000132.png'}
held=[v for a,v in sorted([(angle(f),f"{f['frame_number']:06d}.png") for f in frames if f"{f['frame_number']:06d}.png" in allowed],reverse=True)[:4]]
def field(z):
 p=np.stack((.09+.82*X,.10*dims[1]+.82*dims[1]*Y,np.zeros_like(X)+dims[2]),-1).reshape(-1,3)
 p[:,2]+=z.reshape(-1)
 return ((((p*W+lo)@basis)*float(sc['scale']))@sc['axes'])+sc['center']
from scipy.ndimage import distance_transform_edt
ms={v:distance_transform_edt(~m.inputs(v)[1]) for v in train}
def legality(p):
 ok=np.ones(len(p),bool)
 for v in train:
  R,T,C=m.poses[v];r=p@R.T+T
  x,y=np.rint(r[:,:2]/r[:,2,None]*C[2:4]+C[4:6]-.5).astype(int).T
  d=ms[v];h,w=d.shape; inside=(r[:,2]>0)&(x>=0)&(x<w)&(y>=0)&(y<h)
  ok[inside]&=d[y[inside],x[inside]]<=3.2
 return ok
zz=np.array([-.06,0.,.06])
geo=np.stack([field(np.full_like(X,d)) for d in zz])
valid=np.stack([legality(p) for p in geo]).T.reshape(20,20,3)
idx0=np.flatnonzero(valid[:,:,1].ravel())
assert len(idx0)>=128
coords=np.stack((X.ravel(),Y.ravel()),axis=1)
chosen=[idx0[len(idx0)//2]];ds=np.full(len(idx0),np.inf)
for _ in range(127):
 np.minimum(ds,((coords[idx0]-coords[chosen[-1]])**2).sum(1),out=ds)
 chosen.append(idx0[ds.argmax()])
idx=np.array(chosen)
shapeb=np.stack([np.cos(i*np.pi*X)*np.cos(j*np.pi*Y)*ENV for i in range(4) for j in range(4)],-1)
run=home/'input6_retrain_v3'
with torch.serialization.safe_globals([np.core.multiarray._reconstruct,np.ndarray,np.dtype,type(np.dtype(np.float64))]):
 ck=torch.load(run/'trained_models.pth',map_location='cpu',weights_only=True)
cm,cs,ym,ys=(ck[k] for k in ('feature_mean','feature_scale','coefficient_mean','coefficient_scale'))
don=json.loads((run/'training_rows.json').read_text())['accepted']
net=Net(len(ym),len(cm),True).to(DEV);net.load_state_dict(ck['ncsn']);net.eval()
f=[]
for v in train:
 id=int(v[:-4]); frame=next(g for g in frames if g['frame_number']==id); im=w['image'](frame['image']['path']).convert('RGB')
 mk=w['image'](frame['mask']['path']).convert('L').point(lambda k: 255 if k>127 else 0);bb=mk.getbbox()
 a=np.asarray(im.crop(bb).resize((24,24)))/255;b=np.asarray(mk.crop(bb).resize((24,24)))>=128
 r=a[b];f.append([np.log((bb[2]-bb[0])/(bb[3]-bb[1])),b.mean(),*r.mean(0),*r.std(0)])
f=np.stack(f); bb=[valid[i:i+10,j:j+10].mean(axis=(0,1)) for i in (0,10) for j in (0,10)]
feat=np.r_[f.mean(0),f.std(0),.82,.82*dims[1],np.array(bb).ravel()]
coef=sample(net,torch.as_tensor((feat-cm)/cs,device=DEV,dtype=torch.float32)[None].repeat(24,1),len(ym),451)*ys+ym
s=np.mean(((np.asarray([e['feat'] for e in don])-feat)/cs)**2,axis=1)
gen=np.random.default_rng(451);temp=np.array([don[i]['y'] for i in gen.choice(s.argsort()[:6],24,replace=True)])
def to_ix(x):
 d=np.einsum('hwi,mi->mhw',shapeb,x)
 a=np.where(valid[None],np.abs(d[...,None]-zz),1e4).argmin(-1)
 a[:,[0,-1],:]=1;a[:,:,[0,-1]]=1
 return a
NN=to_ix(coef);TT=to_ix(temp)
print('Frozen',held,len(idx),flush=True)
orig={k:getattr(m,k) for k in ('xyz','cov','alpha','sh')}
def render(label,v):
 if label is None:return m.render(v)
 p=geo[label.ravel()[idx],idx]
 sig=.08*float(sc['scale'])
 sh=np.zeros((128,16,3),np.float32);sh[:,0]=(np.array([215,154,8])/255-.5)/.28209479177387814
 m.xyz=np.r_[orig['xyz'],p];m.cov=np.r_[orig['cov'],np.repeat(np.eye(3)[None]*sig**2,128,0)]
 m.alpha=np.r_[orig['alpha'],np.full(128,.20)];m.sh=np.r_[orig['sh'],sh]
 try:return m.render(v)
 finally:
  for k,x in orig.items():setattr(m,k,x)
from PIL import ImageDraw
from scipy.spatial import ConvexHull
tests={}
for v in held:
 gt,mask=m.inputs(v);raw=render(None,v)
 R,T,C=m.poses[v];r=geo[1,idx]@R.T+T;ui=r[:,:2]/r[:,2,None]*C[2:4]+C[4:6]-.5
 hull=ConvexHull(ui);pic=Image.new('L',(mask.shape[1],mask.shape[0]));ImageDraw.Draw(pic).polygon([tuple(p) for p in ui[hull.vertices]],fill=255)
 test=(np.asarray(pic)>0)&mask&(raw[1]<.5)
 assert test.sum()>40, (v,test.sum())
 tests[v]=(gt,mask,test,raw)
from functools import lru_cache
@lru_cache(maxsize=64)
def measure(code):
 label=None if code is None else np.frombuffer(code,dtype=np.int64).reshape(20,20)
 rows=[]
 for v,(gt,mask,roi,raw) in tests.items():
  a=raw if label is None else render(label,v)
  rows.append([np.abs(a[0].clip(0,1)[roi]-gt[roi]).mean(),a[1][roi].mean(),a[1][~mask].mean()])
 return np.mean(rows,axis=0)
def rank(x):
 d=zz[x];e=np.r_[d[1,:],d[-2,:],d[:,1],d[:,-2]]
 return float(2*np.abs(e).mean()+np.abs(np.diff(d,axis=0)).mean()+np.abs(np.diff(d,axis=1)).mean())
perms=np.stack([np.random.default_rng(i).permutation(24) for i in range(250,282)])
res={'views':held,'roi':{v:int(t[2].sum()) for v,t in tests.items()},'raw':measure(None).tolist(),'plane':measure(np.ones((20,20),np.int64).tobytes()).tolist()}
for tag,bank in [('NCSN',NN),('Template',TT)]:
 vals=np.stack([measure(x.astype(np.int64).tobytes()) for x in bank]);loss=np.array([rank(x) for x in bank])
 curves={}
 for K in (1,4,8,24):
  i=perms[:,:K];rows=np.arange(len(i)); p=i[rows,np.argmin(loss[i],axis=1)]; q=i[rows,np.argmin(vals[i,0],axis=1)]
  weights=np.array([math.comb(23-j,K-1)/math.comb(24,K) if 23-j>=K-1 else 0. for j in range(24)])
  curves[K]=dict(selected=(weights @ vals[np.argsort(loss,kind='stable')]).tolist(),oracle=(weights @ vals[np.argsort(vals[:,0],kind='stable')]).tolist())
 res[tag]=dict(curves=curves,all_min=vals[:,0].min(),distinct=len({v.ravel()[idx].tobytes() for v in bank}))
 print(tag,flush=True)
text=json.dumps(res,default=float)
(Path(__file__).parent/'budget426_compact_results.json').write_text(text,encoding='utf-8')
print(text,flush=True)
