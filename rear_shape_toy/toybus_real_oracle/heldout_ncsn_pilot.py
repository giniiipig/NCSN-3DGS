from compare_templates import *
import compare_templates as ct
import torch,time,itertools,functools,math
from torch import nn
torch.set_num_threads(4)
torch.manual_seed(741)
DEV='cuda' if torch.cuda.is_available() else 'cpu'
TARGET=IDS[1]
EXCLUDED=set(IDS)
RNG=np.random.default_rng(741)
ct.pca=functools.lru_cache(maxsize=2)(ct.pca)
def active_roi():
    k=np.ones((G,G),bool); k[[0,-1],:]=False;k[:,[0,-1]]=False
    return k
ROI=active_roi()
B=np.stack([np.cos(i*np.pi*X)*np.cos(j*np.pi*Y)*ENV for i in range(4) for j in range(4)],-1)
CAND=np.array([-.06,0.,.06])
def togrid(c):
    d=B@np.asarray(c)
    v=CAND[np.argmin(np.abs(d[...,None]-CAND),axis=-1)]
    return np.where(ROI,v,0.)
def coeff(z,h):
    F=B[h]; reg=.015*np.eye(F.shape[-1])
    return np.linalg.solve(F.T@F+reg,F.T@z[h])
def feature(k,sign):
    base,c,*_=ct.pca(k); frames=FR[k]
    axis=base[2]*sign
    cand=[a for a in frames if angle(a,c,axis)<-.25]
    if len(cand)<6:return None,[]
    sel=[cand[i*(len(cand)-1)//5] for i in range(6)]
    feat=[]
    for v in sel:
        mask=pic(v['mask']['path']).convert('L').point(lambda x:255 if x>127 else 0)
        bb=mask.getbbox()
        if not bb:return None,[]
        im=np.array(pic(v['image']['path']).convert('RGB').crop(bb).resize((24,24)))/255.
        mk=np.asarray(mask.crop(bb).resize((24,24)))>=128
        rgb=im[mk]
        if not len(rgb):return None,[]
        # Inputs: RGB and silhouette summaries only. Rear camera/reference not used for feature values.
        feat.append([np.log((bb[2]-bb[0])/(bb[3]-bb[1])),mk.mean(),*rgb.mean(0),*rgb.std(0)])
    f=np.array(feat)
    return np.r_[f.mean(0),f.std(0)], [a['frame_number'] for a in sel]
def add_frames(names):
    S=set(names)
    for a in json.loads(gzip.decompress(content('toybus/frame_annotations.jgz'))):
        k=a['sequence_name']
        if k in S:FR.setdefault(k,[]).append(a)
    for k in S:
        FR[k].sort(key=lambda a:a['frame_number'])
def collect():
    split=json.loads(content('toybus/set_lists/set_lists_fewview_dev.json'))
    tr={x[0] for x in split['train']}; locked={x[0] for x in split['test']}|{x[0] for x in split['val']}
    donor=list(sorted(tr-locked-EXCLUDED))
    RNG.shuffle(donor); donor=donor[:44]
    add_frames(donor)
    pairs=[];seen=[]
    for j,k in enumerate(donor):
        n=0
        for sg in (-1,1):
            try:
                z,h,views,_,ang=rear_map(k,sg)
                if h.sum()<120 or ang<.40:continue
                f,ins=feature(k,sg)
                if f is None or set(ins)&set(views):continue
                y,h=z,h&ROI
                if h.sum()<90:continue
                yy=coeff(y,h)
                pairs.append(dict(k=k,sign=sg,feat=f.tolist(),coef=yy.tolist(),count=int(h.sum()),input=ins,ref=views))
                n+=1
            except (KeyError,ValueError,AssertionError,np.linalg.LinAlgError) as e:
                print('SKIP',k,sg,type(e).__name__,str(e)[:110],flush=True)
        if n:seen.append(k)
        if (j+1)%4==0:print('DONORS',j+1,len(seen),len(pairs),flush=True)
        if len(seen)>=14 and len(pairs)>=20:break
    assert len(seen)>=7 and TARGET not in seen and not (set(seen)&locked), (len(seen),len(pairs))
    return pairs

class Net(nn.Module):
    def __init__(self,N,K,cond):
        super().__init__(); L=128
        self.model=nn.Sequential(nn.Linear((N+5 if cond else 0)+K,L),nn.SiLU(),nn.Linear(L,L),nn.SiLU(),nn.Linear(L,L),nn.SiLU(),nn.Linear(L,N))
    def forward(self,x):return self.model(x)
levels=torch.logspace(math.log10(3.),math.log10(.045),16,device=DEV)
SD=.5
def scales(s):
    den=(s*s+SD*SD).sqrt();return (SD/den)**2,s*SD/den,den
def denoise(model,x,c,s):
    a,b,den=scales(s); q=s.log()
    return a*x+b*model(torch.cat((x/den,c,q,q.sin(),q.cos(),(2*q).sin(),(2*q).cos()),1))

def train(P,Q):
    ds=Net(Q.shape[1],P.shape[1],True).to(DEV); mlp=Net(Q.shape[1],P.shape[1],False).to(DEV)
    o=torch.optim.AdamW(ds.parameters(),lr=.001);m=torch.optim.AdamW(mlp.parameters(),lr=.001)
    for step in range(2500):
        ii=torch.randint(len(P),(128,),device=DEV);c=P[ii]+.10*torch.randn_like(P[ii]); y=Q[ii]+.035*torch.randn_like(Q[ii])
        sig=levels[torch.randint(len(levels),(len(c),1),device=DEV)]; noised=y+sig*torch.randn_like(y);_,weight,_=scales(sig)
        loss=((denoise(ds,noised,c,sig)-y)/weight).square().mean()
        o.zero_grad(set_to_none=True);loss.backward();o.step()
        if step<1000:
            ll=(mlp(c)-y).square().mean();m.zero_grad(set_to_none=True);ll.backward();m.step()
        if step==1700:
            for p in o.param_groups:p['lr']=.0004
    return ds.eval(),mlp.eval()
@torch.inference_mode()
def sample(ds,C,ndim,seed):
    dev=C.device; gen=torch.Generator(device=dev).manual_seed(seed)
    rand=lambda shape:torch.randn(shape,device=dev,generator=gen)
    x=rand((len(C),ndim))*levels[0]
    for sig in levels:
        ss=sig.expand(len(C),1); dt=.07*sig**2
        for _ in range(40):
            x=x+dt*(denoise(ds,x,C,ss)-x)/(sig*sig)+(2*dt).sqrt()*rand(x.shape)
    return denoise(ds,x,C,levels[-1].expand(len(C),1)).cpu().numpy()

def evaluation(z,h,wall):
    d=np.abs(wall[h]-z[h])
    rough=((np.abs(np.diff(wall,axis=0))>.061).sum()+(np.abs(np.diff(wall,axis=1))>.061).sum())/(2*G*(G-1))
    return dict(mae=float(d.mean()),p90=float(np.quantile(d,.90)),double_layer_neighbor_rate=float(rough),active_cells=G*G)

def main():
    out=ROOT/'rear_shape_toy'/'toybus_real_oracle'/'heldout_ncsn_pilot_v2'
    out.mkdir(exist_ok=False)
    donors=collect()
    (out/'donors.json').write_text(json.dumps(donors,indent=2),encoding='utf-8')
    f,inames=feature(TARGET,-1)
    # Evaluation-only depth never used for candidate ranking or training.
    C=np.array([r['feat'] for r in donors]); W=np.array([r['coef'] for r in donors])
    mu=C.mean(0);sd=C.std(0).clip(.04); wm=W.mean(0);ws=W.std(0).clip(.022)
    PC=(C-mu)/sd; Q=(W-wm)/ws
    tensor=lambda x:torch.as_tensor(x,dtype=torch.float32,device=DEV)
    cf=(f-mu)/sd
    nnid=int(np.argmin(((PC-cf)**2).mean(1)))
    ds,mlp=train(tensor(PC),tensor(Q))
    print('TRAINED',len({p['k'] for p in donors}),len(donors),DEV,flush=True)
    # Same 3 immutable depth candidates and equal active-point count across all methods.
    cc=tensor(cf[None]); pred=mlp(cc).detach().cpu().numpy()[0]*ws+wm
    # All draws kept. Predeclared sample 0 used for visual, not selected by target.
    seed=451; draws=sample(ds,cc.repeat(24,1),W.shape[1],seed)*ws+wm
    bank={'plane':np.zeros((G,G)),'nearest_donor':togrid(W[nnid]),'MLP':togrid(pred)}
    ncsn=[togrid(x) for x in draws]
    mean=np.mean(ncsn,axis=0);nd=int(np.argmin([np.linalg.norm(x-mean) for x in ncsn]))
    bank['NCSN_medoid_no_gt']=ncsn[nd]
    np.savez_compressed(out/'predictions_frozen.npz',samples=np.stack(ncsn),**bank)
    rz,rh,rear,_,_=rear_map(TARGET,-1)
    assert not set(rear)&set(inames) and rh.sum()>=150
    oracle = np.where(ROI,CAND[np.argmin(np.nan_to_num(np.abs(rz[...,None]-CAND),nan=9),axis=-1)],0.)
    bank['oracle_3layer']=oracle
    rates=[evaluation(rz,rh,x) for x in ncsn]
    unique=len({x.tobytes() for x in ncsn})
    res=dict(target=TARGET,input_rgb_frames=inames,rear_scoring_frames=rear,valid_cells=int(rh.sum()),
             shared_scaffold='Approximate body frame and zero depth plane from full CO3D cloud; not six-view-only 3DGS',donor_mode='Both longitudinal ends, official train-only, no target',
             donors=len({p['k'] for p in donors}),surfaces=len(donors),spacing=CAND.tolist(),seeds=[seed],
             medoid_index=nd,distinct_maps=unique,banks={k:evaluation(rz,rh,x) for k,x in bank.items()},
             NCSN_all=dict(mean_mae=float(np.mean([q['mae'] for q in rates])),median_mae=float(np.median([q['mae'] for q in rates])),
                      range_mae=[float(np.min([q['mae'] for q in rates])),float(np.max([q['mae'] for q in rates]))],
                      mean_rough=float(np.mean([q['double_layer_neighbor_rate'] for q in rates])),samples=rates))
    print(json.dumps(res),flush=True)
    (out/'summary.json').write_text(json.dumps(res,indent=2),encoding='utf-8')
    board=Image.new('RGB',(3*215,2*239),'white'); d=ImageDraw.Draw(board);lo,hi=-.09,.09
    for i,(tag,z) in enumerate([('CO3D depth',rz),('Fixed plane',bank['plane']),('Nearest template',bank['nearest_donor']),('MLP',bank['MLP']),('NCSN medoid',bank['NCSN_medoid_no_gt']),('Oracle (uses reference)',oracle)]):
        x=i%3*215;y=i//3*239;board.paste(image_data(z,rh,lo,hi),(x+4,y+25));d.text((x+4,y+5),tag,fill='black')
    board.save(out/'heldout_depth_panel.png')
if __name__=='__main__':main()
