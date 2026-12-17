"""442: three separate paper-inspired sanity checks on the identical six source views."""
from pathlib import Path
from PIL import ImageFont
from scipy.ndimage import gaussian_filter,map_coordinates,label
from scipy.spatial.distance import pdist
from scipy.spatial import cKDTree,ConvexHull
from prepare_rear_structure import modes,P as ARCH
p=Path(__file__).resolve().parent
src=(p/'audit_420_reconstruct_then_shape.py').read_text(encoding='utf8')
src=src[:src.index("root=O/'shape_stage'")]
src=src.replace('head=head.replace("flags=sys.argv[1:] or [\'442\',\'420\'];", "flags=[\'420\'];")','head=head.replace("flags=sys.argv[1:] or [\'442\',\'420\'];", "flags=[\'442\'];")')
exec(compile(src,str(p/'audit_420_reconstruct_then_shape.py'),'exec'))
assert TARGET571.startswith('442_') and ids==[153,192,107,129,173,161]
OUT=O0/'paper_pilots';OUT.mkdir(exist_ok=True)
H0=to_local(g['hull'])
zlo,zhi=np.quantile(H0[:,2],[.04,.975]);xl,xh=np.quantile(H0[:,0],[.07,.93]);yl,yh=np.quantile(H0[:,1],[.12,.91])
mid=H0[(H0[:,1]>yl)&(H0[:,1]<yh)&(abs(H0[:,0]-(xl+xh)/2)<.40*(xh-xl))]
zc=float(np.quantile(mid[:,2],.95))
cut=zc-.37*bw; step=.032*bw
lo,hi=np.quantile(H0,[.007,.993],axis=0);lo-=.07*bw;hi+=.07*bw
lo[2]=cut-.11*bw
seq=[np.linspace(l,h,max(10,int(np.ceil((h-l)/step))+1)) for l,h in zip(lo,hi)]
ss=np.array([q[1]-q[0] for q in seq]);grid0=np.stack(np.meshgrid(*seq,indexing='ij'),-1)
shape=grid0.shape[:3]
xyz_grid=to_world(grid0.reshape(-1,3))
xx,yy,zz=grid0.transpose(3,0,1,2)
du=(xx-xl)/(xh-xl);dv=(yy-yl)/(yh-yl);mw=bw
fgdist=[];votes=np.zeros(len(xyz_grid),np.uint8)
F6=[];contrib=np.zeros(len(base[0]))
for k,(ca,gt,fg,im0,a0) in front.items():
    sdf=distance_transform_edt(fg)-distance_transform_edt(~fg)
    uv,cz=project(xyz_grid,ca[:4]);uv=np.clip(uv,-1e5,1e5)
    dis=map_coordinates(sdf,[uv[:,1],uv[:,0]],order=1,mode='constant',cval=-100)
    fgdist.append(dis*cz/np.mean(ca[2]))
    _,al,records,_=dr('input'+str(k),base,ca)
    dep=np.zeros_like(al)
    z=(base[0]@ca[0][2]+ca[1][2])
    for j,sl,_,tc,_ in records:
        dep[sl]+=float(z[j])*tc
        contrib[j]=max(contrib[j],float(tc[fg[sl]].sum())/max(1,fg.sum()))
    dz=map_coordinates(dep/np.maximum(al,1e-6),[uv[:,1],uv[:,0]],order=1,mode='constant',cval=-1)
    sup=map_coordinates(al,[uv[:,1],uv[:,0]],order=1,mode='constant',cval=0)
    votes+=((abs(dz-cz)<.055*bw)&(dis>1.5)&(sup>.74))
    Y,X=np.where(fg);w=X.max()-X.min()+1;h=Y.max()-Y.min()+1
    F6.append([np.log(w/h),float(fg[Y.min():Y.max()+1,X.min():X.max()+1].mean())])
S=np.min(fgdist,axis=0).reshape(shape)
free=S<-.019*bw
# "Protected" uses approximate multi-view reconstructed depth; this is not a ground truth label.
known=(votes.reshape(shape)>=2)&~free
unknown=(~free)&~known
oldl=to_local(base[0])
ii=np.rint((oldl-lo)/ss).astype(int)
inbox=np.all((ii>=0)&(ii<np.asarray(shape)),axis=1)
jj=ii.clip(0,np.asarray(shape)-1)
oldknown=known[tuple(jj.T)]&inbox
editable=inbox&(oldl[:,2]>cut)&~oldknown&(contrib<.000035)
F=np.pad(S,1,constant_values=-.1*bw)
F=gaussian_filter(F,1.)[1:-1,1:-1,1:-1]
t=np.clip((zz-cut+.025*bw)/(.10*bw),.05,1.)
names=['freely outside silhouettes','protected by two depth estimates','unknown; candidate region']
stats1=dict(voxels=dict(zip(names,[int(a.sum()) for a in (free,known,unknown)])),
  in_slab=int((zz>cut).sum()),rear_unknown=int((unknown&(zz>cut)).sum()),old_points=len(oldknown),
  old_supported=int(oldknown.sum()),eligible_old=int(editable.sum()))
print('MASK',json.dumps(stats1),flush=True)
def raster(theta):
    # Planar depth offset is only a coordinate origin: extract the actual new volume zero set.
    a,b=2*du-1,2*dv-1
    dF=modes(du,dv)@theta
    end=zc+bw*(.025-.085*np.clip(a,-1.6,1.6)**2-.094*np.clip(b,-1.6,1.6)**2+dF)
    S0=np.minimum(F,end-zz)
    S0[free]=-step
    S0=gaussian_filter(S0,.48)
    return S0
def extract(z):
    z=z.copy()
    z[[0,-1],:,:]=z[:,[0,-1],:]=z[:,:,[0,-1]]=-step
    c,_=label(z>0);cnt=np.bincount(c.ravel());cnt[0]=0
    if cnt.max()==0:return np.empty((0,3)),np.empty((0,3))
    z[(z>0)&(c!=cnt.argmax())]=-step
    G=np.stack(np.gradient(z,*ss),-1)
    pos=[];N=[]
    for a in range(3):
        L=[slice(None)]*3;R=L.copy();L[a]=slice(None,-1);R[a]=slice(1,None)
        i=np.stack(np.where((z[tuple(L)]>0)!=(z[tuple(R)]>0)),1);j=i+np.eye(3,dtype=int)[a]
        y0=z[tuple(i.T)];y1=z[tuple(j.T)];q=y0/(y0-y1)
        pts=lo+(i+q[:,None]*np.eye(3)[a])*ss
        normals=-(G[tuple(i.T)]*(1-q[:,None])+G[tuple(j.T)]*q[:,None])
        normals/=np.linalg.norm(normals,axis=1,keepdims=True).clip(1e-8)
        pick=(np.argmax(abs(normals),axis=1)==a)&(pts[:,2]>cut)
        pos.append(pts[pick]);N.append(normals[pick])
    L=np.concatenate(pos);nrm=np.concatenate(N);p0=to_world(L)
    keep=support(p0)
    return L[keep],nrm[keep]
tree=cKDTree(base[0])
rest=(base[0],base[1],base[2]*np.where(editable,.15,1.),base[3])
# Evaluate native Gaussians, not the standalone voxel display, against source-view thresholds.
def candidate(L,n):
    pts=to_world(L);N=n@basis; NN=N[:,:,None]*N[:,None,:]
    cov=(.93*step)**2*(np.eye(3)[None]-NN)+(.24*step)**2*NN
    dd,jj=tree.query(pts,k=5);w=base[2][jj]/np.maximum(dd,.05*bw)**2
    rgb=(base[1][jj]*w[:,:,None]).sum(1)/w.sum(1,keepdims=True).clip(1e-8)
    full=.65*np.clip((L[:,2]-cut)/(.11*bw),.07,1)
    m=mix(rest,(pts,rgb,full,cov))
    nr=len(rest[0]);risk=np.zeros(len(pts));extr=risk.copy()
    for k,(ca,gt,fg,*_) in front.items():
        _,_,items,_=dr('candidate'+str(k),m,ca)
        for j,sl,_,tc,_ in items:
            if j<nr:continue
            q=fg[sl]; i=j-nr
            risk[i]=max(risk[i],float(tc[q].sum())/max(1,fg.sum()))
            extr[i]=max(extr[i],float(tc[~q].sum())/max(1,(~fg).sum()))
    aa=full*np.exp(-risk/.000027-extr/.0000008)
    return mix(rest,(pts,rgb,aa,cov)),N
def actualcam(deg):
    rad=np.radians(deg); target=to_world(np.array([[(xl+xh)/2,(yl+yh)/2,.5*(zlo+zc)]]))[0]
    eye=target+5.7*bw*(np.cos(rad)*basis[2]+np.sin(rad)*basis[0])+.29*bw*basis[1]
    zz=normalize(target-eye);xx=normalize(np.cross(zz,basis[1]));yy=np.cross(zz,xx);r=np.stack([xx,yy,zz])
    return r,-r@eye,np.array([550.,550.]),np.array([240.,174.]),(480,348)
poses={k:actualcam(k) for k in (-67,0,67)}
def renderset(sc,norm=None):
    rgb=np.repeat([[.64,.65,.66]],len(sc[0]),axis=0)
    if norm is not None:rgb[len(rest[0]):]=(.44+.44*np.maximum(0,norm@normalize(np.array([.4,.8,.66]))))[:,None]*[.94,.97,1.]
    silent=sc[0],rgb,sc[2],sc[3]
    pics={};meta=[]
    for k,ca in poses.items():
        im,a,l,_=dr('render'+str(k),silent,ca)
        patch=np.zeros_like(a)
        for j,s,_,tc,_ in l:
            if j>=len(rest[0]):patch[s]+=tc
        fg=region(ca)
        meta.append([float(patch[fg].mean()),float((a[fg]<.5).mean())])
        pics[k]=(im,a)
    return pics,meta
def evaluate(a):
    field=raster(a);pts,nm=extract(field)
    if len(pts)<120:return dict(pass_source=False,n=len(pts)),None
    sc,nn=candidate(pts,nm)
    met,ok=guard(sc)
    pics,vis=renderset(sc,nn)
    def cell(L,normal):
        ux,uy,uz=L.T
        cen=(abs(ux-(xl+xh)/2)<.25*(xh-xl))&(normal[:,2]>.36)
        v=(uy-yl)/(yh-yl)
        return [float(np.median(uz[cen&(v>i)&(v<j)])/bw) if (cen&(v>i)&(v<j)).sum() else None for i,j in ((.20,.35),(.43,.62),(.69,.84))]
    return dict(pass_source=ok,source=met,n=len(pts),views=vis,signed_bands=cell(pts,nm)),pics
# Experiment 2: direct geometry surfaces without changing old xyz or picking NCSN seeds.
controls={'Upright':np.zeros(6),'Sloped':np.array([0.,0.,0.,-.19,0.,.015])}
report2={}; show={}
for key,value in controls.items():
    report2[key],pic=evaluate(value); show[key]=pic;print('FIELD',key,report2[key],flush=True)
# Experiment 3: same four input summaries, same mask and same shape decoder; only noise seed varies.
# Trained on photo-verified donor coefficients, not on the 442 target or held views.
rows=json.loads((ARCH/'structure_targets.json').read_text())
assert len(rows)==10 and not any(r['k']==TARGET571 or r['k'].startswith(('420_','442_','571_','426_','385_')) for r in rows)
cf=np.asarray([r['feat'] for r in rows]);co=np.asarray([r['coeff'] for r in rows]);co-=co.mean(0)
xmu=cf.mean(0);xsd=cf.std(0).clip(.085);xm=((cf-xmu)/xsd).clip(-2.5,2.5)
xt=((np.r_[np.mean(F6,0),np.std(F6,0)]-xmu)/xsd).clip(-2.5,2.5)
ym=co.mean(0);ys=co.std(0).clip(.012)
tt=lambda x:torch.as_tensor(x,dtype=torch.float32,device=DEV)
A=tt(xm);B0=tt((co-ym)/ys)
torch.manual_seed(23173)
net=Net(6,4,True).to(DEV);opt=torch.optim.AdamW(net.parameters(),lr=.001)
for i in range(1050):
    ix=torch.randint(len(rows),(96,),device=DEV)
    cond=A[ix]+.20*torch.randn_like(A[ix]);y=B0[ix]+.045*torch.randn_like(B0[ix])
    sig=levels[torch.randint(len(levels),(len(ix),1),device=DEV)];_,s1,_=scales(sig)
    loss=((denoise(net,y+sig*torch.randn_like(y),cond,sig)-y)/s1).square().mean()
    opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    if i in [0,600,1049]:print('TRAIN',i,float(loss.detach()),flush=True)
net.eval();N=36
wgt=np.exp(-.5*np.mean((xm-xt)**2,axis=1));wgt/=wgt.sum()
m0=wgt@co; cv=((co-m0).T*wgt)@(co-m0)+np.eye(6)*.000015
samples={'NCSN':sample(net,tt(xt)[None].repeat(N,1),6,6842)*ys+ym,
        'Gaussian':np.random.default_rng(6842).multivariate_normal(m0,cv,N)}
gx,gy=np.meshgrid(np.linspace(.1,.9,20),np.linspace(.1,.9,20)); G=modes(gx,gy).reshape(-1,6)
report3={}
zline=(zz[0,0,:]/bw)
for key,Z in samples.items():
    limit=np.max(abs(Z@G.T),axis=1).clip(1e-8)
    Z*=np.minimum(1.,.20/limit)[:,None]
    # Rear depth from actual occupied 3D columns, after applying the same mask.
    surfaces=np.stack([raster(a)>0 for a in Z])
    q=np.where(surfaces,zline,-100.).max(-1)
    mid=(du[:,:,0]>.18)&(du[:,:,0]<.82)&(dv[:,:,0]>.18)&(dv[:,:,0]<.86)&(q>-99).all(0)
    arr=q[:,mid]
    assert arr.shape[1]>8
    pd=pdist(arr,'cityblock')/arr.shape[1]
    from scipy.spatial.distance import squareform
    mat=squareform(pd); ii,jj=np.unravel_index(mat.argmax(),mat.shape)
    ks=list(dict.fromkeys([int(ii),int(jj),int(np.argmin(mat.mean(1)))]))
    tests={}
    for ix in ks:
        now,ims=evaluate(Z[ix]);tests[str(ix)]=now
        show[f'{key} {ix}']=ims
        print('SEED',key,ix,now,flush=True)
    report3[key]=dict(count=N,shared_columns=int(mid.sum()),median_depth=float(np.median(pd)),max_depth=float(pd.max()),render=tests)
    print('BANK',key,report3[key],flush=True)
(outpath:=OUT/'metrics.json').write_text(json.dumps(dict(scene=TARGET571,inputs=ids,mask=stats1,direct=report2,sampled=report3),indent=2))
np.savez_compressed(OUT/'pilots.npz',known=known,free=free,unknown=unknown,**samples)
# Native gray renderer figure with only one baseline and four seeded cases.
fig=Image.new('RGB',(1470,760),'#f5f8fb');pen=ImageDraw.Draw(fig)
ft=lambda n:ImageFont.truetype(r'C:\Windows\Fonts\segoeui.ttf',n)
pen.text((14,13),'Toybus 442 | Three paper-inspired sanity checks',font=ft(27),fill='#173451')
pen.text((15,52),'Original six views held fixed. Native 3D renders. Not an implementation of DiffComplete or PVD.',font=ft(16),fill='#405671')
basepics=renderset(base)[0]
kk=['Original','Upright','Sloped']+[k for k in show if k.startswith('NCSN')][:2]
for i,cam in enumerate(poses):
    ca=poses[cam];xy,depth=project(to_world(H0[::4]),ca[:4]);x,y=xy[depth>0].T
    crop=(max(0,int(x.min())-18),max(0,int(y.min())-18),min(ca[-1][0],int(x.max())+19),min(ca[-1][1],int(y.max())+19))
    for j,k in enumerate(kk):
        im0=basepics if k=='Original' else show[k]
        if im0 is None:continue
        im=Image.fromarray(np.uint8(im0[cam][0].clip(0,1)*255+.5)).crop(crop)
        im.thumbnail((277,185))
        Y=84+i*215;X=j*294
        fig.paste(im,(X+147-im.width//2,Y+23+(185-im.height)//2))
        pen.text((X+12,Y),f'{k}  |  {cam:+} deg',font=ft(17),fill='#173451')
fig.save(OUT/'442_papers.png')
print('DONE',outpath,flush=True)
