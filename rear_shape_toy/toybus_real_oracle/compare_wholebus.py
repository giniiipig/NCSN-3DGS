from heldout_ncsn_pilot import *
import hashlib
from scipy.ndimage import minimum_filter,gaussian_filter,distance_transform_edt
from scipy.spatial.distance import pdist
from scipy.cluster.hierarchy import linkage,fcluster
from PIL import ImageDraw
base=ROOT/'rear_shape_toy'/'toybus_real_oracle'
old=base/'input6_retrain_v3'
out=base/'fresh_wholebus_pilot_v2'
out.mkdir(exist_ok=True)
def getmask(a):return np.asarray(pic(a['mask']['path']).convert('L'))>=128
def project(pts,ca):
    r,t,f,p=ca
    v=pts@r.T+t
    uv=v[:,:2]/v[:,2,None]*f+p-.5
    return uv,v[:,2]
def normalize(x):return x/max(np.linalg.norm(x),1e-9)
def measure(pts,a,raw=None):
    uv,z=project(pts,cam(a)); m=getmask(a) if raw is None else raw
    h,w=m.shape; u=np.rint(uv).astype(int);x,y=u.T
    ok=(z>0)&(x>=0)&(x<w)&(y>=0)&(y<h)
    dt=distance_transform_edt(~m)
    leak=np.ones(len(pts),bool); leak[ok]=dt[y[ok],x[ok]]>.01*min(w,h)
    return leak,uv,z,ok

def scaffold(inputs):
    cams=[cam(a) for a in inputs]; masks=[getmask(a) for a in inputs]
    # Only input silhouette rays and camera calibration are used for all fitting.
    rays=[];C=[];spans=[]
    for (r,t,f,p),m in zip(cams,masks):
        yi,xi=np.where(m)
        uv=np.array([np.mean(xi),np.mean(yi)])+.5
        rays.append(normalize(np.r_[(uv-p)/f,1.]@r))
        C.append(-t@r)
        spans.append(max(np.ptp(xi)/f[0],np.ptp(yi)/f[1]))
    C=np.stack(C);Rays=np.stack(rays)
    A=np.eye(3)-Rays[:,:,None]*Rays[:,None,:]
    origin=np.linalg.solve(A.sum(0),np.einsum('nij,nj->i',A,C))
    spatial=np.median(np.linalg.norm(C-origin,axis=1)*spans)
    assert np.isfinite(spatial) and spatial>0
    def make_constraints():
        result=[]
        for ca,m in zip(cams,masks):
            # 0.5% image-short-side tolerance during coarse carve, exact comparisons reported separately.
            dist=distance_transform_edt(~m).astype('f')
            result.append((ca,dist,.005*min(m.shape)))
        return result
    CONS=make_constraints()
    def fitok(points):
        K=np.ones(len(points),bool)
        for ca,d,margin in CONS:
            ids=np.flatnonzero(K)
            if not len(ids):break
            u,z=project(points[ids],ca)
            x,y=np.rint(u).astype(int).T;h,w=d.shape
            q=(z>0)&(x>=0)&(x<w)&(y>=0)&(y<h)
            m=np.zeros(len(ids),bool)
            m[q]=d[y[q],x[q]]<=margin
            K[ids]=m
        return K
    def build(half,G):
        g=np.linspace(-half,half,G,dtype=np.float32)
        y,z=np.meshgrid(g,g,indexing='ij')
        yz=np.column_stack([y.ravel(),z.ravel()])
        store=[]
        for x in g:
            points=np.column_stack([np.full(G*G,x,dtype='f'),yz])+origin
            k=fitok(points)
            if k.any():store.append(points[k])
        points=np.concatenate(store)
        hit=(np.abs(points-origin)>.97*half).any(1).mean()
        return points, float(hit),float(g[1]-g[0])
    pts,clipped,delta=build(1.05*spatial,57)
    if clipped>.01:
        pts,clipped,delta=build(1.55*spatial,71)
    if clipped>.02:
        pts,clipped,delta=build(2.30*spatial,99)
    assert clipped<=.02,(clipped,len(pts))
    up=normalize(np.mean([-r[1] for r,*_ in cams],axis=0))
    cent=np.mean(pts,axis=0)
    Q=pts-cent
    H=Q-np.outer(Q@up,up)
    val,E=np.linalg.eigh(np.cov(H.T))
    axis=E[:,-1]
    # Sign convention: two most front-facing input directions are on the nose side.
    cam_rel=C-cent
    axis*=(-1 if np.mean(np.sort(cam_rel@axis)[-2:])+np.mean(np.sort(cam_rel@axis)[:2])>0 else 1)
    side=normalize(np.cross(up,axis))
    basis=np.stack((side,up,axis))
    q=Q@basis.T
    lo,hi=np.quantile(q,[.02,.98],axis=0)
    assert ((hi-lo)>0).all()
    def from_body(p):return p@basis+cent
    def rect(v,xa,ya,xb,yb):
        xx,yy=np.meshgrid(np.linspace(xa,xb,20),np.linspace(ya,yb,20))
        return np.stack((xx,yy,np.full_like(xx,v)),axis=-1)
    # Keep the rearmost usable panel, with as much contiguous area as possible.
    choices=[]
    width=hi[0]-lo[0]
    za=np.quantile(q[:,2],[.70,.75,.80,.85,.90,.93,.95,.97,.99])
    for iz,rear in enumerate(za):
        cut=q[np.abs(q[:,2]-rear)<max(delta*2,width*.025)]
        if len(cut)<80:continue
        l,h=np.quantile(cut[:,:2],[.03,.97],axis=0)
        for frac in (1.,.92,.84,.76,.68,.60,.52):
            yy=(l+h)*.5; dd=(h-l)*.5*frac
            zz=rect(rear,*(yy-dd),*(yy+dd))
            world=from_body(zz.reshape(-1,3))
            conf=float(fitok(world).mean())
            area=float(np.prod(dd*2)/np.prod(hi[:2]-lo[:2]))
            score=area*(.75+.25*iz/(len(za)-1))
            if conf>=.98:choices.append((score,conf,area,zz,iz))
    assert choices,'No viable plane from all six silhouettes'
    _,support,area,panel,iz=max(choices,key=lambda t:t[0])
    plane=from_body(panel.reshape(-1,3))
    phases=[]
    for off in (-.06,0.,.06):
        pp=panel.copy();pp[:,:,2]+=off*width
        phases.append(from_body(pp.reshape(-1,3)))
    persistence=[fitok(x) for x in phases]
    pv=np.stack(persistence); allthree=float(pv.all(0).mean())
    legal=tuple(float(k.mean()) for k in pv)
    rearview_guess=axis.tolist()
    
    return dict(basis=basis,origin=cent,body_width=width,plane_axes_grid=panel,
                hull=pts,grid=plane,candidate_grids=np.stack(phases),input_ok=pv)

OD=np.array([-.06,0.,.06])
roi=active_roi()
phi=np.stack([np.cos(i*np.pi*X)*np.cos(j*np.pi*Y)*ENV for i in range(4) for j in range(4)],-1)
def frame_features(F,ids,g):
    feats=[]
    for i in ids:
        a=F[i]; m=pic(a['mask']['path']).convert('L').point(lambda v:255 if v>127 else 0)
        bb=m.getbbox()
        img=np.asarray(pic(a['image']['path']).convert('RGB').crop(bb).resize((24,24)))/255
        b=np.asarray(m.crop(bb).resize((24,24)))>=128
        c=img[b]
        feats.append([np.log((bb[2]-bb[0])/(bb[3]-bb[1])),b.mean(),*c.mean(0),*c.std(0)])
    a=np.array(feats); pg=np.asarray(g['plane_axes_grid']); w=float(g['body_width'])
    valid=np.asarray(g['input_ok']).reshape(3,G,G)
    gridfeat=np.stack([valid[:,i:i+10,j:j+10].mean(axis=(1,2)) for i in (0,10) for j in (0,10)]).ravel()
    return np.r_[a.mean(0),a.std(0),np.ptp(pg[:,:,0])/w,np.ptp(pg[:,:,1])/w,gridfeat]

NEW=['416_57423_111044','121_14149_27577','406_54420_105669','426_59728_116050','442_63442_125404','504_72687_141371']
TH=np.array([-.06,0.,.06]); roi=active_roi()
phi=np.stack([np.cos(i*np.pi*X)*np.cos(j*np.pi*Y)*ENV for i in range(4) for j in range(4)],-1)
def runmask(pts,ins):
    good=np.ones(len(pts),bool)
    for a in ins:
        m=getmask(a); h,w=m.shape; uv,z=project(pts,cam(a)); x,y=np.rint(uv).astype(int).T
        ok=(z>0)&(x>=0)&(x<w)&(y>=0)&(y<h); ok2=np.zeros(len(pts),bool)
        d=distance_transform_edt(~m)
        ok2[ok]=d[y[ok],x[ok]]<=.005*min(w,h)
        good &= ok2
    return good

def model(depth):
    a={}
    for k,v in depth.items():
        a[k]=v
    return a

def prepare(k,engine,ck,don):
    arr=FR[k]; n=len(arr); input_idx=[j*(min(42,n)-1)//5 for j in range(6)]; ins=[arr[i] for i in input_idx]; iname=[a['frame_number'] for a in ins]
    g=scaffold(ins); center=g['origin'];axis=g['basis']; width=g['body_width']; g0=g['plane_axes_grid']
    body0=(g['hull']-center)@axis.T
    # Mirror only the occupied voxel envelope, then reject reflections outside any observed silhouette.
    mid=float(np.median(body0[:,0])); mir=body0.copy();mir[:,0]=2*mid-mir[:,0]
    mw=mir@axis+center; keep=runmask(mw,ins)
    body=np.concatenate((body0,mir[keep]),axis=0)
    # Try translating the fixed-area plate towards the rear, using ONLY its input-mask feasibility.
    for depth in np.arange(0.,.361,.03):
        pp=g0.copy();pp[:,:,2]+=depth*width
        if runmask(pp.reshape(-1,3)@axis+center,ins).mean()>=.95:shift=float(depth)
    p=g0.copy();p[:,:,2]+=shift*width
    # Three legal layers, same geometry and coverage mask in each arm.
    geo=[]; valid=[]
    for z in TH:
        a=p.copy();a[:,:,2]+=z*width; world=a.reshape(-1,3)@axis+center
        geo.append(world);valid.append(runmask(world,ins).reshape(G,G))
    legal=np.stack(valid,axis=-1); common=legal[:,:,1]&(roi|legal[:,:,1])
    assert common.sum()>=370
    x0,y0,z0=p[0,0]; dx=np.ptp(p[:,:,0]);dy=np.ptp(p[:,:,1])
    # Open the same back-panel rectangle in the hull for all methods, retaining the observed front/side shell.
    bx,by,bz=body.T
    # Cap the rear extent within the central patch; preserve the outer shell and non-rear body.
    inside=(bx>x0+.007*width)&(bx<x0+dx-.007*width)&(by>y0+.007*width)&(by<y0+dy-.007*width)
    rawbody=body@axis+center
    body=body[~(inside&(bz>z0-.071*width))]
    body=body@axis+center
    # Features available from the six input silhouettes and RGB only.
    F={a['frame_number']:a for a in ins}
    cf=frame_features(F,iname,g); cm,cs,ym,ys=ck
    z=(cf-cm)/cs
    ctens=torch.as_tensor(z[None],dtype=torch.float32,device=DEV)
    c=sample(engine,ctens.repeat(24,1),len(ys),451)*ys+ym
    cov=np.asarray([r['feat'] for r in don]); dcost=(((cov-cf)/cs)**2).mean(1)
    near=np.argsort(dcost)[:6]
    rng=np.random.default_rng(451); pick=rng.choice(near,size=24,replace=True)
    C0=np.asarray([r['y'] for r in don])[pick]
    def qfit(qq):
        err=np.where(legal,np.abs(qq[...,None]-TH),1e5)
        k=np.argmin(err,axis=-1)
        return np.where(roi,k,1)
    tp=np.stack([qfit(phi@u) for u in C0]);nn=np.stack([qfit(phi@u) for u in c])
    ratio=(np.ptp(p[:,:,1])/width)/(np.ptp(p[:,:,0])/width)
    priors=np.stack([phi@np.asarray(row['y']) for row in don])
    canonical=gaussian_filter(priors.mean(0),.7)
    def select(a):
        # Validity and surface continuity; generic donor-average shape as weak tie-breaker.
        def score(v):
            d=TH[v]; U=np.where(common,d,0.)
            border=np.abs(np.r_[U[1,:],U[-2,:],U[:,1],U[:,-2]])
            seam=border.mean()
            jag=(np.abs(np.diff(U,axis=0)).mean()+np.abs(np.diff(U,axis=1)).mean())*.5
            return 2*seam+jag+.25*np.abs(U[common]-canonical[common]).mean()
        return int(np.argmin([score(v) for v in a]))
    bestidx={'template':select(tp),'NCSN':select(nn)}
    # Rear-ish frames chosen from remaining cameras using calibrated directions only.
    rest=[a for a in arr if a['frame_number'] not in iname]
    pool=[rest[j*(len(rest)-1)//19] for j in range(20)]
    ranked=sorted([(angle(a,center,axis[2]),a['frame_number']) for a in pool],reverse=True)
    views=[i for d,i in ranked[:5] if d>.14]
    eval_kind='rear_by_geometry'
    if len(views)<3:
        def direction(frame):
            R0,T0,*_=cam(frame)
            return normalize(-T0@R0-center)
        observed=np.stack([direction(v) for v in ins])
        rank_alt=sorted([(float(np.arccos(np.clip(np.max(observed@direction(v)),-1,1))),v['frame_number']) for v in pool],reverse=True)
        views=[i for d,i in rank_alt[:5] if d>=.35]
        eval_kind='novel_angular_not_necessarily_rear'
    assert len(views)>=3, ('insufficient novel views',ranked[:5])
    st=dict(key=k,input=iname,other=views,eval_kind=eval_kind,view_angles=ranked[:5],active=int(common.sum()),shift_width=shift,choices=bestidx,
            new_mirror_points=int(keep.sum()),retained_voxel_support=len(body),candidate_seed=451)
    # The selection and inputs are committed before evaluation RGB/masks/depth.
    np.savez_compressed(out/(k+'_frozen.npz'),raw=rawbody,body=body,world_candidates=np.stack(geo),keep=common,template=tp,NCSN=nn,
            plane_xform=axis,center=center,width=width)
    return st,dict(body=body,raw=rawbody,geo=np.stack(geo),common=common,tp=tp,nn=nn,F={a['frame_number']:a for a in arr},width=width)

def evaluate(meta,g,overview,ridx):
    S=210
    def depth_image(pts,cam_0,H,W):
        uv,z=project(pts,cam_0);uv=np.rint((uv+.5)*np.array([S/W,THH/H])-.5).astype(int)
        x,y=uv.T; ok=(z>0)&(x>=0)&(x<S)&(y>=0)&(y<THH)
        b=np.full((THH,S),np.inf);np.minimum.at(b,(y[ok],x[ok]),z[ok])
        return minimum_filter(b,size=3)
    def full_model(v):
        flat=v.ravel(); ids=np.flatnonzero(g['common'].ravel())
        return g['geo'][flat[ids],ids]
    flat=np.ones((G,G),int)
    values={'plane':flat,'template':g['tp'][meta['choices']['template']],'NCSN':g['nn'][meta['choices']['NCSN']]}
    agg={q:{'input':[],'rear':[]} for q in ('raw','plane','template','NCSN')}; allR={'NCSN':[],'template':[]}
    for part,seq in [('input',meta['input']),('rear',meta['other'])]:
        for jj,i in enumerate(seq):
            a=g['F'][i]; H,W=a['image']['size'];THH=int(round(H*S/W))
            ref=np.asarray(pic(a['mask']['path']).convert('L').resize((S,THH),Image.Resampling.NEAREST))>=128
            cm=cam(a); common=depth_image(g['body'],cm,H,W)
            dz=depth_image(g['raw'],cm,H,W)
            pp={x:np.minimum(common,depth_image(full_model(q),cm,H,W)) for x,q in values.items()}
            if part=='rear':
                # Oracle check for coverage: best candidate on the rear reference, diagnostic only.
                for name,ls in [('template',g['tp']),('NCSN',g['nn'])]:
                    rr=[]
                    for q in ls:
                        zz=np.isfinite(np.minimum(common,depth_image(full_model(q),cm,H,W)))
                        rr.append(float((zz&ref).sum()/(zz|ref).sum()))
                    allR[name].append(rr)
            for tag,z in [('raw',dz),*pp.items()]:
                a0=np.isfinite(z)
                agg[tag][part].append(float((a0&ref).sum()/(a0|ref).sum()))
            if part=='rear' and jj==0:
                ims=[('Reference image',pic(a['image']['path']).convert('RGB').resize((S,THH)))]
                for tag,z in [('Raw hull',dz),*pp.items()]:
                    ok=np.isfinite(z)
                    f=np.full((THH,S),.93)
                    if ok.any():
                        low,high=np.quantile(z[ok],[.03,.97]); f[ok]=.85-.50*np.clip((z[ok]-low)/max(high-low,.001),0,1)
                    ims.append((tag,Image.fromarray(np.uint8(f*255)).convert('RGB')))
                dy=ridx*195
                d=ImageDraw.Draw(overview);d.text((4,dy+2),meta['key']+f' | novel camera {i}',fill='black')
                for jj,(tag,img) in enumerate(ims):
                    x=jj*(S+6); d.text((x+4,dy+18),tag,fill='black');overview.paste(img,(x,dy+32))
    res={t:{k:float(np.mean(q)) for k,q in r.items()} for t,r in agg.items()}
    # One fixed candidate across all evaluation views; never chooses a new candidate per view.
    oracle={k:float(np.max(np.mean(a,axis=0))) for k,a in allR.items()}
    def modes(A):
        D=np.stack([gaussian_filter(TH[i],1.5)[g['common']&roi] for i in A])
        pp=pdist(D,'cityblock')/D.shape[1]
        return {'p50_depth_difference':float(np.median(pp)), 'exact_unique':len({i.tobytes() for i in A}),
                'clusters_at_1pct':int(len(set(fcluster(linkage(pp,method='complete'),.01,criterion='distance'))))}
    return dict(selected_iou=res,oracle_rear_iou=oracle,diversity={'template':modes(g['tp']),'NCSN':modes(g['nn'])})
def main():
    d=json.loads((old/'training_rows.json').read_text())['accepted']
    chosen=[k for k in NEW if k not in {v['k'] for v in d}]
    test_set={r[0] for r in json.loads(content('toybus/set_lists/set_lists_fewview_dev.json'))['test']}
    assert not set(NEW)&test_set
    catalog={v['sequence_name'] for v in json.loads(gzip.decompress(content('toybus/sequence_annotations.jgz')))}
    chosen=[k for k in chosen if k in catalog]
    add_frames(chosen)
    with torch.serialization.safe_globals([np.core.multiarray._reconstruct,np.ndarray,np.dtype,type(np.dtype(np.float64))]):
        chk=torch.load(old/'trained_models.pth',map_location='cpu',weights_only=True)
    a,b,c,e=(chk[x] for x in ['feature_mean','feature_scale','coefficient_mean','coefficient_scale'])
    net=Net(len(c),len(a),True).to(DEV);net.load_state_dict(chk['ncsn']);net.eval()
    pp=[];fail=[]
    for k in chosen:
        try:
            meta,geo=prepare(k,net,(a,b,c,e),d)
            pp.append((meta,geo));print('FROZEN',meta,flush=True)
        except (ValueError,AssertionError,KeyError,np.linalg.LinAlgError) as exc:
            fail.append([k,str(exc)]); print('EXCLUDED',k,str(exc),flush=True)
    (out/'selection_before_evaluation.json').write_text(json.dumps(dict(accepted=[m for m,_ in pp],excluded=fail),indent=2),encoding='utf-8')
    if not pp:raise RuntimeError('No fresh object admitted')
    report=[];fig=Image.new('RGB',(1080,195*len(pp)),'white')
    for j,(m,g) in enumerate(pp):
        rr=evaluate(m,g,fig,j); report.append(dict(**m,**rr));print('RESULT',json.dumps(report[-1]),flush=True)
    fig.save(out/'novel_geometry_render.png')
    (out/'summary.json').write_text(json.dumps(dict(scenes=report,excluded=fail,scope='single-target-fixed geometry depth silhouettes; six input poses and masks; no learned 3DGS renderer, no model retraining'),indent=2),encoding='utf-8')
if __name__=='__main__':main()
