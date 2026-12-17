"""Add small bridging splats between same-surface neighbours without scaling old splats."""
from pathlib import Path
from scipy.ndimage import gaussian_filter
here=Path(__file__).resolve().parent
exec((here/'audit_toybus_local_holes.py').read_text(encoding='utf-8').split(chr(10)+'report={}',1)[0])
def render(v,sc,cam0):
    X,C,A,cov=sc
    R,T,F,P,wh=cam0
    rend.poses={v:(R,T,np.r_[wh,F,P])}
    rend.xyz=X;rend.alpha=A;rend.cov=cov
    rend.sh=np.zeros((len(X),16,3),np.float32);rend.sh[:,0]=(C-.5)/.28209479177387814
    return rend.render(v)[:2]
def make_candidates(X,C,bw):
    tree=cKDTree(X)
    dd,ii=tree.query(X,k=9)
    neigh=X[ii]
    q=neigh-neigh.mean(axis=1,keepdims=True)
    ev,Q=np.linalg.eigh(np.einsum('nki,nkj->nij',q,q)/9)
    N=Q[:,:,0]
    planar=(ev[:,0]<.20*np.maximum(ev[:,1],1e-9))
    pairs=np.unique(np.sort(np.stack([np.repeat(np.arange(len(X)),5),ii[:,1:6].ravel()],1),axis=1),axis=0)
    a,b=pairs.T;D=X[b]-X[a];d=np.linalg.norm(D,axis=1)
    u=D/np.maximum(d[:,None],1e-12)
    valid=planar[a]&planar[b]
    valid&=np.abs(np.sum(N[a]*N[b],axis=1))>.82
    valid&=np.maximum(np.abs(np.sum(N[a]*u,axis=1)),np.abs(np.sum(N[b]*u,axis=1)))<.28
    valid&=(d>max(.025*bw,np.quantile(dd[:,1],.45)))&(d<.13*bw)
    dc=np.max(np.abs(C[a]-C[b]),axis=1)
    valid&=dc<.17
    a,b=a[valid],b[valid]; d=d[valid]; u=u[valid]; dc=dc[valid]
    P=(X[a]+X[b])*.5
    n=N[a]+np.where(np.sum(N[a]*N[b],axis=1,keepdims=True)>=0,1,-1)*N[b]
    n/=np.linalg.norm(n,axis=1,keepdims=True)
    away=tree.query(P)[0]/bw
    ok=away>.015
    return P[ok],((C[a]+C[b])*.5)[ok],n[ok],u[ok],away[ok],d[ok]/bw,dc[ok]
def link_same_colour(X,C,bw):
    tree=cKDTree(X)
    d,ii=tree.query(X,k=10)
    q=X[ii];q=q-q.mean(axis=1,keepdims=True)
    ev,E=np.linalg.eigh(np.einsum('nki,nkj->nij',q,q)/q.shape[1])
    normal=E[:,:,0]
    planar=ev[:,0]<.28*np.maximum(ev[:,1],1e-9)
    cov=np.repeat(np.eye(3)[None],len(X),axis=0)
    gains=np.zeros(len(X))
    for i in range(len(X)):
        if not planar[i]:continue
        js=ii[i,1:];ds=d[i,1:]/bw
        delta=X[js]-X[i]
        u=delta/np.maximum(d[i,1:,None],1e-10)
        flat=(np.abs(u@normal[i])<.34)&(np.abs(normal[js]@normal[i])>.80)
        color=np.max(np.abs(C[js]-C[i]),axis=1)
        good=(ds>=.032)&(ds<.13)&flat&(color<.16)
        if not good.any():continue
        units=u[good]-(u[good]@normal[i])[:,None]*normal[i]
        units/=np.maximum(np.linalg.norm(units,axis=1,keepdims=True),1e-10)
        strength=(.5+.5*(1-color[good]/.16))*np.clip(ds[good]/.08,.55,1)
        # Disallow stretch if a contrasting nearby primitive lies along that axis.
        blocked=flat&(ds<.115)&(color>.19)
        if blocked.any():
            safe=(np.abs(units@u[blocked].T)<.81).all(axis=1)
            strength=strength[safe];units=units[safe]
        if not len(strength):continue
        # Extend support on the tangent plane; normal width stays exactly unchanged.
        mat=np.einsum('ni,nj,n->ij',units,units,strength)
        val,vec=np.linalg.eigh(mat)
        if val[-1]<=0:continue
        sizes=1+0.39*np.minimum(1.,val/val[-1])*min(1.,.65+.35*strength.max())
        update=(vec*sizes**2)@vec.T
        cov[i]=update
        gains[i]=sizes[-1]-1.
    return cov*(.037*bw)**2,gains

shape_only='--same-colour' in sys.argv
variant_name='Same-colour direction' if shape_only else 'Surface bridges'
stem='same_colour_direction' if shape_only else 'surface_bridge'
report={}; panels=[]
for sid,(_,held) in config.items():
    F={f['frame_number']:f for f in annotations if f['sequence_name']==sid}
    data=np.load(out/(sid+'_Wide_6.npz'));X,C=data['xyz'],data['rgb']
    ids=data['frames'].tolist();assert not set(ids)&set(held)
    bw=float(data['width']);W=.037*bw
    base=(X,C,np.full(len(X),.64),np.repeat((np.eye(3)*W**2)[None],len(X),axis=0))
    if shape_only:
        cov0,gains=link_same_colour(X,C,bw)
        s=np.flatnonzero(gains>0)
        P=X;order=s
        res=(*base[:3],cov0)
        assert all(np.array_equal(a,b) for a,b in zip(base[:3],res[:3]))
    else:
        P,cp,n,u,gap,length,dc=make_candidates(X,C,bw)
        safe=np.ones(len(P),bool);seen=np.zeros(len(P),int);deficit=np.zeros(len(P))
        for k in ids:
            ca,gt,fg=lightcam(F,k)
            _,a=render(k,base,ca)
            uv,z=project(P,ca[:4]); px,py=np.rint(uv).astype(int).T
            w,h=ca[-1]
            j=np.flatnonzero((z>0)&(px>=0)&(py>=0)&(px<w)&(py<h))
            margin=np.full(len(P),-1.0);margin[j]=distance_transform_edt(fg)[py[j],px[j]]
            safe &= margin>=1.
            R,T,*_=ca;camera=-T@R
            ray=camera-P;ray/=np.maximum(np.linalg.norm(ray,axis=1,keepdims=True),1e-10)
            angle=np.abs(np.sum(ray*n,axis=1))
            j=j[(margin[j]>=2.5)&(angle[j]>=.25)]
            seen[j]+=1
            deficit[j]=np.maximum(deficit[j],1-a[py[j],px[j]])
        order=np.flatnonzero(safe&(seen>0)&(deficit>.12))
        score=(gap/.04)*(.65+deficit)*(1-.40*dc/.17)
        order=order[np.argsort(-score[order],kind='stable')]
        chosen=[]
        for j in order:
            if not chosen or np.min(np.linalg.norm(P[chosen]-P[j],axis=1))>=.028*bw:
                chosen.append(j)
            if len(chosen)>=round(.75*len(X)):break
        s=np.array(chosen,dtype=int)
        # Thin across the surface, short across the visible gap, with no original primitive changed.
        n0=n[s];u0=u[s]-np.sum(u[s]*n0,axis=1,keepdims=True)*n0
        u0/=np.maximum(np.linalg.norm(u0,axis=1,keepdims=True),1e-10)
        v0=np.cross(n0,u0)
        E=np.stack((u0,v0,n0),axis=1)
        extent=np.c_[np.clip(length[s]*.61,.017,.031),np.full(len(s),.021),np.full(len(s),.009)]*bw
        cov=np.einsum('nki,nk,nkj->nij',E,extent**2,E)
        add=(P[s],cp[s],np.full(len(s),.43),cov)
        res=tuple(np.concatenate((a,b),axis=0) for a,b in zip(base,add))
        assert all(np.array_equal(a,b[:len(X)]) for a,b in zip(base,res))
    opt={'Baseline':base,'Size +15%':(*base[:3],base[3]*1.15**2),variant_name:res}
    records={t:{} for t in opt}
    for k in held+ids:
        ca,gt,fg=lightcam(F,k)
        er=distance_transform_edt(fg)>=4
        def gray(im):return im@np.array([.299,.587,.114])
        gg=gaussian_filter(gray(gt),.7)
        gy,gx=np.gradient(gg);gt_grad=np.hypot(gy,gx)
        edge=er&(gt_grad>=np.quantile(gt_grad[er],.85))
        photos={'CO3D photo':gt}
        for tag,variant in opt.items():
            rgb,aa=render(k,variant,ca);rgb=np.clip(rgb,0,1)
            m=metric(rgb,aa,gt,fg)
            ry,rx=np.gradient(gaussian_filter(gray(rgb),.7));gr=np.hypot(ry,rx)
            m.update(inner_low_alpha=float((aa[er]<.5).mean()),
                     alpha_grain=float(np.abs(aa-gaussian_filter(aa,1.15))[er].mean()),
                     true_edge_gradient_error=float(np.abs(gr-gt_grad)[edge].mean()))
            records[tag][k]=m
            photos[tag]=rgb
        if k in (held[1],held[2],held[-1]):
            yy,xx=np.where(fg);pad=10
            bbox=(max(0,xx.min()-pad),max(0,yy.min()-pad),min(fg.shape[1],xx.max()+pad+1),min(fg.shape[0],yy.max()+pad+1))
            panels.append((sid,k,photos,records,bbox))
    stats={t:{'input':mean([m[k] for k in ids]),'novel':mean([m[k] for k in held]),'by_frame':m} for t,m in records.items()}
    report[sid]=dict(candidates=len(P),accepted_before_spacing=len(order),added=(0 if shape_only else len(s)),changed_shape=(len(s) if shape_only else 0),base_points=len(X),inputs=ids,held=held,metrics=stats)
    if shape_only: np.savez_compressed(dst/(sid+'_same_colour_covariance.npz'),indices=s,cov=cov0[s])
    else: np.savez_compressed(dst/(sid+'_surface_bridge_splats.npz'),xyz=add[0],rgb=add[1],alpha=add[2],cov=add[3])
    print(sid,len(P),len(order),len(s),json.dumps({t:m['novel'] for t,m in stats.items()}),flush=True)
w,h=360,196
cols=['CO3D photo','Baseline','Size +15%',variant_name]
canv=Image.new('RGB',(w*len(cols),h*len(panels)),'white');dd=ImageDraw.Draw(canv)
for i,(sid,k,photos,m,box) in enumerate(panels):
    for j,tag in enumerate(cols):
        suffix='' if tag not in m else f" | IoU {m[tag][k]['iou']:.3f}"
        dd.text((j*w+6,i*h+7),f"{sid.split('_')[0]} / {k} | {tag}{suffix}",fill='black')
        tile=Image.fromarray(np.uint8(np.clip(photos[tag],0,1)*255+.5)).crop(box)
        tile.thumbnail((w-6,h-24))
        if tile.width < w-10 and tile.height < h-30:
            z=min((w-6)/tile.width,(h-24)/tile.height)
            tile=tile.resize((round(tile.width*z),round(tile.height*z)),Image.Resampling.BICUBIC)
        canv.paste(tile,(j*w+(w-tile.width)//2,i*h+22+(h-22-tile.height)//2))
canv.save(dst/(stem+'_comparison.png'))
(dst/(stem+'_metrics.json')).write_text(json.dumps(report,indent=2),encoding='utf-8')
