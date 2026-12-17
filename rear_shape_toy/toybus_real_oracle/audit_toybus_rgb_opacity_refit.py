"""Six-view photometric refit of native Gaussian attributes. No held-out fitting."""
from pathlib import Path
from scipy.sparse import coo_matrix,vstack
from scipy.optimize import minimize
here=Path(__file__).resolve().parent
exec((here/'audit_toybus_surface_bridges.py').read_text(encoding='utf-8').split(chr(10)+'report={}; panels=[]',1)[0])
def dr(k,sc,ca,record=False):
    X,C,A,cov=sc
    R,T,F,P,wh=ca
    rend.poses={k:(R,T,np.r_[wh,F,P])}
    rend.xyz=X;rend.alpha=A;rend.cov=cov
    rend.sh=np.zeros((len(X),16,3),np.float32);rend.sh[:,0]=(C-.5)/.28209479177387814
    return rend.render(k,record=record)
def imat(k,sc,ca):
    rgb,a,layers,co=dr(k,sc,ca,True)
    idx=np.arange(a.size).reshape(a.shape)
    rows=[];cols=[];vals=[]
    for j,sl,_,tc,_ in layers:
        mask=tc>0
        rows.append(idx[sl][mask]);cols.append(np.full(mask.sum(),j));vals.append(tc[mask])
    mat=coo_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),shape=(a.size,len(sc[0]))).tocsr()
    assert np.max(np.abs((mat@co).reshape(rgb.shape)-rgb))<2e-5
    return mat,a
def color_fit(C,sc,prepared):
    mats=[];ts=[];ws=[]
    for k,ca,gt,fg,edge in prepared:
        mat,a=imat(k,sc,ca)
        take=fg&(a>.15)
        weights=np.sqrt(1+.70*edge[take])
        mats.append(mat[take.ravel()].multiply(weights[:,None]).tocsr())
        ts.append(gt[take]*weights[:,None])
    M=vstack(mats,format='csr').astype(np.float64);y=np.concatenate(ts).astype(np.float64)
    MT=M.T.tocsr()
    ridge=.18+1.1*np.asarray(M.power(2).sum(axis=0)).ravel()*.055
    def fun(z):
        c=z.reshape(C.shape);e=M@c-y;d=c-C
        return (float(.5*(e*e).sum()+.5*(ridge[:,None]*d*d).sum()),(MT@e+ridge[:,None]*d).ravel())
    r=minimize(fun,C.ravel().clip(0,1).astype(np.float64),jac=True,method='L-BFGS-B',bounds=[(0,1)]*C.size,options={'maxiter':130,'ftol':1e-10})
    assert np.isfinite(r.x).all()
    return r.x.reshape(C.shape),int(r.nit)
def alpha_fit(sc,prepared):
    _,_,a,_=sc; benefit=np.zeros(len(a));inmass=np.zeros(len(a));outmass=np.zeros(len(a))
    for k,ca,gt,fg,edge in prepared:
        mat,aa=imat(k,sc,ca)
        interior=distance_transform_edt(fg)>=3
        t=mat.T.tocsr()
        benefit+=t@(np.clip(.92-aa,0,1)*interior).ravel()
        inmass+=t@interior.ravel().astype(float)
        outmass+=t@(~fg).ravel().astype(float)
    gate=(inmass>1.5)&(outmass/(inmass+1e-6)<.025)
    delta=np.where(gate,np.clip(benefit/(inmass+1e-6),0,.38)*.70,0)
    return np.clip(a+delta,.64,.90)
report={};panels=[]
for sid,(_,held) in config.items():
    F={f['frame_number']:f for f in annotations if f['sequence_name']==sid}
    data=np.load(out/(sid+'_Wide_6.npz'));X,C=data['xyz'],data['rgb'];bw=float(data['width'])
    ids=data['frames'].tolist();assert not set(ids)&set(held)
    sh=np.load(dst/(sid+'_same_colour_covariance.npz'))
    cov=np.repeat((np.eye(3)*(.037*bw)**2)[None],len(X),axis=0);cov[sh['indices']]=sh['cov']
    a0=np.full(len(X),.64)
    base=(X,C,a0,cov)
    prepared=[]
    for k in ids:
        ca,gt,fg=lightcam(F,k)
        gray=gt@np.array([.299,.587,.114]);gy,gx=np.gradient(gaussian_filter(gray,.65))
        edge=np.hypot(gy,gx);edge=np.clip(edge/.10,0,1)
        prepared.append((k,ca,gt,fg,edge))
    ca1,n1=color_fit(C,base,prepared)
    a1=alpha_fit(base,prepared)
    ca2,n2=color_fit(C,(X,C,a1,cov),prepared)
    arms={'Starting render':base,'RGB refit':(X,ca1,a0,cov),'RGB + opacity':(X,ca2,a1,cov)}
    rec={t:{} for t in arms}
    for k in ids+held:
        ca,gt,fg=lightcam(F,k)
        inner=distance_transform_edt(fg)>=4
        def gray(im):return im@np.array([.299,.587,.114])
        g=gaussian_filter(gray(gt),.7);dy,dx=np.gradient(g);gg=np.hypot(dx,dy)
        edge=inner&(gg>=np.quantile(gg[inner],.85))
        photos={'CO3D photo':gt}
        for tag,s in arms.items():
            rgb,aa,*_=dr(k,s,ca)
            rgb=rgb.clip(0,1)
            r=metric(rgb,aa,gt,fg)
            dy,dx=np.gradient(gaussian_filter(gray(rgb),.7))
            r.update(inner_low_alpha=float((aa[inner]<.5).mean()),
                     alpha_grain=float(np.abs(aa-gaussian_filter(aa,1.15))[inner].mean()),
                     edge_error=float(np.abs(np.hypot(dx,dy)-gg)[edge].mean()))
            rec[tag][k]=r;photos[tag]=rgb
            if tag=='Starting render':
                photos['Alpha diagnostic']=np.repeat(aa[...,None],3,axis=-1)
        if k in (held[1],held[2],held[-1],ids[1]):
            y,x=np.where(fg);pad=9
            panels.append((sid,k,k in ids,photos,rec,(max(0,x.min()-pad),max(0,y.min()-pad),min(fg.shape[1],x.max()+pad+1),min(fg.shape[0],y.max()+pad+1))))
    agg={t:{'input':mean([m[k] for k in ids]),'novel':mean([m[k] for k in held]),'by_frame':m} for t,m in rec.items()}
    report[sid]=dict(input=ids,held=held,colour_fit_steps=[n1,n2],opacity_changed=int((a1>a0).sum()),metrics=agg)
    print(sid,json.dumps({t:{u:m[u] for u in ('input','novel')} for t,m in agg.items()}),flush=True)
    np.savez_compressed(dst/(sid+'_rgb_opacity_refit.npz'),rgb_only=ca1,rgb=ca2,opacity=a1)
cols=['CO3D photo','Starting render','Alpha diagnostic','RGB refit','RGB + opacity']
w,h=310,163
img=Image.new('RGB',(w*len(cols),h*len(panels)),'white')
pen=ImageDraw.Draw(img)
for i,(sid,k,inp,photos,rec,box) in enumerate(panels):
    for j,tag in enumerate(cols):
        tile=Image.fromarray(np.uint8(np.clip(photos[tag],0,1)*255+.5)).crop(box)
        s=min((w-4)/tile.width,(h-23)/tile.height);tile=tile.resize((round(tile.width*s),round(tile.height*s)),Image.Resampling.BICUBIC)
        pen.text((j*w+7,i*h+6),f"{sid.split('_')[0]} / {k} {'input' if inp else 'novel'} | {tag}",fill='black')
        img.paste(tile,(j*w+(w-tile.width)//2,i*h+22+(h-22-tile.height)//2))
img.save(dst/'rgb_opacity_refit_comparison.png')
(dst/'rgb_opacity_refit_metrics.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
