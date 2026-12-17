"""Frozen-score transfer to two rear-hidden CO3Dv2 scenes: no weights or appearance-specific refits."""
from pathlib import Path
import sys
from scipy.ndimage import map_coordinates
from scipy.spatial.distance import pdist
from scipy.sparse import coo_matrix
from heldout_ncsn_pilot import Net,sample,DEV
import torch
here=Path(__file__).resolve().parent
flags=sys.argv[1:] or ['442','420']; sys.argv=[sys.argv[0],'--refit-rgb']
exec((here/'train_toybus571_6view_3dgs.py').read_text(encoding='utf-8').split(chr(10)+'device=torch.device',1)[0])
R0=dst/'rear_transfer_checks'
reuse=(here/'audit_571_rear_completion_ablation.py').read_text(encoding='utf-8')
proc=(here/'rear426_layout_ncsn.py').read_text(encoding='utf-8')
exec(proc[proc.index("styles=("):proc.index("g0=torch.as_tensor")])
exec(proc[proc.index('def continuous_stats('):proc.index('bank=draw(feat,59427)')])
exec(proc[proc.index('def logistic('):proc.index('def rgbfor(')])
model=Net(9,2,True).to(DEV)
model.load_state_dict(torch.load(here/'rear426_layout_ncsn'/'procedural_layout_score.pth',map_location=DEV,weights_only=True)['weights'])
model.eval()
def grid(l,h,nx,ny):
    x,y=np.meshgrid(np.linspace(l[0],h[0],nx),np.linspace(l[1],h[1],ny))
    return np.c_[x.ravel(),y.ravel()]
def coords(F0,ids,rear_axis):
    g=scaffold([F0[k] for k in ids]);ct=g['origin']
    rights=np.array([cam(F0[k])[0][0] for k in ids]);_,UV=np.linalg.eigh(rights.T@rights)
    up=UV[:,0]
    if up@g['basis'][1]<0:up=-up
    X=g['hull']-ct;xf=X-np.outer(X@up,up)
    _,E=np.linalg.eigh(xf.T@xf); ax=E[:,-1]
    if ax@rear_axis<0:ax=-ax
    side=normalize(np.cross(up,ax));B=np.stack([side,up,ax])
    return g,ct,B
def pcolor(X,RGB,bw):
    gx,gy,gz=to_local(X).T
    sx=np.quantile(np.abs(gx),.47); a,b=np.quantile(gy,[.34,.82]);z1,z2=np.quantile(gz,[.20,.82])
    c=RGB[(np.abs(gx)>sx)&(gy>=a)&(gy<=b)&(gz>=z1)&(gz<=z2)]
    if len(c)<30:c=RGB
    hsv=np.asarray(Image.fromarray(np.uint8(np.clip(c[None],0,1)*255+.5),'RGB').convert('HSV'))[0]
    ok=(hsv[:,1]>58)&(hsv[:,2]>62)
    if ok.sum()<15:return np.median(c,axis=0)
    hue=hsv[ok,0].astype(float)/255
    vec=np.exp(2j*np.pi*(hue[:,None]-np.arange(36)[None]/36))
    near=np.abs(np.angle(vec))<.40
    j=near.sum(0).argmax()
    return np.quantile(c[ok][near[:,j]],.58,axis=0)
def colors(v,m):
    a,l,r,t,e=pattern(v,m,ux,uy);out=rgb_const(paint,len(P))
    for c,w in [(rubber,.66*r),(rubber,.48*t),(rubber,.72*e),(glass,.96*a),(lamp,.93*np.clip(2.4*l,0,1))]:
        out=out*(1-w[:,None])+c*w[:,None]
    return out.clip(0,1)
def xyz_base(side):
    q=np.load(O/'trained_600.npz');a=np.load(O/'trained_600_rgb_refit.npz')
    assert q['train_frames'].tolist()==a['train_frames'].tolist()==ids
    return (q['xyz'],a['rgb'],q['alpha'],q['cov'])
def source_obj_support():
    con=[]
    for k in ids:
        f=F0[k];m=getmask(f)
        con.append((cam(f),distance_transform_edt(~m),.005*min(m.shape)))
    def support(Q):
        carry=np.ones(len(Q),bool)
        for ca,d,e in con:
            q,z=project(Q,ca);x,y=np.rint(q).astype(int).T
            ix=np.flatnonzero((z>0)&(x>=0)&(y>=0)&(x<d.shape[1])&(y<d.shape[0]))
            safe=np.zeros(len(Q),bool);safe[ix]=d[y[ix],x[ix]]<=e
            carry&=safe
        return carry
    return support
def cap_choice():
    vh=to_local(g['hull']); loz,hiz=np.quantile(vh[:,2],[.04,.96]);length=hiz-loz
    mid=vh[(vh[:,2]>=loz+.39*length)&(vh[:,2]<=loz+.69*length)]
    l=np.array([np.quantile(mid[:,0],.04),np.quantile(mid[:,1],.14)])
    h=np.array([np.quantile(mid[:,0],.96),np.quantile(mid[:,1],.981)])
    half=(h-l)/2;cen=(h+l)/2
    opts=[]
    for zz in np.linspace(hiz-.22*length,hiz+.10*length,33):
        for f in (.95,.89,.83):
            for xx in (-.07,0,.07):
                for yy in (-.06,0,.06):
                    cc=cen+half*[xx,yy];a,b=cc-half*f,cc+half*f
                    Q=grid(a,b,16,16);legal=float(support(to_world(np.c_[Q,np.full(len(Q),zz)])).mean())
                    if legal>=.98:opts.append(((zz-loz)/length+.70*f*f,zz,a,b,legal))
    assert opts,'no common cap'
    return max(opts,key=lambda w:w[0])
old_render=render
report={}
for short in flags:
    render=old_render
    O0=R0/short
    d=json.loads((O0/'rear_hidden_manifest.json').read_text())
    O=O0/'source_only_adaptation'; O.mkdir(exist_ok=True)
    TARGET571=d['scene'];ids=d['train'];held=d['held']
    assert not set(ids)&set(held) and TARGET571 not in {x[0] for x in split['test']}
    F0={f['frame_number']:f for f in annotations if f['sequence_name']==TARGET571}
    g,ct,basis=coords(F0,ids,np.array(d['rear_axis']));bw=g['body_width']
    to_local=lambda x:(x-ct)@basis.T;to_world=lambda x:x@basis+ct
    support=source_obj_support();_,z0,plo,phi,legal=cap_choice()
    C4=np.asarray([plo,[phi[0],plo[1]],phi,[plo[0],phi[1]]])
    corners=to_world(np.c_[C4,np.full(4,z0)])
    Oadapt=O; O=O0
    base=xyz_base(short);O=Oadapt;paint=pcolor(base[0],base[1],bw)
    glass=paint*np.array([.28,.32,.47]);rubber=paint*np.array([.46,.48,.55]);lamp=np.array([.92,.055,.032])
    mix=lambda b,a:tuple(np.concatenate((u,v)) for u,v in zip(b,a))
    exec(reuse[reuse.index('front0='):reuse.index('legacy=make(')])
    W,H=(phi-plo).tolist()
    UV0=grid(plo,phi,35,37);P=to_world(np.c_[UV0,np.full(len(UV0),z0)])
    u=(UV0-plo)/(phi-plo);ux,uy=u.T
    dx,dy=W/34,H/36;CV=basis.T@np.diag([(1.22*dx)**2,(1.22*dy)**2,(.003*bw)**2])@basis
    V=np.repeat(CV[None],len(P),axis=0);a0=.83*np.clip(np.min(np.c_[u,1-u],axis=1)/.13,.20,1.)
    n=len(base[0]);risk0=np.zeros(n)
    for k,(ca,gt,fg,b,a) in front.items():
        _,_,layers,_=dr(k,base,ca)
        for j,sl,_,tc,_ in layers:risk0[j]=max(risk0[j],float(tc.sum()))
    xyzL=to_local(base[0]);fr=(xyzL[:,:2]-plo)/(phi-plo)
    eligible=(np.min(np.c_[fr,1-fr],axis=1)>=0)&(np.abs(xyzL[:,2]-z0)<.15*bw)&(risk0<1.8)
    b0=(base[0],base[1],base[2]*np.where(eligible,.36,1.),base[3])
    risk=np.zeros(len(P))
    for k,(ca,gt,fg,b,a) in front.items():
        _,_,layers,_=dr(k,make(P,rgb_const(paint,len(P)),a0,V,b0),ca)
        q=np.zeros(len(P))
        for j,sl,aa,tc,_ in layers:
            if j<n:continue
            m=fg[sl]
            err=np.abs(paint-b[sl]/np.maximum(a[sl][...,None],.16)).mean(-1)
            q[j-n]=((tc[m]*(.13+err[m])).sum()+2.6*tc[~m].sum())/max(1,int(fg.sum()))
        risk=np.maximum(risk,q)
    risk=np.clip(risk/np.quantile(risk[risk>1e-9],.66),0,8)
    # 571's panel coefficients are frozen; only automatic source-guard attenuation is allowed.
    Au=np.clip(a0*np.exp(-3.1*risk)*.78375,0,.97)
    hi=(uy>.48)&(uy<.84)&(ux>.16)&(ux<.84)
    low=(uy>=.12)&(uy<=.49)&(ux>.12)&(ux<.88)&(~hi)
    c=np.maximum(.93-Au,0)*hi;gives=Au*low
    amount=.11*min(c.sum(),gives.sum())
    Au=Au-amount*gives/gives.sum()+amount*c/c.sum()
    # Feedback: broaden only common opacity; source photographs and virtual renders select the same shell for every sampler.
    trials=[]
    for lam in (.8,1.55,3.1,4.5):
        for fac0 in (.67,1.,1.4,1.9,2.6,3.3):
            A0=np.clip(a0*np.exp(-lam*risk)*.78375*fac0,0,.94)
            hi=(uy>.48)&(uy<.84)&(ux>.16)&(ux<.84)
            low=(uy>=.12)&(uy<=.49)&(ux>.12)&(ux<.88)&(~hi)
            c=np.maximum(.95-A0,0)*hi;gives=A0*low
            amount=.11*min(c.sum(),gives.sum())
            A0=A0-amount*gives/gives.sum()+amount*c/c.sum()
            blank0=make(P,rgb_const(paint,len(P)),A0,V,b0)
            cg,ok=guard(blank0)
            dg,dk=guard(make(P,rgb_const(glass,len(P)),A0,V,b0))
            if ok and dk:
                vv=visibility(blank0);trials.append((min(vv[:,1]),float(vv[:,0].mean()),fac0,lam,A0))
    if trials:
        _,_,fac,lam,A=max(trials,key=lambda v:v[:2])
        ok_geom=True
    else:
        A=Au*.32;fac=.32;lam=3.1;ok_geom=False
    print('SOURCE_ONLY_SEARCH',short,'passes',len(trials),'selected_lambda',lam,flush=True)
    blank=make(P,rgb_const(paint,len(P)),A,V,b0)
    visible=visibility(blank)
    print('TRANSFER GEOM',short,'scale',fac,'guard',ok_geom,'vis',visible.tolist(),'palette',paint.tolist(),flush=True)
    cache={}
    def key(ca):return tuple(np.asarray(ca[1]).round(10))+tuple(ca[-1])
    def render(k,sc,ca):
        if len(sc[0])!=len(blank[0]) or not np.array_equal(sc[2],blank[2]):return old_render(k,sc,ca)
        if key(ca) not in cache:
            rb,ab,ll,_=dr('cached',blank,ca)
            row=[];col=[];vv=[];ix=np.arange(ab.size).reshape(ab.shape)
            for j,sl,_,tc,_ in ll:
                if j<n:continue
                keep=tc>1e-9
                row.append(ix[sl][keep]);col.append(np.full(keep.sum(),j-n));vv.append(tc[keep])
            M=coo_matrix((np.concatenate(vv),(np.concatenate(row),np.concatenate(col))),shape=(ab.size,len(P))).tocsr()
            cache[key(ca)]=(M,rb,ab)
        M,rb,ab=cache[key(ca)]
        return rb+(M@(sc[1][n:]-paint)).reshape(rb.shape),ab
    rr=make(P,rgb_const(lamp,len(P)),A,V,b0)
    err=float(np.abs(render('cache',rr,virt[0])[0]-old_render('native',rr,virt[0])[0]).max())
    assert err<2e-6
    blankviews={a:render('blank',blank,ca)[0] for a,ca in virt.items()}
    exec(reuse[reuse.index('Ygray=np.array'):reuse.index('options={}')])
    feat=np.array([np.clip((H/bw-.95)/.35,-1,1),np.clip((paint[1]/max(paint[0],.035)-.72)/.25,-1,1)])
    bank=draw(feat,91345,48)
    tally={}; options={}; outmodels={'3DGS':base,'Shared cap':blank}
    for nm in ('Gaussian','Procedural mixture','NCSN'):
        ZZ=bank[nm];modes,valid=continuous_stats(ZZ,feat);rec=[];selected={}
        for i,(v,m,ok) in enumerate(zip(ZZ,modes,valid)):
            cc=colors(v,m);sc=make(P,cc,A,V,b0)
            g1,l1,*_=pattern(v,m,ux,uy); marks=rendered_check(sc,g1,l1)
            seen=bool(min(t[0] for t in marks)>.105 and min(t[1] for t in marks)>.065)
            _,yes=guard(sc)
            rec.append((bool(ok),yes,seen,marks[1][2],min(m0[0] for m0 in marks),min(m0[1] for m0 in marks)))
            if ok and yes and seen:selected.setdefault(int(m),i)
        kept=[v[3] for v in rec if all(v[:3])]
        distance=float(np.mean(pdist(np.stack(kept).astype(bool),metric='jaccard'))) if len(kept)>1 else None
        tally[nm]=dict(valid=sum(x[0] for x in rec),guard=sum(x[1] for x in rec),visible=sum(x[2] for x in rec),
              usable=len(kept),modes=sorted(selected),pairwise_mask_jaccard_distance=distance,window_contrast_p90=float(np.quantile([v[4] for v in rec],.90)),lamp_contrast_p90=float(np.quantile([v[5] for v in rec],.90)))
        print('TRANSFER',short,nm,tally[nm],flush=True)
        label0={'Gaussian':'Random','Procedural mixture':'Template','NCSN':'NCSN'}[nm]
        if not selected:
            idsout=np.flatnonzero(valid); j=int(idsout[0]) if len(idsout) else 0
            outmodels[label0+' (not passed)']=make(P,colors(ZZ[j],int(modes[j])),A,V,b0)
        else:
            limit=1 if nm=='Gaussian' else 3
            for m,i in sorted(selected.items())[:limit]:
                outmodels[f'{label0} {m+1}']=make(P,colors(ZZ[i],m),A,V,b0)
        np.savez_compressed(O/(label0.lower()+'_proposals.npz'),params=ZZ,modes=modes,pass_rule=[x[0] for x in rec],
                            pass_source=[x[1] for x in rec],pass_visible=[x[2] for x in rec])
    # Held rear photos only used here, after all models and selections are frozen.
    summary={'scene':TARGET571,'source':ids,'held':held,'panel_center_support':legal,'input_only_scale':fac,
        'geometry_guard':ok_geom,'geometry_virtual_coverage':visible.tolist(),'geometry_pass':bool(ok_geom and min(visible[:,1])>=.50),
        'frozen_condition':feat.tolist(),'palette':paint.tolist(),'metrics':tally}
    report[short]=summary
    (O/'transfer_metrics.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    D=np.array(held)
    row=[]
    for k in held:
        ca,gt,fg=lightcam(F0,k);y,x=np.where(fg);pad=11
        if not len(x):
            xy,_=project(g['hull'][::6],ca[:4]);x,y=np.rint(xy).astype(int).T
            print('HELD_MASK_EMPTY_CROP_FROM_SOURCE_HULL',short,k,flush=True)
        box=(max(0,x.min()-pad),max(0,y.min()-pad),min(fg.shape[1],x.max()+pad+1),min(fg.shape[0],y.max()+pad+1))
        row.append((f'Held {k:03}',ca,gt,box))
    for ang,ca in virt.items():
        xy,_=project(corners,ca[:4]);x,y=xy.T
        box=(max(0,int(x.min())-34),max(0,int(y.min())-42),min(ca[-1][0],int(x.max())+34),min(ca[-1][1],int(y.max())+31))
        row.append((f'Virtual {ang:+}',ca,None,box))
    cols=['Photo',*outmodels];w,hh=167,144
    board=Image.new('RGB',(w*len(cols),hh*len(row)),'white');pen=ImageDraw.Draw(board)
    for j,(tag,ca,gt,box) in enumerate(row):
        for i,label in enumerate(cols):
            pen.text((i*w+4,j*hh+4),f'{tag} | {label}',fill='black')
            im=gt if label=='Photo' else render(tag,outmodels[label],ca)[0]
            if im is None:continue
            tile=Image.fromarray(np.uint8(im.clip(0,1)*255+.5)).crop(box)
            ss=min((w-4)/tile.width,(hh-22)/tile.height)
            tile=tile.resize((round(ss*tile.width),round(ss*tile.height)),Image.Resampling.BICUBIC)
            board.paste(tile,(i*w+(w-tile.width)//2,j*hh+20+(hh-20-tile.height)//2))
    board.save(O/f'{short}_rear_transfer.png')
(R0/'source_adapted_transfer_summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
