"""A non-NCSN upper bound: replace the hidden rear with two independent 3D zero sets."""
from pathlib import Path
from scipy.ndimage import gaussian_filter,map_coordinates,label
from scipy.spatial import cKDTree,ConvexHull
from PIL import ImageFont
p=Path(__file__).resolve().parent
s=(p/'audit_420_reconstruct_then_shape.py').read_text(encoding='utf8')
exec(compile(s[:s.index('def basis5')].replace("O/'shape_stage'","O/'verified_stage'"),str(p/'audit_420_reconstruct_then_shape.py'),'exec'))
assert TARGET571.startswith('420_') and ids==[171,108,202,151,185,161]
H0=to_local(g['hull'])
zlo,zhi=np.quantile(H0[:,2],[.03,.975]); xl,xh=np.quantile(H0[:,0],[.06,.94]); yl,yh=np.quantile(H0[:,1],[.13,.91])
zc=np.quantile(H0[(H0[:,1]>yl)&(H0[:,1]<yh)&(abs(H0[:,0]-(xl+xh)/2)<.40*(xh-xl)),2],.952)
cut=zc-.29*bw
step=.026*bw
lo,hi=np.quantile(H0,[.006,.994],axis=0);lo-=.10*bw;hi+=.10*bw
seq=[np.linspace(a,b,int(np.ceil((b-a)/step))+1) for a,b in zip(lo,hi)]
sz=np.array([v[1]-v[0] for v in seq])
grid0=np.stack(np.meshgrid(*seq,indexing='ij'),-1)
field=[];cams={k:lightcam(F0,k,440) for k in ids}
Pp=to_world(grid0.reshape(-1,3))
for k,(ca,gt,fg) in cams.items():
   d=distance_transform_edt(fg)-distance_transform_edt(~fg)
   uv,zz=project(Pp,ca[:4]);uv=np.clip(uv,-1e5,1e5)
   q=map_coordinates(d,[uv[:,1],uv[:,0]],order=1,mode='constant',cval=-40)
   field.append(q*np.maximum(zz,.001)/float(np.mean(ca[2])))
S=np.min(field,axis=0).reshape(grid0.shape[:3])
S[[0,-1],:,:]=S[:,[0,-1],:]=S[:,:,[0,-1]]=-step*2
H=gaussian_filter(S,1.30)
xx,yy,zz=grid0.transpose(3,0,1,2)
u=(xx-(xl+xh)/2)/((xh-xl)/2); v=(yy-yl)/(yh-yl)
cx=np.minimum(abs(u),1.6)
def ev(name):
    # Distinct continuous surfaces in a volume, not an overlay or splat displacement.
    if name=='Rounded upright':
        end=zc+bw*(.030-.105*cx**2-.075*(2*v-1)**2)
    else:
        end=zc+bw*(.030-.105*cx**2-.075*(2*v-1)**2-.25*np.clip((v-.39)/.58,0,1))
    F=gaussian_filter(np.minimum(H,end-zz),.55)
    comps,m=label(F>0);cnt=np.bincount(comps.ravel());cnt[0]=0
    F[(F>0)&(comps!=cnt.argmax())]=-step
    gg=np.stack(np.gradient(F,*sz),axis=-1)
    plist=[];nlist=[]
    for d in range(3):
        i=[slice(None)]*3;j=i.copy();i[d]=slice(0,-1);j[d]=slice(1,None)
        a,b=F[tuple(i)],F[tuple(j)]; mm=np.stack(np.where((a>0)!=(b>0)),1);nn=mm+np.eye(3,dtype=int)[d]
        aa=F[tuple(mm.T)];bb=F[tuple(nn.T)];t=aa/(aa-bb)
        l=lo+(mm+t[:,None]*np.eye(3)[d])*sz
        g0=-((1-t[:,None])*gg[tuple(mm.T)]+t[:,None]*gg[tuple(nn.T)])
        g0/=np.linalg.norm(g0,axis=1,keepdims=True).clip(1e-8)
        idx=(np.argmax(abs(g0),axis=1)==d)&(l[:,2]>cut-.045*bw)
        plist.append(l[idx]);nlist.append(g0[idx])
    L=np.concatenate(plist);N=np.concatenate(nlist);PP=to_world(L)
    ok=support(PP); return L[ok],N[ok],PP[ok]
# Preserve old source Gaussian arrays exactly; replace only the generated shell behind a common cut.
oldL=to_local(Q)
oldkeep=oldL[:,2]<=cut+.018*bw
fixed=mix(B,(Q[oldkeep],C[oldkeep],AL[oldkeep],CV[oldkeep]))
nf=len(fixed[0]);tree=cKDTree(Q);oldt=cKDTree(Q[oldkeep])
def rear_cam(deg):
    ang=np.deg2rad(deg)
    targ=to_world(np.array([[(xl+xh)/2,(yl+yh)/2,.50*(zc+zlo)]]))[0]
    eye=targ+6.*bw*(np.cos(ang)*basis[2]+np.sin(ang)*basis[0])+.30*bw*basis[1]
    z=normalize(targ-eye);x=normalize(np.cross(z,basis[1]));y=np.cross(z,x);r=np.stack([x,y,z])
    return r,-r@eye,np.array([620.,620.]),np.array([268.,194.]),(536,388)
vc={k:rear_cam(k) for k in (-78,-48,0,48,78)}
back={k:(*render(k,S0,c),) for k,c in vc.items()}
rear_roi={k:region(vc[k],inset=.18) for k in (-48,0,48)}
def measured(l,n):
    a=l[(n[:,2]>.42)&(l[:,2]>cut+.045*bw)]
    cen=abs(a[:,0]-(xl+xh)/2)<.25*(xh-xl);y=(a[:,1]-yl)/(yh-yl)
    vals=[np.median(a[cen&(y>i)&(y<j),2])/bw if (cen&(y>i)&(y<j)).sum() else None for i,j in ((.18,.36),(.44,.64),(.71,.89))]
    return vals
def eval_patch(name):
    L,N,P=ev(name);Nw=N@basis
    dd,jj=tree.query(P,k=5); ww=1/np.maximum(dd,.035*bw)**2
    rgb=np.sum(C[jj]*ww[:,:,None],1)/ww.sum(1,keepdims=True)
    NN=Nw[:,:,None]*Nw[:,None,:]; cv=(.96*step)**2*(np.eye(3)[None]-NN)+(.22*step)**2*NN
    taper=np.clip((L[:,2]-cut+.04*bw)/(.09*bw),.10,1)
    va=.82*taper
    src_tmp=mix(fixed,(P,rgb,va,cv));out_risk=np.zeros(len(P));in_risk=out_risk.copy()
    for k,(ca,gt,fg,_,_) in front.items():
        _,_,ls,_=dr('risk_'+str(k),src_tmp,ca)
        for ix,sl,_,tc,_ in ls:
            if ix<nf:continue
            uv=fg[sl]
            j=ix-nf
            in_risk[j]=max(in_risk[j],float((tc*uv).sum())/fg.sum())
            out_risk[j]=max(out_risk[j],float((tc*~uv).sum())/max(1,(~fg).sum()))
    va*=np.exp(-out_risk/.00000075-in_risk/.000020)
    records=[]
    for strength in (.68,.47,.33):
        aa=va*strength; sc=mix(fixed,(P,rgb,aa,cv))
        drift,ok=guard(sc)
        hole=[];patch=[]; own_holes=[]
        for k in (-48,0,48):
            _,al,ls,_=dr('vc_'+str(k),sc,vc[k]);fg=rear_roi[k]
            sig=np.zeros_like(al)
            for ix,sl,_,tc,_ in ls:
                if ix>=nf:sig[sl]+=tc
            hole.append(float((al[fg]<.50).mean()-(back[k][1][fg]<.50).mean()))
            patch.append(float(sig[fg].mean()))
            # A real cutout is judged inside that candidate's own intended local footprint.
            q2,qz=project(np.concatenate((P, Q[oldkeep]),axis=0),vc[k][:4])
            q2=q2[qz>.01]
            hull=ConvexHull(q2); im=Image.new('L',vc[k][-1])
            ImageDraw.Draw(im).polygon([tuple(x) for x in q2[hull.vertices]],fill=255)
            own=(distance_transform_edt(np.asarray(im)>0)>6)&fg
            own_holes.append(float((al[own]<.5).mean()))
        row=dict(strength=strength,source=drift,source_guard=ok,holes=hole,own_footprint_holes=own_holes,contribution=patch,bands=measured(L,N),points=len(P))
        row['pass_all']=bool(ok and max(own_holes)<=.020 and min(patch)>=.12)
        print('ARM',name,row,flush=True)
        records.append((row,aa))
    row,aa=max(records,key=lambda t:(t[0]['pass_all'],t[0]['source_guard'],-max(t[0]['own_footprint_holes']),min(t[0]['contribution'])))
    return dict(P=P,L=L,N=N,Nw=Nw,rgb=rgb,cov=cv,alpha=aa,report=row,others=[v[0] for v in records])
variants={n:eval_patch(n) for n in ['Rounded upright','Sloped rear']}
def gray(scene,added=None):
    xyz,_,alpha,cov=scene
    rgb=np.repeat([[.64,.65,.67]],len(xyz),axis=0)
    if added is not None:
        n=added['Nw']; q=.43+.44*np.maximum(0,n@normalize(np.array([.28,1.,.56])))
        rgb[nf:]=q[:,None]*[.92,.95,1.]
    return xyz,rgb,alpha,cov
allsc={name:mix(fixed,(b['P'],b['rgb'],b['alpha'],b['cov'])) for name,b in variants.items()}
for k,m0 in allsc.items():
    assert all(np.array_equal(a,b[:nf]) for a,b in zip(fixed,m0))
scene0={'Original rounded shell':S0,**allsc}
viz={}
for name,sc in scene0.items():
    g0=gray(sc,variants.get(name));viz[name]={k:render(k,g0,ca) for k,ca in vc.items()}
sil={}
for k in vc:
    a=viz['Rounded upright'][k][1]>.5;b=viz['Sloped rear'][k][1]>.5
    sil[str(k)]=float((a^b).sum()/max(1,(a|b).sum()))
out=root/'replacement_joined'
out.mkdir(exist_ok=True)
report=dict(scene=TARGET571,inputs=ids,ncsn=False,cut=float(cut),removed_old_shell=int((~oldkeep).sum()),
    fixed_gaussians=nf,variants={n:r['report'] for n,r in variants.items()},search={n:r['others'] for n,r in variants.items()},silhouette_xor_fraction=sil)
(out/'metrics.json').write_text(json.dumps(report,indent=2))
np.savez_compressed(out/'replacement.npz',fixed_xyz=fixed[0],fixed_rgb=fixed[1],fixed_alpha=fixed[2],fixed_cov=fixed[3],
   **{prefix+'_'+word:d[k] for prefix,d in zip(('upright','sloped'),variants.values()) for word,k in [('xyz','P'),('rgb','rgb'),('alpha','alpha'),('cov','cov')]})
fig=Image.new('RGB',(1120,775),'#f7f9fc');pen=ImageDraw.Draw(fig)
ft=lambda n:ImageFont.truetype(r'C:\Windows\Fonts\segoeui.ttf',n)
pen.text((17,11),'420 | Replacing the rear surface, not recoloring it',font=ft(27),fill='#15314e')
pen.text((17,50),'Same 3D chassis. Two new surfaces extracted from volumes. This control does not use NCSN.',font=ft(15),fill='#415873')
for j,k in enumerate([-78,0,78]):
    ca=vc[k]
    xy,t=project(to_world(H0[::6]),ca[:4]);x,y=xy[t>0].T
    box=(max(0,int(x.min())-18),max(0,int(y.min())-17),min(ca[-1][0],int(x.max())+19),min(ca[-1][1],int(y.max())+18))
    for i,name in enumerate(scene0):
        rgba=viz[name][k][0]
        im=Image.fromarray(np.uint8(rgba.clip(0,1)*255+.5)).crop(box)
        im.thumbnail((339,185),Image.Resampling.LANCZOS)
        xx=i*370;yy=84+j*214
        fig.paste(im,(xx+185-im.width//2,yy+25+(185-im.height)//2))
        pen.text((xx+16,yy),name+f'  |  {k:+} deg',font=ft(16),fill='#15314e')
for i,name in enumerate(scene0):
    if name in variants:
        r=variants[name]['report']
        msg='Source guard passed' if r['source_guard'] else 'Source guard failed'
        pen.text((i*370+14,735),msg,font=ft(15),fill='#15314e')
fig.save(out/'420_rear_replacement.png')
print('RESULT',json.dumps(report),flush=True)
