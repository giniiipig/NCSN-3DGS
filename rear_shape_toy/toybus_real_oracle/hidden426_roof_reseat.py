"""Roof repair 426: strong localized trim, with/without replacing just the lost surface support."""
from pathlib import Path
import json,hashlib
from PIL import Image,ImageDraw
from scipy.ndimage import distance_transform_edt,binary_erosion,binary_dilation,map_coordinates
from scipy.spatial import ConvexHull,cKDTree
h=Path(__file__).resolve().parent
exec((h/'hidden426_spill_trim.py').read_text(encoding='utf-8').split('bg=np.zeros(N)')[0])
path=out/'frozen_adaptive.npz';rj=json.loads((out/'adaptive_summary.json').read_text())
assert hashlib.sha256(path.read_bytes()).hexdigest()==rj['frozen_sha']
d2=np.load(path,allow_pickle=False)
X,A,C,S=[d2[k] for k in ('xyz','alpha','covariance','sh')]
base=(X,A,C,S); assert len(X)>N and int(d2['count_original'])==N
out=h/'hidden426_roof_reseat';out.mkdir(exist_ok=True)
# Roof model from observed triangulated seam anchors. Add a shallow crown,
# never reuse the distorted tops of the original Gaussians as the target.
marks=w['marks'];uv={k:(v@basis.T-lo)/W for k,v in marks.items()}
yfront=(uv['front_roof_near'][1]+uv['front_roof_far'][1])/2
yrear=uv['rear_roof_near'][1];zfront=(uv['front_roof_near'][2]+uv['front_roof_far'][2])/2
def yroof(x,z):
    t=np.clip((z-zfront)/(L-zfront),0,1)
    return (1-t)*yfront+t*yrear+.023*np.sin(np.pi*x)
def roofpoints(x,z):
    return world(np.stack([x,yroof(x,z),z],axis=-1))
corn=np.array([[x,z] for x,z in [( .085,zfront+.045),(.91,zfront+.045),(.91,L-.045),(.085,L-.045)]])
def roofroi(v):
    R,T,K=m.poses[v];u=project(v,roofpoints(corn[:,0],corn[:,1]))
    pic=Image.new('L',(int(K[0]),int(K[1])));ImageDraw.Draw(pic).polygon([tuple(a) for a in u],fill=255)
    return binary_erosion(np.asarray(pic)>127,iterations=1)
def xy(v,P):
    R,T,K=m.poses[v];q=P@R.T+T
    return q[:,:2]/q[:,2,None]*K[2:4]+K[4:6]-.5,q[:,2]
def metric(v,source,I,F):
    I0,A0,g,s,M,G,rr=source
    out0=dict(spill=float(F[g].mean()),roof_holes30=float((F[rr]<.30).mean()) if rr.any() else None,
              roof_holes60=float((F[rr]<.60).mean()) if rr.any() else None,roof_alpha=float(F[rr].mean()) if rr.any() else None,
              protect_holes30=float((F[s]<.30).mean()),protect_alpha=float(F[s].mean()))
    if M is not None:
        out0.update(input_rgb=float(np.abs(I.clip(0,1)-G)[M].mean()),
                    input_holes30=float((F[M]<.3).mean()),outside=float(F[~M].mean()))
    return out0
height=B[:,1]-yroof(B[:,0],B[:,2])
ext=(height>.052)&(B[:,1]>.83)&(B[:,2]>zfront-.23)&(B[:,2]<L+.13)&(A[:N]>.004)
eligible=np.flatnonzero(ext); assert len(eligible)>8
bg=np.zeros(N);inside=np.zeros(N);votes=np.zeros(N,int); fdata={}
for v in list(fit)+list(train):
    G,M=know[v] if v in know else (None,None)
    I,F,ly,_=render(v,base,True);g,p,near=regs(v,M);rr=roofroi(v)
    if M is not None:rr&=binary_erosion(M,iterations=2)
    fdata[v]=(I,F,g,p,M,G,rr)
    for i,sl,a,c,_ in ly:
        if i>=N or not ext[i]:continue
        cc=float(c[g[sl]].sum()/g.sum())
        bg[i]+=cc
        # Visible loss proxy penalizes splats important to other parts of the bus.
        dd=float(c[p[sl]].sum()/p.sum())
        inside[i]+=dd
        if cc>.00012:votes[i]+=1
    print('ATTR',v,flush=True);del ly
ranking=np.argsort(-(bg*bg/np.maximum(1e-8,bg+.65*inside)))
select=np.array([i for i in ranking if ext[i] and votes[i]>=2][:24])
assert len(select)>2
print('SELECT',len(select),[(int(i),round(float(height[i]),3),int(votes[i])) for i in select],flush=True)
# Larger cut for voxels well above the measured roof and with good spill-to-coverage ratio.
rate=np.clip(.42+1.60*height[select],.42,.98)*np.clip(bg[select]/np.maximum(bg[select]+.18*inside[select],1e-9),.45,1)
x,z=np.meshgrid(np.arange(.058,.949,.046),np.arange(zfront+.024,L-.027,.046))
gridb=np.column_stack((x.ravel(),yroof(x,z).ravel(),z.ravel()))
P=roofpoints(x.ravel(),z.ravel())
legal=legality(P)
def repair(t,patch=0):
    An=A.copy();An[select]*=(1-t*rate)
    plain=(X,An,C,S)
    return plain
def best_set(t):
    plain=repair(t);worth=np.zeros(len(P));num=np.zeros(len(P),int)
    # Derive candidate locations only from the pre/post change in roof coverage, not new-view RGB.
    for v,s0 in fdata.items():
        I0,A0,g,p,M,G,R=s0
        _,a,*_=render(v,plain)
        uv,d=xy(v,P); x,y=np.rint(uv).astype(int).T
        m0=(x>=0)&(x<a.shape[1])&(y>=0)&(y<a.shape[0])&(d>0)
        j=np.flatnonzero(m0)
        j=j[R[y[j],x[j]]]
        diff=A0[y[j],x[j]]-a[y[j],x[j]]
        # Only restore gaps or meaningful local weakening, never add to already opaque roof.
        weak=(diff>.025)&(a[y[j],x[j]]<.86)&(A0[y[j],x[j]]>.37)
        j=j[weak]; diff=diff[weak]
        worth[j]+=(.86-a[y[j],x[j]])*diff;num[j]+=1
    ids=np.flatnonzero(legal&(num>=1)&(worth>0))
    if not len(ids):return ids,np.empty((0,3)),np.empty(0),[]
    # Use nearby points on the physically supported roof for colors; avoid outliers and rear stamps.
    ok=(np.abs(height)<.09)&(B[:,2]>zfront-.1)&(B[:,2]<L)&(B[:,0]>.035)&(B[:,0]<.965)&(A[:N]>.04)
    assert ok.sum()>12
    rgb=np.clip(S[:N,0]*.28209479177387814+.5,0,1)
    dist,j=cKDTree(B[ok][:,[0,2]]).query(gridb[ids][:,[0,2]],k=min(8,ok.sum()))
    wt=np.exp(-.5*(dist/.085)**2)+1e-9
    color=(rgb[ok][j]*wt[:,:,None]).sum(1)/wt.sum(1)[:,None]
    forces=.46+.54*(worth[ids]/max(1e-9,worth[ids].max()))**.30
    # Pick up to 160 affected points. Grid is already spaced: no repeated or duplicate points.
    order=np.argsort(worth[ids])[::-1][:160]
    return ids[order],color[order],forces[order],worth[ids[order]]
def withpatch(plain,pack,a):
    j,col,forces,_=pack
    ps=np.zeros((len(j),16,3),np.float32);ps[:,0]=(col-.5)/.28209479177387814
    cc0=(bb.T@np.diag((unit*np.array([.034,.010,.034]))**2)@bb)
    return np.r_[X,P[j]],np.r_[plain[1],forces*a],np.r_[C,np.repeat(cc0[None],len(j),axis=0)],np.r_[S,ps]
Fstats={'Baseline':{v:metric(v,x,*x[:2]) for v,x in fdata.items()}}
arms={'Baseline':base}; metadata={}
for t in (.68,1.):
    m0=repair(t);pack=best_set(t)
    print('PACK',t,len(pack[0]),flush=True)
    k=f'Trim {t:g}';arms[k]=m0;metadata[k]=(t,0.)
    if len(pack[0]):
        for a in (.26,.44):
            k=f'Trim+roof {t:g}/{a:g}';arms[k]=withpatch(m0,pack,a);metadata[k]=(t,a)
    else:
        k=f'Trim+roof {t:g}/none';arms[k]=m0;metadata[k]=(t,0.)
for k,m0 in arms.items():
    if k=='Baseline':continue
    Fstats[k]={}
    for v,x in fdata.items():
        I,F,*_=render(v,m0);Fstats[k][v]=metric(v,x,I,F)
    print('FIT',k,np.mean([r['spill'] for r in Fstats[k].values()]),flush=True)
def passes(a):
    for v,z in Fstats[a].items():
        b=Fstats['Baseline'][v]
        if z['protect_holes30']-b['protect_holes30']>.004:return False
        if z['roof_holes30'] is not None and z['roof_holes30']-b['roof_holes30']>.009:return False
        if 'input_rgb' in z and (z['input_rgb']-b['input_rgb']>.0016 or z['input_holes30']-b['input_holes30']>.003 or z['outside']-b['outside']>.0005):return False
    return True
def score(a):
    v0=Fstats[a]; bs=Fstats['Baseline']
    sp=np.mean([v0[v]['spill']/max(.0001,bs[v]['spill']) for v in fit])
    loss=np.mean([max(0,bs[v]['roof_alpha']-v0[v]['roof_alpha']) for v in fit if bs[v]['roof_alpha'] is not None])
    return sp+2*loss
safe=[a for a in arms if passes(a)];chosen=min(safe,key=score)
# Compare trim and fill at identical trim level, even when the experiment doesn't adopt that strength.
if chosen=='Baseline': t=1.
else:t=metadata[chosen][0]
trim=f'Trim {t:g}'
patch=min([k for k,m0 in metadata.items() if k.startswith('Trim+roof') and m0[0]==t],key=lambda k:(not passes(k),score(k)))
selectedarms=list(dict.fromkeys(['Baseline',trim,patch,chosen]))
freeze=out/'frozen_roof_reseat.npz'; q=arms[chosen]
# Verify back/side stamp parameters are byte identical in all arms.
for a in arms.values():
    assert np.array_equal(a[0][:len(X)],X) and np.array_equal(a[1][N:len(X)],A[N:]) and np.array_equal(a[2][N:len(X)],C[N:]) and np.array_equal(a[3][N:len(X)],S[N:])
np.savez_compressed(freeze,xyz=q[0],alpha=q[1],cov=q[2],sh=q[3],cut_ids=select,source_sha=rj['frozen_sha'])
print('FROZEN',chosen,safe,selectedarms,flush=True)
E=list(dict.fromkeys(meta['tested_views']+['000132.png']))
plays={};audit={}
for v in [*virtual,*E]:
    ref,M=m.inputs(v) if v in E else (None,None)
    I0,F0,*_=render(v,base);g,p,_=regs(v,M);r=roofroi(v)
    if M is not None:r&=binary_erosion(M,iterations=2)
    src=(I0,F0,g,p,M,ref,r);audit[v]={};pics={}
    for k in selectedarms:
        I,F=(I0,F0) if k=='Baseline' else render(v,arms[k])[:2]
        audit[v][k]=metric(v,src,I,F)
        pics[k]=I
    if v in ('alt_rear','alt_oblique','alt_side','alt_overhead','000132.png'):plays[v]=pics
    print('AUDIT',v,[round(audit[v][k]['spill'],5) for k in selectedarms],flush=True)
j=dict(choice=chosen,safe=safe,trim=trim,patch=patch,added={k:len(a[0])-len(X) for k,a in arms.items()},attenuated=len(select),roof_anchors=[float(x) for x in [yfront,yrear,zfront]],input_virtual_fit=Fstats,audit=audit,sha=hashlib.sha256(freeze.read_bytes()).hexdigest())
(out/'summary.json').write_text(json.dumps(j,indent=2),encoding='utf-8')
ww,hh=410,300
im=Image.new('RGB',(len(selectedarms)*ww,len(plays)*hh),'white');d0=ImageDraw.Draw(im)
for i,(v,m0) in enumerate(plays.items()):
    for j,k in enumerate(selectedarms):
        x=j*ww;y=i*hh
        d0.text((x+5,y+5),v+' | '+k,fill='black')
        a=Image.fromarray(np.uint8(m0[k].clip(0,1)*255+.5));a.thumbnail((ww,hh-22));im.paste(a,(x+(ww-a.width)//2,y+20))
im.save(out/'roof_reseat_comparison.jpg',quality=94)
