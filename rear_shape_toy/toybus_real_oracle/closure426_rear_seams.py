"""426 trained front/base: close the rear cap to the shell and audit the actual seams."""
from pathlib import Path
import json,csv,hashlib
from PIL import ImageDraw
from scipy.spatial import ConvexHull
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import binary_dilation,binary_erosion
home=Path.home()/'Documents'/'Toybus-Rear-NCSN'/'rear_shape_toy'/'toybus_real_oracle'
exec((home/'budget426_compact.py').read_text(encoding='utf-8').split('run=home/')[0])
out=home/'closure426_rear_seams';out.mkdir(exist_ok=True)
src=home/'ncsn426_shell_diversity'; data=np.load(src/'frozen_shell.npz',allow_pickle=False)
meta=json.loads((src/'summary.json').read_text())
assert hashlib.sha256((src/'frozen_shell.npz').read_bytes()).hexdigest()==meta['sha']
trim=json.loads((home/'ncsn426_roof_outlier_trim'/'trim_config.json').read_text())
depthtrim=json.loads((home/'ncsn426_floater_depth'/'frozen_prune.json').read_text())
trim2=depthtrim['variants'][depthtrim['chosen_depth']]
source=np.load(home/'ncsn426_coverage_first'/'frozen_candidates.npz',allow_pickle=False)
ids0=source['ids'];depth=source['displacement_body_width'];picks=[int(str(k).split('_')[-1]) for k in source['picked']]
sstat=json.loads((home/'ncsn426_connected_shell'/'summary.json').read_text())
border=sstat['surface_counts']['border']
shell=data['boundary_shell'][border:]; c0=data['shell_rgb'][border:]; a0=data['shell_alpha'][border:]
n=len(m.xyz)
original={k:getattr(m,k) for k in ('xyz','cov','alpha','sh')}
alpha0=original['alpha'].copy();alpha0[trim['outlier_zero']]=0.
alpha0[trim2['ids']]*=trim2['alpha_factor']
cov0=original['cov'].copy()
if trim['vertical_std_factor'] is not None:
    v=np.array(trim['vertical_world']);M=np.eye(3)+(trim['vertical_std_factor']-1.)*np.outer(v,v)
    cov0[trim['ids']]=M@cov0[trim['ids']]@M.T
if trim['opacity_factor'] is not None:
    alpha0[trim['ids']]*=trim['opacity_factor']
unit=float(sc['scale'])*W
H=float(dims[1]);L=float(dims[2])
def world(p):
    return ((((p*W+lo)@basis)*float(sc['scale']))@sc['axes'])+sc['center']
def rect(x0,x1,y0,y1):
    x=x0+(x1-x0)*X;y=y0+(y1-y0)*Y
    return np.stack((x,y,np.full_like(x,L)),axis=-1)
oldg=rect(.09,.91,.10*H,.92*H)
# Design joins the archived fixed shell walls, which end near X=.045/.955 and roof Y=.952.
fullg=rect(.038,.962,.071*H,.956*H)
layout={'Narrow':oldg,'Extended':fullg}
def fps(p,N):
    pts=world(p.reshape(-1,3));pool=np.flatnonzero(legality(pts))
    sel=[int(pool[len(pool)//2])];D=np.full(len(pool),np.inf)
    for i in range(N-1):
        D=np.minimum(D,np.sum((coords[pool]-coords[sel[-1]])**2,axis=1))
        sel.append(int(pool[D.argmax()]))
    assert len(set(sel))==N
    return pts[sel],np.array(sel)
cap={k:fps(p,128) for k,p in layout.items()}
np.testing.assert_allclose(cap['Narrow'][0],data['flat'],atol=1e-6)
basepoints=cap['Extended'][0];exidx=cap['Extended'][1]
col=np.array([215,154,8])/255.
def draw(v,geo,a,whole=True):
    orig=original
    pp=[] if geo is None else [geo]
    pts=(np.r_[shell,*pp] if whole else np.empty((0,3)))
    apl=np.r_[a0,np.full(0 if geo is None else len(geo),a)] if whole else np.empty(0)
    sh=np.zeros((len(pts),16,3),np.float32)
    cc=np.r_[c0,np.tile(col,(0 if geo is None else len(geo),1))] if whole else np.empty((0,3))
    sh[:,0]=(cc-.5)/.28209479177387814
    try:
        m.xyz=np.r_[orig['xyz'],pts];m.cov=np.r_[cov0,np.repeat(np.eye(3)[None]*(.08*float(sc['scale']))**2,len(pts),0)]
        m.alpha=np.r_[alpha0,apl];m.sh=np.r_[orig['sh'],sh]
        return m.render(v)[:2]
    finally:
        for k,vv in orig.items():setattr(m,k,vv)
def make_cam(x,y,z):
    cam=world(np.array([x,y,z]));target=world(np.array([.5,.52*H,L-.05]))
    f=target-cam;f/=np.linalg.norm(f)
    up=basis[1]@sc['axes'];right=np.cross(f,up);right/=np.linalg.norm(right)
    down=np.cross(f,right);R=np.stack([right,down,f])
    return R,-cam@R.T,np.array([320,256,270,270,160,128],float)
virtual=['Rear proxy','Left proxy','Right proxy']
for k,x in zip(virtual,[.5,-.8,1.8]):m.poses[k]=make_cam(x,.94*H,L+3.0)
# Same expected cap and rim strips for every variant. Use generated viewpoints for choosing, not benchmark RGB.
def U(v,p):
    R,T,C=m.poses[v];q=p@R.T+T
    return q[:,:2]/q[:,2,None]*C[2:4]+C[4:6]-.5
def pol(v,poly):
    W0,H0=np.asarray(m.poses[v][2][:2],dtype=int)
    z=U(v,poly)
    im=Image.new('L',(W0,H0));ImageDraw.Draw(im).polygon([tuple(pt) for pt in z[ConvexHull(z).vertices]],fill=255)
    return np.asarray(im)>127
xx0,xx1=.038,.962; yy0,yy1=.071*H,.956*H
def patch(x0,x1,y0,y1,z0=L,z1=L):
    return world(np.array([[x0,y0,z0],[x1,y0,z0],[x1,y1,z1],[x0,y1,z1]]))
fullfoot=world(fullg.reshape(-1,3))
def mask_geometry(v):
    whole=pol(v,fullfoot)
    inn=pol(v,patch(.114,.886,.145*H,.88*H))
    return whole,whole&~inn
alphas=(.05,.075,.10,.14)
arms={'Shell open':(None,0.),'Narrow .05':(cap['Narrow'][0],.05),'Narrow .14':(cap['Narrow'][0],.14)}
for a in alphas:arms[f'Extended {a:g}']=(basepoints,a)
guards={k:[] for k in arms}
for v in train:
    gt,mask=m.inputs(v)
    rgb0,A0=draw(v,*arms['Narrow .05']);err0=np.abs(rgb0.clip(0,1)-gt).mean(2)
    for k,arm in arms.items():
        im,A=draw(v,*arm);err=np.abs(im.clip(0,1)-gt).mean(2)
        guards[k].append([float((err[mask]-err0[mask]).mean()),float((A[~mask]-A0[~mask]).mean())])
vir={}
for k,arm in arms.items():
    rr=[]
    for v in virtual:
        P,B=mask_geometry(v);_,A=draw(v,*arm)
        assert B.sum()>60
        rr.append([float((A[P]<.50).mean()),float((A[B]<.50).mean())])
    vir[k]=np.mean(rr,0).tolist()
eligible=[k for k in arms if k.startswith('Extended') and max(d[0] for d in guards[k])<=.008 and max(d[1] for d in guards[k])<=.0025]
choice=min(eligible,key=lambda k:vir[k][1]) if eligible else 'Narrow .05'
a=arms[choice][1]
# On the wide cap only, move interior points with the already frozen NCSN candidate profiles.
chosenN=[]
if choice.startswith('Extended') and vir[choice][1]<vir['Narrow .05'][1]:
    UV=coords[exidx];taper=np.clip(np.minimum(UV,1-UV).min(1)/.14,0,1)
    for j in picks:
        z=RBFInterpolator(coords[ids0],depth[j],smoothing=.002)(UV).clip(-.06,.06)*taper
        xyz=basepoints+z[:,None]*unit*(basis[2]@sc['axes'])
        ok=legality(xyz);xyz[~ok]=basepoints[~ok]
        tag=f'Wide NCSN {j:02d}';arms[tag]=(xyz,a);chosenN.append(tag)
save=out/'frozen_geometry.npz'
np.savez_compressed(save,**{k.replace(' ','_'):(p if p is not None else np.empty((0,3))) for k,(p,a) in arms.items()},selected=choice)
sha=hashlib.sha256(save.read_bytes()).hexdigest()
print('FROZEN',choice,vir,'candidates',chosenN,flush=True)
views=meta['tested_views']
assert not set(views)&set(train)
rows=[]; panel=[]
renderkeys=['Shell open','Narrow .05','Narrow .14',*dict.fromkeys([choice,*chosenN])]
for v in list(views)+['000132.png']:
    gt,mask=m.inputs(v); _,openA=draw(v,*arms['Shell open'])
    P,B=mask_geometry(v)
    ro=mask&P
    rim=mask&B
    broad=binary_erosion(mask,iterations=3)&(openA<.5)
    assert ro.sum()>90 and rim.sum()>40 and broad.sum()>40
    pp=[]
    take=v in ('000111.png','000126.png','000132.png')
    for k,arm in arms.items():
        im,A=draw(v,*arm);im=im.clip(0,1);e=np.abs(im-gt).mean(2)
        rows.append(dict(view=v,arm=k,group='diag' if v=='000132.png' else 'novel',
                         rim_holes50=float((A[rim]<.5).mean()),rim_holes30=float((A[rim]<.3).mean()),
                         plate_holes50=float((A[ro]<.5).mean()),broad_holes30=float((A[broad]<.3).mean()),
                         outside=float(A[~mask].mean()),rim_rgb=float(e[rim].mean()),fg_rgb=float(e[mask].mean())))
        if take and k in renderkeys:pp.append((k,im,A,rim))
    if take:panel.append((v,gt,pp))
    print('VIEW',v,flush=True)
def mean(g,k):
    rr=[x for x in rows if x['group']==g and x['arm']==k]
    return {p:float(np.mean([r[p] for r in rr])) for p in rr[0] if p not in ('view','arm','group')}
res=dict(scope='same trained 426 base with fixed roof/side and depth trim; cap only; not a textured rear reconstruction',geometry_sha=sha,
         width_ratio=.924/.82,height_ratio=.885/.82,count=128,positions_legal=[float(legality(world(p.reshape(-1,3))).mean()) for p in layout.values()],
         input_guard=guards,virtual=vir,choice=choice,selected_ncsn=chosenN,
         metrics={g:{k:mean(g,k) for k in arms} for g in ('novel','diag')})
if len(chosenN)==2:
    res['ncsn_pair_mean_shift_over_width']=float(np.abs((arms[chosenN[0]][0]-arms[chosenN[1]][0])@((basis[2]@sc['axes']))).mean()/unit)
(out/'summary.json').write_text(json.dumps(res,indent=2),encoding='utf-8')
with (out/'per_view.csv').open('w',newline='',encoding='utf-8') as f:
    wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
W0,H0=340,285
im=Image.new('RGB',((1+len(renderkeys))*W0,len(panel)*H0),'white');d=ImageDraw.Draw(im)
for j,(v,gt,ls) in enumerate(panel):
    for k,(tag,rgb,*_) in enumerate([('Reference',gt),*ls]):
        d.text((k*W0+6,j*H0+6),v+' '+tag,fill='black')
        b=Image.fromarray(np.uint8(rgb.clip(0,1)*255+.5));b.thumbnail((W0-1,H0-23));im.paste(b,(k*W0,j*H0+21))
im.save(out/'rear_seam_comparison.png')
print('RESULT',json.dumps(res),flush=True)
