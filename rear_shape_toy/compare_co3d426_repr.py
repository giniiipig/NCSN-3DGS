from pathlib import Path
import gzip,io,json,zipfile
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion
from scipy.spatial.transform import Rotation
root=Path.home()/'Documents'/'Toybus-Rear-NCSN'
dd=root/'repo'/'data'/'co3dv2'; key='426_59617_115270'
arch=zipfile.ZipFile(next(dd.rglob('toybus_001.zip'))); meta=zipfile.ZipFile(next(dd.rglob('toybus_000.zip')))
repro=zipfile.ZipFile(root/'roof426'/(key+'_repro.zip')); conf=json.loads(repro.read('config.json'))
sc=np.load(io.BytesIO(repro.read(conf['ncsn']['observation'])),allow_pickle=False)
def canon(w):return (w-sc['center'])@sc['axes'].T/float(sc['scale'])
cams={int(s[0]):np.array(s[2:],float) for l in repro.read(conf['cameras']).decode().splitlines() if l.strip() and not l.startswith('#') for s in [l.split()]}
poses={s[9]:(Rotation.from_quat(np.array(s[1:5],float)[[1,2,3,0]]).as_matrix(),np.array(s[5:8],float),cams[int(s[8])]) for l in repro.read(conf['poses']).decode().splitlines() for s in [l.split()] if len(s)>=10 and s[9].endswith('.png')}
VIEWS=('000016.png','000023.png','000032.png','000042.png')
LANDMARKS = {
    "front_wheel": ((216, 289), (196, 296), (143, 309), (135, 234)),
    "rear_wheel": ((455, 159), (451, 183), (440, 235), (412, 236)),
    "front_roof_near": ((272, 127), (244, 148), (193, 183), (169, 143)),
    "rear_roof_near": ((568, 11), (582, 43), (583, 109), (561, 132)),
    "front_roof_far": ((163, 59), (159, 68), (142, 104), (176, 59)),
}
def unit(v):return v/np.linalg.norm(v)
marks={};errors={}
for k,pix in LANDMARKS.items():
    A=[];C=[]
    for v,(u,w) in zip(VIEWS,pix):
        r,t,(_,_,fx,fy,cx,cy)=poses[v];ray=unit(np.array([(u-cx)/fx,(w-cy)/fy,1.])@r)
        C.append(-t@r);A.append(np.eye(3)-np.outer(ray,ray))
    A=np.array(A);C=np.array(C);world=np.linalg.solve(A.sum(0),np.einsum('nij,nj->i',A,C))
    e=[]
    for v,uv0 in zip(VIEWS,pix):
        r,t,(_,_,fx,fy,cx,cy)=poses[v];p=world@r.T+t
        e.append(np.linalg.norm(p[:2]/p[2]*[fx,fy]+[cx,cy]-uv0))
    errors[k]=float(np.sqrt(np.mean(np.array(e)**2)));assert errors[k]<7 and max(e)<12
    marks[k]=canon(world)
F,W,R,B,L=(marks[k] for k in ['front_wheel','rear_wheel','front_roof_near','rear_roof_near','front_roof_far'])
rear=unit(unit(W-F)+unit(B-R));side=unit((R-L)-np.dot(R-L,rear)*rear);up=unit(np.cross(rear,side));up*=1 if up[1]>0 else -1
axes=np.stack([side,up,rear]); width=(R+B)@side/2-L@side
lo=np.array([L@side,min(np.quantile((sc['xyz']@axes.T)[:,1],.04),F@up,W@up),0.])
hi=np.array([(R+B)@side/2,np.mean(np.stack((R,B,L))@up),B@rear])
def body(w):
    return (canon(w)@axes.T-lo)/width
ww=(hi-lo)/width
frames=sorted((a for a in json.loads(gzip.decompress(meta.read('toybus/frame_annotations.jgz'))) if a['sequence_name']==key),key=lambda a:a['frame_number'])
def cam(a):
    h,w=a['image']['size'];v=a['viewpoint']; C=np.diag([-1.,-1.,1.])
    r=C@np.array(v['R']).T;t=C@np.array(v['T'])
    assert v['intrinsics_format']=='ndc_isotropic'
    f=min(w,h)/2*np.array(v['focal_length'])
    p=np.array([w,h])/2-min(w,h)/2*np.array(v['principal_point'])
    return r,t,f,p
for v in VIEWS:
    a=next(a for a in frames if a['frame_number']==int(v[:6]))
    r,t,*_=cam(a);r0,t0,*_=poses[v]
    np.testing.assert_allclose(r,r0,atol=1e-6);np.testing.assert_allclose(t,t0,atol=1e-6)
sel=[frames[j*(len(frames)-1)//23] for j in range(24)]
rows=[]
def angle(a):
    r,t,*_=cam(a);c=body(-t@r)-np.array([.5,ww[1]/2,ww[2]])
    return float(c[2]/np.linalg.norm(c))
def image(path):
    return Image.open(io.BytesIO(arch.read(path)))
def depth_body(a,mt=4):
    src=a['depth'];r,t,f,p=cam(a)
    dep=np.asarray(image(src['path']),dtype=np.uint16).view(np.float16).astype('f')*src['scale_adjustment']
    m=np.asarray(image(src['mask_path']).convert('L'))>127
    mask=np.asarray(image(a['mask']['path']).convert('L'))>127
    assert dep.shape==m.shape==mask.shape==tuple(a['image']['size'])
    valid=np.isfinite(dep)&(dep>0)&m&binary_erosion(mask,iterations=2)
    sy,sx=np.where(valid[::mt,::mt]);y=sy*mt;x=sx*mt;d=dep[y,x]
    xyz=np.column_stack(((x+.5-p[0])/f[0]*d,(y+.5-p[1])/f[1]*d,d))
    return body((xyz-t)@r)

import csv
from PIL import ImageDraw

G=20
# Already selected 24 evenly spaced original frame IDs using the project's spacing rule.
# Use public CO3D depth rendered/reconstructed by dataset authors, not project SIFT+SfM targets.
A=[a for a in sel if angle(a)>.30]
maps=[]
for a in A:
    pts=depth_body(a,mt=2)
    u,v,z=pts.T
    v=v/ww[1];z=z-ww[2]
    hit=(u>=0)&(u<1)&(v>=0)&(v<1)&(z>-.24)&(z<.20)
    i=(u[hit]*G).astype(int);j=(v[hit]*G).astype(int);depth=z[hit]
    grid=np.full((G,G),np.nan)
    for y in range(G):
        for x in range(G):
            q=depth[(i==x)&(j==y)]
            if len(q)>=4:
                grid[y,x]=np.median(q)
    maps.append(grid)
maps=np.stack(maps)
num=np.isfinite(maps).sum(0)
# A surface cell is observed in at least two depth views; unobserved cells never enter fitting or evaluation.
has=num>=2
med=np.zeros((G,G))*np.nan
med[has]=np.nanmedian(maps[:,has],axis=0)
g=(np.arange(G)+.5)/G
Y,X=np.meshgrid(g,g,indexing='ij');I,J=np.meshgrid(np.arange(G),np.arange(G),indexing='xy')
folds=(I//3+2*(J//3))%4
def feat(mode):
    if mode=='flat':return np.ones((G,G,1))
    if mode=='plane':return np.stack((np.ones_like(X),X,Y),axis=-1)
    n=int(mode.removeprefix('pin').removeprefix('dct'))**.5;n=int(n)
    return np.stack([np.cos(np.pi*i*X)*np.cos(np.pi*j*Y) for i in range(n) for j in range(n)],axis=-1)
def fit(mode, mask, target):
    M=feat(mode);bias=np.zeros((G,G))
    if mode.startswith('pin'):
        bias=fit('plane',mask,target)
        M=M*(16*X*(1-X)*Y*(1-Y))[...,None]
    Xr=M[mask]; y=(target-bias)[mask]
    # Same weak ridge per normalized feature, includes no heldout depths.
    s=np.linalg.norm(Xr,axis=0).clip(.01)
    co=np.linalg.solve((Xr/s).T@(Xr/s)+.001*np.eye(M.shape[-1]),(Xr/s).T@y)/s
    return bias+M@co
valids={}; reports=[]; variants=['flat','plane','dct16','dct36','dct64','pin16']
near_edge=(X<.15)|(X>.85)|(Y<.15)|(Y>.85)
def fitabs(t,mask):
    return fit(t,mask,med)
for tag in variants:
    result=np.full((G,G),np.nan)
    for k in range(4):
        mask=(folds!=k)&has
        pred=fitabs(tag,mask)
        result[(folds==k)&has]=pred[(folds==k)&has]
    valids[tag]=result
    err=np.abs(result-med)
    rmse=np.sqrt(np.mean((result[has]-med[has])**2))
    loo=[]
    for i in range(len(A)):
        sub=np.delete(maps,i,axis=0);seen=np.isfinite(sub).sum(0)>=2
        tv=np.full((G,G),np.nan);tv[seen]=np.nanmedian(sub[:,seen],axis=0)
        check=seen&np.isfinite(maps[i]); assert check.sum()>35
        out=fit(tag,seen,tv)
        loo.extend(np.abs(out[check]-maps[i][check]))
    reports.append(dict(mode=tag,cells=int(has.sum()),blocked_mae=float(err[has].mean()),blocked_p90=float(np.quantile(err[has],.90)),
                        blocked_rmse=float(rmse),blocked_edge_mae=float(err[has&near_edge].mean()),view_mae=float(np.mean(loo)),view_points=len(loo)))
spread=np.array([np.nanmax(maps[:,j,i])-np.nanmin(maps[:,j,i]) for j,i in zip(*np.where(has))])
result=dict(object=key,rear_angles={str(a['frame_number']):angle(a) for a in A},
            selected_24=[a['frame_number'] for a in sel],reference='CO3Dv2 foreground depth proxy; not archived 24-view SfM',
            alignment='existing 6-view input landmarks',landmark_reprojection_rmse=errors,counts_by_support=np.bincount(num.ravel()).tolist(),
            rear_observed_cells=int(has.sum()),total=G*G,median_interview_range=float(np.median(spread)),reference_p05_p95=np.quantile(med[has],[.05,.95]).tolist(),
            metrics=reports)
print(json.dumps(result),flush=True)
dest=root/'rear_shape_toy'/'co3d426_repr'
dest.mkdir(exist_ok=False)
(dest/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
with (dest/'metrics.csv').open('x',newline='',encoding='utf-8') as f:
    w=csv.DictWriter(f,fieldnames=reports[0]);w.writeheader();w.writerows(reports)
pics=[('Observed rear depth',med)]+[(t+' blocked prediction',valids[t]) for t in ('flat','plane','dct16','dct36','dct64')]
canvas=Image.new('RGB',(3*248,2*266+24),'white');d=ImageDraw.Draw(canvas)
for n,(name,data) in enumerate(pics):
    x=(n%3)*248;y=(n//3)*266
    gray=np.clip((np.nan_to_num(data,nan=0)+.04)/.16,0,1)
    arr=np.stack((gray,gray,gray),axis=2);arr[~has]=[.18,.23,.29]
    pic=Image.fromarray(np.uint8(arr[::-1]*255)).resize((232,232),resample=Image.Resampling.NEAREST)
    canvas.paste(pic,(x+8,y+21));d.text((x+8,y+5),name,fill='black')
d.text((8,537),'Same depth scale across tiles. Blue-gray = unobserved (not scored).',fill='black')
canvas.save(dest/'rear_depth_comparison.png')
