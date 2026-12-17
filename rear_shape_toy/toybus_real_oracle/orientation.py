from pathlib import Path
import gzip,io,json,zipfile
import numpy as np
from PIL import Image,ImageDraw
from plyfile import PlyData
ROOT=Path.home()/'Documents'/'Toybus-Rear-NCSN'
d=ROOT/'repo'/'data'/'co3dv2'
AZ=[zipfile.ZipFile(next(d.rglob('toybus_00'+str(i)+'.zip'))) for i in range(3)]
IDS=['426_59617_115270','385_45436_90873','385_45791_91517']
def content(name):
 for a in AZ:
  if name in a.NameToInfo:return a.read(name)
 raise KeyError(name)
def pic(name):
 return Image.open(io.BytesIO(content(name)))
FR={k:[] for k in IDS}
for a in json.loads(gzip.decompress(content('toybus/frame_annotations.jgz'))):
 if a['sequence_name'] in FR:FR[a['sequence_name']].append(a)
for x in FR.values():x.sort(key=lambda a:a['frame_number'])
from scipy.ndimage import binary_erosion
def cam(a):
 h,w=a['image']['size'];v=a['viewpoint']; ch=np.diag([-1.,-1.,1.])
 r=ch@np.array(v['R']).T;t=ch@np.array(v['T'])
 k=min(w,h)/2 if v['intrinsics_format']=='ndc_isotropic' else np.array([w,h])/2
 return r,t,k*np.array(v['focal_length']),np.array([w,h])/2-k*np.array(v['principal_point'])
def unit(x):return x/np.linalg.norm(x)
def pca(k):
 r=PlyData.read(io.BytesIO(content('toybus/'+k+'/pointcloud.ply')))['vertex'].data
 pts=np.stack([r[x] for x in 'xyz'],1).astype(float)
 pts=pts[np.isfinite(pts).all(1)]
 cs=np.stack([cam(a)[0] for a in FR[k]])
 up=unit(-cs[:,1,:].mean(0))
 quant=np.quantile(pts,[.03,.97],axis=0);clean=pts[((pts>=quant[0])&(pts<=quant[1])).all(1)]
 c=np.median(clean,axis=0); pts0=clean-c
 x=pts0-np.outer(pts0@up,up)
 vals,U=np.linalg.eigh(np.cov(x.T));axis=unit(U[:,-1])
 side=unit(np.cross(up,axis))
 return (np.stack([side,up,axis]),c,pts,vals)
def angle(f,c,axis):
 r,t,*_=cam(f);a=-t@r-c
 return float(a@axis/np.linalg.norm(a))
if __name__=='__main__':
 board=Image.new('RGB',(850,3*230),'white');dr=ImageDraw.Draw(board)
 for j,k in enumerate(IDS):
  basis,c,pts,val=pca(k);arr=FR[k];zz=np.array([angle(a,c,basis[2]) for a in arr])
  ls=[zz.argmin(),zz.argmax()]
  print(k,ls,zz[ls].tolist(),[arr[i]['frame_number'] for i in ls],val.tolist(),flush=True)
  for i,index in enumerate(ls):
   a=arr[index]
   im=pic(a['image']['path']).convert('RGB'); bbox=pic(a['mask']['path']).convert('L').point(lambda v:255 if v>127 else 0).getbbox()
   im=im.crop(bbox) if bbox else im
   im.thumbnail((400,190)); board.paste(im,(i*425+6,j*230+25));dr.text((i*425+6,j*230+6),f'{k}: frame {a["frame_number"]}, sign {i*2-1}',fill='black')
 out=ROOT/'rear_shape_toy'/'toybus_real_oracle';out.mkdir(exist_ok=True)
 board.save(out/'orientation_contact.png')
