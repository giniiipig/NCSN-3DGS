import orientation as o
import compare_templates as ct
import functools,json
from PIL import Image,ImageDraw
import numpy as np
import gzip
def add_frames(ks):
 S=set(ks)
 for a in json.loads(gzip.decompress(o.content('toybus/frame_annotations.jgz'))):
  k=a['sequence_name']
  if k in S and k not in o.IDS:o.FR.setdefault(k,[]).append(a)
 for k in S:o.FR[k].sort(key=lambda x:x['frame_number'])
print('Imports ready',flush=True)
from pathlib import Path
P=Path('input6_retrain_v3/shape_target_audit')
K=sorted({r['bus'] for r in json.loads((P/'metrics.json').read_text())['data']})
add_frames(K)
def crop(a):
 im=o.pic(a['image']['path']).convert('RGB')
 box=o.pic(a['mask']['path']).convert('L').point(lambda v:255 if v>127 else 0).getbbox()
 return im.crop(box) if box else im
def board(ks,name):
 b=Image.new('RGB',(840,168*len(ks)),'white');d=ImageDraw.Draw(b)
 for j,k in enumerate(ks):
  print(k,flush=True)
  B,c,*_=o.pca(k);a=o.FR[k]
  for i,(sg,flank) in enumerate([(-1,0),(-1,1),(1,0),(1,1)]):
   ax=B[2]*sg if not flank else .65*B[2]*sg+.76*B[0]
   f=max(a,key=lambda v:o.angle(v,c,ax))
   im=crop(f);im.thumbnail((200,137))
   d.text((210*i+4,168*j+3),f'{k} | {sg:+} | {f["frame_number"]}',fill='black')
   b.paste(im,(210*i+4,168*j+24))
 b.save(P/name)


def verify():
 labels={'152_16878_31659':(-1,50,'Gold windshield on opposite end; red cap is rear'),
         '386_46078_91998':(1,150,'Windshield and route sign on opposite end'),
         '387_46858_93208':(1,104,'Character face in front; paired doors at rear'),
         '504_72546_140778':(1,91,'Large wraparound windshield in front'),
         '504_72687_141371':(-1,49,'Mirrors and windshield on opposite end')}
 raw=json.loads((P/'metrics.json').read_text())['data']
 out=[]
 rows=[]
 center=(ct.X>=.30)&(ct.X<=.70)
 interior=(ct.X>.05)&(ct.X<.95)&(ct.Y>.08)&(ct.Y<.92)
 def profile(z,m):
  return np.array([np.median(z[j][m[j]&center[j]]) if (m[j]&center[j]).sum()>=4 else np.nan for j in range(ct.G)])
 def span(z,m):
  return float(np.diff(np.quantile(z[m],[.10,.90]))[0])
 for k,(sign,photo,why) in labels.items():
  print('VERIFY',k,flush=True)
  try:
   z,m,ids,stack,a=ct.rear_map(k,sign)
  except AssertionError as e:
   out.append(dict(bus=k,sign=sign,photo=photo,reason=why,depth_usable=False,error=str(e)));continue
  m=m&interior
  if m.sum()<70:
   out.append(dict(bus=k,sign=sign,photo=photo,reason=why,depth_usable=False,cells=int(m.sum())));continue
  from scipy.spatial.distance import pdist
  origin=float(np.median(z[m]));z=z-origin;stack=stack-origin
  a0=np.nanmax(stack[:,m],0)-np.nanmin(stack[:,m],0)
  meas=profile(z,m);dr=z-ct.regular(ct.XY,m,z,1e-6)
  old=profile(dr,m)
  with np.errstate(invalid='ignore'):
   p0=profile(np.nanmedian(stack[::2],axis=0),m&np.isfinite(stack[::2]).any(0))
   p1=profile(np.nanmedian(stack[1::2],axis=0),m&np.isfinite(stack[1::2]).any(0))
  paired=np.isfinite(p0)&np.isfinite(p1)
  sf=[v for v in raw if v['bus']==k and v['end_axis']==sign and 'ncsn_label' in v]
  def val(v):return [None if not np.isfinite(x) else float(x) for x in v]
  rec=dict(bus=k,sign=sign,photo=photo,reason=why,depth_usable=True,depth_frames=ids,cells=int(m.sum()),front_or_rear_in_previous_target=('rear' if sf else 'not in archive'),raw_span=span(z,m),detrended_span=span(dr,m),med_cell_view_spread=float(np.median(a0)),split_profile_mae=float(np.mean(abs(p0[paired]-p1[paired]))) if paired.any() else None,split_common_rows=int(paired.sum()),profile=val(meas),detrended_profile=val(old))
  out.append(rec);rows.append((rec,z,m,meas,old,p0,p1))
  print(json.dumps(rec),flush=True)
 distances=[]
 for i in range(len(rows)):
  for j in range(i):
   r,z,m,a,*_=rows[i]; s,zz,mm,b,*_=rows[j];ok=np.isfinite(a)&np.isfinite(b)
   if ok.sum()>=8:distances.append(dict(pair=[r['bus'],s['bus']],rows=int(ok.sum()),mae=float(np.mean(abs((a[ok]-np.median(a[ok]))-(b[ok]-np.median(b[ok])))))))
 rej=[k for k in K if k not in labels]
 (P/'verified_rears.json').write_text(json.dumps(dict(rows=out,pairwise_profiles=distances,photo_unverified=rej),indent=2))
 b=Image.new('RGB',(970,140+204*len(rows)), '#f6f8fc');d=ImageDraw.Draw(b)
 from PIL import ImageFont
 font=lambda n:ImageFont.truetype(r'C:\Windows\Fonts\segoeui.ttf',n)
 d.text((22,14),'Toybus | Photo-verified rear geometry',font=font(30),fill='#13213b')
 d.text((23,59),'Left: rear photograph. Right: measured depth across the center, on the same scale.',font=font(17),fill='#344a66')
 d.text((23,87),'Blue: measured profile   Orange: after removing fitted tilt   Gray: two view subsets',font=font(17),fill='#344a66')
 d.text((23,111),'Positive depth is outward. Profiles are median-centered for comparison, not flattened.',font=font(16),fill='#344a66')
 for i,(r,z,m,a,q,v,w) in enumerate(rows):
  y=140+i*204
  d.rectangle((15,y,955,y+192),fill='white')
  d.text((28,y+5),r['bus']+'  |  '+str(len(r['depth_frames']))+' depth views',font=font(18),fill='#13213b')
  im=crop(next(f for f in o.FR[r['bus']] if f['frame_number']==r['photo']));im.thumbnail((260,146))
  b.paste(im,(34,y+36))
  xx0,xx1=410,910
  for f in [-.15,-.075,0,.075,.15]:
   xx=xx0+(f+.15)/.30*(xx1-xx0)
   d.line((xx,y+37,xx,y+161),fill='#dadee7' if f else '#7e8ba2')
   d.text((xx-18,y+163),f'{f:+.3f}',font=font(13),fill='#344a66')
  for series,col,th in [(v,'#a3afc2',2),(w,'#a3afc2',2),(a,'#1064cb',4),(q,'#d97419',3)]:
   prev=None
   for j,f in enumerate(series):
    if np.isfinite(f):
     pt=(xx0+(np.clip(f,-.15,.15)+.15)/.30*(xx1-xx0),y+163-(j+.5)*126/ct.G)
     if prev:d.line((*prev,*pt),fill=col,width=th)
     prev=pt
    else:prev=None
  d.text((363,y+37),'Top',font=font(13),fill='#344a66')
  d.text((345,y+139),'Bottom',font=font(13),fill='#344a66')
 b.save(P/'verified_rears.png')
 print('DONE',len(rows),distances,flush=True)
if __name__=='__main__':verify()
