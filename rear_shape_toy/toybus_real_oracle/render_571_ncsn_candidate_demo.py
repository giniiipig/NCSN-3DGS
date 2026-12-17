"""Matched three NCSN rear layouts, explicit diagrams vs frozen native 3DGS renders."""
from pathlib import Path
import sys,json,math
from PIL import Image,ImageDraw,ImageFont
import imageio_ffmpeg as ff
here=Path(__file__).resolve().parent
orig=(here/'audit_571_rear_completion_ablation.py').read_text(encoding='utf-8')
exec(orig.split('# First estimate where this new geometry',1)[0])
last=O/'feedback'/'final_matched_comparison'
qbase=O/'feedback'/'shared_cap.npz'
G=np.load(qbase);P,V,paint=[G[k] for k in ('xyz','cov','paint')]
win=np.load(O/'feedback'/'five_window_methods'/'winner_candidate_1.npz')
A=win['alpha'];assert np.array_equal(P,win['xyz']) and np.array_equal(V,win['cov'])
a0=G['base_alpha'];b0=(base[0],base[1],a0,base[3])
frozen=json.loads((last/'metrics.json').read_text(encoding='utf-8'))
samples=np.load(last/'ncsn_samples.npz')
records=frozen['records']['NCSN']
idx=[next(q['i'] for q in records if q['mode']==m and q['prior_valid'] and q['pass_guard'] and q['render_visible']) for m in range(3)]
par=[samples['parameters'][i] for i in idx]
ux,uy=u.T
glass=paint*np.array([.28,.32,.47]);rubber=paint*np.array([.46,.48,.55]);lamp=np.array([.92,.055,.032])
proc=(here/'rear426_layout_ncsn.py').read_text(encoding='utf-8')
exec(proc[proc.index('def logistic('):proc.index('def rgbfor(')])
exec(orig[orig.index('ux,uy=u.T'):orig.index('blank=make(P,')])
scenes=[make(P,colors(v,m),A,V,b0) for m,v in enumerate(par)]
for v,m in zip(par,range(3)):
    assert np.allclose(A,scenes[m][2][-len(P):])
mat_models=[np.array(v) for v in par]
def cam_at(ang):
    a=np.deg2rad(ang)
    eye=target+4.22*bw*(np.cos(a)*ax+np.sin(a)*side)+.16*bw*up
    fwd=normalize(target-eye);right=normalize(np.cross(fwd,up));down=np.cross(fwd,right)
    R=np.stack([right,down,fwd]);return R,-R@eye,np.array([784.,784.]),np.array([198.,171.]),(396,342)
BG=(14,19,27); CARD=(23,30,42); FG=(236,241,247); DIM=(169,184,204); GOLD=(253,193,82)
accent=[(253,193,82),(109,212,204),(190,163,253)]
fonts=Path('C:/Windows/Fonts')
Ft=lambda s,b=False:ImageFont.truetype(str(fonts/('malgunbd.ttf' if b else 'malgun.ttf')),s)
f14,f16,f18,f20,f25,f35,f51=Ft(14),Ft(16),Ft(18),Ft(20),Ft(25,True),Ft(35,True),Ft(51,True)
title=['넓은 한 칸 창문','가운데가 나뉜 창문','세로 문 윤곽이 있는 창문']
def header(tag,desc):
    im=Image.new('RGB',(1280,720),BG);pn=ImageDraw.Draw(im)
    pn.rounded_rectangle((30,25,173,57),radius=8,fill=GOLD)
    pn.text((102,41),tag,font=f16,fill=(26,26,26),anchor='mm')
    pn.text((192,18),desc,font=f35,fill=FG)
    pn.text((1247,41),'TOYBUS 571  /  6 VIEWS',font=f16,fill=DIM,anchor='rm')
    return im,pn
def intro():
    im,pn=header('같은 입력','사진 6장은 그대로, 뒷면 후보만 바뀝니다')
    for j,k in enumerate(ids):
        f=F0[k];p0=pic(f['image']['path']).convert('RGB');m=pic(f['mask']['path']).convert('L').point(lambda x:255 if x>127 else 0)
        box=m.getbbox()
        if box:
            a,b,c,d=box;ex=max(9,int(max(c-a,d-b)*.12));p0=p0.crop((max(0,a-ex),max(0,b-ex),min(p0.width,c+ex),min(p0.height,d+ex)))
        x=31+411*(j%3);y=90+246*(j//3)
        pn.rounded_rectangle((x,y,x+396,y+234),radius=9,fill=CARD)
        p0.thumbnail((382,188),Image.Resampling.LANCZOS)
        im.paste(p0,(x+(396-p0.width)//2,y+9+(194-p0.height)//2))
        pn.text((x+13,y+207),f'입력 {j+1}  /  프레임 {k:03}',font=f16,fill=FG)
    pn.text((32,638),'입력에는 뒷면을 직접 보여주는 사진이 없습니다.',font=f25,fill=FG)
    pn.text((32,681),'같은 3D 뒷판 위에서 NCSN이 제안한 창문·후미등 배치만 바꿉니다.',font=f18,fill=DIM)
    return im
u0,v0=np.meshgrid(np.linspace(0,1,310),np.linspace(1,0,170))
def map_tile(p,m):
    w,l,s,t,e=pattern(p,m,u0.ravel(),v0.ravel())
    a=np.ones((w.size,3),float)*np.array([.85,.57,.13])
    for col,alpha0 in [(np.array([.25,.17,.07]),.65*np.maximum(s,t)),(np.array([.10,.105,.14]),.80*e),
                       (np.array([.09,.14,.20]),.99*w),(np.array([.95,.10,.075]),np.clip(3*l,0,1))]:
        a=a*(1-alpha0[:,None])+col*alpha0[:,None]
    return Image.fromarray(np.uint8((a.reshape(170,310,3)*255).clip(0,255)))
tiles=[map_tile(v,m) for m,v in enumerate(par)]
def genuine(a):
    ca=cam_at(a);items=[]
    for m,sc in enumerate(scenes):
        rgb,al=render('same'+str(a),sc,ca)
        assert np.isfinite(rgb).all() and (al>.5).sum()>1000
        pix=rgb+(1-al[...,None])*np.array(CARD)/255
        items.append(np.clip(pix,0,1))
    return items
def compare(a):
    im,pn=header('후보 비교','같은 뒷판, 서로 다른 세 가지 배치')
    ims=genuine(a)
    for m,(rgb,diagram) in enumerate(zip(ims,tiles)):
        x=30+411*m
        pn.rounded_rectangle((x,92,x+397,639),radius=12,fill=CARD)
        pn.text((x+12,101),f'{m+1}  {title[m]}',font=f25,fill=accent[m])
        pn.text((x+12,140),f'실제 3D 가우시안 렌더   |   후보 #{idx[m]+1}',font=f16,fill=DIM)
        tile=Image.fromarray(np.uint8(rgb*255+.5))
        im.paste(tile,(x,165))
        pn.line((x+12,507,x+384,507),fill=(55,69,88),width=1)
        pn.text((x+12,516),'배치도 · 설명용 (실제 렌더 아님)',font=f14,fill=DIM)
        sm=diagram.resize((168,91),Image.Resampling.LANCZOS)
        im.paste(sm,(x+13,539))
        pn.text((x+200,563),'배치 샘플',font=f18,fill=accent[m])
        pn.text((x+200,595),'3D 뒷판은 고정',font=f14,fill=DIM)
    pn.text((31,666),f'같은 후방 각도 {a:+.0f}°   ·   배치 차이는 있지만 실제 렌더의 창틀은 흐립니다.',font=f18,fill=DIM)
    return im
def ending():
    im,pn=header('검증 결과','여러 배치는 나왔지만, 우위는 아직 미확인')
    vals=[('NCSN',25,accent[0]),('규칙 기반 템플릿',23,accent[1]),('정규분포 무작위',3,accent[2])]
    for j,(name,z,c) in enumerate(vals):
        x=31+410*j
        pn.rounded_rectangle((x,146,x+389,382),radius=12,fill=CARD)
        pn.text((x+23,166),name,font=f25,fill=c)
        pn.text((x+23,214),f'{z} / 48',font=f51,fill=FG)
        pn.rounded_rectangle((x+24,314,x+363,327),radius=6,fill=(54,64,79))
        pn.rounded_rectangle((x+24,314,x+24+339*z/48,327),radius=6,fill=c)
    pn.text((31,419),'같은 3D 뒷판과 렌더 조건에서 평가한 통과 후보 수',font=f25,fill=FG)
    pn.text((31,470),'통과 기준: 배치 규칙, 입력 6뷰 보존, 후방 3각도에서의 창문·후미등 가시성',font=f20,fill=DIM)
    pn.text((31,536),'571 한 대의 결과입니다. NCSN은 합성 배치로 학습했고,',font=f20,fill=DIM)
    pn.text((31,573),'템플릿 대비 일관된 우위나 실제 뒷면과의 일치는 확인하지 않았습니다.',font=f20,fill=DIM)
    return im
# Keep actual-render differences in the audit, not burned into the model or relabeled as real images.
cam0=cam_at(0)
a=genuine(0);vv,_=project(corners,cam0[:4]);maskim=Image.new('L',cam0[-1]);ImageDraw.Draw(maskim).polygon([tuple(u) for u in vv],fill=255)
r=np.asarray(maskim)>0
stats=[]
for i,j in ((0,1),(0,2),(1,2)):
    abs0=np.abs(a[i]-a[j]).mean(-1);stats.append(dict(pair=[i+1,j+1],rear_rgb_mae=float(abs0[r].mean()),
       area_rgb_change_ge_05=float((abs0[r]>=.05).mean())))
out=last/'presentation';out.mkdir(exist_ok=True)
pvid=out/'Toybus_571_NCSN_three_rear_candidates.mp4'
cap0=intro();cap1=compare(0);cap2=ending()
cap1.save(out/'Toybus_571_NCSN_three_rear_candidates.png')
FPS=18
wr=ff.write_frames(str(pvid),(1280,720),fps=FPS,codec='libx264',quality=8,pix_fmt_in='rgb24',pix_fmt_out='yuv420p',output_params=['-movflags','+faststart','-preset','fast'])
wr.send(None)
try:
    for im,n in [(cap0,54),(cap1,38)]:
        b=np.asarray(im).tobytes()
        for _ in range(n):wr.send(b)
    for j in range(109):
        a=-27*np.sin(j*2*np.pi/108)
        im=compare(float(a));wr.send(np.asarray(im).tobytes())
        if j%27==0:print('RENDER VARIANTS',j,flush=True)
    b=np.asarray(cap2).tobytes()
    for _ in range(66):wr.send(b)
finally:wr.close()
rr=ff.read_frames(str(pvid),pix_fmt='rgb24');meta=next(rr)
check=[n for n,x in enumerate(rr,1) if n in (1,75,139,245)]
assert len(check)==4 and meta['size']==(1280,720)
(out/'video_qc.json').write_text(json.dumps(dict(source=ids,accepted_sample_indices=idx,render_difference=stats,metadata=meta),indent=2),encoding='utf-8')
print('VERIFIED',str(pvid),pvid.stat().st_size,meta,stats,idx,flush=True)
