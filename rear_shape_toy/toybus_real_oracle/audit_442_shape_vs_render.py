"""Separate rear shape generation from compositing on the same six-view 442 reconstruction."""
from pathlib import Path
home2=Path(__file__).resolve().parent
br2=(home2/'audit_442_blind_recovery.py').read_text(encoding='utf8')
exec(compile(br2.split('risk0=np.zeros(nold0)')[0],str(home2/'audit_442_blind_recovery.py'),'exec'))
out2=OUT/'shared_cov_refit'/'shape_visibility'
out2.mkdir(exist_ok=True)
saved2=np.load(OUT/'shared_cov_refit'/'edited_cov.npz')
oldc2=rest[3].copy();oldc2[saved2['indices']]=saved2['scale']
bank2=np.load(OUT/'pilots.npz')
from scipy.spatial.distance import pdist,squareform
def geo2(field):
    on=field>0
    iz=np.where(on,np.arange(on.shape[2])[None,None,:],-1).max(2)
    ix,iy=np.indices(iz.shape);cl=np.clip(iz,0,on.shape[2]-2)
    a=field[ix,iy,cl];b=field[ix,iy,cl+1]
    return np.where((iz>=0)&(iz<on.shape[2]-1),(seq[2][cl]+ss[2]*np.clip(a/np.maximum(a-b,1e-9),0,1))/bw,np.nan)
core2=(du[:,:,0]>.18)&(du[:,:,0]<.82)&(dv[:,:,0]>.18)&(dv[:,:,0]<.86)
banks2={k:np.stack([geo2(raster(a)) for a in bank2[k]]) for k in ('NCSN','Gaussian')}
dir2=np.stack([geo2(raster(t)) for t in controls0.values()])
shared2=core2&np.isfinite(dir2).all(0)
for q2 in banks2.values():shared2&=np.isfinite(q2).all(0)
assert shared2.sum()>20
geo_report2={'common_columns':int(shared2.sum()),'manual_mean':float(np.mean(abs(dir2[0,shared2]-dir2[1,shared2])))}
pair2={}
for k2,q2 in banks2.items():
    dif2=pdist(q2[:,shared2],'cityblock')/shared2.sum()
    i2,j2=np.unravel_index(squareform(dif2).argmax(),(len(q2),len(q2)))
    geo_report2[k2]=dict(count=len(q2),median=float(np.median(dif2)),upper=float(dif2.max()),max_pair=[int(i2),int(j2)])
    pair2[k2]=(int(i2),int(j2))
cfg2={'Manual':list(controls0.items()),'NCSN':[(f'Seed {i2}',bank2['NCSN'][i2]) for i2 in pair2['NCSN']]}
views2={k:actualcam(k) for k in (0,61,83)}
def diag2(sc2,nn2,key2,mode2):
    n2=len(rest[0])
    rgb2=np.full_like(sc2[1],.62)
    rgb2[n2:]=(.44+.44*np.maximum(0,nn2@normalize(np.array([.4,.8,.66]))))[:,None]*[.94,.97,1.]
    v2=sc2[3].copy()
    if mode2=='Refit':v2[:n2]=oldc2
    arg2=(sc2[0],rgb2,sc2[2],v2)
    lim2=n2
    if mode2=='Rear only':arg2=tuple(q[n2:] for q in arg2);lim2=0
    ca2=views2[key2]
    im2,aa2,ll2,_=dr('see',arg2,ca2)
    z2=(arg2[0]@ca2[0][2]+ca2[1][2])/bw
    zz2=np.zeros_like(aa2);pp2=np.zeros_like(aa2)
    for j2,sl2,_,tc2,_ in ll2:
        zz2[sl2]+=z2[j2]*tc2
        if j2>=lim2:pp2[sl2]+=tc2
    return im2,aa2,zz2/np.maximum(aa2,1e-8),pp2
r2={}; renders2={}; keys2=['Rear only','Before','Refit']
for label2,cfg0 in cfg2.items():
    scen2={}
    for nm2,t2 in cfg0:
        L2,N2=extract(raster(t2))
        scen2[nm2]=candidate(L2,N2)
    a2,b2=scen2.keys()
    r2[label2]={'source':{nm2:{} for nm2 in scen2},'views':{}}
    for nm2,(sc2,nn2) in scen2.items():
        V2=sc2[3].copy();V2[:len(rest[0])]=oldc2
        for md2,ss2 in [('Before',sc2),('Refit',(*sc2[:3],V2))]:
            mt2,ok2=guard(ss2)
            r2[label2]['source'][nm2][md2]=dict(pass_input=bool(ok2),guard=mt2)
        for k2 in views2:
            for md2 in keys2:renders2[label2,nm2,k2,md2]=diag2(sc2,nn2,k2,md2)
    for k2 in views2:
        rear_a2=renders2[label2,a2,k2,'Rear only']
        rear_b2=renders2[label2,b2,k2,'Rear only']
        roi2=(rear_a2[1]>.30)&(rear_b2[1]>.30)
        mask2=roi2.copy()
        for md2 in keys2:
            for z3 in (a2,b2):mask2&=renders2[label2,z3,k2,md2][1]>.30
        rr2=r2[label2]['views'][k2]={'shared_pixels':int(mask2.sum())}
        for md2 in keys2:
            ra2=renders2[label2,a2,k2,md2];rb2=renders2[label2,b2,k2,md2]
            ma2,mb2=ra2[1]>.50,rb2[1]>.50
            depth2=abs(ra2[2]-rb2[2])
            rr2[md2]=dict(depth=float(depth2[mask2].mean()) if mask2.any() else None,
                depth_p90=float(np.quantile(depth2[mask2],.90)) if mask2.any() else None,
                outline=float((ma2^mb2).sum()/max(1,(ma2|mb2).sum())),
                rear_patch_share=float(.5*(ra2[3].sum()/max(1e-9,rear_a2[3].sum())+rb2[3].sum()/max(1e-9,rear_b2[3].sum()))))
    print(label2,r2[label2],flush=True)
outdata2=dict(scene=TARGET571,inputs=ids,geometry=geo_report2,render=r2)
(out2/'metrics.json').write_text(json.dumps(outdata2,indent=2),encoding='utf8')
print('GEOMETRY',geo_report2,flush=True)
fig2=Image.new('RGB',(1230,820),'#f6f9fc'); p2=ImageDraw.Draw(fig2)
from PIL import ImageFont
ft2=lambda n:ImageFont.truetype(r'C:\Windows\Fonts\segoeui.ttf',n)
p2.text((17,12),'Toybus 442 | Rear shape alone versus the final render',font=ft2(28),fill='#173b55')
p2.text((17,52),'Same six inputs. Native 3D splats; grayscale shading emphasizes geometry, not paint.',font=ft2(17),fill='#405b70')
cl2=[('Manual',n2) for n2,_ in cfg2['Manual']]+[('NCSN',n2) for n2,_ in cfg2['NCSN']]
ca2=views2[83]
uv2,z2=project(to_world(H0[::4]),ca2[:4]);xx2,yy2=uv2[z2>0].T
box2=(max(0,int(xx2.min())-10),max(0,int(yy2.min())-10),min(ca2[-1][0],int(xx2.max())+11),min(ca2[-1][1],int(yy2.max())+11))
for j2,(group2,nm2) in enumerate(cl2):
    x2=307*j2
    p2.text((x2+19,88),f'{group2}: {nm2}',font=ft2(19),fill='#183e58')
    for i2,md2 in enumerate(keys2):
        y2=122+221*i2
        if j2==0:p2.text((16,y2),('Rear surface only','Merged, before adjustment','Merged, size-only refit')[i2],font=ft2(16),fill='#173b55')
        raw2=renders2[group2,nm2,83,md2][0]
        im2=Image.fromarray(np.uint8(raw2.clip(0,1)*255+.5)).crop(box2)
        im2.thumbnail((283,168))
        fig2.paste(im2,(x2+153-im2.width//2,y2+24+(168-im2.height)//2))
        if j2%2==1:
            d2=r2[group2]['views'][83][md2]
            p2.text((x2-275,y2+193),f'Side outline difference: {100*d2["outline"]:.2f}%',font=ft2(15),fill='#405b70')
fig2.save(out2/'442_shape_vs_render.png')
print('DONE',out2,flush=True)