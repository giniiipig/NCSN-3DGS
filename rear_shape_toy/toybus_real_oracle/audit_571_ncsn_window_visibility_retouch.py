"""571 diagnostic: remove only old native splats that obscure the decoded window region."""
from pathlib import Path
here=Path(__file__).resolve().parent
src=(here/'audit_571_ncsn_window_inlay.py').read_text(encoding='utf-8')
exec(src[:src.index('summary=[];trials=[]')])
D=last/'window_material_diagnostic'
CS=[np.load(D/f'candidate_{m+1}_rgb_only.npz')['rgb'] for m in range(3)]
original=b0
models=[make(P,C,A,V,b0) for C in CS]
n=len(base[0])
impact=np.zeros(n); cost=np.zeros(n)
for k,ca in virt.items():
    xyz=projection(ca,np.array([[.24,.56],[.76,.56],[.76,.80],[.24,.80]]),0.)
    im=Image.new('L',ca[-1]);ImageDraw.Draw(im).polygon([tuple(q) for q in xyz],fill=255)
    roi=np.asarray(im)>0
    _,a,ll,_=dr(k,models[1],ca)
    behind=np.zeros_like(a)
    for j,sl,ap,tc,_ in reversed(ll):
        if j>=n:behind[sl]+=tc
        else:impact[j]+=float((behind[sl]*ap*roi[sl]/np.maximum(1-ap,.04)).sum())
for k,(ca,gt,fg,b,a) in front.items():
    _,_,ll,_=dr(k,models[1],ca)
    for j,sl,ap,tc,_ in ll:
        if j<n:cost[j]=max(cost[j],float(tc[fg[sl]].sum())/max(1,fg.sum()))
xx=to_local(base[0]);K=np.flatnonzero((impact>1e-4)&(xx[:,2]>z0-.32*bw))
assert len(K)>2
sel=K[np.argsort(-(impact[K]/(cost[K]+np.quantile(cost[K],.37)+1e-9)**.77))]
def score(ss):return .65*min(q['twin_minus_single'] for q in ss)+.35*min(q['twin_center_minus_side'] for q in ss)
init=readout(models,virt,0.)
wins=[(None,models,init,original[2])]
for take,fac in [(3,.72),(6,.62),(10,.70),(16,.65),(22,.55),(22,.05)]:
    a0=original[2].copy();a0[sel[:take]]*=fac
    B0=(original[0],original[1],a0,original[3])
    mm=[make(P,C,A,V,B0) for C in CS]
    guard0=[guard(sc) for sc in mm]
    ss=readout(mm,virt,0.)
    desc=dict(count=take,factor=fac,checks=guard0,score=score(ss))
    print('571 RETOUCH',desc,flush=True)
    if all(x[1] for x in guard0):wins.append((desc,mm,ss,a0))
winner,mm,new,alpha_new=max(wins,key=lambda p:score(p[2]))
hc={k:lightcam(F0,k,500)[0] for k in (29,52,45)}
held0=readout(scenes,hc,0.);held_mat=readout(models,hc,0.);held_new=readout(mm,hc,0.)
out0=last/'visibility_retouch';out0.mkdir(exist_ok=True)
(out0/'metrics.json').write_text(json.dumps(dict(winner=winner,baseline=init,retouch=new,held_original=held0,held_material=held_mat,held_retouch=held_new),indent=2),encoding='utf-8')
np.savez_compressed(out0/'base_alpha.npz',alpha=alpha_new)
print('571 RETOUCH RESULT',winner,held_new,flush=True)
rows=[(f'Held {k:03}',ca) for k,ca in hc.items()]+[(f'Virtual {k:+}',ca) for k,ca in virt.items()]
cols=[('Original single',scenes[0]),('Original twin',scenes[1]),('Updated single',mm[0]),('Updated twin',mm[1]),('Updated door',mm[2])]
ww,hh=222,162
board=Image.new('RGB',(ww*len(cols),hh*len(rows)),'white');pen=ImageDraw.Draw(board)
for i,(lbl,ca) in enumerate(rows):
    vv,_=project(corners,ca[:4]);x,y=vv.T
    box=(max(0,int(x.min())-17),max(0,int(y.min())-18),min(ca[-1][0],int(x.max())+18),min(ca[-1][1],int(y.max())+19))
    for j,(tag,sc) in enumerate(cols):
        pen.text((j*ww+5,i*hh+5),f'{lbl} | {tag}',fill='black')
        rgb,_=render(lbl,sc,ca)
        tile=Image.fromarray(np.uint8(np.clip(rgb,0,1)*255+.5)).crop(box)
        f=min((ww-5)/tile.width,(hh-23)/tile.height)
        tile=tile.resize((round(f*tile.width),round(f*tile.height)),Image.Resampling.BICUBIC)
        board.paste(tile,(j*ww+(ww-tile.width)//2,i*hh+21+(hh-21-tile.height)//2))
board.save(out0/'571_native_window_updated_comparison.png')
