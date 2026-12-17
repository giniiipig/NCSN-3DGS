"""Test 442 opacity settings on real colored red scene 420, without fitting new shapes."""
from pathlib import Path
p=Path(__file__).resolve().parent
q=(p/'audit_420_shared_prune.py').read_text(encoding='utf8')
# Use the existing 420 scenes and shared source/rear rankings, without running the old deletion experiment.
exec(compile(q[:q.index('allruns=[]')],str(p/'audit_420_shared_prune.py'),'exec'))
out=root/'alpha_transfer_442_to_420';out.mkdir(exist_ok=True)
eligible32=np.flatnonzero(eligible&(src_risk>=.0001)&(src_risk<.001))
sel32=eligible32[np.argsort(-(signal/(src_risk+.000005))[eligible32])][:32]
assert len(sel32)==32
sel70=order[:70]
def evaluate_alpha_x(ix,beta):
    mult=np.ones(n);mult[ix]=beta
    f={};v={};gate={};rear_holes={}
    for name in new:
        sc=make(mult,name);vals,ok=guard(sc); gate[name]={'ok':bool(ok),'values':vals}
        v[name]={};rear_holes[name]={}
        for k,ca in vc.items():
            rgb,al,ll=trace('alpha_transfer',ca,sc)
            f[name,k]=rgb,al
            pan=occupied[name,k]
            v[name][str(k)]=sum(float(tc.sum()) for j,sl,aa,tc,_ in ll if j>=n)/float(pan.sum())
            keep=pan>.45
            rear_holes[name][str(k)]=float((al[keep]<.5).mean()) if keep.any() else 0.
    met=dict(count=int(len(ix)),beta=beta,passes=int(sum(g['ok'] for g in gate.values())),guard=gate,holes=rear_holes,
            visible=v,mean_rear=float(np.mean([v[a]['0'] for a in new])),
            mean_novel=float(np.mean([x for a in v.values() for x in a.values()])),silhouette=paired(f))
    return met,f,mult
arms={};pic={};mul={}
for nm,ix,beta in [('before',np.empty(0,int),1.),('same 32 and half opacity',sel32,.5),('70 and half opacity',sel70,.5)]:
    arms[nm],pic[nm],mul[nm]=evaluate_alpha_x(ix,beta)
    print('ARM',nm,json.dumps(arms[nm]),flush=True)
(out/'metrics.json').write_text(json.dumps(dict(scene=TARGET571,inputs=ids,arms=arms),indent=2),encoding='utf8')
np.savez_compressed(out/'alpha_multipliers.npz',transfer32=mul['same 32 and half opacity'],diagnostic70=mul['70 and half opacity'])
fig=Image.new('RGB',(1180,730),'#f7f9fc');dm=ImageDraw.Draw(fig)
ft=lambda n:ImageFont.truetype(r'C:\Windows\Fonts\segoeui.ttf',n)
dm.text((16,12),'Red Toybus 420 | Does lower opacity uncover the rear?',font=ft(27),fill='#153552')
dm.text((16,51),'Native 3D Gaussian rendering in color. The rear proposals and original Gaussian geometry stay fixed.',font=ft(16),fill='#405670')
for i,nm in enumerate(arms):
    rr=arms[nm];yy=84+i*210
    title='Size unchanged / '+('original opacity' if nm=='before' else nm)
    dm.text((15,yy),f'{title} | Rear exposure {100*rr["mean_rear"]:.1f}% | Input protection {rr["passes"]}/2',font=ft(18),fill='#163552')
    for j,(name,k) in enumerate((('upright',0),('sloped',0),('upright',78),('sloped',78))):
        ca=vc[k];q,z=project(to_world(H0[::5]),ca[:4]);x,y=q[z>0].T
        box=(max(0,int(x.min())-12),max(0,int(y.min())-12),min(ca[-1][0],int(x.max())+13),min(ca[-1][1],int(y.max())+13))
        im=Image.fromarray(np.uint8(pic[nm][name,k][0].clip(0,1)*255+.5)).crop(box)
        im.thumbnail((279,148));xx=j*295
        dm.text((xx+15,yy+29),f'{name.capitalize()} at {k:+} deg',font=ft(15),fill='#163552')
        fig.paste(im,(xx+(295-im.width)//2,yy+53+(148-im.height)//2))
fig.save(out/'420_red_opacity_comparison.png')
print('DONE',out,flush=True)
