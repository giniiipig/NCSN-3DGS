"""Fixed-grid silhouette ablation on the original two development scenes."""
from pathlib import Path
import json
import numpy as np
from PIL import Image,ImageDraw
here=Path(__file__).resolve().parent
exec((here/'compare_toybus_viewcount.py').read_text(encoding='utf-8').split('report={}; frames={}',1)[0])
source=json.loads((out/'toybus_6_vs_12_metrics.json').read_text(encoding='utf-8'))
src=ref.split('OD=np.array',1)[0]
src=src.replace('    pts,clipped,delta=build(1.05*spatial,57)','    half,G=1.05*spatial,57\n    pts,clipped,delta=build(half,G)').replace('        pts,clipped,delta=build(1.55*spatial,71)','        half,G=1.55*spatial,71\n        pts,clipped,delta=build(half,G)').replace('        pts,clipped,delta=build(2.30*spatial,99)','        half,G=2.30*spatial,99\n        pts,clipped,delta=build(half,G)')
src=src.replace('    def from_body(p):return p@basis+cent','    return dict(body_width=float(hi[0]-lo[0]),hull=pts,grid_origin=origin,half=half,n=G)')
ns=globals().copy()
exec(src,ns)
gridfit=ns['scaffold']
exec(('def baseline'+(here/'compare_toybus_viewcount.py').read_text(encoding='utf-8').split('def baseline',1)[1].split('def show',1)[0]).replace('vx=np.floor((p-P.min(0))','vx=np.floor((p-g.get("anchor",P.min(0)))'))
def projections(F,ids,g):
    G=g['n']
    ax=np.linspace(-g['half'],g['half'],G,dtype=np.float32)
    xx,yy,zz=np.meshgrid(ax,ax,ax,indexing='ij')
    xyz=np.stack([xx.ravel(),yy.ravel(),zz.ravel()],1)+g['grid_origin']
    ds=[]
    for k in ids:
        f=F[k];m=getmask(f)
        d=distance_transform_edt(~m).astype('f')/min(m.shape)
        uv,z=project(xyz,cam(f));x,y=np.rint(uv).astype(int).T
        full=np.full(len(xyz),np.inf,dtype='f')
        j=(z>0)&(x>=0)&(x<m.shape[1])&(y>=0)&(y<m.shape[0])
        full[j]=d[y[j],x[j]]
        ds.append(full)
    return xyz,np.stack(ds)
def metric(rgb,aa,gt,fg):
    m=aa>.5
    return dict(iou=float((m&fg).sum()/(m|fg).sum()),coverage=float(m[fg].mean()),
                spill=float((m&~fg).sum()/fg.sum()),rgb_mae=float(np.abs(rgb.clip(0,1)-gt)[fg].mean()))
def mean(vals):
    return {k:float(np.mean([x[k] for x in vals])) for k in vals[0]}
dst=out/'mask_robustness';dst.mkdir(exist_ok=True)
report={}
rows=[]
for sid,(_,held) in config.items():
    F={f['frame_number']:f for f in annotations if f['sequence_name']==sid}
    six=source[sid]['Wide 6']['ids'];twelve=source[sid]['Wide 12']['ids']
    assert twelve[:6]==six and not set(twelve)&set(held)
    g=gridfit([F[k] for k in six])
    xyz,D=projections(F,twelve,g)
    def strict(d):return (d<=.005).all(0)
    def near1(d):return ((d>.005).sum(0)<=1)&(d.max(0)<=.015)
    p6=strict(D[:6]);p12=strict(D)
    assert np.array_equal(xyz[p6],g['hull'])
    g['anchor']=xyz[p6].min(0)
    menus={'Strict 6':(six,p6),'Edge-safe 6':(six,near1(D[:6])),
           'Strict 12':(twelve,p12),'Edge-safe 12':(twelve,near1(D))}
    if sid.startswith('571_'):
        for j in range(6,12):
            menus[f'12 omit {twelve[j]}']=(twelve[:j]+twelve[j+1:],strict(np.delete(D,j,axis=0)))
    cams_eval={k:lightcam(F,k) for k in held+six}
    res={};display={k:{'CO3D photo':cams_eval[k][1]} for k in held}
    for tag,(ids,sel) in menus.items():
        P=xyz[sel]
        edge=(np.abs(P-g['grid_origin'])>.97*g['half']).any(1).mean()
        p,c=baseline(F,ids,dict(g,hull=P));sc=(p,c,g['body_width'])
        ms={}
        for k in held+six:
            ca,gt,fg=cams_eval[k];rg,a=show(k,sc,ca)
            ms[k]=metric(rg,a,gt,fg)
            if k in held and 'omit' not in tag:
                display[k][tag]=rg
        res[tag]=dict(views=ids,voxels=len(P),splats=len(p),grid_edge_fraction=float(edge),new_vs_strict12=int((sel&~p12).sum()),new_vs_strict6=int((sel&~p6).sum()),novel=mean([ms[k] for k in held]),source=mean([ms[k] for k in six]),frames=ms)
        print(sid,tag,len(P),json.dumps(res[tag]['novel']),flush=True)
        if tag.startswith('Edge-safe'):
            np.savez_compressed(dst/(sid+'_'+tag.replace(' ','_')+'.npz'),xyz=p,rgb=c,width=g['body_width'],frames=ids)
    scales={}
    if sid.startswith('571_'):
        g12=gridfit([F[k] for k in twelve])
        for grid_name,gg in [('grid6',dict(g,hull=xyz[p12])),('grid12',g12)]:
            for scale_name,bw0 in [('scale6',g['body_width']),('scale12',g12['body_width'])]:
                shaped=dict(gg,body_width=bw0)
                shaped.pop('anchor',None)
                p,c=baseline(F,twelve,shaped)
                for footprint_name,bw1 in [('render6',g['body_width']),('render12',g12['body_width'])]:
                    sc=(p,c,bw1)
                    key='/'.join((grid_name,scale_name,footprint_name))
                    z0=[]
                    for k in held:
                        ca,gt,fg=cams_eval[k];rg,aa=show(k,sc,ca)
                        z0.append(metric(rg,aa,gt,fg))
                    scales[key]=dict(n=len(p),metrics=mean(z0),quantization_width=bw0,render_width=bw1)
                    print('FACTOR',key,scales[key],flush=True)
    report[sid]=dict(scale_grid_factorial=scales,grid_n=g['n'],width=g['body_width'],conditions=res,
      strict6_removed_by_extra=int((p6&~p12).sum()),
      removal_causes_by_extra={k:int((p6&(D[j]>.005)).sum()) for j,k in enumerate(twelve) if j>=6},
      removed_due_to_only_one_extra=int((p6&((D[6:]>.005).sum(0)==1)).sum()),
      original_wide6_iou=source[sid]['Wide 6']['mean']['iou'])
    for k in [held[1],held[2],held[-1]]:
        rows.append((sid,k,display[k],res))
cols=['CO3D photo','Strict 6','Edge-safe 6','Strict 12','Edge-safe 12']
w,h=345,237
canvas=Image.new('RGB',(w*len(cols),h*len(rows)),'white')
dd=ImageDraw.Draw(canvas)
for i,(sid,k,imgs,res) in enumerate(rows):
    for j,tag in enumerate(cols):
        suffix='' if tag not in res else f" | IoU {res[tag]['frames'][k]['iou']:.3f}"
        dd.text((j*w+6,i*h+7),f"{sid.split('_')[0]} / {k} | {tag}{suffix}",fill='black')
        tile=Image.fromarray(np.uint8(np.clip(imgs[tag],0,1)*255+.5));tile.thumbnail((w-4,h-24))
        canvas.paste(tile,(j*w+(w-tile.width)//2,i*h+22+(h-22-tile.height)//2))
canvas.save(dst/'mask_robustness_comparison.png')
(dst/'mask_robustness_metrics.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print('DONE',flush=True)
