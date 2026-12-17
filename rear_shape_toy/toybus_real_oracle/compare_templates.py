from orientation import *
import csv
import warnings
from pathlib import Path
G=20
g=(np.arange(G)+.5)/G
Y,X=np.meshgrid(g,g,indexing='ij')
I,J=np.meshgrid(np.arange(G),np.arange(G),indexing='xy')
FOLDS=(I//3+2*(J//3))%4
XY=np.stack((np.ones_like(X),X-.5,Y-.5),axis=-1)
ENV=16*X*(1-X)*Y*(1-Y)
templates={'plane':np.zeros_like(X),'recess':-ENV,'bulge':ENV,
           'window_recess':-ENV*np.exp(-((Y-.66)/.20)**2),'bumper_recess':-ENV*np.exp(-((Y-.20)/.16)**2)}
dct=np.stack([np.cos(i*np.pi*X)*np.cos(j*np.pi*Y) for i in range(4) for j in range(4) if i+j>0],axis=-1)*ENV[...,None]
def regular(F,m,z,ridge=.003):
    M=F[m]; s=np.linalg.norm(M,axis=0).clip(.01)
    return F@(np.linalg.solve((M/s).T@(M/s)+ridge*np.eye(M.shape[1]),(M/s).T@z[m])/s)
def fit_template(train,z):
    plane=regular(XY,train,z,1e-6)
    best=(1e9,None,None)
    # Fixed shape bank, one deformation amplitude and offset/tilt. Choose using fit cells only.
    for k,t in templates.items():
        for amplitude in ([0.] if k=='plane' else [.015,.03,.06,.09]):
            y=regular(XY,train,z-amplitude*t,1e-6)+amplitude*t
            loss=np.mean(np.abs(y[train]-z[train]))
            if loss<best[0]:best=(loss,k,y)
    return best[1:]
def rear_map(k,sign):
    B,c,ply,ev=pca(k); B[2]*=sign; B[0]*=sign
    arr=FR[k];sel=[arr[j*(len(arr)-1)//23] for j in range(24)]
    angles=[angle(a,c,B[2]) for a in sel];best=max(angles);gate=max(.3,best-.18)
    used=[a for a,b in zip(sel,angles) if b>=gate]
    assert len(used)>=2,(k,len(used))
    pp=(ply-c)@B.T; pp=pp[np.isfinite(pp).all(1)]
    max_z=np.quantile(pp[:,2],.98)
    cap=pp[(pp[:,2]>max_z-.25*(np.quantile(pp[:,2],.95)-np.quantile(pp[:,2],.05)))&(pp[:,2]<max_z)]
    lo=np.quantile(cap[:,:2],.025,axis=0);hi=np.quantile(cap[:,:2],.975,axis=0)
    W=float((hi-lo)[0]);maps=[]
    for a in used:
        r,t,f,p=cam(a); ds=a['depth']
        dep=np.asarray(pic(ds['path']),dtype=np.uint16).view(np.float16).astype('f')*ds['scale_adjustment']
        mk=np.asarray(pic(ds['mask_path']).convert('L'))>127
        mask=binary_erosion(np.asarray(pic(a['mask']['path']).convert('L'))>127,iterations=3)
        assert dep.shape==mask.shape==mk.shape
        yy,xx=np.where((mask&mk&np.isfinite(dep)&(dep>0))[::3,::3]);yy*=3;xx*=3;dd=dep[yy,xx]
        a0=np.column_stack(((xx+.5-p[0])/f[0]*dd,(yy+.5-p[1])/f[1]*dd,dd))
        q=(((a0-t)@r)-c)@B.T
        x,y=((q[:,:2]-lo)/(hi-lo)).T
        z=(q[:,2]-max_z)/W
        keep=(x>=0)&(x<1)&(y>=0)&(y<1)&(z>-.30)&(z<.20)
        i=(x[keep]*G).astype(int);j=(y[keep]*G).astype(int);z=z[keep]
        tile=np.full((G,G),np.nan)
        for yy0 in range(G):
            for xx0 in range(G):
                vv=z[(i==xx0)&(j==yy0)]
                if len(vv)>=4:tile[yy0,xx0]=np.median(vv)
        maps.append(tile)
    maps=np.stack(maps)
    has=np.isfinite(maps).sum(0)>=2
    med=np.full((G,G),np.nan); med[has]=np.nanmedian(maps[:,has],axis=0)
    return med,has,[a['frame_number'] for a in used],maps,best
def image_data(a,has,low,high):
    b=np.clip((np.nan_to_num(a,nan=low)-low)/(high-low),0,1)
    rgb=np.broadcast_to(b[:,:,None],(G,G,3)).copy()
    rgb[~has]=[.18,.23,.29]
    return Image.fromarray(np.uint8(rgb[::-1]*255)).resize((200,200),resample=Image.Resampling.NEAREST)
def compare(k):
    ref,has,frames,maps,max_angle=rear_map(k,-1)
    if has.sum()<140:
        return dict(scene=k,excluded='coverage below 140/400',cells=int(has.sum()),frames=frames),None
    predict={x:np.full_like(ref,np.nan) for x in ('plane','template','smooth16','oracle3')}
    chosen=[]
    for f in range(4):
        train=has&(FOLDS!=f);val=has&(FOLDS==f)
        pl=regular(XY,train,ref,1e-6)
        nm,tpl=fit_template(train,ref)
        smooth=pl+regular(dct,train,ref-pl)
        # Optimistic target-informed per-cell selection between three FIXED depths.
        candidates=pl[...,None]+np.array([-.04,0.,.04])
        gap=np.abs(candidates-ref[...,None]); ix=np.argmin(np.nan_to_num(gap,nan=9),axis=-1)
        oracle=np.take_along_axis(candidates,ix[...,None],axis=-1)[...,0]
        for name,v in [('plane',pl),('template',tpl),('smooth16',smooth),('oracle3',oracle)]:
            predict[name][val]=v[val]
        chosen.append(nm)
    mm={name:dict(mae=float(np.mean(np.abs(im[has]-ref[has]))),p90=float(np.quantile(np.abs(im[has]-ref[has]),.9))) for name,im in predict.items()}
    spread=(np.nanmax(maps[:,has],axis=0)-np.nanmin(maps[:,has],axis=0))
    res=dict(scene=k,cells=int(has.sum()),frames=frames,peak_direction=max_angle,template_selected=chosen,median_view_spread=float(np.median(spread)),metrics=mm)
    return res,(ref,has,predict)
def run():
    out=ROOT/'rear_shape_toy'/'toybus_real_oracle'
    board=Image.new('RGB',(5*215,len(IDS)*239),'white');d=ImageDraw.Draw(board)
    found=[]
    for j,k in enumerate(IDS):
        r,data=compare(k);found.append(r);print(json.dumps(r),flush=True)
        if data is None:continue
        z,h,p=data
        low,high=np.quantile(z[h],[.02,.98]);high=max(high,low+.025)
        for i,(nm,a) in enumerate([('CO3D depth',z),*p.items()]):
            x=i*215;y=j*239;board.paste(image_data(a,h,low,high),(x+4,y+30))
            d.text((x+4,y+5),nm,fill='black')
            if i==0:d.text((x+4,y+18),k,fill='black')
    result=dict(kind='upper bound; rear orientations manually identified using reference photos',source='CO3Dv2 depth proxy; not SfM reference',results=found)
    (out/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    with (out/'metrics.csv').open('x',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow(['scene','valid_cells','model','mae_in_width_units','p90_in_width_units'])
        for r in found:
            for k,m in r.get('metrics',{}).items():w.writerow([r['scene'],r['cells'],k,m['mae'],m['p90']])
    board.save(out/'rear_oracle_comparison.png')
if __name__=='__main__':run()
