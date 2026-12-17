"""420: first reconstruct coarse body, then compare NCSN and random smooth rear geometry.
Evaluation images are not used in either stage; no texture or lighting change in stage two.
"""
from pathlib import Path
import hashlib
from scipy.spatial.distance import pdist,squareform
from scipy.ndimage import distance_transform_edt
import torch
from heldout_ncsn_pilot import Net,denoise,scales,sample,levels,content,DEV,ENV
here=Path(__file__).resolve().parent
rs=(here/'audit_toybus_rear_transfer_source_adapt.py').read_text(encoding='utf8')
head=rs[:rs.index('    W,H=(phi-plo).tolist()')]
head=head.replace("flags=sys.argv[1:] or ['442','420'];", "flags=['420'];")
head=head.replace("O=O0/'source_only_adaptation'","O=O0/'implicit_shell_rounded'")
head=head.replace('support=source_obj_support();_,z0,plo,phi,legal=cap_choice()', '''support=source_obj_support()
    HL=to_local(g['hull'])
    z0=float(np.quantile(HL[:,2],.965))
    plo,phi=np.quantile(HL[:,:2],[.05,.975],axis=0)''')
exec(head)
root=O/'shape_stage';root.mkdir(exist_ok=True)
z=np.load(O/'native_shell.npz',allow_pickle=False)
Q,C,AL,CV=[z[k] for k in ('xyz','rgb','alpha','cov')]
B=(base[0],base[1],z['base_alpha'],base[3])
first=json.loads((O/'metrics.json').read_text(encoding='utf8'))
assert first['selected']['passes'] and first['no_plane'] and first['source']==ids
S0=mix(B,(Q,C,AL,CV))
def basis5(x,y):
    a=2*x-1;b=2*y-1
    e=(np.clip(1-a*a,0,1)*np.clip(1-b*b,0,1))**1.8
    return np.stack([e,e*a,e*b,e*(3*a*a-.45),e*(3*b*b-.45)],-1)
donors=json.loads((here/'input6_retrain_v3'/'training_rows.json').read_text())['accepted']
official={v[0] for v in json.loads(content('toybus/set_lists/set_lists_fewview_dev.json'))['train']}
donors=[d for d in donors if d['k'] in official and not d['k'].startswith(('420_','442_','571_','426_','385_'))]
donornames=np.array([d['k'] for d in donors])
assert len(set(donornames))>=8 and TARGET571 not in donornames
uvx,uvy=np.meshgrid(np.linspace(0,1,20),np.linspace(0,1,20))
flat=basis5(uvx,uvy).reshape(-1,5)
Phi=np.stack([np.cos(i*np.pi*uvx)*np.cos(j*np.pi*uvy)*ENV for i in range(4) for j in range(4)],axis=-1)
Tg=Phi@np.asarray([q['y'] for q in donors]).T
shape=np.linalg.lstsq(flat,Tg.reshape(-1,len(donors)),rcond=1e-6)[0].T
shape*=min(1.,.094/max(.001,np.quantile(np.abs(shape@flat.T),.96)))
columns=[0,1,8,9,16,17]
Xf=np.stack([np.array(r['feat'])[columns] for r in donors])
features=[]
for k in ids:
    ca,im,fg=lightcam(F0,k,500)
    yy,xx=np.where(fg)
    f=im[fg]
    features.append([np.log((xx.max()-xx.min()+1)/(yy.max()-yy.min()+1)),float(fg[yy.min():yy.max()+1,xx.min():xx.max()+1].mean()),*f.mean(0),*f.std(0)])
features=np.asarray(features)
target=np.r_[features.mean(0),features.std(0),.924,.885*(phi[1]-plo[1])/max(1e-6,phi[0]-plo[0])][columns]
Fmu,Fsd=Xf.mean(0),Xf.std(0).clip(.085)
Zf=np.clip((Xf-Fmu)/Fsd,-2.5,2.5); ztest=np.clip((target-Fmu)/Fsd,-2.5,2.5)
Ymu,Ysd=shape.mean(0),shape.std(0).clip(.013)
Ys=(shape-Ymu)/Ysd
def wt(c):
    w=np.exp(-.5*np.mean((Zf-c)**2,axis=1)/.91**2)+.08
    w/=np.array([(donornames==d).sum() for d in donornames])
    return w/w.sum()
tt=lambda x:torch.as_tensor(x,device=DEV,dtype=torch.float32)
xx=tt(Zf); yy=tt(Ys);wwt=tt(np.stack([wt(f) for f in Zf]))
torch.manual_seed(7904);net=Net(5,len(columns),True).to(DEV);opt=torch.optim.AdamW(net.parameters(),lr=.001)
for i in range(1520):
    j=torch.randint(len(xx),(128,),device=DEV)
    yix=torch.multinomial(wwt[j],1).squeeze(1)
    c=xx[j]+.115*torch.randn_like(xx[j]); y=yy[yix]+.04*torch.randn_like(yy[yix])
    sig=levels[torch.randint(len(levels),(len(j),1),device=DEV)]
    _,sv,_=scales(sig)
    loss=(((denoise(net,y+sig*torch.randn_like(y),c,sig)-y)/sv)**2).mean()
    opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    if i==1199:opt.param_groups[0]['lr']=.00045
    if i in (0,799,1519):print('PRIOR',i,float(loss.detach()),flush=True)
net.eval()
N=48
rng=np.random.default_rng(7794); w=wt(ztest);mu=(shape*w[:,None]).sum(0)
cov=((shape-mu).T*w)@(shape-mu)+np.eye(5)*.000015
banks={'NCSN':sample(net,tt(ztest)[None].repeat(N,1),5,71688)*Ysd+Ymu,
       'Matched Gaussian':rng.multivariate_normal(mu,cov,size=N),
       'Donor resampling':shape[rng.choice(len(shape),size=N,p=w)]}
for k,a in banks.items():
    cap=np.max(np.abs(a@flat.T),axis=1).clip(1e-8)
    banks[k]=a*np.minimum(1.,.105/cap)[:,None]
LQ=to_local(Q)
norm=np.linalg.eigh(CV)[1][:,:,0]@basis.T
near=(abs(norm[:,2])>.56)&(LQ[:,2]>np.quantile(LQ[:,2],.37))
_,ui=np.unique(np.round((LQ[:,:2]-plo)/(phi-plo)*32).astype(int),axis=0,return_index=True)
u=((LQ[:,:2]-plo)/(phi-plo)).clip(0,1)
PB=basis5(u[:,0],u[:,1])*near[:,None]
ax=basis[2]
assert near.sum()>300
w0=float(phi[0]-plo[0])
def geom(a):
    d=PB@a
    p=Q+d[:,None]*w0*ax
    legal=support(p)
    # Every method receives the same rejection rule; no hidden photo selects a draw.
    return p,d,bool(legal.mean()>=.975),float(legal.mean())
def check(p):
    cand=mix(B,(p,C,AL,CV))
    chk,pass0=guard(cand)
    h=[];orig=[];view={}
    for k,ca in virt.items():
        r,a=render(k,cand,ca);q,b=render(k,S0,ca)
        roi=region(ca)
        h.append(float((a[roi]<.5).mean())); orig.append(float((b[roi]<.5).mean()))
        view[k]=(r,a)
    return bool(pass0 and max(np.array(h)-orig)<.012),chk,h,view
reports={}; selections={}
for method,Z in banks.items():
    fresh=[geom(a) for a in Z]
    good=[i for i,k in enumerate(fresh) if k[2]]
    if not good:
        reports[method]=dict(proposals=N,source_geometry_feasible=0,screened_depth_median=None,render=[])
        selections[method]=[]
        continue
    r0=np.array([fresh[i][1][near] for i in good]); dd=pdist(r0,'cityblock')/r0.shape[1]
    D=squareform(dd)
    u0,v0=np.unravel_index(D.argmax(),D.shape)
    selected=list(dict.fromkeys([good[u0],good[v0],good[D.mean(1).argmin()]]))
    render0=[]; rec=[]
    for i in selected:
        p,d,_,leg=fresh[i];passed,obs,h,vc=check(p)
        rec.append(dict(index=i,pass_render=passed,source=obs,holes=h,mean_signed_depth=float(d[near].mean())))
        render0.append((i,passed,obs,h,vc,d))
        print('SHAPE',method,rec[-1],flush=True)
    if len(selected)>1:
        valid_render=[j for j,x in enumerate(render0) if x[1]]
        after=float(np.median(pdist(np.array([render0[i][-1][near] for i in valid_render]),'cityblock'))/near.sum()) if len(valid_render)>1 else None
    else:after=None
    reports[method]=dict(proposals=N,source_geometry_feasible=len(good),screened_depth_median=float(np.median(dd)) if len(dd) else None,
         screened_depth_max=float(dd.max()) if len(dd) else None,display_pairwise_depth_median=after,render=rec)
    selections[method]=render0
    print('BANK',method,reports[method],flush=True)
# Neutral surface diagnostic uses a shared diffuse color and identical cameras, while above metrics use the unchanged original colors.
showB=(B[0],np.repeat([[.62,.65,.68]],len(B[0]),axis=0),B[2],B[3])
D0=np.repeat([[.62,.65,.68]],len(Q),axis=0)
plotcams=[(-29,virt[-29]),(0,virt[0]),(29,virt[29])]
layout=[('Fixed reconstruction',np.zeros(len(Q)),Q,True)]
for name in ('NCSN','Matched Gaussian','Donor resampling'):
    for i,passed,obs,h,vc,d in selections[name][:2]:
        layout.append((f'{name} {i}',d,Q+d[:,None]*w0*ax,passed))
w,h=185,167
fig=Image.new('RGB',(len(layout)*w,4*h),'white');pen=ImageDraw.Draw(fig)
for j,(tag,d,p,passed) in enumerate(layout):
    for r,(k,ca) in enumerate(plotcams):
        a,_=render(k,mix(showB,(p,D0,AL,CV)),ca)
        uv,_=project(corners,ca[:4]);x,y=uv.T
        box=(max(0,int(x.min())-19),max(0,int(y.min())-21),min(ca[-1][0],int(x.max())+20),min(ca[-1][1],int(y.max())+21))
        tile=Image.fromarray(np.uint8(a.clip(0,1)*255+.5)).crop(box);tile.thumbnail((w-6,h-23),Image.Resampling.LANCZOS)
        pen.text((j*w+4,r*h+5),f'{tag} | {k:+}',fill='black')
        fig.paste(tile,(j*w+(w-tile.width)//2,r*h+20+(h-20-tile.height)//2))
    # Explanatory depth map is not another render; absolute scale shared across all columns.
    zg=basis5(uvx,uvy).reshape(-1,5)
    row0=np.zeros((20,20))
    if j:
        name=tag.rsplit(' ',1)[0];i=int(tag.rsplit(' ',1)[1]);row0=(zg@banks[name][i]).reshape(20,20)
    dr0=np.clip(row0/.105,-1,1)
    a=np.stack([.83+np.minimum(dr0,0)*.7,.83-abs(dr0)*.5,.83-np.maximum(dr0,0)*.7],axis=-1)
    tile=Image.fromarray(np.uint8(np.flipud(a)*255)).resize((125,125),Image.Resampling.BILINEAR)
    fig.paste(tile,(j*w+(w-tile.width)//2,3*h+26))
    pen.text((j*w+4,3*h+5),'Depth change | '+('pass' if passed else 'fail'),fill='black')
fig.save(root/'420_geometry_diversity.png')
torch.save({'weights':net.state_dict(),'donors':sorted(set(donornames))},root/'geometry_prior.pth')
res=dict(scene=TARGET571,inputs=ids,first_reconstruction=first['held_metrics'],first_preserve=first['selected']['source_drift'],donor_count=len(set(donornames)),cap_count=len(donornames),stage2_n=len(Q),local_movable=int(near.sum()),rank=5,report=reports)
(root/'metrics.json').write_text(json.dumps(res,indent=2),encoding='utf8')
print('RESULT',json.dumps(res),flush=True)
