"""442: shared shape-only refit of old occluders. Fixed centers, alpha, color and new surfaces."""
from pathlib import Path
root1=Path(__file__).resolve().parent
br=(root1/'audit_442_blind_recovery.py').read_text(encoding='utf8')
exec(compile(br.split('risk0=np.zeros(nold0)')[0],str(root1/'audit_442_blind_recovery.py'),'exec'))
riskfile=np.load(out0/'ranking.npz')
risk1=riskfile['risk']; blocker1=riskfile['blocking']
high1=np.flatnonzero(riskfile['slab']&(risk1>=.0001)&(risk1<.001)&(blocker1>0))
high1=high1[np.argsort(-(blocker1/(risk1+.000005))[high1])][:32]
assert len(high1)==32
# Import exact native-render comparison from the removal pilot, not its experiment loops.
exec(compile(br[br.index('def assess0('):br.index('base0,base_pix0=')],str(root1/'audit_442_blind_recovery.py'),'exec'))
f1=(root1/'audit_571_roof_no_layer.py').read_text(encoding='utf8')
d1=torch.device(DEV)
exec(compile(f1[f1.index('def transform('):f1.index('rng=np.random.default_rng(827)')].replace('device=dv','device=d1'),str(root1/'audit_571_roof_no_layer.py'),'exec'))
T1=lambda x:torch.as_tensor(x,device=d1,dtype=torch.float32)
ix1=torch.as_tensor(high1,device=d1)
start1=cases0.copy()
vals1, eig1=torch.linalg.eigh(T1(rest[3][high1]))
vals1=vals1.clamp_min(1e-9)
B1=T1(basis)
out1=OUT/'shared_cov_refit';out1.mkdir(exist_ok=True)
rng1=np.random.default_rng(76951)
banks1={}
def prep1(ca0,px0,scene0):
    cam0=tuple(map(T1,ca0[:4]))
    with torch.no_grad():
        uv0,zz0,cv0,iv0=transform(scene0[0],scene0[3],cam0)
        ii0=candidates(scene0[0],scene0[3],cam0,px0)
        ii0=torch.gather(ii0,1,torch.argsort(zz0[ii0],dim=1))
        diff0=px0[:,None]-uv0[ii0]
    return cam0,ii0,diff0
def pred1(cam0,ii0,di0,scene0,mat0):
    X0,C0,A0,V0=scene0
    _,_,_,iv0=transform(X0,mat0,cam0)
    iu0,ivv0,ivx0=iv0[ii0].unbind(2)
    du0,dv0=di0.unbind(2)
    alpha0=A0[ii0]*torch.exp(-.5*(du0.square()*iu0+dv0.square()*ivv0-2*du0*dv0*ivx0).clamp(0,40))
    prod0=(1-alpha0).cumprod(1)
    w0=alpha0*torch.cat((torch.ones_like(prod0[:,:1]),prod0[:,:-1]),1)
    return (w0[...,None]*C0[ii0]).sum(1),1-prod0[:,-1],(w0*(ii0>=nold0)).sum(1)
for name1,Q1 in start1.items():
    scalar1=tuple(map(T1,Q1));seen1={};rear1={}
    for key1,(ca1,gt1,fg1,*_) in front.items():
        uv1,de1=project(Q1[0][high1],ca1[:4])
        from scipy.ndimage import binary_dilation
        valid1=(de1>0)&(uv1[:,0]>=0)&(uv1[:,0]<ca1[-1][0])&(uv1[:,1]>=0)&(uv1[:,1]<ca1[-1][1])
        uu1=np.floor(uv1[valid1]).astype(int)
        region1=np.zeros_like(fg1)
        region1[uu1[:,1],uu1[:,0]]=True
        region1=binary_dilation(region1,iterations=28)
        # Include pixels actually affected by eligible points, even when the centers are outside.
        _,_,ll1,_=dr('seen',Q1,ca1)
        allowed1=set(high1.tolist())
        for j1,sl1,_,tc1,_ in ll1:
            if j1 in allowed1: region1[sl1]|=tc1>.004
        ys1,xs1=np.where(region1)
        if not len(xs1):continue
        sel1=rng1.choice(len(xs1),min(len(xs1),2000),replace=False); ys1=ys1[sel1];xs1=xs1[sel1]
        cam1,idx1,df1=prep1(ca1,T1(np.c_[xs1,ys1]),scalar1)
        ref1=pred1(cam1,idx1,df1,scalar1,scalar1[3])
        seen1[key1]=(cam1,idx1,df1,ref1[0],ref1[1],T1(np.where(fg1[...,None],gt1,0)[ys1,xs1]),T1(fg1[ys1,xs1]))
    for k1,ca1 in cams0.items():
        solo1=alones0[name1,k1]
        y1,x1=np.where(solo1>.22)
        sel1=rng1.choice(len(x1),min(len(x1),1900),replace=False);x1=x1[sel1];y1=y1[sel1]
        cam1,idx1,df1=prep1(ca1,T1(np.c_[x1,y1]),scalar1)
        pp1=pred1(cam1,idx1,df1,scalar1,scalar1[3])
        rear1[k1]=cam1,idx1,df1,pp1[1],pp1[2],T1(solo1[y1,x1])
    banks1[name1]=scalar1,seen1,rear1
print('READY',len(high1),[(k,len(v[1])) for k,v in banks1.items()],flush=True)
def assess1(cov1):
    cases0.clear()
    for k1,s1 in start1.items():
        vv1=s1[3].copy();vv1[high1]=cov1
        assert np.array_equal(vv1[np.setdiff1d(np.arange(len(vv1)),high1)],s1[3][np.setdiff1d(np.arange(len(vv1)),high1)])
        cases0[k1]=(s1[0],s1[1],s1[2],vv1)
    return assess0(np.array([],int))
base1,ip1=assess1(rest[3][high1])
print('BASE',base1,flush=True)
report1={'before':base1}; saved1={};pics1={'before':ip1}
def run1(arm1):
    ls1=torch.nn.Parameter(torch.zeros((len(high1),3),device=d1))
    rot1=torch.nn.Parameter(torch.zeros_like(ls1))
    def mat1():
        sc1=(ls1.tanh()*T1([.42,.52,.92])) if arm1!='rotation' else ls1*0
        v1=rot1.tanh()*.32 if arm1!='scale' else rot1*0
        x1,y1,z1=v1.unbind(1);zz1=torch.zeros_like(x1)
        M1=torch.stack((zz1,-z1,y1,z1,zz1,-x1,-y1,x1,zz1),1).reshape(-1,3,3)
        rotm1=torch.matrix_exp(M1)
        frame1=rotm1@eig1
        return (frame1*(vals1*torch.exp(2*sc1))[:,None,:])@frame1.transpose(1,2)
    opt1=torch.optim.Adam((ls1,rot1),lr=.035)
    gg1=torch.Generator(device=d1).manual_seed(42614)
    checkpoints1=[]
    for step1 in range(1,181):
        newV1=mat1(); loss1=torch.zeros((),device=d1)
        for name1,(Q1,S1,H1) in banks1.items():
            V1=Q1[3].index_copy(0,ix1,newV1)
            ca1,ids1,dis1,r1,a1,gt1,mask1=S1[list(S1)[(step1-1)%len(S1)]]
            j1=torch.randint(len(r1),(600,),device=d1,generator=gg1)
            r2,a2,_=pred1(ca1,ids1[j1],dis1[j1],Q1,V1)
            loss1+=1.8*(r2-r1[j1]).abs().mean()+.50*(a2-a1[j1]).abs().mean()
            loss1+=.24*(r2-gt1[j1]).abs().mean()+.08*(a2-mask1[j1]).abs().mean()
            ca1,ids1,dis1,a1,p1,s1=H1[(0,61,83)[(step1-1)%3]]
            j1=torch.randint(len(s1),(520,),device=d1,generator=gg1)
            _,a2,p2=pred1(ca1,ids1[j1],dis1[j1],Q1,V1)
            loss1-=.85*(p2-p1[j1]).mean()
            loss1+=.40*torch.relu(torch.minimum(a1[j1],s1[j1])-.025-a2).mean()
        loss1+=.012*(ls1.square().mean()+rot1.square().mean())
        opt1.zero_grad(set_to_none=True);loss1.backward();opt1.step()
        if step1 in (60,120,180):
            cov1=mat1().detach().cpu().numpy()
            stat1,im1=assess1(cov1)
            stat1['step']=step1
            checkpoints1.append((stat1,im1,cov1))
            print(arm1,step1,stat1,flush=True)
    eligible1=[x1 for x1 in checkpoints1 if x1[0]['pass_input']==2 and x1[0]['max_rear_holes']<=base1['max_rear_holes']+.015]
    got1=max(eligible1,key=lambda a1:a1[0]['rear_visible'],default=None)
    if got1: pics1[arm1]=got1[1];saved1[arm1]=got1[2]
    report1[arm1]=dict(checkpoints=[m1[0] for m1 in checkpoints1],best=got1[0] if got1 else None)
for arm1 in ('scale','rotation','both'):
    run1(arm1)
sel1=max(saved1,key=lambda k:report1[k]['best']['rear_visible'],default='before')
def held_eval1(cov1):
    ans1={}
    for k1 in held:
        ca1,im1,fg1=lightcam(F0,k1,400)
        if not fg1.any():continue
        ans1[k1]={}
        for s1,Q1 in start1.items():
            C1=Q1[3].copy();C1[high1]=cov1
            r1,a1=render(k1,(*Q1[:3],C1),ca1)
            area1=fg1&region(ca1)
            ans1[k1][s1]=dict(foreground=float(abs(r1-im1)[fg1].mean()),rear=float(abs(r1-im1)[area1].mean()) if area1.any() else None)
    return ans1
eval1={'before':held_eval1(rest[3][high1]),'after':held_eval1(saved1.get(sel1,rest[3][high1]))}
reportout1=dict(scene=TARGET571,source=ids,selected=sel1,shared_edited=len(high1),arms=report1,held=eval1)
(out1/'metrics.json').write_text(json.dumps(reportout1,indent=2),encoding='utf8')
np.savez_compressed(out1/'edited_cov.npz',indices=high1,**saved1)
fig1=Image.new('RGB',(1160,90+210*len(pics1)),'#f6f9fc'); pen1=ImageDraw.Draw(fig1)
ft1=lambda z1:ImageFont.truetype(r'C:\Windows\Fonts\segoeui.ttf',z1)
pen1.text((17,10),'Toybus 442 | Refit shared old Gaussians without deleting points',font=ft1(25),fill='#173b55')
pen1.text((17,47),'Same six inputs and fixed rear proposals. Colors, centers and opacity fixed.',font=ft1(16),fill='#405b70')
for i1,(k1,c1) in enumerate(pics1.items()):
    row1=82+i1*210; metric1=report1[k1]['best'] if k1!='before' else base1
    pen1.text((17,row1),f'{k1.title()} | Rear exposure {100*metric1["rear_visible"]:.1f}% | Both proposals pass input guard',font=ft1(19),fill='#173b55')
    for j1,(nm1,angle1) in enumerate((('Upright',0),('Sloped',0),('Upright',83),('Sloped',83))):
        cam1=cams0[angle1]; uv1,z1=project(to_world(H0[::4]),cam1[:4]);xx1,yy1=uv1[z1>0].T
        box1=(max(0,int(xx1.min())-10),max(0,int(yy1.min())-10),min(cam1[-1][0],int(xx1.max())+11),min(cam1[-1][1],int(yy1.max())+11))
        im1=Image.fromarray(np.uint8(c1[nm1,angle1].clip(0,1)*255+.5)).crop(box1);im1.thumbnail((260,146))
        pen1.text((17+j1*290,row1+27),f'{nm1} at {angle1} deg',font=ft1(15),fill='#405b70')
        fig1.paste(im1,(j1*290+145-im1.width//2,row1+48))
fig1.save(out1/'442_shared_cov.png')
print('DONE',out1,sel1,eval1,flush=True)