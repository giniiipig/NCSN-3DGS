from pathlib import Path
home4=Path(__file__).resolve().parent
src4=(home4/'audit_442_shape_vs_render.py').read_text(encoding='utf8')
exec(compile(src4[:src4.index('bank2=np.load')],str(home4/'audit_442_shape_vs_render.py'),'exec'))
src4=(home4/'audit_442_blind_recovery.py').read_text(encoding='utf8')
exec(compile(src4[src4.index('def assess0('):src4.index('base0,base_pix0=')],str(home4/'audit_442_blind_recovery.py'),'exec'))
n0=len(rest[0]);ix4=saved2['indices']; assert len(ix4)==32
banks4={}
def load_bank4(thetas):
    for label4,x4 in thetas.items():
        L4,N4=extract(raster(x4)); qq4,nn4=candidate(L4,N4); normals0[label4]=nn4
        vv4=qq4[3].copy();vv4[ix4]=saved2['scale'];banks4[label4]=(*qq4[:3],vv4)
def eval4(mult4):
    cases0.clear()
    for q4,sc4 in banks4.items():
        a4=sc4[2].copy();a4[ix4]*=mult4
        cases0[q4]=(sc4[0],sc4[1],a4,sc4[3])
        for k4,c4 in cams0.items():
            if (q4,k4) not in alones0:
                _,a0x,_,_=dr('alone',tuple(aa[n0:] for aa in sc4),c4);alones0[q4,k4]=a0x
    return assess0(np.array([],int))
load_bank4(controls0)
out4=OUT/'shared_cov_refit'/'alpha_only_followup'
out4.mkdir(exist_ok=True)
all4={};pic4={}
for level4 in (1.,.90,.80,.65,.50):
    all4[level4],pic4[level4]=eval4(level4)
    print('CONTROL',level4,all4[level4],flush=True)
original4=all4[1.]
ok4=[a for a,m in all4.items() if m['pass_input']==2 and m['max_rear_holes']<=original4['max_rear_holes']+.015]
winner4=max(ok4,key=lambda a:all4[a]['rear_visible'])
fig4=Image.new('RGB',(1170,540),'#f7f9fb');p4=ImageDraw.Draw(fig4)
from PIL import ImageFont
ft4=lambda n:ImageFont.truetype(r'C:\Windows\Fonts\segoeui.ttf',n)
p4.text((18,10),'Toybus 442 | Reducing opacity of 32 old rear occluders',font=ft4(27),fill='#14384a')
p4.text((18,48),'Same fixed rear shapes and size correction. Only the opacity of the selected old Gaussians changes.',font=ft4(16),fill='#405971')
for i4,k4 in enumerate((1.,winner4)):
    m4=all4[k4];y4=84+i4*220
    p4.text((18,y4),f'Keep {100*k4:.0f}% opacity | Rear surface exposure {100*m4["rear_visible"]:.1f}% | Input protection {m4["pass_input"]}/2',font=ft4(19),fill='#1b3e53')
    for j4,(nm4,kca4) in enumerate((('Upright',0),('Sloped',0),('Upright',83),('Sloped',83))):
        c4=cams0[kca4];p5,zz4=project(to_world(H0[::4]),c4[:4]);nx4,ny4=p5[zz4>0].T
        b4=(max(0,int(nx4.min())-10),max(0,int(ny4.min())-10),min(c4[-1][0],int(nx4.max())+11),min(c4[-1][1],int(ny4.max())+11))
        p4.text((18+j4*292,y4+26),f'{nm4} | {kca4} deg',font=ft4(15),fill='#405971')
        im4=Image.fromarray(np.uint8(pic4[k4][nm4,kca4].clip(0,1)*255+.5)).crop(b4)
        im4.thumbnail((270,156))
        fig4.paste(im4,(j4*292+146-im4.width//2,y4+51+(156-im4.height)//2))
fig4.save(out4/'442_opacity_followup.png')
banks4.clear()
data4=np.load(OUT/'pilots.npz')
load_bank4({f'NCSN {i}':data4['NCSN'][i] for i in (5,31)})
sample4={}
for a in dict.fromkeys([1.,winner4]):
    sample4[a]=eval4(a)[0]
    print('NCSN',a,sample4[a],flush=True)
(out4/'metrics.json').write_text(json.dumps(dict(scene=TARGET571,input=ids,n=len(ix4),choice=winner4,fixed=all4,ncsn=sample4),indent=2),encoding='utf8')
print('DONE',out4,flush=True)
