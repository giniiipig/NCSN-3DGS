"""Rebuild roof from strict six photos; front-only versus extended, with identical rear candidates."""
from pathlib import Path
from scipy.ndimage import gaussian_filter,distance_transform_edt,binary_dilation
from scipy.spatial import ConvexHull,cKDTree
here=Path(__file__).resolve().parent
txt=(here/'audit_571_ncsn_window_visibility_retouch.py').read_text(encoding='utf8')
exec(txt[:txt.index('n=len(base[0])')])
out=last/'body_rebuild'
z=np.load(out/'body.npz'); side=tuple(z[k] for k in ('xyz','rgb','alpha','cov'))
standard=[make(P,C,A,V,side) for C in CS]
roofsrc=(here/'improve_571_front_roof.py').read_text(encoding='utf8')
template=roofsrc[roofsrc.index('use=[129'):roofsrc.index('mono=')]
cams={k:lightcam(F0,k,500) for k in ids}
def mask(ca,Q):
    uv,d=project(Q[::6],ca[:4]); uv=uv[d>0]
    im=Image.new('L',ca[-1])
    if len(uv)>3:ImageDraw.Draw(im).polygon([tuple(u) for u in uv[ConvexHull(uv).vertices]],fill=255)
    return np.asarray(im)>0
def measures(ca,gt,fg,rr,aa,roi,r0,a0):
    m=roi&fg; ext=~binary_dilation(roi,iterations=8)
    return dict(roof_mae=float(np.abs(rr[m]-gt[m]).mean()) if m.any() else None,
      before_mae=float(np.abs(r0[m]-gt[m]).mean()) if m.any() else None,
      fore_mae=float(np.abs(rr[fg]-gt[fg]).mean()),before_fore=float(np.abs(r0[fg]-gt[fg]).mean()),
      roof_holes=float((aa[m]<.5).mean()) if m.any() else None,
      before_holes=float((a0[m]<.5).mean()) if m.any() else None,
      outside_change=float(np.abs(rr[ext]-r0[ext]).mean()), spill=float(np.maximum(aa[~fg]-a0[~fg],0).mean()))
refs={k:render(k,standard[1],ca) for k,(ca,_,_) in cams.items()}
arms=[]; fitlog=[]
for extent in [.54,.88]:
    ctx=dict(globals())
    part=template.replace('zlo+.54*run_length',f'zlo+{extent}*run_length')
    # Map source photos once, avoiding repeated distance transforms in depth search.
    part=part.replace('W0=float', 'source_dist={k:distance_transform_edt(fg) for k,(_,_,fg) in source_photos.items()}\nW0=float')
    part=part.replace('map_coordinates(distance_transform_edt(fg),','map_coordinates(source_dist[k],')
    try:exec(part,ctx)
    except AssertionError as e:
        fitlog.append(dict(extent=extent,error=str(e)));continue
    roof=ctx['new']; W0=ctx['W0']
    v0=to_local(roof[0]); old=to_local(side[0]); 
    dist,j=cKDTree(v0[:,[0,2]]).query(old[:,[0,2]])
    # Do not apply the opacity array from a different baseline; recompute against the current roof.
    dy=(old[:,1]-v0[j,1])/W0
    cut=np.exp(-.5*(dist/(.018*W0))**2)*np.clip((dy+.15)/.075,0,1)*np.clip((.20-dy)/.08,0,1)
    fitlog.append(dict(extent=extent,splats=len(roof[0]),fit=[float(ctx[k]) for k in ('offset','crown','slope','full','d')]))
    for amt in (0.,.75):
        base0=(side[0],side[1],side[2]*(1-amt*cut),side[3])
        both=mix(base0,roof)
        sc=make(P,CS[1],A,V,both)
        mm={}
        for k,(ca,gt,fg) in cams.items():
            r,a=render(k,sc,ca);m=mask(ca,roof[0])
            mm[k]=measures(ca,gt,fg,r,a,m,*refs[k])
        # Compare across different roof extents on the same full foreground objective.
        spec=dict(extent=extent,cut=amt,source=mm,mean_improvement=float(np.mean([v['before_fore']-v['fore_mae'] for v in mm.values()])),
          guard=bool(max(v['spill'] for v in mm.values())<=.0008 and max(v['outside_change'] for v in mm.values())<=.003 and max(v['fore_mae']-v['before_fore'] for v in mm.values())<=.003))
        arms.append((spec,both,roof))
        print('ROOF',spec,flush=True)
assert arms,fitlog
winner,body,roof=max(arms,key=lambda a:(a[0]['guard'],a[0]['mean_improvement']))
S=[make(P,C,A,V,body) for C in CS]
H={k:lightcam(F0,k,500) for k in [116,153,29,52,45]}
report={}
for k,(ca,gt,fg) in H.items():
    r,a=render(k,S[1],ca);r0,a0=render(k,standard[1],ca)
    report[k]=measures(ca,gt,fg,r,a,mask(ca,roof[0]),r0,a0)
hc={k:H[k][0] for k in [29,52,45]}
rs0=readout(standard,hc,0.);rs1=readout(S,hc,0.)
f=dict(fit=fitlog,arms=[x[0] for x in arms],winner=winner,held=report,split_before=rs0,split_after=rs1)
(out/'roof_metrics.json').write_text(json.dumps(f,indent=2),encoding='utf8')
np.savez_compressed(out/'roof_side_body.npz',xyz=body[0],rgb=body[1],alpha=body[2],cov=body[3])
print('ROOF HELD',json.dumps(dict(winner={k:v for k,v in winner.items() if k!='source'},held=report,split_before=[x['twin_minus_single'] for x in rs0],split_after=[x['twin_minus_single'] for x in rs1])),flush=True)
w,h=228,170
board=Image.new('RGB',(5*w,len(H)*h),'white');pen=ImageDraw.Draw(board)
for i,(k,(ca,gt,fg)) in enumerate(H.items()):
    yy,xx=np.where(fg)
    box=(max(0,xx.min()-8),max(0,yy.min()-8),min(fg.shape[1],xx.max()+9),min(fg.shape[0],yy.max()+9))
    for j,(tag,m) in enumerate([('Photo',None),('Sides only / twin',standard[1]),('New roof / single',S[0]),('New roof / twin',S[1]),('New roof / door',S[2])]):
        a=gt if m is None else render(k,m,ca)[0]
        tile=Image.fromarray(np.uint8(a.clip(0,1)*255+.5)).crop(box)
        tile.thumbnail((w-6,h-22),Image.Resampling.LANCZOS)
        pen.text((j*w+6,i*h+5),f'{k:03} | {tag}',fill='black')
        board.paste(tile,(j*w+(w-tile.width)//2,i*h+20+(h-20-tile.height)//2))
board.save(last/'571_roof_body.png')
