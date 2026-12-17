"""Fit independent depth bands to the existing photo-verified training donors."""
from pathlib import Path
import json, functools
import numpy as np
import compare_templates as ct
import audit_verified_rears as vr
P=vr.P
def smooth(x):
    z=np.clip(x,0,1)
    return z*z*(3-2*z)
def modes(x,y):
    # Local depth bands that can vary independently, plus left/right asymmetry.
    one=np.ones_like(x)
    return np.stack([one,2*x-1,(2*x-1)**2-.33,smooth((y-.55)/.30),
        np.exp(-.5*((y-.51)/.16)**2),smooth((.40-y)/.23)],-1)
def seam(x,y):
    return smooth(np.minimum(1-abs(2*x-1),1-abs(2*y-1))/.09)
if __name__=='__main__':
    rows=json.loads((P/'expanded_rear_targets.json').read_text())['accepted']
    names={r['k'] for r in rows}
    split=json.loads(ct.content('toybus/set_lists/set_lists_fewview_dev.json'))
    assert names<={a[0] for a in split['train']}-{a[0] for q in ('val','test') for a in split[q]}
    vr.add_frames(names)
    F=modes(ct.X,ct.Y)
    out=[]
    for r in rows:
        z,m,ids,stack,ang=ct.rear_map(r['k'],r['sign'])
        safe=np.where(np.isfinite(stack),stack,np.inf).min(0)
        high=np.where(np.isfinite(stack),stack,-np.inf).max(0)
        m &= (ct.X>.10)&(ct.X<.90)&(ct.Y>.10)&(ct.Y<.90)&((high-safe)<.055)
        assert int(m.sum())==r['cells'] and not set(ids)&set(r['input'])
        zz=z[m]-np.median(z[m]); M=F[m]
        vec=np.linalg.solve(M.T@M+np.diag([.3,.8,.8,1.,1.,1.]),M.T@zz)
        out.append(dict(k=r['k'],feat=r['feat'],coeff=vec.tolist(),cells=int(m.sum()),fit_mae=float(abs(zz-M@vec).mean())))
        print('TARGET',r['k'],int(m.sum()),vec.round(4).tolist(),flush=True)
    (P/'structure_targets.json').write_text(json.dumps(out,indent=2))
