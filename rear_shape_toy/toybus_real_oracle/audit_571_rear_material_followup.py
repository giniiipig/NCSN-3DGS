"""Diagnose weak lamp contrast on frozen feedback geometry, with matched decoder across arms."""
from pathlib import Path
import sys
from scipy.sparse import coo_matrix
here=Path(__file__).resolve().parent
orig=(here/'audit_571_rear_completion_ablation.py').read_text(encoding='utf-8')
pre=orig.split('# First estimate where this new geometry',1)[0]
exec(pre)
parent=O/'feedback'
V0=np.load(parent/'shared_cap.npz')
O=parent/'shared_material_followup';O.mkdir(exist_ok=True)
P,A,V,paint=[V0[k] for k in ('xyz','alpha','cov','paint')]
b0=(base[0],base[1],V0['base_alpha'],base[3])
old_render=render
cache={}
blank0=make(P,rgb_const(paint,len(P)),A,V,b0)
def key(ca):return tuple(np.asarray(ca[1]).round(10))+tuple(ca[-1])
def prep(ca):
    rb,ab,ll,_=dr('weights',blank0,ca)
    row=[];col=[];values=[];idx=np.arange(rb.shape[0]*rb.shape[1]).reshape(rb.shape[:2])
    for j,sl,_,tc,_ in ll:
        if j<len(base[0]):continue
        q=tc>1e-9
        row.append(idx[sl][q]);col.append(np.full(int(q.sum()),j-len(base[0])));values.append(tc[q])
    M=coo_matrix((np.concatenate(values),(np.concatenate(row),np.concatenate(col))),shape=(idx.size,len(P))).tocsr()
    cache[key(ca)]=(M,rb,ab)
def render(k,sc,ca):
    if len(sc[0])!=len(blank0[0]) or not np.array_equal(sc[2],blank0[2]):
        return old_render(k,sc,ca)
    if key(ca) not in cache:prep(ca)
    M,rb,ab=cache[key(ca)]
    return rb+(M@(sc[1][-len(P):]-paint)).reshape(rb.shape),ab
red0=np.array([.64,.12,.07])
probe=make(P,rgb_const(red0,len(P)),A,V,b0)
ca=virt[0]
err=float(np.max(np.abs(old_render('exact',probe,ca)[0]-render('cached',probe,ca)[0])))
print('CACHE MAX ERROR',err,flush=True)
assert err<2e-6
# The failed 1st run had visible window contrast but weak red contrast.
# Only the shared lamp material changes here, not candidate positions, splat count, or the success thresholds.
lamp=np.array([.92,.055,.032])
contract={'scene':TARGET571,'sources':ids,'shape_frozen':True,'lamp_rgb':lamp.tolist(),'cached_native_render_max_err':err}
exec(orig[orig.index('# A no-gate result'):].replace("'571_rear_completion_comparison.png'","'571_rear_material_followup.png'"))
