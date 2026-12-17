"""Matched final rear ablation. Preserve frozen proposal banks and vary only common alpha."""
from pathlib import Path
here=Path(__file__).resolve().parent
src=(here/'audit_571_rear_material_followup.py').read_text(encoding='utf-8')
pre=src.split('# The failed 1st run')[0]
pre=pre.replace("O=parent/'shared_material_followup';O.mkdir(exist_ok=True)","old_artifacts=parent/'shared_material_followup'\nO=parent/'final_matched_comparison';O.mkdir(exist_ok=True)")
pre=pre.replace("b0=(base[0]","geom=np.load(parent/'five_window_methods'/'winner_candidate_1.npz',allow_pickle=False)\nassert np.array_equal(P,geom['xyz']) and np.array_equal(V,geom['cov'])\nassert np.array_equal(V0['base_alpha'],geom['base_alpha']) and np.isclose(A.sum(),geom['alpha'].sum())\nA=geom['alpha']\nb0=(base[0]")
exec(pre)
lamp=np.array([.92,.055,.032])
contract={'scene':TARGET571,'sources':ids,'same_geometry_and_opacity_for_all':True,'alpha_mass':float(A.sum()),
    'added_gaussians':len(P),'lamp_rgb':lamp.tolist(),'cached_native_render_max_err':err,'same_frozen_banks_as_original':True}
tail=orig[orig.index('# A no-gate result'):]
# Load the previous banks byte-for-byte from the prior experiment; no sampling, label or selection changes.
tail=tail.replace('bank=draw(feat,91345,48)', '''bank={}
for nm in ('Mean','Gaussian','Procedural mixture','NCSN'):
    q=np.load(old_artifacts/(nm.lower().replace(' ','_')+'_samples.npz'),allow_pickle=False)
    bank[nm]=q['parameters']
assert [len(bank[nm]) for nm in ('Mean','Gaussian','Procedural mixture','NCSN')]==[1,48,48,48]''')
# Keep a Gaussian control in the figure; if a generator has no accepted style, show its first candidate, not a cherry-picked failure.
tail=tail.replace("for name in ('Procedural mixture','NCSN'):","for name in ('Gaussian','Procedural mixture','NCSN'):")
tail=tail.replace("tag=('NCSN' if name=='NCSN' else 'Template')+f' {m+1}'","tag={'Gaussian':'Random','NCSN':'NCSN','Procedural mixture':'Template'}[name]+f' {m+1}'")
tail=tail.replace('for m,i in sorted(chosen.items()):','for m,i in sorted(chosen.items())[:(1 if name=="Gaussian" else 3)]:')
tail=tail.replace('571_rear_completion_comparison.png','571_final_matched_comparison.png')
exec(tail)
previous=json.loads((old_artifacts/'metrics.json').read_text(encoding='utf-8'))
for nm in bank:
    a=previous['records'][nm];b=contract['records'][nm]
    assert [(x['i'],x['mode'],x['prior_valid']) for x in a]==[(x['i'],x['mode'],x['prior_valid']) for x in b]
    print('PAIRED',nm,'before',previous['tally'][nm]['usable'],'after',contract['tally'][nm]['usable'],flush=True)
