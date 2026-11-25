"""CPU-only comparison of input-derived Toybus similarity transforms."""

from argparse import ArgumentParser
from itertools import combinations
from pathlib import Path

from co3d_conditional_generation_e2 import ROOT
import numpy as np
from scipy.spatial import cKDTree
from co3d_e2_data import SIZE, cameras_from_arrays, checked, frame_from_arrays, read
from co3d_e2_eval import csv_rows
from final_transfer import Frame, frame_from_input
from final_validation import file_record, write_json
from ncsn.geometry import PinholeCamera

SOURCE = ROOT / "runs/co3dv2_toybus_e2"
OUTPUT = ROOT / "runs/co3dv2_toybus_e2_norm"
METHODS = ("e2", "ray", "ray_upright")


def unit(v):
    length = np.linalg.norm(v)
    if not np.isfinite(length) or length < 1e-8:
        raise ValueError("Degenerate vector")
    return v / length


def camera_frames(points, cameras):
    """Use only observed SfM and the selected input cameras."""
    old = frame_from_input(np, points, cameras)
    centers = np.array([c.center for c in cameras], dtype=np.float64)
    rotations = np.array([c.rotation for c in cameras], dtype=np.float64)
    directions = rotations[:,2]
    off_axis = np.eye(3) - directions[:,:,None]*directions[:,None,:]
    system = off_axis.sum(axis=0)
    rhs = np.einsum("nij,nj->i", off_axis, centers)
    center, _, rank, _ = np.linalg.lstsq(system, rhs, rcond=None)
    if rank!=3:
        raise ValueError("Optical axes do not determine a center")
    ray_scale = float(np.linalg.norm(centers[0]-center))
    if ray_scale < 1e-8:
        raise ValueError("Degenerate camera scale")
    ray = Frame(center, ray_scale, rotations[0])

    rights = rotations[:,0]
    _, singular, vh = np.linalg.svd(rights-rights.mean(axis=0),full_matrices=False)
    up = vh[-1]
    camera_up = -rotations[:,1]
    if up @ camera_up[0]<0:
        up = -up
    # Match E2's right/up/front axis convention, using the ray origin.
    view = centers[0]-center
    front = unit(view - (view@up)*up)
    merged = Frame(center, ray_scale, np.stack([unit(np.cross(up,front)),up,front]))
    gaps = (singular[:-1]/np.maximum(singular[1:],1e-15))**2
    forward_depth = np.einsum("ij,ij->i", center-centers, directions)
    info = dict(ray_condition=float(np.linalg.cond(system)), ray_forward_views=int((forward_depth>0).sum()),
                ray_perp_relative=float(np.linalg.norm(np.einsum("nij,nj->ni",off_axis,center-centers),axis=1).mean()/ray_scale),
                upright_ratios_pass=bool(gaps[0]<gaps[1]),
                upright_cam_agreement=bool(((camera_up @ camera_up[0])>0).all()),
                upright_s1=float(singular[0]),upright_s2=float(singular[1]),upright_s3=float(singular[2]))
    return dict(zip(METHODS,(old,ray,merged))),info


def projection_audit(frame, points, cameras):
    xyz = frame.canonical(points)
    eye = np.eye(3)
    np.testing.assert_allclose(frame.axes @ frame.axes.T,eye,atol=2e-7)
    np.testing.assert_allclose(np.linalg.det(frame.axes),1.,atol=2e-7)
    world_error = float(np.abs(frame.world(xyz)-points).max())
    max_px = 0.
    for cam in cameras:
        updated = PinholeCamera(cam.rotation @ frame.axes.T,
                                (cam.rotation @ frame.center+cam.translation)/frame.scale,
                                cam.focal,cam.principal_point,*SIZE)
        x, z, in1 = cam.project(points)
        y, z2, in2 = updated.project(xyz)
        np.testing.assert_array_equal(in1,in2)
        if in1.any():
            max_px = max(max_px,float(np.abs(x[in1]-y[in1]).max()))
            np.testing.assert_allclose(z[in1],z2[in1]*frame.scale,atol=2e-6,rtol=0)
    if world_error>2e-7 or max_px>2e-5:
        raise ValueError("Projection or inverse changed")
    return world_error,max_px


def shape_unit(xyz):
    centered = xyz - np.mean(xyz,axis=0)
    return centered / np.sqrt(np.mean(np.sum(centered**2,axis=1)))


def rotation_difference(one,other):
    cos = (np.trace(one@other.T)-1.)/2.
    return float(np.degrees(np.arccos(np.clip(cos,-1,1))))


def shape_pairs(references, factors, splits):
    paired = []
    for split,names in splits.items():
        for method in METHODS:
            native = {n:references[n,method]*factors[method] for n in names}
            equalized = {n:shape_unit(native[n]) for n in names}
            trees = {n:(cKDTree(native[n]),cKDTree(equalized[n])) for n in names}
            for n,m in combinations(names,2):
                score = []
                for i,clouds in enumerate((native,equalized)):
                    dist = (trees[n][i].query(clouds[m])[0].mean()+trees[m][i].query(clouds[n])[0].mean())/2
                    score.append(float(dist))
                paired.append(dict(split=split,method=method,object_a=n,object_b=m,
                                   calibrated_chamfer=score[0],size_center_controlled_chamfer=score[1]))
    return paired


def overview(output, references, names, factors):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for axis, label, filename in ((1,"y","overlay.png"),(2,"z","overlay_xz.png")):
        fig, axes = plt.subplots(2,3,figsize=(12,8),constrained_layout=True,sharex="row",sharey="row")
        for col,method in enumerate(METHODS):
            for row in range(2):
                ax=axes[row,col]
                for n in names:
                    cloud=references[n,method]*factors[method]
                    if row==1:
                        cloud=shape_unit(cloud)
                    ax.scatter(cloud[:,0],cloud[:,axis],s=3,alpha=.28)
                ax.set_title(method)
                ax.set_aspect("equal",adjustable="box")
                ax.set_xlabel("x")
        axes[0,0].set_ylabel(f"Train-calibrated units · {label}")
        axes[1,0].set_ylabel(f"Centroid/RMS controlled · {label}")
        fig.suptitle(f"Same validation reference rows · X{label.upper()} overlay, object colors shared")
        fig.savefig(output/filename,dpi=150)
        plt.close(fig)


def run(output):
    manifest=read(SOURCE/"data_manifest.json")
    entries={s:manifest["splits"][s] for s in ("train","validation")}
    assert [len(group) for group in entries.values()]==[95,10]
    rows, perturb, refs, radii, ratio = [], [], {}, {}, {m:[] for m in METHODS}
    splits={s:[] for s in entries}
    for split, group in entries.items():
        for item in group:
            assert item["split"]==split and item["status"]=="ok"
            name=item["object"]
            splits[split].append(name)
            with np.load(checked(item["observation"])) as data:
                scene=dict(data)
            cams=cameras_from_arrays(scene)
            points=scene["world"]
            forms, diagnostic=camera_frames(points,cams)
            old=frame_from_arrays(scene)
            np.testing.assert_allclose(forms["e2"].canonical(points).astype(np.float32),scene["xyz"],atol=2e-6,rtol=1e-7)
            # Fit every frame before opening any reference rows.
            jackknife=[]
            for dropped in range(len(cams)):
                keep=~((scene["tracks"][:,[0,2]]==dropped).any(axis=1))
                if keep.sum()<3:
                    jackknife.append((dropped,None,int(keep.sum())))
                    continue
                try:
                    sub,_=camera_frames(points[keep],[c for i,c in enumerate(cams) if i!=dropped])
                except ValueError:
                    sub=None
                jackknife.append((dropped,sub,int(keep.sum())))
            with np.load(checked(item["target"])) as target:
                full=old.world(target["reference"])
                subset=full[np.random.default_rng(47).choice(len(full),256,replace=False)]
            rms=float(np.sqrt(np.mean(np.sum((full-full.mean(0))**2,axis=1))))
            for method, frame in forms.items():
                inv,px=projection_audit(frame,points,cams)
                if split=="train":
                    ratio[method].append(frame.scale/old.scale)
                ref=frame.canonical(full)
                rnorm=np.linalg.norm(ref,axis=1)
                radii[name,method]=rnorm
                refs[name,method]=frame.canonical(subset)
                xyz=frame.canonical(points)
                row=dict(split=split,object=name,method=method,world_scale=frame.scale,relative_scale=frame.scale/old.scale,
                         center_world=frame.center.tolist(),axes=frame.axes.tolist(),
                         center_error_in_ref_rms=float(np.linalg.norm(frame.center-full.mean(0))/rms),
                         ref_radius_rms=float(np.sqrt(np.mean(np.sum(ref**2,axis=1)))),
                         centered_ref_rms=rms/frame.scale,
                         ref_radius_p99=float(np.quantile(rnorm,.99)),
                         sfm_radius_p99=float(np.quantile(np.linalg.norm(xyz,axis=1),.99)),
                         ref_extent_x=float(np.ptp(ref[:,0])),ref_extent_y=float(np.ptp(ref[:,1])),
                         ref_extent_z=float(np.ptp(ref[:,2])),
                         project_error_px=px,inverse_error_world=inv,**diagnostic)
                rows.append(row)
                for i, d, count in jackknife:
                    p=dict(split=split,object=name,method=method,omitted_view=i,retained_tracks=count,valid=d is not None)
                    if d is not None:
                        sub=d[method]
                        p.update(center_shift=float(np.linalg.norm(frame.center-sub.center)/rms),
                                 log_scale_change=float(abs(np.log(sub.scale/frame.scale))),
                                 rotation_change_deg=rotation_difference(sub.axes,frame.axes))
                    perturb.append(p)
    factors={m:float(np.median(values)) for m,values in ratio.items()}
    for r in rows:
        r["calibrated_ref_radius_p99"]=r["ref_radius_p99"]*factors[r["method"]]
        scaled = radii[r["object"],r["method"]]*factors[r["method"]]
        r["calibrated_ref_fraction_radius_gt_12"] = float((scaled>12).mean())
    pairs=shape_pairs(refs,factors,splits)
    csv_rows(output/"objects.csv",rows)
    csv_rows(output/"leave_one_view_out.csv",perturb)
    csv_rows(output/"shape_pairs.csv",pairs)
    overview(output,refs,splits["validation"],factors)
    summary={}
    for split,names in splits.items():
        summary[split]={}
        for method in METHODS:
            obj=[r for r in rows if r["method"]==method and r["split"]==split]
            loo=[r for r in perturb if r["method"]==method and r["split"]==split]
            ok=[r for r in loo if r["valid"]]
            pair=[r for r in pairs if r["method"]==method and r["split"]==split]
            fields=("calibrated_chamfer","size_center_controlled_chamfer")
            summary[split][method]=dict(n=len(names),loo_valid=len(ok),loo_attempted=len(loo),
                center_error_median=float(np.median([r["center_error_in_ref_rms"] for r in obj])),
                reference_scale_log_iqr=float(np.subtract(*np.quantile(np.log([r["centered_ref_rms"] for r in obj]),[.75,.25]))),
                calibrated_radius_p99_across_objects=float(np.quantile([r["calibrated_ref_radius_p99"] for r in obj],.90)),
                calibrated_ref_fraction_radius_gt_12_mean=float(np.mean(
                    [r["calibrated_ref_fraction_radius_gt_12"] for r in obj])),
                loo_center_shift_median=float(np.median([r["center_shift"] for r in ok])),
                loo_log_scale_median=float(np.median([r["log_scale_change"] for r in ok])),
                loo_rotation_median_deg=float(np.median([r["rotation_change_deg"] for r in ok])),
                anchor_kept_rotation_median_deg=float(np.median([r["rotation_change_deg"] for r in ok if r["omitted_view"]!=0])),
                anchor_dropped_rotation_median_deg=float(np.median([r["rotation_change_deg"] for r in ok if r["omitted_view"]==0])),
                max_reprojection_error_px=max(r["project_error_px"] for r in obj),
                max_inverse_error_world=max(r["inverse_error_world"] for r in obj),
                upright_svd_gap_pass=sum(r["upright_ratios_pass"] for r in obj),
                **{k:float(np.mean([r[k] for r in pair])) for k in fields})
    write_json(output/"SUMMARY.json",dict(calibration_train_only=factors,metrics=summary,test_opened=False,
                                          manifest=file_record(SOURCE/"data_manifest.json")))


def reframe_condition(scene, frame):
    """Keep the legacy retained rows, RGB and tracks fixed while changing their frame."""
    from co3d_e2_data import encode_input
    old = frame_from_arrays(scene)
    result = encode_input(scene)
    valid = result["valid"]
    seen = result["seen"]
    rel_axes = old.axes @ frame.axes.T
    result["xyz"][valid] = frame.canonical(old.world(result["xyz"][valid]))
    result["observations"][seen,:3] = result["observations"][seen,:3] @ rel_axes
    result["observations"][seen,3] += np.log(old.scale/frame.scale)
    result["ray_mean"][result["ray_valid"]] = result["ray_mean"][result["ray_valid"]] @ rel_axes
    rotations = scene["camera_R"] @ frame.axes.T
    translations = (scene["camera_R"] @ frame.center + scene["camera_T"])/frame.scale
    result["camera_R"] = rotations.astype(np.float32)
    result["camera_T"] = translations.astype(np.float32)
    result["cameras"][:,:3] = frame.canonical(np.array([c.center for c in cameras_from_arrays(scene)]))
    result["cameras"][:,3:9] = rotations[:,:2].reshape(len(rotations),6)
    return result


def cpu_smoke(output):
    import torch
    from co3d_e2_data import encode_input, scoring_reference
    from co3d_e2_eval import batch_condition, geometry, select_batch
    from co3d_shape_prior_pilot import geometric_support
    from ncsn.conditional_points import ConditionalPointScore, generate, noise_loss, SIGMAS

    torch.set_num_threads(1)
    torch.manual_seed(0)
    manifest=read(SOURCE/"data_manifest.json")
    entry=manifest["splits"]["train"][0]
    with np.load(checked(entry["observation"])) as data:
        scene=dict(data)
    old=frame_from_arrays(scene)
    cams=cameras_from_arrays(scene)
    frames,_=camera_frames(scene["world"],cams)
    original=encode_input(scene)
    # The encoded condition and all frames are built before opening the training target.
    conditions={k:reframe_condition(scene,f) for k,f in frames.items()}
    factor=read(output/"SUMMARY.json")["calibration_train_only"]
    with np.load(checked(entry["target"])) as data:
        target=data["target"][:128].copy()
    reference=scoring_reference(entry,scene)
    model=ConditionalPointScore()
    test={}
    for method,frame in frames.items():
        encoded=conditions[method]
        for key in ("rgb","seen","valid","point_features","focal","principal"):
            np.testing.assert_array_equal(encoded[key],original[key])
        valid=original["valid"]
        np.testing.assert_allclose(old.world(original["xyz"][valid]),frame.world(encoded["xyz"][valid]),
                                   atol=2e-6,rtol=1e-7)
        pixel_error=0.
        base_points=old.world(original["xyz"][valid])
        for i,cam in enumerate(cams):
            converted=PinholeCamera(encoded["camera_R"][i],encoded["camera_T"][i],
                                    cam.focal,cam.principal_point,*SIZE)
            base_px,_,inside=cam.project(base_points)
            new_px,_,new_inside=converted.project(encoded["xyz"][valid])
            np.testing.assert_array_equal(inside,new_inside)
            if inside.any():
                pixel_error=max(pixel_error,float(np.abs(base_px[inside]-new_px[inside]).max()))
        if pixel_error>.005:
            raise ValueError("Float32 condition projection changed")
        cond=batch_condition([encoded])
        clean=frame.canonical(old.world(target)).astype(np.float32)
        np.testing.assert_allclose(old.canonical(frame.world(clean)),target,atol=2e-6,rtol=1e-7)
        schedule=tuple(s/factor[method] for s in SIGMAS)
        clean_tensor=torch.from_numpy(clean)[None]
        eps=torch.randn(clean_tensor.shape,generator=torch.Generator().manual_seed(1))
        model.zero_grad(set_to_none=True)
        loss=noise_loss(model,clean_tensor,torch.tensor([schedule[7]]),eps,cond)
        loss.backward()
        if not (torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)):
            raise ValueError("Nonfinite DSM smoke")
        xyz,_,trace=generate(model.eval(),cond,seed=0,device="cpu",sigmas=schedule)
        result=old.canonical(frame.world(xyz[0].numpy())).astype(np.float32)
        def support(points):
            return geometric_support(np,old.world(points),scene["world"],cams,scene["masks"],old.scale)
        tree=cKDTree(scene["xyz"])
        roundtrip=old.canonical(frame.world(clean)).astype(np.float32)
        if select_batch(target,tree,[],support)!=select_batch(roundtrip,tree,[],support):
            raise ValueError("Canonical-space filter changed on the fixed audit rows")
        chosen=[]
        reasons=select_batch(result,tree,chosen,support)
        quality=geometry(scene["xyz"],reference,np.asarray(chosen,dtype=np.float32).reshape(-1,3))
        test[method]={"sigma_max":schedule[0],"sigma_min":schedule[-1],"dsm":float(loss.detach()),
                      "max_condition_reprojection_px":pixel_error,"fixed_rows_filter_equivalent":True,
                      "gradient_max":max(float(p.grad.abs().max()) for p in model.parameters() if p.grad is not None),
                      "generated":len(result),"levels":len(trace),"filter":reasons,
                      "metric_pipeline_finite":all(np.isfinite(value) for value in quality.values() if value is not None)}
    write_json(output/"CPU_SMOKE.json",dict(input=entry["object"],no_optimizer_update=True,
                                           test_opened=False,arms=test))



if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=OUTPUT)
    parser.add_argument("--smoke", action="store_true")
    args=parser.parse_args()
    out=args.output.resolve()
    if not out.is_relative_to(OUTPUT):
        parser.error("Use the dedicated E2-NORM output directory")
    out.mkdir(parents=True,exist_ok=True)
    if args.smoke:
        cpu_smoke(out)
    else:
        run(out)
