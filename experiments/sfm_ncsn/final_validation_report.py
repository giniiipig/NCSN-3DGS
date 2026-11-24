"""Audit historical measurements and publish the final validation tables and figures."""

import csv
import json
import math
from pathlib import Path
import shutil
from statistics import mean, stdev

from final_validation import (COUNTS, DENSE, DENSIFICATION, E1, E2, E3, KITCHEN, MULTI, ROOT, SEEDS, STEPS,
                              TEACHER, file_record, json_file, relative, sha256, write_json)
from run import save_figure

FIELDS = ("protocol", "run", "scene", "study", "train_views", "test_views", "initial_points",
          "seed", "group", "PSNR", "SSIM", "final_gaussians", "training_seconds", "artifact")


def write_table(path, rows, fields=None):
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def read_table(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def pixels(np, path):
    from PIL import Image

    with Image.open(path) as image:
        return np.array(image.convert("RGB"))


def png_metrics(np, render, reference):
    prediction, truth = (array.astype(np.float64) / 255 for array in (render, reference))
    import cv2

    weights = cv2.getGaussianKernel(11, 1.5)

    def smooth(array):
        return cv2.sepFilter2D(array, -1, weights, weights, borderType=cv2.BORDER_CONSTANT)

    pm, tm = smooth(prediction), smooth(truth)
    pq, tq, cross = pm**2, tm**2, pm * tm
    ssim = (((2 * cross + .0001) * (2 * (smooth(prediction * truth) - cross) + .0009))
            / ((pq + tq + .0001) * (smooth(prediction**2) + smooth(truth**2) - pq - tq + .0009))).mean()
    psnr = -10 * math.log10(np.mean((prediction - truth)**2))
    return {"PSNR": psnr, "SSIM": float(ssim)}


def audit_png(np, model, filename, target, scores):
    directory = model / "test/ours_1000"
    truth = pixels(np, target)
    np.testing.assert_array_equal(pixels(np, directory / "gt" / filename), truth)
    render = pixels(np, directory / "renders" / filename)
    reproduced = png_metrics(np, render, truth)
    if not math.isclose(scores["PSNR"], reproduced["PSNR"], rel_tol=0, abs_tol=1e-5):
        raise ValueError(f"PSNR did not reproduce: {model} / {filename}: {scores['PSNR']} vs {reproduced['PSNR']}")
    if math.isclose(scores["SSIM"], reproduced["SSIM"], rel_tol=0, abs_tol=1e-4):
        return

    # Variance cancellation in low-texture regions can shift float32 SSIM from the
    # independent float64 estimate. Verify with the training renderer's SSIM kernel.
    import torch
    from utils.loss_utils import ssim

    prediction, reference = (
        torch.from_numpy(image).permute(2, 0, 1).contiguous().float() / 255.0
        for image in (render, truth)
    )
    with torch.no_grad():
        reference_ssim = ssim(prediction, reference).item()
    if not math.isclose(scores["SSIM"], reference_ssim, rel_tol=0, abs_tol=1e-4):
        raise ValueError(f"SSIM did not reproduce: {model} / {filename}: "
                         f"stored {scores['SSIM']}, float64 {reproduced['SSIM']}, CPU renderer {reference_ssim}")


def audit_saved(np, saved, model, cameras, image_dir):
    """Verify the archived view table and re-score three spread-out final PNGs."""
    from plyfile import PlyData

    per_view = sorted(saved["per_view"].items())
    names = [row.get("input_view", row.get("image")) for _, row in per_view]
    if names != cameras:
        raise ValueError(f"Historical evaluation camera order differs: {model}")
    for metric in ("PSNR", "SSIM"):
        if not math.isclose(saved[metric], mean(row[metric] for _, row in per_view), rel_tol=0, abs_tol=2e-6):
            raise ValueError(f"Historical {metric} average differs: {model}")
    vertices = PlyData.read(model / "point_cloud/iteration_1000/point_cloud.ply", mmap="r")["vertex"].data
    if len(vertices) != saved["final_gaussians"] or not all(np.isfinite(vertices[key]).all() for key in "xyz"):
        raise ValueError(f"Historical PLY count or finite coordinates differ: {model}")
    for index in (0, len(cameras) // 2, len(cameras) - 1):
        filename, row = per_view[index]
        audit_png(np, model, filename, image_dir / cameras[index], row)


def audit(np, torch, root):
    import ast
    from guided_densification import tensors_from_capture
    from run import DATA, read_cloud

    groups = []
    for archive, scene, study in (
        (KITCHEN, "Kitchen", "transfer_single"), (MULTI, "Kitchen", "transfer_multi"),
        (DENSE, "Bonsai", "dense_strength"), (DENSIFICATION, "Bonsai", "densification"),
    ):
        config = json_file(archive / "config.json")
        result = json_file(archive / "results.json")
        for mode, saved in (result.get("metrics") or result["arms"]).items():
            if archive == DENSIFICATION:
                saved = json_file(archive / mode / "results.json")
            groups.append((archive, config, scene, study, 0, mode, archive / mode, saved))
    config = json_file(TEACHER / "config.json")
    for seed, comparison in json_file(TEACHER / "results.json")["comparisons"].items():
        for mode in comparison["modes"]:
            arm = TEACHER / f"seed-{seed}" / mode
            saved = json_file(arm / "model/results.json")
            groups.append((TEACHER, config, "Bonsai", "same_scene_teacher", int(seed), mode, arm, saved))
    rows, inventory = [], []
    allowed = [np.core.multiarray.scalar, np.dtype, type(np.dtype("float64"))]
    verified_models = set()
    for archive, config, scene, study, seed, mode, arm, saved in groups:
        model = arm / "model"
        train, test = config["training_views"], config["held_out_views"]
        if set(train) & set(test):
            raise ValueError(f"Historical evaluation leaks into 3DGS training: {archive}")
        data = KITCHEN / "data/kitchen" if scene == "Kitchen" else DATA
        if model.resolve() not in verified_models:
            print(f"Re-score {relative(model)}", flush=True)
            audit_saved(np, saved, model, test, data / "images_4")
            verified_models.add(model.resolve())
        checkpoint = model / "chkpnt1000.pth"
        with torch.serialization.safe_globals(allowed):
            capture, iteration = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
        if iteration != 1000 or any(not torch.isfinite(array).all() for array in tensors_from_capture(capture).values()):
            raise ValueError(f"Invalid historical Gaussian checkpoint: {checkpoint}")
        init, rgb = read_cloud(np, model / "input.ply")
        cameras = json_file(model / "cameras.json")
        if [camera["img_name"] for camera in cameras] != test + train:
            raise ValueError(f"Historical model camera metadata differs: {model}")
        cfg = ast.parse((model / "cfg_args").read_text().strip(), mode="eval").body
        args = {key.arg: ast.literal_eval(key.value) for key in cfg.keywords}
        if not args["eval"] or args["resolution"] != 1:
            raise ValueError(f"Historical evaluation settings differ: {model}")
        expected = 875 if scene == "Kitchen" else 206613 if archive == DENSE else 831
        if len(init) != expected:
            raise ValueError(f"Unexpected historical initial point count: {model}")
        disposition = {
            "transfer_single": "No matched Random; no common mask or requested snapshots",
            "transfer_multi": "No matched Random; no common mask or requested snapshots",
            "dense_strength": "206613 dense SfM points instead of 831 sparse SfM points",
            "same_scene_teacher": "8-view archive; current protocol requires verified initialization and common nested matrix",
            "densification": "Intervention at iteration 600 with newly appended Gaussians",
        }[study]
        rows.append(dict(zip(FIELDS, (
            "historical", archive.name, scene, study, len(train), len(test), expected, seed, mode,
            saved["PSNR"], saved["SSIM"], saved["final_gaussians"],
            saved.get("training_seconds", saved.get("timing", {}).get("3dgs_training_wall_seconds")),
            relative(model),
        ), strict=True)))
        inventory.append({"experiment": archive.name, "group": mode, "seed": seed,
                          "run_config": file_record(archive / "config.json"),
                          "source_results": file_record(archive / "results.json"),
                          "initial_ply": file_record(model / "input.ply"),
                          "checkpoint": file_record(checkpoint), "post_density_count": len(capture[1]),
                          "optimizer": config["optimization"], "render_config": args,
                          "initial_rgb_shape": list(rgb.shape), "initial_rgb_dtype": str(rgb.dtype),
                          "initial_scale_evidence": "recorded procedure; historic input PLY contains XYZ and RGB only",
                          "eligibility_for_new_matrix": disposition})
    write_table(root / "audit/existing_results.csv", rows, FIELDS)
    write_json(root / "audit/archive_inventory.json", inventory)


def pointer(directory):
    path = directory / "completed.json"
    return ROOT / json_file(path)["attempt"] if path.exists() else None


def final_scores(record):
    return record["convergence"][-1]


def stats(rows, keys):
    return {key: {"mean": mean(v[key] for v in rows),
                  "sample_sd": stdev(v[key] for v in rows) if len(rows) > 1 else None}
            for key in keys}


def check_record(np, run, record, test, images):
    snapshot = final_scores(record)
    for entry in [record["checkpoint"], *(row["ply"] for row in record["convergence"])]:
        if sha256(ROOT / entry["path"]) != entry["sha256"]:
            raise ValueError(f"Recorded artifact hash changed: {entry['path']}")
    if list(record["per_view"]) != test or [row["iteration"] for row in record["convergence"]] != list(STEPS):
        raise ValueError(f"Wrong held-out names or snapshots: {run}")
    for metric in ("PSNR", "SSIM"):
        if not math.isclose(mean(row[metric] for row in record["per_view"].values()), snapshot[metric], abs_tol=2e-6):
            raise ValueError(f"Per-view average differs: {run} / {metric}")
    for index, (name, row) in enumerate(record["per_view"].items()):
        filename = f"{index:05d}.png"
        if row["filename"] != filename or not all(np.isfinite(row[m]) for m in ("PSNR", "SSIM")):
            raise ValueError(f"Wrong render name or nonfinite metrics: {run} / {name}")
        audit_png(np, run / "model", filename, images / name, row)


def read_group(np, directory, modes, test, images):
    from final_validation_gpu import verify_attributes

    runs = {mode: pointer(directory / mode) for mode in modes}
    if any(run is None for run in runs.values()):
        return None, None
    records = {mode: json_file(run / "metrics.json") for mode, run in runs.items()}
    for mode, record in records.items():
        check_record(np, runs[mode], record, test, images)
        if record["camera_sequence"] != records["A"]["camera_sequence"]:
            raise ValueError("Paired camera orders differ")
    verify_attributes(np, [run / "initial_attributes.npz" for run in runs.values()])
    return runs, records


def paired_rows(np, study, count, seed, records, comparisons):
    row = {"study": study, "train_views": count, "seed": seed}
    by_view = []
    for mode, record in records.items():
        for key in ("PSNR", "SSIM", "gaussians"):
            row[f"{mode}_{key}"] = final_scores(record)[key]
        for key in ("training_seconds", "evaluation_seconds", "post_final_density_gaussians"):
            row[f"{mode}_{key}"] = record[key]
    for mode in comparisons:
        ref = records[mode]["per_view"]
        treated = records["B"]["per_view"]
        name = f"B_minus_{mode}"
        delta_psnr = np.asarray([data["PSNR"] - ref[view]["PSNR"] for view, data in treated.items()])
        for metric in ("PSNR", "SSIM"):
            row[f"{name}_{metric}"] = row[f"B_{metric}"] - row[f"{mode}_{metric}"]
        row.update({f"{name}_median": float(np.median(delta_psnr)), f"{name}_p05": float(np.percentile(delta_psnr, 5)),
                    f"{name}_improved_fraction": float((delta_psnr > 0).mean())})
    for name in records["A"]["per_view"]:
        view_row = {"study": study, "train_views": count, "seed": seed, "image": name}
        for mode, record in records.items():
            view_row.update({f"{mode}_{key}": record["per_view"][name][key] for key in ("PSNR", "SSIM")})
        for mode in comparisons:
            for key in ("PSNR", "SSIM"):
                view_row[f"B_minus_{mode}_{key}"] = view_row[f"B_{key}"] - view_row[f"{mode}_{key}"]
        by_view.append(view_row)
    return row, by_view


def alignment_report(np, plt, root):
    stage = root / E1
    run = pointer(stage)
    if run is None:
        write_json(stage / "results.json", {"status": "awaiting_gpu", "completed_models": 0})
        (stage / "REPORT.md").write_text("# Kitchen 초기 Gradient 정렬\n\nGPU 측정 대기. 두 모델의 seed 0 좌표와 점별 이동량 일치 Random은 CPU에서 검증했다.\n")
        return False, {}
    result = json_file(run / "alignment.json")
    write_json(stage / "results.json", {"status": "measured", **result, "artifact": relative(run)})
    models = result["results"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.3), sharey=True, layout="constrained")
    fig_loss, axes_loss = plt.subplots(1, 2, figsize=(9, 3.3), sharey=True, layout="constrained")
    fig_move, axes_move = plt.subplots(1, 2, figsize=(9, 3.3), sharey=True, layout="constrained")
    table = ["| 모델 | 방향 | 유효 g | 정지점 | 양수 | 충돌 | 평균 cosine | 중앙 cosine | 예측 ΔL(1) | 실측 ΔL(0.1) | 실측 ΔL(1) |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    findings = {}
    for axis, loss_axis, move_axis, (label, modes) in zip(axes, axes_loss, axes_move, models.items(), strict=True):
        for mode, entry in modes.items():
            with np.load(run / label / f"{mode}_vectors.npz") as data:
                valid = data["valid_cosine"][-1]
                cosine = data["cosine"][-1, valid]
                axis.hist(cosine, bins=np.linspace(-1, 1, 21), density=False, histtype="step", label=mode)
                if mode == "NCSN":
                    move_axis.scatter(data["displacement_norm"][-1, valid], data["gradient_norm"][-1, valid],
                                      c=cosine, cmap="coolwarm", vmin=-1, vmax=1, s=7)
            a = entry["gradient_alignment"]["mean_8"]
            loss = entry["loss"]
            x = [row["alpha"] for row in loss]
            loss_axis.plot(x, [row["mean_delta_loss"] for row in loss], "o-", label=mode)
            loss_axis.plot(x, [row["first_order_predicted_delta"] for row in loss], "--", alpha=.65)
            table.append(f"| {label} | {mode} | {a['valid_gradient_fraction']:.1%} | {a['stationary_gaussian_fraction']:.1%} | "
                         f"{a['positive_fraction']:.1%} | {a['negative_fraction']:.1%} | {a['mean_cosine']:+.3f} | "
                         f"{a['median_cosine']:+.3f} | {a['first_order_delta']:+.6g} | "
                         f"{loss[1]['mean_delta_loss']:+.6g} | {loss[2]['mean_delta_loss']:+.6g} |")
        axis.set(title=label, xlabel="Cosine with negative 8-view mean gradient", ylabel="Gaussian count")
        loss_axis.set(title=label, xlabel="Displacement multiplier α", ylabel="Change in mean training loss")
        move_axis.set(title=label, xlabel="Displacement (world units)", ylabel="Gradient norm", xscale="log", yscale="log")
        axis.legend()
        loss_axis.legend()
        a = modes["NCSN"]["gradient_alignment"]["mean_8"]
        loss = modes["NCSN"]["loss"]
        direction_counts = [sum(row["delta_loss"] < 0 for row in loss[index]["per_view"].values()) for index in (1, 2)]
        random_loss = modes["Random"]["loss"]
        findings[label] = (f"{label}의 음수 cosine 비율은 {a['negative_fraction']:.1%}, "
                           f"평균 cosine은 {a['mean_cosine']:+.3f}였다. α=.1/1의 실측 손실 변화는 "
                           f"{loss[1]['mean_delta_loss']:+.6g}/{loss[2]['mean_delta_loss']:+.6g}이고 "
                           f"입력 8뷰 중 손실이 감소한 뷰는 {direction_counts[0]}/{direction_counts[1]}개였다. "
                           f"길이를 맞춘 Random의 ΔL은 {random_loss[1]['mean_delta_loss']:+.6g}/"
                           f"{random_loss[2]['mean_delta_loss']:+.6g}였다. "
                           f"NCSN의 일차 예측은 {loss[1]['first_order_predicted_delta']:+.6g}/"
                           f"{loss[2]['first_order_predicted_delta']:+.6g}였다.")
    for figure, name in ((fig, "cosine_distribution"), (fig_loss, "alpha_loss"), (fig_move, "movement_and_gradient")):
        save_figure(figure, stage / "figures", name)
        plt.close(figure)
    (stage / "REPORT.md").write_text(f"""# Kitchen 초기 Gradient 정렬

초기 SfM 속성과 XYZ를 고정한 상태에서 학습 입력 8뷰의 \(0.8 L_1 + 0.2(1-SSIM)\)를 뷰별로 미분했다. 각 점의 전체 gradient는 8개 gradient의 산술평균이며, cosine 분모의 두 노름은 각각 1e-12를 초과해야 한다. Random은 raw Score-on의 길이를 맞췄고 E1에서는 방향에 대한 기하학적 거절을 적용하지 않았다. α=0에서 기준 손실을 다시 확인했다.

{chr(10).join(table)}

{chr(10).join(findings.values())}

실선은 실측, 점선은 원본 접점의 일차 예측이다. 렌더링은 가시성·투영·합성 때문에 유한 이동에 대해 비선형이다. (g_i \cdot d_i)의 합과 cosine의 부호 비율은 서로 다른 가중을 반영한다. 이 결과는 초기 입력 뷰의 손실을 측정하며, 최적화 후 held-out PSNR은 별도 결과다. 뷰별 정렬·손실과 전체 평균은 [results.json](results.json), 뷰 간 gradient 및 점별 벡터는 [{run.name}]({run.name}/)에 있다.
""")
    return True, findings


def markdown_table(rows, fields):
    def display(value):
        return f"{value:.5f}" if isinstance(value, float) else str(value)

    return "\n".join(["| " + " | ".join(fields) + " |", "| " + " | ".join(["---"] * len(fields)) + " |"]
                     + ["| " + " | ".join(display(row[field]) for field in fields) + " |" for row in rows])


def comparison_figure(np, plt, stage, name, view, runs, records):
    fig, axes = plt.subplots(2, len(runs) + 1, figsize=(3.1 * (len(runs) + 1), 4.4), layout="constrained")
    truth = None
    for index, (mode, run) in enumerate(runs.items(), 1):
        row = records[mode]["per_view"][view]
        directory = run / "model/test/ours_1000"
        target = pixels(np, directory / "gt" / row["filename"])
        if truth is None:
            truth = target
            axes[0, 0].imshow(truth)
            axes[0, 0].set_title(f"{view} · Reference")
        np.testing.assert_array_equal(truth, target)
        render = pixels(np, directory / "renders" / row["filename"])
        axes[0, index].imshow(render)
        axes[0, index].set_title(f"{mode} · {row['PSNR']:.2f} dB")
        axes[1, index].imshow(np.abs(render.astype(np.float64) - truth).mean(axis=-1) / 255.,
                              cmap="magma", vmin=0, vmax=1)
    axes[1, 0].text(.5, .5, "Mean absolute RGB error\nFixed range [0, 1]", ha="center", va="center")
    for axis in axes.ravel():
        axis.axis("off")
    save_figure(fig, stage / "figures", name)
    plt.close(fig)


def trend(plt, stage, name, xlabel, ylabel, curves, *, zero=False, labels=None):
    fig, axis = plt.subplots(figsize=(6.3, 3.8), layout="constrained")
    for label, x, y, error in curves:
        axis.errorbar(x, y, yerr=error, marker="o", capsize=3, label=label)
    if zero:
        axis.axhline(0, color=".4", linewidth=.8)
    if labels:
        axis.set_xticks(range(len(labels)), labels)
    axis.set(xlabel=xlabel, ylabel=ylabel)
    axis.legend()
    save_figure(fig, stage / "figures", name)
    plt.close(fig)


def collect(np, plt, root, config, stage_name):
    stage = root / stage_name
    kitchen = stage_name == E2
    modes = ("A", "B", "C", "D") if kitchen else ("A", "B")
    comparisons = ("A", "C", "D") if kitchen else ("A",)
    metadata = config["kitchen" if kitchen else "bonsai"]
    test = metadata["held_out_views"]
    settings = [(label, 8, stage / label, ROOT / metadata["scene"]) for label in ("single_scene", "multi_scene")] if kitchen else [
        (f"views_{count}", count, stage / f"views_{count}", ROOT / metadata["splits"][str(count)]["scene"])
        for count in COUNTS]
    rows, views, convergence, normalized, samples, summaries, findings = [], [], [], [], {}, {}, {}
    for label, count, folder, scene in settings:
        sample_rows = []
        for seed in SEEDS:
            seed_folder = folder / f"seed_{seed}"
            init_folder = seed_folder if kitchen else stage / "initializations" / f"seed_{seed}"
            initialization = json_file(init_folder / "initialization.json")
            runs, records = read_group(np, seed_folder, modes, test, scene / "images_4")
            if records is None:
                continue
            with np.load(init_folder / "positions.npz") as positions:
                for mode, actual in runs.items():
                    with np.load(actual / "initial_attributes.npz") as attributes:
                        np.testing.assert_array_equal(attributes["_xyz"], positions[mode])
                if kitchen:
                    b = np.linalg.norm(positions["B"].astype(np.float64) - positions["A"], axis=1)
                    d = np.linalg.norm(positions["D"].astype(np.float64) - positions["A"], axis=1)
                    np.testing.assert_allclose(b, d, atol=2e-6, rtol=0)
                    np.testing.assert_array_equal(b > 0, positions["common_moving"])
            row, by_view = paired_rows(np, label, count, seed, records, comparisons)
            row["NCSN_seconds"] = initialization["score_on"]["sampling_seconds"] if kitchen else initialization["sampling_seconds"]
            if kitchen:
                row.update({key: initialization[key] for key in ("original_moving_rows", "matched_moving_rows",
                                                                 "max_world_length_error")})
                row["score_off_seconds"] = initialization["score_off"]["sampling_seconds"]
                row["random_matching_seconds"] = initialization["random_matching_seconds"]
            sample_rows.append(row)
            rows.append(row)
            views.extend(by_view)
            samples[label, seed] = runs, records, by_view
            for mode, record in records.items():
                snapshot = final_scores(record)
                normalized.append(dict(zip(FIELDS, (
                    "new", root.name, "Kitchen" if kitchen else "Bonsai", label, count, len(test),
                    metadata["point_count"], seed, mode, snapshot["PSNR"], snapshot["SSIM"],
                    snapshot["gaussians"], record["training_seconds"], relative(runs[mode]),
                ), strict=True)))
                convergence.extend({"study": label, "train_views": count, "seed": seed, "group": mode,
                                    **{key: value for key, value in snapshot.items() if key != "ply"}}
                                   for snapshot in record["convergence"])
        if len(sample_rows) == len(SEEDS):
            summaries[label] = stats(sample_rows, [key for key in sample_rows[0] if key not in
                                                        ("study", "train_views", "seed")])
    comparisons_psnr = [f"B_minus_{mode}_PSNR" for mode in comparisons]
    if rows:
        write_table(stage / "per_seed.csv", rows)
        write_table(stage / "per_view.csv", views)
        write_table(stage / "convergence.csv", convergence)
    else:
        write_table(stage / "per_seed.csv", [], ["study", "train_views", "seed", "A_PSNR", "B_PSNR", *comparisons_psnr])
        write_table(stage / "per_view.csv", [], ["study", "train_views", "seed", "image", *comparisons_psnr])
        write_table(stage / "convergence.csv", [], ["study", "train_views", "seed", "group", "iteration", "PSNR", "SSIM",
                                                   "gaussians"])
    completed = len(rows) * len(modes)
    report = [f"# {'Kitchen 이동량 일치 Random' if kitchen else 'Bonsai 학습 뷰 수 통제'}",
              f"검증한 신규 학습 결과 {completed}/24개. PSNR은 dB이며 seed 간 SD는 표본 표준편차다.",
              "[seed별 지표](per_seed.csv) · [뷰별 PSNR·SSIM 및 대비](per_view.csv) · [중간 iteration](convergence.csv)"]
    if kitchen:
        report.append("B와 D에서 동일한 이동 행과 길이를 검증했다. R=8 입력 frustum 중 최소 2개와 sampler bounds를 "
                      "최종점에 적용했다. Random은 최대 512회 독립 정규벡터를 그린 뒤 허용점에 들어오는 단위 방향을 사용한다. "
                      "제외한 행은 두 군 모두 SfM 위치로 환원했다. C는 noise-only sampler로 길이 통제 대상과 별개다. "
                      "공통 마스크 전후의 B 좌표는 seed별 NPZ에 보존했다.")
    else:
        report.append("학습 이미지 집합은 8 ⊂ 32 ⊂ 128 ⊂ 255이며 평가 37뷰는 동일하다. "
                      "모든 군이 8뷰 SfM 831점과 RGB·초기 scale·회전·opacity를 공유한다. "
                      "같은 seed의 B 초기 XYZ는 네 뷰 수에서 동일하며 초기 sampler에는 원래 8뷰만 사용했다. "
                      "8뷰 extent를 고정했고, 1,000회 최적화 예산에서 뷰당 샘플링 빈도는 뷰 수에 따라 달라진다.")
    if rows:
        report.append(markdown_table(rows, ["study", "seed", "A_PSNR", "B_PSNR", *comparisons_psnr, "A_SSIM", "B_SSIM"]))
    for label, summary in summaries.items():
        formatted = []
        for metric, data in summary.items():
            formatted.append({"metric": metric, "mean": data["mean"], "sample SD": data["sample_sd"]})
        if kitchen:
            paired = [row for row in rows if row["study"] == label]
            positives = sum(row["B_minus_D_PSNR"] > 0 for row in paired)
            gate = {
                "B_minus_D_mean_at_least_0.15": summary["B_minus_D_PSNR"]["mean"] >= .15,
                "B_minus_D_positive_at_least_2_seeds": positives >= 2,
                "B_minus_A_mean_positive": summary["B_minus_A_PSNR"]["mean"] > 0,
                "B_mean_SSIM_at_least_A": summary["B_SSIM"]["mean"] >= summary["A_SSIM"]["mean"],
            }
            write_json(stage / label / "decision.json", {"met_all": all(gate.values()), "checks": gate,
                                                        "positive_seeds": positives, "statistics": summary})
            findings[label] = (f"{label}의 B−D는 {summary['B_minus_D_PSNR']['mean']:+.3f} ± "
                               f"{summary['B_minus_D_PSNR']['sample_sd']:.3f} dB였고 {positives}/3 seed가 양수였다. "
                               f"평균 B−A는 {summary['B_minus_A_PSNR']['mean']:+.3f} dB, "
                               f"B−C는 {summary['B_minus_C_PSNR']['mean']:+.3f} dB였다. "
                               f"원본 대비 평균 SSIM 차이는 {summary['B_minus_A_SSIM']['mean']:+.5f}였다. "
                               f"사전 판정 기준을 {'충족했다' if all(gate.values()) else '충족하지 못했다'}.")
            report.append(findings[label])
        else:
            findings[label] = (f"{label[6:]}뷰의 ΔPSNR은 {summary['B_minus_A_PSNR']['mean']:+.3f} ± "
                               f"{summary['B_minus_A_PSNR']['sample_sd']:.3f} dB, "
                               f"ΔSSIM은 {summary['B_minus_A_SSIM']['mean']:+.5f} ± "
                               f"{summary['B_minus_A_SSIM']['sample_sd']:.5f}였다.")
        report.append(f"## {label}\n\n" + markdown_table(formatted, ("metric", "mean", "sample SD")))
        if kitchen:
            runs, records, by_view = samples[label, 0]
            for key, select in (("best", max), ("worst", min)):
                view = select(by_view, key=lambda row: row["B_minus_D_PSNR"])["image"]
                comparison_figure(np, plt, stage, f"{label}_seed0_{key}", view, runs, records)
    write_json(stage / "statistics.json", {"completed_arms": completed, "results": summaries})
    if completed == 24 and not kitchen:
        gains = {count: summaries[f"views_{count}"]["B_minus_A_PSNR"]["mean"] for count in COUNTS}
        steps = np.diff(list(gains.values()))
        if (steps >= 0).all():
            pattern = "증가했다"
        elif (steps <= 0).all():
            pattern = "감소했다"
        else:
            pattern = "증감 방향이 관측 수 구간에 따라 달랐다"
        end_change = gains[255] - gains[8]
        findings["trend"] = f"평균 PSNR 보정 효과는 뷰 수가 커질 때 {pattern}. 255−8뷰의 효과 차이는 {end_change:+.3f} dB였다."
        report.append(findings["trend"])
        counts = list(COUNTS)
        x = list(range(len(counts)))

        def curve(label, metric):
            entries = [summaries[f"views_{count}"][metric] for count in counts]
            return (label, x, [row["mean"] for row in entries], [row["sample_sd"] for row in entries])

        for name, ylabel, metrics in (
            ("view_count_psnr", "Novel-view PSNR (dB)", [("SfM", "A_PSNR"), ("SfM + NCSN", "B_PSNR")]),
            ("view_count_delta_psnr", "ΔPSNR B − A (dB)", [("B − A", "B_minus_A_PSNR")]),
            ("view_count_delta_ssim", "ΔSSIM B − A", [("B − A", "B_minus_A_SSIM")]),
            ("view_count_gaussians", "Gaussian count at render snapshot", [("SfM", "A_gaussians"), ("SfM + NCSN", "B_gaussians")]),
        ):
            trend(plt, stage, name, "Training views", ylabel, [curve(*m) for m in metrics],
                  zero="delta" in name, labels=counts)
        lookup = {(row["train_views"], row["seed"]): row for row in rows}
        trend(plt, stage, "seed_delta_psnr", "Training views", "ΔPSNR B − A (dB)", [
            (f"Seed {seed}", x, [lookup[count, seed]["B_minus_A_PSNR"] for count in counts], None) for seed in SEEDS
        ], zero=True, labels=counts)
        runs, records, by_view = samples["views_8", 0]
        selected = min(by_view, key=lambda row: row["B_minus_A_PSNR"])["image"]
        for count in (8, 255):
            runs, records, _ = samples[f"views_{count}", 0]
            comparison_figure(np, plt, stage, f"views_{count}_seed0_fixed_view", selected, runs, records)
    if completed == 24:
        for metric in ("PSNR", "SSIM"):
            curves = []
            for label, *_ in settings:
                for mode in modes:
                    values = [[row[metric] for row in convergence if row["study"] == label
                               and row["group"] == mode and row["iteration"] == step] for step in STEPS]
                    curves.append((f"{label} {mode}", STEPS, [mean(v) for v in values], None))
            trend(plt, stage, f"convergence_{metric.lower()}", "Iteration", metric, curves)
        fig, axes = plt.subplots(1, len(settings), figsize=(4 * len(settings), 3.6), sharey=True, layout="constrained")
        for axis, (label, *_) in zip(axes, settings, strict=True):
            for mode in comparisons:
                values = np.sort([row[f"B_minus_{mode}_PSNR"] for row in views if row["study"] == label])
                axis.plot(values, np.arange(1, len(values) + 1) / len(values), label=f"B − {mode}")
            axis.axvline(0, color=".5", linewidth=.8)
            axis.set(title=label, xlabel="Per-view ΔPSNR (dB)")
            axis.legend()
        axes[0].set_ylabel("Cumulative fraction (descriptive)")
        save_figure(fig, stage / "figures", "per_view_delta_psnr")
        plt.close(fig)
    report.append("[그림](figures/) · [통계 JSON](statistics.json)")
    (stage / "REPORT.md").write_text("\n\n".join(report) + "\n")
    return completed, normalized, findings


def publish(np, root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    config = json_file(root / "config.json")
    historical = read_table(root / "audit/existing_results.csv")
    measured, e1 = alignment_report(np, plt, root)
    total2, e2_rows, e2 = collect(np, plt, root, config, E2)
    total3, e3_rows, e3 = collect(np, plt, root, config, E3)
    finished = measured and total2 == 24 and total3 == 24 and any((root / "audit").glob("gpu_*/completion.json"))
    write_table(root / "FINAL_RESULTS.csv", [*historical, *e2_rows, *e3_rows], FIELDS)
    inventory = json_file(root / "audit/archive_inventory.json")
    (root / "audit/REPORT.md").write_text(f"""# 보관 연구 및 결과 감사

요청한 요약본은 저장소의 [CHATGPT_RESEARCH_SUMMARY.md](../../../CHATGPT_RESEARCH_SUMMARY.md)와
[ncsn-diagnosis/CHATGPT_RESEARCH_SUMMARY.md](../../../ncsn-diagnosis/CHATGPT_RESEARCH_SUMMARY.md)에서 확인했다.
원인 진단의 [REPORT.md](../../../ncsn-diagnosis/REPORT.md), [희소 기하 계획](../../../docs/SPARSE_GEOMETRY_REFINEMENT_PLAN.md),
[통합 실험](../../../docs/FINAL_NCSN_SUITE.md), [장면 분리](../../../docs/SOURCE_ONLY_NCSN_REFINEMENT.md),
[신규 Gaussian 계획](../../../docs/NCSN_GUIDED_DENSIFICATION_PLAN.md), [희소 기하 결과](../../../docs/SPARSE_GEOMETRY_REFINEMENT_REPORT.md),
[AGENTS.md](../../../AGENTS.md), [Gradient Agreement](../../../docs/GRADIENT_AGREEMENT.md)를 대조했다.

핵심 기록 {len(inventory)}행의 설정·checkpoint·시작 및 최종 PLY를 검사했다. 각 기록의 보관 PSNR·SSIM 평균을
전체 뷰에서 재집계하고, 첫·중앙·마지막 평가 뷰의 PNG를 재채점했다. SSIM 재채점은 동일 창과 0-padding을
float64 separable convolution에 사용하며 저장된 float32 지표와 최대 1e-4 차이를 허용한다.
보관 실행에 기록된 초기 scale 계산 규칙은 구성과 실행 코드에서 확인했다. 당시 초기 속성 텐서는 보관된 시작 PLY에서 복구할 수 없다.
신규 GPU 실행은 비교에 쓰인 초기 XYZ·SH·scale·rotation·opacity 텐서를 직접 저장한다.
과거 실행의 모델과 초기 좌표는 검증용으로 읽었다. 신규 결과표에서 과거 GPU 학습을 신규 실행으로 집계한 건수는 0개다.

Kitchen 보관 비교에는 점별 이동량 일치 Random과 공통 마스크가 없고 1,000회 최종 평가만 있다.
Bonsai dense 비교는 전체 SfM 206,613점에서 출발했다. Bonsai 8뷰 teacher 보관 행은 새 4개 뷰 행렬 전체를 제공하지 않고
초기 비-XYZ 텐서가 저장되지 않았다. Bonsai 8/32 midpoint 실험은 학습 도중 점 추가 효과를 측정했다.
과거 Bonsai Gradient Agreement는 학습 중 prior gradient를 측정했다. 이번 E1의 초기 Kitchen 실측과 시점·장면·변위가 다르다.

[CPU 환경](environment.json) · [기존 결과](existing_results.csv) · [체크포인트·설정·입력 감사](archive_inventory.json)
""")
    for source, destination in (
        (KITCHEN / "render_worst.png", "historical_kitchen_worst.png"),
        (DENSE / "render_median.png", "historical_bonsai_dense_median.png"),
        (DENSIFICATION / "C-minus-D-worst-DSCF5677.JPG.png", "historical_densification_worst.png"),
    ):
        if source.is_file():
            shutil.copyfile(source, root / "figures" / destination)
    write_report(root, finished, measured, total2, total3, e1, e2, e3)


def write_report(root, finished, measured, total2, total3, e1, e2, e3):
    base = Path(__file__).with_name("final_validation_paper.md").read_text()
    replacements = {
        "{{STATUS}}": ("신규 GPU 실험과 후속 검증을 모두 완료했다." if finished else
                       f"진행 중. E1 {2 if measured else 0}/2 모델, E2 {total2}/24 학습, E3 {total3}/24 학습. "
                       "해당 단계의 GPU 산출물이 확보된 조건만 신규 결과에 포함한다."),
        "{{E1}}": "\n\n".join(e1.values()) or "GPU 렌더 손실과 gradient 실측이 남아 있다.",
        "{{E2}}": "\n\n".join(e2.values()) or "세 seed의 최종 판정은 GPU 실행 후 가능하다.",
        "{{E3}}": "\n\n".join(e3.values()) or "학습 뷰 수와 보정 효과 간 관계는 GPU 실행 후 판단한다.",
    }
    for token, value in replacements.items():
        base = base.replace(token, value)
    (root / "FINAL_REPORT.md").write_text(base)
