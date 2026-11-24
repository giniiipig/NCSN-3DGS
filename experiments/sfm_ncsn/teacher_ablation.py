"""Audit the archived Bonsai pilot and compare score sampling with direct teacher geometry."""

import argparse
from contextlib import redirect_stderr, redirect_stdout
from functools import partial
import json
from pathlib import Path
import shlex
import sys
from tempfile import mkdtemp
from time import perf_counter
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parent))

from run import (
    A, B, C, ITERATIONS, LABEL, METRICS, ROOT, SOURCE, SOURCE_FILES, STEPS,
    configure_local_dependencies, distribution, load_cameras, optimization_options, plot_geometry,
    prepare_modes, read_cloud, read_config, report_seed, save_initialization, sha256, summarize,
    summarize_seeds, train_mode, verified_inputs, write_csv, write_json,
)

ARCHIVE = ROOT / "runs/bonsai-sfm-ncsn-p4zjul6p"
D, E = "D-teacher-nearest", "E-teacher-local-mean"
MODES = (A, B, C, D, E)
LABELS = {mode: LABEL[mode] for mode in (A, B, C)} | {D: "Teacher nearest (D)", E: "Teacher mean (E)"}
PAIRS = ((B, A), (C, A), (D, A), (E, A), (B, C), (B, D), (B, E))
K = 8
MAX_ALPHA = 0.95
REPORTED = {A: (14.624, .45369), B: (15.545, .47522), C: (14.298, .45240)}


def audit_archive(np, inputs, optimization):
    """Read and verify the existing inputs, training invocations and final PNG-based scores."""
    from PIL import Image

    original, rgb, _, train, test, _, _, provenance, _ = inputs
    config = read_config(ARCHIVE)
    for key, expected in {
        "training_views": train, "held_out_views": test, "iterations": ITERATIONS,
        "seed_order": [0], "resolution": [780, 520], "optimization": optimization,
        "evaluation_iterations": list(STEPS), "initial_gaussians_each": len(original),
    }.items():
        if config[key] != expected:
            raise ValueError(f"Archive differs in {key}")
    for key in ("teacher_sha256", "score_checkpoint_sha256", "image_sha256", "full_scene_pose_sha256"):
        if config["provenance"][key] != provenance[key]:
            raise ValueError(f"Archive input mismatch: {key}")
    changes = {}
    for path in (SOURCE / "train.py", SOURCE / "render.py", SOURCE / "scene/gaussian_model.py"):
        relative = str(path.relative_to(ROOT))
        if sha256(path) != config["code_sha256"][relative]:
            raise ValueError(f"Upstream source differs from pilot: {relative}")
        changes[relative] = sha256(path)

    log = (ARCHIVE / "run.log").read_text().splitlines()
    train_cmds = [shlex.split(line.removeprefix("Upstream: ")) for line in log
                  if line.startswith("Upstream: ") and "/train.py " in line]
    reference_sparse = (ROOT / provenance["original_ply"]).parent
    verified = {}
    for mode in (A, B, C):
        arm = ARCHIVE / "seed-0" / mode
        model = arm / "model"
        scene = arm / "scene"
        arm_config = read_config(arm)
        sparse = scene / "sparse/0"
        for name in SOURCE_FILES:
            if sha256(sparse / name) != sha256(reference_sparse / name):
                raise ValueError(f"Archived {mode} pose or split differs: {name}")
        for name in train + test:
            if sha256(scene / "images_4" / name) != provenance["image_sha256"][name]:
                raise ValueError(f"Archived {mode} scene RGB differs: {name}")
        point_sha = sha256(sparse / "points3D.ply")
        if point_sha != arm_config["initial_ply_sha256"] or point_sha != sha256(model / "input.ply"):
            raise ValueError(f"Archived {mode} input PLY differs from preparation or training copy")
        xyz, colors = read_cloud(np, sparse / "points3D.ply")
        np.testing.assert_array_equal(colors, rgb)
        with np.load(arm / "sampler.npz") as data:
            np.testing.assert_array_equal(data["original_xyz"], original)
            np.testing.assert_array_equal(data["rgb"], rgb)
            np.testing.assert_array_equal(data["final_xyz"], xyz)
            strength = arm_config["initialization"]["lambda"]
            if strength != (0 if mode == A else .25):
                raise ValueError(f"Wrong archive interpolation for {mode}")
            np.testing.assert_array_equal(xyz, original + strength * (data["endpoint_xyz"] - original))
            if mode in (B, C) and arm_config["initialization"]["paired_diffusion_seed"] != 1:
                raise ValueError("Unexpected archive diffusion seed")
        expected_args = ["-s", str(scene), "-m", str(model), "-i", "images_4", "--eval", "-r", "1",
                         "--data_device", "cpu", "--disable_viewer", "--seed", "0", "--iterations", str(ITERATIONS),
                         "--test_iterations", "-1", "--save_iterations", *map(str, STEPS),
                         "--checkpoint_iterations", str(ITERATIONS)]
        if sum(command[1:] == expected_args for command in train_cmds) != 1:
            raise ValueError(f"Archived training command differs for {mode}")

        recorded = json.loads((model / "results.json").read_text())
        recomputed = summarize(model, np, iterations=ITERATIONS, held_out_count=len(test))
        gt_folder = model / "test" / f"ours_{ITERATIONS}" / "gt"
        for filename, name in zip(sorted(recorded["per_view"]), test, strict=True):
            saved = recorded["per_view"][filename]
            if saved["input_view"] != name:
                raise ValueError(f"Archived {mode} view mapping differs: {name}")
            with Image.open(gt_folder / filename) as gt, Image.open(scene / "images_4" / name) as source:
                if gt.size != (780, 520):
                    raise ValueError("Archived GT resolution differs")
                np.testing.assert_array_equal(np.asarray(gt.convert("RGB")), np.asarray(source.convert("RGB")))
            np.testing.assert_allclose([saved[k] for k in METRICS],
                                       [recomputed["per_view"][filename][k] for k in METRICS], atol=1e-6, rtol=0)
        for key, expected, digits in zip(METRICS, REPORTED[mode], (3, 5)):
            np.testing.assert_allclose(recorded[key], recomputed[key], atol=1e-6, rtol=0)
            if round(recorded[key], digits) != expected:
                raise ValueError(f"Reported value mismatch: {mode} {key}")
        if recorded["final_gaussians"] != recomputed["final_gaussians"]:
            raise ValueError(f"Final Gaussian count differs for {mode}")
        verified[mode] = {key: recomputed[key] for key in (*METRICS, "final_gaussians")}
        verified[mode]["initial_ply_sha256"] = point_sha
        print(f"Archive {mode}: all {len(test)} final PNG pairs and training inputs verified", flush=True)
    return {"archive": str(ARCHIVE.relative_to(ROOT)), "status": "verified",
            "evaluation": "Recomputed final PSNR and SSIM for all 37 PNG pairs per arm; GT pixels equal split RGB",
            "training": "Compared actual train.py commands, upstream hashes and default optimizer options",
            "training_script_sha256": changes, "modes": verified}


def nearest_rows(np, original, teacher, squared_norm, k):
    # Bound memory while evaluating exact squared Euclidean distances.
    neighbors = []
    for offset in range(0, len(original), 32):
        query = original[offset:offset + 32]
        distances = query @ teacher.T
        distances *= -2
        distances += squared_norm
        if k == 1:
            rows = np.argmin(distances, axis=1)[:, None]
        else:
            rows = np.argpartition(distances, k - 1, axis=1)[:, :k].copy()
        neighbors.append(rows)
    return np.concatenate(neighbors)


def prepare_teacher(np, inputs):
    from plyfile import PlyData
    from threadpoolctl import threadpool_limits

    start = perf_counter()
    original, _, _, _, _, _, _, provenance, _ = inputs
    vertices = PlyData.read(ROOT / provenance["teacher"], mmap=False)["vertex"].data
    teacher = np.column_stack([vertices[axis] for axis in "xyz"])
    valid_ids = np.flatnonzero(np.isfinite(teacher).all(axis=1))
    centers = teacher[valid_ids].astype(np.float64)
    squared_norm = np.einsum("ij,ij->i", centers, centers)
    shared_seconds = perf_counter() - start
    with threadpool_limits(limits=1, user_api="blas"):
        start = perf_counter()
        nearest_ids = valid_ids[nearest_rows(np, original, centers, squared_norm, 1)]
        nearest = teacher[nearest_ids[:, 0]]
        nearest_seconds = perf_counter() - start
        start = perf_counter()
        local_ids = valid_ids[nearest_rows(np, original, centers, squared_norm, K)]
        local_mean = teacher[local_ids].mean(axis=1, dtype=np.float64)
        local_seconds = perf_counter() - start
    targets = {D: (nearest, nearest_ids, nearest_seconds), E: (local_mean, local_ids, local_seconds)}
    return targets, {"valid_teacher_points": len(valid_ids), "teacher_read_and_index_seconds": shared_seconds}


def match_displacement(np, original, target, distance):
    """Match B's per-row radius along teacher direction, with a strict interpolation cap."""
    direction = target.astype(np.float64) - original
    length = np.linalg.norm(direction, axis=1)
    alpha = np.divide(distance, length, out=np.zeros_like(length), where=length > 0)
    alpha = np.minimum(alpha, MAX_ALPHA)
    xyz = (original + alpha[:, None] * direction).astype(original.dtype)
    achieved = np.linalg.norm(xyz - original, axis=1)
    np.testing.assert_array_equal(xyz[distance == 0], original[distance == 0])
    np.testing.assert_array_less(achieved, distance + 2e-5)
    return xyz, alpha, achieved


def prepare_seed(np, torch, run, seed, inputs, camera_data, read_scene, targets, index):
    prepare_modes(np, torch, run, seed, (A, B, C), inputs, camera_data, read_scene)
    seed_dir = run / f"seed-{seed}"
    original, _, _, _, _, _, _, provenance, _ = inputs
    with np.load(seed_dir / B / "sampler.npz") as b:
        radius = b["displacement_world"]
    for mode, (target, ids, search_seconds) in targets.items():
        start = perf_counter()
        xyz, alpha, achieved = match_displacement(np, original, target, radius)
        interpolation = perf_counter() - start
        init = {
            "target_k": ids.shape[1], "maximum_interpolation": MAX_ALPHA,
            "teacher_read_and_index_seconds": index["teacher_read_and_index_seconds"],
            "teacher_neighbor_search_seconds": search_seconds, "interpolation_seconds": interpolation,
            "sampling_seconds": index["teacher_read_and_index_seconds"] + search_seconds + interpolation,
            "num_capped_rows": int((alpha == MAX_ALPHA).sum()),
            "num_rows_with_unmatched_distance_gt_1e_minus_5": int((np.abs(achieved - radius) > 1e-5).sum()),
            "absolute_distance_matching_error_world": distribution(np, np.abs(radius - achieved)),
        }
        dependencies = {
            "pose": provenance["pose_protocol"], "point_rgb": provenance["point_and_rgb_protocol"],
            "teacher_reference": provenance["teacher"], "teacher_training_view_count": 255,
            "teacher_additional_training_rgb_count": 247, "teacher_evaluation_rgb_overlap": 0,
            "score": "No score direction; the corresponding B run supplies a per-row displacement budget",
        }
        save_initialization(np, seed_dir / mode, mode, LABELS[mode], seed, inputs, camera_data, read_scene,
                            xyz, target, np.empty((0, len(original)), dtype=bool), init, dependencies,
                            extra_arrays={"teacher_ply_row_indices": ids, "interpolation_alpha": alpha,
                                          "reference_displacement_world": radius})
    return {mode: read_config(seed_dir / mode) for mode in MODES}


def export_view_images(np, seed_dir, reports, panels):
    from PIL import Image

    for tag, view in panels.items():
        case = seed_dir / "qualitative" / tag
        case.mkdir(parents=True)
        filename = next(name for name, row in reports[A]["per_view"].items() if row["input_view"] == view)
        root = seed_dir / A / "model" / "test" / f"ours_{ITERATIONS}"
        with Image.open(root / "gt" / filename) as gt:
            gt.save(case / "GT.png")
            target = np.asarray(gt.convert("RGB"), dtype=np.int16)
        for mode in MODES:
            root = seed_dir / mode / "model" / "test" / f"ours_{ITERATIONS}"
            with Image.open(root / "renders" / filename) as render:
                render.save(case / f"{mode}.png")
                error = np.abs(np.asarray(render.convert("RGB"), dtype=np.int16) - target)
            Image.fromarray(np.rint(error.mean(axis=2)).astype(np.uint8)).save(case / f"{mode}-absolute-error.png")
        write_json(case / "view.json", {"input_view": view, "iteration": ITERATIONS,
                                       "error": "Mean absolute RGB error in 8-bit intensity units"})


def seed_outputs(np, plt, seed_dir, reports, configs):
    output = report_seed(np, plt, seed_dir, reports, labels=LABELS, panel_modes=MODES,
                         pairs=PAIRS, representative=True)
    output["initializations"] = configs
    export_view_images(np, seed_dir, reports, output["render_panels"])
    rows = []
    for mode in MODES:
        result = reports[mode]
        timing = result["timing"]
        rows.append({
            "arm": mode, "PSNR": result["PSNR"], "SSIM": result["SSIM"],
            "final_gaussians": result["final_gaussians"],
            "mean_displacement_world": configs[mode]["geometry"]["distance_world"]["mean"],
            "p90_displacement_world": configs[mode]["geometry"]["distance_world"]["p90"],
            "training_wall_seconds": timing["3dgs_training_wall_seconds"],
            "correction_seconds": timing["inference_or_score_off_seconds"],
            "correction_seconds_plus_B_budget": timing["inference_or_score_off_seconds"] + (
                reports[B]["timing"]["inference_or_score_off_seconds"] if mode in (D, E) else 0.),
        })
    write_csv(seed_dir / "ablation_metrics.csv", rows)
    output["measurement_rows"] = rows
    write_json(seed_dir / "comparison.json", output)
    return output


def aggregate_outputs(np, comparisons):
    aggregate = summarize_seeds(np, comparisons)
    for mode in MODES:
        rows = [next(row for row in result["measurement_rows"] if row["arm"] == mode)
                for result in comparisons.values()]
        for key in ("mean_displacement_world", "p90_displacement_world", "training_wall_seconds",
                    "correction_seconds", "correction_seconds_plus_B_budget"):
            values = [row[key] for row in rows]
            aggregate.append({"arm": mode, "metric": key, "seeds": len(values), "mean": float(np.mean(values)),
                              "sample_sd": float(np.std(values, ddof=1)) if len(values) > 1 else None})
    return aggregate


def write_report(run, audit, prepared, comparisons, aggregate, costs):
    lines = [
        "# Bonsai SfM + NCSN Teacher Ablation", "", "## 확인된 결과", "",
        "보관 seed 0에서 A/B/C의 PSNR·SSIM을 37뷰 PNG로 재계산했다. "
        "동일한 카메라 파일, GT 픽셀, SfM 831개 시작 XYZ, RGB 및 학습 명령을 확인했다.", "",
        "| 보관 GPU seed 0 | PSNR (dB) | SSIM |", "| --- | ---: | ---: |",
    ]
    for mode, result in audit["modes"].items():
        lines.append(f"| {LABELS[mode]} | {result['PSNR']:.3f} | {result['SSIM']:.5f} |")
    lines += ["", "[보관 실행 감사](archive_audit.json)", "", "### 초기 위치", "",
              "| Seed | 군 | 평균 이동 | P90 이동 | B와 이동량 불일치 행 |",
              "| ---: | --- | ---: | ---: | ---: |"]
    for seed, configs in prepared.items():
        for mode, config in configs.items():
            distance = config["geometry"]["distance_world"]
            unmatched = config["initialization"].get("num_rows_with_unmatched_distance_gt_1e_minus_5", "—")
            lines.append(f"| {seed} | {LABELS[mode]} | {distance['mean']:.4f} | {distance['p90']:.4f} | {unmatched} |")
    if comparisons:
        lines += ["", "### 새 GPU 실행", "", "| Seed | 군 | PSNR (dB) | SSIM | 최종 Gaussian | 학습 초 | 보정 초 |",
                  "| ---: | --- | ---: | ---: | ---: | ---: | ---: |"]
        for seed, result in comparisons.items():
            for row in result["measurement_rows"]:
                lines.append(f"| {seed} | {LABELS[row['arm']]} | {row['PSNR']:.3f} | {row['SSIM']:.5f} | "
                             f"{row['final_gaussians']} | {row['training_wall_seconds']:.3f} | "
                             f"{row['correction_seconds']:.4f} |")
        lines += ["", "#### 짝지은 PSNR·SSIM 차이", "",
                  "| 비교 | PSNR 평균 ± 표본 SD | SSIM 평균 ± 표본 SD | PSNR 우위 seed |",
                  "| --- | ---: | ---: | ---: |"]
        for left, right in PAIRS:
            key = f"{left}_minus_{right}"
            stats = {row["metric"]: row for row in aggregate if row["arm"] == key}
            def formatted(metric):
                row = stats[metric]
                return f"{row['mean']:+.5f} ± {row['sample_sd']:.5f}" if row["sample_sd"] is not None else f"{row['mean']:+.5f}"
            wins = sum(result["contrasts"][key]["PSNR"] > 0 for result in comparisons.values())
            lines.append(f"| {LABELS[left]} − {LABELS[right]} | {formatted('PSNR')} | "
                         f"{formatted('SSIM')} | {wins}/{len(comparisons)} |")
        lines += [""]
        for seed, result in comparisons.items():
            count = result["views_improved_B_vs_A_PSNR"]
            best, worst = result["extreme_B_minus_A_views"]
            lines.append(f"- Seed {seed} · B가 A를 앞선 뷰는 {count}/37개다. "
                         f"최대 개선은 {best['view']} ({best['delta_psnr']:+.3f} dB), "
                         f"최소 변화는 {worst['view']} ({worst['delta_psnr']:+.3f} dB)다. "
                         f"[뷰별 점수](seed-{seed}/per_view.csv) · [대표 뷰](seed-{seed}/render_representative.pdf)")
        lines += ["", "[Seed 평균과 표본 표준편차](seed_statistics.csv)"]
    else:
        lines += ["", "새 A~E 렌더링은 미실행이다. D·E 대비 렌더 품질 및 seed 간 일관성은 GPU 결과가 필요하다."]
    lines += [
        "", "## 해석 범위와 비용", "",
        "모든 군은 전체 Bonsai COLMAP 포즈를 공유한다. Teacher는 같은 장면의 255뷰로 "
        "학습했으며 8개 입력 외 RGB 247장을 사용했다. 평가 RGB와의 중복은 0장이다. "
        "B는 teacher 중심의 4,096점 부분집합으로 학습한 score를 사용한다. "
        "D/E는 전체 유한 teacher 중심으로 방향을 정하고, B의 행별 이동량을 예산으로 사용한다. "
        "따라서 D/E의 보정 시간에는 직접 검색과 보간을 기록하고, 별도 열에서 B 예산 생성 비용을 더한다.",
        f"같은 teacher PLY 로드·인덱스 구축 비용은 {costs['teacher_read_and_index_seconds']:.4f}초였다. "
        "각 군을 독립 실행한다고 가정해 검색 타이머에 이 공통 비용을 포함했다. "
        "기존 teacher 3DGS 학습과 두 NCSN 모델의 합산 학습 시간은 각각 "
        f"{costs['historical_reference_seconds']['teacher_3dgs_training_wall_seconds']:.2f}초와 "
        f"{costs['historical_reference_seconds']['ncsn_training_both_models_wall_seconds']:.2f}초다. "
        "좌표 전용 fit 및 전체 포즈 생성 시간은 미측정이다.",
        "실제 3D 표면 오차와 새 장면 일반화는 평가하지 않았다. 보간 상한 때문에 "
        "일부 D/E 행의 실제 이동은 B보다 짧다. 비교는 teacher 방향과 거리 통제를 함께 고려해야 한다.",
    ]
    (run / "REPORT.md").write_text("\n".join(lines) + "\n")


def execute(args, run):
    np = configure_local_dependencies()
    import torch
    from scene.dataset_readers import readColmapSceneInfo

    torch.set_num_threads(1)
    read_scene = partial(readColmapSceneInfo, llffhold=0)
    inputs = verified_inputs(np, read_scene)
    optimization, density = optimization_options(ITERATIONS)
    audit = audit_archive(np, inputs, optimization)
    write_json(run / "archive_audit.json", audit)
    print("Archived seed 0 verified", flush=True)
    targets, index = prepare_teacher(np, inputs)
    _, _, _, train, test, _, _, provenance, historical = inputs
    costs = {**index, "historical_reference_seconds": historical}
    cuda = torch.cuda.is_available()
    write_json(run / "config.json", {
        "seed_order": args.seeds, "modes": MODES, "training_views": train, "held_out_views": test,
        "resolution": [780, 520], "iterations": ITERATIONS, "evaluation_iterations": STEPS,
        "optimization": optimization, "densification_iterations": density, "initial_gaussians": 831,
        "sampler": read_config(ARCHIVE)["sampler"], "ncsn_and_score_off_lambda": 0.25,
        "teacher_local_mean_k": K, "max_interpolation": MAX_ALPHA,
        "interpolation": "alpha=min(0.95, B_row_displacement/target_distance); zero if target_distance is zero",
        "provenance": provenance, "costs": costs,
        "archive": str(ARCHIVE.relative_to(ROOT)), "cuda_available": cuda,
        "gpu": torch.cuda.get_device_name() if cuda else None,
        "torch": torch.__version__, "numpy": np.__version__,
        "command": shlex.join([sys.executable, "-I", "-B", "-u", *sys.argv]),
        "code_sha256": {path.name: sha256(path) for path in
                        (Path(__file__), Path(__file__).with_name("run.py"), SOURCE / "train.py", SOURCE / "render.py")},
    })
    if not args.prepare_only and not cuda:
        raise RuntimeError("CUDA unavailable; A–E training did not start")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    camera_data = load_cameras(train)
    prepared, comparisons = {}, {}
    for seed in args.seeds:
        seed_dir = run / f"seed-{seed}"
        configs = prepare_seed(np, torch, run, seed, inputs, camera_data, read_scene, targets, index)
        prepared[str(seed)] = configs
        if seed == 0:
            for mode in (A, B, C):
                original = ARCHIVE / "seed-0" / mode / "sampler.npz"
                with np.load(original) as archived, np.load(seed_dir / mode / "sampler.npz") as current:
                    for name in ("original_xyz", "final_xyz", "rgb", "accepted"):
                        np.testing.assert_array_equal(archived[name], current[name])
        plot_geometry(np, plt, seed_dir, LABELS)
        if not args.prepare_only:
            reports = {}
            for mode in MODES:
                reports[mode] = train_mode(np, torch, seed_dir, mode, seed, test, read_scene, historical, None)
                result = reports[mode]
                print(f"Seed {seed} {mode}: {result['PSNR']:.5f} dB / {result['SSIM']:.5f} SSIM", flush=True)
            comparisons[str(seed)] = seed_outputs(np, plt, seed_dir, reports, configs)
        # Persist a complete report after each seed, even if the next GPU seed fails.
        aggregate = aggregate_outputs(np, comparisons) if comparisons else []
        write_json(run / "results.json", {
            "status": "completed" if len(prepared) == len(args.seeds) and not args.prepare_only else
                      "initializations_prepared" if args.prepare_only else "in_progress",
            "prepared": prepared, "comparisons": comparisons, "seed_aggregate": aggregate,
            "costs": costs, "provenance": provenance,
        })
        write_report(run, audit, prepared, comparisons, aggregate, costs)
        if comparisons:
            staged = run / "seed_statistics.tmp.csv"
            write_csv(staged, aggregate)
            staged.replace(run / "seed_statistics.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, choices=(0, 1, 2), default=[0, 1, 2])
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if args.seeds != sorted(set(args.seeds)):
        parser.error("Specify unique seeds in ascending order")
    run = Path(mkdtemp(dir=ROOT / "runs", prefix="bonsai-teacher-ablation-"))
    print(f"Run: {run}", flush=True)
    with (run / "run.log").open("x", buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
        try:
            execute(args, run)
        except Exception as error:
            traceback.print_exc()
            write_json(run / "failure.json", {"error": str(error)})
            failure = str(error)
        else:
            failure = None
    if failure is not None:
        raise SystemExit(f"{failure}. See {run / 'run.log'}")
    print(f"Report: {run / 'REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()
