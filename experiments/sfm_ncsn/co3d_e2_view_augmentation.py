"""Train E from scratch with the same objective and additional camera subsets."""
from argparse import ArgumentParser
from contextlib import ExitStack
from os.path import relpath
from pathlib import Path
from statistics import mean
from tempfile import mkdtemp

import cv2
import numpy as np

import co3d_e2_eval as ev
from co3d_e2_final_e_gate import model as load_model
import co3d_e2_score_domain as domain
from co3d_e2_data import ROOT, archive_metadata, capture_observation, checked, encode_input, frame_from_arrays, read, target_pool
from co3d_toybus import open_parts
from final_validation import file_record, write_json

base, torch = domain.base, domain.torch
ARCHIVE = base.OUT / "manifest.json"
ARMS = ("fixed_views", "augmented_views")


def view_sets(entry):
    names = sorted(set(entry["views24"]))
    if len(names) != 24 or not set(entry["views"]) <= set(names):
        raise ValueError(f"Invalid archived source views: {entry['object']}")
    return {
        "spread": [names[i] for i in (0, 4, 9, 14, 19, 23)],
        "middle": names[9:15],
    }


def prepare(out, smoke):
    source = read(ARCHIVE)
    train = [row for row in source["objects"] if row["split"] == "train"]
    if len(train) != 95:
        raise ValueError("Expected the fixed 95 training objects")
    if (out / "prepared.json").exists():
        saved = read(out / "prepared.json")
        if saved["smoke"] != smoke or saved["source"] != file_record(ARCHIVE):
            raise ValueError("Prepared data uses different inputs")
        return saved
    train = train[:2] if smoke else train
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    with ExitStack() as stack:
        parts = open_parts(stack)
        frames = archive_metadata(parts, {entry["object"] for entry in train})
        for entry in train:
            name = entry["object"]
            with (np.load(checked(entry["observation"])) as original,
                  np.load(checked(entry["target"])) as reference):
                surface = frame_from_arrays(original).world(reference["sfm24"])
            for kind, views in view_sets(entry).items():
                label = f"{name}__{kind}"
                path, receipt = out / f"{label}.npz", out / f"{label}.json"
                if receipt.is_file():
                    row = read(receipt)
                    if row["object"] != name or row["views"] != views or row["kind"] != kind:
                        raise ValueError(f"Incompatible augmentation receipt: {receipt}")
                    if row["status"] == "ok":
                        checked(row["file"])
                else:
                    row = dict(object=name, kind=kind, views=views, status="ok")
                    try:
                        scene = capture_observation(parts, frames[name], views)
                    except ValueError as exc:
                        if not str(exc).startswith(("foreground SfM has", "Too few foreground triangulations",
                                                   "Too little visible foreground")):
                            raise
                        row.update(status="original_fallback", reason=str(exc))
                    else:
                        frame = frame_from_arrays(scene)
                        pool = target_pool(frame.canonical(surface), scene["xyz"])
                        if len(pool):
                            with path.with_suffix(".tmp").open("wb") as stream:
                                np.savez_compressed(stream, target=pool, **scene)
                            path.with_suffix(".tmp").replace(path)
                            row.update(file=file_record(path), sfm_points=len(scene["xyz"]), deficit_points=len(pool))
                        else:
                            row.update(status="original_fallback", reason="Empty input-specific deficit pool")
                    write_json(receipt, row)
                rows.append(row)
                print(f"{label}: {row['status']} ({row.get('sfm_points', 0)} SfM points)", flush=True)
    result = dict(source=file_record(ARCHIVE), smoke=smoke, records=rows)
    write_json(out / "prepared.json", result)
    return result


def augmented_dataset(original, paths, prepared):
    baseline = {name: (name, condition, pool) for name, condition, pool in original}
    originals = {row["object"]: row for row in read(ARCHIVE)["objects"] if row["split"] == "train"}
    by_name = {}
    for name, seed, level in paths:
        by_name.setdefault(name, []).append((seed, level))
    dataset = list(original)
    extra_paths = dict(paths)
    for row in prepared["records"]:
        name = row["object"]
        if row["status"] == "original_fallback":
            # Keep the object weighting identical when one subset has too little support.
            dataset.append(baseline[name])
            continue
        label = f"{name}__{row['kind']}"
        with (np.load(checked(row["file"])) as scene,
              np.load(checked(originals[name]["observation"])) as known):
            np.testing.assert_array_equal(scene["views"], row["views"])
            before, after = frame_from_arrays(known), frame_from_arrays(scene)
            dataset.append((label, encode_input(scene), scene["target"]))
        for seed, level in by_name[name]:
            coords = paths[name, seed, level].numpy()
            converted = after.canonical(before.world(coords)).astype(np.float32)
            np.testing.assert_allclose(before.canonical(after.world(converted)), coords, atol=2e-5, rtol=0)
            extra_paths[label, seed, level] = torch.from_numpy(converted)
    return dataset, extra_paths


@torch.inference_mode()
def evaluate(out, checkpoints):
    entries = [row for row in read(ARCHIVE)["objects"] if row["split"] == "validation"]
    models = {arm: load_model(checked(checkpoints[arm]), conditional=True,
                              state_key="model", expected_arm="E", device=domain.DEVICE) for arm in ARMS}
    results = out / "validation"
    results.mkdir(exist_ok=True)
    frozen = []
    for entry in entries:
        name = entry["object"]
        with np.load(checked(entry["observation"])) as observation:
            scene = dict(observation)
        np.testing.assert_array_equal(scene["views"], entry["views"])
        for seed in base.PROTOCOL["evaluation_seeds"]:
            selected = {}
            for arm in ARMS:
                selected[arm], _, _ = ev.propose(
                    scene, name, "anchor", seed, "conditional", {"conditional": models[arm]}, (), domain.DEVICE,
                )
            np.savez_compressed(results / f"{name}_seed{seed}.npz", **selected)
            frozen.append((entry, seed, scene["xyz"], selected))
        print(f"Frozen Validation proposals: {name}", flush=True)
    rows = []
    objects = {}
    for entry, seed, known, selected in frozen:
        name = entry["object"]
        with np.load(checked(entry["target"])) as saved:
            reference = saved["target"]
        common = min(len(selected[arm]) for arm in ARMS)
        for arm, xyz in selected.items():
            score = ev.geometry(known, reference, xyz[:common])
            row = dict(object=name, seed=seed, arm=arm, accepted=len(xyz), common_budget=common,
                       recall=score["deficit_recall"], precision=score.get("generated_precision"))
            rows.append(row)
            objects.setdefault((name, arm), []).append(row)
    summary = []
    for metric in ("recall", "precision", "accepted"):
        pairs = []
        for entry in entries:
            values = [[row[metric] for row in objects[entry["object"], arm]] for arm in ARMS]
            if all(value is not None for group in values for value in group):
                pairs.append([mean(group) for group in values])
        changes = [right-left for left, right in pairs]
        summary.append(dict(metric=metric, objects=len(pairs),
                            fixed_mean=mean(x[0] for x in pairs) if pairs else None,
                            augmented_mean=mean(x[1] for x in pairs) if pairs else None,
                            mean_delta=mean(changes) if changes else None,
                            wins=sum(change > 0 for change in changes)))
    base.csv_rows(results / "per_seed.csv", rows)
    base.csv_rows(results / "paired.csv", summary)
    write_json(results / "completion.json", dict(checkpoints=checkpoints, rows=len(rows), objects=len(entries)))
    print(f"Paired results: {results / 'paired.csv'}", flush=True)


def train(out, prepared):
    if prepared["smoke"] or len(prepared["records"]) != 190:
        raise ValueError("Complete full Train-only augmentation before training")
    if not any(row["status"] == "ok" for row in prepared["records"]):
        raise ValueError("No additional camera subset passed input checks")
    original = base.datasets(base.OUT, "train")
    validation = base.datasets(base.OUT, "validation")
    paths, radius, seeds, frozen = domain.frozen_inputs({name for name, _, _ in original})
    augmented, extra_paths = augmented_dataset(original, paths, prepared)
    if len(augmented) != 3 * len(original) or len(validation) != 10:
        raise ValueError("Unexpected train or validation split")
    inputs = dict(protocol=base.PROTOCOL, steps=base.STEPS, source=file_record(ARCHIVE),
                  runner=file_record(Path(__file__).resolve()),
                  trainer=file_record(Path(domain.__file__).resolve()),
                  frozen_paths=frozen, augmented=prepared["records"],
                  validation="fixed original six input views; locked Test excluded")
    checkpoints = {}
    for arm, data, training_paths in zip(ARMS, (original, augmented), (paths, extra_paths), strict=True):
        directory = out / arm
        directory.mkdir(exist_ok=True)
        pointer = directory / "completed.json"
        if pointer.exists():
            receipt = read(pointer)
            if receipt["inputs"] != inputs:
                raise ValueError(f"Stored configuration differs: {arm}")
            checked(receipt["checkpoint"])
            checkpoints[arm] = receipt["checkpoint"]
            continue
        attempt = Path(mkdtemp(prefix="attempt_", dir=directory))
        write_json(attempt / "config.json", dict(inputs=inputs, arm=arm, conditions=len(data)))
        domain.train(attempt, "E", data, training_paths, radius, seeds)
        checkpoints[arm] = file_record(attempt / "E" / f"step_{base.STEPS}.pth")
        write_json(pointer, dict(inputs=inputs, checkpoint=checkpoints[arm]))
    evaluation_receipt = out / "validation/completion.json"
    if not evaluation_receipt.exists() or read(evaluation_receipt)["checkpoints"] != checkpoints:
        evaluate(out, checkpoints)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("/tmp/ncsn-view-augmentation"))
    parser.add_argument("--prepare", action="store_true", help="Build Train-only camera-subset data on CPU")
    parser.add_argument("--smoke", action="store_true", help="Prepare two Train objects without training")
    args = parser.parse_args()
    cv2.setNumThreads(2)
    torch.set_num_threads(1)
    output = args.output.resolve()
    if output in (Path("/tmp"), ROOT / "runs") or not (
            output.is_relative_to(Path("/tmp")) or output.is_relative_to(ROOT / "runs")):
        parser.error("Use a dedicated output directory under /tmp or runs")
    out = ROOT / relpath(output, ROOT)
    if args.smoke and not args.prepare:
        parser.error("--smoke requires --prepare")
    if args.prepare:
        prepare(out, args.smoke)
    else:
        if not torch.cuda.is_available():
            parser.error("Run training in the GPU terminal")
        train(out, prepare(out, False))
