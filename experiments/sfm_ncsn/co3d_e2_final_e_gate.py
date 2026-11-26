"""Evaluate the frozen E endpoint with the original E3 gate on 24-view deficits."""

from argparse import ArgumentParser
import csv
from pathlib import Path
from statistics import mean
from time import perf_counter
import traceback
from zipfile import ZIP_DEFLATED, ZipFile

import co3d_e2_oracle_score as base
import co3d_e2_eval as ev
import numpy as np
import torch

OUT = base.OUT / "final_e_geometry_gate"
DOMAIN = base.OUT / "score_domain_e"
ARMS = ("random", "deficit_voxel", "unconditional", "conditional_A", "conditional_E")
LEGACY_PROPOSALS = base.DEFAULT / "evaluation_validation"


def model(path, *, conditional, state_key, expected_arm=None, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["step"] != base.STEPS or (expected_arm and state["arm"] != expected_arm):
        raise ValueError(f"Wrong endpoint: {path}")
    result = base.ConditionalPointScore(conditional=conditional).to(device)
    result.load_state_dict(state[state_key])
    return result.eval()


def baseline_inputs(manifest):
    """Reuse frozen input-only proposals, never their old reference-based scores."""
    completed = base.read(base.DEFAULT / "training/unconditional/complete.json")
    record = completed["checkpoint"]
    checkpoint = base.checked(record)
    identity = completed["identity"]
    if identity["arm"] != "unconditional" or identity["smoke"]:
        raise ValueError("Unexpected Unconditional baseline identity")
    old_manifest = base.read(base.checked(identity["data"]))
    if base.read(base.checked(identity["protocol"])) != base.PROTOCOL:
        raise ValueError("Original E2 protocol differs")
    old = {r["object"]: r for r in old_manifest["splits"]["validation"]}
    if len(old) != 10:
        raise ValueError("Unexpected original Validation size")
    for entry in manifest:
        previous = old[entry["object"]]
        if (previous["observation"] != entry["observation"] or previous["views"] != entry["views"]
                or previous["condition"] != "anchor" or previous["status"] != "ok"):
            raise ValueError("Original Validation input differs")
    frozen = base.read(LEGACY_PROPOSALS / "frozen_proposals.json")
    eval_source = Path(ev.__file__).resolve()
    compatible = (base.file_record(eval_source) in identity["model_and_pipeline"]
                  and frozen["models"]["unconditional"] == record)
    file_index = {r["path"]: r for r in frozen["files"]} if compatible else {}
    with (LEGACY_PROPOSALS / "per_seed.csv").open() as stream:
        legacy = {(r["object"], int(r["seed"]), r["arm"]): r for r in csv.DictReader(stream)}
    return checkpoint, record, file_index, legacy


def reuse(name, seed, arm, index, legacy):
    path = LEGACY_PROPOSALS / f"{name}__anchor/seed_{seed}/{arm}.npz"
    record = index.get(str(path.relative_to(base.ROOT)))
    row = legacy.get((name, seed, arm))
    if record is None or row is None or not row.get("numerical_failed_draws"):
        return None
    verified = base.checked(record)
    with np.load(verified) as data:
        points, raw = data["xyz"], data["raw"]
    audit = base.read(path.with_suffix(".json"))
    numerical = sum("failure" in draw for draw in audit["draws"])
    if len(points) != int(row["n_added"]) or numerical != int(row["numerical_failed_draws"]):
        raise ValueError(f"Cached audit differs: {path}")
    return points, raw, audit, record


def gate(rows, arm):
    rename = {"random": "random", "deficit_voxel": "voxel", "unconditional": "unconditional", arm: "conditional"}
    selected = [dict(r, arm=rename[r["arm"]]) for r in rows if r["arm"] in rename]
    if len(selected) != 120:
        raise ValueError("Incomplete gate grid")
    stats, verdict = ev.summarize(selected, "validation")
    return [dict(r, arm={v: k for k,v in rename.items()}[r["arm"]]) for r in stats], verdict


def run(out, device):
    manifest_path = base.OUT / "manifest.json"
    manifest_ref = base.file_record(manifest_path)
    manifest = base.read(manifest_path)["objects"]
    train = [e for e in manifest if e["split"] == "train"]
    val = [e for e in manifest if e["split"] == "validation"]
    if len(train) != 95 or len(val) != 10 or len({e["object"] for e in train + val}) != 105:
        raise ValueError("Fixed E2 split differs")
    e_config = base.read(DOMAIN / "config.json")
    if (base.read(DOMAIN / "completion.json")["status"] != "complete"
            or e_config["manifest"] != manifest_ref or e_config["protocol"] != base.PROTOCOL):
        raise ValueError("Final E endpoint is incomplete or its protocol differs")
    a_ref = base.read(base.OUT / "score_domain/config.json")["A"]
    a_path = base.checked(a_ref)
    a_state = torch.load(a_path, map_location="cpu", weights_only=True)
    if a_state["manifest"] != manifest_ref:
        raise ValueError("A target provenance differs")
    e_path = DOMAIN / f"E/step_{base.STEPS}.pth"
    u_path, u_ref, cached_files, legacy = baseline_inputs(val)
    refs = {"conditional_A": a_ref, "conditional_E": base.file_record(e_path), "unconditional": u_ref}
    base.write_json(out / "config.json", {
        "manifest": manifest_ref, "protocol": base.PROTOCOL, "models": refs,
        "split": "validation", "objects": [e["object"] for e in val], "arms": list(ARMS),
        "gate_primary": "conditional_E", "baseline_gate": "conditional_A",
        "reference": "24-view SfM deficit target from the fixed oracle-score manifest",
        "voxel_source": "same deficit targets from Train only",
        "proposal_filter": base.file_record(Path(ev.__file__).resolve()),
        "runner": base.file_record(Path(__file__).resolve()),
        "reuse": "original frozen Random/Unconditional proposals when compatible; all geometry rescored",
    })
    models = {
        "conditional_A": model(a_path, conditional=True, state_key="model", expected_arm="oracle_distill", device=device),
        "conditional_E": model(e_path, conditional=True, state_key="model", expected_arm="E", device=device),
    }
    surfaces = []
    for entry in train:
        with np.load(base.checked(entry["target"])) as data:
            surfaces.append(data["target"])
    pending, scenes, audits = [], {}, []
    for entry in val:
        name = entry["object"]
        folder = out / name
        folder.mkdir()
        with np.load(base.checked(entry["observation"])) as data:
            scene = dict(data)
        np.testing.assert_array_equal(scene["views"], entry["views"])
        scenes[name] = scene["xyz"]
        for seed in ev.SEEDS:
            for arm in ARMS:
                cached = reuse(name, seed, arm, cached_files, legacy) if arm in ("random","unconditional") else None
                if cached is not None:
                    points, raw, audit, source = cached
                else:
                    source = None
                    key = "voxel" if arm=="deficit_voxel" else "conditional" if arm.startswith("conditional_") else arm
                    active = {"conditional": models[arm]} if key == "conditional" else {}
                    if key == "unconditional":
                        if "unconditional" not in models:
                            models["unconditional"] = model(u_path, conditional=False, state_key="state", device=device)
                        active[key] = models[key]
                    points, raw, audit = ev.propose(scene, name, "anchor", seed, key, active, surfaces, device)
                path = folder / f"{arm}_seed{seed}.npz"
                np.savez_compressed(path, xyz=points, raw=raw)
                proposal = base.file_record(path)
                audits.append(dict(object=name, seed=seed, arm=arm, proposal=proposal, reused=source, audit=audit))
                pending.append((entry, arm, seed, proposal, audit))
        print(f"Frozen proposals: {name}", flush=True)
    base.write_json(out / "frozen_proposals.json", audits)
    targets, rows = {}, []
    for entry, arm, seed, record, audit in pending:
        name = entry["object"]
        if name not in targets:
            with np.load(base.checked(entry["target"])) as pool:
                targets[name] = pool["target"]
        with np.load(base.checked(record)) as proposal:
            pts = proposal["xyz"]
        row = dict(object=name, condition="anchor", arm=arm, seed=seed, n_added=len(pts),
                   status="ok" if len(pts)==ev.K else "shortfall",
                   numerical_failed_draws=sum("failure" in d for d in audit["draws"]))
        if len(pts) == ev.K:
            row.update(ev.geometry(scenes[name], targets[name], pts))
        rows.append(row)
    unique_stats, gate_rows, verdicts = {}, [], {}
    for arm in ("conditional_E", "conditional_A"):
        stats, verdict = gate(rows, arm)
        unique_stats.update({(r["object"],r["arm"]): r for r in stats})
        verdicts[arm] = verdict
        gate_rows.append(dict(arm=arm, passed=verdict["validation_e3_geometry_gate"],
                              failed_rows=verdict["failed_rows"]))
    contrasts = []
    for arm, verdict in verdicts.items():
        for comparison, metrics in verdict["comparisons"].items():
            for metric, row in metrics.items():
                contrasts.append(dict(arm=arm, comparison=comparison, metric=metric,
                                      **{k:v for k,v in row.items() if k!="by_object"}))
    direct = {}
    for metric in ev.METRICS:
        diffs = {}
        for entry in val:
            name = entry["object"]
            left = unique_stats.get((name, "conditional_E"), {}).get(metric)
            right = unique_stats.get((name, "conditional_A"), {}).get(metric)
            if left is not None and right is not None:
                diffs[name] = left - right
        values = sorted(diffs.values())
        comparison = dict(n=len(values), mean=mean(values) if values else None,
                          exclude_best=mean(values[:-1]) if len(values) > 1 else None,
                          positive=sum(v > 0 for v in values))
        direct[metric] = dict(comparison, by_object=diffs)
        contrasts.append(dict(arm="conditional_E", comparison="conditional_E-conditional_A",
                              metric=metric, **comparison))
    ev.csv_rows(out / "per_seed.csv", rows)
    ev.csv_rows(out / "per_object.csv", list(unique_stats.values()))
    ev.csv_rows(out / "paired.csv", contrasts)
    ev.csv_rows(out / "gate.csv", gate_rows)
    base.write_json(out / "gate.json", {"primary": "conditional_E", "results": verdicts,
                                        "paired_E_minus_A": direct})


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    out = parser.parse_args().output.resolve()
    if not torch.cuda.is_available():
        parser.error("Run this evaluator in the user CUDA terminal")
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    started = perf_counter()
    status = "failed"
    try:
        run(out, "cuda")
        status = "complete"
    except BaseException:
        (out / "failure.log").write_text(traceback.format_exc())
        raise
    finally:
        base.write_json(out / "completion.json", dict(status=status, seconds=perf_counter()-started))
        with ZipFile(out / "analysis_bundle.zip", "w", ZIP_DEFLATED) as bundle:
            for path in out.iterdir():
                if path.suffix in (".json", ".csv", ".log"):
                    bundle.write(path, path.name)


if __name__ == "__main__":
    main()
