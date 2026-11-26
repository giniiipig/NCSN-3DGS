"""Run the final distance-restricted variant of the C training distribution."""
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter
import traceback
from zipfile import ZipFile, ZIP_DEFLATED

import co3d_e2_score_domain as domain
from co3d_e2_score_domain import base, torch


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=domain.OUT.with_name("score_domain_e"))
    args = parser.parse_args()
    out = args.output.resolve()
    if not torch.cuda.is_available():
        parser.error("Run in the user CUDA terminal")
    baseline = domain.OUT
    if base.read(baseline / "completion.json")["status"] != "complete":
        parser.error("Completed A/B/C/D evaluation required")
    baseline_config = base.read(baseline / "config.json")
    if baseline_config["protocol"] != base.PROTOCOL:
        parser.error("Original C protocol differs")
    if (out / "completion.json").exists() or (out / "E").exists():
        parser.error("Existing E run found. Use a fresh output path.")
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    start = perf_counter()
    stage = "prepare"
    status = "failed"
    timing = {}
    try:
        train = base.datasets(base.OUT, "train")
        if len(train) != 95:
            raise ValueError("Expected the fixed 95 Train objects")
        paths, radius, seeds, files = domain.frozen_inputs({name for name, _, _ in train})
        manifest = base.file_record(base.OUT / "manifest.json")
        if baseline_config["frozen_inputs"] != files or baseline_config["manifest"] != manifest:
            raise ValueError("C input provenance differs")
        base.write_json(out / "config.json", {
            "arm": "E", "protocol": base.PROTOCOL, "manifest": manifest, "frozen_inputs": files,
            "runner": base.file_record(Path(__file__).resolve()),
            "training_helper": base.file_record(Path(domain.__file__).resolve()),
            "baseline_config": base.file_record(baseline / "config.json"),
            "mixture": baseline_config["C"]["mixture"], "source": baseline_config["C"]["source"],
            "cutoff_d_over_sigma": 6, "rule": "project only outlying ALD rows toward nearest target",
            "projection_margin_d_over_sigma": 1e-4, "validation_in_training": False,
            "evaluation_rng": baseline_config["evaluation_rng"],
            "evaluation_coordinate_sources": ["noisy_target", "E"],
            "baseline_cross_trajectory_scores": "reused in baseline/score_diagnostics.csv",
            "e3_gate": "existing protocol retained; not evaluated"})
        stage = "train"
        t = perf_counter()
        domain.train(out, "E", train, paths, radius, seeds)
        timing["train_seconds"] = perf_counter() - t
        stage = "evaluate"
        t = perf_counter()
        val = base.datasets(base.OUT, "validation")
        if len(val) != 10:
            raise ValueError("Expected the fixed 10 Validation objects")
        domain.evaluate(out, {"train": train, "validation": val}, {}, arms=("E",))
        timing["evaluation_seconds"] = perf_counter() - t
        status = "complete"
    except BaseException:
        (out / "failure.log").write_text(traceback.format_exc())
        raise
    finally:
        base.write_json(out / "completion.json", dict(status=status, stage=stage,
                         seconds=perf_counter() - start, **timing))
        with ZipFile(out / "analysis_bundle.zip", "w", compression=ZIP_DEFLATED) as z:
            for name in ("geometry.csv", "score_diagnostics.csv", "ald_trajectories.csv",
                         "config.json", "completion.json", "failure.log", "E/loss.csv", "E/restriction.csv"):
                path = out / name
                if path.is_file():
                    z.write(path, Path(name).name)
            for name in ("geometry.csv", "score_diagnostics.csv", "ald_trajectories.csv",
                         "loss.csv", "config.json", "completion.json"):
                path = baseline / name
                if path.is_file():
                    z.write(path, "baseline/" + name)
            original = baseline / "analysis_bundle.zip"
            if original.is_file():
                with ZipFile(original) as source:
                    for name in source.namelist():
                        if name.startswith("baseline_original/"):
                            z.writestr(name, source.read(name))


if __name__ == "__main__":
    main()
