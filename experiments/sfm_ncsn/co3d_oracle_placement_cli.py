"""Run the archived placement protocol with a compatible CPU rank diagnostic."""

from statistics import correlation

import co3d_oracle_placement_exp1b as experiment


def average_ranks(values):
    ordered = sorted(values)
    return [ordered.index(value) + (ordered.count(value) + 1) / 2 for value in values]


def relationship(_np, cpu_rows, gpu_rows):
    geometry = {(row["object"], row["arm"]): row for row in cpu_rows}
    final = {(row["object"], row["label"]): row for row in gpu_rows if row["stage"] == "final"}
    output = []
    for name in dict.fromkeys(row["object"] for row in cpu_rows):
        row = {"object": name}
        for metric in ("chamfer_l1", "f_score", "unseen_recall", "added_precision", "gaussian_count"):
            if metric == "gaussian_count":
                values = [final[name, arm][metric] for arm in experiment.PLACEMENT]
            else:
                values = [float(geometry[name, arm][metric]) for arm in experiment.PLACEMENT]
            if metric == "chamfer_l1":
                values = [-value for value in values]
            ranks = average_ranks(values)
            for endpoint in ("PSNR_fg", "SSIM_fg"):
                scores = [final[name, arm][endpoint] for arm in experiment.PLACEMENT]
                row[f"{metric}_vs_{endpoint}"] = (
                    correlation(ranks, average_ranks(scores))
                    if len(set(values)) > 1 and len(set(scores)) > 1 else None
                )
        output.append(row)
    return output


if __name__ == "__main__":
    # Keep the trained run's fingerprint and validate its original runner hash.
    experiment.relationship = relationship
    experiment.main()
