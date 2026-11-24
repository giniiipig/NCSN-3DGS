#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
sparse_id=bonsai-sparse-colmap-v0a4qti7
prior_id=bonsai-prior-schedule-07avgr4m

for run_id in "$sparse_id" "$prior_id"; do
    config="runs/$run_id/config.json"
    if [[ ! -f "$config" ]]; then
        printf 'Missing configuration: %s\n' "$config" >&2
        exit 1
    fi
done

log_dir=$(mktemp -d runs/final-gpu-logs-XXXXXXXX)
printf 'Logs: %s\n' "$log_dir"

run_logged() {
    local logfile=$1
    shift
    printf '\nRunning %s\n' "$logfile"
    python -I -B -u "$@" 2>&1 | tee "$log_dir/$logfile"
}

nvidia-smi
run_logged rasterizer.log scripts/check_3dgs_rasterizer.py
run_logged sparse-natural.log scripts/run_bonsai_sparse_colmap.py --run-id "$sparse_id" --core-only
run_logged sparse-matched.log scripts/run_bonsai_sparse_colmap.py --run-id "$sparse_id" --core-only --count-matched
run_logged prior-smoke.log scripts/run_bonsai_prior_schedule.py --run-id "$prior_id" --ray-ratio 2 --schedule A0 A1 --iterations 30
run_logged prior-full.log scripts/run_bonsai_prior_schedule.py --run-id "$prior_id"

completed_attempt() {
    local attempt
    attempt=$(awk '/^GPU comparison: / {print $3; exit}' "$log_dir/$1")
    if [[ -z "$attempt" || ! -f "$attempt/comparison.json" ]]; then
        printf 'Completed comparison missing for %s/%s\n' "$log_dir" "$1" >&2
        return 1
    fi
    printf '%s\n' "$attempt"
}

natural=$(completed_attempt sparse-natural.log)
matched=$(completed_attempt sparse-matched.log)
schedule=$(completed_attempt prior-full.log)
run_logged analysis.log scripts/analyze_bonsai_final.py --sparse "$natural" --sparse "$matched" --schedule "$schedule"
printf '\n최종 학습과 분석 완료\n'
