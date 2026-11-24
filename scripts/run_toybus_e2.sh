#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
python=/usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/python
runner=experiments/sfm_ncsn/co3d_conditional_generation_e2.py
output=runs/co3dv2_toybus_e2

case "${1:-}" in
    prepare|cpu-check|gpu-smoke) phase="$1"; log="$1"; shift ;;
    unconditional|conditional)
        phase=train
        log="$1"
        shift
        set -- --arm "$log" "$@"
        ;;
    evaluate)
        phase=evaluate
        shift
        split="${1:-validation}"
        case "$split" in
            validation|development|test) ;;
            *) printf 'Unknown split: %s\n' "$split" >&2; exit 2 ;;
        esac
        if (( $# )); then shift; fi
        log="evaluate_$split"
        set -- --split "$split" "$@"
        ;;
    --check) phase=check; shift ;;
    *)
        printf 'Usage: bash scripts/run_toybus_e2.sh {--check|prepare|cpu-check|gpu-smoke|unconditional|conditional|evaluate [validation|development|test]}\n' >&2
        exit 2
        ;;
esac

[[ -x "$python" && -r "$runner" ]] || {
    printf 'Required Python or runner not found: %s %s\n' "$python" "$runner" >&2
    exit 1
}
if [[ "$phase" != prepare && ! -r "$output/data_manifest.json" ]]; then
    printf 'Missing prepared data: %s\n' "$PWD/$output/data_manifest.json" >&2
    exit 1
fi
export PYTHONPATH=/usr/lib/python3/dist-packages OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
if [[ "$phase" == check ]]; then
    "$python" -B -c 'import sys, torch; print(sys.executable, torch.__version__, "CUDA build", torch.version.cuda)'
    printf 'Prepared data: %s\n' "$PWD/$output/data_manifest.json"
    exit 0
fi
if [[ "$phase" == train || "$phase" == gpu-smoke || "$phase" == evaluate ]]; then
    [[ -r "$output/cpu_validation/validation.json" ]] || {
        printf 'CPU validation report is missing: %s\n' "$PWD/$output/cpu_validation/validation.json" >&2
        exit 1
    }
fi
mkdir -p -- "$output/logs"
: >> "$output/logs/$log.log"
"$python" -B -u "$runner" "$phase" --output "$output" "$@" 2>&1 | tee -a "$output/logs/$log.log"
