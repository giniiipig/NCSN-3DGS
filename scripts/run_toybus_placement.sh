#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

python=/usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/python
runner=experiments/sfm_ncsn/co3d_oracle_placement_cli.py
protocol=experiments/sfm_ncsn/co3d_oracle_placement_exp1b.py
output=runs/co3dv2_toybus_oracle_placement_exp1b
log="$output/gpu.log"

case "${1:-}" in
    ""|--check|analyze) ;;
    *) printf 'Usage: bash scripts/run_toybus_placement.sh [--check|analyze]\n' >&2; exit 2 ;;
esac
if (( $# > 1 )); then
    printf 'Usage: bash scripts/run_toybus_placement.sh [--check|analyze]\n' >&2
    exit 2
fi

if [[ ! -x "$python" ]]; then
    printf 'GPU Python executable is missing: %s\n' "$python" >&2
    exit 1
fi
for file in "$runner" "$protocol" "$output/config.json"; do
    if [[ ! -f "$file" || ! -r "$file" ]]; then
        printf 'Required file is missing or unreadable: %s\n' "$PWD/$file" >&2
        exit 1
    fi
done
if [[ ${1:-} == --check ]]; then
    printf 'Paths verified. GPU log: %s\n' "$PWD/$log"
    exit 0
fi

export PYTHONPATH=/usr/lib/python3/dist-packages
if [[ ${1:-} == analyze ]]; then
    exec "$python" -B -u "$runner" analyze --output "$output"
fi

: >> "$log"
"$python" -B -u "$runner" gpu --output "$output" 2>&1 | tee -a "$log"
