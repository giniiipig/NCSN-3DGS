#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
python_bin=/usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/python
export PYTHONPATH="/usr/lib/python3/dist-packages"
out="${1:-runs/co3dv2_toybus_e2_oracle_score/score_domain}"
mkdir -p "$out"
"$python_bin" -B -u experiments/sfm_ncsn/co3d_e2_score_domain.py --output "$out" 2>&1 | tee -a "$out/run.log"
