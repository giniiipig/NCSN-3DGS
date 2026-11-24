#!/usr/bin/env bash
set -e

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source /usr/gatoai/python/venv/pytorch-2.14.0-cuda13.0-py3.10/bin/activate
set -uo pipefail
export PYTHONPATH=/usr/lib/python3/dist-packages

exec 9>runs/guided-densification-batch.lock
if ! flock -n 9; then
    echo '이미 densification 배치가 실행 중입니다.'
    exit 1
fi
echo "배치 시작 $(date -Is)"
nvidia-smi -L

run_seed() {
    local seed="$1" base out candidate
    base="runs/guided-densification-gpu-seed${seed}"
    shopt -s nullglob
    for candidate in "$base" "$base"-retry-*; do
        if [[ -s "$candidate/results.json" ]]; then
            result_path="$candidate/results.json"
            echo "Seed $seed 완료 결과 재사용: $candidate"
            return
        fi
    done
    out="$base"
    if [[ -e "$base" ]]; then
        out="${base}-retry-$(date +%Y%m%d-%H%M%S)-$$"
    fi
    echo "Seed $seed 실행: $out"
    python -B -u experiments/sfm_ncsn/guided_densification.py \
        --gpu --seed "$seed" --output "$out"
    result_path="$out/results.json"
}

run_seed 0
repeat_gate=$(python -c 'import json, sys; print(json.load(open(sys.argv[1]))["repeat_gate"])' "$result_path")
case "$repeat_gate" in
    True)
        echo 'Seed 0 반복 기준 통과. Seed 1과 2를 순서대로 실행합니다.'
        run_seed 1
        run_seed 2
        echo '완료: Seed 0·1·2'
        ;;
    False)
        echo '완료: Seed 0. 사전 기준 미충족으로 Seed 1·2는 보류합니다.'
        ;;
    *)
        echo "잘못된 반복 기준 값: $repeat_gate" >&2
        exit 1
        ;;
esac
