#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
build="$root/build/3dgs/rasterizer"
mkdir -p "$build" "$root/build/3dgs/ccache-tmp"

# CUDA 13 does not include the integer typedefs transitively for this source.
export NVCC_PREPEND_FLAGS="${NVCC_PREPEND_FLAGS:+$NVCC_PREPEND_FLAGS }--pre-include cstdint"
export CCACHE_DISABLE=1
export CCACHE_TEMPDIR="$root/build/3dgs/ccache-tmp"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.6}"
export MAX_JOBS="${MAX_JOBS:-2}"

cd "$root/vendor/gaussian-splatting/submodules/diff-gaussian-rasterization"
"${1:-python}" -B setup.py build --build-base "$build"
