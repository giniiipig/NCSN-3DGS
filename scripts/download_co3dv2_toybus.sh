#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
destination="$root/data/co3dv2"
base="https://dl.fbaipublicfiles.com/co3dv2_231130"
# Full toybus archives from facebookresearch/co3d's co3d_sha256.json.
checksums=(
    0766e0ff140f45cb2d8dbb57055a450e2b13df293fad37411f2e70dbee6c1f47
    88ba6d75897e20ecfa5c21d43435e295df4a00eb716749f316223283e9991132
    c896e031518e7c7dcc50aff911aa5d41f082732112c781b6ae2edac5087a2c08
)

mkdir -p "$destination"
for index in 0 1 2; do
    printf -v name 'toybus_%03d.zip' "$index"
    output="$destination/$name"
    if [[ -f "$output" ]]; then
        printf '%s  %s\n' "${checksums[index]}" "$output" | sha256sum --check
        continue
    fi
    pending="$output.part"
    curl -fL --retry 3 --connect-timeout 20 -C - -o "$pending" "$base/$name"
    printf '%s  %s\n' "${checksums[index]}" "$pending" | sha256sum --check
    mv "$pending" "$output"
done
