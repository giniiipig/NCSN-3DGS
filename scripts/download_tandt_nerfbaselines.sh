#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
dest="$root/data/tanks_and_temples/nerfbaselines"
base="https://huggingface.co/datasets/nerfbaselines/nerfbaselines-data/resolve/main/tanksandtemples"
training=(barn caterpillar church courthouse ignatius meetingroom truck)
evaluation=(family francis horse lighthouse m60 panther playground train auditorium ballroom courtroom museum palace temple)

case "${1:-all}" in
  training) scenes=("${training[@]}") ;;
  evaluation) scenes=("${evaluation[@]}") ;;
  all) scenes=("${training[@]}" "${evaluation[@]}") ;;
  *) echo "Usage: bash scripts/download_tandt_nerfbaselines.sh [training|evaluation|all]" >&2; exit 2 ;;
esac

mkdir -p "$dest"
for scene in "${scenes[@]}"; do
  archive="$dest/${scene}_2down.tar.gz"
  if [[ -f "$archive" ]] && tar -tzf "$archive" >/dev/null; then
    echo "Already verified: $archive"
    continue
  fi
  pending="$archive.part"
  curl -fL --retry 3 --connect-timeout 20 --continue-at - \
    --output "$pending" "$base/${scene}_2down.tar.gz"
  tar -tzf "$pending" >/dev/null
  mv "$pending" "$archive"
  echo "Verified: $archive"
done
