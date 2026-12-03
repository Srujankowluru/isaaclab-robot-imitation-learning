#!/usr/bin/env bash
# Download NVIDIA's Isaac Lab Franka cube-stacking human teleop demos (public asset, state only).
# Usage: scripts/download_nvidia_demos.sh [output_path]
# Skips the download when the file already exists, so it is cheap to call from Make and CI.
set -euo pipefail

URL="${NVIDIA_HDF5_URL:-https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2/Isaac/IsaacLab/Mimic/franka_stack_datasets/dataset.hdf5}"
OUT="${1:-data/raw/nvidia_franka_stack_human_demos.hdf5}"

if [[ -s "$OUT" ]]; then
    echo "[download] already present, skipping: $OUT"
    exit 0
fi

mkdir -p "$(dirname "$OUT")"
tmp="$OUT.part"
echo "[download] $URL -> $OUT"
curl --fail --location --retry 3 --output "$tmp" "$URL"
mv "$tmp" "$OUT"
echo "[download] wrote $OUT ($(du -h "$OUT" | cut -f1))"
