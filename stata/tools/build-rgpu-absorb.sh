#!/usr/bin/env bash
set -euo pipefail

if (( $# > 1 )); then
    echo 'Usage: bash build-rgpu-absorb.sh [output.so]' >&2
    exit 2
fi

stata_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
output=${1:-"$stata_dir/xhdfe_rgpu_absorb_sm90_v2.so"}
output_dir=$(cd -- "$(dirname -- "$output")" && pwd -P)
output="$output_dir/$(basename -- "$output")"
if [[ -e "$output" || -L "$output" ]]; then
    echo "Choose a new output path. It already exists: $output" >&2
    exit 2
fi

nvcc=${XHDFE_RGPU_NVCC:-nvcc}
TMPDIR="$output_dir" "$nvcc" --std=c++17 -O3 \
    -gencode arch=compute_90,code=sm_90 --cudart=static --shared -Xcompiler=-fPIC \
    "$stata_dir/xhdfe_rgpu_geometry.cu" "$stata_dir/xhdfe_rgpu_absorb.cu" -o "$output"
