#!/usr/bin/env bash
set -euo pipefail

if (( $# > 2 )); then
    echo 'Usage: bash build-rgpu-binding.sh [output.plugin [python-executable]]' >&2
    exit 2
fi

stata_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
binding_output=${1:-"$stata_dir/xhdfe_rgpu_binding_abi2.plugin"}
binding_python=${2:-python3}
binding_cxx=${CXX:-c++}
binding_dir=$(cd -- "$(dirname -- "$binding_output")" && pwd -P)
binding_output="$binding_dir/$(basename -- "$binding_output")"
if [[ -e "$binding_output" || -L "$binding_output" ]]; then
    echo "Choose a new output path. It already exists: $binding_output" >&2
    exit 2
fi

binding_include=$(
    "$binding_python" -B -c 'import sys, sysconfig
if sys.implementation.name != "cpython" or sys.version_info < (3, 11):
    raise SystemExit("The binding requires CPython 3.11 or later")
print(sysconfig.get_path("include"))'
)
if [[ ! -r "$binding_include/Python.h" || ! -r "$stata_dir/tools/_deps/stplugin.h" ]]; then
    echo 'The local CPython development headers and the vendored Stata SPI header are required.' >&2
    exit 2
fi

TMPDIR="$binding_dir" "$binding_cxx" -std=c++17 -O3 -Wall -Wextra -Werror -fPIC -fvisibility=hidden -fopenmp \
    -DSYSTEM=OPUNIX -I"$binding_include" -I"$stata_dir/tools/_deps" -pthread -shared \
    "$stata_dir/src/xhdfe_rgpu_binding.cpp" -o "$binding_output"
