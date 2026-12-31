#!/bin/bash
# The refinement of a slow first solve of a CUDA fit with heterogeneous slopes (optsettings(cuda_slope_slow_refine())):
# tests/stata/cuda_slope_slow_contract.do, whose header says what it checks. The leg main runs the forms. The other legs each have a
# session of their own, because the hooks count the conjugate-gradient stages of the process: restart breaks the first one down, so
# that the first solve starts again; memory and fatal make the refinement of a slow first solve fail. Refused memory (std::bad_alloc,
# and CUDA's code 2) leaves the first solve; a failed launch (719) and an invalid argument (1), after which the device still answers,
# are errors.
# Synthetic data only; a CUDA plugin and a visible device are required.
# usage: cuda_slope_slow_contract.sh <package stata dir> <new scratch dir>
set -u
PKG=${1:?package stata directory}
OUT=${2:?new scratch directory}
STATA=${STATA:-stata-mp}
HERE=$(cd "$(dirname "$0")" && pwd)
if [ -e "$OUT" ]; then echo "refusing to reuse $OUT" >&2; exit 2; fi
mkdir -p "$OUT" || exit 2
clean=(env)
while IFS='=' read -r name _; do
  case "$name" in XHDFE_*) clean+=(-u "$name") ;; esac
done < <(env)
# leg <main|restart|memory|fatal> [code of the failure, 0 for std::bad_alloc]
leg() {
  local name=$1 code=${2:-} dir="$OUT/$1${2:+_$2}" hook=()
  case "$name" in
    restart) hook=("XHDFE_TEST_CUDA_CG_BREAKDOWN=20") ;;
    memory|fatal) hook=("XHDFE_TEST_CUDA_THROW_AT_HANDOFF=2:$code") ;;
  esac
  mkdir "$dir" && cp "$HERE/cuda_slope_slow_contract.do" "$dir/leg.do" || return 1
  ( cd "$dir" && "${clean[@]}" XHDFE_SLOPE_STAGE_TRACE=1 XHDFE_CUDA_ACCEL_TRACE=1 "${hook[@]}" \
      "$STATA" -q -b do leg.do "$PKG" "$name" $code 2> stderr.txt )
  cat "$dir"/*.log > "$dir/log.txt"  # the name of a batch log depends on the arguments
  if ! grep -q "^CUDA_SLOPE_SLOW_PASS $name\$" "$dir/log.txt" || grep -Eq '^r\([0-9]+\);' "$dir/log.txt"; then
    echo "FAIL $name $code"; tail -n 40 "$dir/log.txt"; return 1
  fi
  grep -E '^(ols|iv|group|own|gate|gain|short|outside|restart|memory|fatal): ' "$dir/log.txt"
  echo "PASS $name $code"
}
status=0
leg main || status=1
leg restart || status=1
leg memory 0 || status=1
leg memory 2 || status=1
leg fatal 719 || status=1
leg fatal 1 || status=1
if [ "$status" -eq 0 ]; then echo "CUDA_SLOPE_SLOW_CONTRACT_PASS"; else echo "CUDA_SLOPE_SLOW_CONTRACT_FAIL"; fi
exit "$status"
