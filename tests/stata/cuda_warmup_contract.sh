#!/bin/bash
# The start of CUDA beside the read of the data in the first ordinary CUDA fit of a session (optsettings(cuda_warmup())):
# tests/stata/cuda_warmup_contract.do, each leg with no setting and with it off, each time in its own fresh stata-mp process
# and a new scratch directory. The results, the return codes and what the fits display must be the same, and standard error,
# under profile_cuda(on), must say which fits started early: the first CUDA fit of the process when it is ordinary and a team
# reads its data with dynamic scheduling, and no other.
# Synthetic data only; a CUDA plugin and a visible device are required (the leg "unavailable" hides it).
# usage: cuda_warmup_contract.sh <package stata dir> <new scratch dir>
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
status=0
fail() { echo "FAIL $*"; status=1; }
# leg <name> <what each call of the plugin says with no setting> <with it off> [env assignment...]
leg() {
  local name=$1 default=$2 off=$3 arm dir want got failed=$status; shift 3
  for arm in default off; do
    dir="$OUT/$name.$arm"
    mkdir "$dir" || { status=1; return; }
    cp "$HERE/cuda_warmup_contract.do" "$dir/leg.do" || { status=1; return; }
    ( cd "$dir" && "${clean[@]}" "$@" "$STATA" -q -b do leg.do "$PKG" "$name" "$arm" 2> stderr.txt )
    cat "$dir"/*.log > "$dir/log.txt"  # the name of a batch log depends on the arguments
    if ! grep -q "^CUDA_WARMUP_PASS $name\$" "$dir/log.txt" || grep -Eq '^r\([0-9]+\);' "$dir/log.txt"; then
      fail "$name $arm"; tail -n 25 "$dir/log.txt"; return
    fi
    want=$default; [ "$arm" = off ] && want=$off
    got=$(sed -n 's/^cuda_profile label=warmup started=\([01]\) reason=\([a-z_]*\) .*/\1:\2/p' "$dir/stderr.txt" | tr '\n' ' ')
    [ "${got% }" = "$want" ] || fail "$name $arm: warm-up decisions '${got% }', expected '$want'"
  done
  cmp -s "$OUT/$name.default/results.txt" "$OUT/$name.off/results.txt" || fail "$name: the results depend on cuda_warmup()"
  # The messages too, but for the workers of a read that was discarded, which depend on who met the missing value first.
  for arm in default off; do
    sed -n '/^\. local model /,$p' "$OUT/$name.$arm/log.txt" |
      sed -E 's#(planned/team/workers)=[0-9/]+#\1#' > "$OUT/$name.$arm/shown.txt"
  done
  cmp -s "$OUT/$name.default/shown.txt" "$OUT/$name.off/shown.txt" || fail "$name: what the fits display depends on cuda_warmup()"
  [ "$status" -ne "$failed" ] || echo "PASS $name"
}
leg ordinary "1:none 0:started" "0:off 0:started"
leg missing "0:read 1:none 0:started" "0:off 0:off 0:started"
leg singletons "1:none 0:started" "0:off 0:started"
leg refused "0:method 1:none" "0:method 0:off"
leg cpu "1:none" "0:off"  # the fit on the CPU says nothing
leg weights "0:weights 0:started" "0:weights 0:started"
leg iv "0:iv" "0:iv"
leg slopes "0:slopes" "0:slopes"
leg group "0:group" "0:group"
leg one_thread "0:read" "0:off"
leg serial "0:read 0:started" "0:off 0:started"
leg static "0:read 0:started" "0:off 0:started"
leg cache "0:cache" "0:cache"
leg unavailable "1:none 0:started" "0:off 0:started" CUDA_VISIBLE_DEVICES=
leg quiet "" ""
for arm in default off; do
  [ ! -s "$OUT/quiet.$arm/stderr.txt" ] || fail "quiet $arm wrote to standard error"
done
if [ "$status" -eq 0 ]; then echo "CUDA_WARMUP_CONTRACT_PASS"; else echo "CUDA_WARMUP_CONTRACT_FAIL"; fi
exit "$status"
