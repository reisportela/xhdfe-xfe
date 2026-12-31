#!/bin/bash
# The Stata contract of the method xfepout declares under a mobility profile (package G, G5, 15 December 2026;
# tests/stata/xfepout_profile_method_contract.do): a profile that suggests the Krylov-PCG route gives method code 9 and
# the macro krylov-pcg in four iterations; without the suggestion, the reduced system (code 8 in one iteration), and with
# a signature that does not match, the automatic sweep (code 2 in one iteration); with maxiter(1) the suggested route keeps
# the budget and the call ends with r(198), as stata/xfepout.sthlp says. One fresh stata-mp process in a new scratch directory (own HOME and
# STATATMP), every XHDFE_* and OMP_* variable of the caller removed.
# negative-control: the profile of the first case suggests nothing; its checks must then fail, and only them.
# usage: xfepout_profile_method_contract.sh <package stata dir> <new scratch dir> [negative-control]
set -u
PKG=${1:?package stata directory}
OUT=${2:?new scratch directory}
NEG=""
[ "${3:-}" = negative-control ] && NEG=negative
STATA=${STATA:-stata-mp}
HERE=$(cd "$(dirname "$0")" && pwd)
PKG=$(cd "$PKG" && pwd) || exit 2
[ -f "$PKG/xfepout.ado" ] && [ -f "$PKG/xfepout.plugin" ] || { echo "refusing: no xfepout in $PKG" >&2; exit 2; }
if [ -e "$OUT" ]; then echo "refusing to reuse $OUT" >&2; exit 2; fi
case "$OUT" in /*) ;; *) OUT="$PWD/$OUT" ;; esac
mkdir -p "$OUT/home" "$OUT/tmp" && cp "$HERE/xfepout_profile_method_contract.do" "$OUT/" || exit 2
clean=(env -u LD_LIBRARY_PATH)
while IFS= read -r -d '' var; do
  case ${var%%=*} in XHDFE_*|OMP_*) clean+=(-u "${var%%=*}") ;; esac
done < <(env -0)
( cd "$OUT" && "${clean[@]}" HOME="$OUT/home" STATATMP="$OUT/tmp" XHDFE_STATA_ADOPATH="$PKG" \
    "$STATA" -q -b do xfepout_profile_method_contract.do $NEG > stdout.txt 2> stderr.txt )
log="$OUT/xfepout_profile_method_contract.log"
grep '^PFM ' "$log"
status=0
grep -q '^PFM_DONE' "$log" || { echo "FAIL the session did not end"; status=1; }
cases=$(grep -c '^PFM ' "$log")
failed=$(grep '^PFM ' "$log" | grep -c ' FAIL ')
[ "$cases" = 5 ] || { echo "FAIL $cases cases instead of 5"; status=1; }
if [ -n "$NEG" ]; then
  # only k1 may fail, and it must
  if [ "$failed" = 1 ] && grep -q '^PFM k1 FAIL ' "$log" && [ $status = 0 ]; then
    echo "XFEPOUT_PROFILE_METHOD_CONTRACT NEGATIVE_CONTROL PASS"; exit 0
  fi
  echo "XFEPOUT_PROFILE_METHOD_CONTRACT NEGATIVE_CONTROL FAIL"; exit 1
fi
[ "$failed" = 0 ] || status=1
echo "XFEPOUT_PROFILE_METHOD_CONTRACT $([ $status = 0 ] && echo PASS || echo FAIL)"
exit $status
