#!/bin/bash
# Package H (15 December 2026; Astra's round 25, A4): the trace of the runs and e(opt_diagnostics) agree
# (tests/stata/runs_trace_geometry_contract.do). One fresh stata-mp session per order (sorted: the runs act;
# unsorted: the geometry refuses them), each in its own folder (own HOME and STATATMP; every XHDFE_* and OMP_* variable
# of the caller removed), the trace kept from stderr. Checks: in each order the trace line event=runs has the
# eligibility of column 3 of the row reduced_pcg_runs; sorted: eligible and used in both; unsorted: not eligible in
# either, and the reason of the row (a refusal by the geometry) is the trace's.
# negative-control: the package is one before the correction: the unsorted order must then disagree (trace eligible=1).
# usage: runs_trace_geometry_contract.sh <package stata dir> <new scratch dir> [negative-control]
set -u
PKG=${1:?package stata directory}
OUT=${2:?new scratch directory}
NEG=0
[ "${3:-}" = negative-control ] && NEG=1
STATA=${STATA:-stata-mp}
HERE=$(cd "$(dirname "$0")" && pwd)
PKG=$(cd "$PKG" && pwd) || exit 2
if [ -e "$OUT" ]; then echo "refusing to reuse $OUT" >&2; exit 2; fi
case "$OUT" in /*) ;; *) OUT="$PWD/$OUT" ;; esac
mkdir -p "$OUT" || exit 2
clean=(env -u LD_LIBRARY_PATH)
while IFS= read -r -d '' var; do
  case ${var%%=*} in XHDFE_*|OMP_*) clean+=(-u "${var%%=*}") ;; esac
done < <(env -0)
status=0
fail() { echo "FAIL $*"; status=1; }
value() { sed -n "s/.* $2=\\([^ ]*\\).*/\\1/p" <<< " $1"; }
disagree=0
for order in sorted unsorted; do
  dir="$OUT/$order"
  mkdir -p "$dir/home" "$dir/tmp"
  ( cd "$dir" && "${clean[@]}" HOME="$dir/home" STATATMP="$dir/tmp" \
      "$STATA" -q -b do "$HERE/runs_trace_geometry_contract.do" "$PKG" "$order" > stdout.txt 2> stderr.txt )
  # Batch Stata names the log after the last argument: the one .log of the folder.
  log=$(find "$dir" -maxdepth 1 -name '*.log')
  row=$(grep -m1 '^RTG order=' "$log")
  trace=$(grep -m1 'xhdfe reduced_pcg event=runs ' "$dir/stderr.txt")
  grep -q "^RTG_PASS $order" "$log" || { fail "$order: the session did not end"; continue; }
  [ -n "$trace" ] || { fail "$order: no event=runs line"; continue; }
  echo "$order: $row | trace eligible=$(value "$trace" eligible) scope=$(value "$trace" scope) reason=$(value "$trace" reason)"
  if [ "$(value "$trace" eligible)" != "$(value "$row" eligible)" ]; then
    disagree=1
    [ "$NEG" = 1 ] || fail "$order: the trace and the row disagree on eligibility"
  fi
  case $order in
    sorted) [ "$(value "$row" eligible)" = 1 ] && [ "$(value "$row" used)" = 1 ] ||
              fail "sorted: the runs did not act ($row)" ;;
    unsorted) [ "$(value "$row" eligible)" = 0 ] && [ "$(value "$row" used)" = 0 ] ||
                fail "unsorted: the geometry did not refuse the runs ($row)"
              [ "$NEG" = 1 ] || [ "$(value "$trace" reason)" = "$(value "$row" reason)" ] ||
                fail "unsorted: the trace's reason is not the row's" ;;
  esac
done
if [ "$NEG" = 1 ]; then
  [ "$disagree" = 1 ] && [ "$status" = 0 ] && echo "RUNS_TRACE_GEOMETRY_CONTRACT NEGATIVE_CONTROL PASS" && exit 0
  echo "RUNS_TRACE_GEOMETRY_CONTRACT NEGATIVE_CONTROL FAIL"; exit 1
fi
echo "RUNS_TRACE_GEOMETRY_CONTRACT $([ $status = 0 ] && echo PASS || echo FAIL)"
exit $status
