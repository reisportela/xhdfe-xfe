#!/bin/bash
# The Stata contract of an optional file that was asked for and cannot be written (package G, G4, 15 December 2026;
# tests/stata/optional_write_failure_contract.do): the FE-structure cache, the absorption cache and the mobility
# profile, in xhdfe and xfepout. The user sees one note for each such file; r(0) and the results are those of the call
# without the file. Before package G the calls were silent. Five fresh stata-mp sessions in one new scratch directory
# (own HOME and STATATMP; every XHDFE_* and OMP_* variable of the caller removed):
#   plain        a folder that does not exist, then writes that succeed, reads and the mode off;
#   commit       the structure cache's file is there from the first session and the last step of its replacement
#                fails (XHDFE_TEST_FE_CACHE_WRITE_FAILURE=commit): the file keeps its bytes;
#   partial      the profile's write fails after its signature (XHDFE_TEST_MOBILITY_PROFILE_WRITE_FAILURE=1), as on
#                a full disk: the file is left without its header, since the reader would take one with it;
#   after        the next call refuses that file and writes a whole one, without a note;
#   environment  the path comes from the environment (XHDFE_ABSORPTION_CACHE): a note without it.
# No session may leave a temporary file (.xhdfe-cache-*) or create the missing folder.
# negative-control: the package is one before package G: the same calls, results and files, without any note (and
# without the session after, since the test hook of partial is not there and the profile is whole).
# usage: optional_write_failure_contract.sh <package stata dir> <new scratch dir> [negative-control]
set -u
PKG=${1:?package stata directory}
OUT=${2:?new scratch directory}
NEG=""
[ "${3:-}" = negative-control ] && NEG=negative
STATA=${STATA:-stata-mp}
HERE=$(cd "$(dirname "$0")" && pwd)
PKG=$(cd "$PKG" && pwd) || exit 2
for f in xhdfe.ado xfepout.ado xhdfe.plugin xfepout.plugin; do
  [ -f "$PKG/$f" ] || { echo "refusing: no $f in $PKG" >&2; exit 2; }
done
if [ -e "$OUT" ]; then echo "refusing to reuse $OUT" >&2; exit 2; fi
case "$OUT" in /*) ;; *) OUT="$PWD/$OUT" ;; esac
mkdir -p "$OUT/home" "$OUT/tmp" "$OUT/there" && cp "$HERE/optional_write_failure_contract.do" "$OUT/" || exit 2
clean=(env -u LD_LIBRARY_PATH)
while IFS= read -r -d '' var; do
  case ${var%%=*} in XHDFE_*|OMP_*) clean+=(-u "${var%%=*}") ;; esac
done < <(env -0)
status=0
fail() { echo "FAIL $*"; status=1; }
leg() {  # leg <name> <cases expected> [VAR=value ...]
  local name=$1 cases=$2 log="$OUT/optional_write_failure_contract.log" seen
  shift 2
  ( cd "$OUT" && "${clean[@]}" HOME="$OUT/home" STATATMP="$OUT/tmp" XHDFE_STATA_ADOPATH="$PKG" "$@" \
      "$STATA" -q -b do optional_write_failure_contract.do "$name" $NEG > "stdout_$name.txt" 2> "stderr_$name.txt" )
  cp "$log" "$OUT/leg_$name.log"
  grep -E '^OWF |^    (got|want):' "$OUT/leg_$name.log"
  grep -q '^OWF_DONE' "$OUT/leg_$name.log" || fail "$name: the session did not end"
  seen=$(grep -c '^OWF ' "$OUT/leg_$name.log")
  [ "$seen" = "$cases" ] || fail "$name: $seen cases instead of $cases"
  grep -Eq '^OWF .* FAIL( |$)' "$OUT/leg_$name.log" && fail "$name: a case failed"
  [ -z "$(find "$OUT" -name '.xhdfe-cache-*')" ] || fail "$name: a temporary file was left"
  [ ! -e "$OUT/missing" ] || fail "$name: the missing folder was created"
}
leg plain 28
before=$(cd "$OUT/there" && sha256sum s_xhdfe.bin s_xfepout.bin)
leg commit 2 XHDFE_TEST_FE_CACHE_WRITE_FAILURE=commit
[ "$before" = "$(cd "$OUT/there" && sha256sum s_xhdfe.bin s_xfepout.bin)" ] || fail "commit: the previous file changed"
leg partial 2 XHDFE_TEST_MOBILITY_PROFILE_WRITE_FAILURE=1
HEADER=xhdfe_mobility_profile_v2
for c in xhdfe xfepout; do
  p="$OUT/there/p_$c.txt"
  if [ -n "$NEG" ]; then
    grep -q "^$HEADER\$" "$p" && grep -q '^suggest_krylov=' "$p" || fail "partial: p_$c.txt is not whole"
  else
    grep -q '^signature=' "$p" && ! grep -q '^suggest_krylov=' "$p" || fail "partial: p_$c.txt was not cut short"
    ! grep -q "$HEADER" "$p" || fail "partial: p_$c.txt has its header"
  fi
done
if [ -z "$NEG" ]; then
  leg after 2
  for c in xhdfe xfepout; do
    p="$OUT/there/p_$c.txt"
    [ "$(head -1 "$p")" = "$HEADER" ] && grep -q '^suggest_krylov=' "$p" || fail "after: p_$c.txt is not whole"
  done
fi
leg environment 1 XHDFE_ABSORPTION_CACHE=missing/e.bin
echo "OPTIONAL_WRITE_FAILURE_CONTRACT ${NEG:+NEGATIVE_CONTROL }$([ $status = 0 ] && echo PASS || echo FAIL)"
exit $status
