#!/bin/bash
# Package H (15 December 2026; Astra's round 25, finding 1): the workers of MLSMR's batch of right-hand sides solve
# under the call's optsettings() (tests/stata/mlsmr_batch_controls_contract.do). Two fresh stata-mp sessions per
# package, each in its own folder (own HOME and STATATMP; every XHDFE_* and OMP_* variable of the caller removed):
# clean (no such variable) and env8 (XHDFE_MLSMR_LOCAL_SIZE=8, against the option). Checks:
#   - each leg ends with MBC_PASS, and every batch fit ran without the lockstep solve (MBC_ROUTE used=1 effective=1);
#   - the option decides in every worker: w0 and w8 are the same, bit for bit, in clean and in env8;
#   - the window acts, so that the check above can fail: w0 and w8 differ;
#   - with the reference package (the second argument), the plain fit of the clean leg (no setting, no variable) is
#     the same bit for bit: without such variables nothing changes.
# Package H, A2 and A3 (16 December 2026; Astra's round 26, findings 1 and 2), two more regions of workers:
#   - csr: MLSMR's reference preconditioner (reference and legacy) with XHDFE_MLSMR_CSR_DOMAIN=invalid against
#     mlsmr_csr_domain(on): the session ends, with the bits of the same leg without the variable (before: it died);
#   - prof: the pairs of the degrees of freedom, xhdfe and xfepout, with XHDFE_PROFILE_CPU=1: no cpu_profile line on
#     stderr, and the bits of the same leg without the variable (before: one line per command).
# negative-control: the first argument is the reference package (before the correction); the option-against-the-
# environment check and the csr and prof checks must then fail.
# usage: mlsmr_batch_controls_contract.sh <package stata dir> <reference package stata dir> <new scratch dir>
#        [negative-control]
set -u
PKG=${1:?package stata directory}
REF=${2:?reference package stata directory}
OUT=${3:?new scratch directory}
NEG=0
[ "${4:-}" = negative-control ] && NEG=1
STATA=${STATA:-stata-mp}
HERE=$(cd "$(dirname "$0")" && pwd)
PKG=$(cd "$PKG" && pwd) || exit 2
REF=$(cd "$REF" && pwd) || exit 2
if [ -e "$OUT" ]; then echo "refusing to reuse $OUT" >&2; exit 2; fi
case "$OUT" in /*) ;; *) OUT="$PWD/$OUT" ;; esac
mkdir -p "$OUT" || exit 2
ulimit -c 0  # the session that dies before the correction (csr) leaves no core file
clean=(env -u LD_LIBRARY_PATH)
while IFS= read -r -d '' var; do
  case ${var%%=*} in XHDFE_*|OMP_*) clean+=(-u "${var%%=*}") ;; esac
done < <(env -0)
status=0
fail() { echo "FAIL $*"; status=1; }
leg() {  # leg <folder name> <package> <leg> [VAR=value ...]; returns 1 when the leg did not end
  local name=$1 pkg=$2 which=$3 dir="$OUT/$1"
  shift 3
  mkdir -p "$dir/home" "$dir/tmp"
  ( cd "$dir" && "${clean[@]}" HOME="$dir/home" STATATMP="$dir/tmp" "$@" \
      "$STATA" -q -b do "$HERE/mlsmr_batch_controls_contract.do" "$pkg" "$which" > stdout.txt 2> stderr.txt )
  # Batch Stata names the log after the last argument: the one .log of the folder.
  local log; log=$(find "$dir" -maxdepth 1 -name '*.log')
  [ -n "$log" ] && cp "$log" "$OUT/log_$name.txt"
  grep -q "^MBC_PASS $which" "$OUT/log_$name.txt" 2>/dev/null && return 0
  echo "LEG $name did not end"; tail -n 15 "$OUT/log_$name.txt" 2>/dev/null; return 1
}
# The values of one fit (item and value per line), joined: <log> <leg> <fit>
fit() { grep -h "^MBC $2 $3 " "$OUT/log_$1.txt" 2>/dev/null | cut -d' ' -f4- | tr '\n' ' '; }
leg clean "$PKG" clean || fail "clean: the leg did not end"
leg env8 "$PKG" env8 XHDFE_MLSMR_LOCAL_SIZE=8 || fail "env8: the leg did not end"
leg reference "$REF" clean || fail "reference: the leg did not end"
grep -h '^MBC_ROUTE' "$OUT/log_clean.txt" "$OUT/log_env8.txt"
routes=$(grep -h '^MBC_ROUTE used=1 effective=1 ' "$OUT/log_clean.txt" "$OUT/log_env8.txt" | wc -l)
[ "$routes" = 4 ] || fail "$routes of the 4 batch fits ran the lane batch"
same=1
for w in w0 w8; do
  a=$(fit clean clean "$w"); b=$(fit env8 env8 "$w")
  if [ -n "$a" ] && [ "$a" = "$b" ]; then echo "SAME $w clean env8 (${a##* })"
  else echo "DIFFERENT $w clean env8: ${a##* } ${b##* }"; same=0; fi
done
[ "$(fit clean clean w0)" != "$(fit clean clean w8)" ] || fail "the window changed nothing: the check is vacuous"
a=$(fit clean clean plain); b=$(fit reference clean plain)
[ -n "$a" ] && [ "$a" = "$b" ] && echo "SAME plain against the reference package" ||
  fail "the plain fit differs from the reference package's"
# A2 and A3: the legs without the variable must end; with it, the outcome is the check.
leg csr_clean "$PKG" csr || fail "csr_clean: the leg did not end"
leg prof_clean "$PKG" prof || fail "prof_clean: the leg did not end"
csr=1
leg csr_invalid "$PKG" csr XHDFE_MLSMR_CSR_DOMAIN=invalid || csr=0
for f in reference legacy; do
  a=$(fit csr_clean csr "$f"); b=$(fit csr_invalid csr "$f")
  [ -n "$a" ] && [ "$a" = "$b" ] || csr=0
done
echo "A2 csr with XHDFE_MLSMR_CSR_DOMAIN=invalid: $([ $csr = 1 ] && echo 'ended, the bits of the clean leg' || echo FAILED)"
tail -n 2 "$OUT/csr_invalid/stderr.txt" 2>/dev/null
prof=1
leg prof_env "$PKG" prof XHDFE_PROFILE_CPU=1 || prof=0
lines=$(grep -c 'cpu_profile' "$OUT/prof_env/stderr.txt" 2>/dev/null)
[ "${lines:-0}" = 0 ] || prof=0
for f in xhdfe xfepout; do
  a=$(fit prof_clean prof "$f"); b=$(fit prof_env prof "$f")
  [ -n "$a" ] && [ "$a" = "$b" ] || prof=0
done
echo "A3 prof with XHDFE_PROFILE_CPU=1: cpu_profile lines on stderr ${lines:-0}; $([ $prof = 1 ] && echo PASS || echo FAILED)"
if [ "$NEG" = 1 ]; then
  # Every other check must hold; only the option against the environment, csr and prof may, and must, fail.
  [ "$same" = 0 ] && [ "$csr" = 0 ] && [ "$prof" = 0 ] && [ "$status" = 0 ] &&
    echo "MLSMR_BATCH_CONTROLS_CONTRACT NEGATIVE_CONTROL PASS" && exit 0
  echo "MLSMR_BATCH_CONTROLS_CONTRACT NEGATIVE_CONTROL FAIL"; exit 1
fi
[ "$same" = 1 ] || fail "the environment acted against the option in a worker"
[ "$csr" = 1 ] || fail "A2: the reference preconditioner did not end, or not with the bits of the clean leg"
[ "$prof" = 1 ] || fail "A3: the profile variable acted in a worker, or the bits differ from the clean leg"
echo "MLSMR_BATCH_CONTROLS_CONTRACT $([ $status = 0 ] && echo PASS || echo FAIL)"
exit $status
