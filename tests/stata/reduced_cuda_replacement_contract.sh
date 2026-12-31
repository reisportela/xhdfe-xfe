#!/bin/bash
# Package 3-lite (17 November 2026) through Stata (tests/stata/reduced_cuda_replacement_contract.do): every
# mode in its own fresh stata-mp process, in one new scratch directory, with stderr kept (the tier's trace). Synthetic
# data only; a CUDA plugin and a visible device are required. The do-file is copied once per leg under the leg's
# name, so that each batch log carries that name (nothing is moved or renamed).
# Each leg gives xhdfe its settings in RP_SETTINGS, which the do-file makes the session list of optsettings() (29dec2026,
# as in reduced_cuda_request_contract.sh): reduced_pcg_trace(1) and reduced_pcg_cuda_replacement(on|off). Since 2.42.0 no
# Stata fit reads their XHDFE_ variables, nor XHDFE_AUTO_ROUTING_RETRY_DIAG: a published projection is counted from the
# do-file's REPLACEMENT_PROJECTION lines (the row savefe_projection of e(opt_diagnostics)). The test hooks XHDFE_TEST_*
# stay in the environment, where the plugin reads them directly.
# The reference is an earlier package, whose bits with the switch off this one must keep. It must be a CUDA build that has
# the switch; without one ("" or another build) that leg and its comparison are left out.
# usage: reduced_cuda_replacement_contract.sh <package stata dir> <reference package stata dir, or ""> <new scratch dir>
set -u
PKG=${1:?package stata directory}
REF=${2-}
OUT=${3:?new scratch directory}
STATA=${STATA:-stata-mp}
HERE=$(cd "$(dirname "$0")" && pwd)
if [ -e "$OUT" ]; then echo "refusing to reuse $OUT" >&2; exit 2; fi
mkdir -p "$OUT" || exit 2
clean=(env -u LD_LIBRARY_PATH -u XHDFE_REDUCED_PCG -u XHDFE_REDUCED_PCG_CUDA -u XHDFE_REDUCED_PCG_TRACE
       -u XHDFE_TEST_REDUCED_PCG_DECLINE -u XHDFE_TEST_REDUCED_PCG_CUDA_FATAL -u XHDFE_TEST_REDUCED_PCG_CUDA_FAIL
       -u XHDFE_REDUCED_PCG_CUDA_REPLACEMENT -u XHDFE_TEST_REDUCED_PCG_CUDA_REPLACEMENT_COMPARE
       -u XHDFE_TEST_REDUCED_PCG_CUDA_RECURRENCE_CHAT -u XHDFE_REDUCED_PCG_CHAT_STOP
       -u XHDFE_ABSORPTION_CACHE -u XHDFE_ABSORPTION_CACHE_MODE -u XHDFE_FE_STRUCTURE_CACHE
       -u XHDFE_FE_STRUCTURE_MODE -u XHDFE_MOBILITY_MODE -u XHDFE_MOBILITY_PROFILE
       -u XHDFE_GPU_BACKEND -u XHDFE_PROFILE_CPU -u XHDFE_REDUCED_PCG_COMPANION
       -u XHDFE_AUTO_ROUTING_RETRY_DIAG -u XHDFE_SAVEFE_ACCURATE_PROJECTION -u RP_SETTINGS
       "CUDA_CACHE_PATH=$OUT/cuda_cache")
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader > "$OUT/gpu_apps_before.txt" 2>&1
fi
status=0
if [ -n "$REF" ] && ! LC_ALL=C grep -aq XHDFE_REDUCED_PCG_CUDA_REPLACEMENT "$REF/xhdfe.plugin"; then REF=; fi
# leg <name> <package dir> <settings> <env assignment>... -- <do-file arguments>...
leg() {
  local name=$1 pkg=$2; local vars=("RP_SETTINGS=$3"); shift 3
  while [ "$1" != "--" ]; do vars+=("$1"); shift; done
  shift
  cp "$HERE/reduced_cuda_replacement_contract.do" "$OUT/rp_${name}.do" || { status=1; return; }
  ( cd "$OUT" && "${clean[@]}" "XHDFE_STATA_ADOPATH=$pkg" "${vars[@]}" "$STATA" -q -b do "rp_${name}.do" "$@" \
      2> "trace_${name}.txt" )
  if grep -q "^REPLACEMENT_PASS" "$OUT/rp_${name}.log"; then
    echo "PASS $name"
  else
    echo "FAIL $name"; tail -n 25 "$OUT/rp_${name}.log"; status=1
  fi
}
count() { grep -c "$2" "$OUT/trace_$1.txt" || true; }
published() { grep -c "^REPLACEMENT_PROJECTION .* used=1\$" "$OUT/rp_$1.log" || true; }
# replaced <leg> <device|cpu> <fits>: the trace has one line of the replacement for each fit, the one with saved effects
# included, and in every one the products are where they are expected, at least one, and none on the other side.
replaced() {
  awk -v where="$2" -v fits="$3" '/event=replacement /{
        split("", v); for (i = 3; i <= NF; i++) {split($i, f, "="); v[f[1]] = f[2]}
        n++; other = where == "cpu" ? "device" : "cpu"
        if (v["in_force"] != (where == "device") || v["replacement_" where] + 0 <= 0 || v["replacement_" other] != "0") wrong++}
      END {exit !(n == fits && !wrong)}' "$OUT/trace_$1.txt" ||
    { echo "FAIL $1 trace: expected $3 fits with the replacement on the $2 alone"; status=1; }
}
expect() {
  local name=$1 what=$2 got=$3 want=$4
  if [ "$got" != "$want" ]; then echo "FAIL $name trace: $what $got, expected $want"; status=1; fi
}
T="reduced_pcg_trace(1)"
# The device replacement is the default since 17 November 2026: no setting is "on"; off is the kill switch; on
# (onexplicit) must give the bits of the default.
ON="$T reduced_pcg_cuda_replacement(on)"
OFF="$T reduced_pcg_cuda_replacement(off)"
CMP=XHDFE_TEST_REDUCED_PCG_CUDA_REPLACEMENT_COMPARE=1
leg off "$PKG" "$OFF" -- off
if [ -n "$REF" ]; then leg reference "$REF" "$OFF" -- reference; else echo "left out: the reference, no CUDA build with the switch"; fi
leg on "$PKG" "$T" -- on
leg offcompare "$PKG" "$OFF" $CMP -- offcompare
leg oncompare "$PKG" "$T" $CMP -- oncompare
leg fatal "$PKG" "$T" XHDFE_TEST_REDUCED_PCG_CUDA_FAIL=replacement -- fatal
leg onexplicit "$PKG" "$ON" -- onexplicit
leg compare "$PKG" "" -- compare ${REF:+reference}
# The trace: with the switch on every replacement on the device; off, on the CPU; the comparison lines
# in both qualification legs; the fatal leg's first fit leaves neither a line of the replacement nor an
# accepted final line before its second.
replaced on device 2
replaced onexplicit device 1
replaced oncompare device 1
replaced fatal device 1
replaced off cpu 2
replaced offcompare cpu 1
if [ -n "$REF" ]; then replaced reference cpu 2; fi
for leg_name in offcompare oncompare; do
  n=$(count $leg_name "event=replacement_compare ")
  if [ "$n" -lt 1 ]; then echo "FAIL $leg_name trace: no comparison line"; status=1; fi
  echo "comparison lines $leg_name: $n; decisions differing: $(count $leg_name 'decision_differs=1');" \
       "chat unverified: $(count $leg_name ' chat_verified=0'); layer 2 margin: $(count $leg_name ' layer2=margin');" \
       "layer 2 unverified: $(count $leg_name ' layer2=unverified'); divergent: $(count $leg_name ' divergent=1')"
  expect $leg_name "divergent attempts" "$(count $leg_name ' divergent=1')" 0
done
expect off "projection published" "$(published off)" 1
expect on "projection published" "$(published on)" 1
expect fatal "accepted CUDA fits" "$(grep 'event=final status=accepted' "$OUT/trace_fatal.txt" | grep -c ' backend=cuda ' || true)" 1
if [ "$status" -eq 0 ]; then echo "REPLACEMENT_CONTRACT_PASS"; else echo "REPLACEMENT_CONTRACT_FAIL"; fi
exit "$status"
