#!/bin/bash
# The Stata contract of the reduced-system tier (tests/stata/reduced_pcg_contract.do):
# every mode in its own fresh stata-mp process, in a new scratch directory, with
# stderr kept (the tier's trace). Synthetic data only, CPU; with "cuda" the battery
# adds one fit with gpubackend(cuda).
# Package T (16dec2026): each leg gives xhdfe its settings in RPCG_SETTINGS, which the do-file makes the session list
# of optsettings() (since 2.42.0, 5f3d632db, xhdfe ignores XHDFE_* variables outside
# optsettings(compatibility(environment)), and no leg here is about the environment): reduced_pcg_trace(1) for the
# trace, reduced_pcg(off) for the switch, absorption_cache() and absorption_cache_mode() for the cache,
# stata_legacy_residual_refine(on) for the legacy refinement. The test hook XHDFE_TEST_REDUCED_PCG_DECLINE stays in
# the environment (the plugin reads it directly). The CUDA fit's expectation follows the built-in value of the CUDA
# tier, kReducedPcgCudaBuiltIn, as written in this test's tree (on since 2.37.0, 416ee703c), passed as
# RPCG_CUDA_BUILTIN.
# usage: reduced_pcg_contract.sh <package stata dir> <new scratch dir> [cuda]
set -u
PKG=${1:?package stata directory}
OUT=${2:?new scratch directory}
CUDA=${3:-}
STATA=${STATA:-stata-mp}
HERE=$(cd "$(dirname "$0")" && pwd)
if [ -e "$OUT" ]; then echo "refusing to reuse $OUT" >&2; exit 2; fi
case "$(sed -nE 's/^constexpr bool kReducedPcgCudaBuiltIn = (true|false);.*$/\1/p' "$HERE/../../src/reduced_schur_pcg_entry.hpp")" in
  true) B=1 ;;
  false) B=0 ;;
  *) echo "cannot read kReducedPcgCudaBuiltIn in $HERE/../../src/reduced_schur_pcg_entry.hpp" >&2; exit 2 ;;
esac
mkdir -p "$OUT" && cp "$HERE/reduced_pcg_contract.do" "$OUT/" && cd "$OUT" || exit 2
clean=(env -u XHDFE_REDUCED_PCG -u XHDFE_REDUCED_PCG_TRACE -u XHDFE_TEST_REDUCED_PCG_DECLINE
       -u XHDFE_ABSORPTION_CACHE -u XHDFE_ABSORPTION_CACHE_MODE -u XHDFE_STATA_LEGACY_RESIDUAL_REFINE
       -u XHDFE_GPU_BACKEND -u XHDFE_RPCG_TEST_CUDA -u XHDFE_PROFILE_CPU -u XHDFE_REDUCED_PCG_COMPANION
       -u RPCG_SETTINGS -u RPCG_CACHE "XHDFE_STATA_ADOPATH=$PKG" "RPCG_CUDA_BUILTIN=$B")
gpu=()
[ "$CUDA" = cuda ] && gpu=(XHDFE_RPCG_TEST_CUDA=1)
status=0
# leg <name> <env assignment>... -- <do-file arguments>...
leg() {
  local name=$1; shift
  local vars=()
  while [ "$1" != "--" ]; do vars+=("$1"); shift; done
  shift
  "${clean[@]}" ${vars[@]+"${vars[@]}"} "$STATA" -q -b do reduced_pcg_contract.do "$@" 2> "trace_${name}.txt"
  mv reduced_pcg_contract.log "log_${name}.log"
  if grep -q "^RPCG_PASS" "log_${name}.log"; then
    echo "PASS $name"
  else
    echo "FAIL $name"; tail -n 25 "log_${name}.log"; status=1
  fi
}
TRACE='reduced_pcg_trace(1)'
leg battery_on "RPCG_SETTINGS=$TRACE" ${gpu[@]+"${gpu[@]}"} -- battery on
leg battery_off "RPCG_SETTINGS=reduced_pcg(off)" ${gpu[@]+"${gpu[@]}"} -- battery off
leg battery_declined "RPCG_SETTINGS=$TRACE" XHDFE_TEST_REDUCED_PCG_DECLINE=iterate ${gpu[@]+"${gpu[@]}"} -- battery declined
leg compare -- compare
leg firststage_on "RPCG_SETTINGS=$TRACE" -- firststage on
leg firststage_off "RPCG_SETTINGS=reduced_pcg(off)" -- firststage off
leg firstcompare -- firstcompare
CACHE="RPCG_CACHE=$PWD/abs.cache"
LEGACY="RPCG_CACHE=$PWD/abs_legacy.cache"
leg cache_write "$CACHE" "RPCG_SETTINGS=$TRACE absorption_cache($PWD/abs.cache) absorption_cache_mode(write)" \
    -- cache write
leg cache_read "$CACHE" "RPCG_SETTINGS=$TRACE absorption_cache($PWD/abs.cache) absorption_cache_mode(read)" \
    -- cache read
leg cache_write_legacy "$LEGACY" "RPCG_SETTINGS=$TRACE absorption_cache($PWD/abs_legacy.cache)\
 absorption_cache_mode(write) stata_legacy_residual_refine(on)" -- cache write legacy
leg cache_read_legacy "$LEGACY" "RPCG_SETTINGS=$TRACE absorption_cache($PWD/abs_legacy.cache)\
 absorption_cache_mode(read) stata_legacy_residual_refine(on)" -- cache read legacy
leg cachecompare -- cachecompare
if [ "$status" -eq 0 ]; then echo "RPCG_CONTRACT_PASS"; else echo "RPCG_CONTRACT_FAIL"; fi
exit "$status"
