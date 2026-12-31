#!/bin/bash
# The per-fit request of the experimental CUDA reduced tier through Stata
# (tests/stata/reduced_cuda_request_contract.do, package 1 with its Amendment 1): every mode in its
# own fresh stata-mp process, in a new scratch directory, with stderr kept (the tier's trace).
# Synthetic data only; CPU and CUDA (a CUDA plugin and a visible device are required). The do-file
# is copied once per leg under the leg's name, so that each batch log carries that name (nothing is
# moved or renamed).
# Package T (16dec2026): each leg gives xhdfe its settings in RQ_SETTINGS, which the do-file makes the session list of
# optsettings(): the trace by reduced_pcg_trace(1) (since 2.42.0, 5f3d632db, xhdfe ignores XHDFE_* variables outside
# optsettings(compatibility(environment))); that mode only in envon and envoff (the environment request is what they
# test). A published projection is counted from the do-file's REQUEST_PROJECTION lines (the row savefe_projection of
# e(opt_diagnostics)), no longer from the line of XHDFE_AUTO_ROUTING_RETRY_DIAG, a diagnostic outside the settings
# catalogue that no Stata fit has read since 2.42.0, even in that mode (the ado sends runtime_environment=0). The test
# hook XHDFE_TEST_REDUCED_PCG_CUDA_FATAL stays as it was (read directly by the plugin).
# usage: reduced_cuda_request_contract.sh <package stata dir> <new scratch dir>
set -u
PKG=${1:?package stata directory}
OUT=${2:?new scratch directory}
STATA=${STATA:-stata-mp}
HERE=$(cd "$(dirname "$0")" && pwd)
if [ -e "$OUT" ]; then echo "refusing to reuse $OUT" >&2; exit 2; fi
# Package D, round 11 (24nov2026): the built-in value of the CUDA tier as written in this test's tree; the
# expectations of a CUDA fit with no request are derived from it (B=1 on, B=0 off as in 2.34.2).
case "$(sed -n 's/^constexpr bool kReducedPcgCudaBuiltIn = \(true\|false\);.*$/\1/p' "$HERE/../../src/reduced_schur_pcg_entry.hpp")" in
  true) B=1 ;;
  false) B=0 ;;
  *) echo "cannot read kReducedPcgCudaBuiltIn in $HERE/../../src/reduced_schur_pcg_entry.hpp" >&2; exit 2 ;;
esac
mkdir -p "$OUT" || exit 2
clean=(env -u LD_LIBRARY_PATH -u XHDFE_REDUCED_PCG -u XHDFE_REDUCED_PCG_CUDA -u XHDFE_REDUCED_PCG_TRACE
       -u XHDFE_TEST_REDUCED_PCG_DECLINE -u XHDFE_TEST_REDUCED_PCG_CUDA_FATAL
       -u XHDFE_ABSORPTION_CACHE -u XHDFE_ABSORPTION_CACHE_MODE -u XHDFE_FE_STRUCTURE_CACHE
       -u XHDFE_FE_STRUCTURE_MODE -u XHDFE_MOBILITY_MODE -u XHDFE_MOBILITY_PROFILE
       -u XHDFE_GPU_BACKEND -u XHDFE_PROFILE_CPU -u XHDFE_REDUCED_PCG_COMPANION
       -u XHDFE_AUTO_ROUTING_RETRY_DIAG -u XHDFE_SAVEFE_ACCURATE_PROJECTION -u RQ_SETTINGS
       "XHDFE_STATA_ADOPATH=$PKG" "CUDA_CACHE_PATH=$OUT/cuda_cache" "RQ_CUDA_BUILTIN=$B")
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader \
    > "$OUT/gpu_apps_before.txt" 2>&1
fi
status=0
# leg <name> <env assignment>... -- <do-file arguments>...
leg() {
  local name=$1; shift
  local vars=()
  while [ "$1" != "--" ]; do vars+=("$1"); shift; done
  shift
  cp "$HERE/reduced_cuda_request_contract.do" "$OUT/rq_${name}.do" || { status=1; return; }
  ( cd "$OUT" && "${clean[@]}" "${vars[@]}" "$STATA" -q -b do "rq_${name}.do" "$@" \
      2> "trace_${name}.txt" )
  if grep -q "^REQUEST_PASS" "$OUT/rq_${name}.log"; then
    echo "PASS $name"
  else
    echo "FAIL $name"; tail -n 25 "$OUT/rq_${name}.log"; status=1
  fi
}
# Lines of the trace: final lines (CUDA tier accepted, CPU tier accepted, by reason), CUDA operator
# lines with and without products; and, in the leg's log (package T), the fits whose saved-effects
# projection was published or not (REQUEST_PROJECTION, the row savefe_projection of e(opt_diagnostics)).
cuda_ok() { grep "event=final status=accepted" "$OUT/trace_$1.txt" | grep -c " backend=cuda " || true; }
cpu_ok() { grep "event=final status=accepted" "$OUT/trace_$1.txt" | grep -vc " backend=cuda " || true; }
why() { grep -c "event=final status=ineligible reason=$2\$" "$OUT/trace_$1.txt" || true; }
finals() { grep -c "reduced_pcg event=final" "$OUT/trace_$1.txt" || true; }
calls() { grep "reduced_pcg_cuda event=operator calls=" "$OUT/trace_$1.txt" | grep -vc " calls=0 " || true; }
calls0() { grep -c "reduced_pcg_cuda event=operator calls=0 " "$OUT/trace_$1.txt" || true; }
published() { grep -c "^REQUEST_PROJECTION .* used=1\$" "$OUT/rq_$1.log" || true; }
unpublished() { grep -c "^REQUEST_PROJECTION .* used=0\$" "$OUT/rq_$1.log" || true; }
expect() {
  local name=$1 what=$2 got=$3 want=$4
  if [ "$got" -ne "$want" ]; then echo "FAIL $name trace: $what $got, expected $want"; status=1; fi
}
TRACE="RQ_SETTINGS=reduced_pcg_trace(1)"
ENVTRACE="RQ_SETTINGS=compatibility(environment) reduced_pcg_trace(1)"
leg session "$TRACE" -- session
leg reverse "$TRACE" -- reverse
leg envon "$ENVTRACE" XHDFE_REDUCED_PCG_CUDA=1 -- envon
leg envoff "$ENVTRACE" XHDFE_REDUCED_PCG_CUDA=0 -- envoff
leg profile "$TRACE" -- profile
leg invalid "$TRACE" -- invalid
leg savefe "$TRACE" -- savefe
leg savefefatal "$TRACE" XHDFE_TEST_REDUCED_PCG_CUDA_FATAL=2 -- savefefatal
leg firstoption "$TRACE" -- firstoption
leg firstglobal "$TRACE" -- firstglobal
leg cpufresh -- cpufresh
leg compare -- compare
# session: 5 CUDA tier fits, 3 CPU tier fits, 5 CUDA fits without the request (gpu), one
# xhdfe-fast fit (tolerance_mode), none for the 3 fits with the tier off: 14 final lines; every
# CUDA operator line with products; no cache or profile reason. With the built-in value on (B=1)
# CUDA alone and the global "yes" enter the tier: 2 more CUDA tier fits, 2 fewer with reason gpu.
expect session "CUDA accepted" "$(cuda_ok session)" $((5 + 2 * B))
expect session "CPU accepted" "$(cpu_ok session)" 3
expect session "reason gpu" "$(why session gpu)" $((5 - 2 * B))
expect session "reason tolerance_mode" "$(why session tolerance_mode)" 1
for r in mobility_profile absorption_cache fe_structure_cache; do
  expect session "reason $r" "$(why session $r)" 0
done
expect session "final lines" "$(finals session)" 14
expect session "operator lines with products" "$(calls session)" $((5 + 2 * B))
expect session "operator lines with calls=0" "$(calls0 session)" 0
# reverse: 2 CUDA tier fits, 2 without the request, the CPU default; the CPU fit with the tier
# off prints nothing. With B=1, CUDA alone is a third CUDA tier fit.
expect reverse "CUDA accepted" "$(cuda_ok reverse)" $((2 + B))
expect reverse "reason gpu" "$(why reverse gpu)" $((2 - B))
expect reverse "CPU accepted" "$(cpu_ok reverse)" 1
expect reverse "final lines" "$(finals reverse)" 5
# envon: two CUDA tier fits, two CUDA fits without it, one CPU tier fit.
expect envon "CUDA accepted" "$(cuda_ok envon)" 2
expect envon "reason gpu" "$(why envon gpu)" 2
expect envon "CPU accepted" "$(cpu_ok envon)" 1
expect envon "final lines" "$(finals envon)" 5
# envoff: two CUDA fits without the tier, two CUDA tier fits.
expect envoff "reason gpu" "$(why envoff gpu)" 2
expect envoff "CUDA accepted" "$(cuda_ok envoff)" 2
expect envoff "final lines" "$(finals envoff)" 4
# profile: the implicit profile keeps the request out (mobility_profile), the fit without the
# request says gpu (with B=1 the profile keeps the built-in request out too: mobility_profile), and
# the request enters once the working directory has no profile.
expect profile "reason mobility_profile" "$(why profile mobility_profile)" $((1 + B))
expect profile "reason gpu" "$(why profile gpu)" $((1 - B))
expect profile "CUDA accepted" "$(cuda_ok profile)" 1
expect profile "final lines" "$(finals profile)" 3
# invalid: the fit with saved effects prints one line, the CPU tier's own since 2.44.0 (in 2.43.0 it was
# outside the tier, reason savefe); the refused call prints nothing.
expect invalid "CPU accepted" "$(cpu_ok invalid)" 1
expect invalid "reason savefe" "$(why invalid savefe)" 0
expect invalid "final lines" "$(finals invalid)" 1
# savefe: the twin's CUDA tier fit, and the fit with saved effects, whose projection is published
# by the CUDA tier: the fit's final line is the projection's (accepted on the device), as it reports.
expect savefe "CUDA accepted" "$(cuda_ok savefe)" 2
expect savefe "reason savefe" "$(why savefe savefe)" 0
expect savefe "operator lines with products" "$(calls savefe)" 2
expect savefe "projection published" "$(published savefe)" 1
expect savefe "projection not published (the twin has none)" "$(unpublished savefe)" 1
# savefefatal: three fits with saved effects; the second one's projection meets the injected fatal
# error (no operator line, no published projection, no estimates: since 25dec2026 the tier goes first,
# and its line says not_reached, no longer savefe); the first and the third publish it, and their
# final lines are the projection's (accepted on the device).
# The failed fit leaves no e(), hence no REQUEST_PROJECTION line.
expect savefefatal "reason savefe" "$(why savefefatal savefe)" 0
expect savefefatal "reason not_reached" "$(why savefefatal not_reached)" 1
expect savefefatal "CUDA accepted" "$(cuda_ok savefefatal)" 2
expect savefefatal "final lines" "$(finals savefefatal)" 3
expect savefefatal "operator lines with products" "$(calls savefefatal)" 2
expect savefefatal "projection published" "$(published savefefatal)" 2
expect savefefatal "projection not published" "$(unpublished savefefatal)" 0
# Package T (16dec2026), the rule of 2.42.0 (5f3d632db: the auxiliary fits get the IV fit's resolved request,
# recorded in e(firststage_options)), whatever the built-in value. firstoption: the IV fit with reducedpcgcuda(on)
# prints reason iv and its two auxiliary fits the CUDA tier; the IV fit with reducedpcgcuda(off) prints reason gpu (a
# CUDA fit outside the CUDA tier: gpu comes before iv) and so do its two auxiliary fits.
expect firstoption "CUDA accepted" "$(cuda_ok firstoption)" 2
expect firstoption "CPU accepted" "$(cpu_ok firstoption)" 0
expect firstoption "reason gpu" "$(why firstoption gpu)" 3
expect firstoption "reason iv" "$(why firstoption iv)" 1
expect firstoption "final lines" "$(finals firstoption)" 6
# firstglobal: the global at 0 when the IV fit runs (reason gpu), at 1 when estat firststage runs: the two auxiliary
# fits keep the recorded off (reason gpu). With the built-in value on, a CUDA tier line here would mean that the
# recorded request did not reach them.
expect firstglobal "CUDA accepted" "$(cuda_ok firstglobal)" 0
expect firstglobal "CPU accepted" "$(cpu_ok firstglobal)" 0
expect firstglobal "reason gpu" "$(why firstglobal gpu)" 3
expect firstglobal "final lines" "$(finals firstglobal)" 3
if [ "$status" -eq 0 ]; then echo "REQUEST_CONTRACT_PASS"; else echo "REQUEST_CONTRACT_FAIL"; fi
exit "$status"
