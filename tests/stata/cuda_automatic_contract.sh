#!/bin/bash
# The choices that a CUDA fit makes with no setting (tests/stata/cuda_automatic_contract.do): the device controller, the
# tiled normal equations and the joint factor computed on the CPU. Each leg in its own fresh stata-mp process, in a new
# scratch directory, with standard error kept: a fit without a trace writes nothing there. Synthetic data only; a CUDA
# plugin with the device controller and a visible device are required.
# usage: cuda_automatic_contract.sh <package stata dir> <new scratch dir> [<the same package, built for the breakdown leg>]
set -u
PKG=${1:?package stata directory}
OUT=${2:?new scratch directory}
CURVATURE=${3:-}
STATA=${STATA:-stata-mp}
HERE=$(cd "$(dirname "$0")" && pwd)
if [ -e "$OUT" ]; then echo "refusing to reuse $OUT" >&2; exit 2; fi
mkdir -p "$OUT" || exit 2
clean=(env -u LD_LIBRARY_PATH)
while IFS='=' read -r name _; do
  case "$name" in XHDFE_*) clean+=(-u "$name") ;; esac
done < <(env)
clean+=("CUDA_CACHE_PATH=$OUT/cuda_cache")
status=0
fail() { echo "FAIL $*"; status=1; }
# leg <name> <do-file leg> <standard error: empty or kept> [env assignment...]
leg() {
  local name=$1 which=$2 stderr=$3 package=$PKG; shift 3
  if [ "$which" = breakdown ]; then package=$CURVATURE; fi
  mkdir "$OUT/$name" || { status=1; return; }
  cp "$HERE/cuda_automatic_contract.do" "$OUT/$name/$name.do" || { status=1; return; }
  ( cd "$OUT/$name" && "${clean[@]}" "$@" "$STATA" -q -b do "$name.do" "$package" "$which" 2> stderr.txt )
  if ! grep -q "^CUDA_AUTOMATIC_PASS $which\$" "$OUT/$name"/*.log || grep -Eq '^r\([0-9]+\);' "$OUT/$name"/*.log; then
    fail "$name"; tail -n 25 "$OUT/$name"/*.log; return
  fi
  if [ "$stderr" = empty ] && [ -s "$OUT/$name/stderr.txt" ]; then
    fail "$name wrote to standard error"; head -n 5 "$OUT/$name/stderr.txt"; return
  fi
  echo "PASS $name"
}
lines() {  # lines <leg> <pattern> <count>
  local got
  got=$(grep -cE "$2" "$OUT/$1/stderr.txt")
  [ "$got" -eq "$3" ] || fail "$1: $got lines for $2, expected $3"
}
leg device device kept
leg tiled tiled empty
leg joint joint empty
leg widths widths kept
leg host host empty
leg reuse reuse kept
leg stall stall empty
leg stall_scope stall_scope kept
leg stall_limits stall_limits kept
leg stall_build stall_refused empty XHDFE_TEST_REDUCED_PCG_JOINT=fail:order
leg stall_restart stall_refused empty XHDFE_TEST_REDUCED_PCG_JOINT=force,fail:restart
leg stall_certificate stall_refused empty XHDFE_TEST_REDUCED_PCG_CUDA_JOINT=certificate
leg traced_certificate stall_traced kept XHDFE_TEST_REDUCED_PCG_CUDA_JOINT=certificate
leg traced_memory stall_traced kept XHDFE_TEST_REDUCED_PCG_CUDA_JOINT=memory
leg untraced_certificate stall_untraced empty XHDFE_TEST_REDUCED_PCG_CUDA_JOINT=certificate
leg untraced_memory stall_untraced empty XHDFE_TEST_REDUCED_PCG_CUDA_JOINT=memory
leg grouped grouped kept
leg restarted restarted kept XHDFE_TEST_CUDA_CG_BREAKDOWN=1
leg maxiter maxiter empty
leg firststage firststage empty
leg isolation isolation kept
leg environment environment empty XHDFE_ORIGINAL_NORMAL_TILED=0 XHDFE_READY_RESIDENT_TEST=off
leg environment_zero environment empty XHDFE_ORIGINAL_NORMAL_TILED=0 XHDFE_READY_RESIDENT_TEST=0
leg budget budget empty XHDFE_TEST_READY_RESIDENT_BUDGET=1
leg late late empty XHDFE_TEST_READY_RESIDENT_LATE=1
leg budget_requested requested kept XHDFE_TEST_READY_RESIDENT_BUDGET=1
leg late_requested requested kept XHDFE_TEST_READY_RESIDENT_LATE=1
leg lockstep lockstep kept
leg null null empty
leg restart restart kept
leg certificate certificate empty XHDFE_TEST_REDUCED_PCG_CUDA_JOINT=certificate
leg trace trace kept
if [ -n "$CURVATURE" ]; then leg breakdown breakdown kept; fi
# A request of the controller keeps its receipt, and an automatic choice has one only with the trace.
lines device 'resident_test event=accepted mode=device selection=request ' 2
lines device 'selection=automatic' 0
lines budget_requested 'resident_dispatch event=published reason=budget ' 1
lines late_requested 'resident_dispatch event=published reason=late ' 1
lines lockstep 'mode=lockstep selection=request .* compared_stages=[1-9][0-9]* compared_partials=[1-9][0-9]* ' 1
lines lockstep 'resident_dispatch event=published reason=ceiling ' 1
lines lockstep 'resident_dispatch event=published reason=stall ' 1
lines restart 'event=cpu_joint decision=accepted .* reopened=[1-9][0-9]* .* null_columns=[1-9]' 1
# In the first of its two fits, a candidate that fails, whose directions start again there (new_start), and that passes
# at a later iteration. No column starts again in the second, without the null directions.
awk '/event=cpu_joint /{fit++}
     /reduced_cuda event=joint_verdict /{
       for (i = 3; i <= NF; i++) {split($i, f, "="); v[f[1]] = f[2]}
       c = v["col"]; k = v["k"] + 0
       if (v["new_start"] == 1 && fit != 1) wrong++
       if (v["new_start"] == 1 && v["candidate"] == 1 && v["passed"] == 0) again[c] = k
       if (fit == 1 && v["passed"] == 1 && (c in again) && k > again[c]) found++}
     END {exit !(fit == 2 && found && !wrong)}' "$OUT/restart/stderr.txt" || fail "restart: no column was read again, restarted and accepted later"
# Prepared and used in the fit that asks for the reuse, and in that one alone.
lines reuse 'label=gram_reuse_team prepared=1 ' 1
lines reuse 'label=gram_reuse_narrow used=1 ' 1
# Of the three fits with the profile, only the first, which has no group(), takes the means in one pass.
lines grouped 'label=intercept_means ' 1
# The two fits, each up to its total: the one that the CPU made again takes neither the means in one pass nor the sums of
# squares beside the cross-products. The next takes both, though the sums may have found nothing to overlap.
awk '/cpu_profile label=intercept_means /{means++}
     /cpu_profile label=fit_stats_beside /{beside++; if ($0 !~ / used=1 / && $0 !~ / used=0 .*reason=no_overlap /) wrong++}
     /cpu_profile label=fit_total /{n++; if (means + 0 != n - 1 || beside + 0 != n - 1) wrong++; means = beside = 0}
     END {exit !(n == 2 && !wrong)}' "$OUT/restarted/stderr.txt" || fail "restarted: the passes of the two fits are not those expected"
# Each lockstep solve of one group, with K searches and R replacements over U units of 4096 levels, compares 2 + 3K + R
# states and 8U(2 + 4K + 5R) partial sums; the receipt's extra memory, 336m + 320U bytes, gives the m levels.
awk '/resident_test event=accepted mode=lockstep /{
       for (i = 3; i <= NF; i++) {split($i, f, "="); v[f[1]] = f[2] + 0}
       K = v["search"]; R = v["replacement"]; n++
       U = v["compared_partials"]/(8*(2 + 4*K + 5*R)); m = (v["extra_device_bytes"] - 320*U)/336
       if (v["compared_stages"] != 2 + 3*K + R || U != int(U) || m != int(m) || U != int((m + 4095)/4096)) wrong++}
     END {exit !(n == 5 && !wrong)}' "$OUT/widths/stderr.txt" || fail "widths: the receipts do not add up"
# Two models, each with the host's controller, with the device's and with both: the same column and iteration.
if [ -n "$CURVATURE" ]; then
  awk '/status=declined reason=breakdown /{n++; sub(/.*reason=/, ""); sub(/ rel=.*/, ""); if (n % 3 != 1 && $0 != before) wrong++; before = $0}
       END {exit !(n == 6 && !wrong)}' "$OUT/breakdown/stderr.txt" || fail "breakdown: the controllers do not refuse alike"
fi
# A second attempt only where the tier stalls and the choice is eligible, and one final line in each fit: the published
# attempt's, or the first one's where the second is refused too.
lines stall_scope 'event=stall_retry' 0
lines stall_limits 'reduced_cuda event=stall_retry iterations=100 ' 2
lines stall_limits 'reduced_pcg event=final status=declined reason=ceiling .*iterations=99 ' 1
lines stall_limits 'reduced_pcg event=final status=accepted ' 2
lines stall_limits 'reduced_pcg event=final ' 3
# Two attempts refused: each fit has one final line, and it is that of the attempt that stalled, field by field.
for why in certificate memory; do
  lines "traced_$why" "event=stall_retry_declined reason=$why " 3
  awk '/event=joint_discarded /{if (first == "") {first = $0; sub(/.*event=joint_discarded /, "", first)}}
       /event=final /{n++; line = $0; sub(/.*event=final /, "", line)
         if (line != first || line !~ /^status=declined reason=stall column=[0-9]+ iterations=1[05]0 rel=.* backend=cuda seconds=[0-9]/) wrong++
         first = ""}
       END {exit !(n == 3 && !wrong)}' "$OUT/traced_$why/stderr.txt" || fail "traced_$why: a final line is not the first attempt's"
done
lines trace 'reduced_cuda event=stall_retry iterations=1[05]0 ' 1
lines trace 'reduced_pcg event=final status=accepted ' 4
lines trace 'reduced_pcg event=final ' 4
lines trace 'resident_test event=accepted mode=device selection=automatic ' 1
lines trace 'resident_test event=accepted mode=device selection=request ' 1
lines trace 'reduced_cuda event=cpu_joint decision=accepted .*selection=automatic ' 1
lines trace 'reduced_cuda event=cpu_joint decision=accepted .*selection=request ' 1
if [ "$status" -eq 0 ]; then echo "CUDA_AUTOMATIC_CONTRACT_PASS"; else echo "CUDA_AUTOMATIC_CONTRACT_FAIL"; fi
exit "$status"
