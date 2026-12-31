#!/bin/bash
# The Stata contract of phase 2 of the Stata-path plan
# (tests/stata/shared_fe_coding_contract.do): the old package against the new
# one, every leg in a fresh stata-mp process and its own folder, with the profile
# on (profile_cpu(on)) and stderr kept. Synthetic data only.
#
#   old, new     the reference package and the new one (originally the package of
#                the previous phase)
#   off          the new package with shared_fe_coding(off) (the certificate
#                numbers the identifiers again)
#   verify       the new package with XHDFE_SPARSE_RANK_VERIFY=1 (every indexer
#                taken over is compared with build_indexer_team())
#   old_<stage>, new_<stage>
#                the tier forced to decline at each stage
#                (XHDFE_TEST_REDUCED_PCG_DECLINE), on the tier_t16 case
# then every leg against old (and new_<stage> against old_<stage>), value by
# value, threads_used and parallel_workers_active included; and the positive
# controls: one "site=cert_shared" line per effect of every tier certificate,
# path=codes reason=rank or path=remap reason=holes (path=build before e6c62fe09)
# by range and levels, none in off and the
# fits without the tier, an ok=1 verify line per taken indexer.
# Package T (16dec2026): xhdfe reads its switches from the fit's settings, not from
# the process environment (outside compatibility(environment)). Each leg's settings
# go to the do-file in SF_SETTINGS (profile_cpu(on) reduced_pcg_trace(1)
# reduced_pcg_chat_stop(off) in every leg, shared_fe_coding(off) in off), which
# puts them in the session list of every fit; both packages must have
# optsettings(). The test hooks XHDFE_SPARSE_RANK_VERIFY and
# XHDFE_TEST_REDUCED_PCG_DECLINE, outside the settings catalogue, stay in the
# environment of their legs. A reference package that already has phase 2 prints
# its own site=cert_shared lines: they must then be those of new, leg by leg, and
# it runs the off and verify legs too (old_off, old_verify), each compared with
# its new twin on everything; a reference from before phase 2 must print none,
# and the off and verify legs are compared with old on every result but the
# e(opt_*) macros and matrices, which record the leg's own settings (scope
# results).
# Never set OMP_THREAD_LIMIT for Stata legs: it breaks Stata-MP itself.
# usage: shared_fe_coding_contract.sh <old package stata dir> <new package stata dir> <new scratch dir>
set -u
OLD=${1:?old package stata directory}
NEW=${2:?new package stata directory}
OUT=${3:?new scratch directory}
STATA=${STATA:-stata-mp}
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/later_switches.sh"
if [ -e "$OUT" ]; then echo "refusing to reuse $OUT" >&2; exit 2; fi
mkdir -p "$OUT" && cp "$HERE/shared_fe_coding_contract.do" "$HERE/later_additions.do" "$OUT/" && cd "$OUT" || exit 2
# The old package predates D10, so every leg runs with D10 off
# (reduced_pcg_chat_stop(off)); D10 has its own contracts.
clean=(env -u XHDFE_SPARSE_RANK -u XHDFE_SPARSE_RANK_VERIFY -u XHDFE_PROFILE_CPU
       -u XHDFE_REDUCED_PCG -u XHDFE_REDUCED_PCG_TRACE -u XHDFE_TEST_REDUCED_PCG_DECLINE
       -u XHDFE_ABSORPTION_CACHE -u XHDFE_ABSORPTION_CACHE_MODE -u XHDFE_GPU_BACKEND
       -u XHDFE_SHARED_FE_CODING -u XHDFE_REDUCED_PCG_CHAT_STOP -u SF_SETTINGS -u OMP_THREAD_LIMIT)
every="profile_cpu(on) reduced_pcg_trace(1) reduced_pcg_chat_stop(off)"
status=0
fail() { echo "FAIL $*"; status=1; }
# leg <folder> <package> <env assignment>... -- <do-file arguments>...
leg() {
  local dir=$1 pkg=$2; shift 2
  local vars=()
  while [ "$1" != "--" ]; do vars+=("$1"); shift; done
  shift
  mkdir -p "$dir"
  ( cd "$dir" && "${clean[@]}" "XHDFE_STATA_ADOPATH=$pkg" "SF_SETTINGS=$every" \
      "XH_LATER_SETTINGS=$(later_off "$pkg")" \
      "${vars[@]}" "$STATA" -q -b do ../shared_fe_coding_contract.do "$@" 2> stderr.txt )
  if grep -q "^SF_PASS" "$dir/shared_fe_coding_contract.log"; then
    echo "PASS $dir"
  else
    fail "$dir"; tail -n 30 "$dir/shared_fe_coding_contract.log"
  fi
}
stages="geometry iterate residuals certificate bad_alloc"
leg old "$OLD" -- fit
leg new "$NEW" -- fit
leg off "$NEW" "SF_SETTINGS=$every shared_fe_coding(off)" -- fit
leg verify "$NEW" XHDFE_SPARSE_RANK_VERIFY=1 -- fit
for s in $stages; do
  leg "old_$s" "$OLD" XHDFE_TEST_REDUCED_PCG_DECLINE=$s -- decline
  leg "new_$s" "$NEW" XHDFE_TEST_REDUCED_PCG_DECLINE=$s -- decline
done
leg cmp_new "$NEW" -- compare new old all
# Package T (16dec2026): a reference with phase 2 (its fit prints cert_shared lines) runs the off and verify legs
# too, with the same settings, and each is compared with its own on everything; against a reference from before
# phase 2, which has no such switch, they are compared with old on every result but the e(opt_*) macros and
# matrices, which record the leg's own settings (scope results).
ref_phase2=0
grep -q "site=cert_shared" old/stderr.txt && ref_phase2=1
if [ "$ref_phase2" = 1 ]; then
  leg old_off "$OLD" "SF_SETTINGS=$every shared_fe_coding(off)" -- fit
  leg old_verify "$OLD" XHDFE_SPARSE_RANK_VERIFY=1 -- fit
  for l in off verify; do
    leg "cmp_$l" "$NEW" -- compare "$l" "old_$l" all
  done
else
  for l in off verify; do
    leg "cmp_$l" "$NEW" -- compare "$l" old results
  done
fi
for s in $stages; do
  leg "cmp_$s" "$NEW" -- compare "new_$s" "old_$s"
done

# The tier's decision in every leg: accepted in the tier fits of fit mode,
# declined at the forced stage in the decline legs.
for l in old new off verify; do
  na=$(grep -c "reduced_pcg event=final status=accepted" "$l/stderr.txt")
  [ "$na" -eq 8 ] || fail "tier: $na accepted fits in $l (want 8: six teams, sorted, boundary)"
done
for s in $stages; do
  for l in old new; do
    grep -q "reduced_pcg event=final status=declined" "${l}_$s/stderr.txt" || fail "tier: ${l}_$s did not decline"
  done
done

# Positive controls: one line per effect of each tier certificate.
lines() { grep -o "site=cert_shared path=[a-z]* reason=[a-z]* n=[0-9]* range=[0-9]* levels=[0-9]*" "$1/stderr.txt" |
          sed 's/ n=[0-9]*//' | sort | uniq -c | sed 's/^ *//'; }
# Package T (16dec2026): since e6c62fe09 (4dec2026) the certificate remaps the codes of an effect with holes
# (path=remap) instead of building its indexer again (path=build), and the verifier checks those indexers too.
expect_new=$(printf '%s\n' \
  "1 site=cert_shared path=remap reason=holes range=101 levels=91" \
  "7 site=cert_shared path=remap reason=holes range=1000 levels=900" \
  "1 site=cert_shared path=codes reason=rank range=101 levels=90" \
  "7 site=cert_shared path=codes reason=rank range=1000 levels=890" \
  "7 site=cert_shared path=codes reason=rank range=3479914 levels=40000" \
  "1 site=cert_shared path=codes reason=rank range=400000 levels=40000" \
  "1 site=cert_shared path=codes reason=rank range=400001 levels=40000" \
  "7 site=cert_shared path=codes reason=rank range=500 levels=500" | sort)
for l in new verify; do
  got=$(lines "$l" | sort)
  [ "$got" = "$expect_new" ] || { fail "control $l: cert_shared lines differ"; diff <(echo "$expect_new") <(echo "$got"); }
done
[ -z "$(lines off)" ] || fail "control off: cert_shared lines in off"
if [ "$ref_phase2" = 1 ]; then
  [ -z "$(lines old_off)" ] || fail "control old_off: cert_shared lines in the reference's off leg"
fi
# Package T (16dec2026): a reference with phase 2 (its fit leg prints cert_shared lines) must print those of new in
# every leg; a reference from before it, none.
old_has_phase2=0
[ -n "$(lines old)" ] && old_has_phase2=1
echo "reference package: phase 2 $([ "$old_has_phase2" = 1 ] && echo present || echo absent) (cert_shared lines in old)"
if [ "$old_has_phase2" = 1 ]; then
  [ "$(lines old | sort)" = "$(lines new | sort)" ] || { fail "control old: cert_shared lines differ from new's"; }
fi
nv=$(grep -c "label=sparse_rank_verify site=cert_shared ok=1" verify/stderr.txt)
[ "$nv" -eq 32 ] || fail "control verify: $nv cert_shared ok=1 lines (want 32, one per indexer taken over: 24 by rank, 8 remapped)"
grep -q "label=sparse_rank_verify.* ok=0" verify/stderr.txt && fail "verify: the verifier found a difference"
for s in $stages; do
  n=$(lines "new_$s" | awk '{n += $1} END {print n + 0}')
  want=0; [ "$s" = certificate ] && want=4
  [ "$n" -eq "$want" ] || fail "control new_$s: $n cert_shared lines (want $want)"
  if [ "$old_has_phase2" = 1 ]; then
    [ "$(lines "old_$s")" = "$(lines "new_$s")" ] || fail "control old_$s: cert_shared lines differ from new_$s's"
  else
    [ -z "$(lines "old_$s")" ] || fail "control old_$s: cert_shared lines"
  fi
done
echo "controls: new $(lines new | awk '{n += $1} END {print n + 0}') lines, verify ok=1 $nv"
if [ "$status" -eq 0 ]; then echo "SF_CONTRACT_PASS"; else echo "SF_CONTRACT_FAIL"; fi
exit "$status"
