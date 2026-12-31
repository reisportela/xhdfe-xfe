#!/bin/bash
# The Stata contract of phase 3 of the Stata-path plan
# (tests/stata/wide_id_read_contract.do): the old package against the new one,
# every leg in a fresh stata-mp process and its own folder, with
# profile_cpu(on) and stderr kept. Synthetic data only.
#
#   old        the reference package (originally the package of the previous phase)
#   new        the new package
#   off        the new package with wide_id_read(off) (today's column reader)
#   anomaly    the new package with XHDFE_TEST_WIDE_ID_READ_ANOMALY=1: the team
#              read marks an anomaly after writing block 1, and is discarded
#   fusedoff   the new package with fused_read(off)
#   paroff     the new package with parallel_read(off)
#   nopretouch the new package with parallel_read_pretouch(off) (the workers
#              touch the pages of the pairs and codes first)
# then every leg against old, value by value; the input fingerprint of every
# fit identical in every leg (it covers the codes of every identifier); the
# output of every case (the refusals' messages) line by line; and the positive
# controls: which reader took each wide column in each leg.
# Never set OMP_THREAD_LIMIT for Stata legs: it breaks Stata-MP itself.
# usage: wide_id_read_contract.sh <old package stata dir> <new package stata dir> <new scratch dir>
set -u
OLD=${1:?old package stata directory}
NEW=${2:?new package stata directory}
OUT=${3:?new scratch directory}
STATA=${STATA:-stata-mp}
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/later_switches.sh"
if [ -e "$OUT" ]; then echo "refusing to reuse $OUT" >&2; exit 2; fi
mkdir -p "$OUT" && cp "$HERE/wide_id_read_contract.do" "$HERE/later_additions.do" "$OUT/" && cd "$OUT" || exit 2
clean=(env -u XHDFE_SPARSE_RANK -u XHDFE_SPARSE_RANK_VERIFY -u XHDFE_PROFILE_CPU
       -u XHDFE_REDUCED_PCG -u XHDFE_REDUCED_PCG_TRACE -u XHDFE_TEST_REDUCED_PCG_DECLINE
       -u XHDFE_ABSORPTION_CACHE -u XHDFE_ABSORPTION_CACHE_MODE -u XHDFE_GPU_BACKEND
       -u XHDFE_SORTPRESERVE -u XHDFE_PARALLEL_READ -u XHDFE_PARALLEL_READ_MIN_VALUES
       -u XHDFE_FUSED_READ -u XHDFE_WIDE_ID_READ -u XHDFE_TEST_WIDE_ID_READ_ANOMALY
       -u XHDFE_PARALLEL_READ_PRETOUCH -u WR_SETTINGS -u OMP_THREAD_LIMIT)
status=0
fail() { echo "FAIL $*"; status=1; }
# leg <folder> <package> <env assignment>... -- <do-file arguments>...
# Package T (16dec2026): xhdfe reads its switches from the fit's settings, not from the process environment (outside
# compatibility(environment)); each leg's settings go to the do-file in WR_SETTINGS, which puts them in the session
# list of every fit (both packages must have optsettings()). The test hook XHDFE_TEST_WIDE_ID_READ_ANOMALY stays in
# the environment of the anomaly leg. A reference with phase 3 runs every leg that switches the read path off or
# makes it fail with the same settings (old_<leg>), and each leg is compared with its own on everything; against a
# reference from before phase 3, those legs are compared with old on every estimate, the sample, the saved outputs
# and the data, but not on the diagnostics of the path they change (the e(opt_*) macros and matrices, the e(read_*)
# results and e(threads_used)/e(parallel_workers_active): scope results).
leg() {
  local dir=$1 pkg=$2; shift 2
  local vars=()
  while [ "$1" != "--" ]; do vars+=("$1"); shift; done
  shift
  mkdir -p "$dir"
  ( cd "$dir" && "${clean[@]}" "XHDFE_STATA_ADOPATH=$pkg" "WR_SETTINGS=profile_cpu(on)" \
      "XH_LATER_SETTINGS=$(later_off "$pkg")" "${vars[@]}" \
      "$STATA" -q -b do ../wide_id_read_contract.do "$@" 2> stderr.txt )
  if grep -q "^WR_PASS" "$dir/wide_id_read_contract.log"; then
    echo "PASS $dir"
  else
    fail "$dir"; tail -n 30 "$dir/wide_id_read_contract.log"
  fi
}
legs="new off anomaly fusedoff paroff nopretouch"
# The settings (or the test hook) of each leg that switches the read path off or makes it fail.
leg_vars() {
  case "$1" in
    off) echo "WR_SETTINGS=profile_cpu(on) wide_id_read(off)" ;;
    anomaly) echo "XHDFE_TEST_WIDE_ID_READ_ANOMALY=1" ;;
    fusedoff) echo "WR_SETTINGS=profile_cpu(on) fused_read(off)" ;;
    paroff) echo "WR_SETTINGS=profile_cpu(on) parallel_read(off)" ;;
    nopretouch) echo "WR_SETTINGS=profile_cpu(on) parallel_read_pretouch(off)" ;;
  esac
}
leg old "$OLD" -- fit
leg new "$NEW" -- fit
for l in off anomaly fusedoff paroff nopretouch; do
  leg "$l" "$NEW" "$(leg_vars "$l")" -- fit
done
# A reference with phase 3 (it prints wide_id_read lines) runs each of those legs too, with the same settings, and
# every leg is compared with its own reference leg on everything. Against a reference from before phase 3, which has
# no such switch, those legs are compared with old on every estimate, the sample, the saved outputs and the data, but
# not on the diagnostics of the read path they change (scope results).
ref_phase3=0
grep -q "label=wide_id_read" old/stderr.txt && ref_phase3=1
for l in $legs; do
  if [ "$l" = new ]; then
    leg "cmp_$l" "$NEW" -- compare new old all
  elif [ "$ref_phase3" = 1 ]; then
    leg "old_$l" "$OLD" "$(leg_vars "$l")" -- fit
    leg "cmp_$l" "$NEW" -- compare "$l" "old_$l" all
  else
    leg "cmp_$l" "$NEW" -- compare "$l" old results
  fi
done

# Every input as the estimator received it, codes included, fit by fit.
grep -o 'label=input_digest value=[0-9]*' old/stderr.txt > old/digests.txt
nd=$(wc -l < old/digests.txt)
[ "$nd" -ge 14 ] || fail "input digests: only $nd in the old leg"
for l in $legs; do
  grep -o 'label=input_digest value=[0-9]*' "$l/stderr.txt" > "$l/digests.txt"
  cmp -s old/digests.txt "$l/digests.txt" || fail "input digests of $l differ from old"
done
echo "input digests: $nd fits, identical in every leg"

# What each case displays (the refusals' messages), line by line, without the
# ado's profile lines.
segments() {
  awk '/^WR_CASE_BEGIN /{on=1} on{print} /^WR_CASE_END /{on=0}' "$1" | grep -v '^ado_profile ' | later_messages |
    sed -E 's/converged in [0-9,]+ iterations/converged in * iterations/'  # e(iterations) is compared above
}
# The reference's header may be that of a package before 27dec2026 (later_header).
for l in $legs; do
  diff <(segments old/wide_id_read_contract.log | later_header) <(segments "$l/wide_id_read_contract.log") \
    > "output_${l}_vs_old.diff" || fail "output of $l differs from old (output_${l}_vs_old.diff)"
done
echo "displayed output compared: $(segments old/wide_id_read_contract.log | grep -c '^WR_CASE_END') cases"

# Positive controls. The wide columns of the large fits at 16 and 24 threads and
# in automatic mode, read on the team in the new leg: fe_wide, cl_wide,
# fe_cl_wide (two columns), dup, float, negative, fraction, late, ifin, outputs
# (two columns), tauto, t24 and the individual() column of ind give 15. A
# serial first pass leaves the column to its reader: t1, small (two columns)
# and the four refusals (the parallel pass meets the invalid identifier, the
# serial one stops reading the column at its first wide value) give 7.
count() { grep -c "label=wide_id_read .*$2" "$1/stderr.txt"; }
nt=$(count new 'path=team reason=done ')
[ "$nt" -eq 15 ] || fail "control new: $nt columns read on the team (want 15)"
# The ind fit is the only one with more than 600 000 rows.
nind=$(grep "label=wide_id_read what=fes .*path=team reason=done " new/stderr.txt |
       awk -F'rows=' '{split($2, a, " "); if (a[1] + 0 > 600000) n++} END {print n + 0}')
[ "$nind" -eq 1 ] || fail "control new: the individual() column of ind was not read on the team"
ns=$(count new 'path=column_reader reason=serial_first_pass ')
[ "$ns" -eq 7 ] || fail "control new: $ns columns left after a serial first pass (want 7)"
[ "$(count new 'path=column_reader reason=\(anomaly\|exception\|empty\|serial_team\) ')" -eq 0 ] \
  || fail "control new: a team read failed"
[ "$(count off 'path=team ')" -eq 0 ] || fail "control off: a column was read on the team"
[ "$(count off 'reason=switch_off ')" -eq 15 ] || fail "control off: switch_off on $(count off 'reason=switch_off ') columns (want 15)"
[ "$(count nopretouch 'path=team reason=done ')" -eq 15 ] || fail "control nopretouch: team reads"
# The four refusals went through the parallel pass, which met the invalid
# identifier and was discarded (then the serial pass, then the column reader).
# The first read of the whole frame of checkedread(auto), new in 2.44, is also
# discarded at a wide identifier; it is another pass and is not counted here.
for l in old new; do
  nd=$(grep "label=read_parallel_mode .* read=0 .*fallback=1 " "$l/stderr.txt" | grep -vc "select_reason=checked_whole_frame ")
  [ "$nd" -eq 4 ] || fail "control $l: $nd discarded parallel passes (want 4: the refusals)"
done
[ "$(count anomaly 'path=team ')" -eq 0 ] || fail "control anomaly: a column was read on the team"
[ "$(count anomaly 'reason=test_anomaly ')" -eq 15 ] \
  || fail "control anomaly: test_anomaly on $(count anomaly 'reason=test_anomaly ') columns (want 15)"
for l in fusedoff paroff; do
  [ "$(count "$l" 'path=team ')" -eq 0 ] || fail "control $l: a column was read on the team"
done
# Package T (16dec2026): a reference with phase 3 prints its own wide_id_read lines, which must then be new's; a
# reference from before it prints none.
wide_lines() {  # what, var, path, reason, team and rows of each wide_id_read line (the worker counts may vary)
  grep -o 'label=wide_id_read what=[^ ]* var=[^ ]* path=[^ ]* reason=[^ ]* team=[^ ]*' "$1" | sort | uniq -c
}
if grep -q "label=wide_id_read" old/stderr.txt; then
  echo "reference package: phase 3 present (wide_id_read lines in old)"
  [ "$(wide_lines old/stderr.txt)" = "$(wide_lines new/stderr.txt)" ] ||
    fail "control old: the reference's wide_id_read lines differ from new's"
fi
echo "controls: new team=$nt serial_first_pass=$ns; off switch_off=$(count off 'reason=switch_off '); anomaly test_anomaly=$(count anomaly 'reason=test_anomaly ')"
if [ "$status" -eq 0 ]; then echo "WR_CONTRACT_PASS"; else echo "WR_CONTRACT_FAIL"; fi
exit "$status"
