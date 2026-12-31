#!/bin/bash
# The Stata contract of phase 4 of the Stata-path plan
# (tests/stata/esample_marker_contract.do): the old package against the new one,
# every leg in a fresh stata-mp process and its own folder, stderr kept.
# Synthetic data only; every fit at 16 threads.
#
#   fit_old, fit_new   every case of the fit mode
#   fit_old2           the old package again: a difference from fit_old is noise
#   write_old/_new     the write through the marker on large data, with
#                      XHDFE_PROFILE_CPU=1 (parallel selection of the sample)
#   wser_old/_new      the same with XHDFE_PARALLEL_READ=0 (serial selection)
#   d12_old, d12_new   the validations moved before the outputs
# then, value by value, new against old (fit, write, wser, d12) and fit_old2
# against fit_old; the output each fit case displays, line by line; the D12
# error messages; and the positive controls (the marker line of the new ado,
# the parallel and serial selections of the sample).
# Never set OMP_THREAD_LIMIT for Stata legs: it breaks Stata-MP itself.
# Package E (E4, 15dec2026): a reference that already has the marker (2.42.0 and later; its xhdfe.ado prints the
# esample_marker line) is compared the same way, value by value and output by output, but the statements about the
# package before phase 4 do not apply to it: the d12 legs of both packages expect their outputs kept, the
# keepsingletons warning and the double error must behave the same in both, and the marker's positive control holds
# in both. In every pair the new package keeps the outputs on a collision of two output names (package C, C4: a late
# failure leaves the data as it was), where 2.42.0 and earlier altered them. The write legs read their XHDFE_*
# variables through optsettings(compatibility(environment)), set by the do-file: Stata ignores them otherwise (2.42.0
# included), so the profile lines of the controls below were not printed and both arms failed the controls.
# Package E (volta 2, Astra's round 14): the reference's outputs on a collision of two output names are kept since
# package C (C4), whose cleanup lists the names a call creates (xhdfe_created_vars in xhdfe.ado), and altered before
# it; that expectation follows package C's mark in the reference ado, not the marker of phase 4 (2.42.0 has the
# marker and alters them). The serial legs must show the serial selection itself (allowed=0 reason=switch_off
# select_team=1 on the three large fits), not merely the absence of the parallel one: an empty stderr fails.
# Package T (16dec2026): the write legs give a package with optsettings() their settings in EM_SETTINGS, which the
# do-file makes the session list (profile_cpu(on), and parallel_read(off) in the serial legs), in place of the
# compatibility mode, which they are not about; a reference without optsettings() (before 2.42.0) keeps the
# variables XHDFE_PROFILE_CPU=1 and XHDFE_PARALLEL_READ=0, which it reads. And the reference decides one output line:
# package H prints "xhdfe: no observations left for estimation ..." when the engine refuses an empty sample
# (rc 2001, the case err_single), which an earlier package (3b0a22415 included) does not; with such a reference
# that line is required in the new package's err_single case, absent from the reference's, and left out of the
# line by line comparison (the summary line says so); a reference with package H's mark compares everything.
# usage: esample_marker_contract.sh <old package stata dir> <new package stata dir> <new scratch dir>
set -u
OLD=${1:?old package stata directory}
NEW=${2:?new package stata directory}
OUT=${3:?new scratch directory}
REF_MARKER=0
grep -q "esample_marker" "$OLD/xhdfe.ado" && REF_MARKER=1
REF_COL=altered
grep -q "xhdfe_created_vars" "$OLD/xhdfe.ado" && REF_COL=kept
REF_SETTINGS=0
grep -q "OPTSETTINGS(string" "$OLD/xhdfe.ado" && REF_SETTINGS=1
REF_EMPTY=0
grep -q "rc' == 2001" "$OLD/xhdfe.ado" && REF_EMPTY=1
echo "reference: phase-4 marker=$REF_MARKER, outputs on a name collision $REF_COL (package C's mark)," \
  "optsettings()=$REF_SETTINGS, empty-sample message of package H=$REF_EMPTY"
STATA=${STATA:-stata-mp}
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/later_switches.sh"
if [ -e "$OUT" ]; then echo "refusing to reuse $OUT" >&2; exit 2; fi
mkdir -p "$OUT" && cp "$HERE/esample_marker_contract.do" "$HERE/later_additions.do" "$OUT/" && cd "$OUT" || exit 2
clean=(env -u XHDFE_SPARSE_RANK -u XHDFE_SPARSE_RANK_VERIFY -u XHDFE_PROFILE_CPU
       -u XHDFE_REDUCED_PCG -u XHDFE_REDUCED_PCG_TRACE -u XHDFE_TEST_REDUCED_PCG_DECLINE
       -u XHDFE_ABSORPTION_CACHE -u XHDFE_ABSORPTION_CACHE_MODE -u XHDFE_GPU_BACKEND
       -u XHDFE_SORTPRESERVE -u XHDFE_PARALLEL_READ -u XHDFE_FUSED_READ -u OMP_THREAD_LIMIT -u EM_SETTINGS)
status=0
fail() { echo "FAIL $*"; status=1; }
# leg <folder> <package> <env assignment>... -- <do-file arguments>...
leg() {
  local dir=$1 pkg=$2; shift 2
  local vars=()
  while [ "$1" != "--" ]; do vars+=("$1"); shift; done
  shift
  mkdir -p "$dir"
  ( cd "$dir" && "${clean[@]}" "XHDFE_STATA_ADOPATH=$pkg" "XH_LATER_SETTINGS=$(later_off "$pkg")" "${vars[@]}" \
      "$STATA" -q -b do \
      ../esample_marker_contract.do "$@" 2> stderr.txt )
  if grep -q "^EM_PASS" "$dir/esample_marker_contract.log"; then
    echo "PASS $dir"
  else
    fail "$dir"; tail -n 30 "$dir/esample_marker_contract.log"
  fi
}
leg fit_old "$OLD" -- fit
leg fit_new "$NEW" -- fit
leg fit_old2 "$OLD" -- fit
PROFILE=("EM_SETTINGS=profile_cpu(on)")
SERIAL=("EM_SETTINGS=profile_cpu(on) parallel_read(off)")
OLD_PROFILE=("${PROFILE[@]}"); OLD_SERIAL=("${SERIAL[@]}")
if [ "$REF_SETTINGS" -eq 0 ]; then OLD_PROFILE=(XHDFE_PROFILE_CPU=1); OLD_SERIAL=(XHDFE_PROFILE_CPU=1 XHDFE_PARALLEL_READ=0); fi
leg write_old "$OLD" "${OLD_PROFILE[@]}" -- write
leg write_new "$NEW" "${PROFILE[@]}" -- write
leg wser_old "$OLD" "${OLD_SERIAL[@]}" -- write
leg wser_new "$NEW" "${SERIAL[@]}" -- write
if [ "$REF_MARKER" -eq 1 ]; then leg d12_old "$OLD" -- d12 kept "$REF_COL"; else leg d12_old "$OLD" -- d12 altered "$REF_COL"; fi
leg d12_new "$NEW" -- d12 kept kept
leg cmp_fit "$NEW" -- compare fit_new fit_old
leg cmp_noise "$OLD" -- compare fit_old2 fit_old
leg cmp_write "$NEW" -- compare write_new write_old
leg cmp_wser "$NEW" -- compare wser_new wser_old
if [ "$REF_MARKER" -eq 1 ]; then leg cmp_d12 "$NEW" -- d12compare d12_new d12_old marker "$REF_COL"
else leg cmp_d12 "$NEW" -- d12compare d12_new d12_old none "$REF_COL"; fi

# What each fit case displays, line by line (the program's own commands are not
# echoed inside a program, so a segment holds the case's output only).
segments() { awk '/^EM_CASE_BEGIN /{on=1} on{print} /^EM_CASE_END /{on=0}' "$1" | later_messages; }
# The same of the reference, whose header may be that of a package before 27dec2026 (later_header).
reference_segments() { segments "$1" | later_header; }
# Only the old display of the vanished level can differ. Keep the blank
# line after the note and every other line, including the other cases.
singletons_reference() {
  reference_segments "$1" | awk '
    /^EM_CASE_BEGIN / { active = ($2 == "fv_gone_singletons") }
    active && $0 == "note: 8o.cat3 is probably collinear with the fixed effects (all partialled-out values are close to zero; tol = 1.0e-09)" {
      notes++; next
    }
    active && $0 == "          8  |          0  (empty)" { rows++; next }
    { print }
    /^EM_CASE_END / { active = 0 }
    END { if (notes != rows || notes > 1) print "EM_INVALID_SINGLETON_REFERENCE" }'
}
# Package T: package H's message in the case err_single, when the reference predates it (see above).
EMPTY_MSG="xhdfe: no observations left for estimation (all observations may have been dropped as singletons)"
case_lines() { awk -v c="$2" '$0 == "EM_CASE_BEGIN " c {on=1} on{print} index($0, "EM_CASE_END " c " ") == 1 {on=0}' "$1"; }
without_empty() {
  awk -v m="$EMPTY_MSG" '/^EM_CASE_BEGIN /{on=1; c=$2} on && !(c == "err_single" && $0 == m) {print} /^EM_CASE_END /{on=0}' "$1" |
    later_messages
}
new_segments=segments
note=""
if [ "$REF_EMPTY" -eq 0 ]; then
  a=$(case_lines fit_new/esample_marker_contract.log err_single | grep -cxF "$EMPTY_MSG")
  b=$(case_lines fit_old/esample_marker_contract.log err_single | grep -cxF "$EMPTY_MSG")
  if [ "$a" -ne 1 ] || [ "$b" -ne 0 ]; then
    fail "err_single: package H's empty-sample message $a time(s) in the new package (want 1), $b in the reference (want 0)"
  fi
  new_segments=without_empty
  note="; err_single without package H's empty-sample message, which the reference predates"
fi
if case_lines fit_new/esample_marker_contract.log fv_gone_singletons | grep -Eq '8o\.cat3|^ +8 +\|'; then
  fail "fv_gone_singletons: the new package displayed the vanished level"
fi
for pair in "fit_new fit_old" "fit_old2 fit_old"; do
  set -- $pair
  show=reference_segments; reference=reference_segments; extra=""
  [ "$1" = fit_new ] && { show=$new_segments; reference=singletons_reference; extra=$note; }
  if diff <("$show" "$1/esample_marker_contract.log") <("$reference" "$2/esample_marker_contract.log") \
       > "output_$1_vs_$2.diff"; then
    echo "PASS output $1 = $2 ($(segments "$1/esample_marker_contract.log" | grep -c '^EM_CASE_END') cases$extra)"
  else
    fail "output $1 != $2 (output_$1_vs_$2.diff)"; head -n 20 "output_$1_vs_$2.diff"
  fi
done

# D12 messages: the same text and rc in both packages, once the lines of the
# outputs the old package created ("missing values generated") are set aside;
# the two declared changes are written out.
d12seg() {
  awk -v t="$2" '$0 == "EM_D12_BEGIN " t {on=1} on {print} index($0, "EM_D12_END " t " ") == 1 {on=0}' \
    "$1/esample_marker_contract.log" | grep -v "missing values generated)$"
}
for t in c01 c02 c03 c04 c05 c06 c07 c08 c09 c10 c11 c12 c13 c14 c15 c16 col; do
  a=$(d12seg d12_new "$t"); b=$(d12seg d12_old "$t")
  if [ -z "$a" ] || [ "$a" != "$b" ]; then
    fail "d12 $t message"; echo "new: $a"; echo "old: $b"
  fi
done
# Each case reaches its own guard (not, say, a repeated option).
while IFS='|' read -r t msg; do
  grep -qF "$msg" <(d12seg d12_new "$t") || fail "d12 $t: expected the message: $msg"
done <<'EOF'
c01|convergence() must be auto, normchange, reghdfe, or both
c02|numthreads() must be >= 0
c03|defaultthreads() must be >= 0
c04|maxthreads() must be >= 0
c05|minparallelrows() must be positive
c06|targetrowsperthread() must be >= 0
c07|statstyle() must be reghdfe or legacy
c08|tolerancemode() must be xhdfe-fast, reghdfe-comparable, or strict-residual
c09|gpubackend() must be one of cpu, cuda, or metal
c10|mobilityprofile path cannot contain ';'
c11|absorptioncachemode() must be off, auto, read, or write
c12|absorptioncache path cannot contain ';'
c13|fescachemode() must be off, auto, read, or write
c14|festructurecache cannot be combined with fescache()
c15|fescachemode() requires fescache() or festructurecache
c16|festructurecache path cannot contain ';'
EOF
: > d12_declared.txt
for t in dbl kws; do
  { echo "== $t new"; d12seg d12_new "$t"; echo "== $t old"; d12seg d12_old "$t"; } >> d12_declared.txt
done
grep -q "WARNING: Singleton observations not dropped" <(d12seg d12_new kws) \
  && fail "d12 kws: the new package printed the keepsingletons warning before the option error"
grep -q "rc=198" <(d12seg d12_new dbl) || fail "d12 dbl: the new package should stop with rc 198"
if [ "$REF_MARKER" -eq 1 ]; then
  # Both packages after phase 4: no declared change between them.
  for t in dbl kws; do
    a=$(d12seg d12_new "$t"); b=$(d12seg d12_old "$t")
    if [ -z "$a" ] || [ "$a" != "$b" ]; then fail "d12 $t: the two packages differ"; fi
  done
else
  grep -q "WARNING: Singleton observations not dropped" <(d12seg d12_old kws) \
    || fail "d12 kws: the old package should print the keepsingletons warning first"
  grep -q "rc=110" <(d12seg d12_old dbl) || fail "d12 dbl: the old package should stop with rc 110"
fi
echo "d12 messages compared; declared changes in d12_declared.txt"

# Positive controls: the new ado posts touse itself on the three ordinary fits
# and keeps a separate marker in group() mode; the old ado prints no such line.
n1=$(grep -c "^ado_profile label=esample_marker same_as_touse=1$" write_new/esample_marker_contract.log)
n0=$(grep -c "^ado_profile label=esample_marker same_as_touse=0$" write_new/esample_marker_contract.log)
[ "$n1" -eq 3 ] && [ "$n0" -eq 1 ] || fail "control: same_as_touse=1 x$n1 (want 3), =0 x$n0 (want 1)"
if [ "$REF_MARKER" -eq 1 ]; then
  m1=$(grep -c "^ado_profile label=esample_marker same_as_touse=1$" write_old/esample_marker_contract.log)
  m0=$(grep -c "^ado_profile label=esample_marker same_as_touse=0$" write_old/esample_marker_contract.log)
  [ "$m1" -eq 3 ] && [ "$m0" -eq 1 ] || fail "control (reference): same_as_touse=1 x$m1 (want 3), =0 x$m0 (want 1)"
else
  grep -q "label=esample_marker" write_old/esample_marker_contract.log \
    && fail "control: the old package printed an esample_marker line"
fi
# The sample selected in parallel (16 workers, no fallback) on the three large
# fits by default, and never with the parallel read off (parallel_read(off), or XHDFE_PARALLEL_READ=0 for a
# reference without optsettings()).
for l in write_old write_new; do
  np=$(grep -c "label=read_parallel_mode allowed=1 .*select_team=16 select_fallback=0 " "$l/stderr.txt")
  [ "$np" -ge 3 ] || fail "control $l: parallel selection on $np large fits (want 3)"
done
for l in wser_old wser_new; do
  grep -q "label=read_parallel_mode allowed=1" "$l/stderr.txt" \
    && fail "control $l: parallel read allowed with the parallel read off"
  ns=$(grep -c "label=read_parallel_mode allowed=0 reason=switch_off select_team=1 " "$l/stderr.txt")
  [ "$ns" -ge 3 ] || fail "control $l: serial selection (switch_off) shown on $ns large fits (want 3)"
done
grep -h "^EM_WRITE " write_new/esample_marker_contract.log wser_new/esample_marker_contract.log
if [ "$status" -eq 0 ]; then echo "EM_CONTRACT_PASS"; else echo "EM_CONTRACT_FAIL"; fi
exit "$status"
