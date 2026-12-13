#!/bin/bash
# The Stata contract of the suppressed display (D1, 6 December 2026; by
# default, chosen by the option quietdisplay(on|off) and not by the
# environment, since the second order of that day;
# tests/stata/quiet_display_contract.do): with its output suppressed, xhdfe
# computes the results of ereturn display directly. Every leg runs in a fresh
# stata-mp process and its own folder, stderr kept:
#
#   A   the new package by default (the shortcut where it applies)
#   N   the new package with an explicit quietdisplay(on) (cases fe2, replay)
#   O   the new package with quietdisplay(off) on every fit and replay
#   E0  the new package by default, XHDFE_QUIET_DISPLAY=0 in the environment
#   E1  the new package by default, XHDFE_QUIET_DISPLAY=1 in the environment
#   R   the reference package (today's), default environment
#
# then, case by case, the delimited outputs of the legs byte for byte against
# R: the r(), s() and e() of the fits (return list, all; sreturn list, with a
# sentinel in s() before each fit and replay; ereturn list, all; every scalar
# and matrix in %21x), xhdfe under bootstrap, jackknife, collect: bootstrap and
# simulate, the collect and etable outputs under the collect prefix and after a
# quiet fit whose results collect get gathers, table with two command() options
# (among them a first command that displays nothing and clears s()), the
# warnings under quietly and the visible output. O and N are compared after
# deleting " quietdisplay(off)" or " quietdisplay(on)", which their e(cmdline)
# records (checked present there). Whether Stata's table program was loaded in
# each process tells which display ran: in A, N, E0 and E1 not where the
# shortcut applies, and in O whenever it is in R.
# QD_SECTIONS lists the sections to run (default: fit prefix collect table warn
# visible); QD_FIT_ONLY=1 is QD_SECTIONS=fit, and QD_FIT_CASES limits the fit
# section to the cases it lists (both used for negative controls).
# The shortcut runs only on the Stata builds _xhdfe_quiet_ok lists as tested:
# on another build every A control of a shortcut case fails (the table program
# is loaded), which is the signal to repeat this contract there before adding
# it. Never set OMP_THREAD_LIMIT for Stata legs: it breaks Stata-MP itself.
# STATA_LOCK, when set, is a lock file each Stata leg holds with flock.
# usage: quiet_display_contract.sh <new package stata dir> <reference package stata dir> <new scratch dir>
set -u
NEW=${1:?new package stata directory}
REF=${2:?reference package stata directory}
OUT=${3:?new scratch directory}
STATA=${STATA:-stata-mp}
SECTIONS=${QD_SECTIONS:-fit prefix collect table warn visible}
if [ "${QD_FIT_ONLY:-0}" == "1" ]; then SECTIONS=fit; fi
HERE=$(cd "$(dirname "$0")" && pwd)
if [ -e "$OUT" ]; then echo "refusing to reuse $OUT" >&2; exit 2; fi
mkdir -p "$OUT" && cp "$HERE/quiet_display_contract.do" "$OUT/" && cd "$OUT" || exit 2
clean=(env -u XHDFE_QUIET_DISPLAY -u XHDFE_PROFILE_CPU -u XHDFE_GPU_BACKEND -u XHDFE_SORTPRESERVE
       -u XHDFE_REDUCED_PCG -u XHDFE_ABSORPTION_CACHE -u XHDFE_ABSORPTION_CACHE_MODE -u OMP_THREAD_LIMIT)
lock=()
if [ -n "${STATA_LOCK:-}" ]; then lock=(flock "$STATA_LOCK"); fi
OFF="quietdisplay(off)"
ON="quietdisplay(on)"
status=0
fail() { echo "FAIL $*"; status=1; }
section() { [[ " $SECTIONS " == *" $1 "* ]]; }
# leg <folder> <package> <env assignment>... -- <do-file arguments>...
leg() {
  local dir=$1 pkg=$2; shift 2
  local vars=()
  while [ "$1" != "--" ]; do vars+=("$1"); shift; done
  shift
  mkdir -p "$dir"
  ( cd "$dir" && "${lock[@]}" "${clean[@]}" "XHDFE_STATA_ADOPATH=$pkg" "${vars[@]}" "$STATA" -q -b do \
      ../quiet_display_contract.do "$@" 2> stderr.txt )
  local log="$dir/quiet_display_contract.log"
  if ! grep -q "^QD_DONE" "$log" || grep -q "^r([0-9]*);" "$log"; then
    fail "$dir did not complete"; tail -n 20 "$log"
  fi
  # The leg ran with the environment and the option it names, and no other.
  local want_env="" want_opt=""
  case "$dir" in E0_*) want_env=0 ;; E1_*) want_env=1 ;; O_*) want_opt=$OFF ;; N_*) want_opt=$ON ;; esac
  grep -qxF "QD_LEG env=[$want_env] opt=[$want_opt]" "$log" || fail "$dir: leg setting $(grep '^QD_LEG ' "$log")"
}
raw() { awk -v t="$2" '$0 == "QD_BEGIN " t {on=1} on {print} $0 == "QD_END " t {on=0}' "$1/quiet_display_contract.log"; }
# Only the new optimisation entries are compared separately, so a pre-schema
# reference still compares every result it posted.
seg() {
  case "$1" in
    O_*) raw "$1" "$2" | sed "s/ $OFF//g" ;;
    N_*) raw "$1" "$2" | sed "s/ $ON//g" ;;
    *) raw "$1" "$2" ;;
  esac | awk '
    function diagnostic(line) {
      return line ~ /^[[:space:]]*e\((opt_diag_version|opt_diagnostics|opt_tuning|opt_tuning_keys|opt_diagnostic_scope|opt_diagnostic_detail|opt_compat_ignored|opt_mlsmr_skipped_pairs|opt_used|opt_outcomes|opt_settings|opt_settings_mode|opt_setting_origins|opt_firststage_settings|opt_setting_outcomes)\)[[:space:]]*[:=]/
    }
    {
      # ereturn list can wrap a long name onto an indented continuation line.
      if (heading != "") {
        continuation = $0
        sub(/^[[:space:]]+/, "", continuation)
        if (diagnostic(heading continuation)) {
          heading = ""
          next
        }
        print heading
        heading = ""
      }
      if (diagnostic($0)) next
      if ($0 ~ /^[[:space:]]*e\(opt_[a-z_]+$/) {
        heading = $0
        next
      }
      print
    }
    END { if (heading != "") print heading }'
}
optimisation_seg() {
  awk -v t="$2" '$0 == "QD_OPT_BEGIN " t {on=1} on {print} $0 == "QD_OPT_END " t {on=0}' "$1/quiet_display_contract.log"
}
optimisation_display() {
  local folder=$1 tag=$2 got want_request=1 want_source=0
  got=$(grep -F "QD_QUIET $tag " "$folder/quiet_display_contract.log")
  [ -n "$got" ] || return 0
  case "$folder" in O_*) want_request=0; want_source=1 ;; N_*) want_source=1 ;; esac
  if ! awk -v request="$want_request" -v source="$want_source" '
      $3 != request || $4 != source {exit 1}
      request == 0 && ($6 != 0 || $7 != 0 || $8 != 0 || $10 != 2 || $12 != "quiet_display=off") {exit 1}
      request == 1 && $8 == 1 && ($10 != 0 || $12 != "quiet_display=none") {exit 1}
      request == 1 && $8 == 0 && ($10 != 3 && $10 != 5) {exit 1}
    ' <<<"$got"; then
    fail "$tag: unexpected quiet_display diagnostics in $folder"
  fi
}
# same <tag> <folder> <folder>...: the segment <tag> is present and identical in every folder.
same() {
  local tag=$1 first=$2; shift 2
  local opt_reference="" opt_segment folder
  local ref; ref=$(seg "$first" "$tag")
  if [ "$(printf '%s\n' "$ref" | grep -c .)" -lt 3 ]; then fail "$tag: empty segment in $first"; return; fi
  if printf '%s\n' "$ref" | grep -q "quietdisplay"; then fail "$tag: $first names quietdisplay"; fi
  for other in "$@"; do
    if [ "$ref" == "$(seg "$other" "$tag")" ]; then
      echo "PASS $tag $first = $other ($(printf '%s\n' "$ref" | wc -l) lines)"
    else
      fail "$tag $first != $other"; diff <(printf '%s\n' "$ref") <(seg "$other" "$tag") | head -n 20
    fi
  done
  for folder in "$first" "$@"; do
    opt_segment=$(optimisation_seg "$folder" "$tag")
    [ -n "$opt_segment" ] || continue
    optimisation_display "$folder" "$tag"
    if [ -z "$opt_reference" ]; then
      opt_reference=$opt_segment
    elif [ "$opt_reference" != "$opt_segment" ]; then
      fail "$tag: other optimisation diagnostics differ in $folder"
      diff <(printf '%s\n' "$opt_reference") <(printf '%s\n' "$opt_segment") | head -n 20
    fi
  done
  if [ -n "$opt_reference" ]; then
    for folder in "$@"; do
      if [ -z "$(optimisation_seg "$folder" "$tag")" ]; then
        fail "$tag: diagnostics missing from $folder"
      fi
    done
  fi
}
# recorded <O or N folder> <tag>: e(cmdline) of the leg records its option
# (the deletion in seg is not vacuous), and only there.
recorded() {
  local opt=$OFF; case "$1" in N_*) opt=$ON ;; esac
  local n; n=$(raw "$1" "$2" | grep -c "e(cmdline) : .* $opt\"$")
  [ "$n" -ge 1 ] || fail "$2: e(cmdline) of $1 does not record $opt"
  [ "$(raw "$1" "$2" | grep -c "quietdisplay")" -eq "$n" ] || fail "$2: $1 names quietdisplay outside e(cmdline)"
}
# control <folder> <tag> <expected 0|1>: Stata's table program loaded in the process.
control() {
  local got
  got=$(sed -n "s/^QD_CONTROL $2 coef_table_loaded=//p" "$1/quiet_display_contract.log")
  [ "$got" == "$3" ] || fail "control $1 $2: coef_table_loaded=$got, expected $3"
}
# controls_as <prefix> <reference prefix>: every leg <prefix>_x has the controls of <reference prefix>_x.
controls_as() {
  local n=0 d
  for d in "$1"_*; do
    [ -d "$d" ] || continue
    local r="$2_${d#"$1"_}"
    [ -d "$r" ] || continue
    n=$((n + 1))
    if [ "$(grep "^QD_CONTROL " "$d/quiet_display_contract.log")" != "$(grep "^QD_CONTROL " "$r/quiet_display_contract.log")" ]; then
      fail "control $d differs from $r"
    fi
  done
  echo "PASS controls: $1 = $2 in $n legs"
}

# Fits: the shortcut in A, E0 and E1 (table program not loaded) or a fallback
# to ereturn display there as well (loaded); O and R always load it, except
# with notable. saturated (auto, one row per FE) and saturated_group (df_r =
# -1) post o. terms and xhdfe's negative variance for an unidentified error;
# level90 asks a level other than c(level) (setlevel975 sets it, setlevel999
# sets one that is not exact in binary); coeftaboff
# sets coeftabresults off, under which a suppressed ereturn display leaves r()
# empty: fallbacks. QD_FIT_CASES, when set, runs only the cases it lists
# (negative controls).
SHORTCUT="fe1 fe2 fe3 nofe robust cl1 cl2 aw fw pw setlevel975 setlevel999 slopes iv dkraay capture_only replay"
FALLBACK="fallback_fv fallback_omitted fallback_first saturated saturated_group level90 coeftaboff"
CASES=${QD_FIT_CASES:-$SHORTCUT $FALLBACK notable}
EXPLICIT="fe2 replay"
in_cases() { [[ " $CASES " == *" $1 "* ]]; }
if section fit; then
  for c in $CASES; do
    legs=("A_fit_$c" "O_fit_$c" "E0_fit_$c" "E1_fit_$c")
    leg "A_fit_$c" "$NEW" -- fit "$c"
    leg "O_fit_$c" "$NEW" -- fit "$c" "$OFF"
    leg "E0_fit_$c" "$NEW" XHDFE_QUIET_DISPLAY=0 -- fit "$c"
    leg "E1_fit_$c" "$NEW" XHDFE_QUIET_DISPLAY=1 -- fit "$c"
    if [[ " $EXPLICIT " == *" $c "* ]]; then
      leg "N_fit_$c" "$NEW" -- fit "$c" "$ON"
      legs+=("N_fit_$c")
    fi
    leg "R_fit_$c" "$REF" -- fit "$c"
    same "fit_$c" "R_fit_$c" "${legs[@]}"
    recorded "O_fit_$c" "fit_$c"
    [ -d "N_fit_$c" ] && recorded "N_fit_$c" "fit_$c"
  done
  first=${CASES%% *}
  echo "Stata: $(sed -n 's/^QD_STATA //p' "A_fit_$first/quiet_display_contract.log" | head -n 1)"
  for c in $SHORTCUT; do
    in_cases "$c" || continue
    for l in A E0 E1; do control "${l}_fit_$c" "fit_$c" 0; done
    [ -d "N_fit_$c" ] && control "N_fit_$c" "fit_$c" 0
    control "O_fit_$c" "fit_$c" 1; control "R_fit_$c" "fit_$c" 1
  done
  for c in $FALLBACK; do
    in_cases "$c" || continue
    for l in A O E0 E1 R; do control "${l}_fit_$c" "fit_$c" 1; done
  done
  if in_cases notable; then
    for l in A O E0 E1 R; do control "${l}_fit_notable" fit_notable 0; done
  fi
fi

# xhdfe under other prefixes, seeded: bootstrap, jackknife (by cluster, 480
# rows) and simulate run the quiet display inside (c(prefix) holds no
# collect); collect: bootstrap keeps ereturn display. The final r(), s() and
# e() of the prefix, and the collected table or the simulated data (the r(table)
# cells and s(result) of each replication), equal between A, O and R.
if section prefix; then
  for c in bootstrap jackknife collect_bootstrap simulate; do
    leg "A_prefix_$c" "$NEW" -- prefix "$c"
    leg "O_prefix_$c" "$NEW" -- prefix "$c" "$OFF"
    leg "R_prefix_$c" "$REF" -- prefix "$c"
    same "prefix_$c" "R_prefix_$c" "A_prefix_$c" "O_prefix_$c"
    case $c in collect_bootstrap|simulate) same "prefix_${c}_extra" "R_prefix_$c" "A_prefix_$c" "O_prefix_$c" ;; esac
  done
fi

# collect and etable after quietly collect: (A keeps ereturn display there),
# and after a quiet fit whose results are then gathered: case:expected A
# control of the gathered fit (0 the shortcut, 1 a fallback).
if section collect; then
  for cc in cl1:0 iv:0 setlevel975:0 saturated:1 level90:1 fallback_first:1; do
    c=${cc%%:*}
    for m in collect posthoc; do
      leg "A_${m}_$c" "$NEW" -- "$m" "$c"
      leg "E1_${m}_$c" "$NEW" XHDFE_QUIET_DISPLAY=1 -- "$m" "$c"
      leg "R_${m}_$c" "$REF" -- "$m" "$c"
      same "${m}_$c" "R_${m}_$c" "A_${m}_$c" "E1_${m}_$c"
      control "R_${m}_$c" "${m}_$c" 1
    done
    control "A_collect_$c" "collect_$c" 1; control "A_posthoc_$c" "posthoc_$c" "${cc##*:}"
  done
fi

# table with two command() options: xhdfe keeps ereturn display for both
# (c(prefix) is CollectTable), even after a first command that displays
# nothing and clears s() (silent_xhdfe: the label of the interval stays
# unresolved, __LEVEL__% CI, if xhdfe does not run ereturn display there).
if section table; then
  for c in two_xhdfe regress_xhdfe two_xhdfe_level90 silent_xhdfe; do
    leg "A_table_$c" "$NEW" -- table "$c"
    leg "E0_table_$c" "$NEW" XHDFE_QUIET_DISPLAY=0 -- table "$c"
    leg "E1_table_$c" "$NEW" XHDFE_QUIET_DISPLAY=1 -- table "$c"
    leg "R_table_$c" "$REF" -- table "$c"
    same "table_$c" "R_table_$c" "A_table_$c" "E0_table_$c" "E1_table_$c"
    for l in A E0 E1 R; do
      control "${l}_table_$c" "table_$c" 1
      raw "${l}_table_$c" "table_$c" | grep -q "__LEVEL__" && fail "table_$c: ${l} leaves the interval label unresolved"
    done
  done
fi

# Warnings: none under a quiet fit (a fit displays inside capture); on a quiet
# replay the precision warning of xhdfe_display, in every leg. The singleton
# warning of xhdfe__footnote shows in none: xhdfe_display calls it only when
# confirm program finds it, which it does not for a subprogram of the
# ado-file, and the quiet display keeps that.
if section warn; then
  leg A_warn "$NEW" -- warn
  leg O_warn "$NEW" -- warn "$OFF"
  leg E1_warn "$NEW" XHDFE_QUIET_DISPLAY=1 -- warn
  leg R_warn "$REF" -- warn
  for t in warn_fit warn_replay warn_replay_capture warn_after_replay; do
    same "$t" R_warn A_warn O_warn E1_warn
  done
  recorded O_warn warn_after_replay
  for l in A_warn O_warn E1_warn R_warn; do
    n=$(seg "$l" warn_replay | grep -c "^WARNING: convergence did not pass the independent precision certificate")
    [ "$n" -eq 1 ] || fail "$l: the precision warning shown $n times on the quiet replay"
    seg "$l" warn_replay | grep -q "^WARNING: Singleton" && fail "$l: the singleton warning shown on the quiet replay"
    seg "$l" warn_fit | grep -q "WARNING" && fail "$l: a warning shown by a quiet fit"
    seg "$l" warn_replay_capture | grep -q "WARNING" && fail "$l: a warning shown under capture"
  done
  control A_warn warn_replay 0; control E1_warn warn_replay 0
  control O_warn warn_replay 1; control R_warn warn_replay 1
fi

# Visible output: the new package by default, with quietdisplay(off) and with
# XHDFE_QUIET_DISPLAY=1, against the reference package.
if section visible; then
  leg A_visible "$NEW" -- visible
  leg O_visible "$NEW" -- visible "$OFF"
  leg E1_visible "$NEW" XHDFE_QUIET_DISPLAY=1 -- visible
  leg R_visible "$REF" -- visible
  for c in fe2 cl2 replay iv slopes saturated saturated_group level975 nofe dkraay notable \
      fallback_fv fallback_omitted fallback_first; do
    same "visible_$c" R_visible A_visible O_visible E1_visible
  done
fi

# quietdisplay(off) runs today's display: in every leg O loads Stata's table
# program exactly when R does; the environment changes nothing: E0 and E1
# load it exactly when A does.
controls_as O R
controls_as N A
controls_as E0 A
controls_as E1 A

if [ "$status" -eq 0 ]; then echo "QD_CONTRACT_PASS ($SECTIONS)"; else echo "QD_CONTRACT_FAIL ($SECTIONS)"; fi
exit "$status"
