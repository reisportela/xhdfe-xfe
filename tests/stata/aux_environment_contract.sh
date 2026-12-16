#!/bin/bash
# The process environment and the auxiliary commands (package I, 2.43.0, 16 December 2026;
# tests/stata/aux_environment_contract.do, where the cases and legs are described). Every leg in its own fresh stata-mp
# session and folder (own HOME and STATATMP; every XHDFE_* and OMP_* variable of the caller removed, then the leg's
# own). The contaminated environment sets the ten switches of the three tasks to values that are not built in, plus
# XHDFE_PROFILE_CPU=1 and two settings of the engine (XHDFE_MLSMR_LOCAL_SIZE=8, XHDFE_REDUCED_PCG=0).
# Checks, on the signature files the legs write (every r() result in %21x and the generated variables):
#   - clean: the default of this package has the bits of the reference, command by command, and in a clean
#     environment compatibility(environment) gives the same bits;
#   - the default in the contaminated environment has the bits of the default in the clean one, and its stderr has no
#     profile line ([akm-profile] or cpu_profile), including a Gelbach with threads(4) and the bootstrap; that Gelbach
#     alone, on three crossed effects, writes the components line of the parallel region of the degrees of freedom
#     with compatibility(environment) (so the region ran, and its workers read the environment then) and none by
#     default;
#   - compatibility(environment) in the contaminated environment has the bits of the reference in that environment
#     (the five cases, and the bootstrap's draws);
#   - the near-FE-collinear warning of xhdfegelbach: kept by the default, lost by the reference and by
#     compatibility(environment) under XHDFE_GELBACH_NEAR_COLLINEAR_WARN=0; mask and ratio the same in every leg;
#   - in one session, default, compatibility(environment), default: the first and the last have the bits of the clean
#     default, the middle one those of compatibility(environment) in its own session;
#   - the bootstrap passes the mode to its replicates: with compatibility(environment) the full-fit profile line
#     appears once per fit (point estimate and every replicate), as in the reference, and never by default;
#   - this package's ados with the reference's xhdfe.plugin: every command refused with r(498), and with replace an
#     existing target keeps its values;
#   - negative control (not vacuous): the reference in the contaminated environment differs from the clean
#     reference (the warning, and at least one of akm, gel, gelmt) and writes profile lines.
# The reference must predate package I (an xhdfeakm without compatibility()): the main of c557ea04e or 3b0a22415.
# usage: aux_environment_contract.sh <package stata dir> <reference package stata dir> <new scratch dir>
set -u
PKG=${1:?package stata directory}
REF=${2:?reference package stata directory}
OUT=${3:?new scratch directory}
STATA=${STATA:-stata-mp}
HERE=$(cd "$(dirname "$0")" && pwd)
PKG=$(cd "$PKG" && pwd) || exit 2
REF=$(cd "$REF" && pwd) || exit 2
for f in xhdfe.ado xhdfe.plugin xhdfeakm.ado xhdfeconnected.ado xhdfegelbach.ado xhdfegelbachbootstrap.ado; do
  [ -f "$PKG/$f" ] || { echo "refusing: no $f in $PKG" >&2; exit 2; }
  [ -f "$REF/$f" ] || { echo "refusing: no $f in $REF" >&2; exit 2; }
done
grep -q 'COMPATibility(string)' "$PKG/xhdfeakm.ado" || { echo "refusing: no compatibility() in $PKG/xhdfeakm.ado" >&2; exit 2; }
if grep -q 'COMPATibility(string)' "$REF/xhdfeakm.ado"; then
  echo "refusing: the reference must predate package I (its xhdfeakm.ado has compatibility())" >&2; exit 2
fi
if [ -e "$OUT" ]; then echo "refusing to reuse $OUT" >&2; exit 2; fi
case "$OUT" in /*) ;; *) OUT="$PWD/$OUT" ;; esac
mkdir -p "$OUT/stale_pkg" || exit 2
for f in xhdfe.ado xhdfeakm.ado xhdfeconnected.ado xhdfegelbach.ado xhdfegelbachbootstrap.ado; do
  cp "$PKG/$f" "$OUT/stale_pkg/$f" || exit 2
done
cp "$REF/xhdfe.plugin" "$OUT/stale_pkg/xhdfe.plugin" || exit 2
clean=(env -u LD_LIBRARY_PATH)
while IFS= read -r -d '' var; do
  case ${var%%=*} in XHDFE_*|OMP_*) clean+=(-u "${var%%=*}") ;; esac
done < <(env -0)
dirty=(XHDFE_AKM_PROFILE=1 XHDFE_AKM_TEAM=2 XHDFE_AKM_SE_BLOCK=0 XHDFE_AKM_JLA_BLOCK=0 XHDFE_AKM_SCATTER_CSR=0
       XHDFE_GELBACH_TEAM=2 XHDFE_GELBACH_FAST_FIT=0 XHDFE_GELBACH_NEAR_COLLINEAR_WARN=0
       XHDFE_GELBACH_WARM_RECOVERY=0 XHDFE_GELBACH_WITHIN_BATCH=0
       XHDFE_PROFILE_CPU=1 XHDFE_MLSMR_LOCAL_SIZE=8 XHDFE_REDUCED_PCG=0)
status=0
fail() { echo "FAIL $*"; status=1; }
leg() {  # leg <folder> <package> <do-file leg> [VAR=value ...]
  local name=$1 pkg=$2 which=$3 dir="$OUT/$1" log
  shift 3
  mkdir -p "$dir/home" "$dir/tmp"
  ( cd "$dir" && "${clean[@]}" HOME="$dir/home" STATATMP="$dir/tmp" "$@" \
      "$STATA" -q -b do "$HERE/aux_environment_contract.do" "$pkg" "$which" > stdout.txt 2> stderr.txt )
  log=$(find "$dir" -maxdepth 1 -name '*.log' | head -n 1)
  [ -n "$log" ] && cp "$log" "$OUT/log_$name.txt"
  if grep -q "^XAE_PASS $which" "$OUT/log_$name.txt" 2>/dev/null; then echo "LEG $name PASS"
  else fail "LEG $name"; tail -n 15 "$OUT/log_$name.txt" 2>/dev/null; fi
}
leg ref_clean "$REF" ref
leg ref_boot_clean "$REF" refboot
leg ref_env "$REF" ref "${dirty[@]}"
leg ref_boot "$REF" refboot "${dirty[@]}"
leg new_clean "$PKG" newclean
leg new_default "$PKG" new "${dirty[@]}"
leg new_compat "$PKG" newcompat "${dirty[@]}"
leg new_boot "$PKG" newboot "${dirty[@]}"
leg new_alt "$PKG" alt "${dirty[@]}"
leg new_gelmt_default "$PKG" gelmtdefault "${dirty[@]}"
leg new_gelmt_compat "$PKG" gelmtcompat "${dirty[@]}"
leg stale "$OUT/stale_pkg" stale

same() {  # same <file a> <file b> <label>
  if [ -s "$OUT/$1" ] && cmp -s "$OUT/$1" "$OUT/$2"; then echo "SAME $3"; else fail "$3: $1 and $2 differ (or are missing)"; fi
}
for c in akm conn gel near gelmt; do same ref_clean/sig_$c.txt new_clean/sig_$c.txt "clean default = reference ($c)"; done
same ref_boot_clean/sig_boot.txt new_clean/sig_boot.txt "clean default = reference (boot)"
for c in akm conn gel near gelmt boot; do
  same new_clean/sig_$c.txt new_clean/sig_env_$c.txt "clean: compatibility(environment) = default ($c)"
  same new_clean/sig_$c.txt new_default/sig_$c.txt "contaminated default = clean default ($c)"
done
same new_clean/sig_near.txt new_clean/sig_short_near.txt "compat(stata) spelled short = default (near)"
for c in akm conn gel near gelmt; do same ref_env/sig_$c.txt new_compat/sig_$c.txt "compatibility(environment) = reference, contaminated ($c)"; done
same ref_boot/sig_boot.txt new_boot/sig_boot.txt "compatibility(environment) = reference, contaminated (boot)"
same new_clean/sig_gelmt.txt new_gelmt_default/sig_gelmt.txt "contaminated default alone = clean default (gelmt)"
same ref_env/sig_gelmt.txt new_gelmt_compat/sig_gelmt.txt "compatibility(environment) alone = reference, contaminated (gelmt)"
for c in near akm conn gel; do
  same new_clean/sig_$c.txt new_alt/sig_alt1_$c.txt "alternation: first default = clean default ($c)"
  same new_clean/sig_$c.txt new_alt/sig_alt3_$c.txt "alternation: last default = clean default ($c)"
  same new_compat/sig_$c.txt new_alt/sig_alt2_$c.txt "alternation: middle = compatibility(environment) alone ($c)"
done

# The warning: kept by the default, lost under the variable by the reference and by compatibility(environment).
warning='near-FE-collinear focal'
for f in ref_clean new_clean new_default; do
  grep -q "$warning" "$OUT/$f/sig_near.txt" 2>/dev/null && echo "WARNING kept in $f" || fail "warning missing in $f"
done
grep -q "$warning" "$OUT/new_alt/sig_alt1_near.txt" 2>/dev/null && grep -q "$warning" "$OUT/new_alt/sig_alt3_near.txt" 2>/dev/null &&
  echo "WARNING kept in new_alt (first and last)" || fail "warning missing in new_alt default"
for f in ref_env/sig_near.txt new_compat/sig_near.txt new_alt/sig_alt2_near.txt; do
  if grep -q "$warning" "$OUT/$f" 2>/dev/null || [ ! -s "$OUT/$f" ]; then fail "warning not lost in $f"
  else echo "WARNING lost in $f (XHDFE_GELBACH_NEAR_COLLINEAR_WARN=0 acted)"; fi
done
grep -h '^matrix x1_near_collinear_mask\|^matrix x1_fe_collinear_ratio' "$OUT/ref_clean/sig_near.txt" > "$OUT/near_mask_ratio.txt"
[ -s "$OUT/near_mask_ratio.txt" ] || fail "no mask or ratio lines in ref_clean/sig_near.txt"
for f in ref_env/sig_near.txt new_default/sig_near.txt new_compat/sig_near.txt; do
  grep -h '^matrix x1_near_collinear_mask\|^matrix x1_fe_collinear_ratio' "$OUT/$f" | cmp -s - "$OUT/near_mask_ratio.txt" &&
    echo "MASK_RATIO same in $f" || fail "mask or ratio differ in $f"
done
grep '^matrix x1_near_collinear_mask 1 1 ' "$OUT/near_mask_ratio.txt"

# Profile lines on stderr.
count() { grep -c -- "$2" "$OUT/$1/stderr.txt" 2>/dev/null || true; }
for f in ref_env new_default new_compat ref_boot new_boot new_alt new_gelmt_default new_gelmt_compat; do
  echo "STDERR $f: [akm-profile] $(count $f '\[akm-profile\]'), cpu_profile $(count $f 'cpu_profile'), los_ $(count $f '\[akm-profile\] los_'), gel_full_fit $(count $f '\[akm-profile\] gel_full_fit '), site=components $(count $f 'site=components ')"
done
[ "$(count new_default profile)" = 0 ] || fail "new_default: profile lines on stderr (the default read the environment)"
# The Gelbach with threads(4) on three crossed effects, alone: the pairs of the degrees of freedom are counted in the
# parallel region (three pairs, four threads, fewer rows than count_pairs_on_team takes), whose components line
# appears with compatibility(environment) and never by default.
[ "$(count new_gelmt_default profile)" = 0 ] || fail "new_gelmt_default: profile lines on stderr"
[ "$(count new_gelmt_compat 'site=components ')" -gt 0 ] ||
  fail "new_gelmt_compat: no components line (the region did not run, or the variable did not act)"
for f in ref_env new_compat; do
  [ "$(count $f '\[akm-profile\]')" -gt 0 ] && [ "$(count $f cpu_profile)" -gt 0 ] || fail "$f: no profile line (control)"
  [ "$(count $f '\[akm-profile\] los_')" -gt 0 ] || fail "$f: no profile line from the leave-out sample (control)"
done
boot_ref=$(count ref_boot '\[akm-profile\] gel_full_fit ')
boot_new=$(count new_boot '\[akm-profile\] gel_full_fit ')
if [ "$boot_new" = "$boot_ref" ] && [ "$boot_new" -ge 2 ]; then
  echo "BOOTSTRAP the full-fit line $boot_new times with compatibility(environment), as the reference: the replicates read the environment"
else fail "bootstrap: full-fit lines $boot_new (compatibility(environment)) against $boot_ref (reference)"; fi

grep -q 'does not support compatibility()' "$OUT/log_stale.txt" 2>/dev/null && echo "STALE refused with the reason" ||
  fail "stale: no reason for the refusal"
grep -q '^XAE_STALE_SENTINELS_KEPT' "$OUT/log_stale.txt" 2>/dev/null &&
  echo "STALE with replace: the existing targets keep their values" || fail "stale: an existing target was altered"

# Negative control: the contaminated environment acts on the reference.
changed=""
for c in akm conn gel near gelmt; do cmp -s "$OUT/ref_clean/sig_$c.txt" "$OUT/ref_env/sig_$c.txt" || changed="$changed $c"; done
cmp -s "$OUT/ref_boot_clean/sig_boot.txt" "$OUT/ref_boot/sig_boot.txt" || changed="$changed boot"
echo "NEGATIVE_CONTROL the contaminated environment changes the reference in:${changed:- nothing}"
case " $changed " in *" near "*) ;; *) fail "negative control: the warning case of the reference did not change" ;; esac
case " $changed " in *" akm "*|*" gel "*|*" gelmt "*) ;; *) fail "negative control: no estimation case of the reference changed" ;; esac
for d in "$OUT"/*/tmp; do
  left=$(find "$d" -mindepth 1 | wc -l)
  [ "$left" = 0 ] || echo "NOTE $d keeps $left temporary entries"
done
echo "AUX_ENVIRONMENT_CONTRACT $([ $status = 0 ] && echo PASS || echo FAIL)"
exit $status
