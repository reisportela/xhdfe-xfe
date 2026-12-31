#!/bin/bash
# The process environment and xfepout (pre-release corrections, package H, 15 December 2026;
# tests/stata/xfepout_environment_contract.do, where the legs are described). Every leg in its own fresh stata-mp
# session and folder (own HOME and STATATMP; every XHDFE_* and OMP_* variable of the caller removed, then the leg's
# own). Checks: each leg ends with XEC_PASS; the plain calls of the mixed leg have the bits of the clean leg; in the
# mixed leg the ado's profile lines appear in the stages with compatibility(environment) and in no other; the stale
# leg runs this package's xfepout.ado with the xfepout.plugin of the older package and must be refused (r(498)).
# The cache key (package H, A1, 16 December 2026): across versions, the older package writes an entry and this one, by
# default, reads it with abscachemode(auto) in another session, and the reverse, with the method named (since 2.44.0 an
# automatic call has a key of its own): the writer's bits (cf) and the entry not rewritten (SHA-256 and mtime); then tests/stata/part1/xfepout-cache.do in a session without XHDFE_* variables,
# where its compatibility leg runs (XFEPOUT_CACHE_COMPATIBILITY_PASS).
# negative-control: the first argument is the older package too: the mixed and the stale legs must then fail.
# usage: xfepout_environment_contract.sh <package stata dir> <older package stata dir> <new scratch dir>
#        [negative-control]
set -u
PKG=${1:?package stata directory}
OLD=${2:?older package stata directory}
OUT=${3:?new scratch directory}
NEG=0
[ "${4:-}" = negative-control ] && NEG=1
STATA=${STATA:-stata-mp}
HERE=$(cd "$(dirname "$0")" && pwd)
PKG=$(cd "$PKG" && pwd) || exit 2
OLD=$(cd "$OLD" && pwd) || exit 2
for f in xfepout.ado xfepout.plugin; do
  [ -f "$PKG/$f" ] || { echo "refusing: no $f in $PKG" >&2; exit 2; }
  [ -f "$OLD/$f" ] || { echo "refusing: no $f in $OLD" >&2; exit 2; }
done
if [ -e "$OUT" ]; then echo "refusing to reuse $OUT" >&2; exit 2; fi
case "$OUT" in /*) ;; *) OUT="$PWD/$OUT" ;; esac
mkdir -p "$OUT/stale_pkg" || exit 2
cp "$PKG/xfepout.ado" "$OUT/stale_pkg/xfepout.ado" && cp "$OLD/xfepout.plugin" "$OUT/stale_pkg/xfepout.plugin" || exit 2
cuda=0
nvidia-smi -L > /dev/null 2>&1 && cuda=1
clean=(env -u LD_LIBRARY_PATH)
while IFS= read -r -d '' var; do
  case ${var%%=*} in XHDFE_*|OMP_*) clean+=(-u "${var%%=*}") ;; esac
done < <(env -0)
status=0
fail() { echo "FAIL $*"; status=1; }
leg() {  # leg <name> <package> [VAR=value ...]; prints PASS or FAIL for the leg
  local name=$1 pkg=$2 dir="$OUT/$1" log
  shift 2
  mkdir -p "$dir/home" "$dir/tmp"
  ( cd "$dir" && "${clean[@]}" HOME="$dir/home" STATATMP="$dir/tmp" "$@" \
      "$STATA" -q -b do "$HERE/xfepout_environment_contract.do" "$pkg" "$name" "$cuda" > stdout.txt 2> stderr.txt )
  log=$(find "$dir" -maxdepth 1 -name '*.log')
  [ -n "$log" ] && cp "$log" "$OUT/log_$name.txt"
  if grep -q "^XEC_PASS $name" "$OUT/log_$name.txt" 2>/dev/null; then echo "LEG $name PASS"
  else echo "LEG $name FAIL"; tail -n 15 "$OUT/log_$name.txt" 2>/dev/null; fi
}
mixed_env=(XHDFE_ABSORPTION_CACHE=env.bin XHDFE_GPU_BACKEND=cuda XHDFE_PROFILE_CPU=1)
if [ "$NEG" = 1 ]; then
  results=$(leg mixed "$OLD" "${mixed_env[@]}"; leg stale "$OUT/stale_pkg")
  echo "$results"
  echo "$results" | grep -q '^LEG mixed FAIL' || fail "mixed: the older package passed"
  echo "$results" | grep -q '^LEG stale FAIL' || fail "stale: the older ado refused its own plugin"
  grep -h '^XEC_STAGE\|^XEC_ROUTE' "$OUT/log_mixed.txt" 2>/dev/null | tail -n 2
  echo "XFEPOUT_ENVIRONMENT_CONTRACT NEGATIVE_CONTROL $([ $status = 0 ] && echo PASS || echo FAIL)"
  exit $status
fi
for spec in "mixed $PKG ${mixed_env[*]}" "clean $PKG" "stale $OUT/stale_pkg"; do
  # shellcheck disable=SC2086
  line=$(leg $spec)
  echo "$line"
  echo "$line" | grep -q '^LEG [a-z]* PASS' || status=1
done
signature() { grep -h "^XEC_SIGNATURE $1 " "$OUT/log_$1.txt" | awk '{print $3}'; }
[ -n "$(signature clean)" ] && [ "$(signature mixed)" = "$(signature clean)" ] ||
  fail "the plain calls of the mixed leg differ from the clean leg: $(signature mixed) $(signature clean)"
# The ado's profile lines, stage by stage: present with compatibility(environment), absent with stata.
awk '/^XEC_STAGE /{stage=$2; mode=$3; next} /^ado_profile label=xfepout/{seen[stage]++} END{
       for (s = 1; s <= 6; s++) print "PROFILE stage=" s " lines=" (seen[s] + 0)}' "$OUT/log_mixed.txt" > "$OUT/profile.txt"
cat "$OUT/profile.txt"
for stage in 1 4 6; do
  grep -q "^PROFILE stage=$stage lines=0$" "$OUT/profile.txt" || fail "stage $stage (stata): the profile variable acted"
done
for stage in 2 3 5; do
  grep -q "^PROFILE stage=$stage lines=0$" "$OUT/profile.txt" && fail "stage $stage (environment): no profile line"
done
grep -h '^XEC_ROUTE' "$OUT/log_mixed.txt"
grep -Eq 'does not support compatibility\(\)|are not of the same revision' "$OUT/log_stale.txt" || fail "stale: no reason for the refusal"
# The cache key (package H, A1). leg2 <folder> <package> <do-file leg> <fourth argument>: no variable of its own.
leg2() {
  local name=$1 pkg=$2 which=$3 extra=$4 dir="$OUT/$1" log
  mkdir -p "$dir/home" "$dir/tmp"
  ( cd "$dir" && "${clean[@]}" HOME="$dir/home" STATATMP="$dir/tmp" \
      "$STATA" -q -b do "$HERE/xfepout_environment_contract.do" "$pkg" "$which" "$cuda" "$extra" \
      > stdout.txt 2> stderr.txt )
  log=$(find "$dir" -maxdepth 1 -name '*.log')
  [ -n "$log" ] && cp "$log" "$OUT/log_$name.txt"
  grep -q "^XEC_PASS $which" "$OUT/log_$name.txt" 2>/dev/null && return 0
  echo "LEG $name FAIL"; tail -n 15 "$OUT/log_$name.txt" 2>/dev/null; return 1
}
receipt() { sha256sum "$1" | cut -d' ' -f1; stat --format=%y "$1"; }
mkdir -p "$OUT/shared"
for pair in "older $OLD $PKG" "newer $PKG $OLD"; do
  read -r stem writer reader <<< "$pair"
  file="$OUT/shared/$stem"
  if leg2 "${stem}_write" "$writer" vwrite "$file" && [ -f "$file.bin" ]; then
    before=$(receipt "$file.bin")
    leg2 "${stem}_read" "$reader" vread "$file" || fail "$stem: the reader did not give the writer's bits"
    after=$(receipt "$file.bin")
    if [ "$before" = "$after" ]; then echo "CROSS $stem written by $writer, read without rewriting by $reader"
    else fail "$stem: the entry was rewritten by $reader"; fi
  else fail "$stem: the writer did not end"; fi
done
leg2 cachefile "$PKG" cachefile "$HERE/part1/xfepout-cache.do" || fail "cachefile: part1/xfepout-cache.do did not end"
grep -h '^XFEPOUT_CACHE_' "$OUT/log_cachefile.txt" 2>/dev/null
grep -q '^XFEPOUT_CACHE_COMPATIBILITY_PASS' "$OUT/log_cachefile.txt" 2>/dev/null ||
  fail "cachefile: the compatibility leg did not pass"
echo "cuda device visible: $cuda"
echo "XFEPOUT_ENVIRONMENT_CONTRACT $([ $status = 0 ] && echo PASS || echo FAIL)"
exit $status
