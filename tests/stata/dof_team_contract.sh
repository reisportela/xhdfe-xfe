#!/bin/bash
# The Stata contract of the components' team pass (package A, item A3: count_pairs_on_team in
# src/hdfe_regressor_v11.cpp; correction M4 of 23 November 2026, R1 to R3 of the third corrections).
# Two do-files of generated data, every fit dumped in hex (every e() scalar, macro and matrix, and the
# groupvar() variable):
#   dof_team_contract.do  17 fits of 1.2 M rows: two to four effects in Dense, DenseMap, Rows and
#                         Sparse lookups, pairs above and below 2^28 cells, groupvar(), [aw],
#                         dofadjustments(pairwise) and (firstpair), a nested cluster;
#   dof_team_stress.do    7 fits of 1.2 M rows whose pairs keep 2*10^4 and 10^5 components to the
#                         end of the pass (no early exit), and an effect coarsened away.
# Every leg in its own fresh stata-mp process, in a new scratch directory:
#   new, base   the new and the frozen package at each thread setting: dumps compared byte for byte, once
#               the e() results that package D adds are removed from both (package D, 23nov2026; every
#               leg also asks for reduced_pcg_apply_fine(1), the blocks of 2.34.2 in both packages)
#   control     the new package at 2 threads with profile_cpu(on): path=team lines must be there
#   verify      the new package at 16 threads with XHDFE_SPARSE_RANK_VERIFY=1 and profile_cpu(on):
#               today's function recounts every pair the pass counted (no ok=0 line, an ok=1 line
#               for the components), dump equal to that of the frozen package's leg at 16 with the same
#               settings (baseprof) but for the attempts of the sparse_rank row of e(opt_diagnostics),
#               which count the verifier's own index builds and must be at least the frozen package's
# Package T (16dec2026): xhdfe reads its switches from the fit's settings, not from the process environment
# (outside compatibility(environment)); each leg's settings go to the do-files in A3_SETTINGS, which put them in
# the session list of every fit (both packages must have optsettings()). XHDFE_SPARSE_RANK_VERIFY, a test hook
# outside the settings catalogue, is read from the process and stays in the verify leg's environment.
# Refused before any leg: an empty list of settings, two packages that are one directory or hold one
# plugin (sha256), a package without xhdfe.ado or xhdfe.plugin. Every leg must have bound its own
# package's plugin (xhdfe.ado binds the xhdfe.plugin beside the xhdfe.ado Stata finds; the do-files
# print that path, the A3_BOUND line, after their fits; compared with symbolic links resolved) and
# completed every fit of its do-file (17 and 7 lines "<fit> rc 0" in the dump); each do-file needs at
# least one new/base pair compared equal. A leg gets no XHDFE_*, A3_* or OMP_* variable but those it
# sets (A3_ADO, A3_OUT, A3_THREADS, A3_SETTINGS and its own): env_<leg>.txt records the ones the process
# that becomes stata-mp had, and must name exactly those.
# Never set OMP_THREAD_LIMIT for Stata legs: it breaks Stata-MP itself.
# usage: dof_team_contract.sh <new package stata dir> <frozen package stata dir> <new scratch dir>
#                             ["thread settings", default "1 2 8 16 24 48 auto"; an empty list is refused]
set -u
NEW=${1:?new package stata directory}
BASE=${2:?frozen package stata directory}
OUT=${3:?new scratch directory}
SETTINGS=${4-1 2 8 16 24 48 auto}
STATA=${STATA:-stata-mp}
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/later_switches.sh"
IFS=$' \t\n' read -r -d '' -a settings <<< "$SETTINGS"
if [ "${#settings[@]}" -eq 0 ]; then echo "refusing: no thread setting" >&2; exit 2; fi
NEW=$(cd "$NEW" && pwd) || exit 2
BASE=$(cd "$BASE" && pwd) || exit 2
case "$OUT" in /*) ;; *) OUT="$PWD/$OUT" ;; esac
if [ "$NEW" = "$BASE" ]; then echo "refusing: the new and the frozen package are one directory" >&2; exit 2; fi
for pkg in "$NEW" "$BASE"; do
  for f in xhdfe.ado xhdfe.plugin; do
    [ -f "$pkg/$f" ] || { echo "refusing: no $f in $pkg" >&2; exit 2; }
  done
done
if [ "$(sha256sum < "$NEW/xhdfe.plugin")" = "$(sha256sum < "$BASE/xhdfe.plugin")" ]; then
  echo "refusing: the new and the frozen package hold the same plugin" >&2; exit 2
fi
if [ -e "$OUT" ]; then echo "refusing to reuse $OUT" >&2; exit 2; fi
mkdir -p "$OUT" && cp "$HERE/dof_team_contract.do" "$HERE/dof_team_stress.do" "$OUT/" && cd "$OUT" || exit 2
# every XHDFE_*, A3_* and OMP_* variable of the caller is removed, and LD_LIBRARY_PATH; a leg sets its own
clean=(env -u LD_LIBRARY_PATH)
while IFS= read -r -d '' var; do
  case ${var%%=*} in XHDFE_*|A3_*|OMP_*) clean+=(-u "${var%%=*}") ;; esac
done < <(env -0)
status=0
# Package D (23nov2026): every leg pins the finer blocks of the reduced tier at the blocks of 2.34.2
# (reduced_pcg_apply_fine(1), which the frozen package reads the same way), so that no comparison
# depends on a built-in value; and the e() results that package D adds (additions only, which the frozen
# package does not post) are removed from both dumps before they are compared. Package I (2.43.0): so is
# e(version), the package's version and date (its identity, not a result; the frozen package can be an
# earlier release).
every="reduced_pcg_apply_fine(1)"
strip_d() {
  LC_ALL=C grep -v -E '^[^ ]+ (s:(reduced_pcg_fine_(used|parts|alloc_failed|retry|retry_factor|retry_parts|retry_iters)|reduced_pcg_hinted_applies|reduced_pcg_cache_hit|read_(parallel|fallback|pretouch))|m:(reduced_pcg_fine_(request|source)|read_(pretouch_source|parallel_reason)|version)) ' "$1"
}
# 24dec2026 (later_switches.sh): the frozen package is an earlier release, and later_compare.py compares the dumps
# (additions and rounding, listed).
same_dump() {  # same_dump <new dump> <frozen dump> [<lines left out of both>]
  [ -s "$1" ] && [ -s "$2" ] || return 1
  local out=${3:-'^$'}
  strip_d "$1" | LC_ALL=C grep -v -E "$out" > "$1.plain"
  strip_d "$2" | LC_ALL=C grep -v -E "$out" > "$2.plain"
  python3 -I -B "$HERE/later_compare.py" "$1.plain" "$2.plain"
}
# Package T (16dec2026): the verify leg against the frozen package with the same settings. The verifier builds the
# index once more at every site it checks, which e(opt_diagnostics) counts among the attempts of the sparse_rank row
# (row 50, column 4, of the 94 x 9 matrix of schema 3): every other line must be equal, and that cell at least the
# frozen package's in every fit.
attempts_cell='^[^ ]+ M:opt_diagnostics\[50,4\] '
same_dump_but_attempts() {
  [ -s "$1" ] && [ -s "$2" ] || return 1
  grep -q ' M:opt_diagnostics 94x9$' "$1" && grep -q ' M:opt_diagnostics 94x9$' "$2" || return 1
  same_dump "$1" "$2" "$attempts_cell" || return 1
  python3 -I -B - "$1" "$2" <<'PY'
import re
import sys


def cells(path):
    out = {}
    for line in open(path):
        part = line.split()
        if len(part) == 3 and part[1] == "M:opt_diagnostics[50,4]":
            if part[2].startswith("."):
                out[part[0]] = None  # a missing value: it must be missing on both sides
                continue
            m = re.fullmatch(r"([+-])([0-9a-f])\.([0-9a-f]+)X([+-])([0-9a-f]+)", part[2])
            if not m:
                sys.exit(f"unreadable %21x value {part[2]}")
            sign, lead, frac, esign, exp = m.groups()
            out[part[0]] = float.fromhex(f"{sign}0x{lead}.{frac}p{esign}{int(exp, 16)}")
    return out


verify, frozen = cells(sys.argv[1]), cells(sys.argv[2])
if not verify or set(verify) != set(frozen):
    sys.exit("the sparse_rank attempts are not there for the same fits")
low = [tag for tag in verify if (verify[tag] is None) != (frozen[tag] is None) or
       (verify[tag] is not None and verify[tag] < frozen[tag])]
print("sparse_rank attempts verify/frozen: " + " ".join(f"{t}={verify[t]}/{frozen[t]}" for t in sorted(verify)))
sys.exit(1 if low else 0)
PY
}
# leg <name> <package> <do-file> <threads> <settings> <env assignment>...
leg() {
  local name=$1 pkg=$2 dofile=$3 threads=$4 settings=$5; shift 5
  # the shell that records the leg's variables becomes stata-mp (exec), with that environment
  "${clean[@]}" "$@" A3_ADO="$pkg" A3_OUT="$OUT/dump_${name}.txt" A3_THREADS="$threads" A3_SETTINGS="$settings" \
    XH_LATER_SETTINGS="$(later_off "$pkg")" \
    /bin/sh -c 'env | LC_ALL=C grep -E "^(XHDFE_|A3_|OMP_)" | LC_ALL=C sort > "$1"; shift; exec "$@"' sh \
    "env_${name}.txt" "$STATA" -q -b do "$dofile" 2> "stderr_${name}.txt"
  local log="${dofile%.do}.log"
  mv "$log" "log_${name}.log"
  if ! grep -q "^A3_DONE" "log_${name}.log" || grep -q "^r([0-9]*);" "log_${name}.log" ||
     grep -q " rc [1-9]" "dump_${name}.txt"; then
    echo "FAIL $name: the do-file did not end cleanly"; tail -n 15 "log_${name}.log"; status=1
  fi
  # the plugin the ado bound: the A3_BOUND line, with the log's continuation lines ("> ") joined,
  # against the leg's own plugin, symbolic links resolved on both sides
  local bound
  bound=$(awk '$1 == "A3_BOUND" {s = substr($0, 10); while ((getline n) > 0 && n ~ /^> /) s = s substr(n, 3); print s; exit}' \
    "log_${name}.log")
  if [ -z "$bound" ] || [ "$(realpath -e -- "$bound" 2>/dev/null)" != "$(realpath -e -- "$pkg/xhdfe.plugin")" ]; then
    echo "FAIL $name: bound the plugin '$bound', not $pkg/xhdfe.plugin"; status=1
  fi
  # the leg's variables: exactly the ones it sets
  local want_env got_env a
  want_env=$(for a in A3_ADO A3_OUT A3_THREADS A3_SETTINGS "$@"; do echo "${a%%=*}"; done | LC_ALL=C sort | tr '\n' ' ')
  got_env=$(cut -d= -f1 "env_${name}.txt" 2>/dev/null | LC_ALL=C sort | tr '\n' ' ')
  if [ "$got_env" != "$want_env" ]; then
    echo "FAIL $name: the leg had the variables '$got_env', not '$want_env'"; status=1
  fi
  local want=17
  [ "$dofile" = dof_team_stress.do ] && want=7
  local done_fits
  done_fits=$(grep -cE "^[^ ]+ rc 0$" "dump_${name}.txt" 2>/dev/null)
  if [ "${done_fits:-0}" -ne "$want" ]; then
    echo "FAIL $name: ${done_fits:-0} fits completed, not $want"; status=1
  fi
}
for dofile in dof_team_contract.do dof_team_stress.do; do
  tag=${dofile%.do}
  pairs=0
  for t in "${settings[@]}"; do
    leg "${tag}_new_t$t" "$NEW" "$dofile" "$t" "$every"
    leg "${tag}_base_t$t" "$BASE" "$dofile" "$t" "$every"
    if same_dump "dump_${tag}_new_t$t.txt" "dump_${tag}_base_t$t.txt"; then
      echo "PASS $tag t$t: new equals base ($(wc -l < "dump_${tag}_new_t$t.txt") lines)"
      pairs=$((pairs + 1))
    else
      echo "FAIL $tag t$t: new differs from base"; status=1
    fi
  done
  if [ "$pairs" -eq 0 ]; then echo "FAIL $tag: no new/base pair compared equal"; status=1; fi
  leg "${tag}_control_t2" "$NEW" "$dofile" 2 "$every profile_cpu(on)"
  if grep -q "site=components path=team" "stderr_${tag}_control_t2.txt"; then
    echo "PASS $tag control: $(grep -c "site=components path=team" "stderr_${tag}_control_t2.txt") path=team lines at 2 threads"
  else
    echo "FAIL $tag control: no path=team line at 2 threads"; status=1
  fi
  leg "${tag}_verify_t16" "$NEW" "$dofile" 16 "$every profile_cpu(on)" XHDFE_SPARSE_RANK_VERIFY=1
  if grep -q "label=sparse_rank_verify.* ok=0" "stderr_${tag}_verify_t16.txt"; then
    echo "FAIL $tag verify: a difference from today's function"; status=1
  elif ! grep -q "label=sparse_rank_verify site=components ok=1" "stderr_${tag}_verify_t16.txt"; then
    echo "FAIL $tag verify: the components were never verified"; status=1
  else
    echo "PASS $tag verify: $(grep -c "site=components ok=1" "stderr_${tag}_verify_t16.txt") components ok=1 lines, no ok=0"
  fi
  # the verify dump against the frozen package's at 16 with the same settings (package T: the profile changes
  # e(opt_settings*) and e(opt_diagnostics), so both legs have it), but for the verifier's own index builds
  leg "${tag}_baseprof_t16" "$BASE" "$dofile" 16 "$every profile_cpu(on)"
  if same_dump_but_attempts "dump_${tag}_verify_t16.txt" "dump_${tag}_baseprof_t16.txt"; then
    echo "PASS $tag verify: dump equals baseprof's at 16 but for the sparse_rank attempts, at least baseprof's"
  else
    echo "FAIL $tag verify: dump differs from baseprof's at 16"; status=1
  fi
done
if [ "$status" -eq 0 ]; then echo "DOF_TEAM_STATA_CONTRACT_PASS"; else echo "DOF_TEAM_STATA_CONTRACT_FAIL"; fi
exit "$status"
