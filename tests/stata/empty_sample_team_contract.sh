#!/bin/bash
# The Stata contract of the empty estimation sample on a team (package G, G0, 15 December 2026;
# tests/stata/empty_sample_team_contract.do). When the singleton scan pruned every row, xfepout ended the Stata session
# (SIGSEGV in the plugin) at numthreads() of two or more: partial_out() built the lookups of the absorbed degrees of
# freedom on the team, which read the first identifier of an empty effect. Since package G the empty sample takes the
# serial branch, and the user sees at 2, 8 and 24 threads what one thread shows: xfepout ends with rc 0 and no
# estimation sample (generate(): the new variables all missing and the sample marker all zero; clear: no rows left;
# e(N) 0), and xhdfe ends with r(2001).
# Every case runs twice, each time in a fresh stata-mp process and its own folder (own HOME and STATATMP):
#   vista   the call as a user types it: its output and error to the end of the log, without the echoed commands;
#   estado  the call under capture noisily: the return code and the data afterwards (one line, ESRESULT), and the
#           variables the call created with a signature of their values (datasignature; one line, ESVARS).
# Cases: designs one, allpruned and cascade x xfepout generate(), xfepout clear and xhdfe x numthreads 1, 2, 8 and 24;
# frequency weights and a cluster (allpruned, xfepout generate() and xhdfe, at 1, 2 and 24); with CUDA=1 in the
# environment, gpubackend(cuda) as well (allpruned, xfepout generate() and xhdfe, at 1 and 2).
# Checks: every session ends (no crash); at 2, 8 and 24 threads the output and the ESRESULT and ESVARS lines are
# those of one thread, byte for byte; at one thread, on the CPU, the outcomes above (the behaviour before package G),
# xfepout generate() creating r_y, r_x1, r_x2 and s_. The user is told why (15 December 2026, pre-release
# corrections): at one thread the output of both commands has "no observations left for estimation", xfepout's note
# names what is left (generate(): "r_y r_x1 r_x2 are missing" and "s_ is 0"; clear: no observation), and the CUDA
# cases have the ESRESULT and ESVARS lines of the CPU's (xfepout ended there with r(198), "did not converge"), with
# e(gpu_status) empty_sample, e(gpu_used) 0, e(gpu_attempted) 0 and r(0) (line ESGPU); so does the request made by
# XHDFE_GPU_BACKEND=cuda under compatibility(environment) without gpubackend() (A5). With CUDA=1, two more sessions
# on the rows design (an estimation sample), CUDA hidden (CUDA_VISIBLE_DEVICES empty) and maxiter(1): gpubackend(cuda)
# that the GPU does not answer stays refused. A package with package G and without those corrections fails these
# checks and no other. The negative control below leaves them out.
# negative-control: the package is one before package G. Then every xfepout session at two or more threads must
# crash, and everything else must hold; the run passes when that is so.
# Never set OMP_THREAD_LIMIT for Stata legs: it breaks Stata-MP itself.
# usage: empty_sample_team_contract.sh <package stata dir> <new scratch dir> [negative-control]
set -u
PKG=${1:?package stata directory}
OUT=${2:?new scratch directory}
NEG=0
[ "${3:-}" = negative-control ] && NEG=1
STATA=${STATA:-stata-mp}
HERE=$(cd "$(dirname "$0")" && pwd)
PKG=$(cd "$PKG" && pwd) || exit 2
for f in xhdfe.ado xfepout.ado xhdfe.plugin xfepout.plugin; do
  [ -f "$PKG/$f" ] || { echo "refusing: no $f in $PKG" >&2; exit 2; }
done
if [ -e "$OUT" ]; then echo "refusing to reuse $OUT" >&2; exit 2; fi
case "$OUT" in /*) ;; *) OUT="$PWD/$OUT" ;; esac
mkdir -p "$OUT/vista" && cp "$HERE/empty_sample_team_contract.do" "$OUT/" || exit 2
ulimit -c 0  # the crashes of the negative control leave no core file
# every XHDFE_* and OMP_* variable of the caller is removed, and LD_LIBRARY_PATH
clean=(env -u LD_LIBRARY_PATH)
while IFS= read -r -d '' var; do
  case ${var%%=*} in XHDFE_*|OMP_*) clean+=(-u "${var%%=*}") ;; esac
done < <(env -0)
status=0
fail() { echo "FAIL $*"; status=1; }
cases=()
for design in one allpruned cascade; do
  for consumer in xfepout_gen xfepout_clear xhdfe; do
    for t in 1 2 8 24; do cases+=("$consumer $t cpu $design plain"); done
  done
done
for variant in fw cluster; do
  for consumer in xfepout_gen xhdfe; do
    for t in 1 2 24; do cases+=("$consumer $t cpu allpruned $variant"); done
  done
done
if [ "${CUDA:-0}" = 1 ]; then
  for consumer in xfepout_gen xhdfe; do
    for t in 1 2; do cases+=("$consumer $t cuda allpruned plain"); done
  done
fi
# session <mode> <folder> <do-file arguments...>; prints how the session ended: done, error or crash
session() {
  local mode=$1 dir=$2; shift 2
  mkdir -p "$dir/home" "$dir/tmp"
  ( cd "$dir" && "${clean[@]}" HOME="$dir/home" STATATMP="$dir/tmp" XHDFE_STATA_ADOPATH="$PKG" \
      "$STATA" -q -b do "$OUT/empty_sample_team_contract.do" "$mode" "$@" > stdout.txt 2> stderr.txt )
  local log="$dir/empty_sample_team_contract.log"
  if [ "$mode" = vista ]; then
    if grep -q '^ES_VISTA_DONE' "$log" 2>/dev/null; then echo done
    elif grep -q '^r([0-9]*);' "$log" 2>/dev/null; then echo error
    else echo crash; fi
  elif grep -q '^ES_DONE' "$log" 2>/dev/null; then echo done
  else echo crash; fi
}
declare -A END_V END_E RESULT VARS GPU
for spec in "${cases[@]}"; do
  read -r consumer t backend design variant <<< "$spec"
  name="${consumer}_t${t}_${backend}_${design}_${variant}"
  END_V[$name]=$(session vista "$OUT/$name/vista" $spec)
  awk '/^ES_BEGIN/{on=1; next} on && !/^\. / && !/^> / && !/^end of do-file/' \
      "$OUT/$name/vista/empty_sample_team_contract.log" > "$OUT/vista/$name.txt" 2>/dev/null
  END_E[$name]=$(session estado "$OUT/$name/estado" $spec)
  RESULT[$name]=$(grep -m1 '^ESRESULT' "$OUT/$name/estado/empty_sample_team_contract.log" 2>/dev/null)
  VARS[$name]=$(grep -m1 '^ESVARS' "$OUT/$name/estado/empty_sample_team_contract.log" 2>/dev/null)
  GPU[$name]=$(grep -m1 '^ESGPU' "$OUT/$name/estado/empty_sample_team_contract.log" 2>/dev/null)
  echo "$name vista ${END_V[$name]} estado ${END_E[$name]} ${RESULT[$name]#ESRESULT } ${GPU[$name]#ESGPU }"
done
field() { sed -n "s/.* $2=\\([^ ]*\\).*/\\1/p" <<< " ${1#ESRESULT }"; }
crashed=0
for spec in "${cases[@]}"; do
  read -r consumer t backend design variant <<< "$spec"
  name="${consumer}_t${t}_${backend}_${design}_${variant}"
  one="${consumer}_t1_${backend}_${design}_${variant}"
  r=${RESULT[$name]}
  if [ "$NEG" = 1 ] && [ "$t" != 1 ] && [ "${consumer#xfepout}" != "$consumer" ]; then
    # the negative control: xfepout on a team must crash, in both sessions
    if [ "${END_V[$name]}" = crash ] && [ "${END_E[$name]}" = crash ]; then crashed=$((crashed + 1))
    else fail "$name: the package before G was expected to crash, not ${END_V[$name]}/${END_E[$name]}"; fi
    continue
  fi
  [ "${END_V[$name]}" != crash ] && [ "${END_E[$name]}" = done ] || { fail "$name: the session crashed"; continue; }
  if [ "$NEG" = 0 ] && [ "$t" = 1 ]; then
    grep -q 'no observations left for estimation' "$OUT/vista/$name.txt" || fail "$name: the output does not say why"
    # Package H: the note names what is left (generate(): the partialled variables missing, the marker 0).
    case $consumer in
      xfepout_gen) grep -qx 'Note: r_y r_x1 r_x2 are missing in every observation.' "$OUT/vista/$name.txt" &&
                   grep -qx 'Note: s_ is 0 in every observation.' "$OUT/vista/$name.txt" ||
                   fail "$name: the note does not name the variables and the marker" ;;
      xfepout_clear) grep -qx 'Note: the data in memory are left without observations.' "$OUT/vista/$name.txt" ||
                     fail "$name: the note does not say that no observation is left" ;;
    esac
    if [ "$backend" = cuda ]; then
      cpu="${consumer}_t1_cpu_${design}_${variant}"
      [ "$r" = "${RESULT[$cpu]}" ] && [ "${VARS[$name]}" = "${VARS[$cpu]}" ] ||
        fail "$name: $r ${VARS[$name]} against the CPU's ${RESULT[$cpu]} ${VARS[$cpu]}"
    fi
  fi
  # Package H: CUDA requested and nothing to absorb: r(0), e(gpu_status) empty_sample, no GPU tried or used.
  if [ "$NEG" = 0 ] && [ "$backend" = cuda ] && [ "$consumer" = xfepout_gen ]; then
    [ "${GPU[$name]}" = "ESGPU gpu_status=empty_sample gpu_used=0 gpu_attempted=0 gpu_status_code=0" ] &&
      [ "$(field "$r" rc)" = 0 ] || fail "$name: ${GPU[$name]} $r"
  fi
  if [ "$t" = 1 ] && [ "$backend" = cpu ]; then
    case $consumer in
      xfepout_gen) [ "$(field "$r" rc)" = 0 ] && [ "$(field "$r" N_after)" = "$(field "$r" N_before)" ] &&
                   [ "$(field "$r" generated_nonmissing)" = 0 ] && [ "$(field "$r" sample_ones)" = 0 ] &&
                   [ "$(field "$r" e_N)" = 0 ] && [ "$(field "$r" e_cmd)" = xfepout ] &&
                   [ "${VARS[$name]%% signature=*}" = "ESVARS created=r_y r_x1 r_x2 s_" ] ;;
      xfepout_clear) [ "$(field "$r" rc)" = 0 ] && [ "$(field "$r" N_after)" = 0 ] && [ "$(field "$r" e_N)" = 0 ] &&
                     [ "$(field "$r" e_cmd)" = xfepout ] ;;
      xhdfe) [ "$(field "$r" rc)" = 2001 ] && [ "$(field "$r" e_N)" = -1 ] ;;
    esac || fail "$name: not the outcome of one thread before package G: $r"
  elif [ "$t" != 1 ]; then
    [ "$r" = "${RESULT[$one]}" ] || fail "$name: $r against one thread ${RESULT[$one]}"
    [ "${VARS[$name]}" = "${VARS[$one]}" ] || fail "$name: ${VARS[$name]} against one thread ${VARS[$one]}"
    cmp -s "$OUT/vista/$name.txt" "$OUT/vista/$one.txt" || fail "$name: the output differs from one thread's"
  fi
done
# Package H: the control with an estimation sample (the rows design, a cycle without singletons): gpubackend(cuda)
# that the GPU does not answer stays refused, with no estimates and no new variable; the exemption is for an empty
# sample only. Two sessions: CUDA hidden from the session (CUDA_VISIBLE_DEVICES empty) and maxiter(1). On this build
# the engine refuses both before the ado's check of a CPU result (r(198): "Requested GPU backend is unavailable; CPU
# fallback is disabled" and "Requested GPU backend did not converge during HDFE partial-out"), so any refusal counts.
if [ "${CUDA:-0}" = 1 ] && [ "$NEG" = 0 ]; then
  for control in "rows_cuda_hidden plain CUDA_VISIBLE_DEVICES=" "rows_cuda_maxiter1 maxiter1"; do
    read -r name variant extra <<< "$control"
    dir="$OUT/$name"
    mkdir -p "$dir/home" "$dir/tmp"
    # shellcheck disable=SC2086
    ( cd "$dir" && "${clean[@]}" $extra HOME="$dir/home" STATATMP="$dir/tmp" XHDFE_STATA_ADOPATH="$PKG" \
        "$STATA" -q -b do "$OUT/empty_sample_team_contract.do" estado xfepout_gen 1 cuda rows "$variant" \
        > stdout.txt 2> stderr.txt )
    r=$(grep -m1 '^ESRESULT' "$dir/empty_sample_team_contract.log" 2>/dev/null)
    why=$(sed -n '/^\. capture noisily `call/,/^\. local rc/p' "$dir/empty_sample_team_contract.log" 2>/dev/null |
          grep -v '^\. ' | grep -v '^ *$' | head -2 | tr '\n' ' ')
    echo "$name ${r#ESRESULT } | $why"
    rc=$(field "$r" rc)
    [ -n "$rc" ] && [ "$rc" != 0 ] && [ "$(field "$r" generated_nonmissing)" = -1 ] && [ "$(field "$r" e_cmd)" = "" ] ||
      fail "$name: a CUDA request the GPU did not answer was not refused: $r"
  done
fi
# Package H, A5 (16 December 2026): under compatibility(environment) and without gpubackend(), XHDFE_GPU_BACKEND=cuda
# asks for the device as gpubackend(cuda) does: on the empty sample, the ESRESULT and ESVARS lines of the CPU's,
# e(gpu_status) empty_sample, nothing tried or used, r(0).
if [ "${CUDA:-0}" = 1 ] && [ "$NEG" = 0 ]; then
  name=xfepout_gen_t1_envcuda_allpruned_plain
  cpu=xfepout_gen_t1_cpu_allpruned_plain
  dir="$OUT/$name"
  mkdir -p "$dir/home" "$dir/tmp"
  ( cd "$dir" && "${clean[@]}" XHDFE_GPU_BACKEND=cuda HOME="$dir/home" STATATMP="$dir/tmp" XHDFE_STATA_ADOPATH="$PKG" \
      "$STATA" -q -b do "$OUT/empty_sample_team_contract.do" estado xfepout_gen 1 envcuda allpruned plain \
      > stdout.txt 2> stderr.txt )
  r=$(grep -m1 '^ESRESULT' "$dir/empty_sample_team_contract.log" 2>/dev/null)
  v=$(grep -m1 '^ESVARS' "$dir/empty_sample_team_contract.log" 2>/dev/null)
  g=$(grep -m1 '^ESGPU' "$dir/empty_sample_team_contract.log" 2>/dev/null)
  echo "$name ${r#ESRESULT } ${g#ESGPU }"
  [ -n "$r" ] && [ "$r" = "${RESULT[$cpu]}" ] && [ "$v" = "${VARS[$cpu]}" ] &&
    [ "$g" = "ESGPU gpu_status=empty_sample gpu_used=0 gpu_attempted=0 gpu_status_code=0" ] ||
    fail "$name: $r $v $g against the CPU's ${RESULT[$cpu]} ${VARS[$cpu]}"
fi
if [ "$NEG" = 1 ]; then
  [ "$crashed" -gt 0 ] || fail "negative control: no crash at all"
  echo "negative control: $crashed xfepout cases on a team crashed in both sessions"
  echo "EMPTY_SAMPLE_TEAM_STATA_CONTRACT NEGATIVE_CONTROL $([ $status = 0 ] && echo PASS || echo FAIL)"
else
  echo "EMPTY_SAMPLE_TEAM_STATA_CONTRACT $([ $status = 0 ] && echo PASS || echo FAIL)"
fi
exit $status
