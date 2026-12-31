#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"

usage() {
  echo "usage: run_stata_tests.sh [--optimisation-diagnostics] [--only <pattern>]..." >&2
}

# --optimisation-diagnostics runs only the optimisation diagnostics, as before;
# --only <pattern> (repeatable) runs the blocks whose names match one of the
# shell patterns (for instance 'string_id:*'), to repeat blocks without the rest.
OPTIMISATION_ONLY=0
ONLY_PATTERNS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --optimisation-diagnostics) OPTIMISATION_ONLY=1 ;;
    --only)
      [[ $# -ge 2 ]] || { usage; exit 2; }
      ONLY_PATTERNS+=("$2")
      shift
      ;;
    *) usage; exit 2 ;;
  esac
  shift
done

selected() {  # selected <block name>: true when no --only was given or a pattern matches
  local pattern
  [[ ${#ONLY_PATTERNS[@]} -eq 0 ]] && return 0
  for pattern in "${ONLY_PATTERNS[@]}"; do
    # shellcheck disable=SC2053
    [[ "$1" == ${pattern} ]] && return 0
  done
  return 1
}

STATA_BIN="${STATA_BIN:-stata-mp}"
if ! command -v "${STATA_BIN}" >/dev/null 2>&1; then
  if command -v stata-se >/dev/null 2>&1; then
    STATA_BIN="stata-se"
  elif command -v stata >/dev/null 2>&1; then
    STATA_BIN="stata"
  else
    echo "Error: Stata executable not found. Set STATA_BIN=/path/to/stata." >&2
    exit 127
  fi
fi

if [[ "${XHDFE_BUILD_STATA_PLUGIN:-0}" == "1" ]]; then
  (
    cd "${REPO_ROOT}/stata"
    # shellcheck disable=SC2086
    bash tools/build-plugin.sh ${XHDFE_STATA_BUILD_ARGS:-}
    # shellcheck disable=SC2086
    bash tools/build-xfepout-plugin.sh ${XHDFE_STATA_BUILD_ARGS:-}
  )
fi

export XHDFE_REPO_ROOT="${REPO_ROOT}"
export XHDFE_STATA_TEST_DIR="${SCRIPT_DIR}"
export XHDFE_STATA_ADOPATH="${XHDFE_STATA_ADOPATH:-${REPO_ROOT}/stata}"

OUT_DIR="${XHDFE_STATA_TEST_OUTPUT:-${SCRIPT_DIR}/output}"
mkdir -p "${OUT_DIR}"

# ---------------------------------------------------------------------------
# Blocks. Every block runs in a subshell with errexit, so that a failure ends
# the block and the runner goes on to the next one; a block that cannot run
# here calls skip with the reason. The summary at the end lists every block as
# PASS, FAIL or SKIP (with the reason), and the runner exits 1 when any block
# failed. xhdfe and xfepout read no XHDFE_ variable of the process outside
# compatibility(environment): every block selects the engine's settings
# through the call (optsettings(), the session's $XHDFE_OPTSETTINGS or a
# dedicated option). The variables the runner sets are its own inputs (paths,
# XHDFE_TEST_CUDA) or the test hooks a leg names.
# ---------------------------------------------------------------------------
BLOCK_NAMES=()
BLOCK_STATUS=()
BLOCK_NOTES=()
# The reason of the last block that skipped (one file, rewritten by each block).
SKIP_NOTE="${OUT_DIR}/.block_skip_note"

skip() {  # inside a block: skip <reason>
  printf '%s\n' "$*" > "${SKIP_NOTE}"
  exit 77
}

block() {  # block <name> <function> [arguments...]
  local name="$1" rc started status note
  shift
  selected "${name}" || return 0
  : > "${SKIP_NOTE}"
  echo "=== ${name}"
  started=${SECONDS}
  # Not inside if, || or &&: errexit must stay in force inside the block.
  set +e
  ( set -e; "$@" )
  rc=$?
  set -e
  note=""
  if [[ ${rc} -eq 0 ]]; then
    status=PASS
  elif [[ ${rc} -eq 77 ]]; then
    status=SKIP
    note="$(head -n 1 "${SKIP_NOTE}")"
  else
    status=FAIL
    note="exit ${rc}"
  fi
  BLOCK_NAMES+=("${name}")
  BLOCK_STATUS+=("${status}")
  BLOCK_NOTES+=("${note}")
  echo "--- ${status} ${name} ($((SECONDS - started)) s)${note:+: ${note}}"
}

print_summary() {  # the summary on stdout and in OUT_DIR/summary.txt; returns 1 when a block failed
  local i pass=0 fail=0 skipped=0 summary="${OUT_DIR}/summary.txt"
  if [[ ${#BLOCK_NAMES[@]} -eq 0 ]]; then
    echo "no block matches the --only patterns" >&2
    return 2
  fi
  for ((i = 0; i < ${#BLOCK_NAMES[@]}; i++)); do
    case "${BLOCK_STATUS[i]}" in
      PASS) pass=$((pass + 1)) ;;
      FAIL) fail=$((fail + 1)) ;;
      SKIP) skipped=$((skipped + 1)) ;;
    esac
  done
  {
    echo "Stata suite summary: ${#BLOCK_NAMES[@]} blocks, package ${XHDFE_STATA_ADOPATH}, XHDFE_TEST_CUDA=${XHDFE_TEST_CUDA:-0}"
    for ((i = 0; i < ${#BLOCK_NAMES[@]}; i++)); do
      printf '%-4s %s%s\n' "${BLOCK_STATUS[i]}" "${BLOCK_NAMES[i]}" "${BLOCK_NOTES[i]:+: ${BLOCK_NOTES[i]}}"
    done
    echo "STATA_SUITE_SUMMARY pass=${pass} fail=${fail} skip=${skipped}"
  } > "${summary}"
  echo
  cat "${summary}"
  [[ ${fail} -eq 0 ]]
}

require_cuda() {
  [[ "${XHDFE_TEST_CUDA:-0}" == "1" ]] || skip "a CUDA leg: it runs with XHDFE_TEST_CUDA=1"
}

# stata_marker <directory> <log> <marker> <do-file> [arguments...]: one fresh
# batch session from <directory>; the log must hold the marker as a whole line.
stata_marker() {
  local dir="$1" log="$2" marker="$3"
  shift 3
  mkdir -p "${dir}"
  ( cd "${dir}" && "${STATA_BIN}" -q -b do "$@" )
  if ! grep -Fxq "${marker}" "${dir}/${log}"; then
    echo "missing marker ${marker} in ${dir}/${log}. Last log lines:" >&2
    tail -n 80 "${dir}/${log}" >&2
    return 1
  fi
}

# ---------------------------------------------------------------------------
# Optimisation diagnostics, one block per leg.
# ---------------------------------------------------------------------------
optimisation_leg() {
  local leg="$1" mode script log marker library_dir found
  mode="${leg}"
  script=optimisation_diagnostics
  local -a environment=()
  case "${leg}" in
    cuda|decline_sparse_cuda) require_cuda ;;
    device)
      require_cuda
      LC_ALL=C grep -aq XHDFE_TEST_READY_RESIDENT_LATE "${XHDFE_STATA_ADOPATH}/xhdfe.plugin" ||
        skip "the plugin has no resident device hook (XHDFE_TEST_READY_RESIDENT_LATE)"
      ;;
    resident)
      require_cuda
      [[ -r "${XHDFE_STATA_ADOPATH}/xhdfe_rgpu_absorb_sm90_v2.so" ]] ||
        skip "the package has no xhdfe_rgpu_absorb_sm90_v2.so"
      # xhdfeupload initialises CUDA through CuPy, which loads libnvrtc.so.12 from
      # LD_LIBRARY_PATH (without it the upload stays on the CPU and the leg fails).
      found=0
      while IFS= read -r library_dir; do
        if [[ -n "${library_dir}" ]] && compgen -G "${library_dir}/libnvrtc.so.12*" >/dev/null; then
          found=1
        fi
      done < <(printf '%s\n' "${LD_LIBRARY_PATH:-}" | tr ':' '\n')
      [[ ${found} -eq 1 ]] ||
        skip "xhdfeupload needs CuPy's CUDA libraries (libnvrtc.so.12) on LD_LIBRARY_PATH"
      ;;
  esac
  case "${leg}" in
    decoder) script=optimisation_snapshot_decoder ;;
    # The cpu leg's check of compatibility(environment) imports this variable.
    cpu) environment+=(XHDFE_REDUCED_PCG=0) ;;
    # reducedpcgruns() belongs to the command: this variable must do nothing.
    runs) environment+=(XHDFE_REDUCED_PCG_RUNS=0) ;;
    mlsmr) script=mlsmr_optimisation_diagnostics ;;
    # Package E (E5): a tier attempt declined at the certificate after the sparse-rank index.
    decline_sparse|decline_sparse_cuda) environment+=(XHDFE_TEST_REDUCED_PCG_DECLINE=certificate) ;;
    # Package G (G3): the joint attempt discarded after its factor exists, and repeated without it.
    joint_retry) environment+=(XHDFE_TEST_REDUCED_PCG_JOINT=force,memory_after_build) ;;
  esac
  mkdir "${OPTIMISATION_DIR}/${leg}"
  (
    cd "${OPTIMISATION_DIR}/${leg}"
    env ${environment[@]+"${environment[@]}"} "${STATA_BIN}" -q -b do "${SCRIPT_DIR}/${script}.do" "${mode}"
  )
  log="${OPTIMISATION_DIR}/${leg}/${script}.log"
  marker="OPTIMISATION_DIAGNOSTICS_PASS ${mode}"
  if ! grep -Fxq "${marker}" "${log}" || grep -Eq '^r\([0-9]+\);' "${log}"; then
    echo "Stata optimisation diagnostics failed in ${leg}" >&2
    tail -n 80 "${log}" >&2
    return 1
  fi
  echo "Stata optimisation diagnostics passed in ${leg}"
}

# One new directory for the legs of this run, made before the blocks run in
# subshells (and only when a leg is selected).
OPTIMISATION_DIR=""
for leg in decoder cpu split runs mlsmr decline_sparse retry joint_retry cuda decline_sparse_cuda device resident; do
  if selected "optimisation:${leg}" && [[ -z "${OPTIMISATION_DIR}" ]]; then
    OPTIMISATION_DIR="$(mktemp -d "${OUT_DIR}/optimisation.XXXXXX")"
  fi
  block "optimisation:${leg}" optimisation_leg "${leg}"
done
if [[ ${OPTIMISATION_ONLY} -eq 1 ]]; then
  print_summary
  exit
fi

# ---------------------------------------------------------------------------
# The certification log (testall.do) and the Gelbach output it must carry.
# ---------------------------------------------------------------------------
LOG_FILE="${OUT_DIR}/testall.log"
certification() {
  (
    cd "${OUT_DIR}"
    "${STATA_BIN}" -b do "${SCRIPT_DIR}/testall.do"
  )
  if ! grep -q "XHDFE STATA CERTIFICATION TESTS COMPLETED SUCCESSFULLY" "${LOG_FILE}"; then
    echo "Stata certification failed. Last log lines:" >&2
    tail -n 80 "${LOG_FILE}" >&2
    return 1
  fi
  # Human-facing Gelbach output is a public contract: keep the integrated
  # coefficient/block layout and audible diagnostics from silently reverting to
  # separate raw matrix dumps or generic "see r(notes)" messages.
  local marker
  local -a gelbach_markers=(
    "Gelbach decomposition of coefficient movement"
    "Movement = base coefficient - full coefficient"
    "Coefficient: x1"
    "Covariate blocks"
    "Absorbed fixed effects"
    "All fixed effects (subtotal)"
    "Total movement"
    "Result status"
    "FE mobility components (connected_worker connected_firm)"
    "Selected FE pair: connected; connected mode require"
    "connected(require) failed"
    "connected(require) requires exactly two FE dimensions"
    "FE X1-row split: normalization_dependent"
    "per-FE-dimension X1-row contributions are normalization-dependent"
    "per-FE-dimension X1-row contributions are not connectivity-certified"
    "0 (imposed)"
    "Summation check (max absolute residual)"
    "Interpretation: specification accounting, not causal mediation."
    "Reported focal coefficient(s):"
    "Shares: signed fraction of total movement"
    "Share inference: delta method using the joint component covariance."
    "Share inference: full delta method using Var(b_base) and Cov(delta,b_base)."
    "near-FE-collinear focal"
    "few clusters (G < 30)"
    "shares and confidence intervals are undefined and returned missing"
    "observed x2 group 1 is severely ill-conditioned"
    "absorbed-target inference is not certified for this VCE"
  )
  for marker in "${gelbach_markers[@]}"; do
    if ! grep -Fq "${marker}" "${LOG_FILE}"; then
      echo "Stata certification failed: missing Gelbach output marker: ${marker}" >&2
      return 1
    fi
  done
  if grep -Fq "Gelbach inferential diagnostic; see r(notes)" "${LOG_FILE}"; then
    echo "Stata certification failed: Gelbach warning regressed to a generic r(notes) pointer" >&2
    return 1
  fi
  if grep -Fq "Contributions (delta):" "${LOG_FILE}"; then
    echo "Stata certification failed: Gelbach display regressed to separate raw matrix dumps" >&2
    return 1
  fi
  grep -h '^XFEPOUT_CACHE_COMPATIBILITY' "${LOG_FILE}" || true
  echo "Stata certification log: ${LOG_FILE}"
}
block certification certification

gelbach_bootstrap() {
  stata_marker "${OUT_DIR}" xhdfegelbach_bootstrap_smoke.log XHDFEGELBACH_BOOTSTRAP_SMOKE_PASS \
    "${SCRIPT_DIR}/xhdfegelbach_bootstrap_smoke.do"
  echo "Stata Gelbach bootstrap log: ${OUT_DIR}/xhdfegelbach_bootstrap_smoke.log"
}
block gelbach_bootstrap gelbach_bootstrap

# Contracts with a cpu argument and a "<NAME>_PASS cpu" marker, run from OUT_DIR.
cpu_contract() {  # cpu_contract <do-file stem> <marker stem> [extra arguments]
  local stem="$1" marker="$2"
  shift 2
  stata_marker "${OUT_DIR}" "${stem}.log" "${marker} cpu" "${SCRIPT_DIR}/${stem}.do" cpu "$@"
}
block version cpu_contract version_contract VERSION_CONTRACT_PASS
block saturated_statistics cpu_contract saturated_statistics_contract SATURATED_STATISTICS_CONTRACT_PASS
block absorb_interaction cpu_contract absorb_interaction_contract ABSORB_INTERACTION_CONTRACT_PASS
block absorb_terms cpu_contract absorb_terms_contract ABSORB_TERMS_CONTRACT_PASS
block checked_read cpu_contract checked_read_contract CHECKED_READ_CONTRACT_PASS
block cluster_interaction cpu_contract cluster_interaction_contract CLUSTER_INTERACTION_CONTRACT_PASS
block group_interaction cpu_contract group_interaction_contract GROUP_INTERACTION_CONTRACT_PASS
block xfepout_weights cpu_contract xfepout_weights_contract XFEPOUT_WEIGHTS_CONTRACT_PASS

# The switches of the routes added in 2.44.0: each one is read by the fit it concerns and changes what that fit does.
route_settings() {
  stata_marker "${OUT_DIR}" route_settings_contract.log ROUTE_SETTINGS_PASS "${SCRIPT_DIR}/route_settings_contract.do"
}
block route_settings route_settings

# ---------------------------------------------------------------------------
# String identifiers coded in a temporary frame (_xhdfe_string_group) against
# the same package and plugin with egen at those sites (the native arm). Five
# fresh processes in one folder, since compare reads the files of the two
# battery arms. The profile step asks for its line through the helper's option
# and optsettings(profile_cpu(on)). The log of each step is kept as
# string_id_encoding_<step>.log.
# ---------------------------------------------------------------------------
STRING_ID_DIR="${OUT_DIR}/string_id_encoding"
string_id_step() {  # string_id_step <arguments> <marker>
  local args="$1" marker="$2" log
  log="string_id_encoding_${args// /_}.log"
  mkdir -p "${STRING_ID_DIR}"
  (
    cd "${STRING_ID_DIR}"
    unset XHDFE_PROFILE_CPU
    # shellcheck disable=SC2086
    "${STATA_BIN}" -q -b do "${SCRIPT_DIR}/string_id_encoding_contract.do" ${args} \
      2> "${log%.log}.stderr"
    cp string_id_encoding_contract.log "${log}"
  )
  if ! grep -Fxq "${marker}" "${STRING_ID_DIR}/${log}"; then
    echo "Stata string-identifier encoding contract failed (${args}). Last log lines:" >&2
    tail -n 80 "${STRING_ID_DIR}/${log}" >&2
    return 1
  fi
  if [[ "${args}" == codes ]]; then
    grep -h '^STRING_ID_NOT_RUN ' "${STRING_ID_DIR}/${log}" || true
  fi
  echo "Stata string-identifier encoding contract: ${args} passed"
}
block string_id:codes string_id_step codes STRING_ID_ENCODING_CODES_PASS
block string_id:profile string_id_step profile STRING_ID_ENCODING_PROFILE_PASS
block string_id:battery_patched string_id_step "battery patched" "STRING_ID_ENCODING_BATTERY_DONE patched"
block string_id:battery_native string_id_step "battery native" "STRING_ID_ENCODING_BATTERY_DONE native"
block string_id:compare string_id_step compare STRING_ID_ENCODING_CONTRACT_PASS

# ---------------------------------------------------------------------------
# IV contracts.
# ---------------------------------------------------------------------------
iv_firststage() {
  cpu_contract iv_firststage_contract IV_FIRSTSTAGE_CONTRACT_PASS
  echo "Stata IV first-stage log: ${OUT_DIR}/iv_firststage_contract.log"
}
block iv_firststage iv_firststage

analytic_cpu_contract() {  # analytic_cpu_contract <do-file stem in tests/analytic_precision> <marker stem>
  stata_marker "${OUT_DIR}" "$1.log" "$2 cpu" "${SCRIPT_DIR}/../analytic_precision/$1.do" cpu
  echo "Stata log: ${OUT_DIR}/$1.log"
}
block iv_repeated_control analytic_cpu_contract iv_repeated_control_contract IV_REPEATED_CONTROL_CONTRACT_PASS
block iv_proportional_instrument analytic_cpu_contract iv_proportional_instrument_contract \
  IV_PROPORTIONAL_INSTRUMENT_CONTRACT_PASS
block iv_firststage_alias cpu_contract iv_firststage_alias_contract IV_FIRSTSTAGE_ALIAS_CONTRACT_PASS
block cg_near_redundant cpu_contract cg_near_redundant_contract CG_NEAR_REDUNDANT_CONTRACT_PASS 1

# ---------------------------------------------------------------------------
# Input readers. fused_read_contract.do chooses the reader from its label
# through the session's $XHDFE_OPTSETTINGS (fused: the default; column:
# fused_read(off); serial4: parallel_read(off); parallel4: parallel_read(on)
# parallel_read_min_values(1)), always with profile_cpu(on), so that the
# plugin prints its read_*_mode lines and the input fingerprints on stderr.
# ---------------------------------------------------------------------------
fused_read_leg() {  # fused_read_leg <label> <threads>
  local label="$1" threads="$2" dir="${OUT_DIR}/fused_read_$1"
  mkdir -p "${dir}"
  (
    cd "${dir}"
    unset OMP_NUM_THREADS
    "${STATA_BIN}" -q -b do "${SCRIPT_DIR}/fused_read_contract.do" "${label}" "${threads}" \
      2> fused_read_contract.stderr
    grep -o 'label=input_digest value=[0-9]*' fused_read_contract.stderr > input_digests.txt || true
  )
  if ! grep -Fxq "FUSED_READ_CONTRACT_PASS ${label}" "${dir}/fused_read_contract.log"; then
    echo "Stata fused-read contract failed (${label} reader). Last log lines:" >&2
    tail -n 80 "${dir}/fused_read_contract.log" >&2
    return 1
  fi
}

# The fused input read (one pass by observation) and the column readers must
# hand the estimator the same inputs: identical input fingerprints, identical
# single-thread results bit for bit, and the same code and words for invalid
# identifiers. One fresh process per reader.
FUSED_DIR="${OUT_DIR}/fused_read_fused"
COLUMN_DIR="${OUT_DIR}/fused_read_column"
fused_read() {
  fused_read_leg fused 1
  fused_read_leg column 1
  if ! grep -q 'label=read_fused_mode done=1' "${FUSED_DIR}/fused_read_contract.stderr" ||
     ! grep -q 'id_columns_left_to_column_reader=[1-9]' "${FUSED_DIR}/fused_read_contract.stderr" ||
     grep -q 'label=read_fused_mode' "${COLUMN_DIR}/fused_read_contract.stderr"; then
    echo "Stata fused-read contract failed: the two runs did not exercise the two readers" >&2
    return 1
  fi
  if [[ ! -s "${FUSED_DIR}/input_digests.txt" ]] ||
     ! cmp -s "${FUSED_DIR}/input_digests.txt" "${COLUMN_DIR}/input_digests.txt"; then
    echo "Stata fused-read contract failed: input fingerprints differ between readers" >&2
    return 1
  fi
  if ! cmp -s "${FUSED_DIR}/fused_read_contract_fused.txt" "${COLUMN_DIR}/fused_read_contract_column.txt"; then
    echo "Stata fused-read contract failed: results differ between readers" >&2
    diff "${FUSED_DIR}/fused_read_contract_fused.txt" "${COLUMN_DIR}/fused_read_contract_column.txt" | head -n 20 >&2
    return 1
  fi
  echo "Stata fused-read contract: $(wc -l < "${FUSED_DIR}/input_digests.txt") input fingerprints and all results identical"
}
block fused_read fused_read

# The parallel reader (row blocks read by several threads; on any anomaly the
# serial fused reader reads everything again) against the serial fused reader,
# both with four threads: identical input fingerprints, also identical to those
# of the one-thread runs, and identical results byte for byte. The parallel run
# forces the reader (parallel_read(on)) and lowers its size threshold
# (parallel_read_min_values(1)), so that every sample of the contract goes
# through it; the serial run sets parallel_read(off). The read team is the
# fit's own team for the selected rows, at most one thread per block. The
# plugin's read_parallel_mode lines must show: the parallel reader with teams
# of three (three blocks) and four (five blocks); at least one anomaly sent
# back to the serial reader (the invalid individual identifier in a later
# block); the threading switches governing the read in automatic mode
# (targetrowsperthread(10000): three threads over three blocks; with
# maxthreads(2): two; targetrowsperthread(500000): serial); the serial reader
# kept for alias variables when this Stata has them; and no parallel pass at
# all in the serial run. OMP_NUM_THREADS is unset so that the automatic team
# starts from the default OpenMP team. It compares its fingerprints with those
# of the fused_read block.
parallel_read() {
  local processors serial4_modes parallel4_modes serial4_expected
  processors="$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 0)"
  (( processors >= 4 )) ||
    skip "it requires 4 logical processors for its four-thread pair; found ${processors}"
  [[ -s "${FUSED_DIR}/input_digests.txt" ]] || {
    echo "Stata parallel-read contract failed: no input fingerprints from the fused_read block" >&2
    return 1
  }
  fused_read_leg serial4 4
  fused_read_leg parallel4 4
  local SERIAL4_DIR="${OUT_DIR}/fused_read_serial4" PARALLEL4_DIR="${OUT_DIR}/fused_read_parallel4"
  serial4_modes="$(grep 'label=read_parallel_mode ' "${SERIAL4_DIR}/fused_read_contract.stderr" || true)"
  parallel4_modes="$(grep 'label=read_parallel_mode ' "${PARALLEL4_DIR}/fused_read_contract.stderr" || true)"
  serial4_expected=' allowed=0 reason=switch_off select_team=1 select_fallback=0 read=0 team=1 fallback=0 '
  if [[ -z "${serial4_modes}" ]] ||
     [[ "$(grep -Fvc -- "${serial4_expected}" <<< "${serial4_modes}" || true)" != "0" ]] ||
     ! grep -Eq ' reason=switch_on select_team=3 select_fallback=0 read=1 team=3 fallback=0 workers=3 core_threads=4 blocks=3 .* requested=4$' <<< "${parallel4_modes}" ||
     ! grep -Eq ' reason=switch_on select_team=4 select_fallback=0 read=1 team=4 fallback=0 workers=4 core_threads=4 blocks=5 .* requested=4$' <<< "${parallel4_modes}" ||
     ! grep -Fq ' read=0 team=3 fallback=1 ' <<< "${parallel4_modes}"; then
    echo "Stata fused-read contract failed: the four-thread runs did not exercise the serial and the parallel reader" >&2
    return 1
  fi
  if ! grep -Eq ' read=1 team=3 fallback=0 workers=3 core_threads=4 blocks=3 .* requested=0$' <<< "${parallel4_modes}" ||
     ! grep -Eq ' read=1 team=2 fallback=0 workers=2 core_threads=2 blocks=3 .* requested=0$' <<< "${parallel4_modes}" ||
     ! grep -Eq ' select_team=1 select_fallback=0 read=0 team=1 fallback=0 workers=0 core_threads=1 blocks=3 .* requested=0$' <<< "${parallel4_modes}"; then
    echo "Stata fused-read contract failed: the threading switches did not govern the parallel read" >&2
    return 1
  fi
  if grep -Fxq "FUSED_READ_CONTRACT_ALIAS ran" "${PARALLEL4_DIR}/fused_read_contract.log" &&
     ! grep -Fq ' reason=alias_variables select_team=1 select_fallback=0 read=0 team=1 fallback=0 ' <<< "${parallel4_modes}"; then
    echo "Stata fused-read contract failed: a call with an alias variable did not keep the serial reader" >&2
    return 1
  fi
  if [[ ! -s "${SERIAL4_DIR}/input_digests.txt" ]] ||
     ! cmp -s "${SERIAL4_DIR}/input_digests.txt" "${PARALLEL4_DIR}/input_digests.txt" ||
     ! cmp -s "${FUSED_DIR}/input_digests.txt" "${PARALLEL4_DIR}/input_digests.txt"; then
    echo "Stata fused-read contract failed: input fingerprints differ between the serial and the parallel reader" >&2
    return 1
  fi
  if ! cmp -s "${SERIAL4_DIR}/fused_read_contract_serial4.txt" "${PARALLEL4_DIR}/fused_read_contract_parallel4.txt"; then
    echo "Stata fused-read contract failed: results differ between the serial and the parallel reader" >&2
    diff "${SERIAL4_DIR}/fused_read_contract_serial4.txt" "${PARALLEL4_DIR}/fused_read_contract_parallel4.txt" | head -n 20 >&2
    return 1
  fi
  echo "Stata parallel-read contract: $(wc -l < "${PARALLEL4_DIR}/input_digests.txt") input fingerprints and all four-thread results identical"
}
block parallel_read parallel_read

dkraay_iv() {
  python3 -B "${SCRIPT_DIR}/../analytic_precision/dkraay_iv_influence_contract.py" \
    --extended --backend cpu --package "${XHDFE_STATA_ADOPATH}" \
    --output "${OUT_DIR}/dk_iv_$(date -u +%Y%m%dT%H%M%SZ)_$$"
}
block dkraay_iv dkraay_iv

cuda04() {  # cuda04 <backend>
  [[ "$1" == cpu ]] || require_cuda
  stata_marker "${OUT_DIR}/cuda04_$1" cuda_ordinary_weak_graph_contract.log "CUDA_ORDINARY_WEAK_GRAPH_PASS $1" \
    "${SCRIPT_DIR}/cuda_ordinary_weak_graph_contract.do" "$1"
}
block cuda04:cpu cuda04 cpu
block cuda04:cuda cuda04 cuda

cg_cold_restart_floor() {
  require_cuda
  stata_marker "${OUT_DIR}" cg_cold_restart_floor.log CG_COLD_FLOOR_PASS "${SCRIPT_DIR}/cg_cold_restart_floor.do"
}
block cg_cold_restart_floor cg_cold_restart_floor

# ---------------------------------------------------------------------------
# Thread contract: explicit teams of 1 to 48 threads, then the automatic
# rows-per-thread rule at its row-count boundaries. Three fresh processes: the
# built-in density (kAutoRowsPerThreadAbsorb) and auto_rows_per_thread(500000),
# both with parallel_read(off) so that e(threads_used) is the fit's own team
# and the checks are those of 2.30.1; then the built-in density with the
# parallel read left to the host, as users run it, where the sample selection
# may count a team resolved for the whole range. threads-contract.do takes the
# two settings as its arguments and gives them to every fit through the
# session's $XHDFE_OPTSETTINGS; it refuses to run while OMP_NUM_THREADS is set.
# The explicit teams of 24 and 48 need 48 processors.
# ---------------------------------------------------------------------------
threads_contract() {  # threads_contract <rows per thread: default|N> <read: off|host>
  local processors absorb_rows_per_thread expected dir="${OUT_DIR}/threads_contract_$1_read_$2" log
  processors="$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 0)"
  (( processors >= 48 )) ||
    skip "it requires 48 logical processors for its explicit teams of 24 and 48; found ${processors}"
  absorb_rows_per_thread="$(sed -n 's/^constexpr int kAutoRowsPerThreadAbsorb = \([0-9][0-9]*\);.*$/\1/p' \
    "${REPO_ROOT}/src/hdfe_regressor_v11.cpp")"
  if [[ -z "${absorb_rows_per_thread}" ]]; then
    echo "Stata thread contract failed: kAutoRowsPerThreadAbsorb not found in src/hdfe_regressor_v11.cpp" >&2
    return 1
  fi
  expected="$1"
  [[ "${expected}" != default ]] || expected="${absorb_rows_per_thread}"
  mkdir -p "${dir}"
  (
    cd "${dir}"
    env -u OMP_NUM_THREADS "${STATA_BIN}" -q -b do "${SCRIPT_DIR}/part1/threads-contract.do" "$1" "$2"
  )
  log="${dir}/threads-contract.log"
  if grep -Eq '^r\([0-9]+\);' "${log}" ||
     ! grep -Fxq "PASS: Stata automatic thread rule (rows per thread ${expected})" "${log}" ||
     ! grep -Fxq "PASS: Stata explicit thread contract" "${log}"; then
    echo "Stata thread contract failed ($1, read $2). Last log lines:" >&2
    tail -n 80 "${log}" >&2
    return 1
  fi
  echo "Stata thread contract: rows per thread ${expected}, parallel read $2"
}
block threads:default_read_off threads_contract default off
block threads:500000_read_off threads_contract 500000 off
block threads:default_read_host threads_contract default host

# ---------------------------------------------------------------------------
# The contracts of the packages (tests/stata/*_contract.sh), each in a new
# scratch folder under OUT_DIR/contracts, its output in contracts/<name>.out;
# the contract's exit code and closing marker decide. The contracts that
# compare this package with an earlier one take its folder from
# XHDFE_TEST_REFERENCE_ADOPATH (xhdfe.ado, xfepout.ado and their plugins, an
# xhdfe with optsettings(); package T ran them against the main of 3b0a22415)
# and skip without it; a contract states the further conditions its reference
# must meet. XHDFE_TEST_REGHDFE_ADOPATH, when set, is the folder of reghdfe for
# the contracts that compare with it. The CUDA legs run with XHDFE_TEST_CUDA=1.
# ---------------------------------------------------------------------------
CONTRACTS_DIR="${OUT_DIR}/contracts"

scratch() {  # scratch <name>: a new folder name for one run of a contract
  mkdir -p "${CONTRACTS_DIR}"
  echo "${CONTRACTS_DIR}/$1_$(date -u +%Y%m%dT%H%M%SZ)_$$"
}

require_reference() {
  [[ -n "${XHDFE_TEST_REFERENCE_ADOPATH:-}" ]] ||
    skip "it compares the package with an earlier one: set XHDFE_TEST_REFERENCE_ADOPATH to that package's folder"
  local f
  for f in xhdfe.ado xhdfe.plugin xfepout.ado xfepout.plugin; do
    [[ -f "${XHDFE_TEST_REFERENCE_ADOPATH}/${f}" ]] || {
      echo "XHDFE_TEST_REFERENCE_ADOPATH has no ${f}: ${XHDFE_TEST_REFERENCE_ADOPATH}" >&2
      return 1
    }
  done
}

contract_run() {  # contract_run <name> <closing marker (extended regex)> <command...>
  local name="$1" marker="$2" out rc
  shift 2
  mkdir -p "${CONTRACTS_DIR}"
  out="${CONTRACTS_DIR}/${name}.out"
  set +e
  "$@" > "${out}" 2>&1
  rc=$?
  set -e
  if [[ ${rc} -ne 0 ]] || ! tail -n 3 "${out}" | grep -Eq "${marker}"; then
    echo "contract ${name} failed (exit ${rc}). Last lines of ${out}:" >&2
    tail -n 40 "${out}" >&2
    return 1
  fi
  echo "contract ${name}: $(tail -n 1 "${out}")"
}

cuda_flag() {  # the word a contract takes for its CUDA legs, when XHDFE_TEST_CUDA=1
  [[ "${XHDFE_TEST_CUDA:-0}" == "1" ]] && echo "$1"
  return 0
}

contract_optional_write_failure() {
  contract_run optional_write_failure 'OPTIONAL_WRITE_FAILURE_CONTRACT PASS' \
    bash "${SCRIPT_DIR}/optional_write_failure_contract.sh" "${XHDFE_STATA_ADOPATH}" "$(scratch optional_write_failure)"
}
block contract:optional_write_failure contract_optional_write_failure

contract_runs_trace_geometry() {
  contract_run runs_trace_geometry 'RUNS_TRACE_GEOMETRY_CONTRACT PASS' \
    bash "${SCRIPT_DIR}/runs_trace_geometry_contract.sh" "${XHDFE_STATA_ADOPATH}" "$(scratch runs_trace_geometry)"
}
block contract:runs_trace_geometry contract_runs_trace_geometry

# With XHDFE_TEST_CUDA=1 the cases with gpubackend(cuda) as well (CUDA=1 is the contract's own switch).
contract_empty_sample_team() {
  local cuda=0
  [[ "${XHDFE_TEST_CUDA:-0}" == "1" ]] && cuda=1
  contract_run empty_sample_team 'EMPTY_SAMPLE_TEAM_STATA_CONTRACT PASS' \
    env CUDA="${cuda}" bash "${SCRIPT_DIR}/empty_sample_team_contract.sh" "${XHDFE_STATA_ADOPATH}" \
    "$(scratch empty_sample_team)"
}
block contract:empty_sample_team contract_empty_sample_team

contract_xfepout_profile_method() {
  contract_run xfepout_profile_method 'XFEPOUT_PROFILE_METHOD_CONTRACT PASS' \
    bash "${SCRIPT_DIR}/xfepout_profile_method_contract.sh" "${XHDFE_STATA_ADOPATH}" "$(scratch xfepout_profile_method)"
}
block contract:xfepout_profile_method contract_xfepout_profile_method

contract_cuda_weighted_cpu_route() {
  require_cuda
  contract_run cuda_weighted_cpu_route '^STATUS PASS' \
    bash "${SCRIPT_DIR}/cuda_weighted_cpu_route_contract.sh" "${XHDFE_STATA_ADOPATH}" \
    "$(scratch cuda_weighted_cpu_route)" "${XHDFE_TEST_REGHDFE_ADOPATH:-}"
}
block contract:cuda_weighted_cpu_route contract_cuda_weighted_cpu_route

# The reference must predate package H's xfepout (compatibility()): its plugin is the stale one the new ado refuses.
contract_xfepout_environment() {
  require_reference
  if grep -q 'COMPATibility(string)' "${XHDFE_TEST_REFERENCE_ADOPATH}/xfepout.ado"; then
    skip "it needs a reference from before package H's xfepout (whose plugin the new ado refuses); this one has compatibility()"
  fi
  contract_run xfepout_environment 'XFEPOUT_ENVIRONMENT_CONTRACT PASS' \
    bash "${SCRIPT_DIR}/xfepout_environment_contract.sh" "${XHDFE_STATA_ADOPATH}" "${XHDFE_TEST_REFERENCE_ADOPATH}" \
    "$(scratch xfepout_environment)"
}
block contract:xfepout_environment contract_xfepout_environment

# Package I (2.43.0): the reference must predate package I (an xhdfeakm without compatibility()); its xhdfe.plugin is
# the stale one the new auxiliary ados refuse.
contract_aux_environment() {
  require_reference
  if grep -q 'COMPATibility(string)' "${XHDFE_TEST_REFERENCE_ADOPATH}/xhdfeakm.ado"; then
    skip "it needs a reference from before package I (whose plugin the new ados refuse); this one has compatibility()"
  fi
  contract_run aux_environment 'AUX_ENVIRONMENT_CONTRACT PASS' \
    bash "${SCRIPT_DIR}/aux_environment_contract.sh" "${XHDFE_STATA_ADOPATH}" "${XHDFE_TEST_REFERENCE_ADOPATH}" \
    "$(scratch aux_environment)"
}
block contract:aux_environment contract_aux_environment

contract_mlsmr_batch_controls() {
  require_reference
  contract_run mlsmr_batch_controls 'MLSMR_BATCH_CONTROLS_CONTRACT PASS' \
    bash "${SCRIPT_DIR}/mlsmr_batch_controls_contract.sh" "${XHDFE_STATA_ADOPATH}" "${XHDFE_TEST_REFERENCE_ADOPATH}" \
    "$(scratch mlsmr_batch_controls)"
}
block contract:mlsmr_batch_controls contract_mlsmr_batch_controls

contract_sparse_rank() {
  require_reference
  # shellcheck disable=SC2046
  contract_run sparse_rank 'SR_CONTRACT_PASS' \
    bash "${SCRIPT_DIR}/sparse_rank_contract.sh" "${XHDFE_STATA_ADOPATH}" "${XHDFE_TEST_REFERENCE_ADOPATH}" \
    "$(scratch sparse_rank)" $(cuda_flag cuda)
}
block contract:sparse_rank contract_sparse_rank

contract_slope_team_indexers() {
  require_reference
  contract_run slope_team_indexers 'STI_CONTRACT_PASS' \
    bash "${SCRIPT_DIR}/slope_team_indexers_contract.sh" "${XHDFE_STATA_ADOPATH}" "${XHDFE_TEST_REFERENCE_ADOPATH}" \
    "$(scratch slope_team_indexers)"
}
block contract:slope_team_indexers contract_slope_team_indexers

# A CUDA slope fit whose first solve is slow (29dec2026): its refinement when it met every target, against explicit least
# squares and the CPU, and the first solve published when the refinement fails.
contract_cuda_slope_slow() {
  require_cuda
  LC_ALL=C grep -aq XHDFE_CUDA_SLOPE_SLOW_REFINE "${XHDFE_STATA_ADOPATH}/xhdfe.plugin" ||
    skip "the plugin has no refinement of a slow first solve (XHDFE_CUDA_SLOPE_SLOW_REFINE)"
  contract_run cuda_slope_slow 'CUDA_SLOPE_SLOW_CONTRACT_PASS' \
    bash "${SCRIPT_DIR}/cuda_slope_slow_contract.sh" "${XHDFE_STATA_ADOPATH}" "$(scratch cuda_slope_slow)"
}
block contract:cuda_slope_slow contract_cuda_slope_slow

contract_cluster_shared_passes() {
  require_reference
  contract_run cluster_shared_passes 'CSP_CONTRACT_PASS' \
    bash "${SCRIPT_DIR}/cluster_shared_passes_contract.sh" "${XHDFE_STATA_ADOPATH}" "${XHDFE_TEST_REFERENCE_ADOPATH}" \
    "$(scratch cluster_shared_passes)"
}
block contract:cluster_shared_passes contract_cluster_shared_passes

contract_shared_fe_coding() {
  require_reference
  contract_run shared_fe_coding 'SF_CONTRACT_PASS' \
    bash "${SCRIPT_DIR}/shared_fe_coding_contract.sh" "${XHDFE_TEST_REFERENCE_ADOPATH}" "${XHDFE_STATA_ADOPATH}" \
    "$(scratch shared_fe_coding)"
}
block contract:shared_fe_coding contract_shared_fe_coding

contract_absorption_method_declared() {
  require_reference
  contract_run absorption_method_declared 'AMD_CONTRACT_PASS' \
    bash "${SCRIPT_DIR}/absorption_method_declared_contract.sh" "${XHDFE_STATA_ADOPATH}" \
    "${XHDFE_TEST_REFERENCE_ADOPATH}" "$(scratch absorption_method_declared)"
}
block contract:absorption_method_declared contract_absorption_method_declared

# The reference's plugin must differ from this package's (the contract refuses one plugin twice).
contract_dof_team() {
  require_reference
  if cmp -s "${XHDFE_STATA_ADOPATH}/xhdfe.plugin" "${XHDFE_TEST_REFERENCE_ADOPATH}/xhdfe.plugin"; then
    skip "it compares two builds, and the reference holds the package's own xhdfe.plugin"
  fi
  contract_run dof_team 'DOF_TEAM_STATA_CONTRACT_PASS' \
    bash "${SCRIPT_DIR}/dof_team_contract.sh" "${XHDFE_STATA_ADOPATH}" "${XHDFE_TEST_REFERENCE_ADOPATH}" \
    "$(scratch dof_team)"
}
block contract:dof_team contract_dof_team

contract_wide_id_read() {
  require_reference
  contract_run wide_id_read 'WR_CONTRACT_PASS' \
    bash "${SCRIPT_DIR}/wide_id_read_contract.sh" "${XHDFE_TEST_REFERENCE_ADOPATH}" "${XHDFE_STATA_ADOPATH}" \
    "$(scratch wide_id_read)"
}
block contract:wide_id_read contract_wide_id_read

# The reference's ado must have optsettings() (it gets the legs' settings through it, the same catalogue) and the
# leg's reference twins ask for reduced_pcg_runs(), a setting since 15dec2026.
contract_reduced_pcg_trace_final() {
  require_reference
  if ! grep -q '"reduced_pcg_runs"' "${XHDFE_TEST_REFERENCE_ADOPATH}/_xhdfe_optsettings.ado" 2>/dev/null; then
    skip "it needs a reference whose optsettings() has the settings its legs use (reduced_pcg_runs(), 15dec2026 and later)"
  fi
  contract_run reduced_pcg_trace_final 'RPCGF_CONTRACT_PASS' \
    bash "${SCRIPT_DIR}/reduced_pcg_trace_final_contract.sh" "${XHDFE_STATA_ADOPATH}" \
    "${XHDFE_TEST_REFERENCE_ADOPATH}" "$(scratch reduced_pcg_trace_final)"
}
block contract:reduced_pcg_trace_final contract_reduced_pcg_trace_final

contract_esample_marker() {
  require_reference
  contract_run esample_marker 'EM_CONTRACT_PASS' \
    bash "${SCRIPT_DIR}/esample_marker_contract.sh" "${XHDFE_TEST_REFERENCE_ADOPATH}" "${XHDFE_STATA_ADOPATH}" \
    "$(scratch esample_marker)"
}
block contract:esample_marker contract_esample_marker

contract_reduced_pcg() {
  # shellcheck disable=SC2046
  contract_run reduced_pcg 'RPCG_CONTRACT_PASS' \
    bash "${SCRIPT_DIR}/reduced_pcg_contract.sh" "${XHDFE_STATA_ADOPATH}" "$(scratch reduced_pcg)" $(cuda_flag cuda)
}
block contract:reduced_pcg contract_reduced_pcg

contract_reduced_pcg_session_switch() {
  contract_run reduced_pcg_session_switch 'SWITCH_CONTRACT_PASS' \
    bash "${SCRIPT_DIR}/reduced_pcg_session_switch.sh" "${XHDFE_STATA_ADOPATH}" "$(scratch reduced_pcg_session_switch)"
}
block contract:reduced_pcg_session_switch contract_reduced_pcg_session_switch

# FR_CUDA=1 adds the session with a CUDA fit; FR_LOCK stays unset (the suite's caller holds any machine lock).
contract_reduced_pcg_fine_request() {
  local cuda=0
  [[ "${XHDFE_TEST_CUDA:-0}" == "1" ]] && cuda=1
  contract_run reduced_pcg_fine_request 'FINE_REQUEST_STATA_PASS' \
    env -u FR_LOCK FR_CUDA="${cuda}" bash "${SCRIPT_DIR}/reduced_pcg_fine_request_contract.sh" "${XHDFE_STATA_ADOPATH}" \
    "$(scratch reduced_pcg_fine_request)"
}
block contract:reduced_pcg_fine_request contract_reduced_pcg_fine_request

# Every leg needs a CUDA device and the CUDA plugin.
contract_reduced_cuda_request() {
  require_cuda
  contract_run reduced_cuda_request 'REQUEST_CONTRACT_PASS' \
    bash "${SCRIPT_DIR}/reduced_cuda_request_contract.sh" "${XHDFE_STATA_ADOPATH}" "$(scratch reduced_cuda_request)"
}
block contract:reduced_cuda_request contract_reduced_cuda_request

# The product that replaces the residual in the CUDA tier, on the device or on the CPU
# (optsettings(reduced_pcg_cuda_replacement())): the same fits within the contract, with both products compared at every
# replacement. A reference that is a CUDA build with the switch adds a leg: with it off, the same bits.
contract_reduced_cuda_replacement() {
  require_cuda
  contract_run reduced_cuda_replacement 'REPLACEMENT_CONTRACT_PASS' \
    bash "${SCRIPT_DIR}/reduced_cuda_replacement_contract.sh" "${XHDFE_STATA_ADOPATH}" \
    "${XHDFE_TEST_REFERENCE_ADOPATH:-}" "$(scratch reduced_cuda_replacement)"
}
block contract:reduced_cuda_replacement contract_reduced_cuda_replacement

# What a CUDA fit chooses with no setting (29dec2026): the device controller, the tiled normal equations and the joint
# factor computed on the CPU; a request prevails, and a fit out of their scope is the one without them.
contract_cuda_automatic() {
  require_cuda
  LC_ALL=C grep -aq XHDFE_TEST_READY_RESIDENT_LATE "${XHDFE_STATA_ADOPATH}/xhdfe.plugin" ||
    skip "the plugin has no resident device hook (XHDFE_TEST_READY_RESIDENT_LATE)"
  contract_run cuda_automatic 'CUDA_AUTOMATIC_CONTRACT_PASS' \
    bash "${SCRIPT_DIR}/cuda_automatic_contract.sh" "${XHDFE_STATA_ADOPATH}" "$(scratch cuda_automatic)"
}
block contract:cuda_automatic contract_cuda_automatic

# The start of CUDA beside the read of the data in the first CUDA fit of a session (29dec2026): the same results, codes and
# messages with it on and off, and no early start outside its scope.
contract_cuda_warmup() {
  require_cuda
  LC_ALL=C grep -aq XHDFE_CUDA_WARMUP "${XHDFE_STATA_ADOPATH}/xhdfe.plugin" ||
    skip "the plugin has no early start of CUDA (XHDFE_CUDA_WARMUP)"
  contract_run cuda_warmup 'CUDA_WARMUP_CONTRACT_PASS' \
    bash "${SCRIPT_DIR}/cuda_warmup_contract.sh" "${XHDFE_STATA_ADOPATH}" "$(scratch cuda_warmup)"
}
block contract:cuda_warmup contract_cuda_warmup

# ---------------------------------------------------------------------------
# Standalone do-files of tests/ that no other launcher runs, each in a fresh
# process from its own folder under OUT_DIR/standalone: the log must hold the
# closing marker (or, for a do-file without one, end its do-file) and no r()
# error line.
# ---------------------------------------------------------------------------
standalone_do() {  # standalone_do <name> <marker, or -> <cuda 0|1> <do-file under tests/> [arguments...]
  local name="$1" marker="$2" cuda="$3" do_file="$4" dir log
  shift 4
  [[ "${cuda}" == 0 ]] || require_cuda
  dir="${OUT_DIR}/standalone/${name}_$(date -u +%Y%m%dT%H%M%SZ)_$$"
  mkdir -p "${dir}"
  ( cd "${dir}" && "${STATA_BIN}" -q -b do "${SCRIPT_DIR}/../${do_file}" "$@" )
  # Batch Stata names the log after the last argument when there is one: the folder's only log. The marker must
  # open a line (the echoed display command, which starts with ". ", does not count).
  log="$(find "${dir}" -maxdepth 1 -name '*.log' | head -n 1)"
  if [[ -z "${log}" ]] || grep -Eq '^r\([0-9]+\);' "${log}" ||
     { [[ "${marker}" != - ]] && ! awk -v m="${marker}" 'index($0, m) == 1 {found = 1} END {exit !found}' "${log}"; } ||
     { [[ "${marker}" == - ]] && ! tail -n 3 "${log}" | grep -q 'end of do-file'; }; then
    echo "standalone ${do_file} failed. Last log lines:" >&2
    tail -n 60 "${log}" >&2 || true
    return 1
  fi
  echo "standalone ${do_file}: passed"
}
block standalone:runtime_options_parser standalone_do runtime_options_parser XHDFE_RUNTIME_PARSER_PASS 0 \
  stata/runtime_options_parser.do
block standalone:route_settings standalone_do route_settings ROUTE_SETTINGS_PASS 0 stata/route_settings_contract.do
block standalone:reghdfe_syntax_parity standalone_do reghdfe_syntax_parity "REGHDFE_SYNTAX_PARITY_CONTRACT PASS" 0 \
  stata/reghdfe_syntax_parity_contract.do
block standalone:large_mean_psd standalone_do large_mean_psd "LARGE_MEAN_PSD_CONTRACT PASS" 0 \
  stata/large_mean_psd_contract.do
block standalone:paridade_a3_sintaxe standalone_do paridade_a3_sintaxe PARIDADE_A3_SINTAXE_OK 0 \
  stata/paridade_a3_sintaxe.do "${XHDFE_STATA_ADOPATH}" 4
block standalone:paridade_a3_decisoes standalone_do paridade_a3_decisoes PARIDADE_A3_DECISOES_PASS 0 \
  stata/paridade_a3_decisoes.do "${XHDFE_STATA_ADOPATH}" 4
block standalone:paridade_a3_opcoes standalone_do paridade_a3_opcoes PARIDADE_A3_OPCOES_OK 0 \
  stata/paridade_a3_opcoes.do "${XHDFE_STATA_ADOPATH}" 4
block standalone:paridade_a3_savefe standalone_do paridade_a3_savefe PARIDADE_A3_SAVEFE_OK 0 \
  stata/paridade_a3_savefe.do "${XHDFE_STATA_ADOPATH}" 4
block standalone:paridade_a3_custodia standalone_do paridade_a3_custodia PARIDADE_A3_CUSTODIA_OK 0 \
  stata/paridade_a3_custodia.do "${XHDFE_STATA_ADOPATH}" 4
block standalone:reghdfe_compat standalone_do reghdfe_compat REGHDFE_COMPAT_CONTRACT_PASS 0 \
  stata/reghdfe_compat_contract.do "${XHDFE_STATA_ADOPATH}" 4
block standalone:lagged_factor standalone_do lagged_factor "lagged_factor_contract PASS" 0 \
  stata/lagged_factor_contract.do
block standalone:vanished_level standalone_do vanished_level "VANISHED_LEVEL_CONTRACT PASS" 0 \
  stata/vanished_level_contract.do
block standalone:tolerance_message standalone_do tolerance_message "TOLERANCE_MESSAGE_CONTRACT PASS" 0 \
  stata/tolerance_message_contract.do
block standalone:hand_omitted_term standalone_do hand_omitted_term "HAND_OMITTED_TERM_CONTRACT PASS" 0 \
  stata/hand_omitted_term_contract.do
block standalone:estat_cluster_interaction standalone_do estat_cluster_interaction \
  "ESTAT_CLUSTER_INTERACTION_CONTRACT PASS" 0 stata/estat_cluster_interaction_contract.do
block standalone:xfepout_groupvar standalone_do xfepout_groupvar "XFEPOUT_GROUPVAR_CONTRACT PASS" 0 \
  stata/xfepout_groupvar_contract.do
block standalone:akm_control_levels standalone_do akm_control_levels "AKM_CONTROL_LEVELS_CONTRACT PASS" 0 \
  stata/akm_control_levels_contract.do
block standalone:joint_recovery standalone_do joint_recovery "JOINT_RECOVERY_CONTRACT PASS" 0 \
  stata/joint_recovery_contract.do
for backend in cpu cuda; do
  cuda=0
  [[ "${backend}" == cpu ]] || cuda=1
  block "standalone:partial_slope_regressor:${backend}" standalone_do "partial_slope_regressor_${backend}" \
    "PARTIAL_SLOPE_REGRESSOR_CONTRACT PASS" "${cuda}" stata/partial_slope_regressor_contract.do "${backend}" \
    "${XHDFE_TEST_REGHDFE_ADOPATH:-}"
  block "standalone:slope_without_effect:${backend}" standalone_do "slope_without_effect_${backend}" \
    "SLOPE_WITHOUT_EFFECT_CONTRACT PASS" "${cuda}" stata/slope_without_effect_contract.do "${backend}"
  block "standalone:group_sum_constant:${backend}" standalone_do "group_sum_constant_${backend}" \
    "GROUP_SUM_CONSTANT_CONTRACT PASS" "${cuda}" stata/group_sum_constant_contract.do "${backend}"
  block "standalone:group_sum_no_regressors:${backend}" standalone_do "group_sum_no_regressors_${backend}" \
    "GROUP_SUM_NO_REGRESSORS_CONTRACT PASS" "${cuda}" stata/group_sum_no_regressors_contract.do "${backend}"
done
block standalone:joint_effect_slope standalone_do joint_effect_slope "JOINT_EFFECT_SLOPE_CONTRACT PASS" 0 \
  stata/joint_effect_slope_contract.do
block standalone:plugin_revision standalone_do plugin_revision PLUGIN_REVISION_CONTRACT_PASS 0 \
  stata/plugin_revision_contract.do
block standalone:xhdfegelbach_remediation standalone_do xhdfegelbach_remediation XHDFEGELBACH_REMEDIATION_P0_OK 0 \
  stata/xhdfegelbach_remediation_20260725.do
block standalone:issue18_large_controls standalone_do issue18_large_controls ISSUE18_LARGE_CONTROLS_PASS 0 \
  stata/issue18_large_controls.do "${XHDFE_STATA_ADOPATH}"
block standalone:xfepout_option_spelling standalone_do xfepout_option_spelling XFEPOUT_OPTION_SPELLING_PASS 0 \
  stata/xfepout_option_spelling_contract.do "${XHDFE_STATA_ADOPATH}"
block standalone:xfepout_syntax standalone_do xfepout_syntax "XFEPOUT_SYNTAX_CONTRACT PASS" 0 \
  stata/xfepout_syntax_contract.do
block standalone:akm_bounded_nonconvergence_notes standalone_do akm_bounded_nonconvergence_notes \
  AKM_BOUNDED_NONCONVERGENCE_NOTES_SMOKE_OK 0 stata/akm_bounded_nonconvergence_notes_smoke.do
block standalone:akm_small_sample standalone_do akm_small_sample "AKM_SMALL_SAMPLE_CONTRACT PASS" 0 \
  stata/akm_small_sample_contract.do
block standalone:akm_simulation standalone_do akm_simulation "AKM_SIMULATION_STATA_CONTRACT PASS" 0 \
  stata/akm_simulation_contract.do
block standalone:gelbach_bootstrap_sample standalone_do gelbach_bootstrap_sample \
  "GELBACH_BOOTSTRAP_SAMPLE_CONTRACT PASS" 0 stata/gelbach_bootstrap_sample_contract.do
block standalone:gelbach_exact_labels standalone_do gelbach_exact_labels "GELBACH_EXACT_LABELS_CONTRACT PASS" 0 \
  stata/gelbach_exact_labels_contract.do
# Only this worktree can have the frozen pre-integration producers. An
# assembled package, a partial merge or a fresh checkout runs every check.
pending_producers() {
  local file
  [[ "${XHDFE_STATA_ADOPATH}" == "${REPO_ROOT}/stata" ]] || return 1
  for file in "$@"; do
    cmp -s "${XHDFE_STATA_ADOPATH}/${file}.ado" "${REPO_ROOT}/build/paridade_F/stata_referencia/${file}.ado" || return 1
  done
}
for companion in xhdfeakm xhdfeconnected xhdfegelbach xhdfe_p xhdfegelbachetable xhdfegelbachbootstrap \
                 xhdfegelbachcoefplot xhdfe_estat xhdfe_caminhos xhdfe_saidas xhdfe_rgpu; do
  marker="$(printf '%s' "${companion}" | tr '[:lower:]' '[:upper:]')_PARIDADE_PASS"
  for threads in 4 24; do
    if [[ "${companion}" == xhdfe_p ]] && pending_producers xhdfe; then
      block "standalone:${companion}_paridade_${threads}" skip "pre-integration xhdfe cannot stamp residuals for predict"
      continue
    fi
    if [[ "${companion}" == xhdfe_estat ]] && pending_producers xhdfe xhdfe_estat; then
      block "standalone:${companion}_paridade_${threads}" skip "pre-integration xhdfe and xhdfe_estat lack the IV first-stage changes"
      continue
    fi
    if [[ "${companion}" == xhdfe_rgpu ]] && pending_producers xhdfe xhdfe_rgpu; then
      block "standalone:${companion}_paridade_${threads}" skip "pre-integration xhdfe and xhdfe_rgpu lack fvwrap() validation"
      continue
    fi
    if [[ "${companion}" == xhdfe_caminhos ]] && pending_producers xhdfe xfepout; then
      block "standalone:${companion}_paridade_${threads}" skip "pre-integration xhdfe and xfepout lack the plugin path changes"
      continue
    fi
    F_THREADS="${threads}" block "standalone:${companion}_paridade_${threads}" standalone_do \
      "${companion}_paridade_${threads}" "${marker}" 0 "stata/${companion}_paridade_contract.do"
  done
done
if pending_producers xhdfeupload; then
  block standalone:xhdfeupload_paridade skip "pre-integration xhdfeupload lacks the capture option changes"
else
  block standalone:xhdfeupload_paridade standalone_do xhdfeupload_paridade XHDFEUPLOAD_PARIDADE_PASS 0 \
    stata/xhdfeupload_paridade_contract.do
fi
if [[ "$(uname -s)" == Linux ]]; then
  block standalone:xhdfegpu_paridade standalone_do xhdfegpu_paridade XHDFEGPU_PARIDADE_PASS 0 \
    stata/xhdfegpu_paridade_contract.do
else
  block standalone:xhdfegpu_paridade skip "the simulated installer receipt is a Linux-only contract"
fi
block standalone:factor_custody standalone_do factor_custody "STATA_FACTOR_CUSTODY_CONTRACT PASS" 0 \
  stata_factor_custody_contract.do "${XHDFE_STATA_ADOPATH}"
block standalone:negative_iweight standalone_do negative_iweight "STATA_NEGATIVE_IWEIGHT_CONTRACT PASS" 0 \
  stata_negative_iweight_contract.do "${XHDFE_STATA_ADOPATH}"
block standalone:comparable_full_scope standalone_do comparable_full_scope COMPARABLE_FULL_SCOPE_STATA_PASS 0 \
  stata/comparable_full_scope_contract.do
block standalone:fvrevar_cleanup standalone_do fvrevar_cleanup STATA_FVREVAR_CLEANUP_CONTRACT_PASS 0 \
  analytic_precision/stata_fvrevar_cleanup_contract.do "${XHDFE_STATA_ADOPATH}"
block standalone:group_fweight standalone_do group_fweight STATA_GROUP_FREQUENCY_CONTRACT_PASS 0 \
  analytic_precision/stata_group_fweight_contract.do "${XHDFE_STATA_ADOPATH}"
block standalone:group_slopes standalone_do group_slopes "GROUP_SLOPES_PASS cpu" 0 \
  stata/group_slopes_contract.do "${XHDFE_STATA_ADOPATH}" cpu
block standalone:slope_only_cluster_df standalone_do slope_only_cluster_df STATA_SLOPE_ONLY_CLUSTER_DF_CONTRACT_PASS 0 \
  analytic_precision/stata_slope_only_cluster_df_contract.do "${XHDFE_STATA_ADOPATH}"

standalone_reghdfe_do() {  # standalone_reghdfe_do <name> <marker> <do-file under tests/> [arguments after the folders...]
  local name="$1" marker="$2" do_file="$3"
  shift 3
  [[ -f "${XHDFE_TEST_REGHDFE_ADOPATH:-}/reghdfe.ado" && -f "${XHDFE_TEST_REGHDFE_ADOPATH:-}/ftools.ado" ]] ||
    skip "it compares with reghdfe: set XHDFE_TEST_REGHDFE_ADOPATH to a folder that holds reghdfe.ado and ftools.ado"
  standalone_do "${name}" "${marker}" 0 "${do_file}" "${XHDFE_STATA_ADOPATH}" "${XHDFE_TEST_REGHDFE_ADOPATH}" "$@"
}
shared_slope_savefe() {  # shared_slope_savefe <cpu|cuda>
  [[ -f "${XHDFE_TEST_REGHDFE_ADOPATH:-}/reghdfe.ado" && -f "${XHDFE_TEST_REGHDFE_ADOPATH:-}/ftools.ado" ]] ||
    skip "it compares with reghdfe: set XHDFE_TEST_REGHDFE_ADOPATH to a folder that holds reghdfe.ado and ftools.ado"
  standalone_do "shared_slope_savefe_$1" "SHARED_SLOPE_SAVEFE_CONTRACT_PASS $1" "$([[ $1 == cuda ]] && echo 1 || echo 0)" \
    stata/shared_slope_savefe_contract.do "${XHDFE_STATA_ADOPATH}" "$1" "${XHDFE_TEST_REGHDFE_ADOPATH}"
}
block standalone:shared_slope_savefe:cpu shared_slope_savefe cpu
block standalone:shared_slope_savefe:cuda shared_slope_savefe cuda
block standalone:slope_main_effect_omission standalone_reghdfe_do slope_main_effect_omission \
  STATA_SLOPE_MAIN_EFFECT_OMISSION_CONTRACT_PASS analytic_precision/stata_slope_main_effect_omission_contract.do
for reader in columns fused team team_serial_wide; do
  block "standalone:signed_categorical_ids:${reader}" standalone_reghdfe_do "signed_categorical_ids_${reader}" \
    "STATA_SIGNED_CATEGORICAL_IDS_CONTRACT_PASS ${reader}" \
    analytic_precision/stata_signed_categorical_ids_contract.do "${reader}"
done
block standalone:gelbach_absorbed_target_cuda standalone_do gelbach_absorbed_target_cuda \
  "XHDFEGELBACH ABSORBED-TARGET CPU/CUDA PARITY PASSED" 1 stata/xhdfegelbach_absorbed_target_cpu_gpu_smoke.do
block standalone:savefe_cuda standalone_do savefe_cuda XHDFE_SAVEFE_CUDA_CURRENT_BYTES_PASS 1 stata/savefe-cuda.do
block standalone:group_slopes_cuda standalone_do group_slopes_cuda "GROUP_SLOPES_PASS cuda" 1 \
  stata/group_slopes_contract.do "${XHDFE_STATA_ADOPATH}" cuda
for leg in weights 40 2020; do
  block "standalone:group_slopes_cuda:${leg}" standalone_do "group_slopes_cuda_${leg}" "GROUP_SLOPES_PASS cuda ${leg}" 1 \
    stata/group_slopes_contract.do "${XHDFE_STATA_ADOPATH}" cuda "${leg}"
done
block standalone:xfepout_cache_cuda standalone_do xfepout_cache_cuda XFEPOUT_CUDA_CPU_HINT_GUARD_PASS 1 \
  stata/xfepout-cache-cuda.do

# ---------------------------------------------------------------------------
# Python drivers of Stata tests (tests/*.py). They take a source tree whose
# stata/ folder is the package: the folder above XHDFE_STATA_ADOPATH.
# ---------------------------------------------------------------------------
package_tree_or_skip() {
  [[ "$(basename "${XHDFE_STATA_ADOPATH}")" == stata ]] ||
    skip "it takes a source tree whose stata/ folder is the package, and XHDFE_STATA_ADOPATH is not such a folder"
}

python_stata_unittest() {  # python_stata_unittest <script under tests/>: every test skipped is a SKIP
  local out ran skipped
  package_tree_or_skip
  mkdir -p "${OUT_DIR}/python"
  out="${OUT_DIR}/python/$(basename "$1" .py).out"
  XHDFE_TEST_STATA_SOURCE="$(cd "$(dirname "${XHDFE_STATA_ADOPATH}")" && pwd)" \
    XHDFE_TEST_STATA="$(command -v "${STATA_BIN}")" python3 -B "${SCRIPT_DIR}/../$1" -v > "${out}" 2>&1 ||
    { tail -n 40 "${out}" >&2; return 1; }
  ran="$(sed -n 's/^Ran \([0-9][0-9]*\) tests\{0,1\} in .*/\1/p' "${out}" | tail -n 1)"
  skipped="$(sed -n 's/^OK (skipped=\([0-9][0-9]*\))$/\1/p' "${out}" | tail -n 1)"
  if [[ -n "${ran}" && "${ran}" == "${skipped}" ]]; then
    skip "every test of $1 skipped: $(grep -m1 -o "skipped '.*'" "${out}")"
  fi
  tail -n 3 "${out}"
}
block python:failure_cleanup_stata python_stata_unittest test_failure_cleanup_stata.py
block python:tilde_path_options_stata python_stata_unittest test_tilde_path_options_stata.py

auto_team_coordination_stata() {
  local out
  package_tree_or_skip
  mkdir -p "${OUT_DIR}/auto_team_coordination"
  out="${OUT_DIR}/auto_team_coordination/check.out"
  python3 -B "${SCRIPT_DIR}/../auto_team_coordination_check.py" --surface stata \
    --repo-root "$(cd "$(dirname "${XHDFE_STATA_ADOPATH}")" && pwd)" --stata "$(command -v "${STATA_BIN}")" \
    --workdir "${OUT_DIR}/auto_team_coordination" > "${out}" 2>&1 || { tail -n 40 "${out}" >&2; return 1; }
  if grep -q '^SKIP' "${out}"; then
    skip "$(grep -m1 '^SKIP' "${out}")"
  fi
  tail -n 1 "${out}"
}
block python:auto_team_coordination_stata auto_team_coordination_stata

print_summary
