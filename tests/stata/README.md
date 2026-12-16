# Stata certification tests

This directory contains Stata-side certification tests for `xhdfe`. The style is
adapted from Sergio Correia's `reghdfe/test` suite: each test runs a trusted
Stata baseline, runs `xhdfe`, and compares the public estimation contract
instead of only checking that commands execute.

The oracles are built-in Stata commands (`regress`, `areg`) plus the community
packages `reghdfe` and `ivreghdfe`. **Both `reghdfe` and `ivreghdfe` are hard
prerequisites**: `testall.do` runs every test unconditionally and the suite
aborts (rc=601) if either oracle is missing. Install them first with
`ssc install reghdfe` and `ssc install ivreghdfe` (plus `ftools`).

## Run

Build or install a matching Stata plugin first, then run:

```bash
tests/stata/run_stata_tests.sh
```

The runner defaults to `stata-mp` and adds the repository `stata/` directory to
the Stata `adopath`. Override these with:

```bash
STATA_BIN=/path/to/stata-mp XHDFE_STATA_ADOPATH=/path/to/xhdfe/stata tests/stata/run_stata_tests.sh
```

To build the local plugin before running the tests:

```bash
XHDFE_BUILD_STATA_PLUGIN=1 tests/stata/run_stata_tests.sh
```

Logs are written under `tests/stata/output/` (or `XHDFE_STATA_TEST_OUTPUT`). The
runner also executes the separate `xhdfegelbach_bootstrap_smoke.do` gate and
requires its explicit PASS marker.

The runner is a list of blocks. Every block runs to its end in a subshell; a
failure ends that block only, and the runner goes on. A block that cannot run on
the host or without an input skips with the reason. The last lines are the
summary, one line per block (`PASS`, `FAIL` or `SKIP` with its reason), also
written to `summary.txt` in the output folder, and the line
`STATA_SUITE_SUMMARY pass=<n> fail=<n> skip=<n>`; the exit code is 1 when a block
failed. `--only <pattern>` (repeatable) runs the blocks whose names match a shell
pattern, for instance `--only 'string_id:*'`; `--optimisation-diagnostics` runs
the optimisation diagnostics only. Inputs of the runner:

- `XHDFE_TEST_CUDA=1` runs the CUDA legs (otherwise they skip). The `resident`
  leg of the optimisation diagnostics also needs CuPy's CUDA libraries
  (`libnvrtc.so.12`) on `LD_LIBRARY_PATH`, and skips without them.
- `XHDFE_TEST_REFERENCE_ADOPATH=<folder>`: an earlier package (`xhdfe.ado`,
  `xfepout.ado` and their plugins, with `optsettings()`) for the contracts that
  compare this package with it (`contract:*` blocks marked below); they skip
  without it. Each states the further conditions its reference must meet.
- `XHDFE_TEST_REGHDFE_ADOPATH=<folder>`: where `reghdfe` is, for the contracts
  that compare with it from their own disposable home.

`xhdfe` and `xfepout` read no `XHDFE_` variable of the process outside
`compatibility(environment)`. The blocks choose the engine's settings through
the call (`optsettings()`, the session list `$XHDFE_OPTSETTINGS`, or a dedicated
option); the variables the runner sets are its own inputs (paths,
`XHDFE_TEST_CUDA`) or the test hooks a leg names (`XHDFE_TEST_*`,
`XHDFE_SPARSE_RANK_VERIFY`).

`xhdfegelbach_bootstrap_cuda_smoke.do` is the opt-in H100/CUDA gate. It
requires affirmative CUDA use for the point estimate and every valid
observation-pairs and declared-cluster-pairs replication; it is intentionally
not part of the CPU/default runner.

## Coverage

- no-absorb OLS parity against `regress`
- one-way absorbed OLS parity against `areg`
- robust and clustered VCE parity against `areg`
- analytic and frequency-weight parity against `areg`
- factor-variable parsing under `absorb()`
- multiway fixed-effect parity against `reghdfe`
- multiway clustered-VCE parity against `reghdfe`
- heterogeneous-slope parity against `reghdfe`
- saved fixed-effect reconstruction
- named/aliased saved-FE mapping vs `reghdfe` (regression guard for mixed unnamed+named `absorb()` terms)
- IV/2SLS parity against `ivreghdfe`
- IV first-stage diagnostics against `ivreghdfe` and direct `reghdfe` first
  stages, including the documented nested-cluster degrees-of-freedom factor
- probability-weight and importance-weight behavior
- `group()` / `individual()` behavior and aliases
- missing-data, sample-restriction, and expected-error behavior
- DoF/SSC/stat-style option acceptance and aliases
- string fixed-effect/cluster IDs and interaction-ID materialization
- collinearity and omitted-coefficient marking
- `noconstant` and slope-only constant reporting
- `estat summarize`, `estat ic`, and `estat vce`
- `nosample` postestimation behavior
- forced absorption-method coefficient parity
- postestimation smoke and identity checks for `score`, `stdp`, `margins`,
  replay, `test`, `estat vce`, and heterogeneous-slope predictions
- `predict` parity for `xb`, `d`, `xbd`, residuals, and `dresiduals`
- singleton/drop and convergence-option behavior
- data order and `sortedby` marker left untouched by successful and failed
  commands, on unsorted, panel-sorted and regressor-sorted data, with
  time-series operators and with automatic outputs used as sort keys
  (`part1/sort-order.do`)
- Gelbach iid/declared-cluster full-refit bootstrap reproducibility, manual
  first-draw and basic-CI oracles, analytic weights, added/common FEs,
  fail-closed validation, multi-format escaped tables and
  identity-preserving waterfall filtering
- explicit OpenMP teams of 1 to 48 threads and the automatic rows-per-thread
  rule at its row-count boundaries (`part1/threads-contract.do`), which
  `run_stata_tests.sh` runs in three fresh processes: with the built-in density
  and with 500000 rows per thread, both with the parallel read off so that
  `e(threads_used)` is the fit's own team, and with the built-in density and the
  parallel read left to the host; all with `OMP_NUM_THREADS` unset; the do-file
  takes the two settings as its arguments (`default|<rows> off|host`) and gives
  them to every fit as `auto_rows_per_thread()` and `parallel_read(off)` in
  `$XHDFE_OPTSETTINGS`; the runner skips it with a message when `nproc` reports
  fewer than 48 logical processors

`openmp_host_contract.do` is not part of the runner: `tools/run_stata_openmp_host.py`
runs it for each thread request with `XHDFE_PARALLEL_READ=0` (the fit's own
workers) and again with the parallel read left to the host.

## Version and categorical-interaction contracts

Three standalone contracts run inside `run_stata_tests.sh` and can be run alone
in a scratch directory, each with an explicit `cpu` or `cuda` argument and a
`..._PASS <backend>` marker:

```bash
XHDFE_STATA_ADOPATH=/path/to/xhdfe/stata stata-mp -b do /path/to/xhdfe/tests/stata/version_contract.do cpu
XHDFE_STATA_ADOPATH=/path/to/xhdfe/stata stata-mp -b do /path/to/xhdfe/tests/stata/absorb_interaction_contract.do cuda
XHDFE_STATA_ADOPATH=/path/to/xhdfe/stata stata-mp -b do /path/to/xhdfe/tests/stata/cluster_interaction_contract.do cpu
```

`version_contract.do` requires the ado header, `xhdfe, version`, and `e(version)`
after OLS, IV, `estat firststage` and replay to agree. The two interaction
contracts compare `absorb()`, `cluster()`, and `xfepout` `absorb()`/`clustervars()`
terms with three or more categorical components against the manually grouped
identifier (bit identity of samples, DoF and `e(b)`/`e(V)`) and against `reghdfe`,
and check the negative controls (`##` with more than two components in cluster
options, continuous components in interaction terms).

## String-identifier encoding contract

`string_id_encoding_contract.do` covers the helper that codes string
identifiers in `absorb()`, `cluster()` and `group()` by sorting only the
identifier columns in a temporary frame (`_xhdfe_string_group`). It runs as five
fresh processes in one scratch directory, because the last step reads the files
of the two battery arms. No step needs a variable other than the package's
path: the `profile` step asks for the profile through the helper's `profile`
option and `optsettings(profile_cpu(on))`:

```bash
XHDFE_STATA_ADOPATH=/path/to/xhdfe/stata stata-mp -b do /path/to/xhdfe/tests/stata/string_id_encoding_contract.do codes
XHDFE_STATA_ADOPATH=/path/to/xhdfe/stata stata-mp -b do /path/to/xhdfe/tests/stata/string_id_encoding_contract.do profile
XHDFE_STATA_ADOPATH=/path/to/xhdfe/stata stata-mp -b do /path/to/xhdfe/tests/stata/string_id_encoding_contract.do battery patched
XHDFE_STATA_ADOPATH=/path/to/xhdfe/stata stata-mp -b do /path/to/xhdfe/tests/stata/string_id_encoding_contract.do battery native
stata-mp -b do /path/to/xhdfe/tests/stata/string_id_encoding_contract.do compare
```

The markers are `STRING_ID_ENCODING_CODES_PASS`,
`STRING_ID_ENCODING_PROFILE_PASS`, `STRING_ID_ENCODING_BATTERY_DONE <arm>` and
`STRING_ID_ENCODING_CONTRACT_PASS`; `run_stata_tests.sh` runs the five steps in
`output/string_id_encoding/` and keeps each log as
`string_id_encoding_<step>.log`.

- `codes` compares the helper's codes, storage type, label and notes with
  `egen group()` on every list, sample and order of the battery and more
  (empty strings, spaces, Unicode, strL, extended missing values, abbreviations
  with `varabbrev` on and off, the caller's `version` 16 to 19, `set type
  double`), from the default frame and from another one. It then checks the
  failure paths: at the frame limit `frame put` fails for real; a copy of the
  helper with `error 3498` after each statement of its body, and a Mata
  function that stores half of the codes and then fails, inject the others.
  Without strict mode the call falls back to `egen` and gives its codes and
  estimates; with `$XHDFE_STRING_GROUP_STRICT` set to 1 it stops; a Break
  (rc 1) always stops; nothing is left behind.
- `profile` checks the one `ado_profile label=string_group_fallback` line of
  the fallback, with the helper's `profile` option and with
  `optsettings(profile_cpu(on))` on the command, and that the same calls
  without them print none.
- `battery <arm>` runs the same fits in each arm, each with the return code it
  must give and, after a successful fit, `e(converged)` 1 and `e(gpu_used)` 0.
  It writes in `%21x` the estimates, the sample, residuals and saved effects,
  and, after every call, `c(rc)`, what the call left in `r()` and `s()`, the
  `EGEN_*` globals and the characteristics of the data and of every variable.
  The Mata functions the session gains must all be the ado's own (`_xhdfe_*`).
- Every arm runs the package's `xhdfe.ado`, so that its subroutines are
  ordinary programs. The `native` arm then replaces `_xhdfe_string_group`, in
  the test only, by a program that runs `egen long target = group(varlist) if
  touse` (what the ado did at those sites before the helper). It counts that
  program's calls against the number each case must make, and installs a Mata
  function that stops any call reaching the helper's frame-based body. Any
  other arm name runs the package of `XHDFE_STATA_ADOPATH` unchanged, for
  instance a frozen release, and `compare <left> <right>` compares any two
  arms (default `patched native`).
- `compare` requires the two battery files, the printed fits (logged with
  `nomsg`, line by line) and the random-number states to be identical; the
  sort-tiebreak states are reported only.

The `STRING_ID_NOT_RUN` lines at the top of every log list what the contract
deliberately does not run, with the reason.

## Input-read contract

The plugin reads its numeric inputs in one pass by observation and falls back
to the column readers on any anomaly; `fused_read(off)` keeps the column
readers. The switches of this section are settings of the fit
(`optsettings()` or `$XHDFE_OPTSETTINGS`); the `XHDFE_` variables of the same
names act only under `compatibility(environment)`. On a host qualified for it (Linux x86-64, Stata 19 MP) a pass of at
least 2,000,000 values (rows times the variables the fused pass reads) with
more than one thread goes through the parallel reader: the sample is selected
from the marker variable the ado appends, and several threads read blocks of
16,384 rows. The team of each pass is the fit's own team for its rows, so
every threading option governs it, with at most one thread per block (and 16
in automatic mode); `e(threads_used)` and `e(parallel_workers_active)` count
the read's team and workers. Any anomaly discards the parallel pass and the
serial pass reads everything again, so errors and messages are those of the
serial readers; calls that receive an alias variable (`fralias`) keep the
serial readers. `parallel_read(off)`
keeps the serial readers on every host; `parallel_read(on)` forces the
parallel reader on any host and exists only for qualification runs;
`parallel_read_min_values(<n>)` replaces the size threshold and is a test
hook; `parallel_read_pretouch(off)` lets the worker threads touch the
destination pages first instead of the calling thread, for timing comparisons.

`fused_read_contract.do` runs 47 fits, 49 on Stata 18 and later (identifiers
that fit `int32` and identifiers that do not, also only in a later block,
clusters shared with and distinct from the fixed effects, weights, slopes,
instruments, strings, interactions, sample restrictions, `in` ranges, samples
of one block of 16,384 rows, of one row more and of five blocks, three
automatic fits with `targetrowsperthread()` and `maxthreads()`, one automatic
fit on `in 1/5000` whose `e(threads_used)` must be the selection's team of 3 in
the parallel run and 1 elsewhere, with `e(threads_effective)` 1, saved outputs,
`group()`/`individual()`, alias variables), four invalid individual
identifiers and an empty sample, and writes every result in hexadecimal; its
second argument sets `numthreads()` (default 1; the automatic fits use 0); its
first argument names the reader, which the do-file selects for every fit
through `$XHDFE_OPTSETTINGS`, always with `profile_cpu(on)`.
`run_stata_tests.sh` runs it in four fresh processes: the column
(`fused_read(off)`) and the fused reader with one thread, then the serial fused
reader (`parallel_read(off)`) and the forced parallel reader
(`parallel_read(on) parallel_read_min_values(1)`) with four threads and
`OMP_NUM_THREADS` unset. Each pair must give identical result files and all
four runs identical input fingerprints (`plugin_profile label=input_digest`);
the `plugin_profile label=read_parallel_mode` lines
must show the parallel reader with teams of three and four, at least one
anomaly sent back to the serial reader, the automatic read following
`targetrowsperthread()` and `maxthreads()` (three threads, two threads, serial),
the serial reader kept for alias variables, and no parallel pass in the serial
run. The four-thread pair is skipped with a message on hosts with fewer than
four logical processors.

The post-fit contract takes the Stata package directory and a new output
directory. On Stata/MP with four available OpenMP workers, run:

```bash
python3 -B tests/stata/postfit_parallel_contract.py stata NEW_OUTPUT_DIRECTORY
```

It compares coefficients, clustered variance, sums of squares and singleton
selection with native Stata. The profile must show the ordering and
`e(sample)` work in a full team and in a team limited by `OMP_THREAD_LIMIT`.

## First-stage diagnostics

The standalone `iv_firststage_contract.do` uses 6,000 synthetic observations.
Run it in a scratch/output directory with the candidate package on the adopath:

```bash
XHDFE_STATA_ADOPATH=/path/to/xhdfe/stata stata-mp -b do /path/to/xhdfe/tests/stata/iv_firststage_contract.do cpu
XHDFE_STATA_ADOPATH=/path/to/xhdfe/stata stata-mp -b do /path/to/xhdfe/tests/stata/iv_firststage_contract.do cuda
```

Require the explicit `IV_FIRSTSTAGE_CONTRACT_PASS` marker. Each run writes a CSV
comparison with `reghdfe` and `ivreghdfe`, and the CUDA run requires actual GPU
use in the IV regression and both auxiliary regressions. The tests cover
multiple endogenous variables, robust/clustered errors, weights, missing values,
singleton removal, redundant instruments, weak instruments, replay, `nosample`,
and restoration of the IV estimates after successful and failed postestimation.
The few-cluster two-way case pins ivreghdfe's unavailable system statistic and
checks the per-equation F tests against reghdfe. No timing or general
release-certification claim follows from these small tests.

The CPU run covers 23 specifications (29 first-stage equations); CUDA covers
21 specifications (27 equations). No-absorb regressions are CPU-only. Both
backends cover zero instrument columns, repeated included controls, and exactly
proportional instruments under different variable names.
The proportional-instrument repair is covered on both backends. Repeated-fit
comparisons allow FP64 roundoff;
postestimation restoration and cached-result checks require exact equality.
See the [initial candidate validation](../../docs/certification/iv-firststage-20261007.md)
and [repeated-control follow-up](../../docs/certification/iv-repeated-controls-20261007.md).

`iv_firststage_precision_probe.do` is a separate, opt-in CPU/CUDA investigation
of the probability-weighted case. It compares tolerances 1e-8, 1e-12, and 1e-14
with reghdfe/ivreghdfe and an explicit-dummy `regress` reference, recording
first-stage coefficients, covariance entries, F-statistics, and sample/DoF
checks. It requires CUDA and the `IV_FIRSTSTAGE_PRECISION_PASS` marker.
Run it from a scratch directory with `XHDFE_STATA_ADOPATH` set as above.

The standalone `../analytic_precision/iv_repeated_control_contract.do` accepts
the same `cpu`/`cuda` argument and adopath environment variable. It checks that
adding included controls to `instruments()` preserves coefficients, covariance,
sample, RSS, degrees of freedom and IV metadata across repeated runs, while
underidentified models still fail with empty estimates. It includes explicit
FE-dummy `ivregress 2sls` and `ivreghdfe` coefficient comparisons; the special
self-instrumentation case uses its explicit-dummy OLS equivalent. Require
the `IV_REPEATED_CONTROL_CONTRACT_PASS` marker. Its CPU mode also runs in
`run_stata_tests.sh`.

The standalone `../analytic_precision/iv_covariance_psd_contract.do` compares
88 fits per backend with MP120 full-covariance references, checks the PSD-fix
flag, and exercises both tolerance modes and genuine negative-eigenvalue cases.
Generate its input directory with `iv_covariance_psd_stata_fixtures.py`; pass
`cpu` or `cuda` and that directory to the do-file. See the analytic battery's
README for the commands and accuracy limits.

## Contracts of the packages

The `contract:*` blocks of `run_stata_tests.sh` run the standalone contracts
`tests/stata/*_contract.sh` (and `reduced_pcg_session_switch.sh`), each in a
new scratch folder under `<output>/contracts/`, with its output in
`contracts/<name>.out`; the contract's exit code and closing marker decide.
Each can also be run alone (see its header for the arguments).

- Without a reference package: `optional_write_failure`, `runs_trace_geometry`,
  `empty_sample_team` (its CUDA cases with `XHDFE_TEST_CUDA=1`),
  `xfepout_profile_method`, `cuda_weighted_cpu_route` (CUDA only; its
  `reghdfe` leg with `XHDFE_TEST_REGHDFE_ADOPATH`), `reduced_pcg` (its CUDA fit
  with `XHDFE_TEST_CUDA=1`), `reduced_pcg_session_switch`,
  `reduced_pcg_fine_request` (its CUDA session with `XHDFE_TEST_CUDA=1`) and
  `reduced_cuda_request` (CUDA only).
- Against the package of `XHDFE_TEST_REFERENCE_ADOPATH`: `xfepout_environment`
  (a reference from before package H's `compatibility()` of `xfepout`; it
  skips otherwise), `mlsmr_batch_controls`, `sparse_rank` (its CUDA fit with
  `XHDFE_TEST_CUDA=1`), `slope_team_indexers`, `cluster_shared_passes`,
  `shared_fe_coding` and `wide_id_read` (a reference with phase 2 or 3 runs the
  legs that switch a path off with the same settings, and every leg is compared
  with its twin on everything), `absorption_method_declared`, `dof_team` (a
  reference with another plugin; it skips otherwise), `reduced_pcg_trace_final`
  (a reference whose `optsettings()` has `reduced_pcg_runs()`; it skips
  otherwise) and `esample_marker` (a reference without `optsettings()` gets the
  write legs' settings as variables; with one from before package H the
  empty-sample message of the case `err_single` is required in the package,
  absent from the reference and left out of the output comparison, as its
  summary line says).

The `standalone:*` blocks run do-files that stand alone (each from a new folder
under `<output>/standalone/`, its closing marker required at the start of a line
and no `r()` error): `runtime_options_parser.do`,
`xhdfegelbach_remediation_20260725.do`, `issue18_large_controls.do`,
`xfepout_option_spelling_contract.do`, `akm_bounded_nonconvergence_notes_smoke.do`,
`akm_small_sample_contract.do`, `gelbach_bootstrap_sample_contract.do`,
`gelbach_exact_labels_contract.do`, `../stata_factor_custody_contract.do` and
`../stata_negative_iweight_contract.do`, and with `XHDFE_TEST_CUDA=1`
`xhdfegelbach_absorbed_target_cpu_gpu_smoke.do`, `savefe-cuda.do` and
`xfepout-cache-cuda.do`. The `python:*` blocks run the Python drivers of Stata
tests (`../test_failure_cleanup_stata.py`, `../test_tilde_path_options_stata.py`,
and `../auto_team_coordination_check.py --surface stata`) on the source tree
whose `stata/` folder is the package; a driver whose tests all skip is a SKIP.

These contracts select the engine's settings through `optsettings()` or the
session list, never through the process environment (package T, 16dec2026);
`xfepout`, which has no `optsettings()`, reads them with
`compatibility(environment)` where a contract needs a setting it has no option
for (`cluster_shared_passes`), and the legs about that mode
(`xfepout_environment`, the `env` leg of `cuda_weighted_cpu_route`, `envon` and
`envoff` of `reduced_cuda_request`, `envoff` of `reduced_pcg_session_switch`,
`precfine_env` and `prectouch_env` of `reduced_pcg_fine_request`) use it on
purpose. The test hooks `XHDFE_TEST_*` stay in the environment (the plugin reads
them directly). `XHDFE_AUTO_ROUTING_RETRY_DIAG`, outside the settings catalogue,
reaches no Stata fit even in that mode (the ado sends only catalogue settings):
the contracts read a published saved-effects projection from the row
`savefe_projection` of `e(opt_diagnostics)` instead.

## Upstream notice

Several test scenarios and the certification-test layout are adapted from the
MIT-licensed `reghdfe` test suite:

Copyright (c) 2014 Sergio Correia

The original license is MIT. Preserve this notice when modifying this Stata test
suite.
