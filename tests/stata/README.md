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

## A3 compatibility with reghdfe

The five `paridade_a3_*.do` contracts each take the package directory and the
requested thread count. The runner uses four CPU threads in separate scratch
directories. Run each do-file in a fresh directory, for example with
`stata-mp -b do /path/to/xhdfe/tests/stata/paridade_a3_savefe.do /path/to/xhdfe/stata 24`.

- `paridade_a3_sintaxe.do` checks the option forms, refusals, precision of
  tolerance expressions and Stata's coefficient tables on fitting and replay.
- `paridade_a3_decisoes.do` checks confidence levels, surviving observations,
  mobility groups, version numbers and saturated fits. The two resident routes
  require `XHDFE_TEST_A3_RESIDENT=1` and an eligible CUDA installation.
- `paridade_a3_opcoes.do` checks quoted arguments, aliases, cache paths and
  the long command line. It keeps the files written by the test for inspection.
- `paridade_a3_savefe.do` checks collisions, names, stale automatic effects,
  copied and renamed variables, legacy outputs and protection of model inputs.
- `paridade_a3_custodia.do` checks early display refusals, cleanup after a
  simulated Break, the removal of obsolete effects by their marks, never by
  their values, and the identifier shared by a fit and its saved residuals.

## Optional reghdfe conventions

`reghdfe_compat_contract.do` takes the package directory, the thread count
and an optional step. Omit the step to run every implemented check. The runner
uses four CPU threads. For E1 alone, run the following in a fresh directory.

```sh
stata-mp -b do /path/to/xhdfe/tests/stata/reghdfe_compat_contract.do /path/to/xhdfe/stata 24 E1
```

E1 checks the exact switch, stored names and counts, replay, first-stage
refits, predictions and the routing of resident requests. It compares each
fit with the conventional call on the same synthetic data. The final marker
is `REGHDFE_COMPAT_CONTRACT_PASS`.

## Version and categorical-interaction contracts

Five standalone contracts run inside `run_stata_tests.sh` and can be run alone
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

`absorb_terms_contract.do cpu` covers the other terms of `absorb()`: slopes of
interactions (`a#b##c.x`), slopes on levels of a factor (`i.id##1.g`), variable
lists and names of saved effects. Each is held to the same model written by hand
(b, V, degrees of freedom), and to `regress` and `reghdfe` where they take it. The
do-file also holds the corrections of 24 December 2026 against `reghdfe`: the
constant with saved effects, the degrees of freedom of `g##c.(z w)`, repeated
names in `e(b)`, omissions under a loose `tolerance()`, and `e(cmdline)`.

`xfepout_weights_contract.do cpu` partials out two effects with one weight up to
2^30 times the others and holds every row to the residual of `regress` with
indicators.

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

- `cuda_warmup` (CUDA only, no reference package): the start of CUDA beside
  the read of the data in the first CUDA fit of a session changes no result,
  code or message, and only an ordinary fit whose data a team reads makes it.
- Without a reference package: `optional_write_failure`, `runs_trace_geometry`,
  `empty_sample_team` (its CUDA cases with `XHDFE_TEST_CUDA=1`),
  `xfepout_profile_method`, `cuda_weighted_cpu_route` (CUDA only; its
  `reghdfe` leg with `XHDFE_TEST_REGHDFE_ADOPATH`), `reduced_pcg` (its CUDA fit
  with `XHDFE_TEST_CUDA=1`), `reduced_pcg_session_switch`,
  `reduced_pcg_fine_request` (its CUDA session with `XHDFE_TEST_CUDA=1`),
  `reduced_cuda_request` (CUDA only) and `cuda_automatic` (CUDA only, with a
  plugin that has the device controller): what a CUDA fit chooses with no
  setting in the reduced-system tier, that a request prevails, and that a fit
  out of the scope of a choice is, bit for bit, the one with it switched off.
  Its leg `host` does the same for the passes that the CPU makes in a CUDA fit.
  Its leg `breakdown` needs a third argument, a package whose plugin was built
  with `-DXHDFE_TEST_ZERO_CURVATURE_AT=4`; the runner does not give it.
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

The nine of them that compare values run both packages with the changes after
2.43.0 off (`later_switches.sh`), accept the rounding of another build and leave
out the results that the reference does not post (`later_compare.py`,
`later_additions.do`), all of which they list. Two changes of 27dec2026 are
declared by name: a missing `e(F)` in a fit where the reference posts none
(`later_additions.do`), and in the displays that `esample_marker` and
`wide_id_read` compare, the reference's header `Absorbing <n> HDFE group(s)`,
now `group` or `groups` (`later_header`). `esample_marker`, `wide_id_read`
and `slope_team_indexers` need a reference that reads in parallel, so against
2.43.0 they pass whole on Linux and not on a Mac.

The `standalone:*` blocks run do-files that stand alone (each from a new folder
under `<output>/standalone/`, its closing marker required at the start of a line
and no `r()` error): `runtime_options_parser.do`,
`route_settings_contract.do` (each setting of the 2.44.0 routes acts in Stata),
`reghdfe_syntax_parity_contract.do` (the syntax shared with `reghdfe`),
`large_mean_psd_contract.do` (regressors with a large mean and literal constants without
absorbed effects, and the constant with several ways of clustering),
`joint_effect_slope_contract.do` (an effect and the slopes on the same identifiers in
separate terms, as in `absorb(firm firm#c.year)`, and terms with many slopes),
`lagged_factor_contract.do` (lagged and leading factors against `regress`),
`vanished_level_contract.do` (factor levels that leave with the singletons),
`tolerance_message_contract.do` (the message for an incomplete `tolerance()`),
`hand_omitted_term_contract.do` (a term written as omitted, `o.x`, before `x`, or twice, `x x`),
`estat_cluster_interaction_contract.do` (`estat summarize` after `vce(cluster a#b)`),
`xfepout_groupvar_contract.do` (the numbers of the components, those of `xhdfe`),
`akm_control_levels_contract.do` (factor levels found only outside the leave-out set),
`partial_slope_regressor_contract.do` (a regressor that is also an absorbed slope gives the fit of its copy;
its comparison with `reghdfe` takes the folder in `XHDFE_TEST_REGHDFE_ADOPATH`, or else the `reghdfe` in the
ado-path, and is left out, with a line in the log, when there is none),
`slope_without_effect_contract.do` (slopes absorbed without the effect of their identifier, on a variable of large
mean: a regressor that is its lag, and the same slopes beside another effect, with `savefe` too),
`group_sum_constant_contract.do` (the R-squared of `aggregation(sum)` when the regressors contain the constant),
`group_sum_no_regressors_contract.do` (`aggregation(sum)` without regressors),
`joint_recovery_contract.do` (saved effects of several slopes, `maxiter()`, and `r(498)` for numerical refusals),
`xhdfegelbach_remediation_20260725.do`, `issue18_large_controls.do`,
`xfepout_option_spelling_contract.do`, `xfepout_syntax_contract.do` (`if e(sample)`
and values in quotes), `akm_bounded_nonconvergence_notes_smoke.do`,
`akm_small_sample_contract.do`, `akm_simulation_contract.do` (direct plugin calls
for identifiers, simulation counts and missing SEs), `gelbach_bootstrap_sample_contract.do`,
`gelbach_exact_labels_contract.do`, `../stata_factor_custody_contract.do`,
`../stata_negative_iweight_contract.do`, `comparable_full_scope_contract.do` and,
from `../analytic_precision/`, `stata_fvrevar_cleanup_contract.do`,
`stata_group_fweight_contract.do`, `stata_slope_only_cluster_df_contract.do` and,
with `XHDFE_TEST_REGHDFE_ADOPATH`, `stata_slope_main_effect_omission_contract.do`
and `stata_signed_categorical_ids_contract.do` (one block per reader). With
`XHDFE_TEST_CUDA=1` they also run the three contracts above that take `cuda`,
`xhdfegelbach_absorbed_target_cpu_gpu_smoke.do`, `savefe-cuda.do` and
`xfepout-cache-cuda.do`. The `python:*` blocks run the Python drivers of Stata
tests (`../test_failure_cleanup_stata.py`, `../test_tilde_path_options_stata.py`,
and `../auto_team_coordination_check.py --surface stata`) on the source tree
whose `stata/` folder is the package; a driver whose tests all skip is a SKIP.

`standalone:shared_slope_savefe:cpu` runs `shared_slope_savefe_contract.do` with
the package directory and `cpu`. Both shared-slope blocks require
`XHDFE_TEST_REGHDFE_ADOPATH` to point to a directory with `reghdfe.ado` and
`ftools.ado`. The CPU block checks 36 original cases, two mappings of saved
columns, the D02 reconstruction at mean 100000 with `fetolerance(1e-12)`,
the e35b case with tighter recovery than absorption,
and 48 further pairs of fits with and without `savefe`. The pairs cover the
six e25 and three e27 designs at means 0 and 2020, plus six e26 designs,
each at the default and tight tolerances. The pairs check the saved effects
by direct reconstruction and compare residuals bit for bit. D02 and the
e25 and e27 pairs also check residuals against an explicit `regress` fit.

With `XHDFE_TEST_CUDA=1`, `standalone:shared_slope_savefe:cuda` checks actual
device use in four original unweighted cases at mean 40 and 12 pairs at
the default tolerances. These are nine e25 and e27 pairs at mean 0 and the
three e26 pairs for cases 1, 2 and 6 (`id f`, `id f h` and `h g##c.a`).
The CUDA pairs allow a difference between separate fits of up to `1e-8`
relative to `max(1,abs(plain))`. In both blocks, `predict, residuals`
must match the stored residuals of the same fit bit for bit in every pair.

CUDA absorption can fail to converge at large slope means. The 36 pairs
reserved for diagnosis cover all 24 pairs at tight tolerances and the
12 default pairs for e25 and e27 at mean 2020 and e26 cases 3, 4 and 5 (`g##c.(a b)`, `g##c.(a b) h`
and `id g#c.a`). Run them separately in a scratch directory with a CUDA build.

```bash
stata-mp -q -b do /path/to/xhdfe/tests/stata/shared_slope_savefe_contract.do /path/to/xhdfe/stata cuda diagnostic
```

The diagnostic reports individual errors and the number of failures in
`SHARED_C2_DIAGNOSTIC_END`. Only the two suite blocks emit the
`SHARED_SLOPE_SAVEFE_CONTRACT_PASS` marker with their backend.

The 13 companion tests named `*_paridade_contract.do` check AKM, graph
connectivity, the Gelbach commands, prediction, first-stage results, plugin
paths, output handling, and the GPU option and receipt contracts. Eleven run
with `F_THREADS` set to 4 and 24. The upload check runs once and the simulated
installer receipts run once on Linux. Each successful block must print its
own `_PARIDADE_PASS` marker. The receipt tests do not install software.

These contracts select the engine's settings through `optsettings()` or the
session list, never through the process environment (package T, 16dec2026);
`xfepout`, which has no `optsettings()`, reads them with
`compatibility(environment)` where a contract needs a setting it has no option
for (`cluster_shared_passes`), and the legs about that mode
(`xfepout_environment`, the `env` leg of `cuda_weighted_cpu_route`, `envon` and
`envoff` of `reduced_cuda_request`, `environment` of `cuda_automatic`,
`envoff` of `reduced_pcg_session_switch`,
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
