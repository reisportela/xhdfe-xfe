# xhdfe 2.43.0.20261217 and xfepout 1.15.0

This revision speeds up the reduced-system solver on monthly employment panels.
The Stata commands that run alongside `xhdfe` no longer take the engine's
settings from the process environment by default. Stata now accepts explicit
Schwarz requests, and several cases of failure handling, labelling and
caching are corrected. The companion commands move to `xhdfeakm` 1.10.0,
`xhdfeconnected` 1.4.0, `xhdfegelbach` 1.7.0 and `xhdfegelbachbootstrap`
1.1.0. The [validation record](VALIDATION_2.43.0.20261217.md) describes the
evidence and its limits.

## Migration: settings from the process environment

In `xfepout`, `xhdfeakm`, `xhdfegelbach` and `xhdfeconnected`, the engine's
settings are not read from the process environment by default, as in `xhdfe`
since 2.42.0. `xhdfegelbachbootstrap` passes the mode to the point estimate
and to every replication.

To restore the behaviour of 2.42.0 for one call, add
`compatibility(environment)` to that call. The default is
`compatibility(stata)`, and the two modes can alternate within a session.

```stata
xfepout invest mvalue kstock, absorb(company year) generate(within_) ///
    compatibility(environment)
```

For example, an inherited `XHDFE_GELBACH_NEAR_COLLINEAR_WARN=0` silences the
near-collinearity warning of `xhdfegelbach` only with
`compatibility(environment)`. The `XHDFE_*` settings that the `xhdfeakm` and
`xhdfegelbach` help files document act only in that mode.

The new ado-files require the plug-ins of this release. A plug-in of an
earlier version that is still loaded in the session is refused with
`r(498)`. Restart Stata after updating: `discard` does not unload a plug-in.

## Faster solves on monthly panels

On panels where each unit stays in the same group for consecutive periods,
the reduced system now applies its search product over runs of rows instead
of single rows. The option `reducedpcgruns(on|off)` controls it, and
`optsettings()` accepts it as a key. It is on by default and acts only where
these conditions hold:

- CPU and `tolerancemode(reghdfe-comparable)`;
- three additive effects, one with more than 256 levels and one with 65 to
  256 levels;
- at most eight columns, including the dependent variable;
- no weights, `savefe`, split, cache or mobility profile;
- a joint factor declined for its budget;
- at least eight rows per run.

Elsewhere the fit is unchanged and `e(opt_diagnostic_detail)` gives the
reason. Where the runs act, the order of the sums changes, and with it the
last digits of the results. `reducedpcgruns(off)` restores them. Tolerances,
stopping rules and the final certificate do not change. An attempt that fails
after using the runs is repeated once on the previous route. On a synthetic
panel of 40 million rows and 180 months, the Stata fit at 10 processors took
4.75 s instead of 10.84 s. `e(opt_diag_version)` is
now 3, with the new row `reduced_pcg_runs`.

The joint factor of the reduced tier now forms its transpose on the fit's
thread team. In Python, `HdfeRegressor` takes `reduced_pcg_runs` and
`reduced_pcg_split`; in R, `xhdfe()` and `xhdfe_fit()` take
`reduced_pcg_runs`, `reduced_pcg_joint` and `reduced_pcg_split`.

## Corrections that affect results or their interpretation

- **Every row pruned.** With every group of an effect a singleton and an
  explicit team of two or more threads, `xfepout` could end the Stata session.
  It now ends with `r(0)` and `e(N)=0`, and its notes name the variables left
  missing. A requested GPU neither runs nor is refused, and `e(gpu_status)` is
  `empty_sample`. `xhdfe` stops with `r(2001)`. `xhdfe_demean()` in R no longer
  ends the R session with slopes in this case.
- **Worker threads.** Three parallel regions now receive the settings of the
  call instead of reading the process environment: the MLSMR batch over
  right-hand sides, the build of the MLSMR domains and the pair count of the
  degrees of freedom. With the options omitted and no `XHDFE_*` variables in
  the environment, the results do not change.
- **Explicit Schwarz.** Stata accepts `absorptionmethod(schwarz)`, `pcg` and
  `schwarz-pcg`. An explicit request either uses the CPU Schwarz absorber or
  stops with an informative error and no estimates. The request needs the CPU,
  at least two effects and at most 16 absorbed columns with the outcome. It
  excludes weights, saved effects, slopes and a forced Krylov or sparse solver.
  Python and R used to accept such requests where another route produced the
  transform. Method 4 is now reported only for a Schwarz transform.
- **Method labels.** A transform produced by the LSMR or MLSMR absorber reports
  method 5 or 6. The method benchmark adopts its first candidate when the CPU
  gate has already published a projection. `partial_out` reports Gauss-Seidel
  for `auto-mlsmr` on the CPU, and `xfepout` reports `auto-mlsmr` and
  `krylov-pcg` in `e(absorption_method)`.
- **Absorption cache key.** Where settings come from the process environment
  (Python, R and `compatibility(environment)`), the key includes a summary of
  the `XHDFE_*` variables that are set. A changed setting therefore misses the
  cache instead of serving another route's transform. Without such variables
  the key is unchanged.
- **Structure cache.** A hit now gives the same route and results as computing
  the structure afresh. The record is about a third of its former size
  (`xhdfe_fe_structure_cache_v3`). Records in the previous format are still
  read and validated, and `fescachemode(write)` rewrites them.
- **CUDA tier restart.** After a restart from the original data replaces the
  CUDA tier's accepted projection, the fit reports status 2 with the reason
  `fit_postcondition_restart`. The optimisation record drops the rows of the
  replaced attempt.
- **`strict-residual` with an absorption cache.** A hit restores the
  identification that the absolute check reads. `partial_out` writes only
  transforms it accepts. Earlier strict caches are no longer read.
- **`maxiter()`** now also bounds the gate's Jacobi-PCG probe. Nothing changes
  at 256 or above.

## Stata

- A failure after estimation has started leaves no output variable of the
  call: `xhdfe` and `xfepout` drop exactly the variables they created and
  clear `e()`. `residuals` without a name refuses with `r(198)` to replace
  `_reghdfe_resid` when it is the time or panel variable, the base of a
  time-series operator or the weight of the model.
- A leading `~` is expanded in `mobfile()`, `absorptioncache()`, `fescache()`,
  `festructurecache()` and the path keys of `optsettings()`. Previously such a
  path had no effect. The resident loader also expands it, so `xhdfeupload`
  and `xhdfe ..., rgpu` work from a default installation under `~/ado/plus`.
- An optional cache or profile write that fails now prints a note. The return
  code stays 0 and the estimates are unchanged.
- `xfepout` keeps variable labels that contain quotes or macro references.
- `e(title)` is "HDFE Linear regression" on every route.
- `help xhdfe` lists the missing help files under "Also see" and documents the
  structure and strict-residual caches. `help xhdfeupload` explains how to
  obtain the SM90 absorption library.

## Interface scope

The three interfaces share the C++ estimator. Stata, Python and R document
their own options and result fields.

[Performance tuning](../../README.md#performance-tuning) ·
[Python reference](../../xhdfe/help/xhdfe.md) ·
[R reference](../../r/xhdfe/man/xhdfe.Rd)
