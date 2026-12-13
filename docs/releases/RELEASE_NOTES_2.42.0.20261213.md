# xhdfe 2.42.0.20261213 and xfepout 1.14.10

This revision adds Stata controls for the current session, shows which
optimisations contributed to each fit and corrects weighted CUDA projections.
The [validation record](VALIDATION_2.42.0.20261213.md) describes the evidence
and the limits of the performance comparisons with 2.41.0.

## Check what ran in Stata

Use `xhdfe, listoptsettings` to see the 162 available settings. Dedicated
options take precedence over `optsettings()` on a fit. The session list in
`XHDFE_OPTSETTINGS` comes next, followed by individual Stata globals and the
built-in defaults. Settings take effect in the running session.
`xhdfe, resetoptsettings` clears the session list. Importing legacy process
settings requires an explicit `optsettings(compatibility(environment))`.

After estimation, `e(opt_diagnostics)` distinguishes requests, eligibility,
attempts, rejections, actual use and alternative paths. Schema 2 has 93
rows. Read the row for the relevant path along with `e(opt_used)` and
`e(opt_outcomes)`. A requested setting can be ineligible or its result can
be discarded. These diagnostics are available with tracing off.

```stata
sysuse auto, clear
xhdfe price weight length, absorb(rep78) gpubackend(cpu) ///
    tolerancemode(reghdfe-comparable) optsettings(session(ignore))
matrix paths = e(opt_diagnostics)
matrix list paths
```

See the [Stata help](../../stata/xhdfe.sthlp) for the row definitions,
the per-fit settings and cache compatibility.

## Corrections that affect estimates or their interpretation

- For eligible weighted CUDA projections in `reghdfe-comparable` mode, the
  fixed-effect moment check now runs by column above two million rows as
  well. This corrects a case where an aggregate check could accept inaccurate
  coefficients and covariances. The existing refinement stays within the
  iteration budget.
- A small residual sum of squares could trigger a saturation warning even
  with positive residual degrees of freedom. The warning now uses the
  design degrees of freedom before the cluster adjustment.
- In Stata, an explicit CUDA Schur request with a missing maths library
  or symbol now returns `r(498)` and the loader detail. Check that the
  matching cuBLAS and cuSPARSE libraries are accessible to the loader
  before restarting Stata.
- A complete restart on the CPU from the original inputs after a CUDA
  attempt reports `cpu_restart_after_cuda` (status 9). Stata reports
  `e(gpu_attempted)=1` and `e(gpu_used)=0`. A CPU continuation from
  CUDA-transformed columns retains the GPU contribution. The shared
  estimator exposes the distinction to Stata, Python and R.
  [xfepout](../../stata/xfepout.sthlp) also reports the restart.

## Optional CUDA paths

On eligible unweighted three-effect OLS fits, the Stata setting
`optsettings(reduced_pcg_joint_cuda(on))` allows a CPU joint factor inside
the conventional CUDA projection. This option is off by default. Check
`e(reduced_pcg_joint_cpu_used)` together with the device diagnostics.

For [frame uploads](../../stata/xhdfeupload.sthlp), capture and subsequent
comparison of the live frame have separate requirements. See the
[resident help](../../stata/xhdfe_rgpu.sthlp) for the two native bindings
and `e(rgpu_sample_compare_readers)`.

## Interface scope

The three interfaces share the C++ estimator. Stata exposes its own
settings catalogue and resident-frame commands. Python and R document their
own arguments and result fields. Stata can select Schwarz automatically
and report method 4. Explicit selection remains available in Python and R
for supported designs.

[Performance tuning](../../README.md#performance-tuning) ·
[Python reference](../../xhdfe/help/xhdfe.md) ·
[R reference](../../r/xhdfe/man/xhdfe.Rd)
