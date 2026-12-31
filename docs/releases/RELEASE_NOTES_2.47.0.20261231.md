# xhdfe 2.47.0.20261231 and xfepout 1.16.2

31 December 2026

Changes since [2.43.0.20261217](RELEASE_NOTES_2.43.0.20261217.md) include
corrections to estimation samples, slopes and inference, faster CPU and
CUDA paths, and an experimental way to reuse a projection across Stata
models. The [validation record](VALIDATION_2.47.0.20261231.md) gives the
scope of the measurements and the checks on distribution artefacts.

## Stata models with common fixed effects

For unweighted OLS with plain numeric columns and additive fixed effects
in `reghdfe-comparable` mode, `xhdfeupload` can prepare a block before
the first regression. Specify `absorb()` and `project()` together. The
command removes the fixed effects from each projected column and checks
the result. The subsequent fits choose the outcome and the subset and
order of regressors. Each fit computes its own coefficients and inference.

- **RAM.** Capture with `ram`, then fit with
  `rcpu optsettings(rcpu_subsets(on))`. The ordinary CPU plugin provides
  this route. Check `e(rcpu_prepared_hit)`.
- **VRAM.** Capture with `vram`, then fit with
  `rgpu gpubackend(cuda) optsettings(rgpu_projection_cache(on))` and
  sample posting. With three effects, use `rgpu_project_once(on)` in both
  commands to request the specialised CUDA product. Check
  `e(rgpu_prepared_hit)` and `e(gpu_used)`.

The capture uses complete cases for the projected columns and fixed
effects, followed by singleton removal. Each fit checks the frame,
columns, sample, ordered effects, singleton policy and solver settings.
A different sample, including one caused by clustering or a qualifier,
can require fresh absorption. A prepared hit reports zero new absorption
iterations. Preparation costs time and memory once per block. Use
`xhdfeupload, ram clear` or `xhdfeupload, vram clear` to release it.
[Stata examples and conditions](../../stata/xhdfeupload.sthlp)

## CPU estimation and inference

- Stata can check missing values during the parallel read of eligible
  numeric models. `checkedread(auto)` considers full frames, `on` also
  considers native `if` or `in` restrictions, and `off` retains ordinary
  sample marking. Missing values or nonpositive weights return control
  to Stata for sample marking before estimation.
- Stata and Python can select multicolour SSOR automatically on eligible
  low-mobility designs. Stata's `reducedpcgssor(on)` requests it for
  eligible unweighted three-effect fits without saved effects. Check
  `e(reduced_pcg_ssor_used)` and `e(reduced_pcg_ssor_status)`. R uses
  the ordinary solver.
- Eligible Stata fits can reuse counts, compact codes and cross-products,
  group right-hand sides and parallelise singleton removal and fit
  statistics. Some paths require a native Linux build. The Stata help
  describes each condition and diagnostic.
- On the native Linux x86-64 build with GCC 11.5.0, OpenMP, AVX-512 and
  fused multiply-add, `optsettings(hc_columns(on))` and
  `optsettings(cluster_columns(on))` parallelise robust covariance
  entries and one-way cluster scores respectively. Both default to off.
  They require unweighted comparable OLS, at least 262,144 observations,
  nine to 16 retained regressors and an explicit team of at least two.
  The cluster codes and score table must satisfy additional range,
  ordering and memory limits. The four-regressor Ready example falls
  below the threshold. Check `e(opt_setting_outcomes)`. A prepared RAM
  fit can select either option after preparation.

## CUDA estimation

In eligible Stata fits, CUDA can start during the read. The reduced
iterations can stay on the device with three effects, the largest first,
and four to six regressors. `reducedpcgdevice(off)` runs them from the host.

Stata and the CUDA-enabled Python extension can retry a stalled diagonal
solve with a joint preconditioner. The CPU builds and applies the factor.
The GPU computes the reduced operator products. The retry starts from
the original data and requires the precision certificate and a relative
residual of at most `1e-11`. The reported iteration count can exclude
discarded work, which still costs time.

The Python retry requires automatic comparable estimation, confirmed
residual stopping, two to four absorbed effects and at least one regressor.
Weights, instruments, groups, slopes, retained effects, mobility profiles
and absorption or FE-structure caches exclude it. Use
`reduced_pcg_joint=False` in Python or
`optsettings(reduced_pcg_joint_cuda(off))` in Stata to disable it.
[Python diagnostics](../../xhdfe/help/xhdfe.md#joint-factor-after-a-cuda-stall-in-python)

For eligible slow CUDA fits with heterogeneous slopes and clustered
inference, a second solve can improve standard errors. The first
certified result remains available if refinement fails. Weights,
`savefe` and explicit convergence choices retain their earlier paths.
The extra work can increase fit time. Stata exposes
`optsettings(cuda_slope_slow_refine(off))`.

## Corrections and compatibility

- Stata handles lagged factors, levels lost with singletons, repeated
  regressors, quoted options, prior `if e(sample)` and `set level`.
  `predict` checks the origin of saved residuals. The fit decides whether
  a regressor that is also an absorbed slope is identified.
- The CPU can solve several slopes on one identifier together and handle
  a slope with a large mean beside another effect. The collinearity
  check for a lag of an absorbed slope now accounts for the variation
  of the regressor. Recovery of certain saved effects can use up to
  twice `maxiter()`. `savefe` honours explicit output names.
- Stata corrects the constant's inference in several multiway-cluster
  cases, the treatment of `ssc()` and totals or adjusted R-squared
  for certain grouped sum models with a constant. `reghdfecompat`
  requests selected reghdfe conventions for weights, joint clusters,
  chained slopes and the individual effect.
- R validates identifiers, factor inputs, weights, endogenous positions,
  small-sample settings and scalar options. It distinguishes large
  compound identifiers and handles a regressor named `(Intercept)`.
  Python rejects `individual` without `group` and accepts unsigned
  64-bit identifiers of either byte order.
- The core checks dimensions and protects saved-effect recovery and
  importance-weight totals where `long double` has the precision of
  `double`. Stata checks the plugin revision before changing output
  variables. Restart Stata after updating.

## Limits and distribution

Some sparse slope models remain slow. Saved-effect recovery can fail
with `r(498)`. Weighted CUDA slope fits can still differ from the
reference clustered standard errors by more than `1e-7` in relative
terms. The last bits of CUDA estimates can vary between runs. In R and
Python, grouped slopes are refused and grouped importance weights can
count long rows in the full observation count. In R, adjusted R-squared
for a grouped sum with a column of ones can count one degree of freedom
too many. With NumPy 2, use integer identifiers when distinct
`longdouble` values coincide at double precision.

The Stata net-install site supplies portable CPU plugins. Linux CUDA
fatbin bundles are separate. The optional resident SM90 library and
the two native bindings require separate provision. The source archive
contains the SM90 library build script and the optional ABI-2 capture
script. VRAM requires Linux x86-64, an SM90 GPU, Stata's Python
integration, NumPy, CuPy and matching CUDA libraries. Stata's Python
interface can check the frame without the optional bindings.
[Build instructions](../../stata/README.md) · [CUDA guide](../../docs/gpu.md)

The companion commands are xfepout 1.16.2, xhdfeakm 1.10.3,
xhdfeconnected 1.4.3 and xhdfegelbach 1.7.3. The Gelbach bootstrap is
1.1.1 and the coefficient plot and table commands are 1.0.1. Check
`xhdfe, version` and both plugin build versions with `xhdfegpu, status`.
