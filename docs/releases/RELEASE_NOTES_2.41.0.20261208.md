# xhdfe 2.41.0.20261208 and xfepout 1.14.9

This release brings the public package up to the development line since
2.35.1.20261125. The help of each command documents every item below.

## Corrections

- Heterogeneous slopes with an intercept (`fe##c.x`). The test that decides
  whether a level keeps its slope is evaluated once per fit, on the centred sum
  of squares and with the weights of the fit, and every step of the command
  reads the same decision. Until 2.40.0 a fit exactly at the threshold could
  stop with error 498, a level of about one hundred thousand observations or
  more with constant `x` could count one extra absorbed degree of freedom, and
  saved effects could disagree with the fit at the threshold. The rule itself
  is unchanged: a level whose ratio of centred to uncentred sum of squares
  does not exceed `1e-12` loses its slope. A fit with a level within rounding
  of that threshold, which earlier versions kept or dropped according to
  rounding, can therefore give different coefficients and absorbed degrees of
  freedom. `reghdfe` keeps such slopes; centring `x` within `fe` beforehand
  gives an equivalent model in which both commands agree.
- Slope-only terms (`fe#c.x`) whose identifier is a cluster variable:
  `e(df_a)` could be one too low and the clustered standard errors slightly
  too small.
- Frequency weights in Stata: the posted count is the effective frequency
  after singleton removal, and long-format frequencies are checked for exact
  equality within each group.
- Unweighted `reghdfe-comparable` OLS with a constant, when the response and
  the regressors lie far from zero: the constant is recovered from
  coefficients kept in extended precision (a synthetic design gave 669.11
  where the exact value is 669). With explicit weights the earlier
  computation remains.
- `level()` accepts values with decimals such as 99.9.
- With `XHDFE_CERTIFY=1`, the audit path no longer omits a regressor that the
  ordinary path keeps.

## Performance in `reghdfe-comparable` mode

- The reduced-system tier builds a joint factor of its reduced system on the
  CPU when the iteration is slow, assembles it on the thread team, and stops
  before ordering it when the steps still ahead would cost more than the
  iterations it projects to have left.
- With three absorbed effects and one slope with its intercept,
  `slopesolver(auto)`, the built-in setting in Stata, moves a slow fit to the
  network solver.
- Unweighted fits with nine to 64 regressors and an explicit `numthreads()`
  form their normal equations once; one-way clustered score sums with nine to
  64 regressors and, in large unweighted fits, the mobility groups of a single
  pair of effects run on the thread team.
- The CUDA variant of the reduced-system tier is on by default.
- CUDA fits with heterogeneous slopes: when the conjugate-gradient stage of
  the automatic refinement stalls, its iterate is accepted if it passes the
  stage's certificate and the slope-block target, in place of a restart that
  could take thousands of iterations (`slopecgaccept()`).

The corrections above apply to both tolerance modes. Apart from them the
results of `xhdfe-fast` fits are unchanged: the fits checked on the CPU give
the bits of 2.35.1.20261125.

## New options and commands

- New options of `xhdfe`: `reducedpcgjoint()`, `reducedpcgsplit()`,
  `reducedpcgdevice()`, `tilednormal()`, `slopecgaccept()` and
  `quietdisplay()`. `slopesolver()` gains `auto`, its built-in setting in
  Stata; in C++, Python and R the built-in setting stays `off`.
- `quietdisplay()`, on by default: when the output is suppressed (`quietly`,
  `capture`), `xhdfe` computes the results of its coefficient table directly,
  with the same stored results. It acts only on the Stata build on which the
  equivalence was tested (StataNow 19.5 of 4 November 2026).
- `xhdfeupload` prepares the current Stata frame for repeated CUDA regressions
  on Linux x86-64 with an `sm_90` device. Its CUDA library,
  `xhdfe_rgpu_absorb_sm90_v2.so`, is not among the release binaries: without
  it `xhdfeupload` reports `resident-cuda-unavailable` and `xhdfe` uses the
  conventional estimator. The source archive carries
  `stata/tools/build-rgpu-absorb.sh`, which builds the library at the path
  given as its argument; the command looks for it beside the installed
  `xhdfeupload.ado`.

The Stata performance measurements published in the README refer to
xhdfe 2.35.0.20261125.

[Validation and scope](https://github.com/reisportela/xhdfe-xfe/blob/main/docs/releases/VALIDATION_2.41.0.20261208.md)
