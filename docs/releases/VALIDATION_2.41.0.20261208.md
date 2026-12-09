# Validation of xhdfe 2.41.0.20261208 and xfepout 1.14.9

This release publishes the development line since 2.35.1.20261125. Its own
two changes are one rank decision per level for slopes with an intercept
(`fe##c.x`) and a priced gate before the joint factor of the reduced-system
tier is ordered. `xfepout` moves to 1.14.9 because its plugin is built from
the same core; its command is unchanged.

## Scope

- This note reports the comparison of 2.41.0 with 2.40.0.20261207, the previous
  state of the development branch, both built on the same host with the same
  recipe. The development versions between 2.35.1 and 2.40.0 (2.36.0, 2.37.0,
  2.37.1, 2.38.0, 2.38.1 and 2.39.0) carried their own checks, which are not
  reproduced here.
- The comparison with 2.35.1 is the one on the distributed binaries, recorded
  under "CI and published artifacts", and the fast-mode identity below. No
  timing matrix of 2.41.0 against 2.35.1 was run (maintainer's decision of
  8 December 2026). The performance tables of the README still refer to 2.35.0.
- Only `reghdfe-comparable` fits were timed. `xhdfe-fast` has an identity check
  only.

## Local checks

| Check | Result | Evidence |
| --- | --- | --- |
| Version and date across package files and mirrors | PASS | `tools/validate_release_metadata.py --expected-version 2.41.0.20261208`: 27 production Stata text files. The validator no longer requires the optional resident binaries, which the public tree omits. Core mirrors aligned; help lint passes. |
| One full build on the reference Linux host | PASS | Stata plugins with CUDA `sm_90`, OpenMP and the native CPU target; CPU and CUDA Python modules. The version is compiled once into each plugin, `libgomp` is linked and the device code is `sm_90` only. Maintainer receipt `COMPILACAO.json`. |
| Promotion tests on the final binaries | PASS, 27 of 27 | Mirrors; the full Ready panel through Stata and C++ on the CPU and on the H100; Python on both devices; `xfepout` on both devices; unit tests, with the new one of the priced gate; frequency-weight contracts; the dense certificate; the contracts of the one-slope network, of the slope rank, of `quietdisplay()`, of the normal equations, of `slopesolver(auto)` and its default, of the degrees of freedom and of the clustered sums. Maintainer receipt `PREENSAIO.json`. |
| Fast mode | PASS | Four `xhdfe-fast` fits on the CPU give the bits of 2.40.0 in coefficients, covariance, sample and iterations. On 7 December the same four fits of 2.40.0 gave the bits of 2.35.1. |
| Suite against 2.40.0 | PASS | 131 specifications through Stata and 24 through C++, on the CPU, two rounds with the order swapped, one fresh process per fit: coefficients, covariance, sample and iterations equal bit for bit in every one. Times below. |
| Other compilers | PASS | Syntax check of the 12 units of the plugin, the Python binding and the CUDA controller built without CUDA: clang 20.1.8 with and without OpenMP and GCC 14.2.1 with OpenMP, 42 compilations, no error. |
| Release bundles | PASS after one correction | With the 2.41.0 package descriptor the bundle step of the release workflow failed on the files of `xhdfeupload`; the corrected step assembles the Linux CPU, Linux CUDA, macOS and Windows bundles, the net-install site and the SSC archive (70 components), with the published 2.35.1 binaries standing in for the plugins. |

The Ready panel (46.2 million rows, three absorbed effects, clustered) took
6.95 s with 2.40.0 and 6.91 s with 2.41.0 through Stata on the CPU with the
native build and 24 native threads under a Stata/MP licence exposing 16
processors (mean of two fresh sessions each), with 116 iterations in both.
The plain command on the final plugin took 7.15 s on the CPU and 4.91 s on
the H100 with real CUDA use.

## Slopes with an intercept: one rank decision per level

The rule is the one of earlier versions: with `fe##c.x`, a level keeps its
slope when the ratio of the centred to the uncentred sum of squares of `x`
exceeds `1e-12`. Until 2.40.0 eight places of the code evaluated it on
different floating-point sums. Since 2.41.0 it is evaluated once per fit, on
the centred sum about the weighted mean in extended precision, and every
place receives the same decision.

The permanent test `tests/analytic_precision/single_slope_rank_boundary.py`
builds 500 panels with levels at the threshold and compares each fit with an
explicit OLS on the same data without the eliminated slopes, the mask being
computed in rational arithmetic.

| Quantity | 2.40.0 | 2.41.0 |
| --- | ---: | ---: |
| Panels refused with error 498 | 86 | 0 |
| Largest coefficient difference from the explicit OLS | not all complete | 1.2e-15 |
| Largest scaled covariance difference | not all complete | 2.8e-15 |
| Panels whose absorbed degrees of freedom differ from the explicit OLS | not all complete | 0 |

Results change at the threshold. Of the 414 panels that 2.40.0 completed, 96
give other coefficients in 2.41.0, by up to 0.50, because rounding had decided
against the exact ratio: in 33 it had dropped a slope whose ratio is above the
threshold and in 69 it had kept one at or below it. In the other 318 the
coefficients agree to 1e-9, 73 of them bit for bit. These panels are built on
the threshold on purpose. By an estimate of the rounding of the earlier sums,
not a measurement, a level was exposed when its ratio lay within about
`n·1e-16` of `1e-12`, `n` being its number of observations.

Further checks of the same change:

- the H100 gives the CPU's coefficients to 5.6e-16 on 20 of the panels, the
  ten that 2.40.0 refused among them (build of the same sources before the
  version change), and to 1.1e-16 on one panel through the final Stata plugin,
  with real CUDA use;
- analytic and frequency weights: seven panels complete and agree to 5.6e-16
  with the weighted projection; frequency weights give the degrees of freedom
  and the coefficients of the replicated rows;
- saved effects reconstruct the fitted values to 1.4e-11 of the norm of the
  response on a threshold panel through Stata, and to 3.4e-13 through C++;
- 1, 4 and 24 threads give the same bits;
- a level of 200,000 observations with constant `x` counts 31,991 absorbed
  degrees of freedom, as the same fit with zeros in place of `x`; 2.40.0
  counted 31,992;
- with `XHDFE_CERTIFY=1` a four-row example gives the coefficient 2 of the
  ordinary path; 2.40.0 gave 0 with the switch;
- two slopes on the same identifier, one of them at the threshold: 2.40.0
  refuses the fit, 2.41.0 completes it and agrees to 5.6e-16 with a dense OLS;
- the four suite specifications with a slope and its intercept, whose levels
  are far from the threshold, give the bits of 2.40.0.

## Joint factor of the reduced-system tier: priced gate

Before ordering the joint factor, the tier now compares the cost of the steps
still ahead (assembly, ordering and symbolic analysis, each at a fixed price)
with the work it projects for the iterations left, and declines when the
steps ahead cost more. Three specifications of the suite (one million rows,
three absorbed effects), in which 2.40.0 ordered the factor and then declined
it, decline it earlier with the same bits and iterations:

| Specification | 2.40.0 (s) | 2.41.0 (s) |
| --- | ---: | ---: |
| `liu_g2_18` | 1.232 | 0.286 |
| `liu_g2_12` | 1.031 | 0.293 |
| `liu_g2_17` | 0.893 | 0.288 |

No specification in which 2.40.0 built the factor changes its decision. The
form of the gate and its three prices were chosen on this suite, so these
times are not an out-of-sample measurement.

## Times against 2.40.0

Stata on the CPU, command time after the data are in memory, mean of two
rounds. The 131 specifications add up to 110.1 s with 2.40.0 and 107.0 s
with 2.41.0. Without the three specifications above, the 27 of one second or
more add up to 78.3 s and 77.5 s, with a median change of −0.2 %; those under
one second change by +0.2 ms on average. Through C++ the 24 specifications add
up to 40.55 s and 40.60 s.

Three specifications of one second or more stood more than 2 % above 2.40.0
in both rounds and were repeated with three more rounds, as fixed before the
run. `pf_difficult_10m_3fe` was added after the numbers were seen. Entries are
2.41.0 minus 2.40.0 in milliseconds; the balanced estimate averages the rounds
that start with each version.

| Specification | Rounds 1 and 2 | Rounds 3 to 5 | Mean of rounds 3 to 5 | Balanced, five rounds |
| --- | --- | --- | ---: | ---: |
| `marta_group_individual_3m` · Stata | +150, +138 | +13, −244, −311 | −181 (−3.2 %) | −51 (−0.9 %) |
| `liu_g1_31` · Stata | +42, +75 | +70, +29, −96 | +1 (+0.1 %) | +29 (+2.8 %) |
| `liu_g3_03` · Stata | +36, +50 | +9, +62, −12 | +20 (+1.7 %) | +34 (+2.9 %) |
| `pf_difficult_10m_3fe` · Stata | +284, −81 | −47, −236, −132 | −138 (−5.9 %) | −62 (−2.7 %) |
| `pf_difficult_10m_3fe` · C++ | +170, +30 | −29, +91, −119 | −19 (−1.1 %) | +34 (+1.9 %) |

The first and the last two are undone by the new rounds. For `liu_g1_31` and
`liu_g3_03` a loss of about 30 ms is neither confirmed nor excluded: the new
rounds alone give +1 and +20 ms, and the five rounds include the two that
selected these specifications. By the census of 2.40.0, the joint factor is
not attempted in the first, so the gate is not reached; in the second the
gate is evaluated and the factor is built as before.

## Not run, and known limits

- No H100 clock entered the suite run. The H100 is covered by the promotion
  tests and by the checks named above.
- `xfepout` refuses slopes in `absorb()`, so the slope path of the partial-out
  routine is reachable only through the C++ interface, where one comparison
  gave the same degrees of freedom and norms before and after the change.
- The decision uses extended precision. Where `long double` is the 64-bit
  format (macOS on arm64, builds with MSVC), a level within rounding of the
  threshold can be decided differently from x86-64 Linux.
- Out of scope, by decision: slope variables whose squares underflow or
  overflow, and the origin used when the one-slope network solver assembles
  its system.
- On the threshold panels `slopesolver(schur)` declines 106 of the 500 with
  reason `original_certificate` and the fit continues with the bits of
  `slopesolver(off)`.
- The CUDA library of `xhdfeupload` is not among the release binaries.
- `slopesolver()` stays `off` by default in C++, Python and R.

## CI and published artifacts

The public release is pinned to `2908a75bb59a2d1d1a7a0dc99da51ae6e1943a49`: the
release commit and a second one with text only (the citation in `help xhdfe`,
the stored results of the resident route in `help xhdfe_rgpu` and the release
links of the README). The 14 published assets match the reviewed version-tag
draft, and read-back matched all 72 files of the Stata site. A fresh Linux
installation from the published site verified 60 installed and ancillary
files, including both generic plugin aliases, the two installer helpers and
the three example do-files. The release was published on 9 December 2026 at
14:43 UTC; its version keeps the date of the release commit.
[Release](https://github.com/reisportela/xhdfe-xfe/releases/tag/v2.41.0.20261208)

[Rehearsal 48254794876](https://github.com/reisportela/xhdfe-xfe/actions/runs/48254794876) · [Rehearsal on the final commit 48287300491](https://github.com/reisportela/xhdfe-xfe/actions/runs/48287300491) · [Version tag 48309694146](https://github.com/reisportela/xhdfe-xfe/actions/runs/48309694146) · [Publication 48327289880](https://github.com/reisportela/xhdfe-xfe/actions/runs/48327289880) · [Build and tests of `main` 48309754897](https://github.com/reisportela/xhdfe-xfe/actions/runs/48309754897)

The checks below ran on the assets of the version-tag draft, and the last one
on the release commit; those that run Stata used licensed Stata/MP on Linux.
The rehearsal on the final commit had passed the same checks of its assets.

| Check | Result | What it covered |
| --- | --- | --- |
| Assets | PASS | The 14 assets against the digests of the workflow and of `SHA256SUMS.txt`; the package descriptors of the flat SSC archive (70 members) against the site; the build receipts carried in the release, which state OpenMP, the portable CPU target and the expected CUDA architectures for the exact Linux and Windows plugins, and the eight macOS receipts with their serial controls. |
| Installations in isolated folders | PASS | Five cases: the flat SSC archive and the net-install site, each clean and over an installation of the published 2.35.1, and `xfepout` alone. 60 files compared with the source in each full installation and 3 for `xfepout` alone; the three example do-files run in a fresh session. |
| `xhdfeupload` after a public installation | PASS | The public site does not carry the CUDA library of the resident route. In four environments (no visible device; a Python without NumPy; NumPy without CuPy; CuPy and the H100 without that library) the command stays on the CPU and names the reason, and its example gives the slope of `areg`. |
| Distributed plugins | PASS | CPU and H100 (compute capability 9.0) with four workers: OpenMP linked, build information and versions; a closed-form fit in both tolerance modes, with the same coefficients on both devices and real CUDA use; a slope fit through the Schur solver; the absorption-cache contract of `xfepout`. |
| Fast mode against 2.35.1 | PASS | The four `xhdfe-fast` fits write the same bytes with the distributed CPU plugin of 2.41.0 and with that of the published 2.35.1. |
| Build and tests of `main` | PASS | The workflow of `main` on the release commit, through a pull request: the build, the C++ and numerical contracts, the Python formula and fast validations, the Stata plugin and the R package with its tests. |

The Python wheel and the R package were built and tested by the workflows
only; they were not exercised on the reference host for this release.
Licensed Stata/MP checks on Windows, native macOS arm64 and native macOS
x86_64 remain **NOT_RUN**.

[OpenMP release checklist](../../.github/RELEASE_OPENMP_CHECKLIST.md)
