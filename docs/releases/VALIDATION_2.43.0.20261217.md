# Validation of xhdfe 2.43.0.20261217

## Scope of the evidence

These checks cover the Linux implementation prepared for 2.43.0 on an NVIDIA
H100 with OpenMP. The analytical battery ran on the reviewed implementation
before the package version was changed, and the final binaries were compared
with it (see below). Distribution builds have their own checks for each
operating system and architecture.

## Numerical checks

The [analytical battery](../../tests/analytic_precision/README.md) ran 1,049
jobs over 25 cases on CPU and CUDA. Of the `xhdfe` jobs, 673 passed and 234
ended in an expected refusal, which the battery reports separately. None
failed. The remaining jobs run the external comparators and are reported
separately.

With the options omitted and no `XHDFE_*` variables in the environment, the
final CPU results were bit for bit those of the reviewed implementation: 51
pairs of fits in Python, 27 cases in Stata, 8 in `xfepout` and 14 in R
(coefficients, the full covariance matrix, residuals, saved effects and the
estimation sample), and no cell of `e(opt_diagnostics)` differed in 39 cases.
On CUDA, 15 pairs in Python, 12 cases in Stata, 4 in `xfepout` and 6 in R
stayed within the precision contract, with confirmed GPU use
(`e(gpu_used)=1`, `e(gpu_backend)="cuda"`, `e(gpu_status)="used"`).

| Check | Result |
| --- | --- |
| Stata, 25 specifications of the sample benchmark catalogue, CPU | bit for bit equal to the reviewed implementation; against 2.42.0, 24 bit for bit equal and the synthetic monthly panel within the precision contract |
| `xhdfe-fast`, three fits against the 2.42.0 sources | bit for bit equal |
| Stata on the H100, two designs | within the precision contract, GPU used |
| Full Stata suite with CUDA, 75 blocks | all passed |
| CTest, 75 registrations | all passed |
| R package tests | 82 passed, none failed, one CUDA test skipped |

### Runs on monthly panels

Where `reducedpcgruns(on)` acts, the order of the sums changes. On the
synthetic monthly panel of the catalogue, coefficients differed by at most
5.3e-15 and the covariance by at most 8.7e-12 from `reducedpcgruns(off)`,
with the same iterations and certificate. The
[unit test](../../tests/reduced_pcg_runs_unit.cpp) checks the run structure,
the product and the recurrence against the explicit product by observation.

### Settings from the process environment

With `XHDFE_*` variables set to values other than the built-in defaults, the
default outputs of `xhdfeakm`, `xhdfeconnected`, `xhdfegelbach` and
`xhdfegelbachbootstrap` were identical to those with a clean environment in
six designs, including a multithreaded fit with three crossed effects, and no
profile line was written. `compatibility(environment)` reproduced the previous
implementation with the same environment, including the bootstrap draws. The
near-collinearity warning of `xhdfegelbach` stayed on by default with
`XHDFE_GELBACH_NEAR_COLLINEAR_WARN=0` inherited, and went away only in
`compatibility(environment)`; the mask and the ratio were the same in every
leg. Default, compatibility and default again in one session gave the first
and last results equal. A plug-in of the previous version was refused with
`r(498)` by the four commands, and with `replace` the existing variables were
left intact. For `xhdfe` and `xfepout`, on the reviewed implementation, 199
`XHDFE_*` variables set to 0 and then to 1 changed no byte of the default CPU
outputs. See the
[auxiliary commands test](../../tests/stata/aux_environment_contract.do) and
the [xfepout environment test](../../tests/stata/xfepout_environment_contract.do).

Diagnostic traces that the engine reads directly are outside this guarantee.

### Empty samples and failure handling

With every row pruned and teams of 1, 2, 8 and 24 threads, `xfepout` returned
`e(N)=0` and `xhdfe` stopped with `r(2001)`. Neither ended the Stata session.
See the [empty-sample test](../../tests/stata/empty_sample_team_contract.do).
An optional cache write that fails prints one note and leaves the estimates
unchanged ([test](../../tests/stata/optional_write_failure_contract.do)).

### Help files

The help files of 12 commands were checked against the implementation: the
options in both directions, the CPU examples, the stored results and 249
links.

## Performance and limits

Timings were taken in Stata on CPU at 10 processors against the frozen
2.42.0.20261213 build, one fit per fresh session with the two builds
interleaved, on a shared machine under load. Over the 25 specifications of
the sample catalogue, one pair each, the sum of the per-case times fell from
94.4 s to 84.6 s. Two subsecond cases were slower in that single pair; over
three interleaved pairs of four subsecond cases the largest increase of the
median was 39 ms, with identical results.

On a synthetic panel of 40 million rows and 180 months, the median Stata fit
at 10 processors took 4.75 s with `reducedpcgruns(on)` and 10.84 s with
`reducedpcgruns(off)`, over three interleaved pairs.

Timings of the Python and R interfaces and a full matrix on the H100 were not
repeated for this release. The
[README benchmark tables](../../README.md#benchmarks) retain their original
versions, dates and timing boundaries.

Licensed Stata on Windows and macOS was not run. The distribution builds for
those systems are checked by the release workflow.

## CI and published artifacts

The public release is pinned to `4f281ac6a611800c8769da38dde543afc7ec7822`.
The 14 published assets match the reviewed version-tag draft, and read-back
matched all 73 files of the Stata site. A fresh Linux installation from the
published site verified 61 installed and ancillary files, including
both generic plugin aliases, the two installer helpers and the three example
do-files. The release was published on 17 December 2026 at 00:03 UTC.
[Release](https://github.com/reisportela/xhdfe-xfe/releases/tag/v2.43.0.20261217)

[Rehearsal 49848848903](https://github.com/reisportela/xhdfe-xfe/actions/runs/49848848903) · [Version tag 49863582632](https://github.com/reisportela/xhdfe-xfe/actions/runs/49863582632) · [Publication 49937486377](https://github.com/reisportela/xhdfe-xfe/actions/runs/49937486377) · [Build and tests of `main` 49937890836](https://github.com/reisportela/xhdfe-xfe/actions/runs/49937890836)

The checks below ran on the assets of the version-tag draft, and the last one
on the release commit; those that run Stata used licensed Stata/MP on Linux.

| Check | Result | What it covered |
| --- | --- | --- |
| Assets | PASS | The 14 assets against the digests of the workflow and of `SHA256SUMS.txt`; the nine ZIP archives and the package descriptors, including the flat SSC archive (71 members); the build receipts carried in the release, which state OpenMP, the portable CPU target and the expected CUDA architectures for the exact Linux and Windows plugins, and the macOS receipts with their serial controls. |
| Stata site against the sources | PASS | Of the 73 files of the site, 46 are the bytes of the release commit. The three package descriptors are generated by the assembly. The other 24 are the six platform plugins, the macOS OpenMP runtime, twelve licence texts, three build ledgers, the `README.txt` of the site and the source archive. |
| Distributed plugins | PASS | A fresh installation of the site in an isolated folder (61 files) and four fits on an analytical panel of 1,048,576 observations: `xhdfe` and `xfepout`, on CPU and on the H100, with two workers, the version identity of the ado-files and of the plugins, real CUDA use and no deviation from the closed form. |
| Companion commands on the installed package | PASS | With the site installed in the default `~/ado/plus` of a new home: `xhdfeakm`, `xhdfeconnected`, `xhdfegelbach` and `xhdfegelbachbootstrap` in six designs, by default and with `compatibility(environment)`, also in sessions that ran `xhdfe` and `xfepout`. The default outputs were identical with a clean environment and with thirteen `XHDFE_*` variables set, without profile lines. The same designs passed with the plugins of the Linux CUDA bundle, and `xhdfeakm` with `gpu` used the H100. The ado-files of this release with the plugin of the published 2.42.0 were refused with `r(498)`. |
| Linux Python wheel | PASS | The wheel of the draft in an isolated process without network: 131,072 observations, two workers and no deviation from the closed form. The receipts of the Windows wheel and of the R package come from the workflows. |
| Build and tests of `main` | PASS | The workflow of `main` on the release commit: the build, the 42 C++ and numerical contracts, the Python formula and fast validations, the Stata plugin and the R package with its tests. |

Licensed Stata/MP checks on Windows, native macOS arm64 and native macOS
x86_64 remain **NOT_RUN**.

[OpenMP release checklist](../../.github/RELEASE_OPENMP_CHECKLIST.md)
