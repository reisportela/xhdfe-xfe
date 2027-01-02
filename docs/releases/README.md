# Release notes

Versioned release notes are kept here so the repository root remains focused
on installation, build, and package metadata.

| Version | Date | Notes |
| --- | --- | --- |
| 2.48.0 | 2 January 2027 | [RAM loading and native VRAM installation in Stata](RELEASE_NOTES_2.48.0.20270102.md) · [validation and scope](VALIDATION_2.48.0.20270102.md) |
| 2.47.0 | 31 December 2026 | [Stata projections in RAM and VRAM, estimation and inference fixes, CPU and CUDA paths](RELEASE_NOTES_2.47.0.20261231.md) · [validation and scope](VALIDATION_2.47.0.20261231.md) |
| 2.43.0 | 17 December 2026 | [Monthly-panel runs, Stata settings outside the process environment and corrections](RELEASE_NOTES_2.43.0.20261217.md) · [validation and scope](VALIDATION_2.43.0.20261217.md) |
| 2.42.0 | 13 December 2026 | [Runtime settings, optimisation diagnostics and CUDA corrections](RELEASE_NOTES_2.42.0.20261213.md) · [validation and scope](VALIDATION_2.42.0.20261213.md) |
| 2.41.0 | 8 December 2026 | [Corrections, performance in reghdfe-comparable mode, new options and commands](RELEASE_NOTES_2.41.0.20261208.md) · [validation and scope](VALIDATION_2.41.0.20261208.md) |
| 2.35.1 | 25 November 2026 | [CUDA installer CPU target and plugin status](RELEASE_NOTES_2.35.1.20261125.md) · [validation and scope](VALIDATION_2.35.1.20261125.md) |
| 2.35.0 | 25 November 2026 | [Reduced-system options, slope solver and savefe cache](RELEASE_NOTES_2.35.0.20261125.md) · [validation and scope](VALIDATION_2.35.0.20261125.md) |
| 2.34.2 | 22 November 2026 | [CPU reduced-system prefetch, parallel fit post-processing and Stata sample bookkeeping](RELEASE_NOTES_2.34.2.20261122.md) · [validation and scope](VALIDATION_2.34.2.20261122.md) |
| 2.34.1 | 21 November 2026 | [Reduced-system route for Comparable fits on CPU, corrections to savefe, slopes and weighted projections, CUDA libraries on demand](RELEASE_NOTES_2.34.1.20261121.md); [validation and scope](VALIDATION_2.34.1.20261121.md) |
| 2.31.1 | 12 November 2026 | [Invariant AKM components and worker projection inference](RELEASE_NOTES_2.31.1.20261112.md); [validation and scope](VALIDATION_2.31.1.20261112.md) |
| 2.31.0 | 11 November 2026 | [Student-t on Windows, Stata residuals() from the fit, weighted Comparable retry on CPU](RELEASE_NOTES_2.31.0.20261111.md); [validation and scope](VALIDATION_2.31.0.20261111.md) |
| 2.30.1 | 20 October 2026 | [CUDA covariance correction, cooperative projection and GPU repair accounting](RELEASE_NOTES_2.30.1.20261020.md); [validation and scope](VALIDATION_2.30.1.20261020.md) |
| 2.30.0 | 20 October 2026 | [PR #15/#17 integration, CUDA precision and bounded CG recovery, preserved Fast policy, unified test core](RELEASE_NOTES_2.30.0.20261020.md); [validation and scope](VALIDATION_2.30.0.20261020.md) |
| 2.30.0 | 16 October 2026 (cut, pre-publication) | [Issue #14: macOS Stata/MP OpenMP isolation, e(version), categorical interactions with three or more components](RELEASE_NOTES_2.30.0.20261016.md); development report: [candidates/ISSUE_14_STATA_FIXES_20261016.md](candidates/ISSUE_14_STATA_FIXES_20261016.md) |
| 2.29.1 | 14 October 2026 | [DK IV covariance, first-stage aliases and complete-parameter validation](RELEASE_NOTES_2.29.1.20261014.md) |
| 2.29.0 | 14 October 2026 | [Cumulative 2.28.1 → 2.29.0: maximum-performance absorption, corrections, IV diagnostics](RELEASE_NOTES_2.29.0.20261014.md); development candidates of the PR #13 series: [candidates/](candidates/README.md) |
| 2.28.1 | 29 September 2026 | [Safe Polars formulas, faster label IDs and enforced Python frontend gates](RELEASE_NOTES_2.28.1.20260929.md) |
| 2.28.0 | 24 September 2026 | [Audited integration, correctness fixes and declared performance trade-offs](RELEASE_NOTES_2.28.0.20260924.md) |
| 2.26.2 | 3 September 2026 | [Certified 2.26 line: Windows Student-t, SMCL Viewer safety, and CUDA gate alignment](RELEASE_NOTES_2.26.2.20260903.md) |
| 2.26.1 | 2 September 2026 | [Unissued candidate, superseded by 2.26.2: Windows Student-t and SMCL Viewer fixes](RELEASE_NOTES_2.26.1.20260902.md) |
| 2.26.0 | 2 September 2026 | [Unissued candidate, superseded by 2.26.2: numerical certification, bounded Auto retry, grouped precision, and cache hardening](RELEASE_NOTES_2.26.0.20260902.md) |
| 2.25.1 | 27 August 2026 | [`group()` / `individual()` joint-LSMR correctness hotfix](RELEASE_NOTES_2.25.1.20260827.md) |
| 2.25.0 | 24 August 2026 | [`xfepout` rename and source/release hardening](RELEASE_NOTES_2.25.0.20260824.md) |
| 2.24.2 | 22 August 2026 | [Stata large-ID ingestion and Windows net-install runtime delivery](RELEASE_NOTES_2.24.2.20260822.md) |
| 2.24.1 | 16 August 2026 | [Direct maketables integration for Python results](RELEASE_NOTES_2.24.1.20260816.md) |
| 2.24.0 | 15 August 2026 | [Python formula interface and generic Windows runtime closure](RELEASE_NOTES_2.24.0.20260815.md) |
| 2.23.1 | 6 August 2026 | [Stata display and autonomous source-archive hotfix](RELEASE_NOTES_2.23.1.20260806.md) |
| 2.23.0 | 6 August 2026 | [Functional contracts and scientific precision repair](RELEASE_NOTES_2.23.0.20260806.md) |
| 2.22.1 | 30 July 2026 | [Weight validation, e(version) fix, GPU-certificate machinery](RELEASE_NOTES_2.22.1.20260730.md) |
| 2.22.0 | 28 July 2026 | [Fast-mode safeguard, GPU CG bail, manylinux floor (staged; superseded by 2.22.1)](RELEASE_NOTES_2.22.0.20260728.md) |
| 2.21.0 | 25 July 2026 | [Flexible HDFE Gelbach decomposition](RELEASE_NOTES_2.21.0.20260725.md) |
| 2.20.0 | 23 July 2026 | [Gelbach inference and release certification](RELEASE_NOTES_2.20.0.20260723.md) |
| 2.19.0 | 20 July 2026 | [Release notes](RELEASE_NOTES_2.19.0.20260720.md) |
| 2.18.2 | 15 July 2026 | [Release notes](RELEASE_NOTES_2.18.2.20260715.md) |
| 2.18.1 | 11 July 2026 | [Release notes](RELEASE_NOTES_2.18.1.20260711.md) |
| 2.18.0 | 11 July 2026 | [Release notes](RELEASE_NOTES_2.18.0.20260711.md) |
| 2.17.1 | 10 July 2026 | [Release notes](RELEASE_NOTES_2.17.1.20260710.md) |
| 2.17.0 | 10 July 2026 | [Release notes](RELEASE_NOTES_2.17.0.20260710.md) |
| 2.16.1 | 10 July 2026 | [Release notes](RELEASE_NOTES_2.16.1.20260710.md) |
| 2.16.0 | 10 July 2026 | [AKM optimization and release hardening](RELEASE_NOTES_2.16.0.20260710.md) |
