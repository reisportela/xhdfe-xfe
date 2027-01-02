# Validation of xhdfe 2.48.0.20270102

2 January 2027 · [Release notes](RELEASE_NOTES_2.48.0.20270102.md)

## Scope of the change

The [2.47.0 validation record](VALIDATION_2.47.0.20261231.md) documents the
earlier estimation and inference tests. The changes here concern the
Stata plugin path, the resident reader and the optional installation step.
The numerical core and the two tolerance modes are unchanged.

## Linux development checks

The development checks used Stata/MP 19.5, CPython 3.12 and an NVIDIA H100
NVL. They used a local copy of the public distribution layout, including
the default Unix PLUS prefix, with a portable CPU target and an SM90 CUDA
plugin. The tested development files preceded the version stamp.

A new installation and an upgrade from 2.47.0 both exercised RAM and the
resident installer. The installation preserved the ordinary plugins. An
attempt to install over existing helpers was refused. The ABI-2 reader
passed native capture, exact comparison and sample posting without ABI-1.
An altered input was rejected. Restoring the original value allowed reuse.
Separate checks covered the two bindings together, serial reading, parallel
reading and shifts in Stata's temporary program names.

The full Ready panel used 46,156,187 estimation observations. The first
fit of the comparison specification after four other resident models used
the prepared projection with zero new absorption iterations. Sample,
coefficients and covariance agreed across the four xhdfe routes. The GPU
fit used 16 readers for frame comparison and reported CUDA use.

| Operation | Python interface (s) | Native ABI-2 (s) |
| --- | ---: | ---: |
| Capture | 48.987 | 0.546 |
| Transfer | 0.370 | 0.409 |
| Absorption | 3.169 | 3.174 |
| Total preparation | 53.527 | 5.098 |
| Comparison fit | 51.721 | 1.320 |

Each column is a single development run. Both used the same Ready design
and SM90 library source. The timings describe the tested host and do not
establish a performance guarantee. Preparation is paid once per block.
The comparison clock excludes the four intervening fits.

## Distribution checks

The release workflow verifies the native builds, OpenMP, package metadata,
Stata installation files and source archives. The resident library and the
optional bindings are compiled separately on the target host. The site
supplies the matching sources and installer. Licensed Stata runtime checks
on Linux and the native platform checks have distinct scopes. The
[release checklist](../../.github/RELEASE_OPENMP_CHECKLIST.md) documents the
required checks.
