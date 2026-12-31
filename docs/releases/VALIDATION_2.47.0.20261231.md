# Validation of xhdfe 2.47.0.20261231

31 December 2026 · [Release notes](RELEASE_NOTES_2.47.0.20261231.md)

## Local Linux evidence from 30 December

The comparison used local Linux builds of the public
[2.43.0.20261217](VALIDATION_2.43.0.20261217.md) sources (A) and the
2.47.0.20261230 development sources (B). Both used OpenMP, native CPU
instructions and SM90 for CUDA. GCC 11.5.0-11 built A and GCC 11.5.0-17
built B. The compiler difference limits attribution. The measurements
cover the cumulative changes since 2.43.0 and predate the 31 December
package and plugin revision. They describe these local binaries only.

The `core24s1` comparison used 24 models, including the 1% second-stage
AKM sample and a group/individual model with sum aggregation. Each fit
ran in a fresh process in `reghdfe-comparable` mode with 24 native threads
requested. Stata/MP used 16 licensed processors. Three pairs per model
ran in AB, BA, AB order. The clock covered estimation alone. Each sum
below uses the 24 model medians, in seconds. The C++ rows use the
Python 3.12 extension.

| Route | A (s) | B (s) | Change |
| --- | ---: | ---: | ---: |
| C++ CPU | 70.206 | 59.814 | −14.80% |
| C++ CUDA | 44.067 | 31.069 | −29.50% |
| Stata CPU | 85.669 | 34.645 | −59.56% |
| Stata CUDA | 55.098 | 33.288 | −39.58% |

B had a lower median in 75 of 96 combinations, an equal median in one
and a higher median in 20. On the difficult 10-million-row three-effect
design, the C++ CUDA median fell from 11.326 to 1.999 s and the Stata
CUDA median from 13.272 to 1.702 s. A used CUDA and completed MLSMR
on the host. B used nine reduced PCG iterations on CUDA without host
completion. The joint retry can build and apply the preconditioner on
the CPU while the GPU evaluates the operator. Device use alone does
not identify every phase. Both arms reported GPU use in all 213 CUDA
pairs across the initial and repeat series.

## Numerical checks

The comparison checked the sample, specification, convergence, backend
and inference. The limits were `1e-9 × max(1, |b_A|)` for coefficients,
`1e-8` times the product of reference standard errors for each covariance
entry and `1e-7` for relative standard errors.

**282 of 288 pairs passed the raw comparison.** Six failed on covariance
and standard errors, three per CPU interface on `synthetic-zigzag`.
The design has 10,002 observations, fixed-effect rank 10,000 and two
independent cycle contrasts. Full row rank leaves zero mathematical
residual degrees of freedom and exact RSS zero. The 4,999 cluster degrees
of freedom serve the finite-sample adjustment. Covariance and standard
errors are unidentified here. The six raw failures remain recorded.

The [exact two-effect oracle](../../tests/analytic_precision/exact_two_fe_cycle_oracle.py)
checked both slopes and the normalised constant in all 24 arms of the
12 zigzag pairs. The largest scaled coefficient error over 72 coefficients
was 2.502e-16. In the 43 combinations selected for repetition, 126 of
129 pairs passed the raw comparison. Three further Stata CPU pairs on
zigzag failed on covariance and standard errors and passed the structural
coefficient check. Across raw passes in both series, the maxima were
3.654e-12 for scaled coefficients, 3.667e-9 for scaled covariance and
1.782e-9 for relative standard errors.

Eight Fast CPU pairs agreed bit for bit. A separate Stata CPU comparison
with 2.46.0 gave identical samples, coefficients and full covariance
matrices in 72 pairs. Python retention checks on 7,072 observations
converged on both backends with maximum reconstruction error 1.78e-15.
The CUDA fit reported device use. The API does not identify the device
used for effect recovery.

## Costs and variability

Stata CUDA zigzag was slower in all six initial and repeat pairs. Its
median increased by 63 ms initially and 102 ms in the repeat. A used
one Gauss–Seidel iteration and B used ten reduced PCG iterations. Under
controlled load the median fell by 2.5 ms, with two slower pairs out of
four and a median paired ratio of 1.015. C++ CUDA zigzag was faster in
all three repeat pairs.

The load check covered 11 combinations with four pairs each. All 44
passed the numerical checks. Two Stata CPU group/individual pairs
exceeded the GPU occupancy limit and remain in the record. Stata CPU
`credit2` and `soccer` had median increases of 23 and 57.5 ms, with
three slower pairs each. Stata CUDA `workers` had three slower pairs
but a 21.5 ms lower median. The C++ CUDA losses on `directors` and
`synthetic-uniform-hard` in the repeat changed sign under lighter load.
These costs and the aggregate gains apply to the tested configurations.

The [Ready table](../../README.md#comparação-de-desempenho--ready) uses
a separate experimental 2.46.0 RAM4 b2 build. The Stata `rmsg` clock
measured the first fit of that specification after preparation. The
additional preparation times were 3.006 s in RAM and 5.114 s in VRAM,
once per block. A single fit also bears that initial cost. The four
regressors fall below the threshold for covariance by column.

## Distribution checks

The local results above do not establish the performance or numerical
behaviour of the portable binaries. The release checks require fresh
artefacts, the version and revision of each installed component, actual
OpenMP worker use and results from the distributed Linux CUDA plugins
on a device. The [OpenMP checklist](../../.github/RELEASE_OPENMP_CHECKLIST.md)
tracks the outstanding checks. The Stata installer supplies portable
CPU plugins. The resident SM90 library and optional native bindings
require separate provision. [Stata build instructions](../../stata/README.md)
