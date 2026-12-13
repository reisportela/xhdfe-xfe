# Validation of xhdfe 2.42.0.20261213

## Scope of the evidence

These checks cover the Linux implementation prepared for 2.42.0 on an
NVIDIA H100 with OpenMP. The numerical and timing studies below used the
reviewed implementation before the package version was changed. They compare
it with the frozen 2.41.0.20261208 release. Distribution builds have their
own checks for each operating system and architecture.

## Numerical checks

The synthetic comparison matched the case, method, precision mode, backend
and remaining options across Stata, the native Python binding and both R
interfaces (formula and matrix). In the default `reghdfe-comparable` mode
there were 354 matched combinations.

| Outcome | Combinations |
| --- | ---: |
| Accepted on all four interfaces, CPU | 133 |
| Accepted on all four interfaces, CUDA with confirmed GPU use | 97 |
| Expected refusal on all four interfaces | 98 |
| Explicit Schwarz accepted by Python and R, expected refusal in Stata | 26 |

The 230 accepted combinations agreed on observation counts and absorbed and
residual degrees of freedom. Relative to the Python binding, the maximum
coefficient difference divided by `max(1, abs(reference))` was below
4.62 × 10⁻¹⁵. The largest absolute difference in an element of the full
covariance matrix was below 8.73 × 10⁻¹⁵. These describe the results on
this set of cases. The [analytical tests](../../tests/analytic_precision/README.md)
define their own checks and keep refusals separate.

### Weighted projections and CUDA attribution

A three-effect synthetic design split an observation into two half-weight
copies, moving the sample from 2,000,000 to 2,000,001 rows. The comparison
used the finite-sample correction for each row count. All six CUDA cases
passed for analytic, probability and importance weights. The largest
diagonal-scaled covariance difference was below 8 × 10⁻¹¹.
See the [weighted boundary test](../../tests/analytic_precision/cuda_weighted_projection_boundary_contract.py).

The [CUDA handover test](../../tests/stata/cuda_tail_handover.do) distinguishes
a CPU continuation from CUDA-transformed data from a full restart on CPU.
The [Schur request test](../../tests/analytic_precision/slope_solver_request_contract.do)
covers unavailable libraries and missing symbols. The
[saturation test](../../tests/stata/saturated_statistics_contract.do) includes
a positive-variance design with 952 residual degrees of freedom.

### Installation checks on Linux

Seven fits used the same balanced analytical panel of 12,288 observations
and 384 groups. Stata ran on CPU, conventional CUDA and resident CUDA after
upload. Python and R each ran on CPU and CUDA. All fits retained the same
sample and 11,902 residual degrees of freedom. The two slopes were 1.25
and −0.5, the intercept was 2 and the covariance was the identity matrix
divided by `16 × 11902`. The six conventional fits matched these values
exactly. In the resident fit the maximum scaled differences were below
5.56 × 10⁻¹⁷ for coefficients and 1.62 × 10⁻¹⁶ for covariance.

## Performance and limits

The comparison used 609 planned pairs and 12 extra pairs on four H100
cases. All 621 pairs passed the numerical and functional checks. Coefficients
and the full covariance matrix were bitwise identical in 603 pairs. Six
pairs on a difficult graph were excluded from timing because the reference
device contribution was ambiguous.

The sum of per-case median times increased by 0.44% for Stata CPU, 2.05%
for Stata H100, 0.74% for C++ CPU and 0.30% for C++ H100. Each case used
three paired rounds, or six for the four H100 cases with additional rounds.
These aggregates include local slowdowns. In the 15 subsecond Stata H100
cases the mean overhead was 20.07 ms. One Stata CPU case took 118 ms longer
at the median (+10.41%). A C++ H100 reference control had a spread of
19.62%, above the 15% stability target. Treat the H100 differences with
that qualification.

The [README benchmark tables](../../README.md#benchmarks) retain their
original versions, dates and timing boundaries. The exploratory settings
study and the comparison above use separate protocols.
