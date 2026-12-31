#pragma once

// Match the fixed-chunk mean's final reduction and division. An isolated
// runtime denominator prevents a single reciprocal from replacing the
// individual divisions under the frozen build's fast-math flags.
template <class Kahan>
__attribute__((noipa)) double raw_mean_finish(const long double* numerator,
                                              const long double* denominator,
                                              int chunks) {
    Kahan num_total;
    Kahan den_total;
    for (int chunk = 0; chunk < chunks; ++chunk) {
        num_total.add(numerator[chunk]);
        den_total.add(denominator[chunk]);
    }
    return static_cast<double>(num_total.sum / den_total.sum);
}
