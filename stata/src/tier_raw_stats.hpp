#ifndef HDFE_LOCAL_TIER_RAW_STATS_HPP
#define HDFE_LOCAL_TIER_RAW_STATS_HPP

#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include <Eigen/Core>
#include "hdfe/deterministic_parallel.hpp"
#include "hdfe/ieee_bits.hpp"

namespace hdfe::detail {

constexpr int kRawSlopes = 10;
constexpr int kRawColumns = 11;
constexpr int kRawChunks = 48;

struct TierRawStats {
    std::array<double, kRawColumns> mean{}, norm{}, sum{};
    const double* y = nullptr;
    const double* x = nullptr;
    int rows = 0;
    double serial_y_mean = 0;
    bool ready = false, norms_used = false, sums_used = false, accepted = false, audit = false;

    bool matches(const double* yy, const double* xx, Eigen::Index n, Eigen::Index p) const noexcept {
        return ready && yy == y && xx == x && rows == n && p == kRawSlopes &&
               deterministic_parallel_chunk_count(n) == kRawChunks;
    }
    void start_attempt() noexcept { norms_used = sums_used = accepted = false; }
};

inline bool raw_same_word(double a, double b) noexcept {
    std::uint64_t left, right;
    std::memcpy(&left, &a, sizeof(left));
    std::memcpy(&right, &b, sizeof(right));
    return left == right && (left & UINT64_C(0x7ff0000000000000)) != UINT64_C(0x7ff0000000000000);
}

// Match the two independent double reductions of fe_absorption.cpp. Each
// function has the original dynamic bound and expression under the build flags.
__attribute__((noipa)) inline double raw_squares(const double* data, Eigen::Index begin, Eigen::Index end) {
    double local = 0.0;
    for (Eigen::Index i = begin; i < end; ++i) {
        const double value = data[i];
        local += value * value;
    }
    return local;
}

__attribute__((noipa)) inline double raw_sum(const double* data, int begin, int end) {
    double local = 0.0;
    for (int i = begin; i < end; ++i) local += data[i];
    return local;
}

__attribute__((noipa)) inline double raw_reduce(const double* values, int count) {
    double total = 0.0;
    for (int i = 0; i < count; ++i) total += values[i];
    return total;
}

template <class Kahan>
bool raw_validated_mean(const double* values, int begin, int end, Kahan& accumulator) {
    bool valid = true;
    for (int i = begin; i < end; ++i) {
        if (ieee_finite(values[i])) accumulator.add(static_cast<long double>(values[i]));
        else valid = false;
    }
    return valid;
}

template <class Kahan>
double raw_centered_tss(const double* values, int n, double mean) {
    Kahan sum;
    for (int i = 0; i < n; ++i) {
        const long double diff = static_cast<long double>(values[i] - mean);
        sum.add(diff * diff);
    }
    return static_cast<double>(sum.sum);
}

}  // namespace hdfe::detail

#endif
