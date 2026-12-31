#ifndef HDFE_MOMENT_KERNELS_HPP
#define HDFE_MOMENT_KERNELS_HPP

#include "hdfe/deterministic_parallel.hpp"

// The sums of products behind the normal equations and the clustered variance, two sums to a vector.
//
// Every sum is accumulated in row order, with one rounding for the product and one for the sum, as the loops these
// kernels stand for do: without weights they return the bits of those loops, which are kept (XHDFE_FUSED_PASSES=0, more
// columns than kColumns) and compared with them by tests/fused_passes_contract.py. A product with a weight is always
// (w x_j) x_k here, while the compiler chooses the order in the loops: those bits differ. Only for Apple arm64, where
// this was checked: a compiler that fuses the products gives the loops other bits.
#if defined(__APPLE__) && defined(__aarch64__) && defined(XHDFE_FP_CONTRACT_OFF)
#define HDFE_MOMENT_KERNELS 1
#include <arm_neon.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <type_traits>

namespace hdfe::detail::moments {

constexpr int kColumns = 16;  // columns a kernel takes
constexpr int kRows = 256;    // rows of a tile, copied by rows so that a row's columns are neighbours

// Sums over rows, with weights when there are any: x'x (its lower triangle; the rest is not meaningful), x'y, x and the
// weights themselves.
struct Sums {
    alignas(16) double xx[kColumns][kColumns] = {};
    alignas(16) double xy[kColumns] = {};
    alignas(16) double x[kColumns] = {};
    double w = 0.0;
};

// Rows j and j + 1 of the triangle, whose first 2 K columns hold them: the products of the columns of t with columns
// j and j + 1 of m, which is t itself, or t times the weights.
template <int K>
inline void pair_rows(const double* t, const double* m, int width, int rows, int j, double* first, double* second) {
    XHDFE_EXACT_FP_BODY
    float64x2_t a[K], b[K];
    for (int k = 0; k < K; ++k) {
        a[k] = vld1q_f64(first + 2 * k);
        b[k] = vld1q_f64(second + 2 * k);
    }
    for (int r = 0; r < rows; ++r, t += width, m += width) {
        const float64x2_t by = vld1q_f64(m + j);
        for (int k = 0; k < K; ++k) {
            const float64x2_t x = vld1q_f64(t + 2 * k);
            a[k] = vaddq_f64(a[k], vmulq_laneq_f64(x, by, 0));
            b[k] = vaddq_f64(b[k], vmulq_laneq_f64(x, by, 1));
        }
    }
    for (int k = 0; k < K; ++k) {
        vst1q_f64(first + 2 * k, a[k]);
        vst1q_f64(second + 2 * k, b[k]);
    }
}

// The sums of the columns and, with y, of their products with it.
template <int K>
inline void edge_rows(const double* t, const double* y, int width, int rows, double* sum, double* product) {
    XHDFE_EXACT_FP_BODY
    float64x2_t s[K], c[K];
    for (int k = 0; k < K; ++k) {
        s[k] = vld1q_f64(sum + 2 * k);
        c[k] = vld1q_f64(product + 2 * k);
    }
    if (y == nullptr) {
        for (int r = 0; r < rows; ++r, t += width) {
            for (int k = 0; k < K; ++k) s[k] = vaddq_f64(s[k], vld1q_f64(t + 2 * k));
        }
    } else {
        for (int r = 0; r < rows; ++r, t += width) {
            const float64x2_t m = vdupq_n_f64(y[r]);
            for (int k = 0; k < K; ++k) {
                const float64x2_t x = vld1q_f64(t + 2 * k);
                s[k] = vaddq_f64(s[k], x);
                c[k] = vaddq_f64(c[k], vmulq_f64(x, m));
            }
        }
    }
    for (int k = 0; k < K; ++k) {
        vst1q_f64(sum + 2 * k, s[k]);
        vst1q_f64(product + 2 * k, c[k]);
    }
}

// K known at compile time, for K = 1, ..., kColumns / 2.
template <class Call>
inline void with_pairs(int pairs, const Call& call) {
    switch (pairs) {
        case 1: call(std::integral_constant<int, 1>{}); break;
        case 2: call(std::integral_constant<int, 2>{}); break;
        case 3: call(std::integral_constant<int, 3>{}); break;
        case 4: call(std::integral_constant<int, 4>{}); break;
        case 5: call(std::integral_constant<int, 5>{}); break;
        case 6: call(std::integral_constant<int, 6>{}); break;
        case 7: call(std::integral_constant<int, 7>{}); break;
        default: call(std::integral_constant<int, 8>{}); break;
    }
}

// Adds `rows` rows of `width` neighbouring columns (an even number, at most kColumns); m is t, or t times the weights.
inline void add_tile(const double* t, const double* m, const double* y, int width, int rows, Sums& sums) {
    if (width == 0) return;  // no column: the constant's sums are not taken here
    for (int j = 0; j < width; j += 2) {
        with_pairs(j / 2 + 1, [&](auto k) { pair_rows<decltype(k)::value>(t, m, width, rows, j, sums.xx[j], sums.xx[j + 1]); });
    }
    with_pairs(width / 2, [&](auto k) { edge_rows<decltype(k)::value>(m, y, width, rows, sums.x, sums.xy); });
}

// The rows of t times their weights, whose sum goes to `total`.
inline void weigh_tile(const double* t, const double* weights, int width, int rows, double* out, double& total) {
    XHDFE_EXACT_FP_BODY
    double sum = total;
    for (int r = 0; r < rows; ++r) {
        const float64x2_t w = vdupq_n_f64(weights[r]);
        for (int j = 0; j < width; j += 2) vst1q_f64(out + r * width + j, vmulq_f64(w, vld1q_f64(t + r * width + j)));
        sum += weights[r];
    }
    total = sum;
}

// Adds rows [begin, end) of p columns.
template <class Index>
inline void add_columns(const double* const* column, const double* y, int p, Index begin, Index end, Sums& sums,
                        const double* weights = nullptr) {
    alignas(16) double t[kRows * kColumns], weighted[kRows * kColumns];
    const int width = (p + 1) & ~1;
    if (width > p) {
        for (int r = 0; r < kRows; ++r) t[r * width + p] = 0.0;
    }
    for (Index row = begin; row < end; row += kRows) {
        const int rows = static_cast<int>(std::min<Index>(kRows, end - row));
        for (int j = 0; j + 1 < p; j += 2) {
            const double* const a = column[j] + row;
            const double* const b = column[j + 1] + row;
            double* out = t + j;
            for (int r = 0; r < rows; ++r, out += width) {
                out[0] = a[r];
                out[1] = b[r];
            }
        }
        if (width > p) {
            const double* const a = column[p - 1] + row;
            for (int r = 0; r < rows; ++r) t[r * width + p - 1] = a[r];
        }
        if (weights) weigh_tile(t, weights + row, width, rows, weighted, sums.w);
        add_tile(t, weights ? weighted : t, y ? y + row : nullptr, width, rows, sums);
    }
}

// Adds the rows of a table that keeps its p columns side by side.
inline void add_table(const double* table, const double* y, int p, long long rows, Sums& sums) {
    if (p % 2 == 0) {
        for (long long row = 0; row < rows; row += kRows) {
            const double* const t = table + row * p;
            add_tile(t, t, y ? y + row : nullptr, p, static_cast<int>(std::min<long long>(kRows, rows - row)), sums);
        }
        return;
    }
    alignas(16) double t[kRows * kColumns];
    const int width = p + 1;
    for (long long row = 0; row < rows; row += kRows) {
        const int some = static_cast<int>(std::min<long long>(kRows, rows - row));
        for (int r = 0; r < some; ++r) {
            std::copy(table + (row + r) * p, table + (row + r + 1) * p, t + r * width);
            t[r * width + p] = 0.0;
        }
        add_tile(t, t, y ? y + row : nullptr, width, some, sums);
    }
}

// The scores of one cluster, rows [start, end): sum of x_j u for each of p columns, and the sum of u.
using RunSums = void (*)(const double* const* column, const double* u, int p, int start, int end, double* score, double& total);

template <int K>
inline void run_sums(const double* const* column, const double* u, int p, int start, int end, double* score, double& total) {
    XHDFE_EXACT_FP_BODY
    float64x2_t s[K];
    for (int k = 0; k < K; ++k) s[k] = vdupq_n_f64(0.0);
    double sum = 0.0;
    for (int i = start; i < end; ++i) {
        const float64x2_t m = vdupq_n_f64(u[i]);
        for (int k = 0; k < K; ++k) {
            const float64x2_t x = vld1q_lane_f64(column[2 * k + 1] + i, vld1q_dup_f64(column[2 * k] + i), 1);
            s[k] = vaddq_f64(s[k], vmulq_f64(x, m));
        }
        sum += u[i];
    }
    for (int k = 0; k < p / 2; ++k) vst1q_f64(score + 2 * k, s[k]);
    if (p % 2) score[p - 1] = vgetq_lane_f64(s[K - 1], 0);
    total = sum;
}

// The same with weights: x_j already carries the root of the weight, u meets it here, and the sum of u meets it twice.
// False when a product of u and a root is zero, subnormal or not finite: the caller then has the run summed by the loop,
// which knows whether to say so.
using WeightedRunSums = bool (*)(const double* const* column, const double* u, const double* root, int p, int start, int end,
                                 double* score, double& total);

template <int K>
inline bool weighted_run_sums(const double* const* column, const double* u, const double* root, int p, int start, int end,
                              double* score, double& total) {
    XHDFE_EXACT_FP_BODY
    float64x2_t s[K];
    for (int k = 0; k < K; ++k) s[k] = vdupq_n_f64(0.0);
    double sum = 0.0;
    bool plain = true;
    for (int i = start; i < end; ++i) {
        const double scaled = u[i] * root[i];
        const double size = std::fabs(scaled);
        plain = plain && size >= std::numeric_limits<double>::min() && size <= std::numeric_limits<double>::max();
        const float64x2_t m = vdupq_n_f64(scaled);
        for (int k = 0; k < K; ++k) {
            const float64x2_t x = vld1q_lane_f64(column[2 * k + 1] + i, vld1q_dup_f64(column[2 * k] + i), 1);
            s[k] = vaddq_f64(s[k], vmulq_f64(x, m));
        }
        sum += scaled * root[i];
    }
    for (int k = 0; k < p / 2; ++k) vst1q_f64(score + 2 * k, s[k]);
    if (p % 2) score[p - 1] = vgetq_lane_f64(s[K - 1], 0);
    total = sum;
    return plain;
}

// The sum of squares of a table, in order.
inline double sum_of_squares(const double* values, long long count) {
    XHDFE_EXACT_FP_BODY
    double total = 0.0;
    for (long long i = 0; i < count; ++i) total += values[i] * values[i];
    return total;
}

// `column` holds kColumns pointers; for an odd p the entry after the last column repeats it.
inline RunSums run_sums_of(int p) {
    RunSums chosen = nullptr;
    with_pairs((p + 1) / 2, [&](auto k) { chosen = &run_sums<decltype(k)::value>; });
    return chosen;
}

inline WeightedRunSums weighted_run_sums_of(int p) {
    WeightedRunSums chosen = nullptr;
    with_pairs((p + 1) / 2, [&](auto k) { chosen = &weighted_run_sums<decltype(k)::value>; });
    return chosen;
}

}  // namespace hdfe::detail::moments
#else
#define HDFE_MOMENT_KERNELS 0
#endif

#endif
