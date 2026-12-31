#pragma once

#include "hdfe/deterministic_parallel.hpp"
#include <atomic>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>

namespace hdfe::detail {

inline bool certificate_pair_budget(int n, int groups1, int groups2, int columns, int chunks, int threads,
                                    std::size_t budget, std::size_t& partial_words) noexcept {
    if (n <= 0 || groups1 <= 0 || groups2 <= 0 || columns <= 0 || chunks <= 0 || chunks > n || threads <= 0) return false;
    const std::uint64_t groups = static_cast<std::uint64_t>(groups1) + groups2;
    if (groups > static_cast<std::uint64_t>(std::numeric_limits<int>::max())) return false;
    const std::uint64_t overhead = 3ULL * static_cast<std::uint64_t>(chunks);
    const std::uint64_t budget_words = budget / sizeof(double);
    if (budget_words <= overhead) return false;
    const std::uint64_t available = budget_words - overhead;
    // Include the two final matrices as well as the partial matrices.
    if (groups > available / static_cast<std::uint64_t>(columns) / (static_cast<std::uint64_t>(chunks) + 1)) return false;
    partial_words = static_cast<std::size_t>(groups * columns * chunks);
    return true;
}

XHDFE_EXACT_FP
inline bool certificate_pair_add_rows(int begin, int end, int groups1, int groups2, int columns,
                                      const int* ids1, const int* ids2, const double* const* column,
                                      double* sums1, double* sums2) {
    XHDFE_EXACT_FP_BODY
    for (int row = begin; row < end; ++row) {
        const int g1 = ids1[row], g2 = ids2[row];
        if (g1 < 0 || g1 >= groups1 || g2 < 0 || g2 >= groups2) return false;
#if defined(__GNUC__) || defined(__clang__)
        if (end - row > 16) {
            const int next = ids1[row + 16];
            if (next >= 0 && next < groups1)
                __builtin_prefetch(sums1 + static_cast<std::size_t>(next) * columns, 1, 1);
        }
#endif
        double* const out1 = sums1 + static_cast<std::size_t>(g1) * columns;
        double* const out2 = sums2 + static_cast<std::size_t>(g2) * columns;
        for (int c = 0; c < columns; ++c) {
            const double value = column[c][row];
            out1[c] = target_mul_add(1.0, value, out1[c]);
            out2[c] = target_mul_add(1.0, value, out2[c]);
        }
    }
    return true;
}

// Two unordered, unit-weight effects with identical deterministic chunks.
// The inputs are the realized residuals; each effect has the old arithmetic
// tree and the old chunk-order combination, with no cross-effect reduction.
inline const char* certificate_pair_level_sums(int n, int groups1, int groups2, const int* ids1, const int* ids2,
                                             const double* const* column, int columns, int chunks, int threads,
                                             std::size_t budget, double* sums1, double* sums2, double* operator_sums,
                                             std::size_t& scratch_bytes) {
    std::size_t words = 0;
    if (!ids1 || !ids2 || !column || !sums1 || !sums2 || !operator_sums ||
        !certificate_pair_budget(n, groups1, groups2, columns, chunks, threads, budget, words)) return "shape_or_budget";
    for (int c = 0; c < columns; ++c) if (!column[c]) return "shape_or_budget";
    scratch_bytes = words * sizeof(double);
    const std::size_t block1 = static_cast<std::size_t>(groups1) * columns;
    const std::size_t block2 = static_cast<std::size_t>(groups2) * columns;
    const std::size_t block = block1 + block2;
    std::unique_ptr<double[]> partial;
    try { partial.reset(new double[words]); } catch (const std::bad_alloc&) { return "allocation"; }
    std::atomic<bool> invalid{false};
    int observed = 1;
#if defined(HDFE_USE_OPENMP) || defined(_OPENMP)
#pragma omp parallel num_threads(threads) if(threads > 1)
#endif
    {
#if defined(HDFE_USE_OPENMP) || defined(_OPENMP)
#pragma omp single
        observed = omp_get_num_threads();
#pragma omp for schedule(dynamic, 1)
#endif
        for (int chunk = 0; chunk < chunks; ++chunk) {
            double* const mine = partial.get() + static_cast<std::size_t>(chunk) * block;
            std::fill(mine, mine + block, 0.0);
            const int begin = deterministic_parallel_chunk_begin(n, chunk, chunks);
            const int end = deterministic_parallel_chunk_end(n, chunk, chunks);
            if (!certificate_pair_add_rows(begin, end, groups1, groups2, columns, ids1, ids2, column, mine, mine + block1))
                invalid.store(true, std::memory_order_relaxed);
            operator_sums[chunk] = certificate_weight_squares(begin, end, nullptr);
        }
    }
    if (observed != threads || invalid.load()) return "team_or_codes";
    const int groups = groups1 + groups2;
#if defined(HDFE_USE_OPENMP) || defined(_OPENMP)
#pragma omp parallel num_threads(threads) if(threads > 1)
#endif
    {
#if defined(HDFE_USE_OPENMP) || defined(_OPENMP)
#pragma omp single
        observed = omp_get_num_threads();
#pragma omp for schedule(static)
#endif
        for (int group = 0; group < groups; ++group) {
            const std::size_t offset = static_cast<std::size_t>(group) * columns;
            double* const total = group < groups1 ? sums1 + offset : sums2 + (offset - block1);
            std::copy(partial.get() + offset, partial.get() + offset + columns, total);
            for (int chunk = 1; chunk < chunks; ++chunk)
                certificate_add_totals(partial.get() + static_cast<std::size_t>(chunk) * block + offset, columns, total);
        }
    }
    return observed == threads ? "none" : "team_or_codes";
}

}  // namespace hdfe::detail
