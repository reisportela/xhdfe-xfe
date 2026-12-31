#ifndef HDFE_LOCAL_CERTIFICATE_TRIPLE_HPP
#define HDFE_LOCAL_CERTIFICATE_TRIPLE_HPP

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>
#include <xmmintrin.h>
#include <omp.h>
#include "hdfe/deterministic_parallel.hpp"

namespace hdfe::detail {

constexpr int kTripleColumns = 11;

struct TripleCertificatePlan {
    std::size_t block = 0, scratch_bytes = 0, output_bytes = 0, reserved_bytes = 0;
    int wave = 0;
};

inline TripleCertificatePlan certificate_triple_budget(int n, int groups0, int groups1, int groups2,
                                                        int columns, int chunks0, int chunks, int threads, std::size_t budget) {
    if (n <= 0 || groups0 <= 0 || groups1 <= 0 || groups2 <= 0 || columns != kTripleColumns ||
        chunks0 <= 0 || chunks0 > n || chunks <= 0 || chunks > n || threads <= 1) return {};
    const std::uint64_t group_pair = static_cast<std::uint64_t>(groups1) + groups2;
    const std::uint64_t groups = group_pair + groups0;
    const std::uint64_t block_bytes = group_pair * columns * sizeof(double);
    const std::uint64_t output_bytes = groups * columns * sizeof(double);
    // Both output operators, the current operator and chunk bookkeeping fit
    // alongside the three matrices and one wave. Include container slack.
    const std::uint64_t bookkeeping = 4096ULL + 32ULL * (static_cast<std::uint64_t>(chunks0) + 2ULL * chunks + threads);
    if (output_bytes > budget || bookkeeping > budget - output_bytes || block_bytes == 0) return {};
    const std::uint64_t capacity = (budget - output_bytes - bookkeeping) / block_bytes;
    const int wave = static_cast<int>(std::min<std::uint64_t>({24, static_cast<std::uint64_t>(chunks), capacity}));
    if (wave <= 0 || group_pair > static_cast<std::uint64_t>(std::numeric_limits<int>::max())) return {};
    const std::uint64_t scratch = block_bytes * wave;
    return {static_cast<std::size_t>(block_bytes / sizeof(double)), static_cast<std::size_t>(scratch),
            static_cast<std::size_t>(output_bytes), static_cast<std::size_t>(output_bytes + scratch + bookkeeping), wave};
}

struct TripleCertificateReport {
    const char* reason = "shape_or_budget";
    TripleCertificatePlan plan;
    int team = 0, ptr_workers = 0, scatter_workers = 0, reduce_workers = 0, repair_workers = 0, operator_workers = 0;
    long long complete_groups = 0, boundary_groups = 0, boundary_rows = 0;
};

inline int triple_group_at(const int* ptr, int groups, int row) {
    return static_cast<int>(std::upper_bound(ptr, ptr + static_cast<std::size_t>(groups) + 1U, row) - ptr) - 1;
}

inline void triple_boundary_groups(int n, const int* ptr, int groups, int chunks0, int chunks, std::vector<int>& repair) {
    for (int count : {chunks0, chunks}) {
        for (int c = 1; c < count; ++c) {
            const int cut = deterministic_parallel_chunk_begin(n, c, count);
            const int group = triple_group_at(ptr, groups, cut);
            if (ptr[group] < cut && cut < ptr[group + 1]) repair.push_back(group);
        }
    }
    std::sort(repair.begin(), repair.end());
    repair.erase(std::unique(repair.begin(), repair.end()), repair.end());
}

XHDFE_EXACT_FP inline bool certificate_triple_chunk(int begin, int end, int groups0, int groups1, int groups2,
    const int* ptr, const int* ids1, const int* ids2, const std::vector<int>& repair, const double* const* column,
    double* sums0, double* partial1, double* partial2, int& owned) {
    XHDFE_EXACT_FP_BODY
    int group = triple_group_at(ptr, groups0, begin), complete = 0;
    auto skipped = std::lower_bound(repair.begin(), repair.end(), group);
    for (int row = begin; row < end; ++group) {
        const int stop = std::min(end, ptr[group + 1]);
        const bool exceptional = skipped != repair.end() && *skipped == group;
        if (exceptional) ++skipped;
        double* out0 = nullptr;
        if (!exceptional && ptr[group] >= begin && ptr[group + 1] <= end) {
            out0 = sums0 + static_cast<std::size_t>(group) * kTripleColumns;
            std::fill(out0, out0 + kTripleColumns, 0.0);
            ++complete;
        }
        for (; row < stop; ++row) {
            const int g1 = ids1[row], g2 = ids2[row];
            if (g1 < 0 || g1 >= groups1 || g2 < 0 || g2 >= groups2) return false;
#if defined(__GNUC__) || defined(__clang__)
            if (end - row > 16) {
                const int next = ids1[row + 16];
                if (next >= 0 && next < groups1)
                    __builtin_prefetch(partial1 + static_cast<std::size_t>(next) * kTripleColumns, 1, 1);
            }
#endif
            double* out1 = partial1 + static_cast<std::size_t>(g1) * kTripleColumns;
            double* out2 = partial2 + static_cast<std::size_t>(g2) * kTripleColumns;
            for (int c = 0; c < kTripleColumns; ++c) {
                const double value = column[c][row];
                if (out0) out0[c] = target_mul_add(1.0, value, out0[c]);
                out1[c] = target_mul_add(1.0, value, out1[c]);
                out2[c] = target_mul_add(1.0, value, out2[c]);
            }
        }
    }
    owned = complete;
    return true;
}

// The worker is exceptional if either partition cuts it. Reproduce the
// original contiguous-group computation, including its own (not the 48)
// deterministic boundaries and first-copy/remaining-add association.
inline void certificate_triple_repair(int n, int group, const int* ptr, const double* const* column,
                                      int chunks0, double* sums0) {
    double* total = sums0 + static_cast<std::size_t>(group) * kTripleColumns;
    int position = ptr[group];
    const int last = ptr[group + 1], base = n / chunks0, extra = n % chunks0;
    const int long_rows = extra * (base + 1);
    int chunk = position < long_rows ? position / (base + 1) : extra + (position - long_rows) / std::max(1, base);
    bool first = true;
    std::fill(total, total + kTripleColumns, 0.0);
    while (position < last) {
        const int stop = std::min(last, deterministic_parallel_chunk_end(n, chunk, chunks0));
        if (first) {
            certificate_add_rows(position, stop, kTripleColumns, nullptr, column, nullptr, total);
            first = false;
        } else {
            double local[kTripleColumns] = {};
            certificate_add_rows(position, stop, kTripleColumns, nullptr, column, nullptr, local);
            certificate_add_totals(local, kTripleColumns, total);
        }
        position = stop;
        ++chunk;
    }
}

inline int triple_workers(const std::vector<unsigned char>& flags) {
    return static_cast<int>(std::count(flags.begin(), flags.end(), static_cast<unsigned char>(1)));
}

inline TripleCertificateReport certificate_triple_level_sums(int n, int groups0, int groups1, int groups2,
    const int* ptr, const int* ids1, const int* ids2, const double* const* column, int columns, int chunks0, int chunks,
    int threads, std::size_t budget, double* sums0, double* sums1, double* sums2, double* operator0, double* operator12, bool trace) {
    TripleCertificateReport report;
    report.plan = certificate_triple_budget(n, groups0, groups1, groups2, columns, chunks0, chunks, threads, budget);
    if (!report.plan.wave || !ptr || !ids1 || !ids2 || !column || !sums0 || !sums1 || !sums2 || !operator0 || !operator12 ||
        ptr[0] != 0 || ptr[groups0] != n || omp_in_parallel()) return report;
    for (int c = 0; c < columns; ++c) if (!column[c]) return report;
    try {
        const auto plan = report.plan;
        const int pair_groups = groups1 + groups2;
        const std::size_t block1 = static_cast<std::size_t>(groups1) * columns;
        std::unique_ptr<double[]> partial(new double[plan.scratch_bytes / sizeof(double)]);
        std::vector<int> repair;
        repair.reserve(static_cast<std::size_t>(chunks0) + chunks);
        std::vector<int> owned(chunks, 0);
        std::vector<unsigned char> ptr_active(threads, 0), scatter_active(threads, 0), reduce_active(threads, 0),
            repair_active(threads, 0), operator_active(threads, 0);
        std::atomic<bool> invalid{false};
        const unsigned controls = _mm_getcsr() & ~0x3fu;
        int observed = 0;
        bool team_ok = false, ptr_ok = false;
#pragma omp parallel num_threads(threads)
        {
            const int slot = omp_get_thread_num();
#pragma omp single
            observed = omp_get_num_threads();
            if (observed != threads || (_mm_getcsr() & ~0x3fu) != controls) invalid.store(true, std::memory_order_relaxed);
#pragma omp barrier
#pragma omp single
            team_ok = !invalid.load(std::memory_order_relaxed);
            if (team_ok) {
#pragma omp for schedule(static)
                for (int group = 0; group < groups0; ++group) {
                    if (trace && !ptr_active[slot]) ptr_active[slot] = 1;
                    if (ptr[group] < 0 || ptr[group + 1] > n || ptr[group] >= ptr[group + 1]) invalid.store(true, std::memory_order_relaxed);
                }
#pragma omp single
                {
                    ptr_ok = !invalid.load(std::memory_order_relaxed);
                    if (ptr_ok) triple_boundary_groups(n, ptr, groups0, chunks0, chunks, repair);
                }
                if (ptr_ok) {
                    for (int wave_start = 0; wave_start < chunks;) {
                        const int count = std::min(plan.wave, chunks - wave_start);
#pragma omp for schedule(dynamic, 1)
                        for (int local = 0; local < count; ++local) {
                            if (trace) scatter_active[slot] = 1;
                            const int chunk = wave_start + local;
                            double* mine = partial.get() + static_cast<std::size_t>(local) * plan.block;
                            std::fill(mine, mine + plan.block, 0.0);
                            const int begin = deterministic_parallel_chunk_begin(n, chunk, chunks);
                            const int end = deterministic_parallel_chunk_end(n, chunk, chunks);
                            if (!certificate_triple_chunk(begin, end, groups0, groups1, groups2, ptr, ids1, ids2, repair,
                                                          column, sums0, mine, mine + block1, owned[chunk]))
                                invalid.store(true, std::memory_order_relaxed);
                            operator12[chunk] = certificate_weight_squares(begin, end, nullptr);
                        }
#pragma omp for schedule(static)
                        for (int group = 0; group < pair_groups; ++group) {
                            if (trace && !reduce_active[slot]) reduce_active[slot] = 1;
                            const std::size_t offset = static_cast<std::size_t>(group) * columns;
                            double* total = group < groups1 ? sums1 + offset : sums2 + (offset - block1);
                            int local = 0;
                            if (wave_start == 0) {
                                std::copy(partial.get() + offset, partial.get() + offset + columns, total);
                                local = 1;
                            }
                            for (; local < count; ++local)
                                certificate_add_totals(partial.get() + static_cast<std::size_t>(local) * plan.block + offset, columns, total);
                        }
                        wave_start += count;
                    }
#pragma omp for schedule(static)
                    for (int i = 0; i < static_cast<int>(repair.size()); ++i) {
                        if (trace) repair_active[slot] = 1;
                        certificate_triple_repair(n, repair[i], ptr, column, chunks0, sums0);
                    }
#pragma omp for schedule(static)
                    for (int c = 0; c < chunks0; ++c) {
                        if (trace) operator_active[slot] = 1;
                        operator0[c] = certificate_weight_squares(deterministic_parallel_chunk_begin(n, c, chunks0),
                                                                  deterministic_parallel_chunk_end(n, c, chunks0), nullptr);
                    }
                }
            }
        }
        report.team = observed;
        report.ptr_workers = triple_workers(ptr_active); report.scatter_workers = triple_workers(scatter_active);
        report.reduce_workers = triple_workers(reduce_active); report.repair_workers = triple_workers(repair_active);
        report.operator_workers = triple_workers(operator_active);
        report.boundary_groups = static_cast<long long>(repair.size());
        for (int g : repair) report.boundary_rows += ptr[g + 1] - ptr[g];
        for (int count : owned) report.complete_groups += count;
        report.reason = !invalid.load(std::memory_order_relaxed) && observed == threads &&
            report.complete_groups + report.boundary_groups == groups0 ? "none" : "team_or_codes";
    } catch (const std::bad_alloc&) {
        report.reason = "allocation";
    }
    return report;
}

} // namespace hdfe::detail

#endif
