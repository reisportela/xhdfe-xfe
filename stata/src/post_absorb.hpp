#ifndef HDFE_LOCAL_POST_ABSORB_HPP
#define HDFE_LOCAL_POST_ABSORB_HPP

#if defined(XHDFE_POST_ABSORB) && defined(XHDFE_PERIODIC_PREP) && defined(XHDFE_PAIRED_TILES) && \
    defined(XHDFE_TIER_FUSED_GRAM) && defined(XHDFE_TIER_RAW_STATS) && defined(XHDFE_TIER_PRECODE) && \
    defined(XHDFE_SOLVE_CERT) && defined(HDFE_USE_OPENMP) && defined(_WIN64) && defined(__x86_64__) && \
    defined(__GNUC__) && !defined(__clang__) && __GNUC__ == 13 && __GNUC_MINOR__ == 2
#define HDFE_POST_ABSORB_ENABLED 1
#include "certificate_triple.hpp"
#include "hdfe/ieee_bits.hpp"
#include <Eigen/Core>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace hdfe::detail {

constexpr int kPostAbsorbChunks = 48;
constexpr std::size_t kPostAbsorbBudget = 256ULL * 1024ULL * 1024ULL;

inline bool post_absorb_switch(const char* name) noexcept {
    const char* value = std::getenv(name);
    return value && std::strcmp(value, "1") == 0;
}
inline bool post_absorb_enabled() noexcept { return !post_absorb_switch("XHDFE_POST_ABSORB_DISABLE"); }
inline bool post_absorb_audit() noexcept { return post_absorb_switch("XHDFE_POST_ABSORB_AUDIT"); }
inline unsigned post_absorb_controls() noexcept { return _mm_getcsr() & ~0x3fu; }
inline bool post_absorb_nearest(unsigned controls) noexcept { return (controls & 0x7f80u) == 0x1f80u; }

inline int post_absorb_scatter_chunks(int n, int groups) noexcept {
    if (n <= 0 || groups <= 0) return 0;
    const std::size_t bytes = static_cast<std::size_t>(groups) * kTripleColumns * sizeof(double);
    const std::size_t cap = std::max<std::size_t>(1, kPostAbsorbBudget / bytes);
    return std::max(1, std::min(n, static_cast<int>(std::min<std::size_t>(deterministic_chunk_target(), cap))));
}

// The original Eigen pass sums nonnegative squares in binary64, over at most
// INT_MAX terms. In the admitted normal range the round-to-nearest error
// of either association (including underflow of tiny terms) is far below the
// factor of sixteen. A positive partial is a lower bound before rounding.
// Only clear retention is allowed; every other decision uses the original
// Eigen norms and the centred/omission tests.
XHDFE_EXACT_FP inline bool post_absorb_clear_retention(double raw, double partial, double tolerance) noexcept {
    XHDFE_EXACT_FP_BODY
    constexpr double low = 0x1p-200, high = 0x1p200;
    return ieee_finite(raw) && ieee_finite(partial) && ieee_finite(tolerance) &&
        raw >= low && raw <= high && partial >= low && partial <= high &&
        tolerance > 0.0 && tolerance < 1.0 && partial > (16.0 * tolerance) * raw;
}

struct PostAbsorbChunk {
    double* firm = nullptr;
    double* year = nullptr;
    int owned = 0;
    bool valid = false;
};

struct PostAbsorbCertificate {
    using Matrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    Matrix sums[3];
    std::unique_ptr<double[]> partial;
    std::vector<int> repair;
    std::vector<double> operator0, operator12;
    std::array<int, kPostAbsorbChunks> owned{};
    std::array<unsigned char, kPostAbsorbChunks> valid{}, scatter_slots{}, reduce_slots{}, repair_slots{}, operator_slots{};
    const int* ids[3] = {};
    const double* residual_y = nullptr;
    const double* residual_x = nullptr;
    TripleCertificatePlan plan;
    int n = 0, q = 0, groups[3] = {}, chunks0 = 0, threads = 0;
    long long complete_groups = 0, boundary_rows = 0;
    unsigned controls = 0;
    bool ready = false, trace = false;
    const char* reason = "scope";

    void discard(const char* why) noexcept {
        partial.reset();
        for (auto& matrix : sums) matrix.resize(0, 0);
        std::vector<int>().swap(repair);
        std::vector<double>().swap(operator0);
        std::vector<double>().swap(operator12);
        ready = false;
        reason = why;
    }

    bool prepare(int rows, int width, const int* levels, const int* const* codes, const int* ptr,
                 const double* y, const double* x, int team, unsigned fp, std::size_t room, bool observe) {
        if (rows <= 0 || width < 2 || !levels || !codes || !ptr || !y || !x || !post_absorb_nearest(fp) ||
            team <= 1 || team > kPostAbsorbChunks || omp_in_parallel() ||
            rows % width || rows / width != levels[0] || levels[1] <= 0 || levels[2] <= 0 ||
            !codes[0] || !codes[1] || !codes[2] || ptr[0] != 0 || ptr[levels[0]] != rows ||
            post_absorb_scatter_chunks(rows, levels[1]) != kPostAbsorbChunks ||
            post_absorb_scatter_chunks(rows, levels[2]) != kPostAbsorbChunks) {
            reason = "shape_or_controls";
            return false;
        }
        n = rows; q = width; threads = team; controls = fp; trace = observe;
        chunks0 = post_absorb_scatter_chunks(n, levels[0]);
        plan = certificate_triple_budget(n, levels[0], levels[1], levels[2], kTripleColumns,
            chunks0, kPostAbsorbChunks, team, std::min(room, kPostAbsorbBudget));
        if (!plan.wave) { reason = "memory"; return false; }
        try {
            for (int d = 0; d < 3; ++d) {
                groups[d] = levels[d]; ids[d] = codes[d];
                sums[d].resize(groups[d], kTripleColumns);
            }
            partial.reset(new double[plan.scratch_bytes / sizeof(double)]);
            repair.reserve(static_cast<std::size_t>(chunks0) + kPostAbsorbChunks);
            triple_boundary_groups(n, ptr, groups[0], chunks0, kPostAbsorbChunks, repair);
            operator0.resize(chunks0);
            operator12.resize(kPostAbsorbChunks);
        } catch (const std::bad_alloc&) {
            discard("allocation");
            return false;
        }
        residual_y = y; residual_x = x;
        reason = "collecting";
        return true;
    }

    PostAbsorbChunk begin_chunk(int local, bool compatible) {
        PostAbsorbChunk part;
        if (!compatible || post_absorb_controls() != controls) return part;
        part.firm = partial.get() + static_cast<std::size_t>(local) * plan.block;
        part.year = part.firm + static_cast<std::size_t>(groups[1]) * kTripleColumns;
        std::fill(part.firm, part.firm + plan.block, 0.0);
        part.valid = true;
        return part;
    }

    // Both tiles and chunks are ascending in observation order. A group
    // split by a tile retains its accumulator; only a new complete group is
    // zeroed, and the original two sets of exceptional cuts are repaired.
    XHDFE_EXACT_FP void scatter(PostAbsorbChunk& part, int begin, int end, double* const* tile) {
        XHDFE_EXACT_FP_BODY
        if (!part.valid) return;
        int group = begin / q;
        auto skip = std::lower_bound(repair.begin(), repair.end(), group);
        for (int row = begin; row < end; ++group) {
            const int start = group * q, stop = std::min(end, start + q);
            while (skip != repair.end() && *skip < group) ++skip;
            double* out0 = nullptr;
            if (skip == repair.end() || *skip != group) {
                out0 = sums[0].data() + static_cast<std::size_t>(group) * kTripleColumns;
                if (row == start) { std::fill(out0, out0 + kTripleColumns, 0.0); ++part.owned; }
            }
            for (; row < stop; ++row) {
                const int f = ids[1][row], t = ids[2][row];
                if (f < 0 || f >= groups[1] || t < 0 || t >= groups[2]) { part.valid = false; return; }
#if defined(__GNUC__)
                if (end - row > 16) {
                    const int next = ids[1][row + 16];
                    if (next >= 0 && next < groups[1])
                        __builtin_prefetch(part.firm + static_cast<std::size_t>(next) * kTripleColumns, 1, 1);
                }
#endif
                double* out1 = part.firm + static_cast<std::size_t>(f) * kTripleColumns;
                double* out2 = part.year + static_cast<std::size_t>(t) * kTripleColumns;
                for (int c = 0; c < kTripleColumns; ++c) {
                    const double value = tile[c][row - begin];
                    if (out0) out0[c] = target_mul_add(1.0, value, out0[c]);
                    out1[c] = target_mul_add(1.0, value, out1[c]);
                    out2[c] = target_mul_add(1.0, value, out2[c]);
                }
            }
        }
    }

    void finish_chunk(const PostAbsorbChunk& part, int chunk, int begin, int end, int slot) noexcept {
        valid[chunk] = part.valid;
        owned[chunk] = part.owned;
        if (!part.valid) return;
        operator12[chunk] = certificate_weight_squares(begin, end, nullptr);
        if (trace) scatter_slots[slot] = 1;
    }

    void reduce_group(int group, int wave_start, int count) noexcept {
        const std::size_t offset = static_cast<std::size_t>(group) * kTripleColumns;
        const std::size_t block1 = static_cast<std::size_t>(groups[1]) * kTripleColumns;
        double* total = group < groups[1] ? sums[1].data() + offset : sums[2].data() + (offset - block1);
        int local = 0;
        if (!wave_start) {
            std::copy(partial.get() + offset, partial.get() + offset + kTripleColumns, total);
            local = 1;
        }
        for (; local < count; ++local)
            certificate_add_totals(partial.get() + static_cast<std::size_t>(local) * plan.block + offset, kTripleColumns, total);
    }

    bool wave_valid(int start, int count) const noexcept {
        for (int b = start; b < start + count; ++b) if (!valid[b]) return false;
        return true;
    }

    bool publish(const int* ptr) noexcept {
        partial.reset();
        for (int count : owned) complete_groups += count;
        for (int group : repair) boundary_rows += ptr[group + 1] - ptr[group];
        ready = complete_groups + static_cast<long long>(repair.size()) == groups[0] && wave_valid(0, kPostAbsorbChunks);
        if (!ready) discard("coverage");
        else reason = "none";
        return ready;
    }
};

inline bool post_absorb_match_ptr(const int* ptr, std::size_t size, int groups, int q, int threads,
                                  unsigned controls, int& workers) {
    workers = 0;
    if (!ptr || groups <= 0 || q < 2 || size != static_cast<std::size_t>(groups) + 1U || omp_in_parallel()) return false;
    int invalid = 0, actual = 0, touched_workers = 0;
    const long long count = static_cast<long long>(groups) + 1;
#pragma omp parallel num_threads(threads) reduction(|:invalid) reduction(+:touched_workers)
    {
#pragma omp single
        actual = omp_get_num_threads();
        if (post_absorb_controls() != controls) invalid |= 1;
        int touched = 0;
#pragma omp for schedule(static)
        for (long long j = 0; j < count; ++j) {
            touched = 1;
            if (ptr[j] != j * q) invalid |= 1;
        }
        touched_workers += touched;
    }
    workers = touched_workers;
    return !invalid && actual == threads;
}

} // namespace hdfe::detail
#else
#define HDFE_POST_ABSORB_ENABLED 0
#endif
#endif
