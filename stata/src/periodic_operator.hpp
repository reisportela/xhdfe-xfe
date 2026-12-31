// Included inside reduced_pcg::internal, after LaneRow.
#ifndef HDFE_LOCAL_PERIODIC_OPERATOR_HPP
#define HDFE_LOCAL_PERIODIC_OPERATOR_HPP

inline int exact_incidence_period(const Geometry& g
#if defined(XHDFE_SOLVE_CERT) || RPCG_LINUX_CYCLIC
                                  , int* common_degree = nullptr
#endif
                                  ) {
#if defined(XHDFE_SOLVE_CERT) || RPCG_LINUX_CYCLIC
    if (common_degree) *common_degree = 0;
    int common = -1;
#endif
    if (g.nb != 2 || g.merged || g.mult != nullptr ||
        g.L_op != g.L || g.C_op != g.C || g.C != g.n ||
        g.small_list.size() != 1 || g.large.size() != 2) return 0;
    const int small = g.small_list[0];
    if (small < 0 || small > 1 || g.large[small] || !g.large[1 - small]) return 0;
    const int large = 1 - small;
    const int q = g.small_levels;
    if (q < 2 || g.L < q || g.C != static_cast<long long>(g.L) * q ||
        g.offset[small + 1] - g.offset[small] != q ||
        g.small_offset[0] != 0 || g.cell_ptr != g.row_ptr.data() ||
        g.cell_ptr[0] != 0 || !(g.seg_inv[0] > 0.0)) return 0;
    for (int j = 0; j < q; ++j) {
        if (g.small_target[j] != g.offset[small] + j) return 0;
    }

    // The first recurring profile gives a candidate only. A shorter false
    // match or any different cell declines the optimisation.
    const int* low = g.cc[small];
    const int* high = g.cc[large];
    const int limit = g.L / q;
    int period = 1;
    while (period <= limit && !std::equal(high, high + q, high + period * q)) ++period;
    if (period > limit) return 0;
    const int span = period * q;
    const std::size_t tail_bytes = static_cast<std::size_t>(g.C - span) * sizeof(int);
    if (std::memcmp(high, high + span, tail_bytes) != 0 ||
        std::memcmp(low, low + span, tail_bytes) != 0) return 0;

    for (int l = 0; l < g.L; ++l) {
        if (g.op_seg[l] != l || g.cell_ptr[l + 1] != (l + 1) * q ||
            g.seg_inv[l] != g.seg_inv[0]) return 0;
    }
    for (int c = 0; c < span; c += q)
        for (int j = 0; j < q; ++j)
            if (low[c + j] != j) return 0;

    const Transpose& t = g.tr[large];
    const int levels = g.offset[large + 1] - g.offset[large];
    if (t.has_mult || t.ptr[0] != 0 || t.ptr[levels] != g.C ||
        t.item_ptr[0] != 0 || t.item_ptr[levels] != t.items ||
        t.seg.size() != static_cast<std::size_t>(g.C) ||
        t.other[small].size() != static_cast<std::size_t>(g.C)) return 0;
    const int full = g.L / period;
    const int last = g.L % period;
    for (int lev = 0; lev < levels; ++lev) {
        const int e0 = t.ptr[lev], e1 = t.ptr[lev + 1];
        const int it = t.item_ptr[lev], it1 = t.item_ptr[lev + 1];
        if (e0 == e1) {
            if (it != it1) return 0;
            continue;
        }
        if (e1 < e0 || e1 > g.C || it < 0 || it1 > t.items || it1 - it != 1 ||
            t.item_level[it] != lev || t.item_begin[it] != e0 || t.item_end[it] != e1) return 0;
        int first_end = e0;
        int last_count = 0;
        int prev = -1;
        while (first_end < e1 && t.seg[first_end] < period) {
            const int l = t.seg[first_end], j = t.other[small][first_end];
            if (l < 0 || j < 0 || j >= q) return 0;
            const int c = l * q + j;
            if (!(c > prev) || high[c] != lev) return 0;
            prev = c;
            if (l < last) ++last_count;
            ++first_end;
        }
        const int first_count = first_end - e0;
#if defined(XHDFE_SOLVE_CERT) || RPCG_LINUX_CYCLIC
        if (common < 0) common = first_count;
        else if (common != first_count) common = 0;
#endif
        if (first_count == 0 || e1 - e0 != full * static_cast<long long>(first_count) + last_count) return 0;
        int first = e0;
        int shift = period;
        for (int a = first_end; a < e1; ++a) {
            if (t.seg[a] != t.seg[first] + shift || t.other[small][a] != t.other[small][first]) return 0;
            if (++first == first_end) {
                first = e0;
                shift += period;
            }
        }
    }
#if defined(XHDFE_SOLVE_CERT) || RPCG_LINUX_CYCLIC
    if (common_degree) *common_degree = std::max(0, common);
#endif
    return period;
}

template <int W>
RPCG_EXACT_FP inline void periodic_centre_part(const Geometry& g, const double* in, double* centres,
                                              int begin, int end) {
    RPCG_EXACT_FP_BODY
    using Row = typename LaneRow<W>::type;
    const int q = g.small_levels;
    const double* const row0 = in + static_cast<std::size_t>(g.offset[0]) * W;
    const double* const row1 = in + static_cast<std::size_t>(g.offset[1]) * W;
    const auto* const code0 = g.cc[0];
    const auto* const code1 = g.cc[1];
    for (int l = begin; l < end; ++l) {
        const int c0 = l * q, c1 = c0 + q;
        Row t = {};
        for (int c = c0; c < c1; ++c) {
            Row u = {};
            u += *reinterpret_cast<const Row*>(row0 + static_cast<std::size_t>(code0[c]) * W);
            u += *reinterpret_cast<const Row*>(row1 + static_cast<std::size_t>(code1[c]) * W);
            std::memcpy(centres + static_cast<std::size_t>(c) * W, &u, sizeof(Row));
            t += u;
        }
        t *= g.seg_inv[l];
        for (int c = c0; c < c1; ++c)
            *reinterpret_cast<Row*>(centres + static_cast<std::size_t>(c) * W) -= t;
    }
}

template <int W>
RPCG_EXACT_FP inline void periodic_small_part(const Geometry& g, const double* centres, double* mine,
                                            int begin, int end, int period) {
    RPCG_EXACT_FP_BODY
    using Row = typename LaneRow<W>::type;
    const int q = g.small_levels;
    auto* const dst = reinterpret_cast<Row*>(mine);
    const auto* const d = reinterpret_cast<const Row*>(centres);
    std::fill(mine, mine + static_cast<std::size_t>(q) * W, 0.0);
    int l = begin % period;
    for (int s = begin; s < end; ++s) {
        const auto* const row = d + static_cast<std::size_t>(l) * q;
        for (int j = 0; j < q; ++j) dst[j] += row[j];
        if (++l == period) l = 0;
    }
}

template <int W>
RPCG_EXACT_FP inline void periodic_large_item(const Geometry& g, const Transpose& t, const double* centres,
                                             int e0, int e1, int period, double* dst) {
    RPCG_EXACT_FP_BODY
    using Row = typename LaneRow<W>::type;
    const int q = g.small_levels;
    const auto* const short_code = t.other[g.small_list[0]].data();
    const auto* const d = reinterpret_cast<const Row*>(centres);
    int first_end = e0;
    while (first_end < e1 && t.seg[first_end] < period) ++first_end;
    Row acc = {};
    for (int a = e0; a < e1;) {
        const int block = std::min(first_end - e0, e1 - a);
        for (int j = 0; j < block; ++j) {
            const int first = e0 + j;
            acc += d[static_cast<std::size_t>(t.seg[first]) * q + short_code[first]];
        }
        a += block;
    }
    std::memcpy(dst, &acc, sizeof(Row));
}

#ifdef XHDFE_SOLVE_CERT
#include "periodic_five.hpp"
#endif

#endif
