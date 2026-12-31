// Included inside reduced_pcg::internal, after the original period detector.
#ifndef HDFE_LOCAL_PERIODIC_PREP_HPP
#define HDFE_LOCAL_PERIODIC_PREP_HPP

#if !RPCG_LINUX_CYCLIC
inline bool periodic_prep_switch(const char* name) noexcept {
    const char* value = std::getenv(name);
    return value && std::strcmp(value, "1") == 0;
}
inline bool periodic_prep_enabled() noexcept { return !periodic_prep_switch("XHDFE_PERIODIC_PREP_DISABLE"); }
inline bool periodic_prep_audit() noexcept { return periodic_prep_switch("XHDFE_PERIODIC_PREP_AUDIT"); }
#endif

constexpr int kPeriodicPrepParts = 64;

inline int periodic_prep_workers(int* slots, int parts) {
    std::sort(slots, slots + parts);
    int* first = std::lower_bound(slots, slots + parts, 0);
    return static_cast<int>(std::unique(first, slots + parts) - first);
}

inline bool periodic_transpose_shape(const Geometry& g, int large, int small, int levels) noexcept {
    if (large < 0 || large >= static_cast<int>(g.tr.size()) || small < 0 || levels <= 0) return false;
    const auto& t = g.tr[large];
    return !t.has_mult && t.ptr.size() == static_cast<std::size_t>(levels) + 1U && t.other.size() == 2 &&
        t.item_ptr.size() == static_cast<std::size_t>(levels) + 1U && t.items >= 0 &&
        t.item_level.size() >= static_cast<std::size_t>(t.items) && t.item_begin.size() >= static_cast<std::size_t>(t.items) &&
        t.item_end.size() >= static_cast<std::size_t>(t.items) && t.ptr[0] == 0 && t.ptr[levels] == g.C &&
        t.item_ptr[0] == 0 && t.item_ptr[levels] == t.items && t.seg.size() == static_cast<std::size_t>(g.C) &&
        t.other[small].size() == t.seg.size();
}

inline bool periodic_transpose_level(const Geometry& g, const Transpose& t, const int* high, int small,
                                    int lev, int q, int period, int& count) {
    count = -1;
    const int e0 = t.ptr[lev], e1 = t.ptr[lev + 1], it = t.item_ptr[lev], it1 = t.item_ptr[lev + 1];
    if (e0 < 0 || e1 < e0 || e1 > g.C || it < 0 || it1 < it || it1 > t.items) return false;
    if (e0 == e1) return it == it1;
    if (it1 - it != 1 || t.item_level[it] != lev || t.item_begin[it] != e0 || t.item_end[it] != e1) return false;
    const int full = g.L / period, last = g.L % period;
    int first_end = e0, last_count = 0, prev = -1;
    while (first_end < e1 && t.seg[first_end] < period) {
        const int l = t.seg[first_end], j = t.other[small][first_end];
        if (l < 0 || j < 0 || j >= q) return false;
        const int c = l * q + j;
        if (c <= prev || high[c] != lev) return false;
        prev = c;
        if (l < last) ++last_count;
        ++first_end;
    }
    count = first_end - e0;
    if (count == 0 || e1 - e0 != full * static_cast<long long>(count) + last_count) return false;
    int first = e0, shift = period;
    for (int a = first_end; a < e1; ++a) {
        if (t.seg[a] != t.seg[first] + shift || t.other[small][a] != t.other[small][first]) return false;
        if (++first == first_end) { first = e0; shift += period; }
    }
    return true;
}

inline int prove_period_parallel(const Geometry& g, const Team& team, int& degree, int& workers,
                                 int& search_workers, bool& no_hit) {
    degree = 0;
    workers = 0;
    search_workers = 0;
    no_hit = false;
    if (g.nb != 2 || g.merged || g.mult || g.L_op != g.L || g.C_op != g.C || g.C != g.n ||
        g.small_list.size() != 1 || g.large.size() != 2 || g.offset.size() != 3 || g.cc.size() != 2) return 0;
    const int small = g.small_list[0];
    if (small < 0 || small > 1 || g.large[small] || !g.large[1 - small]) return 0;
    const int large = 1 - small, q = g.small_levels;
    if (q < 2 || g.L < q || g.C != static_cast<long long>(g.L) * q || g.C > std::numeric_limits<int>::max() ||
        g.offset[small + 1] - g.offset[small] != q || g.small_offset.empty() || g.small_offset[0] != 0 ||
        g.small_target.size() < static_cast<std::size_t>(q) || !g.cc[small] || !g.cc[large] ||
        g.cell_ptr != g.row_ptr.data() || g.row_ptr.size() != static_cast<std::size_t>(g.L) + 1U ||
        g.op_seg.size() != static_cast<std::size_t>(g.L) || g.seg_inv.size() != static_cast<std::size_t>(g.L) ||
        g.cell_ptr[0] != 0 || !(g.seg_inv[0] > 0.0)) return 0;
    for (int j = 0; j < q; ++j) if (g.small_target[j] != g.offset[small] + j) return 0;
    const int* low = g.cc[small], *high = g.cc[large];
    // Same first match and limit as the original. A false shorter recurrence
    // must decline; do not search for a different period.
    const int limit = g.L / q;
    int period = 1;
    if (limit <= 4096 || team.threads() <= 1) {
        while (period <= limit && !std::equal(high, high + q, high + period * q)) ++period;
        search_workers = 1;
    } else {
        const int search_parts = std::min(kPeriodicPrepParts, limit);
        std::atomic<int> best{limit + 1};
        int search_slots[kPeriodicPrepParts];
        team.run(search_parts, [&](int b) {
            search_slots[b] = -1;
            const int begin = 1 + static_cast<int>(part_begin(limit, b, search_parts));
            const int end = 1 + static_cast<int>(part_begin(limit, b + 1, search_parts));
            for (int p = begin; p < end && p < best.load(std::memory_order_relaxed); ++p) {
                search_slots[b] = thread_slot();
                if (!std::equal(high, high + q, high + p * q)) continue;
                int current = best.load(std::memory_order_relaxed);
                while (p < current && !best.compare_exchange_weak(current, p, std::memory_order_relaxed)) {}
                break;
            }
        });
        period = best.load(std::memory_order_relaxed);
        search_workers = periodic_prep_workers(search_slots, search_parts);
    }
    if (period > limit) { no_hit = true; return 0; }
    const int levels = g.offset[large + 1] - g.offset[large], span = period * q;
    if (!periodic_transpose_shape(g, large, small, levels)) return 0;
    const auto& t = g.tr[large];
    const int parts = std::min(kPeriodicPrepParts, g.L);
    int slots[kPeriodicPrepParts], common[kPeriodicPrepParts];
    bool ok[kPeriodicPrepParts];
    team.run(parts, [&](int b) {
        slots[b] = thread_slot(); common[b] = -1; ok[b] = false;
        const int begin = static_cast<int>(part_begin(g.C - span, b, parts));
        const int end = static_cast<int>(part_begin(g.C - span, b + 1, parts));
        const std::size_t bytes = static_cast<std::size_t>(end - begin) * sizeof(int);
        if (std::memcmp(high + begin, high + span + begin, bytes) || std::memcmp(low + begin, low + span + begin, bytes)) return;
        for (int l = static_cast<int>(part_begin(g.L, b, parts)); l < part_begin(g.L, b + 1, parts); ++l)
            if (g.op_seg[l] != l || g.cell_ptr[l + 1] != (l + 1) * q || g.seg_inv[l] != g.seg_inv[0]) return;
        for (int l = static_cast<int>(part_begin(period, b, parts)); l < part_begin(period, b + 1, parts); ++l)
            for (int j = 0; j < q; ++j) if (low[l * q + j] != j) return;
        for (int lev = static_cast<int>(part_begin(levels, b, parts)); lev < part_begin(levels, b + 1, parts); ++lev) {
            int count;
            if (!periodic_transpose_level(g, t, high, small, lev, q, period, count)) return;
            if (count < 0) continue;
            if (common[b] < 0) common[b] = count;
            else if (common[b] != count) common[b] = 0;
        }
        ok[b] = true;
    });
    int merged = -1;
    for (int b = 0; b < parts; ++b) {
        if (!ok[b]) return 0;
        if (common[b] < 0) continue;
        if (merged < 0) merged = common[b];
        else if (merged != common[b]) merged = 0;
    }
    degree = std::max(0, merged);
    workers = periodic_prep_workers(slots, parts);
    return period;
}

inline int prepared_incidence_period(const Geometry& g, const Team& team, int* degree, bool trace
#if RPCG_LINUX_CYCLIC
                                     , bool audit, bool* proved
#endif
                                     ) {
    const auto start = std::chrono::steady_clock::now();
    int common = 0, workers = 0, search_workers = 0;
    bool no_hit = false;
    const int proposed = prove_period_parallel(g, team, common, workers, search_workers, no_hit);
#if RPCG_LINUX_CYCLIC
    // The compressed topology may only consume a proof for this geometry.
    *proved = proposed > 0;
#else
    const bool audit = periodic_prep_audit();
#endif
    const double seconds = seconds_since(start);
    if (!proposed && !no_hit) {
        const int original = exact_incidence_period(g, degree);
        if (audit && original != 0) throw std::runtime_error("Parallel proof missed a serial period");
        if (trace) std::fprintf(stderr, "cpu_profile label=periodic_prep_detector used=0 reason=proof period=%d search_workers=%d seconds=%.9g\n", original, search_workers, seconds);
        return original;
    }
    double audit_seconds = 0.0;
    if (audit) {
        const auto reference_start = std::chrono::steady_clock::now();
        int original_degree = 0;
        const int original = exact_incidence_period(g, &original_degree);
        audit_seconds = seconds_since(reference_start);
        if (original != proposed || original_degree != common) throw std::runtime_error("Parallel period proof differs");
    }
    if (degree) *degree = common;
    if (trace) {
        if (no_hit) std::fprintf(stderr, "cpu_profile label=periodic_prep_detector used=0 reason=no_match period=0 search_workers=%d seconds=%.9g audit_seconds=%.9g mismatches=0\n", search_workers, seconds, audit_seconds);
        else std::fprintf(stderr, "cpu_profile label=periodic_prep_detector used=1 reason=none period=%d degree=%d segments=%d sequence_cells=%lld transpose_entries=%lld search_workers=%d workers=%d seconds=%.9g audit_seconds=%.9g mismatches=0\n",
            proposed, common, g.L, 2LL * (g.C - static_cast<long long>(proposed) * g.small_levels), g.C, search_workers, workers, seconds, audit_seconds);
    }
    return proposed;
}

#endif
