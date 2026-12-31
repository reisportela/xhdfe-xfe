#ifndef HDFE_REDUCED_SCHUR_SSOR_HPP
#define HDFE_REDUCED_SCHUR_SSOR_HPP

// Included by reduced_schur_pcg.hpp after the reduced geometry and lane types.
// Leo Liu's fixreg 0.6.2 motivated the multicolour Eisenstat formulation.
// This implementation uses the split geometry and the original D10 certificate.
namespace internal {

struct Ssor {
    int large = 0, small = 0;
    std::vector<int> color_ptr;
    std::vector<int> sweep_ptr, forward_bounds, backward_bounds;
    int parallel_colors = 0;
    Buffer<int> row_ptr, lower_end, neighbour, original;
    Buffer<double> value, scale, middle, border, short_block;
    Buffer<std::size_t> border_ptr;
    Buffer<std::uint8_t> border_col;
    Buffer<double> solution, backward_work, sums, border_sums;
    std::vector<unsigned char> used_workers;
};

inline constexpr int kSsorUnit = 512;
// How far from its stop a column may be, by the residual of the recurrence, for the original operator to be applied.
inline constexpr double kSsorNear = 2.0;
// The automatic candidate gives way to the ordinary recurrence when two batches in a row, each at its own rate, would need
// more iterations than this in all. Where it converges they foresaw 290 at most and it took 48 to 158; on rings of firms
// it stopped only at the stall rule's 100th iteration (63 ms, of which the factor then needed 16; 24dec2026).
inline constexpr double kSsorMost = 600.0;

inline int ssor_units(int n) { return (n - 1) / kSsorUnit + 1; }

inline long long ssor_row_work(const Ssor& a, int i, bool backward) noexcept {
    if (!backward) return 1LL + a.lower_end[i] - a.row_ptr[i];
    const auto border = a.border_ptr.data() ? a.border_ptr[i + 1] - a.border_ptr[i] : a.small;
    return 1LL + a.row_ptr[i + 1] - a.lower_end[i] + static_cast<long long>(border);
}

inline void ssor_color_bounds(const Ssor& a, int lo, int hi, int parts, bool backward, int* bounds) {
    long long total = 0;
    for (int i = lo; i < hi; ++i) total += ssor_row_work(a, i, backward);
    long long reached = 0;
    int i = lo;
    bounds[0] = lo;
    for (int b = 1; b < parts; ++b) {
        const long long goal = part_begin(total, b, parts);
        const int last = hi - (parts - b);
        do { reached += ssor_row_work(a, i++, backward); } while (i < last && reached < goal);
        bounds[b] = i;
    }
    bounds[parts] = hi;
}

// Color order and the order inside each row are fixed. Balance the work of
// independent rows statically, including the small trailing colors.
inline void plan_ssor_sweeps(Ssor& a, const Team& team, long double steady, long double available, Report& rep) {
    const int threads = team.threads();
    const int colors = static_cast<int>(a.color_ptr.size()) - 1;
    a.parallel_colors = threads == 1 ? 0 : colors;
    rep.ssor.parallel_colors = a.parallel_colors;
    rep.ssor.serial_tail_rows = a.large - a.color_ptr[a.parallel_colors];
    if (a.parallel_colors == 0) return;

    long long count = 0;
    for (int c = 0; c < a.parallel_colors; ++c)
        count += std::min(threads, a.color_ptr[c + 1] - a.color_ptr[c]) + 1LL;
    const long double bytes = sizeof(int) * (2.0L * count + a.parallel_colors + 1.0L);
    // At this point the expanded graph scratch has been released. If the
    // schedule would exceed the original budget, preserve the guided loop.
    if (count > std::numeric_limits<int>::max() || steady + bytes > available) return;
    try {
        a.sweep_ptr.resize(static_cast<std::size_t>(a.parallel_colors) + 1U);
        a.forward_bounds.resize(static_cast<std::size_t>(count));
        a.backward_bounds.resize(static_cast<std::size_t>(count));
    } catch (const std::bad_alloc&) {
        std::vector<int>().swap(a.sweep_ptr);
        std::vector<int>().swap(a.forward_bounds);
        std::vector<int>().swap(a.backward_bounds);
        return;
    }
    int at = 0;
    for (int c = 0; c < a.parallel_colors; ++c) {
        a.sweep_ptr[c] = at;
        at += std::min(threads, a.color_ptr[c + 1] - a.color_ptr[c]) + 1;
    }
    a.sweep_ptr[a.parallel_colors] = at;
    team.run(a.parallel_colors, [&](int c) {
        const int lo = a.color_ptr[c], hi = a.color_ptr[c + 1], first = a.sweep_ptr[c];
        const int parts = a.sweep_ptr[c + 1] - first - 1;
        ssor_color_bounds(a, lo, hi, parts, false, a.forward_bounds.data() + first);
        ssor_color_bounds(a, lo, hi, parts, true, a.backward_bounds.data() + first);
    });
    rep.ssor.balanced_blocks = at - a.parallel_colors;
    rep.ssor.extra_bytes = std::max(rep.ssor.extra_bytes, static_cast<std::size_t>(std::ceil(steady + bytes)));
}

template <class Body>
inline bool ssor_parallel_color(const Ssor& a, int c, const std::vector<int>& bounds, const Body& body) {
    bool useful = false;
    if (a.sweep_ptr.empty()) {
#ifdef _OPENMP
#pragma omp for schedule(guided, 1)
#endif
        for (int i = a.color_ptr[c]; i < a.color_ptr[c + 1]; ++i) {
            useful = true;
            body(i);
        }
    } else {
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (int b = a.sweep_ptr[c]; b < a.sweep_ptr[c + 1] - 1; ++b) {
            useful = true;
            for (int i = bounds[b]; i < bounds[b + 1]; ++i) body(i);
        }
    }
    return useful;
}

inline double cell_weight(const Geometry& g, int c) noexcept {
    return g.cw != nullptr ? g.cw[c] : g.mult != nullptr ? static_cast<double>(g.mult[c]) : 1.0;
}

// The large levels of segment l, increasing, each with its weights added in the order of the cells; returns how many.
// `scratch` sorts the cells of a segment longer than kSplitStackRows.
inline int graph_segment(const Geometry& g, const int* code, int l, std::int64_t* scratch, int* level, double* weight) {
    const int c0 = g.cell_ptr[l], c1 = g.cell_ptr[l + 1];
    int distinct = 0;
    if (c1 - c0 <= kSplitStackRows) {
        int seen[kSplitStackRows];
        double sum[kSplitStackRows];
        for (int c = c0; c < c1; ++c) {
            int j = 0;
            while (j < distinct && seen[j] != code[c]) ++j;
            if (j == distinct) {
                seen[distinct] = code[c];
                sum[distinct++] = 0.0;
            }
            sum[j] += cell_weight(g, c);
        }
        for (int i = 0; level != nullptr && i < distinct; ++i) {
            int at = i;
            for (; at > 0 && level[at - 1] > seen[i]; --at) {
                level[at] = level[at - 1];
                weight[at] = weight[at - 1];
            }
            level[at] = seen[i];
            weight[at] = sum[i];
        }
        return distinct;
    }
    const int cells = c1 - c0;
    for (int i = 0; i < cells; ++i) scratch[i] = (static_cast<std::int64_t>(code[c0 + i]) << 32) | (c0 + i);
    std::sort(scratch, scratch + cells);
    for (int i = 0; i < cells; ++distinct) {
        const int lev = static_cast<int>(scratch[i] >> 32);
        double sum = 0.0;
        for (; i < cells && static_cast<int>(scratch[i] >> 32) == lev; ++i)
            sum += cell_weight(g, static_cast<int>(scratch[i] & 0x7fffffff));
        if (level != nullptr) {
            level[distinct] = lev;
            weight[distinct] = sum;
        }
    }
    return distinct;
}

// One block of segments of the short block: sum_l (w_lsu - w_ls w_lu / W_l) for s < u. An effect with a single level in
// the segment adds nothing there and is left out of it, so that a zero of the block stays an exact zero.
RPCG_EXACT_FP inline void graph_short_part(const Geometry& g, int l0, int l1, double* acc, double* sum, int* touched) {
    RPCG_EXACT_FP_BODY
    const int t = g.small_levels;
    for (int l = l0; l < l1; ++l) {
        const int c0 = g.cell_ptr[l], c1 = g.cell_ptr[l + 1];
        if (c1 - c0 < 2) continue;
        const int* code[kGraphEffects];
        int base[kGraphEffects], varying = 0, count = 0;
        for (std::size_t q = 0; q < g.small_list.size(); ++q) {
            const int* own = g.cc[static_cast<std::size_t>(g.small_list[q])];
            const int off = g.small_offset[q], first = count;
            for (int c = c0; c < c1; ++c) {
                const int s = off + own[c];
                if (sum[s] == 0.0) touched[count++] = s;  // the weights are positive
                sum[s] += cell_weight(g, c);
            }
            if (count - first < 2) {
                sum[touched[first]] = 0.0;
                count = first;
                continue;
            }
            code[varying] = own;
            base[varying++] = off;
        }
        for (int a = 0; a < varying; ++a)
            for (int b = a + 1; b < varying; ++b)
                for (int c = c0; c < c1; ++c)
                    acc[(base[a] + code[a][c]) * t + base[b] + code[b][c]] += cell_weight(g, c);
        for (int x = 0; x < count; ++x) {
            const int s = touched[x];
            const double share = sum[s] * g.seg_inv[static_cast<std::size_t>(l)];
            for (int y = x + 1; y < count; ++y) {
                const int u = touched[y];
                acc[std::min(s, u) * t + std::max(s, u)] -= share * sum[u];
            }
        }
        for (int x = 0; x < count; ++x) sum[touched[x]] = 0.0;
    }
}

// The pieces of the split that build_ssor reads, for a weighted fit or for several short effects, from the cells of the
// geometry (merged or not). With w_c the weight of cell c (its rows, without weights), w_lf that of level f in segment l
// and W_l that of the segment, the large block has -sum_l w_lf w_lh / W_l off its diagonal, and the border adds
// w_c (1{c in f} - w_lf / W_l) over the cells of the segments that f shares. The sums follow the stored orders, so they do
// not depend on the team. They only feed the recurrence: the operator of the geometry forms every residual that stops it.
inline SplitReason build_graph(const Geometry& g, const Config& cfg, const Team& team, Report& rep,
                               std::unique_ptr<Split>& storage) {
    const int pos = g.graph_large, off = g.offset[static_cast<std::size_t>(pos)];
    const int m = g.offset[static_cast<std::size_t>(pos) + 1U] - off, t = g.small_levels;
    const int* const code = g.cc[static_cast<std::size_t>(pos)];
    const Transpose& from = g.tr[static_cast<std::size_t>(pos)];
    const int parts = static_cast<int>(g.all_bounds.size()) - 1;
    const std::size_t tt = static_cast<std::size_t>(t) * static_cast<std::size_t>(t);
    std::vector<int> widest(static_cast<std::size_t>(parts), 0);
    team.run(parts, [&](int b) {
        int most = 0;
        for (int l = g.all_bounds[b]; l < g.all_bounds[b + 1]; ++l) most = std::max(most, g.cell_ptr[l + 1] - g.cell_ptr[l]);
        widest[b] = most > kSplitStackRows ? most : 0;
    });
    std::vector<std::size_t> scratch_at(static_cast<std::size_t>(parts) + 1U, 0);
    for (int b = 0; b < parts; ++b) scratch_at[b + 1] = scratch_at[b] + static_cast<std::size_t>(widest[b]);
    rep.split_cells = g.split_pair_cells;
    rep.split_cost = static_cast<double>((2.2L * g.split_pair_cells + static_cast<long double>(m) * t) / g.C_op);
    const long double bytes = 4096.0L + 4.0L * g.L + 24.0L * g.split_pair_cells + 4.0L * m +
                              8.0L * (static_cast<long double>(m) * t + tt) + 8.0L * scratch_at.back() +
                              parts * (8.0L * tt + 12.0L * t + 16.0L);
    const std::size_t used = rep.bytes + rep.apply_extra;
    if (used > cfg.memory_budget || bytes > static_cast<long double>(cfg.memory_budget - used)) return kSplitMemory;
    rep.split_bytes = static_cast<std::size_t>(std::ceil(bytes));
    if (cfg.test_fail_split_alloc) throw std::bad_alloc();

    auto split = std::make_unique<Split>();
    split->off_L = off;
    split->m_L = m;
    split->t = t;
    split->short_at = g.small_target.data();
    Geometry& pair = split->g2;
    auto t0 = std::chrono::steady_clock::now();
    {
        Buffer<std::int64_t> scratch;
        scratch.allocate(scratch_at.back());
        pair.cell_ptr_own.allocate(static_cast<std::size_t>(g.L) + 1U);
        int* ptr = pair.cell_ptr_own.data();
        ptr[0] = 0;
        team.run(parts, [&](int b) {
            for (int l = g.all_bounds[b]; l < g.all_bounds[b + 1]; ++l) {
                const int count = graph_segment(g, code, l, scratch.data() + scratch_at[b], nullptr, nullptr);
                ptr[l + 1] = count > 1 ? count : 0;
            }
        });
        for (int l = 0; l < g.L; ++l) ptr[l + 1] += ptr[l];
        if (ptr[g.L] != g.split_pair_cells) return kSplitGeometry;
        pair.cell_ptr = ptr;
        pair.cell_code_own.resize(1);
        pair.cell_code_own[0].allocate(static_cast<std::size_t>(ptr[g.L]));
        pair.cw_own.allocate(static_cast<std::size_t>(ptr[g.L]));
        pair.cc.assign(1, pair.cell_code_own[0].data());
        pair.cw = pair.cw_own.data();
        team.run(parts, [&](int b) {
            for (int l = g.all_bounds[b]; l < g.all_bounds[b + 1]; ++l)
                if (ptr[l + 1] > ptr[l])
                    graph_segment(g, code, l, scratch.data() + scratch_at[b], pair.cell_code_own[0].data() + ptr[l],
                                  pair.cw_own.data() + ptr[l]);
        });
    }

    // The runs of each level (its entries of one segment) in the segments that have another level, with their weights.
    pair.tr.resize(1);
    Transpose& runs = pair.tr[0];
    runs.ptr.allocate(static_cast<std::size_t>(m) + 1U);
    auto each_run = [&](int lev, auto&& emit) {
        const int end = from.ptr[static_cast<std::size_t>(lev) + 1U];
        for (int a = from.ptr[static_cast<std::size_t>(lev)]; a < end;) {
            const int l = from.seg[static_cast<std::size_t>(a)];
            double weight = 0.0;
            for (; a < end && from.seg[static_cast<std::size_t>(a)] == l; ++a)
                weight += g.cw != nullptr ? from.cw[static_cast<std::size_t>(a)]
                          : from.has_mult ? static_cast<double>(from.mult[static_cast<std::size_t>(a)]) : 1.0;
            if (pair.cell_ptr[l + 1] > pair.cell_ptr[l]) emit(l, weight);
        }
    };
    const int units = (m - 1) / kVectorUnit + 1;
    auto each_level = [&](auto&& body) {
        team.run(units, [&](int unit) {
            const int hi = std::min(m, (unit + 1) * kVectorUnit);
            for (int lev = unit * kVectorUnit; lev < hi; ++lev) body(lev);
        });
    };
    each_level([&](int lev) {
        int count = 0;
        each_run(lev, [&](int, double) { ++count; });
        runs.ptr[static_cast<std::size_t>(lev) + 1U] = count;
    });
    runs.ptr[0] = 0;
    for (int lev = 0; lev < m; ++lev) runs.ptr[static_cast<std::size_t>(lev) + 1U] += runs.ptr[static_cast<std::size_t>(lev)];
    if (runs.ptr[static_cast<std::size_t>(m)] != g.split_pair_cells) return kSplitGeometry;
    runs.seg.allocate(static_cast<std::size_t>(g.split_pair_cells));
    runs.cw.allocate(static_cast<std::size_t>(g.split_pair_cells));
    rep.split_geometry_seconds = seconds_since(t0);

    t0 = std::chrono::steady_clock::now();
    split->border.allocate(static_cast<std::size_t>(m) * static_cast<std::size_t>(t));
    each_level([&](int lev) {
        double* const row = split->border.data() + static_cast<std::size_t>(lev) * static_cast<std::size_t>(t);
        std::fill(row, row + t, 0.0);
        std::size_t at = static_cast<std::size_t>(runs.ptr[static_cast<std::size_t>(lev)]);
        each_run(lev, [&](int l, double own) {
            runs.seg[at] = l;
            runs.cw[at++] = own;
            const int c0 = g.cell_ptr[l], c1 = g.cell_ptr[l + 1];
            double others = 0.0;
            for (int c = c0; c < c1; ++c)
                if (code[c] != lev) others += cell_weight(g, c);
            const double inside = others * g.seg_inv[static_cast<std::size_t>(l)];
            const double outside = -own * g.seg_inv[static_cast<std::size_t>(l)];
            for (std::size_t q = 0; q < g.small_list.size(); ++q) {
                double* const dst = row + g.small_offset[q];
                const int* const at_short = g.cc[static_cast<std::size_t>(g.small_list[q])];
                for (int c = c0; c < c1; ++c) dst[at_short[c]] += cell_weight(g, c) * (code[c] == lev ? inside : outside);
            }
        });
    });
    rep.split_border_seconds = seconds_since(t0);

    t0 = std::chrono::steady_clock::now();
    {
        std::vector<double> acc(static_cast<std::size_t>(parts) * tt, 0.0), sum(static_cast<std::size_t>(parts) * t, 0.0);
        std::vector<int> touched(static_cast<std::size_t>(parts) * t, 0);
        team.run(parts, [&](int b) {
            const std::size_t own = static_cast<std::size_t>(b);
            graph_short_part(g, g.all_bounds[own], g.all_bounds[own + 1U], acc.data() + own * tt, sum.data() + own * t,
                             touched.data() + own * t);
        });
        split->short_block.allocate(tt);
        for (int s = 0; s < t; ++s) {
            split->short_block[static_cast<std::size_t>(s) * t + s] = g.diag[static_cast<std::size_t>(g.small_target[s])];
            for (int u = s + 1; u < t; ++u) {
                double value = 0.0;
                for (int b = 0; b < parts; ++b) value += acc[static_cast<std::size_t>(b) * tt + static_cast<std::size_t>(s) * t + u];
                split->short_block[static_cast<std::size_t>(s) * t + u] = value;
                split->short_block[static_cast<std::size_t>(u) * t + s] = value;
            }
        }
    }
    rep.split_block_seconds = seconds_since(t0);
    storage = std::move(split);
    return kSplitUsed;
}


// The multicolour idea comes from Leo Liu's fixreg. Never assign the
// sentinel. A full byte palette leaves the current vertex for the int loop.
inline int ssor_byte_colours(const std::vector<int>& order, const Buffer<int>& degree,
                            const Buffer<std::int64_t>& raw_ptr, const Buffer<int>& raw_cols,
                            std::vector<unsigned char>& tone, std::vector<int>& count, int& colors) {
    const int m = static_cast<int>(order.size());
    for (int k = 0; k < m; ++k) {
#if defined(__GNUC__) || defined(__clang__)
        if (m - k > 16) {
            const int next = order[k + 16];
            __builtin_prefetch(raw_ptr.data() + next);
            __builtin_prefetch(degree.data() + next);
        }
        if (m - k > 8) {
            const int next = order[k + 8];
            if (degree[next] > 0) {
                const int* row = raw_cols.data() + raw_ptr[next];
                __builtin_prefetch(row);
                if (degree[next] > 16) __builtin_prefetch(row + 16);
            }
        }
#endif
        const int i = order[k];
        const int* cols = raw_cols.data() + raw_ptr[i];
        std::uint64_t used[4] = {0, 0, 0, std::uint64_t{1} << 63};
        for (int e = 0; e < degree[i]; ++e) {
            const unsigned c = tone[cols[e]];
            used[c >> 6] |= std::uint64_t{1} << (c & 63U);
        }
        int word = 0;
        while (word < 4 && ~used[word] == 0) ++word;
        if (word == 4) return k;
        const auto free_bits = ~used[word];
#if defined(__GNUC__) || defined(__clang__)
        const int bit = __builtin_ctzll(free_bits);
#else
        int bit = 0;
        while ((free_bits & (std::uint64_t{1} << bit)) == 0) ++bit;
#endif
        const int c = 64 * word + bit;
        tone[i] = static_cast<unsigned char>(c);
        ++count[c];
        colors = std::max(colors, c + 1);
    }
    return m;
}

// Expand only the mover cells of the large block. A row is owned by one
// worker, which walks its employee histories in their stored order.
inline const char* build_ssor(const Geometry& g, const Split& split, const Config& cfg,
                              const Team& team, int width, Report& rep, Ssor& a) {
    a.large = split.m_L;
    a.small = split.t;
    const int m = a.large, t = a.small, n = g.m;
    const std::size_t nm = static_cast<std::size_t>(m);
    const std::size_t nn = static_cast<std::size_t>(n);
    const int threads = team.threads(), units = ssor_units(m);
    const Geometry& pair = split.g2;
    const Transpose& tr = pair.tr[0];
    const std::size_t base = rep.bytes + rep.apply_extra;
    if (base > cfg.memory_budget || rep.split_bytes > cfg.memory_budget - base) return "memory_budget";
    const long double available = cfg.memory_budget - base - rep.split_bytes;
    const long double steady =
        4096.0L + 120.0L * nn + 8.0L * (nm * t + t * t + 3.0L * nn * width +
        static_cast<long double>(units) * t * width + 2.0L * ssor_units(n) * width);
    const long double scratch = 12.0L * nm * threads + threads * 256.0L;
    if (steady + scratch > available) return "memory_budget";

    ProfileLaps laps(cfg.profile_setup);
    Buffer<std::int64_t> raw_ptr;
    Buffer<int> degree;
    raw_ptr.allocate(nm + 1);
    degree.allocate(nm);
    raw_ptr[0] = 0;
    team.run(units, [&](int unit) {
        const int lo = unit * kSsorUnit, hi = lo + std::min(kSsorUnit, m - lo);
        for (int i = lo; i < hi; ++i) {
            std::int64_t count = 0;
            for (int a = tr.ptr[i]; a < tr.ptr[i + 1]; ++a) {
                const int l = tr.seg[a];
                count += pair.cell_ptr[l + 1] - pair.cell_ptr[l] - 1;
            }
            raw_ptr[i + 1] = count;
        }
    });
    for (int i = 0; i < m; ++i) raw_ptr[i + 1] += raw_ptr[i];
    const std::int64_t raw = raw_ptr[m];
    laps.lap(rep.ssor.pair_count_seconds);
    if (raw <= 0 || raw > 120000000) return "pair_work";
    // Automatic admission can also use the sparse-segment bound. Keep the
    // check on actual expanded pairs (and the same hard work and byte limits).
    if (cfg.auto_ssor && raw > 2LL * g.C_op) return "pair_work";
    const long double raw_bytes = 12.0L * raw;
    if (steady + scratch + raw_bytes > available) return "memory_budget";
    Buffer<int> raw_cols;
    Buffer<double> raw_values;
    raw_cols.allocate(static_cast<std::size_t>(raw));
    raw_values.allocate(static_cast<std::size_t>(raw));
    {
        Buffer<int> seen;
        Buffer<double> sum;
        seen.allocate(nm * threads);
        sum.allocate(nm * threads);
        team.run(threads, [&](int slot) {
            const auto off = static_cast<std::size_t>(slot) * nm;
            std::fill_n(seen.data() + off, m, -1);
        });
        auto expand = [&](auto weighted) { team.run(units, [&](int unit) {
            const std::size_t slot = static_cast<std::size_t>(thread_slot()) * nm;
            int* marks = seen.data() + slot;
            double* totals = sum.data() + slot;
            const int lo = unit * kSsorUnit, hi = lo + std::min(kSsorUnit, m - lo);
            for (int i = lo; i < hi; ++i) {
                int* cols = raw_cols.data() + raw_ptr[i];
                double* vals = raw_values.data() + raw_ptr[i];
                int count = 0;
                for (int e = tr.ptr[i]; e < tr.ptr[i + 1]; ++e) {
                    const int l = tr.seg[e];
                    const auto mi = [&] {
                        if constexpr (decltype(weighted)::value) return tr.cw[e];
                        else return static_cast<std::int64_t>(tr.mult[e]);
                    }();
                    const double inv = -g.seg_inv[l];
                    for (int c = pair.cell_ptr[l]; c < pair.cell_ptr[l + 1]; ++c) {
                        const int j = pair.cc[0][c];
                        if (j == i) continue;
                        if (marks[j] != i) {
                            marks[j] = i;
                            totals[j] = 0.0;
                            cols[count++] = j;
                        }
                        if constexpr (decltype(weighted)::value) totals[j] += (mi * pair.cw[c]) * inv;
                        else totals[j] += static_cast<double>(mi * pair.mult[c]) * inv;
                    }
                }
                std::sort(cols, cols + count);
                for (int j = 0; j < count; ++j) vals[j] = totals[cols[j]];
                degree[i] = count;
            }
        }); };
        if (pair.cw != nullptr) expand(std::true_type{});  // build_graph
        else expand(std::false_type{});
    }

    long long edges = 0;
    int max_degree = 0;
    for (int i = 0; i < m; ++i) {
        edges += degree[i];
        max_degree = std::max(max_degree, degree[i]);
    }
    if (edges <= 0 || edges > 30000000 || (edges & 1LL) != 0) return "graph_size";
    const long double peak = steady + raw_bytes + std::max(scratch, 12.0L * edges);
    if (peak > available) return "memory_budget";
    rep.ssor.extra_bytes = static_cast<std::size_t>(std::ceil(peak));
    rep.ssor.edges = edges / 2;
    laps.lap(rep.ssor.expand_seconds);

    // Greedy coloring in degree order. Ties use the original compact codes.
    // The dependency graph of each triangular solve is the coloring, not
    // the requested team size.
    std::vector<int> order(nm), color(cfg.ssor_setup ? 0 : nm, -1), mark(static_cast<std::size_t>(max_degree) + 1, -1);
    std::vector<int> count(static_cast<std::size_t>(max_degree) + 1, 0), perm(nm);
    std::vector<unsigned char> tone(cfg.ssor_setup ? nm : 0, 255);
    // Degree is bounded by the number of vertices. Reuse the colour counters
    // for a stable descending bucket order, including ties on the compact ID.
    for (int i = 0; i < m; ++i) ++count[degree[i]];
    int start = 0;
    for (int d = max_degree; d >= 0; --d) {
        const int size = count[d];
        count[d] = start;
        start += size;
    }
    for (int i = 0; i < m; ++i) order[count[degree[i]]++] = i;
    std::fill(count.begin(), count.end(), 0);
    laps.lap(rep.ssor.degree_order_seconds);
    int colors = 0;
    bool wide = false;
    if (cfg.ssor_setup) {
        int k = ssor_byte_colours(order, degree, raw_ptr, raw_cols, tone, count, colors);
        wide = k < m;
        if (wide) {
            for (int i = 0; i < m; ++i) perm[i] = tone[i] == 255 ? -1 : tone[i];
        }
        for (; k < m; ++k) {
            const int i = order[k];
            const int* cols = raw_cols.data() + raw_ptr[i];
            for (int e = 0; e < degree[i]; ++e) {
                const int current = perm[cols[e]];
                if (current >= 0) mark[current] = i;
            }
            int c = 0;
            while (mark[c] == i) ++c;
            perm[i] = c;
            ++count[c];
            colors = std::max(colors, c + 1);
        }
    } else {
        for (int i : order) {
            const int* cols = raw_cols.data() + raw_ptr[i];
            for (int e = 0; e < degree[i]; ++e) {
                const int current = color[cols[e]];
                if (current >= 0) mark[current] = i;
            }
            int c = 0;
            while (mark[c] == i) ++c;
            color[i] = c;
            ++count[c];
            colors = std::max(colors, c + 1);
        }
    }
    rep.ssor.setup_used = cfg.ssor_setup;
    rep.ssor.setup_wide = wide;
    rep.ssor.colors = colors;
    laps.lap(rep.ssor.coloring_seconds);
    a.color_ptr.resize(static_cast<std::size_t>(colors) + 1);
    for (int c = 0; c < colors; ++c) a.color_ptr[c + 1] = a.color_ptr[c] + count[c];
    std::copy_n(a.color_ptr.data(), colors, count.data());
    a.original.allocate(nn);
    if (cfg.ssor_setup) {
        for (int i = 0; i < m; ++i) {
            // Each colour is read only at its own index, before that index is overwritten.
            const int c = wide ? perm[i] : tone[i];
            const int pos = count[c]++;
            perm[i] = pos;
            a.original[pos] = split.off_L + i;
        }
    } else {
        for (int i = 0; i < m; ++i) {
            const int pos = count[color[i]]++;
            perm[i] = pos;
            a.original[pos] = split.off_L + i;
        }
    }
    for (int s = 0; s < t; ++s) a.original[m + s] = split.short_at != nullptr ? split.short_at[s] : split.off_S + s;
    laps.lap(rep.ssor.color_order_seconds);

    a.row_ptr.allocate(nm + 1);
    a.lower_end.allocate(nm);
    a.neighbour.allocate(static_cast<std::size_t>(edges));
    a.value.allocate(static_cast<std::size_t>(edges));
    a.scale.allocate(nn);
    a.middle.allocate(nn);
    // On thin panels the firm-by-period block is mostly zero. Keep the
    // compact period order and omit exact zeros only. A 75% density cap
    // pays for the byte indices within the dense reservation above.
    static_assert(kSsorMaxShort <= 256, "period index must fit into a byte");
    const std::size_t dense_size = nm * t;
    if (t > kSplitMaxShort || rep.split_cost > 0.8) {
        a.border_ptr.allocate(nm + 1);
        a.border_ptr[0] = 0;
        team.run(units, [&](int unit) {
            const int lo = unit * kSsorUnit, hi = lo + std::min(kSsorUnit, m - lo);
            for (int i = lo; i < hi; ++i) {
                const auto old = static_cast<std::size_t>(a.original[i] - split.off_L) * t;
                std::size_t nnz = 0;
                for (int j = 0; j < t; ++j) nnz += split.border[old + j] != 0.0;
                a.border_ptr[i + 1] = nnz;
            }
        });
        for (int i = 0; i < m; ++i) a.border_ptr[i+1] += a.border_ptr[i];
        if (a.border_ptr[m] <= dense_size - (dense_size + 3) / 4)
            a.border_col.allocate(a.border_ptr[m]);
        else
            a.border_ptr.release();
    }
    rep.ssor.sparse_border = a.border_ptr.data() != nullptr;
    rep.ssor.border_terms = rep.ssor.sparse_border ? a.border_ptr[m] : dense_size;
    rep.ssor.short_levels = t;
    a.border.allocate(rep.ssor.border_terms);
    a.short_block.allocate(static_cast<std::size_t>(t) * t);
    a.row_ptr[0] = 0;
    for (int i = 0; i < m; ++i) a.row_ptr[i + 1] = a.row_ptr[i] + degree[a.original[i] - split.off_L];
    for (int i = 0; i < n; ++i) {
        const double diagonal = g.diag[a.original[i]];
        if (!finite(diagonal) || diagonal < 0.0) return "diagonal";
        a.scale[i] = diagonal > 0.0 ? 1.0 / std::sqrt(diagonal) : 0.0;
    }
    team.run(units, [&](int unit) {
        const int lo = unit * kSsorUnit, hi = lo + std::min(kSsorUnit, m - lo);
        for (int i = lo; i < hi; ++i) {
            const int old = a.original[i] - split.off_L;
            const int* cols = raw_cols.data() + raw_ptr[old];
            const double* vals = raw_values.data() + raw_ptr[old];
            int left = a.row_ptr[i], right = a.row_ptr[i + 1];
            for (int e = 0; e < degree[old]; ++e) {
                const int j = perm[cols[e]];
                const int at = j < i ? left++ : --right;
                a.neighbour[at] = j;
                a.value[at] = vals[e] * (a.scale[i] * a.scale[j]);
            }
            a.lower_end[i] = left;
        }
    });
    raw_cols.release();
    raw_values.release();
    raw_ptr.release();
    laps.lap(rep.ssor.neighbours_seconds);
    plan_ssor_sweeps(a, team, steady + 12.0L * edges, available, rep);
    laps.lap(rep.ssor.schedule_seconds);

    // Positive diagonal incomplete factor of the unit-scaled Laplacian.
    // With no new fill, its correction depends only on earlier colors.
    Buffer<double> inv_pivot;
    inv_pivot.allocate(nm);
#ifdef _OPENMP
#pragma omp parallel num_threads(threads) if (threads > 1)
#endif
    {
        auto pivot = [&](int i) {
            double sum_sq = 0.0;
            for (int e = a.row_ptr[i]; e < a.lower_end[i]; ++e) {
                const double v = a.value[e];
                sum_sq += (v * v) * inv_pivot[a.neighbour[e]];
            }
            inv_pivot[i] = 1.0 / std::max(0.0625, 1.0 - sum_sq);
        };
        for (int c = 0; c < a.parallel_colors; ++c)
            ssor_parallel_color(a, c, a.forward_bounds, pivot);
        if (a.parallel_colors < colors) {
#ifdef _OPENMP
#pragma omp single
#endif
            { for (int i = a.color_ptr[a.parallel_colors]; i < m; ++i) pivot(i); }
        }
    }
    // The pivot above is in normalized coordinates. Retain the original
    // diagonal to construct the middle term of the exact congruence.
    laps.lap(rep.ssor.pivots_seconds);
    team.run(units, [&](int unit) {
        const int lo = unit * kSsorUnit, hi = lo + std::min(kSsorUnit, m - lo);
        for (int i = lo; i < hi; ++i) inv_pivot[i] = std::sqrt(inv_pivot[i]);
    });
    team.run(units, [&](int unit) {
        const int lo = unit * kSsorUnit, hi = lo + std::min(kSsorUnit, m - lo);
        for (int i = lo; i < hi; ++i) {
            for (int e = a.row_ptr[i]; e < a.row_ptr[i + 1]; ++e)
                a.value[e] *= inv_pivot[i] * inv_pivot[a.neighbour[e]];
            a.scale[i] *= inv_pivot[i];
            a.middle[i] = g.diag[a.original[i]] * (a.scale[i] * a.scale[i]) - 2.0;
            const auto old = static_cast<std::size_t>(a.original[i] - split.off_L) * t;
            if (a.border_ptr.data()) {
                auto at = a.border_ptr[i];
                for (int j = 0; j < t; ++j) {
                    if (split.border[old + j] == 0.0) continue;
                    a.border_col[at] = static_cast<std::uint8_t>(j);
                    a.border[at++] = split.border[old + j] * (a.scale[i] * a.scale[m + j]);
                }
            } else {
                for (int j = 0; j < t; ++j)
                    a.border[static_cast<std::size_t>(i) * t + j] =
                        split.border[old + j] * (a.scale[i] * a.scale[m + j]);
            }
        }
    });
    for (int i = 0; i < t; ++i) {
        a.middle[m + i] = g.diag[a.original[m + i]] * (a.scale[m + i] * a.scale[m + i]) - 2.0;
        for (int j = 0; j < t; ++j)
            a.short_block[static_cast<std::size_t>(i) * t + j] =
                split.short_block[static_cast<std::size_t>(i) * t + j] * (a.scale[m + i] * a.scale[m + j]);
    }
    laps.lap(rep.ssor.scale_seconds);
    a.solution.allocate(nn * width);
    a.backward_work.allocate(nn * width);
    a.sums.allocate(static_cast<std::size_t>(ssor_units(n)) * width);
    a.border_sums.allocate(static_cast<std::size_t>(units) * t * width);
    a.used_workers.assign(static_cast<std::size_t>(threads), 0);
    laps.lap(rep.ssor.workspace_seconds);
    return "ready";
}

// Every worker in the solve's parallel region calls these sweeps. Each
// color is independent, and only the short triangular block is serial.
template <int W>
inline void ssor_subtract(double* dst, double a, const double* src) {
    for (int w = 0; w < W; ++w) dst[w] -= a * src[w];
}

template <int W>
inline void ssor_backward(const Ssor& a, const double* rhs, double* out, bool& useful) {
    const int m = a.large, t = a.small;
    auto row = [&](int i) {
        const auto at = static_cast<std::size_t>(i) * W;
        double local[W];
        std::copy_n(rhs + at, W, local);
        if (a.border_ptr.data()) {
            for (auto j = a.border_ptr[i]; j < a.border_ptr[i+1]; ++j)
                ssor_subtract<W>(local, a.border[j], out + static_cast<std::size_t>(m + a.border_col[j]) * W);
        } else {
            const double* border = a.border.data() + static_cast<std::size_t>(i) * t;
            for (int s = 0; s < t; ++s)
                ssor_subtract<W>(local, border[s], out + static_cast<std::size_t>(m + s) * W);
        }
        for (int e = a.lower_end[i]; e < a.row_ptr[i + 1]; ++e)
            ssor_subtract<W>(local, a.value[e], out + static_cast<std::size_t>(a.neighbour[e]) * W);
        std::copy_n(local, W, out + at);
    };
#ifdef _OPENMP
#pragma omp master
#endif
    {
        for (int s = t - 1; s >= 0; --s) {
            const auto i = static_cast<std::size_t>(m + s) * W;
            double* y = out + i;
            std::copy_n(rhs + i, W, y);
            for (int j = s + 1; j < t; ++j)
                ssor_subtract<W>(y, a.short_block[static_cast<std::size_t>(s) * t + j],
                                 out + static_cast<std::size_t>(m + j) * W);
        }
        for (int c = static_cast<int>(a.color_ptr.size()) - 2; c >= a.parallel_colors; --c)
            for (int i = a.color_ptr[c]; i < a.color_ptr[c + 1]; ++i) row(i);
        useful |= a.color_ptr[a.parallel_colors] < m;
    }
#ifdef _OPENMP
#pragma omp barrier
#endif
    for (int color = a.parallel_colors - 1; color >= 0; --color)
        useful |= ssor_parallel_color(a, color, a.backward_bounds, row);
}

template <int W, bool Initial>
inline void ssor_forward(Ssor& a, const double* rhs, const double* back, const bool* active, double* out, bool& useful) {
    const int m = a.large, t = a.small, units = ssor_units(m);
    const auto stride = static_cast<std::size_t>(t) * W;
    auto load = [&](int i, double* local) {
        const auto at = static_cast<std::size_t>(Initial ? a.original[i] : i) * W;
        if constexpr (Initial) {
            for (int w = 0; w < W; ++w) local[w] = active[w] ? a.scale[i] * rhs[at + w] : 0.0;
        } else {
            for (int w = 0; w < W; ++w) local[w] = rhs[at + w] + a.middle[i] * back[at + w];
        }
    };
    auto row = [&](int i) {
        double local[W];
        load(i, local);
        for (int e = a.row_ptr[i]; e < a.lower_end[i]; ++e)
            ssor_subtract<W>(local, a.value[e], out + static_cast<std::size_t>(a.neighbour[e]) * W);
        std::copy_n(local, W, out + static_cast<std::size_t>(i) * W);
    };
    for (int color = 0; color < a.parallel_colors; ++color)
        useful |= ssor_parallel_color(a, color, a.forward_bounds, row);
    if (a.color_ptr[a.parallel_colors] < m) {
#ifdef _OPENMP
#pragma omp master
#endif
        {
            useful = true;
            for (int i = a.color_ptr[a.parallel_colors]; i < m; ++i) row(i);
        }
#ifdef _OPENMP
#pragma omp barrier
#endif
    }
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for (int u = 0; u < units; ++u) {
        double* partial = a.border_sums.data() + static_cast<std::size_t>(u) * stride;
        std::fill_n(partial, stride, 0.0);
        const int lo = u * kSsorUnit, hi = lo + std::min(kSsorUnit, m - lo);
        for (int i = lo; i < hi; ++i) {
            const double* y = out + static_cast<std::size_t>(i) * W;
            if (a.border_ptr.data()) {
                for (auto j = a.border_ptr[i]; j < a.border_ptr[i+1]; ++j)
                    ssor_subtract<W>(partial + a.border_col[j] * W, a.border[j], y);
            } else {
                const double* border = a.border.data() + static_cast<std::size_t>(i) * t;
                for (int s = 0; s < t; ++s)
                    ssor_subtract<W>(partial + s * W, border[s], y);
            }
        }
    }
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for (int s = 0; s < t; ++s) {
        double local[W];
        load(m + s, local);
        for (int u = 0; u < units; ++u) {
            const double* p = a.border_sums.data() + static_cast<std::size_t>(u) * stride + s * W;
            for (int w = 0; w < W; ++w) local[w] += p[w];
        }
        std::copy_n(local, W, out + static_cast<std::size_t>(m + s) * W);
    }
#ifdef _OPENMP
#pragma omp master
#endif
    {
        for (int s = 0; s < t; ++s) {
            double* y = out + static_cast<std::size_t>(m + s) * W;
            for (int j = 0; j < s; ++j)
                ssor_subtract<W>(y, a.short_block[static_cast<std::size_t>(s) * t + j],
                                 out + static_cast<std::size_t>(m + j) * W);
        }
    }
#ifdef _OPENMP
#pragma omp barrier
#endif
}

// The residual of the reduced system that the recurrence carries: r = C^-1 G rhat, in the positions of the sweeps. Every
// worker of the solve's region calls it; no row waits for another.
template <int W>
inline void ssor_residual(Ssor& a, const double* rhat, double* out) {
    const int m = a.large, t = a.small, units = ssor_units(m);
    const auto stride = static_cast<std::size_t>(t) * W;
    auto unscale = [&](int i, const double* local) {
        const double by = a.scale[i] > 0.0 ? 1.0 / a.scale[i] : 0.0;
        for (int w = 0; w < W; ++w) out[static_cast<std::size_t>(i) * W + w] = by * local[w];
    };
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for (int u = 0; u < units; ++u) {
        double* partial = a.border_sums.data() + static_cast<std::size_t>(u) * stride;
        std::fill_n(partial, stride, 0.0);
        const int lo = u * kSsorUnit, hi = lo + std::min(kSsorUnit, m - lo);
        for (int i = lo; i < hi; ++i) {
            const double* own = rhat + static_cast<std::size_t>(i) * W;
            double local[W];
            std::copy_n(own, W, local);
            for (int e = a.row_ptr[i]; e < a.lower_end[i]; ++e)
                ssor_subtract<W>(local, -a.value[e], rhat + static_cast<std::size_t>(a.neighbour[e]) * W);
            unscale(i, local);
            if (a.border_ptr.data()) {
                for (auto j = a.border_ptr[i]; j < a.border_ptr[i + 1]; ++j)
                    ssor_subtract<W>(partial + a.border_col[j] * W, -a.border[j], own);
            } else {
                const double* border = a.border.data() + static_cast<std::size_t>(i) * t;
                for (int s = 0; s < t; ++s) ssor_subtract<W>(partial + s * W, -border[s], own);
            }
        }
    }
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for (int s = 0; s < t; ++s) {
        double local[W];
        std::copy_n(rhat + static_cast<std::size_t>(m + s) * W, W, local);
        for (int u = 0; u < units; ++u) {
            const double* p = a.border_sums.data() + static_cast<std::size_t>(u) * stride + s * W;
            for (int w = 0; w < W; ++w) local[w] += p[w];
        }
        for (int j = 0; j < s; ++j)
            ssor_subtract<W>(local, -a.short_block[static_cast<std::size_t>(s) * t + j],
                             rhat + static_cast<std::size_t>(m + j) * W);
        unscale(m + s, local);
    }
}

template <int W, class Body>
inline void ssor_rows(int n, int units, double* sums, const Body& body) {
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
    for (int u = 0; u < units; ++u) {
        double local[W]{};
        const int lo = u * kSsorUnit, hi = lo + std::min(kSsorUnit, n - lo);
        for (int i = lo; i < hi; ++i) body(static_cast<std::size_t>(i) * W, local);
        std::copy_n(local, W, sums + static_cast<std::size_t>(u) * W);
    }
}

template <int W>
inline void ssor_reduce(const double* sums, int units, double* out) {
    std::fill_n(out, W, 0.0);
    for (int u = 0; u < units; ++u)
        for (int w = 0; w < W; ++w) out[w] += sums[static_cast<std::size_t>(u) * W + w];
}

// CG in y = G' C^-1 x, where B = C S C = D + L + L' and G = I + L.
// For t = G^-T p, the product is t + G^-1[p + (D - 2I)t]. The original
// operator is still applied to the recovered x at each D10 checkpoint.
template <int W>
#if defined(_MSC_VER)
__declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
inline Decline run_ssor(const Config& cfg, const Geometry& g, const Team& team, Work& work,
                       double* x, double* r, double* p, double* q, double* scratch, Lane* lanes,
                       int width, int& step, Report& rep) {
    Ssor& a = *work.ssor;
    const int n = g.m, units = ssor_units(n), threads = team.threads();
    const std::size_t size = static_cast<std::size_t>(n) * W;
    auto& status = rep.ssor;
#ifdef _OPENMP
    if (threads > 1 && omp_in_parallel()) { status.reason = "nested_team"; return Decline::Ssor; }
#endif
    const auto start = std::chrono::steady_clock::now();
    double* const y = a.solution.data();
    double* const back = a.backward_work.data();
    double* const sums = a.sums.data();
    const double* const rhs = work.g.data();
    bool active[W]{};
    double rho[W]{}, alpha[W]{}, beta[W]{};
    double best[W], prev[W], last[W];
    std::fill_n(best, W, kInf);
    std::fill_n(prev, W, kInf);
    std::fill_n(last, W, kInf);
    int slow = 0;  // batches in a row beyond kSsorMost
    for (int w = 0; w < width; ++w) {
        active[w] = lanes[w].active;
        lanes[w].s2 = lanes[w].w2;
    }
    // With weights a column stops as in run_group: weighted_chat and weighted_moments read its residual too.
    const bool weighted = g.cw != nullptr;
    double diagonal[W]{};
    auto weigh = [&](const double* residual, double* square) {
        weighted_chat<W>(g, team, work, residual, square);
        lane_sums<W, 1>(n, team, work, diagonal, [&](int i, double* acc) {
            const std::size_t at = static_cast<std::size_t>(i) * W;
            for (int w = 0; w < W; ++w) acc[w] += (g.minv[static_cast<std::size_t>(i)] * residual[at + w]) * residual[at + w];
        });
    };
    auto met = [&](int w, double square) {
        Lane& lane = lanes[w];
        lane.chat = std::sqrt(square) / lane.denom;
        if (weighted) lane.moments = weighted_moments(cfg, lane, diagonal[w], std::sqrt(std::max(0.0, lane.s2)));
        return finite(lane.chat) && lane.chat <= cfg.chat_stop && lane.moments <= 1.0;
    };
    auto level = [&](const Lane& lane) { return weighted ? std::max(lane.chat, lane.moments * cfg.chat_stop) : lane.chat; };
    lane_sums<W, 1>(n, team, work, rho, [&](int i, double* acc) {
        const std::size_t at = static_cast<std::size_t>(i) * W;
        for (int w = 0; w < W; ++w) acc[w] += rhs[at + w] * rhs[at + w];
    });
    if (weighted) weigh(rhs, rho);
    for (int w = 0; w < width; ++w) {
        if (!active[w]) continue;
        if (met(w, rho[w])) {
            active[w] = lanes[w].active = false;
            lanes[w].stop = Stop::Chat;
        }
    }
    auto pending = [&]() { return std::any_of(active, active + width, [](bool live) { return live; }); };
    if (!pending()) {
        std::fill_n(x, size, 0.0);
        return Decline::None;
    }
    bool restart = true;
    const double* source = rhs;
    Buffer<double> replaced;
    const int refresh = std::max(1, cfg.refresh_period);
    const int stall = std::max(1, cfg.stall_window);
    auto finish = [&](const char* reason, Decline failure) {
        status.reason = reason;
        status.iterations = std::max(status.iterations, step);
        status.solve_seconds += seconds_since(start);
        return failure;
    };
    while (pending()) {
        if (step >= cfg.max_iter) return finish("ceiling", Decline::Ceiling);
        const int to_refresh = refresh - step % refresh;
        const int wave = std::min(std::min(8, to_refresh), cfg.max_iter - step);
        bool bad = false;
        bool bad_lane[W]{};
        double dot[W]{};
        // The original operator is applied only where it may stop a column (kSsorNear), restart the recurrence or end it.
        bool confirm = step + wave >= cfg.max_iter || (step + wave) % refresh == 0 || (step + wave) % stall == 0;
        if (cfg.hooks.begin != nullptr) cfg.hooks.begin(cfg.hooks.context, threads);
#ifdef _OPENMP
#pragma omp parallel num_threads(threads) if (threads > 1)
#endif
        {
            bool useful = false;
            if (restart) {
                ssor_forward<W, true>(a, source, nullptr, active, r, useful);
                ssor_rows<W>(n, units, sums, [&](std::size_t at, double* local) {
                    for (int w = 0; w < W; ++w) {
                        if (step == 0) y[at + w] = 0.0;
                        p[at + w] = r[at + w];
                        local[w] += r[at + w] * r[at + w];
                    }
                });
#ifdef _OPENMP
#pragma omp master
#endif
                { ssor_reduce<W>(sums, units, rho); }
#ifdef _OPENMP
#pragma omp barrier
#endif
            }
            for (int it = 0; it < wave; ++it) {
                ssor_backward<W>(a, p, back, useful);
                ssor_forward<W, false>(a, p, back, active, q, useful);
                ssor_rows<W>(n, units, sums, [&](std::size_t at, double* local) {
                    for (int w = 0; w < W; ++w)
                        local[w] += p[at + w] * (back[at + w] + q[at + w]);
                });
#ifdef _OPENMP
#pragma omp master
#endif
                {
                    ++status.products;
                    ssor_reduce<W>(sums, units, dot);
                    for (int w = 0; w < width; ++w) {
                        if (!active[w]) continue;
                        if (!finite(dot[w]) || !finite(rho[w]) || !(dot[w] > 0.0) || !(rho[w] > 0.0)) {
                            bad_lane[w] = bad = true;
                        } else {
                            alpha[w] = rho[w] / dot[w];
                            if (!finite(alpha[w])) bad_lane[w] = bad = true;
                        }
                    }
                    if (!bad) {
                        ++step;
                        for (int w = 0; w < width; ++w)
                            if (active[w]) lanes[w].s2 -= alpha[w] * rho[w];
                    }
                }
#ifdef _OPENMP
#pragma omp barrier
#endif
                if (bad) break;
                ssor_rows<W>(n, units, sums, [&](std::size_t at, double* local) {
                    for (int w = 0; w < W; ++w) {
                        if (active[w]) {
                            y[at + w] += alpha[w] * p[at + w];
                            r[at + w] -= alpha[w] * (back[at + w] + q[at + w]);
                            local[w] += r[at + w] * r[at + w];
                        }
                    }
                });
#ifdef _OPENMP
#pragma omp master
#endif
                {
                    ssor_reduce<W>(sums, units, dot);
                    for (int w = 0; w < W; ++w) {
                        beta[w] = active[w] ? dot[w] / rho[w] : 0.0;
                        rho[w] = dot[w];
                        if (!finite(beta[w]) || !finite(dot[w])) bad_lane[w] = bad = true;
                    }
                }
#ifdef _OPENMP
#pragma omp barrier
#endif
                if (bad) break;
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                for (int i = 0; i < n; ++i) {
                    const auto at = static_cast<std::size_t>(i) * W;
                    for (int w = 0; w < W; ++w)
                        p[at + w] = active[w] ? r[at + w] + beta[w] * p[at + w] : 0.0;
                }
            }
            if (!bad && !confirm) {
                ssor_residual<W>(a, r, back);
                ssor_rows<W>(n, units, sums, [&](std::size_t at, double* local) {
                    for (int w = 0; w < W; ++w) local[w] += back[at + w] * back[at + w];
                });
#ifdef _OPENMP
#pragma omp master
#endif
                {
                    ssor_reduce<W>(sums, units, dot);
                    for (int w = 0; w < width; ++w)
                        if (active[w]) lanes[w].chat = std::sqrt(dot[w]) / lanes[w].denom;
                }
#ifdef _OPENMP
#pragma omp barrier
#endif
                if (weighted) ssor_rows<W>(n, units, sums, [&](std::size_t at, double* local) {
                    const double inverse = g.minv[static_cast<std::size_t>(a.original[at / W])];
                    for (int w = 0; w < W; ++w) local[w] += (inverse * back[at + w]) * back[at + w];
                });
#ifdef _OPENMP
#pragma omp master
#endif
                {
                    if (weighted) ssor_reduce<W>(sums, units, dot);
                    for (int w = 0; w < width; ++w) {
                        if (!active[w]) continue;
                        Lane& lane = lanes[w];
                        if (weighted) lane.moments = weighted_moments(cfg, lane, dot[w], std::sqrt(std::max(0.0, lane.s2)));
                        if (!(lane.chat > kSsorNear * cfg.chat_stop) && !(lane.moments > kSsorNear)) confirm = true;
                    }
                }
#ifdef _OPENMP
#pragma omp barrier
#endif
            }
            const bool recover = bad || confirm;
            if (recover) ssor_backward<W>(a, y, back, useful);
#ifdef _OPENMP
#pragma omp master
#endif
            {
#ifdef _OPENMP
                status.threads = std::max(status.threads, omp_get_num_threads());
#else
                status.threads = 1;
#endif
            }
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (int i = 0; i < (recover ? n : 0); ++i) {
                const auto at = static_cast<std::size_t>(i) * W;
                const auto dest = static_cast<std::size_t>(a.original[i]) * W;
                for (int w = 0; w < W; ++w) x[dest + w] = a.scale[i] * back[at + w];
            }
            if (useful) {
                a.used_workers[static_cast<std::size_t>(thread_slot())] = 1;
                if (cfg.hooks.observe != nullptr) cfg.hooks.observe(cfg.hooks.context);
            }
        }
        if (cfg.hooks.end != nullptr) cfg.hooks.end(cfg.hooks.context);
        status.workers = static_cast<int>(std::count(a.used_workers.begin(), a.used_workers.end(), 1));
        status.iterations = std::max(status.iterations, step);
        restart = false;
        // `last` starts unknown (kInf), so that the first batch counts for neither.
        auto far = [&]() {
            bool any = false;
            for (int w = 0; w < width; ++w) {
                if (!active[w]) continue;
                const double now = level(lanes[w]), rate = std::log(last[w] / now) / wave;
                if (!(now > cfg.chat_stop) || last[w] == kInf) { last[w] = now; continue; }
                any = any || !(rate > 0.0) || step + std::log(now / cfg.chat_stop) / rate > kSsorMost;
                last[w] = now;
            }
            slow = any ? slow + 1 : 0;
            return cfg.auto_ssor && slow >= 2;
        };
        if (!bad && !confirm) {
            for (int w = 0; w < width; ++w)
                if (active[w]) best[w] = std::min(best[w], level(lanes[w]));
            if (far()) return finish("slow", Decline::Stall);
            continue;
        }
        const auto confirm_start = std::chrono::steady_clock::now();
        apply_operator<W>(g, team, x, q, scratch, work);
        ++status.confirmations;
        restart = bad || (step > 0 && step % refresh == 0);
        const bool keep = restart || weighted;
        if (keep && replaced.data() == nullptr) replaced.allocate(size);
        lane_sums<W, 1>(n, team, work, dot, [&](int i, double* local) {
            const auto at = static_cast<std::size_t>(i) * W;
            for (int w = 0; w < W; ++w) {
                const double v = active[w] ? rhs[at + w] - q[at + w] : 0.0;
                local[w] += v * v;
                if (keep) replaced[at + w] = v;
            }
        });
        if (weighted) weigh(replaced.data(), dot);
        status.confirm_seconds += seconds_since(confirm_start);
        source = replaced.data();
        bool stopped_lane = false;
        for (int w = 0; w < width; ++w) {
            if (!active[w]) continue;
            Lane& lane = lanes[w];
            const bool stop = met(w, dot[w]);
            if (!finite(lane.chat)) return finish("nonfinite", Decline::NonFinite);
            if (stop) {
                lane.stop = Stop::Chat;
                lane.active = active[w] = false;
                lane.iterations = step;
                stopped_lane = true;
            } else {
                best[w] = std::min(best[w], level(lane));
                if (step > 0 && step % stall == 0) {
                    if (best[w] > 0.5 * prev[w]) return finish("stall", Decline::Stall);
                    prev[w] = best[w];
                    best[w] = kInf;
                }
            }
        }
        // Clear the directions of the converged lanes before the next wave.
        if (!restart && stopped_lane && pending()) team.run(units, [&](int u) {
            const int lo = u * kSsorUnit, hi = lo + std::min(kSsorUnit, n - lo);
            for (int i = lo; i < hi; ++i)
                for (int w = 0; w < W; ++w)
                    if (!active[w]) p[static_cast<std::size_t>(i) * W + w] = 0.0;
        });
        if (cfg.force_decline_iterate) return finish("forced", Decline::Forced);
        for (int w = 0; w < width; ++w)
            if (active[w] && bad_lane[w]) return finish("curvature", Decline::Breakdown);
        if (far()) return finish("slow", Decline::Stall);
    }
    return finish("solved", Decline::None);
}

}  // namespace internal

#endif
