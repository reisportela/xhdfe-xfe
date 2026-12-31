// The reduced tier of a weighted fit (24dec2026). Included by reduced_schur_pcg.hpp inside namespace internal, after the
// functions of unit weights and before run_group.
//
// The system is that of min sum_i w_i (v_i - sum_b a_b[f_b(i)])^2 with the effect e eliminated. With u_c the sum of the
// remaining effects at cell c, W_l the weight of segment l and w_c that of the cell,
//   (S x)_j = sum_l sum_{c in l, j in c} w_c (u_c - t_l),   t_l = (sum_{c in l} w_c u_c) / W_l.
// Each function is the weighted twin of one of the functions of unit weights, which keep their text: a fit without
// weights runs the code it ran before. The weights are positive and finite, and enter multiplied by a power of two
// (Problem::weight_scale), so that weights times 2^k give the same bits. Whether a level is null is always read from
// counts of rows, never from a difference of weights.

constexpr int kWeightedEffects = 16;  // the remaining effects these loops hold; more: the attempt declines
constexpr int kWeightedStats = 6;     // kStats, then sum w v^2
// The most a level may weigh against S_jj. The rounding error of (S x)_j is about 2^-52 W_j |x|, so each pass over the
// residuals (Config::weighted_passes) divides it by at least 2^12 up to here; the other routes serve the rest.
constexpr double kWeightedSpread = 1099511627776.0;  // 2^40

inline double row_weight(const Problem& p, int row) noexcept { return p.weights[row] * p.weight_scale; }

// whole - part, both double-double, rounded to a double: exact to 2^-100 of `whole`, however close the two are.
RPCG_EXACT_FP inline double mass_difference(const DoubleDouble& whole, const DoubleDouble& part) noexcept {
    RPCG_EXACT_FP_BODY
    double s = 0.0, e = 0.0;
    exact_two_sum(whole.hi, -part.hi, s, e);
    return s + (e + (whole.lo - part.lo));
}

// w_lj (W_l - w_lj) / W_l, the term of segment l in S_jj.
RPCG_EXACT_FP inline double diagonal_term(const DoubleDouble& whole, const DoubleDouble& part) noexcept {
    RPCG_EXACT_FP_BODY
    return (part.hi / whole.hi) * mass_difference(whole, part);
}

// The same term with weights of one.
inline double plain_term(long long rows, long long whole) noexcept {
    return static_cast<double>(rows) * static_cast<double>(whole - rows) / static_cast<double>(whole);
}

// The weights of the cells of a geometry without merged cells (one cell per row, in segment order), those of the
// segments, 1/W_l and the norm of the weights. build_geometry has written the weights of merged cells.
inline void weigh_segments(const Problem& p, Geometry& g, const Team& team, int blocks,
                           std::vector<DoubleDouble>& segment) {
    const int n = p.n;
    const int parts = std::max(1, std::min(blocks, n));
    std::vector<double> square(static_cast<std::size_t>(parts), 0.0), plain(static_cast<std::size_t>(parts), 0.0);
    if (!g.merged) g.cw_own.allocate(static_cast<std::size_t>(n));
    team.run(parts, [&](int b) {
        const int i0 = static_cast<int>(part_begin(n, b, parts)), i1 = static_cast<int>(part_begin(n, b + 1, parts));
        double sum = 0.0, mass = 0.0;
        for (int i = i0; i < i1; ++i) {
            const double w = row_weight(p, g.merged ? i : row_at(g, i));
            if (!g.merged) g.cw_own[static_cast<std::size_t>(i)] = w;
            sum += w * w;
            mass += w;
        }
        square[static_cast<std::size_t>(b)] = sum;
        plain[static_cast<std::size_t>(b)] = mass;
    });
    double total = 0.0;
    for (double value : square) total += value;
    g.weight_norm = std::sqrt(total);
    g.weight_sum = 0.0;
    for (double value : plain) g.weight_sum += value;
    g.cw = g.cw_own.data();
    g.level_scale.allocate(static_cast<std::size_t>(g.m));
    segment.assign(static_cast<std::size_t>(g.L), DoubleDouble{});
    const int segment_parts = std::max(1, std::min(blocks, g.L));
    team.run(segment_parts, [&](int b) {
        const int l1 = static_cast<int>(part_begin(g.L, b + 1, segment_parts));
        for (int l = static_cast<int>(part_begin(g.L, b, segment_parts)); l < l1; ++l) {
            DoubleDouble mass;
            for (int c = g.cell_ptr[l]; c < g.cell_ptr[l + 1]; ++c) dd_add(mass, g.cw[c], 0.0);
            segment[static_cast<std::size_t>(l)] = mass;
            g.seg_inv[static_cast<std::size_t>(l)] = mass.hi > 0.0 ? 1.0 / mass.hi : 0.0;
        }
    });
}

// `partial` of build_geometry for a level of weight `whole`: 0 null, 1 live, 2 beyond kWeightedSpread.
inline char level_state(char nonzero, double whole, double diagonal) noexcept {
    return nonzero == 0 ? 0 : (whole <= kWeightedSpread * diagonal ? 1 : 2);
}

// The diagonal of a large effect: `diagonal` of build_geometry with weights. Returns the (segment, level) cells of the
// segments that have two levels of the effect or more.
inline long long weighted_large_diagonal(Geometry& g, const Transpose& t, int j, const Team& team,
                                         const std::vector<DoubleDouble>& segment, std::vector<char>& partial) {
    std::atomic<long long> pairs{0};
    const int off = g.offset[static_cast<std::size_t>(j)], mj = g.offset[static_cast<std::size_t>(j) + 1U] - off;
    const int units = (mj + kVectorUnit - 1) / kVectorUnit;
    team.run(units, [&](int unit) {
        long long found = 0;
        const int lv1 = std::min(mj, (unit + 1) * kVectorUnit);
        for (int lev = unit * kVectorUnit; lev < lv1; ++lev) {
            double sum = 0.0, whole = 0.0, plain = 0.0;
            char nonzero = 0;
            int a = t.ptr[static_cast<std::size_t>(lev)];
            const int e1 = t.ptr[static_cast<std::size_t>(lev) + 1U];
            while (a < e1) {
                const int l = t.seg[static_cast<std::size_t>(a)];
                long long rows = 0;
                DoubleDouble mass;
                while (a < e1 && t.seg[static_cast<std::size_t>(a)] == l) {
                    rows += t.has_mult ? t.mult[static_cast<std::size_t>(a)] : 1;
                    dd_add(mass, t.cw[static_cast<std::size_t>(a)], 0.0);
                    ++a;
                }
                whole += mass.hi;
                if (rows < rows_of(g, l)) {
                    nonzero = 1;
                    ++found;
                    sum += diagonal_term(segment[static_cast<std::size_t>(l)], mass);
                    plain += plain_term(rows, rows_of(g, l));
                }
            }
            g.diag[static_cast<std::size_t>(off + lev)] = sum;
            g.level_scale[static_cast<std::size_t>(off + lev)] = nonzero != 0 ? plain / sum : 0.0;
            partial[static_cast<std::size_t>(off + lev)] = level_state(nonzero, whole, sum);
        }
        pairs.fetch_add(found, std::memory_order_relaxed);
    });
    return pairs.load(std::memory_order_relaxed);
}

// The diagonal of the small effects, as build_geometry's, with weights.
inline void weighted_small_diagonal(Geometry& g, const Team& team, const std::vector<DoubleDouble>& segment,
                                    std::vector<char>& partial) {
    const int parts = static_cast<int>(g.op_bounds.size()) - 1;
    const std::size_t width = static_cast<std::size_t>(g.small_levels);
    std::vector<double> block_sum(static_cast<std::size_t>(parts) * width, 0.0);
    std::vector<double> block_mass(static_cast<std::size_t>(parts) * width, 0.0);
    std::vector<double> block_plain(static_cast<std::size_t>(parts) * width, 0.0);
    std::vector<char> block_flag(static_cast<std::size_t>(parts) * width, 0);
    std::vector<long long> rows(static_cast<std::size_t>(parts) * width, 0);
    std::vector<DoubleDouble> mass(static_cast<std::size_t>(parts) * width);
    team.run(parts, [&](int b) {
        const std::size_t base = static_cast<std::size_t>(b) * width;
        for (int s = g.op_bounds[static_cast<std::size_t>(b)]; s < g.op_bounds[static_cast<std::size_t>(b) + 1U]; ++s) {
            const int l = g.op_seg[static_cast<std::size_t>(s)];
            for (std::size_t q = 0; q < g.small_list.size(); ++q) {
                const int* code = g.cc[static_cast<std::size_t>(g.small_list[q])];
                const std::size_t first = base + static_cast<std::size_t>(g.small_offset[q]);
                for (int c = g.cell_ptr[l]; c < g.cell_ptr[l + 1]; ++c) {
                    const std::size_t at = first + static_cast<std::size_t>(code[c]);
                    rows[at] += g.mult != nullptr ? g.mult[c] : 1;
                    dd_add(mass[at], g.cw[c], 0.0);
                }
                for (int c = g.cell_ptr[l]; c < g.cell_ptr[l + 1]; ++c) {
                    const std::size_t at = first + static_cast<std::size_t>(code[c]);
                    if (rows[at] == 0) continue;  // already taken from this segment
                    block_mass[at] += mass[at].hi;
                    if (rows[at] < rows_of(g, l)) {
                        block_flag[at] = 1;
                        block_sum[at] += diagonal_term(segment[static_cast<std::size_t>(l)], mass[at]);
                        block_plain[at] += plain_term(rows[at], rows_of(g, l));
                    }
                    rows[at] = 0;
                    mass[at] = DoubleDouble{};
                }
            }
        }
    });
    for (std::size_t index = 0; index < width; ++index) {
        double sum = 0.0, whole = 0.0, plain = 0.0;
        char nonzero = 0;
        for (int b = 0; b < parts; ++b) {
            sum += block_sum[static_cast<std::size_t>(b) * width + index];
            plain += block_plain[static_cast<std::size_t>(b) * width + index];
            whole += block_mass[static_cast<std::size_t>(b) * width + index];
            nonzero = static_cast<char>(nonzero | block_flag[static_cast<std::size_t>(b) * width + index]);
        }
        const std::size_t target = static_cast<std::size_t>(g.small_target[index]);
        g.diag[target] = sum;
        g.level_scale[target] = nonzero != 0 ? plain / sum : 0.0;
        partial[target] = level_state(nonzero, whole, sum);
    }
}

// ---------------------------------------------------------------------------
// The operator.

// The sum of the remaining effects at entry c: NB of them, known at compile time, or nb when NB is 0.
template <int W, int NB>
RPCG_EXACT_FP inline void entry_value(const double* const* src, const int* const* code, int nb, int c, double* u) noexcept {
    RPCG_EXACT_FP_BODY
    const double* a = src[0] + static_cast<std::size_t>(code[0][c]) * W;
    if constexpr (NB == 1) {
        for (int w = 0; w < W; ++w) u[w] = a[w];
    } else if constexpr (NB == 2) {
        const double* b = src[1] + static_cast<std::size_t>(code[1][c]) * W;
        for (int w = 0; w < W; ++w) u[w] = a[w] + b[w];
    } else if constexpr (NB == 3) {
        const double* b = src[1] + static_cast<std::size_t>(code[1][c]) * W;
        const double* d = src[2] + static_cast<std::size_t>(code[2][c]) * W;
        for (int w = 0; w < W; ++w) u[w] = a[w] + b[w] + d[w];
    } else {
        for (int w = 0; w < W; ++w) u[w] = a[w];
        for (int j = 1; j < nb; ++j) {
            const double* b = src[j] + static_cast<std::size_t>(code[j][c]) * W;
            for (int w = 0; w < W; ++w) u[w] += b[w];
        }
    }
}

// Segments [s0, s1): the means t_l into T, and the terms of the SM effects with private sums (-1: as many as there are).
template <int W, int NB, int SM>
RPCG_EXACT_FP inline void weighted_segments(const Geometry& g, const double* in, double* T, double* mine, int s0, int s1) {
    RPCG_EXACT_FP_BODY
    const int nb = NB > 0 ? NB : g.nb;
    const int sm = SM >= 0 ? SM : static_cast<int>(g.small_list.size());
    const double* src[kWeightedEffects] = {};
    const int* code[kWeightedEffects] = {};
    double* sums[kWeightedEffects] = {};
    const int* at[kWeightedEffects] = {};
    for (int j = 0; j < nb; ++j) {
        src[j] = in + static_cast<std::size_t>(g.offset[static_cast<std::size_t>(j)]) * W;
        code[j] = g.cc[static_cast<std::size_t>(j)];
    }
    for (int q = 0; q < sm; ++q) {
        sums[q] = mine + static_cast<std::size_t>(g.small_offset[static_cast<std::size_t>(q)]) * W;
        at[q] = g.cc[static_cast<std::size_t>(g.small_list[static_cast<std::size_t>(q)])];
    }
    const int* const op_seg = g.op_seg.data();
    const int* const cell_ptr = g.cell_ptr;
    const double* const cw = g.cw;
    const double* const seg_inv = g.seg_inv.data();
    for (int s = s0; s < s1; ++s) {
        const int l = op_seg[s];
        const int c0 = cell_ptr[l], c1 = cell_ptr[l + 1];
        double t[W] = {};
        for (int c = c0; c < c1; ++c) {
            const double mass = cw[c];
            double u[W];
            entry_value<W, NB>(src, code, nb, c, u);
            for (int w = 0; w < W; ++w) t[w] += mass * u[w];
        }
        const double inv = seg_inv[l];
        for (int w = 0; w < W; ++w) t[w] *= inv;
        std::memcpy(T + static_cast<std::size_t>(l) * W, t, sizeof(t));
        if (sm == 0) continue;
        for (int c = c0; c < c1; ++c) {
            const double mass = cw[c];
            double u[W];
            entry_value<W, NB>(src, code, nb, c, u);
            for (int w = 0; w < W; ++w) u[w] = mass * (u[w] - t[w]);
            for (int q = 0; q < sm; ++q) {
                double* dst = sums[q] + static_cast<std::size_t>(at[q][c]) * W;
                for (int w = 0; w < W; ++w) dst[w] += u[w];
            }
        }
    }
}

// Items [i0, i1) of large effect j: the terms of its levels, each into its own row of `part`.
template <int W, int NB>
RPCG_EXACT_FP inline void weighted_items(const Geometry& g, const Transpose& t, int j, const double* in, const double* T,
                                         double* part, int i0, int i1) {
    RPCG_EXACT_FP_BODY
    const int nb = NB > 0 ? NB : g.nb;
    const double* const own = in + static_cast<std::size_t>(g.offset[static_cast<std::size_t>(j)]) * W;
    const double* src[kWeightedEffects] = {};
    const int* code[kWeightedEffects] = {};
    int others = 0;
    for (int jj = 0; jj < nb; ++jj) {
        if (jj == j) continue;
        src[others] = in + static_cast<std::size_t>(g.offset[static_cast<std::size_t>(jj)]) * W;
        code[others++] = t.other[static_cast<std::size_t>(jj)].data();
    }
    const int* const seg = t.seg.data();
    const double* const cw = t.cw.data();
    for (int it = i0; it < i1; ++it) {
        const double* mine = own + static_cast<std::size_t>(t.item_level[static_cast<std::size_t>(it)]) * W;
        const int e0 = t.item_begin[static_cast<std::size_t>(it)], e1 = t.item_end[static_cast<std::size_t>(it)];
        double sum[W] = {};
        for (int a = e0; a < e1; ++a) {
#if defined(__GNUC__) || defined(__clang__)
            if (a + 16 < e1) __builtin_prefetch(T + static_cast<std::size_t>(seg[a + 16]) * W, 0, 0);
#endif
            const double* Tl = T + static_cast<std::size_t>(seg[a]) * W;
            const double mass = cw[a];
            if constexpr (NB == 1) {
                for (int w = 0; w < W; ++w) sum[w] += mass * (mine[w] - Tl[w]);
            } else {
                double u[W];
                if (others > 0) entry_value<W, (NB > 0 ? NB - 1 : 0)>(src, code, others, a, u);
                else for (int w = 0; w < W; ++w) u[w] = 0.0;
                for (int w = 0; w < W; ++w) sum[w] += mass * ((mine[w] + u[w]) - Tl[w]);
            }
        }
        std::memcpy(part + static_cast<std::size_t>(it) * W, sum, sizeof(sum));
    }
}

template <int W>
inline void weighted_segment_part(const Geometry& g, const double* in, double* T, double* mine, int s0, int s1) {
    const int sm = static_cast<int>(g.small_list.size());
    switch (g.nb <= 3 ? g.nb * 10 + sm : 0) {
        case 10: return weighted_segments<W, 1, 0>(g, in, T, mine, s0, s1);
        case 11: return weighted_segments<W, 1, 1>(g, in, T, mine, s0, s1);
        case 20: return weighted_segments<W, 2, 0>(g, in, T, mine, s0, s1);
        case 21: return weighted_segments<W, 2, 1>(g, in, T, mine, s0, s1);
        case 22: return weighted_segments<W, 2, 2>(g, in, T, mine, s0, s1);
        case 30: return weighted_segments<W, 3, 0>(g, in, T, mine, s0, s1);
        case 31: return weighted_segments<W, 3, 1>(g, in, T, mine, s0, s1);
        case 32: return weighted_segments<W, 3, 2>(g, in, T, mine, s0, s1);
        case 33: return weighted_segments<W, 3, 3>(g, in, T, mine, s0, s1);
        default: return weighted_segments<W, 0, -1>(g, in, T, mine, s0, s1);
    }
}

template <int W>
inline void weighted_item_part(const Geometry& g, const Transpose& t, int j, const double* in, const double* T,
                               double* part, int i0, int i1) {
    switch (g.nb) {
        case 1: return weighted_items<W, 1>(g, t, j, in, T, part, i0, i1);
        case 2: return weighted_items<W, 2>(g, t, j, in, T, part, i0, i1);
        case 3: return weighted_items<W, 3>(g, t, j, in, T, part, i0, i1);
        default: return weighted_items<W, 0>(g, t, j, in, T, part, i0, i1);
    }
}

// apply_operator_raw with weights: the same two phases, partitions and orders of the sums.
template <int W>
inline void apply_weighted(const Geometry& g, const Team& team, const double* in, double* out, double* T, Work& work) {
    const int op_parts = static_cast<int>(g.op_bounds.size()) - 1;
    const std::size_t small_width = static_cast<std::size_t>(g.small_levels) * W;
    double* priv = work.priv.data();
    team.run(op_parts, [&](int b) {
        double* mine = small_width > 0 ? priv + static_cast<std::size_t>(b) * small_width : nullptr;
        if (mine != nullptr) std::fill(mine, mine + small_width, 0.0);
        weighted_segment_part<W>(g, in, T, mine, g.op_bounds[static_cast<std::size_t>(b)],
                                 g.op_bounds[static_cast<std::size_t>(b) + 1U]);
    });
    if (small_width > 0) {
        const int units = (g.small_levels + kVectorUnit - 1) / kVectorUnit;
        team.run(units, [&](int unit) {
            const int i1 = std::min(g.small_levels, (unit + 1) * kVectorUnit);
            for (int idx = unit * kVectorUnit; idx < i1; ++idx) {
                double acc[W] = {};
                for (int b = 0; b < op_parts; ++b) {
                    const double* src = priv + static_cast<std::size_t>(b) * small_width + static_cast<std::size_t>(idx) * W;
                    for (int w = 0; w < W; ++w) acc[w] += src[w];
                }
                std::memcpy(out + static_cast<std::size_t>(g.small_target[static_cast<std::size_t>(idx)]) * W, acc, sizeof(acc));
            }
        });
    }
    for (int j = 0; j < g.nb; ++j) {
        if (!g.large[static_cast<std::size_t>(j)]) continue;
        const Transpose& t = g.tr[static_cast<std::size_t>(j)];
        double* part = work.partials[static_cast<std::size_t>(j)].data();
        const int off = g.offset[static_cast<std::size_t>(j)];
        team.run(static_cast<int>(t.item_blocks.size()) - 1, [&](int blk) {
            weighted_item_part<W>(g, t, j, in, T, part, t.item_blocks[static_cast<std::size_t>(blk)],
                                  t.item_blocks[static_cast<std::size_t>(blk) + 1U]);
        });
        const int mj = g.offset[static_cast<std::size_t>(j) + 1U] - off;
        const int units = (mj + kVectorUnit - 1) / kVectorUnit;
        team.run(units, [&](int unit) {
            const int lv1 = std::min(mj, (unit + 1) * kVectorUnit);
            for (int lev = unit * kVectorUnit; lev < lv1; ++lev) {
                double acc[W] = {};
                for (int it = t.item_ptr[static_cast<std::size_t>(lev)]; it < t.item_ptr[static_cast<std::size_t>(lev) + 1U]; ++it) {
                    const double* src = part + static_cast<std::size_t>(it) * W;
                    for (int w = 0; w < W; ++w) acc[w] += src[w];
                }
                std::memcpy(out + static_cast<std::size_t>(off + lev) * W, acc, sizeof(acc));
            }
        });
    }
}

// ---------------------------------------------------------------------------
// The right-hand side, the scales, the residuals and the eliminated effect.

// rhs_segment with weights: the weighted mean as hi + delta, the deviations d scattered as w d, and the sums of the
// scales (kWeightedStats).
template <int W>
RPCG_EXACT_FP inline void weighted_rhs_segment(const Problem& p, const Geometry& g, int l, const double* const* col,
                                               int width, const double* origin, double* mean, double* delta,
                                               double* acc, double* st) {
    RPCG_EXACT_FP_BODY
    const int r0 = g.row_ptr[static_cast<std::size_t>(l)], r1 = g.row_ptr[static_cast<std::size_t>(l) + 1U];
    for (int w = 0; w < W; ++w) mean[w] = delta[w] = 0.0;
    if (r0 == r1) return;
    const int* perm = g.sorted ? nullptr : g.perm.data();
    const double* cw = g.merged ? nullptr : g.cw;  // without merged cells, the weights of the rows in segment order
    auto weight_at = [&](int position, int row) { return cw != nullptr ? cw[position] : row_weight(p, row); };
    for (int rr = r0; rr < r1; ++rr) {
        const int row = perm != nullptr ? perm[rr] : rr;
        const double mass = weight_at(rr, row);
        for (int w = 0; w < width; ++w) mean[w] += mass * col[w][row];
    }
    const double inv = g.seg_inv[static_cast<std::size_t>(l)];
    for (int w = 0; w < width; ++w) mean[w] *= inv;
    for (int rr = r0; rr < r1; ++rr) {
        const int row = perm != nullptr ? perm[rr] : rr;
        const double mass = weight_at(rr, row);
        for (int w = 0; w < width; ++w) delta[w] += mass * (col[w][row] - mean[w]);
    }
    for (int w = 0; w < width; ++w) delta[w] *= inv;
    for (int rr = r0; rr < r1; ++rr) {
        const int row = perm != nullptr ? perm[rr] : rr;
        const double mass = weight_at(rr, row);
        double d[W];
        for (int w = 0; w < width; ++w) {
            const double v = col[w][row];
            const double dev = (v - mean[w]) - delta[w];
            const double shifted = v - origin[w];
            d[w] = mass * dev;
            st[0 * W + w] += v * v;
            st[1 * W + w] += d[w] * dev;
            st[2 * W + w] += v;
            st[3 * W + w] += shifted;
            st[4 * W + w] += shifted * shifted;
            st[5 * W + w] += (mass * v) * v;
        }
        for (int j = 0; j < g.nb; ++j) {
            const int code = p.codes[g.remaining[static_cast<std::size_t>(j)]][row];
            double* dst = acc + static_cast<std::size_t>(g.offset[static_cast<std::size_t>(j)] + code) * W;
            for (int w = 0; w < width; ++w) dst[w] += d[w];
        }
    }
}

// a b = product + error, without fma (some C libraries round it twice).
RPCG_EXACT_FP inline void exact_two_product(double a, double b, double& product, double& error) noexcept {
    RPCG_EXACT_FP_BODY
    product = a * b;
    const double ca = 134217729.0 * a, cb = 134217729.0 * b;
    const double ah = ca - (ca - a), bh = cb - (cb - b);
    const double al = a - ah, bl = b - bh;
    error = ((ah * bh - product) + ah * bl + al * bh) + al * bl;
}

// weighted_rhs_segment for weights far apart. The terms of a heavy level have the size of its weight and cancel down to
// that of the light rows; rounded, they leave a right-hand side outside the range of S, on which the iterations grow.
// The mean, the deviations and the sums are carried here in double-double.
template <int W>
RPCG_EXACT_FP inline void exact_rhs_segment(const Problem& p, const Geometry& g, int l, const double* const* col,
                                            int width, const double* origin, double* mean, double* delta,
                                            DoubleDouble* acc, double* st) {
    RPCG_EXACT_FP_BODY
    const int r0 = g.row_ptr[static_cast<std::size_t>(l)], r1 = g.row_ptr[static_cast<std::size_t>(l) + 1U];
    for (int w = 0; w < W; ++w) mean[w] = delta[w] = 0.0;
    if (r0 == r1) return;
    const int* perm = g.sorted ? nullptr : g.perm.data();
    DoubleDouble whole, total[W];
    for (int rr = r0; rr < r1; ++rr) {
        const int row = perm != nullptr ? perm[rr] : rr;
        const double mass = row_weight(p, row);
        dd_add(whole, mass, 0.0);
        for (int w = 0; w < width; ++w) {
            double product = 0.0, error = 0.0;
            exact_two_product(mass, col[w][row], product, error);
            dd_add(total[w], product, error);
        }
    }
    for (int w = 0; w < width; ++w) {
        double product = 0.0, error = 0.0;
        mean[w] = total[w].hi / whole.hi;
        exact_two_product(mean[w], whole.hi, product, error);
        dd_add(total[w], -product, -error);
        delta[w] = (total[w].hi - mean[w] * whole.lo) / whole.hi;
    }
    for (int rr = r0; rr < r1; ++rr) {
        const int row = perm != nullptr ? perm[rr] : rr;
        const double mass = row_weight(p, row);
        DoubleDouble d[W];
        for (int w = 0; w < width; ++w) {
            const double v = col[w][row];
            DoubleDouble dev;
            exact_two_sum(v, -mean[w], dev.hi, dev.lo);
            dd_add(dev, -delta[w], 0.0);
            exact_two_product(mass, dev.hi, d[w].hi, d[w].lo);
            d[w].lo += mass * dev.lo;
            const double shifted = v - origin[w];
            st[0 * W + w] += v * v;
            st[1 * W + w] += d[w].hi * dev.hi;
            st[2 * W + w] += v;
            st[3 * W + w] += shifted;
            st[4 * W + w] += shifted * shifted;
            st[5 * W + w] += (mass * v) * v;
        }
        for (int j = 0; j < g.nb; ++j) {
            const int code = p.codes[g.remaining[static_cast<std::size_t>(j)]][row];
            DoubleDouble* dst = acc + static_cast<std::size_t>(g.offset[static_cast<std::size_t>(j)] + code) * W;
            for (int w = 0; w < width; ++w) dd_add(dst[w], d[w].hi, d[w].lo);
        }
    }
}

// The RHS pass with exact_rhs_segment. Its private copies take the room of two, so there are half as many (the arena
// holds four at least); their total goes to `gv` and to the first copy, and run_group adds zeros to it.
template <int W>
inline void exact_rhs(const Problem& p, const Geometry& g, const Team& team, int parts, const double* const* col,
                      int width, const double* origin, double* vbar, double* corr, double* gv, double* copies,
                      double* stats) {
    const std::size_t mw = static_cast<std::size_t>(g.m) * W;
    const std::vector<int> bounds = balanced_bounds(g.row_ptr.data(), g.L, std::max(1, parts / 2));
    const int half = static_cast<int>(bounds.size()) - 1;
    DoubleDouble* sums = reinterpret_cast<DoubleDouble*>(copies);
    std::fill(stats, stats + static_cast<std::size_t>(parts) * kWeightedStats * W, 0.0);
    team.run(half, [&](int b) {
        DoubleDouble* acc = sums + static_cast<std::size_t>(b) * mw;
        std::fill(acc, acc + mw, DoubleDouble{});
        double st[kWeightedStats * W] = {};
        for (int l = bounds[static_cast<std::size_t>(b)]; l < bounds[static_cast<std::size_t>(b) + 1U]; ++l)
            exact_rhs_segment<W>(p, g, l, col, width, origin, vbar + static_cast<std::size_t>(l) * W,
                                 corr + static_cast<std::size_t>(l) * W, acc, st);
        std::memcpy(stats + static_cast<std::size_t>(b) * kWeightedStats * W, st, sizeof(st));
    });
    const int units = std::max(1, (g.m + kVectorUnit - 1) / kVectorUnit);
    auto each = [&](auto&& body) {
        team.run(units, [&](int unit) {
            const std::size_t i1 = std::min(mw, static_cast<std::size_t>(unit + 1) * kVectorUnit * W);
            for (std::size_t i = static_cast<std::size_t>(unit) * kVectorUnit * W; i < i1; ++i) body(i);
        });
    };
    each([&](std::size_t i) {
        DoubleDouble sum;
        for (int b = 0; b < half; ++b) {
            const DoubleDouble& term = sums[static_cast<std::size_t>(b) * mw + i];
            dd_add(sum, term.hi, term.lo);
        }
        gv[i] = sum.hi;
    });
    each([&](std::size_t i) {
        for (int b = 0; b < parts; ++b) copies[static_cast<std::size_t>(b) * mw + i] = b == 0 ? gv[i] : 0.0;
    });
}

// The RHS pass of run_group with weights: the private copies of g in `copies`, the sums of each part in `stats`.
template <int W>
inline void weighted_rhs(const Problem& p, const Config& cfg, const Geometry& g, const Team& team,
                         const std::vector<int>& bounds, const double* const* col, int width, const double* origin,
                         double* vbar, double* corr, double* gv, double* copies, double* stats) {
    if (cfg.weighted_passes > 1)
        return exact_rhs<W>(p, g, team, static_cast<int>(bounds.size()) - 1, col, width, origin, vbar, corr, gv, copies, stats);
    const std::size_t mw = static_cast<std::size_t>(g.m) * W;
    team.run(static_cast<int>(bounds.size()) - 1, [&](int b) {
        double* acc = copies + static_cast<std::size_t>(b) * mw;
        std::fill(acc, acc + mw, 0.0);
        double st[kWeightedStats * W] = {};
#if RPCG_FIXED_LOOPS
        if (cfg.fixed_loops && g.sorted && width == W)
            rhs_tables<W, true>(p, g, bounds[static_cast<std::size_t>(b)], bounds[static_cast<std::size_t>(b) + 1U], col, origin, vbar,
                                corr, acc, st, nullptr);
        else
#endif
        for (int l = bounds[static_cast<std::size_t>(b)]; l < bounds[static_cast<std::size_t>(b) + 1U]; ++l)
            weighted_rhs_segment<W>(p, g, l, col, width, origin, vbar + static_cast<std::size_t>(l) * W,
                                    corr + static_cast<std::size_t>(l) * W, acc, st);
        std::memcpy(stats + static_cast<std::size_t>(b) * kWeightedStats * W, st, sizeof(st));
    });
}

// The scales of the columns and the exits before the first iteration, as run_group reads them for unit weights: the
// denominator of the certificate is sqrt(K sum w^2) ||v||, with the plain norm of v (centred when a constant
// dominates it); the energy and the span use the norm of the weights. NonFinite: a sum is not finite.
//
// Weights: the passes before this one used an x too large for the residuals. They are formed as (v - hi) - (small + sum
// of x), and what that sum rounds to, 2^-53 of the largest x, is outside the span of the effects: no later pass removes
// it, and the certificate, which reads the moments, does not see it (24dec2026: an x of 8e15 left a coefficient 0.05
// away with every moment at 1e-14). It may reach 2^-30 of the column, by its norm with the weights and without them; of
// a column with next to nothing left of it, one the regressor omits (kFeCollinearTol, on squares), of that share.
constexpr double kWeightedReach = 8388608.0;  // 2^23

template <int W>
inline Decline weighted_scales(const Problem& p, const Config& cfg, const Geometry& g, Work& work, int parts,
                            int col0, int width, Lane* lane, int* failed) {
    const double* stats = work.stats.data();
    long double tot[kWeightedStats * W];
    for (int s = 0; s < kWeightedStats * W; ++s) tot[s] = 0.0L;
    for (int b = 0; b < parts; ++b)
        for (int s = 0; s < kWeightedStats * W; ++s)
            tot[s] += stats[static_cast<std::size_t>(b) * kWeightedStats * W + static_cast<std::size_t>(s)];
    const long double n = p.n;
    const long double op_norm = std::sqrt(static_cast<long double>(p.k)) * static_cast<long double>(g.weight_norm);
    for (int w = 0; w < width; ++w) {
        Lane& ln = lane[w];
        ln.column = col0 + w;
        const long double raw = tot[0 * W + w], weighted = tot[5 * W + w];
        ln.v2 = static_cast<double>(weighted);
        ln.vnorm = std::sqrt(ln.v2);
        ln.w2 = static_cast<double>(tot[1 * W + w]);
        ln.wnorm = std::sqrt(ln.w2);
        long double scale_sq = raw;
        const long double sum = tot[2 * W + w], shifted = tot[3 * W + w];
        if (cfg.dominant_origin && n > 0 && sum * (sum / n) > (1.0L - 1.0L / 1024.0L) * raw) {
            const long double centered = tot[4 * W + w] - shifted * (shifted / n);
            if (centered > 0.0L && centered < raw / 1024.0L) scale_sq = centered;
        }
        ln.denom = static_cast<double>(op_norm * std::sqrt(scale_sq));
        for (int s = 0; s < kWeightedStats; ++s)
            if (!finite(static_cast<double>(tot[s * W + w]))) {
                *failed = ln.column;
                return Decline::NonFinite;
            }
        const double size = std::sqrt(std::min(static_cast<double>(raw / n), ln.v2 / g.weight_sum));
        if (p.pass == 0) work.lane_least[w] = 3.0e-5 * size;
        else if (!(work.lane_reach[w] <= kWeightedReach * std::max(size, work.lane_least[w]))) {
            *failed = ln.column;
            return Decline::Weights;
        }
        if (p.pass > 0) {
            // A column in the span of the effects has nothing but rounding left.
            ln.step = work.lane_step[w];
            ln.stop = work.lane_stop[w];
            if (ln.stop == Stop::Zero || ln.stop == Stop::Span || ln.stop == Stop::Test1) continue;
            ln.stop = Stop::None;
        }
        if (!(raw > 0.0L)) ln.stop = Stop::Zero;
        else if (ln.wnorm <= cfg.btol * ln.vnorm) ln.stop = Stop::Span;
        else ln.active = true;
    }
    return Decline::None;
}

// The largest |x| of each lane, over the passes so far.
template <int W>
inline void weighted_reach(const Problem& p, const Geometry& g, const Team& team, Work& work, const double* x) {
    const int units = std::max(1, (g.m + kVectorUnit - 1) / kVectorUnit);
    double* most = work.units.data();
    team.run(units, [&](int unit) {
        double top[W] = {};
        const int i1 = std::min(g.m, (unit + 1) * kVectorUnit);
        for (int i = unit * kVectorUnit; i < i1; ++i)
            for (int w = 0; w < W; ++w) top[w] = std::max(top[w], std::fabs(x[static_cast<std::size_t>(i) * W + w]));
        std::memcpy(most + static_cast<std::size_t>(unit) * W, top, sizeof(top));
    });
    for (int w = 0; w < W; ++w) {
        double top = p.pass > 0 ? work.lane_reach[w] : 0.0;
        for (int unit = 0; unit < units; ++unit) top = std::max(top, most[static_cast<std::size_t>(unit) * W + w]);
        work.lane_reach[w] = top;
    }
}

// The squared residual that chat reads, of each lane. Its scale, that of the certificate, grows with the largest weight,
// and one weight far above the others would let chat pass with their rows unsolved. The residual is therefore also taken
// with each level at the size of S_jj with weights of one, against sqrt(K n): the same number for equal weights, and
// the larger of the two decides.
template <int W>
inline void weighted_chat(const Geometry& g, const Team& team, Work& work, const double* r, double* rr) {
    const double* scale = g.level_scale.data();
    double sums[W];
    lane_sums<W, 1>(g.m, team, work, sums, [&](int i, double* acc) {
        const std::size_t base = static_cast<std::size_t>(i) * W;
        for (int w = 0; w < W; ++w) {
            const double value = scale[i] * r[base + w];
            acc[w] += value * value;
        }
    });
    const double units = g.weight_norm * g.weight_norm / g.row_ptr[static_cast<std::size_t>(g.L)];
    for (int w = 0; w < W; ++w)
        if (rr[w] < units * sums[w]) rr[w] = units * sums[w];
}

// What is left of a column may be all in the rows of the heavy levels, or in none of them. A weighted column therefore
// leaves by Chat only when this is at most 1 too: the residual in the norm the
// recurrence already has, rho = sum_j r_j^2 / S_jj, against moment_stop times what is left of the column, s. As
// S_jj <= W_j, the moments sum_j r_j^2 / W_j meet the limit of the certificate (there against ||v||_W). A column with
// next to nothing left of it, one the regressor omits (kFeCollinearTol, on squares), is held to that share instead.
// With weights far apart, S has eigenvalues near zero against its diagonal (two heavy levels that meet), on which rho
// says little of the error x - x_k; rho times the largest alpha, at most rho over the least eigenvalue, does.
inline double weighted_moments(const Config& cfg, const Lane& ln, double rho, double s) noexcept {
    const double reach = cfg.weighted_passes > 1 ? std::max(1.0, ln.step) : 1.0;
    return std::sqrt(std::max(0.0, rho) * reach) / (cfg.moment_stop * std::max(s, 3.0e-5 * ln.wnorm));
}

// A step of a solve with weights far apart: the largest alpha, and the trace that test 1 reads as the squared norm of the
// operator. Against its diagonal S has eigenvalues of at most 2 for each remaining effect, so k steps sum to `most`
// (2 nb k) in exact arithmetic; rounding took the sum to 6e10 in 26 steps, and test 1 passed.
inline void weighted_step(Lane& ln, double alpha, double most) noexcept {
    ln.step = std::max(ln.step, alpha);
    ln.a2 = std::min(ln.a2, most);
}

// A column of a solve with weights far apart ends its pass, and the next one goes on from the residuals of its x, once
// the residual read from x is more than twice that of the recurrence, or rho has grown to 2^40 times its least (CG
// itself takes it up by the condition number at most). From there on the recurrence only makes x grow: rho doubled at
// each iteration, for eighty, and x reached 8e15 (24dec2026).
inline bool pass_is_over(Lane& ln) noexcept {
    ln.least = std::min(ln.least, ln.rho);
    return ln.detached || ln.rho > 1099511627776.0 * ln.least;
}

// Before the first iteration of a pass over residuals: they already meet the stop.
inline bool nothing_left(const Config& cfg, const Lane& ln) noexcept {
    return ln.chat <= cfg.chat_stop && weighted_moments(cfg, ln, ln.rho, std::sqrt(std::max(0.0, ln.s2))) <= 1.0;
}

// The small part of the eliminated effect, delta_l - (sum_c w_c u_c) / W_l, on every segment; `out` may be `delta`.
template <int W>
inline void weighted_recover(const Geometry& g, const Team& team, const double* x, const double* delta, double* out) {
    team.run(static_cast<int>(g.all_bounds.size()) - 1, [&](int b) {
        for (int l = g.all_bounds[static_cast<std::size_t>(b)]; l < g.all_bounds[static_cast<std::size_t>(b) + 1U]; ++l) {
            if (rows_of(g, l) == 0) continue;
            double t[W] = {};
            for (int c = g.cell_ptr[l]; c < g.cell_ptr[l + 1]; ++c) {
                double u[W];
                gather_cell<W>(g, x, c, u);
                const double mass = g.cw[c];
                for (int w = 0; w < W; ++w) t[w] += mass * u[w];
            }
            const double inv = g.seg_inv[static_cast<std::size_t>(l)];
            const std::size_t at = static_cast<std::size_t>(l) * W;
            for (int w = 0; w < W; ++w) out[at + w] = delta[at + w] - t[w] * inv;
        }
    });
}

// The squares of residual_rows with weights: rows [i0, i1), the masked lanes, into acc.
template <int W>
RPCG_EXACT_FP inline void weighted_squares(const Problem& p, const Geometry& g, int i0, int i1, const double* x,
                                           const double* hi_table, const double* small_table,
                                           const double* const* col, const bool* mask, double* acc) {
    RPCG_EXACT_FP_BODY
    const int* key = p.codes[g.e];
    for (int i = i0; i < i1; ++i) {
        double s[W] = {};
        for (int j = 0; j < g.nb; ++j) {
            const double* src = x + static_cast<std::size_t>(g.offset[static_cast<std::size_t>(j)] +
                                                             p.codes[g.remaining[static_cast<std::size_t>(j)]][i]) * W;
            for (int w = 0; w < W; ++w) s[w] += src[w];
        }
        const double* hi = hi_table + static_cast<std::size_t>(key[i]) * W;
        const double* small = small_table + static_cast<std::size_t>(key[i]) * W;
        const double mass = row_weight(p, i);
        for (int w = 0; w < W; ++w) {
            if (!mask[w]) continue;
            const double d = (col[w][i] - hi[w]) - (small[w] + s[w]);
            acc[w] += (mass * d) * d;
        }
    }
}

// formed_residual_sq with weights.
template <int W>
inline void weighted_residual_sq(const Problem& p, const Geometry& g, const Team& team, Work& work, const double* x,
                                 const double* vbar, const double* corr, double* T, const double* const* col,
                                 const bool* mask, double* out) {
    weighted_recover<W>(g, team, x, corr, T);
    const int n = p.n, parts = std::max(1, std::min(static_cast<int>(g.row_bounds.size()) - 1, n));
    double* partial = work.stats.data();
    team.run(parts, [&](int b) {
        double acc[W] = {};
        weighted_squares<W>(p, g, static_cast<int>(part_begin(n, b, parts)), static_cast<int>(part_begin(n, b + 1, parts)),
                            x, vbar, T, col, mask, acc);
        std::memcpy(partial + static_cast<std::size_t>(b) * W, acc, sizeof(acc));
    });
    for (int w = 0; w < W; ++w) out[w] = 0.0;
    for (int b = 0; b < parts; ++b)
        for (int w = 0; w < W; ++w) out[w] += partial[static_cast<std::size_t>(b) * W + static_cast<std::size_t>(w)];
}
