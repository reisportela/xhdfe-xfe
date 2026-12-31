// Included in the joint recurrence, after residual_rows and the period detector.
#ifndef HDFE_LOCAL_PERIODIC_RESIDUAL_HPP
#define HDFE_LOCAL_PERIODIC_RESIDUAL_HPP

struct PeriodicResidualLayout {
    int period = 0;
    int rows = 0;
    int span = 0;
    std::size_t words = 0;
};

template <int W>
PeriodicResidualLayout periodic_residual_layout(const Problem& p, const Geometry& g, int period,
                                                std::size_t available) noexcept {
    // The full period has already been checked, including the final partial
    // repetition. The row kernel must use exactly the geometry's code arrays.
    if (!g.sorted || g.merged || g.mult || g.nb != 2 || p.k != 3 || g.e < 0 || g.e >= p.k ||
        !p.codes || g.remaining.size() != 2 || g.cc.size() != 2 || g.n != p.n || g.C != p.n ||
        g.L_op != g.L || g.C_op != g.C || period <= 0 || period >= g.L ||
        g.row_ptr.size() != static_cast<std::size_t>(g.L) + 1U || g.cell_ptr != g.row_ptr.data() ||
        g.seg_inv.size() != static_cast<std::size_t>(g.L)) return {};
    for (int j = 0; j < g.nb; ++j) {
        const int dim = g.remaining[j];
        if (dim < 0 || dim >= p.k || dim == g.e || !g.cc[j] || g.cc[j] != p.codes[dim]) return {};
    }
    if (g.remaining[0] == g.remaining[1] || !p.codes[g.e]) return {};
    const int rows = g.small_levels;
    if (rows < 2 || p.n % rows != 0 || p.n / rows != g.L || period > g.L / rows) return {};
    const int span = period * rows;
    if (span > g.L - period || static_cast<std::size_t>(span + period) > available / W) return {};
    return {period, rows, span, static_cast<std::size_t>(span + period) * W};
}

// The two double kernels use SSE2 in this private x86-64 build. Ignore sticky
// exception flags, but require identical rounding and denormal controls.
inline unsigned periodic_residual_fp() noexcept { return _mm_getcsr() & ~0x3fu; }

// Recovery has the original gather_cell/fast-math arithmetic. Recompute the
// row sums separately under the residual kernel's exact FP attributes.
template <int W>
inline void periodic_recovery_mean(const Geometry& g, const double* x, int l, double* mean) {
    double t[W];
    for (int w = 0; w < W; ++w) t[w] = 0.0;
    for (int c = g.cell_ptr[l]; c < g.cell_ptr[l + 1]; ++c) {
        double u[W];
        gather_cell<W>(g, x, c, u);
        const double mc = g.mult != nullptr ? static_cast<double>(g.mult[c]) : 1.0;
        for (int w = 0; w < W; ++w) t[w] += mc * u[w];
    }
    const double inv = g.seg_inv[l];
    for (int w = 0; w < W; ++w) mean[w] = t[w] * inv;
}

template <int W>
RPCG_EXACT_FP inline void periodic_residual_gather(const Geometry& g, const double* x, int begin, int end,
                                                  double* table) {
    RPCG_EXACT_FP_BODY
    for (int c = begin; c < end; ++c) {
        double s[W];
        for (int w = 0; w < W; ++w) s[w] = 0.0;
        for (int j = 0; j < g.nb; ++j) {
            const double* src = x + static_cast<std::size_t>(g.offset[j] + g.cc[j][c]) * W;
            for (int w = 0; w < W; ++w) s[w] += src[w];
        }
        std::memcpy(table + static_cast<std::size_t>(c) * W, s, sizeof(s));
    }
}

template <int W>
bool prepare_periodic_residual(const Geometry& g, const Team& team, const PeriodicResidualLayout& layout,
                               const double* x, double* scratch, unsigned controls, int* slots = nullptr) {
    if (!layout.period) return false;
    const int parts = std::min(layout.period, std::max(1, static_cast<int>(g.all_bounds.size()) - 1));
    double* means = scratch + static_cast<std::size_t>(layout.span) * W;
    std::atomic<bool> compatible{true};
    team.run(parts, [&](int b) {
        if (slots) slots[b] = thread_slot();
        if (periodic_residual_fp() != controls) {
            compatible.store(false, std::memory_order_relaxed);
            return;
        }
        const int begin = static_cast<int>(part_begin(layout.period, b, parts));
        const int end = static_cast<int>(part_begin(layout.period, b + 1, parts));
        for (int l = begin; l < end; ++l)
            periodic_recovery_mean<W>(g, x, l, means + static_cast<std::size_t>(l) * W);
        periodic_residual_gather<W>(g, x, begin * layout.rows, end * layout.rows, scratch);
    });
    return compatible.load(std::memory_order_relaxed);
}

struct PeriodicResidualWords {
    long long words = 0;
    long long mismatches = 0;
};

// Original recovery formula, invoked only for the optional reference check.
template <int W>
inline void periodic_recovery_reference(const Geometry& g, const double* x, int l, double* small) {
    double t[W];
    for (int w = 0; w < W; ++w) t[w] = 0.0;
    for (int c = g.cell_ptr[l]; c < g.cell_ptr[l + 1]; ++c) {
        double u[W];
        gather_cell<W>(g, x, c, u);
        const double mc = g.mult != nullptr ? static_cast<double>(g.mult[c]) : 1.0;
        for (int w = 0; w < W; ++w) t[w] += mc * u[w];
    }
    const double inv = g.seg_inv[l];
    for (int w = 0; w < W; ++w) small[w] -= t[w] * inv;
}

template <int W>
PeriodicResidualWords periodic_recover_part(const Geometry& g, const PeriodicResidualLayout& layout,
                                             int begin, int end, const double* x, const double* scratch,
                                             double* corr, bool audit) {
    PeriodicResidualWords check;
    const double* means = scratch + static_cast<std::size_t>(layout.span) * W;
    int profile = begin % layout.period;
    for (int l = begin; l < end; ++l) {
        double* small = corr + static_cast<std::size_t>(l) * W;
        const double* mean = means + static_cast<std::size_t>(profile) * W;
        double reference[W];
        if (audit) std::memcpy(reference, small, sizeof(reference));
        for (int w = 0; w < W; ++w) small[w] -= mean[w];
        if (audit) {
            periodic_recovery_reference<W>(g, x, l, reference);
            check.words += W;
            check.mismatches += verification_word_mismatches(small, reference, W);
        }
        if (++profile == layout.period) profile = 0;
    }
    return check;
}

template <int W>
RPCG_EXACT_FP inline void periodic_residual_rows(const PeriodicResidualLayout& layout, int begin, int end,
                                                const double* scratch, const double* vbar, const double* corr,
                                                const double* const* col, double* const* res, int width) {
    RPCG_EXACT_FP_BODY
    int segment = begin / layout.rows;
    int within = begin % layout.rows;
    int profile = segment % layout.period;
    for (int i = begin; i < end;) {
        const int count = std::min(end - i, layout.rows - within);
        const double* hi = vbar + static_cast<std::size_t>(segment) * W;
        const double* small = corr + static_cast<std::size_t>(segment) * W;
        const double* s = scratch + static_cast<std::size_t>(profile * layout.rows + within) * W;
        const int tail = i + count;
        for (; i < tail; ++i, s += W)
            for (int w = 0; w < width; ++w) res[w][i] = (col[w][i] - hi[w]) - (small[w] + s[w]);
        within = 0;
        ++segment;
        if (++profile == layout.period) profile = 0;
    }
}

// A local view lets the unchanged residual_rows reference write into a small
// tile without a second panel-sized matrix or pointers before an allocation.
template <int W>
PeriodicResidualWords audit_periodic_residual_rows(const Problem& p, const Geometry& g, int begin, int end,
                                                  const double* x, const double* vbar, const double* corr,
                                                  const double* const* col, double* const* res, int width) {
    const int size = end - begin;
    const int* codes[3] = {p.codes[0] + begin, p.codes[1] + begin, p.codes[2] + begin};
    Problem view = p;
    view.codes = codes;
    view.n = size;
    const double* columns[W] = {};
    double tile[W][hdfe::detail::kTierGramTile], *output[W] = {};
    for (int w = 0; w < width; ++w) {
        columns[w] = col[w] + begin;
        output[w] = tile[w];
    }
    residual_rows<W>(view, g, 0, size, x, vbar, corr, columns, output, width, nullptr, nullptr);
    PeriodicResidualWords check;
    for (int w = 0; w < width; ++w) {
        check.words += size;
        check.mismatches += verification_word_mismatches(tile[w], res[w] + begin, size);
    }
    return check;
}

#endif
