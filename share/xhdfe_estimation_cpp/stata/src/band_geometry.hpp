// Included in the joint factor's anonymous namespace.
constexpr int kBandCalendar = 64;

struct BandPlan {
    std::vector<int> firm_at, position, starts;
    int q = 0;
    int step = 0;
    bool cycle = false;
    const char* reason = "shape";
};

BandPlan band_declined(const char* reason) {
    BandPlan out;
    out.reason = reason;
    return out;
}

#if RPCG_PERIODIC_PREP || RPCG_LINUX_CYCLIC
#include "periodic_band.hpp"
#endif

BandPlan detect_band(const internal::Geometry& g, const Shape& shape, u64 room, int threads
#if RPCG_PERIODIC_PREP || RPCG_LINUX_CYCLIC
                     , const internal::Team* period_team = nullptr, int proven_period = 0, int* workers = nullptr
#endif
                     ) {
    if (g.nb != 2 || g.merged || g.mult || g.L < 1 || g.L_op != g.L ||
        g.C_op != g.C || g.C != g.n || g.cell_ptr != g.row_ptr.data() ||
        shape.live != g.m || !g.large[0] || g.large[1] || g.offset[0] != 0)
        return band_declined("shape");
    const int m = g.offset[1], q = g.m - m;
    if (q < 2 || q > kBandCalendar || m < 2 * q || shape.widest != q ||
        static_cast<i64>(g.L) * q != g.C || g.cell_ptr[0] != 0)
        return band_declined("calendar");

    // Both peaks fit in the already-admitted ProbeData reservation. No band
    // buffer survives alongside the original probe's buffers on fallback.
    const u64 maps = sadd(smul(12, uv(m) + 1), smul(4, uv(q)));
    const u64 detect = sadd(maps, smul(12, uv(m)));
    const u64 values = sadd(sadd(maps, smul(8, uv(g.L) + 1)), smul(kSlack, uv(threads)));
    if (sadd(std::max(detect, values), kSlack) > room) return band_declined("memory");

    const int* firms = g.cc[0];
    const int* years = g.cc[1];
    std::vector<int> successor(m, -1), predecessor(m, -1), starts_by_code(m, 0);
    bool periodic_topology = false;
    int periodic_heads = 0, periodic_tails = 0, periodic_first = -1;
#if RPCG_PERIODIC_PREP || RPCG_LINUX_CYCLIC
    if (workers) *workers = 0;
    if (period_team && proven_period > 0) {
        int active = 0;
        periodic_topology = periodic_band_topology(g, proven_period, q, m, *period_team,
            successor, predecessor, starts_by_code, active, periodic_heads, periodic_tails, periodic_first);
        if (periodic_topology) {
            if (workers) *workers = active;
        } else {
            std::fill(successor.begin(), successor.end(), -1);
            std::fill(predecessor.begin(), predecessor.end(), -1);
            std::fill(starts_by_code.begin(), starts_by_code.end(), 0);
        }
    }
#endif
    if (!periodic_topology)
    for (int l = 0; l < g.L; ++l) {
        const int c0 = l * q;
        if (g.op_seg[l] != l || g.cell_ptr[l + 1] != c0 + q)
            return band_declined("segments");
        int previous = -1;
        for (int j = 0; j < q; ++j) {
            const int f = firms[c0 + j];
            if (years[c0 + j] != j) return band_declined("calendar");
            if (f < 0 || f >= m) return band_declined("code");
            if (previous < 0) {
                ++starts_by_code[f];
            } else {
                if (f == previous || (successor[previous] >= 0 && successor[previous] != f) ||
                    (predecessor[f] >= 0 && predecessor[f] != previous))
                    return band_declined("edge_conflict");
                successor[previous] = f;
                predecessor[f] = previous;
            }
            previous = f;
        }
    }

    int first = periodic_topology ? periodic_first : -1;
    int heads = periodic_topology ? periodic_heads : 0, tails = periodic_topology ? periodic_tails : 0;
    if (!periodic_topology)
    for (int f = 0; f < m; ++f) {
        if (predecessor[f] < 0) {
            first = f;
            ++heads;
        }
        if (successor[f] < 0) ++tails;
    }
    if (heads != tails || heads > 1) return band_declined("disconnected");
    const bool cycle = heads == 0;
    if (cycle) first = firms[0];
    BandPlan out;
    out.firm_at.reserve(static_cast<std::size_t>(m) + q);
    out.firm_at.resize(m);
    out.position.assign(m, -1);
    out.starts.assign(static_cast<std::size_t>(m) + 1, 0);
    int f = first;
    int periodic_step = 0;
    bool periodic_regular = true;
    for (int j = 0; j < m; ++j) {
        if (f < 0 || out.position[f] >= 0) return band_declined("disconnected");
        out.firm_at[j] = f;
        out.position[f] = j;
        out.starts[j + 1] = out.starts[j] + starts_by_code[f];
        if (periodic_topology && cycle) {
            const bool starts_here = starts_by_code[f] > 0;
            if (j == 0) periodic_regular = starts_here;
            else if (!periodic_step && j < q && starts_here) periodic_step = j;
            if (periodic_step > 0)
                periodic_regular = periodic_regular && (starts_here == (j % periodic_step == 0));
        }
        f = successor[f];
    }
    if (f != (cycle ? first : -1) || out.starts[m] != g.L)
        return band_declined("disconnected");

    // ProbeData's transposed segment list would produce these same
    // occurrences in this order. Confirm that before borrowing the list.
    const internal::Transpose& t = g.tr[0];
    if (t.has_mult || t.ptr.size() != static_cast<std::size_t>(m) + 1U || t.other.size() != 2 ||
        t.ptr[0] != 0 || t.ptr[m] != g.C ||
        t.seg.size() != static_cast<std::size_t>(g.C) || t.other[1].size() != t.seg.size())
        return band_declined("transpose");
    if (!periodic_topology)
    for (int firm = 0; firm < m; ++firm) {
        int prior = -1;
        if (t.ptr[firm] >= t.ptr[firm + 1] || t.ptr[firm + 1] > g.C)
            return band_declined("transpose");
        for (int a = t.ptr[firm]; a < t.ptr[firm + 1]; ++a) {
            const int l = t.seg[a], j = t.other[1][a];
            if (l <= prior || l >= g.L || j < 0 || j >= q || firms[l * q + j] != firm)
                return band_declined("transpose");
            prior = l;
        }
    }
    out.q = q;
    out.cycle = cycle;
    // Ordering is restricted further than assembly. Use the cycle's own
    // order only when the support is exactly a regular set of starts.
    if (cycle && periodic_topology) {
        if (periodic_step > 0 && m % periodic_step == 0 && q % periodic_step == 0 && periodic_regular)
            out.step = periodic_step;
    } else if (cycle) {
        int step = 1;
        while (step < q && out.starts[step] == out.starts[step + 1]) ++step;
        if (step < q && m % step == 0 && q % step == 0) {
            bool regular = true;
            for (int j = 0; j < m && regular; ++j)
                regular = (out.starts[j] < out.starts[j + 1]) == (j % step == 0);
            if (regular) out.step = step;
        }
    }
    out.reason = "eligible";
    return out;
}

#if RPCG_PERIODIC_PREP || RPCG_LINUX_CYCLIC
BandPlan detect_band_prepared(const internal::Geometry& g, const Shape& shape, u64 room, int threads,
                              int period, const Hooks& hooks, bool trace, bool audit) {
    const auto start = std::chrono::steady_clock::now();
    const internal::Team team(threads, hooks);
    int workers = 0;
    BandPlan out = detect_band(g, shape, room, threads, &team, period, &workers);
    const double seconds = internal::seconds_since(start);
    double audit_seconds = 0.0;
    long long words = 0, mismatches = 0;
    if (audit) {
        const auto audit_start = std::chrono::steady_clock::now();
        const BandPlan reference = detect_band(g, shape, room, threads);
        for (const auto* pair : {&out.firm_at, &out.position, &out.starts}) words += pair->size();
        mismatches += out.firm_at != reference.firm_at || out.position != reference.position || out.starts != reference.starts;
        mismatches += out.q != reference.q || out.step != reference.step || out.cycle != reference.cycle || std::strcmp(out.reason, reference.reason) != 0;
        audit_seconds = internal::seconds_since(audit_start);
        if (mismatches) throw std::runtime_error("Periodic band plan differs");
    }
    if (trace) {
        int starts = 0;
        for (std::size_t j = 1; j < out.starts.size(); ++j) starts += out.starts[j] > out.starts[j - 1];
        std::fprintf(stderr, "cpu_profile label=periodic_prep_band used=%d reason=%s period=%d q=%d step=%d cycle=%d starts=%d workers=%d words=%lld seconds=%.9g audit_seconds=%.9g mismatches=%lld\n",
            workers > 0, out.reason, period, out.q, out.step, out.cycle, starts, workers, words, seconds, audit_seconds, mismatches);
    }
    return out;
}
#endif

struct BandEntry {
    int code;
    int count;
};

// Count start positions of windows containing each pair, in an unwrapped
// interval on the chain or cycle. Each pair can be in at most one such
// orientation because m >= 2q. Distances alone do not imply an entry.
int band_neighbours(const BandPlan& band, int firm, BandEntry* entries) {
    const int q = band.q, m = static_cast<int>(band.firm_at.size());
    const int p = band.position[firm];
    int size = 0;
    for (int d = 1 - q; d < q; ++d) {
        if (d == 0) continue;
        int b = p + d;
        if (b < 0 || b >= m) {
            if (!band.cycle) continue;
            b += b < 0 ? m : -m;
        }
        const int other = band.firm_at[b];
        if (other >= firm) continue;
        int lo = p + std::max(0, d) - q + 1;
        int hi = p + std::min(0, d);
        int count;
        if (!band.cycle) {
            lo = std::max(0, lo);
            hi = std::min(m - q, hi);
            count = hi >= lo ? band.starts[hi + 1] - band.starts[lo] : 0;
        } else if (hi < 0) {
            count = band.starts[m + hi + 1] - band.starts[m + lo];
        } else if (lo < 0) {
            count = band.starts[m] - band.starts[m + lo] + band.starts[hi + 1];
        } else {
            count = band.starts[hi + 1] - band.starts[lo];
        }
        if (count > 0) {
            if (entries) entries[size] = {other, count};
            ++size;
        }
    }
    return size;
}

bool band_pattern(const BandPlan& band, UpperCsc& a, long long& max_t, u64& sort_units) {
    const int m = static_cast<int>(band.firm_at.size());
    a.n = m + band.q;
    a.p.assign(static_cast<std::size_t>(a.n) + 1, 0);
    max_t = 0;
    sort_units = 0;
    for (int j = 0; j < a.n; ++j) {
        const int count = j < m ? band_neighbours(band, j, nullptr) : j;
        a.p[j + 1] = a.p[j] + count + 1;
        max_t = std::max(max_t, static_cast<long long>(count));
        sort_units = sadd(sort_units, smul(uv(count), log2_ceil_plus1(uv(count))));
    }
    return a.p.back() <= INT_MAX;
}

RPCG_EXACT_FP void band_negative_prefix(std::vector<double>& sums, double term) {
    RPCG_EXACT_FP_BODY
    for (std::size_t i = 1; i < sums.size(); ++i) sums[i] = sums[i - 1] + term;
}

RPCG_EXACT_FP void band_firm_values(const internal::Geometry& g, const BandPlan& band, UpperCsc& a,
                                     const std::vector<double>& rho, const std::vector<double>& sums,
                                     double minus, double plus, double diagonal, int f) {
    RPCG_EXACT_FP_BODY
    const int q = band.q, m = static_cast<int>(band.firm_at.size());
    BandEntry entries[2 * (kBandCalendar - 1)];
    const int count = band_neighbours(band, f, entries);
    std::sort(entries, entries + count, [](const BandEntry& x, const BandEntry& y) { return x.code < y.code; });
    std::size_t out = static_cast<std::size_t>(a.p[f]);
    for (int j = 0; j < count; ++j, ++out) {
        const auto [other, n] = entries[j];
        a.i[out] = other;
        a.x[out] = (sums[n] * rho[other]) * rho[f];
    }
    a.i[out] = f;
    a.x[out] = diagonal;

    const internal::Transpose& t = g.tr[0];
    double calendar[kBandCalendar] = {};
    for (int at = t.ptr[f]; at < t.ptr[f + 1]; ++at) {
        const int match = t.other[1][at];
        for (int j = 0; j < q; ++j) calendar[j] += j == match ? plus : minus;
    }
    for (int j = 0; j < q; ++j) {
        const int column = m + j;
        out = static_cast<std::size_t>(a.p[column]) + f;
        a.i[out] = f;
        a.x[out] = (calendar[j] * rho[f]) * rho[column];
    }
}

RPCG_EXACT_FP void band_year_values(UpperCsc& a, const std::vector<double>& rho, int firms,
                                     double sum, double diagonal) {
    RPCG_EXACT_FP_BODY
    for (int col = firms; col < a.n; ++col) {
        std::size_t out = static_cast<std::size_t>(a.p[col]) + firms;
        for (int row = firms; row < col; ++row, ++out) {
            a.i[out] = row;
            a.x[out] = (sum * rho[row]) * rho[col];
        }
        a.i[out] = col;
        a.x[out] = diagonal;
    }
}

RPCG_EXACT_FP void band_values(const internal::Geometry& g, const BandPlan& band, const std::vector<double>& rho,
                               double delta, UpperCsc& a, ValuesTeam& crew) {
    RPCG_EXACT_FP_BODY
    const int m = static_cast<int>(band.firm_at.size());
    a.i.resize(static_cast<std::size_t>(a.p.back()));
    a.x.resize(a.i.size());
    // Match the frozen MinGW values_columns: one reciprocal per segment and row scaling first.
    const double reciprocal = 1.0 / static_cast<double>(band.q);
    const double minus = -reciprocal;
    const double plus = static_cast<double>(band.q - 1) * reciprocal;
    const double diagonal = 1.0 + delta;
    std::vector<double> sums(static_cast<std::size_t>(g.L) + 1, 0.0);
    band_negative_prefix(sums, minus);
    int threads = values_parallel_switch() ? crew.threads : 1;
#if defined(_OPENMP)
    if (omp_in_parallel()) threads = 1;
#else
    threads = 1;
#endif
    const internal::Team team(threads, crew.hooks);
    std::vector<char> active(static_cast<std::size_t>(threads), 0);
    std::atomic<int> observed(1);
    const int parts = std::min(m, 384);
    team.run(parts, [&](int p) {
        active[internal::thread_slot()] = 1;
#if defined(_OPENMP)
        observed.store(omp_get_num_threads(), std::memory_order_relaxed);
#endif
        const int lo = static_cast<int>(internal::part_begin(m, p, parts));
        const int hi = static_cast<int>(internal::part_begin(m, p + 1, parts));
        for (int f = lo; f < hi; ++f) band_firm_values(g, band, a, rho, sums, minus, plus, diagonal, f);
    });
    band_year_values(a, rho, m, sums.back(), diagonal);
    crew.team = observed.load(std::memory_order_relaxed);
    crew.workers = static_cast<int>(std::count(active.begin(), active.end(), 1));
    crew.areas = 0;
    crew.units = parts;
    // The vector and per-thread scratch were charged to the Probe reserve.
    crew.bytes = 0;
}
