// Included in the joint factor after band_geometry.hpp.

RPCG_EXACT_FP void grounded_roots(const internal::Geometry& g, const BandPlan& band, std::vector<double>& rho) {
    RPCG_EXACT_FP_BODY
    const int m = g.offset[1], q = band.q;
    const auto& t = g.tr[0];
    for (int f = 0; f < m; ++f) {
        const i64 numerator = static_cast<i64>(q - 1) * (t.ptr[f + 1] - t.ptr[f]);
        rho[f] = band.position[f] < band.step ? 0.0 : std::sqrt(static_cast<double>(q) / numerator);
    }
    const double year = std::sqrt(static_cast<double>(q) / (static_cast<i64>(q - 1) * g.L));
    rho[m] = 0.0;
    std::fill(rho.begin() + m + 1, rho.end(), year);
}

#if RPCG_PAIRED_STATE
RPCG_EXACT_FP void grounded_root_range(const internal::Geometry& g, const BandPlan& band,
                                      std::vector<double>& rho, int begin, int end) {
    RPCG_EXACT_FP_BODY
    const int q = band.q;
    const auto& t = g.tr[0];
    for (int f = begin; f < end; ++f) {
        const i64 numerator = static_cast<i64>(q - 1) * (t.ptr[f + 1] - t.ptr[f]);
        rho[f] = band.position[f] < band.step ? 0.0 : std::sqrt(static_cast<double>(q) / numerator);
    }
}

RPCG_EXACT_FP bool grounded_roots_parallel(const internal::Geometry& g, const BandPlan& band,
                                          std::vector<double>& rho, const internal::Team& team) {
    RPCG_EXACT_FP_BODY
    const char* disabled = std::getenv("XHDFE_PAIRED_TILES_DISABLE");
    const char* portable = std::getenv("XHDFE_PERIODIC_AVX2_DISABLE");
    if (team.threads() <= 1 || (disabled && std::strcmp(disabled, "1") == 0) ||
        (portable && std::strcmp(portable, "1") == 0)) return false;
    const unsigned controls = _mm_getcsr() & ~0x3fu;
    const char* audit_switch = std::getenv("XHDFE_PAIRED_TILES_AUDIT");
    const bool audit = audit_switch && std::strcmp(audit_switch, "1") == 0;
    const int m = g.offset[1], q = band.q, parts = std::min(m, 384);
    std::vector<int> slots(audit ? parts : 0);
    std::atomic<bool> compatible{true};
    team.run(parts, [&](int p) {
        if (audit) slots[p] = internal::thread_slot();
        if ((_mm_getcsr() & ~0x3fu) != controls) {
            compatible.store(false, std::memory_order_relaxed);
            return;
        }
        const int lo = static_cast<int>(internal::part_begin(m, p, parts));
        const int hi = static_cast<int>(internal::part_begin(m, p + 1, parts));
        grounded_root_range(g, band, rho, lo, hi);
    });
    if (!compatible.load(std::memory_order_relaxed)) {
        if (audit) std::cerr << "cpu_profile label=grounded_roots_parallel used=0 reason=fp_controls\n";
        return false;
    }
    const double year = std::sqrt(static_cast<double>(q) / (static_cast<i64>(q - 1) * g.L));
    rho[m] = 0.0;
    std::fill(rho.begin() + m + 1, rho.end(), year);
    if (audit) {
        std::sort(slots.begin(), slots.end());
        const auto workers = std::unique(slots.begin(), slots.end()) - slots.begin();
        std::vector<double> reference(rho.size());
        grounded_roots(g, band, reference);
        const auto mismatches = internal::verification_word_mismatches(rho.data(), reference.data(), rho.size());
        std::cerr << "cpu_profile label=grounded_roots_parallel used=1 reason=none firms=" << m << " parts=" << parts
                  << " workers=" << workers << " words=" << rho.size() << " mismatches=" << mismatches << '\n';
        if (mismatches) throw std::runtime_error("Parallel grounded roots differ");
    }
    return true;
}
#endif

RPCG_EXACT_FP void grounded_firm(const internal::Geometry& g, const BandPlan& band, UpperCsc& a,
                                const std::vector<double>& rho, double reciprocal, int firm) {
    RPCG_EXACT_FP_BODY
    const int m = g.offset[1], q = band.q;
    BandEntry entries[2 * (kBandCalendar - 1)];
    const int count = band_neighbours(band, firm, entries);
    std::sort(entries, entries + count, [](const BandEntry& x, const BandEntry& y) { return x.code < y.code; });
    std::size_t out = static_cast<std::size_t>(a.p[firm]);
    for (int j = 0; j < count; ++j, ++out) {
        const auto [other, n] = entries[j];
        a.i[out] = other;
        a.x[out] = ((-static_cast<double>(n) * reciprocal) * rho[other]) * rho[firm];
    }
    a.i[out] = firm;
    a.x[out] = 1.0;

    const auto& t = g.tr[0];
    int observed[kBandCalendar] = {};
    for (int index = t.ptr[firm]; index < t.ptr[firm + 1]; ++index) ++observed[t.other[1][index]];
    const i64 total = t.ptr[firm + 1] - t.ptr[firm];
    for (int j = 0; j < q; ++j) {
        const i64 numerator = static_cast<i64>(q) * observed[j] - total;
        out = static_cast<std::size_t>(a.p[m + j]) + firm;
        a.i[out] = firm;
        a.x[out] = ((static_cast<double>(numerator) * reciprocal) * rho[firm]) * rho[m + j];
    }
}

RPCG_EXACT_FP void grounded_years(const internal::Geometry& g, UpperCsc& a,
                                const std::vector<double>& rho, double reciprocal) {
    RPCG_EXACT_FP_BODY
    const int m = g.offset[1];
    const double pair = -static_cast<double>(g.L) * reciprocal;
    for (int j = m; j < a.n; ++j) {
        std::size_t out = static_cast<std::size_t>(a.p[j]) + m;
        for (int i = m; i < j; ++i, ++out) {
            a.i[out] = i;
            a.x[out] = (pair * rho[i]) * rho[j];
        }
        a.i[out] = j;
        a.x[out] = 1.0;
    }
}

RPCG_EXACT_FP void grounded_values(const internal::Geometry& g, const BandPlan& band, std::vector<double>& rho,
                                  UpperCsc& a, ValuesTeam& crew) {
    RPCG_EXACT_FP_BODY
    const int m = g.offset[1];
    const double reciprocal = 1.0 / band.q;
    a.i.resize(static_cast<std::size_t>(a.p.back()));
    a.x.resize(a.i.size());
    // The rank proof fixes one firm per class and year zero. These scales are
    // applied to both the RHS and solution. The anchored diagonal stays one.
    int threads = values_parallel_switch() ? crew.threads : 1;
#if defined(_OPENMP)
    if (omp_in_parallel()) threads = 1;
#else
    threads = 1;
#endif
    const internal::Team team(threads, crew.hooks);
#if RPCG_PAIRED_STATE
    if (!grounded_roots_parallel(g, band, rho, team))
#endif
        grounded_roots(g, band, rho);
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
        for (int f = lo; f < hi; ++f) grounded_firm(g, band, a, rho, reciprocal, f);
    });
    grounded_years(g, a, rho, reciprocal);
    crew.team = observed.load(std::memory_order_relaxed);
    crew.workers = static_cast<int>(std::count(active.begin(), active.end(), 1));
    crew.units = parts;
}
