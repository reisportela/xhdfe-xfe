// Included in the joint recurrence after its period and AVX2 helpers.
#ifndef HDFE_LOCAL_RHS_AVX2_HPP
#define HDFE_LOCAL_RHS_AVX2_HPP

// Each lane represents a column. All three sums over the ten observations
// retain the row order of rhs_segment; none is a horizontal vector reduction.
RPCG_AVX2_INLINE void rhs_transpose_four(const double* const* col, int i, __m256d* out) {
    const __m256d a = _mm256_loadu_pd(col[0] + i), b = _mm256_loadu_pd(col[1] + i);
    const __m256d c = _mm256_loadu_pd(col[2] + i), d = _mm256_loadu_pd(col[3] + i);
    const __m256d ab0 = _mm256_unpacklo_pd(a, b), ab1 = _mm256_unpackhi_pd(a, b);
    const __m256d cd0 = _mm256_unpacklo_pd(c, d), cd1 = _mm256_unpackhi_pd(c, d);
    out[0] = _mm256_permute2f128_pd(ab0, cd0, 0x20);
    out[1] = _mm256_permute2f128_pd(ab1, cd1, 0x20);
    out[2] = _mm256_permute2f128_pd(ab0, cd0, 0x31);
    out[3] = _mm256_permute2f128_pd(ab1, cd1, 0x31);
}

template <int Width>
RPCG_AVX2_INLINE __m128d rhs_upper_load(const double* v) {
    if constexpr (Width == 6) return _mm_loadu_pd(v + 4);
    else return _mm_load_sd(v + 4);
}

template <int Width>
RPCG_AVX2_INLINE void rhs_upper_store(double* v, __m128d x) {
    if constexpr (Width == 6) _mm_storeu_pd(v + 4, x);
    else _mm_store_sd(v + 4, x);
}

template <int Width>
RPCG_AVX2_FP void rhs_avx2_part(const Geometry& g, int begin, int end, const double* const* col,
                              const double* origin, double* mean, double* delta,
                              double* acc, double* st, const AheadHints& hints) {
    static_assert(Width == 5 || Width == 6);
    constexpr int W = 8, Rows = 10;
    const __m256d origin0 = _mm256_loadu_pd(origin);
    const __m128d origin1 = rhs_upper_load<Width>(origin);
    __m256d stats0[kStats];
    __m128d stats1[kStats];
    for (int s = 0; s < kStats; ++s) {
        stats0[s] = _mm256_loadu_pd(st + s * W);
        stats1[s] = rhs_upper_load<Width>(st + s * W);
    }
    double* const year = acc + static_cast<std::size_t>(g.offset[1]) * W;
    const int* const firm = g.cc[0];
    for (int l = begin; l < end; ++l) {
        const int row = g.row_ptr[l];
        __m256d v0[Rows];
        __m128d v1[Rows];
        rhs_transpose_four(col, row, v0);
        rhs_transpose_four(col, row + 4, v0 + 4);
        const __m128d a = _mm_loadu_pd(col[0] + row + 8), b = _mm_loadu_pd(col[1] + row + 8);
        const __m128d c = _mm_loadu_pd(col[2] + row + 8), d = _mm_loadu_pd(col[3] + row + 8);
        v0[8] = _mm256_set_m128d(_mm_unpacklo_pd(c, d), _mm_unpacklo_pd(a, b));
        v0[9] = _mm256_set_m128d(_mm_unpackhi_pd(c, d), _mm_unpackhi_pd(a, b));
        for (int j = 0; j < Rows; j += 2) {
            const __m128d u = _mm_loadu_pd(col[4] + row + j);
            __m128d v = _mm_setzero_pd();
            if constexpr (Width == 6) v = _mm_loadu_pd(col[5] + row + j);
            v1[j] = _mm_unpacklo_pd(u, v);
            v1[j + 1] = _mm_unpackhi_pd(u, v);
        }

        __m256d hi0 = _mm256_setzero_pd();
        __m128d hi1 = _mm_setzero_pd();
        for (int j = 0; j < Rows; ++j) {
            hi0 = _mm256_add_pd(hi0, v0[j]);
            hi1 = _mm_add_pd(hi1, v1[j]);
        }
        const __m256d inv0 = _mm256_set1_pd(g.seg_inv[l]);
        const __m128d inv1 = _mm256_castpd256_pd128(inv0);
        hi0 = _mm256_mul_pd(hi0, inv0);
        hi1 = _mm_mul_pd(hi1, inv1);
        __m256d small0 = _mm256_setzero_pd();
        __m128d small1 = _mm_setzero_pd();
        for (int j = 0; j < Rows; ++j) {
            small0 = _mm256_add_pd(small0, _mm256_sub_pd(v0[j], hi0));
            small1 = _mm_add_pd(small1, _mm_sub_pd(v1[j], hi1));
        }
        small0 = _mm256_mul_pd(small0, inv0);
        small1 = _mm_mul_pd(small1, inv1);
        double* const hi = mean + static_cast<std::size_t>(l) * W;
        double* const small = delta + static_cast<std::size_t>(l) * W;
        _mm256_storeu_pd(hi, hi0);
        _mm256_storeu_pd(small, small0);
        rhs_upper_store<Width>(hi, hi1);
        rhs_upper_store<Width>(small, small1);
        for (int w = Width; w < W; ++w) hi[w] = small[w] = 0.0;

        for (int j = 0; j < Rows; ++j) {
            const int rr = row + j;
            if (rr < hints.last)
                for (int k = 0; k < hints.hints; ++k)
                    __builtin_prefetch(acc + static_cast<std::size_t>(hints.offset[k] + hints.code_ahead[k][rr]) * W, 1, 3);
            const __m256d value0 = v0[j];
            const __m128d value1 = v1[j];
            const __m256d dev0 = _mm256_sub_pd(_mm256_sub_pd(value0, hi0), small0);
            const __m128d dev1 = _mm_sub_pd(_mm_sub_pd(value1, hi1), small1);
            const __m256d shifted0 = _mm256_sub_pd(value0, origin0);
            const __m128d shifted1 = _mm_sub_pd(value1, origin1);
            stats0[0] = _mm256_add_pd(stats0[0], _mm256_mul_pd(value0, value0));
            stats1[0] = _mm_add_pd(stats1[0], _mm_mul_pd(value1, value1));
            stats0[1] = _mm256_add_pd(stats0[1], _mm256_mul_pd(dev0, dev0));
            stats1[1] = _mm_add_pd(stats1[1], _mm_mul_pd(dev1, dev1));
            stats0[2] = _mm256_add_pd(stats0[2], value0);
            stats1[2] = _mm_add_pd(stats1[2], value1);
            stats0[3] = _mm256_add_pd(stats0[3], shifted0);
            stats1[3] = _mm_add_pd(stats1[3], shifted1);
            stats0[4] = _mm256_add_pd(stats0[4], _mm256_mul_pd(shifted0, shifted0));
            stats1[4] = _mm_add_pd(stats1[4], _mm_mul_pd(shifted1, shifted1));
            // The complete period proof established g.cc[1][rr] == j and
            // the identity of both geometry code arrays with Problem::codes.
            double* const f = acc + static_cast<std::size_t>(firm[rr]) * W;
            double* const t = year + j * W;
            _mm256_storeu_pd(f, _mm256_add_pd(_mm256_loadu_pd(f), dev0));
            rhs_upper_store<Width>(f, _mm_add_pd(rhs_upper_load<Width>(f), dev1));
            _mm256_storeu_pd(t, _mm256_add_pd(_mm256_loadu_pd(t), dev0));
            rhs_upper_store<Width>(t, _mm_add_pd(rhs_upper_load<Width>(t), dev1));
        }
    }
    for (int s = 0; s < kStats; ++s) {
        _mm256_storeu_pd(st + s * W, stats0[s]);
        rhs_upper_store<Width>(st + s * W, stats1[s]);
    }
}

inline bool rhs_avx2_fp_compatible(unsigned controls) noexcept {
    // Round to nearest, masked exceptions, matching denormal controls.
    return (controls & 0x7f80u) == 0x1f80u && periodic_residual_fp() == controls;
}

inline bool rhs_avx2_explicit_joint_passes() noexcept {
    // The engine applies these exclusions as well. Inspect the same snapshot
    // without reporting a second consumption of its optimisation options.
    constexpr const char* names[] = {
        "XHDFE_REDUCED_PCG_JOINT_PROBE_PARALLEL", "XHDFE_REDUCED_PCG_JOINT_PATTERN_PARALLEL",
        "XHDFE_REDUCED_PCG_JOINT_TRANSPOSE_PARALLEL", "XHDFE_REDUCED_PCG_JOINT_VALUES_PARALLEL",
    };
    const auto* controls = hdfe::detail::active_runtime_controls();
    for (const char* name : names)
        if ((controls && controls->find(name)) ||
            ((!controls || controls->legacy_environment()) && std::getenv(name))) return true;
    return false;
}

constexpr int kRhsAvx2Parts = 48;
struct RhsAvx2Run {
    const char* reason = "scope";
    bool enabled = false;
    bool trace = false;
    bool audit = false;
    unsigned controls = 0;
    int slots[kRhsAvx2Parts] = {};
    int teams[kRhsAvx2Parts] = {};
    int segments[kRhsAvx2Parts] = {};
};

template <int W>
RhsAvx2Run rhs_avx2_plan(const Problem& p, const Config& cfg, const Geometry& g, const Work& work,
                        const Report& rep, int col0, int width, int parts) {
    RhsAvx2Run out;
    out.audit = periodic_prep_switch("XHDFE_RHS_AVX2_AUDIT");
    out.trace = out.audit || cfg.profile_products;
    if constexpr (W != 8) return out;
    if (!cfg.escalation || !cfg.direct_band || !cfg.ground_band || !cfg.periodic_search || !cfg.fused_gram ||
        cfg.companion || cfg.split_short || cfg.use_ssor || cfg.runs || cfg.on_iteration ||
        cfg.test_joint_force || cfg.test_joint_fail || cfg.test_joint_count_fail || cfg.test_joint_memory_after_build ||
        cfg.force_decline_geometry || cfg.force_decline_iterate || rep.apply_fine_alloc_failed ||
        !(cfg.chat_stop > 0.0) || !(cfg.escalation_tol > 0.0) || cfg.max_iter < kDirectMinimum ||
        rep.escalation.direct.refused || rep.escalation.closed ||
        cfg.blocks != kRhsAvx2Parts || parts <= 0 || parts > kRhsAvx2Parts ||
        p.cols != 11 || !p.columns || !p.residuals || !p.residuals[0] || !p.residuals[1] ||
        !((col0 == 0 && width == 6) || (col0 == 6 && width == 5))) return out;
    if (col0 == 6 && (rep.escalation.direct.groups != 1 || !rep.escalation.direct.ground_attempted ||
                     rep.escalation.direct.active_columns != 6 || rep.escalation.reopened || rep.iterations != 1)) return out;
    if (!periodic_prep_enabled() || periodic_prep_switch("XHDFE_RHS_AVX2_DISABLE")) {
        out.reason = "disabled";
        return out;
    }
    if (rhs_avx2_explicit_joint_passes()) { out.reason = "override"; return out; }
    out.reason = "geometry";
    if (work.periodic_degree != 5 || g.small_levels != 10 || g.large.size() != 2 || !g.large[0] || g.large[1] ||
        g.small_list.size() != 1 || g.small_list[0] != 1 || g.offset.size() != 3 ||
        g.offset[0] != 0 || g.offset[1] <= 0 || g.offset[2] != g.m || g.m - g.offset[1] != 10 ||
        !periodic_residual_layout<8>(p, g, work.periodic_segments, static_cast<std::size_t>(g.L) * W).period ||
        direct_diameter(g) < kDirectMinimum) return out;
    out.reason = "columns";
    if (hdfe::detail::deterministic_parallel_chunk_count(p.n) != hdfe::detail::kTierGramChunks) return out;
    const auto first_x = reinterpret_cast<std::uintptr_t>(p.residuals[1]);
    for (int j = 0; j < p.cols; ++j) {
        if (!p.columns[j] || !p.residuals[j]) return out;
        if (j > 0 && reinterpret_cast<std::uintptr_t>(p.residuals[j]) !=
            first_x + static_cast<std::size_t>(j - 1) * p.n * sizeof(double)) return out;
    }
    const auto dispatch = periodic_avx2_dispatch();
    out.controls = periodic_residual_fp();
    const bool compatible = rhs_avx2_fp_compatible(out.controls);
    out.enabled = dispatch.enabled(true, compatible, W, col0, width);
    out.reason = out.enabled ? "none" : dispatch.disabled ? "disabled" :
                 !dispatch.supported ? "cpu" : "fp_controls";
    return out;
}

template <int W>
bool rhs_avx2_try_part(RhsAvx2Run& plan, const Geometry& g, int b, int begin, int end,
                       const double* const* col, int width, const double* origin,
                       double* mean, double* delta, double* acc, double* st, const AheadHints& hints) {
    if constexpr (W == 8) {
        if (!plan.enabled) return false;
        const bool compatible = rhs_avx2_fp_compatible(plan.controls);
        if (plan.trace) {
            plan.slots[b] = compatible ? thread_slot() : -1;
#if defined(_OPENMP)
            plan.teams[b] = omp_get_num_threads();
#else
            plan.teams[b] = 1;
#endif
            plan.segments[b] = compatible ? end - begin : 0;
        }
        // An incompatible worker uses the portable kernel for its whole
        // private interval. There is no cross-interval floating-point state.
        if (!compatible) return false;
        if (width == 6) rhs_avx2_part<6>(g, begin, end, col, origin, mean, delta, acc, st, hints);
        else rhs_avx2_part<5>(g, begin, end, col, origin, mean, delta, acc, st, hints);
        return true;
    }
    return false;
}

struct RhsAvx2Check {
    long long hi = 0, delta = 0, stats = 0, priv = 0, gv = 0;
    long long mismatches() const noexcept { return hi + delta + stats + priv + gv; }
};

inline RhsAvx2Check rhs_avx2_compare(const Problem& p, const Geometry& g, const Team& team,
                                     const std::vector<int>& bounds, int width, const double* const* col,
                                     const double* origin, const double* mean, const double* delta,
                                     const double* acc, const double* stats, const double* gv,
                                     const AheadHints& hints, unsigned controls, std::size_t room) {
    constexpr int W = 8;
    const int parts = static_cast<int>(bounds.size()) - 1;
    const std::size_t mw = static_cast<std::size_t>(g.m) * W;
    if (parts <= 0 || parts > kRhsAvx2Parts || !mw || room < 4096 ||
        mw > ((room - 4096) / sizeof(double)) / (static_cast<std::size_t>(parts) + 1U))
        throw std::runtime_error("RHS AVX2 audit memory");
    Buffer<double> reference, reduced;
    reference.allocate(static_cast<std::size_t>(parts) * mw);
    reduced.allocate(mw);
    RhsAvx2Check checks[kRhsAvx2Parts];
    bool incompatible[kRhsAvx2Parts] = {};
    team.run(parts, [&](int b) {
        if (!rhs_avx2_fp_compatible(controls)) { incompatible[b] = true; return; }
        double* const dst = reference.data() + static_cast<std::size_t>(b) * mw;
        std::fill(dst, dst + mw, 0.0);
        double st[kStats * W] = {};
        for (int l = bounds[b]; l < bounds[b + 1]; ++l) {
            double hi[W], small[W];
            rhs_segment<W>(p, g, l, col, width, origin, hi, small, dst, st, &hints);
            checks[b].hi += verification_word_mismatches(hi, mean + static_cast<std::size_t>(l) * W, W);
            checks[b].delta += verification_word_mismatches(small, delta + static_cast<std::size_t>(l) * W, W);
        }
        checks[b].stats = verification_word_mismatches(st, stats + static_cast<std::size_t>(b) * kStats * W, kStats * W);
        checks[b].priv = verification_word_mismatches(dst, acc + static_cast<std::size_t>(b) * mw, mw);
    });
    RhsAvx2Check check;
    for (int b = 0; b < parts; ++b) {
        if (incompatible[b]) throw std::runtime_error("RHS AVX2 reference FP controls differ");
        check.hi += checks[b].hi; check.delta += checks[b].delta;
        check.stats += checks[b].stats; check.priv += checks[b].priv;
    }
    const int units = std::max(1, (g.m + kVectorUnit - 1) / kVectorUnit);
    std::atomic<long long> differences{0};
    std::atomic<bool> compatible{true};
    team.run(units, [&](int unit) {
        if (!rhs_avx2_fp_compatible(controls)) { compatible.store(false, std::memory_order_relaxed); return; }
        const std::size_t i0 = static_cast<std::size_t>(unit) * kVectorUnit * W;
        const std::size_t i1 = std::min(mw, static_cast<std::size_t>(unit + 1) * kVectorUnit * W);
        for (std::size_t i = i0; i < i1; ++i) {
            double sum = 0.0;
            for (int b = 0; b < parts; ++b) sum += reference[static_cast<std::size_t>(b) * mw + i];
            reduced[i] = sum;
        }
        differences.fetch_add(verification_word_mismatches(reduced.data() + i0, gv + i0, i1 - i0), std::memory_order_relaxed);
    });
    if (!compatible.load(std::memory_order_relaxed)) throw std::runtime_error("RHS AVX2 reduction FP controls differ");
    check.gv = differences.load(std::memory_order_relaxed);
    return check;
}

template <int W>
void rhs_avx2_finish(const RhsAvx2Run& plan, const Problem& p, const Config& cfg, const Geometry& g,
                     const Team& team, const Work& work, const Report& rep, const std::vector<int>& bounds,
                     int col0, int width, const double* const* col, const double* origin, const AheadHints& hints,
                     std::chrono::steady_clock::time_point& rhs_start) {
    if (!plan.trace) return;
    const auto trace_start = std::chrono::steady_clock::now();
    const int parts = static_cast<int>(bounds.size()) - 1;
    int used = 0, segments = 0, workers = 0, actual_team = 0;
    int slots[kRhsAvx2Parts];
    if (plan.enabled) {
        for (int b = 0; b < parts; ++b) {
            used += plan.segments[b] > 0;
            segments += plan.segments[b];
            actual_team = std::max(actual_team, plan.teams[b]);
            slots[b] = plan.segments[b] > 0 ? plan.slots[b] : -1;
        }
        workers = periodic_prep_workers(slots, parts);
    }
    std::fprintf(stderr, "cpu_profile label=rhs_avx2 group=%d width=%d used=%d reason=%s period=%d degree=%d q=%d rparts=%d team=%d workers=%d avx_parts=%d segments=%d loaded_words=%lld fp_fallback=%d fp_controls=%u seconds=%.9g\n",
        col0, width, used > 0, plan.enabled && used != parts ? "fp_controls" : plan.reason, work.periodic_segments,
        work.periodic_degree, g.small_levels, parts, actual_team, workers, used, segments, 10LL * segments * width,
        plan.enabled ? parts - used : 0, plan.controls, std::chrono::duration<double>(trace_start - rhs_start).count());
    if constexpr (W == 8) {
        if (plan.audit && used) {
            if (used != parts) throw std::runtime_error("RHS AVX2 proof has portable intervals");
            const auto audit_start = std::chrono::steady_clock::now();
            const std::size_t room = rep.bytes <= cfg.memory_budget && rep.apply_extra <= cfg.memory_budget - rep.bytes ?
                cfg.memory_budget - rep.bytes - rep.apply_extra : 0U;
            const RhsAvx2Check check = rhs_avx2_compare(p, g, team, bounds, width, col, origin, work.vbar.data(),
                work.corr.data(), work.arena.data(), work.stats.data(), work.g.data(), hints, plan.controls, room);
            for (int b = 0; b < parts; ++b) {
                const double* st = work.stats.data() + static_cast<std::size_t>(b) * kStats * W;
                for (int w = 0; w < width; ++w)
                    std::fprintf(stderr, "cpu_profile label=rhs_avx2_stats col=%d part=%d v2=%.17g d2=%.17g v=%.17g shifted=%.17g shifted2=%.17g\n",
                        col0 + w, b, st[w], st[W + w], st[2 * W + w], st[3 * W + w], st[4 * W + w]);
            }
            const long long mw = static_cast<long long>(g.m) * W;
            std::fprintf(stderr, "cpu_profile label=rhs_avx2_audit group=%d hi_words=%lld delta_words=%lld stats_words=%d private_words=%lld gv_words=%lld hi_mismatches=%lld delta_mismatches=%lld stats_mismatches=%lld private_mismatches=%lld gv_mismatches=%lld mismatches=%lld reference_bytes=%lld seconds=%.9g\n",
                col0, static_cast<long long>(g.L) * W, static_cast<long long>(g.L) * W, parts * kStats * W,
                parts * mw, mw, check.hi, check.delta, check.stats, check.priv, check.gv, check.mismatches(),
                (parts + 1LL) * mw * static_cast<long long>(sizeof(double)), seconds_since(audit_start));
            if (check.mismatches()) throw std::runtime_error("RHS AVX2 differs from original");
        }
    }
    rhs_start += std::chrono::steady_clock::now() - trace_start;
}

#endif
