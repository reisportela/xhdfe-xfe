// Included in the joint recurrence after the portable and AVX2 kernels.
#ifndef HDFE_LOCAL_PAIRED_TILES_HPP
#define HDFE_LOCAL_PAIRED_TILES_HPP

RPCG_AVX2_FP inline void accumulate_paired_gram(int begin, int end, double* const* column,
                                       hdfe::detail::TierGramChunk& part) {
    Avx2GramRow<0> a; Avx2GramRow<1> b; Avx2GramRow<2> c; Avx2GramRow<3> d; Avx2GramRow<4> e;
    Avx2GramRow<5> f; Avx2GramRow<6> g; Avx2GramRow<7> h; Avx2GramRow<8> j; Avx2GramRow<9> k;
    a.load(part); b.load(part); c.load(part); d.load(part); e.load(part);
    f.load(part); g.load(part); h.load(part); j.load(part); k.load(part);
    __m256d sum0 = _mm256_loadu_pd(part.x), sum5 = _mm256_loadu_pd(part.x + 5);
    double sum4 = part.x[4], sum9 = part.x[9];
    for (int i = begin; i < end; ++i) {
        double x[10];
        for (int q = 0; q < 10; ++q) x[q] = column[q + 1][i];
        const __m256d factors0 = _mm256_setr_pd(column[0][i], x[0], x[1], x[2]);
        const __m256d factors1 = _mm256_setr_pd(x[3], x[4], x[5], x[6]);
        const __m256d factors2 = _mm256_setr_pd(x[7], x[8], x[9], 0.0);
        a.add(x[0], factors0, factors1, factors2);
        b.add(x[1], factors0, factors1, factors2);
        c.add(x[2], factors0, factors1, factors2);
        d.add(x[3], factors0, factors1, factors2);
        e.add(x[4], factors0, factors1, factors2);
        f.add(x[5], factors0, factors1, factors2);
        g.add(x[6], factors0, factors1, factors2);
        h.add(x[7], factors0, factors1, factors2);
        j.add(x[8], factors0, factors1, factors2);
        k.add(x[9], factors0, factors1, factors2);
        sum0 = _mm256_add_pd(sum0, _mm256_setr_pd(x[0], x[1], x[2], x[3]));
        sum4 += x[4];
        sum5 = _mm256_add_pd(sum5, _mm256_setr_pd(x[5], x[6], x[7], x[8]));
        sum9 += x[9];
    }
    a.store(part); b.store(part); c.store(part); d.store(part); e.store(part);
    f.store(part); g.store(part); h.store(part); j.store(part); k.store(part);
    _mm256_storeu_pd(part.x, sum0);
    _mm256_storeu_pd(part.x + 5, sum5);
    part.x[4] = sum4;
    part.x[9] = sum9;
}

struct PairedTileOptions {
    bool disabled = false, late_refuse = false, audit = false, audit_residual = false, audit_avx = false, trace = false;
};

inline bool paired_env(const char* name) noexcept {
    const char* value = std::getenv(name);
    return value && std::strcmp(value, "1") == 0;
}

inline PairedTileOptions paired_tile_options(const Config& cfg) noexcept {
    PairedTileOptions out;
    out.disabled = paired_env("XHDFE_PAIRED_TILES_DISABLE");
    out.audit = paired_env("XHDFE_PAIRED_TILES_AUDIT");
    out.late_refuse = out.audit && paired_env("XHDFE_PAIRED_TILES_LATE_REFUSE");
    out.audit_residual = paired_env("XHDFE_PERIODIC_RESIDUAL_AUDIT");
    out.audit_avx = paired_env("XHDFE_PERIODIC_AVX2_AUDIT");
    out.trace = cfg.profile_products || out.audit || out.audit_residual || out.audit_avx;
    return out;
}

template <int W>
PeriodicResidualLayout paired_layout(const Problem& p, const Config& cfg, const Geometry& g,
                                      const Work& work, const Report& rep, bool direct) {
    if (W != 8 || !cfg.fused_gram || !direct || cfg.on_iteration || work.periodic_degree <= 0 ||
        !periodic_verification_allowed(cfg, true, rep.escalation.direct, work.periodic_segments, g.L_op)) return {};
    const std::size_t prefix = 4U * static_cast<std::size_t>(g.m) * W;
    if (prefix > work.arena.size()) return {};
    return periodic_residual_layout<W>(p, g, work.periodic_segments, (work.arena.size() - prefix) / 2U);
}

template <int W>
const char* defer_paired_tiles(const Problem& p, const Config& cfg, const Geometry& g,
                               const Team& team, Work& work, Report& rep, bool direct, int width, const double* x,
                               const PairedTileOptions& options) {
    if (options.disabled) return "disabled";
    if (W != 8 || width != 6 || p.cols != 11 || !paired_layout<W>(p, cfg, g, work, rep, direct).period)
        return "scope_or_scratch";
    const auto dispatch = periodic_avx2_dispatch();
    if (!dispatch.enabled(true, true, W, 0, width)) return "avx2";
    auto* gram = cfg.fused_gram;
    const std::size_t room = rep.escalation.direct.gram_room;
    if (!gram->begin_group(0, width, p.n, p.cols, p.residuals, direct, room)) return "gram";
    return work.paired.take(work.vbar, work.corr, x, static_cast<std::size_t>(g.m) * W,
                            room, hdfe::detail::TierGram::bytes, periodic_residual_fp(), team, options.trace);
}

struct PairedTileGroupAudit {
    long long vectors = 0;
    PeriodicResidualWords integral, periodic, old_avx, gram, old_gram;
};

struct PairedTileBlockAudit {
    long long rows = 0, tiles = 0;
    int slot = -1;
    bool avx = false;
    PairedTileGroupAudit group[2];
};

inline void add_paired_words(PeriodicResidualWords& total, const PeriodicResidualWords& part) noexcept {
    total.words += part.words;
    total.mismatches += part.mismatches;
}

// The original row kernel on a tile-relative input view, used only when a
// worker's controls no longer match the verified periodic table.
template <int W>
void paired_portable_rows(const Problem& p, const Geometry& g, int begin, int end, const double* x,
                           const double* vbar, const double* corr, const double* const* col,
                           double* const* local, int width) {
    Problem view = p;
    const int* codes[3] = {p.codes[0] + begin, p.codes[1] + begin, p.codes[2] + begin};
    view.codes = codes;
    view.n = end - begin;
    const double* columns[W] = {};
    for (int w = 0; w < width; ++w) columns[w] = col[w] + begin;
    residual_rows<W>(view, g, 0, view.n, x, vbar, corr, columns, local, width, nullptr, nullptr);
}

struct PairedTileResult {
    const char* refused = nullptr;
    Decline decline = Decline::None;
};

inline void paired_refusal(const PairedTilesState& state, const PairedTileOptions& options,
                            const char* reason, std::size_t room) {
    if (options.trace)
        std::cerr << "cpu_profile label=paired_tiles used=0 deferred=" << state.ready << " reason=" << reason
                  << " retained_bytes=" << state.extra_bytes << " gram_room=" << room << " copy_workers=" << state.copy_workers << '\n';
}

inline int paired_distinct_workers(int* slots, int size) {
    std::sort(slots, slots + size);
    return static_cast<int>(std::unique(slots, slots + size) - slots);
}

#if HDFE_POST_ABSORB_ENABLED
#include "post_absorb_tiles.hpp"
#endif

template <int W>
PairedTileResult emit_paired_tiles(const Problem& p, const Config& cfg, const Geometry& g, const Team& team,
                                    Work& work, Report& rep, bool direct, int col0, int width, const double* x,
                                    double* vbar, double* corr, double* T, const PairedTileOptions& options) {
    static_assert(W == 8);
    using namespace hdfe::detail;
    auto& saved = work.paired;
    if (options.late_refuse) return {"late_test", Decline::None};
    if (options.disabled) return {"disabled", Decline::None};
    const auto layout = paired_layout<W>(p, cfg, g, work, rep, direct);
    auto* gram = cfg.fused_gram;
    if (!saved.ready || col0 != 6 || width != 5 || !layout.period || p.cols != 11 || !p.residuals || !p.columns || !gram || !gram->parts ||
        gram->groups != 0 || gram->published || gram->consumed || gram->rows != p.n ||
        gram->y != p.residuals[0] || gram->x != p.residuals[1] ||
        saved.x.size() != static_cast<std::size_t>(g.m) * W ||
        saved.vbar.size() != static_cast<std::size_t>(g.L) * W || saved.corr.size() != saved.vbar.size())
        return {"scope_or_gram", Decline::None};
    const auto first_x = reinterpret_cast<std::uintptr_t>(p.residuals[1]);
    for (int j = 0; j < p.cols; ++j) {
        if (!p.columns[j] || !p.residuals[j] || (j > 0 && reinterpret_cast<std::uintptr_t>(p.residuals[j]) !=
            first_x + static_cast<std::size_t>(j - 1) * p.n * sizeof(double))) return {"scope_or_gram", Decline::None};
    }
    const std::size_t arena_prefix = 4U * static_cast<std::size_t>(g.m) * W;
    const bool table_alias = arena_prefix <= work.arena.size() && T == work.arena.data() + arena_prefix &&
        layout.words <= (work.arena.size() - arena_prefix) / 2U;
    if (!table_alias) return {"scratch", Decline::None};
    const auto dispatch = periodic_avx2_dispatch();
    if (!dispatch.enabled(true, true, W, col0, width) || periodic_residual_fp() != saved.controls)
        return {"avx2_or_fp", Decline::None};

    const auto recovery_start = std::chrono::steady_clock::now();
    const double* xs[2] = {saved.x.data(), x};
    const double* bars[2] = {saved.vbar.data(), vbar};
    double* corrs[2] = {saved.corr.data(), corr};
    double* tables[2] = {T, T + layout.words};
    double prepare_seconds[2] = {};
    int prepare_workers[2] = {};
    const int prepare_parts = std::min(layout.period, std::max(1, static_cast<int>(g.all_bounds.size()) - 1));
    std::vector<int> prepare_slots(options.trace ? prepare_parts : 0);
    for (int group = 0; group < 2; ++group) {
        const auto start = std::chrono::steady_clock::now();
        if (!prepare_periodic_residual<W>(g, team, layout, xs[group], tables[group], saved.controls,
                                          options.trace ? prepare_slots.data() : nullptr)) {
            rep.recover_seconds += seconds_since(recovery_start);
            return {"fp_controls", Decline::None};
        }
        prepare_seconds[group] = seconds_since(start);
        if (options.trace) prepare_workers[group] = paired_distinct_workers(prepare_slots.data(), prepare_parts);
    }

    std::atomic<long long> correction_words[2]{{0}, {0}}, correction_bad[2]{{0}, {0}};
    std::atomic<int> recovery_fallback{0};
    const int all_parts = static_cast<int>(g.all_bounds.size()) - 1;
    std::vector<int> recovery_slots(options.trace ? all_parts : 0);
    team.run(all_parts, [&](int b) {
        if (options.trace) recovery_slots[b] = thread_slot();
        const int begin = g.all_bounds[b], end = g.all_bounds[b + 1];
        const bool compatible = periodic_residual_fp() == saved.controls;
        if (!compatible) recovery_fallback.fetch_add(1, std::memory_order_relaxed);
        for (int group = 0; group < 2; ++group) {
            if (compatible) {
                const auto check = periodic_recover_part<W>(g, layout, begin, end, xs[group], tables[group], corrs[group], options.audit_residual);
                if (options.audit_residual) {
                    correction_words[group].fetch_add(check.words, std::memory_order_relaxed);
                    correction_bad[group].fetch_add(check.mismatches, std::memory_order_relaxed);
                }
            } else {
                for (int l = begin; l < end; ++l)
                    periodic_recovery_reference<W>(g, xs[group], l, corrs[group] + static_cast<std::size_t>(l) * W);
            }
        }
    });
    const int recovery_workers = options.trace ? paired_distinct_workers(recovery_slots.data(), all_parts) : 0;
    rep.recover_seconds += seconds_since(recovery_start);

    const auto residual_start = std::chrono::steady_clock::now();
    constexpr int widths[2] = {6, 5}, firsts[2] = {0, 6};
    const double* raw[2][W] = {};
    double* output[2][W] = {};
    for (int group = 0; group < 2; ++group)
        for (int w = 0; w < widths[group]; ++w) {
            raw[group][w] = p.columns[firsts[group] + w];
            output[group][w] = p.residuals[firsts[group] + w];
        }
    PairedTileBlockAudit proofs[kTierGramChunks];
#if HDFE_POST_ABSORB_ENABLED
    const auto emit_block = [&](int b, PostAbsorbCertificate* certificate, int local_part) {
#else
    team.run(kTierGramChunks, [&](int b) {
#endif
        auto& proof = proofs[b];
        auto& out = (*gram->parts)[b];
        const int begin = deterministic_parallel_chunk_begin(p.n, b, kTierGramChunks);
        const int end = deterministic_parallel_chunk_end(p.n, b, kTierGramChunks);
        const bool avx = periodic_residual_fp() == saved.controls;
        proof.avx = avx;
#if HDFE_POST_ABSORB_ENABLED
        PostAbsorbChunk cert_part;
        if (certificate) cert_part = certificate->begin_chunk(local_part, avx);
#endif
        if (options.trace) proof.slot = thread_slot();
        double tile[11][kTierGramTile], *columns[11], *local[2][W] = {};
        for (int j = 0; j < 11; ++j) columns[j] = tile[j];
        for (int group = 0; group < 2; ++group)
            for (int w = 0; w < widths[group]; ++w) local[group][w] = tile[firsts[group] + w];
        TierGramChunk portable, separate;
        if (options.audit_avx) portable = out;
        if (options.audit) separate = out;
        for (int i = begin; i < end;) {
            const int size = std::min(kTierGramTile, end - i), tail = i + size;
            if (avx) {
                const int vectors0 = periodic_residual_rows_avx2<6, true>(layout, i, tail, tables[0], bars[0], corrs[0], raw[0], local[0]);
                const int vectors1 = periodic_residual_rows_avx2<5, true>(layout, i, tail, tables[1], bars[1], corrs[1], raw[1], local[1]);
                if (options.trace) {
                    proof.group[0].vectors += vectors0;
                    proof.group[1].vectors += vectors1;
                }
                accumulate_paired_gram(0, size, columns, out);
                if (options.audit_avx) {
                    accumulate_tier_gram<0, 5>(0, size, columns, portable);
                    accumulate_tier_gram<5, 10>(0, size, columns, portable);
                }
                if (options.audit) {
                    accumulate_avx2_gram<0>(0, size, columns, separate);
                    accumulate_avx2_gram<5>(0, size, columns, separate);
                    periodic_residual_rows_avx2<6>(layout, i, tail, tables[0], bars[0], corrs[0], raw[0], output[0]);
                    periodic_residual_rows_avx2<5>(layout, i, tail, tables[1], bars[1], corrs[1], raw[1], output[1]);
                    for (int group = 0; group < 2; ++group)
                        for (int w = 0; w < widths[group]; ++w) {
                            auto& check = proof.group[group].old_avx;
                            check.words += size;
                            check.mismatches += verification_word_mismatches(local[group][w], output[group][w] + i, size);
                        }
                }
            } else {
                for (int group = 0; group < 2; ++group)
                    paired_portable_rows<W>(p, g, i, tail, xs[group], bars[group], corrs[group], raw[group], local[group], widths[group]);
                accumulate_tier_gram<0, 5>(0, size, columns, out);
                accumulate_tier_gram<5, 10>(0, size, columns, out);
            }
#if HDFE_POST_ABSORB_ENABLED
            if (certificate) certificate->scatter(cert_part, i, tail, columns);
#endif
            // Only the final values leave the local tile. Neither Gram replay
            // nor the second half of the Gram reads the global destinations.
            for (int group = 0; group < 2; ++group) {
                for (int w = 0; w < widths[group]; ++w)
                    std::memcpy(output[group][w] + i, local[group][w], static_cast<std::size_t>(size) * sizeof(double));
                if (avx && options.audit_avx)
                    add_paired_words(proof.group[group].periodic, audit_avx2_periodic_rows<W>(layout, i, tail,
                        tables[group], bars[group], corrs[group], raw[group], output[group], widths[group]));
                if (avx && options.audit_residual)
                    add_paired_words(proof.group[group].integral, audit_periodic_residual_rows<W>(p, g, i, tail,
                        xs[group], bars[group], corrs[group], raw[group], output[group], widths[group]));
            }
            if (options.trace) { ++proof.tiles; proof.rows += size; }
            i = tail;
        }
        if (avx && options.audit_avx) {
            proof.group[0].gram = audit_avx2_gram(0, out, portable);
            proof.group[1].gram = audit_avx2_gram(5, out, portable);
        }
        if (avx && options.audit) {
            proof.group[0].old_gram = audit_avx2_gram(0, out, separate);
            proof.group[1].old_gram = audit_avx2_gram(5, out, separate);
        }
#if HDFE_POST_ABSORB_ENABLED
        if (certificate) certificate->finish_chunk(cert_part, b, begin, end, thread_slot());
    };
    if (!post_absorb_render_tiles(p, cfg, g, team, work, rep, options, layout, emit_block))
        team.run(kTierGramChunks, [&](int b) { emit_block(b, nullptr, 0); });
#else
    });
#endif
    rep.residual_seconds += seconds_since(residual_start);

    long long rows = 0, avx_rows = 0, tiles = 0, avx_tiles = 0;
    int avx_blocks = 0;
    int residual_slots[kTierGramChunks];
    PairedTileGroupAudit sums[2];
    for (int b = 0; b < kTierGramChunks; ++b) {
        const auto& proof = proofs[b];
        residual_slots[b] = proof.slot;
        rows += proof.rows;
        tiles += proof.tiles;
        if (proof.avx) {
            ++avx_blocks;
            avx_rows += proof.rows;
            avx_tiles += proof.tiles;
        }
        for (int group = 0; group < 2; ++group) {
            auto& dst = sums[group];
            const auto& src = proof.group[group];
            dst.vectors += src.vectors;
            add_paired_words(dst.integral, src.integral);
            add_paired_words(dst.periodic, src.periodic);
            add_paired_words(dst.old_avx, src.old_avx);
            add_paired_words(dst.gram, src.gram);
            add_paired_words(dst.old_gram, src.old_gram);
        }
    }
    const int fp_fallback = recovery_fallback.load() + kTierGramChunks - avx_blocks;
    long long mismatches = 0;
    for (int group = 0; group < 2; ++group) {
        const auto& sum = sums[group];
        mismatches += correction_bad[group].load() + sum.integral.mismatches + sum.periodic.mismatches +
            sum.old_avx.mismatches + sum.gram.mismatches + sum.old_gram.mismatches;
        if (options.trace) {
            const int group_width = widths[group], first = firsts[group];
            const long long vectors = sum.vectors, tails = avx_rows - 4 * vectors;
            const int valid = group == 0 ? 20 : 45, padding = group == 0 ? 8 : 7;
            std::cerr << "cpu_profile label=periodic_residual used=1 reason=none group=" << first << " width=" << group_width
                      << " lanes=" << W << " rows=" << p.n << " period=" << layout.period << " span=" << layout.span
                      << " cached_words=" << layout.words << " scratch_alias=" << table_alias << " prepare_seconds=" << prepare_seconds[group]
                      << " fp_fallback=" << fp_fallback << " correction_words=" << correction_words[group].load()
                      << " correction_mismatches=" << correction_bad[group].load() << " residual_words=" << sum.integral.words
                      << " residual_mismatches=" << sum.integral.mismatches << '\n';
            std::cerr << "cpu_profile label=periodic_avx2 used=" << (avx_blocks > 0) << " reason=" << (avx_blocks ? "none" : "fp_controls")
                      << " supported=1 disabled=0 group=" << first << " width=" << group_width << " blocks=" << avx_blocks
                      << " tiles=" << avx_tiles << " rows=" << avx_rows << " residual_vectors=" << vectors << " tail_rows=" << tails
                      << " vector_values=" << 4 * vectors * group_width << " tail_values=" << tails * group_width
                      << " gram_valid_products=" << avx_rows * valid << " gram_padding_lanes=" << avx_rows * padding
                      << " gram_product_vectors=" << avx_rows * ((valid + padding) / 4) << " gram_vector_sums=" << avx_rows * 4
                      << " gram_scalar_sums=" << avx_rows << " row_words=" << sum.periodic.words << " row_mismatches=" << sum.periodic.mismatches
                      << " gram_words=" << sum.gram.words << " gram_mismatches=" << sum.gram.mismatches << '\n';
        }
    }
    if (options.trace)
        std::cerr << "cpu_profile label=paired_tiles used=1 deferred=1 reason=" << (fp_fallback ? "fp_fallback" : "none")
                  << " retained_bytes=" << saved.extra_bytes << " gram_room=" << rep.escalation.direct.gram_room
                  << " table_words_each=" << layout.words << " table_words_total=" << 2U * layout.words
                  << " t_words=" << work.arena.size() - arena_prefix << " scratch_alias=" << table_alias
                  << " copy_workers=" << saved.copy_workers << " prepare_workers_0=" << prepare_workers[0]
                  << " prepare_workers_6=" << prepare_workers[1] << " recovery_workers=" << recovery_workers
                  << " tile_workers=" << paired_distinct_workers(residual_slots, kTierGramChunks)
                  << " blocks=" << kTierGramChunks << " avx_blocks=" << avx_blocks << " tiles=" << tiles << " rows=" << rows
                  << " local_read_words=" << 11 * avx_rows + 17 * (rows - avx_rows) << " global_gram_read_words=0"
                  << " first_six_avoided_words=" << 6 * rows << " published_words=" << 11 * rows << " fp_fallback=" << fp_fallback
                  << " old_avx_words=" << sums[0].old_avx.words + sums[1].old_avx.words
                  << " old_avx_mismatches=" << sums[0].old_avx.mismatches + sums[1].old_avx.mismatches
                  << " old_gram_words=" << sums[0].old_gram.words + sums[1].old_gram.words
                  << " old_gram_mismatches=" << sums[0].old_gram.mismatches + sums[1].old_gram.mismatches << '\n';
    if (mismatches || ((options.audit || options.audit_residual || options.audit_avx) && fp_fallback)) {
        gram->discard();
        return {nullptr, Decline::Forced};
    }
#if HDFE_POST_ABSORB_ENABLED
    gram->post_absorb_paired = post_absorb_enabled() && !fp_fallback && post_absorb_nearest(saved.controls);
    gram->post_absorb_fp = saved.controls;
#endif
    gram->finish_group();
    gram->finish_group();
    return {};
}

#endif
