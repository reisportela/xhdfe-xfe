// Included inside reduced_pcg::internal, after the paired tile options.
#ifndef HDFE_LOCAL_POST_ABSORB_TILES_HPP
#define HDFE_LOCAL_POST_ABSORB_TILES_HPP

inline bool post_absorb_team_compatible(const Team& team, unsigned controls) {
    int observed = 0, invalid = 0;
    const int threads = team.threads();
    if (threads <= 1 || threads > hdfe::detail::kPostAbsorbChunks || omp_in_parallel()) return false;
#pragma omp parallel num_threads(threads) reduction(|:invalid)
    {
#pragma omp single
        observed = omp_get_num_threads();
        if (hdfe::detail::post_absorb_controls() != controls) invalid |= 1;
    }
    return observed == threads && !invalid;
}

template <class Emit>
bool post_absorb_render_tiles(const Problem& p, const Config& cfg, const Geometry& g, const Team& team,
                              const Work& work, const Report& rep, const PairedTileOptions& options,
                              const PeriodicResidualLayout& layout, Emit&& emit) {
    using namespace hdfe::detail;
    const bool trace = options.trace || post_absorb_audit();
    auto* const fused = cfg.post_certificate;
    const std::size_t gram_room = rep.escalation.direct.gram_room;
    const std::size_t retained = work.paired.extra_bytes;
    const std::size_t room = retained <= gram_room && TierGram::bytes <= gram_room - retained
        ? gram_room - retained - TierGram::bytes : 0U;
    const auto refused = [&](const char* reason) {
        if (fused) fused->discard(reason);
        if (trace) std::fprintf(stderr, "cpu_profile label=post_absorb_certificate used=0 reason=%s gram_room=%zu retained_bytes=%zu available_bytes=%zu\n",
                                reason, gram_room, retained, room);
    };
    if (!post_absorb_enabled()) { refused("disabled"); return false; }
    // The adapter established that all three compact code vectors keep their
    // numbering in the later indexer. The exact period established the
    // uniform ptr and both remaining arrays (including the partial period).
    if (!fused || !layout.period || g.e != 0 || g.remaining.size() != 2 || g.remaining[0] != 1 || g.remaining[1] != 2 ||
        work.periodic_degree != 5 || layout.rows != 10 || !p.levels || p.levels[0] != g.L ||
        p.levels[1] != g.offset[1] || p.levels[2] != g.small_levels || g.cc[0] != p.codes[1] || g.cc[1] != p.codes[2]) {
        refused("scope");
        return false;
    }
    if (!post_absorb_nearest(work.paired.controls) || !post_absorb_team_compatible(team, work.paired.controls)) {
        refused("fp_controls");
        return false;
    }
    const auto start = std::chrono::steady_clock::now();
    if (!fused->prepare(p.n, layout.rows, p.levels, p.codes, g.row_ptr.data(), p.residuals[0], p.residuals[1],
                        team.threads(), work.paired.controls, room, trace)) {
        const char* reason = fused->reason;
        refused(reason);
        return false;
    }
    const double prepare_seconds = trace ? seconds_since(start) : 0.0;
    double reduce_seconds = 0.0;
    int next = 0;
    const char* failure = nullptr;
    for (int first = 0; first < kTierGramChunks;) {
        const int count = std::min(fused->plan.wave, kTierGramChunks - first);
        team.run(count, [&](int local) { emit(first + local, fused, local); });
        next = first + count;
        if (!fused->wave_valid(first, count)) { failure = "tile_controls_or_codes"; break; }
        const auto reduce_start = std::chrono::steady_clock::now();
        const int groups = fused->groups[1] + fused->groups[2], parts = std::min(kTierGramChunks, groups);
        std::atomic<bool> compatible{true};
        team.run(parts, [&](int b) {
            if (post_absorb_controls() != fused->controls) { compatible.store(false, std::memory_order_relaxed); return; }
            if (trace) fused->reduce_slots[thread_slot()] = 1;
            const int begin = static_cast<int>(part_begin(groups, b, parts));
            const int end = static_cast<int>(part_begin(groups, b + 1, parts));
            for (int group = begin; group < end; ++group) fused->reduce_group(group, first, count);
        });
        if (trace) reduce_seconds += seconds_since(reduce_start);
        if (!compatible.load(std::memory_order_relaxed)) { failure = "reduce_controls"; break; }
        first = next;
    }
    if (failure) {
        // Every completed chunk already published its final residuals and Gram.
        // Drop the entire certificate, and render each remaining chunk once
        // through the previous route.
        refused(failure);
        team.run(kTierGramChunks - next, [&](int b) { emit(next + b, nullptr, 0); });
        return true;
    }
    const auto repair_start = std::chrono::steady_clock::now();
    const double* columns[kTripleColumns];
    for (int c = 0; c < kTripleColumns; ++c) columns[c] = p.residuals[c];
    std::atomic<bool> compatible{true};
    team.run(static_cast<int>(fused->repair.size()), [&](int b) {
        if (post_absorb_controls() != fused->controls) { compatible.store(false, std::memory_order_relaxed); return; }
        if (trace) fused->repair_slots[thread_slot()] = 1;
        certificate_triple_repair(p.n, fused->repair[b], g.row_ptr.data(), columns, fused->chunks0, fused->sums[0].data());
    });
    team.run(fused->chunks0, [&](int b) {
        if (post_absorb_controls() != fused->controls) { compatible.store(false, std::memory_order_relaxed); return; }
        if (trace) fused->operator_slots[thread_slot()] = 1;
        fused->operator0[b] = certificate_weight_squares(deterministic_parallel_chunk_begin(p.n, b, fused->chunks0),
            deterministic_parallel_chunk_end(p.n, b, fused->chunks0), nullptr);
    });
    if (!compatible.load(std::memory_order_relaxed)) { refused("repair_controls"); return true; }
    if (!fused->publish(g.row_ptr.data())) { refused("coverage"); return true; }
    if (trace) {
        const auto workers = [](const auto& slots) { return static_cast<int>(std::count(slots.begin(), slots.end(), 1)); };
        const long long tile_words = static_cast<long long>(p.n) * kTripleColumns;
        const long long repair_words = fused->boundary_rows * kTripleColumns;
        std::fprintf(stderr, "cpu_profile label=post_absorb_certificate used=1 reason=none groups0=%d groups1=%d groups2=%d chunks0=%d chunks=%d wave=%d team=%d output_bytes=%zu scratch_bytes=%zu reserved_bytes=%zu gram_room=%zu retained_bytes=%zu available_bytes=%zu complete_groups=%lld boundary_groups=%zu boundary_rows=%lld scatter_workers=%d reduce_workers=%d repair_workers=%d operator_workers=%d tile_words=%lld reread_words=%lld previous_global_words=%lld global_words_avoided=%lld prepare_seconds=%.9g reduce_seconds=%.9g repair_seconds=%.9g seconds=%.9g\n",
            fused->groups[0], fused->groups[1], fused->groups[2], fused->chunks0, kTierGramChunks, fused->plan.wave,
            fused->threads, fused->plan.output_bytes, fused->plan.scratch_bytes, fused->plan.reserved_bytes, gram_room, retained, room,
            fused->complete_groups, fused->repair.size(), fused->boundary_rows, workers(fused->scatter_slots), workers(fused->reduce_slots),
            workers(fused->repair_slots), workers(fused->operator_slots), tile_words, repair_words, tile_words + repair_words, tile_words,
            prepare_seconds, reduce_seconds, seconds_since(repair_start), seconds_since(start));
    }
    return true;
}

#endif
