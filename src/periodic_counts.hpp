// Included in the joint recurrence after JointCounts and its original path.
#ifndef HDFE_LOCAL_PERIODIC_COUNTS_HPP
#define HDFE_LOCAL_PERIODIC_COUNTS_HPP

inline bool count_periodic_joint(const Geometry& g, const Team& team, int period, unsigned long long limit,
                                 JointCounts& output, int& workers) {
    using U = unsigned long long;
    workers = 0;
    if (period <= 0 || period >= g.L || g.L_op != g.L || g.C_op != g.C || g.nb != 2 || g.mult ||
        g.merged || g.cell_ptr != g.row_ptr.data() || g.small_levels < 2 || period > g.L / g.small_levels ||
        g.C != static_cast<long long>(g.L) * g.small_levels) return false;
    const int full = g.L / period, tail = g.L % period, q = g.small_levels;
    const int parts = std::min(kPeriodicPrepParts, period);
    U square[kPeriodicPrepParts] = {}, sum[kPeriodicPrepParts] = {};
    int slots[kPeriodicPrepParts];
    bool ok[kPeriodicPrepParts] = {};
    team.run(parts, [&](int b) {
        slots[b] = thread_slot();
        try {
            std::vector<int> keys;
            keys.reserve(static_cast<std::size_t>(q) * g.nb);
            const int begin = static_cast<int>(part_begin(period, b, parts)), end = static_cast<int>(part_begin(period, b + 1, parts));
            U s2 = 0, s1 = 0;
            for (int l = begin; l < end; ++l) {
                keys.clear();
                for (int c = g.cell_ptr[l]; c < g.cell_ptr[l + 1]; ++c)
                    for (int j = 0; j < g.nb; ++j) keys.push_back(g.offset[j] + g.cc[j][c]);
                std::sort(keys.begin(), keys.end());
                const U d = static_cast<U>(std::unique(keys.begin(), keys.end()) - keys.begin());
                const U repetitions = static_cast<U>(full) + (l < tail ? 1ULL : 0ULL);
                if (!d || d > limit / d) return;
                const U d2 = d * d;
                if (repetitions > limit / d2) return;
                const U contribution = repetitions * d2;
                if (contribution > limit - s2) return;
                s2 += contribution;
                s1 += repetitions * d;
            }
            square[b] = s2; sum[b] = s1; ok[b] = true;
        } catch (const std::bad_alloc&) {
            // A partial count is never used. The original applies its own
            // limits and reports the appropriate failure or partial count.
        }
    });
    JointCounts total;
    for (int b = 0; b < parts; ++b) {
        if (!ok[b] || square[b] > limit - total.sq) return false;
        total.sq += square[b]; total.sum += sum[b];
    }
    workers = periodic_prep_workers(slots, parts);
    output = total;
    return true;
}

inline JointCounts prepared_joint_counts(const Geometry& g, const Team& team, int period, unsigned long long limit, bool trace) {
    const auto start = std::chrono::steady_clock::now();
    JointCounts out;
    int workers = 0;
    if (!count_periodic_joint(g, team, period, limit, out, workers)) {
        const double seconds = seconds_since(start);
        JointCounts original = joint_counts(g, team, limit);
        if (trace) std::fprintf(stderr, "cpu_profile label=periodic_prep_counts used=0 reason=limit_or_shape seconds=%.9g\n", seconds);
        return original;
    }
    const double seconds = seconds_since(start);
    double audit_seconds = 0.0;
    if (periodic_prep_audit()) {
        const auto reference_start = std::chrono::steady_clock::now();
        const auto original = joint_counts(g, team, limit);
        audit_seconds = seconds_since(reference_start);
        if (out.sq != original.sq || out.sum != original.sum || out.over != original.over || out.failed != original.failed)
            throw std::runtime_error("Periodic joint counts differ");
    }
    if (trace) std::fprintf(stderr, "cpu_profile label=periodic_prep_counts used=1 reason=none period=%d full=%d tail=%d sq=%llu sum=%llu workers=%d seconds=%.9g audit_seconds=%.9g mismatches=0\n",
        period, g.L / period, g.L % period, out.sq, out.sum, workers, seconds, audit_seconds);
    return out;
}

#endif
