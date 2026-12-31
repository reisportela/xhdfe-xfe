// Included in the joint recurrence after JointOutcome.
constexpr int kDirectMinimum = static_cast<int>(2.0 * kJointSkipRemaining);
constexpr int kDirectPasses = static_cast<int>(kJointMargin * kDirectMinimum);

inline int direct_diameter(const Geometry& g) noexcept {
    if (g.nb != 2 || g.merged || g.mult || g.L_op != g.L || g.C_op != g.C ||
        g.C != g.n || !g.large[0] || g.large[1] || g.offset[0] != 0)
        return 0;
    const int m = g.offset[1], q = g.m - m;
    if (q < 2 || q > 64 || static_cast<long long>(g.L) * q != g.C) return 0;
    return (m / 2) / (q - 1);
}

template <int W>
JointOutcome joint_direct(JointState<W>& s) {
    auto& er = s.rep.escalation;
    auto& direct = er.direct;
    const auto& g = s.g;
    const auto& cfg = s.cfg;
    if (!cfg.direct_band || direct.refused || er.closed || (er.built && !direct.groups) ||
        (s.rep.iterations > 0 && !direct.groups))
        return JointOutcome::Jacobi;
    auto refuse = [&](const char* reason) {
        direct.reason = reason;
        direct.refused = true;
        if (direct.groups == 0
#if RPCG_GROUNDED_BAND
            && !direct.ground_attempted
#endif
        ) return JointOutcome::Jacobi;
        er.failed = true;
        er.failure = reason;
        er.failure_iteration = s.k;
        return JointOutcome::Failed;
    };
    if (cfg.escalation == nullptr || !cfg.periodic_search || cfg.companion || cfg.split_short ||
        cfg.use_ssor || cfg.runs || cfg.on_iteration || !(cfg.chat_stop > 0.0) ||
        !(cfg.escalation_tol > 0.0) || cfg.test_joint_force)
        return refuse("scope");
    if (s.max_iter < kDirectMinimum) return refuse("iterations");
    if (s.work.periodic_segments <= 0 || s.work.periodic_segments >= g.L_op) return refuse("period");
    direct.diameter = direct_diameter(g);
    if (direct.diameter < kDirectMinimum) return refuse("diameter");
    int active = 0;
    for (int w = 0; w < s.width; ++w) {
        const Lane& lane = s.lane[w];
        if (lane.active) {
            if (!(lane.rho > 0.0) || !(lane.denom > 0.0) || !finite(lane.chat)) return refuse("initial_residual");
            ++active;
        } else if (lane.stop != Stop::Zero && lane.stop != Stop::Span) {
            return refuse("initial_exit");
        }
    }
    if (active == 0) return JointOutcome::Jacobi;

    using U = unsigned long long;
    const U iteration = W * (2ULL * g.nb * g.C_op + 10ULL * g.m);
    const U envelope = kDirectPasses * iteration;
    const std::size_t used = s.rep.bytes + s.rep.apply_extra;
    const std::size_t room = cfg.memory_budget > used ? cfg.memory_budget - used : 0;
    const U keys = static_cast<U>(g.nb) * g.C_op;
    const U count = 2 * keys;
    // Reserve the structural checks, including the periodicity already established
    // by this attempt. Count and structure are paid only in the first active group.
    const U geometry = 8ULL * g.C_op + 16ULL * g.m + 4ULL * g.L_op;
    const U setup = er.built ? 0 : count + geometry;
    if (setup + 4ULL * iteration > envelope) return refuse("envelope");
    ++direct.admissions;
    direct.envelope += envelope;
    if (!er.built) {
        if (4 * keys + 64ULL * g.op_bounds.size() + 4096ULL > room) return refuse("count_memory");
        s.rep.iterate_seconds += seconds_since(s.t_iterate);
        const auto count_start = std::chrono::steady_clock::now();
        JointCounts jc;
        try {
#if RPCG_PERIODIC_PREP
            if (cfg.ground_band && periodic_prep_enabled())
                jc = prepared_joint_counts(g, s.team, s.work.periodic_segments, kJointMaxSegWork,
                                           cfg.profile_products || periodic_prep_audit());
            else
#endif
            jc = joint_counts(g, s.team, kJointMaxSegWork);
        } catch (...) {
            jc.failed = true;
        }
        direct.count_seconds += seconds_since(count_start);
        s.t_iterate = std::chrono::steady_clock::now();
        direct.count_units += count;
        direct.seg_work = jc.sq;
        direct.seg_sum = jc.sum;
        if (jc.failed || cfg.test_joint_count_fail) {
            direct.transient = true;
            return refuse("count_failed");
        }
        if (jc.over || jc.sq > kJointMaxSegWork) return refuse("segment_work");
        const U q = static_cast<U>(g.m - g.offset[1]);
        if (jc.sq != 4 * q * q * g.L_op || jc.sum != keys) return refuse("segment_shape");
        if (jc.sq - std::min(jc.sq, jc.sum) + 4ULL * iteration > envelope - setup)
            return refuse("cost");
        direct.geometry_units += geometry;
    }

    EscalationRequest req;
    req.lanes = W;
    req.memory_budget = cfg.memory_budget;
    req.memory_used = used;
    req.steps_left = s.max_iter;
    req.recurrence_bytes = static_cast<std::size_t>(g.m) * W * sizeof(double) + 64U;
    req.fail_at = cfg.test_joint_fail;
    req.direct = &direct;
    req.direct_budget = envelope - setup;
#if RPCG_LINUX_CYCLIC
    if (cfg.ground_band && cfg.parallel_proof && s.work.period_proved && s.work.periodic_segments > 0) {
        req.periodic_prep_geometry = &g;
        req.periodic_prep_period = s.work.periodic_segments;
        req.proof_trace = cfg.proof_trace;
        req.proof_audit = cfg.proof_audit;
    }
#elif RPCG_PERIODIC_PREP
    if (cfg.ground_band && periodic_prep_enabled() && s.work.periodic_segments > 0) {
        req.periodic_prep_geometry = &g;
        req.periodic_prep_period = s.work.periodic_segments;
    }
#endif
#if RPCG_GROUNDED_BAND
    req.ground_band = cfg.ground_band;
#endif
    const auto build_start = std::chrono::steady_clock::now();
    s.rep.iterate_seconds += seconds_since(s.t_iterate);
    const bool ready = cfg.escalation->build(g, req);
#if RPCG_GROUNDED_BAND
    if (direct.ground_attempted && cfg.ground_attempted) *cfg.ground_attempted = true;
#endif
    direct.build_seconds += seconds_since(build_start);
    s.t_iterate = std::chrono::steady_clock::now();
    if (!ready) return refuse(direct.reason[0] != '\0' ? direct.reason : "build");

    er.built = true;
    er.build_seconds = direct.build_seconds;
    ++direct.groups;
    direct.active_columns += active;
    if (cfg.direct_started) *cfg.direct_started = true;
    try {
        if (er.columns.size() < static_cast<std::size_t>(s.p.cols))
            er.columns.resize(static_cast<std::size_t>(s.p.cols));
    } catch (...) {
        er.columns.clear();
        er.columns_lost = true;
    }
    s.direct = true;
    // x is zero and r is precisely g on every active lane at this hand-off.
    return joint_continue<W>(s, true) == Decline::None ? JointOutcome::Done : JointOutcome::Failed;
}
