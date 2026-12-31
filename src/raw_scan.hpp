// Included after raw_producer.hpp's reference collector.
#if HDFE_LOCAL_RAW_SCAN_ENABLED
enum class RawScanOutcome { Refused, Invalid, Ready };

bool raw_scan_control(const FpControls& fp) noexcept {
    return fp.traps_masked() && (fp.x87 & 0x0c00u) == 0 && (fp.mxcsr & 0x6000u) == 0;
}

RawScanOutcome collect_raw_scan(detail::TierRawStats& out, RawControlPlan& plan,
                                detail::RawScanPartials& data,
                                std::array<int, detail::kRawChunks>& tasks_done,
                                const Eigen::Ref<const Eigen::VectorXd>& y,
                                const Eigen::Ref<const Eigen::MatrixXd>& X,
                                int threads, int capacity) {
    using namespace hdfe::detail;
    if (y.size() <= 0 || y.size() > std::numeric_limits<int>::max()) return RawScanOutcome::Refused;
    const ScopedDeterministicParallelCapacity scope(test_deterministic_capacity(capacity));
    const int n = static_cast<int>(y.size());
    const int chunks = deterministic_moment_chunk_count(n);
    if (chunks != kRawChunks || omp_in_parallel() || threads <= 1 || threads > chunks ||
        X.cols() != kRawSlopes || X.rows() != n || X.outerStride() != n ||
        y.innerStride() != 1 || X.innerStride() != 1)
        return RawScanOutcome::Refused;
    const auto controls = current_fp_controls();
    if (!raw_scan_control(controls)) return RawScanOutcome::Refused;
    plan.caller = controls;
    int team = 0, invalid = 0;
    bool run = false;
#pragma omp parallel num_threads(threads) reduction(| : invalid)
    {
        const int tid = omp_get_thread_num();
        const auto fp = current_fp_controls();
        plan.workers[tid] = fp;
#pragma omp barrier
#pragma omp single
        {
            team = omp_get_num_threads();
            run = team == threads;
            for (int id = 0; id < team; ++id) {
                run = run && RawControlPlan::compatible(plan.workers[id], controls);
            }
        }
        int completed = 0;
        if (run) {
#pragma omp for schedule(dynamic, 1)
            for (int task = 0; task <= kRawColumns * chunks; ++task) {
                if (task == 0) {
                    const ScopedFpControls serial(controls);
                    if (!raw_scan_serial<KahanSum>(y.data(), n, data.serial_y)) invalid |= 1;
                } else {
                    const int b = (task - 1) % chunks;
                    const int j = (task - 1) / chunks;
                    const int begin = deterministic_moment_chunk_begin(n, b, chunks);
                    const int end = deterministic_moment_chunk_end(n, b, chunks);
                    const double* values = j == 0 ? y.data() : X.col(j - 1).data();
                    // This chunk's original static owner defines its x87
                    // precision. The MXCSR arithmetic controls are common.
                    FpControls wanted = plan.workers[b % team];
                    wanted.mxcsr = fp.mxcsr;
                    const ScopedFpControls restore(wanted);
                    if (!raw_scan_chunk<KahanSum>(values, begin, end, data.means[j][b],
                                                 data.norms[j][b], data.sums[j][b])) invalid |= 1;
                    if (j == 0) data.counts[b] = static_cast<long double>(end - begin);
                }
                ++completed;
            }
        }
        tasks_done[tid] = completed;
    }
    if (!run) return RawScanOutcome::Refused;
    if (invalid) return RawScanOutcome::Invalid;
    for (int j = 0; j < kRawColumns; ++j) {
        out.mean[j] = raw_mean_finish<KahanSum>(data.means[j].data(), data.counts.data(), chunks);
        out.norm[j] = raw_reduce(data.norms[j].data(), chunks);
        out.sum[j] = raw_reduce(data.sums[j].data(), chunks);
        if (!ieee_finite(out.mean[j]) || !ieee_finite(out.norm[j]) || !ieee_finite(out.sum[j]))
            return RawScanOutcome::Invalid;
    }
    out.serial_y_mean = static_cast<double>(data.serial_y / static_cast<long double>(n));
    if (!ieee_finite(out.serial_y_mean)) return RawScanOutcome::Invalid;
    out.y = y.data();
    out.x = X.data();
    out.rows = n;
    plan.team = team;
    out.ready = true;
    const char* audit = std::getenv("XHDFE_TIER_RAW_AUDIT");
    out.audit = audit && std::strcmp(audit, "1") == 0;
    return RawScanOutcome::Ready;
}

void verify_raw_scan(const detail::TierRawStats& out, const RawControlPlan& plan,
                     const detail::RawScanPartials& data,
                     const Eigen::Ref<const Eigen::VectorXd>& y,
                     const Eigen::Ref<const Eigen::MatrixXd>& X, int threads, int capacity) {
    using namespace hdfe::detail;
    TierRawStats reference;
    RawControlPlan previous_plan;
    RawScanPartials previous;
    const auto start = std::chrono::steady_clock::now();
    if (!collect_tier_raw_reference(reference, previous_plan, y, X, threads, capacity, &previous))
        throw std::runtime_error("Raw scan reference declined an accepted input");
    const double reference_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    bool same_fp = plan.team == previous_plan.team && RawControlPlan::same(plan.caller, previous_plan.caller);
    for (int t = 0; t < plan.team; ++t)
        same_fp = same_fp && RawControlPlan::same(plan.workers[t], previous_plan.workers[t]);
    int mean_mismatches = 0, norm_mismatches = 0, sum_mismatches = 0, count_mismatches = 0, final_mismatches = 0;
    for (int b = 0; b < kRawChunks; ++b)
        count_mismatches += !raw_scan_same_extended(data.counts[b], previous.counts[b]);
    for (int j = 0; j < kRawColumns; ++j) {
        for (int b = 0; b < kRawChunks; ++b) {
            mean_mismatches += !raw_scan_same_extended(data.means[j][b], previous.means[j][b]);
            norm_mismatches += !raw_same_word(data.norms[j][b], previous.norms[j][b]);
            sum_mismatches += !raw_same_word(data.sums[j][b], previous.sums[j][b]);
        }
        final_mismatches += !raw_same_word(out.mean[j], reference.mean[j]);
        final_mismatches += !raw_same_word(out.norm[j], reference.norm[j]);
        final_mismatches += !raw_same_word(out.sum[j], reference.sum[j]);
    }
    const int serial_mismatches = !raw_scan_same_extended(data.serial_y, previous.serial_y);
    final_mismatches += !raw_same_word(out.serial_y_mean, reference.serial_y_mean);
    const int mismatches = mean_mismatches + norm_mismatches + sum_mismatches + count_mismatches +
                           serial_mismatches + final_mismatches;
    std::ostringstream log;
    log << std::setprecision(17) << "cpu_profile label=raw_scan_verify partial_means=" << kRawColumns * kRawChunks
        << " partial_norms=" << kRawColumns * kRawChunks << " partial_sums=" << kRawColumns * kRawChunks
        << " counts=" << kRawChunks << " serial_mean=1 finals=" << 3 * kRawColumns + 1
        << " mean_mismatches=" << mean_mismatches << " norm_mismatches=" << norm_mismatches
        << " sum_mismatches=" << sum_mismatches << " count_mismatches=" << count_mismatches
        << " serial_mismatches=" << serial_mismatches << " final_mismatches=" << final_mismatches
        << " mismatches=" << mismatches << " same_fp=" << same_fp << " reference_seconds=" << reference_seconds << '\n';
    std::cerr << log.str();
    if (mismatches || !same_fp) throw std::runtime_error("Raw scan partials differ from the frozen collector");
    log.str(""); log.clear();
    for (int j = 0; j < kRawColumns; ++j)
        for (int b = 0; b < kRawChunks; ++b)
            log << "cpu_profile label=raw_scan_partial col=" << j << " part=" << b
                << " sum=" << data.sums[j][b] << " norm=" << data.norms[j][b] << '\n';
    std::cerr << log.str();
}
#endif

bool collect_tier_raw(detail::TierRawStats& out, RawControlPlan& plan,
                      const Eigen::Ref<const Eigen::VectorXd>& y,
                      const Eigen::Ref<const Eigen::MatrixXd>& X, int threads, int capacity) {
#if HDFE_LOCAL_RAW_SCAN_ENABLED
    using namespace hdfe::detail;
    const char* disabled = std::getenv("XHDFE_RAW_SCAN_DISABLE");
    const char* audit = std::getenv("XHDFE_RAW_SCAN_AUDIT");
    const bool prove = audit && std::strcmp(audit, "1") == 0;
    const bool enabled = !disabled || std::strcmp(disabled, "1") != 0;
    const bool trace = cpu_profile_enabled() || prove;
    RawScanOutcome status = RawScanOutcome::Refused;
    if (enabled) {
        RawScanPartials data;
        std::array<int, kRawChunks> tasks_done{};
        const auto start = std::chrono::steady_clock::now();
        status = collect_raw_scan(out, plan, data, tasks_done, y, X, threads, capacity);
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        if (status == RawScanOutcome::Ready) {
            if (trace || out.audit) {
                int workers = 0, completed = 0;
                for (int t = 0; t < plan.team; ++t) {
                    workers += tasks_done[t] != 0;
                    completed += tasks_done[t];
                }
                const std::int64_t rows = y.size();
                std::cerr << "cpu_profile label=raw_scan used=1 team=" << plan.team << " workers=" << workers
                          << " tasks=" << completed << " blocks=" << kRawChunks << " columns=" << kRawColumns
                          << " serial_words=" << rows << " previous_global_words=" << rows * (3 * kRawColumns + 1)
                          << " global_words=" << rows * (2 * kRawColumns + 1) << " global_words_avoided=" << rows * kRawColumns
                          << " seconds=" << seconds << '\n';
                std::cerr << "cpu_profile label=tier_raw_producer chunks=" << kRawChunks << " team=" << plan.team
                          << " columns=" << kRawColumns << " scratch_bytes=" << sizeof(data) << '\n';
                std::cerr << "cpu_profile label=tier_raw_fp_precision caller=" << ((plan.caller.x87 >> 8) & 3) << " workers=";
                for (int i = 0; i < plan.team; ++i)
                    std::cerr << (i ? "," : "") << ((plan.workers[i].x87 >> 8) & 3);
                std::cerr << '\n';
            }
            if (prove) verify_raw_scan(out, plan, data, y, X, threads, capacity);
            return true;
        }
    }
    if (trace) std::cerr << "cpu_profile label=raw_scan used=0 reason="
                         << (!enabled ? "disabled" : status == RawScanOutcome::Invalid ? "invalid" : "scope_or_fp") << '\n';
    if (status == RawScanOutcome::Invalid) return false;
#endif
    return collect_tier_raw_reference(out, plan, y, X, threads, capacity);
}
