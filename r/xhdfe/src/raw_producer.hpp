// Included in the regressor after fixed_chunk_weighted_mean.
struct RawControlPlan {
#if defined(HDFE_USE_OPENMP) && defined(__x86_64__) && defined(XHDFE_X87_PRECISION_CONTROL)
    FpControls caller;
    std::array<FpControls, hdfe::detail::kRawChunks> workers{};
    int team = 0;

    static bool same(const FpControls& left, const FpControls& right) noexcept {
        return left.x87 == right.x87 && ((left.mxcsr ^ right.mxcsr) & ~0x3fu) == 0;
    }

    static bool compatible(const FpControls& left, const FpControls& right) noexcept {
        constexpr unsigned short precision = 0x0300;
        const unsigned short pl = left.x87 & precision, pr = right.x87 & precision;
        return (pl == 0x0200 || pl == 0x0300) && (pr == 0x0200 || pr == 0x0300) &&
               (left.x87 & ~precision) == (right.x87 & ~precision) &&
               ((left.mxcsr ^ right.mxcsr) & ~0x3fu) == 0;
    }

    bool matches(int threads, const char* boundary) const {
        if (team != threads || !same(caller, current_fp_controls()) || omp_in_parallel()) return false;
        int invalid = 0, observed = 0;
#pragma omp parallel num_threads(threads) reduction(| : invalid)
        {
#pragma omp single
            observed = omp_get_num_threads();
            if (!same(workers[omp_get_thread_num()], current_fp_controls())) invalid |= 1;
        }
        const bool ok = !invalid && observed == team;
        if (cpu_profile_enabled())
            std::cerr << "cpu_profile label=tier_raw_fp boundary=" << boundary << " team=" << observed
                      << " same=" << ok << '\n';
        return ok;
    }
#else
    bool matches(int, const char*) const noexcept { return false; }
#endif
};

bool collect_tier_raw_reference(detail::TierRawStats& out,
                      RawControlPlan& plan,
                      const Eigen::Ref<const Eigen::VectorXd>& y,
                      const Eigen::Ref<const Eigen::MatrixXd>& X,
                      int threads, int capacity,
                      detail::RawScanPartials* captured = nullptr) {
#if defined(HDFE_USE_OPENMP) && defined(__x86_64__) && defined(XHDFE_X87_PRECISION_CONTROL)
    using namespace hdfe::detail;
    const ScopedDeterministicParallelCapacity scope(test_deterministic_capacity(capacity));
    const int n = static_cast<int>(y.size());
    const int chunks = deterministic_moment_chunk_count(n);
    if (chunks != kRawChunks || omp_in_parallel() || threads <= 1 || threads > chunks || X.cols() != kRawSlopes || X.rows() != n || X.outerStride() != n)
        return false;
    const auto controls = current_fp_controls();
    if (!controls.traps_masked()) return false;
    plan.caller = controls;
    std::array<std::array<long double, kRawChunks>, kRawColumns> partial_means{};
    std::array<long double, kRawChunks> partial_counts{};
    std::array<std::array<double, kRawChunks>, kRawColumns> partial_norms{}, partial_sums{};
    KahanSum serial_y;
    int invalid = 0;
    int team = 0;
#pragma omp parallel num_threads(threads) reduction(| : invalid)
    {
        const auto fp = current_fp_controls();
        plan.workers[omp_get_thread_num()] = fp;
        if (!RawControlPlan::compatible(fp, controls)) invalid |= 2;
#pragma omp single nowait
        {
            team = omp_get_num_threads();
            const ScopedFpControls serial(controls);
            if (!raw_validated_mean(y.data(), 0, n, serial_y)) invalid |= 1;
        }
#pragma omp for schedule(static, 1)
        for (int b = 0; b < chunks; ++b) {
            const int begin = deterministic_moment_chunk_begin(n, b, chunks);
            const int end = deterministic_moment_chunk_end(n, b, chunks);
            partial_counts[b] = static_cast<long double>(end - begin);
            for (int j = 0; j < kRawColumns; ++j) {
                const double* values = j == 0 ? y.data() : X.col(j - 1).data();
                KahanSum block;
                if (!raw_validated_mean(values, begin, end, block)) {
                    invalid |= 1;
                    continue;
                }
                partial_means[j][b] = block.sum;
                partial_norms[j][b] = raw_squares(values, begin, end);
                partial_sums[j][b] = raw_sum(values, begin, end);
            }
        }
    }
    // Let the original validators report the original error (y first, then X).
    if (invalid || team != threads) {
        if (cpu_profile_enabled()) {
            std::cerr << "cpu_profile label=tier_raw_refused invalid=" << invalid << " team=" << team << '\n';
            std::cerr << "cpu_profile label=tier_raw_refused_fp x87=" << controls.x87 << " mxcsr=" << (controls.mxcsr & ~0x3fu)
                      << " workers=";
            for (int i = 0; i < team; ++i)
                std::cerr << (i ? "," : "") << plan.workers[i].x87 << ':' << (plan.workers[i].mxcsr & ~0x3fu);
            std::cerr << '\n';
        }
        return false;
    }
    for (int j = 0; j < kRawColumns; ++j) {
        out.mean[j] = raw_mean_finish<KahanSum>(partial_means[j].data(), partial_counts.data(), chunks);
        out.norm[j] = raw_reduce(partial_norms[j].data(), chunks);
        out.sum[j] = raw_reduce(partial_sums[j].data(), chunks);
        if (!ieee_finite(out.mean[j]) || !ieee_finite(out.norm[j]) || !ieee_finite(out.sum[j])) return false;
    }
    out.serial_y_mean = static_cast<double>(serial_y.sum / static_cast<long double>(n));
    if (!ieee_finite(out.serial_y_mean)) return false;
    out.y = y.data();
    out.x = X.data();
    out.rows = n;
    out.ready = true;
    plan.team = team;
    const char* audit = std::getenv("XHDFE_TIER_RAW_AUDIT");
    out.audit = audit && std::strcmp(audit, "1") == 0;
    if (!captured && (cpu_profile_enabled() || out.audit))
        std::cerr << "cpu_profile label=tier_raw_producer chunks=" << chunks << " team=" << team
                  << " columns=" << kRawColumns << " scratch_bytes="
                  << sizeof(partial_means) + sizeof(partial_counts) + sizeof(partial_norms) + sizeof(partial_sums) << '\n';
    if (!captured && (cpu_profile_enabled() || out.audit)) {
        std::cerr << "cpu_profile label=tier_raw_fp_precision caller=" << ((controls.x87 >> 8) & 3) << " workers=";
        for (int i = 0; i < team; ++i)
            std::cerr << (i ? "," : "") << ((plan.workers[i].x87 >> 8) & 3);
        std::cerr << '\n';
    }
    if (captured) {
        captured->means = partial_means;
        captured->counts = partial_counts;
        captured->norms = partial_norms;
        captured->sums = partial_sums;
        captured->serial_y = serial_y.sum;
    }
    return true;
#else
    (void)out; (void)plan; (void)y; (void)X; (void)threads; (void)capacity; (void)captured;
    return false;
#endif
}

#include "raw_scan.hpp"

