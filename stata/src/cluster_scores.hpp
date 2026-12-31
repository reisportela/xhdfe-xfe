// Included in ols.cpp beside compute_covariance, in its private namespace.
#ifndef HDFE_LOCAL_CLUSTER_SCORES_HPP
#define HDFE_LOCAL_CLUSTER_SCORES_HPP

constexpr int kLocalClusterCols = 10;

struct ClusterScoreFp {
    unsigned short x87 = 0;
    unsigned mxcsr = 0;
};

inline ClusterScoreFp cluster_score_fp() noexcept {
    ClusterScoreFp out;
    __asm__ volatile("fnstcw %0" : "=m"(out.x87));
    out.mxcsr = _mm_getcsr() & ~0x3fu;
    return out;
}

inline bool cluster_fp_eligible(const ClusterScoreFp& fp) noexcept {
    const unsigned short precision = fp.x87 & 0x0300u;
    return fp.mxcsr == 0x1f80u && (fp.x87 & 0x0c3fu) == 0x003fu &&
           (precision == 0x0200u || precision == 0x0300u);
}

inline bool cluster_fp_same(const ClusterScoreFp& a, const ClusterScoreFp& b) noexcept {
    return a.x87 == b.x87 && a.mxcsr == b.mxcsr;
}

inline bool local_cluster_switch(const char* name) noexcept {
    const char* value = std::getenv(name);
    return value && std::strcmp(value, "1") == 0;
}

inline bool cluster_same_word(double a, double b) noexcept {
    std::uint64_t left, right;
    std::memcpy(&left, &a, sizeof(left));
    std::memcpy(&right, &b, sizeof(right));
    return left == right && (left & UINT64_C(0x7ff0000000000000)) != UINT64_C(0x7ff0000000000000);
}

inline bool cluster_same_x87(const long double& a, const long double& b) noexcept {
    static_assert(sizeof(long double) == 16 && std::numeric_limits<long double>::digits == 64);
    std::uint16_t exponent;
    std::memcpy(&exponent, reinterpret_cast<const unsigned char*>(&a) + 8, sizeof(exponent));
    return (exponent & 0x7fffu) != 0x7fffu && std::memcmp(&a, &b, 10) == 0;
}

struct ClusterBoundaryRun { int begin, end, index; };

struct LocalClusterScores {
    std::unique_ptr<double[]> scores, u;
    std::vector<ClusterBoundaryRun> boundaries;
    std::vector<ClusterScoreFp> fp;
    const int* ids = nullptr;
    const double* design = nullptr;
    const double* residual = nullptr;
    int rows = 0, min_id = 0, max_id = 0, matches = 0, groups = 0, chunks = 0, threads = 0;
    int scan_workers = 0, fit_workers = 0, boundary_workers = 0, meat_workers = 0;
    long long boundary_rows = 0, complete_groups = 0;
    bool ready = false, audit = false, trace = false;

    void release() noexcept { scores.reset(); u.reset(); ready = false; }

    bool valid(const Eigen::Ref<const Eigen::MatrixXd>& WX, const Eigen::VectorXd& errors,
               const Eigen::VectorXi* clusters, const Eigen::VectorXd* weights, const Eigen::VectorXd* sqrt_weights) const {
        return ready && !weights && !sqrt_weights && clusters && clusters->data() == ids && clusters->size() == rows &&
            WX.data() == design && WX.rows() == rows && WX.cols() == kLocalClusterCols && WX.outerStride() == rows &&
            WX.innerStride() == 1 && errors.data() == residual && errors.size() == rows &&
            cluster_score_fp().mxcsr == fp[0].mxcsr && !omp_in_parallel() && omp_get_max_threads() == threads;
    }
};

inline void cluster_score_refusal(const LocalClusterScores& state, const char* reason) {
    if (state.trace) std::fprintf(stderr, "cpu_profile label=local_cluster_scores used=0 reason=%s\n", reason);
}

// The original integer scan, advanced before residual formation only in the
// authorized path. Equality between the range and the number of sorted runs
// proves that every slot has exactly one owner, with no gaps to initialize.
inline const char* prepare_local_cluster_scores(LocalClusterScores& out, const Eigen::VectorXi& clusters,
                                                const Eigen::Ref<const Eigen::MatrixXd>& X, const Eigen::VectorXd& residuals,
                                                int threads, ParallelWorkObserver* observer) {
    if (local_cluster_switch("XHDFE_LOCAL_CLUSTER_SCORES_DISABLE")) return "disabled";
    const int n = static_cast<int>(X.rows()), chunks = deterministic_ols_chunk_count(n);
    if (n <= 1 || clusters.size() != n || X.cols() != kLocalClusterCols || X.outerStride() != n || X.innerStride() != 1 ||
        threads <= 1 || threads > chunks || omp_in_parallel() || !cluster_fp_eligible(cluster_score_fp())) return "scope_or_fp";
    try {
        OlsPhaseTimer timer("ols_cluster_score_scan");
        out.ids = clusters.data(); out.design = X.data(); out.residual = residuals.data();
        out.rows = n; out.chunks = chunks; out.threads = threads;
        const int* ids = out.ids;
        std::vector<int> low(chunks, ids[0]), high(chunks, ids[0]), matches(chunks, 0);
        std::vector<uint8_t> rising(chunks, 1), active(threads, 0);
        out.fp.resize(threads);
        const ClusterScoreFp caller = cluster_score_fp();
        std::atomic<bool> compatible{true};
        {
            ObservedOlsRegion observed(observer, chunks > 0, threads);
#pragma omp parallel for schedule(static) num_threads(threads)
            for (int block = 0; block < chunks; ++block) {
                observed.observe_work();
                const int slot = omp_get_thread_num();
                const auto fp = cluster_score_fp();
                active[slot] = 1;
                out.fp[slot] = fp;
                if (omp_get_num_threads() != threads || !cluster_fp_eligible(fp) || fp.mxcsr != caller.mxcsr)
                    compatible.store(false, std::memory_order_relaxed);
                const int first = std::max(1, deterministic_ols_chunk_begin(n, block, chunks));
                const int last = deterministic_ols_chunk_end(n, block, chunks);
                int minimum = ids[first - 1], maximum = ids[first - 1], equal = 0, before = ids[first - 1];
                bool ordered = true;
                for (int i = first; i < last; ++i) {
                    const int value = ids[i];
                    minimum = std::min(minimum, value);
                    maximum = std::max(maximum, value);
                    equal += value == before ? 1 : 0;
                    ordered = ordered && value >= before;
                    before = value;
                }
                low[block] = minimum; high[block] = maximum; matches[block] = equal; rising[block] = ordered ? 1 : 0;
            }
        }
        out.scan_workers = static_cast<int>(std::count(active.begin(), active.end(), uint8_t{1}));
        if (!compatible.load(std::memory_order_relaxed) || out.scan_workers != threads || !cluster_fp_same(out.fp[0], caller)) return "fp_team";
        out.min_id = ids[0]; out.max_id = ids[0]; out.matches = 0;
        bool sorted = true;
        for (int block = 0; block < chunks; ++block) {
            out.min_id = std::min(out.min_id, low[block]);
            out.max_id = std::max(out.max_id, high[block]);
            out.matches += matches[block];
            sorted = sorted && rising[block] != 0;
        }
        const long long range = static_cast<long long>(out.max_id) - out.min_id + 1LL;
        const double run_fraction = static_cast<double>(out.matches) / static_cast<double>(n - 1);
        if (!sorted || out.min_id < 0 || range <= 0 || range > 50000000LL || range > 2LL * n ||
            range != static_cast<long long>(n) - out.matches || run_fraction < 0.20) return "cluster_shape";
        out.groups = static_cast<int>(range);
        out.boundaries.reserve(static_cast<std::size_t>(chunks - 1));
        for (int b = 0; b + 1 < chunks; ++b) {
            const int cut = deterministic_ols_chunk_end(n, b, chunks);
            if (cut <= 0 || cut >= n || ids[cut - 1] != ids[cut]) continue;
            const int index = ids[cut] - out.min_id;
            if (!out.boundaries.empty() && out.boundaries.back().index == index) continue;
            const int begin = static_cast<int>(std::lower_bound(ids, ids + n, ids[cut]) - ids);
            const int end = static_cast<int>(std::upper_bound(ids + cut, ids + n, ids[cut]) - ids);
            out.boundaries.push_back({begin, end, index});
            out.boundary_rows += end - begin;
        }
        const std::size_t groups = static_cast<std::size_t>(range);
        if (groups > std::numeric_limits<std::size_t>::max() / (kLocalClusterCols * sizeof(double))) return "memory";
        out.scores.reset(new double[groups * kLocalClusterCols]);
        out.u.reset(new double[groups]);
        return nullptr;
    } catch (const std::bad_alloc&) {
        out.release();
        return "alloc";
    }
}

// The frozen Windows GCC 13.2 residual loop used one SSE2 accumulator for
// the even and odd columns, then added the two lanes. Keeping the loaded
// values permits the cluster score to use the same row without reading X again.
XHDFE_EXACT_FP inline double local_cluster_residual(const double* X, int stride, const double* beta,
                                                   double y, int i, double* values) {
    XHDFE_EXACT_FP_BODY
    __m128d sum = _mm_setzero_pd();
    for (int j = 0; j < kLocalClusterCols; j += 2) {
        const __m128d pair = _mm_setr_pd(X[static_cast<std::size_t>(j) * stride + i],
                                        X[static_cast<std::size_t>(j + 1) * stride + i]);
        _mm_storeu_pd(values + j, pair);
        sum = _mm_add_pd(sum, _mm_mul_pd(pair, _mm_loadu_pd(beta + j)));
    }
    return _mm_cvtsd_f64(_mm_sub_sd(_mm_set_sd(y), _mm_add_pd(sum, _mm_unpackhi_pd(sum, sum))));
}

XHDFE_EXACT_FP inline void local_cluster_add(double* score, double& aggregate_u, const double* values, double u) {
    XHDFE_EXACT_FP_BODY
    const __m128d replicated = _mm_set1_pd(u);
    for (int j = 0; j < kLocalClusterCols; j += 2)
        _mm_storeu_pd(score + j, _mm_add_pd(_mm_loadu_pd(score + j), _mm_mul_pd(_mm_loadu_pd(values + j), replicated)));
    aggregate_u += u;
}

XHDFE_EXACT_FP inline double local_cluster_add_zero(double value) {
    XHDFE_EXACT_FP_BODY
    return _mm_cvtsd_f64(_mm_add_sd(_mm_setzero_pd(), _mm_set_sd(value)));
}

XHDFE_EXACT_FP inline void store_local_cluster(LocalClusterScores& state, int group, const double* score, double sum_u) {
    XHDFE_EXACT_FP_BODY
    double* destination = state.scores.get() + static_cast<std::size_t>(group) * kLocalClusterCols;
    for (int j = 0; j < kLocalClusterCols; j += 2)
        _mm_storeu_pd(destination + j, _mm_add_pd(_mm_setzero_pd(), _mm_loadu_pd(score + j)));
    state.u[group] = local_cluster_add_zero(sum_u);
}

// The KahanSum in the reference source compiles to an x87 running sum under
// the frozen -ffast-math flags. Explicitly retain that compiled sequence here;
// compare the original source's 80-bit partial payloads in the opt-in proof.
XHDFE_EXACT_FP inline long double local_cluster_residual_chunk(LocalClusterScores& state, int begin, int end,
                                                              const double* y, const double* beta, double* residual,
                                                              int& complete) {
    XHDFE_EXACT_FP_BODY
    long double rss = 0.0L;
    int groups = 0;
    for (int i = begin; i < end;) {
        const int id = state.ids[i];
        const bool owned = !(i == begin && begin > 0 && state.ids[begin - 1] == id) &&
                           !(end < state.rows && state.ids[end] == id);
        double score[kLocalClusterCols] = {}, sum_u = 0.0;
        do {
            double values[kLocalClusterCols];
            const double u = local_cluster_residual(state.design, state.rows, beta, y[i], i, values);
            residual[i] = u;
            rss += static_cast<long double>(u) * static_cast<long double>(u);
            if (owned) local_cluster_add(score, sum_u, values, u);
            ++i;
        } while (i < end && state.ids[i] == id);
        if (owned) {
            store_local_cluster(state, id - state.min_id, score, sum_u);
            ++groups;
        }
    }
    complete = groups;
    return rss;
}

XHDFE_EXACT_FP inline void repair_local_cluster(LocalClusterScores& state, const ClusterBoundaryRun& run) {
    XHDFE_EXACT_FP_BODY
    double score[kLocalClusterCols] = {}, sum_u = 0.0;
    for (int i = run.begin; i < run.end; ++i) {
        double values[kLocalClusterCols];
        for (int j = 0; j < kLocalClusterCols; ++j) values[j] = state.design[static_cast<std::size_t>(j) * state.rows + i];
        local_cluster_add(score, sum_u, values, state.residual[i]);
    }
    store_local_cluster(state, run.index, score, sum_u);
}

struct LocalClusterAudit { long long residual_words = 0, rss_words = 0, score_words = 0, residual_bad = 0, rss_bad = 0, score_bad = 0; };

// Reference loop retains the source Kahan and the dynamic p dot/score loops.
// noipa prevents the known specialization in the candidate from rewriting it.
__attribute__((noipa)) LocalClusterAudit audit_local_cluster(const LocalClusterScores& state,
    const Eigen::VectorXd& y, const Eigen::Ref<const Eigen::MatrixXd>& X, const Eigen::VectorXd& beta,
    const double* weights, const std::vector<long double>& rss_tls, ParallelWorkObserver* observer) {
    const int n = state.rows, p = static_cast<int>(X.cols()), chunks = state.chunks, threads = state.threads;
    const double* x_base = X.data();
    const Eigen::Index x_rows = X.outerStride();
    long long residual_bad = 0, rss_bad = 0, score_bad = 0, score_words = 0;
    {
        ObservedOlsRegion observed(observer, chunks > 0, threads);
#pragma omp parallel for schedule(static) num_threads(threads) reduction(+:residual_bad,rss_bad,score_bad,score_words)
        for (int chunk = 0; chunk < chunks; ++chunk) {
            observed.observe_work();
            if (!cluster_fp_same(cluster_score_fp(), state.fp[omp_get_thread_num()])) ++rss_bad;
            KahanSum rss_local;
            const int begin = deterministic_ols_chunk_begin(n, chunk, chunks), end = deterministic_ols_chunk_end(n, chunk, chunks);
            for (int i = begin; i < end; ++i) {
                double fitted_i = 0.0;
                for (int j = 0; j < p; ++j)
                    fitted_i += x_base[static_cast<Eigen::Index>(j) * x_rows + i] * beta(j);
                const double u = y[i] - fitted_i;
                residual_bad += !cluster_same_word(u, state.residual[i]);
                const long double w = static_cast<long double>(weights ? weights[i] : 1.0);
                rss_local.add(w * static_cast<long double>(u) * static_cast<long double>(u));
            }
            rss_bad += !cluster_same_x87(rss_local.sum, rss_tls[chunk]);
            int row = first_owned_run(state.ids, begin, end);
            double run_score[kClusterRunsTeamMaxCols];
            while (row < end) {
                const int idx = state.ids[row] - state.min_id;
                for (int j = 0; j < p; ++j) run_score[j] = 0.0;
                double run_u = 0.0;
                do {
                    const double u = state.residual[row];
                    for (int j = 0; j < p; ++j) run_score[j] += X(row, j) * u;
                    run_u += u;
                    ++row;
                } while (row < n && state.ids[row] - state.min_id == idx);
                const double* score = state.scores.get() + static_cast<std::size_t>(idx) * p;
                for (int j = 0; j < p; ++j) score_bad += !cluster_same_word(score[j], local_cluster_add_zero(run_score[j]));
                score_bad += !cluster_same_word(state.u[idx], local_cluster_add_zero(run_u));
                score_words += p + 1;
            }
        }
    }
    return {n, chunks, score_words, residual_bad, rss_bad, score_bad};
}

inline bool fuse_local_cluster_residuals(LocalClusterScores& state, const Eigen::VectorXd& y,
    const Eigen::Ref<const Eigen::MatrixXd>& X, const Eigen::VectorXd& beta, Eigen::VectorXd& residuals,
    double& rss, ParallelWorkObserver* observer) {
    const int chunks = state.chunks, threads = state.threads, n = state.rows;
    std::vector<long double> rss_tls(static_cast<std::size_t>(chunks), 0.0L);
    std::vector<int> complete(chunks, 0);
    std::vector<uint8_t> active(threads, 0);
    std::atomic<bool> compatible{true};
    {
        ObservedOlsRegion observed(observer, chunks > 0, threads);
#pragma omp parallel num_threads(threads)
        {
            const int slot = omp_get_thread_num();
            if (omp_get_num_threads() != threads || !cluster_fp_same(cluster_score_fp(), state.fp[slot]))
                compatible.store(false, std::memory_order_relaxed);
#pragma omp barrier
            if (compatible.load(std::memory_order_relaxed)) {
#pragma omp for schedule(static)
                for (int chunk = 0; chunk < chunks; ++chunk) {
                    observed.observe_work();
                    active[slot] = 1;
                    const int begin = deterministic_ols_chunk_begin(n, chunk, chunks), end = deterministic_ols_chunk_end(n, chunk, chunks);
                    rss_tls[chunk] = local_cluster_residual_chunk(state, begin, end, y.data(), beta.data(), residuals.data(), complete[chunk]);
                }
            }
        }
    }
    if (!compatible.load(std::memory_order_relaxed)) { state.release(); cluster_score_refusal(state, "residual_fp"); return false; }
    state.fit_workers = static_cast<int>(std::count(active.begin(), active.end(), uint8_t{1}));
    long double rss_acc = 0.0L;
    for (long double v : rss_tls) rss_acc += v;
    rss = static_cast<double>(rss_acc);
    state.complete_groups = std::accumulate(complete.begin(), complete.end(), 0LL);
    if (!state.boundaries.empty()) {
        OlsPhaseTimer timer("ols_cluster_boundary_scores");
        std::fill(active.begin(), active.end(), uint8_t{0});
        const int repairs = static_cast<int>(state.boundaries.size());
        {
            ObservedOlsRegion observed(observer, repairs > 0, threads);
#pragma omp parallel num_threads(threads)
            {
                const int slot = omp_get_thread_num();
                if (omp_get_num_threads() != threads || !cluster_fp_same(cluster_score_fp(), state.fp[slot]))
                    compatible.store(false, std::memory_order_relaxed);
#pragma omp barrier
                if (compatible.load(std::memory_order_relaxed)) {
#pragma omp for schedule(static)
                    for (int b = 0; b < repairs; ++b) {
                        observed.observe_work();
                        active[slot] = 1;
                        repair_local_cluster(state, state.boundaries[b]);
                    }
                }
            }
        }
        state.boundary_workers = static_cast<int>(std::count(active.begin(), active.end(), uint8_t{1}));
    }
    if (!compatible.load(std::memory_order_relaxed) || state.complete_groups + static_cast<long long>(state.boundaries.size()) != state.groups) {
        state.release(); cluster_score_refusal(state, "boundary_or_coverage"); return true;
    }
    state.ready = true;
    LocalClusterAudit audit;
    if (state.audit) audit = audit_local_cluster(state, y, X, beta, nullptr, rss_tls, observer);
    if (state.trace)
        std::fprintf(stderr, "cpu_profile label=local_cluster_scores used=1 reason=none rows=%d groups=%d chunks=%d scan_workers=%d fit_workers=%d boundary_workers=%d complete_groups=%lld boundary_groups=%zu boundary_rows=%lld reread_words=%lld avoided_words=%lld zero_words_avoided=%lld residual_words=%lld residual_mismatches=%lld rss_partials=%lld rss_mismatches=%lld score_words=%lld score_mismatches=%lld\n",
            n, state.groups, chunks, state.scan_workers, state.fit_workers, state.boundary_workers, state.complete_groups,
            state.boundaries.size(), state.boundary_rows, state.boundary_rows * 11, (n - state.boundary_rows) * 11,
            static_cast<long long>(state.groups) * 11, audit.residual_words, audit.residual_bad, audit.rss_words, audit.rss_bad,
            audit.score_words, audit.score_bad);
    if (audit.residual_bad || audit.rss_bad || audit.score_bad) throw std::runtime_error("Fused cluster scores differ from reference");
    return true;
}

XHDFE_EXACT_FP inline void local_cluster_meat_column(const LocalClusterScores& state, int j,
                                                     Eigen::MatrixXd& meat, Eigen::VectorXd& ux, double& u2) {
    XHDFE_EXACT_FP_BODY
    if (j == kLocalClusterCols) {
        double sum = 0.0;
        for (int g = 0; g < state.groups; ++g) sum += state.u[g] * state.u[g];
        u2 = sum;
        return;
    }
    double sum[kLocalClusterCols] = {}, aux = 0.0;
    for (int g = 0; g < state.groups; ++g) {
        const double* score = state.scores.get() + static_cast<std::size_t>(g) * kLocalClusterCols;
        const double value = score[j];
        for (int i = j; i < kLocalClusterCols; ++i) sum[i] += score[i] * value;
        aux += state.u[g] * value;
    }
    for (int i = j; i < kLocalClusterCols; ++i) meat(i, j) = sum[i];
    ux(j) = aux;
}

inline bool local_cluster_meat(LocalClusterScores& state, Eigen::MatrixXd& meat, Eigen::VectorXd& ux, double& u2,
                               ParallelWorkObserver* observer) {
    const int threads = state.threads;
    std::atomic<bool> compatible{true};
    int slots[kLocalClusterCols + 1] = {};
    {
        OlsPhaseTimer timer("ols_cluster_parallel_meat");
        ObservedOlsRegion observed(observer, true, threads);
#pragma omp parallel num_threads(threads)
        {
            if (omp_get_num_threads() != threads || cluster_score_fp().mxcsr != state.fp[0].mxcsr)
                compatible.store(false, std::memory_order_relaxed);
#pragma omp barrier
            if (compatible.load(std::memory_order_relaxed)) {
#pragma omp for schedule(dynamic, 1)
                for (int j = 0; j <= kLocalClusterCols; ++j) {
                    observed.observe_work();
                    slots[j] = omp_get_thread_num();
                    local_cluster_meat_column(state, j, meat, ux, u2);
                }
            }
        }
    }
    if (!compatible.load(std::memory_order_relaxed)) return false;
    std::sort(slots, slots + kLocalClusterCols + 1);
    state.meat_workers = static_cast<int>(std::unique(slots, slots + kLocalClusterCols + 1) - slots);
    long long words = 0, mismatches = 0;
    if (state.audit) {
        Eigen::MatrixXd reference = Eigen::MatrixXd::Zero(kLocalClusterCols, kLocalClusterCols);
        auto lower = reference.selfadjointView<Eigen::Lower>();
        Eigen::VectorXd reference_ux = Eigen::VectorXd::Zero(kLocalClusterCols);
        double reference_u2 = 0.0;
        for (int g = 0; g < state.groups; ++g) {
            const Eigen::Map<const Eigen::VectorXd> score(state.scores.get() + static_cast<std::size_t>(g) * kLocalClusterCols, kLocalClusterCols);
            lower.rankUpdate(score, 1.0);
            const double ug = state.u[g];
            reference_u2 += ug * ug;
            reference_ux.noalias() += ug * score;
        }
        for (int j = 0; j < kLocalClusterCols; ++j) {
            for (int i = j; i < kLocalClusterCols; ++i) {
                mismatches += !cluster_same_word(meat(i, j), reference(i, j));
                ++words;
                std::fprintf(stderr, "cpu_profile label=cluster_moment i=%d j=%d value=%.17g\n", i, j, meat(i, j));
            }
            mismatches += !cluster_same_word(ux(j), reference_ux(j));
            ++words;
            std::fprintf(stderr, "cpu_profile label=cluster_moment i=%d j=%d value=%.17g\n", kLocalClusterCols, j, ux(j));
        }
        mismatches += !cluster_same_word(u2, reference_u2);
        ++words;
        std::fprintf(stderr, "cpu_profile label=cluster_moment i=%d j=%d value=%.17g\n", kLocalClusterCols, kLocalClusterCols, u2);
        if (mismatches) throw std::runtime_error("Parallel cluster meat differs from reference");
    }
    if (state.trace) std::fprintf(stderr, "cpu_profile label=local_cluster_meat used=1 workers=%d words=%lld mismatches=%lld\n", state.meat_workers, words, mismatches);
    return true;
}

#endif
