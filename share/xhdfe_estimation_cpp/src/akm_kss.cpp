// AKM two-way estimation + leave-out (KSS) variance decomposition.
//
// Numerical semantics follow Saggio's LeaveOutTwoWay (MATLAB), the canonical
// oracle for Kline-Saggio-Soelvsten (2020):
//   - leave-out connected set = largest connected set, then iterative removal
//     of workers that are articulation points of the mover-firm bipartite
//     graph, then dropping workers observed once;
//   - match-level leave-out collapses to match means and solves the two-way
//     system as sqrt(match-length) FGLS (equal to person-year OLS);
//   - quadratic forms are person-year weighted and grand-mean centered with
//     denominator (n_py - 1);
//   - sigma_i = (y_i - mean(y)) * eta_i / (1 - P_ii) on the transformed rows,
//     with the JLA nonlinearity correction, and the person-year stayer
//     formula (P_ii = 1/T_i) at match level;
//   - JLA: per draw, one Rademacher projection for (Pii, Mii) plus one
//     centered person-year Rademacher draw shared by the fe/pe solves.
//
// This module is opt-in and self-contained: it is not referenced by any
// existing estimation path.

#include "hdfe/akm_kss.hpp"
#include "hdfe/akm_kss_am_tabulation.hpp"
#include "hdfe/audit_environment.hpp"
#include "hdfe/deterministic_parallel.hpp"
#include "hdfe/ieee_bits.hpp"
#include "hdfe/parallel_work_observer.hpp"

#include <Eigen/Dense>
#include <Eigen/Sparse>

#include <algorithm>
#include <bitset>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <numeric>
#include <memory>
#include <stdexcept>
#include <string>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <cstdarg>
#include <cstdlib>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#if defined(__GNUC__) && !defined(__clang__)
#include <parallel/algorithm>
#endif
#endif

#include "hdfe/hdfe_regressor_v11.hpp"
#include "fe_absorption_cuda.hpp"
#include "akm_lincom_projection.hpp"

#ifdef HDFE_USE_CUDA
#include "hdfe/akm_kss_cuda.hpp"
#endif

namespace hdfe {

namespace {

void require_finite_vector(const Eigen::VectorXd& values,
                           const char* label) {
    if (detail::ieee_all_finite(values)) {
        return;
    }
    for (Eigen::Index i = 0; i < values.size(); ++i) {
        if (!detail::ieee_finite(values[i])) {
            throw std::runtime_error(
                std::string(label) + " must contain only finite values (row " +
                std::to_string(i) + ")");
        }
    }
}

void require_finite_matrix(const Eigen::MatrixXd& values,
                           const char* label) {
    if (detail::ieee_all_finite(values)) {
        return;
    }
    for (Eigen::Index col = 0; col < values.cols(); ++col) {
        for (Eigen::Index row = 0; row < values.rows(); ++row) {
            if (!detail::ieee_finite(values(row, col))) {
                throw std::runtime_error(
                    std::string(label) +
                    " must contain only finite values (row " +
                    std::to_string(row) + ", column " +
                    std::to_string(col) + ")");
            }
        }
    }
}

void require_nonnegative_ids(const Eigen::VectorXi& ids,
                             const char* label) {
    for (Eigen::Index i = 0; i < ids.size(); ++i) {
        if (ids[i] < 0) {
            throw std::runtime_error(
                std::string(label) +
                " must contain only nonnegative IDs (row " +
                std::to_string(i) +
                "); pandas.factorize() uses -1 for missing categories");
        }
    }
}

struct SpecializedThreadResolution {
    int requested = 0;
    int effective = 1;
    int capacity = 1;
    bool openmp_enabled = false;
    int limit_code = 0;
    std::string limit_reason = "none";
};

SpecializedThreadResolution resolve_specialized_threads(int requested) {
    if (requested < 0) {
        throw std::invalid_argument("num_threads must be nonnegative");
    }
    SpecializedThreadResolution resolution;
    resolution.requested = requested;
#ifdef _OPENMP
    resolution.openmp_enabled = true;
    if (requested > 1 && omp_in_parallel()) {
        throw std::runtime_error(
            "num_threads > 1 cannot be guaranteed from inside an active "
            "OpenMP region; invoke the xhdfe command from the host thread");
    }
    resolution.capacity =
        std::max(1, std::min(omp_get_num_procs(), omp_get_thread_limit()));
    if (requested == 0 && omp_in_parallel()) {
        resolution.effective = 1;
        resolution.limit_code = 5;
        resolution.limit_reason = "active_openmp_region";
        return resolution;
    }
    const int desired =
        requested > 0 ? requested : std::max(1, omp_get_max_threads());
    resolution.effective = std::min(desired, resolution.capacity);
    if (resolution.effective < desired) {
        resolution.limit_code = 1;
        resolution.limit_reason = "runtime_capacity";
    }
#else
    resolution.openmp_enabled = false;
    resolution.capacity = 1;
    resolution.effective = 1;
    resolution.limit_code = 4;
    resolution.limit_reason = "openmp_unavailable";
    if (requested > 1) {
        throw std::runtime_error(
            "num_threads > 1 requires an xhdfe build with OpenMP support");
    }
#endif
    return resolution;
}

class ObservedParallelRegion {
public:
    ObservedParallelRegion(detail::ParallelWorkObserver* observer,
                           bool has_work,
                           int expected_team)
        : observer_(has_work ? observer : nullptr) {
        if (observer_ != nullptr) {
            observer_->begin_region(std::max(1, expected_team));
        }
    }

    ~ObservedParallelRegion() noexcept(false) {
        if (observer_ != nullptr) {
            observer_->end_region();
        }
    }

    void observe_work() const noexcept {
        if (observer_ != nullptr) {
            observer_->observe_work();
        }
    }

private:
    detail::ParallelWorkObserver* observer_ = nullptr;
};

void merge_parallel_observation(
    const detail::ParallelWorkObserver& observer,
    int& max_team,
    int& max_active_workers) noexcept {
    max_team = std::max(max_team, observer.max_team_size());
    max_active_workers =
        std::max(max_active_workers, observer.active_workers());
}

}  // namespace

namespace akm {
namespace {

// The core is compiled with -ffast-math, so std::isfinite is unreliable;
// use a finite magnitude threshold instead (same convention as the absorber).
constexpr double kFiniteGuard = 1e300;

inline bool guarded_finite(double v) { return v > -kFiniteGuard && v < kFiniteGuard; }

// SplitMix64: deterministic, stateless, cheap per-(draw, unit) streams so the
// JLA draws are reproducible for any thread count.
inline std::uint64_t splitmix64(std::uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

inline std::uint64_t stream_seed(std::uint64_t seed, std::uint64_t draw_tag, std::uint64_t unit) {
    std::uint64_t s = splitmix64(seed ^ (0xA24BAED4963EE407ULL * (draw_tag + 1)));
    return splitmix64(s ^ (0x9FB21C651E98DF25ULL * (unit + 1)));
}

// Sum of `count` Rademacher(+-1) variables drawn from the SplitMix64 stream
// starting at state `s` (64 draws per state advance, via popcount).
inline double rademacher_sum(std::uint64_t s, long long count) {
    double acc = 0.0;
    long long remaining = count;
    while (remaining > 0) {
        s = splitmix64(s);
        const int k = remaining >= 64 ? 64 : static_cast<int>(remaining);
        const std::uint64_t bits =
            k == 64 ? s : (s & ((1ULL << static_cast<unsigned>(k)) - 1ULL));
        acc += 2.0 * static_cast<double>(std::bitset<64>(bits).count()) - static_cast<double>(k);
        remaining -= k;
    }
    return acc;
}

struct UnionFind {
    std::vector<int> parent;

    explicit UnionFind(int n) : parent(static_cast<std::size_t>(n)) {
        std::iota(parent.begin(), parent.end(), 0);
    }

    int find(int x) {
        while (parent[static_cast<std::size_t>(x)] != x) {
            parent[static_cast<std::size_t>(x)] =
                parent[static_cast<std::size_t>(parent[static_cast<std::size_t>(x)])];
            x = parent[static_cast<std::size_t>(x)];
        }
        return x;
    }

    void unite(int a, int b) {
        a = find(a);
        b = find(b);
        if (a == b) {
            return;
        }
        if (a > b) {
            std::swap(a, b);
        }
        parent[static_cast<std::size_t>(b)] = a;
    }
};

// Env-gated phase profiler (XHDFE_AKM_PROFILE=1 -> stderr): diagnostic only,
// no effect on results or default behavior.
// Package I (2.43.0): this switch and the nine below are read through
// detail::runtime_value, on the calling thread: the process environment, as
// before, unless the call installed RuntimeControls (the Stata commands'
// default compatibility(stata)), in which case the built-in value applies.
struct AkmPhaseProfiler {
    bool on = false;
    std::chrono::steady_clock::time_point t0;
    AkmPhaseProfiler() {
        const char* e = detail::runtime_value("XHDFE_AKM_PROFILE");
        on = (e != nullptr && e[0] != '\0' && e[0] != '0');
        t0 = std::chrono::steady_clock::now();
    }
    void mark(const char* phase) {
        if (!on) return;
        const auto t1 = std::chrono::steady_clock::now();
        const double ms =
            std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count() / 1000.0;
        std::fprintf(stderr, "[akm-profile] %-24s %10.1f ms\n", phase, ms);
        t0 = t1;
    }
};

// User-facing progress reporter (AkmOptions.verbose; requested by users with
// multi-hour KSS runs who could not tell which phase the estimation was in).
// Pure output: it never touches any numeric path, and it only ever emits from
// the calling thread, outside parallel regions. Long loops (JLA draw blocks,
// SE simulation batches) get throttled ticks with elapsed time and an ETA.
struct AkmProgress {
    int level = 0;
    void (*sink)(const char*, void*) = nullptr;
    void* user = nullptr;
    const char* task = "xhdfeakm";
    std::chrono::steady_clock::time_point t0;
    std::chrono::steady_clock::time_point last_tick;

    void init(const AkmOptions& o) {
        level = o.verbose;
        sink = o.progress;
        user = o.progress_user;
        task = "xhdfeakm";
        t0 = std::chrono::steady_clock::now();
        last_tick = t0 - std::chrono::hours(1);
    }
    void init(const LeaveOutSetOptions& o) {
        level = o.verbose;
        sink = o.progress;
        user = o.progress_user;
        task = "xhdfeconnected";
        t0 = std::chrono::steady_clock::now();
        last_tick = t0 - std::chrono::hours(1);
    }
    double elapsed() const {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
                   std::chrono::steady_clock::now() - t0)
                   .count() /
               1000.0;
    }
    void emit(const char* line) {
        if (sink != nullptr) {
            sink(line, user);
        } else {
            std::fprintf(stderr, "%s\n", line);
            std::fflush(stderr);
        }
    }
    // Phase-level line: always emitted at verbose >= 1.
#if defined(__GNUC__) || defined(__clang__)
    __attribute__((format(printf, 2, 3)))
#endif
    void say(const char* fmt, ...) {
        if (level < 1) return;
        char body[448];
        va_list ap;
        va_start(ap, fmt);
        std::vsnprintf(body, sizeof body, fmt, ap);
        va_end(ap);
        char line[512];
        std::snprintf(line, sizeof line, "[%s %8.1fs] %s", task, elapsed(), body);
        emit(line);
        last_tick = std::chrono::steady_clock::now();
    }
    // Intra-phase tick with ETA: throttled to >= 1s between lines (the final
    // tick of a loop always prints). done/total in loop units; phase_t0 is
    // when the loop started, so the ETA reflects the loop itself.
    void tick(const char* what, long long done, long long total,
              std::chrono::steady_clock::time_point phase_t0) {
        if (level < 1 || total <= 0) return;
        const auto now = std::chrono::steady_clock::now();
        const bool final_tick = done >= total;
        if (!final_tick &&
            std::chrono::duration_cast<std::chrono::milliseconds>(now - last_tick)
                    .count() < 1000) {
            return;
        }
        const double phase_s =
            std::chrono::duration_cast<std::chrono::milliseconds>(now - phase_t0)
                .count() /
            1000.0;
        char body[448];
        if (final_tick || done <= 0) {
            std::snprintf(body, sizeof body, "%s %lld/%lld (%.1fs)", what, done,
                          total, phase_s);
        } else {
            const double eta = phase_s / static_cast<double>(done) *
                               static_cast<double>(total - done);
            std::snprintf(body, sizeof body,
                          "%s %lld/%lld (%.1fs elapsed, ETA %.0fs)", what, done,
                          total, phase_s, eta);
        }
        char line[512];
        std::snprintf(line, sizeof line, "[%s %8.1fs] %s", task, elapsed(), body);
        emit(line);
        last_tick = now;
    }
};

int relabel_dense(const Eigen::VectorXi& ids, std::vector<int>& out) {
    const Eigen::Index n = ids.size();
    out.resize(static_cast<std::size_t>(n));
    // Fast path for near-dense id ranges: a direct-indexed LUT assigns labels
    // in the same first-appearance row order as the hash map, so the output
    // is identical; it just avoids ~n hash lookups.
    if (n > 0) {
        int mn = ids[0], mx = ids[0];
        for (Eigen::Index i = 1; i < n; ++i) {
            mn = std::min(mn, ids[i]);
            mx = std::max(mx, ids[i]);
        }
        const long long range =
            static_cast<long long>(mx) - static_cast<long long>(mn) + 1;
        if (range <= 4LL * static_cast<long long>(n) + 1024) {
            std::vector<int> lut(static_cast<std::size_t>(range), -1);
            int next = 0;
            for (Eigen::Index i = 0; i < n; ++i) {
                int& slot = lut[static_cast<std::size_t>(ids[i] - mn)];
                if (slot < 0) {
                    slot = next++;
                }
                out[static_cast<std::size_t>(i)] = slot;
            }
            return next;
        }
    }
    std::unordered_map<int, int> levels;
    levels.reserve(static_cast<std::size_t>(std::min<Eigen::Index>(n, 1 << 20)));
    int next = 0;
    for (Eigen::Index i = 0; i < n; ++i) {
        auto it = levels.find(ids[i]);
        if (it == levels.end()) {
            it = levels.emplace(ids[i], next++).first;
        }
        out[static_cast<std::size_t>(i)] = it->second;
    }
    return next;
}

// Sample structures shared by the leave-out set and the estimator. Matches
// are unique (worker, firm) pairs sorted by (worker, firm) over the FINAL
// kept rows, with dense final labels.
struct SampleBuild {
    LeaveOutSetResult set;
    std::vector<int> rows;        // kept original row indices, input order
    std::vector<int> row_w;       // final dense worker label per kept row
    std::vector<int> row_f;       // final dense firm label per kept row
    std::vector<int> row_match;   // final match id per kept row
    int n_workers = 0;
    int n_firms = 0;
    std::vector<int> m_w;         // per match
    std::vector<int> m_f;
    std::vector<long long> m_cnt; // person-year rows per match
    std::vector<int> worker_orig; // original worker id per final label
    std::vector<int> firm_orig;   // original firm id per final label
};

// Iterative Tarjan articulation points on an undirected graph given in CSR
// form. Parallel edges are irrelevant for articulation vertices, so the
// caller passes unique edges.
void articulation_points(int n_vertices,
                         const std::vector<int>& adj_ptr,
                         const std::vector<int>& adj,
                         std::vector<std::uint8_t>& artic) {
    artic.assign(static_cast<std::size_t>(n_vertices), 0);
    std::vector<int> disc(static_cast<std::size_t>(n_vertices), -1);
    std::vector<int> low(static_cast<std::size_t>(n_vertices), 0);
    std::vector<int> parent(static_cast<std::size_t>(n_vertices), -1);
    std::vector<int> child_count(static_cast<std::size_t>(n_vertices), 0);
    std::vector<int> edge_it(static_cast<std::size_t>(n_vertices), 0);
    std::vector<int> stack;
    stack.reserve(1024);
    int timer = 0;

    for (int root = 0; root < n_vertices; ++root) {
        if (disc[static_cast<std::size_t>(root)] != -1) {
            continue;
        }
        stack.push_back(root);
        disc[static_cast<std::size_t>(root)] = low[static_cast<std::size_t>(root)] = timer++;
        edge_it[static_cast<std::size_t>(root)] = adj_ptr[static_cast<std::size_t>(root)];
        while (!stack.empty()) {
            const int u = stack.back();
            if (edge_it[static_cast<std::size_t>(u)] < adj_ptr[static_cast<std::size_t>(u) + 1]) {
                const int v = adj[static_cast<std::size_t>(edge_it[static_cast<std::size_t>(u)]++)];
                if (disc[static_cast<std::size_t>(v)] == -1) {
                    parent[static_cast<std::size_t>(v)] = u;
                    ++child_count[static_cast<std::size_t>(u)];
                    disc[static_cast<std::size_t>(v)] = low[static_cast<std::size_t>(v)] = timer++;
                    edge_it[static_cast<std::size_t>(v)] = adj_ptr[static_cast<std::size_t>(v)];
                    stack.push_back(v);
                } else if (v != parent[static_cast<std::size_t>(u)]) {
                    low[static_cast<std::size_t>(u)] =
                        std::min(low[static_cast<std::size_t>(u)], disc[static_cast<std::size_t>(v)]);
                }
            } else {
                stack.pop_back();
                const int p = parent[static_cast<std::size_t>(u)];
                if (p != -1) {
                    low[static_cast<std::size_t>(p)] =
                        std::min(low[static_cast<std::size_t>(p)], low[static_cast<std::size_t>(u)]);
                    if (p != root && low[static_cast<std::size_t>(u)] >= disc[static_cast<std::size_t>(p)]) {
                        artic[static_cast<std::size_t>(p)] = 1;
                    }
                }
            }
        }
        if (child_count[static_cast<std::size_t>(root)] >= 2) {
            artic[static_cast<std::size_t>(root)] = 1;
        }
    }
}

SampleBuild build_leave_out_sample(const Eigen::VectorXi& worker_ids,
                                   const Eigen::VectorXi& firm_ids,
                                   bool prune,
                                   const std::vector<long long>* fw = nullptr,
                                   bool gpu_sort_requested = false,
                                   AkmProgress* progress = nullptr,
                                   detail::ParallelWorkObserver* parallel_observer = nullptr,
                                   int explicit_threads = 0) {
    if (worker_ids.size() != firm_ids.size()) {
        throw std::runtime_error("worker and firm id vectors must have the same length");
    }
    const Eigen::Index n = worker_ids.size();
    int sample_threads = 1;
#ifdef _OPENMP
    sample_threads =
        explicit_threads > 0 ? explicit_threads
                             : std::max(1, omp_get_max_threads());
#endif
    SampleBuild out;
    out.set.n_obs_input = fw ? std::accumulate(fw->begin(), fw->end(), 0LL)
                            : static_cast<long long>(n);
    if (n == 0) {
        return out;
    }
    AkmPhaseProfiler bprof_;
    // On the local H100/OpenMP workstation, a cold CUDA context is slower
    // than the parallel CPU sort below 10M rows (1.2M: ~0.54s vs ~0.22-0.30s;
    // 4M: ~0.97-1.02s vs ~0.69-0.88s).  At 10M the paths reach parity and
    // the radix sort can win when the context is already warm.  Keep the
    // opt-in feature honest by declining CUDA below that measured crossover.
    constexpr Eigen::Index kGpuSortMinRows = 10000000;
    bool gpu_sort_enabled = false;
    if (gpu_sort_requested) {
        if (n < kGpuSortMinRows) {
            out.set.gpu_status_code = 6;
            if (progress) {
                progress->say("CUDA sort skipped below the 10,000,000-row profitability gate");
            }
        } else {
#ifdef HDFE_USE_CUDA
            gpu_sort_enabled = akm_cuda_available();
            if (!gpu_sort_enabled) out.set.gpu_status_code = 2;
#else
            out.set.gpu_status_code = 2;
#endif
            if (progress && !gpu_sort_enabled) {
                progress->say("CUDA sort unavailable; using the deterministic CPU path");
            }
        }
    }

    std::vector<int> w0;
    std::vector<int> f0;
    const int W0 = relabel_dense(worker_ids, w0);
    const int F0 = relabel_dense(firm_ids, f0);
    bprof_.mark("los_relabel");
    if (progress) {
        progress->say("ids compacted: %d workers, %d firms", W0, F0);
    }

    // Initial match table: sort row indices by (worker, firm).
    std::vector<std::int64_t> order(static_cast<std::size_t>(n));
    std::iota(order.begin(), order.end(), 0);
    {
        std::vector<std::uint64_t> key(static_cast<std::size_t>(n));
        // In automatic mode retain the profitability gate. An explicit
        // request is authoritative: the independent key construction is real,
        // deterministic useful work that can employ the requested team even
        // when the subsequent CPU sort chooses its own internal schedule.
        const bool parallel_key_build =
            (gpu_sort_enabled && n >= 200000) ||
            (explicit_threads > 1 && n >= explicit_threads);
        ObservedParallelRegion observed_key_build(
            parallel_observer, parallel_key_build && n > 0,
            sample_threads);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(parallel_key_build) num_threads(sample_threads)
#endif
        for (Eigen::Index i = 0; i < n; ++i) {
            observed_key_build.observe_work();
            key[static_cast<std::size_t>(i)] =
                static_cast<std::uint64_t>(w0[static_cast<std::size_t>(i)]) *
                    static_cast<std::uint64_t>(F0) +
                static_cast<std::uint64_t>(f0[static_cast<std::size_t>(i)]);
        }
        const auto cmp = [&key](std::int64_t a, std::int64_t b) {
            return key[static_cast<std::size_t>(a)] != key[static_cast<std::size_t>(b)]
                       ? key[static_cast<std::size_t>(a)] < key[static_cast<std::size_t>(b)]
                       : a < b;
        };
        // The CUDA radix sort is stable and starts from row indices in input
        // order, so equal match keys retain the same row-order tie-break as
        // cmp.  On any CUDA failure, fall back to the exact CPU ordering.
        bool sorted_on_gpu = false;
#ifdef HDFE_USE_CUDA
        if (gpu_sort_enabled) {
            if (progress) progress->say("sorting %lld match keys on CUDA...",
                                        static_cast<long long>(n));
            sorted_on_gpu = akm_cuda_stable_sort_u64(key.data(), order.data(),
                                                     static_cast<std::size_t>(n));
            if (sorted_on_gpu) {
                out.set.gpu_used = true;
                out.set.gpu_status_code = 1;
            } else {
                gpu_sort_enabled = false;
                out.set.gpu_status_code = 4;
                if (progress) {
                    progress->say("CUDA sort failed; completing with the deterministic CPU path");
                }
            }
        }
#endif
        // cmp is a strict total order (index tie-break), so every correct sort
        // yields the identical permutation; use the parallel sort where
        // available (GCC libstdc++ parallel mode) and std::sort elsewhere.
        if (!sorted_on_gpu) {
#if defined(_OPENMP) && defined(__GNUC__) && !defined(__clang__)
            __gnu_parallel::sort(order.begin(), order.end(), cmp);
#else
            std::sort(order.begin(), order.end(), cmp);
#endif
        }
    }
    bprof_.mark("los_sort");

    std::vector<int> match_w;
    std::vector<int> match_f;
    std::vector<long long> match_cnt;
    std::vector<int> row_match_all(static_cast<std::size_t>(n));
    for (std::size_t k = 0; k < static_cast<std::size_t>(n); ++k) {
        const std::size_t row = static_cast<std::size_t>(order[k]);
        if (match_w.empty() || match_w.back() != w0[row] || match_f.back() != f0[row]) {
            match_w.push_back(w0[row]);
            match_f.push_back(f0[row]);
            match_cnt.push_back(0);
        }
        match_cnt.back() += fw != nullptr ? (*fw)[row] : 1;
        row_match_all[row] = static_cast<int>(match_w.size()) - 1;
    }
    const std::size_t n_matches_all = match_w.size();
    bprof_.mark("los_match_table");
    std::vector<std::uint8_t> active(n_matches_all, 1);

    // Largest connected component over active matches; component size is
    // measured in firms (LeaveOutTwoWay convention), ties broken by
    // person-year rows and then — deterministically — by the smallest
    // ORIGINAL firm id in the component (adversarial audit C2, 09jul2026:
    // the previous final tie-break was the first-encountered union-find
    // root, i.e. raw input ROW ORDER; on tie-heavy small graphs row order
    // could even decide an empty-vs-valid final sample. The min-firm-id key
    // is unique — components partition firms — and invariant to row
    // permutation; non-tied graphs are unaffected. The reference MATLAB has
    // no defined tie-break at all.)
    std::vector<long long> comp_obs(static_cast<std::size_t>(W0 + F0));
    std::vector<int> comp_firms(static_cast<std::size_t>(W0 + F0));
    std::vector<int> comp_min_firm(static_cast<std::size_t>(W0 + F0));
    std::vector<std::uint8_t> firm_seen(static_cast<std::size_t>(F0));
    std::vector<int> firm_orig(static_cast<std::size_t>(F0));
    for (Eigen::Index i = 0; i < n; ++i) {
        firm_orig[static_cast<std::size_t>(f0[static_cast<std::size_t>(i)])] =
            firm_ids[i];
    }
    const auto largest_cc = [&]() {
        UnionFind uf(W0 + F0);
        for (std::size_t m = 0; m < n_matches_all; ++m) {
            if (active[m]) {
                uf.unite(match_w[m], W0 + match_f[m]);
            }
        }
        std::fill(comp_obs.begin(), comp_obs.end(), 0);
        std::fill(comp_firms.begin(), comp_firms.end(), 0);
        std::fill(comp_min_firm.begin(), comp_min_firm.end(),
                  std::numeric_limits<int>::max());
        std::fill(firm_seen.begin(), firm_seen.end(), 0);
        for (std::size_t m = 0; m < n_matches_all; ++m) {
            if (!active[m]) {
                continue;
            }
            const int root = uf.find(match_w[m]);
            comp_obs[static_cast<std::size_t>(root)] += match_cnt[m];
            if (!firm_seen[static_cast<std::size_t>(match_f[m])]) {
                firm_seen[static_cast<std::size_t>(match_f[m])] = 1;
                const std::size_t fr =
                    static_cast<std::size_t>(uf.find(W0 + match_f[m]));
                ++comp_firms[fr];
                const int fo = firm_orig[static_cast<std::size_t>(match_f[m])];
                if (fo < comp_min_firm[fr]) {
                    comp_min_firm[fr] = fo;
                }
            }
        }
        int best = -1;
        for (int r = 0; r < W0 + F0; ++r) {
            const std::size_t rs = static_cast<std::size_t>(r);
            if (comp_firms[rs] == 0 && comp_obs[rs] == 0) {
                continue;
            }
            if (best < 0) {
                best = r;
                continue;
            }
            const std::size_t bs = static_cast<std::size_t>(best);
            if (comp_firms[rs] != comp_firms[bs]) {
                if (comp_firms[rs] > comp_firms[bs]) {
                    best = r;
                }
            } else if (comp_obs[rs] != comp_obs[bs]) {
                if (comp_obs[rs] > comp_obs[bs]) {
                    best = r;
                }
            } else if (comp_min_firm[rs] < comp_min_firm[bs]) {
                best = r;
            }
        }
        if (best < 0) {
            return;
        }
        for (std::size_t m = 0; m < n_matches_all; ++m) {
            if (active[m] && uf.find(match_w[m]) != best) {
                active[m] = 0;
            }
        }
    };

    largest_cc();
    {
        long long obs = 0;
        for (std::size_t m = 0; m < n_matches_all; ++m) {
            if (active[m]) {
                obs += match_cnt[m];
            }
        }
        out.set.n_obs_connected = obs;
    }
    bprof_.mark("los_largest_cc");
    if (progress) {
        progress->say("largest connected component: %lld person-year observations",
                      out.set.n_obs_connected);
    }

    if (prune) {
        std::vector<int> worker_deg(static_cast<std::size_t>(W0));
        std::vector<int> mover_idx(static_cast<std::size_t>(W0));
        std::vector<int> firm_idx(static_cast<std::size_t>(F0));
        double ms_deg = 0.0, ms_csr = 0.0, ms_artic = 0.0, ms_drop = 0.0;
        auto now_ = std::chrono::steady_clock::now;
        auto acc_ = [](std::chrono::steady_clock::time_point& t, double& sink) {
            const auto t1 = std::chrono::steady_clock::now();
            sink += std::chrono::duration_cast<std::chrono::microseconds>(t1 - t).count() / 1000.0;
            t = t1;
        };
        while (true) {
            auto tp_ = now_();
            // Movers = workers with >= 2 active matches (distinct firms).
            // match_w is non-decreasing (match table built from (worker, firm)
            // sorted rows), so per-worker counts land in contiguous runs and
            // parallel chunks only race on at most one boundary worker each —
            // atomics keep the counts exact.
            std::fill(worker_deg.begin(), worker_deg.end(), 0);
            const std::int64_t m_all = static_cast<std::int64_t>(n_matches_all);
            {
                ObservedParallelRegion observed_degree(
                    parallel_observer, m_all > 0, sample_threads);
#pragma omp parallel for schedule(static) num_threads(sample_threads)
                for (std::int64_t m = 0; m < m_all; ++m) {
                    observed_degree.observe_work();
                    const std::size_t ms = static_cast<std::size_t>(m);
                    if (active[ms]) {
#pragma omp atomic
                        ++worker_deg[static_cast<std::size_t>(match_w[ms])];
                    }
                }
            }
            std::fill(mover_idx.begin(), mover_idx.end(), -1);
            std::fill(firm_idx.begin(), firm_idx.end(), -1);
            int n_mov = 0;
            int n_frm = 0;
            long long n_edges = 0;
            for (std::size_t m = 0; m < n_matches_all; ++m) {
                if (!active[m] || worker_deg[static_cast<std::size_t>(match_w[m])] < 2) {
                    continue;
                }
                ++n_edges;
                if (mover_idx[static_cast<std::size_t>(match_w[m])] < 0) {
                    mover_idx[static_cast<std::size_t>(match_w[m])] = n_mov++;
                }
                if (firm_idx[static_cast<std::size_t>(match_f[m])] < 0) {
                    firm_idx[static_cast<std::size_t>(match_f[m])] = n_frm++;
                }
            }
            if (n_mov == 0) {
                break;
            }
            acc_(tp_, ms_deg);
            const int n_vertices = n_mov + n_frm;
            std::vector<int> adj_ptr(static_cast<std::size_t>(n_vertices) + 1, 0);
            for (std::size_t m = 0; m < n_matches_all; ++m) {
                if (!active[m] || worker_deg[static_cast<std::size_t>(match_w[m])] < 2) {
                    continue;
                }
                ++adj_ptr[static_cast<std::size_t>(mover_idx[static_cast<std::size_t>(match_w[m])]) + 1];
                ++adj_ptr[static_cast<std::size_t>(n_mov + firm_idx[static_cast<std::size_t>(match_f[m])]) + 1];
            }
            for (std::size_t v = 0; v < static_cast<std::size_t>(n_vertices); ++v) {
                adj_ptr[v + 1] += adj_ptr[v];
            }
            std::vector<int> adj(static_cast<std::size_t>(2 * n_edges));
            {
                std::vector<int> fill_pos(adj_ptr.begin(), adj_ptr.end() - 1);
                for (std::size_t m = 0; m < n_matches_all; ++m) {
                    if (!active[m] || worker_deg[static_cast<std::size_t>(match_w[m])] < 2) {
                        continue;
                    }
                    const int mv = mover_idx[static_cast<std::size_t>(match_w[m])];
                    const int fv = n_mov + firm_idx[static_cast<std::size_t>(match_f[m])];
                    adj[static_cast<std::size_t>(fill_pos[static_cast<std::size_t>(mv)]++)] = fv;
                    adj[static_cast<std::size_t>(fill_pos[static_cast<std::size_t>(fv)]++)] = mv;
                }
            }
            acc_(tp_, ms_csr);
            std::vector<std::uint8_t> artic;
            articulation_points(n_vertices, adj_ptr, adj, artic);
            acc_(tp_, ms_artic);
            std::vector<std::uint8_t> bad_worker(static_cast<std::size_t>(W0), 0);
            bool any_bad = false;
            for (int w = 0; w < W0; ++w) {
                const int mv = mover_idx[static_cast<std::size_t>(w)];
                if (mv >= 0 && artic[static_cast<std::size_t>(mv)]) {
                    bad_worker[static_cast<std::size_t>(w)] = 1;
                    any_bad = true;
                }
            }
            if (!any_bad) {
                break;
            }
            {
                ObservedParallelRegion observed_drop(
                    parallel_observer, m_all > 0, sample_threads);
#pragma omp parallel for schedule(static) num_threads(sample_threads)
                for (std::int64_t m = 0; m < m_all; ++m) {
                    observed_drop.observe_work();
                    const std::size_t ms = static_cast<std::size_t>(m);
                    if (active[ms] &&
                        bad_worker[static_cast<std::size_t>(match_w[ms])]) {
                        active[ms] = 0;
                    }
                }
            }
            largest_cc();
            ++out.set.prune_iterations;
            if (progress) {
                progress->say("leave-out pruning round %d completed",
                              out.set.prune_iterations);
            }
            acc_(tp_, ms_drop);
        }
        if (bprof_.on) {
            std::fprintf(stderr,
                         "[akm-profile]   prune sub: deg=%.1f csr=%.1f artic=%.1f "
                         "drop+cc=%.1f ms\n",
                         ms_deg, ms_csr, ms_artic, ms_drop);
        }

        // Drop workers observed only once (LeaveOutTwoWay: T > 1 filter).
        std::vector<long long> worker_obs(static_cast<std::size_t>(W0), 0);
        for (std::size_t m = 0; m < n_matches_all; ++m) {
            if (active[m]) {
                worker_obs[static_cast<std::size_t>(match_w[m])] += match_cnt[m];
            }
        }
        for (std::size_t m = 0; m < n_matches_all; ++m) {
            if (active[m] && worker_obs[static_cast<std::size_t>(match_w[m])] == 1) {
                active[m] = 0;
            }
        }
        bprof_.mark("los_prune_loop");
    }

    // Final sample: rows of active matches, final dense labels in
    // first-appearance order over kept rows.
    out.set.keep.assign(static_cast<std::size_t>(n), 0);
    std::vector<int> w_final(static_cast<std::size_t>(W0), -1);
    std::vector<int> f_final(static_cast<std::size_t>(F0), -1);
    out.rows.reserve(static_cast<std::size_t>(n));
    for (Eigen::Index i = 0; i < n; ++i) {
        const std::size_t is = static_cast<std::size_t>(i);
        if (!active[static_cast<std::size_t>(row_match_all[is])]) {
            continue;
        }
        out.set.keep[is] = 1;
        out.rows.push_back(static_cast<int>(i));
        if (w_final[static_cast<std::size_t>(w0[is])] < 0) {
            w_final[static_cast<std::size_t>(w0[is])] = out.n_workers++;
            out.worker_orig.push_back(worker_ids[i]);
        }
        if (f_final[static_cast<std::size_t>(f0[is])] < 0) {
            f_final[static_cast<std::size_t>(f0[is])] = out.n_firms++;
            out.firm_orig.push_back(firm_ids[i]);
        }
    }
    const std::size_t n_kept = out.rows.size();
    out.row_w.resize(n_kept);
    out.row_f.resize(n_kept);
    for (std::size_t k = 0; k < n_kept; ++k) {
        const std::size_t row = static_cast<std::size_t>(out.rows[k]);
        out.row_w[k] = w_final[static_cast<std::size_t>(w0[row])];
        out.row_f[k] = f_final[static_cast<std::size_t>(f0[row])];
    }

    // Final match table sorted by (worker, firm) in final labels.
    out.row_match.resize(n_kept);
    if (n_kept > 0) {
        std::vector<std::int64_t> ord(n_kept);
        std::iota(ord.begin(), ord.end(), 0);
        std::vector<std::uint64_t> key(n_kept);
        const bool parallel_final_key_build =
            gpu_sort_enabled && n_kept >= 200000;
        ObservedParallelRegion observed_final_key_build(
            parallel_observer, parallel_final_key_build && n_kept > 0,
            sample_threads);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(gpu_sort_enabled && n_kept >= 200000) num_threads(sample_threads)
#endif
        for (std::size_t k = 0; k < n_kept; ++k) {
            observed_final_key_build.observe_work();
            key[k] = static_cast<std::uint64_t>(out.row_w[k]) *
                         static_cast<std::uint64_t>(std::max(out.n_firms, 1)) +
                     static_cast<std::uint64_t>(out.row_f[k]);
        }
        const auto cmp2 = [&key](std::int64_t a, std::int64_t b) {
            return key[static_cast<std::size_t>(a)] != key[static_cast<std::size_t>(b)]
                       ? key[static_cast<std::size_t>(a)] < key[static_cast<std::size_t>(b)]
                       : a < b;
        };
        bool sorted_on_gpu = false;
#ifdef HDFE_USE_CUDA
        if (gpu_sort_enabled && n_kept >= static_cast<std::size_t>(kGpuSortMinRows)) {
            sorted_on_gpu = akm_cuda_stable_sort_u64(key.data(), ord.data(), n_kept);
            if (!sorted_on_gpu) {
                gpu_sort_enabled = false;
                out.set.gpu_status_code = 4;
                if (progress) {
                    progress->say("final CUDA match sort failed; using the CPU path");
                }
            }
        }
#endif
        if (!sorted_on_gpu) {
#if defined(_OPENMP) && defined(__GNUC__) && !defined(__clang__)
            __gnu_parallel::sort(ord.begin(), ord.end(), cmp2);
#else
            std::sort(ord.begin(), ord.end(), cmp2);
#endif
        }
        for (std::size_t k = 0; k < n_kept; ++k) {
            const std::size_t r = static_cast<std::size_t>(ord[k]);
            if (out.m_w.empty() || out.m_w.back() != out.row_w[r] || out.m_f.back() != out.row_f[r]) {
                out.m_w.push_back(out.row_w[r]);
                out.m_f.push_back(out.row_f[r]);
                out.m_cnt.push_back(0);
            }
            out.m_cnt.back() +=
                fw != nullptr ? (*fw)[static_cast<std::size_t>(out.rows[r])] : 1;
            out.row_match[r] = static_cast<int>(out.m_w.size()) - 1;
        }
    }

    // Set summary. n_obs counts person-year observations (= sum of the
    // frequency weights on the kept rows; the number of kept input rows
    // when unweighted).
    {
        long long tot = 0;
        for (std::size_t m = 0; m < out.m_cnt.size(); ++m) tot += out.m_cnt[m];
        out.set.n_obs = tot;
    }
    out.set.n_workers = out.n_workers;
    out.set.n_firms = out.n_firms;
    out.set.n_matches = static_cast<long long>(out.m_w.size());
    if (out.n_workers > 0) {
        std::vector<int> deg(static_cast<std::size_t>(out.n_workers), 0);
        for (std::size_t m = 0; m < out.m_w.size(); ++m) {
            ++deg[static_cast<std::size_t>(out.m_w[m])];
        }
        for (int w = 0; w < out.n_workers; ++w) {
            if (deg[static_cast<std::size_t>(w)] >= 2) {
                ++out.set.n_movers;
            }
        }
        out.set.n_stayers = out.n_workers - out.set.n_movers;
    }
    bprof_.mark("los_finalize");
    if (progress) {
        progress->say("sample construction complete: %lld observations, %d workers, "
                      "%d firms, %lld matches",
                      out.set.n_obs, out.set.n_workers, out.set.n_firms,
                      out.set.n_matches);
    }
    return out;
}

// Two-way normal-equation solver on the (weighted) match design:
// K = [[Dw, B], [B', Df]] with the last firm grounded. Direct sparse
// Cholesky of the worker-partialled firm Laplacian S = Df - B' Dw^{-1} B
// when feasible, matrix-free Jacobi-PCG otherwise. All paths deterministic.
struct TwoWaySolver {
    int N = 0;
    int J = 0;
    int Jr = 0;  // grounded firm-block dimension (J - 1)
    int team = 1;  // work-aware OMP team size for the light per-iteration regions
    const std::vector<int>* m_w = nullptr;
    const std::vector<int>* m_f = nullptr;
    std::vector<double> m_c;  // match weights (person-year counts)
    std::vector<double> m_sqrt_c;  // lazy sqrt(match weight), reused by JLA
    Eigen::VectorXd Dw;
    Eigen::VectorXd Df;
    // Worker-major CSR (matches are sorted by worker already).
    std::vector<std::int64_t> w_ptr;
    // Firm-major copy.
    std::vector<std::int64_t> f_ptr;
    std::vector<std::int64_t> f_matches;
    Eigen::VectorXd diagS;
    Eigen::VectorXd inv_diagS;
    bool direct = false;
    Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> ldlt;
    double cg_tol = 1e-10;
    int cg_max_iter = 1000;
    bool parallel_products = true;  // outer loops may disable to nest safely
    bool explicit_threads = false;  // explicit requests bypass size heuristics
    // One-shot observer for a material B/B' graph product.  Observing only
    // the first eligible product proves real solver work without adding a
    // branch or bitmap reset to every subsequent PCG iteration.
    mutable detail::ParallelWorkObserver* material_observer = nullptr;
#ifdef HDFE_USE_CUDA
    hdfe::akm::AkmCudaContext* cuda_ctx = nullptr;
#endif
    bool use_cuda = false;
    long long cuda_iters = 0;

    ~TwoWaySolver() {
#ifdef HDFE_USE_CUDA
        if (cuda_ctx != nullptr) {
            akm_cuda_destroy(cuda_ctx);
        }
#endif
    }

    void build(int n_workers, int n_firms,
               const std::vector<int>& mw, const std::vector<int>& mf,
               const std::vector<long long>& mc,
               const AkmOptions& opt, int command_effective_threads,
               bool explicit_thread_request, int default_team_cap,
               std::string& notes) {
        N = n_workers;
        J = n_firms;
        Jr = std::max(J - 1, 0);
        m_w = &mw;
        m_f = &mf;
        explicit_threads = explicit_thread_request;
        const std::size_t M = mw.size();
        m_c.resize(M);
        Dw = Eigen::VectorXd::Zero(N);
        Df = Eigen::VectorXd::Zero(J);
        for (std::size_t m = 0; m < M; ++m) {
            m_c[m] = static_cast<double>(mc[m]);
            Dw[mw[m]] += m_c[m];
            Df[mf[m]] += m_c[m];
        }
        w_ptr.assign(static_cast<std::size_t>(N) + 1, 0);
        for (std::size_t m = 0; m < M; ++m) {
            ++w_ptr[static_cast<std::size_t>(mw[m]) + 1];
        }
        for (std::size_t w = 0; w < static_cast<std::size_t>(N); ++w) {
            w_ptr[w + 1] += w_ptr[w];
        }
        f_ptr.assign(static_cast<std::size_t>(J) + 1, 0);
        for (std::size_t m = 0; m < M; ++m) {
            ++f_ptr[static_cast<std::size_t>(mf[m]) + 1];
        }
        for (std::size_t f = 0; f < static_cast<std::size_t>(J); ++f) {
            f_ptr[f + 1] += f_ptr[f];
        }
        f_matches.resize(M);
        {
            std::vector<std::int64_t> pos(f_ptr.begin(), f_ptr.end() - 1);
            for (std::size_t m = 0; m < M; ++m) {
                f_matches[static_cast<std::size_t>(pos[static_cast<std::size_t>(mf[m])]++)] =
                    static_cast<std::int64_t>(m);
            }
        }
        diagS = Df;
        for (std::size_t m = 0; m < M; ++m) {
            diagS[mf[m]] -= m_c[m] * m_c[m] / Dw[mw[m]];
        }
        inv_diagS.resize(J);
        for (int f = 0; f < J; ++f) {
            inv_diagS[f] = (f < Jr && diagS[f] > 0.0) ? 1.0 / diagS[f] : 0.0;
        }
        // Work-aware OMP team size (perf audit 09jul2026): the per-iteration
        // parallel regions do O(M) gather work split into FIXED blocks, so a
        // full 48-thread team on a small/medium graph spends more time at the
        // per-region barriers than computing — measured 4-34x slowdowns vs
        // 8-16 threads on every panel below ~10M person-year rows (both CPU
        // and the host side of GPU runs), while at 47.5M the full team is
        // right. Cap the team by the actual edge work. Batched disjoint-write
        // regions derive their block rows from the runtime capacity (not the
        // request) and retain 4096-row blocks on large graphs. Thread-count
        // comparisons are required to retain the same convergence and FP64
        // numerical tolerance; some solver reductions may differ at the
        // last-ulp level on sufficiently large graphs.
        // XHDFE_AKM_TEAM=0 restores the uncapped legacy team; =k forces
        // min(k, omp_get_max_threads()).
#ifdef _OPENMP
        {
            const int amb = omp_get_max_threads();
            if (explicit_thread_request) {
                // An explicit request is authoritative up to the
                // runtime-visible capacity resolved by the command. Problem
                // size and environment heuristics are automatic-mode policy
                // only; they must not silently weaken the user's request.
                team = std::max(1, command_effective_threads);
            } else {
                team = static_cast<int>(std::min<long long>(
                    amb,
                    std::max<long long>(
                        1, static_cast<long long>(M) / 65536)));
                // controls() historically inherited the FWL absorber's tuned
                // team (typically 16 on large panels). Preserve that
                // performant automatic default after making process-wide
                // state restoration explicit.
                if (default_team_cap > 0) {
                    team = std::min(team, default_team_cap);
                }
                if (const char* e = detail::runtime_value("XHDFE_AKM_TEAM")) {
                    const int v = std::atoi(e);
                    if (v == 0) {
                        team = amb;
                    } else if (v > 0) {
                        team = std::min(v, amb);
                    }
                }
            }
        }
#else
        team = 1;
#endif
        cg_tol = opt.cg_tol;
        cg_max_iter = opt.cg_max_iter > 0
                          ? opt.cg_max_iter
                          : static_cast<int>(std::min<long long>(
                                50000, std::max<long long>(1000, 2LL * Jr)));

        long long fill_est = 0;
        for (std::size_t w = 0; w < static_cast<std::size_t>(N); ++w) {
            const long long deg = static_cast<long long>(w_ptr[w + 1] - w_ptr[w]);
            fill_est += deg * deg;
        }
#ifdef HDFE_USE_CUDA
        if (opt.use_gpu && Jr > 0) {
            cuda_ctx = akm_cuda_create(N, J, mw.data(), mf.data(), m_c.data(),
                                       M, w_ptr.data(), f_ptr.data(),
                                       f_matches.data(), Dw.data(), Df.data(),
                                       inv_diagS.data());
            if (cuda_ctx != nullptr) {
                use_cuda = true;
            } else {
                notes += "Warning: CUDA unavailable for the requested AKM solver; using CPU (gpu_used=0). ";
            }
        }
#else
        if (opt.use_gpu && Jr > 0) {
            notes += "Warning: CUDA not compiled in; requested AKM solver on CPU (gpu_used=0). ";
        }
#endif
        if (!use_cuda && Jr > 0 && J <= opt.direct_max_firms && fill_est <= opt.direct_max_nnz) {
            std::vector<Eigen::Triplet<double>> trips;
            trips.reserve(static_cast<std::size_t>(fill_est) + static_cast<std::size_t>(Jr));
            for (int f = 0; f < Jr; ++f) {
                trips.emplace_back(f, f, Df[f]);
            }
            for (std::size_t w = 0; w < static_cast<std::size_t>(N); ++w) {
                for (std::int64_t a = w_ptr[w]; a < w_ptr[w + 1]; ++a) {
                    const int fa = mf[static_cast<std::size_t>(a)];
                    if (fa >= Jr) {
                        continue;
                    }
                    const double ca = m_c[static_cast<std::size_t>(a)];
                    for (std::int64_t b = w_ptr[w]; b < w_ptr[w + 1]; ++b) {
                        const int fb = mf[static_cast<std::size_t>(b)];
                        if (fb >= Jr) {
                            continue;
                        }
                        trips.emplace_back(fa, fb,
                                           -ca * m_c[static_cast<std::size_t>(b)] /
                                               Dw[mw[static_cast<std::size_t>(a)]]);
                    }
                }
            }
            Eigen::SparseMatrix<double> S(Jr, Jr);
            S.setFromTriplets(trips.begin(), trips.end());
            // Guard the factorization, not just the triplet count: on dense
            // mobility graphs (high average firm degree) sparse Cholesky fill
            // explodes even when nnz(S) is moderate, while Jacobi-PCG on such
            // well-connected Laplacians converges quickly. Only factor when
            // the graph is genuinely sparse.
            const long long s_nnz = static_cast<long long>(S.nonZeros());
            if (s_nnz <= opt.direct_max_nnz && s_nnz <= 32LL * Jr) {
                ldlt.compute(S);
                if (ldlt.info() == Eigen::Success) {
                    direct = true;
                } else {
                    notes += "direct Cholesky of the firm Laplacian failed; using PCG. ";
                }
            }
        }
    }

    void ensure_sqrt_c() {
        if (m_sqrt_c.size() == m_c.size()) return;
        m_sqrt_c.resize(m_c.size());
        for (std::size_t m = 0; m < m_c.size(); ++m) {
            m_sqrt_c[m] = std::sqrt(m_c[m]);
        }
    }

    detail::ParallelWorkObserver* claim_material_observer(
        bool parallel_work) const noexcept {
        if (!parallel_work || material_observer == nullptr) {
            return nullptr;
        }
        detail::ParallelWorkObserver* claimed = material_observer;
        material_observer = nullptr;
        return claimed;
    }

    bool use_row_parallelism(bool requested,
                             std::int64_t work_units) const noexcept {
        return requested && team > 1 &&
               (explicit_threads || work_units >= 16384);
    }

    // t = B x (worker space), x over firms.
    void mult_B(const double* x, double* t, bool parallel) const {
        const std::vector<int>& mf = *m_f;
        parallel = use_row_parallelism(parallel, N);
        if (detail::ParallelWorkObserver* observer =
                claim_material_observer(parallel && team > 1 && N > 0)) {
            ObservedParallelRegion observed_material_product(
                observer, true, team);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(team)
#endif
            for (std::int64_t w = 0; w < N; ++w) {
                observed_material_product.observe_work();
                double acc = 0.0;
                for (std::int64_t a = w_ptr[static_cast<std::size_t>(w)];
                     a < w_ptr[static_cast<std::size_t>(w) + 1]; ++a) {
                    acc += m_c[static_cast<std::size_t>(a)] *
                           x[mf[static_cast<std::size_t>(a)]];
                }
                t[w] = acc;
            }
            return;
        }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (parallel && team > 1) num_threads(team)
#endif
        for (std::int64_t w = 0; w < N; ++w) {
            double acc = 0.0;
            for (std::int64_t a = w_ptr[static_cast<std::size_t>(w)];
                 a < w_ptr[static_cast<std::size_t>(w) + 1]; ++a) {
                acc += m_c[static_cast<std::size_t>(a)] * x[mf[static_cast<std::size_t>(a)]];
            }
            t[w] = acc;
        }
    }

    // y = B' s (firm space), s over workers.
    void mult_Bt(const double* s, double* y, bool parallel) const {
        const std::vector<int>& mw = *m_w;
        parallel = use_row_parallelism(parallel, J);
        if (detail::ParallelWorkObserver* observer =
                claim_material_observer(parallel && team > 1 && J > 0)) {
            ObservedParallelRegion observed_material_product(
                observer, true, team);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(team)
#endif
            for (std::int64_t f = 0; f < J; ++f) {
                observed_material_product.observe_work();
                double acc = 0.0;
                for (std::int64_t a = f_ptr[static_cast<std::size_t>(f)];
                     a < f_ptr[static_cast<std::size_t>(f) + 1]; ++a) {
                    const std::size_t m = static_cast<std::size_t>(
                        f_matches[static_cast<std::size_t>(a)]);
                    acc += m_c[m] * s[mw[m]];
                }
                y[f] = acc;
            }
            return;
        }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (parallel && team > 1) num_threads(team)
#endif
        for (std::int64_t f = 0; f < J; ++f) {
            double acc = 0.0;
            for (std::int64_t a = f_ptr[static_cast<std::size_t>(f)];
                 a < f_ptr[static_cast<std::size_t>(f) + 1]; ++a) {
                const std::size_t m = static_cast<std::size_t>(f_matches[static_cast<std::size_t>(a)]);
                acc += m_c[m] * s[mw[m]];
            }
            y[f] = acc;
        }
    }

    // Solve S z = rhs on the grounded firm block (rhs/z length J, ground
    // entry ignored and zeroed). Returns PCG iterations used via `iters`.
    bool solve_S(Eigen::VectorXd& rhs_full, Eigen::VectorXd& z_full,
                 Eigen::VectorXd& scr_w, long long& iters, bool parallel) const {
        if (Jr == 0) {
            z_full.setZero();
            return true;
        }
#ifdef HDFE_USE_CUDA
        // GPU path only from single-threaded call sites (parallel == true):
        // the per-match exact loop calls with parallel == false and stays on
        // the CPU rather than serializing on the device.
        if (use_cuda && parallel) {
            const int it = akm_cuda_solve_S(cuda_ctx, rhs_full.data(),
                                            z_full.data(), cg_tol, cg_max_iter);
            if (it >= 0) {
#ifdef _OPENMP
#pragma omp atomic
#endif
                const_cast<TwoWaySolver*>(this)->cuda_iters += it;
                return true;
            }
            return false;
        }
#endif
        if (direct) {
            Eigen::VectorXd z = ldlt.solve(rhs_full.head(Jr).eval());
            z_full.setZero();
            z_full.head(Jr) = z;
            return true;
        }
        Eigen::VectorXd x = Eigen::VectorXd::Zero(J);
        Eigen::VectorXd r = rhs_full;
        r[Jr] = 0.0;
        const double rhs_norm2 = r.squaredNorm();
        z_full.setZero();
        if (rhs_norm2 == 0.0) {
            return true;
        }
        Eigen::VectorXd z = inv_diagS.cwiseProduct(r);
        Eigen::VectorXd p = z;
        Eigen::VectorXd Ap(J);
        double rz = r.dot(z);
        const double tol2 = cg_tol * cg_tol * rhs_norm2;
        int it = 0;
        bool ok = false;
        for (; it < cg_max_iter; ++it) {
            // Ap = S p (grounded)
            mult_B(p.data(), scr_w.data(), parallel);
            scr_w.array() /= Dw.array();
            mult_Bt(scr_w.data(), Ap.data(), parallel);
            Ap = Df.cwiseProduct(p) - Ap;
            Ap[Jr] = 0.0;
            const double pAp = p.dot(Ap);
            if (!(pAp > 0.0) || !guarded_finite(pAp)) {
                break;
            }
            const double a = rz / pAp;
            x += a * p;
            r -= a * Ap;
            if (r.squaredNorm() <= tol2) {
                ++it;
                ok = true;
                break;
            }
            z = inv_diagS.cwiseProduct(r);
            const double rz_new = r.dot(z);
            p = z + (rz_new / rz) * p;
            rz = rz_new;
        }
        iters += it;
        if (!ok && r.squaredNorm() > tol2) {
            return false;
        }
        x[Jr] = 0.0;
        z_full = x;
        return true;
    }

    // Solve K z = (tw, tf) with the ground firm pinned to zero.
    bool solve_K(const Eigen::VectorXd& tw, const Eigen::VectorXd& tf,
                 Eigen::VectorXd& zw, Eigen::VectorXd& zf,
                 Eigen::VectorXd& scr_w, Eigen::VectorXd& scr_f,
                 long long& iters, bool parallel) const {
        scr_w = tw.cwiseQuotient(Dw);
        mult_Bt(scr_w.data(), scr_f.data(), parallel);
        scr_f = tf - scr_f;
        if (!solve_S(scr_f, zf, scr_w, iters, parallel)) {
            return false;
        }
        mult_B(zf.data(), scr_w.data(), parallel);
        zw = (tw - scr_w).cwiseQuotient(Dw);
        return true;
    }

    // ---- Batched independent multi-RHS solves --------------------------
    // The B / B' gathers are fused across columns (the graph indices and
    // coefficients are streamed once per tile of up to kMrhsTile columns,
    // and each gathered cache line serves every column in the tile), while
    // every per-column vector/scalar operation reuses exactly the same
    // Eigen expressions as the single-RHS path, applied in the same order.
    // Each column of a batched solve is therefore bit-identical to a
    // sequential solve_S / solve_K call for that RHS: the fused loops
    // accumulate per column in the same edge order as mult_B / mult_Bt,
    // and dot products / axpy updates stay per-column Eigen kernels.
    static constexpr int kMrhsTile = 8;

    static std::int64_t batched_block_rows(
        std::int64_t work_units) noexcept {
        if (work_units <= 0) {
            return 1;
        }
        const std::int64_t chunk_target = std::max<std::int64_t>(
            1, detail::deterministic_chunk_target());
        // floor(work / target), rather than ceil, guarantees that the
        // resulting ceil(work / block_rows) has at least `target` blocks
        // whenever work >= target.
        const std::int64_t rows_for_target =
            std::max<std::int64_t>(1, work_units / chunk_target);
        return std::max<std::int64_t>(
            1, std::min<std::int64_t>(4096, rows_for_target));
    }

    static std::int64_t batched_block_count(
        std::int64_t work_units,
        std::int64_t block_rows) noexcept {
        return work_units > 0
                   ? (work_units + block_rows - 1) / block_rows
                   : 0;
    }

    // T = B X (worker space); X row-major J x kMrhsTile, T row-major
    // N x kMrhsTile. The tile width is a compile-time constant and the outer
    // loop uses request-independent blocks derived from the runtime capacity,
    // capped at the historical 4096 rows. This supplies at least one work
    // unit per available worker on intermediate graphs while preserving the
    // large-graph plan. A column's arithmetic never depends on how many real
    // columns share the tile (padding lanes carry zeros), the block boundary,
    // or the OpenMP split.
    void mult_B_multi(const double* X, double* T, bool parallel) const {
        const std::vector<int>& mf = *m_f;
        parallel = use_row_parallelism(parallel, N);
        const std::int64_t block_rows = batched_block_rows(N);
        const std::int64_t nblk = batched_block_count(N, block_rows);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (parallel && team > 1) num_threads(team)
#endif
        for (std::int64_t blk = 0; blk < nblk; ++blk) {
            const std::int64_t w_begin = blk * block_rows;
            const std::int64_t w_end =
                std::min<std::int64_t>(w_begin + block_rows, N);
            for (std::int64_t w = w_begin; w < w_end; ++w) {
                double acc[kMrhsTile];
                for (int k = 0; k < kMrhsTile; ++k) {
                    acc[k] = 0.0;
                }
                for (std::int64_t a = w_ptr[static_cast<std::size_t>(w)];
                     a < w_ptr[static_cast<std::size_t>(w) + 1]; ++a) {
                    const double c = m_c[static_cast<std::size_t>(a)];
                    const double* xf =
                        X + static_cast<std::size_t>(mf[static_cast<std::size_t>(a)]) *
                                static_cast<std::size_t>(kMrhsTile);
                    for (int k = 0; k < kMrhsTile; ++k) {
                        acc[k] += c * xf[k];
                    }
                }
                double* tw =
                    T + static_cast<std::size_t>(w) * static_cast<std::size_t>(kMrhsTile);
                for (int k = 0; k < kMrhsTile; ++k) {
                    tw[k] = acc[k];
                }
            }
        }
    }

    // Y = B' S (firm space); S row-major N x kMrhsTile, Y row-major
    // J x kMrhsTile (fixed tile width + capacity-derived blocks; see
    // mult_B_multi).
    void mult_Bt_multi(const double* S, double* Y, bool parallel) const {
        const std::vector<int>& mw = *m_w;
        parallel = use_row_parallelism(parallel, J);
        const std::int64_t block_rows = batched_block_rows(J);
        const std::int64_t nblk = batched_block_count(J, block_rows);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (parallel && team > 1) num_threads(team)
#endif
        for (std::int64_t blk = 0; blk < nblk; ++blk) {
            const std::int64_t f_begin = blk * block_rows;
            const std::int64_t f_end =
                std::min<std::int64_t>(f_begin + block_rows, J);
            for (std::int64_t f = f_begin; f < f_end; ++f) {
                double acc[kMrhsTile];
                for (int k = 0; k < kMrhsTile; ++k) {
                    acc[k] = 0.0;
                }
                for (std::int64_t a = f_ptr[static_cast<std::size_t>(f)];
                     a < f_ptr[static_cast<std::size_t>(f) + 1]; ++a) {
                    const std::size_t m =
                        static_cast<std::size_t>(f_matches[static_cast<std::size_t>(a)]);
                    const double* sw =
                        S + static_cast<std::size_t>(mw[m]) * static_cast<std::size_t>(kMrhsTile);
                    const double c = m_c[m];
                    for (int k = 0; k < kMrhsTile; ++k) {
                        acc[k] += c * sw[k];
                    }
                }
                double* yf =
                    Y + static_cast<std::size_t>(f) * static_cast<std::size_t>(kMrhsTile);
                for (int k = 0; k < kMrhsTile; ++k) {
                    yf[k] = acc[k];
                }
            }
        }
    }

    // Apply Ap_c = S p_c (grounded) for a set of columns, fusing the two
    // gathers across columns in tiles. Per column the arithmetic sequence
    // matches solve_S exactly: mult_B, elementwise /Dw, mult_Bt, then
    // Ap = Df .* p - Ap with Ap[Jr] = 0.
    // The tile pack/unpack loops here and in solve_K_multi are parallelized
    // (perf audit 09jul2026, P3): they are pure element copies or per-lane
    // Eigen expressions evaluated exactly as in the sequential code, so any
    // work partition yields identical bits; they were a measurable serial
    // host cost per solve batch at 47.5M rows. Every hot region keeps the
    // same `team` cardinality. Alternating between `team` and the 1--8 lane
    // count made OpenMP runtimes destroy/recreate worker pools on every CG
    // step, causing pathological TID churn and transient oversubscription.
    void apply_S_multi(const std::vector<const Eigen::VectorXd*>& p,
                       std::vector<Eigen::VectorXd*>& Ap,
                       std::vector<double>& packP, std::vector<double>& packT,
                       bool parallel) const {
        const int nc = static_cast<int>(p.size());
        packP.assign(static_cast<std::size_t>(J) * kMrhsTile, 0.0);
        packT.resize(static_cast<std::size_t>(N) * kMrhsTile);
        for (int c0 = 0; c0 < nc; c0 += kMrhsTile) {
            const int nb = std::min(static_cast<int>(kMrhsTile), nc - c0);
            {
                const double* srcp[kMrhsTile] = {nullptr};
                for (int k = 0; k < nb; ++k) {
                    srcp[k] = p[static_cast<std::size_t>(c0 + k)]->data();
                }
                const std::int64_t block_rows = batched_block_rows(J);
                const std::int64_t nblkj =
                    batched_block_count(J, block_rows);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (use_row_parallelism(parallel, J)) num_threads(team)
#endif
                for (std::int64_t blk = 0; blk < nblkj; ++blk) {
                    const std::int64_t j_begin = blk * block_rows;
                    const std::int64_t j_end =
                        std::min<std::int64_t>(j_begin + block_rows, J);
                    for (std::int64_t j = j_begin; j < j_end; ++j) {
                        double* dst = packP.data() +
                                      static_cast<std::size_t>(j) * kMrhsTile;
                        for (int k = 0; k < nb; ++k) {
                            dst[k] = srcp[k][j];
                        }
                    }
                }
            }
            mult_B_multi(packP.data(), packT.data(), parallel);
            {
                double* T = packT.data();
                const std::int64_t block_rows = batched_block_rows(N);
                const std::int64_t nblkw =
                    batched_block_count(N, block_rows);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (use_row_parallelism(parallel, N)) num_threads(team)
#endif
                for (std::int64_t blk = 0; blk < nblkw; ++blk) {
                    const std::int64_t w_begin = blk * block_rows;
                    const std::int64_t w_end =
                        std::min<std::int64_t>(w_begin + block_rows, N);
                    for (std::int64_t w = w_begin; w < w_end; ++w) {
                        const double dw = Dw[w];
                        double* tw = T + static_cast<std::size_t>(w) * kMrhsTile;
                        for (int k = 0; k < kMrhsTile; ++k) {
                            tw[k] /= dw;
                        }
                    }
                }
            }
            mult_Bt_multi(packT.data(), packP.data(), parallel);
            // per-lane unpack + finish: each lane's Eigen expressions are
            // exactly the sequential ones (lane-parallel, disjoint outputs).
            // Gated on J like every other J-length region: this loop runs
            // once per CG step on the CPU path, and spawning a team for
            // small-J lanes costs more than the work (measured +35% on a
            // 330k-row panel at J=8k under load).
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (nb > 1 && use_row_parallelism(parallel, J)) num_threads(team)
#endif
            for (int k = 0; k < nb; ++k) {
                Eigen::VectorXd& apc = *Ap[static_cast<std::size_t>(c0 + k)];
                for (std::int64_t j = 0; j < J; ++j) {
                    apc[j] = packP[static_cast<std::size_t>(j) * kMrhsTile +
                                   static_cast<std::size_t>(k)];
                }
                apc = Df.cwiseProduct(*p[static_cast<std::size_t>(c0 + k)]) - apc;
                apc[Jr] = 0.0;
            }
            if (c0 + kMrhsTile < nc) {
                const std::int64_t block_rows = batched_block_rows(J);
                const std::int64_t nblkj =
                    batched_block_count(J, block_rows);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (use_row_parallelism(parallel, J)) num_threads(team)
#endif
                for (std::int64_t blk = 0; blk < nblkj; ++blk) {
                    const std::int64_t j_begin = blk * block_rows;
                    const std::int64_t j_end =
                        std::min<std::int64_t>(j_begin + block_rows, J);
                    for (std::int64_t j = j_begin; j < j_end; ++j) {
                        double* dst = packP.data() +
                                      static_cast<std::size_t>(j) * kMrhsTile;
                        for (int k = 0; k < nb; ++k) {
                            dst[k] = 0.0;
                        }
                    }
                }
            }
        }
    }

    // Batched independent Jacobi-PCG: per-column state and scalar updates
    // are the exact single-RHS sequences; only the S-applies are fused.
    // Returns per-column success; z columns of failed solves stay zero.
    void solve_S_multi(std::vector<Eigen::VectorXd>& rhs,
                       std::vector<Eigen::VectorXd>& z_full,
                       std::vector<char>& success, long long& iters,
                       bool parallel) const {
        const int nc = static_cast<int>(rhs.size());
        success.assign(static_cast<std::size_t>(nc), 0);
        if (Jr == 0) {
            for (int c = 0; c < nc; ++c) {
                z_full[static_cast<std::size_t>(c)].setZero();
                success[static_cast<std::size_t>(c)] = 1;
            }
            return;
        }
#ifdef HDFE_USE_CUDA
        if (use_cuda && parallel) {
            // GPU path: one batched device solve per group of lanes (fewer
            // kernel launches and one host sync per CG step for the whole
            // group, instead of 3-4 per lane per step). The rhs columns are
            // packed straight into the context's pinned staging buffer when
            // available (page-locked DMA transfers; identical values), with
            // the old pageable vectors as fallback. rhs and z share the
            // staging buffer: the solve reads rhs fully before writing z.
            const int max_lanes = akm_cuda_max_lanes();
            std::vector<double> pack_fallback;
            std::vector<int> its;
            for (int c0 = 0; c0 < nc; c0 += max_lanes) {
                const int nb = std::min(max_lanes, nc - c0);
                double* pack = akm_cuda_pack_buffer(cuda_ctx, nb);
                if (pack == nullptr) {
                    pack_fallback.resize(static_cast<std::size_t>(J) * nb);
                    pack = pack_fallback.data();
                }
                its.assign(static_cast<std::size_t>(nb), -1);
                for (int k = 0; k < nb; ++k) {
                    std::memcpy(pack + static_cast<std::size_t>(k) * J,
                                rhs[static_cast<std::size_t>(c0 + k)].data(),
                                sizeof(double) * static_cast<std::size_t>(J));
                }
                const int rc = akm_cuda_solve_S_multi(cuda_ctx, pack, pack, nb,
                                                      cg_tol, cg_max_iter,
                                                      its.data());
                if (rc != 0) {
                    // device error: fall back to per-lane solves
                    for (int k = 0; k < nb; ++k) {
                        Eigen::VectorXd& r = rhs[static_cast<std::size_t>(c0 + k)];
                        Eigen::VectorXd& z = z_full[static_cast<std::size_t>(c0 + k)];
                        const int it = akm_cuda_solve_S(cuda_ctx, r.data(), z.data(),
                                                        cg_tol, cg_max_iter);
                        if (it >= 0) {
                            const_cast<TwoWaySolver*>(this)->cuda_iters += it;
                            success[static_cast<std::size_t>(c0 + k)] = 1;
                        } else {
                            z.setZero();
                        }
                    }
                    continue;
                }
                for (int k = 0; k < nb; ++k) {
                    Eigen::VectorXd& z = z_full[static_cast<std::size_t>(c0 + k)];
                    if (its[static_cast<std::size_t>(k)] >= 0) {
                        std::memcpy(z.data(),
                                    pack + static_cast<std::size_t>(k) * J,
                                    sizeof(double) * static_cast<std::size_t>(J));
                        const_cast<TwoWaySolver*>(this)->cuda_iters +=
                            its[static_cast<std::size_t>(k)];
                        success[static_cast<std::size_t>(c0 + k)] = 1;
                    } else {
                        z.setZero();
                    }
                }
            }
            return;
        }
#endif
        if (direct) {
            // Independent cached-LDLT backsolves into disjoint outputs: lane
            // order is irrelevant and each solve is deterministic, so the
            // parallel loop is bit-identical to the sequential one (perf
            // audit 09jul2026 — the direct multi-RHS branch was serial).
            // Enter this region only when there are at least two useful
            // lanes, but retain the stable solver-team cardinality used by
            // the neighbouring regions. This prevents repeated pool
            // teardown/recreation without changing per-lane arithmetic.
#ifdef _OPENMP
            const int bs_team = std::min(nc, team);
#pragma omp parallel for schedule(static) \
    if (parallel && nc > 1 && bs_team > 1) num_threads(team)
#endif
            for (int c = 0; c < nc; ++c) {
                Eigen::VectorXd z = ldlt.solve(rhs[static_cast<std::size_t>(c)].head(Jr).eval());
                z_full[static_cast<std::size_t>(c)].setZero();
                z_full[static_cast<std::size_t>(c)].head(Jr) = z;
                success[static_cast<std::size_t>(c)] = 1;
            }
            return;
        }

        struct Lane {
            Eigen::VectorXd x, r, z, p, Ap;
            double rz = 0.0, tol2 = 0.0;
            int it = 0;
            bool active = false, ok = false;
        };
        std::vector<Lane> lane(static_cast<std::size_t>(nc));
        for (int c = 0; c < nc; ++c) {
            Lane& L = lane[static_cast<std::size_t>(c)];
            L.x = Eigen::VectorXd::Zero(J);
            L.r = rhs[static_cast<std::size_t>(c)];
            L.r[Jr] = 0.0;
            const double rhs_norm2 = L.r.squaredNorm();
            z_full[static_cast<std::size_t>(c)].setZero();
            if (rhs_norm2 == 0.0) {
                success[static_cast<std::size_t>(c)] = 1;
                continue;
            }
            L.z = inv_diagS.cwiseProduct(L.r);
            L.p = L.z;
            L.Ap.resize(J);
            L.rz = L.r.dot(L.z);
            L.tol2 = cg_tol * cg_tol * rhs_norm2;
            L.active = true;
        }

        std::vector<double> packP, packT;
        std::vector<const Eigen::VectorXd*> pcols;
        std::vector<Eigen::VectorXd*> apcols;
        std::vector<int> idx;
        for (;;) {
            pcols.clear();
            apcols.clear();
            idx.clear();
            for (int c = 0; c < nc; ++c) {
                Lane& L = lane[static_cast<std::size_t>(c)];
                if (L.active && L.it < cg_max_iter) {
                    pcols.push_back(&L.p);
                    apcols.push_back(&L.Ap);
                    idx.push_back(c);
                } else if (L.active) {
                    // iteration budget exhausted without convergence
                    L.active = false;
                }
            }
            if (idx.empty()) {
                break;
            }
            apply_S_multi(pcols, apcols, packP, packT, parallel);
            for (std::size_t q = 0; q < idx.size(); ++q) {
                Lane& L = lane[static_cast<std::size_t>(idx[q])];
                const double pAp = L.p.dot(L.Ap);
                if (!(pAp > 0.0) || !guarded_finite(pAp)) {
                    L.active = false;
                    continue;
                }
                const double a = L.rz / pAp;
                L.x += a * L.p;
                L.r -= a * L.Ap;
                if (L.r.squaredNorm() <= L.tol2) {
                    ++L.it;
                    L.ok = true;
                    L.active = false;
                    continue;
                }
                L.z = inv_diagS.cwiseProduct(L.r);
                const double rz_new = L.r.dot(L.z);
                L.p = L.z + (rz_new / L.rz) * L.p;
                L.rz = rz_new;
                ++L.it;
            }
        }
        for (int c = 0; c < nc; ++c) {
            Lane& L = lane[static_cast<std::size_t>(c)];
            if (success[static_cast<std::size_t>(c)]) {
                continue;  // zero-rhs fast path already succeeded
            }
            iters += L.it;
            if (!L.ok && L.r.size() > 0 && L.r.squaredNorm() > L.tol2) {
                continue;  // failed: z stays zero, success stays 0
            }
            L.x[Jr] = 0.0;
            z_full[static_cast<std::size_t>(c)] = L.x;
            success[static_cast<std::size_t>(c)] = 1;
        }
    }

    // Batched solve_K: tw/tf may be nullptr to mean a zero vector. Per
    // column the sequence matches solve_K exactly.
    void solve_K_multi(const std::vector<const Eigen::VectorXd*>& tw,
                       const std::vector<const Eigen::VectorXd*>& tf,
                       std::vector<Eigen::VectorXd>& zw,
                       std::vector<Eigen::VectorXd>& zf,
                       std::vector<char>& success, long long& iters,
                       bool parallel) const {
        const int nc = static_cast<int>(tw.size());
        std::vector<Eigen::VectorXd> rhs(static_cast<std::size_t>(nc));
        {
            // Fused B' over the nc worker-space columns. Write tw/Dw
            // straight into the tile instead of creating and then copying
            // one N-vector per RHS (about 960 MB at 5M workers, 24 lanes).
            // Each quotient is still rounded once before B' consumes it;
            // nullptr lanes remain exact zero lanes.
            std::vector<double> packS(static_cast<std::size_t>(N) * kMrhsTile, 0.0);
            std::vector<double> packY(static_cast<std::size_t>(J) * kMrhsTile);
            for (int c0 = 0; c0 < nc; c0 += kMrhsTile) {
                const int nb = std::min(static_cast<int>(kMrhsTile), nc - c0);
                {
                    const double* srcp[kMrhsTile] = {nullptr};
                    for (int k = 0; k < nb; ++k) {
                        const Eigen::VectorXd* src =
                            tw[static_cast<std::size_t>(c0 + k)];
                        srcp[k] = src != nullptr ? src->data() : nullptr;
                    }
                    const std::int64_t block_rows = batched_block_rows(N);
                    const std::int64_t nblkw =
                        batched_block_count(N, block_rows);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (use_row_parallelism(parallel, N)) num_threads(team)
#endif
                    for (std::int64_t blk = 0; blk < nblkw; ++blk) {
                        const std::int64_t w_begin = blk * block_rows;
                        const std::int64_t w_end =
                            std::min<std::int64_t>(w_begin + block_rows, N);
                        for (std::int64_t w = w_begin; w < w_end; ++w) {
                            double* dst = packS.data() +
                                          static_cast<std::size_t>(w) * kMrhsTile;
                            for (int k = 0; k < nb; ++k) {
                                dst[k] = srcp[k] != nullptr
                                             ? srcp[k][w] / Dw[w]
                                             : 0.0;
                            }
                        }
                    }
                }
                mult_Bt_multi(packS.data(), packY.data(), parallel);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (nb > 1 && use_row_parallelism(parallel, J)) num_threads(team)
#endif
                for (int k = 0; k < nb; ++k) {
                    Eigen::VectorXd& r = rhs[static_cast<std::size_t>(c0 + k)];
                    r.resize(J);
                    for (std::int64_t j = 0; j < J; ++j) {
                        r[j] = packY[static_cast<std::size_t>(j) * kMrhsTile +
                                     static_cast<std::size_t>(k)];
                    }
                    if (tf[static_cast<std::size_t>(c0 + k)] != nullptr) {
                        r = *tf[static_cast<std::size_t>(c0 + k)] - r;
                    } else {
                        r = -r;
                    }
                }
                if (c0 + kMrhsTile < nc) {
                    const std::int64_t block_rows = batched_block_rows(N);
                    const std::int64_t nblkw =
                        batched_block_count(N, block_rows);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (use_row_parallelism(parallel, N)) num_threads(team)
#endif
                    for (std::int64_t blk = 0; blk < nblkw; ++blk) {
                        const std::int64_t w_begin = blk * block_rows;
                        const std::int64_t w_end =
                            std::min<std::int64_t>(w_begin + block_rows, N);
                        for (std::int64_t w = w_begin; w < w_end; ++w) {
                            double* dst = packS.data() +
                                          static_cast<std::size_t>(w) * kMrhsTile;
                            for (int k = 0; k < nb; ++k) {
                                dst[k] = 0.0;
                            }
                        }
                    }
                }
            }
        }
        solve_S_multi(rhs, zf, success, iters, parallel);
        {
            std::vector<double> packZ(static_cast<std::size_t>(J) * kMrhsTile, 0.0);
            std::vector<double> packT(static_cast<std::size_t>(N) * kMrhsTile);
            for (int c0 = 0; c0 < nc; c0 += kMrhsTile) {
                const int nb = std::min(static_cast<int>(kMrhsTile), nc - c0);
                {
                    const double* srcp[kMrhsTile] = {nullptr};
                    for (int k = 0; k < nb; ++k) {
                        srcp[k] = zf[static_cast<std::size_t>(c0 + k)].data();
                    }
                    const std::int64_t block_rows = batched_block_rows(J);
                    const std::int64_t nblkj =
                        batched_block_count(J, block_rows);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (use_row_parallelism(parallel, J)) num_threads(team)
#endif
                    for (std::int64_t blk = 0; blk < nblkj; ++blk) {
                        const std::int64_t j_begin = blk * block_rows;
                        const std::int64_t j_end =
                            std::min<std::int64_t>(j_begin + block_rows, J);
                        for (std::int64_t j = j_begin; j < j_end; ++j) {
                            double* dst = packZ.data() +
                                          static_cast<std::size_t>(j) * kMrhsTile;
                            for (int k = 0; k < nb; ++k) {
                                dst[k] = srcp[k][j];
                            }
                        }
                    }
                }
                mult_B_multi(packZ.data(), packT.data(), parallel);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (nb > 1 && use_row_parallelism(parallel, N)) num_threads(team)
#endif
                for (int k = 0; k < nb; ++k) {
                    Eigen::VectorXd& w = zw[static_cast<std::size_t>(c0 + k)];
                    w.resize(N);
                    for (std::int64_t i = 0; i < N; ++i) {
                        w[i] = packT[static_cast<std::size_t>(i) * kMrhsTile +
                                     static_cast<std::size_t>(k)];
                    }
                    if (tw[static_cast<std::size_t>(c0 + k)] != nullptr) {
                        w = (*tw[static_cast<std::size_t>(c0 + k)] - w).cwiseQuotient(Dw);
                    } else {
                        w = (-w).cwiseQuotient(Dw);
                    }
                }
                if (c0 + kMrhsTile < nc) {
                    const std::int64_t block_rows = batched_block_rows(J);
                    const std::int64_t nblkj =
                        batched_block_count(J, block_rows);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (use_row_parallelism(parallel, J)) num_threads(team)
#endif
                    for (std::int64_t blk = 0; blk < nblkj; ++blk) {
                        const std::int64_t j_begin = blk * block_rows;
                        const std::int64_t j_end =
                            std::min<std::int64_t>(j_begin + block_rows, J);
                        for (std::int64_t j = j_begin; j < j_end; ++j) {
                            double* dst = packZ.data() +
                                          static_cast<std::size_t>(j) * kMrhsTile;
                            for (int k = 0; k < nb; ++k) {
                                dst[k] = 0.0;
                            }
                        }
                    }
                }
            }
        }
    }
};

}  // namespace


// The batched SE/CI code paths below are outlined into noinline lambdas:
// they add a lot of code to an already-huge translation unit, and letting
// the optimizer inline them into the enclosing (fast-math) function bodies
// was observed to flip unrelated inlining/vectorization decisions and shift
// untouched loops (e.g. the sigma_i products) by one ulp between builds.
// Outlining keeps the legacy code's codegen byte-stable while the new
// blocks compile as separate functions.
#if defined(_MSC_VER)
#define XHDFE_AKM_OUTLINE
#else
#define XHDFE_AKM_OUTLINE __attribute__((noinline))
#endif

// Association-pinned scalar island: -fassociative-math lets the
// reassociation pass pick the evaluation order of a*b*(c/d), and its choice
// was observed to flip with translation-unit growth (2.14.x binaries
// realize ((a*b))*(c/d); the grown unit flips to (a*(c/d))*b, shifting
// sigma_i by one ulp between builds). This forces the shipped binaries'
// order contractually: GCC re-enables strict association per-function,
// clang gets optnone (value-safe), MSVC never reassociates parenthesized
// expressions under /fp:precise.
#if defined(_MSC_VER)
#define XHDFE_AKM_STRICT_FN
#elif defined(__clang__)
#define XHDFE_AKM_STRICT_FN __attribute__((noinline, optnone))
#else
#define XHDFE_AKM_STRICT_FN \
    __attribute__((noinline, optimize("-fno-associative-math")))
#endif

namespace {

// Mover-row sigma product in the association the shipped binaries realize
// (see XHDFE_AKM_STRICT_FN above).
XHDFE_AKM_STRICT_FN
double sigma_row_product(double yc, double corr_r, double eta_r, double m) {
    return yc * corr_r * (eta_r / m);
}

// SE/CI-phase batching block size (mirrors XHDFE_AKM_JLA_BLOCK): the
// component-SE simulations, the Hutchinson trace draws, the pencil subspace
// lanes, the A_b/xi solve pair and the lincom columns are routed in blocks
// through the batched multi-RHS solver. Per lane every scalar and vector
// operation keeps its exact sequential sequence (ascending sim/draw/column
// index), so results are identical for ANY block size >= 1 and ANY thread
// count — the same guarantee (and the same ~last-ulp difference vs the
// legacy single-RHS kernels) as the 2.14.0 JLA batching.
// XHDFE_AKM_SE_BLOCK=0 keeps every sequential single-RHS loop verbatim.
int akm_se_block_env() {
    int blk = 8;
    if (const char* sbe = detail::runtime_value("XHDFE_AKM_SE_BLOCK")) {
        const int v = std::atoi(sbe);
        if (v >= 0 && v <= 64) {
            blk = v;
        }
    }
    return blk;
}

// Deterministic standard normal via Box-Muller on SplitMix64 uniforms.
inline double normal_from_stream(std::uint64_t& state) {
    state = splitmix64(state);
    const double u1 = (static_cast<double>(state >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    state = splitmix64(state);
    const double u2 = (static_cast<double>(state >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586476925286766559 * u2);
}

// group_equally (Altman-Bland percentile groups), replicated from the
// LeaveOutTwoWay helper: quantile cut points p_i at k_i*(N+1)/100 with
// linear interpolation, then sequential strict-below binning.
std::vector<int> group_equally(const std::vector<double>& x, int n_groups,
                               bool explicit_thread_request = false) {
    const std::size_t N = x.size();
    std::vector<double> s(x);
    std::sort(s.begin(), s.end());
    const int ng = n_groups;
    std::vector<double> cuts(static_cast<std::size_t>(ng - 1));
    for (int i = 1; i < ng; ++i) {
        const double k = 100.0 * i / ng;
        const double q = k * (static_cast<double>(N) + 1.0) / 100.0;
        long long w = static_cast<long long>(std::floor(q));
        const double f = q - static_cast<double>(w);
        if (w < 1) { w = 1; }
        if (w >= static_cast<long long>(N)) { w = static_cast<long long>(N) - 1; }
        cuts[static_cast<std::size_t>(i - 1)] =
            (1.0 - f) * s[static_cast<std::size_t>(w - 1)] +
            f * s[static_cast<std::size_t>(w)];
    }
    std::vector<int> g(N, ng);
    // The cuts are non-decreasing (interpolated quantiles of the sorted
    // sample) and the legacy O(ng*N) scan assigned row k the FIRST cut
    // strictly above x[k] (later passes could not reassign a binned row).
    // That is exactly std::upper_bound: bit-identical integer bins at
    // O(N log ng) instead of ~1e10 serial scalar ops on a 10M-row panel
    // (perf audit 09jul2026), parallel over rows (independent lookups), and
    // it removes the fast-math-hazardous infinity sentinel of the old loop.
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (explicit_thread_request || N >= 16384)
#endif
    for (std::int64_t k = 0; k < static_cast<std::int64_t>(N); ++k) {
        const std::size_t idx = static_cast<std::size_t>(
            std::upper_bound(cuts.begin(), cuts.end(),
                             x[static_cast<std::size_t>(k)]) -
            cuts.begin());
        if (idx < cuts.size()) {
            g[static_cast<std::size_t>(k)] = static_cast<int>(idx) + 1;
        }
    }
    return g;
}

}  // namespace


namespace {

// Andrews-Mikusheva q=1 confidence interval (AM_CI.m, literal port):
// nearest-grid critical value from the embedded tabulation, real roots of
// the quartic via the companion matrix, then the min/max bound envelope.
void am_confidence_interval(double NT, double lambda_1_raw, double gamma_sq,
                            double cov11, double cov12, double cov22,
                            double b_1, double theta_2,
                            double& LB, double& UB, double& C_out) {
    const double lambda_1 = lambda_1_raw / NT;
    const double gamma = std::sqrt(std::max(gamma_sq, 0.0));
    const double sigma_sq = cov11;
    const double tau_sq = cov22;
    const double rho = cov12 / (std::sqrt(sigma_sq) * std::sqrt(tau_sq));
    const double one_m_rho2 = std::max(1.0 - rho * rho, 1e-14);
    const double C = 2.0 * std::abs(gamma) / std::sqrt(one_m_rho2);
    C_out = C;
    double z_crit = kAmTabulation[kAmTabulationSize - 1][1];
    double best = 1e300;
    for (int i = 0; i < kAmTabulationSize; ++i) {
        const double d = std::abs(C - kAmTabulation[i][0]);
        if (d < best) {
            best = d;
            z_crit = kAmTabulation[i][1];
        }
    }
    const double sq_s = std::sqrt(sigma_sq);
    const double p1 = 4.0 * gamma_sq / sigma_sq;
    const double p2 = 4.0 * gamma * rho / sq_s - 8.0 * b_1 * gamma_sq / sigma_sq;
    const double p3 = 1.0 - 4.0 * gamma_sq * z_crit * z_crit +
                      4.0 * gamma_sq * b_1 * b_1 / sigma_sq -
                      8.0 * b_1 * rho * gamma / sq_s;
    const double p4 = 4.0 * b_1 * b_1 * gamma * rho / sq_s - 2.0 * b_1 -
                      4.0 * gamma * z_crit * z_crit * rho * sq_s;
    const double p5 = b_1 * b_1 - rho * rho * sigma_sq * z_crit * z_crit;
    // real roots of p1 x^4 + p2 x^3 + p3 x^2 + p4 x + p5
    std::vector<double> roots;
    if (std::abs(p1) > 1e-300) {
        Eigen::Matrix4d comp = Eigen::Matrix4d::Zero();
        comp(0, 3) = -p5 / p1;
        comp(1, 3) = -p4 / p1;
        comp(2, 3) = -p3 / p1;
        comp(3, 3) = -p2 / p1;
        comp(1, 0) = comp(2, 1) = comp(3, 2) = 1.0;
        Eigen::EigenSolver<Eigen::Matrix4d> es(comp);
        for (int i = 0; i < 4; ++i) {
            const std::complex<double> r = es.eigenvalues()[i];
            if (std::abs(r.imag()) <= 1e-8 * (1.0 + std::abs(r.real()))) {
                roots.push_back(r.real());
            }
        }
    }
    // finite sentinels: the module is compiled with -ffast-math, where
    // NaN self-comparisons are folded away
    LB = 1e300;
    UB = -1e300;
    for (double b : roots) {
        const double den = std::sqrt(
            one_m_rho2 + std::pow(2.0 * gamma * b / sq_s + rho, 2.0));
        const double base = lambda_1 * b * b + theta_2 -
                            rho * std::sqrt(tau_sq / sigma_sq) * (b_1 - b);
        const double lo = base - z_crit * std::sqrt(tau_sq) * one_m_rho2 / den;
        const double hi = base + z_crit * std::sqrt(tau_sq) * one_m_rho2 / den;
        if (lo < LB) LB = lo;
        if (hi > UB) UB = hi;
    }
    if (roots.empty()) {
        LB = std::numeric_limits<double>::quiet_NaN();
        UB = std::numeric_limits<double>::quiet_NaN();
    }
}

}  // namespace

namespace {

#ifdef _OPENMP
// Keep the calling task's OpenMP ICVs exception-safe. Do not use Eigen's
// process-global thread setter here: it is not safe under concurrent fits.
struct ScopedThreadState {
    int previous_omp = 1;
    int previous_dynamic = 0;
    detail::ScopedDeterministicParallelCapacity deterministic_capacity;
    ScopedThreadState(int requested, int runtime_capacity = 0)
        : previous_omp(omp_get_max_threads()),
          previous_dynamic(omp_get_dynamic()),
          deterministic_capacity(runtime_capacity) {
        if (requested > 0) {
            omp_set_dynamic(0);
            omp_set_num_threads(requested);
        }
    }
    ~ScopedThreadState() {
        omp_set_num_threads(previous_omp);
        omp_set_dynamic(previous_dynamic);
    }
};
#endif

std::vector<long long> validate_fweights(const Eigen::VectorXd& fwv,
                                         Eigen::Index n) {
    if (fwv.size() != n) {
        throw std::runtime_error("fweights must have the same length as y");
    }
    // `double(INT64_MAX)` rounds to 2^63, whose conversion to int64_t is
    // outside the representable range.  The largest exactly representable
    // double below that boundary is therefore the safe per-row ceiling.
    // Use the shared bit-level predicate: package builds intentionally use
    // aggressive FP flags.
    constexpr double kMaxSafeInt64AsDouble =
        9223372036854774784.0;
    std::vector<long long> out(static_cast<std::size_t>(n));
    std::int64_t total = 0;
    for (Eigen::Index i = 0; i < n; ++i) {
        const double v = fwv[i];
        if (!hdfe::detail::ieee_finite(v) || !(v > 0.0) ||
            v > kMaxSafeInt64AsDouble ||
            std::floor(v) != v) {
            throw std::runtime_error(
                "fweights must be positive integers representable as int64");
        }
        const std::int64_t w = static_cast<std::int64_t>(v);
        if (w <= 0 ||
            w > std::numeric_limits<std::int64_t>::max() - total) {
            throw std::runtime_error(
                "total fweight exceeds the supported int64 range");
        }
        total += w;
        out[static_cast<std::size_t>(i)] = w;
    }
    return out;
}

}  // namespace

LeaveOutSetResult leave_out_connected_set(const Eigen::VectorXi& worker_ids,
                                          const Eigen::VectorXi& firm_ids,
                                          const Eigen::VectorXd* fweights,
                                          const LeaveOutSetOptions& options) {
    if (worker_ids.size() != firm_ids.size()) {
        throw std::runtime_error(
            "worker and firm vectors must have the same length");
    }
    require_nonnegative_ids(worker_ids, "worker IDs");
    require_nonnegative_ids(firm_ids, "firm IDs");
    const SpecializedThreadResolution thread_resolution =
        resolve_specialized_threads(options.num_threads);
#ifdef _OPENMP
    ScopedThreadState thread_state(
        thread_resolution.effective, thread_resolution.capacity);
#endif
    detail::ParallelWorkObserver parallel_observer;
    parallel_observer.reset();
    AkmProgress progress;
    progress.init(options);
    progress.say("building the leave-out connected set (%lld input rows)...",
                 static_cast<long long>(worker_ids.size()));
    LeaveOutSetResult out;
    if (fweights != nullptr) {
        const std::vector<long long> fw =
            validate_fweights(*fweights, worker_ids.size());
        out = build_leave_out_sample(worker_ids, firm_ids, true, &fw,
                                     options.use_gpu, &progress,
                                     &parallel_observer,
                                     options.num_threads > 0
                                         ? thread_resolution.effective
                                         : 0)
                  .set;
    } else {
        out = build_leave_out_sample(worker_ids, firm_ids, true, nullptr,
                                     options.use_gpu, &progress,
                                     &parallel_observer,
                                     options.num_threads > 0
                                         ? thread_resolution.effective
                                         : 0)
                  .set;
    }
    out.threads_requested = thread_resolution.requested;
    out.threads_effective = thread_resolution.effective;
    out.threads_used = parallel_observer.max_team_size();
    out.parallel_workers_active = parallel_observer.active_workers();
    out.thread_capacity = thread_resolution.capacity;
    out.openmp_enabled = thread_resolution.openmp_enabled;
    out.thread_limit_code = thread_resolution.limit_code;
    out.thread_limit_reason = thread_resolution.limit_reason;
    return out;
}

AkmKssResult akm_kss_decompose(const Eigen::VectorXd& y,
                               const Eigen::VectorXi& worker_ids,
                               const Eigen::VectorXi& firm_ids,
                               const Eigen::MatrixXd* X,
                               const AkmOptions& options,
                               const Eigen::MatrixXd* Z,
                               const Eigen::VectorXd* fweights) {
    if (y.size() != worker_ids.size() || y.size() != firm_ids.size()) {
        throw std::runtime_error("y, worker and firm vectors must have the same length");
    }
    require_finite_vector(y, "y");
    require_nonnegative_ids(worker_ids, "worker IDs");
    require_nonnegative_ids(firm_ids, "firm IDs");
    if (X != nullptr && X->rows() != y.size()) {
        throw std::runtime_error("X must have the same number of rows as y");
    }
    if (X != nullptr) {
        require_finite_matrix(*X, "X");
    }
    if (Z != nullptr && Z->rows() != y.size()) {
        throw std::runtime_error("Z must have the same number of rows as y");
    }
    if (Z != nullptr) {
        require_finite_matrix(*Z, "Z");
    }
    if (options.jla_draws < 1) {
        throw std::runtime_error("jla_draws must be >= 1");
    }
    const bool person_year_centering =
        options.sigma_centering == SigmaCentering::PersonYear;
    const bool projection_inference = person_year_centering &&
        (options.compute_se || options.eigen_diagnostics);
    if (options.compute_se && !person_year_centering) {
        if (options.se_nsim < 2) {
            throw std::runtime_error("se_nsim must be >= 2 for simulated component SEs");
        }
        if (options.eigen_diagnostics && options.eig_trace_nsim < 1) {
            throw std::runtime_error("eig_trace_nsim must be >= 1 for eigen diagnostics");
        }
    }
    if (person_year_centering &&
        (options.se_sigma_lowess || (Z != nullptr && Z->cols() > 0))) {
        throw std::runtime_error(
            "person_year centring does not support sigma lowess or Z/lincom; "
            "use leaveouttwoway for those legacy procedures");
    }

    const SpecializedThreadResolution thread_resolution =
        resolve_specialized_threads(options.num_threads);
#ifdef _OPENMP
    ScopedThreadState thread_state(
        thread_resolution.effective, thread_resolution.capacity);
#endif
    detail::ParallelWorkObserver sample_observer;
    detail::ParallelWorkObserver solver_observer;
    sample_observer.reset();
    solver_observer.reset();

    std::vector<long long> fw_rows;
    const bool has_fw = fweights != nullptr;
    if (has_fw) {
        fw_rows = validate_fweights(*fweights, y.size());
        if (options.leave_out_level != LeaveOutLevel::Match) {
            throw std::runtime_error(
                "fweights require leave_out_level=match; expand the data for "
                "observation-level leave-out (identical results)");
        }
        if (options.compute_se || options.eigen_diagnostics) {
            throw std::runtime_error(
                "fweights with compute_se/eigen_diagnostics are not supported "
                "yet; expand the data (identical results by construction)");
        }
        if (Z != nullptr) {
            throw std::runtime_error(
                "fweights with Z (lincom) are not supported yet; expand the "
                "data (identical results by construction)");
        }
    }

    AkmKssResult res;
    if (person_year_centering) {
        res.notes =
            "warning: person_year centring is a location-invariant point "
            "estimator; exact finite-sample unbiasedness under arbitrary "
            "heteroskedasticity is not guaranteed. ";
    }
    AkmPhaseProfiler prof_;
    AkmProgress vprog;
    vprog.init(options);
    res.threads_requested = thread_resolution.requested;
    res.threads_effective = thread_resolution.effective;
    res.thread_capacity = thread_resolution.capacity;
    res.openmp_enabled = thread_resolution.openmp_enabled;
    res.thread_limit_code = thread_resolution.limit_code;
    res.thread_limit_reason = thread_resolution.limit_reason;
    res.seed_used = options.seed;
    int fwl_active_workers = 0;
    long long cg_iters = 0;
    vprog.say("building the leave-out connected set (%lld input rows)...",
              static_cast<long long>(y.size()));
    vprog.say("thread contract: requested=%d, effective=%d, capacity=%d",
              res.threads_requested, res.threads_effective,
              res.thread_capacity);
    SampleBuild sb = build_leave_out_sample(worker_ids, firm_ids, options.prune,
                                            has_fw ? &fw_rows : nullptr,
                                            false, &vprog,
                                            &sample_observer,
                                            options.num_threads > 0
                                                ? thread_resolution.effective
                                                : 0);
    res.sample = std::move(sb.set);
    res.sample.threads_requested = thread_resolution.requested;
    res.sample.threads_effective = thread_resolution.effective;
    res.sample.threads_used = sample_observer.max_team_size();
    res.sample.parallel_workers_active = sample_observer.active_workers();
    res.sample.thread_capacity = thread_resolution.capacity;
    res.sample.openmp_enabled = thread_resolution.openmp_enabled;
    res.sample.thread_limit_code = thread_resolution.limit_code;
    res.sample.thread_limit_reason = thread_resolution.limit_reason;
    res.threads_used = res.sample.threads_used;
    res.parallel_workers_active = res.sample.parallel_workers_active;
#ifdef _OPENMP
    // Parallel sorting implementations may alter the calling task's OpenMP
    // ICV. Reassert the command budget before FWL and solver phase policies.
    omp_set_dynamic(0);
    omp_set_num_threads(thread_resolution.effective);
#endif
    prof_.mark("leave_out_sample");
    vprog.say("leave-out sample: %lld obs kept of %lld, %d workers (%d movers), "
              "%d firms, %lld matches (%d prune rounds)",
              res.sample.n_obs, res.sample.n_obs_input, res.sample.n_workers,
              res.sample.n_movers, res.sample.n_firms, res.sample.n_matches,
              res.sample.prune_iterations);

    const std::size_t n_kept = sb.rows.size();
    const std::size_t M = sb.m_w.size();
    const int N = sb.n_workers;
    const int J = sb.n_firms;
    if (projection_inference && (N < 2 || J < 2 || J > 128))
        throw std::runtime_error("worker projection requires at least two workers and 2 to 128 firms");
    const bool match_level = options.leave_out_level == LeaveOutLevel::Match;
    const std::size_t R = match_level ? M : n_kept;  // working rows
    double n_py_ll = 0.0;
    for (std::size_t m = 0; m < M; ++m) {
        n_py_ll += static_cast<double>(sb.m_cnt[m]);
    }
    const double n_py = n_py_ll;  // person-year count (= n_kept unweighted)
    const bool rademacher_tot_int_exact =
        n_py < 9007199254740992.0;  // strict gate avoids a rounded 2^53+1 total
    // Keep this empty in the common unweighted case. Materialising an
    // all-ones vector costs about 380 MB on a 47.5M-row panel.
    Eigen::VectorXd kw;
    if (has_fw) {
        kw.resize(static_cast<Eigen::Index>(n_kept));
        for (std::size_t k = 0; k < n_kept; ++k) {
            kw[static_cast<Eigen::Index>(k)] =
                static_cast<double>(fw_rows[static_cast<std::size_t>(sb.rows[k])]);
        }
    }

    res.n_rows = static_cast<long long>(R);
    if (n_py < 3.0 || N < 1 || J < 1) {
        const double missing = std::numeric_limits<double>::quiet_NaN();
        res.plugin = res.agsu = res.kss = {missing, missing, missing};
        res.var_y = res.sigma2_ho = res.max_pii = res.mean_pii = missing;
        res.se_var_psi = res.se_cov_alpha_psi = res.se_var_alpha = missing;
        res.theta_c_var_psi = res.theta_c_cov_alpha_psi = res.theta_c_var_alpha = missing;
        for (double* values : {res.eig_lambda1, res.eig_share1, res.eig_share2,
                res.eig_share3, res.lindeberg_max_x1bar_sq, res.gamma_sq, res.f_stat,
                res.theta_1, res.ci_lb, res.ci_ub, res.curvature, res.b_1,
                res.cov_r1_11, res.cov_r1_12, res.cov_r1_22})
            std::fill(values, values + 3, missing);
        res.gpu_requested = options.use_gpu;
        res.gpu_status_code = 6;
        res.gpu_status = "not_applicable";
        res.converged = false;
        res.notes = "leave-out sample too small for a variance decomposition. ";
        vprog.say("stopped: leave-out sample too small for a variance decomposition");
        return res;
    }

    // ---- Person-year arrays on the kept sample ----------------------------
    Eigen::VectorXd ystar(static_cast<Eigen::Index>(n_kept));
    for (std::size_t k = 0; k < n_kept; ++k) {
        ystar[static_cast<Eigen::Index>(k)] = y[sb.rows[k]];
    }
    // var_y (LeaveOutTwoWay's var_den): person-year variance before controls.
    {
        const double mean_y = has_fw ? kw.dot(ystar) / n_py : ystar.mean();
        res.var_y =
            has_fw
                ? (kw.array() * (ystar.array() - mean_y).square()).sum() /
                      (n_py - 1.0)
                : (ystar.array() - mean_y).square().sum() / (n_py - 1.0);
    }

    Eigen::MatrixXd projection_control_bread;
    std::vector<int> projection_control_columns;
    // FWL: partial controls out at the person-year level via the absorber.
    if (X != nullptr && X->cols() > 0) {
        Eigen::MatrixXd Xk(static_cast<Eigen::Index>(n_kept), X->cols());
        for (std::size_t k = 0; k < n_kept; ++k) {
            Xk.row(static_cast<Eigen::Index>(k)) = X->row(sb.rows[k]);
        }
        std::vector<Eigen::VectorXi> fes(2);
        fes[0].resize(static_cast<Eigen::Index>(n_kept));
        fes[1].resize(static_cast<Eigen::Index>(n_kept));
        for (std::size_t k = 0; k < n_kept; ++k) {
            fes[0][static_cast<Eigen::Index>(k)] = sb.row_w[k];
            fes[1][static_cast<Eigen::Index>(k)] = sb.row_f[k];
        }
        HdfeOptions ho;
        ho.se_type = StandardErrorType::Homoskedastic;
        ho.fit_intercept = false;
        ho.drop_singletons = false;
        ho.tol = options.fwl_tol;
        ho.max_iter = options.fwl_max_iter;
        ho.num_threads = options.num_threads;
        // Controls() is a correctness boundary for every downstream AKM/KSS
        // quantity.  Force the robust matrix-free CPU reference solver and
        // require the independent residual certificate: on ill-conditioned
        // worker-firm graphs the MAP update-norm trigger can stagnate while
        // leaving economically material FE moments.  MLSMR solves the same
        // within-projection problem without relaxing fwl_tol, and explicit
        // thread requests are propagated unchanged to its operators.
        ho.absorption_method = AbsorptionMethod::Mlsmr;
        ho.tolerance_mode = ToleranceMode::StrictResidual;
        // The nested FWL solve must be invariant to the outcome's units.
        // The mode supplies the Krylov target and the relative certificate.
        ho.strict_cpu_absolute_check = false;
        // Only the coefficients and the convergence, certificate and omission
        // flags of this fit are used below; xhdfeakm reports no control SE, t,
        // p-value or CI.  Do not evaluate Student-t quantiles that no output
        // carries (issue #18: on Windows hosts their inverse refused exact
        // decompositions).  Convergence and precision checks are unchanged.
        ho.inference_quantiles = false;
        vprog.say("partialling out %d control(s) (FWL absorber)...",
                  static_cast<int>(Xk.cols()));
        auto fit_fwl = [&](v11::HdfeRegressorV11& target) {
            // AKM control residualization is a correctness boundary.  The
            // generic CUDA absorber can pass its update-norm trigger while
            // failing forward-parity on ill-conditioned worker-firm graphs.
            // Keep this nested FWL phase on the canonical CPU backend until a
            // separate forward-accuracy gate exists; the two-way AKM solver
            // remains independently eligible for CUDA below.
            detail::ScopedGpuBackendOverride cpu_fwl(
                detail::GpuBackend::Cpu);
#ifdef _OPENMP
            // The nested fit may cap its own work to fewer threads. Restore
            // the caller's OpenMP/Eigen/dynamic state before building the KSS
            // solver, including on exceptions.
            ScopedThreadState restore_after_fwl(0);
            target.fit(ystar, Xk, fes, has_fw ? &kw : nullptr);
#else
            target.fit(ystar, Xk, fes, has_fw ? &kw : nullptr);
#endif
        };
        auto observe_fwl_threads = [&](const v11::HdfeRegressorV11& target) {
            res.fwl_threads_effective =
                std::max(res.fwl_threads_effective,
                         target.threads_effective());
            res.fwl_threads_used =
                std::max(res.fwl_threads_used, target.threads_used());
            fwl_active_workers =
                std::max(fwl_active_workers,
                         target.parallel_workers_active());
            res.fwl_parallel_workers_active = fwl_active_workers;
        };

        v11::HdfeRegressorV11 reg(ho);
        fit_fwl(reg);
        observe_fwl_threads(reg);
        if (reg.gpu_attempted() || reg.gpu_used()) {
            throw std::runtime_error(
                "internal AKM error: CPU-reference FWL unexpectedly entered "
                "the GPU backend");
        }
        res.fwl_gpu_attempted = false;
        res.fwl_gpu_used = false;
        res.fwl_gpu_fallback = false;
        res.fwl_gpu_status_code = 8;
        res.fwl_gpu_status = "cpu_reference";
        res.fwl_iterations = reg.results().num_iterations;
        res.fwl_abs_residual_rel = reg.results().abs_residual_rel;
        res.fwl_precision_certified =
            reg.results().precision_certified;
        if (!reg.results().converged ||
            !reg.results().precision_certified) {
            throw std::runtime_error(
                "AKM control partialling (FWL) failed the independent "
                "precision certificate; no decomposition was produced");
        }
        if (options.use_gpu) {
            res.notes +=
                "control partialling (FWL) used the certified CPU reference "
                "path; two-way solver GPU use is reported separately. ";
        }
        {
            std::string omitted;
            const auto& reason = reg.results().omitted_reason;
            for (int c = 0; c < static_cast<int>(Xk.cols()); ++c) {
                if (c < static_cast<int>(reason.size()) &&
                    reason[static_cast<std::size_t>(c)] != 0) {
                    if (!omitted.empty()) omitted += ",";
                    omitted += std::to_string(c + 1);
                }
            }
            if (!omitted.empty()) {
                res.notes += "warning: control column(s) " + omitted +
                             " omitted after FWL because of collinearity; "
                             "their reported coefficients are zero. ";
            }
        }
        res.beta = reg.results().coefficients;
        if (projection_inference) {
            const auto& fitted = reg.results();
            for (int c = 0; c < static_cast<int>(Xk.cols()); ++c) {
                if (c >= static_cast<int>(fitted.omitted_reason.size()) ||
                    fitted.omitted_reason[static_cast<std::size_t>(c)] == 0)
                    projection_control_columns.push_back(c);
            }
            // Homoskedastic covariance and sigma2 carry the same df factor.
            // Their quotient is the unscaled within-control bread. Require
            // normal positive diagonals and scale: subnormal/zero cases use
            // a design-only residualised-Gram fallback in the optional module.
            const double normal_min = std::numeric_limits<double>::min();
            bool reusable = hdfe::detail::ieee_finite(fitted.sigma2) &&
                            fitted.sigma2 >= normal_min;
            for (int c : projection_control_columns) {
                const double diagonal = fitted.covariance(c,c);
                reusable = reusable && hdfe::detail::ieee_finite(diagonal) &&
                           diagonal >= normal_min;
            }
            if (reusable) {
                const int p = static_cast<int>(projection_control_columns.size());
                projection_control_bread.resize(p,p);
                for (int j = 0; j < p; ++j) for (int k = 0; k < p; ++k) {
                    const double entry = fitted.covariance(
                        projection_control_columns[j],projection_control_columns[k]) / fitted.sigma2;
                    projection_control_bread(j,k) = entry;
                    reusable = reusable && hdfe::detail::ieee_finite(entry);
                }
                if (!reusable) projection_control_bread.resize(0,0);
            }
        }
        ystar.noalias() -= Xk * res.beta;
        prof_.mark("fwl_controls");
        vprog.say("controls partialled out (%d FWL thread%s)",
                  res.fwl_threads_used,
                  res.fwl_threads_used == 1 ? "" : "s");
    }

    // ---- Working rows ------------------------------------------------------
    Eigen::VectorXd m_ysum = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(M));
    for (std::size_t k = 0; k < n_kept; ++k) {
        m_ysum[sb.row_match[k]] +=
            (has_fw ? kw[static_cast<Eigen::Index>(k)] : 1.0) *
            ystar[static_cast<Eigen::Index>(k)];
    }

    long long n_input_py = static_cast<long long>(y.size());
    if (has_fw) {
        n_input_py = 0;
        for (std::size_t i = 0; i < fw_rows.size(); ++i) n_input_py += fw_rows[i];
    }
    const bool use_exact =
        options.leverage_method == LeverageMethod::Exact ||
        (options.leverage_method == LeverageMethod::Auto &&
         n_input_py <= options.exact_max_rows);
    res.leverages_exact = use_exact;

    TwoWaySolver solver;
    solver.build(N, J, sb.m_w, sb.m_f, sb.m_cnt, options,
                 thread_resolution.effective, options.num_threads > 0,
                 res.fwl_threads_effective, res.notes);
    solver.material_observer = &solver_observer;
    if (match_level && !use_exact) solver.ensure_sqrt_c();
    res.solver_direct = solver.direct;
    res.gpu_requested = options.use_gpu;
    res.gpu_used = solver.use_cuda;
    res.gpu_status_code =
        !options.use_gpu ? 0 : (solver.use_cuda ? 1 : (J > 1 ? 2 : 6));
    res.gpu_backend = solver.use_cuda ? "cuda" : "cpu";
    res.gpu_status =
        !options.use_gpu
            ? "not_requested"
            : (solver.use_cuda ? "used"
                               : (J > 1 ? "unavailable"
                                        : "not_applicable"));
    res.solver_threads_effective = solver.team;
#ifdef _OPENMP
    // Use one explicit OpenMP phase budget, then let the outer guard restore
    // the calling task's ICVs on every exit path.
    omp_set_dynamic(0);
    omp_set_num_threads(solver.team);
#endif
    res.n_rows = static_cast<long long>(R);
    prof_.mark("solver_build");
    vprog.say("two-way solver ready: %s%s (%d firms, %lld matches, %d OpenMP thread%s)",
              solver.direct ? "direct sparse Cholesky" : "Jacobi-PCG",
              solver.use_cuda ? " on GPU (CUDA)" : "", J,
              static_cast<long long>(M), solver.team,
              solver.team == 1 ? "" : "s");

    // Point estimates: person-year OLS normal equations.
    Eigen::VectorXd alpha(N);
    Eigen::VectorXd psi(J);
    {
        Eigen::VectorXd tw = Eigen::VectorXd::Zero(N);
        Eigen::VectorXd tf = Eigen::VectorXd::Zero(J);
        for (std::size_t m = 0; m < M; ++m) {
            tw[sb.m_w[m]] += m_ysum[static_cast<Eigen::Index>(m)];
            tf[sb.m_f[m]] += m_ysum[static_cast<Eigen::Index>(m)];
        }
        Eigen::VectorXd scr_w(N);
        Eigen::VectorXd scr_f(J);
        int point_rhs_exponent = 0;
        if (person_year_centering) {
            // Preserve the legacy route. The optional estimator uses exact
            // binary scaling only outside the ordinary RHS range, avoiding
            // spurious CUDA curvature failures on representable rescalings.
            // The linear system and its relative convergence tolerance stay
            // unchanged; this is independent of the request for inference.
            const double maximum = std::max(tw.cwiseAbs().maxCoeff(),tf.cwiseAbs().maxCoeff());
            if (maximum > 0. && hdfe::detail::ieee_finite(maximum)) {
                const int exponent = std::ilogb(maximum);
                if (exponent > 256 || exponent < -256) point_rhs_exponent = exponent;
            }
            if (point_rhs_exponent != 0) {
                for (Eigen::Index i=0;i<tw.size();++i) tw[i]=std::scalbn(tw[i],-point_rhs_exponent);
                for (Eigen::Index i=0;i<tf.size();++i) tf[i]=std::scalbn(tf[i],-point_rhs_exponent);
            }
        }
        if (!solver.solve_K(tw, tf, alpha, psi, scr_w, scr_f, cg_iters, true)) {
            res.converged = false;
            res.notes += "two-way point-estimation solve did not converge. ";
        }
        if (point_rhs_exponent != 0) {
            for (Eigen::Index i=0;i<alpha.size();++i) alpha[i]=std::scalbn(alpha[i],point_rhs_exponent);
            for (Eigen::Index i=0;i<psi.size();++i) psi[i]=std::scalbn(psi[i],point_rhs_exponent);
        }
    }
    prof_.mark("point_solve");
    vprog.say("point estimates (alpha, psi) done");

    // Working-row transforms (sqrt-weight FGLS at match level).
    const std::vector<int>& row_w_of = match_level ? sb.m_w : sb.row_w;
    const std::vector<int>& row_f_of = match_level ? sb.m_f : sb.row_f;
    Eigen::VectorXd row_wgt(static_cast<Eigen::Index>(R));
    Eigen::VectorXd yt(static_cast<Eigen::Index>(R));
    Eigen::VectorXd eta(static_cast<Eigen::Index>(R));
    std::vector<std::uint8_t> row_stayer(R, 0);
    {
        std::vector<int> worker_deg(static_cast<std::size_t>(N), 0);
        for (std::size_t m = 0; m < M; ++m) {
            ++worker_deg[static_cast<std::size_t>(sb.m_w[m])];
        }
        if (match_level) {
            for (std::size_t m = 0; m < M; ++m) {
                const double c = static_cast<double>(sb.m_cnt[m]);
                const double sc = !solver.m_sqrt_c.empty()
                                      ? solver.m_sqrt_c[m]
                                      : std::sqrt(c);
                row_wgt[static_cast<Eigen::Index>(m)] = c;
                yt[static_cast<Eigen::Index>(m)] = sc * (m_ysum[static_cast<Eigen::Index>(m)] / c);
                eta[static_cast<Eigen::Index>(m)] =
                    yt[static_cast<Eigen::Index>(m)] - sc * (alpha[sb.m_w[m]] + psi[sb.m_f[m]]);
                row_stayer[m] = worker_deg[static_cast<std::size_t>(sb.m_w[m])] < 2 ? 1 : 0;
            }
        } else {
            for (std::size_t k = 0; k < n_kept; ++k) {
                row_wgt[static_cast<Eigen::Index>(k)] = 1.0;
                yt[static_cast<Eigen::Index>(k)] = ystar[static_cast<Eigen::Index>(k)];
                eta[static_cast<Eigen::Index>(k)] =
                    ystar[static_cast<Eigen::Index>(k)] - alpha[sb.row_w[k]] - psi[sb.row_f[k]];
            }
        }
    }
    const double mean_yt = yt.mean();

    // ---- Leverages (Pii) and quadratic-form weights (Bii) ------------------
    Eigen::VectorXd Pii(static_cast<Eigen::Index>(R));
    Eigen::VectorXd Mii(static_cast<Eigen::Index>(R));
    Eigen::VectorXd corr = Eigen::VectorXd::Ones(static_cast<Eigen::Index>(R));
    Eigen::VectorXd Bfe(static_cast<Eigen::Index>(R));
    Eigen::VectorXd Bpe(static_cast<Eigen::Index>(R));
    Eigen::VectorXd Bcov(static_cast<Eigen::Index>(R));

    bool solve_failed = false;
    if (use_exact) {
        vprog.say("leverages: exact path, one linear system per match "
                  "(%lld matches)...", static_cast<long long>(M));
        // One unweighted solve per match; all rows of a match share it.
        Eigen::VectorXd base_p(static_cast<Eigen::Index>(M));
        Eigen::VectorXd base_fe(static_cast<Eigen::Index>(M));
        Eigen::VectorXd base_pe(static_cast<Eigen::Index>(M));
        Eigen::VectorXd base_cov(static_cast<Eigen::Index>(M));
        long long iter_sum = 0;
        bool failed_local = false;
        {
            ObservedParallelRegion observed_exact_leverages(
                &solver_observer, M > 0, solver.team);
#ifdef _OPENMP
#pragma omp parallel reduction(+ : iter_sum) reduction(|| : failed_local)
#endif
            {
                Eigen::VectorXd tw = Eigen::VectorXd::Zero(N);
                Eigen::VectorXd tf = Eigen::VectorXd::Zero(J);
                Eigen::VectorXd zw(N), zf(J), scr_w(N), scr_f(J);
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 16)
#endif
                for (std::int64_t m = 0;
                     m < static_cast<std::int64_t>(M); ++m) {
                    observed_exact_leverages.observe_work();
                    const int w = sb.m_w[static_cast<std::size_t>(m)];
                    const int f = sb.m_f[static_cast<std::size_t>(m)];
                    tw[w] = 1.0;
                    tf[f] = 1.0;
                    if (!solver.solve_K(tw, tf, zw, zf, scr_w, scr_f,
                                        iter_sum, false)) {
                        failed_local = true;
                    }
                    tw[w] = 0.0;
                    tf[f] = 0.0;
                    base_p[m] = zw[w] + zf[f];
                    double s1 = 0.0, s2 = 0.0;
                    for (int ff = 0; ff < J; ++ff) {
                        s1 += solver.Df[ff] * zf[ff] * zf[ff];
                        s2 += solver.Df[ff] * zf[ff];
                    }
                    double s3 = 0.0, s4 = 0.0;
                    for (int ww = 0; ww < N; ++ww) {
                        s3 += solver.Dw[ww] * zw[ww] * zw[ww];
                        s4 += solver.Dw[ww] * zw[ww];
                    }
                    double cross = 0.0;
                    for (std::size_t mm = 0; mm < M; ++mm) {
                        cross += solver.m_c[mm] * zw[sb.m_w[mm]] *
                                 zf[sb.m_f[mm]];
                    }
                    base_fe[m] = s1 - s2 * s2 / n_py;
                    base_pe[m] = s3 - s4 * s4 / n_py;
                    base_cov[m] = cross - s4 * s2 / n_py;
                }
            }
        }
        cg_iters += iter_sum;
        vprog.say("exact leverages done (%lld systems solved)",
                  static_cast<long long>(M));
        solve_failed = solve_failed || failed_local;
        if (match_level) {
            for (std::size_t m = 0; m < M; ++m) {
                const double c = static_cast<double>(sb.m_cnt[m]);
                Pii[static_cast<Eigen::Index>(m)] = c * base_p[static_cast<Eigen::Index>(m)];
                Bfe[static_cast<Eigen::Index>(m)] = c * base_fe[static_cast<Eigen::Index>(m)];
                Bpe[static_cast<Eigen::Index>(m)] = c * base_pe[static_cast<Eigen::Index>(m)];
                Bcov[static_cast<Eigen::Index>(m)] = c * base_cov[static_cast<Eigen::Index>(m)];
            }
        } else {
            for (std::size_t k = 0; k < n_kept; ++k) {
                const int m = sb.row_match[k];
                Pii[static_cast<Eigen::Index>(k)] = base_p[m];
                Bfe[static_cast<Eigen::Index>(k)] = base_fe[m];
                Bpe[static_cast<Eigen::Index>(k)] = base_pe[m];
                Bcov[static_cast<Eigen::Index>(k)] = base_cov[m];
            }
        }
        Mii = Eigen::VectorXd::Ones(static_cast<Eigen::Index>(R)) - Pii;
    } else {
        // JLA path: sequential draws with inner parallelism; deterministic
        // per-(draw, unit) SplitMix64 Rademacher streams, thread-count
        // independent accumulation (per-row bins, sequential scalar passes).
        const int p = options.jla_draws;
        res.jla_draws_used = p;
        vprog.say("leverages: JLA approximation, %d draws x 3 solves"
                  "%s...", p, solver.use_cuda ? " on GPU (CUDA)" : "");
        const auto lev_t0 = std::chrono::steady_clock::now();
        Eigen::VectorXd Pacc = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(R));
        Eigen::VectorXd Psq = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(R));
        Eigen::VectorXd Macc = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(R));
        Eigen::VectorXd Msq = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(R));
        Eigen::VectorXd PM = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(R));
        Bfe.setZero();
        Bpe.setZero();
        Bcov.setZero();

        std::vector<std::int8_t> rvec(R);
        Eigen::VectorXd msum(static_cast<Eigen::Index>(M));
        Eigen::VectorXd tw(N), tf(J), zw(N), zf(J), scr_w(N), scr_f(J);
        Eigen::VectorXd zw_fe(N), zf_fe(J), zw_pe(N), zf_pe(J);
        const double pd = static_cast<double>(p);
        const double scale = 1.0 / std::sqrt(pd);
        const std::int64_t n_blocks = static_cast<std::int64_t>((R + 63) / 64);
        // Automatic mode retains the profitability gate.  A positive caller
        // request is a scheduling contract: use the resolved team whenever
        // there are independent rows, even when that is slower at small R.
        const bool par_rows = solver.explicit_threads || R >= 16384;
        (void)par_rows;

        // Draw-block batching: the p draws are processed in blocks of DB and
        // every draw's 3 solves go through the batched multi-RHS solver. Per
        // draw the Rademacher streams, scatters and accumulation order are
        // exactly the sequential sequences (draw-indexed SplitMix64 streams
        // make generation order irrelevant; per-row accumulation keeps
        // ascending-d order), and the fused kernels use fixed tile widths and
        // fixed work blocks, so results are identical for ANY block size >= 1
        // and ANY thread count. XHDFE_AKM_JLA_BLOCK=0 selects the pre-2.14
        // sequential single-RHS loop kept verbatim below (bit-reproduces
        // older builds; its per-edge instruction schedule differs from the
        // fused kernels by ~1 ulp PER SOLVE — note that at draws=1 the
        // Pii/(Pii+Mii) ratio estimator can amplify that last-ulp solver
        // difference to ~1e-10 in the components through the near-zero
        // 1-draw Mii denominator; at draws >= 2 and at the shipped default
        // of 200 the block=0-vs-batched difference is at machine epsilon.
        // The block>=1 bit-invariance guarantee is CPU-scoped: the CUDA
        // batched solver is bit-deterministic run-to-run but its CUB
        // segmented-reduce shapes vary with the lane-group size, so GPU
        // results differ across block sizes at the ~1e-14 level). The
        // direct (cached-LDLT) mode also defaults to the batched path since
        // 2.15.0: fusion gains it nothing per solve, but the batched direct
        // branch runs its independent backsolves in parallel (perf audit
        // 09jul2026 — the legacy sequential loop made small direct-path
        // panels the slowest per row; the ~1-ulp block=0-vs-batched note
        // above applies unchanged, and XHDFE_AKM_JLA_BLOCK=0 still restores
        // the pre-2.14 sequential loop bitwise). The CUDA mode batches the
        // draw solves on the device.
        int jla_block = 8;
        if (const char* jbe = detail::runtime_value("XHDFE_AKM_JLA_BLOCK")) {
            const int v = std::atoi(jbe);
            if (v >= 0 && v <= 64) {
                jla_block = v;
            }
        }
        if (jla_block >= 1) {
            const int DB = jla_block;
            std::vector<Eigen::VectorXd> tw1(static_cast<std::size_t>(DB));
            std::vector<Eigen::VectorXd> tf1(static_cast<std::size_t>(DB));
            std::vector<Eigen::VectorXd> tw2(static_cast<std::size_t>(DB));
            std::vector<Eigen::VectorXd> tf2(static_cast<std::size_t>(DB));
            std::vector<Eigen::VectorXd> zw_all(static_cast<std::size_t>(3 * DB));
            std::vector<Eigen::VectorXd> zf_all(static_cast<std::size_t>(3 * DB));
            std::vector<char> okv;
            std::vector<const Eigen::VectorXd*> tw_ptr(static_cast<std::size_t>(3 * DB));
            std::vector<const Eigen::VectorXd*> tf_ptr(static_cast<std::size_t>(3 * DB));

            // CSR-parallel per-draw scatters (perf audit 09jul2026, P3): the
            // sequential ascending-m scatter loops were the last O(M) serial
            // work in the block prep — at 47.5M rows on the GPU path they
            // left the device idle ~40% of the leverage-phase wall. They are
            // parallelized over the solver's worker/firm CSR structures with
            // the SAME per-slot addition sequences: each tw slot is owned by
            // exactly one worker whose matches are visited ascending in m
            // (matches are worker-major sorted, so w_ptr spans ascend in m),
            // and each tf slot by exactly one firm whose f_matches entries
            // ascend in m (f_matches is a counting sort over ascending m).
            // The scattered values are precomputed elementwise into draw_val
            // (one rounded expression per element, no accumulation, safe to
            // vectorize), and the scatter adds keep the indirect
            // `slot[index[m]] += draw_val[m]` form of the legacy loop so the
            // compiler cannot contract or reassociate them under
            // -ffast-math. Results are therefore bit-identical to the
            // sequential scatters for any thread count (verified vs the
            // pre-P3 module and vs XHDFE_AKM_SCATTER_CSR=0 in-binary).
            // XHDFE_AKM_SCATTER_CSR=0 restores the sequential loops.
            bool csr_scatter = true;
            if (const char* cse = detail::runtime_value("XHDFE_AKM_SCATTER_CSR")) {
                csr_scatter = std::atoi(cse) != 0;
            }
            // Use the CSR-parallel scatters only when the work amortizes the
            // per-draw region spawns (6 per draw): below ~2M working rows
            // the legacy serial scatter is ~1ms/draw while a team wake-up on
            // a contended box can cost several ms (measured +20% on a 330k
            // panel at load 74), and the serial CSR traversal itself pays an
            // extra indirection over the legacy loop. Below the threshold
            // the ORIGINAL sequential loops run unchanged; above it the CSR
            // loops produce the identical bits (same per-slot sequences).
            const bool par_scatter =
                csr_scatter && par_rows && solver.team > 1 &&
                (solver.explicit_threads || R >= 2097152);
            const bool par_scatter_m =
                csr_scatter && par_rows && solver.team > 1 &&
                (solver.explicit_threads || M >= 2097152);
            Eigen::VectorXd draw_val;
            if (par_scatter || par_scatter_m) {
                draw_val.resize(static_cast<Eigen::Index>(M));
            }
            // Observation-level rows have no CSR; build one per side once
            // per call (counting sort over ascending row order — the same
            // construction as f_matches) so the obs-level +/-1 scatter gets
            // per-slot ownership too. The +/-1 partial sums are integers
            // (every add is exact), so ownership alone already guarantees
            // bit-identical slots; ascending order is preserved anyway.
            std::vector<std::int64_t> rw_ptr, rf_ptr, rw_rows, rf_rows;
            if (par_scatter && !match_level) {
                rw_ptr.assign(static_cast<std::size_t>(N) + 1, 0);
                rf_ptr.assign(static_cast<std::size_t>(J) + 1, 0);
                for (std::size_t k = 0; k < n_kept; ++k) {
                    ++rw_ptr[static_cast<std::size_t>(sb.row_w[k]) + 1];
                    ++rf_ptr[static_cast<std::size_t>(sb.row_f[k]) + 1];
                }
                for (std::size_t w = 0; w < static_cast<std::size_t>(N); ++w) {
                    rw_ptr[w + 1] += rw_ptr[w];
                }
                for (std::size_t f = 0; f < static_cast<std::size_t>(J); ++f) {
                    rf_ptr[f + 1] += rf_ptr[f];
                }
                rw_rows.resize(n_kept);
                rf_rows.resize(n_kept);
                std::vector<std::int64_t> pw(rw_ptr.begin(), rw_ptr.end() - 1);
                std::vector<std::int64_t> pf(rf_ptr.begin(), rf_ptr.end() - 1);
                for (std::size_t k = 0; k < n_kept; ++k) {
                    rw_rows[static_cast<std::size_t>(
                        pw[static_cast<std::size_t>(sb.row_w[k])]++)] =
                        static_cast<std::int64_t>(k);
                    rf_rows[static_cast<std::size_t>(
                        pf[static_cast<std::size_t>(sb.row_f[k])]++)] =
                        static_cast<std::int64_t>(k);
                }
            }

            for (int d0 = 0; d0 < p; d0 += DB) {
                const int B = std::min(DB, p - d0);
                // --- per-draw scatters (legacy sequences, block-local) -----
                for (int b = 0; b < B; ++b) {
                    const int d = d0 + b;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (par_rows && solver.team > 1) num_threads(solver.team)
#endif
                    for (std::int64_t blk = 0; blk < n_blocks; ++blk) {
                        const std::uint64_t bits =
                            stream_seed(
                                options.seed,
                                static_cast<std::uint64_t>(3 * d),
                                static_cast<std::uint64_t>(blk));
                        const std::size_t base =
                            static_cast<std::size_t>(blk) * 64;
                        const std::size_t hi = std::min(base + 64, R);
                        for (std::size_t r = base; r < hi; ++r) {
                            rvec[r] =
                                ((bits >> (r - base)) & 1ULL) ? 1 : -1;
                        }
                    }
                    Eigen::VectorXd& tw_b = tw1[static_cast<std::size_t>(b)];
                    Eigen::VectorXd& tf_b = tf1[static_cast<std::size_t>(b)];
                    tw_b = Eigen::VectorXd::Zero(N);
                    tf_b = Eigen::VectorXd::Zero(J);
                    if (par_scatter && match_level) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (par_scatter) num_threads(solver.team)
#endif
                        for (std::int64_t m = 0; m < static_cast<std::int64_t>(M); ++m) {
                            draw_val[m] =
                                solver.m_sqrt_c[static_cast<std::size_t>(m)] *
                                static_cast<double>(rvec[static_cast<std::size_t>(m)]);
                        }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (par_scatter) num_threads(solver.team)
#endif
                        for (std::int64_t w = 0; w < static_cast<std::int64_t>(N); ++w) {
                            for (std::int64_t a = solver.w_ptr[static_cast<std::size_t>(w)];
                                 a < solver.w_ptr[static_cast<std::size_t>(w) + 1]; ++a) {
                                tw_b[sb.m_w[static_cast<std::size_t>(a)]] += draw_val[a];
                            }
                        }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (par_scatter) num_threads(solver.team)
#endif
                        for (std::int64_t f = 0; f < static_cast<std::int64_t>(J); ++f) {
                            for (std::int64_t a = solver.f_ptr[static_cast<std::size_t>(f)];
                                 a < solver.f_ptr[static_cast<std::size_t>(f) + 1]; ++a) {
                                const std::int64_t m =
                                    solver.f_matches[static_cast<std::size_t>(a)];
                                tf_b[sb.m_f[static_cast<std::size_t>(m)]] += draw_val[m];
                            }
                        }
                    } else if (par_scatter) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (par_scatter) num_threads(solver.team)
#endif
                        for (std::int64_t w = 0; w < static_cast<std::int64_t>(N); ++w) {
                            for (std::int64_t a = rw_ptr[static_cast<std::size_t>(w)];
                                 a < rw_ptr[static_cast<std::size_t>(w) + 1]; ++a) {
                                const std::size_t k =
                                    static_cast<std::size_t>(rw_rows[static_cast<std::size_t>(a)]);
                                tw_b[sb.row_w[k]] += static_cast<double>(rvec[k]);
                            }
                        }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (par_scatter) num_threads(solver.team)
#endif
                        for (std::int64_t f = 0; f < static_cast<std::int64_t>(J); ++f) {
                            for (std::int64_t a = rf_ptr[static_cast<std::size_t>(f)];
                                 a < rf_ptr[static_cast<std::size_t>(f) + 1]; ++a) {
                                const std::size_t k =
                                    static_cast<std::size_t>(rf_rows[static_cast<std::size_t>(a)]);
                                tf_b[sb.row_f[k]] += static_cast<double>(rvec[k]);
                            }
                        }
                    } else if (match_level) {
                        for (std::size_t m = 0; m < M; ++m) {
                            const double v =
                                solver.m_sqrt_c[m] * static_cast<double>(rvec[m]);
                            tw_b[sb.m_w[m]] += v;
                            tf_b[sb.m_f[m]] += v;
                        }
                    } else {
                        for (std::size_t k = 0; k < n_kept; ++k) {
                            const double v = static_cast<double>(rvec[k]);
                            tw_b[sb.row_w[k]] += v;
                            tf_b[sb.row_f[k]] += v;
                        }
                    }
                    long long tot_i = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (par_rows && solver.team > 1) num_threads(solver.team) reduction(+ : tot_i)
#endif
                    for (std::int64_t m = 0; m < static_cast<std::int64_t>(M); ++m) {
                        msum[m] = rademacher_sum(
                            stream_seed(options.seed,
                                        static_cast<std::uint64_t>(3 * d + 1),
                                        static_cast<std::uint64_t>(m)),
                            sb.m_cnt[static_cast<std::size_t>(m)]);
                        if (rademacher_tot_int_exact) {
                            tot_i += static_cast<long long>(msum[m]);
                        }
                    }
                    // Every Rademacher sum is integral. The integer
                    // reduction is exact and thread-count invariant; its
                    // final double conversion matches the legacy ascending
                    // sum for all representable person-year counts.
                    double tot = static_cast<double>(tot_i);
                    if (!rademacher_tot_int_exact) {
                        // Preserve the legacy FP accumulation for theoretical
                        // frequency-weight totals beyond exact-double range.
                        tot = 0.0;
                        for (std::size_t m = 0; m < M; ++m) {
                            tot += msum[static_cast<Eigen::Index>(m)];
                        }
                    }
                    const double vbar = (tot / n_py) * scale;
                    Eigen::VectorXd& tw_c = tw2[static_cast<std::size_t>(b)];
                    Eigen::VectorXd& tf_c = tf2[static_cast<std::size_t>(b)];
                    tw_c = Eigen::VectorXd::Zero(N);
                    tf_c = Eigen::VectorXd::Zero(J);
                    if (par_scatter_m) {
                        // su is match-indexed in both leave-out levels; the
                        // elementwise expression below is textually the
                        // legacy `su` (same contraction), evaluated once per
                        // match, then scattered through the match CSR.
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (par_scatter_m) num_threads(solver.team)
#endif
                        for (std::int64_t m = 0; m < static_cast<std::int64_t>(M); ++m) {
                            draw_val[m] =
                                msum[static_cast<Eigen::Index>(m)] * scale -
                                vbar * static_cast<double>(
                                           sb.m_cnt[static_cast<std::size_t>(m)]);
                        }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (par_scatter_m) num_threads(solver.team)
#endif
                        for (std::int64_t w = 0; w < static_cast<std::int64_t>(N); ++w) {
                            for (std::int64_t a = solver.w_ptr[static_cast<std::size_t>(w)];
                                 a < solver.w_ptr[static_cast<std::size_t>(w) + 1]; ++a) {
                                tw_c[sb.m_w[static_cast<std::size_t>(a)]] += draw_val[a];
                            }
                        }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (par_scatter_m) num_threads(solver.team)
#endif
                        for (std::int64_t f = 0; f < static_cast<std::int64_t>(J); ++f) {
                            for (std::int64_t a = solver.f_ptr[static_cast<std::size_t>(f)];
                                 a < solver.f_ptr[static_cast<std::size_t>(f) + 1]; ++a) {
                                const std::int64_t m =
                                    solver.f_matches[static_cast<std::size_t>(a)];
                                tf_c[sb.m_f[static_cast<std::size_t>(m)]] += draw_val[m];
                            }
                        }
                    } else {
                        for (std::size_t m = 0; m < M; ++m) {
                            const double su = msum[static_cast<Eigen::Index>(m)] * scale -
                                              vbar * static_cast<double>(sb.m_cnt[m]);
                            tw_c[sb.m_w[m]] += su;
                            tf_c[sb.m_f[m]] += su;
                        }
                    }
                }
                // --- batched solves: lanes [0,B)=(tw1,tf1) Pii draw;
                //     [B,2B)=(0,tf2) fe; [2B,3B)=(tw2,0) pe ---------------
                const int nl = 3 * B;
                for (int b = 0; b < B; ++b) {
                    tw_ptr[static_cast<std::size_t>(b)] = &tw1[static_cast<std::size_t>(b)];
                    tf_ptr[static_cast<std::size_t>(b)] = &tf1[static_cast<std::size_t>(b)];
                    tw_ptr[static_cast<std::size_t>(B + b)] = nullptr;
                    tf_ptr[static_cast<std::size_t>(B + b)] = &tf2[static_cast<std::size_t>(b)];
                    tw_ptr[static_cast<std::size_t>(2 * B + b)] = &tw2[static_cast<std::size_t>(b)];
                    tf_ptr[static_cast<std::size_t>(2 * B + b)] = nullptr;
                }
                std::vector<const Eigen::VectorXd*> tws(tw_ptr.begin(), tw_ptr.begin() + nl);
                std::vector<const Eigen::VectorXd*> tfs(tf_ptr.begin(), tf_ptr.begin() + nl);
                for (int c = 0; c < nl; ++c) {
                    zw_all[static_cast<std::size_t>(c)].resize(N);
                    zf_all[static_cast<std::size_t>(c)].resize(J);
                }
                solver.solve_K_multi(tws, tfs, zw_all, zf_all, okv, cg_iters, true);
                for (int c = 0; c < nl; ++c) {
                    if (!okv[static_cast<std::size_t>(c)]) {
                        solve_failed = true;
                    }
                }
                // --- fused accumulation, ascending d inside each row -------
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (par_rows && solver.team > 1) num_threads(solver.team)
#endif
                for (std::int64_t blk = 0; blk < n_blocks; ++blk) {
                    const std::size_t base = static_cast<std::size_t>(blk) * 64;
                    const std::size_t hi = std::min(base + 64, R);
                    for (int b = 0; b < B; ++b) {
                        const int d = d0 + b;
                        const std::uint64_t bits =
                            stream_seed(options.seed, static_cast<std::uint64_t>(3 * d),
                                        static_cast<std::uint64_t>(blk));
                        const Eigen::VectorXd& zw_b = zw_all[static_cast<std::size_t>(b)];
                        const Eigen::VectorXd& zf_b = zf_all[static_cast<std::size_t>(b)];
                        for (std::size_t r = base; r < hi; ++r) {
                            const int w = row_w_of[r];
                            const int f = row_f_of[r];
                            const double sw =
                                match_level ? solver.m_sqrt_c[r] : 1.0;
                            const double Z = sw * (zw_b[w] + zf_b[f]);
                            const double g =
                                ((bits >> (r - base)) & 1ULL) ? 1.0 : -1.0;
                            const double diff = g - Z;
                            const double z2 = Z * Z;
                            const double m2 = diff * diff;
                            Pacc[static_cast<Eigen::Index>(r)] += z2 / pd;
                            Psq[static_cast<Eigen::Index>(r)] += z2 * z2 / pd;
                            Macc[static_cast<Eigen::Index>(r)] += m2 / pd;
                            Msq[static_cast<Eigen::Index>(r)] += m2 * m2 / pd;
                            PM[static_cast<Eigen::Index>(r)] += z2 * m2 / pd;
                        }
                    }
                }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (par_rows && solver.team > 1) num_threads(solver.team)
#endif
                for (std::int64_t r = 0; r < static_cast<std::int64_t>(R); ++r) {
                    const int w = row_w_of[static_cast<std::size_t>(r)];
                    const int f = row_f_of[static_cast<std::size_t>(r)];
                    const double sw = match_level
                                          ? solver.m_sqrt_c[static_cast<std::size_t>(r)]
                                          : 1.0;
                    for (int b = 0; b < B; ++b) {
                        const Eigen::VectorXd& zwf = zw_all[static_cast<std::size_t>(B + b)];
                        const Eigen::VectorXd& zff = zf_all[static_cast<std::size_t>(B + b)];
                        const Eigen::VectorXd& zwp = zw_all[static_cast<std::size_t>(2 * B + b)];
                        const Eigen::VectorXd& zfp = zf_all[static_cast<std::size_t>(2 * B + b)];
                        const double W2 = sw * (zwf[w] + zff[f]);
                        const double W1 = sw * (zwp[w] + zfp[f]);
                        Bfe[static_cast<Eigen::Index>(r)] += W2 * W2;
                        Bpe[static_cast<Eigen::Index>(r)] += W1 * W1;
                        Bcov[static_cast<Eigen::Index>(r)] += W1 * W2;
                    }
                }
                // A draw is complete only after both the solve and every
                // post-solve reduction have finished.  Reporting before the
                // reductions made the ETA systematically optimistic on the
                // largest panels, where those O(R) passes are material.
                vprog.tick("JLA draws", d0 + B, p, lev_t0);
            }
        } else {
        for (int d = 0; d < p; ++d) {
            // --- (Pii, Mii) draw over working rows -------------------------
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (par_rows && solver.team > 1) num_threads(solver.team)
#endif
            for (std::int64_t b = 0; b < n_blocks; ++b) {
                const std::uint64_t bits =
                    stream_seed(
                        options.seed,
                        static_cast<std::uint64_t>(3 * d),
                        static_cast<std::uint64_t>(b));
                const std::size_t base =
                    static_cast<std::size_t>(b) * 64;
                const std::size_t hi = std::min(base + 64, R);
                for (std::size_t r = base; r < hi; ++r) {
                    rvec[r] =
                        ((bits >> (r - base)) & 1ULL) ? 1 : -1;
                }
            }
            tw.setZero();
            tf.setZero();
            if (match_level) {
                for (std::size_t m = 0; m < M; ++m) {
                    const double v = solver.m_sqrt_c[m] * static_cast<double>(rvec[m]);
                    tw[sb.m_w[m]] += v;
                    tf[sb.m_f[m]] += v;
                }
            } else {
                for (std::size_t k = 0; k < n_kept; ++k) {
                    const double v = static_cast<double>(rvec[k]);
                    tw[sb.row_w[k]] += v;
                    tf[sb.row_f[k]] += v;
                }
            }
            if (!solver.solve_K(tw, tf, zw, zf, scr_w, scr_f, cg_iters, true)) {
                solve_failed = true;
            }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (par_rows && solver.team > 1) num_threads(solver.team)
#endif
            for (std::int64_t r = 0; r < static_cast<std::int64_t>(R); ++r) {
                const int w = row_w_of[static_cast<std::size_t>(r)];
                const int f = row_f_of[static_cast<std::size_t>(r)];
                const double sw = match_level
                                      ? solver.m_sqrt_c[static_cast<std::size_t>(r)]
                                      : 1.0;
                const double Z = sw * (zw[w] + zf[f]);
                const double diff = static_cast<double>(rvec[static_cast<std::size_t>(r)]) - Z;
                const double z2 = Z * Z;
                const double m2 = diff * diff;
                Pacc[r] += z2 / pd;
                Psq[r] += z2 * z2 / pd;
                Macc[r] += m2 / pd;
                Msq[r] += m2 * m2 / pd;
                PM[r] += z2 * m2 / pd;
            }

            // --- shared centered person-year draw for the fe/pe solves -----
            // v_i = g_i/sqrt(p) - mean(g/sqrt(p)); accumulate A'v per block
            // without materializing person-year vectors: per-match Rademacher
            // sums (parallel), then a sequential binning pass so the result
            // is independent of the thread count.
            long long tot_i = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (par_rows && solver.team > 1) num_threads(solver.team) reduction(+ : tot_i)
#endif
            for (std::int64_t m = 0; m < static_cast<std::int64_t>(M); ++m) {
                msum[m] = rademacher_sum(
                    stream_seed(options.seed, static_cast<std::uint64_t>(3 * d + 1),
                                static_cast<std::uint64_t>(m)),
                    sb.m_cnt[static_cast<std::size_t>(m)]);
                if (rademacher_tot_int_exact) {
                    tot_i += static_cast<long long>(msum[m]);
                }
            }
            double tot = static_cast<double>(tot_i);
            if (!rademacher_tot_int_exact) {
                tot = 0.0;
                for (std::size_t m = 0; m < M; ++m) {
                    tot += msum[static_cast<Eigen::Index>(m)];
                }
            }
            const double vbar = (tot / n_py) * scale;
            tw.setZero();
            tf.setZero();
            for (std::size_t m = 0; m < M; ++m) {
                const double su = msum[static_cast<Eigen::Index>(m)] * scale -
                                  vbar * static_cast<double>(sb.m_cnt[m]);
                tw[sb.m_w[m]] += su;
                tf[sb.m_f[m]] += su;
            }
            // fe solve: t = (0, F'v); pe solve: t = (D'v, 0).
            {
                Eigen::VectorXd tw0 = Eigen::VectorXd::Zero(N);
                if (!solver.solve_K(tw0, tf, zw_fe, zf_fe, scr_w, scr_f, cg_iters, true)) {
                    solve_failed = true;
                }
                Eigen::VectorXd tf0 = Eigen::VectorXd::Zero(J);
                if (!solver.solve_K(tw, tf0, zw_pe, zf_pe, scr_w, scr_f, cg_iters, true)) {
                    solve_failed = true;
                }
            }
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (par_rows && solver.team > 1) num_threads(solver.team)
#endif
            for (std::int64_t r = 0; r < static_cast<std::int64_t>(R); ++r) {
                const int w = row_w_of[static_cast<std::size_t>(r)];
                const int f = row_f_of[static_cast<std::size_t>(r)];
                const double sw = match_level
                                      ? solver.m_sqrt_c[static_cast<std::size_t>(r)]
                                      : 1.0;
                const double W2 = sw * (zw_fe[w] + zf_fe[f]);
                const double W1 = sw * (zw_pe[w] + zf_pe[f]);
                Bfe[r] += W2 * W2;
                Bpe[r] += W1 * W1;
                Bcov[r] += W1 * W2;
            }
            vprog.tick("JLA draws", d + 1, p, lev_t0);
        }
        }
        // Ratio estimator + nonlinearity correction (LeaveOutTwoWay).
        for (Eigen::Index r = 0; r < static_cast<Eigen::Index>(R); ++r) {
            const double denom = Pacc[r] + Macc[r];
            const double Ph = denom > 0.0 ? Pacc[r] / denom : 0.0;
            const double Mh = 1.0 - Ph;
            Pii[r] = Ph;
            Mii[r] = Mh;
            if (Mh > 0.0) {
                const double Vi =
                    (Mh * Mh * Psq[r] + Ph * Ph * Msq[r] - 2.0 * Mh * Ph * PM[r]) / pd;
                const double Bi =
                    (Mh * Psq[r] - Ph * Msq[r] + 2.0 * (Mh - Ph) * PM[r]) / pd;
                corr[r] = 1.0 - Vi / (Mh * Mh) + Bi / Mh;
            }
        }
    }
    prof_.mark("leverages");
    vprog.say("leverages done; computing sigma_i and the corrected components");
    res.solver_iterations = cg_iters + solver.cuda_iters;
    if (solve_failed) {
        res.converged = false;
        res.notes += "leverage solves did not all converge. ";
    }

    // ---- sigma_i ------------------------------------------------------------
    const double alternate_mean_ypy = person_year_centering && match_level
        ? (has_fw ? kw.dot(ystar) / n_py : ystar.mean()) : 0.0;
    Eigen::VectorXd sigma(static_cast<Eigen::Index>(R));
    std::int64_t n_unit_leverage_nonstayer = 0;
    if (person_year_centering && match_level) {
        for (Eigen::Index r = 0; r < static_cast<Eigen::Index>(R); ++r) {
            if (row_stayer[static_cast<std::size_t>(r)]) {
                sigma[r] = 0.0;  // replaced below
                continue;
            }
            const double m = Mii[r];
            if (m <= 1e-12) {
                ++n_unit_leverage_nonstayer;
                sigma[r] = 0.0;
                continue;
            }
            // Centre on the retained person-year sample AFTER FWL. Subtract
            // before multiplying by sqrt(match length) to reduce cancellation.
            const double centred_y = std::sqrt(row_wgt[r]) *
                (m_ysum[r] / row_wgt[r] - alternate_mean_ypy);
            sigma[r] = sigma_row_product(centred_y, corr[r], eta[r], m);
        }
    } else {
        // Keep the legacy loop free of per-row option selection.
        for (Eigen::Index r = 0; r < static_cast<Eigen::Index>(R); ++r) {
            if (match_level && row_stayer[static_cast<std::size_t>(r)]) {
                sigma[r] = 0.0;  // replaced below
                continue;
            }
            const double m = Mii[r];
            if (m <= 1e-12) {
                ++n_unit_leverage_nonstayer;
                sigma[r] = 0.0;
                continue;
            }
            // Preserve the shipped multiplication order.
            sigma[r] = sigma_row_product(yt[r] - mean_yt, corr[r], eta[r], m);
        }
    }
    if (n_unit_leverage_nonstayer > 0) {
        res.converged = false;
        // Keep diagnostics O(1) in the sample size.  Appending this sentence
        // once per affected row could exceed Stata's macro/line limit before
        // the ado layer had a chance to display the non-convergence warning.
        res.notes +=
            "leverage ~1 on a non-stayer row; sample is not leave-out connected; "
            "affected working rows: " +
            std::to_string(n_unit_leverage_nonstayer) + ". ";
    }
    if (match_level) {
        // Stayer sigma via the person-year formula (LeaveOutTwoWay
        // sigma_for_stayers): Pii = 1/T_i, collapsed back to match means.
        const double mean_ypy = person_year_centering ? alternate_mean_ypy
            : (has_fw ? kw.dot(ystar) / n_py : ystar.mean());
        Eigen::VectorXd acc = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(M));
        for (std::size_t k = 0; k < n_kept; ++k) {
            const int m = sb.row_match[k];
            if (!row_stayer[static_cast<std::size_t>(m)]) {
                continue;
            }
            const double T = solver.Dw[sb.row_w[k]];
            const double mii = 1.0 - 1.0 / T;
            const double e =
                ystar[static_cast<Eigen::Index>(k)] - alpha[sb.row_w[k]] - psi[sb.row_f[k]];
            acc[m] += (has_fw ? kw[static_cast<Eigen::Index>(k)] : 1.0) *
                      (ystar[static_cast<Eigen::Index>(k)] - mean_ypy) * (e / mii);
        }
        for (std::size_t m = 0; m < M; ++m) {
            if (row_stayer[m]) {
                sigma[static_cast<Eigen::Index>(m)] =
                    acc[static_cast<Eigen::Index>(m)] / static_cast<double>(sb.m_cnt[m]);
            }
        }
    }

    // ---- Components ----------------------------------------------------------
    const double dof = n_py - 1.0;
    double psi_bar = 0.0, alpha_bar = 0.0;
    for (int f = 0; f < J; ++f) {
        psi_bar += solver.Df[f] * psi[f];
    }
    for (int w = 0; w < N; ++w) {
        alpha_bar += solver.Dw[w] * alpha[w];
    }
    psi_bar /= n_py;
    alpha_bar /= n_py;
    double var_psi_pi = 0.0, var_alpha_pi = 0.0, cov_pi = 0.0;
    for (int f = 0; f < J; ++f) {
        const double dv = psi[f] - psi_bar;
        var_psi_pi += solver.Df[f] * dv * dv;
    }
    for (int w = 0; w < N; ++w) {
        const double dv = alpha[w] - alpha_bar;
        var_alpha_pi += solver.Dw[w] * dv * dv;
    }
    for (std::size_t m = 0; m < M; ++m) {
        cov_pi += solver.m_c[m] * (alpha[sb.m_w[m]] - alpha_bar) * (psi[sb.m_f[m]] - psi_bar);
    }
    var_psi_pi /= dof;
    var_alpha_pi /= dof;
    cov_pi /= dof;
    res.plugin.var_psi = var_psi_pi;
    res.plugin.var_alpha = var_alpha_pi;
    res.plugin.cov_alpha_psi = cov_pi;

    double sum_bfe = 0.0, sum_bpe = 0.0, sum_bcov = 0.0;
    double sum_bfe_sig = 0.0, sum_bpe_sig = 0.0, sum_bcov_sig = 0.0;
    for (Eigen::Index r = 0; r < static_cast<Eigen::Index>(R); ++r) {
        sum_bfe += Bfe[r];
        sum_bpe += Bpe[r];
        sum_bcov += Bcov[r];
        sum_bfe_sig += Bfe[r] * sigma[r];
        sum_bpe_sig += Bpe[r] * sigma[r];
        sum_bcov_sig += Bcov[r] * sigma[r];
    }
    res.kss.var_psi = var_psi_pi - sum_bfe_sig / dof;
    res.kss.var_alpha = var_alpha_pi - sum_bpe_sig / dof;
    res.kss.cov_alpha_psi = cov_pi - sum_bcov_sig / dof;

    // AGSU / homoskedastic (pytwoway 'ho' convention at the person-year level):
    // sigma2_ho = RSS_py / (n_py - (N + J - 1)).
    {
        double rss_py = 0.0;
        for (std::size_t k = 0; k < n_kept; ++k) {
            const double e =
                ystar[static_cast<Eigen::Index>(k)] - alpha[sb.row_w[k]] - psi[sb.row_f[k]];
            rss_py += (has_fw ? kw[static_cast<Eigen::Index>(k)] : 1.0) * e * e;
        }
        const double dof_ho = n_py - static_cast<double>(N + J - 1);
        res.sigma2_ho = dof_ho > 0.0 ? rss_py / dof_ho : 0.0;
        res.agsu.var_psi = var_psi_pi - res.sigma2_ho * sum_bfe / dof;
        res.agsu.var_alpha = var_alpha_pi - res.sigma2_ho * sum_bpe / dof;
        res.agsu.cov_alpha_psi = cov_pi - res.sigma2_ho * sum_bcov / dof;
    }
    vprog.say("corrected variance components done");


    // ---- Component standard errors (KSS high-rank case) --------------------
    // Replicates leave_out_COMPLETE: person-year block-leave-out
    // representation with per-match constant Lambda blocks, binned
    // sigma-tilde (llr_fit mode 4), W = By - 0.5(Lambda_B eta_h + xi), and
    // V = (4 sum W^2 sigma~ - Var_sim)/n^2. Oracle stayer conventions at
    // match level: p = 1/T, b_fe = b_cov = 0, b_pe = one representative
    // solve per tenure class; eta_h on stayer blocks uses the consistent
    // minimum-norm solution (their within-match OLS residuals sum to zero).
    const double kNaN = std::numeric_limits<double>::quiet_NaN();
    if (options.compute_se && !person_year_centering) {
        const std::size_t n_py_sz = n_kept;
        const double NTd = n_py;
        const int se_block = akm_se_block_env();
        // per-match bases with SE conventions
        std::vector<double> bp(M), bfe(M), bpe(M), bcov(M);
        std::vector<char> m_stayer(M, 0);
        {
            std::vector<int> worker_deg(static_cast<std::size_t>(N), 0);
            for (std::size_t m = 0; m < M; ++m) {
                ++worker_deg[static_cast<std::size_t>(sb.m_w[m])];
            }
            for (std::size_t m = 0; m < M; ++m) {
                const double c = static_cast<double>(sb.m_cnt[m]);
                const double div = match_level ? c : 1.0;
                // row index of this match's values
                const Eigen::Index r0 = match_level
                    ? static_cast<Eigen::Index>(m)
                    : -1;
                if (match_level) {
                    bp[m] = Pii[r0] / div;
                    bfe[m] = Bfe[r0] / div;
                    bpe[m] = Bpe[r0] / div;
                    bcov[m] = Bcov[r0] / div;
                }
                m_stayer[m] = worker_deg[static_cast<std::size_t>(sb.m_w[m])] < 2 ? 1 : 0;
            }
            if (!match_level) {
                // per-obs rows carry the unweighted bases already
                std::vector<char> seen(M, 0);
                for (std::size_t k = 0; k < n_py_sz; ++k) {
                    const int m = sb.row_match[k];
                    if (!seen[static_cast<std::size_t>(m)]) {
                        seen[static_cast<std::size_t>(m)] = 1;
                        bp[static_cast<std::size_t>(m)] = Pii[static_cast<Eigen::Index>(k)];
                        bfe[static_cast<std::size_t>(m)] = Bfe[static_cast<Eigen::Index>(k)];
                        bpe[static_cast<std::size_t>(m)] = Bpe[static_cast<Eigen::Index>(k)];
                        bcov[static_cast<std::size_t>(m)] = Bcov[static_cast<Eigen::Index>(k)];
                    }
                }
            }
            // oracle stayer conventions
            std::unordered_map<long long, double> rep_bpe;  // tenure class -> base_pe
            for (std::size_t k = 0; k < n_py_sz; ++k) {
                const int m = sb.row_match[k];
                if (!m_stayer[static_cast<std::size_t>(m)]) {
                    continue;
                }
                const long long T = sb.m_cnt[static_cast<std::size_t>(m)];
                if (T > 1 && rep_bpe.find(T) == rep_bpe.end()) {
                    rep_bpe.emplace(T, bpe[static_cast<std::size_t>(m)]);
                }
            }
            for (std::size_t m = 0; m < M; ++m) {
                if (!m_stayer[m]) {
                    continue;
                }
                bp[m] = 1.0 / static_cast<double>(solver.Dw[sb.m_w[m]]);
                bfe[m] = 0.0;
                bcov[m] = 0.0;
                auto it = rep_bpe.find(sb.m_cnt[m]);
                bpe[m] = it != rep_bpe.end() ? it->second : 0.0;
            }
        }
        // leave_out_COMPLETE deliberately reports only var(psi) and
        // cov(alpha,psi) SE/CI at match level (n_of_parameters=2), regardless
        // of whether the retained sample contains stayers.  The former
        // movers-only extension for var(alpha) was not oracle-backed and is
        // anti-conservative in fixed-design Monte Carlo, so keep it missing
        // rather than return invalid inference.
        const bool pe_identified = !match_level;

        // person-year eta and block leave-out eta_h
        Eigen::VectorXd eta_py(static_cast<Eigen::Index>(n_py_sz));
        Eigen::VectorXd sum_eta_m = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(M));
        for (std::size_t k = 0; k < n_py_sz; ++k) {
            eta_py[static_cast<Eigen::Index>(k)] =
                ystar[static_cast<Eigen::Index>(k)] - alpha[sb.row_w[k]] - psi[sb.row_f[k]];
            sum_eta_m[sb.row_match[k]] += eta_py[static_cast<Eigen::Index>(k)];
        }
        // block factor: for cluster c (match at match level, obs otherwise):
        // eta_h = eta + p/(1 - T p) (1'eta) within the block; stayer blocks
        // at match level use the consistent solution eta_h = eta.
        auto block_gain = [&](int m) -> double {
            const double p_m = bp[static_cast<std::size_t>(m)];
            const double T_m = match_level ? static_cast<double>(sb.m_cnt[static_cast<std::size_t>(m)]) : 1.0;
            const double den = 1.0 - T_m * p_m;
            if (den <= 1e-12) {
                return 0.0;  // singular stayer block: minimum-norm solution
            }
            return p_m / den;
        };
        Eigen::VectorXd eta_h(static_cast<Eigen::Index>(n_py_sz));
        if (match_level) {
            for (std::size_t k = 0; k < n_py_sz; ++k) {
                const int m = sb.row_match[k];
                eta_h[static_cast<Eigen::Index>(k)] =
                    eta_py[static_cast<Eigen::Index>(k)] +
                    block_gain(m) * sum_eta_m[m];
            }
        } else {
            for (std::size_t k = 0; k < n_py_sz; ++k) {
                const int m = sb.row_match[k];
                const double den = 1.0 - bp[static_cast<std::size_t>(m)];
                eta_h[static_cast<Eigen::Index>(k)] =
                    eta_py[static_cast<Eigen::Index>(k)] / (den > 1e-12 ? den : 1.0);
            }
        }

        // sigma_i raw and binned sigma-tilde per component
        std::vector<double> sig_raw(n_py_sz);
        for (std::size_t k = 0; k < n_py_sz; ++k) {
            sig_raw[k] = ystar[static_cast<Eigen::Index>(k)] *
                         eta_h[static_cast<Eigen::Index>(k)];
        }
        // float-snapped binning keys: quantile-cut decisions become invariant
        // to last-ulp codegen differences across front-end builds (the bin
        // MEANS still use full-precision sigma_i).
        const auto snap = [](double x) {
            return static_cast<double>(static_cast<float>(x));
        };
        std::vector<double> p_obs(n_py_sz);
        for (std::size_t k = 0; k < n_py_sz; ++k) {
            p_obs[k] = snap(bp[static_cast<std::size_t>(sb.row_match[k])]);
        }
        const std::vector<int> gP =
            group_equally(p_obs, options.se_sigma_grid,
                          solver.explicit_threads);
        // llr_fit mode 0: MATLAB 'lowess' surface fit of sigma_i on
        // (Pii, Bii), normalized predictors, span hBest = NT^(-1/3)
        // (k = ceil(hBest*NT) nearest neighbours), tricube weights, local
        // LINEAR fit, evaluated at the data points; NaN -> sigma_i.
        auto lowess_sigma = [&](const std::vector<double>& bases) {
            const std::size_t n = n_py_sz;
            std::vector<double> px(n), bx(n);
            for (std::size_t k = 0; k < n; ++k) {
                px[k] = bp[static_cast<std::size_t>(sb.row_match[k])];
                bx[k] = bases[static_cast<std::size_t>(sb.row_match[k])];
            }
            // z-normalize (MATLAB Normalize','on'; std with N-1)
            const auto zscore = [&](std::vector<double>& v) {
                double mu = 0.0;
                for (double x : v) mu += x;
                mu /= static_cast<double>(n);
                double s2 = 0.0;
                for (double x : v) s2 += (x - mu) * (x - mu);
                const double sd =
                    n > 1 ? std::sqrt(s2 / static_cast<double>(n - 1)) : 1.0;
                const double inv = sd > 0.0 ? 1.0 / sd : 0.0;
                for (double& x : v) x = (x - mu) * inv;
            };
            zscore(px);
            zscore(bx);
            const double span = std::pow(static_cast<double>(n), -1.0 / 3.0);
            std::size_t kk = static_cast<std::size_t>(
                std::ceil(span * static_cast<double>(n)));
            if (kk < 3) kk = 3;
            if (kk > n) kk = n;
            std::vector<double> out(n);
#ifdef _OPENMP
#pragma omp parallel
#endif
            {
                std::vector<std::pair<double, std::size_t>> dist(n);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
                for (std::int64_t ii = 0; ii < static_cast<std::int64_t>(n); ++ii) {
                    const std::size_t i = static_cast<std::size_t>(ii);
                    for (std::size_t j = 0; j < n; ++j) {
                        const double dx = px[j] - px[i];
                        const double dy = bx[j] - bx[i];
                        dist[j] = {dx * dx + dy * dy, j};
                    }
                    std::nth_element(dist.begin(), dist.begin() + (kk - 1),
                                     dist.end());
                    const double dmax2 = dist[kk - 1].first;
                    const double dmax = std::sqrt(dmax2);
                    // weighted local linear fit on the kk neighbours
                    double a00 = 0, a01 = 0, a02 = 0, a11 = 0, a12 = 0, a22 = 0;
                    double b0 = 0, b1 = 0, b2 = 0;
                    for (std::size_t t = 0; t < kk; ++t) {
                        const std::size_t j = dist[t].second;
                        const double d = std::sqrt(dist[t].first);
                        double wgt = 1.0;
                        if (dmax > 0.0) {
                            const double u = d / dmax;
                            const double c = 1.0 - u * u * u;
                            wgt = c * c * c;
                            if (wgt < 0.0) wgt = 0.0;
                        }
                        const double x1 = px[j] - px[i];
                        const double x2 = bx[j] - bx[i];
                        a00 += wgt;
                        a01 += wgt * x1;
                        a02 += wgt * x2;
                        a11 += wgt * x1 * x1;
                        a12 += wgt * x1 * x2;
                        a22 += wgt * x2 * x2;
                        b0 += wgt * sig_raw[j];
                        b1 += wgt * x1 * sig_raw[j];
                        b2 += wgt * x2 * sig_raw[j];
                    }
                    // solve the 3x3 system; centered predictors -> the
                    // intercept is the prediction at point i
                    Eigen::Matrix3d A;
                    A << a00, a01, a02, a01, a11, a12, a02, a12, a22;
                    Eigen::Vector3d rhs(b0, b1, b2);
                    Eigen::Vector3d sol;
                    bool ok = false;
                    {
                        Eigen::FullPivLU<Eigen::Matrix3d> lu(A);
                        if (lu.isInvertible()) {
                            sol = lu.solve(rhs);
                            ok = true;
                        }
                    }
                    double pred;
                    if (ok) {
                        pred = sol[0];
                    } else if (a00 > 0.0) {
                        pred = b0 / a00;  // singular: weighted mean
                    } else {
                        pred = sig_raw[i];
                    }
                    // finite-magnitude guard (fast-math: no isnan)
                    if (!(pred > -1e300 && pred < 1e300)) {
                        pred = sig_raw[i];
                    }
                    out[i] = pred;
                }
            }
            return out;
        };
        auto binned_sigma = [&](const std::vector<double>& bases) {
            std::vector<double> b_obs(n_py_sz);
            for (std::size_t k = 0; k < n_py_sz; ++k) {
                b_obs[k] = snap(bases[static_cast<std::size_t>(sb.row_match[k])]);
            }
            const std::vector<int> gB =
                group_equally(b_obs, options.se_sigma_grid,
                              solver.explicit_threads);
            std::unordered_map<long long, std::pair<double, long long>> cells;
            for (std::size_t k = 0; k < n_py_sz; ++k) {
                const long long key =
                    static_cast<long long>(gB[k]) * 1000003LL + gP[k];
                auto& cell = cells[key];
                cell.first += sig_raw[k];
                ++cell.second;
            }
            std::vector<double> out(n_py_sz);
            for (std::size_t k = 0; k < n_py_sz; ++k) {
                const long long key =
                    static_cast<long long>(gB[k]) * 1000003LL + gP[k];
                const auto& cell = cells[key];
                out[k] = cell.first / static_cast<double>(cell.second);
            }
            return out;
        };

        // component machinery
        Eigen::VectorXd tw_se(N), tf_se(J), zw_se(N), zf_se(J), scw(N), scf(J);
        double psi_bar_se = 0.0, alpha_bar_se = 0.0;
        for (int f2 = 0; f2 < J; ++f2) psi_bar_se += solver.Df[f2] * psi[f2];
        for (int w2 = 0; w2 < N; ++w2) alpha_bar_se += solver.Dw[w2] * alpha[w2];
        psi_bar_se /= NTd;
        alpha_bar_se /= NTd;

        // ---- Weak-identification machinery (eigen_diagnostics) ---------
        // Pencil (A_q, K) quantities in the grounded coefficient space:
        // K z and A_q z applied matrix-free over the match structure.
        const bool do_ci = options.eigen_diagnostics;
        auto apply_Kmat = [&](const Eigen::VectorXd& zw, const Eigen::VectorXd& zf,
                              Eigen::VectorXd& ow, Eigen::VectorXd& of) {
            for (int w2 = 0; w2 < N; ++w2) ow[w2] = solver.Dw[w2] * zw[w2];
            for (int f2 = 0; f2 < J; ++f2) of[f2] = solver.Df[f2] * zf[f2];
            for (std::size_t m2 = 0; m2 < M; ++m2) {
                const double c = solver.m_c[m2];
                ow[sb.m_w[m2]] += c * zf[sb.m_f[m2]];
                of[sb.m_f[m2]] += c * zw[sb.m_w[m2]];
            }
            of[J - 1] = 0.0;
        };
        auto apply_Aq = [&](int comp, const Eigen::VectorXd& zw,
                            const Eigen::VectorXd& zf, Eigen::VectorXd& ow,
                            Eigen::VectorXd& of) {
            ow.setZero();
            of.setZero();
            if (comp == 0) {
                double mean_f = 0.0;
                for (int f2 = 0; f2 < J; ++f2) mean_f += solver.Df[f2] * zf[f2];
                mean_f /= NTd;
                for (int f2 = 0; f2 < J; ++f2)
                    of[f2] = solver.Df[f2] * (zf[f2] - mean_f);
            } else if (comp == 2) {
                double mean_w = 0.0;
                for (int w2 = 0; w2 < N; ++w2) mean_w += solver.Dw[w2] * zw[w2];
                mean_w /= NTd;
                for (int w2 = 0; w2 < N; ++w2)
                    ow[w2] = solver.Dw[w2] * (zw[w2] - mean_w);
            } else {
                double mean_w = 0.0, mean_f = 0.0;
                for (int w2 = 0; w2 < N; ++w2) mean_w += solver.Dw[w2] * zw[w2];
                for (int f2 = 0; f2 < J; ++f2) mean_f += solver.Df[f2] * zf[f2];
                mean_w /= NTd;
                mean_f /= NTd;
                for (std::size_t m2 = 0; m2 < M; ++m2) {
                    const double c = solver.m_c[m2];
                    ow[sb.m_w[m2]] += 0.5 * c * (zf[sb.m_f[m2]] - mean_f);
                    of[sb.m_f[m2]] += 0.5 * c * (zw[sb.m_w[m2]] - mean_w);
                }
            }
            of[J - 1] = 0.0;
        };
        // Top-3 eigenpairs of the pencil (A_q, K) — eigs(Adot, Sxxdot, 3)
        // in eigAux.m — via blocked subspace iteration with Rayleigh-Ritz
        // in the K metric (deterministic start vectors).
        auto pencil_eigs = [&](int comp, double lam[3], Eigen::VectorXd& q1w,
                               Eigen::VectorXd& q1f) {
            constexpr int NB = 3;
            std::vector<Eigen::VectorXd> Vw(NB, Eigen::VectorXd(N));
            std::vector<Eigen::VectorXd> Vf(NB, Eigen::VectorXd(J));
            for (int b = 0; b < NB; ++b) {
                std::uint64_t st = stream_seed(options.seed ^ 0xE16E5EEDULL,
                                               static_cast<std::uint64_t>(comp),
                                               static_cast<std::uint64_t>(b));
                for (int w2 = 0; w2 < N; ++w2) Vw[b][w2] = normal_from_stream(st);
                for (int f2 = 0; f2 < J; ++f2) Vf[b][f2] = normal_from_stream(st);
                Vf[b][J - 1] = 0.0;
            }
            Eigen::VectorXd aw(N), af(J), kw(N), kf(J);
            // batched-lane storage (se_block >= 1): the NB solves of one
            // subspace iteration are independent, so they go through the
            // batched multi-RHS solver in a single call; the A_q
            // applications and everything after the solves keep the exact
            // per-lane sequential sequences. Iterations stay sequential.
            std::vector<Eigen::VectorXd> pe_aw, pe_af;
            std::vector<const Eigen::VectorXd*> pe_twp, pe_tfp;
            std::vector<char> pe_ok;
            if (se_block >= 1) {
                pe_aw.assign(NB, Eigen::VectorXd(N));
                pe_af.assign(NB, Eigen::VectorXd(J));
                pe_twp.resize(NB);
                pe_tfp.resize(NB);
                for (int b = 0; b < NB; ++b) {
                    pe_twp[static_cast<std::size_t>(b)] =
                        &pe_aw[static_cast<std::size_t>(b)];
                    pe_tfp[static_cast<std::size_t>(b)] =
                        &pe_af[static_cast<std::size_t>(b)];
                }
            }
            double prev[3] = {0.0, 0.0, 0.0};
            lam[0] = lam[1] = lam[2] = 0.0;
            for (int it = 0; it < 2000; ++it) {
                // Z_b = K^{-1} A_q V_b
                if (se_block >= 1) {
                    [&]() XHDFE_AKM_OUTLINE {
                        for (int b = 0; b < NB; ++b) {
                            apply_Aq(comp, Vw[b], Vf[b],
                                     pe_aw[static_cast<std::size_t>(b)],
                                     pe_af[static_cast<std::size_t>(b)]);
                        }
                        solver.solve_K_multi(pe_twp, pe_tfp, Vw, Vf, pe_ok,
                                             cg_iters, true);
                        for (int b = 0; b < NB; ++b) {
                            if (!pe_ok[static_cast<std::size_t>(b)]) {
                                res.converged = false;
                            }
                        }
                    }();
                } else {
                for (int b = 0; b < NB; ++b) {
                    apply_Aq(comp, Vw[b], Vf[b], aw, af);
                    if (!solver.solve_K(aw, af, Vw[b], Vf[b], scw, scf, cg_iters,
                                        true)) {
                        res.converged = false;
                    }
                }
                }
                // Rayleigh-Ritz in the pencil: Ah = V'A V, Kh = V'K V
                Eigen::Matrix3d Ah, Kh;
                std::vector<Eigen::VectorXd> Aw(NB, Eigen::VectorXd(N));
                std::vector<Eigen::VectorXd> Af(NB, Eigen::VectorXd(J));
                std::vector<Eigen::VectorXd> Kw(NB, Eigen::VectorXd(N));
                std::vector<Eigen::VectorXd> Kf(NB, Eigen::VectorXd(J));
                for (int b = 0; b < NB; ++b) {
                    apply_Aq(comp, Vw[b], Vf[b], Aw[b], Af[b]);
                    apply_Kmat(Vw[b], Vf[b], Kw[b], Kf[b]);
                }
                for (int a = 0; a < NB; ++a) {
                    for (int b = 0; b < NB; ++b) {
                        Ah(a, b) = Vw[a].dot(Aw[b]) + Vf[a].dot(Af[b]);
                        Kh(a, b) = Vw[a].dot(Kw[b]) + Vf[a].dot(Kf[b]);
                    }
                }
                Eigen::GeneralizedSelfAdjointEigenSolver<Eigen::Matrix3d> ges(
                    Ah, Kh);
                // order by |lambda| descending (eigs 'largestabs')
                int ord[3] = {0, 1, 2};
                const Eigen::Vector3d ev = ges.eigenvalues();
                std::sort(ord, ord + 3, [&](int a, int b) {
                    return std::abs(ev[a]) > std::abs(ev[b]);
                });
                std::vector<Eigen::VectorXd> Nw(NB, Eigen::VectorXd(N));
                std::vector<Eigen::VectorXd> Nf(NB, Eigen::VectorXd(J));
                for (int b = 0; b < NB; ++b) {
                    Nw[b].setZero();
                    Nf[b].setZero();
                    for (int a = 0; a < NB; ++a) {
                        const double cvec = ges.eigenvectors()(a, ord[b]);
                        Nw[b] += cvec * Vw[a];
                        Nf[b] += cvec * Vf[a];
                    }
                    // K-normalize
                    apply_Kmat(Nw[b], Nf[b], kw, kf);
                    const double nrm =
                        std::sqrt(Nw[b].dot(kw) + Nf[b].dot(kf));
                    if (nrm > 0.0) {
                        Nw[b] /= nrm;
                        Nf[b] /= nrm;
                    }
                    lam[b] = ev[ord[b]];
                }
                Vw.swap(Nw);
                Vf.swap(Nf);
                double diff = 0.0;
                for (int b = 0; b < NB; ++b) {
                    diff = std::max(diff, std::abs(lam[b] - prev[b]) /
                                              (1.0 + std::abs(lam[b])));
                    prev[b] = lam[b];
                }
                if (it >= 3 && diff < 1e-11) break;
            }
            q1w = Vw[0];
            q1f = Vf[0];
        };
        // Hutchinson estimate of tr(Atilde^2) (trace_Atilde_sqr.m):
        // mean over draws of ||X K^{-1} A_q K^{-1} X' g||^2, g Rademacher.
        auto trace_atilde_sqr = [&](int comp) {
            const int nsim_tr = options.eig_trace_nsim;
            double acc = 0.0;
            if (se_block >= 1) {
                [&]() XHDFE_AKM_OUTLINE {
                // Two-wave batching: within a block of draws all FIRST
                // solves are independent (batched together), each draw's
                // SECOND solve depends on its own first solve only (A_q of
                // it), so the second solves form another independent batch.
                // Per draw the Rademacher stream, the A_q application and
                // the accumulation keep the exact sequential sequences
                // (ascending draw index), so acc is bit-identical for any
                // block size >= 1 and any thread count.
                const int TB = se_block;
                std::vector<Eigen::VectorXd> t_tw(static_cast<std::size_t>(TB));
                std::vector<Eigen::VectorXd> t_tf(static_cast<std::size_t>(TB));
                std::vector<Eigen::VectorXd> t_c1w(static_cast<std::size_t>(TB));
                std::vector<Eigen::VectorXd> t_c1f(static_cast<std::size_t>(TB));
                std::vector<Eigen::VectorXd> t_aw(static_cast<std::size_t>(TB),
                                                  Eigen::VectorXd(N));
                std::vector<Eigen::VectorXd> t_af(static_cast<std::size_t>(TB),
                                                  Eigen::VectorXd(J));
                std::vector<Eigen::VectorXd> t_c2w(static_cast<std::size_t>(TB));
                std::vector<Eigen::VectorXd> t_c2f(static_cast<std::size_t>(TB));
                std::vector<const Eigen::VectorXd*> twp, tfp;
                std::vector<char> okv;
                for (int s0 = 0; s0 < nsim_tr;) {
                    const int B = std::min(TB, nsim_tr - s0);
                    twp.resize(static_cast<std::size_t>(B));
                    tfp.resize(static_cast<std::size_t>(B));
                    for (int b = 0; b < B; ++b) {
                        const int s2 = s0 + b;
                        std::uint64_t st =
                            stream_seed(options.seed ^ 0x77ACE717ULL,
                                        static_cast<std::uint64_t>(comp),
                                        static_cast<std::uint64_t>(s2));
                        Eigen::VectorXd& tw_b = t_tw[static_cast<std::size_t>(b)];
                        Eigen::VectorXd& tf_b = t_tf[static_cast<std::size_t>(b)];
                        tw_b = Eigen::VectorXd::Zero(N);
                        tf_b = Eigen::VectorXd::Zero(J);
                        for (std::size_t k = 0; k < n_py_sz; ++k) {
                            st = splitmix64(st);
                            const double g = (st >> 63) ? 1.0 : -1.0;
                            tw_b[sb.row_w[k]] += g;
                            tf_b[sb.row_f[k]] += g;
                        }
                        twp[static_cast<std::size_t>(b)] = &tw_b;
                        tfp[static_cast<std::size_t>(b)] = &tf_b;
                        t_c1w[static_cast<std::size_t>(b)].resize(N);
                        t_c1f[static_cast<std::size_t>(b)].resize(J);
                    }
                    solver.solve_K_multi(twp, tfp, t_c1w, t_c1f, okv, cg_iters,
                                         true);
                    for (int b = 0; b < B; ++b) {
                        if (!okv[static_cast<std::size_t>(b)]) {
                            res.converged = false;
                        }
                        apply_Aq(comp, t_c1w[static_cast<std::size_t>(b)],
                                 t_c1f[static_cast<std::size_t>(b)],
                                 t_aw[static_cast<std::size_t>(b)],
                                 t_af[static_cast<std::size_t>(b)]);
                        twp[static_cast<std::size_t>(b)] =
                            &t_aw[static_cast<std::size_t>(b)];
                        tfp[static_cast<std::size_t>(b)] =
                            &t_af[static_cast<std::size_t>(b)];
                        t_c2w[static_cast<std::size_t>(b)].resize(N);
                        t_c2f[static_cast<std::size_t>(b)].resize(J);
                    }
                    solver.solve_K_multi(twp, tfp, t_c2w, t_c2f, okv, cg_iters,
                                         true);
                    for (int b = 0; b < B; ++b) {
                        if (!okv[static_cast<std::size_t>(b)]) {
                            res.converged = false;
                        }
                        const Eigen::VectorXd& c2w_b =
                            t_c2w[static_cast<std::size_t>(b)];
                        const Eigen::VectorXd& c2f_b =
                            t_c2f[static_cast<std::size_t>(b)];
                        double tr_s = 0.0;
                        for (std::size_t k = 0; k < n_py_sz; ++k) {
                            const double v2 = c2w_b[sb.row_w[k]] + c2f_b[sb.row_f[k]];
                            tr_s += v2 * v2;
                        }
                        acc += tr_s;
                    }
                    s0 += B;
                }
                }();
                return acc / static_cast<double>(nsim_tr);
            }
            Eigen::VectorXd tw2(N), tf2(J), c1w(N), c1f(J), aw(N), af(J),
                c2w(N), c2f(J);
            for (int s2 = 0; s2 < nsim_tr; ++s2) {
                std::uint64_t st = stream_seed(options.seed ^ 0x77ACE717ULL,
                                               static_cast<std::uint64_t>(comp),
                                               static_cast<std::uint64_t>(s2));
                tw2.setZero();
                tf2.setZero();
                for (std::size_t k = 0; k < n_py_sz; ++k) {
                    st = splitmix64(st);
                    const double g = (st >> 63) ? 1.0 : -1.0;
                    tw2[sb.row_w[k]] += g;
                    tf2[sb.row_f[k]] += g;
                }
                if (!solver.solve_K(tw2, tf2, c1w, c1f, scw, scf, cg_iters,
                                    true)) {
                    res.converged = false;
                }
                apply_Aq(comp, c1w, c1f, aw, af);
                if (!solver.solve_K(aw, af, c2w, c2f, scw, scf, cg_iters,
                                    true)) {
                    res.converged = false;
                }
                double tr_s = 0.0;
                for (std::size_t k = 0; k < n_py_sz; ++k) {
                    const double v2 = c2w[sb.row_w[k]] + c2f[sb.row_f[k]];
                    tr_s += v2 * v2;
                }
                acc += tr_s;
            }
            return acc / static_cast<double>(nsim_tr);
        };

        static const char* kSeCompName[3] = {"var(psi)", "cov(alpha,psi)",
                                             "var(alpha)"};
        auto run_component = [&](int comp, const std::vector<double>& bases,
                                 double& theta_out, double& se_out) {
            vprog.say("component SE: %s (%d sims%s)...", kSeCompName[comp],
                      options.se_nsim,
                      do_ci ? " + eigen diagnostics/AM CI" : "");
            // theta (leave_out_COMPLETE convention)
            double corr_sum = 0.0;
            Eigen::VectorXd sum_y_m = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(M));
            for (std::size_t k = 0; k < n_py_sz; ++k) {
                sum_y_m[sb.row_match[k]] += ystar[static_cast<Eigen::Index>(k)];
            }
            for (std::size_t m = 0; m < M; ++m) {
                const double b_m = bases[m];
                if (b_m == 0.0) continue;
                const double T_m = match_level ? static_cast<double>(sb.m_cnt[m]) : 1.0;
                double s_eta_h;
                if (match_level) {
                    s_eta_h = sum_eta_m[static_cast<Eigen::Index>(m)] *
                              (1.0 + T_m * block_gain(static_cast<int>(m)));
                    corr_sum += b_m * sum_y_m[static_cast<Eigen::Index>(m)] * s_eta_h;
                } else {
                    // handled per obs below
                }
            }
            if (!match_level) {
                for (std::size_t k = 0; k < n_py_sz; ++k) {
                    corr_sum += bases[static_cast<std::size_t>(sb.row_match[k])] *
                                ystar[static_cast<Eigen::Index>(k)] *
                                eta_h[static_cast<Eigen::Index>(k)];
                }
            }
            double plug = 0.0;
            if (comp == 0) plug = var_psi_pi;
            if (comp == 1) plug = cov_pi;
            if (comp == 2) plug = var_alpha_pi;
            theta_out = plug - corr_sum / NTd;

            // sigma-tilde for this component
            const std::vector<double> sig_t = options.se_sigma_lowess
                                                  ? lowess_sigma(bases)
                                                  : binned_sigma(bases);
            prof_.mark("se_sigma_fit");

            // A_b and By
            tw_se.setZero();
            tf_se.setZero();
            if (comp == 0) {
                for (int f2 = 0; f2 < J; ++f2)
                    tf_se[f2] = solver.Df[f2] * (psi[f2] - psi_bar_se);
            } else if (comp == 2) {
                for (int w2 = 0; w2 < N; ++w2)
                    tw_se[w2] = solver.Dw[w2] * (alpha[w2] - alpha_bar_se);
            } else {
                // A_b = [0.5 D'(fe - mean fe); 0.5 S'F'(pe - mean pe)]
                for (std::size_t m = 0; m < M; ++m) {
                    const double c = solver.m_c[m];
                    tw_se[sb.m_w[m]] += 0.5 * c * (psi[sb.m_f[m]] - psi_bar_se);
                    tf_se[sb.m_f[m]] += 0.5 * c * (alpha[sb.m_w[m]] - alpha_bar_se);
                }
            }
            Eigen::VectorXd By(static_cast<Eigen::Index>(n_py_sz));

            // xi: u = Lambda_B y (block), ydx = (I-Lambda_P)^{-1} u,
            // xi = ydx - X (K^{-1} X' ydx). ydx does not depend on the A_b
            // solve, so with se_block >= 1 the two independent solves go
            // through the batched multi-RHS solver as one two-lane call
            // (per lane identical to the sequential solve_K sequence).
            Eigen::VectorXd ydx(static_cast<Eigen::Index>(n_py_sz));
            if (match_level) {
                for (std::size_t k = 0; k < n_py_sz; ++k) {
                    const int m = sb.row_match[k];
                    const double u = bases[static_cast<std::size_t>(m)] *
                                     sum_y_m[static_cast<Eigen::Index>(m)];
                    const double T_m = static_cast<double>(sb.m_cnt[static_cast<std::size_t>(m)]);
                    const double den = 1.0 - T_m * bp[static_cast<std::size_t>(m)];
                    ydx[static_cast<Eigen::Index>(k)] =
                        (bases[static_cast<std::size_t>(m)] == 0.0)
                            ? 0.0
                            : u / (den > 1e-12 ? den : 1.0);
                }
            } else {
                for (std::size_t k = 0; k < n_py_sz; ++k) {
                    const int m = sb.row_match[k];
                    const double den = 1.0 - bp[static_cast<std::size_t>(m)];
                    ydx[static_cast<Eigen::Index>(k)] =
                        bases[static_cast<std::size_t>(m)] *
                        ystar[static_cast<Eigen::Index>(k)] /
                        (den > 1e-12 ? den : 1.0);
                }
            }
            if (se_block >= 1) {
                [&]() XHDFE_AKM_OUTLINE {
                std::vector<Eigen::VectorXd> p_tw(2), p_tf(2), p_zw(2), p_zf(2);
                p_tw[0] = tw_se;
                p_tf[0] = tf_se;
                p_tw[1] = Eigen::VectorXd::Zero(N);
                p_tf[1] = Eigen::VectorXd::Zero(J);
                for (std::size_t k = 0; k < n_py_sz; ++k) {
                    p_tw[1][sb.row_w[k]] += ydx[static_cast<Eigen::Index>(k)];
                    p_tf[1][sb.row_f[k]] += ydx[static_cast<Eigen::Index>(k)];
                }
                for (int c = 0; c < 2; ++c) {
                    p_zw[static_cast<std::size_t>(c)].resize(N);
                    p_zf[static_cast<std::size_t>(c)].resize(J);
                }
                std::vector<const Eigen::VectorXd*> twp{&p_tw[0], &p_tw[1]};
                std::vector<const Eigen::VectorXd*> tfp{&p_tf[0], &p_tf[1]};
                std::vector<char> okv;
                solver.solve_K_multi(twp, tfp, p_zw, p_zf, okv, cg_iters, true);
                if (!okv[0]) {
                    res.converged = false;
                    res.notes += "SE solve (A_b) did not converge. ";
                }
                if (!okv[1]) {
                    res.converged = false;
                    res.notes += "SE solve (xi) did not converge. ";
                }
                for (std::size_t k = 0; k < n_py_sz; ++k) {
                    By[static_cast<Eigen::Index>(k)] =
                        p_zw[0][sb.row_w[k]] + p_zf[0][sb.row_f[k]];
                }
                // the SUM loop and the sims below read the xi solution from
                // zw_se/zf_se exactly like the sequential path
                zw_se.swap(p_zw[1]);
                zf_se.swap(p_zf[1]);
                }();
            } else {
                if (!solver.solve_K(tw_se, tf_se, zw_se, zf_se, scw, scf, cg_iters, true)) {
                    res.converged = false;
                    res.notes += "SE solve (A_b) did not converge. ";
                }
                for (std::size_t k = 0; k < n_py_sz; ++k) {
                    By[static_cast<Eigen::Index>(k)] =
                        zw_se[sb.row_w[k]] + zf_se[sb.row_f[k]];
                }
                tw_se.setZero();
                tf_se.setZero();
                for (std::size_t k = 0; k < n_py_sz; ++k) {
                    tw_se[sb.row_w[k]] += ydx[static_cast<Eigen::Index>(k)];
                    tf_se[sb.row_f[k]] += ydx[static_cast<Eigen::Index>(k)];
                }
                if (!solver.solve_K(tw_se, tf_se, zw_se, zf_se, scw, scf, cg_iters, true)) {
                    res.converged = false;
                    res.notes += "SE solve (xi) did not converge. ";
                }
            }
            double SUM = 0.0;
            Eigen::VectorXd sum_etah_m = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(M));
            for (std::size_t k = 0; k < n_py_sz; ++k) {
                sum_etah_m[sb.row_match[k]] += eta_h[static_cast<Eigen::Index>(k)];
            }
            for (std::size_t k = 0; k < n_py_sz; ++k) {
                const int m = sb.row_match[k];
                const double lam_eta =
                    match_level ? bases[static_cast<std::size_t>(m)] *
                                      sum_etah_m[static_cast<Eigen::Index>(m)]
                                : bases[static_cast<std::size_t>(m)] *
                                      eta_h[static_cast<Eigen::Index>(k)];
                const double xi = ydx[static_cast<Eigen::Index>(k)] -
                                  (zw_se[sb.row_w[k]] + zf_se[sb.row_f[k]]);
                const double W = By[static_cast<Eigen::Index>(k)] -
                                 0.5 * (lam_eta + xi);
                SUM += W * W * sig_t[k];
            }
            prof_.mark("se_ab_xi");

            // ---- q=1 (Andrews-Mikusheva) preparation --------------------
            // eigAux + DO_R1 of leave_out_estimation_two_way: top pencil
            // eigenpairs, x1bar = X q1 (unit norm), Lambda_B2 = Lambda_B -
            // diag(lambda_1 x1bar^2), W_2 and the Sigma_1 pieces.
            double lam3[3] = {0.0, 0.0, 0.0};
            double lam1 = 0.0, trace_est = 0.0, b1 = 0.0;
            double cov11 = 0.0, cov12 = 0.0, sum2 = 0.0;
            Eigen::VectorXd x1bar, W2vec;
            std::vector<double> sims2_re, sims2_im;
            if (do_ci) {
                Eigen::VectorXd q1w(N), q1f(J);
                pencil_eigs(comp, lam3, q1w, q1f);
                prof_.mark("eig_pencil");
                vprog.say("eigen diagnostics: subspace iteration done; "
                          "Hutchinson trace (%d draws)...",
                          options.eig_trace_nsim);
                lam1 = lam3[0];
                trace_est = trace_atilde_sqr(comp);
                prof_.mark("eig_trace");
                vprog.say("eigen diagnostics: Hutchinson trace done");
                x1bar.resize(static_cast<Eigen::Index>(n_py_sz));
                double nrm2 = 0.0;
                for (std::size_t k = 0; k < n_py_sz; ++k) {
                    const double v2 = q1w[sb.row_w[k]] + q1f[sb.row_f[k]];
                    x1bar[static_cast<Eigen::Index>(k)] = v2;
                    nrm2 += v2 * v2;
                }
                x1bar /= std::sqrt(nrm2);
                for (std::size_t k = 0; k < n_py_sz; ++k) {
                    b1 += x1bar[static_cast<Eigen::Index>(k)] *
                          ystar[static_cast<Eigen::Index>(k)];
                }
                // u = Lambda_B2 y (no longer block-constant: general
                // (I-Lambda_P)^{-1} block form u + gain (1'u))
                Eigen::VectorXd u(static_cast<Eigen::Index>(n_py_sz));
                Eigen::VectorXd sum_u_m =
                    Eigen::VectorXd::Zero(static_cast<Eigen::Index>(M));
                for (std::size_t k = 0; k < n_py_sz; ++k) {
                    const int m = sb.row_match[k];
                    const double x2 = x1bar[static_cast<Eigen::Index>(k)] *
                                      x1bar[static_cast<Eigen::Index>(k)];
                    const double blk =
                        match_level
                            ? bases[static_cast<std::size_t>(m)] *
                                  sum_y_m[static_cast<Eigen::Index>(m)]
                            : bases[static_cast<std::size_t>(m)] *
                                  ystar[static_cast<Eigen::Index>(k)];
                    u[static_cast<Eigen::Index>(k)] =
                        blk - lam1 * x2 * ystar[static_cast<Eigen::Index>(k)];
                    sum_u_m[m] += u[static_cast<Eigen::Index>(k)];
                }
                Eigen::VectorXd ydx2(static_cast<Eigen::Index>(n_py_sz));
                if (match_level) {
                    for (std::size_t k = 0; k < n_py_sz; ++k) {
                        const int m = sb.row_match[k];
                        ydx2[static_cast<Eigen::Index>(k)] =
                            u[static_cast<Eigen::Index>(k)] +
                            block_gain(m) * sum_u_m[m];
                    }
                } else {
                    for (std::size_t k = 0; k < n_py_sz; ++k) {
                        const int m = sb.row_match[k];
                        const double den =
                            1.0 - bp[static_cast<std::size_t>(m)];
                        ydx2[static_cast<Eigen::Index>(k)] =
                            u[static_cast<Eigen::Index>(k)] /
                            (den > 1e-12 ? den : 1.0);
                    }
                }
                tw_se.setZero();
                tf_se.setZero();
                for (std::size_t k = 0; k < n_py_sz; ++k) {
                    tw_se[sb.row_w[k]] += ydx2[static_cast<Eigen::Index>(k)];
                    tf_se[sb.row_f[k]] += ydx2[static_cast<Eigen::Index>(k)];
                }
                if (!solver.solve_K(tw_se, tf_se, zw_se, zf_se, scw, scf,
                                    cg_iters, true)) {
                    res.converged = false;
                    res.notes += "CI solve (xi2) did not converge. ";
                }
                W2vec.resize(static_cast<Eigen::Index>(n_py_sz));
                for (std::size_t k = 0; k < n_py_sz; ++k) {
                    const int m = sb.row_match[k];
                    const double x2 = x1bar[static_cast<Eigen::Index>(k)] *
                                      x1bar[static_cast<Eigen::Index>(k)];
                    const double lam_eta2 =
                        (match_level
                             ? bases[static_cast<std::size_t>(m)] *
                                   sum_etah_m[static_cast<Eigen::Index>(m)]
                             : bases[static_cast<std::size_t>(m)] *
                                   eta_h[static_cast<Eigen::Index>(k)]) -
                        lam1 * x2 * eta_h[static_cast<Eigen::Index>(k)];
                    const double xi2 =
                        ydx2[static_cast<Eigen::Index>(k)] -
                        (zw_se[sb.row_w[k]] + zf_se[sb.row_f[k]]);
                    const double first_piece =
                        By[static_cast<Eigen::Index>(k)] -
                        lam1 * x1bar[static_cast<Eigen::Index>(k)] * b1;
                    const double W2 = first_piece - 0.5 * (lam_eta2 + xi2);
                    W2vec[static_cast<Eigen::Index>(k)] = W2;
                    cov11 += x2 * sig_t[k];
                    cov12 += x1bar[static_cast<Eigen::Index>(k)] * sig_t[k] * W2;
                    sum2 += W2 * W2 * sig_t[k];
                }
                cov12 = 2.0 * cov12 / NTd;
                sims2_re.assign(static_cast<std::size_t>(options.se_nsim), 0.0);
                sims2_im.assign(static_cast<std::size_t>(options.se_nsim), 0.0);
                prof_.mark("cov_r1");
            }

            // simulations for the quadratic part. Oracle-faithful complex
            // semantics: negative sigma-tilde gives v = n*sqrt(sigma) with an
            // imaginary part (MATLAB proceeds in complex arithmetic and
            // var() of the complex sims is var(Re) + var(Im)); we expand the
            // bilinear forms in (v_re, v_im) with real solves.
            const int nsim = options.se_nsim;
            std::vector<double> sims_re(static_cast<std::size_t>(nsim));
            std::vector<double> sims_im(static_cast<std::size_t>(nsim));
            Eigen::VectorXd vre(static_cast<Eigen::Index>(n_py_sz));
            Eigen::VectorXd vim(static_cast<Eigen::Index>(n_py_sz));
            Eigen::VectorXd zw_re(N), zf_re(J), zw_im(N), zf_im(J);
            Eigen::VectorXd sum_m_a(static_cast<Eigen::Index>(M)),
                sum_m_b(static_cast<Eigen::Index>(M));
            bool any_imag_global = false;
            // bilinear pieces given the two solves:
            const auto quad_sub = [&](const Eigen::VectorXd& zwa, const Eigen::VectorXd& zfa,
                                      const Eigen::VectorXd& zwb, const Eigen::VectorXd& zfb) {
                double s1 = 0, s2a = 0, s2b = 0, s3 = 0, s4a = 0, s4b = 0;
                if (comp == 0) {
                    for (int f2 = 0; f2 < J; ++f2) {
                        s1 += solver.Df[f2] * zfa[f2] * zfb[f2];
                        s2a += solver.Df[f2] * zfa[f2];
                        s2b += solver.Df[f2] * zfb[f2];
                    }
                    return s1 - s2a * s2b / NTd;
                }
                if (comp == 2) {
                    for (int w2 = 0; w2 < N; ++w2) {
                        s3 += solver.Dw[w2] * zwa[w2] * zwb[w2];
                        s4a += solver.Dw[w2] * zwa[w2];
                        s4b += solver.Dw[w2] * zwb[w2];
                    }
                    return s3 - s4a * s4b / NTd;
                }
                // non-symmetric R(a, b) = sum centered(D zw_a) centered(F zf_b)
                double cross = 0.0;
                for (std::size_t m2 = 0; m2 < M; ++m2) {
                    cross += solver.m_c[m2] * zwa[sb.m_w[m2]] * zfb[sb.m_f[m2]];
                }
                for (int w2 = 0; w2 < N; ++w2) {
                    s4a += solver.Dw[w2] * zwa[w2];
                }
                for (int f2 = 0; f2 < J; ++f2) {
                    s2b += solver.Df[f2] * zfb[f2];
                }
                (void)s2a;
                (void)s4b;
                return cross - s4a * s2b / NTd;
            };
            // dot part, non-symmetric: G(a, b) = a' Lambda_B (I-Lambda_P)^{-1} (b - X z_b)
            const auto quad_dot = [&](const Eigen::VectorXd& va, const Eigen::VectorXd& vb,
                                      const Eigen::VectorXd& zwb, const Eigen::VectorXd& zfb) {
                double dot = 0.0;
                if (match_level) {
                    sum_m_a.setZero();
                    sum_m_b.setZero();
                    for (std::size_t k = 0; k < n_py_sz; ++k) {
                        const int m2 = sb.row_match[k];
                        sum_m_a[m2] += va[static_cast<Eigen::Index>(k)];
                        sum_m_b[m2] += vb[static_cast<Eigen::Index>(k)] -
                                       (zwb[sb.row_w[k]] + zfb[sb.row_f[k]]);
                    }
                    for (std::size_t m2 = 0; m2 < M; ++m2) {
                        if (bases[m2] == 0.0) continue;
                        const double T_m = static_cast<double>(sb.m_cnt[m2]);
                        const double gain = 1.0 + T_m * block_gain(static_cast<int>(m2));
                        dot += bases[m2] * sum_m_a[static_cast<Eigen::Index>(m2)] *
                               sum_m_b[static_cast<Eigen::Index>(m2)] * gain;
                    }
                } else {
                    for (std::size_t k = 0; k < n_py_sz; ++k) {
                        const int m2 = sb.row_match[k];
                        if (bases[static_cast<std::size_t>(m2)] == 0.0) continue;
                        const double den = 1.0 - bp[static_cast<std::size_t>(m2)];
                        const double rb = (vb[static_cast<Eigen::Index>(k)] -
                                           (zwb[sb.row_w[k]] + zfb[sb.row_f[k]])) /
                                          (den > 1e-12 ? den : 1.0);
                        dot += bases[static_cast<std::size_t>(m2)] *
                               va[static_cast<Eigen::Index>(k)] * rb;
                    }
                }
                return dot;
            };
            // (I-Lambda_P)^{-1}(v - X z) per observation (general block
            // form; needed for the diagonal part of Lambda_B2 in sims2)
            Eigen::VectorXd auxfull_re, auxfull_im, sum_r_m;
            if (do_ci) {
                auxfull_re.resize(static_cast<Eigen::Index>(n_py_sz));
                auxfull_im.resize(static_cast<Eigen::Index>(n_py_sz));
                sum_r_m.resize(static_cast<Eigen::Index>(M));
            }
            const auto build_auxfull = [&](const Eigen::VectorXd& vb,
                                           const Eigen::VectorXd& zwb,
                                           const Eigen::VectorXd& zfb,
                                           Eigen::VectorXd& out) {
                if (match_level) {
                    sum_r_m.setZero();
                    for (std::size_t k = 0; k < n_py_sz; ++k) {
                        const double r = vb[static_cast<Eigen::Index>(k)] -
                                         (zwb[sb.row_w[k]] + zfb[sb.row_f[k]]);
                        out[static_cast<Eigen::Index>(k)] = r;
                        sum_r_m[sb.row_match[k]] += r;
                    }
                    for (std::size_t k = 0; k < n_py_sz; ++k) {
                        const int m2 = sb.row_match[k];
                        out[static_cast<Eigen::Index>(k)] +=
                            block_gain(m2) * sum_r_m[m2];
                    }
                } else {
                    for (std::size_t k = 0; k < n_py_sz; ++k) {
                        const int m2 = sb.row_match[k];
                        const double den =
                            1.0 - bp[static_cast<std::size_t>(m2)];
                        out[static_cast<Eigen::Index>(k)] =
                            (vb[static_cast<Eigen::Index>(k)] -
                             (zwb[sb.row_w[k]] + zfb[sb.row_f[k]])) /
                            (den > 1e-12 ? den : 1.0);
                    }
                }
            };
            const auto diag2 = [&](const Eigen::VectorXd& va,
                                   const Eigen::VectorXd& auxb) {
                double acc = 0.0;
                for (std::size_t k = 0; k < n_py_sz; ++k) {
                    acc += x1bar[static_cast<Eigen::Index>(k)] *
                           x1bar[static_cast<Eigen::Index>(k)] *
                           va[static_cast<Eigen::Index>(k)] *
                           auxb[static_cast<Eigen::Index>(k)];
                }
                return acc;
            };
            // Sim-block batching (se_block, default 8; XHDFE_AKM_SE_BLOCK):
            // the nsim draws are independent with deterministic per-sim
            // seeds, so a block's re (and, on the complex-sigma path, im)
            // solves all go through the batched multi-RHS solver in one
            // call; per sim the draw stream, the scatters and every
            // post-solve scalar/vector reduction keep the exact sequential
            // sequences in ascending sim order, so results are identical for
            // ANY block size >= 1 and ANY thread count (2.14.0 JLA
            // guarantee). Extra memory is the per-lane person-year draw
            // vectors: se_block * n * 8 bytes (2x when the component has
            // negative sigma-tilde); reduce XHDFE_AKM_SE_BLOCK if tight.
            // XHDFE_AKM_SE_BLOCK=0 keeps the sequential loop verbatim.
            vprog.say("component SE: %s setup done; starting %d simulations...",
                      kSeCompName[comp], nsim);
            const auto se_sims_t0 = std::chrono::steady_clock::now();
            if (se_block >= 1) {
                [&]() XHDFE_AKM_OUTLINE {
                const int SB = se_block;
                bool comp_has_neg = false;
                for (std::size_t k = 0; k < n_py_sz; ++k) {
                    if (sig_t[k] < 0.0) {
                        comp_has_neg = true;
                        break;
                    }
                }
                std::vector<Eigen::VectorXd> vre_l(static_cast<std::size_t>(SB));
                std::vector<Eigen::VectorXd> vim_l(static_cast<std::size_t>(SB));
                std::vector<Eigen::VectorXd> s_tw(static_cast<std::size_t>(2 * SB));
                std::vector<Eigen::VectorXd> s_tf(static_cast<std::size_t>(2 * SB));
                std::vector<Eigen::VectorXd> s_zw(static_cast<std::size_t>(2 * SB));
                std::vector<Eigen::VectorXd> s_zf(static_cast<std::size_t>(2 * SB));
                std::vector<char> imag_l(static_cast<std::size_t>(SB));
                std::vector<int> lane_im(static_cast<std::size_t>(SB));
                std::vector<const Eigen::VectorXd*> twp, tfp;
                std::vector<char> okv;
                for (int s0 = 0; s0 < nsim;) {
                    const int B = std::min(SB, nsim - s0);
                    int nl = B;
                    // --- per-sim draws + scatters (legacy sequences) -------
                    for (int b = 0; b < B; ++b) {
                        const int sidx = s0 + b;
                        std::uint64_t st =
                            stream_seed(options.seed ^ 0x5EEDC0FFEEULL,
                                        static_cast<std::uint64_t>(comp),
                                        static_cast<std::uint64_t>(sidx));
                        bool any_imag = false;
                        Eigen::VectorXd& vre_b = vre_l[static_cast<std::size_t>(b)];
                        vre_b.resize(static_cast<Eigen::Index>(n_py_sz));
                        if (comp_has_neg) {
                            Eigen::VectorXd& vim_b =
                                vim_l[static_cast<std::size_t>(b)];
                            vim_b.resize(static_cast<Eigen::Index>(n_py_sz));
                            for (std::size_t k = 0; k < n_py_sz; ++k) {
                                const double nk = normal_from_stream(st);
                                if (sig_t[k] >= 0.0) {
                                    vre_b[static_cast<Eigen::Index>(k)] =
                                        nk * std::sqrt(sig_t[k]);
                                    vim_b[static_cast<Eigen::Index>(k)] = 0.0;
                                } else {
                                    vre_b[static_cast<Eigen::Index>(k)] = 0.0;
                                    vim_b[static_cast<Eigen::Index>(k)] =
                                        nk * std::sqrt(-sig_t[k]);
                                    any_imag = true;
                                }
                            }
                        } else {
                            // no negative sigma-tilde anywhere: the
                            // sequential loop writes vim = 0 and never reads
                            // it; identical vre values, no vim lane needed.
                            for (std::size_t k = 0; k < n_py_sz; ++k) {
                                const double nk = normal_from_stream(st);
                                vre_b[static_cast<Eigen::Index>(k)] =
                                    nk * std::sqrt(sig_t[k]);
                            }
                        }
                        imag_l[static_cast<std::size_t>(b)] = any_imag ? 1 : 0;
                        Eigen::VectorXd& tw_b = s_tw[static_cast<std::size_t>(b)];
                        Eigen::VectorXd& tf_b = s_tf[static_cast<std::size_t>(b)];
                        tw_b = Eigen::VectorXd::Zero(N);
                        tf_b = Eigen::VectorXd::Zero(J);
                        for (std::size_t k = 0; k < n_py_sz; ++k) {
                            tw_b[sb.row_w[k]] += vre_b[static_cast<Eigen::Index>(k)];
                            tf_b[sb.row_f[k]] += vre_b[static_cast<Eigen::Index>(k)];
                        }
                        if (any_imag) {
                            const Eigen::VectorXd& vim_b =
                                vim_l[static_cast<std::size_t>(b)];
                            lane_im[static_cast<std::size_t>(b)] = nl;
                            Eigen::VectorXd& twi = s_tw[static_cast<std::size_t>(nl)];
                            Eigen::VectorXd& tfi = s_tf[static_cast<std::size_t>(nl)];
                            twi = Eigen::VectorXd::Zero(N);
                            tfi = Eigen::VectorXd::Zero(J);
                            for (std::size_t k = 0; k < n_py_sz; ++k) {
                                twi[sb.row_w[k]] += vim_b[static_cast<Eigen::Index>(k)];
                                tfi[sb.row_f[k]] += vim_b[static_cast<Eigen::Index>(k)];
                            }
                            ++nl;
                        } else {
                            lane_im[static_cast<std::size_t>(b)] = -1;
                        }
                    }
                    // --- one batched multi-RHS call for the whole block ----
                    twp.resize(static_cast<std::size_t>(nl));
                    tfp.resize(static_cast<std::size_t>(nl));
                    for (int l = 0; l < nl; ++l) {
                        twp[static_cast<std::size_t>(l)] = &s_tw[static_cast<std::size_t>(l)];
                        tfp[static_cast<std::size_t>(l)] = &s_tf[static_cast<std::size_t>(l)];
                        s_zw[static_cast<std::size_t>(l)].resize(N);
                        s_zf[static_cast<std::size_t>(l)].resize(J);
                    }
                    solver.solve_K_multi(twp, tfp, s_zw, s_zf, okv, cg_iters, true);
                    // --- per-sim post-solve reductions, ascending sidx -----
                    for (int b = 0; b < B; ++b) {
                        const int sidx = s0 + b;
                        const bool any_imag =
                            imag_l[static_cast<std::size_t>(b)] != 0;
                        any_imag_global = any_imag_global || any_imag;
                        if (!okv[static_cast<std::size_t>(b)]) {
                            res.converged = false;
                        }
                        const Eigen::VectorXd& vre_b = vre_l[static_cast<std::size_t>(b)];
                        const Eigen::VectorXd& vim_b = vim_l[static_cast<std::size_t>(b)];
                        const Eigen::VectorXd& zw_re_b = s_zw[static_cast<std::size_t>(b)];
                        const Eigen::VectorXd& zf_re_b = s_zf[static_cast<std::size_t>(b)];
                        const Eigen::VectorXd* zwi = nullptr;
                        const Eigen::VectorXd* zfi = nullptr;
                        if (any_imag) {
                            const int li = lane_im[static_cast<std::size_t>(b)];
                            if (!okv[static_cast<std::size_t>(li)]) {
                                res.converged = false;
                            }
                            zwi = &s_zw[static_cast<std::size_t>(li)];
                            zfi = &s_zf[static_cast<std::size_t>(li)];
                        }
                        // conjugate semantics (MATLAB ' and complex cov):
                        // S_re = [R(re,re)+R(im,im)] - [G(re,re)+G(im,im)]
                        // S_im = [R(re,im)-R(im,re)] - [G(re,im)-G(im,re)]
                        const double Gd_rr = quad_dot(vre_b, vre_b, zw_re_b, zf_re_b);
                        double Gd_ii = 0.0, Gd_ri = 0.0, Gd_ir = 0.0;
                        double S_re = quad_sub(zw_re_b, zf_re_b, zw_re_b, zf_re_b) - Gd_rr;
                        double S_im = 0.0;
                        if (any_imag) {
                            Gd_ii = quad_dot(vim_b, vim_b, *zwi, *zfi);
                            Gd_ri = quad_dot(vre_b, vim_b, *zwi, *zfi);
                            Gd_ir = quad_dot(vim_b, vre_b, zw_re_b, zf_re_b);
                            S_re += quad_sub(*zwi, *zfi, *zwi, *zfi) - Gd_ii;
                            S_im = (quad_sub(zw_re_b, zf_re_b, *zwi, *zfi) -
                                    quad_sub(*zwi, *zfi, zw_re_b, zf_re_b)) -
                                   (Gd_ri - Gd_ir);
                        }
                        sims_re[static_cast<std::size_t>(sidx)] = S_re;
                        sims_im[static_cast<std::size_t>(sidx)] = S_im;
                        if (do_ci) {
                            // aux_SIM2 = -v' Lambda_B2 aux - lambda_1
                            // (v'x1bar)(x1bar'v); G2(a,b) = G(a,b) -
                            // lambda_1 d2(a,b), conjugate expansion as G.
                            build_auxfull(vre_b, zw_re_b, zf_re_b, auxfull_re);
                            const double dx_re = x1bar.dot(vre_b);
                            double s2_re, s2_im;
                            if (any_imag) {
                                build_auxfull(vim_b, *zwi, *zfi, auxfull_im);
                                const double dx_im = x1bar.dot(vim_b);
                                const double G2_rr = Gd_rr - lam1 * diag2(vre_b, auxfull_re);
                                const double G2_ii = Gd_ii - lam1 * diag2(vim_b, auxfull_im);
                                const double G2_ri = Gd_ri - lam1 * diag2(vre_b, auxfull_im);
                                const double G2_ir = Gd_ir - lam1 * diag2(vim_b, auxfull_re);
                                s2_re = -(G2_rr + G2_ii) -
                                        lam1 * (dx_re * dx_re + dx_im * dx_im);
                                s2_im = -(G2_ri - G2_ir);
                            } else {
                                const double G2_rr = Gd_rr - lam1 * diag2(vre_b, auxfull_re);
                                s2_re = -G2_rr - lam1 * dx_re * dx_re;
                                s2_im = 0.0;
                            }
                            sims2_re[static_cast<std::size_t>(sidx)] = s2_re;
                            sims2_im[static_cast<std::size_t>(sidx)] = s2_im;
                        }
                    }
                    // As for JLA, include all post-solve reductions in the
                    // completed-simulation count so elapsed time and ETA
                    // describe the full unit of work seen by the user.
                    vprog.tick("SE sims", s0 + B, nsim, se_sims_t0);
                    s0 += B;
                }
                }();
            } else {
            for (int sidx = 0; sidx < nsim; ++sidx) {
                std::uint64_t st = stream_seed(options.seed ^ 0x5EEDC0FFEEULL,
                                               static_cast<std::uint64_t>(comp),
                                               static_cast<std::uint64_t>(sidx));
                bool any_imag = false;
                for (std::size_t k = 0; k < n_py_sz; ++k) {
                    const double nk = normal_from_stream(st);
                    if (sig_t[k] >= 0.0) {
                        vre[static_cast<Eigen::Index>(k)] = nk * std::sqrt(sig_t[k]);
                        vim[static_cast<Eigen::Index>(k)] = 0.0;
                    } else {
                        vre[static_cast<Eigen::Index>(k)] = 0.0;
                        vim[static_cast<Eigen::Index>(k)] = nk * std::sqrt(-sig_t[k]);
                        any_imag = true;
                    }
                }
                any_imag_global = any_imag_global || any_imag;
                tw_se.setZero();
                tf_se.setZero();
                for (std::size_t k = 0; k < n_py_sz; ++k) {
                    tw_se[sb.row_w[k]] += vre[static_cast<Eigen::Index>(k)];
                    tf_se[sb.row_f[k]] += vre[static_cast<Eigen::Index>(k)];
                }
                if (!solver.solve_K(tw_se, tf_se, zw_re, zf_re, scw, scf, cg_iters, true)) {
                    res.converged = false;
                }
                if (any_imag) {
                    tw_se.setZero();
                    tf_se.setZero();
                    for (std::size_t k = 0; k < n_py_sz; ++k) {
                        tw_se[sb.row_w[k]] += vim[static_cast<Eigen::Index>(k)];
                        tf_se[sb.row_f[k]] += vim[static_cast<Eigen::Index>(k)];
                    }
                    if (!solver.solve_K(tw_se, tf_se, zw_im, zf_im, scw, scf, cg_iters, true)) {
                        res.converged = false;
                    }
                } else {
                    zw_im.setZero();
                    zf_im.setZero();
                }
                // conjugate semantics (MATLAB ' and complex cov):
                // S_re = [R(re,re)+R(im,im)] - [G(re,re)+G(im,im)]
                // S_im = [R(re,im)-R(im,re)] - [G(re,im)-G(im,re)]
                const double Gd_rr = quad_dot(vre, vre, zw_re, zf_re);
                double Gd_ii = 0.0, Gd_ri = 0.0, Gd_ir = 0.0;
                double S_re = quad_sub(zw_re, zf_re, zw_re, zf_re) - Gd_rr;
                double S_im = 0.0;
                if (any_imag) {
                    Gd_ii = quad_dot(vim, vim, zw_im, zf_im);
                    Gd_ri = quad_dot(vre, vim, zw_im, zf_im);
                    Gd_ir = quad_dot(vim, vre, zw_re, zf_re);
                    S_re += quad_sub(zw_im, zf_im, zw_im, zf_im) - Gd_ii;
                    S_im = (quad_sub(zw_re, zf_re, zw_im, zf_im) -
                            quad_sub(zw_im, zf_im, zw_re, zf_re)) -
                           (Gd_ri - Gd_ir);
                }
                sims_re[static_cast<std::size_t>(sidx)] = S_re;
                sims_im[static_cast<std::size_t>(sidx)] = S_im;
                if (do_ci) {
                    // aux_SIM2 = -v' Lambda_B2 aux - lambda_1 (v'x1bar)(x1bar'v)
                    // (the constant bias_part drops in the variance);
                    // G2(a,b) = G(a,b) - lambda_1 d2(a,b) with the same
                    // conjugate expansion as G.
                    build_auxfull(vre, zw_re, zf_re, auxfull_re);
                    const double dx_re = x1bar.dot(vre);
                    double s2_re, s2_im;
                    if (any_imag) {
                        build_auxfull(vim, zw_im, zf_im, auxfull_im);
                        const double dx_im = x1bar.dot(vim);
                        const double G2_rr = Gd_rr - lam1 * diag2(vre, auxfull_re);
                        const double G2_ii = Gd_ii - lam1 * diag2(vim, auxfull_im);
                        const double G2_ri = Gd_ri - lam1 * diag2(vre, auxfull_im);
                        const double G2_ir = Gd_ir - lam1 * diag2(vim, auxfull_re);
                        s2_re = -(G2_rr + G2_ii) -
                                lam1 * (dx_re * dx_re + dx_im * dx_im);
                        s2_im = -(G2_ri - G2_ir);
                    } else {
                        const double G2_rr = Gd_rr - lam1 * diag2(vre, auxfull_re);
                        s2_re = -G2_rr - lam1 * dx_re * dx_re;
                        s2_im = 0.0;
                    }
                    sims2_re[static_cast<std::size_t>(sidx)] = s2_re;
                    sims2_im[static_cast<std::size_t>(sidx)] = s2_im;
                }
                // XHDFE_AKM_SE_BLOCK=0 is the compatibility path.  It must
                // remain observable too; otherwise verbose silently loses
                // its most useful progress counter in that supported mode.
                vprog.tick("SE sims", sidx + 1, nsim, se_sims_t0);
            }
            }
            (void)any_imag_global;
            prof_.mark("se_sims");
            double mre = 0.0, mim = 0.0;
            for (int t2 = 0; t2 < nsim; ++t2) {
                mre += sims_re[static_cast<std::size_t>(t2)];
                mim += sims_im[static_cast<std::size_t>(t2)];
            }
            mre /= nsim;
            mim /= nsim;
            double svar = 0.0;
            for (int t2 = 0; t2 < nsim; ++t2) {
                const double dre = sims_re[static_cast<std::size_t>(t2)] - mre;
                const double dim = sims_im[static_cast<std::size_t>(t2)] - mim;
                svar += dre * dre + dim * dim;
            }
            svar /= static_cast<double>(nsim - 1);
            const double se_numer = 4.0 * SUM - svar;
            if (!hdfe::detail::ieee_finite(se_numer)) {
                se_out = kNaN;
                res.notes += std::string("warning: simulated variance estimate for ") +
                             kSeCompName[comp] +
                             " was non-finite; its component SE is missing. ";
            } else {
                se_out = std::sqrt(std::max(0.0, se_numer)) / NTd;
                if (se_numer < 0.0) {
                    res.notes += std::string("warning: simulated variance estimate for ") +
                                 kSeCompName[comp] +
                                 " was negative; its component SE was truncated to zero. ";
                }
            }

            if (do_ci) {
                double m2re = 0.0, m2im = 0.0;
                for (int t2 = 0; t2 < nsim; ++t2) {
                    m2re += sims2_re[static_cast<std::size_t>(t2)];
                    m2im += sims2_im[static_cast<std::size_t>(t2)];
                }
                m2re /= nsim;
                m2im /= nsim;
                double second_bit = 0.0;
                for (int t2 = 0; t2 < nsim; ++t2) {
                    const double dre =
                        sims2_re[static_cast<std::size_t>(t2)] - m2re;
                    const double dim =
                        sims2_im[static_cast<std::size_t>(t2)] - m2im;
                    second_bit += dre * dre + dim * dim;
                }
                second_bit /= static_cast<double>(nsim - 1);
                const double cov22 =
                    (4.0 * sum2 - second_bit) / (NTd * NTd);
                res.eig_lambda1[comp] = lam1;
                res.eig_share1[comp] =
                    trace_est > 0.0 ? lam3[0] * lam3[0] / trace_est : 0.0;
                res.eig_share2[comp] =
                    trace_est > 0.0 ? lam3[1] * lam3[1] / trace_est : 0.0;
                res.eig_share3[comp] =
                    trace_est > 0.0 ? lam3[2] * lam3[2] / trace_est : 0.0;
                double mx = 0.0;
                for (std::size_t k = 0; k < n_py_sz; ++k) {
                    const double x2 = x1bar[static_cast<Eigen::Index>(k)] *
                                      x1bar[static_cast<Eigen::Index>(k)];
                    if (x2 > mx) mx = x2;
                }
                res.lindeberg_max_x1bar_sq[comp] = mx;
                res.b_1[comp] = b1;
                res.cov_r1_11[comp] = cov11;
                res.cov_r1_12[comp] = cov12;
                res.cov_r1_22[comp] = cov22;
                res.gamma_sq[comp] =
                    (lam1 * lam1 / (NTd * NTd)) * cov11 * cov11 / cov22;
                res.f_stat[comp] = b1 * b1 / cov11;
                res.theta_1[comp] =
                    theta_out - (lam1 / NTd) * (b1 * b1 - cov11);
                bool ci_ok = cov11 > 0.0 && cov22 > 0.0 &&
                             guarded_finite(cov11) && guarded_finite(cov12) &&
                             guarded_finite(cov22) &&
                             guarded_finite(res.gamma_sq[comp]);
                if (ci_ok) {
                    am_confidence_interval(NTd, lam1, res.gamma_sq[comp], cov11,
                                           cov12, cov22, b1, res.theta_1[comp],
                                           res.ci_lb[comp], res.ci_ub[comp],
                                           res.curvature[comp]);
                    ci_ok = guarded_finite(res.ci_lb[comp]) &&
                            guarded_finite(res.ci_ub[comp]) &&
                            res.ci_lb[comp] <= res.ci_ub[comp];
                }
                if (!ci_ok) {
                    res.ci_lb[comp] = kNaN;
                    res.ci_ub[comp] = kNaN;
                    res.curvature[comp] = kNaN;
                    res.notes += std::string("warning: Andrews-Mikusheva CI for ") +
                                 kSeCompName[comp] +
                                 " is undefined for this sample; bounds are missing. ";
                }
            }
        };


        run_component(0, bfe, res.theta_c_var_psi, res.se_var_psi);
        run_component(1, bcov, res.theta_c_cov_alpha_psi, res.se_cov_alpha_psi);
        if (pe_identified) {
            run_component(2, bpe, res.theta_c_var_alpha, res.se_var_alpha);
        } else {
            res.theta_c_var_alpha = kNaN;
            res.se_var_alpha = kNaN;
            if (do_ci) {
                res.eig_lambda1[2] = kNaN;
                res.b_1[2] = kNaN;
                res.cov_r1_11[2] = kNaN;
                res.cov_r1_12[2] = kNaN;
                res.cov_r1_22[2] = kNaN;
                res.eig_share1[2] = kNaN;
                res.eig_share2[2] = kNaN;
                res.eig_share3[2] = kNaN;
                res.lindeberg_max_x1bar_sq[2] = kNaN;
                res.gamma_sq[2] = kNaN;
                res.f_stat[2] = kNaN;
                res.theta_1[2] = kNaN;
                res.ci_lb[2] = kNaN;
                res.ci_ub[2] = kNaN;
                res.curvature[2] = kNaN;
            }
            res.notes +=
                "warning: var(alpha) component SE/CI is not identified at "
                "match level under the leave_out_COMPLETE oracle; use "
                "leave_out_level=obs for var(alpha) inference. ";
        }
        res.solver_iterations = cg_iters + solver.cuda_iters;
    }

    if (projection_inference) {
        if (!res.converged || !hdfe::detail::ieee_finite(res.kss.var_psi) ||
            !hdfe::detail::ieee_finite(res.kss.var_alpha) ||
            !hdfe::detail::ieee_finite(res.kss.cov_alpha_psi))
            throw std::runtime_error("worker projection requires converged point and leverage solves");
        vprog.say("full-model worker-cluster projection inference...");
        const int projection_team = options.num_threads > 0
            ? thread_resolution.effective
            : std::max(solver.team,res.fwl_threads_effective);
        std::shared_ptr<AkmProjectionResult> inference;
        {
#ifdef _OPENMP
            ScopedThreadState projection_threads(projection_team,thread_resolution.capacity);
#endif
            inference = std::make_shared<AkmProjectionResult>(
                projection::worker_projection_inference(
                    y, sb.rows, ystar, X, projection_control_columns,
                    projection_control_bread, sb.row_w, sb.row_f, alpha, psi,
                    projection_team));
        }
        res.se_var_psi = inference->se[0];
        res.se_cov_alpha_psi = inference->se[1];
        res.se_var_alpha = kNaN;
        res.theta_c_var_psi = res.kss.var_psi;
        res.theta_c_cov_alpha_psi = res.kss.cov_alpha_psi;
        res.theta_c_var_alpha = kNaN;
        for (double* values : {res.eig_lambda1,res.eig_share1,res.eig_share2,
                res.eig_share3,res.lindeberg_max_x1bar_sq,res.gamma_sq,res.f_stat,
                res.theta_1,res.ci_lb,res.ci_ub,res.curvature,res.b_1,
                res.cov_r1_11,res.cov_r1_12,res.cov_r1_22})
            for (int c = 0; c < 3; ++c) values[c] = kNaN;
        const double correction[2] = {res.plugin.var_psi-res.kss.var_psi,
            res.plugin.cov_alpha_psi-res.kss.cov_alpha_psi};
        for (int c = 0; c < 2; ++c) {
            res.ci_lb[c] = inference->ci_lb[c];
            res.ci_ub[c] = inference->ci_ub[c];
            inference->correction_over_se[c] = inference->se[c] > 0.
                ? std::abs(correction[c])/inference->se[c]
                : (correction[c] == 0. ? 0. : std::numeric_limits<double>::infinity());
        }
        res.projection_inference = std::move(inference);
        res.notes += "worker projection: simultaneous 95% intervals for var(psi) "
            "and cov(alpha,psi), assuming independent workers and diffuse "
            "full-model contrasts with a fixed number of firms. Delta SEs "
            "are regular-case only and conditional on the JLA seed; the "
            "intervals need not contain the corrected point. var(alpha) "
            "inference is unavailable in this mode. ";
        prof_.mark("worker_projection_inference");
    }

    // ---- Row-level outputs -----------------------------------------------
    res.row_worker.resize(static_cast<Eigen::Index>(R));
    res.row_firm.resize(static_cast<Eigen::Index>(R));
    for (std::size_t r = 0; r < R; ++r) {
        res.row_worker[static_cast<Eigen::Index>(r)] =
            sb.worker_orig[static_cast<std::size_t>(row_w_of[r])];
        res.row_firm[static_cast<Eigen::Index>(r)] =
            sb.firm_orig[static_cast<std::size_t>(row_f_of[r])];
    }
    {
        double mx = 0.0, sum = 0.0;
        long long cnt = 0;
        for (std::size_t r = 0; r < R; ++r) {
            if (match_level && row_stayer[r]) {
                continue;
            }
            mx = std::max(mx, Pii[static_cast<Eigen::Index>(r)]);
            sum += Pii[static_cast<Eigen::Index>(r)];
            ++cnt;
        }
        res.max_pii = mx;
        res.mean_pii = cnt > 0 ? sum / static_cast<double>(cnt) : 0.0;
    }

    // ---- KSS lincom (Proposition 1): firm effects projected on [1, Z] ----
    if (Z != nullptr && Z->cols() > 0) {
        if (Z->rows() != y.size()) {
            throw std::runtime_error("Z must have the same number of rows as y");
        }
        if (match_level && solver.m_sqrt_c.empty()) solver.ensure_sqrt_c();
        const int r = static_cast<int>(Z->cols());
        Eigen::MatrixXd Zt(static_cast<Eigen::Index>(n_kept), r + 1);
        Zt.col(0).setOnes();
        for (std::size_t k = 0; k < n_kept; ++k) {
            Zt.row(static_cast<Eigen::Index>(k)).tail(r) = Z->row(sb.rows[k]);
        }
        // person-year firm effect (level shift only moves the constant)
        Eigen::VectorXd wy(static_cast<Eigen::Index>(n_kept));
        for (std::size_t k = 0; k < n_kept; ++k) {
            wy[static_cast<Eigen::Index>(k)] = psi[sb.row_f[k]];
        }
        const detail::AkmLincomProjection projection(Zt, wy);
        const double missing = std::numeric_limits<double>::quiet_NaN();
        res.lincom_coef.setConstant(r, missing);
        res.lincom_se_kss.setConstant(r, missing);
        res.lincom_se_white.setConstant(r, missing);
        res.lincom_t.setConstant(r, missing);
        for (int qq = 0; qq < r; ++qq) {
            if (!projection.identified(qq + 1))
                res.notes += "lincom Z column " + std::to_string(qq) + " omitted as collinear (zero-based). ";
        }
        const int se_block = akm_se_block_env();
        if (se_block >= 1) {
            [&]() XHDFE_AKM_OUTLINE {
            // Batch the r independent column solves through the multi-RHS
            // solver in one call (tw is identically zero -> nullptr lanes,
            // exactly the JLA fe-lane convention); the per-column scalar
            // reductions keep the sequential order (ascending qq).
            std::vector<Eigen::VectorXd> l_tf(static_cast<std::size_t>(r));
            std::vector<Eigen::VectorXd> l_zw(static_cast<std::size_t>(r));
            std::vector<Eigen::VectorXd> l_zf(static_cast<std::size_t>(r));
            for (int qq = 0; qq < r; ++qq) {
                const Eigen::VectorXd vw = projection.weights(qq + 1);
                Eigen::VectorXd& tf_q = l_tf[static_cast<std::size_t>(qq)];
                tf_q = Eigen::VectorXd::Zero(J);
                for (std::size_t k = 0; k < n_kept; ++k) {
                    tf_q[sb.row_f[k]] += vw[static_cast<Eigen::Index>(k)];
                }
                l_zw[static_cast<std::size_t>(qq)].resize(N);
                l_zf[static_cast<std::size_t>(qq)].resize(J);
            }
            std::vector<const Eigen::VectorXd*> twp(static_cast<std::size_t>(r),
                                                    nullptr);
            std::vector<const Eigen::VectorXd*> tfp(static_cast<std::size_t>(r));
            for (int qq = 0; qq < r; ++qq) {
                tfp[static_cast<std::size_t>(qq)] = &l_tf[static_cast<std::size_t>(qq)];
            }
            std::vector<char> okv;
            solver.solve_K_multi(twp, tfp, l_zw, l_zf, okv, cg_iters, true);
            for (int qq = 0; qq < r; ++qq) {
                if (!projection.identified(qq + 1)) continue;
                if (!okv[static_cast<std::size_t>(qq)]) {
                    res.converged = false;
                    res.notes += "lincom solve did not converge. ";
                }
                const Eigen::VectorXd& zw_l = l_zw[static_cast<std::size_t>(qq)];
                const Eigen::VectorXd& zf_l = l_zf[static_cast<std::size_t>(qq)];
                double den_kss = 0.0, den_white = 0.0;
                for (std::size_t m = 0; m < R; ++m) {
                    const int w = row_w_of[m];
                    const int f = row_f_of[m];
                    const double sw = match_level ? solver.m_sqrt_c[m] : 1.0;
                    const double xr = sw * (zw_l[w] + zf_l[f]);
                    den_kss += sigma[static_cast<Eigen::Index>(m)] * xr * xr;
                    den_white += eta[static_cast<Eigen::Index>(m)] *
                                 eta[static_cast<Eigen::Index>(m)] * xr * xr;
                }
                res.lincom_coef[qq] = projection.coefficient(qq + 1);
                res.lincom_se_kss[qq] = std::sqrt(den_kss);
                res.lincom_se_white[qq] = std::sqrt(den_white);
                res.lincom_t[qq] = projection.coefficient(qq + 1) / std::sqrt(den_kss);
            }
            }();
        } else {
        Eigen::VectorXd tw0 = Eigen::VectorXd::Zero(N);
        Eigen::VectorXd tf(J), zw_l(N), zf_l(J), scr_w(N), scr_f(J);
        for (int qq = 0; qq < r; ++qq) {
            if (!projection.identified(qq + 1)) continue;
            const Eigen::VectorXd vw = projection.weights(qq + 1);
            tf.setZero();
            for (std::size_t k = 0; k < n_kept; ++k) {
                tf[sb.row_f[k]] += vw[static_cast<Eigen::Index>(k)];
            }
            if (!solver.solve_K(tw0, tf, zw_l, zf_l, scr_w, scr_f, cg_iters, true)) {
                res.converged = false;
                res.notes += "lincom solve did not converge. ";
            }
            double den_kss = 0.0, den_white = 0.0;
            for (std::size_t m = 0; m < R; ++m) {
                const int w = row_w_of[m];
                const int f = row_f_of[m];
                const double sw = match_level ? solver.m_sqrt_c[m] : 1.0;
                const double xr = sw * (zw_l[w] + zf_l[f]);
                den_kss += sigma[static_cast<Eigen::Index>(m)] * xr * xr;
                den_white += eta[static_cast<Eigen::Index>(m)] *
                             eta[static_cast<Eigen::Index>(m)] * xr * xr;
            }
            res.lincom_coef[qq] = projection.coefficient(qq + 1);
            res.lincom_se_kss[qq] = std::sqrt(den_kss);
            res.lincom_se_white[qq] = std::sqrt(den_white);
            res.lincom_t[qq] = projection.coefficient(qq + 1) / std::sqrt(den_kss);
        }
        }
        res.solver_iterations = cg_iters + solver.cuda_iters;
        prof_.mark("lincom");
        vprog.say("lincom projections done (%d contrast(s))",
                  static_cast<int>(res.lincom_coef.size()));
    }

    // No internal consumer remains after lincom. Move these O(R) arrays into
    // the result instead of copying them (hundreds of MB at AKM scale).
    res.pii = std::move(Pii);
    res.sigma_i = std::move(sigma);
    res.row_weight = std::move(row_wgt);

    // Observation-level effects, psi centered to zero person-year mean.
    res.alpha.resize(static_cast<Eigen::Index>(n_kept));
    res.psi.resize(static_cast<Eigen::Index>(n_kept));
    for (std::size_t k = 0; k < n_kept; ++k) {
        res.alpha[static_cast<Eigen::Index>(k)] = alpha[sb.row_w[k]] + psi_bar;
        res.psi[static_cast<Eigen::Index>(k)] = psi[sb.row_f[k]] - psi_bar;
    }

    const bool components_finite = person_year_centering
        ? (hdfe::detail::ieee_finite(res.kss.var_psi) &&
           hdfe::detail::ieee_finite(res.kss.var_alpha) &&
           hdfe::detail::ieee_finite(res.kss.cov_alpha_psi))
        : (guarded_finite(res.kss.var_psi) && guarded_finite(res.kss.var_alpha) &&
           guarded_finite(res.kss.cov_alpha_psi));
    if (!components_finite) {
        res.converged = false;
        res.notes += "non-finite corrected components. ";
    }

    res.solver_threads_used = solver_observer.max_team_size();
    res.solver_parallel_workers_active = solver_observer.active_workers();
    res.threads_used = std::max(
        {res.sample.threads_used, res.fwl_threads_used,
         res.solver_threads_used});
    res.parallel_workers_active = std::max(
        {res.sample.parallel_workers_active, fwl_active_workers,
         res.solver_parallel_workers_active});
    if (res.projection_inference) {
        res.threads_used = std::max(res.threads_used,res.projection_inference->threads_used);
        res.parallel_workers_active = std::max(res.parallel_workers_active,
            res.projection_inference->parallel_workers_active);
    }
    vprog.say("done: converged=%s, %lld solver iterations%s",
              res.converged ? "yes" : "NO", res.solver_iterations,
              res.gpu_used ? ", gpu_used=1" : "");
    return res;
}

}  // namespace akm

namespace gelbach {

namespace {

inline void gelbach_sample_hash_byte(std::uint64_t& hash,
                                     unsigned char value) {
    hash ^= static_cast<std::uint64_t>(value);
    hash *= 1099511628211ULL;
}

inline void gelbach_sample_hash_u64(std::uint64_t& hash,
                                    std::uint64_t value) {
    for (unsigned int shift = 0; shift < 64; shift += 8) {
        gelbach_sample_hash_byte(
            hash, static_cast<unsigned char>((value >> shift) & 0xffULL));
    }
}

std::string gelbach_retained_sample_hash(Eigen::Index n_input,
                                         const Eigen::VectorXi& keep) {
    // Canonical byte stream:
    //   ASCII domain tag, uint64-le n_input, uint64-le n_keep,
    //   then each zero-based retained input position as uint64-le.
    // This is an audit/provenance identifier, not a cryptographic digest.
    static constexpr char kDomain[] = "xhdfe-gelbach-sample-v1";
    std::uint64_t hash = 14695981039346656037ULL;
    for (std::size_t i = 0; i + 1 < sizeof(kDomain); ++i) {
        gelbach_sample_hash_byte(
            hash, static_cast<unsigned char>(kDomain[i]));
    }
    gelbach_sample_hash_u64(hash, static_cast<std::uint64_t>(n_input));
    gelbach_sample_hash_u64(
        hash, static_cast<std::uint64_t>(keep.size()));
    for (Eigen::Index i = 0; i < keep.size(); ++i) {
        gelbach_sample_hash_u64(
            hash, static_cast<std::uint64_t>(keep[i]));
    }
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(16, '0');
    for (int pos = 15; pos >= 0; --pos) {
        out[static_cast<std::size_t>(pos)] =
            kHex[static_cast<unsigned int>(hash & 0x0fULL)];
        hash >>= 4;
    }
    return out;
}

const char* gelbach_gpu_status_name(int code) {
    switch (code) {
        case 1: return "used";
        case 2: return "unavailable";
        case 3: return "not_converged";
        case 4: return "failed";
        case 5: return "cpu_cache";
        case 6: return "not_applicable";
        case 7: return "weighted_cpu_route";  // package C: the full-model regressor's code
        case detail::kGpuStatusCpuRestartAfterCuda: return "cpu_restart_after_cuda";
        default: return "not_requested";
    }
}

struct GelbachProgress {
    int level = 0;
    void (*sink)(const char*, void*) = nullptr;
    void* user = nullptr;
    std::chrono::steady_clock::time_point t0;

    void init(const GelbachOptions& options) {
        level = options.verbose;
        sink = options.progress;
        user = options.progress_user;
        t0 = std::chrono::steady_clock::now();
    }
    double elapsed() const {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
                   std::chrono::steady_clock::now() - t0)
                   .count() /
               1000.0;
    }
#if defined(__GNUC__) || defined(__clang__)
    __attribute__((format(printf, 2, 3)))
#endif
    void say(const char* fmt, ...) {
        if (level < 1) return;
        char body[448];
        va_list ap;
        va_start(ap, fmt);
        std::vsnprintf(body, sizeof body, fmt, ap);
        va_end(ap);
        char line[512];
        std::snprintf(line, sizeof line, "[xhdfegelbach %8.1fs] %s",
                      elapsed(), body);
        if (sink != nullptr) {
            sink(line, user);
        } else {
            std::fprintf(stderr, "%s\n", line);
            std::fflush(stderr);
        }
    }
};

#ifdef _OPENMP
struct GelbachScopedThreadState {
    int previous_omp = 1;
    int previous_dynamic = 0;
    detail::ScopedDeterministicParallelCapacity deterministic_capacity;
    GelbachScopedThreadState(int requested, int runtime_capacity = 0)
        : previous_omp(omp_get_max_threads()),
          previous_dynamic(omp_get_dynamic()),
          deterministic_capacity(runtime_capacity) {
        if (requested > 0) {
            omp_set_dynamic(0);
            omp_set_num_threads(requested);
        }
    }
    ~GelbachScopedThreadState() {
        omp_set_num_threads(previous_omp);
        omp_set_dynamic(previous_dynamic);
    }
};
#endif

int gelbach_recovery_team(int effective_threads,
                          bool explicit_thread_request,
                          Eigen::Index n) {
    // The exact MLSMR warm recovery repeatedly scatters over n rows.  The
    // work-aware cap follows the same principle as the post-2.15 AKM solver:
    // avoid barrier/TLS overhead on small and medium panels, while leaving
    // large panels untouched. Explicit requests bypass every such heuristic
    // and are limited only by the runtime capacity resolved by the command.
    if (explicit_thread_request) {
        return std::max(1, effective_threads);
    }
    int team = 1;  // preserve historical automatic default
    if (n < 2000000) {
        team = std::min(team, 4);
    } else if (n < 12000000) {
        team = std::min(team, 8);
    } else if (n < 30000000) {
        team = std::min(team, 16);
    }
    if (const char* e = detail::runtime_value("XHDFE_GELBACH_TEAM")) {
        const int v = std::atoi(e);
        if (v == 0) {
            team = 1;
        } else if (v > 0) {
            team = std::min(v, std::max(1, effective_threads));
        }
    }
    return std::max(1, team);
}

// Cheap, deterministic fail-loud diagnostic for severe within-group
// collinearity.  Inspect at most 8192 evenly spaced kept rows so the check is
// O(1) in panel size and cannot become a new large-panel bottleneck.  The
// normalized Gram threshold corresponds to kappa >= 1e12: well beyond normal
// estimation noise, but low enough to catch the x2-block design where SEs are
// observably tolerance/ISA sensitive while the point identity still passes.
bool gelbach_x2_group_ill_conditioned(const Eigen::MatrixXd& X2,
                                      int first,
                                      int width,
                                      const Eigen::VectorXd* weights) {
    if (width < 2 || X2.rows() < 2) return false;
    const Eigen::Index ns = std::min<Eigen::Index>(X2.rows(), 8192);
    Eigen::VectorXd mean = Eigen::VectorXd::Zero(width);
    double sw = 0.0;
    for (Eigen::Index s = 0; s < ns; ++s) {
        const Eigen::Index i = (s * X2.rows()) / ns;
        const double wi = weights != nullptr ? (*weights)[i] : 1.0;
        mean.noalias() += wi * X2.row(i).segment(first, width).transpose();
        sw += wi;
    }
    if (!(sw > 0.0)) return false;
    mean /= sw;
    Eigen::MatrixXd gram = Eigen::MatrixXd::Zero(width, width);
    for (Eigen::Index s = 0; s < ns; ++s) {
        const Eigen::Index i = (s * X2.rows()) / ns;
        const double wi = weights != nullptr ? (*weights)[i] : 1.0;
        const Eigen::VectorXd z =
            X2.row(i).segment(first, width).transpose() - mean;
        gram.noalias() += wi * (z * z.transpose());
    }
    Eigen::VectorXd scale(width);
    for (int c = 0; c < width; ++c) {
        if (!(gram(c, c) > 0.0)) return true;
        scale[c] = 1.0 / std::sqrt(gram(c, c));
    }
    gram = scale.asDiagonal() * gram * scale.asDiagonal();
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(gram,
                                                             Eigen::EigenvaluesOnly);
    if (eig.info() != Eigen::Success) return true;
    const double largest = eig.eigenvalues()[width - 1];
    const double smallest = eig.eigenvalues()[0];
    return largest > 0.0 && smallest <= largest * 1e-12;
}

Eigen::MatrixXd cluster_meat(const Eigen::MatrixXd& Z, const Eigen::VectorXi* codes,
                             int n_clusters) {
    if (codes == nullptr) {
        return Z.transpose() * Z;
    }
    Eigen::MatrixXd sums = Eigen::MatrixXd::Zero(n_clusters, Z.cols());
    for (Eigen::Index i = 0; i < Z.rows(); ++i) {
        sums.row((*codes)[i]) += Z.row(i);
    }
    return sums.transpose() * sums;
}

// The general HDFE estimator classifies a slope as FE-collinear when the
// squared norm left after absorption is at most 1e-9 of the raw squared norm
// (src/hdfe_regressor_v11.cpp). Keep the Gelbach metadata and the inference
// diagnostic tied to that exact, documented boundary.
constexpr double kGelbachFeCollinearSsRatioTol = 1e-9;
constexpr double kGelbachNearFeCollinearWarnUpper = 1e-4;
constexpr int kGelbachFewClusterWarningThreshold = 30;
constexpr double kGelbachRegularityTestAlpha = 0.05;

inline bool gelbach_guarded_finite(double value) {
    return value > -1e300 && value < 1e300;
}

std::int64_t checked_frequency_weight_sum(
    const Eigen::Ref<const Eigen::VectorXd>& weights,
    const char* context) {
    constexpr double kMaxSafeInt64AsDouble =
        9223372036854774784.0;
    std::int64_t total = 0;
    for (Eigen::Index i = 0; i < weights.size(); ++i) {
        const double raw = weights[i];
        if (!gelbach_guarded_finite(raw) || !(raw > 0.0) ||
            raw > kMaxSafeInt64AsDouble ||
            std::floor(raw) != raw) {
            throw std::runtime_error(
                std::string(context) +
                ": fweights must be positive integers representable as "
                "int64");
        }
        const std::int64_t value = static_cast<std::int64_t>(raw);
        if (value <= 0 ||
            value > std::numeric_limits<std::int64_t>::max() - total) {
            throw std::runtime_error(
                std::string(context) +
                ": total fweight exceeds the supported int64 range");
        }
        total += value;
    }
    return total;
}

// Regularized upper incomplete gamma Q(a, x), used only for the reference
// chi-square probability attached to the diagnostic Wald statistic.  This is
// the standard convergent series (x < a + 1) / continued-fraction
// (x >= a + 1) split.  Keeping it in the shared core gives Python, R and Stata
// identical regularity classifications without adding a runtime dependency.
double gelbach_regularized_gamma_q(double a, double x) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    if (!(a > 0.0) || !(x >= 0.0) ||
        !gelbach_guarded_finite(a) || !gelbach_guarded_finite(x)) {
        return nan;
    }
    if (x == 0.0) return 1.0;

    constexpr int kMaxIterations = 256;
    constexpr double kEpsilon = 3e-14;
    constexpr double kFloor = 1e-100;
    const double log_scale = -x + a * std::log(x) - std::lgamma(a);

    if (x < a + 1.0) {
        double ap = a;
        double term = 1.0 / a;
        double sum = term;
        for (int i = 1; i <= kMaxIterations; ++i) {
            ap += 1.0;
            term *= x / ap;
            sum += term;
            if (std::abs(term) <= std::abs(sum) * kEpsilon) break;
        }
        const double p = sum * std::exp(log_scale);
        return std::max(0.0, std::min(1.0, 1.0 - p));
    }

    double b = x + 1.0 - a;
    if (std::abs(b) < kFloor) b = b < 0.0 ? -kFloor : kFloor;
    double c = 1.0 / kFloor;
    double d = 1.0 / b;
    double h = d;
    for (int i = 1; i <= kMaxIterations; ++i) {
        const double an = -static_cast<double>(i) *
                          (static_cast<double>(i) - a);
        b += 2.0;
        d = an * d + b;
        if (std::abs(d) < kFloor) d = d < 0.0 ? -kFloor : kFloor;
        c = b + an / c;
        if (std::abs(c) < kFloor) c = c < 0.0 ? -kFloor : kFloor;
        d = 1.0 / d;
        const double ratio = d * c;
        h *= ratio;
        if (std::abs(ratio - 1.0) <= kEpsilon) break;
    }
    const double q = std::exp(log_scale) * h;
    return std::max(0.0, std::min(1.0, q));
}

struct GelbachWaldDiagnostic {
    double statistic = std::numeric_limits<double>::quiet_NaN();
    int df = 0;
    double pvalue = std::numeric_limits<double>::quiet_NaN();
    bool evaluated = false;
};

GelbachWaldDiagnostic gelbach_wald_zero(const Eigen::VectorXd& coefficients,
                                        const Eigen::MatrixXd& covariance) {
    GelbachWaldDiagnostic out;
    if (coefficients.size() == 0 ||
        covariance.rows() != coefficients.size() ||
        covariance.cols() != coefficients.size()) {
        return out;
    }
    const Eigen::MatrixXd sym = 0.5 * (covariance + covariance.transpose());
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(sym);
    if (eig.info() != Eigen::Success) return out;
    const Eigen::VectorXd values = eig.eigenvalues();
    const double largest = values.size() > 0 ? values.maxCoeff() : 0.0;
    if (!(largest > 0.0) || !gelbach_guarded_finite(largest)) return out;
    const double threshold =
        std::max(1, static_cast<int>(coefficients.size())) *
        100.0 * std::numeric_limits<double>::epsilon() * largest;
    const Eigen::VectorXd projected =
        eig.eigenvectors().transpose() * coefficients;
    double statistic = 0.0;
    int rank = 0;
    for (Eigen::Index i = 0; i < values.size(); ++i) {
        if (values[i] > threshold) {
            statistic += projected[i] * projected[i] / values[i];
            ++rank;
        }
    }
    if (rank <= 0 || !(statistic >= 0.0) ||
        !gelbach_guarded_finite(statistic)) {
        return out;
    }
    out.statistic = statistic;
    out.df = rank;
    out.pvalue = gelbach_regularized_gamma_q(
        0.5 * static_cast<double>(rank), 0.5 * statistic);
    out.evaluated = gelbach_guarded_finite(out.pvalue);
    return out;
}

bool gelbach_same_partition(const Eigen::VectorXi& a,
                            const Eigen::VectorXi& b) {
    if (a.size() != b.size() || a.size() == 0) return false;
    std::unordered_map<int, int> a_to_b;
    std::unordered_map<int, int> b_to_a;
    a_to_b.reserve(static_cast<std::size_t>(a.size()) / 4 + 16);
    b_to_a.reserve(static_cast<std::size_t>(a.size()) / 4 + 16);
    for (Eigen::Index i = 0; i < a.size(); ++i) {
        const auto ab = a_to_b.emplace(a[i], b[i]);
        if (!ab.second && ab.first->second != b[i]) return false;
        const auto ba = b_to_a.emplace(b[i], a[i]);
        if (!ba.second && ba.first->second != a[i]) return false;
    }
    return true;
}

bool gelbach_targets_invariant_within_cluster(
    const Eigen::MatrixXd& X1,
    const std::vector<int>& targets,
    const Eigen::VectorXi& codes,
    int n_clusters,
    const Eigen::VectorXd& weights) {
    if (X1.rows() != codes.size() || weights.size() != codes.size() ||
        X1.rows() == 0 || n_clusters <= 0) {
        return false;
    }
    Eigen::VectorXd group_w = Eigen::VectorXd::Zero(n_clusters);
    for (Eigen::Index i = 0; i < codes.size(); ++i) {
        group_w[codes[i]] += weights[i];
    }
    for (const int target : targets) {
        Eigen::VectorXd group_sum = Eigen::VectorXd::Zero(n_clusters);
        double raw_ss = 0.0;
        for (Eigen::Index i = 0; i < codes.size(); ++i) {
            const double wi = weights[i];
            const double xi = X1(i, target);
            group_sum[codes[i]] += wi * xi;
            raw_ss += wi * xi * xi;
        }
        double within_ss = 0.0;
        for (Eigen::Index i = 0; i < codes.size(); ++i) {
            const int g = codes[i];
            if (!(group_w[g] > 0.0)) return false;
            const double demeaned = X1(i, target) - group_sum[g] / group_w[g];
            within_ss += weights[i] * demeaned * demeaned;
        }
        if (!(raw_ss > 0.0) ||
            within_ss > kGelbachFeCollinearSsRatioTol * raw_ss) {
            return false;
        }
    }
    return true;
}

int gelbach_absorbing_cluster_fe(
    const Eigen::MatrixXd& X1,
    const std::vector<int>& targets,
    const std::vector<Eigen::VectorXi>& fes,
    int first_fe,
    int n_fes,
    const Eigen::VectorXi* cluster_codes,
    int n_clusters,
    const Eigen::VectorXd& weights) {
    if (cluster_codes == nullptr || targets.empty()) return -1;
    if (!gelbach_targets_invariant_within_cluster(
            X1, targets, *cluster_codes, n_clusters, weights)) {
        return -1;
    }
    for (int d = 0; d < n_fes; ++d) {
        const int union_index = first_fe + d;
        if (union_index >= 0 &&
            union_index < static_cast<int>(fes.size()) &&
            gelbach_same_partition(
                fes[static_cast<std::size_t>(union_index)],
                *cluster_codes)) {
            return d;
        }
    }
    return -1;
}

Eigen::MatrixXd gelbach_cluster_meat_streamed(
    const Eigen::MatrixXd& W,
    const Eigen::MatrixXd& X1t,
    const Eigen::VectorXd& se_score,
    const Eigen::VectorXd& sf,
    const std::vector<Eigen::VectorXd>& vres,
    const Eigen::VectorXd& base_residual,
    const Eigen::VectorXi& codes,
    int n_clusters,
    int threads,
    bool explicit_thread_request,
    Eigen::MatrixXd* score_base_cross,
    Eigen::MatrixXd* base_meat,
    detail::ParallelWorkObserver* parallel_observer) {
    const Eigen::Index n = W.rows();
    const int Kx = static_cast<int>(W.cols());
    const int k1 = static_cast<int>(X1t.cols());
    const int G = static_cast<int>(vres.size());
    const int L = Kx + G * k1;

    std::vector<std::int64_t> ptr(static_cast<std::size_t>(n_clusters) + 1, 0);
    for (Eigen::Index i = 0; i < n; ++i) {
        ++ptr[static_cast<std::size_t>(codes[i]) + 1];
    }
    for (int c = 0; c < n_clusters; ++c) {
        ptr[static_cast<std::size_t>(c + 1)] += ptr[static_cast<std::size_t>(c)];
    }
    std::vector<std::int64_t> cursor = ptr;
    std::vector<int> order(static_cast<std::size_t>(n));
    for (Eigen::Index i = 0; i < n; ++i) {
        const int c = codes[i];
        order[static_cast<std::size_t>(cursor[static_cast<std::size_t>(c)]++)] =
            static_cast<int>(i);
    }

    Eigen::MatrixXd sums = Eigen::MatrixXd::Zero(n_clusters, L);
    Eigen::MatrixXd base_sums = Eigen::MatrixXd::Zero(n_clusters, k1);
    const bool parallel_cluster_scores =
        threads > 1 && n_clusters > 0 &&
        (explicit_thread_request || n >= 200000);
    ObservedParallelRegion observed_cluster_scores(
        parallel_observer, parallel_cluster_scores, threads);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(parallel_cluster_scores) num_threads(threads)
#endif
    for (int c = 0; c < n_clusters; ++c) {
        observed_cluster_scores.observe_work();
        for (std::int64_t pos = ptr[static_cast<std::size_t>(c)];
             pos < ptr[static_cast<std::size_t>(c + 1)]; ++pos) {
            const Eigen::Index i = order[static_cast<std::size_t>(pos)];
            const double ue = se_score[i];
            for (int j = 0; j < Kx; ++j) {
                sums(c, j) += W(i, j) * ue;
            }
            for (int g = 0; g < G; ++g) {
                const double gv = sf[i] * vres[static_cast<std::size_t>(g)][i];
                for (int j = 0; j < k1; ++j) {
                    sums(c, Kx + g * k1 + j) += X1t(i, j) * gv;
                }
            }
            const double bv = sf[i] * base_residual[i];
            for (int j = 0; j < k1; ++j) {
                base_sums(c, j) += X1t(i, j) * bv;
            }
        }
    }
    const Eigen::MatrixXd meat = sums.transpose() * sums;
    if (score_base_cross != nullptr) {
        *score_base_cross = sums.transpose() * base_sums;
    }
    if (base_meat != nullptr) {
        *base_meat = base_sums.transpose() * base_sums;
    }
    return meat;
}

// Post-recovery normalization of per-dimension FE contribution vectors,
// replicating the v11 Component-style default: shift the per-mobility-
// component mean of FE2 into FE1, then center FE1 (and dims >= 2) globally;
// a single dimension is just centered. Shared by the fast warm path and the
// legacy-path certification cross-check so both compare in one convention.
void normalize_fe_effects_component_style(std::vector<Eigen::VectorXd>& fe,
                                          const std::vector<Eigen::VectorXi>& fes_k,
                                          const Eigen::VectorXd* wk_ptr) {
    if (fe.empty()) {
        return;
    }
    const Eigen::Index nk = fe[0].size();
    // Neumaier-compensated weighted mean (matches v11 weighted_mean).
    auto wmean = [&](const Eigen::VectorXd& v) -> double {
        double sum = 0.0, comp = 0.0, wsum = 0.0, wcomp = 0.0;
        for (Eigen::Index i = 0; i < v.size(); ++i) {
            const double wi = wk_ptr ? (*wk_ptr)[i] : 1.0;
            const double term = v[i] * wi;
            const double t = sum + term;
            comp += (std::abs(sum) >= std::abs(term)) ? ((sum - t) + term)
                                                      : ((term - t) + sum);
            sum = t;
            const double tw = wsum + wi;
            wcomp += (std::abs(wsum) >= std::abs(wi)) ? ((wsum - tw) + wi)
                                                      : ((wi - tw) + wsum);
            wsum = tw;
        }
        const double denom = wsum + wcomp;
        return denom > 0.0 ? (sum + comp) / denom : 0.0;
    };
    const std::size_t rdims = fe.size();
    if (rdims == 1) {
        fe[0].array() -= wmean(fe[0]);
    } else if (rdims >= 2) {
        // Compact raw level codes first (direct-index when dense, hash otherwise).
        auto compact_ids = [nk](const Eigen::VectorXi& f, std::vector<int>& out) -> int {
            out.resize(static_cast<std::size_t>(nk));
            long long mn = std::numeric_limits<long long>::max();
            long long mx = std::numeric_limits<long long>::min();
            for (Eigen::Index i = 0; i < nk; ++i) {
                mn = std::min<long long>(mn, f[i]);
                mx = std::max<long long>(mx, f[i]);
            }
            const long long range = (nk > 0) ? (mx - mn + 1) : 0;
            int next = 0;
            if (range > 0 && range <= 4LL * nk + 1024) {
                std::vector<int> lut(static_cast<std::size_t>(range), -1);
                for (Eigen::Index i = 0; i < nk; ++i) {
                    int& slot = lut[static_cast<std::size_t>(f[i] - mn)];
                    if (slot < 0) {
                        slot = next++;
                    }
                    out[static_cast<std::size_t>(i)] = slot;
                }
            } else {
                std::unordered_map<int, int> lut;
                lut.reserve(static_cast<std::size_t>(nk) / 4 + 16);
                for (Eigen::Index i = 0; i < nk; ++i) {
                    auto ins = lut.emplace(f[i], next);
                    if (ins.second) {
                        ++next;
                    }
                    out[static_cast<std::size_t>(i)] = ins.first->second;
                }
            }
            return next;
        };
        std::vector<int> c0, c1;
        const int K0 = compact_ids(fes_k[0], c0);
        const int K1 = compact_ids(fes_k[1], c1);
        // Union-find over the bipartite (fe0, fe1) level graph.
        std::vector<int> parent(static_cast<std::size_t>(K0) +
                                static_cast<std::size_t>(K1));
        for (std::size_t i = 0; i < parent.size(); ++i) {
            parent[i] = static_cast<int>(i);
        }
        auto find_root = [&parent](int a) -> int {
            while (parent[static_cast<std::size_t>(a)] != a) {
                parent[static_cast<std::size_t>(a)] =
                    parent[static_cast<std::size_t>(parent[static_cast<std::size_t>(a)])];
                a = parent[static_cast<std::size_t>(a)];
            }
            return a;
        };
        for (Eigen::Index i = 0; i < nk; ++i) {
            const int ra = find_root(c0[static_cast<std::size_t>(i)]);
            const int rb = find_root(K0 + c1[static_cast<std::size_t>(i)]);
            if (ra != rb) {
                parent[static_cast<std::size_t>(rb)] = ra;
            }
        }
        std::vector<int> comp_id(parent.size(), -1);
        int num_components = 0;
        Eigen::VectorXi components(nk);
        for (Eigen::Index i = 0; i < nk; ++i) {
            const int r = find_root(c0[static_cast<std::size_t>(i)]);
            int& cid = comp_id[static_cast<std::size_t>(r)];
            if (cid < 0) {
                cid = num_components++;
            }
            components[i] = cid;
        }
        std::vector<double> comp_sum(static_cast<std::size_t>(num_components), 0.0);
        std::vector<double> comp_w(static_cast<std::size_t>(num_components), 0.0);
        const double* fe1_ptr = fe[1].data();
        if (wk_ptr) {
            const double* w = wk_ptr->data();
            for (Eigen::Index i = 0; i < nk; ++i) {
                const std::size_t c = static_cast<std::size_t>(components[i]);
                comp_sum[c] += fe1_ptr[i] * w[i];
                comp_w[c] += w[i];
            }
        } else {
            for (Eigen::Index i = 0; i < nk; ++i) {
                const std::size_t c = static_cast<std::size_t>(components[i]);
                comp_sum[c] += fe1_ptr[i];
                comp_w[c] += 1.0;
            }
        }
        for (Eigen::Index i = 0; i < nk; ++i) {
            const std::size_t c = static_cast<std::size_t>(components[i]);
            const double shift = comp_w[c] > 0.0 ? comp_sum[c] / comp_w[c] : 0.0;
            fe[1](i) -= shift;
            fe[0](i) += shift;
        }
        fe[0].array() -= wmean(fe[0]);
        for (std::size_t d = 2; d < rdims; ++d) {
            fe[d].array() -= wmean(fe[d]);
        }
    }
}

}  // namespace

GelbachResult decompose(const Eigen::VectorXd& y_in,
                        const Eigen::MatrixXd& X1_in,
                        const Eigen::MatrixXd& X2_in,
                        const std::vector<int>& x2_group_sizes,
                        const std::vector<Eigen::VectorXi>& fes_in,
                        int n_common_fes,
                        const Eigen::VectorXi* cluster,
                        const GelbachOptions& options,
                        const Eigen::VectorXd* weights,
                        bool freq_weights) {
    akm::AkmPhaseProfiler gprof_;
    const SpecializedThreadResolution thread_resolution =
        resolve_specialized_threads(options.num_threads);
#ifdef _OPENMP
    GelbachScopedThreadState thread_state(
        thread_resolution.effective, thread_resolution.capacity);
#endif
    detail::ParallelWorkObserver recovery_observer;
    detail::ParallelWorkObserver covariance_observer;
    recovery_observer.reset();
    covariance_observer.reset();
    int fullfit_threads_used = 0;
    int fullfit_active_workers = 0;
    int recovery_threads_used = 0;
    int recovery_active_workers = 0;
    int covariance_threads_used = 0;
    int covariance_active_workers = 0;
    bool recovery_phase_executed = false;
    bool covariance_phase_executed = false;
    const auto merge_regressor_observation =
        [&](const v11::HdfeRegressorV11& fitted,
            int& phase_threads,
            int& phase_workers) {
            phase_threads =
                std::max(phase_threads, fitted.threads_used());
            phase_workers = std::max(
                phase_workers, fitted.parallel_workers_active());
        };
    GelbachProgress progress;
    progress.init(options);
    const Eigen::Index n0 = y_in.size();
    const int p = static_cast<int>(X1_in.cols());
    const int q = static_cast<int>(X2_in.cols());
    if (p <= 0) {
        throw std::runtime_error(
            "gelbach: X1 must contain at least one focal column");
    }
    if (X1_in.rows() != n0 || (q > 0 && X2_in.rows() != n0)) {
        throw std::runtime_error("gelbach: X1/X2 must have the same rows as y");
    }
    require_finite_vector(y_in, "gelbach: y");
    require_finite_matrix(X1_in, "gelbach: X1");
    require_finite_matrix(X2_in, "gelbach: X2");
    {
        int acc = 0;
        for (int g : x2_group_sizes) {
            if (g <= 0) {
                throw std::runtime_error(
                    "gelbach: every x2 group must contain at least one column");
            }
            acc += g;
        }
        if (acc != q) throw std::runtime_error("gelbach: group sizes do not sum to X2 columns");
    }
    for (const auto& f : fes_in) {
        if (f.size() != n0) throw std::runtime_error("gelbach: fe length mismatch");
        require_nonnegative_ids(f, "gelbach: fixed-effect IDs");
    }
    const int nfe_all = static_cast<int>(fes_in.size());
    if (n_common_fes < 0 || n_common_fes > nfe_all) {
        throw std::runtime_error(
            "gelbach: n_common_fes is outside the FE dimension range");
    }
    const int nfe = nfe_all - n_common_fes;
    const bool common_fe_mode = n_common_fes > 0;
    if (options.vce == GelbachVce::Cluster && cluster == nullptr) {
        throw std::runtime_error("gelbach: cluster vce requires cluster ids");
    }
    if (cluster != nullptr) {
        if (cluster->size() != n0) {
            throw std::runtime_error("gelbach: cluster length mismatch");
        }
        require_nonnegative_ids(*cluster, "gelbach: cluster IDs");
    }
    if (x2_group_sizes.empty() && nfe == 0) {
        throw std::runtime_error(
            "gelbach: provide at least one x2 group or added FE dimension");
    }
    if (!(options.tol > 0.0) || !hdfe::detail::ieee_finite(options.tol)) {
        throw std::runtime_error("gelbach: tol must be finite and strictly positive");
    }

    int connectivity_fe_index1 = -1;
    int connectivity_fe_index2 = -1;
    const bool connectivity_pair_explicit =
        !options.connectivity_fe_pair.empty();
    if (connectivity_pair_explicit) {
        if (options.connectivity_fe_pair.size() != 2) {
            throw std::runtime_error(
                "gelbach: connectivity_fe_pair must contain exactly two FE "
                "indices");
        }
        connectivity_fe_index1 = options.connectivity_fe_pair[0];
        connectivity_fe_index2 = options.connectivity_fe_pair[1];
        if (connectivity_fe_index1 < 0 ||
            connectivity_fe_index1 >= nfe ||
            connectivity_fe_index2 < 0 ||
            connectivity_fe_index2 >= nfe) {
            throw std::runtime_error(
                "gelbach: connectivity_fe_pair index is outside the FE "
                "dimension range");
        }
        if (connectivity_fe_index1 == connectivity_fe_index2) {
            throw std::runtime_error(
                "gelbach: connectivity_fe_pair indices must be distinct");
        }
    } else if (nfe >= 2) {
        connectivity_fe_index1 = 0;
        connectivity_fe_index2 = 1;
    }
    if (options.require_connected_fe_split &&
        (nfe != 2 || common_fe_mode)) {
        throw std::runtime_error(
            "gelbach: connected(require) currently requires exactly two added "
            "FE dimensions and no common FEs; the split with common FEs is "
            "not yet connectivity-certified");
    }

    std::vector<unsigned char> declared_absorbed(static_cast<std::size_t>(p), 0);
    for (const int c : options.absorbed_x1) {
        if (c < 0 || c >= p) {
            throw std::runtime_error(
                "gelbach: absorbed_x1 index is outside the X1 column range");
        }
        if (declared_absorbed[static_cast<std::size_t>(c)] != 0) {
            throw std::runtime_error(
                "gelbach: absorbed_x1 indices must be unique");
        }
        declared_absorbed[static_cast<std::size_t>(c)] = 1;
    }
    const bool absorbed_target_mode = !options.absorbed_x1.empty();
    if (absorbed_target_mode && nfe == 0) {
        throw std::runtime_error(
            "gelbach: absorbed targets require at least one added FE dimension");
    }

    GelbachResult res;
    res.threads_requested = thread_resolution.requested;
    res.threads_effective = thread_resolution.effective;
    res.thread_capacity = thread_resolution.capacity;
    res.openmp_enabled = thread_resolution.openmp_enabled;
    res.thread_limit_code = thread_resolution.limit_code;
    res.thread_limit_reason = thread_resolution.limit_reason;
    res.n_obs_input = static_cast<long long>(n0);
    res.x1_absorbed = Eigen::VectorXi::Zero(p);
    res.x1_fe_collinear_ratio =
        Eigen::VectorXd::Constant(p, std::numeric_limits<double>::quiet_NaN());
    res.x1_near_collinear_mask = Eigen::VectorXi::Zero(p);
    res.fe_collinear_ss_ratio_tol = kGelbachFeCollinearSsRatioTol;
    res.near_fe_collinear_ss_ratio_warn_upper =
        kGelbachNearFeCollinearWarnUpper;
    res.few_cluster_warning_threshold =
        kGelbachFewClusterWarningThreshold;
    res.gpu_requested = options.use_gpu;
    res.n_common_fes = n_common_fes;
    res.common_fes_applied = common_fe_mode;
    res.intercept_inference_available = !common_fe_mode;
    res.intercept_status =
        common_fe_mode ? "not_certified_common_fes"
                       : "estimated_no_common_fes";
    res.connected_mode =
        options.require_connected_fe_split ? "require" : "diagnose";
    res.connectivity_pair_explicit = connectivity_pair_explicit;
    res.connectivity_fe_index1 = connectivity_fe_index1;
    res.connectivity_fe_index2 = connectivity_fe_index2;
    const bool explicit_thread_request = options.num_threads > 0;
    const int recovery_threads =
        gelbach_recovery_team(thread_resolution.effective,
                             explicit_thread_request, n0);
    res.recovery_threads_effective = recovery_threads;
    const int G = static_cast<int>(x2_group_sizes.size()) + nfe;
    const int k1 = p + 1;
    const int ka = common_fe_mode ? p : k1;
    progress.say("starting decomposition: %lld observations, %d x1 column(s), "
                 "%d x2 column(s), %d common FE dimension(s), %d added FE "
                 "dimension(s)",
                 static_cast<long long>(n0), p, q,
                 n_common_fes, nfe);

    // ---- full model ------------------------------------------------------
    Eigen::MatrixXd X_full(n0, p + q);
    X_full.leftCols(p) = X1_in;
    if (q > 0) X_full.rightCols(q) = X2_in;
    if (weights != nullptr && weights->size() != n0) {
        throw std::runtime_error("gelbach: weights length mismatch");
    }
    if (freq_weights) {
        if (weights == nullptr) {
            throw std::runtime_error(
                "gelbach: fweights requested without a weight vector");
        }
    }
    // Full fit strategy: retain_fixed_effects makes the absorber ineligible
    // for the accelerated (auto-MLSMR) methods, so the 7+-column joint fit
    // runs several times slower. Instead: (a) run the joint fit FAST without
    // retention; (b) when FE blocks are needed, recover the per-observation
    // FE contributions with a second single-column fit on the partialled
    // outcome y - X b_full — the same recovery code path and normalization
    // the retained fit uses, at ~1/(p+q) of the absorption cost.
    // XHDFE_GELBACH_FAST_FIT=0 restores the single retained fit.
    bool gel_fast_fit = true;
    if (const char* gf = detail::runtime_value("XHDFE_GELBACH_FAST_FIT")) {
        gel_fast_fit = !(gf[0] == '0' && gf[1] == '\0');
    }
    HdfeOptions ho;
    ho.se_type = StandardErrorType::Homoskedastic;
    ho.retain_fixed_effects = !fes_in.empty() && !gel_fast_fit;
    ho.tol = options.tol;
    ho.num_threads = options.num_threads;
    ho.weights_are_frequencies = freq_weights;
    ho.weighted_cpu_route = options.weighted_cpu_route;
    ho.capture_fe_collinear_ss_ratio = true;
    const bool diagnostic_uses_first_pair =
        !common_fe_mode && nfe >= 2 &&
        ((connectivity_fe_index1 == 0 && connectivity_fe_index2 == 1) ||
         (connectivity_fe_index1 == 1 && connectivity_fe_index2 == 0));
    ho.capture_first_pair_component_stats = diagnostic_uses_first_pair;
    v11::HdfeRegressorV11 reg(ho);
    progress.say("fitting the full specification...");
    bool gelbach_cuda_available = false;
    if (options.use_gpu && !fes_in.empty()) {
        gelbach_cuda_available = hdfe::detail::cuda_backend_available();
        // Backend routing is task-local: independent Gelbach fits can select
        // CPU/CUDA concurrently without racing on XHDFE_GPU_BACKEND.
        detail::ScopedGpuBackendOverride gpu_request(
            gelbach_cuda_available ? detail::GpuBackend::Cuda
                                   : detail::GpuBackend::Cpu);
        reg.fit(y_in, X_full, fes_in, weights);
    } else {
        reg.fit(y_in, X_full, fes_in, weights);
    }
    merge_regressor_observation(
        reg, fullfit_threads_used, fullfit_active_workers);
    gprof_.mark("gel_full_fit");
    progress.say("full specification fitted: converged=%s, %d thread(s)%s",
                 reg.results().converged ? "yes" : "NO", reg.threads_used(),
                 reg.gpu_used() ? ", CUDA used" : "");
    const auto& omitted = reg.results().omitted_reason;
    const Eigen::VectorXd& fe_collinear_ratio =
        reg.results().fe_collinear_ss_ratio;
    bool near_fe_collinear = false;
    bool near_warning_enabled = true;
    if (const char* raw =
            detail::runtime_value("XHDFE_GELBACH_NEAR_COLLINEAR_WARN")) {
        near_warning_enabled = !(raw[0] == '0' && raw[1] == '\0');
    }
    for (int c = 0; c < p; ++c) {
        if (c < fe_collinear_ratio.size()) {
            const double ratio = fe_collinear_ratio[c];
            res.x1_fe_collinear_ratio[c] = ratio;
            if (ratio > kGelbachFeCollinearSsRatioTol &&
                ratio <= kGelbachNearFeCollinearWarnUpper) {
                res.x1_near_collinear_mask[c] = 1;
                near_fe_collinear = true;
            }
        }
    }
    if (near_fe_collinear && near_warning_enabled) {
        res.notes +=
            "WARNING: near-FE-collinear focal; component split and SEs may "
            "be unreliable. Consider absorbedtargets() if the column is "
            "conceptually FE-invariant. ";
    }
    std::vector<int> active_x1;
    if (!absorbed_target_mode) {
        // Keep the established estimand on a branch with no absorbed-target
        // bookkeeping in its hot path.
        for (int c = 0; c < p + q; ++c) {
            const int reason = c < static_cast<int>(omitted.size())
                                   ? omitted[static_cast<std::size_t>(c)]
                                   : 0;
            if (reason != 0) {
                throw std::runtime_error(
                    "gelbach: the full specification is rank deficient after "
                    "absorbing fixed effects; every undeclared x1/x2 column must "
                    "be uniquely identified (remove duplicate, overlapping, or "
                    "collinear columns)");
            }
        }
    } else {
        active_x1.reserve(static_cast<std::size_t>(p));
        for (int c = 0; c < p + q; ++c) {
            const int reason = c < static_cast<int>(omitted.size())
                                   ? omitted[static_cast<std::size_t>(c)]
                                   : 0;
            const bool declared =
                c < p && declared_absorbed[static_cast<std::size_t>(c)] != 0;
            if (declared) {
                // This is a different, explicitly constrained estimand.  It
                // is admissible only when the target itself is in the FE
                // span. A generic rank omission (reason 2), or a target that
                // remains identified, must never be silently re-labelled as
                // absorbed.
                if (reason != 1) {
                    throw std::runtime_error(
                        "gelbach: every declared absorbed target must be omitted "
                        "specifically because it is collinear with the absorbed "
                        "fixed effects");
                }
                res.x1_absorbed[c] = 1;
            } else if (reason != 0) {
                throw std::runtime_error(
                    "gelbach: the full specification is rank deficient after "
                    "absorbing fixed effects; every undeclared x1/x2 column must "
                    "be uniquely identified (remove duplicate, overlapping, or "
                    "collinear columns)");
            }
            if (c < p && reason == 0) {
                active_x1.push_back(c);
            }
        }
    }
    const int p_score = absorbed_target_mode
                            ? static_cast<int>(active_x1.size())
                            : p;
    const int score_design_cols = p_score + q;
#ifdef _OPENMP
    // The remainder of the command is recovery/decomposition/covariance work.
    // Its task-local ICV must match the phase budget, especially in automatic
    // mode where the command capacity can be 48 while the phase policy is 1.
    omp_set_dynamic(0);
    omp_set_num_threads(recovery_threads);
#endif
    // (b) separate FE recovery on the kept sample (fast-fit mode only).
    // A retained 1-column fit would spend ~95% of its time in non-accelerated
    // GS sweeps whose alphas get discarded when the hybrid check falls back to
    // the map recovery — so call the map recovery directly on partial and
    // replicate the v11 post-recovery normalization (Component style default).
    std::vector<Eigen::VectorXd> fe_effects_sep;
    Eigen::MatrixXd W_pre;  // demeaned [x1, x2] reused by the sandwich VCE below
    std::unique_ptr<v11::HdfeRegressorV11> reg_ret;  // reference-fallback fit
    if (gel_fast_fit && !fes_in.empty()) {
        recovery_phase_executed = true;
        progress.say("recovering fixed-effect blocks with certified MLSMR "
                     "(%d internal thread%s)...",
                     recovery_threads, recovery_threads == 1 ? "" : "s");
        const Eigen::VectorXi& keep0 = reg.results().sample_index;
        const Eigen::Index nk = keep0.size();
        Eigen::VectorXd partial(nk);
        const Eigen::VectorXd& cf = reg.results().coefficients;
        const int ncf = static_cast<int>(cf.size()) - (cf.size() == p + q + 1 ? 1 : 0);
        std::vector<Eigen::VectorXi> fes_k(fes_in.size());
        for (std::size_t d = 0; d < fes_in.size(); ++d) {
            fes_k[d].resize(nk);
        }
        Eigen::VectorXd w_k;
        if (weights != nullptr) {
            w_k.resize(nk);
        }
        {
            ObservedParallelRegion observed_recovery_prep(
                &recovery_observer, nk > 0, recovery_threads);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(recovery_threads > 1 && nk > 0) num_threads(recovery_threads)
#endif
            for (Eigen::Index i = 0; i < nk; ++i) {
                observed_recovery_prep.observe_work();
                const Eigen::Index r0 = keep0[i];
                double acc = y_in[r0];
                for (int c = 0; c < ncf && c < p + q; ++c) {
                    acc -= X_full(r0, c) * cf[c];
                }
                partial[i] = acc;
                for (std::size_t d = 0; d < fes_in.size(); ++d) {
                    fes_k[d][i] = fes_in[d][r0];
                }
                if (weights != nullptr) {
                    w_k[i] = (*weights)[r0];
                }
            }
        }
        const Eigen::VectorXd* wk_ptr = weights != nullptr ? &w_k : nullptr;
        // Warm start: one MLSMR solve on partial (~8 Krylov iterations) gives
        // near-converged per-level alphas; the exact map recovery then only
        // polishes the small residual (1-2 sweeps) under its usual stopping
        // rule. From-scratch GS recovery on this graph needs ~70 sweeps.
        // Fail-closed: any non-convergence falls back to from-scratch recovery.
        bool warm_recovery = !fes_k.empty();
        if (const char* wr = detail::runtime_value("XHDFE_GELBACH_WARM_RECOVERY")) {
            warm_recovery = warm_recovery && !(wr[0] == '0' && wr[1] == '\0');
        }
        bool warm_done = false;
        // For sandwich VCEs the within transform needs demeaned [x1, x2] as
        // well — feed those columns to the SAME MLSMR call so one
        // preconditioner build and one batched multi-RHS solve serve both the
        // FE recovery warm start (y-slot alphas) and the within matrix W.
        const bool want_W =
            options.vce != GelbachVce::Unadjusted && score_design_cols > 0;
        if (warm_recovery) {
            HdfeOptions mo = ho;
            mo.absorption_method = AbsorptionMethod::Mlsmr;
            mo.retain_fixed_effects = true;
            mo.num_threads = recovery_threads;
            mo.num_threads_explicit = explicit_thread_request;
            mo.parallel_observer = &recovery_observer;
            // No ridge: with the default krylov_lambda the recovered alphas
            // carry a lambda*A^{-1}*alpha bias that explodes in the slow
            // directions of ill-conditioned FE graphs (observed 1e-5-level
            // per-dim splits) while the GS gradient stays ~lambda*alpha/counts
            // — invisible to any polish-side certificate. Solving the exact
            // normal equations removes the bias at the source.
            mo.krylov_lambda = 0.0;
            Eigen::MatrixXd xin(nk, want_W ? score_design_cols : 0);
            if (want_W) {
                if (!absorbed_target_mode) {
                    ObservedParallelRegion observed_w_prep(
                        &recovery_observer, nk > 0, recovery_threads);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(recovery_threads > 1 && nk > 0) num_threads(recovery_threads)
#endif
                    for (Eigen::Index i = 0; i < nk; ++i) {
                        observed_w_prep.observe_work();
                        xin.row(i) = X_full.row(keep0[i]);
                    }
                } else {
                    ObservedParallelRegion observed_w_prep(
                        &recovery_observer, nk > 0, recovery_threads);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(recovery_threads > 1 && nk > 0) num_threads(recovery_threads)
#endif
                    for (Eigen::Index i = 0; i < nk; ++i) {
                        observed_w_prep.observe_work();
                        int out = 0;
                        for (const int c : active_x1) {
                            xin(i, out++) = X_full(keep0[i], c);
                        }
                        for (int c = 0; c < q; ++c) {
                            xin(i, out++) = X_full(keep0[i], p + c);
                        }
                    }
                }
            }
            detail::AbsorptionResult ares =
                detail::absorb_fixed_effects_mlsmr(partial, xin, fes_k, wk_ptr, mo);
            const std::size_t rd = fes_k.size();
            if (ares.converged && ares.fe_means.size() == rd &&
                ares.fe_group_ids.size() == rd && ares.fe_levels.size() == rd) {
                std::vector<Eigen::VectorXd> warm(rd);
                Eigen::VectorXd resid = partial;
                for (std::size_t d = 0; d < rd; ++d) {
                    warm[d].resize(nk);
                    const std::vector<int>& gid = ares.fe_group_ids[d];
                    const Eigen::VectorXd& lev = ares.fe_means[d];
                    ObservedParallelRegion observed_warm_scatter(
                        &recovery_observer, nk > 0, recovery_threads);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(recovery_threads > 1 && nk > 0) num_threads(recovery_threads)
#endif
                    for (Eigen::Index i = 0; i < nk; ++i) {
                        observed_warm_scatter.observe_work();
                        const double v = lev[gid[static_cast<std::size_t>(i)]];
                        warm[d][i] = v;
                        resid[i] -= v;
                    }
                }
                // Convergence gate (fail-closed): accept the warm path only
                // when the polish CONVERGES at the estimation tolerance within
                // a few sweeps; anything else falls back to the full retained
                // fit (bitwise the reference path). Note on ill-conditioned FE
                // graphs: the accepted warm solution certifies a ~tol gradient
                // (tighter than the legacy retained path's fe_tolerance
                // criterion), so the per-dimension FE split can differ from
                // pre-2.14.1 output at the fe_tolerance/mu_min level there —
                // the warm answer is the more-converged one (see the zigzag
                // precedent). XHDFE_GELBACH_FAST_FIT=0 restores legacy output.
                HdfeOptions po = ho;
                po.fe_tolerance = ho.tol > 0.0 ? ho.tol : 1e-8;
                po.num_threads = recovery_threads;
                po.num_threads_explicit = explicit_thread_request;
                po.parallel_observer = &recovery_observer;
                detail::FeRecoveryResult rec = detail::recover_fixed_effects_group_ids(
                    resid, ares.fe_group_ids, ares.fe_levels, wk_ptr, po,
                    ares.fe_weight_sums.empty() ? nullptr : &ares.fe_weight_sums);
                if (gprof_.on) {
                    std::fprintf(stderr,
                                 "[akm-profile]   gel gate: mlsmr_it=%d mlsmr_ok=%d "
                                 "polish_it=%d polish_delta=%.3e polish_ok=%d\n",
                                 ares.iterations, ares.converged ? 1 : 0,
                                 rec.iterations, rec.max_delta,
                                 rec.converged ? 1 : 0);
                }
                if (rec.converged && rec.contributions.size() == rd &&
                    rec.iterations <= 3) {
                    fe_effects_sep = std::move(warm);
                    for (std::size_t d = 0; d < rd; ++d) {
                        fe_effects_sep[d].noalias() += rec.contributions[d];
                    }
                    warm_done = true;
                    if (want_W) {
                        W_pre = std::move(ares.X_tilde);
                    }
                }
            }
        }
        if (!warm_done) {
            // Reference fallback: rerun the FULL retained fit on the original
            // inputs (the exact pre-fast-path code) so every downstream
            // quantity — coefficients, covariance, residuals, FE effects —
            // is bitwise the reference on graphs the warm start cannot
            // certify. CAUTION (adversarial audit G1, 09jul2026): the
            // retained fit's own per-dimension FE split carries a WEAKER
            // certificate than the fast path (GS map recovery; its
            // update-size stopping rule is blind to slow graph modes and can
            // return a materially wrong split with converged=1 on
            // ill-conditioned FE graphs). The numbers are kept bitwise for
            // A/B reproducibility, but the split is cross-checked against
            // one MLSMR exact-normal-equations solve further down and
            // flagged loudly when it fails.
            HdfeOptions hr = ho;
            hr.retain_fixed_effects = true;
            reg_ret.reset(new v11::HdfeRegressorV11(hr));
            reg_ret->fit(y_in, X_full, fes_in, weights);
            merge_regressor_observation(
                *reg_ret, fullfit_threads_used, fullfit_active_workers);
            gel_fast_fit = false;
            gprof_.mark("gel_fe_recovery");
        }
        // Post-recovery normalization: warm path only (the retained-fit
        // fallback normalizes inside v11).
        if (warm_done) {
            normalize_fe_effects_component_style(fe_effects_sep, fes_k, wk_ptr);
            gprof_.mark("gel_fe_recovery");
            progress.say("fixed-effect recovery certified");
        }  // warm_done normalization
    }
    // regu: the regressor every downstream quantity reads from — the fast fit
    // normally, or the reference-fallback retained fit when the gate rejected.
    const v11::HdfeRegressorV11& regu = reg_ret ? *reg_ret : reg;
    res.gpu_used = regu.gpu_used();
    res.gpu_status_code = regu.gpu_status_code();
    res.gpu_attempted = regu.gpu_attempted();
    res.gpu_absorption_converged = regu.gpu_absorption_converged();
    res.gpu_absorption_iterations = regu.gpu_absorption_iterations();
    res.cuda_tail_code = regu.cuda_tail_code();
    if (options.use_gpu && fes_in.empty()) {
        res.gpu_status_code = 6;
    } else if (options.use_gpu && !gelbach_cuda_available) {
        res.gpu_used = false;
        res.gpu_status_code = 2;
        res.gpu_attempted = false;
        res.gpu_absorption_converged = false;
        res.gpu_absorption_iterations = 0;
        res.cuda_tail_code = 0;
        res.notes +=
            "GPU requested but unavailable; full-model absorption used CPU. ";
    }
    res.gpu_requested =
        options.use_gpu || res.gpu_attempted || res.gpu_status_code != 0;
    res.gpu_backend = res.gpu_used ? "cuda" : "cpu";
    res.gpu_status = gelbach_gpu_status_name(res.gpu_status_code);
    if (res.gpu_status_code == detail::kGpuStatusCpuRestartAfterCuda) {
        res.notes += "CPU MLSMR restarted the full-model projection from the original data after the CUDA attempt. ";
    }
    if (!regu.results().converged) {
        res.converged = false;
        res.notes += "full-model absorption did not converge. ";
    }
    const Eigen::VectorXd coefs = regu.results().coefficients;
    const bool has_cons = coefs.size() == p + q + 1;
    res.b_full = coefs.head(p);
    if (absorbed_target_mode) {
        for (int c = 0; c < p; ++c) {
            if (res.x1_absorbed[c] != 0) {
                // The engine expands omitted coefficients as zero. Assign the
                // constraint explicitly so callers cannot mistake signed zero
                // or stale storage for an estimate.
                res.b_full[c] = 0.0;
            }
        }
    }
    const Eigen::VectorXd b2 = coefs.segment(p, q);
    res.beta2 = b2;
    res.beta2_cov = Eigen::MatrixXd::Constant(
        q, q, std::numeric_limits<double>::quiet_NaN());
    const int n_observed_groups = static_cast<int>(x2_group_sizes.size());
    int max_group_width = 0;
    for (const int width : x2_group_sizes) {
        max_group_width = std::max(max_group_width, width);
    }
    res.gamma = Eigen::MatrixXd::Constant(
        max_group_width, n_observed_groups,
        std::numeric_limits<double>::quiet_NaN());
    {
        int cursor = 0;
        for (int g = 0; g < n_observed_groups; ++g) {
            const int width = x2_group_sizes[static_cast<std::size_t>(g)];
            res.gamma.col(g).head(width) = b2.segment(cursor, width);
            cursor += width;
        }
    }
    const Eigen::MatrixXd V_hom = regu.results().covariance;
    const Eigen::VectorXd e = regu.results().residuals;
    const double df_full = regu.results().df_resid;
    res.df_full = df_full;
    if (!(df_full > 0.0) || !(df_full < 1e300)) {
        throw std::runtime_error(
            "gelbach: insufficient full-model residual degrees of freedom "
            "(df_full must be positive)");
    }

    // restrict to the kept sample (singleton dropping)
    const Eigen::VectorXi& keep = regu.results().sample_index;
    if (options.capture_sample_provenance || options.return_sample_index) {
        res.sample_hash = gelbach_retained_sample_hash(n0, keep);
        res.sample_hash_algorithm = "fnv1a64-le-v1";
        res.sample_index_scope = "input_rows_zero_based";
    }
    if (options.return_sample_index) {
        res.sample_index = keep;
    }
    const Eigen::Index n = keep.size();
    Eigen::VectorXd y(n);
    Eigen::MatrixXd X1(n, p);
    Eigen::MatrixXd X2(n, q);
    std::vector<Eigen::VectorXi> fes(fes_in.size());
    Eigen::VectorXi ccodes;
    int n_clusters = 0;
    for (Eigen::Index i = 0; i < n; ++i) {
        y[i] = y_in[keep[i]];
        X1.row(i) = X1_in.row(keep[i]);
        if (q > 0) X2.row(i) = X2_in.row(keep[i]);
    }
    // The downstream decomposition uses the kept X1/X2 matrices. Release the
    // full pre-singleton design now; at AKM scale this lowers peak resident
    // memory by several gigabytes without changing any arithmetic.
    X_full = Eigen::MatrixXd();
    for (std::size_t d = 0; d < fes_in.size(); ++d) {
        fes[d].resize(n);
        for (Eigen::Index i = 0; i < n; ++i) fes[d][i] = fes_in[d][keep[i]];
    }
    Eigen::VectorXd w_raw;
    if (weights != nullptr) {
        w_raw.resize(n);
        for (Eigen::Index i2 = 0; i2 < n; ++i2) w_raw[i2] = (*weights)[keep[i2]];
    }
    if (nfe == 1) {
        res.fe_split_status = "single_fe_dimension";
    } else if (nfe >= 2) {
        v11::FeComponentStats mobility;
        if (diagnostic_uses_first_pair) {
            mobility = regu.first_pair_component_stats();
        }
        if (mobility.num_components <= 0) {
            mobility = v11::compute_first_pair_component_stats(
                fes[static_cast<std::size_t>(
                    n_common_fes + connectivity_fe_index1)],
                fes[static_cast<std::size_t>(
                    n_common_fes + connectivity_fe_index2)],
                weights != nullptr ? &w_raw : nullptr);
        }
        if (mobility.num_components <= 0) {
            throw std::runtime_error(
                "gelbach: first-pair FE mobility graph is empty on the "
                "retained sample");
        }
        res.n_mobility_components = mobility.num_components;
        res.largest_mobility_component_n_obs =
            mobility.largest_component_n_obs;
        res.largest_mobility_component_share =
            mobility.largest_component_obs_share;
        res.largest_mobility_component_weight_share =
            mobility.largest_component_weight_share;
        if (common_fe_mode) {
            res.mobility_component_scope = connectivity_pair_explicit
                ? "selected_added_fe_pair"
                : "first_two_added_fe_dimensions";
        } else {
            res.mobility_component_scope = connectivity_pair_explicit
                ? "selected_fe_pair"
                : "first_two_fe_dimensions";
        }
        res.connectivity_pair_status =
            mobility.num_components == 1 ? "connected" : "disconnected";

        if (common_fe_mode) {
            res.fe_split_status = "not_certified_with_common_fes";
            res.notes +=
                "WARNING: per-added-FE-dimension X1-row contributions are "
                "not connectivity-certified in the presence of common FEs; "
                "the selected added-FE-pair diagnostic is informative but is "
                "not a rank certificate for the union FE design. Use the "
                "normalization-invariant fe_total subtotal unless "
                "identification is established externally. ";
        } else if (nfe == 2) {
            if (mobility.num_components == 1) {
                res.fe_split_identified = true;
                res.fe_split_status = "identified_two_way";
            } else {
                res.fe_split_status = "normalization_dependent";
                res.notes +=
                    "WARNING: per-FE-dimension X1-row contributions are "
                    "normalization-dependent: the selected FE pair forms " +
                    std::to_string(mobility.num_components) +
                    " mobility components in the retained sample. Use the "
                    "normalization-invariant fe_total subtotal or restrict "
                    "and refit on a connected component. ";
            }
        } else {
            res.fe_split_status = "not_certified_multiway";
            res.notes +=
                "WARNING: per-FE-dimension X1-row contributions are not "
                "connectivity-certified for three or more FE dimensions; "
                "a selected-pair diagnostic is not a multiway rank "
                "certificate. Use the "
                "normalization-invariant fe_total subtotal unless "
                "identification is established externally. ";
            if (mobility.num_components > 1) {
                res.notes +=
                    "The selected FE pair is itself disconnected (" +
                    std::to_string(mobility.num_components) +
                    " retained-sample components). ";
            }
        }
        if (options.require_connected_fe_split &&
            !res.fe_split_identified) {
            throw std::runtime_error(
                "gelbach: connected(require) failed: the selected FE pair "
                "has " + std::to_string(mobility.num_components) +
                " mobility components in the retained sample; rerun in "
                "diagnose mode to inspect the normalization-safe fe_total");
        }
    }
    {
        int first = 0;
        for (std::size_t g = 0; g < x2_group_sizes.size(); ++g) {
            const int width = x2_group_sizes[g];
            if (gelbach_x2_group_ill_conditioned(
                    X2, first, width, weights != nullptr ? &w_raw : nullptr)) {
                res.notes +=
                    "warning: observed x2 group " + std::to_string(g + 1) +
                    " is severely ill-conditioned (near-collinear columns); "
                    "its Gelbach split standard errors can be sensitive to "
                    "rounding and solver tolerance. ";
            }
            first += width;
        }
    }
    // Legacy / gate-reject fallback certification (adversarial audit G1,
    // 09jul2026): the retained fit recovers the per-dimension FE split with
    // GS map sweeps whose update-size stopping rule is blind to the slow
    // modes of ill-conditioned FE graphs — it can return a materially wrong
    // split (sign flips observed) while reporting converged=1 and a clean
    // identity gap. Cross-check the split against one MLSMR solve of the
    // exact normal equations (the only certificate that held in the audits)
    // plus the same gated polish the fast path uses. The reported NUMBERS
    // are never changed here (XHDFE_GELBACH_FAST_FIT=0 stays bitwise
    // A/B-reproducible); a failed cross-check sets converged=false and says
    // so in notes, and an unavailable cross-check is noted softly.
    if (!gel_fast_fit && !fes_in.empty() && n > 0) {
        recovery_phase_executed = true;
        const auto& fe_eff = regu.results().fe_effects;
        if (fe_eff.size() == fes_in.size() &&
            fe_eff[0].size() == n) {
            Eigen::VectorXd partial = e;
            for (const auto& fd : fe_eff) partial += fd;
            const Eigen::VectorXd* wk_cert = weights != nullptr ? &w_raw : nullptr;
            HdfeOptions mo = ho;
            mo.absorption_method = AbsorptionMethod::Mlsmr;
            mo.retain_fixed_effects = true;
            mo.num_threads = recovery_threads;
            mo.num_threads_explicit = explicit_thread_request;
            mo.parallel_observer = &recovery_observer;
            mo.krylov_lambda = 0.0;
            Eigen::MatrixXd xin(n, 0);
            detail::AbsorptionResult ares =
                detail::absorb_fixed_effects_mlsmr(partial, xin, fes, wk_cert, mo);
            bool check_ran = false;
            const std::size_t rd = fes.size();
            if (ares.converged && ares.fe_means.size() == rd &&
                ares.fe_group_ids.size() == rd && ares.fe_levels.size() == rd) {
                std::vector<Eigen::VectorXd> cand(rd);
                Eigen::VectorXd resid = partial;
                for (std::size_t d = 0; d < rd; ++d) {
                    cand[d].resize(n);
                    const std::vector<int>& gid = ares.fe_group_ids[d];
                    const Eigen::VectorXd& lev = ares.fe_means[d];
                    for (Eigen::Index i = 0; i < n; ++i) {
                        const double v = lev[gid[static_cast<std::size_t>(i)]];
                        cand[d][i] = v;
                        resid[i] -= v;
                    }
                }
                HdfeOptions po = ho;
                po.fe_tolerance = ho.tol > 0.0 ? ho.tol : 1e-8;
                po.num_threads = recovery_threads;
                po.num_threads_explicit = explicit_thread_request;
                po.parallel_observer = &recovery_observer;
                detail::FeRecoveryResult rec = detail::recover_fixed_effects_group_ids(
                    resid, ares.fe_group_ids, ares.fe_levels, wk_cert, po,
                    ares.fe_weight_sums.empty() ? nullptr : &ares.fe_weight_sums);
                if (rec.converged && rec.contributions.size() == rd) {
                    for (std::size_t d = 0; d < rd; ++d) {
                        cand[d].noalias() += rec.contributions[d];
                    }
                    normalize_fe_effects_component_style(cand, fes, wk_cert);
                    double rel = 0.0;
                    for (std::size_t d = 0; d < rd; ++d) {
                        const double scale =
                            std::max(1.0, fe_eff[d].cwiseAbs().maxCoeff());
                        rel = std::max(
                            rel,
                            (cand[d] - fe_eff[d]).cwiseAbs().maxCoeff() / scale);
                    }
                    check_ran = true;
                    if (rel > 1e-3) {
                        res.converged = false;
                        res.notes +=
                            "per-dimension FE split failed the exact-normal-"
                            "equations cross-check on this graph "
                            "(ill-conditioned); FE-block deltas from this "
                            "legacy/fallback path are unreliable — use the "
                            "default fast path. ";
                    }
                }
            }
            if (!check_ran) {
                res.notes +=
                    "per-dimension FE split could not be independently "
                    "certified on this graph. ";
            }
        }
    }
    const Eigen::VectorXi* ccodes_ptr = nullptr;
    if (cluster != nullptr) {
        if (cluster->size() != n0) throw std::runtime_error("gelbach: cluster length mismatch");
        // vce is the single source of truth: cluster ids supplied with a
        // non-cluster vce are ignored (previously the meat and multipliers
        // silently switched to the clustered estimator while the caller had
        // asked for — and the output was labelled — robust/unadjusted).
        if (options.vce == GelbachVce::Cluster) {
            std::unordered_map<int, int> lev;
            ccodes.resize(n);
            for (Eigen::Index i = 0; i < n; ++i) {
                auto it = lev.find((*cluster)[keep[i]]);
                if (it == lev.end()) it = lev.emplace((*cluster)[keep[i]], n_clusters++).first;
                ccodes[i] = it->second;
            }
            ccodes_ptr = &ccodes;
            if (n_clusters < 2) {
                throw std::runtime_error(
                    "gelbach: cluster vce requires at least two clusters");
            }
            res.n_clusters = n_clusters;
            if (n_clusters < kGelbachFewClusterWarningThreshold) {
                res.notes +=
                    "WARNING: few clusters (G < 30); one-way cluster-robust "
                    "inference may be unreliable. Consult the few-cluster "
                    "robust-inference literature. ";
            }
        }
    }
    res.n_singletons_dropped =
        static_cast<long long>(regu.results().num_singletons);

    // weights: wq = moment weight (aweights normalized to sum n), sf = score
    // factor for the sandwich meat, n_eff = effective observation count
    // (aweights: n; fweights: sum w). Matches b1x2 / Stata _robust
    // conventions exactly (validated). fweights score factor: sqrt(w) is
    // correct only for the ROBUST meat, where each row's outer product then
    // carries weight w (a row stands for w identical observations); under
    // clustering the meat sums score rows within a cluster BEFORE the outer
    // product, so a row standing for w copies must contribute w*z, not
    // sqrt(w)*z — scoring sqrt(w) there understates the SEs (~sqrt(w-bar)x;
    // fw-x-cluster audit finding F2, 09jul2026, fixed to match the
    // row-expanded definition and b1x2 on expanded data).
    Eigen::VectorXd wq = Eigen::VectorXd::Ones(n);
    Eigen::VectorXd sf = Eigen::VectorXd::Ones(n);
    double n_eff = static_cast<double>(n);
    std::int64_t n_eff_frequency = static_cast<std::int64_t>(n);
    if (weights != nullptr) {
        if (freq_weights) {
            wq = w_raw;
            sf = options.vce == GelbachVce::Cluster ? w_raw
                                                    : w_raw.cwiseSqrt();
            n_eff_frequency =
                checked_frequency_weight_sum(w_raw, "gelbach");
            n_eff = static_cast<double>(n_eff_frequency);
        } else {
            wq = w_raw * (static_cast<double>(n) / w_raw.sum());
            sf = wq;
        }
    }
    // Preserve the historical n_obs row-count contract (and the standard
    // path's bit-identical output).  Report Stata's sum-of-fweights N through
    // the explicit additive field used by human-facing displays.
    res.n_obs = static_cast<long long>(n);
    res.n_obs_effective = freq_weights && weights != nullptr
                              ? n_eff_frequency
                              : static_cast<long long>(n);
    if (absorbed_target_mode) {
        res.absorbing_fe_index =
            options.vce == GelbachVce::Cluster
                ? gelbach_absorbing_cluster_fe(
                      X1, options.absorbed_x1, fes, n_common_fes, nfe,
                      ccodes_ptr, n_clusters, wq)
                : -1;
        res.absorbed_target_inference_valid = res.absorbing_fe_index >= 0;
    }

    std::vector<Eigen::VectorXi> common_fes;
    common_fes.reserve(static_cast<std::size_t>(n_common_fes));
    for (int d = 0; d < n_common_fes; ++d) {
        common_fes.push_back(fes[static_cast<std::size_t>(d)]);
    }

    // ---- base model (X1 + common FEs) -----------------------------------
    HdfeOptions hb;
    hb.se_type = StandardErrorType::Homoskedastic;
    hb.drop_singletons = false;
    hb.tol = options.tol;
    hb.num_threads = recovery_threads;
    hb.weights_are_frequencies = freq_weights;
    hb.weighted_cpu_route = options.weighted_cpu_route;
    v11::HdfeRegressorV11 breg(hb);
    progress.say("fitting the base specification...");
    breg.fit(y, X1, common_fes, weights != nullptr ? &w_raw : nullptr);
    covariance_phase_executed = true;
    merge_regressor_observation(
        breg, covariance_threads_used, covariance_active_workers);
    if (!breg.results().converged) {
        throw std::runtime_error(
            "gelbach: common-FE base-model absorption did not converge");
    }
    for (int c = 0; c < p; ++c) {
        const auto& omitted = breg.results().omitted_reason;
        if (c < static_cast<int>(omitted.size()) &&
            omitted[static_cast<std::size_t>(c)] != 0) {
            throw std::runtime_error(
                "gelbach: the base specification is rank deficient after "
                "absorbing common FEs; every x1 column must be uniquely "
                "identified in the base estimand");
        }
    }
    gprof_.mark("gel_base_reg");
    progress.say("base specification fitted");
    const Eigen::VectorXd bco = breg.results().coefficients;
    res.b_base = bco.head(p);

    // ---- component outcomes and common-FE within representation ----------
    std::vector<Eigen::VectorXd> H(G), vres(G), dvec(G);
    std::vector<Eigen::MatrixXd> gam(G);  // ka x q_g; empty for FE blocks
    std::vector<std::pair<int, int>> span(G, {-1, -1});
    Eigen::MatrixXd X1t(n, ka);
    Eigen::MatrixXd X2_aux(n, q);
    if (!common_fe_mode) {
        X1t.leftCols(p) = X1;
        X1t.col(p).setOnes();
        X2_aux = X2;
        int cursor = 0;
        int gi = 0;
        for (int gsz : x2_group_sizes) {
            H[gi] = X2.middleCols(cursor, gsz) * b2.segment(cursor, gsz);
            span[gi] = {cursor, cursor + gsz};
            cursor += gsz;
            ++gi;
        }
        for (int d = 0; d < nfe; ++d, ++gi) {
            const std::size_t union_d =
                static_cast<std::size_t>(n_common_fes + d);
            H[gi] = gel_fast_fit
                ? fe_effects_sep[union_d]
                : regu.results().fe_effects[union_d];
        }
    } else {
        // Frisch-Waugh-Lovell representation for the conditional estimand:
        // residualize X1, X2, and every added-FE fitted component against the
        // common FE space on exactly the full model's retained sample.
        const int batch_cols = p + q + nfe;
        Eigen::MatrixXd batch(n, batch_cols);
        batch.leftCols(p) = X1;
        if (q > 0) batch.middleCols(p, q) = X2;
        for (int d = 0; d < nfe; ++d) {
            const std::size_t union_d =
                static_cast<std::size_t>(n_common_fes + d);
            batch.col(p + q + d) = gel_fast_fit
                ? fe_effects_sep[union_d]
                : regu.results().fe_effects[union_d];
        }
        HdfeOptions hc;
        hc.se_type = StandardErrorType::Homoskedastic;
        hc.fit_intercept = false;
        hc.drop_singletons = false;
        hc.tol = options.tol;
        hc.num_threads = recovery_threads;
        hc.weights_are_frequencies = freq_weights;
        v11::HdfeRegressorV11 creg(hc);
        const detail::AbsorptionResult cab = creg.partial_out(
            batch.col(0), batch.rightCols(batch_cols - 1), common_fes,
            weights != nullptr ? &w_raw : nullptr);
        merge_regressor_observation(
            creg, covariance_threads_used, covariance_active_workers);
        if (!cab.converged) {
            throw std::runtime_error(
                "gelbach: common-FE auxiliary absorption did not converge");
        }
        Eigen::MatrixXd within(n, batch_cols);
        within.col(0) = cab.y_tilde;
        within.rightCols(batch_cols - 1) = cab.X_tilde;
        X1t = within.leftCols(p);
        if (q > 0) X2_aux = within.middleCols(p, q);
        int cursor = 0;
        int gi = 0;
        for (int gsz : x2_group_sizes) {
            H[gi] =
                X2_aux.middleCols(cursor, gsz) * b2.segment(cursor, gsz);
            span[gi] = {cursor, cursor + gsz};
            cursor += gsz;
            ++gi;
        }
        for (int d = 0; d < nfe; ++d, ++gi) {
            H[gi] = within.col(p + q + d);
        }
        res.notes +=
            "common FEs were conditioned out of the base, full, and "
            "auxiliary equations; intercept contributions are not reported "
            "because they depend on common-FE normalization. ";
    }

    // ---- aux regressions of each H_g on common-within X1 -----------------
    const Eigen::MatrixXd X1tw = wq.asDiagonal() * X1t;
    const Eigen::MatrixXd X1_cross = X1t.transpose() * X1tw;
    const Eigen::MatrixXd P =
        X1_cross.ldlt().solve(Eigen::MatrixXd::Identity(ka, ka));

    // The denominator covariance and its cross-covariance with every
    // component are part of the public share=base contract.  Use the base
    // regression's own Stata/regress finite-sample correction; this is
    // intentionally distinct from q_big on the stacked Gelbach equations.
    const double df_base = common_fe_mode
        ? breg.results().df_resid
        : n_eff - static_cast<double>(k1);
    res.df_base = df_base;
    if (!(df_base > 0.0) ||
        (!common_fe_mode && bco.size() != k1) ||
        (common_fe_mode && bco.size() < p)) {
        throw std::runtime_error(
            "gelbach: insufficient base-model residual degrees of freedom");
    }
    const Eigen::VectorXd u_base = common_fe_mode
        ? breg.results().residuals
        : y - X1t * bco;
    Eigen::MatrixXd base_cov_aux;
    if (options.vce == GelbachVce::Unadjusted) {
        const double sigma2_base =
            (wq.array() * u_base.array().square()).sum() / df_base;
        base_cov_aux = sigma2_base * P;
    } else {
        const Eigen::VectorXd base_score = sf.cwiseProduct(u_base);
        const Eigen::MatrixXd Zbase =
            X1t.array().colwise() * base_score.array();
        const Eigen::MatrixXd Mbase =
            cluster_meat(Zbase, ccodes_ptr, n_clusters);
        double correction = n_eff / df_base;
        if (ccodes_ptr != nullptr) {
            const double gc = static_cast<double>(n_clusters);
            correction = (n_eff - 1.0) / df_base * gc / (gc - 1.0);
        }
        base_cov_aux = correction * (P * Mbase * P);
    }
    if (common_fe_mode) {
        res.base_cov = Eigen::MatrixXd::Constant(
            k1, k1, std::numeric_limits<double>::quiet_NaN());
        res.base_cov.topLeftCorner(p, p) = base_cov_aux;
    } else {
        res.base_cov = base_cov_aux;
    }

    {
        int cursor = 0;
        int gi = 0;
        for (int gsz : x2_group_sizes) {
            gam[gi] =
                P * (X1tw.transpose() * X2_aux.middleCols(cursor, gsz));
            span[gi] = {cursor, cursor + gsz};
            cursor += gsz;
            ++gi;
        }
    }
    const double diagnostic_nan =
        std::numeric_limits<double>::quiet_NaN();
    res.auxiliary_loadings = Eigen::MatrixXd::Constant(k1, q, diagnostic_nan);
    res.auxiliary_loading_ss_ratio =
        Eigen::VectorXd::Constant(n_observed_groups, diagnostic_nan);
    res.auxiliary_loading_rank =
        Eigen::VectorXi::Zero(n_observed_groups);
    res.auxiliary_loading_condition_number =
        Eigen::VectorXd::Constant(n_observed_groups, diagnostic_nan);
    res.auxiliary_loading_max_abs_z =
        Eigen::MatrixXd::Constant(k1, n_observed_groups, diagnostic_nan);
    res.auxiliary_loading_pvalue =
        Eigen::MatrixXd::Constant(k1, n_observed_groups, diagnostic_nan);
    res.auxiliary_loading_test_evaluated =
        Eigen::MatrixXi::Zero(k1, n_observed_groups);
    res.beta2_wald_stat =
        Eigen::VectorXd::Constant(n_observed_groups, diagnostic_nan);
    res.beta2_wald_df = Eigen::VectorXi::Zero(n_observed_groups);
    res.beta2_wald_pvalue =
        Eigen::VectorXd::Constant(n_observed_groups, diagnostic_nan);
    res.contribution_gradient_norm =
        Eigen::MatrixXd::Constant(k1, n_observed_groups, diagnostic_nan);
    res.regular_inference_valid =
        Eigen::MatrixXi::Zero(k1, n_observed_groups);
    res.regular_inference_status.assign(
        static_cast<std::size_t>(k1 * n_observed_groups), "not_certified");
    if (common_fe_mode) {
        for (int g = 0; g < n_observed_groups; ++g) {
            res.regular_inference_status[
                static_cast<std::size_t>(g * k1 + p)] =
                "not_applicable_common_fe_intercept";
        }
    }
    res.regular_inference_all_valid = true;
    res.regularity_test_alpha = kGelbachRegularityTestAlpha;
    const double regularity_component_alpha =
        res.regularity_test_alpha / 2.0;

    // X2 is column-major.  Accumulate the weighted sums of squares one
    // contiguous column at a time, once, instead of rescanning short dynamic
    // row segments for every block.  These values feed diagnostics only.
    Eigen::VectorXd x2_weighted_ss = Eigen::VectorXd::Zero(q);
    for (int j = 0; j < q; ++j) {
        x2_weighted_ss[j] =
            (wq.array() * X2_aux.col(j).array().square()).sum();
    }
    for (int g = 0; g < n_observed_groups; ++g) {
        const int first = span[g].first;
        const int width = span[g].second - span[g].first;
        res.auxiliary_loadings.topRows(ka).middleCols(first, width) = gam[g];

        const double raw_ss =
            x2_weighted_ss.segment(first, width).sum();
        const double fitted_ss =
            (gam[g].transpose() * X1_cross * gam[g]).trace();
        if (raw_ss > 0.0 && gelbach_guarded_finite(raw_ss) &&
            gelbach_guarded_finite(fitted_ss)) {
            res.auxiliary_loading_ss_ratio[g] =
                std::max(0.0, fitted_ss) / raw_ss;
        }

        const Eigen::JacobiSVD<Eigen::MatrixXd> svd(gam[g]);
        const Eigen::VectorXd singular = svd.singularValues();
        if (singular.size() > 0) {
            const double largest = singular[0];
            const double threshold =
                std::max(gam[g].rows(), gam[g].cols()) *
                100.0 * std::numeric_limits<double>::epsilon() * largest;
            double smallest_nonzero = diagnostic_nan;
            int rank = 0;
            for (Eigen::Index j = 0; j < singular.size(); ++j) {
                if (singular[j] > threshold) {
                    smallest_nonzero = singular[j];
                    ++rank;
                }
            }
            res.auxiliary_loading_rank[g] = rank;
            if (rank > 0 && smallest_nonzero > 0.0) {
                res.auxiliary_loading_condition_number[g] =
                    largest / smallest_nonzero;
            }
        }

        const double beta_norm_sq =
            b2.segment(first, width).squaredNorm();
        for (int r = 0; r < ka; ++r) {
            res.contribution_gradient_norm(r, g) =
                std::sqrt(beta_norm_sq + gam[g].row(r).squaredNorm());
        }
    }
    for (int g = 0; g < G; ++g) {
        dvec[g] = P * (X1tw.transpose() * H[g]);
        vres[g] = H[g] - X1t * dvec[g];
    }
    bool any_fe_block = nfe > 0;
    if (any_fe_block) {
        res.notes += "absorbed FE blocks use the aux-regression (gamma0) variance. ";
    }
    if (absorbed_target_mode) {
        res.notes +=
            "declared absorbed-target coefficients in the full model are "
            "imposed at zero, not estimated. ";
        if (res.absorbed_target_inference_valid) {
            res.notes +=
                "absorbed-target inference is clustered at an FE dimension "
                "that absorbs every declared target. ";
        } else {
            res.notes +=
                "WARNING: absorbed-target inference is not certified for this "
                "VCE. Use vce(cluster) with clusters equal to an FE dimension "
                "that absorbs every declared target; unadjusted, robust, or "
                "crossed clustering can be anti-conservative. ";
        }
    }

    // ---- covariance --------------------------------------------------------
    Eigen::MatrixXd fullcov_aux = Eigen::MatrixXd::Zero(G * ka, G * ka);
    Eigen::MatrixXd cov_delta_bbase_aux =
        Eigen::MatrixXd::Zero(G * ka, ka);
    if (options.vce == GelbachVce::Unadjusted) {
        Eigen::MatrixXd R(n, G + 1);
        R.col(0) = e;
        for (int g = 0; g < G; ++g) R.col(g + 1) = vres[g];
        const Eigen::RowVectorXd wmean = (wq.transpose() * R) / wq.sum();
        R.rowwise() -= wmean;
        const Eigen::MatrixXd Omega =
            (R.transpose() * (wq.asDiagonal() * R)) / df_full;
        const double s2u_w =
            (wq.array() * e.array().square()).sum() / df_full;
        const double vscale =
            regu.results().sigma2 > 0.0 ? s2u_w / regu.results().sigma2 : 1.0;
        if (q > 0) {
            res.beta2_cov =
                vscale * V_hom.block(p, p, q, q);
        }
        Eigen::VectorXd u_base_centered = u_base;
        u_base_centered.array() -=
            (wq.dot(u_base) / wq.sum());
        for (int g = 0; g < G; ++g) {
            const double cov_v_base =
                (wq.array() * vres[g].array() *
                 u_base_centered.array()).sum() /
                df_full;
            cov_delta_bbase_aux.block(g * ka, 0, ka, ka) =
                cov_v_base * P;
            for (int h = 0; h < G; ++h) {
                Eigen::MatrixXd block = Omega(g + 1, h + 1) * P;
                if (!options.gamma0 && gam[g].size() > 0 && gam[h].size() > 0) {
                    block += vscale * gam[g] *
                             V_hom.block(p + span[g].first, p + span[h].first,
                                         span[g].second - span[g].first,
                                         span[h].second - span[h].first) *
                             gam[h].transpose();
                }
                fullcov_aux.block(g * ka, h * ka, ka, ka) = block;
            }
        }
    } else {
        // b1x2's stacked-system sandwich (multipliers validated vs b1x2).
        progress.say("building the %s covariance system...",
                     options.vce == GelbachVce::Cluster ? "clustered" : "robust");
        Eigen::MatrixXd W;
        int Kx;
        if (!fes.empty()) {
            // within representation: absorb the FEs out of [x1, x2]. All
            // Kx columns go through ONE multi-column absorption (the same
            // partial_out building block the xfe command uses), sharing the
            // FE index build and one joint iteration schedule, instead of
            // one full absorber fit per column. XHDFE_GELBACH_WITHIN_BATCH=0
            // restores the per-column loop (its per-column stopping rule can
            // differ from the joint one at the solver-tolerance level).
            Kx = score_design_cols;
            W.resize(n, Kx);
            bool within_batch = true;
            if (const char* wb = detail::runtime_value("XHDFE_GELBACH_WITHIN_BATCH")) {
                within_batch = !(wb[0] == '0' && wb[1] == '\0');
            }
            HdfeOptions hw;
            hw.se_type = StandardErrorType::Homoskedastic;
            hw.fit_intercept = false;
            hw.drop_singletons = false;
            hw.tol = options.tol;
            hw.num_threads = recovery_threads;
            hw.weights_are_frequencies = freq_weights;
            hw.weighted_cpu_route = options.weighted_cpu_route;
            if (Kx == 0) {
                // A full model containing only absorbed FEs is valid in the
                // absorbed-target mode. Its stacked score has no explicit
                // slope block; the auxiliary Gelbach equations remain.
                gprof_.mark("gel_within_batch");
            } else if (within_batch && W_pre.rows() == n && W_pre.cols() == Kx) {
                // Demeaned [x1, x2] already produced by the shared MLSMR
                // absorption in the FE-recovery warm start above.
                W = std::move(W_pre);
                gprof_.mark("gel_within_batch");
            } else if (within_batch) {
                Eigen::MatrixXd X1X2(n, Kx);
                if (!absorbed_target_mode) {
                    // Preserve the standard path's matrix construction.
                    X1X2.leftCols(p) = X1;
                    X1X2.rightCols(q) = X2;
                } else {
                    int out = 0;
                    for (const int c : active_x1) {
                        X1X2.col(out++) = X1.col(c);
                    }
                    if (q > 0) {
                        X1X2.rightCols(q) = X2;
                    }
                }
                v11::HdfeRegressorV11 wreg(hw);
                const detail::AbsorptionResult ab = wreg.partial_out(
                    X1X2.col(0), X1X2.rightCols(Kx - 1), fes,
                    weights != nullptr ? &w_raw : nullptr);
                merge_regressor_observation(
                    wreg, covariance_threads_used, covariance_active_workers);
                W.col(0) = ab.y_tilde;
                W.rightCols(Kx - 1) = ab.X_tilde;
        gprof_.mark("gel_within_batch");
            } else {
                Eigen::MatrixXd ones = Eigen::MatrixXd::Ones(n, 1);
                if (!absorbed_target_mode) {
                    for (int c = 0; c < Kx; ++c) {
                        const Eigen::VectorXd col =
                            c < p ? X1.col(c) : X2.col(c - p);
                        v11::HdfeRegressorV11 wreg(hw);
                        wreg.fit(col, ones, fes,
                                 weights != nullptr ? &w_raw : nullptr);
                        merge_regressor_observation(
                            wreg, covariance_threads_used,
                            covariance_active_workers);
                        W.col(c) = wreg.results().residuals;
                    }
                } else {
                    for (int c = 0; c < Kx; ++c) {
                        const Eigen::VectorXd col =
                            c < p_score
                                ? X1.col(active_x1[static_cast<std::size_t>(c)])
                                : X2.col(c - p_score);
                        v11::HdfeRegressorV11 wreg(hw);
                        wreg.fit(col, ones, fes,
                                 weights != nullptr ? &w_raw : nullptr);
                        merge_regressor_observation(
                            wreg, covariance_threads_used,
                            covariance_active_workers);
                        W.col(c) = wreg.results().residuals;
                    }
                }
            }
        } else {
            Kx = p + q + 1;
            W.resize(n, Kx);
            W.leftCols(p) = X1;
            if (q > 0) W.middleCols(p, q) = X2;
            W.col(Kx - 1).setOnes();
        }
        Eigen::MatrixXd Sw(Kx, Kx);
        if (Kx > 0) {
            Sw = (W.transpose() * (wq.asDiagonal() * W))
                     .ldlt()
                     .solve(Eigen::MatrixXd::Identity(Kx, Kx));
        }
        double q_big, q_vu;
        const double nd = n_eff;
        if (ccodes_ptr == nullptr) {
            q_big = nd / (nd - 1.0);
            q_vu = nd / df_full;
        } else {
            const double gc = static_cast<double>(n_clusters);
            q_big = gc / (gc - 1.0);
            q_vu = (nd - 1.0) / df_full * gc / (gc - 1.0);
        }
        const Eigen::VectorXd se_score = sf.cwiseProduct(e);
        Eigen::MatrixXd M;
        Eigen::MatrixXd score_base_cross;
        if (ccodes_ptr != nullptr) {
            // Sum score rows directly by cluster. This preserves each
            // cluster's original row-addition order while avoiding the
            // n x (Kx + G*ka) stacked-score matrix (multi-GB at AKM scale).
            M = gelbach_cluster_meat_streamed(
                W, X1t, se_score, sf, vres, u_base, *ccodes_ptr,
                n_clusters, recovery_threads, explicit_thread_request,
                &score_base_cross, nullptr,
                &covariance_observer);
        } else {
            Eigen::MatrixXd Z(n, Kx + G * ka);
            Z.leftCols(Kx) = W.array().colwise() * se_score.array();
            for (int g = 0; g < G; ++g) {
                Z.middleCols(Kx + g * ka, ka) =
                    X1t.array().colwise() * sf.cwiseProduct(vres[g]).array();
            }
            M = cluster_meat(Z, nullptr, 0);
            const Eigen::VectorXd base_score = sf.cwiseProduct(u_base);
            const Eigen::MatrixXd Zbase =
                X1t.array().colwise() * base_score.array();
            score_base_cross = Z.transpose() * Zbase;
        }
        gprof_.mark("gel_meat");
        progress.say("covariance system assembled");
        Eigen::MatrixXd bread =
            Eigen::MatrixXd::Zero(Kx + G * ka, Kx + G * ka);
        bread.topLeftCorner(Kx, Kx) = Sw;
        for (int g = 0; g < G; ++g) {
            bread.block(Kx + g * ka, Kx + g * ka, ka, ka) = P;
        }
        const Eigen::MatrixXd C = q_big * (bread * M * bread);
        // Cross-blocks with the base equation belong to the same stacked
        // system as AUX and full/AUX terms, hence q_big multiplies both the
        // direct auxiliary term and the full-coefficient term. q_vu is only
        // the separately added full/full covariance (b1x2 convention).
        const Eigen::MatrixXd Cbase =
            q_big * (bread * score_base_cross * P);
        const Eigen::MatrixXd vu =
            q_vu * (Sw * M.topLeftCorner(Kx, Kx) * Sw);
        // With absorbed targets the full-model score contains only the
        // identified X1 columns, followed by X2. In the standard mode this
        // remains exactly the historical offset p.
        const int x2_score_offset = p_score;
        if (q > 0) {
            res.beta2_cov =
                vu.block(x2_score_offset, x2_score_offset, q, q);
        }
        for (int g = 0; g < G; ++g) {
            Eigen::MatrixXd cross =
                Cbase.block(Kx + g * ka, 0, ka, ka);
            if (!options.gamma0 && gam[g].size() > 0) {
                const int s0 = span[g].first;
                const int sq = span[g].second - span[g].first;
                cross += gam[g] *
                         Cbase.block(x2_score_offset + s0, 0, sq, ka);
            }
            cov_delta_bbase_aux.block(g * ka, 0, ka, ka) = cross;
            for (int h = 0; h < G; ++h) {
                Eigen::MatrixXd block =
                    C.block(Kx + g * ka, Kx + h * ka, ka, ka);
                if (!options.gamma0 && gam[g].size() > 0 && gam[h].size() > 0) {
                    const int s0 = span[g].first, sq = span[g].second - span[g].first;
                    const int t0 = span[h].first, tq = span[h].second - span[h].first;
                    block += gam[g] *
                             vu.block(x2_score_offset + s0,
                                      x2_score_offset + t0, sq, tq) *
                             gam[h].transpose();
                    if (!options.cov0) {
                        const Eigen::MatrixXd cr =
                            gam[g] * C.block(x2_score_offset + s0,
                                             Kx + h * ka, sq, ka);
                        const Eigen::MatrixXd crT =
                            (gam[h] * C.block(x2_score_offset + t0,
                                              Kx + g * ka, tq, ka)).transpose();
                        block += cr + crT;
                    }
                }
                fullcov_aux.block(g * ka, h * ka, ka, ka) = block;
            }
        }
    }

    // ---- product-regularity diagnostic (Gelbach 2016, footnote 14) -------
    // For contribution row r in observed block g,
    //     delta_rg = Gamma_rg * beta2_g,
    // so its gradient is [beta2_g, Gamma_rg].  The ordinary first-order
    // delta method is nonregular when both parts are zero.  Samples almost
    // never return exact floating-point zeros, therefore the public gate is
    // deliberately conservative: regularity is marked valid only if the
    // requested-VCE joint Wald test rejects beta2_g=0, or (otherwise) a
    // Bonferroni rowwise test rejects Gamma_rg=0.  Failure to reject is not a
    // claim that the population gradient is zero; it is a loud "not ruled
    // out" qualification of the normal-theory inference.
    int nonregular_cells = 0;
    std::vector<int> nonregular_groups;
    for (int g = 0; g < n_observed_groups; ++g) {
        const int first = span[g].first;
        const int width = span[g].second - span[g].first;
        const GelbachWaldDiagnostic beta_test = gelbach_wald_zero(
            b2.segment(first, width),
            res.beta2_cov.block(first, first, width, width));
        if (beta_test.evaluated) {
            res.beta2_wald_stat[g] = beta_test.statistic;
            res.beta2_wald_df[g] = beta_test.df;
            res.beta2_wald_pvalue[g] = beta_test.pvalue;
        }
        const bool beta_regular =
            beta_test.evaluated &&
            beta_test.pvalue < regularity_component_alpha;
        if (beta_regular) {
            for (int r = 0; r < ka; ++r) {
                res.regular_inference_valid(r, g) = 1;
                res.regular_inference_status[
                    static_cast<std::size_t>(g * k1 + r)] =
                    "regular_beta_nonzero";
            }
            continue;
        }

        std::vector<double> row_min_p(static_cast<std::size_t>(ka), 1.0);
        std::vector<double> row_max_z(static_cast<std::size_t>(ka), 0.0);
        std::vector<int> row_valid_tests(static_cast<std::size_t>(ka), 0);
        const Eigen::MatrixXd loading_residual =
            X2_aux.middleCols(first, width) - X1t * gam[g];
        for (int j = 0; j < width; ++j) {
            Eigen::MatrixXd loading_cov;
            if (options.vce == GelbachVce::Unadjusted) {
                const double sigma2 =
                    (wq.array() *
                     loading_residual.col(j).array().square()).sum() /
                    df_base;
                loading_cov = sigma2 * P;
            } else {
                const Eigen::VectorXd loading_score =
                    sf.cwiseProduct(loading_residual.col(j));
                const Eigen::MatrixXd Zloading =
                    X1t.array().colwise() * loading_score.array();
                const Eigen::MatrixXd Mloading =
                    cluster_meat(Zloading, ccodes_ptr, n_clusters);
                double correction = n_eff / df_base;
                if (ccodes_ptr != nullptr) {
                    const double gc = static_cast<double>(n_clusters);
                    correction =
                        (n_eff - 1.0) / df_base * gc / (gc - 1.0);
                }
                loading_cov = correction * (P * Mloading * P);
            }
            for (int r = 0; r < ka; ++r) {
                const double variance = loading_cov(r, r);
                const double loading = gam[g](r, j);
                double abs_z = diagnostic_nan;
                double pvalue = diagnostic_nan;
                if (variance > 0.0 &&
                    gelbach_guarded_finite(variance)) {
                    abs_z = std::abs(loading) / std::sqrt(variance);
                    pvalue = std::erfc(abs_z / std::sqrt(2.0));
                } else if (variance == 0.0 && loading != 0.0 &&
                           gelbach_guarded_finite(loading)) {
                    // A deterministic, nonzero auxiliary loading establishes
                    // a nonzero gradient even though a z ratio is undefined.
                    abs_z = 1e300;
                    pvalue = 0.0;
                }
                if (gelbach_guarded_finite(pvalue) && pvalue >= 0.0) {
                    row_min_p[static_cast<std::size_t>(r)] =
                        std::min(row_min_p[static_cast<std::size_t>(r)],
                                 pvalue);
                    row_max_z[static_cast<std::size_t>(r)] =
                        std::max(row_max_z[static_cast<std::size_t>(r)],
                                 abs_z);
                    ++row_valid_tests[static_cast<std::size_t>(r)];
                }
            }
        }

        bool group_has_nonregular_cell = false;
        for (int r = 0; r < ka; ++r) {
            const std::size_t rr = static_cast<std::size_t>(r);
            const std::size_t status_index =
                static_cast<std::size_t>(g * k1 + r);
            if (row_valid_tests[rr] > 0) {
                const double adjusted_p = std::min(
                    1.0, static_cast<double>(width) * row_min_p[rr]);
                res.auxiliary_loading_max_abs_z(r, g) = row_max_z[rr];
                res.auxiliary_loading_pvalue(r, g) = adjusted_p;
                res.auxiliary_loading_test_evaluated(r, g) = 1;
                if (adjusted_p < regularity_component_alpha) {
                    res.regular_inference_valid(r, g) = 1;
                    res.regular_inference_status[status_index] =
                        "regular_loading_nonzero";
                    continue;
                }
                res.regular_inference_status[status_index] =
                    "nonregular_not_ruled_out";
            } else {
                res.regular_inference_status[status_index] =
                    "not_certified";
            }
            res.regular_inference_valid(r, g) = 0;
            res.regular_inference_all_valid = false;
            group_has_nonregular_cell = true;
            ++nonregular_cells;
        }
        if (group_has_nonregular_cell) {
            nonregular_groups.push_back(g + 1);
        }
    }
    if (nonregular_cells > 0) {
        res.notes +=
            "WARNING: regular first-order delta-method inference is not "
            "established for " + std::to_string(nonregular_cells) +
            " observed-X2 contribution cell(s) in block(s) ";
        for (std::size_t i = 0; i < nonregular_groups.size(); ++i) {
            if (i > 0) res.notes += ",";
            res.notes += std::to_string(nonregular_groups[i]);
        }
        res.notes +=
            ": the conservative requested-VCE beta/loading tests, each using "
            "half the family-wise level, did not establish a nonzero product "
            "gradient at family-wise alpha=" +
            std::to_string(res.regularity_test_alpha) +
            ". Failure to reject is not proof of nonregularity; normal-theory "
            "SEs, confidence intervals, and p-values for flagged cells are "
            "diagnostic only. Use a product-aware bootstrap or weak-inference "
            "procedure before substantive inference. Inspect "
            "regular_inference_valid and regular_inference_status. ";
    }

    // ---- totals and identity ----------------------------------------------
    Eigen::VectorXd total_aux = Eigen::VectorXd::Zero(ka);
    Eigen::MatrixXd total_cov_aux = Eigen::MatrixXd::Zero(ka, ka);
    Eigen::MatrixXd cov_total_bbase_aux =
        Eigen::MatrixXd::Zero(ka, ka);
    for (int g = 0; g < G; ++g) {
        total_aux += dvec[g];
        cov_total_bbase_aux +=
            cov_delta_bbase_aux.block(g * ka, 0, ka, ka);
        for (int h = 0; h < G; ++h) {
            total_cov_aux +=
                fullcov_aux.block(g * ka, h * ka, ka, ka);
        }
    }
    if (absorbed_target_mode) {
        for (const int r : options.absorbed_x1) {
            for (const int c : options.absorbed_x1) {
                total_cov_aux(r, c) = base_cov_aux(r, c);
            }
            // total_r and b_base_r are literally the same estimator. Keep the
            // conditional FE component cross-blocks as estimated, but make
            // the authoritative total cross-covariance obey that identity.
            cov_total_bbase_aux.row(r) = base_cov_aux.row(r);
        }
    }

    const double public_nan = std::numeric_limits<double>::quiet_NaN();
    res.delta = Eigen::MatrixXd::Constant(k1, G, public_nan);
    res.cov = Eigen::MatrixXd::Constant(G * k1, G * k1, public_nan);
    res.cov_delta_bbase =
        Eigen::MatrixXd::Constant(G * k1, k1, public_nan);
    res.total = Eigen::VectorXd::Constant(k1, public_nan);
    res.total_cov = Eigen::MatrixXd::Constant(k1, k1, public_nan);
    res.cov_total_bbase =
        Eigen::MatrixXd::Constant(k1, k1, public_nan);
    res.delta.topRows(ka) = Eigen::MatrixXd::Zero(ka, G);
    for (int g = 0; g < G; ++g) {
        res.delta.col(g).head(ka) = dvec[g];
        res.cov_delta_bbase.block(g * k1, 0, ka, ka) =
            cov_delta_bbase_aux.block(g * ka, 0, ka, ka);
        for (int h = 0; h < G; ++h) {
            res.cov.block(g * k1, h * k1, ka, ka) =
                fullcov_aux.block(g * ka, h * ka, ka, ka);
        }
    }
    res.total.head(ka) = total_aux;
    res.total_cov.topLeftCorner(ka, ka) = total_cov_aux;
    res.cov_total_bbase.topLeftCorner(ka, ka) =
        cov_total_bbase_aux;

    if (common_fe_mode) {
        res.identity_gap =
            (res.b_base - res.b_full - total_aux).cwiseAbs().maxCoeff();
    } else {
        Eigen::VectorXd b_base_c(k1), b_full_c(k1);
        b_base_c.head(p) = res.b_base;
        b_base_c[p] = bco.size() == p + 1 ? bco[p] : 0.0;
        b_full_c.head(p) = res.b_full;
        b_full_c[p] = has_cons ? coefs[p + q] : 0.0;
        res.identity_gap =
            (b_base_c - b_full_c - res.total).cwiseAbs().maxCoeff();
    }
    const bool gap_finite =
        res.identity_gap > -1e300 && res.identity_gap < 1e300;
    const double base_scale =
        res.b_base.size() > 0 ? res.b_base.cwiseAbs().maxCoeff() : 0.0;
    if (!gap_finite ||
        res.identity_gap > 1e-6 * std::max(1.0, base_scale)) {
        res.converged = false;
        res.notes += "identity gap above tolerance. ";
    }
    if (recovery_phase_executed) {
        merge_parallel_observation(
            recovery_observer, recovery_threads_used,
            recovery_active_workers);
    }
    if (covariance_phase_executed) {
        merge_parallel_observation(
            covariance_observer, covariance_threads_used,
            covariance_active_workers);
    }
    res.fullfit_threads_used = fullfit_threads_used;
    res.fullfit_parallel_workers_active = fullfit_active_workers;
    res.recovery_threads_used =
        recovery_phase_executed ? std::max(1, recovery_threads_used) : 0;
    res.recovery_parallel_workers_active =
        recovery_phase_executed ? std::max(1, recovery_active_workers) : 0;
    res.covariance_threads_used =
        covariance_phase_executed ? std::max(1, covariance_threads_used) : 0;
    res.covariance_parallel_workers_active =
        covariance_phase_executed ? std::max(1, covariance_active_workers) : 0;
    res.threads_used = std::max(
        {1, res.fullfit_threads_used, res.recovery_threads_used,
         res.covariance_threads_used});
    res.parallel_workers_active = std::max(
        {1, res.fullfit_parallel_workers_active,
         res.recovery_parallel_workers_active,
         res.covariance_parallel_workers_active});
    progress.say("done: converged=%s, identity gap %.3e%s",
                 res.converged ? "yes" : "NO", res.identity_gap,
                 res.gpu_used ? ", gpu_used=1" : "");
    return res;
}

GelbachResult decompose(const Eigen::VectorXd& y,
                        const Eigen::MatrixXd& X1,
                        const Eigen::MatrixXd& X2,
                        const std::vector<int>& x2_group_sizes,
                        const std::vector<Eigen::VectorXi>& fes,
                        const Eigen::VectorXi* cluster,
                        const GelbachOptions& options,
                        const Eigen::VectorXd* weights,
                        bool freq_weights) {
    return decompose(
        y, X1, X2, x2_group_sizes, fes, 0, cluster, options, weights,
        freq_weights);
}

}  // namespace gelbach
}  // namespace hdfe
