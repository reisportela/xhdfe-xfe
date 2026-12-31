#ifndef HDFE_REDUCED_SCHUR_JOINT_HPP
#define HDFE_REDUCED_SCHUR_JOINT_HPP

// S1 (perf/joint-factor-20261130; Verifications/fator_conjunto_20261130/ENCOMENDA_S1_v1.md and
// astra/ronda02_adjudicacao.md): the joint factor of the reduced system, asked for by a read-only probe of
// the CPU recurrence. run_group_joint<W> below is run_group<W> of reduced_schur_pcg.hpp, word for word,
// plus one block (tests/reduced_pcg_joint_source_contract.py checks it); solve() takes it before entering
// a group, only when Config::escalation is set, through run_group_joint_dispatch
// (src/reduced_schur_joint.cpp, its own translation unit). run_group itself is the recurrence without S1,
// as it was. The engine is P2a's (reduced_schur_escalation.{hpp,cpp}).

#include "reduced_schur_pcg.hpp"

#if defined(XHDFE_PERIODIC_RESIDUAL) && defined(XHDFE_SOLVE_CERT) && defined(XHDFE_TIER_FUSED_GRAM) &&     RPCG_DIRECT_BAND && RPCG_PERIODIC_VERIFICATION && defined(XHDFE_PERIODIC_PCG_SEARCH) && RPCG_HINTED_SEGMENT_KERNEL &&     defined(_WIN64) && defined(__GNUC__) && defined(__x86_64__) && !defined(__clang__)
#define RPCG_PERIODIC_RESIDUAL 1
#include <cstdlib>
#include <iostream>
#include <xmmintrin.h>
#else
#define RPCG_PERIODIC_RESIDUAL 0
#endif

#if RPCG_PERIODIC_RESIDUAL && defined(XHDFE_PERIODIC_AVX2)
#define RPCG_PERIODIC_AVX2 1
#include <cpuid.h>
#include <immintrin.h>
#else
#define RPCG_PERIODIC_AVX2 0
#endif

#if RPCG_PERIODIC_PREP && RPCG_PERIODIC_AVX2 && RPCG_KERNEL_RIDGE && defined(XHDFE_RHS_AVX2)
#include "hdfe/audit_environment.hpp"
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <vector>

namespace hdfe {
namespace reduced_pcg {
namespace internal {

#if RPCG_PERIODIC_RESIDUAL
#include "periodic_residual.hpp"
#endif
#if RPCG_PERIODIC_AVX2
#include "periodic_avx2.hpp"
#endif
#if RPCG_PAIRED_STATE && RPCG_PERIODIC_AVX2
#define RPCG_PAIRED_TILES 1
#include "paired_tiles.hpp"
#else
#define RPCG_PAIRED_TILES 0
#endif

// S1, the cheap refusal: over the operator segments, the sum of d_l^2 and of d_l, d_l the
// distinct reduced levels the segment's cells touch in every remaining effect (the measure of
// the hard assembly budget of Leo Liu's fereg 0.5.1, operator.rs joint_seg_counts, there over
// every segment). One pass over the fixed blocks of operator segments; each segment's keys are
// sorted in a buffer of its block reserved once at its widest segment (no marker array of m per
// thread, no reallocation: round 03, Astra), so that the blocks together hold at most nb C_op keys. The count stops as
// soon as the sum of d_l^2 passes `limit` (`over`: then sq and sum are partial): the parts add
// what they counted to one running total, which passes the limit if and only if the whole sum
// does, so the decision does not depend on the team; below the limit the sums are exact and
// added in block order. Nothing escapes the parallel region: a block that cannot allocate its
// buffer marks `failed`.
struct JointCounts {
    unsigned long long sq = 0;
    unsigned long long sum = 0;
    bool over = false;
    bool failed = false;
};

inline JointCounts joint_counts(const Geometry& g, const Team& team, unsigned long long limit) {
    JointCounts out;
    const int parts = static_cast<int>(g.op_bounds.size()) - 1;
    if (parts <= 0 || g.nb <= 0) return out;
    std::vector<unsigned long long> sq(static_cast<std::size_t>(parts), 0ULL);
    std::vector<unsigned long long> sum(static_cast<std::size_t>(parts), 0ULL);
    std::vector<unsigned char> failed(static_cast<std::size_t>(parts), 0);
    std::atomic<unsigned long long> running{0ULL};
    std::atomic<bool> over{false};
    const unsigned long long flush = std::max(1ULL, limit / 256ULL);
    team.run(parts, [&](int b) {
        try {
            std::size_t widest = 0;
            for (int s = g.op_bounds[static_cast<std::size_t>(b)]; s < g.op_bounds[static_cast<std::size_t>(b) + 1U]; ++s) {
                const int l = g.op_seg[static_cast<std::size_t>(s)];
                widest = std::max(widest, static_cast<std::size_t>(g.cell_ptr[l + 1] - g.cell_ptr[l]) *
                                              static_cast<std::size_t>(g.nb));
            }
            std::vector<int> keys;
            keys.reserve(widest);
            unsigned long long s2 = 0ULL, s1 = 0ULL, flushed = 0ULL;
            bool stop = false;
            for (int s = g.op_bounds[static_cast<std::size_t>(b)];
                 s < g.op_bounds[static_cast<std::size_t>(b) + 1U] && !stop; ++s) {
                if (over.load(std::memory_order_relaxed)) {
                    stop = true;
                    break;
                }
                const int l = g.op_seg[static_cast<std::size_t>(s)];
                keys.clear();
                for (int c = g.cell_ptr[l]; c < g.cell_ptr[l + 1]; ++c)
                    for (int j = 0; j < g.nb; ++j)
                        keys.push_back(g.offset[static_cast<std::size_t>(j)] + g.cc[static_cast<std::size_t>(j)][c]);
                std::sort(keys.begin(), keys.end());
                const unsigned long long d =
                    static_cast<unsigned long long>(std::unique(keys.begin(), keys.end()) - keys.begin());
                s2 += d * d;
                s1 += d;
                if (s2 - flushed >= flush) {
                    const unsigned long long add = s2 - flushed;
                    flushed = s2;
                    if (running.fetch_add(add, std::memory_order_relaxed) + add > limit) {
                        over.store(true, std::memory_order_relaxed);
                        stop = true;
                    }
                }
            }
            if (!stop && s2 > flushed) {
                const unsigned long long add = s2 - flushed;
                if (running.fetch_add(add, std::memory_order_relaxed) + add > limit)
                    over.store(true, std::memory_order_relaxed);
            }
            sq[static_cast<std::size_t>(b)] = s2;
            sum[static_cast<std::size_t>(b)] = s1;
        } catch (...) {
            failed[static_cast<std::size_t>(b)] = 1;
        }
    });
    for (int b = 0; b < parts; ++b) {
        out.sq += sq[static_cast<std::size_t>(b)];
        out.sum += sum[static_cast<std::size_t>(b)];
        if (failed[static_cast<std::size_t>(b)] != 0) out.failed = true;
    }
    out.over = over.load(std::memory_order_relaxed);
    return out;
}

#if RPCG_PERIODIC_PREP
#include "periodic_counts.hpp"
#endif

// The pieces below are P2a's (step 3b), word for word: the operator handed to the engine, the
// per-lane record of the restarted recurrence, and the verdict.
template <int W>
struct EscalationOperatorContext {
    const Geometry* g;
    const Team* team;
    Work* work;
    double* T;
    static void apply(void* context, const double* in, double* out) {
        auto* c = static_cast<EscalationOperatorContext*>(context);
        apply_operator<W>(*c->g, *c->team, in, out, c->T, *c->work);
    }
};

// What the joint factor keeps per lane of a group.
struct EscalationLane {
    bool restarted = false;      // took part in the restarted recurrence
    bool reopened = false;       // had stopped by Chat, or by Test1 failing its first term, and reopened
    const char* exit = "none";   // chat | test1 | kept_test1 | none
    double rho_m = 0.0;          // r'z of the restarted recurrence
    int evaluations = 0;         // verdicts read
    double energy = -1.0;        // sqrt(max(r'z, 0)) / s at the last application
    double t = -1.0;             // t / s at the last operator pass of the verdict
    double l = -1.0;             // L / s there (negative: z'S z read below zero)
};

// The verdict's sums over the reduced levels [i0, i1), per lane: acc[w] gets h'D^-1 h on the
// live levels, h = (r - q_z) - (delta D) z, and acc[W + w] gets z'q_z on every level (z and q_z
// are 0 on the null ones). As written, whatever the flags of the build.
template <int W>
RPCG_EXACT_FP inline void verdict_rows(int i0, int i1, const double* r, const double* z, const double* qz,
                                       const double* diag, const double* minv, double delta, double* acc) {
    RPCG_EXACT_FP_BODY
    for (int i = i0; i < i1; ++i) {
        const std::size_t base = static_cast<std::size_t>(i) * W;
        const double mi = minv[i];
        const double dd = delta * diag[i];
        for (int w = 0; w < W; ++w) {
            acc[1 * W + w] += z[base + w] * qz[base + w];
            if (mi == 0.0) continue;
            const double h = (r[base + w] - qz[base + w]) - dd * z[base + w];
            acc[0 * W + w] += mi * (h * h);
        }
    }
}

// The same sums in fixed units added in order (as lane_sums).
template <int W>
inline void verdict_sums(int m, const Team& team, Work& work, const double* r, const double* z, const double* qz,
                         const double* diag, const double* minv, double delta, double* total) {
    const int units = std::max(1, (m + kVectorUnit - 1) / kVectorUnit);
    double* buffer = work.units.data();
    team.run(units, [&](int unit) {
        double acc[2 * W];
        for (int s = 0; s < 2 * W; ++s) acc[s] = 0.0;
        verdict_rows<W>(unit * kVectorUnit, std::min(m, (unit + 1) * kVectorUnit), r, z, qz, diag, minv, delta, acc);
        std::memcpy(buffer + static_cast<std::size_t>(unit) * 2 * W, acc, sizeof(acc));
    });
    for (int s = 0; s < 2 * W; ++s) total[s] = 0.0;
    for (int unit = 0; unit < units; ++unit)
        for (int s = 0; s < 2 * W; ++s) total[s] += buffer[static_cast<std::size_t>(unit) * 2 * W + static_cast<std::size_t>(s)];
}

// The verdict's pass rule for one lane, limit = theta s: sqrt(max(r'z, 0)) + t <= limit and
// |z'q_z| <= limit^2. S is positive semidefinite, so z'S z >= 0 in exact arithmetic; the
// computed z'q_z is rounding noise of either sign when z'S z is near zero, hence the absolute
// value (P2a, 21nov2026, after github). A value that is not finite never passes.
inline bool verdict_passes(double energy, bool t_ok, double t, double zq, double limit) {
    if (!t_ok || !finite(energy) || !finite(t) || !finite(zq) || !finite(limit)) return false;
    return energy + t <= limit && std::fabs(zq) <= limit * limit;
}

// S1, the probe (Verifications/fator_conjunto_20261130/ENCOMENDA_S1_v1.md). Declared before any
// measurement. The steps and the contraction windows are Liu's (cg.rs:23-41); the skip rule is
// his (rho_hat < 0.5 on r'M^-1 r and fewer than 20 iterations left, solve.rs:958-962), read on a
// norm, hence sqrt(0.5); the margin is his JOINT_MARGIN (solve.rs:109); the assembly budget is
// his MAX_ASSEMBLY_WORK (solve.rs:33).
constexpr int kJointProbeEarly = 6;    // rho_hat = (mu_6 / mu_3)^(1/3)
constexpr int kJointProbeLate = 12;    // rho_hat = (mu_12 / mu_7)^(1/5)
constexpr double kJointMargin = 0.8;
constexpr double kJointSkipRate = 0.70710678118654752440;
constexpr double kJointSkipRemaining = 20.0;
// The most iterations that the probe may count as saved. A rate of one or more measures nothing, and the ceiling's 1494
// iterations then paid for a factor of 946 where the recurrence needed 312 (weights, 100 000 rows: 1.84 s against 0.23,
// 24dec2026).
constexpr double kJointMaxRemaining = 500.0;
constexpr unsigned long long kJointMaxSegWork = 400000000ULL;

// The count's limit in the attempt: his budget, or two iterations of the recurrence (`it`, in the same units) where they
// cost more. Fixed, it refused 4.04e8 on ten million rows with four effects, where one iteration costs 4.8e8, and the
// fit went to MLSMR (24dec2026). The cost, the pattern and the memory are read after it, as before.
inline unsigned long long joint_seg_limit(long double it) noexcept {
    const long double limit = std::max(static_cast<long double>(kJointMaxSegWork), 2.0L * it);
    return limit < 9.0e18L ? static_cast<unsigned long long>(limit) : 9000000000000000000ULL;
}

// The slot of the probe's history at iteration k (3, 6, 7, 12), or -1.
inline int joint_slot(int k) noexcept {
    return k == 3 ? 0 : k == kJointProbeEarly ? 1 : k == 7 ? 2 : k == kJointProbeLate ? 3 : -1;
}

// The hybrid uses the CUDA operator only for the iterative search product.
// Residual replacement and the energy verdict keep their existing products.
struct JointSearchProduct {
    void* context = nullptr;
    void (*apply)(void*, const double*, double*, int) = nullptr;
    std::size_t extra_host_bytes = 0;
    bool* probed = nullptr;  // records the decision even if a subsequent device product throws
};

// What the probe and the continuation receive from run_group: views of its live state, and copies
// of its iteration count and clock (handed back by joint_step), so that no address of run_group's
// own scalars escapes.
template <int W>
struct JointState {
    const Problem& p;
    const Config& cfg;
    const Geometry& g;
    const Team& team;
    Work& work;
    int col0;
    int width;
    Report& rep;
    Lane* lane;
    int k;
    int max_iter;
    double* gv;
    double* x;
    double* r;
    double* pv;
    double* q;
    double* T;
    const double* vbar;
    const double* corr;
    const double* const* col;
    const double* minv;
    const double* diag;
    std::chrono::steady_clock::time_point t_iterate;
    JointSearchProduct search_product;
#if RPCG_DIRECT_BAND
    bool direct = false;
#endif
};

#if defined(__GNUC__) || defined(__clang__)
#define RPCG_NOINLINE __attribute__((noinline))
#else
#define RPCG_NOINLINE
#endif

// S1, the probe at the end of iteration 6 or 12 of a group, after every decision of that
// iteration. It reads mu = chat / chat_stop of the surviving lanes (er.mu[slot][w], slots of
// joint_slot) and nothing else of the recurrence, and changes nothing it reads: on false the
// group goes on with Jacobi, bit for bit. True: the factor is ready for this group (built now
// or by an earlier group of the attempt); `replaced` says whether this iteration replaced r.
template <int W>
bool joint_probe(JointState<W>& s, bool replaced) {
    EscalationReport& er = s.rep.escalation;
    if (er.closed || s.cfg.escalation == nullptr) return false;
    const double (&mu)[4][8] = er.mu;
    const int k = s.k;
    const bool early = k == kJointProbeEarly;
    const int from = early ? 0 : 2;
    const int at = early ? 1 : 3;
    const double span = early ? 3.0 : 5.0;
    const double cap = std::min(kJointMaxRemaining, static_cast<double>(std::max(0, s.max_iter - k)));
    double remaining = 0.0, worst = 0.0;
    bool any = false, all_fast = true;
    for (int w = 0; w < s.width; ++w) {
        if (!s.lane[w].active) continue;
        any = true;
        const double mk = mu[at][w];
        const double mf = mu[from][w];
        double rate = 1.0, rw = cap;  // missing, null or non-finite history: censored at the cap
        if (finite(mk) && mk <= 1.0) {
            rate = 0.0;
            rw = 0.0;
        } else if (finite(mk) && finite(mf) && mf > 0.0) {
            rate = std::pow(mk / mf, 1.0 / span);
            if (finite(rate) && rate > 0.0 && rate < 1.0) rw = std::min(cap, std::log(mk) / std::log(1.0 / rate));
            if (!finite(rate)) rate = 1.0;
        }
        remaining = std::max(remaining, rw);
        worst = std::max(worst, rate);
        if (!(rate < kJointSkipRate)) all_fast = false;
    }
    if (!any) return false;
    ++er.probes;
    if (s.search_product.probed != nullptr) *s.search_product.probed = true;
    er.probe_iteration = k;
    er.probe_rate = worst;
    er.probe_remaining = remaining;
    const bool forced = s.cfg.test_joint_force && k == kJointProbeEarly;  // tests only
    if (!forced && all_fast && remaining < kJointSkipRemaining) {
        er.probe_decision = "skip";
        return false;
    }
    // P2a's units for W lanes: one Jacobi iteration, W (2 nb C_op + 10 m). A group run at its own width keeps the
    // units, and with them the admission, of the lanes that lanes_for gives it.
    const int priced = std::max(s.cfg.narrow_groups ? 4 : 1, lanes_for(W));
    const long double it = static_cast<long double>(priced) *
                           (2.0L * static_cast<long double>(s.g.nb) * static_cast<long double>(s.g.C_op) +
                            10.0L * static_cast<long double>(s.g.m));
    long double budget = static_cast<long double>(kJointMargin) * static_cast<long double>(remaining) * it;
    if (!er.built && !forced && budget < (replaced ? 0.0L : it) + 4.0L * it) {
        // Round 02 (Astra): not even the hand-off's replacement, the restart and one step fit; no count.
        er.probe_decision = "cost";
        return false;
    }
    const std::size_t base_bytes = s.rep.bytes + s.rep.apply_extra;
    const std::size_t room = s.cfg.memory_budget > base_bytes ? s.cfg.memory_budget - base_bytes : 0;
    const std::size_t used = base_bytes + std::min(room, s.search_product.extra_host_bytes);
    if (!er.counted) {
        // Round 02 (Astra): the count's peak is admitted against what the attempt has left, before it runs: the key
        // buffers of the blocks (each reserved once at its widest segment, so together at most nb C_op keys of 4
        // bytes; round 03) and the per-block sums and flags.
        const std::size_t left = s.cfg.memory_budget > used ? s.cfg.memory_budget - used : 0;
        const long double keys = static_cast<long double>(s.g.nb) * static_cast<long double>(s.g.C_op);
        const long double blocks = static_cast<long double>(s.g.op_bounds.size());
        if (keys * 4.0L + blocks * 64.0L + 4096.0L > static_cast<long double>(left)) {
            er.probe_decision = "count_memory";
            er.closed = true;
            return false;
        }
        // The hard budget's count, once per attempt, charged to the group that ran it: the keys of
        // every cell and their sort, declared as two passes over nb C_op keys.
        // The count stops at the hard budget (JointCounts::over); nothing it allocates may leave
        // the recurrence as an exception.
        s.rep.iterate_seconds += seconds_since(s.t_iterate);
        const auto t0 = std::chrono::steady_clock::now();
        JointCounts jc;
        try {
            er.seg_limit = joint_seg_limit(s.cfg.narrow_groups ? it * 8.0L / priced : it);
            jc = joint_counts(s.g, s.team, er.seg_limit);
        } catch (...) {
            jc.failed = true;
        }
        if (s.cfg.test_joint_count_fail) jc.failed = true;  // tests only
        er.count_seconds += seconds_since(t0);
        s.t_iterate = std::chrono::steady_clock::now();
        er.seg_work = jc.sq;
        er.seg_sum = jc.sum;
        er.seg_over = jc.over;
        er.counted = true;
        er.count_units = 2.0 * static_cast<double>(s.g.nb) * static_cast<double>(s.g.C_op);
        budget -= static_cast<long double>(er.count_units);
        if (jc.failed) {
            er.probe_decision = "memory";
            er.closed = true;
            return false;
        }
    }
    er.budget_units = static_cast<double>(budget);
    if (er.seg_over || er.seg_work > er.seg_limit) {
        er.probe_decision = "budget";
        er.closed = true;
        return false;
    }
    const long double replace_units = replaced ? 0.0L : it;  // the hand-off's r = g - S x
    if (!er.built && !forced) {
        // A lower bound of the route before the engine runs (a refusal here is revisable at the
        // next probe): the two assembly passes (2E >= Q - sum d_l), the hand-off's replacement,
        // the restart's iteration and one restarted step (three iterations); the factor and its
        // applications are not known yet and count 0.
        const long double lower = static_cast<long double>(er.seg_work - std::min(er.seg_work, er.seg_sum)) +
                                  replace_units + 4.0L * it;
        if (lower > budget) {
            er.probe_decision = "cost";
            return false;
        }
    }
    // One ledger: what the engine may spend is the budget left after the replacement, in Jacobi
    // iterations of W lanes (EscalationRequest::paid_passes, P2a's name for its budget).
    const long double left = budget - replace_units;
    EscalationRequest request;
#if RPCG_REDUCED_ORIGIN
    request.origin_factor = s.work.origin_plan != nullptr;
    request.origin_trace = s.cfg.origin_trace;
#endif
    request.lanes = priced;
    request.paid_passes = left > it ? static_cast<long long>(std::floor(left / it)) : 0;
    request.memory_budget = s.cfg.memory_budget;
    request.memory_used = used;
    request.steps_left = s.max_iter - k;
    request.recurrence_bytes = static_cast<std::size_t>(s.g.m) * W * sizeof(double) + 64U;  // q_z
    request.fail_at = s.cfg.test_joint_fail;  // tests only (a build step; Restart is the continuation's)
    request.guard = !forced;                  // tests only: a forced probe is not held to the work
    request.transpose = &er.transpose;        // package E (E1): the build's transpose, for the trace
    s.rep.iterate_seconds += seconds_since(s.t_iterate);
    const auto t_build = std::chrono::steady_clock::now();
    const bool ok = s.cfg.escalation->build(s.g, request);
    er.build_seconds += seconds_since(t_build);
    s.t_iterate = std::chrono::steady_clock::now();
    if (!ok) {
        if (er.built) {
            er.probe_decision = "group_refused";  // no room for this group's own restart and step
        } else {
            er.probe_decision = "refused";
            er.closed = true;  // a refused or failed build is not retried in the attempt
        }
        return false;
    }
    er.probe_decision = er.built ? "reused" : "built";
    er.built = true;
    return true;
}

// For a remaining effect j, the levels of j in one connected component of the bipartite graph (eliminated effect, j) are
// one class: of[i] is the class of live level i, -1 on the null ones. Returns the number of classes. The workers join
// the trees in any order, always the larger root below the smaller one: at the end each root is the smallest level of
// its component, so the classes do not depend on the team. The reading of an effect stops once its live levels, which
// null ones never join, are in one tree.
inline int component_classes(const Geometry& g, const Team& team, std::vector<int>& of) {
    constexpr auto relaxed = std::memory_order_relaxed;
    const std::unique_ptr<std::atomic<int>[]> parent(new std::atomic<int>[static_cast<std::size_t>(std::max(1, g.m))]);
    for (int i = 0; i < g.m; ++i) parent[static_cast<std::size_t>(i)].store(i, relaxed);
    const std::unique_ptr<std::atomic<int>[]> left(new std::atomic<int>[static_cast<std::size_t>(std::max(1, g.nb))]);
    for (int j = 0; j < g.nb; ++j) {
        int live = 0;
        for (int i = g.offset[static_cast<std::size_t>(j)]; i < g.offset[static_cast<std::size_t>(j) + 1U]; ++i)
            live += g.minv[static_cast<std::size_t>(i)] != 0.0 ? 1 : 0;
        left[static_cast<std::size_t>(j)].store(live - 1, relaxed);
    }
    // The root of i, halving the path: a stale value is still an ancestor, and an ancestor is always a smaller level.
    const auto find = [&](int i) {
        for (;;) {
            const int up = parent[static_cast<std::size_t>(i)].load(relaxed);
            if (up == i) return i;
            const int next = parent[static_cast<std::size_t>(up)].load(relaxed);
            if (next != up) parent[static_cast<std::size_t>(i)].store(next, relaxed);
            i = next;
        }
    };
    team.run(static_cast<int>(g.op_bounds.size()) - 1, [&](int b) {
        for (int j = 0; j < g.nb; ++j) {
            if (left[static_cast<std::size_t>(j)].load(relaxed) <= 0) continue;
            const int off = g.offset[static_cast<std::size_t>(j)];
            const int* codes = g.cc[static_cast<std::size_t>(j)];
            int joined = 0;
            for (int s = g.op_bounds[static_cast<std::size_t>(b)]; s < g.op_bounds[static_cast<std::size_t>(b) + 1U]; ++s) {
                const int l = g.op_seg[static_cast<std::size_t>(s)];
                const int c0 = g.cell_ptr[l], c1 = g.cell_ptr[l + 1];
                if (c0 == c1) continue;
                int last = codes[c0];
                int root = find(off + last);
                for (int c = c0 + 1; c < c1; ++c) {
                    if (codes[c] == last) continue;
                    last = codes[c];
                    int other = find(off + last);
                    while (other != root) {
                        int high = std::max(other, root);
                        const int low = std::min(other, root);
                        if (parent[static_cast<std::size_t>(high)].compare_exchange_strong(high, low, relaxed)) {
                            ++joined;
                            root = low;
                            break;
                        }
                        other = find(other);
                        root = find(root);
                    }
                }
            }
            left[static_cast<std::size_t>(j)].fetch_sub(joined, relaxed);
        }
    });
    of.resize(static_cast<std::size_t>(g.m));
    for (int i = 0; i < g.m; ++i) of[static_cast<std::size_t>(i)] = find(i);
    std::vector<int> number(static_cast<std::size_t>(g.m), -1);  // the class of each root
    int classes = 0;
    for (int i = 0; i < g.m; ++i) {
        int& mine = of[static_cast<std::size_t>(i)];
        if (g.minv[static_cast<std::size_t>(i)] == 0.0) {
            mine = -1;
            continue;
        }
        int& id = number[static_cast<std::size_t>(mine)];
        if (id < 0) id = classes++;
        mine = id;
    }
    return classes;
}

// The exact null directions of S that the graph shows (Config::joint_null, 23dec2026). For a remaining effect j, the
// levels of j in one connected component of the bipartite graph (eliminated effect, j) cover the same rows as the
// levels of the eliminated effect in it, so their indicator n has S n = 0 and n'g = 0: in exact arithmetic
// r = g - S x has no component along n. The computed r has one of rounding size, and M = S + delta D, with
// delta = 2^-30, turns it into energy. With N these vectors (disjoint supports, so N'DN is diagonal) and
// r = r0 + D N c, N'r0 = 0,
//     M^-1 r = M^-1 r0 + N c / delta,    r'M^-1 r = r0'M^-1 r0 + c'(N'DN)c / delta,
// so both parts are read without a second application of the factor. Null vectors that need several remaining effects
// at once are not here: a verdict they refuse stays refused. The sums are serial and in a fixed order: the bits do not
// depend on the team.
struct NullDirections {
    bool tried = false;
    bool ready = false;
    int classes = 0;
    double seconds = 0.0;
    std::vector<int> of;        // the class of each live level, -1 on the null ones
    std::vector<double> inv_d;  // 1 / n'Dn
    std::vector<double> sums;   // classes x W
    std::vector<double> r0;     // m x W
    std::vector<double> z0;     // m x W

    // Never throws; false (and never again in the group) when there is no room or no memory.
    bool build(const Geometry& g, const Team& team, int W, std::size_t room) noexcept {
        if (tried) return ready;
        tried = true;
        const auto t0 = std::chrono::steady_clock::now();
        const std::size_t m = static_cast<std::size_t>(g.m), lanes = static_cast<std::size_t>(W);
        const std::size_t need = m * (3U * sizeof(int) + sizeof(double)) + 3U * m * lanes * sizeof(double) + 256U;
        if (need > room) return false;
        try {
            classes = component_classes(g, team, of);
            inv_d.assign(static_cast<std::size_t>(classes), 0.0);
            for (int i = 0; i < g.m; ++i) {
                const int id = of[static_cast<std::size_t>(i)];
                if (id >= 0) inv_d[static_cast<std::size_t>(id)] += g.diag[static_cast<std::size_t>(i)];
            }
            bool scaled = true;
            for (double& d : inv_d) {
                d = 1.0 / d;
                scaled = scaled && finite(d) && d > 0.0;
            }
            sums.resize(inv_d.size() * lanes);
            r0.resize(m * lanes);
            z0.resize(m * lanes);
            ready = classes > 0 && scaled && holds(g, team);
        } catch (...) {
            ready = false;
        }
        seconds = seconds_since(t0);
        return ready;
    }

    // S n = 0 and n'g = 0 need n constant on every segment: all the cells of a segment have one class per effect, a
    // null level (-1) included. Read back from `of`, in integers, whatever built it; an effect with a single class for
    // all its levels needs no reading.
    bool holds(const Geometry& g, const Team& team) const {
        std::vector<int> read;
        for (int j = 0; j < g.nb; ++j) {
            const auto first = of.begin() + g.offset[static_cast<std::size_t>(j)];
            const auto last = of.begin() + g.offset[static_cast<std::size_t>(j) + 1U];
            if (std::any_of(first, last, [&](int id) { return id != *first; })) read.push_back(j);
        }
        if (read.empty()) return true;
        std::atomic<bool> constant{true};
        team.run(static_cast<int>(g.op_bounds.size()) - 1, [&](int b) {
            if (!constant.load(std::memory_order_relaxed)) return;
            for (const int j : read) {
                const int* mine = of.data() + g.offset[static_cast<std::size_t>(j)];
                const int* codes = g.cc[static_cast<std::size_t>(j)];
                bool same = true;
                for (int s = g.op_bounds[static_cast<std::size_t>(b)]; s < g.op_bounds[static_cast<std::size_t>(b) + 1U]; ++s) {
                    const int l = g.op_seg[static_cast<std::size_t>(s)];
                    for (int c = g.cell_ptr[l] + 1; c < g.cell_ptr[l + 1]; ++c) same = same && mine[codes[c]] == mine[codes[c - 1]];
                }
                if (!same) constant.store(false, std::memory_order_relaxed);
            }
        });
        return constant.load(std::memory_order_relaxed);
    }

    // r0 := r without its null part on the marked lanes, r on the others; energy[w] := c'(N'DN)c / delta.
    template <int W>
    RPCG_EXACT_FP void split(const Geometry& g, const double* r, const bool* marked, double delta, double* energy) {
        RPCG_EXACT_FP_BODY
        std::fill(sums.begin(), sums.end(), 0.0);
        for (int i = 0; i < g.m; ++i) {
            const int c = of[static_cast<std::size_t>(i)];
            if (c < 0) continue;
            for (int w = 0; w < W; ++w)
                sums[static_cast<std::size_t>(c) * W + w] += r[static_cast<std::size_t>(i) * W + w];
        }
        for (int w = 0; w < W; ++w) energy[w] = 0.0;
        for (int c = 0; c < classes; ++c)
            for (int w = 0; w < W; ++w) {
                double& v = sums[static_cast<std::size_t>(c) * W + w];
                energy[w] += v * v * inv_d[static_cast<std::size_t>(c)] / delta;
                v = marked[w] ? v * inv_d[static_cast<std::size_t>(c)] : 0.0;
            }
        for (int i = 0; i < g.m; ++i) {
            const int c = of[static_cast<std::size_t>(i)];
            const double* in = r + static_cast<std::size_t>(i) * W;
            double* out = r0.data() + static_cast<std::size_t>(i) * W;
            for (int w = 0; w < W; ++w)
                out[w] = c < 0 || !marked[w] ? in[w]
                                             : in[w] - g.diag[static_cast<std::size_t>(i)] * sums[static_cast<std::size_t>(c) * W + w];
        }
    }

    // z := z - N (N'DN)^-1 N'D z on the marked lanes.
    template <int W>
    RPCG_EXACT_FP void clean(const Geometry& g, double* z, const bool* marked) {
        RPCG_EXACT_FP_BODY
        std::fill(sums.begin(), sums.end(), 0.0);
        for (int i = 0; i < g.m; ++i) {
            const int c = of[static_cast<std::size_t>(i)];
            if (c < 0) continue;
            for (int w = 0; w < W; ++w)
                sums[static_cast<std::size_t>(c) * W + w] +=
                    g.diag[static_cast<std::size_t>(i)] * z[static_cast<std::size_t>(i) * W + w];
        }
        for (int c = 0; c < classes; ++c)
            for (int w = 0; w < W; ++w) sums[static_cast<std::size_t>(c) * W + w] *= inv_d[static_cast<std::size_t>(c)];
        for (int i = 0; i < g.m; ++i) {
            const int c = of[static_cast<std::size_t>(i)];
            if (c < 0) continue;
            double* out = z + static_cast<std::size_t>(i) * W;
            for (int w = 0; w < W; ++w)
                if (marked[w]) out[w] -= sums[static_cast<std::size_t>(c) * W + w];
        }
    }
};

// S1, the continuation with the joint factor (P2a, step 3b, entered at the probe instead of at a
// stall): every lane of the group restarts from its own state with z = M^-1 r and leaves only by
// its verdict, certified by the tier's own operator, or by test 1 on its first term in formed
// mode, within the group's ceiling of restarted steps. Returns None once every lane has left
// (run_group's recovery and residuals follow), Decline::Joint on any failure (the adapter then
// repeats the attempt without S1).
template <int W>
Decline joint_continue(JointState<W>& s, bool replaced) {
    const Problem& p = s.p;
    const Config& cfg = s.cfg;
    const Geometry& g = s.g;
    const Team& team = s.team;
    Work& work = s.work;
    Report& rep = s.rep;
    EscalationReport& er = rep.escalation;
    Lane* lane = s.lane;
    int& k = s.k;
    const int m = g.m;
    const int width = s.width;
    double* gv = s.gv;
    double* x = s.x;
    double* r = s.r;
    double* pv = s.pv;
    double* q = s.q;
    double* T = s.T;
    const double* minv = s.minv;
    const double* diag = s.diag;
    Escalation* escalation = cfg.escalation;
    EscalationLane esc[W];
    double tot[8 * W];
#if RPCG_PERIODIC_VERIFICATION
    const bool use_period = periodic_verification_allowed(cfg, s.direct, er.direct, work.periodic_segments, g.L_op);
#ifdef XHDFE_SOLVE_CERT
    struct RestoreFive {
        bool& flag;
        bool saved;
        ~RestoreFive() { flag = saved; }
    } restore_five{work.periodic_five_enabled, work.periodic_five_enabled};
    work.periodic_five_enabled = use_period && work.periodic_degree == 5;
#endif
    auto apply = [&](const double* in, double* out, JointProduct product) {
        return apply_joint_product<W>(g, team, in, out, T, work, cfg, rep, product, use_period);
    };
#endif
    auto any_active = [&]() {
        for (int w = 0; w < W; ++w)
            if (lane[w].active) return true;
        return false;
    };
    auto fail = [&](const char* what, int column) {
        er.failed = true;
        er.failure = what;
        er.failure_column = column;
        er.failure_iteration = k;
        rep.decline_column = column;
        return Decline::Joint;
    };
    auto lane_s = [&](const Lane& ln) { return ln.formed ? ln.s_formed : (ln.s2 > 0.0 ? std::sqrt(ln.s2) : 0.0); };
    auto over = [](double a, double sv) { return sv > 0.0 ? a / sv : (a == 0.0 ? 0.0 : kInf); };
    // evaluate's measures, with the two exits read apart: Chat (a candidate for the verdict) and
    // test 1 only in formed mode and on its first term, s_formed <= btol |w|.
    auto measure = [&](Lane& ln, double rho, double rr, bool& chat_ok, bool& test1_ok) {
        const double sv = lane_s(ln);
        const double a = std::sqrt(std::max(0.0, ln.a2));
#if RPCG_DIRECT_BAND
        if (s.direct) ln.tau = kInf;  // A^ was not estimated by Jacobi.
        else
#endif
        {
            if (!(rho > 0.0)) ln.tau = 0.0;
            else ln.tau = (sv > 0.0 && a > 0.0) ? std::sqrt(rho) / (a * sv) : kInf;
            if (ln.tau <= cfg.atol && ln.first_tau_pass < 0) ln.first_tau_pass = k;
        }
        ln.chat = std::sqrt(std::max(0.0, rr)) / ln.denom;
        const bool companion_ok = !cfg.companion || ln.chat <= cfg.trigger;
        chat_ok = companion_ok && ln.chat <= cfg.chat_stop;
        test1_ok = companion_ok && ln.formed && ln.s_formed <= cfg.btol * ln.wnorm;
        ln.stop = chat_ok ? Stop::Chat : (test1_ok ? Stop::Test1 : Stop::None);
        return chat_ok || test1_ok;
    };
    // r := g - S x on the lanes in `act`, with the bookkeeping of run_group's replacement: rho,
    // the energy identity or the formed residual (entered here, or already by the step's energy
    // identity, `entered`), and the measures (chat_ok / test1_ok).
    auto replace = [&](const bool* act, const bool* entered, bool* chat_ok, bool* test1_ok) -> Decline {
#if RPCG_PERIODIC_VERIFICATION
        if (!apply(x, q, JointProduct::Replace)) return fail("periodic_audit", -1);
#else
        apply_operator<W>(g, team, x, q, T, work);
#endif
        ++er.operator_passes;
        double fresh[5 * W];
        lane_sums<W, 5>(m, team, work, fresh, [&](int i, double* acc) {
            const std::size_t base = static_cast<std::size_t>(i) * W;
            for (int w = 0; w < W; ++w) {
                if (!act[w]) continue;
                const double rv = gv[base + w] - q[base + w];
                r[base + w] = rv;
                const double xv = x[base + w];
                acc[0 * W + w] += minv[i] * rv * rv;
                acc[1 * W + w] += rv * rv;
                const double physical = work.original_value(i, w, xv);
                acc[2 * W + w] += diag[i] * physical * physical;
                acc[3 * W + w] += xv * gv[base + w];
                acc[4 * W + w] += xv * rv;
            }
        });
        if (p.weights != nullptr) weighted_chat<W>(g, team, work, r, fresh + W);
        bool formed_mask[W];
        bool any_formed = false;
        for (int w = 0; w < W; ++w) {
            formed_mask[w] = false;
            if (!act[w]) continue;
            Lane& ln = lane[w];
            const double rho_new = fresh[0 * W + w];
            if (!finite(rho_new)) return fail("nonfinite", ln.column);
            ln.rho = rho_new;
            bool enter = entered != nullptr && entered[w];
            if (!ln.formed) {
                ln.s2 = work.origin_energy(ln.w2, w) - (fresh[3 * W + w] + fresh[4 * W + w]);
                if (!(ln.s2 > cfg.floor_factor * kEps * ln.w2)) enter = true;
            }
            if (ln.formed || enter) {
                formed_mask[w] = true;
                any_formed = true;
            }
        }
        if (any_formed) {
            double sq[W];
            formed_residual_sq<W>(p, g, team, work, work.original_vector<W>(g, x), s.vbar, s.corr, T, s.col, formed_mask, sq);
            for (int w = 0; w < W; ++w) {
                if (!formed_mask[w]) continue;
                Lane& ln = lane[w];
                if (!finite(sq[w])) return fail("nonfinite", ln.column);
                ln.formed = true;
                ln.s_formed = std::sqrt(std::max(0.0, sq[w]));
                ++ln.formed_checks;
            }
        }
        for (int w = 0; w < W; ++w) {
            if (!act[w]) continue;
            measure(lane[w], lane[w].rho, fresh[1 * W + w], chat_ok[w], test1_ok[w]);
        }
        return Decline::None;
    };

    // The hand-off: the lanes still active get their replaced residual (unless this iteration
    // replaced it); a lane whose Chat is confirmed on it is a candidate for the verdict at the
    // restart. Lanes that had stopped: Chat reopens from its own state (its r is its last replaced
    // residual); Test1 reopens unless its first term holds in formed mode; Zero, Span and the
    // lanes past the width stay.
    bool confirmed[W];
    bool handoff_test1[W];  // test 1 held on the hand-off's replacement: the lane leaves unless its verdict does
    bool reopen[W];
    for (int w = 0; w < W; ++w) {
        confirmed[w] = false;
        handoff_test1[w] = false;
        reopen[w] = false;
    }
    {
        bool act[W], chat_ok[W], test1_ok[W];
        for (int w = 0; w < W; ++w) {
            act[w] = !replaced && lane[w].active;
            chat_ok[w] = false;
            test1_ok[w] = false;
        }
        bool any_act = false;
        for (int w = 0; w < W; ++w) any_act = any_act || act[w];
        if (any_act) {
            const Decline d = replace(act, nullptr, chat_ok, test1_ok);
            if (d != Decline::None) return d;
            for (int w = 0; w < W; ++w) {
                if (!act[w]) continue;
                confirmed[w] = chat_ok[w];
                handoff_test1[w] = test1_ok[w];
            }
        }
    }
    for (int w = 0; w < W; ++w) {
        const Lane& ln = lane[w];
        if (w >= width || ln.active) continue;
        if (ln.stop == Stop::Chat) {
            reopen[w] = true;
            // Round 02 (Astra): Chat and the first term of test 1 at once; Jacobi recorded Chat.
            handoff_test1[w] = ln.formed && ln.s_formed <= cfg.btol * ln.wnorm;
        } else if (ln.stop == Stop::Test1) {
            if (ln.formed && ln.s_formed <= cfg.btol * ln.wnorm) {
                esc[w].exit = "kept_test1";
                ++er.kept;
            } else {
                reopen[w] = true;
            }
        }
    }
    const double delta = escalation->delta();
    const double theta = cfg.escalation_tol > 0.0 ? 0.1 * std::min(cfg.escalation_tol, 1.0e-9) : 0.0;
    er.theta = theta;
    er.ceiling = std::max(er.ceiling, escalation->ceiling());
    Buffer<double> qz_buffer;  // q_z = S z, a vector of its own, admitted with the factor (reserved below, once
    double* qz = nullptr;      // publish() exists, before the restart's first verdict)
    for (int w = 0; w < W; ++w) {
        Lane& ln = lane[w];
        if (reopen[w]) {
            confirmed[w] = ln.stop == Stop::Chat;
            ln.active = true;
            ln.stop = Stop::None;
            esc[w].reopened = true;
            ++er.reopened;
        }
        if (ln.active) {
            esc[w].restarted = true;
            esc[w].exit = "none";
        }
    }
    const int restart_k = k;
    ++er.groups;
    if (er.restart_iteration < 0) er.restart_iteration = k;
    EscalationOperatorContext<W> op_context{&g, &team, &work, T};
    EscalationOperator op;
    op.context = &op_context;
    op.apply = &EscalationOperatorContext<W>::apply;
    // One application: z = M^-1 r into q on every lane still active, then r'z per lane; the
    // serial application is timed apart from the iteration.
    double rz[W];
    for (int w = 0; w < W; ++w) rz[w] = 0.0;
    // Config::joint_null: a lane whose verdict only the exact null directions refuse is read, and goes on, without
    // its component along them (NullDirections). Until such a refusal nothing here is built or changes a bit.
    NullDirections nulls;
    bool without_null[W];  // the lane's z and r'z are those of r0
    bool new_start[W];     // since this application: its directions start again
    bool any_without = false;
    for (int w = 0; w < W; ++w) without_null[w] = new_start[w] = false;
    const double* seen = r;  // the residual the factor and the verdict read: r, or r0 once a lane needs it
    auto precondition = [&]() {
        bool lanes[W];
        for (int w = 0; w < W; ++w) lanes[w] = lane[w].active;
        rep.iterate_seconds += seconds_since(s.t_iterate);
        const auto t_apply = std::chrono::steady_clock::now();
        if (any_without) {
            double null_energy[W];
            nulls.template split<W>(g, r, without_null, escalation->delta(), null_energy);
            seen = nulls.r0.data();
        }
        escalation->apply(seen, q, W, lanes, op);
        if (any_without) nulls.template clean<W>(g, q, without_null);
        er.precondition_seconds += seconds_since(t_apply);
        ++er.applications;
        s.t_iterate = std::chrono::steady_clock::now();
        double sums[W];
        lane_sums<W, 1>(m, team, work, sums, [&](int i, double* acc) {
            const std::size_t base = static_cast<std::size_t>(i) * W;
            for (int w = 0; w < W; ++w) acc[w] += seen[base + w] * q[base + w];
        });
        for (int w = 0; w < W; ++w) rz[w] = sums[w];
    };
    // The verdict of the candidates (Chat confirmed on the replaced residual), z in q: a candidate
    // leaves only if sqrt(max(r'z, 0)) + t <= theta s and |z'S z| <= (theta s)^2, with S z by the
    // tier's own operator. theta = 0 reads no verdict. A non-finite value never passes.
    bool pass[W];
    auto verdict = [&](const bool* candidate, bool at_restart, bool was_replaced) -> Decline {
        double sv[W], e[W], tt[W], ll[W];
        bool need[W];
        bool any_need = false;
        for (int w = 0; w < W; ++w) {
            pass[w] = false;
            need[w] = false;
            tt[w] = -1.0;
            ll[w] = -1.0;
            sv[w] = lane_s(lane[w]);
            e[w] = finite(rz[w]) ? std::sqrt(std::max(0.0, rz[w])) : kInf;
            if (!lane[w].active || !candidate[w]) continue;
            if (!(theta > 0.0)) {
                pass[w] = true;
            } else if (finite(rz[w]) && e[w] <= theta * sv[w]) {
                need[w] = true;
                any_need = true;
            }
        }
        if (any_need) {
#if RPCG_PERIODIC_VERIFICATION
            if (!apply(q, qz, JointProduct::Energy)) return fail("periodic_audit", -1);
#else
            apply_operator<W>(g, team, q, qz, T, work);
#endif
            ++er.verdict_passes;
            double sums[2 * W];
            verdict_sums<W>(m, team, work, seen, q, qz, diag, minv, delta, sums);
            for (int w = 0; w < W; ++w) {
                if (!need[w]) continue;
                const double h2 = sums[0 * W + w];
                const double zq = sums[1 * W + w];
                const bool t_ok = finite(h2) && h2 >= 0.0 && finite(h2 / delta);
                tt[w] = t_ok ? std::sqrt(h2 / delta) : kInf;
                ll[w] = finite(zq) ? (zq >= 0.0 ? std::sqrt(zq) : -std::sqrt(-zq)) : kInf;
                pass[w] = verdict_passes(e[w], t_ok, tt[w], zq, theta * sv[w]);
            }
        }
        // A candidate (its true residual already meets the stop) that the verdict refuses for its component along the
        // exact null directions alone: the limit is the same, read on r0 and on z0 = M^-1 r0. The lane leaves if the
        // whole verdict passes there; otherwise it goes on from z0, and stays without the null component.
        for (int w = 0; w < W; ++w) new_start[w] = false;
        bool ask = false;
        if (cfg.joint_null && theta > 0.0
#if RPCG_DIRECT_BAND
            && !s.direct
#endif
        )
            for (int w = 0; w < W; ++w) ask |= lane[w].active && candidate[w] && !pass[w] && !without_null[w] && finite(rz[w]);
        if (ask && nulls.build(g, team, W, escalation->room())) {
            bool all[W], undue[W];
            double null_energy[W];
            for (int w = 0; w < W; ++w) all[w] = true;
            std::vector<double>& r0 = nulls.r0;
            std::vector<double>& z0 = nulls.z0;
            nulls.template split<W>(g, r, all, delta, null_energy);
            bool any_undue = false;
            for (int w = 0; w < W; ++w) {
                undue[w] = lane[w].active && candidate[w] && !pass[w] && !without_null[w] && finite(rz[w]) &&
                           finite(null_energy[w]) && std::sqrt(null_energy[w]) > theta * sv[w];
                any_undue |= undue[w];
            }
            if (any_undue) {
                std::copy(q, q + static_cast<std::size_t>(m) * W, z0.begin());
                nulls.template clean<W>(g, z0.data(), all);
                double range[W];
                lane_sums<W, 1>(m, team, work, range, [&](int i, double* acc) {
                    const std::size_t base = static_cast<std::size_t>(i) * W;
                    for (int w = 0; w < W; ++w) acc[w] += r0[base + w] * z0[base + w];
                });
#if RPCG_PERIODIC_VERIFICATION
                if (!apply(z0.data(), qz, JointProduct::Energy)) return fail("periodic_audit", -1);
#else
                apply_operator<W>(g, team, z0.data(), qz, T, work);
#endif
                ++er.verdict_passes;
                double sums[2 * W];
                verdict_sums<W>(m, team, work, r0.data(), z0.data(), qz, diag, minv, delta, sums);
                for (int w = 0; w < W; ++w) {
                    if (!undue[w] || !finite(range[w]) || !(range[w] > 0.0)) continue;
                    ++er.null_lanes;
                    without_null[w] = new_start[w] = any_without = true;
                    rz[w] = range[w];
                    e[w] = std::sqrt(range[w]);
                    for (int i = 0; i < m; ++i) {
                        const std::size_t at = static_cast<std::size_t>(i) * W + static_cast<std::size_t>(w);
                        q[at] = z0[at];
                    }
                    if (!(e[w] <= theta * sv[w])) continue;
                    const double h2 = sums[0 * W + w];
                    const double zq = sums[1 * W + w];
                    const bool t_ok = finite(h2) && h2 >= 0.0 && finite(h2 / delta);
                    need[w] = true;
                    tt[w] = t_ok ? std::sqrt(h2 / delta) : kInf;
                    ll[w] = finite(zq) ? (zq >= 0.0 ? std::sqrt(zq) : -std::sqrt(-zq)) : kInf;
                    pass[w] = verdict_passes(e[w], t_ok, tt[w], zq, theta * sv[w]);
                }
            }
        }
        er.null_classes = std::max(er.null_classes, nulls.classes);
        er.null_seconds = std::max(er.null_seconds, nulls.seconds);
        for (int w = 0; w < W; ++w) {
            const Lane& ln = lane[w];
            if (!ln.active) continue;
            EscalationLane& el = esc[w];
            el.energy = over(e[w], sv[w]);
            if (candidate[w]) ++el.evaluations;
            if (need[w]) {
                el.t = over(tt[w], sv[w]);
                el.l = ll[w] < 0.0 ? -over(-ll[w], sv[w]) : over(ll[w], sv[w]);
            }
            if (er.record_count >= kVerdictRecords) {
                ++er.records_dropped;
                continue;
            }
            VerdictRecord& rec = er.records[er.record_count++];
            rec.column = ln.column;
            rec.iteration = k;
            rec.restart = at_restart;
            rec.new_start = new_start[w];
            rec.replaced = was_replaced;
            rec.candidate = candidate[w];
            rec.operator_pass = need[w];
            rec.passed = pass[w];
            rec.chat = ln.chat;
            rec.s = sv[w];
            rec.rz = rz[w];
            rec.energy = el.energy;
            rec.t = need[w] ? el.t : -1.0;
            rec.l = need[w] ? el.l : -1.0;
        }
        return Decline::None;
    };
    // p := z + beta' p on the lanes still active (beta' null: p := z, the restart), 0 elsewhere.
    auto directions = [&](const double* beta_m) {
        bool going[W];
        for (int w = 0; w < W; ++w) going[w] = lane[w].active;
        lane_sums<W, 1>(m, team, work, tot, [&](int i, double* acc) {
            static_cast<void>(acc);
            const std::size_t base = static_cast<std::size_t>(i) * W;
            for (int w = 0; w < W; ++w) {
                if (!going[w]) pv[base + w] = 0.0;
                else pv[base + w] = beta_m == nullptr ? q[base + w] : q[base + w] + beta_m[w] * pv[base + w];
            }
        });
    };
    auto publish = [&]() {
        if (er.columns.size() < static_cast<std::size_t>(s.col0 + width)) return;  // trace only (joint_step sizes it)
        for (int w = 0; w < width; ++w) {
            JointColumn& out = er.columns[static_cast<std::size_t>(s.col0 + w)];
            const EscalationLane& el = esc[w];
            out.escalated = el.restarted;
            out.reopened = el.reopened;
            out.exit = el.exit;
            out.energy = el.energy;
            out.t = el.t;
            out.l = el.l;
            out.evaluations = el.evaluations;
            out.restarted = el.restarted ? (lane[w].active ? k : lane[w].iterations) - restart_k : 0;
        }
    };

    // With weights far apart the group solves again on the residuals of its x (Config::weighted_passes), and the factor
    // is at hand for it: what ends the restarted steps there ends the pass, not the attempt.
    auto halt = [&](const char* what, int column) {
        publish();
        if (cfg.weighted_passes <= 1 || p.last_pass) return fail(what, column);
        for (int w = 0; w < W; ++w)
            if (lane[w].active) {
                lane[w].active = false;
                lane[w].iterations = k;
            }
        return Decline::None;
    };

    try {
        qz_buffer.allocate(static_cast<std::size_t>(m) * W);
    } catch (const std::bad_alloc&) {
        publish();
        return fail("memory", lane[0].column);
    }
    qz = qz_buffer.data();

    // The application of the restart on every restarted lane, and the verdict of the confirmed
    // lanes (a lane that passes leaves with no restarted step).
    if (any_active()) precondition();
    if (cfg.test_joint_fail == static_cast<int>(EscalationStep::Restart)) {
        publish();
        return fail("forced", lane[0].column);  // tests only
    }
    const Decline handoff = verdict(confirmed, true, true);
    if (handoff != Decline::None) return handoff;
    for (int w = 0; w < W; ++w) {
        Lane& ln = lane[w];
        if (!ln.active) continue;
        if (confirmed[w] && pass[w]) {
            ln.active = false;
            ln.stop = Stop::Chat;
            ln.iterations = k;
            esc[w].exit = "chat";
            continue;
        }
        if (handoff_test1[w]) {
            ln.active = false;
            ln.stop = Stop::Test1;
            ln.iterations = k;
            esc[w].exit = "test1";
            continue;
        }
        ln.stop = Stop::None;
        if (!finite(rz[w]) || !(rz[w] > 0.0)) return halt("restart_rho", ln.column);
        esc[w].rho_m = rz[w];
    }
    directions(nullptr);

    // The restarted steps (the ledger is debited before each; the stall and projection monitor is
    // not read), each run_group's step with rho' = r'z and A^ frozen; the replacement, the formed
    // residual and the measures as in run_group; then one application on every lane still active
    // and the verdict of the candidates.
    while (any_active()) {
        int first = -1;
        for (int w = 0; w < W && first < 0; ++w)
            if (lane[w].active) first = lane[w].column;
        if (!escalation->debit_step()) return halt("budget", first);
        if (k >= s.max_iter) {
            publish();
            return fail("ceiling", first);
        }
        if (s.search_product.apply != nullptr)
            s.search_product.apply(s.search_product.context, pv, q, k + 1);
        else
#if RPCG_PERIODIC_VERIFICATION
#ifdef XHDFE_SOLVE_CERT
            if (!apply(pv, q, JointProduct::Search)) return fail("periodic_audit", -1);
#else
            apply(pv, q, JointProduct::Search);
#endif
#elif defined(XHDFE_PERIODIC_PCG_SEARCH) && RPCG_HINTED_SEGMENT_KERNEL
            apply_operator<W>(g, team, pv, q, T, work, true);
#else
            apply_operator<W>(g, team, pv, q, T, work);
#endif
        ++er.operator_passes;
        lane_sums<W, 1>(m, team, work, tot, [&](int i, double* acc) {
            const std::size_t base = static_cast<std::size_t>(i) * W;
            for (int w = 0; w < W; ++w) acc[w] += pv[base + w] * q[base + w];
        });
        double alpha[W];
        double rho_old[W];
        for (int w = 0; w < W; ++w) {
            alpha[w] = 0.0;
            rho_old[w] = esc[w].rho_m;
            const Lane& ln = lane[w];
            if (!ln.active) continue;
            const double sigma = cfg.test_zero_curvature_at == k + 1 ? 0.0 : tot[w];
            if (!finite(sigma)) {
                publish();
                return fail("nonfinite", ln.column);
            }
            if (!(sigma > 0.0)) return halt("breakdown", ln.column);
            alpha[w] = rho_old[w] / sigma;
        }
        lane_sums<W, 3>(m, team, work, tot, [&](int i, double* acc) {
            const std::size_t base = static_cast<std::size_t>(i) * W;
            for (int w = 0; w < W; ++w) {
                const double xv = x[base + w] + alpha[w] * pv[base + w];
                const double rv = r[base + w] - alpha[w] * q[base + w];
                x[base + w] = xv;
                r[base + w] = rv;
                acc[0 * W + w] += minv[i] * rv * rv;
                acc[1 * W + w] += rv * rv;
                const double physical = work.original_value(i, w, xv);
                acc[2 * W + w] += diag[i] * physical * physical;
            }
        });
        if (p.weights != nullptr) weighted_chat<W>(g, team, work, r, tot + W);
        ++k;
        ++er.steps;
#if RPCG_DIRECT_BAND
        if (s.direct && cfg.direct_steps) ++*cfg.direct_steps;
#endif
        bool chat_ok[W];
        bool test1_ok[W];
        bool enter_formed[W];
        bool any_candidate = false, any_enter = false;
        for (int w = 0; w < W; ++w) {
            chat_ok[w] = false;
            test1_ok[w] = false;
            enter_formed[w] = false;
            Lane& ln = lane[w];
            if (!ln.active) continue;
            const double rho_new = tot[0 * W + w];
            if (!ln.formed) ln.s2 -= alpha[w] * rho_old[w];  // energy identity: the step removes alpha r'z
            if (!finite(rho_new) || !finite(ln.s2) || !finite(alpha[w])) {
                publish();
                return fail("nonfinite", ln.column);
            }
            ln.rho = rho_new;  // r'D^-1 r: the numerator of tau, A^ frozen at the restart
            if (!ln.formed && !(ln.s2 > cfg.floor_factor * kEps * ln.w2)) {
                enter_formed[w] = true;
                any_enter = true;
            }
            double rr = tot[1 * W + w];
            if (cfg.test_recurrence_chat_at == k) {
                const double forced = cfg.test_recurrence_chat_value * ln.denom;
                rr = forced * forced;
            }
            any_candidate = measure(ln, rho_new, rr, chat_ok[w], test1_ok[w]) || any_candidate;
        }
        const bool periodic = k % std::max(1, cfg.refresh_period) == 0;
        const bool refresh = any_candidate || periodic || any_enter;
        if (refresh) {
            bool act[W];
            for (int w = 0; w < W; ++w) act[w] = lane[w].active;
            const Decline d = replace(act, enter_formed, chat_ok, test1_ok);
            if (d != Decline::None) {
                publish();
                return d;
            }
        }
        precondition();
        bool candidate[W];
        for (int w = 0; w < W; ++w) candidate[w] = refresh && lane[w].active && chat_ok[w];
        const Decline checked = verdict(candidate, false, refresh);
        if (checked != Decline::None) return checked;
        double beta_m[W];
        for (int w = 0; w < W; ++w) {
            beta_m[w] = 0.0;
            Lane& ln = lane[w];
            if (!ln.active) continue;
            if (cfg.on_iteration != nullptr) cfg.on_iteration(cfg.iteration_context, ln.column, k, ln.tau, ln.chat);
            if (candidate[w] && pass[w]) {
                ln.active = false;
                ln.stop = Stop::Chat;
                ln.iterations = k;
                esc[w].exit = "chat";
                continue;
            }
            if (refresh && test1_ok[w]) {
                ln.active = false;
                ln.stop = Stop::Test1;
                ln.iterations = k;
                esc[w].exit = "test1";
                continue;
            }
            ln.stop = Stop::None;
            if (!finite(rz[w]) || !(rz[w] > 0.0)) return halt("breakdown", ln.column);
            beta_m[w] = new_start[w] ? 0.0 : rz[w] / esc[w].rho_m;
            esc[w].rho_m = rz[w];
        }
        directions(beta_m);
        if (cfg.force_decline_iterate) {
            publish();
            return fail("forced", -1);
        }
    }
    publish();
    return Decline::None;
}

// Config::weighted_passes: before a pass that would find nothing left to do, once the attempt has a factor. Directions
// that the factor solved never showed in the recurrence: two blocks of heavy levels that light rows alone connect give S
// an eigenvalue 2^-30 times the others, and what is left along it adds next to nothing to rho (24dec2026: the light rows
// were 3e-5 away). The factor shows it: when r'M^-1 r, less the part of the exact null directions, is above the limit of
// the verdict, (theta s)^2, its ratio to rho is the reach that weighted_moments reads, and the pass goes on.
template <int W>
void factor_reach(const Problem& p, const Config& cfg, const Geometry& g, const Team& team, Work& work,
                  const Report& rep, Lane* lane, const double* r, double* z, double* T) {
    const double theta = rep.escalation.theta;
    if (p.pass == 0 || !rep.escalation.built || !(theta > 0.0)) return;
    bool ask[W];
    bool any = false;
    for (int w = 0; w < W; ++w) {
        ask[w] = lane[w].active && lane[w].rho > 0.0 && nothing_left(cfg, lane[w]);
        any = any || ask[w];
    }
    if (!any) return;
    EscalationOperatorContext<W> context{&g, &team, &work, T};
    EscalationOperator op;
    op.context = &context;
    op.apply = &EscalationOperatorContext<W>::apply;
    cfg.escalation->apply(r, z, W, ask, op);
    double energy[W], null_energy[W] = {};
    lane_sums<W, 1>(g.m, team, work, energy, [&](int i, double* acc) {
        const std::size_t base = static_cast<std::size_t>(i) * W;
        for (int w = 0; w < W; ++w) acc[w] += r[base + w] * z[base + w];
    });
    NullDirections nulls;
    if (cfg.joint_null && nulls.build(g, team, W, cfg.escalation->room()))
        nulls.template split<W>(g, r, ask, cfg.escalation->delta(), null_energy);
    for (int w = 0; w < W; ++w) {
        Lane& ln = lane[w];
        if (!ask[w]) continue;
        const double energy_left = energy[w] - null_energy[w];
        const double limit = theta * std::max(std::sqrt(std::max(0.0, ln.s2)), 3.0e-5 * ln.wnorm);
        if (energy_left > limit * limit) ln.step = std::max(ln.step, energy_left / ln.rho);
    }
}

// S1: what joint_step hands back to run_group.
enum class JointOutcome : int {
    Jacobi = 0,  // the recurrence goes on with Jacobi: nothing it reads was changed
    Done,        // every lane of the group has left with the joint factor: recovery and residuals follow
    Failed,      // the continuation failed: the attempt declines (Decline::Joint)
};

#if RPCG_DIRECT_BAND
#include "direct_joint.hpp"
#endif

#if RPCG_PERIODIC_PREP && RPCG_PERIODIC_AVX2 && RPCG_KERNEL_RIDGE && defined(XHDFE_RHS_AVX2)
#define RPCG_RHS_AVX2 1
#include "rhs_avx2.hpp"
#else
#define RPCG_RHS_AVX2 0
#endif

// S1, the one call run_group makes, out of line, only when Config::escalation is set and k is 3, 6,
// 7 or 12, after every decision of iteration k: the probe's history (mu = chat / chat_stop of the
// lanes still active), the probe at 6 and 12 and, when it accepts, the continuation. run_group's
// iteration count and clock come in by value and go back through k_out and t_out.
template <int W>
RPCG_NOINLINE JointOutcome joint_step(const Problem& p, const Config& cfg, const Geometry& g, const Team& team,
                                      Work& work, int col0, int width, Report& rep, Lane* lane, int k,
                                      int max_iter, double* gv, double* x, double* r, double* pv, double* q,
                                      double* T, const double* vbar, const double* corr, const double* const* col,
                                      const double* minv, const double* diag,
                                      std::chrono::steady_clock::time_point t_iterate, bool replaced, int* k_out,
                                      std::chrono::steady_clock::time_point* t_out,
                                      JointSearchProduct search_product = {}) {
    EscalationReport& er = rep.escalation;
    *k_out = k;
    *t_out = t_iterate;
    const int slot = joint_slot(k);
    if (slot < 0 || !(cfg.escalation_tol > 0.0)) return JointOutcome::Jacobi;  // no verdict, no S1
    for (int w = 0; w < W; ++w)
        er.mu[slot][w] = lane[w].active && cfg.chat_stop > 0.0 ? lane[w].chat / cfg.chat_stop : kInf;
    if (k != kJointProbeEarly && k != kJointProbeLate) return JointOutcome::Jacobi;
    JointState<W> s{p,  cfg, g, team, work, col0, width, rep,  lane, k,    max_iter, gv,
                    x,  r,   pv, q,   T,    vbar, corr,  col,  minv, diag, t_iterate, search_product};
    if (!joint_probe<W>(s, replaced)) {
        *t_out = s.t_iterate;
        return JointOutcome::Jacobi;
    }
    if (er.columns.size() < static_cast<std::size_t>(p.cols)) {
        try {
            er.columns.resize(static_cast<std::size_t>(p.cols));
        } catch (...) {
            er.columns.clear();
            er.columns_lost = true;  // trace only: the per-column records of this attempt are missing
        }
    }
    const Decline d = joint_continue<W>(s, replaced);
    *k_out = s.k;
    *t_out = s.t_iterate;
    return d == Decline::None ? JointOutcome::Done : JointOutcome::Failed;
}

#if RPCG_PAIRED_TILES
template <int W>
inline Decline emit_joint_group(const Problem& p, const Config& cfg, const Geometry& g, const Team& team,
                                 Work& work, int col0, int width, Report& rep, bool gram_direct,
                                 const double* x, double* vbar, double* corr, double* T) {
    const int m = g.m, n = p.n;
    const double* col[W];
    double* res[W];
    for (int w = 0; w < W; ++w) {
        col[w] = w < width ? p.columns[col0 + w] : nullptr;
        res[w] = w < width ? p.residuals[col0 + w] : nullptr;
    }
    std::chrono::steady_clock::time_point t0;
    // a1 = mean over each level of e of (v - D2 x) = hi + (delta - mean(D2 x)),
    // on every segment; hi stays in vbar, the small part replaces delta.
    t0 = std::chrono::steady_clock::now();
#if RPCG_PERIODIC_RESIDUAL
    using namespace hdfe::detail;
    TierGram* gram = cfg.fused_gram;
    const bool residual_scope = gram && gram_direct && !cfg.on_iteration && work.periodic_degree > 0 &&
        periodic_verification_allowed(cfg, true, rep.escalation.direct, work.periodic_segments, g.L_op);
    const std::size_t arena_prefix = 4U * static_cast<std::size_t>(m) * W;
    const auto layout = residual_scope && arena_prefix <= work.arena.size()
        ? periodic_residual_layout<W>(p, g, work.periodic_segments, work.arena.size() - arena_prefix)
        : PeriodicResidualLayout{};
    const bool gram_checked = layout.period != 0;
    const bool gram_ready = gram_checked && gram->begin_group(col0, width, n, p.cols, p.residuals,
                                                               gram_direct, rep.escalation.direct.gram_room);
    const unsigned residual_controls = periodic_residual_fp();
    const bool use_periodic_residual = gram_ready && prepare_periodic_residual<W>(g, team, layout, x, T, residual_controls);
    const char* residual_switch = std::getenv("XHDFE_PERIODIC_RESIDUAL_AUDIT");
    const bool residual_audit = residual_switch && std::strcmp(residual_switch, "1") == 0;
    const double residual_prepare_seconds = seconds_since(t0);
    std::atomic<long long> correction_words{0}, correction_mismatches{0}, residual_words{0}, residual_mismatches{0};
    std::atomic<int> residual_fp_fallback{0};
#if RPCG_PERIODIC_AVX2
    const auto avx_dispatch = use_periodic_residual ? periodic_avx2_dispatch() : PeriodicAvx2Dispatch{};
    const char* avx_switch = std::getenv("XHDFE_PERIODIC_AVX2_AUDIT");
    const bool avx_audit = avx_switch && std::strcmp(avx_switch, "1") == 0;
    const bool avx_trace = avx_audit || cfg.profile_products;
    std::atomic<long long> avx_blocks{0}, avx_tiles{0}, avx_rows{0}, avx_vectors{0};
    std::atomic<long long> avx_row_words{0}, avx_row_mismatches{0}, avx_gram_words{0}, avx_gram_mismatches{0};
#endif
#endif
    const int all_parts = static_cast<int>(g.all_bounds.size()) - 1;
    if (p.weights != nullptr) weighted_recover<W>(g, team, x, corr, corr);
    else team.run(all_parts, [&](int b) {
#if RPCG_PERIODIC_RESIDUAL
        if (use_periodic_residual) {
            if (periodic_residual_fp() == residual_controls) {
                const auto check = periodic_recover_part<W>(g, layout, g.all_bounds[b], g.all_bounds[b + 1],
                                                            x, T, corr, residual_audit);
                if (residual_audit) {
                    correction_words.fetch_add(check.words, std::memory_order_relaxed);
                    correction_mismatches.fetch_add(check.mismatches, std::memory_order_relaxed);
                }
                return;
            }
            residual_fp_fallback.fetch_add(1, std::memory_order_relaxed);
        }
#endif
        for (int l = g.all_bounds[static_cast<std::size_t>(b)]; l < g.all_bounds[static_cast<std::size_t>(b) + 1U]; ++l) {
            if (rows_of(g, l) == 0) continue;
            double t[W];
            for (int w = 0; w < W; ++w) t[w] = 0.0;
            for (int c = g.cell_ptr[l]; c < g.cell_ptr[l + 1]; ++c) {
                double u[W];
                gather_cell<W>(g, x, c, u);
                const double mc = g.mult != nullptr ? static_cast<double>(g.mult[c]) : 1.0;
                for (int w = 0; w < W; ++w) t[w] += mc * u[w];
            }
            const double inv = g.seg_inv[static_cast<std::size_t>(l)];
            double* small = corr + static_cast<std::size_t>(l) * W;
            for (int w = 0; w < W; ++w) small[w] -= t[w] * inv;
        }
    });
    rep.recover_seconds += seconds_since(t0);

    // Residuals in row order: (v - hi) - ((delta - mean(D2 x)) + D2 x).
    t0 = std::chrono::steady_clock::now();
    const int parts = std::max(1, std::min(static_cast<int>(g.row_bounds.size()) - 1, n));
    const AheadHints rows_ahead = row_hints(p, g, work.prefetch_cells, static_cast<std::size_t>(W));
#ifdef XHDFE_TIER_FUSED_GRAM
#if !RPCG_PERIODIC_RESIDUAL
    using namespace hdfe::detail;
    TierGram* gram = cfg.fused_gram;
#endif
    if (
#if RPCG_PERIODIC_RESIDUAL
        gram_checked ? gram_ready :
#endif
        gram && gram->begin_group(col0, width, n, p.cols, p.residuals, gram_direct,
                                  rep.escalation.direct.gram_room)) {
        team.run(kTierGramChunks, [&](int b) {
            auto& out = (*gram->parts)[b];
            const int begin = deterministic_parallel_chunk_begin(n, b, kTierGramChunks);
            const int end = deterministic_parallel_chunk_end(n, b, kTierGramChunks);
#if RPCG_PERIODIC_RESIDUAL
            const bool reuse = use_periodic_residual && periodic_residual_fp() == residual_controls;
            if (use_periodic_residual && !reuse) residual_fp_fallback.fetch_add(1, std::memory_order_relaxed);
            PeriodicResidualWords check;
#endif
#if RPCG_PERIODIC_AVX2
            const bool avx = avx_dispatch.enabled(use_periodic_residual, reuse, W, col0, width);
            long long vector_count = 0, tile_count = 0, row_count = 0;
            PeriodicResidualWords avx_check;
            TierGramChunk gram_reference;
            if (avx && avx_audit) gram_reference = out;
#endif
            for (int i = begin; i < end;) {
                const int tail = i + std::min(kTierGramTile, end - i);
#if RPCG_PERIODIC_RESIDUAL
                if (reuse) {
#if RPCG_PERIODIC_AVX2
                    if constexpr (W == 8) {
                        if (avx) {
                            const int vectors = width == 6
                                ? periodic_residual_rows_avx2<6>(layout, i, tail, T, vbar, corr, col, res)
                                : periodic_residual_rows_avx2<5>(layout, i, tail, T, vbar, corr, col, res);
                            if (avx_trace) {
                                vector_count += vectors;
                                ++tile_count;
                                row_count += tail - i;
                            }
                            if (avx_audit) {
                                const auto tile = audit_avx2_periodic_rows<W>(layout, i, tail, T, vbar, corr, col, res, width);
                                avx_check.words += tile.words;
                                avx_check.mismatches += tile.mismatches;
                            }
                        } else
                            periodic_residual_rows<W>(layout, i, tail, T, vbar, corr, col, res, width);
                    } else
#endif
                    periodic_residual_rows<W>(layout, i, tail, T, vbar, corr, col, res, width);
                    if (residual_audit) {
                        const auto tile = audit_periodic_residual_rows<W>(p, g, i, tail, x, vbar, corr, col, res, width);
                        check.words += tile.words;
                        check.mismatches += tile.mismatches;
                    }
                } else
#endif
                residual_rows<W>(p, g, i, tail, x, vbar, corr, col, res, width, nullptr, nullptr, &rows_ahead);
#if RPCG_PERIODIC_AVX2
                if (avx) {
                    if (col0 == 0) {
                        accumulate_avx2_gram<0>(i, tail, p.residuals, out);
                        if (avx_audit) accumulate_tier_gram<0, kTierGramFirstGroup - 1>(i, tail, p.residuals, gram_reference);
                    } else {
                        accumulate_avx2_gram<5>(i, tail, p.residuals, out);
                        if (avx_audit) accumulate_tier_gram<kTierGramFirstGroup - 1, kTierGramSlopes>(i, tail, p.residuals, gram_reference);
                    }
                } else
#endif
                {
                if (col0 == 0)
                    accumulate_tier_gram<0, kTierGramFirstGroup - 1>(i, tail, p.residuals, out);
                else
                    accumulate_tier_gram<kTierGramFirstGroup - 1, kTierGramSlopes>(i, tail, p.residuals, out);
                }
                i = tail;
            }
#if RPCG_PERIODIC_AVX2
            if (avx && avx_trace) {
                avx_blocks.fetch_add(1, std::memory_order_relaxed);
                avx_tiles.fetch_add(tile_count, std::memory_order_relaxed);
                avx_rows.fetch_add(row_count, std::memory_order_relaxed);
                avx_vectors.fetch_add(vector_count, std::memory_order_relaxed);
                if (avx_audit) {
                    const auto gram_check = audit_avx2_gram(col0 == 0 ? 0 : 5, out, gram_reference);
                    avx_row_words.fetch_add(avx_check.words, std::memory_order_relaxed);
                    avx_row_mismatches.fetch_add(avx_check.mismatches, std::memory_order_relaxed);
                    avx_gram_words.fetch_add(gram_check.words, std::memory_order_relaxed);
                    avx_gram_mismatches.fetch_add(gram_check.mismatches, std::memory_order_relaxed);
                }
            }
#endif
#if RPCG_PERIODIC_RESIDUAL
            if (residual_audit && reuse) {
                residual_words.fetch_add(check.words, std::memory_order_relaxed);
                residual_mismatches.fetch_add(check.mismatches, std::memory_order_relaxed);
            }
#endif
        });
        gram->finish_group();
    } else
#endif
    team.run(parts, [&](int b) {
        const int i0 = static_cast<int>(part_begin(n, b, parts));
        const int i1 = static_cast<int>(part_begin(n, b + 1, parts));
        residual_part<W>(p, cfg, g, i0, i1, x, vbar, corr, col, res, width, &rows_ahead);
    });
    rep.residual_seconds += seconds_since(t0);
#if RPCG_PERIODIC_AVX2
    if (avx_trace) {
        const long long rows = avx_rows.load(), vectors = avx_vectors.load(), tails = rows - 4 * vectors;
        const int valid = col0 == 0 ? 20 : 45, padding = col0 == 0 ? 8 : 7;
        const char* reason = avx_blocks.load() ? "none" : !use_periodic_residual ? "scope" :
            avx_dispatch.disabled ? "disabled" : !avx_dispatch.supported ? "cpu_or_os" : "shape_or_fp";
        std::cerr << "cpu_profile label=periodic_avx2 used=" << (avx_blocks.load() > 0) << " reason=" << reason
                  << " supported=" << avx_dispatch.supported << " disabled=" << avx_dispatch.disabled
                  << " group=" << col0 << " width=" << width << " blocks=" << avx_blocks.load()
                  << " tiles=" << avx_tiles.load() << " rows=" << rows << " residual_vectors=" << vectors
                  << " tail_rows=" << tails << " vector_values=" << 4 * vectors * width << " tail_values=" << tails * width
                  << " gram_valid_products=" << rows * valid << " gram_padding_lanes=" << rows * padding
                  << " gram_product_vectors=" << rows * ((valid + padding) / 4)
                  << " gram_vector_sums=" << rows * 4 << " gram_scalar_sums=" << rows
                  << " row_words=" << avx_row_words.load() << " row_mismatches=" << avx_row_mismatches.load()
                  << " gram_words=" << avx_gram_words.load() << " gram_mismatches=" << avx_gram_mismatches.load() << '\n';
    }
    if (avx_audit && (avx_row_mismatches.load() || avx_gram_mismatches.load())) {
        gram->discard();
        return Decline::Forced;
    }
#endif
#if RPCG_PERIODIC_RESIDUAL
    if (cfg.profile_products || residual_audit) {
        const char* reason = use_periodic_residual ? "none" : !residual_scope ? "scope" :
            !layout.period ? "shape_or_scratch" : !gram_ready ? "gram" : "fp_controls";
        std::cerr << "cpu_profile label=periodic_residual used=" << use_periodic_residual << " reason=" << reason
                  << " group=" << col0 << " width=" << width << " lanes=" << W << " rows=" << n
                  << " period=" << layout.period << " span=" << layout.span << " cached_words=" << layout.words
                  << " scratch_alias=" << (use_periodic_residual && T == work.arena.data() + arena_prefix)
                  << " prepare_seconds=" << residual_prepare_seconds << " fp_fallback=" << residual_fp_fallback.load()
                  << " correction_words=" << correction_words.load() << " correction_mismatches=" << correction_mismatches.load()
                  << " residual_words=" << residual_words.load() << " residual_mismatches=" << residual_mismatches.load() << '\n';
    }
    if (residual_audit && use_periodic_residual &&
        (correction_mismatches.load() || residual_mismatches.load() || residual_fp_fallback.load())) {
        gram->discard();
        return Decline::Forced;
    }
#endif

    store_effects<W>(p, g, team, x, vbar, corr, col0, width);
    return Decline::None;
}
#endif

template <int W>
inline Decline run_group_joint(const Problem& p, const Config& cfg, const Geometry& g, const Team& team,
                         Work& work, int col0, int width, Report& rep) {
    const int m = g.m, L = g.L, n = p.n;
    double* gv = work.g.data();
    double* x = work.arena.data();
    double* r = x + static_cast<std::size_t>(m) * W;
    double* pv = r + static_cast<std::size_t>(m) * W;
    double* q = pv + static_cast<std::size_t>(m) * W;
    double* T = q + static_cast<std::size_t>(m) * W;
    double* vbar = work.vbar.data();
    double* corr = work.corr.data();
    const double* minv = g.minv.data();
    const double* diag = g.diag.data();
    const double* col[W];
    double* res[W];
    double origin[W];
    for (int w = 0; w < W; ++w) {
        col[w] = w < width ? p.columns[col0 + w] : nullptr;
        res[w] = w < width ? p.residuals[col0 + w] : nullptr;
        origin[w] = w < width ? col[w][0] : 0.0;
    }

    // RHS pass, by segment: the level means, the deviations scattered into
    // private copies of g (in the arena, before x, r, p, q and T use it), and
    // the per-column sums of the stopping rule and of the certificate scale.
    auto t0 = std::chrono::steady_clock::now();
    const int rhs_parts = std::max(1, std::min(static_cast<int>(g.row_bounds.size()) - 1,
                                               std::max(1, (4 * m + L) / std::max(1, m))));
    const std::vector<int> rhs_bounds = balanced_bounds(g.row_ptr.data(), L, rhs_parts);
    const int rparts = static_cast<int>(rhs_bounds.size()) - 1;
    const std::size_t mw = static_cast<std::size_t>(m) * W;
    double* stats = work.stats.data();
    const AheadHints hints = position_hints(g, work.prefetch_cells, static_cast<std::size_t>(W));
#if RPCG_RHS_GROUPS
    if (!rhs_groups::run(p, cfg, g, team, work, rep, col0, width, W, rhs_bounds, col, origin, hints,
                         "joint")) {
#endif
#if RPCG_RHS_AVX2
    auto rhs_simd = rhs_avx2_plan<W>(p, cfg, g, work, rep, col0, width, rparts);
#endif
    if (p.weights != nullptr) weighted_rhs<W>(p, cfg, g, team, rhs_bounds, col, width, origin, vbar, corr, gv, x, stats);
    else team.run(rparts, [&](int b) {
        double* acc = x + static_cast<std::size_t>(b) * mw;
        std::fill(acc, acc + mw, 0.0);
        double st[kStats * W];
        for (int s = 0; s < kStats * W; ++s) st[s] = 0.0;
        // The level mean as hi + delta, so the deviations sum to zero at the
        // precision of the deviations, not of the mean (rhs_segment).
#if RPCG_RHS_AVX2
        if (!rhs_avx2_try_part<W>(rhs_simd, g, b, rhs_bounds[b], rhs_bounds[b + 1], col, width,
                                  origin, vbar, corr, acc, st, hints))
#endif
        rhs_part<W>(p, cfg, g, rhs_bounds[static_cast<std::size_t>(b)], rhs_bounds[static_cast<std::size_t>(b) + 1U], col, width,
                    origin, vbar, corr, acc, st, &hints);
        std::memcpy(stats + static_cast<std::size_t>(b) * kStats * W, st, sizeof(st));
    });
    {
        const int units = std::max(1, (m + kVectorUnit - 1) / kVectorUnit);
        team.run(units, [&](int unit) {
            const std::size_t i0 = static_cast<std::size_t>(unit) * kVectorUnit * W;
            const std::size_t i1 = std::min(mw, static_cast<std::size_t>(unit + 1) * kVectorUnit * W);
            for (std::size_t i = i0; i < i1; ++i) {
                double sum = 0.0;
                for (int b = 0; b < rparts; ++b) sum += x[static_cast<std::size_t>(b) * mw + i];
                gv[i] = sum;
            }
        });
    }
#if RPCG_RHS_AVX2
    if (p.weights == nullptr) rhs_avx2_finish<W>(rhs_simd, p, cfg, g, team, work, rep, rhs_bounds, col0, width, col, origin, hints, t0);
#endif
#if RPCG_RHS_GROUPS
    }
#endif
    Lane lane[W];
    int k = 0;
    bool iterating = false;
    bool halted = false;  // the pass ends here, and the next one starts from the residuals of its x
    std::chrono::steady_clock::time_point t_iterate{};
    // The reports of this group's columns, on every exit: a declined attempt
    // still shows how far each column got (iterations, tau, chat).
    auto report_lanes = [&]() {
        for (int w = 0; w < width; ++w) {
            const Lane& ln = lane[w];
            ColumnReport& out = rep.columns[static_cast<std::size_t>(col0 + w)];
            out.stop = ln.active ? Stop::None : ln.stop;
            out.iterations = ln.active ? k : ln.iterations;
            out.first_tau_pass = ln.first_tau_pass;
            work.lane_step[w] = ln.step;
            work.lane_stop[w] = out.stop;
            out.formed_checks = ln.formed_checks;
            const bool trivial = ln.stop == Stop::Zero || ln.stop == Stop::Span;
            out.tau = trivial ? 0.0 : ln.tau;
            out.chat = trivial ? 0.0 : ln.chat;
            const double s = trivial ? ln.wnorm : (ln.formed ? ln.s_formed : std::sqrt(std::max(0.0, ln.s2)));
            out.s_rel = ln.vnorm > 0.0 ? s / ln.vnorm : 0.0;
            rep.iterations = std::max(rep.iterations, out.iterations);
        }
    };
    auto finish = [&](Decline decline) {
        if (iterating) rep.iterate_seconds += seconds_since(t_iterate);
        report_lanes();
        return decline;
    };
    if (p.weights != nullptr) {
        const Decline scaled = weighted_scales<W>(p, cfg, g, work, rparts, col0, width, lane, &rep.decline_column);
        if (scaled != Decline::None) return finish(scaled);
    } else {
        long double tot[kStats * W];
        for (int s = 0; s < kStats * W; ++s) tot[s] = 0.0L;
        for (int b = 0; b < rparts; ++b)
            for (int s = 0; s < kStats * W; ++s)
                tot[s] += stats[static_cast<std::size_t>(b) * kStats * W + static_cast<std::size_t>(s)];
        // Denominator of the certificate (certify_absorption_result,
        // fe_absorption.cpp:24812-24858): sqrt(K n) times the column norm, the
        // centred one in the dominant-origin case of reghdfe-comparable.
        const long double op_norm = std::sqrt(static_cast<long double>(p.k) * static_cast<long double>(n));
        for (int w = 0; w < width; ++w) {
            Lane& ln = lane[w];
            ln.column = col0 + w;
            const long double raw = tot[0 * W + w];
            const long double sum = tot[2 * W + w];
            long double norm_sq = raw;
            if (cfg.dominant_origin && n > 0 && sum * (sum / n) > (1.0L - 1.0L / 1024.0L) * raw) {
                const long double s1 = tot[3 * W + w];
                const long double centered = tot[4 * W + w] - s1 * (s1 / n);
                if (centered > 0.0L && centered < raw / 1024.0L) norm_sq = centered;
            }
            ln.v2 = static_cast<double>(raw);
            ln.vnorm = std::sqrt(ln.v2);
            ln.w2 = static_cast<double>(tot[1 * W + w]);
            ln.wnorm = std::sqrt(ln.w2);
            ln.denom = static_cast<double>(op_norm * std::sqrt(norm_sq));
            // A non-finite input or sum is never read as a zero or a span.
            if (!finite(ln.v2) || !finite(ln.w2) || !finite(static_cast<double>(sum)) ||
                !finite(static_cast<double>(tot[4 * W + w]))) {
                rep.decline_column = ln.column;
                return finish(Decline::NonFinite);
            }
            if (!(raw > 0.0L)) {
                ln.stop = Stop::Zero;
            } else if (ln.wnorm <= cfg.btol * ln.vnorm) {
                ln.stop = Stop::Span;
            } else {
                ln.active = true;
            }
        }
    }
#if RPCG_REDUCED_ORIGIN
    if (work.origin_plan) {
        bool live[W];
        for (int w = 0; w < W; ++w) live[w] = lane[w].active;
        work.origin_plan->begin_group<W>(g, gv, col0, width, live);
    }
#endif
    rep.rhs_seconds += seconds_since(t0);

    // Lockstep PCG from x = 0: r = g, p = M+ r; the lanes never mix.
    t_iterate = std::chrono::steady_clock::now();
    iterating = true;
    bool live[W];
    for (int w = 0; w < W; ++w) live[w] = lane[w].active;
    std::fill(x, x + mw, 0.0);
    std::fill(q, q + mw, 0.0);
    double tot[8 * W];
    lane_sums<W, 2>(m, team, work, tot, [&](int i, double* acc) {
        const std::size_t base = static_cast<std::size_t>(i) * W;
        for (int w = 0; w < W; ++w) {
            const double rv = live[w] ? gv[base + w] : 0.0;
            r[base + w] = rv;
            pv[base + w] = minv[i] * rv;
            acc[0 * W + w] += minv[i] * rv * rv;
            acc[1 * W + w] += rv * rv;
        }
    });
    if (p.weights != nullptr) weighted_chat<W>(g, team, work, r, tot + W);
    for (int w = 0; w < width; ++w) {
        Lane& ln = lane[w];
        if (!ln.active) continue;
        ln.rho = tot[0 * W + w];
        ln.s2 = work.origin_energy(ln.w2, w);
        if (!finite(ln.rho) || !finite(tot[1 * W + w])) {
            rep.decline_column = ln.column;
            return finish(Decline::NonFinite);
        }
        ln.chat = std::sqrt(tot[1 * W + w]) / ln.denom;
    }
    factor_reach<W>(p, cfg, g, team, work, rep, lane, r, q, T);
    for (int w = 0; w < width; ++w) {
        Lane& ln = lane[w];
        if (!ln.active) continue;
        if (!(ln.rho > 0.0) || (p.pass > 0 && nothing_left(cfg, ln))) {
            // tau = 0: no preconditioned residual left (whatever remains lies
            // on null levels, which no x can change). The certificate judges.
            ln.tau = 0.0;
            ln.first_tau_pass = 0;
            if (cfg.chat_stop > 0.0) {
                // D10: r = g is formed exactly here, so chat needs no other
                // confirmation; above the target the column stays active and
                // the first step declines (Breakdown: nothing to reduce).
                if (ln.chat <= cfg.chat_stop) {
                    ln.stop = Stop::Chat;
                    ln.active = false;
                }
            } else {
                ln.stop = Stop::Test2;
                ln.active = false;
            }
        }
    }

    // Stop measures of one lane. The compatible-system exit is LSQR's test1
    // in the coordinates of the preconditioned reduced operator: PCG with
    // M = diag(S) is CG on B^'B^, B^ = (I - P1) D2 M^(-1/2), in y = M^(1/2) x;
    // for min ||w - B^ y|| the test reads ||w - B^ y|| <= btol ||w|| +
    // atol ||B^|| ||y||, with ||B^|| estimated by A^ and ||y|| = sqrt(x'Mx)
    // (MLSMR applies the same rule to its own operator, fe_absorption.cpp:
    // 22319-22324). ||w|| <= ||v||, so it is never looser than the original norm.
    const int max_iter = std::max(1, cfg.max_iter);
    auto evaluate = [&](Lane& ln, double rho, double rr, double xmx) {
        const double s = ln.formed ? ln.s_formed : (ln.s2 > 0.0 ? std::sqrt(ln.s2) : 0.0);
        const double a = std::sqrt(std::max(0.0, ln.a2));
        if (!(rho > 0.0)) ln.tau = 0.0;
        else ln.tau = (s > 0.0 && a > 0.0) ? std::sqrt(rho) / (a * s) : kInf;
        ln.chat = std::sqrt(std::max(0.0, rr)) / ln.denom;
        const bool test2 = ln.tau <= cfg.atol;
        const bool test1 = (ln.formed || ln.s2 > 0.0) &&
                           s <= cfg.btol * ln.wnorm + cfg.atol * a * std::sqrt(std::max(0.0, xmx));
        if (test2 && ln.first_tau_pass < 0) ln.first_tau_pass = k;
        const bool companion_ok = !cfg.companion || ln.chat <= cfg.trigger;
        if (cfg.chat_stop > 0.0) {
            // D10: the target replaces test 2; test 1 stays.
            if (cfg.moment_stop > 0.0) ln.moments = weighted_moments(cfg, ln, rho, s);
            const bool test_chat = ln.chat <= cfg.chat_stop && ln.moments <= 1.0;
            ln.stop = companion_ok ? (test_chat ? Stop::Chat : (test1 ? Stop::Test1 : Stop::None)) : Stop::None;
        } else {
            ln.stop = companion_ok ? (test2 ? Stop::Test2 : (test1 ? Stop::Test1 : Stop::None)) : Stop::None;
        }
        return ln.stop != Stop::None;
    };
    auto any_active = [&]() {
        for (int w = 0; w < W; ++w)
            if (lane[w].active) return true;
        return false;
    };
#ifdef XHDFE_TIER_FUSED_GRAM
    bool gram_direct = false;
#endif
#if RPCG_DIRECT_BAND
    if (cfg.direct_band && any_active()) {
        JointState<W> s{p, cfg, g, team, work, col0, width, rep, lane, k, max_iter, gv,
                        x, r, pv, q, T, vbar, corr, col, minv, diag, t_iterate, {}};
        const JointOutcome direct = joint_direct<W>(s);
        k = s.k;
        t_iterate = s.t_iterate;
        if (direct == JointOutcome::Failed) return finish(Decline::Joint);
#if RPCG_LINUX_CYCLIC
        // A group with no active lanes never reaches this point. Never
        // continue the ordinary recurrence in temporary worker coordinates.
        if (cfg.physical_blocks && direct != JointOutcome::Done) return finish(Decline::Joint);
#endif
#ifdef XHDFE_TIER_FUSED_GRAM
        gram_direct = direct == JointOutcome::Done && s.direct && cfg.ground_band && k == 1 &&
                       work.periodic_segments > 0 && rep.escalation.direct.ground_attempted &&
                       rep.escalation.direct.active_columns == col0 + width && rep.escalation.reopened == 0;
#endif
    }
#endif
    while (any_active()) {
        if (k >= max_iter) {
            for (int w = 0; w < W; ++w)
                if (lane[w].active) {
                    rep.decline_column = lane[w].column;
                    break;
                }
            return finish(Decline::Ceiling);
        }
        bool compressed = false;
#if RPCG_SHORT_INTERVALS
        if constexpr (W == 4) compressed = try_short_interval_search(cfg, g, team, pv, q, work, tot);
#endif
        if (!compressed) {
            apply_search_direction<W>(cfg, g, team, pv, q, T, work, rep);
            lane_sums<W, 1>(m, team, work, tot, [&](int i, double* acc) {
                const std::size_t base = static_cast<std::size_t>(i) * W;
                for (int w = 0; w < W; ++w) acc[w] += pv[base + w] * q[base + w];
            });
        }
        double alpha[W];
        double rho_old[W];
        for (int w = 0; w < W; ++w) {
            alpha[w] = 0.0;
            rho_old[w] = lane[w].rho;
            Lane& ln = lane[w];
            if (!ln.active) continue;
            // Curvature is checked before the division.
            const double sigma = cfg.test_zero_curvature_at == k + 1 ? 0.0 : tot[w];
            if (!finite(sigma)) {
                rep.decline_column = ln.column;
                return finish(Decline::NonFinite);
            }
            if (!(sigma > 0.0)) {
                if (!p.last_pass) {
                    halted = true;
                    break;
                }
                rep.decline_column = ln.column;
                return finish(Decline::Breakdown);
            }
            alpha[w] = ln.rho / sigma;
        }
        if (halted) break;
        lane_sums<W, 3>(m, team, work, tot, [&](int i, double* acc) {
            const std::size_t base = static_cast<std::size_t>(i) * W;
            for (int w = 0; w < W; ++w) {
                const double xv = x[base + w] + alpha[w] * pv[base + w];
                const double rv = r[base + w] - alpha[w] * q[base + w];
                x[base + w] = xv;
                r[base + w] = rv;
                acc[0 * W + w] += minv[i] * rv * rv;
                acc[1 * W + w] += rv * rv;
                const double physical = work.original_value(i, w, xv);
                acc[2 * W + w] += diag[i] * physical * physical;
            }
        });
        if (p.weights != nullptr) weighted_chat<W>(g, team, work, r, tot + W);
        ++k;
#if RPCG_DIRECT_BAND
        if (cfg.direct_band) ++rep.escalation.direct.jacobi_steps;
#endif
        bool candidate[W];
        bool enter_formed[W];
        bool any_candidate = false, any_enter = false;
        for (int w = 0; w < W; ++w) {
            candidate[w] = false;
            enter_formed[w] = false;
            Lane& ln = lane[w];
            if (!ln.active) continue;
            const double rho_new = tot[0 * W + w];
            // Trace of the CG Lanczos matrix T_k: 1/alpha_i + beta_(i-1)/alpha_(i-1).
            ln.a2 += 1.0 / alpha[w] + (k > 1 ? ln.beta / ln.alpha_prev : 0.0);
            if (cfg.weighted_passes > 1) weighted_step(ln, alpha[w], 2.0 * g.nb * k);
            if (!ln.formed) ln.s2 -= alpha[w] * rho_old[w];  // energy identity
            if (!finite(rho_new) || !finite(ln.s2) || !finite(ln.a2) || !finite(alpha[w])) {
                rep.decline_column = ln.column;
                return finish(Decline::NonFinite);
            }
            ln.beta = rho_new / rho_old[w];
            ln.alpha_prev = alpha[w];
            ln.rho = rho_new;
            if (!ln.formed && !(ln.s2 > cfg.floor_factor * kEps * ln.w2)) {
                enter_formed[w] = true;
                any_enter = true;
            }
            double rr = tot[1 * W + w];
            if (cfg.test_recurrence_chat_at == k) {
                const double forced = cfg.test_recurrence_chat_value * ln.denom;
                rr = forced * forced;
            }
            candidate[w] = evaluate(ln, rho_new, rr, tot[2 * W + w]);
            any_candidate = any_candidate || candidate[w];
        }
        const bool periodic = k % std::max(1, cfg.refresh_period) == 0;
        const bool refresh = any_candidate || periodic || any_enter;
        if (refresh) {
            // Residual replacement: r := g - S x. The search direction is kept
            // (no restart), so the recurrence and the Lanczos trace continue.
            apply_operator<W>(g, team, x, q, T, work);
            bool act[W];
            for (int w = 0; w < W; ++w) act[w] = lane[w].active;
            double fresh[5 * W];
            lane_sums<W, 5>(m, team, work, fresh, [&](int i, double* acc) {
                const std::size_t base = static_cast<std::size_t>(i) * W;
                for (int w = 0; w < W; ++w) {
                    if (!act[w]) continue;
                    const double rv = gv[base + w] - q[base + w];
                    r[base + w] = rv;
                    const double xv = x[base + w];
                    acc[0 * W + w] += minv[i] * rv * rv;
                    acc[1 * W + w] += rv * rv;
                    const double physical = work.original_value(i, w, xv);
                    acc[2 * W + w] += diag[i] * physical * physical;
                    acc[3 * W + w] += xv * gv[base + w];
                    acc[4 * W + w] += xv * rv;
                }
            });
            if (p.weights != nullptr) weighted_chat<W>(g, team, work, r, fresh + W);
            bool formed_mask[W];
            bool any_formed = false;
            for (int w = 0; w < W; ++w) {
                formed_mask[w] = false;
                Lane& ln = lane[w];
                if (!ln.active) continue;
                const double rho_new = fresh[0 * W + w];
                if (!finite(rho_new)) {
                    rep.decline_column = ln.column;
                    return finish(Decline::NonFinite);
                }
                if (cfg.weighted_passes > 1) ln.detached = rho_new > 4.0 * ln.rho;
                ln.beta = rho_new / rho_old[w];
                ln.rho = rho_new;
                if (!ln.formed) {
                    ln.s2 = work.origin_energy(ln.w2, w) - (fresh[3 * W + w] + fresh[4 * W + w]);
                    if (!(ln.s2 > cfg.floor_factor * kEps * ln.w2)) enter_formed[w] = true;
                }
                // Near the span of the effects both energy formulas cancel:
                // the exit is decided on the formed residual of the lane.
                if (ln.formed || enter_formed[w]) {
                    formed_mask[w] = true;
                    any_formed = true;
                }
            }
            if (any_formed) {
                double sq[W];
                formed_residual_sq<W>(p, g, team, work, work.original_vector<W>(g, x), vbar, corr, T, col, formed_mask, sq);
                for (int w = 0; w < W; ++w) {
                    if (!formed_mask[w]) continue;
                    Lane& ln = lane[w];
                    if (!finite(sq[w])) {
                        rep.decline_column = ln.column;
                        return finish(Decline::NonFinite);
                    }
                    if (!ln.formed && !(cfg.chat_stop > 0.0)) {
                        // A new measure of tau: the progress window starts
                        // again (with D10 the window reads chat, whose scale
                        // does not change here).
                        ln.best = kInf;
                        ln.have_prev = false;
                    }
                    ln.formed = true;
                    ln.s_formed = std::sqrt(std::max(0.0, sq[w]));
                    ++ln.formed_checks;
                }
            }
            for (int w = 0; w < W; ++w) {
                Lane& ln = lane[w];
                if (!ln.active) continue;
                candidate[w] = evaluate(ln, ln.rho, fresh[1 * W + w], fresh[2 * W + w]);
            }
        }
        for (int w = 0; w < W; ++w) {
            Lane& ln = lane[w];
            if (!ln.active) continue;
            if (cfg.on_iteration != nullptr)
                cfg.on_iteration(cfg.iteration_context, ln.column, k, ln.tau, ln.chat);
            if (candidate[w] && refresh) {
                ln.active = false;
                ln.iterations = k;
                continue;
            }
            ln.stop = Stop::None;
            if (cfg.weighted_passes > 1 && pass_is_over(ln)) {
                ln.active = false;
                ln.iterations = k;
                continue;
            }
            // Progress: distance to the stop (1 = passes); stall and projection
            // are read at the periodic replacements only.
            const double measure = cfg.chat_stop > 0.0 ? std::max(ln.chat / cfg.chat_stop, ln.moments)
                                   : cfg.companion       ? std::max(ln.tau / cfg.atol, ln.chat / cfg.trigger)
                                                         : ln.tau / cfg.atol;
            if (measure < ln.best) ln.best = measure;
            const int window = std::max(1, cfg.stall_window);
            if (periodic && k % window == 0) {
                if (ln.have_prev) {
                    if (!(ln.best <= 0.5 * ln.best_prev)) {
                        if (!p.last_pass) {
                            halted = true;
                            break;
                        }
                        rep.decline_column = ln.column;
                        return finish(Decline::Stall);
                    }
                    const double rate = std::pow(ln.best / ln.best_prev, 1.0 / window);
                    if (ln.best > 1.0 && rate > 0.0 && rate < 1.0) {
                        const double projected = k + std::log(1.0 / ln.best) / std::log(rate);
                        if (projected > max_iter) {
                            if (!p.last_pass) {
                                halted = true;
                                break;
                            }
                            rep.decline_column = ln.column;
                            return finish(Decline::Projected);
                        }
                    }
                }
                ln.best_prev = ln.best;
                ln.have_prev = true;
            }
        }
        if (halted) break;
        // S1: the iteration's decisions are taken; at 3, 6, 7 and 12 one out-of-line call (never
        // with the escalation unset, the default).
        if (cfg.escalation != nullptr && joint_slot(k) >= 0) {
            int k_joint = k;
            std::chrono::steady_clock::time_point t_joint = t_iterate;
            const JointOutcome joint = joint_step<W>(p, cfg, g, team, work, col0, width, rep, lane, k, max_iter, gv, x,
                                                     r, pv, q, T, vbar, corr, col, minv, diag, t_iterate, refresh,
                                                     &k_joint, &t_joint);
            k = k_joint;
            t_iterate = t_joint;
            if (joint == JointOutcome::Failed) return finish(Decline::Joint);
            if (joint == JointOutcome::Done) break;
        }
        bool still[W];
        for (int w = 0; w < W; ++w) still[w] = lane[w].active;
        lane_sums<W, 1>(m, team, work, tot, [&](int i, double* acc) {
            static_cast<void>(acc);
            const std::size_t base = static_cast<std::size_t>(i) * W;
            for (int w = 0; w < W; ++w)
                pv[base + w] = still[w] ? minv[i] * r[base + w] + lane[w].beta * pv[base + w] : 0.0;
        });
        if (cfg.force_decline_iterate) return finish(Decline::Forced);
    }
    for (int w = 0; w < W && halted; ++w)
        if (lane[w].active) {
            lane[w].active = false;
            lane[w].iterations = k;
        }
    if (cfg.weighted_passes > 1) weighted_reach<W>(p, g, team, work, x);
    rep.iterate_seconds += seconds_since(t_iterate);
    iterating = false;

#if RPCG_REDUCED_ORIGIN
    if (work.origin_plan) work.origin_plan->restore<W>(x, col0);
#endif

#if RPCG_PAIRED_TILES
    if constexpr (W == 8) {
        const auto options = paired_tile_options(cfg);
        if (col0 == 0) {
            const char* refused = defer_paired_tiles<W>(p, cfg, g, team, work, rep, gram_direct, width, x, options);
            if (!refused) {
                report_lanes();
                return Decline::None;
            }
            paired_refusal(work.paired, options, refused, rep.escalation.direct.gram_room);
        } else if (work.paired.ready) {
            const auto result = emit_paired_tiles<W>(p, cfg, g, team, work, rep, gram_direct, col0, width, x, vbar, corr, T, options);
            if (!result.refused) {
                work.paired.clear();
                if (result.decline != Decline::None) return finish(result.decline);
                report_lanes();
                return Decline::None;
            }
            paired_refusal(work.paired, options, result.refused, rep.escalation.direct.gram_room);
            const Decline first = emit_joint_group<W>(p, cfg, g, team, work, 0, 6, rep, true,
                work.paired.x.data(), work.paired.vbar.data(), work.paired.corr.data(), T);
            work.paired.clear();
            if (first != Decline::None) return finish(first);
        }
    }
    const Decline emitted = emit_joint_group<W>(p, cfg, g, team, work, col0, width, rep, gram_direct, x, vbar, corr, T);
    if (emitted != Decline::None) return finish(emitted);
#else
    // a1 = mean over each level of e of (v - D2 x) = hi + (delta - mean(D2 x)),
    // on every segment; hi stays in vbar, the small part replaces delta.
    t0 = std::chrono::steady_clock::now();
#if RPCG_PERIODIC_RESIDUAL
    using namespace hdfe::detail;
    TierGram* gram = cfg.fused_gram;
    const bool residual_scope = gram && gram_direct && !cfg.on_iteration && work.periodic_degree > 0 &&
        periodic_verification_allowed(cfg, true, rep.escalation.direct, work.periodic_segments, g.L_op);
    const std::size_t arena_prefix = 4U * static_cast<std::size_t>(m) * W;
    const auto layout = residual_scope && arena_prefix <= work.arena.size()
        ? periodic_residual_layout<W>(p, g, work.periodic_segments, work.arena.size() - arena_prefix)
        : PeriodicResidualLayout{};
    const bool gram_checked = layout.period != 0;
    const bool gram_ready = gram_checked && gram->begin_group(col0, width, n, p.cols, p.residuals,
                                                               gram_direct, rep.escalation.direct.gram_room);
    const unsigned residual_controls = periodic_residual_fp();
    const bool use_periodic_residual = gram_ready && prepare_periodic_residual<W>(g, team, layout, x, T, residual_controls);
    const char* residual_switch = std::getenv("XHDFE_PERIODIC_RESIDUAL_AUDIT");
    const bool residual_audit = residual_switch && std::strcmp(residual_switch, "1") == 0;
    const double residual_prepare_seconds = seconds_since(t0);
    std::atomic<long long> correction_words{0}, correction_mismatches{0}, residual_words{0}, residual_mismatches{0};
    std::atomic<int> residual_fp_fallback{0};
#if RPCG_PERIODIC_AVX2
    const auto avx_dispatch = use_periodic_residual ? periodic_avx2_dispatch() : PeriodicAvx2Dispatch{};
    const char* avx_switch = std::getenv("XHDFE_PERIODIC_AVX2_AUDIT");
    const bool avx_audit = avx_switch && std::strcmp(avx_switch, "1") == 0;
    const bool avx_trace = avx_audit || cfg.profile_products;
    std::atomic<long long> avx_blocks{0}, avx_tiles{0}, avx_rows{0}, avx_vectors{0};
    std::atomic<long long> avx_row_words{0}, avx_row_mismatches{0}, avx_gram_words{0}, avx_gram_mismatches{0};
#endif
#endif
    const int all_parts = static_cast<int>(g.all_bounds.size()) - 1;
    if (p.weights != nullptr) weighted_recover<W>(g, team, x, corr, corr);
    else team.run(all_parts, [&](int b) {
#if RPCG_PERIODIC_RESIDUAL
        if (use_periodic_residual) {
            if (periodic_residual_fp() == residual_controls) {
                const auto check = periodic_recover_part<W>(g, layout, g.all_bounds[b], g.all_bounds[b + 1],
                                                            x, T, corr, residual_audit);
                if (residual_audit) {
                    correction_words.fetch_add(check.words, std::memory_order_relaxed);
                    correction_mismatches.fetch_add(check.mismatches, std::memory_order_relaxed);
                }
                return;
            }
            residual_fp_fallback.fetch_add(1, std::memory_order_relaxed);
        }
#endif
        for (int l = g.all_bounds[static_cast<std::size_t>(b)]; l < g.all_bounds[static_cast<std::size_t>(b) + 1U]; ++l) {
            if (rows_of(g, l) == 0) continue;
            double t[W];
            for (int w = 0; w < W; ++w) t[w] = 0.0;
            for (int c = g.cell_ptr[l]; c < g.cell_ptr[l + 1]; ++c) {
                double u[W];
                gather_cell<W>(g, x, c, u);
                const double mc = g.mult != nullptr ? static_cast<double>(g.mult[c]) : 1.0;
                for (int w = 0; w < W; ++w) t[w] += mc * u[w];
            }
            const double inv = g.seg_inv[static_cast<std::size_t>(l)];
            double* small = corr + static_cast<std::size_t>(l) * W;
            for (int w = 0; w < W; ++w) small[w] -= t[w] * inv;
        }
    });
    rep.recover_seconds += seconds_since(t0);

    // Residuals in row order: (v - hi) - ((delta - mean(D2 x)) + D2 x).
    t0 = std::chrono::steady_clock::now();
    const int parts = std::max(1, std::min(static_cast<int>(g.row_bounds.size()) - 1, n));
    const AheadHints rows_ahead = row_hints(p, g, work.prefetch_cells, static_cast<std::size_t>(W));
#ifdef XHDFE_TIER_FUSED_GRAM
#if !RPCG_PERIODIC_RESIDUAL
    using namespace hdfe::detail;
    TierGram* gram = cfg.fused_gram;
#endif
    if (
#if RPCG_PERIODIC_RESIDUAL
        gram_checked ? gram_ready :
#endif
        gram && gram->begin_group(col0, width, n, p.cols, p.residuals, gram_direct,
                                  rep.escalation.direct.gram_room)) {
        team.run(kTierGramChunks, [&](int b) {
            auto& out = (*gram->parts)[b];
            const int begin = deterministic_parallel_chunk_begin(n, b, kTierGramChunks);
            const int end = deterministic_parallel_chunk_end(n, b, kTierGramChunks);
#if RPCG_PERIODIC_RESIDUAL
            const bool reuse = use_periodic_residual && periodic_residual_fp() == residual_controls;
            if (use_periodic_residual && !reuse) residual_fp_fallback.fetch_add(1, std::memory_order_relaxed);
            PeriodicResidualWords check;
#endif
#if RPCG_PERIODIC_AVX2
            const bool avx = avx_dispatch.enabled(use_periodic_residual, reuse, W, col0, width);
            long long vector_count = 0, tile_count = 0, row_count = 0;
            PeriodicResidualWords avx_check;
            TierGramChunk gram_reference;
            if (avx && avx_audit) gram_reference = out;
#endif
            for (int i = begin; i < end;) {
                const int tail = i + std::min(kTierGramTile, end - i);
#if RPCG_PERIODIC_RESIDUAL
                if (reuse) {
#if RPCG_PERIODIC_AVX2
                    if constexpr (W == 8) {
                        if (avx) {
                            const int vectors = width == 6
                                ? periodic_residual_rows_avx2<6>(layout, i, tail, T, vbar, corr, col, res)
                                : periodic_residual_rows_avx2<5>(layout, i, tail, T, vbar, corr, col, res);
                            if (avx_trace) {
                                vector_count += vectors;
                                ++tile_count;
                                row_count += tail - i;
                            }
                            if (avx_audit) {
                                const auto tile = audit_avx2_periodic_rows<W>(layout, i, tail, T, vbar, corr, col, res, width);
                                avx_check.words += tile.words;
                                avx_check.mismatches += tile.mismatches;
                            }
                        } else
                            periodic_residual_rows<W>(layout, i, tail, T, vbar, corr, col, res, width);
                    } else
#endif
                    periodic_residual_rows<W>(layout, i, tail, T, vbar, corr, col, res, width);
                    if (residual_audit) {
                        const auto tile = audit_periodic_residual_rows<W>(p, g, i, tail, x, vbar, corr, col, res, width);
                        check.words += tile.words;
                        check.mismatches += tile.mismatches;
                    }
                } else
#endif
                residual_rows<W>(p, g, i, tail, x, vbar, corr, col, res, width, nullptr, nullptr, &rows_ahead);
#if RPCG_PERIODIC_AVX2
                if (avx) {
                    if (col0 == 0) {
                        accumulate_avx2_gram<0>(i, tail, p.residuals, out);
                        if (avx_audit) accumulate_tier_gram<0, kTierGramFirstGroup - 1>(i, tail, p.residuals, gram_reference);
                    } else {
                        accumulate_avx2_gram<5>(i, tail, p.residuals, out);
                        if (avx_audit) accumulate_tier_gram<kTierGramFirstGroup - 1, kTierGramSlopes>(i, tail, p.residuals, gram_reference);
                    }
                } else
#endif
                {
                if (col0 == 0)
                    accumulate_tier_gram<0, kTierGramFirstGroup - 1>(i, tail, p.residuals, out);
                else
                    accumulate_tier_gram<kTierGramFirstGroup - 1, kTierGramSlopes>(i, tail, p.residuals, out);
                }
                i = tail;
            }
#if RPCG_PERIODIC_AVX2
            if (avx && avx_trace) {
                avx_blocks.fetch_add(1, std::memory_order_relaxed);
                avx_tiles.fetch_add(tile_count, std::memory_order_relaxed);
                avx_rows.fetch_add(row_count, std::memory_order_relaxed);
                avx_vectors.fetch_add(vector_count, std::memory_order_relaxed);
                if (avx_audit) {
                    const auto gram_check = audit_avx2_gram(col0 == 0 ? 0 : 5, out, gram_reference);
                    avx_row_words.fetch_add(avx_check.words, std::memory_order_relaxed);
                    avx_row_mismatches.fetch_add(avx_check.mismatches, std::memory_order_relaxed);
                    avx_gram_words.fetch_add(gram_check.words, std::memory_order_relaxed);
                    avx_gram_mismatches.fetch_add(gram_check.mismatches, std::memory_order_relaxed);
                }
            }
#endif
#if RPCG_PERIODIC_RESIDUAL
            if (residual_audit && reuse) {
                residual_words.fetch_add(check.words, std::memory_order_relaxed);
                residual_mismatches.fetch_add(check.mismatches, std::memory_order_relaxed);
            }
#endif
        });
        gram->finish_group();
    } else
#endif
    team.run(parts, [&](int b) {
        const int i0 = static_cast<int>(part_begin(n, b, parts));
        const int i1 = static_cast<int>(part_begin(n, b + 1, parts));
        residual_part<W>(p, cfg, g, i0, i1, x, vbar, corr, col, res, width, &rows_ahead);
    });
    rep.residual_seconds += seconds_since(t0);
#if RPCG_PERIODIC_AVX2
    if (avx_trace) {
        const long long rows = avx_rows.load(), vectors = avx_vectors.load(), tails = rows - 4 * vectors;
        const int valid = col0 == 0 ? 20 : 45, padding = col0 == 0 ? 8 : 7;
        const char* reason = avx_blocks.load() ? "none" : !use_periodic_residual ? "scope" :
            avx_dispatch.disabled ? "disabled" : !avx_dispatch.supported ? "cpu_or_os" : "shape_or_fp";
        std::cerr << "cpu_profile label=periodic_avx2 used=" << (avx_blocks.load() > 0) << " reason=" << reason
                  << " supported=" << avx_dispatch.supported << " disabled=" << avx_dispatch.disabled
                  << " group=" << col0 << " width=" << width << " blocks=" << avx_blocks.load()
                  << " tiles=" << avx_tiles.load() << " rows=" << rows << " residual_vectors=" << vectors
                  << " tail_rows=" << tails << " vector_values=" << 4 * vectors * width << " tail_values=" << tails * width
                  << " gram_valid_products=" << rows * valid << " gram_padding_lanes=" << rows * padding
                  << " gram_product_vectors=" << rows * ((valid + padding) / 4)
                  << " gram_vector_sums=" << rows * 4 << " gram_scalar_sums=" << rows
                  << " row_words=" << avx_row_words.load() << " row_mismatches=" << avx_row_mismatches.load()
                  << " gram_words=" << avx_gram_words.load() << " gram_mismatches=" << avx_gram_mismatches.load() << '\n';
    }
    if (avx_audit && (avx_row_mismatches.load() || avx_gram_mismatches.load())) {
        gram->discard();
        return finish(Decline::Forced);
    }
#endif
#if RPCG_PERIODIC_RESIDUAL
    if (cfg.profile_products || residual_audit) {
        const char* reason = use_periodic_residual ? "none" : !residual_scope ? "scope" :
            !layout.period ? "shape_or_scratch" : !gram_ready ? "gram" : "fp_controls";
        std::cerr << "cpu_profile label=periodic_residual used=" << use_periodic_residual << " reason=" << reason
                  << " group=" << col0 << " width=" << width << " lanes=" << W << " rows=" << n
                  << " period=" << layout.period << " span=" << layout.span << " cached_words=" << layout.words
                  << " scratch_alias=" << (use_periodic_residual && T == work.arena.data() + arena_prefix)
                  << " prepare_seconds=" << residual_prepare_seconds << " fp_fallback=" << residual_fp_fallback.load()
                  << " correction_words=" << correction_words.load() << " correction_mismatches=" << correction_mismatches.load()
                  << " residual_words=" << residual_words.load() << " residual_mismatches=" << residual_mismatches.load() << '\n';
    }
    if (residual_audit && use_periodic_residual &&
        (correction_mismatches.load() || residual_mismatches.load() || residual_fp_fallback.load())) {
        gram->discard();
        return finish(Decline::Forced);
    }
#endif

    store_effects<W>(p, g, team, x, vbar, corr, col0, width);
#endif
    report_lanes();
    return Decline::None;
}

}  // namespace internal
}  // namespace reduced_pcg
}  // namespace hdfe

#endif  // HDFE_REDUCED_SCHUR_JOINT_HPP
