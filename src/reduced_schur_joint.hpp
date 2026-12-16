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

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <vector>

namespace hdfe {
namespace reduced_pcg {
namespace internal {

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
constexpr unsigned long long kJointMaxSegWork = 400000000ULL;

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
    const double cap = static_cast<double>(std::max(0, s.max_iter - k));
    double remaining = 0.0, worst = 0.0;
    bool any = false, all_fast = true;
    for (int w = 0; w < s.width; ++w) {
        if (!s.lane[w].active) continue;
        any = true;
        const double mk = mu[at][w];
        const double mf = mu[from][w];
        double rate = 1.0, rw = cap;  // missing, null or non-finite history: censored at the ceiling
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
    // P2a's units for W lanes: one Jacobi iteration, W (2 nb C_op + 10 m).
    const long double it = static_cast<long double>(W) *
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
            jc = joint_counts(s.g, s.team, kJointMaxSegWork);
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
    if (er.seg_over || er.seg_work > kJointMaxSegWork) {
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
    request.lanes = W;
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
        if (!(rho > 0.0)) ln.tau = 0.0;
        else ln.tau = (sv > 0.0 && a > 0.0) ? std::sqrt(rho) / (a * sv) : kInf;
        ln.chat = std::sqrt(std::max(0.0, rr)) / ln.denom;
        if (ln.tau <= cfg.atol && ln.first_tau_pass < 0) ln.first_tau_pass = k;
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
        apply_operator<W>(g, team, x, q, T, work);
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
                acc[2 * W + w] += diag[i] * xv * xv;
                acc[3 * W + w] += xv * gv[base + w];
                acc[4 * W + w] += xv * rv;
            }
        });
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
                ln.s2 = ln.w2 - (fresh[3 * W + w] + fresh[4 * W + w]);
                if (!(ln.s2 > cfg.floor_factor * kEps * ln.w2)) enter = true;
            }
            if (ln.formed || enter) {
                formed_mask[w] = true;
                any_formed = true;
            }
        }
        if (any_formed) {
            double sq[W];
            formed_residual_sq<W>(p, g, team, work, x, s.vbar, s.corr, T, s.col, formed_mask, sq);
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
    auto precondition = [&]() {
        bool lanes[W];
        for (int w = 0; w < W; ++w) lanes[w] = lane[w].active;
        rep.iterate_seconds += seconds_since(s.t_iterate);
        const auto t_apply = std::chrono::steady_clock::now();
        escalation->apply(r, q, W, lanes, op);
        er.precondition_seconds += seconds_since(t_apply);
        ++er.applications;
        s.t_iterate = std::chrono::steady_clock::now();
        double sums[W];
        lane_sums<W, 1>(m, team, work, sums, [&](int i, double* acc) {
            const std::size_t base = static_cast<std::size_t>(i) * W;
            for (int w = 0; w < W; ++w) acc[w] += r[base + w] * q[base + w];
        });
        for (int w = 0; w < W; ++w) rz[w] = sums[w];
    };
    // The verdict of the candidates (Chat confirmed on the replaced residual), z in q: a candidate
    // leaves only if sqrt(max(r'z, 0)) + t <= theta s and |z'S z| <= (theta s)^2, with S z by the
    // tier's own operator. theta = 0 reads no verdict. A non-finite value never passes.
    bool pass[W];
    auto verdict = [&](const bool* candidate, bool at_restart, bool was_replaced) {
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
            apply_operator<W>(g, team, q, qz, T, work);
            ++er.verdict_passes;
            double sums[2 * W];
            verdict_sums<W>(m, team, work, r, q, qz, diag, minv, delta, sums);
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
    verdict(confirmed, true, true);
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
        if (!finite(rz[w]) || !(rz[w] > 0.0)) {
            publish();
            return fail("restart_rho", ln.column);
        }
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
        if (!escalation->debit_step()) {
            publish();
            return fail("budget", first);
        }
        if (k >= s.max_iter) {
            publish();
            return fail("ceiling", first);
        }
        if (s.search_product.apply != nullptr)
            s.search_product.apply(s.search_product.context, pv, q, k + 1);
        else
            apply_operator<W>(g, team, pv, q, T, work);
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
            if (!(sigma > 0.0)) {
                publish();
                return fail("breakdown", ln.column);
            }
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
                acc[2 * W + w] += diag[i] * xv * xv;
            }
        });
        ++k;
        ++er.steps;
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
        verdict(candidate, false, refresh);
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
            if (!finite(rz[w]) || !(rz[w] > 0.0)) {
                publish();
                return fail("breakdown", ln.column);
            }
            beta_m[w] = rz[w] / esc[w].rho_m;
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

// S1: what joint_step hands back to run_group.
enum class JointOutcome : int {
    Jacobi = 0,  // the recurrence goes on with Jacobi: nothing it reads was changed
    Done,        // every lane of the group has left with the joint factor: recovery and residuals follow
    Failed,      // the continuation failed: the attempt declines (Decline::Joint)
};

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
    team.run(rparts, [&](int b) {
        double* acc = x + static_cast<std::size_t>(b) * mw;
        std::fill(acc, acc + mw, 0.0);
        double st[kStats * W];
        for (int s = 0; s < kStats * W; ++s) st[s] = 0.0;
        // The level mean as hi + delta, so the deviations sum to zero at the
        // precision of the deviations, not of the mean (rhs_segment).
        for (int l = rhs_bounds[static_cast<std::size_t>(b)]; l < rhs_bounds[static_cast<std::size_t>(b) + 1U]; ++l)
            rhs_segment<W>(p, g, l, col, width, origin, vbar + static_cast<std::size_t>(l) * W,
                           corr + static_cast<std::size_t>(l) * W, acc, st, &hints);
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
    Lane lane[W];
    int k = 0;
    bool iterating = false;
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
    {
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
    for (int w = 0; w < width; ++w) {
        Lane& ln = lane[w];
        if (!ln.active) continue;
        ln.rho = tot[0 * W + w];
        ln.s2 = ln.w2;
        if (!finite(ln.rho) || !finite(tot[1 * W + w])) {
            rep.decline_column = ln.column;
            return finish(Decline::NonFinite);
        }
        ln.chat = std::sqrt(tot[1 * W + w]) / ln.denom;
        if (!(ln.rho > 0.0)) {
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
            const bool test_chat = ln.chat <= cfg.chat_stop;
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
    while (any_active()) {
        if (k >= max_iter) {
            for (int w = 0; w < W; ++w)
                if (lane[w].active) {
                    rep.decline_column = lane[w].column;
                    break;
                }
            return finish(Decline::Ceiling);
        }
        apply_search_direction<W>(cfg, g, team, pv, q, T, work, rep);
        lane_sums<W, 1>(m, team, work, tot, [&](int i, double* acc) {
            const std::size_t base = static_cast<std::size_t>(i) * W;
            for (int w = 0; w < W; ++w) acc[w] += pv[base + w] * q[base + w];
        });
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
                rep.decline_column = ln.column;
                return finish(Decline::Breakdown);
            }
            alpha[w] = ln.rho / sigma;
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
                acc[2 * W + w] += diag[i] * xv * xv;
            }
        });
        ++k;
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
                    acc[2 * W + w] += diag[i] * xv * xv;
                    acc[3 * W + w] += xv * gv[base + w];
                    acc[4 * W + w] += xv * rv;
                }
            });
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
                ln.beta = rho_new / rho_old[w];
                ln.rho = rho_new;
                if (!ln.formed) {
                    ln.s2 = ln.w2 - (fresh[3 * W + w] + fresh[4 * W + w]);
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
                formed_residual_sq<W>(p, g, team, work, x, vbar, corr, T, col, formed_mask, sq);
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
            // Progress: distance to the stop (1 = passes); stall and projection
            // are read at the periodic replacements only.
            const double measure = cfg.chat_stop > 0.0 ? ln.chat / cfg.chat_stop
                                   : cfg.companion       ? std::max(ln.tau / cfg.atol, ln.chat / cfg.trigger)
                                                         : ln.tau / cfg.atol;
            if (measure < ln.best) ln.best = measure;
            const int window = std::max(1, cfg.stall_window);
            if (periodic && k % window == 0) {
                if (ln.have_prev) {
                    if (!(ln.best <= 0.5 * ln.best_prev)) {
                        rep.decline_column = ln.column;
                        return finish(Decline::Stall);
                    }
                    const double rate = std::pow(ln.best / ln.best_prev, 1.0 / window);
                    if (ln.best > 1.0 && rate > 0.0 && rate < 1.0) {
                        const double projected = k + std::log(1.0 / ln.best) / std::log(rate);
                        if (projected > max_iter) {
                            rep.decline_column = ln.column;
                            return finish(Decline::Projected);
                        }
                    }
                }
                ln.best_prev = ln.best;
                ln.have_prev = true;
            }
        }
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
    rep.iterate_seconds += seconds_since(t_iterate);
    iterating = false;

    // a1 = mean over each level of e of (v - D2 x) = hi + (delta - mean(D2 x)),
    // on every segment; hi stays in vbar, the small part replaces delta.
    t0 = std::chrono::steady_clock::now();
    const int all_parts = static_cast<int>(g.all_bounds.size()) - 1;
    team.run(all_parts, [&](int b) {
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
    team.run(parts, [&](int b) {
        const int i0 = static_cast<int>(part_begin(n, b, parts));
        const int i1 = static_cast<int>(part_begin(n, b + 1, parts));
        residual_rows<W>(p, g, i0, i1, x, vbar, corr, col, res, width, nullptr, nullptr, &rows_ahead);
    });
    rep.residual_seconds += seconds_since(t0);

    report_lanes();
    return Decline::None;
}

}  // namespace internal
}  // namespace reduced_pcg
}  // namespace hdfe

#endif  // HDFE_REDUCED_SCHUR_JOINT_HPP
