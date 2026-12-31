// S1 (perf/joint-factor-20261130; Verifications/fator_conjunto_20261130/ENCOMENDA_S1_v1.md): the joint
// factor asked for by the probe of the CPU recurrence (rp::solve with Config::escalation), on the synthetic
// systems of P2a (tests/reduced_pcg_escalation_designs.hpp, copied from the authenticated P2a worktree).
//   1. Whatever the probe decides, a group with no hand-off has the bits of the recurrence without S1.
//   2. The probe forced at 6 (Config::test_joint_force): accepted, every column with an exit, and the residuals of
//      every ordinary column within 1e-9 |u*| + 1e3 eps |v| of the exact least squares u* (dense, in long double;
//      these systems are small): the energy verdict bounds the error by theta s, theta = 1e-10, s ~ |u|; the second
//      term is the rounding of forming v - fitted. The column that stops early (|w| ~ 1e-10 |v|, below what any
//      double oracle resolves) is checked for its exit and its reopening only. The run without S1 is reported,
//      not judged: its accuracy is the D10 contract's, relative to |v|, judged by the adapter's certificate.
//   3. A column that stops early by Chat reopens at the hand-off and leaves by its verdict.
//   4. Forced failures: at every build step the recurrence goes on with Jacobi (the bits of 1); right after
//      the restart's application the attempt declines with Decline::Joint.
//   5. Two groups (11 columns): one build, one reuse, every column accepted.
//   6. The same bits at 1, 2, 8, 16, 24 and 48 threads, forced; and the probe's natural decision at every team size.
//   7. joint_counts: the exact sums against a brute force, and the early stop's decision at every team size.
//   11. Config::joint_null: columns whose effects dwarf what is left of them. The rounding of the replaced residual
//       along the exact null directions of the reduced system, amplified by 1 / delta, refuses the verdict of a
//       column already solved (off: Decline::Joint); on, the same limits are read without those directions and every
//       column is accepted, within the bound of its exit, with the same bits at every team size. NullDirections
//       itself: one class per connected set of levels of each remaining effect, r0 without a component along any.

//   12. The recurrence of the CUDA tier with the factor (reduced_schur_pcg_cuda_controller.hpp), its products made by
//       the host, on the same systems of two, three and four effects and from two to ten columns: the probe decides
//       as in the CPU's, and the forced factor ends within the bounds of 2, at every width.
//   13. The attempt that follows a stall, with two groups of columns: where it ends, and where it must not.

#include "reduced_pcg_escalation_designs.hpp"
#include "reduced_schur_escalation.hpp"
#include "reduced_schur_joint.hpp"
#include "reduced_schur_pcg.hpp"
#include "reduced_schur_pcg_cuda_controller.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace {

namespace rp = hdfe::reduced_pcg;
namespace re = hdfe::reduced_pcg::escalation;
using namespace escalation_designs;

int g_checks = 0, g_failures = 0;
#define CHECK(cond, ...)                             \
    do {                                             \
        ++g_checks;                                  \
        if (!(cond)) {                               \
            ++g_failures;                            \
            std::printf("FAIL line %d: ", __LINE__); \
            std::printf(__VA_ARGS__);                \
            std::printf("\n");                       \
        }                                            \
    } while (0)

bool same_bits(const std::vector<std::vector<double>>& a, const std::vector<std::vector<double>>& b) {
    if (a.size() != b.size()) return false;
    for (std::size_t c = 0; c < a.size(); ++c)
        if (a[c].size() != b[c].size() || std::memcmp(a[c].data(), b[c].data(), a[c].size() * sizeof(double)) != 0)
            return false;
    return true;
}

// y from the effects plus noise, regressors correlated with the second effect; optionally a column of the
// eliminated effect plus 1e-10 noise (its chat starts about one decade above the target: it stops by Chat within
// a few iterations, before the probe at 6, so that the hand-off reopens it).
std::vector<std::vector<double>> columns_of(const Design& d, unsigned seed, int regressors, bool early) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> nd(0.0, 1.0);
    const int k = static_cast<int>(d.codes.size());
    std::vector<std::vector<double>> fx(static_cast<std::size_t>(k));
    for (int b = 0; b < k; ++b) {
        fx[static_cast<std::size_t>(b)].resize(static_cast<std::size_t>(d.levels[static_cast<std::size_t>(b)]));
        for (double& v : fx[static_cast<std::size_t>(b)]) v = nd(rng);
    }
    std::vector<std::vector<double>> cols;
    std::vector<double> y(static_cast<std::size_t>(d.n));
    for (int i = 0; i < d.n; ++i) {
        double v = 0.3 * nd(rng);
        for (int b = 0; b < k; ++b)
            v += fx[static_cast<std::size_t>(b)][static_cast<std::size_t>(d.codes[static_cast<std::size_t>(b)][static_cast<std::size_t>(i)])];
        y[static_cast<std::size_t>(i)] = v;
    }
    cols.push_back(y);
    for (int x = 0; x < regressors; ++x) {
        std::vector<double> c(static_cast<std::size_t>(d.n));
        for (int i = 0; i < d.n; ++i)
            c[static_cast<std::size_t>(i)] = nd(rng) + 0.5 * fx[1][static_cast<std::size_t>(d.codes[1][static_cast<std::size_t>(i)])];
        cols.push_back(c);
    }
    if (early) {
        std::vector<double> c(static_cast<std::size_t>(d.n));
        for (int i = 0; i < d.n; ++i)
            c[static_cast<std::size_t>(i)] = fx[0][static_cast<std::size_t>(d.codes[0][static_cast<std::size_t>(i)])] + 1e-10 * nd(rng);
        cols.push_back(c);
    }
    return cols;
}

// A fast panel with a slow tail: `tail` more firms in a chain after the last one, each linked to the next by one
// worker with two rows (years 0 and 1). Early iterations follow the panel; the chain's slow modes come later.
Design panel_with_tail(unsigned seed, int workers, int firms, double mobility, int tail) {
    Design d = panel(seed, workers, firms, mobility, 0);
    d.name = "panel_tail";
    int w = d.levels[0];
    for (int i = 0; i < tail; ++i) {
        const int a = i == 0 ? firms - 1 : firms + i - 1;
        const int b = firms + i;
        for (int r = 0; r < 2; ++r) {
            d.codes[0].push_back(w);
            d.codes[1].push_back(r == 0 ? a : b);
            d.codes[2].push_back(r);
        }
        ++w;
    }
    d.levels = {w, firms + tail, 14};
    return finish(d);
}

// A fast panel and, beside it, a chain of `tail` + 1 more firms, each linked to the next by one worker with two rows, in two
// years of its own. Nothing connects the two: a column that is zero on the chain never meets its slow modes.
Design panel_beside_chain(unsigned seed, int workers, int firms, double mobility, int tail) {
    Design d = panel(seed, workers, firms, mobility, 0);
    d.name = "panel_beside_chain";
    int w = d.levels[0];
    for (int i = 0; i < tail; ++i, ++w)
        for (int r = 0; r < 2; ++r) {
            d.codes[0].push_back(w);
            d.codes[1].push_back(firms + i + r);
            d.codes[2].push_back(14 + r);
        }
    d.levels = {w, firms + tail + 1, 16};
    return finish(d);
}

struct Run {
    rp::Report rep;
    std::vector<std::vector<double>> res;
    int builds = 0, reuses = 0;
    re::Status status = re::Status::None;  // the engine at the end of the solve
    rp::EscalationStep step = rp::EscalationStep::None;
    std::string reason;
};

// The group of a column in the controller of the CUDA tier (at most eight each): whether it went on with the factor, and
// the iterations of its slowest column.
struct GroupEnd {
    bool factor = false;
    int iterations = 0;
};
GroupEnd group_end(const rp::Report& rep, int column) {
    const int cols = static_cast<int>(rep.columns.size()), groups = (cols + 7) / 8, per = (cols + groups - 1) / groups;
    GroupEnd out;
    for (int c = column / per * per; c < std::min(cols, (column / per + 1) * per); ++c) {
        const std::size_t at = static_cast<std::size_t>(c);
        out.factor = out.factor || (rep.escalation.columns.size() > at && rep.escalation.columns[at].escalated);
        out.iterations = std::max(out.iterations, rep.columns[at].iterations);
    }
    return out;
}

rp::Config config(int threads = 1) {
    rp::Config c;
    c.threads = threads;
    c.blocks = 48;
    c.atol = 1.0e-11;
    c.btol = 1.0e-11;
    c.trigger = 1.0e-11;
    c.max_iter = 1500;
    c.chat_stop = 0.1 * c.trigger;  // D10, as the adapter sets it
    return c;
}

// What the CUDA tier's controller asks of the device, made by the host.
struct HostProducts {
    void prepare(const rp::internal::Geometry&, const rp::Config&, int, std::size_t) {}
    bool replacement_on_device() const noexcept { return false; }
    void begin_group(int) {}
    void pin_host(double*, std::size_t) {}
    void unpin_host() noexcept {}
    template <int W>
    void apply(const rp::internal::Geometry& g, const rp::internal::Team& team, const double* in, double* out, double* T,
               rp::internal::Work& work) {
        rp::internal::apply_operator<W>(g, team, in, out, T, work);
    }
    template <int W>
    void apply_replacement(const rp::internal::Geometry& g, const rp::internal::Team& team, const double* x, double* q,
                           double* T, rp::internal::Work& work) {
        rp::internal::apply_operator<W>(g, team, x, q, T, work);
    }
};

// rp::solve on the design; `joint` sets a fresh engine (as the adapter does at tol 1e-8: theta from 1e-9). `cuda`: the
// controller of the CUDA tier instead, with HostProducts. `as_card`: the constants and the null directions of that tier.
Run solve(const Design& d, const std::vector<std::vector<double>>& cols, rp::Config cfg, bool joint, bool force = false,
          int fail_at = 0, bool cuda = false, bool as_card = false) {
    Run run;
    const int k = static_cast<int>(d.codes.size());
    std::vector<const int*> codes(static_cast<std::size_t>(k));
    for (int b = 0; b < k; ++b) codes[static_cast<std::size_t>(b)] = d.codes[static_cast<std::size_t>(b)].data();
    run.res.assign(cols.size(), std::vector<double>(static_cast<std::size_t>(d.n), 0.0));
    std::vector<const double*> in(cols.size());
    std::vector<double*> out(cols.size());
    for (std::size_t c = 0; c < cols.size(); ++c) {
        in[c] = cols[c].data();
        out[c] = run.res[c].data();
    }
    rp::Problem p;
    p.n = d.n;
    p.k = k;
    p.codes = codes.data();
    p.levels = d.levels.data();
    p.eliminated = d.eliminated;
    p.cols = static_cast<int>(cols.size());
    p.columns = in.data();
    p.residuals = out.data();
    cfg.force_merge = d.force_merge;
    re::Constants constants;
    if (as_card) {
        constants = re::product_constants();
        constants.dense_border = constants.short_columns = false;
        cfg.joint_null = true;
    }
    re::FactorEscalation engine(constants);
    if (joint) {
        cfg.escalation = &engine;
        cfg.escalation_tol = 1.0e-9;
        cfg.test_joint_force = force;
        cfg.test_joint_fail = fail_at;
    }
    if (cuda) {
        HostProducts products;
        int steps = 0;
        bool probed = false;
        run.rep = hdfe::reduced_cuda_controller::solve<true>(p, cfg, products, nullptr, 0, &steps, &probed);
    } else {
        run.rep = rp::solve(p, cfg);
    }
    run.builds = engine.builds();
    run.reuses = engine.reuses();
    run.status = engine.status();
    run.step = engine.step();
    run.reason = engine.reason();
    return run;
}

// The exact least-squares residuals of each column on all the effects' dummies, in long double (complete
// orthogonal decomposition; the residual is unique whatever the rank), with |u*|, |v| and |w| = the norm after the
// eliminated effect.
using MatrixL = Eigen::Matrix<long double, Eigen::Dynamic, Eigen::Dynamic>;
using VectorL = Eigen::Matrix<long double, Eigen::Dynamic, 1>;
void oracle(const Design& d, const std::vector<std::vector<double>>& cols, std::vector<std::vector<long double>>& u,
            std::vector<double>& unorm, std::vector<double>& vnorm, std::vector<double>& wnorm) {
    const int k = static_cast<int>(d.codes.size());
    int dummies = 0;
    for (int b = 0; b < k; ++b) dummies += d.levels[static_cast<std::size_t>(b)];
    MatrixL A = MatrixL::Zero(d.n, dummies);
    int off = 0;
    for (int b = 0; b < k; ++b) {
        for (int i = 0; i < d.n; ++i) A(i, off + d.codes[static_cast<std::size_t>(b)][static_cast<std::size_t>(i)]) = 1.0L;
        off += d.levels[static_cast<std::size_t>(b)];
    }
    const Eigen::CompleteOrthogonalDecomposition<MatrixL> cod(A);
    u.assign(cols.size(), {});
    unorm.assign(cols.size(), 0.0);
    vnorm.assign(cols.size(), 0.0);
    wnorm.assign(cols.size(), 0.0);
    for (std::size_t c = 0; c < cols.size(); ++c) {
        VectorL v(d.n);
        for (int i = 0; i < d.n; ++i) v[i] = cols[c][static_cast<std::size_t>(i)];
        const VectorL r = v - A * cod.solve(v);
        u[c].assign(r.data(), r.data() + d.n);
        unorm[c] = static_cast<double>(r.norm());
        vnorm[c] = static_cast<double>(v.norm());
        // w: v minus its mean within each level of the eliminated effect.
        std::vector<double> sum(static_cast<std::size_t>(d.levels[static_cast<std::size_t>(d.eliminated)]), 0.0);
        std::vector<int> cnt(sum.size(), 0);
        for (int i = 0; i < d.n; ++i) {
            const int l = d.codes[static_cast<std::size_t>(d.eliminated)][static_cast<std::size_t>(i)];
            sum[static_cast<std::size_t>(l)] += static_cast<double>(v[i]);
            ++cnt[static_cast<std::size_t>(l)];
        }
        long double w2 = 0.0L;
        for (int i = 0; i < d.n; ++i) {
            const int l = d.codes[static_cast<std::size_t>(d.eliminated)][static_cast<std::size_t>(i)];
            const double dv = static_cast<double>(v[i]) - sum[static_cast<std::size_t>(l)] / cnt[static_cast<std::size_t>(l)];
            w2 += static_cast<long double>(dv) * dv;
        }
        wnorm[c] = static_cast<double>(std::sqrt(w2));
    }
}

// Per column, |a - u*| in long double.
std::vector<double> errors(const std::vector<std::vector<double>>& a, const std::vector<std::vector<long double>>& u) {
    std::vector<double> e(a.size(), 0.0);
    for (std::size_t c = 0; c < a.size(); ++c) {
        long double d2 = 0.0L;
        for (std::size_t i = 0; i < a[c].size(); ++i) {
            const long double d = static_cast<long double>(a[c][i]) - u[c][i];
            d2 += d * d;
        }
        e[c] = static_cast<double>(std::sqrt(d2));
    }
    return e;
}

constexpr double kEpsilon = 2.220446049250313e-16;

// The worst ratio error / bound over the ordinary columns (all but the last `skip`), the bound of the exit each
// column took: Chat (its energy verdict, theta = 1e-10 of s ~ |u|): 1e-9 |u*| + 1e3 eps |v|; Test1 (the
// compatible-system exit, s_formed <= btol |w|, btol = 1e-11): |u - u*| <= |u| + |u*| <= 1e-11 |w| + |u*|, plus the
// same rounding term; Zero and Span: the rounding term alone over |u*| + |w|.
double worst_ratio(const std::vector<double>& e, const std::vector<double>& un, const std::vector<double>& vn,
                   const std::vector<double>& wn, const rp::Report& rep, std::size_t skip, int* test1 = nullptr) {
    double worst = 0.0;
    for (std::size_t c = 0; c + skip < e.size(); ++c) {
        const rp::Stop stop = rep.columns[c].stop;
        const double rounding = 1.0e3 * kEpsilon * vn[c];
        double bound = 1.0e-9 * un[c] + rounding;
        if (stop == rp::Stop::Test1) {
            bound = 1.0e-11 * wn[c] + un[c] + rounding;
            if (test1 != nullptr) ++*test1;
        } else if (stop == rp::Stop::Zero || stop == rp::Stop::Span) {
            bound = un[c] + wn[c] + rounding;
        }
        worst = std::max(worst, e[c] / bound);
    }
    return worst;
}

// The worst error over |u*| of the ordinary columns (reported).
double worst_rel(const std::vector<double>& e, const std::vector<double>& un, std::size_t skip) {
    double worst = 0.0;
    for (std::size_t c = 0; c + skip < e.size(); ++c) worst = std::max(worst, un[c] > 0.0 ? e[c] / un[c] : e[c]);
    return worst;
}

bool every_column_exits(const rp::Report& rep) {
    for (const rp::ColumnReport& c : rep.columns)
        if (c.stop == rp::Stop::None) return false;
    return true;
}

}  // namespace

int main() {
    const std::vector<Design> designs = {chain(200),     k4_chain(30),   subdivided_kn(12), multiway(7U, 300),
                                         nested(11U, 400), disconnected(), null_levels(5U),  panel(3U, 600, 40, 0.3, 0),
                                         panel(4U, 600, 40, 0.3, 1)};
    int forced_accepted = 0, reopened = 0, no_hand_off = 0;
    for (const Design& d : designs) {
        const auto cols = columns_of(d, 17U, 3, true);
        const Run off = solve(d, cols, config(), false);
        // 1. The probe on its own: no hand-off means the bits of the run without S1.
        const Run free_on = solve(d, cols, config(), true);
        if (free_on.rep.escalation.groups == 0) {
            CHECK(free_on.rep.solved == off.rep.solved && free_on.rep.decline == off.rep.decline, "%s: decision changed",
                  d.name.c_str());
            CHECK(same_bits(free_on.res, off.res), "%s: probe without hand-off changed the bits", d.name.c_str());
        }
        // 2. Forced at 6.
        const Run forced = solve(d, cols, config(), true, true);
        const rp::EscalationReport& er = forced.rep.escalation;
        std::printf("%-15s off: %s it %d | free: %s groups %d | forced: %s decision %s groups %d steps %d reopened %d "
                    "kept %d builds %d\n",
                    d.name.c_str(), off.rep.solved ? "solved" : rp::decline_name(off.rep.decline), off.rep.iterations,
                    free_on.rep.escalation.probe_decision, free_on.rep.escalation.groups,
                    forced.rep.solved ? "solved" : rp::decline_name(forced.rep.decline), er.probe_decision, er.groups,
                    er.steps, er.reopened, er.kept, forced.builds);
        CHECK(forced.rep.solved, "%s: forced attempt not solved (%s, failure %s)", d.name.c_str(),
              rp::decline_name(forced.rep.decline), er.failure);
        if (!forced.rep.solved) continue;
        // 4. Forced failures at every build step: Jacobi goes on, the bits of the run without S1.
        for (int step = static_cast<int>(rp::EscalationStep::Admission);
             step <= static_cast<int>(rp::EscalationStep::Pivot); ++step) {
            const Run f = solve(d, cols, config(), true, true, step);
            CHECK(f.rep.escalation.groups == 0, "%s: failure at %s still handed off", d.name.c_str(),
                  rp::escalation_step_name(static_cast<rp::EscalationStep>(step)));
            // Round 03 (Astra): where the probe asks for the factor, the hook reaches the step it names.
            if (er.groups > 0)
                CHECK(f.status != re::Status::Built && f.step == static_cast<rp::EscalationStep>(step) &&
                          f.reason == "forced",
                      "%s: the failure hook at %s stopped at %s (%s)", d.name.c_str(),
                      rp::escalation_step_name(static_cast<rp::EscalationStep>(step)), rp::escalation_step_name(f.step),
                      f.reason.c_str());
            CHECK(f.rep.solved == off.rep.solved && same_bits(f.res, off.res), "%s: failure at %s changed the bits",
                  d.name.c_str(), rp::escalation_step_name(static_cast<rp::EscalationStep>(step)));
        }
        if (er.groups == 0) {
            // The recurrence ended before the probe at 6: nothing was handed off (the bits of 1).
            CHECK(off.rep.solved && off.rep.iterations < rp::internal::kJointProbeEarly && same_bits(forced.res, off.res),
                  "%s: no hand-off although the recurrence reached the probe", d.name.c_str());
            std::printf("    ended at %d iterations, before the probe\n", off.rep.iterations);
            ++no_hand_off;
            continue;
        }
        ++forced_accepted;
        reopened += er.reopened;
        CHECK(er.groups == 1 && forced.builds == 1, "%s: expected one build and one group", d.name.c_str());
        CHECK(every_column_exits(forced.rep), "%s: a column without an exit", d.name.c_str());
        std::vector<std::vector<long double>> u;
        std::vector<double> un, vn, wn;
        oracle(d, cols, u, un, vn, wn);
        const std::vector<double> ef = errors(forced.res, u);
        int test1 = 0;
        const double ratio = worst_ratio(ef, un, vn, wn, forced.rep, 1, &test1);
        double worst_abs = 0.0;
        for (std::size_t c = 0; c + 1 < ef.size(); ++c) worst_abs = std::max(worst_abs, ef[c] / vn[c]);
        std::printf("    ordinary columns: |u - u*| / |u*| forced %.3e (off %s %.3e), |u - u*| / |v| forced %.3e, %d by "
                    "Test1; worst ratio to the bound of its exit %.3e; early column |u - u*| / |v| %.3e\n",
                    worst_rel(ef, un, 1), off.rep.solved ? "solved" : "declined",
                    off.rep.solved ? worst_rel(errors(off.res, u), un, 1) : -1.0, worst_abs, test1, ratio,
                    ef.back() / vn.back());
        CHECK(ratio <= 1.0, "%s: forced residuals beyond 1e-9 |u*| + 1e3 eps |v| (ratio %.3e)", d.name.c_str(), ratio);
        const Run fr = solve(d, cols, config(), true, true, static_cast<int>(rp::EscalationStep::Restart));
        CHECK(!fr.rep.solved && fr.rep.decline == rp::Decline::Joint && fr.rep.escalation.failed,
              "%s: a failure at the restart must decline with Decline::Joint", d.name.c_str());
    }
    // 12. The controller of the CUDA tier.
    {
        int accepted = 0, entered = 0, ended = 0;
        for (const Design& d : designs) {
            const auto all = columns_of(d, 61U, 9, false);
            std::vector<std::vector<long double>> u;
            std::vector<double> un, vn, wn;
            oracle(d, all, u, un, vn, wn);
            for (int regressors : {1, 2, 3, 4, 6, 7, 9}) {
                const std::vector<std::vector<double>> cols(all.begin(), all.begin() + regressors + 1);
                const Run cpu = solve(d, cols, config(8), true, false, 0, false, true);
                const Run card = solve(d, cols, config(8), true, false, 0, true, true);
                CHECK(std::strcmp(cpu.rep.escalation.probe_decision, card.rep.escalation.probe_decision) == 0 &&
                          cpu.rep.escalation.groups == card.rep.escalation.groups && cpu.rep.solved == card.rep.solved,
                      "%s, %d regressors: the CUDA controller's probe decides %s, the CPU's %s", d.name.c_str(), regressors,
                      card.rep.escalation.probe_decision, cpu.rep.escalation.probe_decision);
                // The attempt that follows a stall, here of the last column (Config::joint_stalled_column): the same bits,
                // or a stall once the factor can no longer enter.
                rp::Config second = config(8);
                second.joint_stalled_column = regressors;
                const Run after = solve(d, cols, second, true, false, 0, true, true);
                const GroupEnd last = group_end(card.rep, regressors);  // the last group
                if (last.factor || (!card.rep.escalation.closed && last.iterations < rp::internal::kJointProbeLate)) {
                    CHECK(after.rep.solved == card.rep.solved && same_bits(after.res, card.res),
                          "%s, %d regressors: the second attempt differs", d.name.c_str(), regressors);
                    entered += last.factor;
                } else {
                    CHECK(after.rep.decline == rp::Decline::Stall &&
                              group_end(after.rep, regressors).iterations <= rp::internal::kJointProbeLate,
                          "%s, %d regressors: the second attempt went on without the factor (%s at %d)", d.name.c_str(),
                          regressors, rp::decline_name(after.rep.decline), group_end(after.rep, regressors).iterations);
                    ++ended;
                }
                const Run forced = solve(d, cols, config(8), true, true, 0, true, true);
                if (forced.rep.escalation.groups == 0) {
                    CHECK(forced.rep.solved, "%s, %d regressors: no hand-off and not solved", d.name.c_str(), regressors);
                    continue;
                }
                CHECK(forced.rep.solved && every_column_exits(forced.rep), "%s, %d regressors: the CUDA controller declined (%s, %s)",
                      d.name.c_str(), regressors, rp::decline_name(forced.rep.decline), forced.rep.escalation.failure);
                if (!forced.rep.solved) continue;
                ++accepted;
                const double ratio = worst_ratio(errors(forced.res, u), un, vn, wn, forced.rep, 0);
                CHECK(ratio <= 1.0, "%s, %d regressors: beyond the bounds of the exits (ratio %.3e)", d.name.c_str(), regressors, ratio);
            }
        }
        std::printf("CUDA controller: %d forced attempts accepted; after a stall %d with the factor, %d ended without it\n",
                    accepted, entered, ended);
        CHECK(accepted >= 40 && entered >= 5 && ended >= 5, "the CUDA controller's attempts: %d, %d and %d", accepted, entered, ended);
    }
    // 13. The attempt that follows a stall, with two groups of five columns, on a fast panel with a slow chain beside it. The
    //     probe of the first group builds the factor. The columns of the second are ordinary on the panel and `share` times
    //     that on the chain: its modes show late, or hardly, and the group is refused the factor at both probes, or takes it
    //     at the second. The attempt ends at the twelfth iteration only where the group that had stalled goes on without it.
    //     Where the factor is in use there it is never cut, however many iterations it takes, nor is a later group.
    {
        int refused = 0, late = 0, later = 0;
        for (const int tail : {12, 40, 120}) {
            const Design d = panel_beside_chain(19U, 900, 45, 0.4, tail);
            const std::size_t body = static_cast<std::size_t>(d.n - 2 * tail);
            for (const double share : {0.0, 1e-9, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2}) {
                auto cols = columns_of(d, 67U, 9, false);
                for (std::size_t c = 5; c < cols.size(); ++c)
                    for (std::size_t i = body; i < static_cast<std::size_t>(d.n); ++i) cols[c][i] *= share;
                const Run card = solve(d, cols, config(8), true, false, 0, true, true);
                const GroupEnd first = group_end(card.rep, 0), second = group_end(card.rep, 9);
                std::printf("two groups, tail %d, share %.0e: %s, first group %s at %d, second %s at %d, probe %s\n", tail, share,
                            card.rep.solved ? "solved" : rp::decline_name(card.rep.decline), first.factor ? "factor" : "none",
                            first.iterations, second.factor ? "factor" : "none", second.iterations, card.rep.escalation.probe_decision);
                if (!card.rep.solved || !first.factor) continue;
                for (const int column : {0, 9}) {
                    rp::Config cfg = config(8);
                    cfg.joint_stalled_column = column;
                    const Run after = solve(d, cols, cfg, true, false, 0, true, true);
                    if (column == 9 && !second.factor && second.iterations >= rp::internal::kJointProbeLate) {
                        CHECK(after.rep.decline == rp::Decline::Stall &&
                                  group_end(after.rep, 9).iterations == rp::internal::kJointProbeLate,
                              "tail %d, share %.0e: the group without the factor went on after the last probe (%s at %d)", tail,
                              share, rp::decline_name(after.rep.decline), group_end(after.rep, 9).iterations);
                        ++refused;
                    } else {
                        CHECK(after.rep.solved && same_bits(after.res, card.res),
                              "tail %d, share %.0e: the attempt after a stall at column %d differs (%s)", tail, share, column,
                              rp::decline_name(after.rep.decline));
                        late += column == 9 && second.factor && second.iterations > rp::internal::kJointProbeLate;
                        later += column == 0 && !second.factor && second.iterations >= rp::internal::kJointProbeLate;
                    }
                }
            }
        }
        std::printf("two groups after a stall: %d cut without the factor, %d past the last probe with it, %d later groups left alone\n",
                    refused, late, later);
        CHECK(refused > 0 && late > 0 && later > 0, "two groups after a stall: a case was not found (%d, %d, %d)", refused, late, later);
    }
    // 3. Reopening: at least one design's early column stopped before 6 and reopened.
    CHECK(reopened > 0, "no column reopened at the hand-off in any design");
    CHECK(forced_accepted + no_hand_off == static_cast<int>(designs.size()) && forced_accepted >= 7,
          "forced attempts escalated: %d, ended before the probe: %d, of %zu", forced_accepted, no_hand_off,
          designs.size());

    // 5. Two groups: 11 columns, one build and one reuse.
    {
        const Design d = panel(9U, 800, 50, 0.25, 0);
        const auto cols = columns_of(d, 23U, 10, false);
        const Run r = solve(d, cols, config(), true, true);
        std::printf("two groups: %s groups %d builds %d reuses %d decision %s\n",
                    r.rep.solved ? "solved" : rp::decline_name(r.rep.decline), r.rep.escalation.groups, r.builds,
                    r.reuses, r.rep.escalation.probe_decision);
        CHECK(r.rep.solved && r.rep.groups == 2, "two groups: not solved");
        CHECK(r.builds == 1 && r.reuses == 1 && r.rep.escalation.groups == 2, "two groups: expected one build and one reuse");
        std::vector<std::vector<long double>> u;
        std::vector<double> un, vn, wn;
        oracle(d, cols, u, un, vn, wn);
        const double ratio = worst_ratio(errors(r.res, u), un, vn, wn, r.rep, 0);
        std::printf("    two groups: worst ratio to the bound %.3e\n", ratio);
        CHECK(ratio <= 1.0, "two groups: residuals beyond 1e-9 |u*| + 1e3 eps |v| (ratio %.3e)", ratio);
    }

    // 6. Threads.
    {
        const Design d = multiway(31U, 500);
        const auto cols = columns_of(d, 29U, 4, true);
        const Run base = solve(d, cols, config(1), true, true);
        for (int t : {2, 8, 16, 24, 48}) {
            const Run r = solve(d, cols, config(t), true, true);
            CHECK(r.rep.solved == base.rep.solved && same_bits(r.res, base.res) &&
                      r.rep.iterations == base.rep.iterations,
                  "threads %d: bits differ from 1 thread", t);
        }
    }

    // 6b. Round 02 (Astra): the probe's natural decision (not forced) at every team size: the same decisions, groups
    //     and bits.
    for (const Design& d : {chain(200), k4_chain(30), disconnected(), null_levels(5U), panel(3U, 600, 40, 0.3, 0)}) {
        const auto cols = columns_of(d, 41U, 4, true);
        const Run base = solve(d, cols, config(1), true);
        for (int t : {2, 8, 16, 24, 48}) {
            const Run r = solve(d, cols, config(t), true);
            CHECK(r.rep.solved == base.rep.solved && r.rep.decline == base.rep.decline &&
                      r.rep.escalation.groups == base.rep.escalation.groups &&
                      std::strcmp(r.rep.escalation.probe_decision, base.rep.escalation.probe_decision) == 0 &&
                      r.rep.escalation.seg_work == base.rep.escalation.seg_work && same_bits(r.res, base.res),
                  "%s: natural decision or bits differ at %d threads", d.name.c_str(), t);
        }
        std::printf("natural %-15s decision %s groups %d solved %d (1 to 48 threads)\n", d.name.c_str(),
                    base.rep.escalation.probe_decision, base.rep.escalation.groups, base.rep.solved ? 1 : 0);
    }

    // 8. Round 02 (Astra), Chat and the first term of test 1 at once on a reopened lane. On the chain, D^-1 S is the
    //    random-walk Laplacian of a path, whose eigenvectors are cos(pi k i / (n - 1)); a column D2 phi (plus a
    //    worker effect, absorbed exactly) converges in one Jacobi step to a zero residual: it stops by Chat in formed
    //    mode with s_formed <= btol |w|. Reopened at the forced hand-off, its verdict cannot pass on a residual at
    //    rounding level; it must leave by Test1 (not continue, not discard the attempt).
    {
        const Design d = chain(200);
        auto cols = columns_of(d, 53U, 2, false);
        const int firms = d.levels[1];
        std::vector<double> phi(static_cast<std::size_t>(firms));
        for (int i = 0; i < firms; ++i) phi[static_cast<std::size_t>(i)] = std::cos(3.14159265358979323846 * 3.0 * i / (firms - 1));
        std::vector<double> eigen(static_cast<std::size_t>(d.n));
        for (int i = 0; i < d.n; ++i)
            eigen[static_cast<std::size_t>(i)] = phi[static_cast<std::size_t>(d.codes[1][static_cast<std::size_t>(i)])] +
                                                 0.25 * (d.codes[0][static_cast<std::size_t>(i)] % 7);
        cols.push_back(eigen);
        const std::size_t ec = cols.size() - 1;
        const Run off = solve(d, cols, config(), false);
        const Run r = solve(d, cols, config(), true, true);
        const rp::EscalationReport& er = r.rep.escalation;
        const bool have = er.columns.size() > ec;
        std::printf("chat+test1: off %s (eigen column %s at %d) | forced %s groups %d reopened %d exit %s\n",
                    off.rep.solved ? "solved" : rp::decline_name(off.rep.decline), rp::stop_name(off.rep.columns[ec].stop),
                    off.rep.columns[ec].iterations, r.rep.solved ? "solved" : rp::decline_name(r.rep.decline), er.groups,
                    er.reopened, have ? er.columns[ec].exit : "n/a");
        CHECK(off.rep.columns[ec].stop == rp::Stop::Chat && off.rep.columns[ec].iterations < rp::internal::kJointProbeEarly,
              "chat+test1: the eigenvector column did not stop by Chat before the probe");
        CHECK(r.rep.solved && er.groups == 1, "chat+test1: the forced attempt was not accepted (%s, failure %s)",
              rp::decline_name(r.rep.decline), er.failure);
        CHECK(have && er.columns[ec].reopened && std::strcmp(er.columns[ec].exit, "test1") == 0,
              "chat+test1: the reopened column did not leave by Test1");
        std::vector<std::vector<long double>> u;
        std::vector<double> un, vn, wn;
        oracle(d, cols, u, un, vn, wn);
        const double ratio = worst_ratio(errors(r.res, u), un, vn, wn, r.rep, 0);
        CHECK(ratio <= 1.0, "chat+test1: residuals beyond the bound of their exits (ratio %.3e)", ratio);
    }

    // 9. Round 02 (Astra), the engine directly: a refused reuse (no room for one restarted step) and the exact
    //    boundaries of the hard budgets of the pattern (2 upper - m') and of the factor (nnz_L + m').
    {
        const Design d = panel(9U, 800, 50, 0.25, 0);
        const int k = static_cast<int>(d.codes.size());
        std::vector<const int*> codes(static_cast<std::size_t>(k));
        for (int b = 0; b < k; ++b) codes[static_cast<std::size_t>(b)] = d.codes[static_cast<std::size_t>(b)].data();
        std::vector<double> one(static_cast<std::size_t>(d.n), 1.0), out(static_cast<std::size_t>(d.n));
        const double* in = one.data();
        double* res = out.data();
        rp::Problem p;
        p.n = d.n;
        p.k = k;
        p.codes = codes.data();
        p.levels = d.levels.data();
        p.eliminated = d.eliminated;
        p.cols = 1;
        p.columns = &in;
        p.residuals = &res;
        rp::Config gcfg = config(1);
        gcfg.force_merge = d.force_merge;
        const rp::internal::Team team(1, gcfg.hooks, 8 * 48);
        rp::internal::Geometry g;
        std::size_t bytes = 0;
        CHECK(rp::internal::build_geometry(p, gcfg, team, 8, g, &bytes) == rp::Decline::None, "engine: geometry");
        rp::EscalationRequest req;
        req.lanes = 8;
        req.guard = false;
        req.steps_left = 100;
        req.paid_passes = 0;
        re::FactorEscalation engine;
        CHECK(engine.build(g, req) && engine.status() == re::Status::Built, "engine: the first build");
        const long long full = engine.sizes().full, nnz_l = engine.sizes().nnz_l, live = engine.sizes().live;
        req.guard = true;
        req.paid_passes = 0;
        CHECK(!engine.build(g, req) && engine.reuse_refusals() == 1 && engine.reuses() == 0 &&
                  engine.status() == re::Status::Built,
              "engine: a reuse without room must be refused and counted apart, the factor kept");
        req.paid_passes = 1000000000LL;
        CHECK(engine.build(g, req) && engine.reuses() == 1 && engine.ceiling() == 8, "engine: an admitted reuse");
        std::printf("engine: full %lld nnz_l %lld live %lld; refused reuse %d, reuse %d, ceiling %d\n", full, nnz_l, live,
                    engine.reuse_refusals(), engine.reuses(), engine.ceiling());
        rp::EscalationRequest fresh;
        fresh.lanes = 8;
        fresh.guard = false;
        fresh.steps_left = 100;
        auto with = [&](unsigned long long max_pattern, unsigned long long max_factor) {
            re::Constants c;
            c.max_pattern = max_pattern;
            c.max_factor = max_factor;
            auto e = std::make_unique<re::FactorEscalation>(c);
            e->build(g, fresh);
            return e;
        };
        const auto at_pattern = with(static_cast<unsigned long long>(full), ~0ULL);
        const auto below_pattern = with(static_cast<unsigned long long>(full) - 1ULL, ~0ULL);
        const auto at_factor = with(~0ULL, static_cast<unsigned long long>(nnz_l + live));
        const auto below_factor = with(~0ULL, static_cast<unsigned long long>(nnz_l + live) - 1ULL);
        CHECK(at_pattern->status() == re::Status::Built, "engine: the pattern at its budget must pass");
        CHECK(below_pattern->status() == re::Status::Refused && below_pattern->step() == rp::EscalationStep::Pattern &&
                  std::strcmp(below_pattern->reason(), "nnz") == 0,
              "engine: the pattern one above its budget must be refused at the pattern (nnz): %s at %s",
              re::status_name(below_pattern->status()), rp::escalation_step_name(below_pattern->step()));
        CHECK(at_factor->status() == re::Status::Built, "engine: the factor at its budget must pass");
        CHECK(below_factor->status() == re::Status::Refused && below_factor->step() == rp::EscalationStep::Numeric &&
                  std::strcmp(below_factor->reason(), "fill") == 0,
              "engine: the factor one above its budget must be refused before the numeric step (fill): %s at %s (%s)",
              re::status_name(below_factor->status()), rp::escalation_step_name(below_factor->step()), below_factor->reason());
    }

    // 10. The natural admission at 12 (round 03, Astra's construction): on chain(97), one column of high-frequency
    //     cosines of the firm (plus low-frequency ones at 2^-8 and a worker effect) makes the probe at 6 decline and
    //     the one at 12 build; the column leaves by Test1 (the system is saturated: u* = 0). No hook.
    {
        const Design d = chain(97);
        std::vector<double> col(static_cast<std::size_t>(d.n));
        const double pi = 3.14159265358979323846;
        for (int i = 0; i < d.n; ++i) {
            const int w = d.codes[0][static_cast<std::size_t>(i)], j = d.codes[1][static_cast<std::size_t>(i)];
            double v = 0.0;
            for (int k = 0; k < 10; ++k) v += std::cos((50 + 3 * k) * pi * j / 96.0) / (k + 1);
            double low = 0.0;
            for (int k = 0; k < 5; ++k) low += std::cos((k + 2) * pi * j / 96.0) / (k + 1);
            col[static_cast<std::size_t>(i)] = v + std::ldexp(low, -8) + ((w % 7) - 3);
        }
        const std::vector<std::vector<double>> cols{col};
        const Run r = solve(d, cols, config(1), true);
        const rp::EscalationReport& er = r.rep.escalation;
        std::printf("natural-12: probes %d decision %s restart_k %d groups %d solved %d exit %s at %d\n", er.probes,
                    er.probe_decision, er.restart_iteration, er.groups, r.rep.solved ? 1 : 0,
                    rp::stop_name(r.rep.columns[0].stop), r.rep.columns[0].iterations);
        CHECK(r.rep.solved && er.groups == 1 && er.probes == 2 && er.restart_iteration == rp::internal::kJointProbeLate,
              "natural-12: expected two probes and the build at 12");
        std::vector<std::vector<long double>> u;
        std::vector<double> un, vn, wn;
        oracle(d, cols, u, un, vn, wn);
        const double ratio = worst_ratio(errors(r.res, u), un, vn, wn, r.rep, 0);
        CHECK(ratio <= 1.0, "natural-12: residuals beyond the bound of their exit (ratio %.3e)", ratio);
        const Run r8 = solve(d, cols, config(8), true);
        CHECK(r8.rep.solved == r.rep.solved && same_bits(r8.res, r.res), "natural-12: bits differ at 8 threads");
    }

    // 11. The verdict without the exact null directions.
    {
        int refused = 0, repaired = 0;
        for (const Design& d : {chain(200), panel(3U, 600, 40, 0.3, 0), panel(9U, 800, 50, 0.25, 0), disconnected()}) {
            for (const double scale : {1.0, 1.0e3, 1.0e5}) {
                auto cols = columns_of(d, 61U, 3, false);
                std::mt19937_64 rng(67U);
                std::normal_distribution<double> nd(0.0, 1.0);
                for (int b = 0; b < static_cast<int>(d.codes.size()); ++b) {
                    std::vector<double> level(static_cast<std::size_t>(d.levels[static_cast<std::size_t>(b)]));
                    for (std::vector<double>& col : cols) {
                        for (double& v : level) v = scale * nd(rng);
                        for (int i = 0; i < d.n; ++i)
                            col[static_cast<std::size_t>(i)] +=
                                level[static_cast<std::size_t>(d.codes[static_cast<std::size_t>(b)][static_cast<std::size_t>(i)])];
                    }
                }
                rp::Config on = config(1);
                on.joint_null = true;
                const Run before = solve(d, cols, config(1), true, true);
                const Run after = solve(d, cols, on, true, true);
                const rp::EscalationReport& er = after.rep.escalation;
                std::printf("null %-12s scale %.0e: off %s (%s) | on %s (%s) lanes %d directions %d passes %d\n", d.name.c_str(),
                            scale, before.rep.solved ? "solved" : rp::decline_name(before.rep.decline),
                            before.rep.escalation.failure, after.rep.solved ? "solved" : rp::decline_name(after.rep.decline),
                            er.failure, er.null_lanes, er.null_classes, er.verdict_passes);
                if (er.null_lanes == 0) {
                    // Nothing was read without the directions: the bits of the verdict as it was.
                    CHECK(after.rep.solved == before.rep.solved && after.rep.decline == before.rep.decline &&
                              same_bits(after.res, before.res),
                          "null %s %.0e: the bits changed although no column needed it", d.name.c_str(), scale);
                }
                CHECK(after.rep.solved || !before.rep.solved, "null %s %.0e: a solved attempt was lost", d.name.c_str(), scale);
                // At 1e5 the rounding of the column alone exceeds the target of the verdict: a refusal is right there.
                if (scale < 1.0e5 && !before.rep.solved) ++refused;
                if (scale < 1.0e5 && !before.rep.solved && after.rep.solved) ++repaired;
                if (after.rep.solved) {
                    CHECK(every_column_exits(after.rep), "null %s %.0e: a column without an exit", d.name.c_str(), scale);
                    std::vector<std::vector<long double>> u;
                    std::vector<double> un, vn, wn;
                    oracle(d, cols, u, un, vn, wn);
                    const double ratio = worst_ratio(errors(after.res, u), un, vn, wn, after.rep, 0);
                    CHECK(ratio <= 1.0, "null %s %.0e: residuals beyond the bound of their exits (ratio %.3e)",
                          d.name.c_str(), scale, ratio);
                }
                for (int threads : {2, 8, 16, 48}) {
                    rp::Config many = on;
                    many.threads = threads;
                    const Run r = solve(d, cols, many, true, true);
                    CHECK(r.rep.solved == after.rep.solved && r.rep.iterations == after.rep.iterations &&
                              r.rep.escalation.null_lanes == er.null_lanes && same_bits(r.res, after.res),
                          "null %s %.0e: bits differ at %d threads", d.name.c_str(), scale, threads);
                }
            }
        }
        std::printf("null: refused %d, repaired %d\n", refused, repaired);
        CHECK(refused > 0 && repaired == refused, "null: refused %d, repaired %d", refused, repaired);

        // The directions themselves: `disconnected` against a brute-force count of the components of each remaining
        // effect with the eliminated one, and the two projections.
        for (const Design& d : {disconnected(), panel(3U, 600, 40, 0.3, 0), null_levels(5U)}) {
            const int k = static_cast<int>(d.codes.size());
            std::vector<const int*> codes(static_cast<std::size_t>(k));
            for (int b = 0; b < k; ++b) codes[static_cast<std::size_t>(b)] = d.codes[static_cast<std::size_t>(b)].data();
            std::vector<double> one(static_cast<std::size_t>(d.n), 1.0), out(static_cast<std::size_t>(d.n));
            const double* in = one.data();
            double* res = out.data();
            rp::Problem p;
            p.n = d.n;
            p.k = k;
            p.codes = codes.data();
            p.levels = d.levels.data();
            p.eliminated = d.eliminated;
            p.cols = 1;
            p.columns = &in;
            p.residuals = &res;
            rp::Config gcfg = config(1);
            gcfg.force_merge = d.force_merge;
            const rp::internal::Team team(1, gcfg.hooks, 8 * 48);
            rp::internal::Geometry g;
            std::size_t bytes = 0;
            CHECK(rp::internal::build_geometry(p, gcfg, team, 2, g, &bytes) == rp::Decline::None, "null: geometry");
            rp::internal::NullDirections nulls;
            CHECK(!rp::internal::NullDirections().build(g, team, 2, 0), "null: no room must refuse");
            CHECK(nulls.build(g, team, 2, ~std::size_t{0}) && nulls.build(g, team, 2, 0), "null: built once and kept");
            for (const int threads : {2, 3, 8}) {
                const rp::internal::Team other(threads, gcfg.hooks, 8 * 48);
                rp::internal::NullDirections again;
                CHECK(again.build(g, other, 2, ~std::size_t{0}) && again.classes == nulls.classes && again.of == nulls.of &&
                          again.inv_d == nulls.inv_d,
                      "null %s: a team of %d gives other classes", d.name.c_str(), threads);
            }
            // Components by repeated relabelling, over the live levels of each effect.
            int expected = 0;
            std::vector<int> label(static_cast<std::size_t>(g.m));
            for (int i = 0; i < g.m; ++i) label[static_cast<std::size_t>(i)] = i;
            for (bool moved = true; moved;) {
                moved = false;
                for (int s = 0; s < g.L_op; ++s) {
                    const int l = g.op_seg[static_cast<std::size_t>(s)];
                    for (int j = 0; j < g.nb; ++j) {
                        int low = g.m;
                        for (int c = g.cell_ptr[l]; c < g.cell_ptr[l + 1]; ++c)
                            low = std::min(low, label[static_cast<std::size_t>(g.offset[static_cast<std::size_t>(j)] +
                                                                               g.cc[static_cast<std::size_t>(j)][c])]);
                        for (int c = g.cell_ptr[l]; c < g.cell_ptr[l + 1]; ++c) {
                            int& at = label[static_cast<std::size_t>(g.offset[static_cast<std::size_t>(j)] +
                                                                     g.cc[static_cast<std::size_t>(j)][c])];
                            moved = moved || at != low;
                            at = low;
                        }
                    }
                }
            }
            std::set<int> live;
            for (int i = 0; i < g.m; ++i)
                if (g.minv[static_cast<std::size_t>(i)] != 0.0) live.insert(label[static_cast<std::size_t>(i)]);
            expected = static_cast<int>(live.size());
            CHECK(nulls.classes == expected, "null %s: %d classes, expected %d", d.name.c_str(), nulls.classes, expected);
            for (int i = 0; i < g.m; ++i)
                for (int j = i + 1; j < g.m; ++j) {
                    const bool a = g.minv[static_cast<std::size_t>(i)] != 0.0, b = g.minv[static_cast<std::size_t>(j)] != 0.0;
                    if (!a || !b) continue;
                    const bool same = nulls.of[static_cast<std::size_t>(i)] == nulls.of[static_cast<std::size_t>(j)];
                    if (same != (label[static_cast<std::size_t>(i)] == label[static_cast<std::size_t>(j)])) {
                        CHECK(false, "null %s: levels %d and %d in the wrong classes", d.name.c_str(), i, j);
                        i = j = g.m;
                    }
                }
            // A level moved out of the class it shares inside a segment is seen (build() then refuses the directions).
            CHECK(nulls.holds(g, team), "null %s: classes that change inside a segment", d.name.c_str());
            for (int s = 0, tried = 0; s < g.L_op && tried < 40; ++s) {
                const int l = g.op_seg[static_cast<std::size_t>(s)];
                const int* seg = g.cc[0] + g.cell_ptr[l];
                if (seg[0] == seg[g.cell_ptr[l + 1] - g.cell_ptr[l] - 1]) continue;
                int& at = nulls.of[static_cast<std::size_t>(g.offset[0] + seg[0])];
                const int was = at;
                at = nulls.classes;
                CHECK(!nulls.holds(g, team), "null %s: a level in the wrong class goes unseen", d.name.c_str());
                at = was;
                ++tried;
            }
            std::mt19937_64 rng(71U);
            std::normal_distribution<double> nd(0.0, 1.0);
            std::vector<double> r(static_cast<std::size_t>(g.m) * 2U), z(r.size());
            for (int i = 0; i < g.m; ++i)
                for (int w = 0; w < 2; ++w) {
                    const bool on = g.minv[static_cast<std::size_t>(i)] != 0.0;
                    r[static_cast<std::size_t>(i) * 2U + static_cast<std::size_t>(w)] = on ? nd(rng) : 0.0;
                    z[static_cast<std::size_t>(i) * 2U + static_cast<std::size_t>(w)] = on ? nd(rng) : 0.0;
                }
            const bool marked[2] = {true, false};
            const double delta = 1.0e-10;
            double energy[2];
            std::vector<double> kept = z;
            nulls.split<2>(g, r.data(), marked, delta, energy);
            nulls.clean<2>(g, z.data(), marked);
            std::vector<long double> nr(static_cast<std::size_t>(expected), 0.0L), nz(nr), dn(nr), n0(nr);
            bool untouched = true;
            for (int i = 0; i < g.m; ++i) {
                const std::size_t a = static_cast<std::size_t>(i) * 2U;
                untouched = untouched && nulls.r0[a + 1U] == r[a + 1U] && z[a + 1U] == kept[a + 1U];
                const int c = nulls.of[static_cast<std::size_t>(i)];
                if (c < 0) continue;
                n0[static_cast<std::size_t>(c)] += r[a];
                nr[static_cast<std::size_t>(c)] += nulls.r0[a];
                nz[static_cast<std::size_t>(c)] += static_cast<long double>(g.diag[static_cast<std::size_t>(i)]) * z[a];
                dn[static_cast<std::size_t>(c)] += g.diag[static_cast<std::size_t>(i)];
            }
            long double e = 0.0L;
            for (std::size_t c = 0; c < nr.size(); ++c) {
                e += n0[c] * n0[c] / dn[c] / delta;
                CHECK(std::abs(static_cast<double>(nr[c])) <= 1.0e-10 && std::abs(static_cast<double>(nz[c])) <= 1.0e-9,
                      "null %s: a component is left (%.3e, %.3e)", d.name.c_str(), static_cast<double>(nr[c]),
                      static_cast<double>(nz[c]));
            }
            CHECK(untouched, "null %s: an unmarked lane changed", d.name.c_str());
            CHECK(std::abs(energy[0] / static_cast<double>(e) - 1.0) <= 1.0e-12, "null %s: the null energy", d.name.c_str());
        }
    }

    // 7. joint_counts against a brute force, and the early stop.
    for (const Design& d : designs) {
        const rp::Config cfg = config(1);
        rp::Problem p;
        const int k = static_cast<int>(d.codes.size());
        std::vector<const int*> codes(static_cast<std::size_t>(k));
        for (int b = 0; b < k; ++b) codes[static_cast<std::size_t>(b)] = d.codes[static_cast<std::size_t>(b)].data();
        std::vector<double> one(static_cast<std::size_t>(d.n), 1.0), out(static_cast<std::size_t>(d.n));
        const double* in = one.data();
        double* res = out.data();
        p.n = d.n;
        p.k = k;
        p.codes = codes.data();
        p.levels = d.levels.data();
        p.eliminated = d.eliminated;
        p.cols = 1;
        p.columns = &in;
        p.residuals = &res;
        rp::Config gcfg = cfg;
        gcfg.force_merge = d.force_merge;
        const rp::internal::Team team1(1, gcfg.hooks, 8 * 48);
        rp::internal::Geometry g;
        std::size_t bytes = 0;
        if (rp::internal::build_geometry(p, gcfg, team1, 1, g, &bytes) != rp::Decline::None) continue;
        // Brute force: per operator segment, the distinct reduced coordinates of its cells.
        unsigned long long sq = 0, sum = 0;
        for (int s = 0; s < g.L_op; ++s) {
            const int l = g.op_seg[static_cast<std::size_t>(s)];
            std::set<int> keys;
            for (int c = g.cell_ptr[l]; c < g.cell_ptr[l + 1]; ++c)
                for (int j = 0; j < g.nb; ++j) keys.insert(g.offset[static_cast<std::size_t>(j)] + g.cc[static_cast<std::size_t>(j)][c]);
            sq += static_cast<unsigned long long>(keys.size()) * keys.size();
            sum += keys.size();
        }
        for (int t : {1, 2, 8, 48}) {
            const rp::internal::Team team(t, gcfg.hooks, 8 * 48);
            const rp::internal::JointCounts full = rp::internal::joint_counts(g, team, ~0ULL);
            CHECK(!full.over && !full.failed && full.sq == sq && full.sum == sum,
                  "%s: joint_counts %llu/%llu against %llu/%llu at %d threads", d.name.c_str(), full.sq, full.sum, sq, sum, t);
            // The limit just below and at the sum: over if and only if the sum passes it.
            if (sq > 0) {
                const rp::internal::JointCounts below = rp::internal::joint_counts(g, team, sq - 1);
                const rp::internal::JointCounts at = rp::internal::joint_counts(g, team, sq);
                CHECK(below.over && !at.over && at.sq == sq, "%s: early stop decision at %d threads", d.name.c_str(), t);
            }
        }
    }

    std::printf("S1_JOINT_UNIT %s %d checks, %d failures\n", g_failures == 0 ? "PASS" : "FAIL", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
