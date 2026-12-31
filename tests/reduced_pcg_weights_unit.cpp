// The reduced tier with weights (src/reduced_schur_weighted.hpp), against the reduced matrix formed from exact sums.
// The weights are integers up to 2^44, so every sum of weights and the numerator W_l w_jk - w_j w_k of each term are
// exact in 128-bit integers, and the entries below are right to a few units in the last place whatever the range.
//   1. S_jj, with the null levels read from the rows and never from a difference of weights, and the refusal of a level
//      that weighs too much against its S_jj (kWeightedSpread).
//   2. The operator, at every width, with private and transposed effects, with and without merged cells.
//   3. The scaled matrix of the joint factor, entry by entry, and its definiteness.
//   4. Weights of one: the operator and the diagonal of unit weights, to rounding.
//   5. The solution, by Jacobi and by the joint factor: the normal equations of the weighted problem on the residuals
//      it returns, in the norm of S's diagonal, and the same bits at every team size.
//   6. Integer weights are rows repeated: the residuals are those of the longer sample.
//   7. The right-hand side of weights far apart (exact_rhs), on integer columns, against the same exact sums.
//   8. The graph, the border and the short block that build_graph gives to the SSOR sweeps, and the residual that their
//      recurrence carries (ssor_residual), with weights and without them, from two to four remaining effects.
// Compile as tests/reduced_pcg_joint_unit.cpp (with src/reduced_schur_escalation.cpp and src/reduced_schur_joint.cpp).

#include "reduced_schur_escalation.hpp"
#include "reduced_schur_joint.hpp"
#include "reduced_schur_pcg.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace {

namespace rp = hdfe::reduced_pcg;
namespace re = hdfe::reduced_pcg::escalation;
namespace in = hdfe::reduced_pcg::internal;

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

struct Design {
    std::string name;
    int n = 0;
    std::vector<std::vector<int>> codes;
    std::vector<int> levels;
    std::vector<double> w;
    std::vector<std::vector<double>> cols;
};

// `units` levels of the eliminated effect with 1 to 6 rows each, the other codes uniform; with `repeat`, some rows
// repeat the codes of the row before; shuffled when asked, so that the geometry sorts them.
Design panel(unsigned seed, int units, const std::vector<int>& others, bool repeat, bool shuffle) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> normal(0.0, 1.0);
    Design d;
    d.codes.resize(1 + others.size());
    d.levels.push_back(units);
    d.levels.insert(d.levels.end(), others.begin(), others.end());
    for (int u = 0; u < units; ++u) {
        const int rows = std::uniform_int_distribution<int>(1, 6)(rng);
        for (int r = 0; r < rows; ++r) {
            const bool same = repeat && r > 0 && rng() % 3 == 0;
            d.codes[0].push_back(u);
            for (std::size_t j = 0; j < others.size(); ++j)
                d.codes[j + 1].push_back(same ? d.codes[j + 1].back() : static_cast<int>(rng() % static_cast<unsigned>(others[j])));
        }
    }
    d.n = static_cast<int>(d.codes[0].size());
    if (shuffle) {
        std::vector<int> order(static_cast<std::size_t>(d.n));
        for (int i = 0; i < d.n; ++i) order[static_cast<std::size_t>(i)] = i;
        std::shuffle(order.begin(), order.end(), rng);
        for (auto& code : d.codes) {
            std::vector<int> moved(code.size());
            for (std::size_t i = 0; i < moved.size(); ++i) moved[i] = code[static_cast<std::size_t>(order[i])];
            code.swap(moved);
        }
    }
    for (int c = 0; c < 3; ++c) {
        std::vector<double> v(static_cast<std::size_t>(d.n));
        for (std::size_t b = 0; b < d.codes.size(); ++b) {
            std::vector<double> effect(static_cast<std::size_t>(d.levels[b]));
            for (double& e : effect) e = normal(rng);
            for (int i = 0; i < d.n; ++i) v[static_cast<std::size_t>(i)] += effect[static_cast<std::size_t>(d.codes[b][static_cast<std::size_t>(i)])];
        }
        for (double& x : v) x += 0.4 * normal(rng) + (c == 2 ? 300.0 : 0.0);
        d.cols.push_back(v);
    }
    return d;
}

enum class Kind { One, Small, Wide, Large, Huge, Beyond };
const char* name_of(Kind kind) {
    return kind == Kind::One ? "one" : kind == Kind::Small ? "1..9" : kind == Kind::Wide ? "2^0..2^18"
         : kind == Kind::Large ? "three 2^20" : kind == Kind::Huge ? "three 2^28" : "three 2^44";
}

void weigh(Design& d, Kind kind, unsigned seed) {
    std::mt19937_64 rng(seed);
    d.w.assign(static_cast<std::size_t>(d.n), 1.0);
    for (double& w : d.w) {
        if (kind == Kind::Small) w = static_cast<double>(1 + rng() % 9);
        if (kind == Kind::Wide) w = std::ldexp(1.0, static_cast<int>(rng() % 19));
    }
    const int power = kind == Kind::Large ? 20 : kind == Kind::Huge ? 28 : kind == Kind::Beyond ? 44 : 0;
    for (int i = 0; power > 0 && i < 3; ++i) d.w[static_cast<std::size_t>(rng() % static_cast<unsigned>(d.n))] = std::ldexp(1.0, power);
}

rp::Config config(int threads) {
    rp::Config c;
    c.threads = threads;
    c.blocks = 48;
    c.atol = c.btol = c.trigger = 1.0e-11;
    c.chat_stop = 1.0e-12;
    c.moment_stop = 1.0e-9;
    c.max_iter = 1500;
    return c;
}

struct Inputs {
    std::vector<const int*> codes;
    std::vector<const double*> cols;
    std::vector<double*> out;
    rp::Problem p;
};

void problem_of(const Design& d, bool weighted, std::vector<std::vector<double>>& residuals, Inputs& inputs) {
    residuals.assign(d.cols.size(), std::vector<double>(static_cast<std::size_t>(d.n), 0.0));
    for (const auto& c : d.codes) inputs.codes.push_back(c.data());
    for (const auto& c : d.cols) inputs.cols.push_back(c.data());
    for (auto& r : residuals) inputs.out.push_back(r.data());
    rp::Problem& p = inputs.p;
    p.n = d.n;
    p.k = static_cast<int>(d.codes.size());
    p.codes = inputs.codes.data();
    p.levels = d.levels.data();
    p.eliminated = 0;
    p.cols = static_cast<int>(d.cols.size());
    p.columns = inputs.cols.data();
    p.residuals = inputs.out.data();
    if (weighted) p.weights = d.w.data();
}

// S and, for each entry, the sum of the absolute values of its terms.
struct Reduced {
    Eigen::MatrixXd s, size;
    std::vector<char> null;
};

Reduced reduced_of(const Design& d, bool weighted) {
    using Wide = __int128;
    std::vector<int> offset{0};
    for (std::size_t b = 1; b < d.levels.size(); ++b) offset.push_back(offset.back() + d.levels[b]);
    const int m = offset.back();
    Reduced out;
    out.s = out.size = Eigen::MatrixXd::Zero(m, m);
    out.null.assign(static_cast<std::size_t>(m), 1);
    std::vector<std::vector<int>> rows(static_cast<std::size_t>(d.levels[0]));
    for (int i = 0; i < d.n; ++i) rows[static_cast<std::size_t>(d.codes[0][static_cast<std::size_t>(i)])].push_back(i);
    for (const auto& segment : rows) {
        std::vector<int> levels;
        Wide whole = 0;
        for (int i : segment) {
            whole += static_cast<Wide>(weighted ? d.w[static_cast<std::size_t>(i)] : 1.0);
            for (std::size_t b = 1; b < d.codes.size(); ++b) levels.push_back(offset[b - 1] + d.codes[b][static_cast<std::size_t>(i)]);
        }
        std::sort(levels.begin(), levels.end());
        levels.erase(std::unique(levels.begin(), levels.end()), levels.end());
        const std::size_t t = levels.size();
        std::vector<Wide> one(t, 0), both(t * t, 0);
        std::vector<int> count(t, 0);
        for (int i : segment) {
            std::vector<std::size_t> at;
            for (std::size_t b = 1; b < d.codes.size(); ++b)
                at.push_back(static_cast<std::size_t>(std::lower_bound(levels.begin(), levels.end(),
                    offset[b - 1] + d.codes[b][static_cast<std::size_t>(i)]) - levels.begin()));
            const Wide w = static_cast<Wide>(weighted ? d.w[static_cast<std::size_t>(i)] : 1.0);
            for (std::size_t a : at) {
                one[a] += w;
                ++count[a];
                for (std::size_t c : at) both[a * t + c] += w;
            }
        }
        for (std::size_t a = 0; a < t; ++a) {
            if (count[a] < static_cast<int>(segment.size())) out.null[static_cast<std::size_t>(levels[a])] = 0;
            for (std::size_t c = 0; c < t; ++c) {
                const double term = static_cast<double>(both[a * t + c] * whole - one[a] * one[c]) / static_cast<double>(whole);
                out.s(levels[a], levels[c]) += term;
                out.size(levels[a], levels[c]) += std::fabs(term);
            }
        }
    }
    return out;
}

struct Built {
    in::Geometry g;
    in::Work work;
    rp::Decline decline = rp::Decline::None;
};

void build(const Design& d, bool weighted, const rp::Config& cfg, int lanes, Built& b) {
    std::vector<std::vector<double>> unused;
    Inputs inputs;
    problem_of(d, weighted, unused, inputs);
    const in::Team team(cfg.threads, cfg.hooks, 8 * cfg.blocks);
    std::size_t bytes = 0;
    b.decline = in::build_geometry(inputs.p, cfg, team, lanes, b.g, &bytes);
    if (b.decline != rp::Decline::None) return;
    const std::size_t W = static_cast<std::size_t>(lanes);
    b.work.priv.allocate(b.g.op_bounds.size() * static_cast<std::size_t>(b.g.small_levels) * W);
    b.work.partials.resize(static_cast<std::size_t>(b.g.nb));
    for (int j = 0; j < b.g.nb; ++j)
        if (b.g.large[static_cast<std::size_t>(j)])
            b.work.partials[static_cast<std::size_t>(j)].allocate(static_cast<std::size_t>(b.g.tr[static_cast<std::size_t>(j)].items) * W);
}

template <int W>
std::vector<double> product(const Design& d, bool weighted, const rp::Config& cfg, const std::vector<double>& x) {
    Built b;
    build(d, weighted, cfg, W, b);
    CHECK(b.decline == rp::Decline::None, "%s: geometry declined", d.name.c_str());
    if (b.decline != rp::Decline::None) return {};
    const in::Team team(cfg.threads, cfg.hooks, 8 * cfg.blocks);
    std::vector<double> out(x.size(), 0.0), T(static_cast<std::size_t>(b.g.L) * W, 0.0);
    in::apply_operator<W>(b.g, team, x.data(), out.data(), T.data(), b.work);
    return out;
}

template <int W>
void check_operator(const Design& d, const Reduced& exact, bool weighted, const rp::Config& cfg, const char* label) {
    const int m = static_cast<int>(exact.s.rows());
    std::mt19937_64 rng(17U + W);
    std::normal_distribution<double> normal(0.0, 1.0);
    std::vector<double> x(static_cast<std::size_t>(m) * W);
    for (double& v : x) v = normal(rng);
    const std::vector<double> out = product<W>(d, weighted, cfg, x);
    if (out.empty()) return;
    // u_c - t_l is a difference of numbers of size |x|, times the weight of the cell.
    std::vector<double> mass(static_cast<std::size_t>(m), 0.0);
    int off = 0;
    for (std::size_t b = 1; b < d.codes.size(); ++b) {
        for (int i = 0; i < d.n; ++i)
            mass[static_cast<std::size_t>(off + d.codes[b][static_cast<std::size_t>(i)])] += weighted ? d.w[static_cast<std::size_t>(i)] : 1.0;
        off += d.levels[b];
    }
    double worst = 0.0;
    for (int w = 0; w < W; ++w) {
        Eigen::VectorXd column(m);
        double top = 0.0;
        for (int i = 0; i < m; ++i) {
            column[i] = x[static_cast<std::size_t>(i) * W + static_cast<std::size_t>(w)];
            top = std::max(top, std::fabs(column[i]));
        }
        const Eigen::VectorXd expected = exact.s * column;
        for (int i = 0; i < m; ++i)
            worst = std::max(worst, std::fabs(out[static_cast<std::size_t>(i) * W + static_cast<std::size_t>(w)] - expected[i]) /
                                        (std::max(1.0, mass[static_cast<std::size_t>(i)]) * top));
    }
    CHECK(worst <= 1.0e-14, "%s: operator off by %.2e of w |x| at width %d", label, worst, W);
}

struct Solved {
    rp::Report rep;
    std::vector<std::vector<double>> res;
};

Solved solve(const Design& d, bool weighted, rp::Config cfg, bool joint) {
    Solved out;
    Inputs inputs;
    problem_of(d, weighted, out.res, inputs);
    re::FactorEscalation engine;
    if (joint) {
        cfg.escalation = &engine;
        cfg.escalation_tol = 1.0e-9;
        cfg.test_joint_force = true;
        cfg.joint_null = true;
    }
    if (!weighted) cfg.moment_stop = 0.0;
    // As the tier does (kPlainWeights, kWeightedPasses).
    if (weighted && *std::max_element(d.w.begin(), d.w.end()) > 65536.0 * *std::min_element(d.w.begin(), d.w.end()))
        cfg.weighted_passes = 6;
    out.rep = rp::solve(inputs.p, cfg);
    if (out.rep.decline == rp::Decline::Joint) {  // as the tier does: the joint factor's attempt starts again without it
        cfg.escalation = nullptr;
        out.rep = rp::solve(inputs.p, cfg);
    }
    return out;
}

// sqrt(sum_j r_j^2 / S_jj) over ||u||_W, with r the weighted sums of the residuals by level; the null levels and the
// eliminated effect on their weights. `rounding` receives the same measure of what the residuals cannot show, one
// rounding of v on every row: with a weight of 2^28 on a level whose S_jj is of a few units, more than the solver leaves.
double normal_equations(const Design& d, const Reduced& exact, const std::vector<double>& v, const std::vector<double>& u,
                        double& rounding) {
    double size = 0.0, total = 0.0, floor = 0.0;
    for (int i = 0; i < d.n; ++i) size += d.w[static_cast<std::size_t>(i)] * u[static_cast<std::size_t>(i)] * u[static_cast<std::size_t>(i)];
    int off = 0;
    for (std::size_t b = 0; b < d.codes.size(); ++b) {
        std::vector<double> sum(static_cast<std::size_t>(d.levels[b]), 0.0), mass(sum.size(), 0.0), last(sum.size(), 0.0);
        for (int i = 0; i < d.n; ++i) {
            const std::size_t level = static_cast<std::size_t>(d.codes[b][static_cast<std::size_t>(i)]);
            sum[level] += d.w[static_cast<std::size_t>(i)] * u[static_cast<std::size_t>(i)];
            mass[level] += d.w[static_cast<std::size_t>(i)];
            last[level] += std::ldexp(d.w[static_cast<std::size_t>(i)] * std::fabs(v[static_cast<std::size_t>(i)]), -52);
        }
        for (std::size_t level = 0; level < sum.size(); ++level) {
            const double scale = b == 0 || exact.null[static_cast<std::size_t>(off) + level]
                ? mass[level] : exact.s(off + static_cast<int>(level), off + static_cast<int>(level));
            if (mass[level] > 0.0) total += sum[level] * sum[level] / scale;
            if (mass[level] > 0.0) floor += last[level] * last[level] / scale;
        }
        if (b > 0) off += d.levels[b];
    }
    rounding = std::sqrt(floor / size);
    return std::sqrt(total / size);
}

void check_design(Design d, Kind kind, unsigned seed) {
    weigh(d, kind, seed);
    const std::string label = d.name + ", weights " + name_of(kind);
    const Reduced exact = reduced_of(d, true), plain = reduced_of(d, false);
    const int m = static_cast<int>(exact.s.rows());
    for (int effects = -1; effects <= 1; ++effects) {
        for (int merge = 0; merge <= 1; ++merge) {
            rp::Config cfg = config(4);
            cfg.force_effect_class = effects;
            cfg.force_merge = merge;
            const std::string at = label + (effects < 0 ? "" : effects == 0 ? ", private" : ", transposed") + (merge ? ", merged" : "");
            Built b;
            build(d, true, cfg, 1, b);
            CHECK(b.decline == rp::Decline::None, "%s: geometry declined", at.c_str());
            if (b.decline != rp::Decline::None) continue;
            double worst = 0.0;
            double scale = 0.0;
            bool nulls = true;
            for (int i = 0; i < m; ++i) {
                nulls = nulls && (b.g.minv[static_cast<std::size_t>(i)] == 0.0) == (exact.null[static_cast<std::size_t>(i)] != 0);
                const double share = exact.null[static_cast<std::size_t>(i)] ? 0.0 : plain.s(i, i) / exact.s(i, i);
                scale = std::max(scale, std::fabs(b.g.level_scale[static_cast<std::size_t>(i)] - share) / std::max(share, 1.0e-300));
                if (!exact.null[static_cast<std::size_t>(i)])
                    worst = std::max(worst, std::fabs(b.g.diag[static_cast<std::size_t>(i)] / exact.s(i, i) - 1.0));
            }
            CHECK(nulls, "%s: null levels", at.c_str());
            CHECK(worst <= 2.0e-15, "%s: S_jj off by %.2e", at.c_str(), worst);
            CHECK(scale <= 1.0e-14, "%s: the scale of the levels off by %.2e", at.c_str(), scale);
            check_operator<1>(d, exact, true, cfg, at.c_str());
            check_operator<2>(d, exact, true, cfg, at.c_str());
            check_operator<4>(d, exact, true, cfg, at.c_str());
            check_operator<8>(d, exact, true, cfg, at.c_str());

            const double delta = std::ldexp(1.0, -30);
            const re::Assembly factor = re::assemble(b.g, delta);
            const int live = factor.a.n;
            CHECK(live > 0, "%s: empty factor", at.c_str());
            Eigen::MatrixXd scaled = Eigen::MatrixXd::Zero(live, live);
            double entry = 0.0;
            for (int column = 0; column < live; ++column)
                for (long long q = factor.a.p[static_cast<std::size_t>(column)]; q < factor.a.p[static_cast<std::size_t>(column) + 1U]; ++q) {
                    const int row = factor.a.i[static_cast<std::size_t>(q)];
                    const int j = factor.reduced_of_live[static_cast<std::size_t>(column)], k = factor.reduced_of_live[static_cast<std::size_t>(row)];
                    const double root = std::sqrt(exact.s(j, j)) * std::sqrt(exact.s(k, k));
                    const double expected = j == k ? 1.0 + delta : exact.s(k, j) / root;
                    entry = std::max(entry, std::fabs(factor.a.x[static_cast<std::size_t>(q)] - expected) /
                                                (j == k ? 1.0 : std::max(1.0, exact.size(k, j) / root)));
                    scaled(row, column) = scaled(column, row) = factor.a.x[static_cast<std::size_t>(q)];
                }
            CHECK(entry <= 4.0e-15, "%s: factor entry off by %.2e", at.c_str(), entry);
            const double least = Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(scaled, Eigen::EigenvaluesOnly).eigenvalues()[0];
            CHECK(least >= 0.5 * delta, "%s: least eigenvalue %.2e against delta %.2e", at.c_str(), least, delta);
        }
    }
    for (int joint = 0; joint <= 1; ++joint) {
        const Solved base = solve(d, true, config(1), joint != 0);
        const char* how = joint ? "joint" : "Jacobi";
        CHECK(base.rep.solved, "%s: %s declined (%s)", label.c_str(), how, rp::decline_name(base.rep.decline));
        if (!base.rep.solved) continue;
        for (std::size_t c = 0; c < d.cols.size(); ++c) {
            double rounding = 0.0;
            const double left = normal_equations(d, exact, d.cols[c], base.res[c], rounding);
            CHECK(left <= 2.0e-9 + 2.0 * rounding, "%s: %s column %zu leaves %.2e of the normal equations", label.c_str(), how, c, left);
        }
        for (int threads : {2, 7, 16}) {
            const Solved other = solve(d, true, config(threads), joint != 0);
            bool same = other.rep.solved && other.rep.iterations == base.rep.iterations;
            for (std::size_t c = 0; same && c < base.res.size(); ++c)
                same = std::memcmp(base.res[c].data(), other.res[c].data(), base.res[c].size() * sizeof(double)) == 0;
            CHECK(same, "%s: %s differs at %d threads", label.c_str(), how, threads);
        }
    }
}

// A level whose weight is beyond kWeightedSpread times its S_jj: the exact ratio decides, whatever the class of the effect.
void check_refusal(Design d, unsigned seed) {
    weigh(d, Kind::Beyond, seed);
    const Reduced exact = reduced_of(d, true);
    double spread = 0.0;
    int off = 0;
    for (std::size_t b = 1; b < d.codes.size(); ++b) {
        std::vector<double> mass(static_cast<std::size_t>(d.levels[b]), 0.0);
        for (int i = 0; i < d.n; ++i) mass[static_cast<std::size_t>(d.codes[b][static_cast<std::size_t>(i)])] += d.w[static_cast<std::size_t>(i)];
        for (std::size_t level = 0; level < mass.size(); ++level)
            if (!exact.null[static_cast<std::size_t>(off) + level])
                spread = std::max(spread, mass[level] / exact.s(off + static_cast<int>(level), off + static_cast<int>(level)));
        off += d.levels[b];
    }
    for (int effects = 0; effects <= 1; ++effects) {
        rp::Config cfg = config(4);
        cfg.force_effect_class = effects;
        Built b;
        build(d, true, cfg, 4, b);
        CHECK(b.decline == (spread > in::kWeightedSpread ? rp::Decline::Weights : rp::Decline::None),
              "%s: spread %.2e gives %s", d.name.c_str(), spread, rp::decline_name(b.decline));
    }
}

// The right-hand side of weights far apart: of columns of integers, sum_l (A_lj W_l - w_lj N_l) / W_l is exact until its
// last division, with A_lj = sum_{i in l,j} w_i v_i and N_l = sum_{i in l} w_i v_i.
template <int W>
void check_right_side(Design d, Kind kind, unsigned seed) {
    using Wide = __int128;
    weigh(d, kind, seed);
    for (auto& column : d.cols)
        for (double& v : column) v = std::nearbyint(std::ldexp(v, 12));
    rp::Config cfg = config(4);
    cfg.weighted_passes = 6;
    Built b;
    build(d, true, cfg, W, b);
    if (b.decline != rp::Decline::None) return;
    std::vector<std::vector<double>> unused;
    Inputs inputs;
    problem_of(d, true, unused, inputs);
    const std::size_t mw = static_cast<std::size_t>(b.g.m) * W, lw = static_cast<std::size_t>(b.g.L) * W;
    std::vector<double> vbar(lw), corr(lw), got(mw), copies(4 * mw + lw), stats(5U * in::kWeightedStats * W);
    double origin[W] = {};
    const double* col[W] = {};
    const int width = std::min(W, inputs.p.cols);
    for (int w = 0; w < width; ++w) col[w] = inputs.cols[static_cast<std::size_t>(w)];
    const in::Team team(cfg.threads, cfg.hooks, 8 * cfg.blocks);
    in::exact_rhs<W>(inputs.p, b.g, team, 4, col, width, origin, vbar.data(), corr.data(), got.data(), copies.data(), stats.data());
    double worst = 0.0, left = 0.0;
    int off = 0;
    for (std::size_t e = 1; e < d.codes.size(); ++e) {
        const std::size_t levels = static_cast<std::size_t>(d.levels[e]), segments = static_cast<std::size_t>(d.levels[0]);
        std::vector<Wide> whole(segments, 0), mass(segments * levels, 0);
        for (int i = 0; i < d.n; ++i) {
            const Wide w = static_cast<Wide>(d.w[static_cast<std::size_t>(i)]);
            whole[static_cast<std::size_t>(d.codes[0][static_cast<std::size_t>(i)])] += w;
            mass[static_cast<std::size_t>(d.codes[0][static_cast<std::size_t>(i)]) * levels + static_cast<std::size_t>(d.codes[e][static_cast<std::size_t>(i)])] += w;
        }
        for (int c = 0; c < width; ++c) {
            std::vector<Wide> all(segments, 0), part(segments * levels, 0);
            for (int i = 0; i < d.n; ++i) {
                const std::size_t l = static_cast<std::size_t>(d.codes[0][static_cast<std::size_t>(i)]);
                const Wide term = static_cast<Wide>(d.w[static_cast<std::size_t>(i)]) * static_cast<Wide>(d.cols[static_cast<std::size_t>(c)][static_cast<std::size_t>(i)]);
                all[l] += term;
                part[l * levels + static_cast<std::size_t>(d.codes[e][static_cast<std::size_t>(i)])] += term;
            }
            for (std::size_t j = 0; j < levels; ++j) {
                double sum = 0.0, size = 0.0;
                for (std::size_t l = 0; l < segments; ++l) {
                    if (whole[l] == 0) continue;
                    const double term = static_cast<double>(part[l * levels + j] * whole[l] - mass[l * levels + j] * all[l]) / static_cast<double>(whole[l]);
                    sum += term;
                    size += std::fabs(term);
                }
                const std::size_t at = (static_cast<std::size_t>(off) + j) * W + static_cast<std::size_t>(c);
                if (size > 0.0) worst = std::max(worst, std::fabs(got[at] - sum) / size);
                left = std::max(left, std::fabs(copies[at] - got[at]));
                for (std::size_t part_at = at + mw; part_at < 4 * mw; part_at += mw) left = std::max(left, std::fabs(copies[part_at]));
            }
        }
        off += d.levels[e];
    }
    CHECK(worst <= 1.0e-14, "%s, weights %s: right-hand side off by %.2e at width %d", d.name.c_str(), name_of(kind), worst, W);
    CHECK(left == 0.0, "%s, weights %s: the copies do not add up to it (%.2e)", d.name.c_str(), name_of(kind), left);
}

// Of the pieces of build_graph for the first remaining effect, each entry against S, and of the residual of the sweeps
// each row against C^-1 (I + L) rhat, with L the strict lower triangle of C S C in the order of the sweeps.
void check_graph(Design d, bool weighted, Kind kind, int merge, unsigned seed) {
    if (weighted) weigh(d, kind, seed);
    const std::string at = d.name + (weighted ? std::string(", weights ") + name_of(kind) : ", no weights") + (merge ? ", merged" : "");
    const Reduced exact = reduced_of(d, weighted);
    rp::Config cfg = config(4);
    cfg.force_merge = merge;
    cfg.memory_budget = std::size_t{1} << 30;
    Built b;
    build(d, weighted, cfg, 2, b);
    CHECK(b.decline == rp::Decline::None, "%s: geometry declined", at.c_str());
    if (b.decline != rp::Decline::None) return;
    in::Geometry& g = b.g;
    CHECK(g.large.front() != 0 && g.small_list.size() + 1U == static_cast<std::size_t>(g.nb), "%s: one large effect expected", at.c_str());
    if (g.large.front() == 0 || g.small_list.size() + 1U != static_cast<std::size_t>(g.nb)) return;
    // What build_geometry counts for the automatic candidate (from 4096 levels on).
    std::vector<std::vector<int>> levels(static_cast<std::size_t>(d.levels[0]));
    for (int i = 0; i < d.n; ++i) levels[static_cast<std::size_t>(d.codes[0][static_cast<std::size_t>(i)])].push_back(d.codes[1][static_cast<std::size_t>(i)]);
    long long pairs = 0;
    for (auto& own : levels) {
        std::sort(own.begin(), own.end());
        own.erase(std::unique(own.begin(), own.end()), own.end());
        if (own.size() > 1) pairs += static_cast<long long>(own.size());
    }
    g.graph_large = 0;
    g.split_pair_cells = pairs;
    const in::Team team(cfg.threads, cfg.hooks, 8 * cfg.blocks);
    rp::Report rep;
    std::unique_ptr<in::Split> split;
    const rp::SplitReason built = in::build_graph(g, cfg, team, rep, split);
    CHECK(built == rp::kSplitUsed && split != nullptr, "%s: build_graph refused (%s)", at.c_str(), rp::split_reason_name(built));
    if (split == nullptr) return;
    const int m = split->m_L, t = split->t;
    double border = 0.0, block = 0.0, large = 0.0;
    auto off_by = [&](double value, int i, int j) { return std::fabs(value - exact.s(i, j)) / std::max(1.0, exact.size(i, j)); };
    for (int f = 0; f < m; ++f)
        for (int s = 0; s < t; ++s)
            border = std::max(border, off_by(split->border[static_cast<std::size_t>(f) * static_cast<std::size_t>(t) + static_cast<std::size_t>(s)], f, split->short_at[s]));
    for (int s = 0; s < t; ++s)
        for (int u = 0; u < t; ++u)
            if (s != u) block = std::max(block, off_by(split->short_block[static_cast<std::size_t>(s) * static_cast<std::size_t>(t) + static_cast<std::size_t>(u)], split->short_at[s], split->short_at[u]));
    Eigen::MatrixXd graph = Eigen::MatrixXd::Zero(m, m);
    for (int l = 0; l < g.L; ++l)
        for (int x = split->g2.cell_ptr[l]; x < split->g2.cell_ptr[l + 1]; ++x)
            for (int y = split->g2.cell_ptr[l]; y < split->g2.cell_ptr[l + 1]; ++y)
                if (x != y) graph(split->g2.cc[0][x], split->g2.cc[0][y]) -= split->g2.cw[x] * split->g2.cw[y] * g.seg_inv[static_cast<std::size_t>(l)];
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < m; ++j)
            if (i != j) large = std::max(large, off_by(graph(i, j), i, j));
    CHECK(border <= 2.0e-14, "%s: border off by %.2e", at.c_str(), border);
    CHECK(block <= 1.0e-14, "%s: short block off by %.2e", at.c_str(), block);
    CHECK(large <= 2.0e-14, "%s: large block off by %.2e", at.c_str(), large);

    in::Ssor sweeps;
    const char* why = in::build_ssor(g, *split, cfg, team, 2, rep, sweeps);
    CHECK(std::string(why) == "ready", "%s: build_ssor refused (%s)", at.c_str(), why);
    if (std::string(why) != "ready") return;
    const int n = g.m;
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> normal(0.0, 1.0);
    std::vector<double> x(static_cast<std::size_t>(n) * 2U), got(x.size(), 0.0);
    for (double& v : x) v = normal(rng);
    in::ssor_residual<2>(sweeps, x.data(), got.data());
    double worst = 0.0;
    for (int i = 0; i < n; ++i) {
        const double own = sweeps.scale[static_cast<std::size_t>(i)];
        for (int w = 0; w < 2; ++w) {
            double sum = x[static_cast<std::size_t>(i) * 2U + static_cast<std::size_t>(w)], size = std::fabs(sum);
            for (int j = 0; j < i; ++j) {
                const double entry = own * exact.s(sweeps.original[static_cast<std::size_t>(i)], sweeps.original[static_cast<std::size_t>(j)]) *
                                     sweeps.scale[static_cast<std::size_t>(j)] * x[static_cast<std::size_t>(j) * 2U + static_cast<std::size_t>(w)];
                sum += entry;
                size += std::fabs(entry);
            }
            worst = std::max(worst, std::fabs(got[static_cast<std::size_t>(i) * 2U + static_cast<std::size_t>(w)] * own - (own > 0.0 ? sum : 0.0)) / size);
        }
    }
    CHECK(worst <= 2.0e-14, "%s: residual of the sweeps off by %.2e", at.c_str(), worst);
}

// Weights of one against the functions of unit weights, and integer weights against repeated rows.
void check_equivalents(Design d, unsigned seed) {
    weigh(d, Kind::One, seed);
    const Reduced exact = reduced_of(d, false);
    rp::Config cfg = config(4);
    std::vector<double> x(static_cast<std::size_t>(exact.s.rows()) * 4);
    std::mt19937_64 rng(seed);
    for (double& v : x) v = std::normal_distribution<double>(0.0, 1.0)(rng);
    const std::vector<double> plain = product<4>(d, false, cfg, x), ones = product<4>(d, true, cfg, x);
    double worst = 0.0, top = 0.0;
    for (std::size_t i = 0; i < plain.size() && i < ones.size(); ++i) {
        worst = std::max(worst, std::fabs(plain[i] - ones[i]));
        top = std::max(top, std::fabs(plain[i]));
    }
    CHECK(worst <= 1.0e-14 * top, "%s: weights of one differ by %.2e of %.2e", d.name.c_str(), worst, top);

    weigh(d, Kind::Small, seed);
    Design longer = d;
    for (auto& code : longer.codes) code.clear();
    for (auto& column : longer.cols) column.clear();
    std::vector<int> first(static_cast<std::size_t>(d.n));
    for (int i = 0; i < d.n; ++i) {
        first[static_cast<std::size_t>(i)] = static_cast<int>(longer.codes[0].size());
        for (int copy = 0; copy < static_cast<int>(d.w[static_cast<std::size_t>(i)]); ++copy) {
            for (std::size_t b = 0; b < d.codes.size(); ++b) longer.codes[b].push_back(d.codes[b][static_cast<std::size_t>(i)]);
            for (std::size_t c = 0; c < d.cols.size(); ++c) longer.cols[c].push_back(d.cols[c][static_cast<std::size_t>(i)]);
        }
    }
    longer.n = static_cast<int>(longer.codes[0].size());
    const Solved weighted = solve(d, true, config(4), true), repeated = solve(longer, false, config(4), true);
    CHECK(weighted.rep.solved && repeated.rep.solved, "%s: repeated rows declined", d.name.c_str());
    if (!weighted.rep.solved || !repeated.rep.solved) return;
    for (std::size_t c = 0; c < d.cols.size(); ++c) {
        double gap = 0.0, size = 0.0;
        for (int i = 0; i < d.n; ++i) {
            gap = std::max(gap, std::fabs(weighted.res[c][static_cast<std::size_t>(i)] -
                                          repeated.res[c][static_cast<std::size_t>(first[static_cast<std::size_t>(i)])]));
            size = std::max(size, std::fabs(weighted.res[c][static_cast<std::size_t>(i)]));
        }
        CHECK(gap <= 1.0e-10 * size, "%s: repeated rows differ by %.2e of %.2e in column %zu", d.name.c_str(), gap, size, c);
    }
}

}  // namespace

int main() {
    const std::vector<std::vector<int>> others = {{12}, {15, 4}, {9, 7, 5}, {8, 6, 5, 3}};
    unsigned seed = 1;
    for (const auto& levels : others) {
        for (int form = 0; form < 4; ++form) {
            Design d = panel(100U + seed, 60, levels, (form & 1) != 0, (form & 2) != 0);
            d.name = std::to_string(1 + levels.size()) + " effects" + (form & 1 ? ", repeated cells" : "") + (form & 2 ? ", shuffled" : "");
            for (Kind kind : {Kind::One, Kind::Small, Kind::Wide, Kind::Large, Kind::Huge}) check_design(d, kind, ++seed);
            for (Kind kind : {Kind::Small, Kind::Large, Kind::Huge}) {
                check_right_side<1>(d, kind, ++seed);
                check_right_side<4>(d, kind, seed);
            }
            check_refusal(d, ++seed);
            check_equivalents(d, ++seed);
        }
    }
    // Enough cells for the class of each effect (is_large): the first remaining one by its transpose, the others private.
    for (const auto& levels : std::vector<std::vector<int>>{{60, 5}, {60, 5, 4}, {60, 5, 4, 3}}) {
        for (int form = 0; form < 4; ++form) {
            Design d = panel(500U + seed, 2400, levels, (form & 1) != 0, (form & 2) != 0);
            // Few units with two levels of the first effect, as where the sweeps are used.
            for (int i = 1; i < d.n; ++i)
                if (form < 2 && d.codes[0][static_cast<std::size_t>(i)] == d.codes[0][static_cast<std::size_t>(i) - 1U] && d.codes[0][static_cast<std::size_t>(i)] % 4 != 0)
                    d.codes[1][static_cast<std::size_t>(i)] = d.codes[1][static_cast<std::size_t>(i) - 1U];
            d.name = "graph, " + std::to_string(1 + levels.size()) + " effects" + (form & 1 ? ", repeated cells" : "") + (form & 2 ? ", shuffled" : "");
            for (int merge = 0; merge <= 1; ++merge) {
                check_graph(d, false, Kind::One, merge, ++seed);
                // The sweeps take weights up to 2^16 apart (Config::weighted_passes == 1), and the short block, a difference
                // of sums, is formed for those.
                for (Kind kind : {Kind::Small, Kind::Wide}) check_graph(d, true, kind, merge, ++seed);
            }
        }
    }
    std::printf("reduced_pcg_weights_unit: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
