// The columns of the short effects assembled by blocks (src/reduced_schur_short.hpp, 24dec2026) against the general
// passes (assemble() without constants), on synthetic panels only: a long effect and one to three short ones, in every
// order of the effects, with repeated cells (merged or not), short levels with gaps, null levels of both kinds, unit
// weights and weights from alike to 2^30 apart:
//   1. the same places (p and i), and every value of the scaled triangle within a few units of rounding;
//   2. the same bits on teams of 1, 2, 3 and 8;
//   3. the general passes when the shape is another one: two long effects, too few cells, the switch off.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "reduced_schur_escalation.hpp"
#include "reduced_schur_pcg.hpp"

namespace rp = hdfe::reduced_pcg;
namespace re = hdfe::reduced_pcg::escalation;

static long long checks = 0, failures = 0;
#define CHECK(ok, ...)                                      \
    do {                                                    \
        ++checks;                                           \
        if (!(ok)) {                                        \
            ++failures;                                     \
            std::printf("FAIL %s:%d ", __FILE__, __LINE__); \
            std::printf(__VA_ARGS__);                       \
            std::printf("\n");                              \
        }                                                   \
    } while (0)

struct Panel {
    const char* name;
    int workers, firms;
    std::vector<int> shorts;  // levels of the short effects
    double move;              // chance of a new firm from one row to the next
    double gap;               // chance that a row is missing
    double twice;             // chance that a row is repeated
    bool nulls;               // a year, and a firm, that hold every row of their workers
};

struct Data {
    int n = 0;
    std::vector<std::vector<int>> codes;  // workers, firms, shorts...
    std::vector<int> levels;
    std::vector<double> weights;
};

static Data make(const Panel& p, int spread, unsigned seed) {
    std::mt19937_64 gen(seed);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    Data d;
    d.codes.resize(2U + p.shorts.size());
    d.levels = {p.workers, p.firms};
    for (const int m : p.shorts) d.levels.push_back(m);
    const int years = p.shorts[0];
    for (int i = 0; i < p.workers; ++i) {
        const bool closed = p.nulls && i % 97 == 0;  // these workers only have rows in the last year and firm
        int firm = static_cast<int>(u(gen) * (p.firms - 1));
        const int from = years > 24 ? static_cast<int>(u(gen) * (years / 2)) : 0;
        const int to = closed ? 4 : std::min(years - (p.nulls ? 1 : 0), from + 30);
        for (int t = closed ? 0 : from; t < to; ++t) {
            if (u(gen) < p.gap) continue;
            if (u(gen) < p.move) firm = std::min(p.firms - 2, std::max(0, firm + static_cast<int>(u(gen) * 9.0) - 4));
            for (int copy = 0; copy < (u(gen) < p.twice ? 2 : 1); ++copy) {
                d.codes[0].push_back(i);
                d.codes[1].push_back(closed ? p.firms - 1 : firm);
                d.codes[2].push_back(closed ? years - 1 : t);
                for (std::size_t q = 1; q < p.shorts.size(); ++q) d.codes[2U + q].push_back(static_cast<int>(u(gen) * p.shorts[q]));
            }
        }
    }
    d.n = static_cast<int>(d.codes[0].size());
    if (spread > 0) {
        d.weights.resize(static_cast<std::size_t>(d.n));
        for (double& w : d.weights) w = spread == 1 ? std::exp(u(gen)) : std::ldexp(1.0 + u(gen), static_cast<int>(u(gen) * spread));
    }
    return d;
}

static rp::Config config(bool merge, bool weighted) {
    rp::Config c;
    c.threads = 4;
    c.force_merge = merge ? 1 : 0;
    if (weighted) c.weighted_passes = 6;
    return c;
}

// The geometry with worker 0 eliminated and the other effects in the given order.
static rp::Decline build(const Data& d, const std::vector<int>& order, bool merge, rp::internal::Geometry& g) {
    std::vector<const int*> codes{d.codes[0].data()};
    std::vector<int> levels{d.levels[0]};
    for (const int e : order) {
        codes.push_back(d.codes[static_cast<std::size_t>(e)].data());
        levels.push_back(d.levels[static_cast<std::size_t>(e)]);
    }
    std::vector<double> column(static_cast<std::size_t>(d.n), 1.0), out(column.size());
    const double* in = column.data();
    double* res = out.data();
    rp::Problem p;
    p.n = d.n;
    p.k = static_cast<int>(codes.size());
    p.codes = codes.data();
    p.levels = levels.data();
    p.eliminated = 0;
    p.cols = 1;
    p.columns = &in;
    p.residuals = &res;
    if (!d.weights.empty()) p.weights = d.weights.data();
    const rp::Config cfg = config(merge, !d.weights.empty());
    const rp::internal::Team team(cfg.threads, cfg.hooks, 8 * cfg.blocks);
    std::size_t bytes = 0;
    return rp::internal::build_geometry(p, cfg, team, 1, g, &bytes);
}

static re::Constants constants() {
    re::Constants c;
    c.short_min_cells = 1;
    return c;
}

int main() {
    const std::vector<Panel> panels = {
        {"years", 6000, 700, {10}, 0.5, 0.1, 0.0, false},
        {"years, one firm a row", 5000, 900, {10}, 1.0, 0.0, 0.0, false},
        {"months", 4000, 800, {60}, 0.05, 0.3, 0.1, false},
        {"repeated cells", 6000, 700, {8}, 0.3, 0.2, 0.4, true},
        {"years and regions", 6000, 700, {10, 12}, 0.4, 0.1, 0.2, true},
        {"three short", 6000, 900, {9, 7, 5}, 0.4, 0.1, 0.1, true},
    };
    unsigned seed = 1;
    double worst[2] = {0.0, 0.0};
    for (const Panel& p : panels)
        for (const int spread : {0, 1, 12, 30}) {
            const Data d = make(p, spread, seed++);
            std::vector<int> order;
            for (int e = 1; e < static_cast<int>(d.codes.size()); ++e) order.push_back(e);
            do {
                for (const bool merge : {false, true}) {
                    rp::internal::Geometry g;
                    const rp::Decline status = build(d, order, merge, g);
                    std::string at = std::string(p.name) + (merge ? ", merged" : "") + ", weights 2^" + std::to_string(spread) + ", order";
                    for (const int e : order) at += " " + std::to_string(e);
                    CHECK(status == rp::Decline::None, "%s: no geometry", at.c_str());
                    if (status != rp::Decline::None) continue;
                    const double delta = std::ldexp(1.0, -30);
                    const re::Constants c = constants();
                    const re::Assembly old = re::assemble(g, delta);
                    re::Assembly first;
                    for (const int threads : {1, 2, 3, 8}) {
                        re::Assembly now = re::assemble(g, delta, &c, threads);
                        CHECK(now.short_columns, "%s: the general passes were used", at.c_str());
                        if (threads == 1) {
                            CHECK(now.a.p == old.a.p && now.a.i == old.a.i, "%s: other places", at.c_str());
                            CHECK(now.sizes.upper == old.sizes.upper && now.sizes.pairs == old.sizes.pairs, "%s: sizes", at.c_str());
                            double most = 0.0;
                            for (std::size_t e = 0; e < old.a.x.size() && e < now.a.x.size(); ++e)
                                most = std::max(most, std::fabs(now.a.x[e] - old.a.x[e]));
                            worst[spread > 0] = std::max(worst[spread > 0], most);
                            CHECK(most <= 1.0e-13, "%s: a value differs by %.2e", at.c_str(), most);
                            first = std::move(now);
                        } else {
                            CHECK(now.a.i == first.a.i && now.a.x.size() == first.a.x.size() &&
                                      std::memcmp(now.a.x.data(), first.a.x.data(), now.a.x.size() * sizeof(double)) == 0,
                                  "%s: a team of %d changes bits", at.c_str(), threads);
                        }
                    }
                }
            } while (std::next_permutation(order.begin(), order.end()));
        }
    {   // Other shapes go to the general passes, bit for bit.
        const Data d = make({"two long", 6000, 700, {600}, 0.5, 0.95, 0.0, false}, 0, 99);
        const Data e = make(panels[0], 0, 98);
        for (int which = 0; which < 3; ++which) {
            rp::internal::Geometry g;
            CHECK(build(which == 0 ? d : e, {1, 2}, false, g) == rp::Decline::None, "shape %d: no geometry", which);
            re::Constants c = constants();
            if (which == 1) c.short_min_cells = 1LL << 18;
            if (which == 2) c.short_columns = false;
            const re::Assembly old = re::assemble(g, 1e-9), now = re::assemble(g, 1e-9, &c, 3);
            CHECK(!now.short_columns && now.a.p == old.a.p && now.a.i == old.a.i && now.a.x == old.a.x, "shape %d", which);
        }
    }
    std::printf("largest difference: %.2e with counts, %.2e with weights\n%lld checks, %lld failures\n", worst[0], worst[1], checks, failures);
    return failures == 0 ? 0 : 1;
}
