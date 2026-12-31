// The dense part of the joint factor (src/reduced_schur_border.hpp, 24dec2026) against Eigen's steps on the same
// triangle, on synthetic matrices only:
//   1. the ordering, the column counts, nnz(L) and flops are the same, and L has the same rows in every column;
//   2. the entries of L and the pivots agree to a few units of rounding, and so do the solutions;
//   3. teams of 1, 2, 3 and 8 give the same bits;
//   4. an indefinite matrix and a zero pivot get the same refusal, and a border below the smallest size, or one whose
//      rows are nearly empty, goes to Eigen's steps.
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

namespace re = hdfe::reduced_pcg::escalation;

static long long checks = 0, failures = 0;
#define CHECK(ok, ...)                          \
    do {                                        \
        ++checks;                               \
        if (!(ok)) {                            \
            ++failures;                         \
            std::printf("FAIL %s:%d ", __FILE__, __LINE__); \
            std::printf(__VA_ARGS__);           \
            std::printf("\n");                  \
        }                                       \
    } while (0)

struct Design {
    const char* name;
    int light, heavy;     // sparse nodes and dense ones
    double fill;          // share of the light nodes each dense one touches
    int links;            // links of a light node to earlier ones
    int components;       // of the light part
    bool heavy_first;     // the dense nodes are the first ones of the matrix (the last otherwise)
    double shift;         // added to the dominant diagonal, relative
};

// The upper triangle (rows increasing, the diagonal last) of a symmetric matrix, diagonally dominant when shift > 0.
static re::UpperCsc make(const Design& d, unsigned seed) {
    std::mt19937_64 gen(seed);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    const int n = d.light + d.heavy;
    std::vector<std::vector<std::pair<int, double>>> column(static_cast<std::size_t>(n));
    std::vector<double> off(static_cast<std::size_t>(n), 0.0);
    auto at = [&](int node) { return d.heavy_first ? (node < d.light ? node + d.heavy : node - d.light) : node; };
    auto put = [&](int a, int b, double x) {
        const int i = std::min(at(a), at(b)), j = std::max(at(a), at(b));
        for (const auto& e : column[static_cast<std::size_t>(j)])
            if (e.first == i) return;
        column[static_cast<std::size_t>(j)].push_back({i, x});
        off[static_cast<std::size_t>(i)] += std::fabs(x);
        off[static_cast<std::size_t>(j)] += std::fabs(x);
    };
    for (int i = 0; i < d.light; ++i) {
        const int block = std::max(1, d.light / d.components), first = i / block * block;
        for (int k = 0; k < d.links && i > first; ++k) {
            const int near = std::max(first, i - 1 - static_cast<int>(u(gen) * 40.0));
            put(near, i, -u(gen));
        }
    }
    for (int h = 0; h < d.heavy; ++h) {
        for (int i = 0; i < d.light; ++i)
            if (u(gen) < d.fill) put(i, d.light + h, -u(gen) * 0.1);
        for (int k = 0; k < h; ++k)
            if (u(gen) < 0.8) put(d.light + k, d.light + h, 0.3 - u(gen));
    }
    re::UpperCsc a;
    a.n = n;
    a.p.assign(1, 0);
    for (int j = 0; j < n; ++j) {
        auto& c = column[static_cast<std::size_t>(j)];
        std::sort(c.begin(), c.end());
        for (const auto& e : c) {
            a.i.push_back(e.first);
            a.x.push_back(e.second);
        }
        a.i.push_back(j);
        a.x.push_back(off[static_cast<std::size_t>(j)] * (1.0 + d.shift) + (d.shift > 0.0 ? 1e-6 : 0.0));
        a.p.push_back(static_cast<long long>(a.i.size()));
    }
    return a;
}

struct Made {
    re::FactorResult result;
    std::unique_ptr<re::Factor> factor;
    std::vector<int> p, i;
    std::vector<double> x, d;
};

static Made factor(const re::UpperCsc& a, bool border, int threads, int min_tail) {
    Made m;
    re::Constants c;
    c.dense_border = border;
    c.border_min_tail = min_tail;
    m.result = re::factor_matrix(a, nullptr, m.factor, c, threads);
    if (m.result.ok) {
        m.factor->lower(m.p, m.i, m.x);
        m.d = m.factor->pivots();
    }
    return m;
}

template <class T>
static bool same_bits(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0);
}

int main() {
    const Design designs[] = {
        {"years", 6000, 20, 0.9, 2, 1, false, 1e-3},       {"years, first", 6000, 20, 0.9, 2, 1, true, 1e-3},
        {"months", 5000, 177, 0.6, 1, 3, false, 1e-6},     {"months, first", 5000, 177, 0.6, 1, 3, true, 1e-6},
        {"one word", 3000, 64, 0.7, 2, 1, false, 1e-4},    {"one word and one", 3000, 65, 0.7, 2, 1, false, 1e-4},
        {"many blocks", 2500, 300, 0.5, 1, 1, false, 1e-3}, {"components", 8000, 24, 0.5, 1, 400, false, 1e-3},
        {"no light links", 4000, 16, 0.8, 0, 1, false, 1e-3}, {"eight", 4000, 8, 0.7, 3, 1, false, 1e-3},
    };
    unsigned seed = 1;
    for (const Design& d : designs)
        for (int round = 0; round < 3; ++round, ++seed) {
            const re::UpperCsc a = make(d, seed);
            const Made old = factor(a, false, 1, 1);
            CHECK(old.result.ok, "%s/%u: Eigen's steps refused (%s)", d.name, seed, old.result.why);
            CHECK(old.result.sizes.dense == d.heavy, "%s/%u: %d dense nodes, %d expected", d.name, seed,
                  old.result.sizes.dense, d.heavy);
            Made first;
            for (const int threads : {1, 2, 3, 8}) {
                Made now = factor(a, true, threads, 1);
                CHECK(now.result.ok, "%s/%u/%d: refused (%s)", d.name, seed, threads, now.result.why);
                if (!now.result.ok || !old.result.ok) continue;
                if (threads == 1) {
                    CHECK(now.factor->live_of_new() == old.factor->live_of_new(), "%s/%u: order", d.name, seed);
                    CHECK(now.factor->counts() == old.factor->counts(), "%s/%u: counts", d.name, seed);
                    CHECK(now.result.sizes.nnz_l == old.result.sizes.nnz_l && now.result.sizes.flops == old.result.sizes.flops,
                          "%s/%u: sizes", d.name, seed);
                    CHECK(now.p == old.p && now.i == old.i, "%s/%u: rows of L", d.name, seed);
                    double most = 0.0, scale = 0.0, pivot = 0.0;
                    for (std::size_t e = 0; e < old.x.size() && e < now.x.size(); ++e) {
                        most = std::max(most, std::fabs(now.x[e] - old.x[e]));
                        scale = std::max(scale, std::fabs(old.x[e]));
                    }
                    for (std::size_t e = 0; e < old.d.size(); ++e)
                        pivot = std::max(pivot, std::fabs(now.d[e] - old.d[e]) / old.d[e]);
                    const double limit = 1e-11;
                    CHECK(most <= limit * std::max(1.0, scale), "%s/%u: L differs by %.2e (largest %.2e)", d.name, seed, most, scale);
                    CHECK(pivot <= limit, "%s/%u: a pivot differs by %.2e", d.name, seed, pivot);
                    std::vector<double> b(static_cast<std::size_t>(a.n)), y(b.size()), z(b.size());
                    for (std::size_t e = 0; e < b.size(); ++e) b[e] = std::sin(static_cast<double>(e) * 0.7);
                    old.factor->solve_live(b.data(), y.data());
                    now.factor->solve_live(b.data(), z.data());
                    double gap = 0.0, size = 0.0;
                    for (std::size_t e = 0; e < b.size(); ++e) {
                        gap = std::max(gap, std::fabs(y[e] - z[e]));
                        size = std::max(size, std::fabs(y[e]));
                    }
                    CHECK(gap <= limit * size, "%s/%u: solutions differ by %.2e of %.2e", d.name, seed, gap, size);
                    if (round == 0)
                        std::printf("%-18s n=%d dense=%d nnz=%lld L=%.1e pivots=%.1e solution=%.1e\n", d.name, a.n,
                                    now.result.sizes.dense, now.result.sizes.nnz_l, most, pivot, gap / size);
                    first = std::move(now);
                } else {
                    CHECK(same_bits(first.x, now.x) && same_bits(first.d, now.d) && first.i == now.i,
                          "%s/%u: a team of %d changes bits", d.name, seed, threads);
                }
            }
        }
    for (unsigned round = 0; round < 3; ++round) {  // indefinite: refused by both
        const re::UpperCsc a = make({"indefinite", 3000, 20, 0.8, 2, 1, false, -0.4}, 50 + round);
        const Made old = factor(a, false, 1, 1), now = factor(a, true, 3, 1);
        CHECK(!old.result.ok && !now.result.ok && std::string(old.result.why) == now.result.why, "indefinite: %s against %s",
              now.result.why, old.result.why);
    }
    {   // A zero pivot: the same refusal, before the border and in it.
        Design d{"zero", 2000, 12, 0.9, 1, 1, false, 1e-3};
        for (const int where : {0, d.light + 3}) {
            re::UpperCsc a = make(d, 77);
            for (int j = 0; j < a.n; ++j)
                for (long long q = a.p[static_cast<std::size_t>(j)]; q < a.p[static_cast<std::size_t>(j) + 1U]; ++q)
                    if (j == where || a.i[static_cast<std::size_t>(q)] == where) a.x[static_cast<std::size_t>(q)] = 0.0;
            const Made old = factor(a, false, 1, 1), now = factor(a, true, 3, 1);
            CHECK(!old.result.ok && !now.result.ok && std::string(old.result.why) == now.result.why &&
                      old.result.step == now.result.step,
                  "zero pivot at %d: %s against %s", where, now.result.why, old.result.why);
        }
    }
    {   // Eigen's steps, bit for bit, when the border is too small or too empty.
        const Design few{"few", 3000, 7, 0.9, 2, 1, false, 1e-3};
        const re::UpperCsc a = make(few, 5);
        const Made old = factor(a, false, 1, 1), now = factor(a, true, 3, 1);
        CHECK(old.result.ok && now.result.ok && same_bits(old.x, now.x) && same_bits(old.d, now.d), "seven dense nodes");
        const Design tail{"short", 900, 20, 0.9, 2, 1, false, 1e-3};
        const re::UpperCsc b = make(tail, 6);
        const Made old_b = factor(b, false, 1, 1024), now_b = factor(b, true, 3, 1024);
        CHECK(old_b.result.ok && now_b.result.ok && same_bits(old_b.x, now_b.x), "900 nodes before the border");
        const Design empty{"empty", 200000, 12, 0.03, 1, 1, false, 1e-3};
        const re::UpperCsc c = make(empty, 7);
        const Made old_c = factor(c, false, 1, 1), now_c = factor(c, true, 3, 1);
        CHECK(old_c.result.ok && now_c.result.ok && same_bits(old_c.x, now_c.x) && now_c.result.sizes.dense == 12,
              "a border with one place in thirty taken");
    }
    std::printf("%lld checks, %lld failures\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
