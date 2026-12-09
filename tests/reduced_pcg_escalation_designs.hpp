#ifndef XHDFE_TESTS_REDUCED_PCG_ESCALATION_DESIGNS_HPP
#define XHDFE_TESTS_REDUCED_PCG_ESCALATION_DESIGNS_HPP
// P2a: the synthetic systems of the design brief (Verifications/perf_sergio_20261121/briefs/
// P2_ESCALATION_DESIGN.md, item 10), shared by tests/reduced_pcg_escalation_unit.cpp (step 1)
// and tests/reduced_pcg_escalation_restart_unit.cpp (step 2). Codes only; fixed seeds.

#include <random>
#include <string>
#include <vector>

namespace escalation_designs {

struct Design {
    std::string name;
    int n = 0;
    std::vector<std::vector<int>> codes;  // k arrays of n
    std::vector<int> levels;
    int eliminated = 0;
    int force_merge = -1;
};

Design finish(Design d) {
    d.n = static_cast<int>(d.codes[0].size());
    return d;
}

// e = worker (code 0), one retained effect firm (code 1): a worker per edge (a, b) with rows
// at a and at b; `mult` extra rows at each end (cells with multiplicities when merged).
void edge(Design& d, int& worker, int a, int b, int mult = 1) {
    for (int r = 0; r < mult; ++r) {
        d.codes[0].push_back(worker);
        d.codes[1].push_back(a);
        d.codes[0].push_back(worker);
        d.codes[1].push_back(b);
    }
    ++worker;
}

Design star(int leaves) {
    Design d;
    d.name = "star";
    d.codes.assign(2, {});
    int w = 0;
    for (int i = 1; i <= leaves; ++i) edge(d, w, 0, i, 1 + (i % 3 == 0));
    d.levels = {w, leaves + 1};
    return finish(d);
}

Design chain(int length) {
    Design d;
    d.name = "chain";
    d.codes.assign(2, {});
    int w = 0;
    for (int i = 0; i + 1 < length; ++i) edge(d, w, i, i + 1);
    d.levels = {w, length};
    return finish(d);
}

Design k4_chain(int groups) {
    Design d;
    d.name = "k4_bridges";
    d.codes.assign(2, {});
    int w = 0;
    for (int g = 0; g < groups; ++g) {
        for (int a = 0; a < 4; ++a)
            for (int b = a + 1; b < 4; ++b) edge(d, w, 4 * g + a, 4 * g + b);
        if (g + 1 < groups) edge(d, w, 4 * g + 3, 4 * (g + 1));
    }
    d.levels = {w, 4 * groups};
    return finish(d);
}

Design subdivided_kn(int corners) {
    Design d;
    d.name = "subdivided_kn";
    d.codes.assign(2, {});
    int w = 0, mid = corners;
    for (int a = 0; a < corners; ++a)
        for (int b = a + 1; b < corners; ++b) {
            edge(d, w, a, mid);
            edge(d, w, mid, b);
            ++mid;
        }
    d.levels = {w, mid};
    return finish(d);
}

// e = worker, retained firm, year and age with age = year - firm + 9: the vector
// (u_firm = f, u_year = -t, u_age = a - 9) is in the kernel of D2 (a multi-way dependence).
Design multiway(unsigned seed, int workers) {
    Design d;
    d.name = "multiway";
    d.codes.assign(4, {});
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<int> fd(0, 9), td(0, 11), rows(2, 5);
    for (int w = 0; w < workers; ++w) {
        const int r = rows(rng);
        for (int k = 0; k < r; ++k) {
            const int f = fd(rng), t = td(rng);
            d.codes[0].push_back(w);
            d.codes[1].push_back(f);
            d.codes[2].push_back(t);
            d.codes[3].push_back(t - f + 9);
        }
    }
    d.levels = {workers, 10, 12, 21};
    return finish(d);
}

// e = worker, retained firm and industry (firm nested in industry: industry = firm / 10).
Design nested(unsigned seed, int workers) {
    Design d;
    d.name = "nested";
    d.codes.assign(3, {});
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<int> fd(0, 79), rows(2, 4);
    for (int w = 0; w < workers; ++w) {
        const int r = rows(rng);
        for (int k = 0; k < r; ++k) {
            const int f = fd(rng);
            d.codes[0].push_back(w);
            d.codes[1].push_back(f);
            d.codes[2].push_back(f / 10);
        }
    }
    d.levels = {workers, 80, 8};
    return finish(d);
}

// Two chains with no worker in common, and a third block that is a K4.
Design disconnected() {
    Design d;
    d.name = "disconnected";
    d.codes.assign(2, {});
    int w = 0;
    for (int i = 0; i + 1 < 40; ++i) edge(d, w, i, i + 1);
    for (int i = 40; i + 1 < 90; ++i) edge(d, w, i, i + 1);
    for (int a = 90; a < 94; ++a)
        for (int b = a + 1; b < 94; ++b) edge(d, w, a, b);
    d.levels = {w, 94};
    return finish(d);
}

// A panel with structurally null firms (every worker of firm f works only there) and cells
// with multiplicities (repeated worker-firm-year rows), merged; three effects.
Design null_levels(unsigned seed) {
    Design d;
    d.name = "null_levels";
    d.codes.assign(3, {});
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<int> fd(0, 59), yd(0, 6);
    int w = 0;
    for (; w < 400; ++w) {
        const int home = fd(rng);
        for (int r = 0; r < 4; ++r) {
            const int f = (r == 3 && w % 3 == 0) ? fd(rng) : home;
            const int y = (w + r) % 7;
            for (int rep = 0; rep < 1 + (r == 1); ++rep) {
                d.codes[0].push_back(w);
                d.codes[1].push_back(f);
                d.codes[2].push_back(y);
            }
        }
    }
    // Firms 60..64: each with its own workers only, every row of the worker in one year cell.
    for (int f = 60; f < 65; ++f)
        for (int k = 0; k < 3; ++k, ++w)
            for (int r = 0; r < 2; ++r) {
                d.codes[0].push_back(w);
                d.codes[1].push_back(f);
                d.codes[2].push_back(yd(rng) * 0 + 3);
            }
    d.levels = {w, 65, 7};
    d.force_merge = 1;
    return finish(d);
}

// A worker-firm-year panel (as in tests/reduced_pcg_chat_stop_unit.cpp), sorted by worker.
Design panel(unsigned seed, int workers, int firms, double mobility, int merge) {
    Design d;
    d.name = merge == 0 ? "panel_unmerged" : "panel_merged";
    d.codes.assign(3, {});
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<int> rd(2, 6), fd(0, firms - 1), sd(0, 8);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    for (int w = 0; w < workers; ++w) {
        const int r = rd(rng), home = fd(rng), s = sd(rng);
        for (int k = 0; k < r; ++k) {
            d.codes[0].push_back(w);
            d.codes[1].push_back(u(rng) < mobility ? fd(rng) : home);
            d.codes[2].push_back(s + k);
        }
    }
    d.levels = {workers, firms, 14};
    d.force_merge = merge;
    return finish(d);
}

}  // namespace escalation_designs

#endif
