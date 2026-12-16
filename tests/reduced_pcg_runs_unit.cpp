// Package F, hypothesis 1 (15dec2026; Verifications/pos_2420_20261214/f/ of the worktree pos-2420-meses-20261215):
// the geometry of the employment runs and the reduced operator's product through them (src/reduced_schur_runs.hpp),
// against the explicit product by observation in long double and against the tier's own cell product
// (apply_operator), and the recurrence that applies it (rp::solve with Config::runs: run_group_runs), on synthetic
// panels:
//   - the three centring panels of the Astra's probe of round 09 (two firm components, gaps and repeated rows, and
//     disjoint month components; directions shifted by 2^40 on one component), with the global references that
//     the probe showed to fail, to prove the panels exercise the hazard;
//   - the counterexample of round 13 (h = (0, 2^54, 0, 1) over two disjoint month components), exact values;
//   - gaps, repeated and decreasing months, returns to the same firm, workers without a change, firms with one
//     worker, permuted month codes, disconnected components, non-operator segments;
//   - the admission by levels (round 17, Q5): 64, 65, 180, 256 and 257 months, two short effects, the effects in
//     the inverse order; the grid at the exact threshold of the engine's class of the firm effect (3 072 firms: private,
//     then transposed after one observation less), the product on both sides;
//   - symmetry, energy (the centred curvature against the reference) and directions constant on each component
//     (exact zero), zero lanes; lanes 1, 2 and 4 bit for bit those of 8;
//   - the same bits with teams of 1, 2, 8, 16, 24 and 48 threads; the cost and memory refusals;
//   - the recurrence on the periodic grids of round 13 (the joint factor's probe closes with "budget"): compressed
//     products after the 6th direction, agreement with the recurrence of today, the same bits across teams; the same
//     bits as the recurrence of today when it enters the copy and never compresses (failed reservation, no room,
//     inadmissible levels); every injected failure after several compressed products, with the exact count kept
//     apart from the Report, and the report at the admission kept for the optimisation log;
//   - round 19, the limit of the sums (the product keeps one double per sum: the decision of 15dec2026, in the
//     header): the Astra's mixed kernel of S's null space inside one time component (p_F = (0, -H, -1),
//     p_T = (0, H, 0, 1), three workers, twice) and the kernel of the month differences, documented: what the product
//     gives at H = 2^54 (the Astra's q_F = (1/2, 0, -1/2) and curvature 1/2 per copy), the largest H = 2^k up to
//     which it gives exact zeros, and what the cell product gives on the same directions and with shifts of 2^40; a
//     random family of such directions (one time component, magnitudes 2^0 to 2^52), its departures from zero kept
//     at the rounding scale; both kernels inside round 17's grid on months 4 to 255 (admitted by levels, the probe
//     at "budget"), with the recurrence against today's; and the admission's boundaries (remaining 16, 8 R = C_op,
//     maxiter 3000 and 2999);
//   - round 19, section 3: a failure during each reservation of the admission (every allocation in turn, through the
//     global allocation functions this test replaces); the exits inside the copy with the runs applied (Zero, Span,
//     Test1 and Chat in one group, a false Chat candidate after the admission, a replacement at every step); and the
//     admission at the late probe (12), the first compressed product at 13.
// Built with the production flags (-O3 -ffast-math ... -march=native, OpenMP); CMake target
// xhdfe_reduced_pcg_runs_unit (with src/reduced_schur_escalation.cpp, src/reduced_schur_joint.cpp,
// src/reduced_schur_runs.cpp and Eigen).

#include "reduced_schur_escalation.hpp"
#include "reduced_schur_runs.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <limits>
#include <memory>
#include <new>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

// Round 19, section 3 (a failure during each reservation of the admission): this test replaces the global allocation
// functions. Outside a window armed by reservation_failures() they only allocate (malloc, posix_memalign) and free;
// inside it they count the allocations and deallocations of the calling thread and make the n-th allocation throw
// std::bad_alloc. The admission allocates only on the calling thread, before its parallel regions. POSIX hosts only
// (as tests/reduced_pcg_buffer_alloc_contract.cpp): on Windows the replacement is not compiled and the case is skipped.
#if !defined(_WIN32)
#define RUNS_UNIT_ALLOC_HOOK 1
namespace runs_unit_alloc {
thread_local bool armed = false;
thread_local long long countdown = 0;  // > 0: the allocation that brings it to zero throws
thread_local long long allocations = 0;
thread_local long long deallocations = 0;

void* take(std::size_t size, std::size_t align) {
    if (armed) {
        ++allocations;
        if (countdown > 0 && --countdown == 0) throw std::bad_alloc();
    }
    if (size == 0) size = 1;
    void* block = nullptr;
    if (align <= alignof(std::max_align_t)) {
        block = std::malloc(size);
    } else if (posix_memalign(&block, align, size) != 0) {
        block = nullptr;
    }
    if (block == nullptr) throw std::bad_alloc();
    return block;
}

void give(void* block) noexcept {
    if (block == nullptr) return;
    if (armed) ++deallocations;
    std::free(block);
}
}  // namespace runs_unit_alloc

void* operator new(std::size_t size) { return runs_unit_alloc::take(size, 0); }
void* operator new[](std::size_t size) { return runs_unit_alloc::take(size, 0); }
void* operator new(std::size_t size, std::align_val_t align) {
    return runs_unit_alloc::take(size, static_cast<std::size_t>(align));
}
void* operator new[](std::size_t size, std::align_val_t align) {
    return runs_unit_alloc::take(size, static_cast<std::size_t>(align));
}
void* operator new(std::size_t size, const std::nothrow_t&) noexcept {
    try {
        return runs_unit_alloc::take(size, 0);
    } catch (...) {
        return nullptr;
    }
}
void* operator new[](std::size_t size, const std::nothrow_t&) noexcept {
    try {
        return runs_unit_alloc::take(size, 0);
    } catch (...) {
        return nullptr;
    }
}
void* operator new(std::size_t size, std::align_val_t align, const std::nothrow_t&) noexcept {
    try {
        return runs_unit_alloc::take(size, static_cast<std::size_t>(align));
    } catch (...) {
        return nullptr;
    }
}
void* operator new[](std::size_t size, std::align_val_t align, const std::nothrow_t&) noexcept {
    try {
        return runs_unit_alloc::take(size, static_cast<std::size_t>(align));
    } catch (...) {
        return nullptr;
    }
}
void operator delete(void* block) noexcept { runs_unit_alloc::give(block); }
void operator delete[](void* block) noexcept { runs_unit_alloc::give(block); }
void operator delete(void* block, std::size_t) noexcept { runs_unit_alloc::give(block); }
void operator delete[](void* block, std::size_t) noexcept { runs_unit_alloc::give(block); }
void operator delete(void* block, std::align_val_t) noexcept { runs_unit_alloc::give(block); }
void operator delete[](void* block, std::align_val_t) noexcept { runs_unit_alloc::give(block); }
void operator delete(void* block, std::size_t, std::align_val_t) noexcept { runs_unit_alloc::give(block); }
void operator delete[](void* block, std::size_t, std::align_val_t) noexcept { runs_unit_alloc::give(block); }
void operator delete(void* block, const std::nothrow_t&) noexcept { runs_unit_alloc::give(block); }
void operator delete[](void* block, const std::nothrow_t&) noexcept { runs_unit_alloc::give(block); }
void operator delete(void* block, std::align_val_t, const std::nothrow_t&) noexcept { runs_unit_alloc::give(block); }
void operator delete[](void* block, std::align_val_t, const std::nothrow_t&) noexcept { runs_unit_alloc::give(block); }
#endif

namespace rp = hdfe::reduced_pcg;
namespace ri = hdfe::reduced_pcg::internal;
namespace re = hdfe::reduced_pcg::escalation;

namespace {

int failures = 0;
int checks = 0;

void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok) {
        ++failures;
        std::printf("FAIL %s\n", what.c_str());
    }
}

struct Rng {
    std::uint64_t s;
    explicit Rng(std::uint64_t seed) : s(seed) {}
    std::uint64_t next() {
        std::uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    double uniform() { return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0); }
    int below(int n) { return static_cast<int>(next() % static_cast<std::uint64_t>(n)); }
    int between(int lo, int hi) { return lo + below(hi - lo + 1); }  // inclusive
};

// Rows grouped by worker in increasing worker order (the order inside a worker is the panel's).
struct Panel {
    std::string name;
    std::vector<int> worker, firm, month;
    int L = 0, F = 0, T = 0;
    void add(int i, int f, int t) {
        worker.push_back(i);
        firm.push_back(f);
        month.push_back(t);
    }
};

// The tier's objects for a panel: the problem, the geometry (never merged) and the team.
struct Built {
    rp::Problem p;
    std::vector<const int*> codes;
    std::vector<int> levels;
    ri::Geometry g;
    bool ok = false;
};

void build(const Panel& pn, int blocks, Built& b, bool month_first = false) {
    b.codes = month_first ? std::vector<const int*>{pn.worker.data(), pn.month.data(), pn.firm.data()}
                          : std::vector<const int*>{pn.worker.data(), pn.firm.data(), pn.month.data()};
    b.levels = month_first ? std::vector<int>{pn.L, pn.T, pn.F} : std::vector<int>{pn.L, pn.F, pn.T};
    b.p.n = static_cast<int>(pn.worker.size());
    b.p.k = 3;
    b.p.codes = b.codes.data();
    b.p.levels = b.levels.data();
    b.p.eliminated = 0;
    rp::Config cfg;
    cfg.threads = 4;
    cfg.blocks = blocks;
    cfg.force_merge = 0;
    ri::Team team(cfg.threads, cfg.hooks, 8 * blocks);
    std::size_t bytes = 0;
    b.ok = ri::build_geometry(b.p, cfg, team, 8, b.g, &bytes) == rp::Decline::None;
}

constexpr int W = 8;

// The explicit product by observation in long double, every worker centred on its first row (a constant of the
// worker, which (I - P1) removes): out (m x W, interleaved). Also the energy sum_o e_o^2 per lane. As written
// (RPCG_EXACT_FP), whatever the flags of the build.
RPCG_EXACT_FP void reference(const Panel& pn, const ri::Geometry& g, int offF, int offT, const double* in,
                             std::vector<long double>& out, std::vector<long double>& energy) {
    RPCG_EXACT_FP_BODY
    out.assign(static_cast<std::size_t>(g.m) * W, 0.0L);
    energy.assign(W, 0.0L);
    const int n = static_cast<int>(pn.worker.size());
    int o0 = 0;
    while (o0 < n) {
        int o1 = o0;
        while (o1 < n && pn.worker[static_cast<std::size_t>(o1)] == pn.worker[static_cast<std::size_t>(o0)]) ++o1;
        const int fa = pn.firm[static_cast<std::size_t>(o0)], ta = pn.month[static_cast<std::size_t>(o0)];
        for (int w = 0; w < W; ++w) {
            std::vector<long double> y(static_cast<std::size_t>(o1 - o0));
            long double sum = 0.0L;
            for (int o = o0; o < o1; ++o) {
                const int f = pn.firm[static_cast<std::size_t>(o)], t = pn.month[static_cast<std::size_t>(o)];
                const long double v =
                    (static_cast<long double>(in[static_cast<std::size_t>(offF + f) * W + w]) -
                     static_cast<long double>(in[static_cast<std::size_t>(offF + fa) * W + w])) +
                    (static_cast<long double>(in[static_cast<std::size_t>(offT + t) * W + w]) -
                     static_cast<long double>(in[static_cast<std::size_t>(offT + ta) * W + w]));
                y[static_cast<std::size_t>(o - o0)] = v;
                sum += v;
            }
            const long double mean = sum / static_cast<long double>(o1 - o0);
            for (int o = o0; o < o1; ++o) {
                const long double e = y[static_cast<std::size_t>(o - o0)] - mean;
                out[static_cast<std::size_t>(offF + pn.firm[static_cast<std::size_t>(o)]) * W + w] += e;
                out[static_cast<std::size_t>(offT + pn.month[static_cast<std::size_t>(o)]) * W + w] += e;
                energy[static_cast<std::size_t>(w)] += e * e;
            }
        }
        o0 = o1;
    }
}

// The tier's cell product (apply_operator), with the workspace solve() gives it.
void full_product(const ri::Geometry& g, const ri::Team& team, const double* in, double* out) {
    ri::Work work;
    work.prefetch_cells = 48;
    const int op_parts = static_cast<int>(g.op_bounds.size()) - 1;
    work.priv.allocate(static_cast<std::size_t>(op_parts) * static_cast<std::size_t>(g.small_levels) * W);
    work.partials.resize(static_cast<std::size_t>(g.nb));
    for (int j = 0; j < g.nb; ++j)
        if (g.large[static_cast<std::size_t>(j)])
            work.partials[static_cast<std::size_t>(j)].allocate(static_cast<std::size_t>(g.tr[static_cast<std::size_t>(j)].items) * W);
    work.units.allocate((static_cast<std::size_t>(g.m) / ri::kVectorUnit + 1U) * 8U * W);
    ri::Buffer<double> T;
    T.allocate(static_cast<std::size_t>(g.L) * W);
    ri::apply_operator<W>(g, team, in, out, T.data(), work);
}

// Per lane: ||a - ref||_2 / ||ref||_2 (0 when both vanish, infinity when only ref does).
std::vector<double> lane_errors(const double* a, const std::vector<long double>& ref, int m) {
    std::vector<double> e(W, 0.0);
    for (int w = 0; w < W; ++w) {
        long double num = 0.0L, den = 0.0L;
        for (int i = 0; i < m; ++i) {
            const long double r = ref[static_cast<std::size_t>(i) * W + w];
            const long double d = static_cast<long double>(a[static_cast<std::size_t>(i) * W + w]) - r;
            num += d * d;
            den += r * r;
        }
        e[static_cast<std::size_t>(w)] = den > 0.0L ? static_cast<double>(std::sqrt(num / den))
                                                    : (num > 0.0L ? INFINITY : 0.0);
    }
    return e;
}

// Components by brute force on the rows (independent of the header): firms joined through workers, months joined
// through workers; the smallest code of each component.
void brute_components(const Panel& pn, std::vector<int>& firm_root, std::vector<int>& month_root) {
    std::vector<int> fp(static_cast<std::size_t>(pn.F)), mp(static_cast<std::size_t>(pn.T));
    for (int f = 0; f < pn.F; ++f) fp[static_cast<std::size_t>(f)] = f;
    for (int t = 0; t < pn.T; ++t) mp[static_cast<std::size_t>(t)] = t;
    const int n = static_cast<int>(pn.worker.size());
    int o0 = 0;
    while (o0 < n) {
        int o1 = o0;
        while (o1 < n && pn.worker[static_cast<std::size_t>(o1)] == pn.worker[static_cast<std::size_t>(o0)]) ++o1;
        for (int o = o0 + 1; o < o1; ++o) {
            ri::runs_detail::unite(fp.data(), pn.firm[static_cast<std::size_t>(o0)], pn.firm[static_cast<std::size_t>(o)]);
            ri::runs_detail::unite(mp.data(), pn.month[static_cast<std::size_t>(o0)], pn.month[static_cast<std::size_t>(o)]);
        }
        o0 = o1;
    }
    firm_root.resize(static_cast<std::size_t>(pn.F));
    month_root.resize(static_cast<std::size_t>(pn.T));
    for (int f = 0; f < pn.F; ++f) firm_root[static_cast<std::size_t>(f)] = ri::runs_detail::find_root(fp.data(), f);
    for (int t = 0; t < pn.T; ++t) month_root[static_cast<std::size_t>(t)] = ri::runs_detail::find_root(mp.data(), t);
}

// The structure against the rows: runs, transpose, month counts, components.
void check_structure(const Panel& pn, const Built& b, const ri::Runs& u) {
    const ri::Geometry& g = b.g;
    const std::string tag = pn.name + " structure: ";
    // runs by brute force over the operator segments
    long long R = 0;
    long long cells = 0;
    std::vector<long long> mc(static_cast<std::size_t>(pn.T), 0);
    bool runs_ok = true;
    for (int s = 0; s < g.L_op; ++s) {
        const int l = g.op_seg[static_cast<std::size_t>(s)];
        const int c0 = g.cell_ptr[l], c1 = g.cell_ptr[l + 1];
        cells += c1 - c0;
        int r = u.seg_ptr[static_cast<std::size_t>(s)];
        int start = c0;
        for (int c = c0; c < c1; ++c) {
            ++mc[static_cast<std::size_t>(pn.month[static_cast<std::size_t>(c)])];
            const bool cont = c > c0 && pn.firm[static_cast<std::size_t>(c)] == pn.firm[static_cast<std::size_t>(c) - 1U] &&
                              pn.month[static_cast<std::size_t>(c)] == pn.month[static_cast<std::size_t>(c) - 1U] + 1;
            if (c > c0 && !cont) {
                runs_ok = runs_ok && u.run_firm[static_cast<std::size_t>(r)] == pn.firm[static_cast<std::size_t>(start)] &&
                          u.run_begin[static_cast<std::size_t>(r)] == pn.month[static_cast<std::size_t>(start)] &&
                          u.run_end[static_cast<std::size_t>(r)] == pn.month[static_cast<std::size_t>(c) - 1U] + 1;
                ++r;
                ++R;
                start = c;
            }
        }
        runs_ok = runs_ok && u.run_firm[static_cast<std::size_t>(r)] == pn.firm[static_cast<std::size_t>(start)] &&
                  u.run_begin[static_cast<std::size_t>(r)] == pn.month[static_cast<std::size_t>(start)] &&
                  u.run_end[static_cast<std::size_t>(r)] == pn.month[static_cast<std::size_t>(c1) - 1U] + 1;
        ++r;
        ++R;
        runs_ok = runs_ok && r == u.seg_ptr[static_cast<std::size_t>(s) + 1U];
    }
    check(R == u.R, tag + "R " + std::to_string(u.R) + " brute " + std::to_string(R));
    check(runs_ok, tag + "every run matches its cells");
    check(cells == g.C_op, tag + "cells of the operator segments");
    bool counts_ok = true;
    for (int t = 0; t < pn.T; ++t)
        counts_ok = counts_ok && u.month_count[static_cast<std::size_t>(t)] == static_cast<double>(mc[static_cast<std::size_t>(t)]);
    check(counts_ok, tag + "month counts");
    // the transpose: each run once, increasing within each firm, at its firm
    std::vector<int> seen(static_cast<std::size_t>(u.R), 0);
    bool tr_ok = u.firm_ptr[static_cast<std::size_t>(u.F)] == u.R;
    for (int f = 0; f < u.F && tr_ok; ++f)
        for (int a = u.firm_ptr[static_cast<std::size_t>(f)]; a < u.firm_ptr[static_cast<std::size_t>(f) + 1U]; ++a) {
            const int r = u.firm_run[static_cast<std::size_t>(a)];
            tr_ok = tr_ok && u.run_firm[static_cast<std::size_t>(r)] == f && seen[static_cast<std::size_t>(r)]++ == 0 &&
                    (a == u.firm_ptr[static_cast<std::size_t>(f)] || u.firm_run[static_cast<std::size_t>(a) - 1U] < r);
        }
    check(tr_ok, tag + "firm transpose");
    // items cover each firm's list in order
    bool items_ok = true;
    for (int f = 0; f < u.F && items_ok; ++f) {
        int at = u.firm_ptr[static_cast<std::size_t>(f)];
        for (int it = u.item_ptr[static_cast<std::size_t>(f)]; it < u.item_ptr[static_cast<std::size_t>(f) + 1U]; ++it) {
            items_ok = items_ok && u.item_firm[static_cast<std::size_t>(it)] == f && u.item_begin[static_cast<std::size_t>(it)] == at &&
                       u.item_end[static_cast<std::size_t>(it)] > at;
            at = u.item_end[static_cast<std::size_t>(it)];
        }
        items_ok = items_ok && at == u.firm_ptr[static_cast<std::size_t>(f) + 1U];
    }
    check(items_ok, tag + "items");
    // components: over the operator segments only (a non-operator segment has one tuple and joins nothing)
    Panel op = pn;
    op.worker.clear();
    op.firm.clear();
    op.month.clear();
    for (int s = 0; s < g.L_op; ++s) {
        const int l = g.op_seg[static_cast<std::size_t>(s)];
        for (int c = g.cell_ptr[l]; c < g.cell_ptr[l + 1]; ++c)
            op.add(pn.worker[static_cast<std::size_t>(c)], pn.firm[static_cast<std::size_t>(c)], pn.month[static_cast<std::size_t>(c)]);
    }
    std::vector<int> fr, mr;
    brute_components(op, fr, mr);
    bool comp_ok = true;
    for (int f = 0; f < u.F; ++f) comp_ok = comp_ok && u.anchor[static_cast<std::size_t>(u.offF + f)] == u.offF + fr[static_cast<std::size_t>(f)];
    for (int t = 0; t < u.T; ++t) comp_ok = comp_ok && u.month_anchor[static_cast<std::size_t>(t)] == mr[static_cast<std::size_t>(t)];
    check(comp_ok, tag + "components and anchors");
    // stretches: a run never crosses one
    bool st_ok = true;
    for (int r = 0; r < u.R; ++r)
        for (int t = u.run_begin[static_cast<std::size_t>(r)] + 1; t < u.run_end[static_cast<std::size_t>(r)]; ++t)
            st_ok = st_ok && u.stretch[static_cast<std::size_t>(t)] == 0;
    check(st_ok, tag + "no run crosses a stretch");
}

struct Directions {
    std::vector<double> p;  // m x W
};

// The lanes: 0 integers / 1024; 1 the same shifted by `shift` on the second firm component (and minus on the second
// month component when two exist); 2 mixed magnitudes; 3 constant on each component (the null space); 4 zero;
// 5 shifted by 2^20; 6 large; 7 small.
Directions directions(const Built& b, const ri::Runs& u, std::uint64_t seed, double shift) {
    Rng rng(seed);
    Directions d;
    const int m = b.g.m;
    d.p.assign(static_cast<std::size_t>(m) * W, 0.0);
    // component index by anchor, for the shifts and the null lane
    std::map<int, int> firm_comp, month_comp;
    for (int f = 0; f < u.F; ++f) firm_comp.emplace(u.anchor[static_cast<std::size_t>(u.offF + f)], static_cast<int>(firm_comp.size()));
    for (int t = 0; t < u.T; ++t) month_comp.emplace(u.month_anchor[static_cast<std::size_t>(t)], static_cast<int>(month_comp.size()));
    std::vector<double> fc_value(firm_comp.size()), mc_value(month_comp.size());
    for (auto& v : fc_value) v = static_cast<double>(rng.between(-4096, 4096)) / 64.0;
    for (auto& v : mc_value) v = static_cast<double>(rng.between(-4096, 4096)) / 64.0;
    for (int i = 0; i < m; ++i) {
        const bool is_firm = i >= u.offF && i < u.offF + u.F;
        const int level = is_firm ? i - u.offF : i - u.offT;
        const int comp = is_firm ? firm_comp[u.anchor[static_cast<std::size_t>(i)]]
                                 : month_comp[u.month_anchor[static_cast<std::size_t>(level)]];
        const double base = static_cast<double>(rng.between(-2048, 2048)) / 1024.0;
        double* row = d.p.data() + static_cast<std::size_t>(i) * W;
        row[0] = base;
        row[1] = base + ((comp % 2 == 1) ? (is_firm ? shift : -shift) : 0.0);
        row[2] = (rng.uniform() - 0.5) * std::pow(10.0, rng.between(-3, 3));
        row[3] = is_firm ? fc_value[static_cast<std::size_t>(comp)] : mc_value[static_cast<std::size_t>(comp)];
        row[4] = 0.0;
        row[5] = base + ((comp % 2 == 1) ? 1048576.0 : 0.0);
        row[6] = (rng.uniform() - 0.5) * 1.0e6;
        row[7] = (rng.uniform() - 0.5) * 1.0e-6;
    }
    return d;
}

struct ProductResult {
    std::vector<double> runs_error, full_error;
    double null_max = 0.0, zero_max = 0.0;
};

ProductResult check_product(const Panel& pn, const Built& b, const ri::Runs& u, const ri::Team& team, double shift,
                            double tolerance, bool expect_full_close) {
    const std::string tag = pn.name + " product: ";
    ri::RunsWork work;
    ri::reserve_runs_work(u, W, work);
    const Directions d = directions(b, u, 20261215ULL + static_cast<std::uint64_t>(pn.worker.size()), shift);
    const int m = b.g.m;
    std::vector<double> q(static_cast<std::size_t>(m) * W, -7.0), qf(static_cast<std::size_t>(m) * W, -7.0);
    ri::apply_runs<W>(u, b.g, team, d.p.data(), q.data(), work);
    full_product(b.g, team, d.p.data(), qf.data());
    std::vector<long double> ref, energy;
    reference(pn, b.g, u.offF, u.offT, d.p.data(), ref, energy);
    ProductResult res;
    res.runs_error = lane_errors(q.data(), ref, m);
    res.full_error = lane_errors(qf.data(), ref, m);
    for (int i = 0; i < m; ++i) {
        res.null_max = std::max(res.null_max, std::fabs(q[static_cast<std::size_t>(i) * W + 3]));
        res.zero_max = std::max(res.zero_max, std::fabs(q[static_cast<std::size_t>(i) * W + 4]));
    }
    for (int w : {0, 1, 2, 5, 6, 7})
        check(res.runs_error[static_cast<std::size_t>(w)] <= tolerance,
              tag + "lane " + std::to_string(w) + " runs error " + std::to_string(res.runs_error[static_cast<std::size_t>(w)]));
    if (expect_full_close)
        for (int w : {0, 2, 6, 7})
            check(res.full_error[static_cast<std::size_t>(w)] <= tolerance,
                  tag + "lane " + std::to_string(w) + " cell product error " + std::to_string(res.full_error[static_cast<std::size_t>(w)]));
    check(res.null_max == 0.0, tag + "constant on each component gives exact zero");
    check(res.zero_max == 0.0, tag + "zero lane gives exact zero");
    // energy: the centred curvature against the reference
    std::vector<double> buffer((static_cast<std::size_t>(m) / ri::kVectorUnit + 1U) * W);
    double sigma[W];
    ri::runs_curvature<W>(u, team, buffer.data(), d.p.data(), q.data(), sigma);
    for (int w : {0, 1, 2, 5, 6, 7}) {
        const long double e = energy[static_cast<std::size_t>(w)];
        const double rel = e > 0.0L ? static_cast<double>(std::fabs(static_cast<long double>(sigma[w]) - e) / e) : std::fabs(sigma[w]);
        check(rel <= 1.0e3 * tolerance && sigma[w] >= 0.0,
              tag + "lane " + std::to_string(w) + " energy " + std::to_string(rel));
    }
    check(sigma[3] == 0.0 && sigma[4] == 0.0, tag + "curvature of the null and the zero lane");
    // symmetry: x'(S y) = y'(S x), x lane 0 and y lane 2 (moved to lane 0 of a second direction)
    {
        std::vector<double> x(static_cast<std::size_t>(m) * W, 0.0), y(static_cast<std::size_t>(m) * W, 0.0);
        for (int i = 0; i < m; ++i) {
            x[static_cast<std::size_t>(i) * W] = d.p[static_cast<std::size_t>(i) * W + 0];
            y[static_cast<std::size_t>(i) * W] = d.p[static_cast<std::size_t>(i) * W + 2];
        }
        std::vector<double> sx(static_cast<std::size_t>(m) * W), sy(static_cast<std::size_t>(m) * W);
        ri::apply_runs<W>(u, b.g, team, x.data(), sx.data(), work);
        ri::apply_runs<W>(u, b.g, team, y.data(), sy.data(), work);
        long double a = 0.0L, c = 0.0L, na = 0.0L, nb = 0.0L;
        for (int i = 0; i < m; ++i) {
            a += static_cast<long double>(x[static_cast<std::size_t>(i) * W]) * sy[static_cast<std::size_t>(i) * W];
            c += static_cast<long double>(y[static_cast<std::size_t>(i) * W]) * sx[static_cast<std::size_t>(i) * W];
            na += std::fabs(static_cast<long double>(x[static_cast<std::size_t>(i) * W]) * sy[static_cast<std::size_t>(i) * W]);
            nb += std::fabs(static_cast<long double>(y[static_cast<std::size_t>(i) * W]) * sx[static_cast<std::size_t>(i) * W]);
        }
        const double rel = static_cast<double>(std::fabs(a - c) / std::max(std::max(na, nb), 1.0e-300L));
        check(rel <= 1.0e-12, tag + "symmetry " + std::to_string(rel));
    }
    return res;
}

// The Astra's serial product of round 09 (his numpy prototype), with his two global references, for the
// demonstration that the centring panels exercise the hazard: mode 0 local (as the header, other summation order),
// 1 global firm reference (firm 0), 2 global month reference (month 0); every mode has the prototype's one global
// prefix over the months (round 13). Double, as written (RPCG_EXACT_FP): compiled with the build's fast-math flags
// the same code lost the centring (n (x - y) distributed into n x - n y; 9.7e-6 on the shifted lane of the first
// panel, run 1 of this test), which is why the header's kernels are RPCG_EXACT_FP.
RPCG_EXACT_FP void astra_product(const Panel& pn, const ri::Geometry& g, const ri::Runs& u, const double* in, int mode,
                                 double* out) {
    RPCG_EXACT_FP_BODY
    (void)pn;
    const int offF = u.offF, offT = u.offT, T = u.T;
    std::fill(out, out + static_cast<std::size_t>(g.m) * W, 0.0);
    for (int w = 0; w < W; ++w) {
        std::vector<double> h(static_cast<std::size_t>(T)), H(static_cast<std::size_t>(T) + 1U, 0.0);
        for (int t = 0; t < T; ++t) {
            const int ref = mode == 2 ? 0 : u.month_anchor[static_cast<std::size_t>(t)];
            h[static_cast<std::size_t>(t)] = in[static_cast<std::size_t>(offT + t) * W + w] - in[static_cast<std::size_t>(offT + ref) * W + w];
        }
        // the prefix: global (modes 0-3 as the prototype) or restarted per stretch (not used here)
        for (int t = 0; t < T; ++t) H[static_cast<std::size_t>(t) + 1U] = H[static_cast<std::size_t>(t)] + h[static_cast<std::size_t>(t)];
        std::vector<double> diff(static_cast<std::size_t>(T) + 1U, 0.0);
        for (int s = 0; s < g.L_op; ++s) {
            const int l = g.op_seg[static_cast<std::size_t>(s)];
            const int r0 = u.seg_ptr[static_cast<std::size_t>(s)], r1 = u.seg_ptr[static_cast<std::size_t>(s) + 1U];
            const int f0 = mode == 1 ? 0 : u.run_firm[static_cast<std::size_t>(r0)];
            double acc = 0.0;
            for (int r = r0; r < r1; ++r) {
                const int a = u.run_begin[static_cast<std::size_t>(r)], e = u.run_end[static_cast<std::size_t>(r)];
                const double dd = in[static_cast<std::size_t>(offF + u.run_firm[static_cast<std::size_t>(r)]) * W + w] -
                                  in[static_cast<std::size_t>(offF + f0) * W + w];
                acc += static_cast<double>(e - a) * dd + (H[static_cast<std::size_t>(e)] - H[static_cast<std::size_t>(a)]);
            }
            const double mean = acc * g.seg_inv[static_cast<std::size_t>(l)];
            for (int r = r0; r < r1; ++r) {
                const int a = u.run_begin[static_cast<std::size_t>(r)], e = u.run_end[static_cast<std::size_t>(r)];
                const int f = u.run_firm[static_cast<std::size_t>(r)];
                const double dd = in[static_cast<std::size_t>(offF + f) * W + w] - in[static_cast<std::size_t>(offF + f0) * W + w];
                const double v = dd - mean;
                out[static_cast<std::size_t>(offF + f) * W + w] += static_cast<double>(e - a) * v +
                                                                  (H[static_cast<std::size_t>(e)] - H[static_cast<std::size_t>(a)]);
                diff[static_cast<std::size_t>(a)] += v;
                diff[static_cast<std::size_t>(e)] -= v;
            }
        }
        double run = 0.0;
        for (int t = 0; t < T; ++t) {
            run += diff[static_cast<std::size_t>(t)];
            out[static_cast<std::size_t>(offT + t) * W + w] = u.month_count[static_cast<std::size_t>(t)] * h[static_cast<std::size_t>(t)] + run;
        }
    }
}

// The Astra's case generator of round 09 (makecase), with this file's generator of numbers: L workers of two
// groups (parity), each in its group's half of the firms; `separate`: each group in its own half of the months;
// `broken`: about 1.2 % of the months skipped and 1.3 % of the rows repeated.
Panel astra_case(std::uint64_t seed, bool broken, bool separate, int L = 768, int F = 96, int T = 180) {
    Rng rng(seed);
    Panel pn;
    pn.name = std::string("astra_r09") + (broken ? "_broken" : "") + (separate ? "_separate" : "");
    pn.L = L;
    pn.F = F;
    pn.T = T;
    const int span = separate ? T / 2 : T;
    for (int i = 0; i < L; ++i) {
        const int g = i % 2;
        const int n = rng.between(10, span);
        const int month = rng.between(0, span - n) + (separate ? g * T / 2 : 0);
        int firm = g * F / 2 + (i / 2) % (F / 2);
        for (int t = month; t < month + n; ++t) {
            if (t != month && rng.uniform() < 0.017) firm = g * F / 2 + rng.below(F / 2);
            if (broken && t != month && rng.uniform() < 0.012) continue;
            pn.add(i, firm, t);
            if (broken && rng.uniform() < 0.013) pn.add(i, firm, t);
        }
    }
    return pn;
}

// Random panel: workers with 1..max_spells spells, each a firm and an interval of months, with optional gaps,
// repeats, inversions, returns; `months` levels; firm codes in [0, F); `permute` applies a permutation to the
// month codes after generation.
Panel random_panel(const std::string& name, std::uint64_t seed, int L, int F, int T, double p_gap, double p_repeat,
                   double p_invert, bool permute, int one_firm_workers = 0) {
    Rng rng(seed);
    Panel pn;
    pn.name = name;
    pn.L = L;
    pn.F = F;
    pn.T = T;
    std::vector<int> perm(static_cast<std::size_t>(T));
    for (int t = 0; t < T; ++t) perm[static_cast<std::size_t>(t)] = t;
    if (permute)
        for (int t = T - 1; t > 0; --t) std::swap(perm[static_cast<std::size_t>(t)], perm[static_cast<std::size_t>(rng.below(t + 1))]);
    for (int i = 0; i < L; ++i) {
        const int n = rng.between(2, std::min(T, 60));
        int t = rng.between(0, T - n);
        int firm = rng.below(F);
        const int first_firm = firm;
        const bool stays = i < one_firm_workers;
        std::vector<std::pair<int, int>> rows;
        for (int k = 0; k < n && t < T; ++k) {
            if (!stays && k > 0 && rng.uniform() < 0.08) firm = rng.uniform() < 0.3 ? first_firm : rng.below(F);  // returns too
            rows.emplace_back(firm, t);
            if (rng.uniform() < p_repeat) rows.emplace_back(firm, t);
            t += 1 + (rng.uniform() < p_gap ? rng.between(1, 3) : 0);
        }
        if (p_invert > 0.0)
            for (std::size_t k = 1; k < rows.size(); ++k)
                if (rng.uniform() < p_invert) std::swap(rows[k - 1], rows[k]);
        for (const auto& r : rows) pn.add(i, r.first, permute ? perm[static_cast<std::size_t>(r.second)] : r.second);
    }
    return pn;
}

// The panels code worker, firm, month: the remaining positions are 0 (firm) and 1 (month), the short one.
constexpr int kMonth = 1;

ri::Runs runs_of(const Built& b, const ri::Team& team, int blocks, bool* ok, int month_position = kMonth) {
    ri::Runs u;
    const ri::RunsReason why = ri::build_runs(b.g, team, blocks, W, false, std::numeric_limits<std::size_t>::max(), u,
                                              nullptr, month_position);
    *ok = why == ri::RunsReason::Ok;
    return u;
}

void full_case(const Panel& pn, int blocks, double shift, double tolerance, bool expect_full_close,
               bool month_first = false) {
    Built b;
    build(pn, blocks, b, month_first);
    check(b.ok && !b.g.merged && b.g.mult == nullptr, pn.name + ": geometry");
    if (!b.ok) return;
    ri::Team team(4, rp::Hooks{}, 8 * blocks);
    bool ok = false;
    ri::Runs u = runs_of(b, team, blocks, &ok, month_first ? 0 : kMonth);
    check(ok, pn.name + ": runs built");
    if (!ok) return;
    check_structure(pn, b, u);
    const ProductResult r = check_product(pn, b, u, team, shift, tolerance, expect_full_close);
    std::printf("%-28s n=%zu L_op=%d R=%d F=%d T=%d firm_comp=%d month_comp=%d runs_err=[", pn.name.c_str(),
                pn.worker.size(), b.g.L_op, u.R, u.F, u.T, u.firm_components, u.month_components);
    for (int w = 0; w < W; ++w) std::printf("%s%.2e", w ? " " : "", r.runs_error[static_cast<std::size_t>(w)]);
    std::printf("] cell_err=[");
    for (int w = 0; w < W; ++w) std::printf("%s%.2e", w ? " " : "", r.full_error[static_cast<std::size_t>(w)]);
    std::printf("]\n");
}

// Round 09: the three centring panels, the header's product within 1e-14 on every lane, and the global
// references of the probe failing on the shifted lane.
void astra_panels() {
    const bool cases[3][2] = {{false, false}, {true, false}, {true, true}};
    for (const auto& c : cases) {
        Panel pn = astra_case(1409, c[0], c[1]);
        full_case(pn, 48, 1099511627776.0 /* 2^40 */, 1.0e-14, false);
        Built b;
        build(pn, 48, b);
        ri::Team team(4, rp::Hooks{}, 8 * 48);
        bool ok = false;
        ri::Runs u = runs_of(b, team, 48, &ok);
        if (!ok) continue;
        const Directions d = directions(b, u, 20261215ULL + static_cast<std::uint64_t>(pn.worker.size()), 1099511627776.0);
        std::vector<long double> ref, energy;
        reference(pn, b.g, u.offF, u.offT, d.p.data(), ref, energy);
        std::vector<double> out(static_cast<std::size_t>(b.g.m) * W);
        astra_product(pn, b.g, u, d.p.data(), 0, out.data());
        const double local = lane_errors(out.data(), ref, b.g.m)[1];
        astra_product(pn, b.g, u, d.p.data(), 1, out.data());
        const double badfirm = lane_errors(out.data(), ref, b.g.m)[1];
        astra_product(pn, b.g, u, d.p.data(), 2, out.data());
        const double badtime = lane_errors(out.data(), ref, b.g.m)[1];
        std::printf("  probe references on the shifted lane: local %.2e global_firm %.2e global_month %.2e\n", local,
                    badfirm, badtime);
        check(local <= 1.0e-13, pn.name + ": the prototype's local references agree with the reference");
        check(badfirm > 1.0e-8, pn.name + ": the global firm reference fails (the panel exercises the hazard)");
        if (c[1]) check(badtime > 1.0e-8, pn.name + ": the global month reference fails");
    }
}

// Round 13: two disjoint month components, h = (0, 2^54, 0, 1); exact values, and the one global prefix failing.
void round13() {
    for (int copies : {1, 3}) {
        Panel pn;
        pn.name = "round13_x" + std::to_string(copies);
        pn.F = 3 * copies;
        pn.T = 4;
        pn.L = 2 * copies;
        for (int k = 0; k < copies; ++k) {
            pn.add(2 * k, 3 * k + 0, 0);      // worker 1: firm A month 0
            pn.add(2 * k, 3 * k + 1, 1);      //           firm B month 1
            pn.add(2 * k + 1, 3 * k + 2, 2);  // worker 2: firm C months 2, 3
            pn.add(2 * k + 1, 3 * k + 2, 3);
        }
        Built b;
        build(pn, 4, b);
        check(b.ok, pn.name + ": geometry");
        ri::Team team(2, rp::Hooks{}, 32);
        bool ok = false;
        ri::Runs u = runs_of(b, team, 4, &ok);
        check(ok && u.month_components == 2 && u.stretch[2] == 1, pn.name + ": two month components");
        if (!ok) continue;
        const double big = 18014398509481984.0;  // 2^54
        std::vector<double> p(static_cast<std::size_t>(b.g.m) * W, 0.0);
        for (int k = 0; k < copies; ++k) {
            p[static_cast<std::size_t>(u.offF + 3 * k + 1) * W] = -big;  // p_B = p_A - 2^54
        }
        p[static_cast<std::size_t>(u.offT + 1) * W] = big;
        p[static_cast<std::size_t>(u.offT + 3) * W] = 1.0;
        ri::RunsWork work;
        ri::reserve_runs_work(u, W, work);
        std::vector<double> q(static_cast<std::size_t>(b.g.m) * W, -7.0);
        ri::apply_runs<W>(u, b.g, team, p.data(), q.data(), work);
        const double c = static_cast<double>(copies);
        check(q[static_cast<std::size_t>(u.offT + 0) * W] == 0.0 && q[static_cast<std::size_t>(u.offT + 1) * W] == 0.0 &&
                  q[static_cast<std::size_t>(u.offT + 2) * W] == -0.5 * c && q[static_cast<std::size_t>(u.offT + 3) * W] == 0.5 * c,
              pn.name + ": month values exact (0, 0, -1/2, 1/2) per copy");
        bool firms_zero = true;
        for (int f = 0; f < u.F; ++f) firms_zero = firms_zero && q[static_cast<std::size_t>(u.offF + f) * W] == 0.0;
        check(firms_zero, pn.name + ": firm values exact zero");
        std::vector<double> buffer((static_cast<std::size_t>(b.g.m) / ri::kVectorUnit + 1U) * W);
        double sigma[W];
        ri::runs_curvature<W>(u, team, buffer.data(), p.data(), q.data(), sigma);
        check(sigma[0] == 0.5 * c, pn.name + ": curvature exact 1/2 per copy, got " + std::to_string(sigma[0]));
        std::vector<double> bad(static_cast<std::size_t>(b.g.m) * W);
        astra_product(pn, b.g, u, p.data(), 0, bad.data());  // one global prefix (the prototype of round 09)
        double bad_sigma = 0.0;
        for (int i = 0; i < b.g.m; ++i)
            bad_sigma += (p[static_cast<std::size_t>(i) * W] - p[static_cast<std::size_t>(u.anchor[static_cast<std::size_t>(i)]) * W]) *
                         bad[static_cast<std::size_t>(i) * W];
        std::printf("%-28s month q = (%g, %g, %g, %g) curvature %g; one global prefix: month q = (%g, %g, %g, %g) curvature %g\n",
                    pn.name.c_str(), q[static_cast<std::size_t>(u.offT) * W], q[static_cast<std::size_t>(u.offT + 1) * W],
                    q[static_cast<std::size_t>(u.offT + 2) * W], q[static_cast<std::size_t>(u.offT + 3) * W], sigma[0],
                    bad[static_cast<std::size_t>(u.offT) * W], bad[static_cast<std::size_t>(u.offT + 1) * W],
                    bad[static_cast<std::size_t>(u.offT + 2) * W], bad[static_cast<std::size_t>(u.offT + 3) * W], bad_sigma);
        check(bad_sigma != 0.5 * c, pn.name + ": the one global prefix fails (the counterexample exercises the hazard)");
    }
}

// Admission by the number of months: a panel whose firm effect is transposed and month effect is not.
void months_admission() {
    for (int T : {64, 65, 180, 256, 257}) {
        Panel pn;
        pn.name = "months_" + std::to_string(T);
        pn.F = 1200;
        pn.T = T;
        Rng rng(77 + static_cast<std::uint64_t>(T));
        const int workers = 1400;
        pn.L = workers;
        for (int i = 0; i < workers; ++i) {
            int firm = rng.below(pn.F);
            for (int t = 0; t < T; ++t) {
                if (t > 0 && rng.uniform() < 0.02) firm = rng.below(pn.F);
                pn.add(i, firm, t);
            }
        }
        // every month present (each worker covers all months)
        Built b;
        build(pn, 48, b);
        check(b.ok, pn.name + ": geometry");
        if (!b.ok) continue;
        const ri::RunsReason shape = ri::runs_shape(b.g);
        const bool expect_ok = T >= ri::kRunsMinShort && T <= ri::kRunsMaxShort;
        check((shape == ri::RunsReason::Ok) == expect_ok && (expect_ok || shape == ri::RunsReason::Levels),
              pn.name + ": runs_shape by levels " + ri::runs_reason_name(shape));
        std::printf("%-28s shape %s\n", pn.name.c_str(), ri::runs_reason_name(shape));
        if (T <= ri::kRunsMaxShort) full_case(pn, 48, 1099511627776.0, 1.0e-14, true);
        else {
            ri::Team team(2, rp::Hooks{}, 384);
            ri::Runs u;
            check(ri::build_runs(b.g, team, 48, W, false, std::numeric_limits<std::size_t>::max(), u, nullptr, kMonth) ==
                      ri::RunsReason::Levels,
                  pn.name + ": build refuses more than 256 months");
            check(ri::build_runs(b.g, team, 48, W, false, std::numeric_limits<std::size_t>::max(), u) ==
                      ri::RunsReason::Levels,
                  pn.name + ": no assignment by levels");
        }
    }
}

// The same bits with teams of 1, 2, 8, 16, 24 and 48 threads (product and curvature).
void determinism() {
    Panel pn = random_panel("determinism", 4242, 3000, 400, 180, 0.03, 0.02, 0.01, false);
    Built b;
    build(pn, 48, b);
    check(b.ok, "determinism: geometry");
    std::vector<std::uint64_t> digests;
    for (int threads : {1, 2, 8, 16, 24, 48}) {
        ri::Team team(threads, rp::Hooks{}, 8 * 48);
        bool ok = false;
        ri::Runs u = runs_of(b, team, 48, &ok);
        if (!ok) {
            check(false, "determinism: runs built");
            return;
        }
        ri::RunsWork work;
        ri::reserve_runs_work(u, W, work);
        const Directions d = directions(b, u, 99, 1099511627776.0);
        std::vector<double> q(static_cast<std::size_t>(b.g.m) * W);
        ri::apply_runs<W>(u, b.g, team, d.p.data(), q.data(), work);
        std::vector<double> buffer((static_cast<std::size_t>(b.g.m) / ri::kVectorUnit + 1U) * W);
        double sigma[W];
        ri::runs_curvature<W>(u, team, buffer.data(), d.p.data(), q.data(), sigma);
        std::uint64_t h = 1469598103934665603ULL;
        auto mix = [&](const void* data, std::size_t bytes) {
            const unsigned char* c = static_cast<const unsigned char*>(data);
            for (std::size_t i = 0; i < bytes; ++i) h = (h ^ c[i]) * 1099511628211ULL;
        };
        mix(q.data(), q.size() * sizeof(double));
        mix(sigma, sizeof(sigma));
        mix(u.anchor.data(), static_cast<std::size_t>(u.m) * sizeof(int));
        digests.push_back(h);
    }
    bool same = true;
    for (std::uint64_t d : digests) same = same && d == digests[0];
    check(same, "determinism: same bits with 1, 2, 8, 16, 24 and 48 threads");
    std::printf("%-28s digests equal across teams: %s (%016llx)\n", "determinism", same ? "yes" : "NO",
                static_cast<unsigned long long>(digests[0]));
}

// The cost rule and the memory refusal.
void refusals() {
    // a firm change every month: R = C_op, 8 R > C_op
    Panel pn;
    pn.name = "refusals";
    pn.F = 50;
    pn.T = 100;
    pn.L = 200;
    for (int i = 0; i < pn.L; ++i)
        for (int t = 0; t < pn.T; ++t) pn.add(i, (i + t) % pn.F, t);
    Built b;
    build(pn, 8, b);
    ri::Team team(2, rp::Hooks{}, 64);
    ri::Runs u1, u2, u3;
    check(ri::build_runs(b.g, team, 8, W, true, std::numeric_limits<std::size_t>::max(), u1, nullptr, kMonth) ==
              ri::RunsReason::Cost,
          "refusals: 8R > C_op refused under the cost rule");
    check(ri::build_runs(b.g, team, 8, W, false, 16, u2, nullptr, kMonth) == ri::RunsReason::Memory && u2.seg_ptr.size() == 0,
          "refusals: no room for the segment pointers, nothing reserved");
    check(ri::build_runs(b.g, team, 8, W, false, 4U * (static_cast<std::size_t>(b.g.L_op) + 1U) + 64U, u3, nullptr, kMonth) ==
                  ri::RunsReason::Memory &&
              u3.run_firm.size() == 0,
          "refusals: no room for the runs, refused after the count and before their reservation");
}

// Admission by levels (round 17, Q5): two short effects are refused; with the effects in the inverse order (the
// short one first among the remaining effects) the positions follow the levels and the product holds.
void levels_and_order() {
    {
        Panel pn = random_panel("two_short_effects", 21, 600, 200, 100, 0.0, 0.0, 0.0, false);
        Built b;
        build(pn, 48, b);
        int jF = -1, jT = -1;
        check(!ri::runs_positions(b.g, &jF, &jT) && ri::runs_shape(b.g) == ri::RunsReason::Levels,
              "two short effects: no assignment by levels");
    }
    {
        Panel pn = random_panel("inverse_order", 22, 2500, 300, 180, 0.02, 0.01, 0.0, false);
        Built b;
        build(pn, 48, b, true);
        int jF = -1, jT = -1;
        check(ri::runs_positions(b.g, &jF, &jT) && jT == 0 && jF == 1, "inverse order: the short effect first");
        check(ri::runs_shape(b.g) == ri::RunsReason::Ok, "inverse order: admitted by levels");
        full_case(pn, 48, 1099511627776.0, 1.0e-14, true, true);
    }
}

// One product and its curvature with Wn lanes, on lanes [first, first + Wn) of an 8-lane direction.
template <int Wn>
void lanes_of(const Built& b, const ri::Runs& u, const ri::Team& team, const std::vector<double>& p8, int first,
              std::vector<double>& q, double* sigma) {
    const int m = b.g.m;
    std::vector<double> p(static_cast<std::size_t>(m) * Wn);
    for (int i = 0; i < m; ++i)
        for (int w = 0; w < Wn; ++w)
            p[static_cast<std::size_t>(i) * Wn + static_cast<std::size_t>(w)] =
                p8[static_cast<std::size_t>(i) * W + static_cast<std::size_t>(first + w)];
    ri::RunsWork work;
    ri::reserve_runs_work(u, Wn, work);
    q.assign(static_cast<std::size_t>(m) * Wn, 0.0);
    ri::apply_runs<Wn>(u, b.g, team, p.data(), q.data(), work);
    std::vector<double> buffer((static_cast<std::size_t>(m) / ri::kVectorUnit + 1U) * Wn);
    ri::runs_curvature<Wn>(u, team, buffer.data(), p.data(), q.data(), sigma);
}

// The lanes never mix: lane w of the product and of the curvature with 8 lanes is, bit for bit, the same lane with 1,
// 2 and 4 lanes (the sums of each lane are the same, in the same order).
void lanes_parity() {
    Panel pn = random_panel("lanes_parity", 31, 2000, 300, 180, 0.03, 0.02, 0.01, false);
    Built b;
    build(pn, 48, b);
    ri::Team team(4, rp::Hooks{}, 384);
    bool ok = false;
    ri::Runs u = runs_of(b, team, 48, &ok);
    check(ok, "lanes parity: runs built");
    if (!ok) return;
    const Directions d = directions(b, u, 5, 1099511627776.0);
    const int m = b.g.m;
    std::vector<double> q8;
    double s8[8];
    lanes_of<8>(b, u, team, d.p, 0, q8, s8);
    bool same = true;
    auto compare = [&](const std::vector<double>& q, const double* s, int wn, int first) {
        for (int i = 0; i < m; ++i)
            for (int w = 0; w < wn; ++w)
                same = same && std::memcmp(&q[static_cast<std::size_t>(i) * wn + static_cast<std::size_t>(w)],
                                           &q8[static_cast<std::size_t>(i) * W + static_cast<std::size_t>(first + w)],
                                           sizeof(double)) == 0;
        for (int w = 0; w < wn; ++w) same = same && std::memcmp(&s[w], &s8[first + w], sizeof(double)) == 0;
    };
    for (int first = 0; first < 8; ++first) {
        std::vector<double> q;
        double s[1];
        lanes_of<1>(b, u, team, d.p, first, q, s);
        compare(q, s, 1, first);
    }
    for (int first = 0; first < 8; first += 2) {
        std::vector<double> q;
        double s[2];
        lanes_of<2>(b, u, team, d.p, first, q, s);
        compare(q, s, 2, first);
    }
    for (int first = 0; first < 8; first += 4) {
        std::vector<double> q;
        double s[4];
        lanes_of<4>(b, u, team, d.p, first, q, s);
        compare(q, s, 4, first);
    }
    check(same, "lanes parity: 1, 2 and 4 lanes bit for bit the lanes of 8 (product and curvature)");
    std::printf("%-28s 1, 2 and 4 lanes equal to 8: %s\n", "lanes_parity", same ? "yes" : "NO");
}

// The periodic grids of rounds 13 and 17: firms (a, b) on an A x Bn torus, per_firm workers per initial firm, each
// at its firm for the first half of the months and then at (a+1, b), (a, b+1) or (a+1, b+1) (worker j = 0, 1, 2);
// rows by worker, then month. drop_one leaves out the last month of the first worker (no singleton follows).
Panel periodic_grid(const std::string& name, int A, int Bn, int months, int per_firm, bool drop_one) {
    Panel pn;
    pn.name = name;
    pn.F = A * Bn;
    pn.T = months;
    pn.L = A * Bn * per_firm;
    const int half = months / 2;
    for (int a = 0; a < A; ++a)
        for (int b = 0; b < Bn; ++b) {
            const int f0 = a * Bn + b;
            for (int j = 0; j < per_firm; ++j) {
                const int worker = f0 * per_firm + j;
                const int a1 = j == 1 ? a : (a + 1) % A;
                const int b1 = j == 0 ? b : (b + 1) % Bn;
                const int f1 = a1 * Bn + b1;
                for (int t = 0; t < months; ++t) {
                    if (drop_one && worker == 0 && t == months - 1) continue;
                    pn.add(worker, t < half ? f0 : f1, t);
                }
            }
        }
    return pn;
}

// Round 17, Q5: the grid at the exact threshold of the engine's class with 48 blocks (a long effect is transposed
// only above C / 768 levels): 3 072 firms, C = 2 359 296: private; one observation less: transposed. The runs are
// admitted by levels on both sides, and on each side the product agrees with the explicit reference and with the
// cell product of that representation.
void threshold_grid() {
    for (bool drop : {false, true}) {
        Panel pn = periodic_grid(drop ? "threshold_transposed" : "threshold_private", 128, 24, 256, 3, drop);
        Built b;
        build(pn, 48, b);
        check(b.ok, pn.name + ": geometry");
        if (!b.ok) continue;
        check(b.g.C == (drop ? 2359295LL : 2359296LL) && (b.g.large[0] != 0) == drop,
              pn.name + ": the firm effect " + (drop ? "transposed" : "private") + " (C = " + std::to_string(b.g.C) + ")");
        check(ri::runs_shape(b.g) == ri::RunsReason::Ok, pn.name + ": admitted by levels");
        full_case(pn, 48, 1099511627776.0, 1.0e-14, true);
    }
}

// --- The recurrence (rp::solve with Config::runs) ----------------------------------------------------------------

double gaussian(Rng& rng) {
    const double u1 = std::max(rng.uniform(), 1.0e-300);
    const double u2 = rng.uniform();
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
}

// The columns of round 13's design: x1 = (-1)^(b + t) + [worker j = 0] s(a) u(t), s(a) = +1 below A / 2 and -1 above,
// u(t) = +1 in the first half of the months and -1 after; four independent regressors; y with noise. y first.
std::vector<std::vector<double>> grid_columns(const Panel& pn, int A, int Bn, int per_firm, std::uint64_t seed) {
    Rng rng(seed);
    const std::size_t n = pn.worker.size();
    std::vector<std::vector<double>> c(6, std::vector<double>(n));
    for (std::size_t o = 0; o < n; ++o) {
        const int f = pn.firm[o], t = pn.month[o];
        const int a = f / Bn, b = f % Bn;
        const bool horizontal = pn.worker[o] % per_firm == 0;
        const double s = a < A / 2 ? 1.0 : -1.0;
        const double u = t < pn.T / 2 ? 1.0 : -1.0;
        const double x1 = ((b + t) % 2 == 0 ? 1.0 : -1.0) + (horizontal ? s * u : 0.0);
        const double x2 = gaussian(rng), x3 = gaussian(rng), x4 = gaussian(rng), x5 = gaussian(rng);
        c[1][o] = x1;
        c[2][o] = x2;
        c[3][o] = x3;
        c[4][o] = x4;
        c[5][o] = x5;
        c[0][o] = 0.5 * x1 - 0.3 * x2 + 0.2 * x3 + 0.1 * x4 - 0.05 * x5 + gaussian(rng);
    }
    return c;
}

struct Solved {
    rp::Report rep;
    std::vector<std::vector<double>> res;
    bool threw = false;
    std::string what;
};

// rp::solve with the joint factor's engine (as the adapter at tol 1e-8: theta from 1e-9) and, when given, the record of
// the runs (Config::runs); `tweak`, when given, changes the configuration last (tests of the exits).
Solved run_solve(const Panel& pn, const std::vector<std::vector<double>>& cols, int threads, rp::RunsState* state,
                 std::size_t budget = std::numeric_limits<std::size_t>::max(),
                 const std::function<void(rp::Config&)>& tweak = nullptr) {
    Solved s;
    std::vector<const int*> codes = {pn.worker.data(), pn.firm.data(), pn.month.data()};
    std::vector<int> levels = {pn.L, pn.F, pn.T};
    s.res.assign(cols.size(), std::vector<double>(pn.worker.size(), 0.0));
    std::vector<const double*> in(cols.size());
    std::vector<double*> out(cols.size());
    for (std::size_t c = 0; c < cols.size(); ++c) {
        in[c] = cols[c].data();
        out[c] = s.res[c].data();
    }
    rp::Problem p;
    p.n = static_cast<int>(pn.worker.size());
    p.k = 3;
    p.codes = codes.data();
    p.levels = levels.data();
    p.eliminated = 0;
    p.cols = static_cast<int>(cols.size());
    p.columns = in.data();
    p.residuals = out.data();
    rp::Config cfg;
    cfg.threads = threads;
    cfg.blocks = 48;
    cfg.atol = 1.0e-11;
    cfg.btol = 1.0e-11;
    cfg.trigger = 1.0e-11;
    cfg.chat_stop = 0.1 * cfg.trigger;  // D10, as the adapter sets it
    cfg.max_iter = 1500;
    cfg.memory_budget = budget;
    re::FactorEscalation engine;
    cfg.escalation = &engine;
    cfg.escalation_tol = 1.0e-9;
    cfg.runs = state;
    if (tweak) tweak(cfg);
    try {
        s.rep = rp::solve(p, cfg);
    } catch (const std::exception& e) {
        s.threw = true;
        s.what = e.what();
    }
    if (state != nullptr) state->release();  // as the adapter does after solve()
    return s;
}

bool same_bits(const Solved& a, const Solved& b) {
    if (a.res.size() != b.res.size() || a.rep.iterations != b.rep.iterations || a.rep.solved != b.rep.solved) return false;
    for (std::size_t c = 0; c < a.res.size(); ++c)
        if (std::memcmp(a.res[c].data(), b.res[c].data(), a.res[c].size() * sizeof(double)) != 0) return false;
    return true;
}

// max over the columns of ||a - b||_2 / ||v||_2.
double residual_gap(const Solved& a, const Solved& b, const std::vector<std::vector<double>>& cols) {
    double worst = 0.0;
    for (std::size_t c = 0; c < cols.size(); ++c) {
        long double num = 0.0L, den = 0.0L;
        for (std::size_t o = 0; o < cols[c].size(); ++o) {
            const long double d = static_cast<long double>(a.res[c][o]) - b.res[c][o];
            num += d * d;
            den += static_cast<long double>(cols[c][o]) * cols[c][o];
        }
        worst = std::max(worst, den > 0.0L ? static_cast<double>(std::sqrt(num / den)) : 0.0);
    }
    return worst;
}

void recurrence() {
    const Panel pn = periodic_grid("grid_r13", 128, 24, 256, 2, false);
    const auto cols = grid_columns(pn, 128, 24, 2, 20261215);
    const Solved base = run_solve(pn, cols, 8, nullptr);
    check(base.rep.solved && std::strcmp(base.rep.escalation.probe_decision, "budget") == 0 &&
              base.rep.escalation.probe_iteration == 6 && base.rep.escalation.closed,
          std::string("recurrence: the recurrence of today closes the probe with budget at 6 (decision ") +
              base.rep.escalation.probe_decision + ", k " + std::to_string(base.rep.escalation.probe_iteration) + ")");
    rp::RunsState st;
    const Solved runs = run_solve(pn, cols, 8, &st);
    const double gap = residual_gap(runs, base, cols);
    std::printf("%-28s today: solved %d it %d decision %s remaining %.1f | runs: solved %d it %d reason %s k %d R %d "
                "full %lld compressed %lld replacements %lld build %.4f s compressed %.4f s gap %.2e\n",
                "recurrence", base.rep.solved ? 1 : 0, base.rep.iterations, base.rep.escalation.probe_decision,
                base.rep.escalation.probe_remaining, runs.rep.solved ? 1 : 0, runs.rep.iterations, st.reason,
                st.admitted_k, st.R, st.full_products, st.compressed_products, st.replacements, st.build_seconds,
                st.compressed_seconds, gap);
    check(runs.rep.solved && std::strcmp(st.reason, "used") == 0 && st.admitted_k == 6 && st.applied &&
              st.full_products == 6 && st.compressed_products > 0 && st.R == 2 * pn.L,
          "recurrence: admitted at 6, the 7th direction on through the runs");
    check(gap <= 1.0e-9, "recurrence: the residuals agree with the recurrence of today (" + std::to_string(gap) + ")");
    check(st.last_k == runs.rep.iterations, "recurrence: the iterations kept apart from the Report");
    // The same bits across teams.
    for (int threads : {1, 2}) {
        rp::RunsState other;
        const Solved t = run_solve(pn, cols, threads, &other);
        check(same_bits(t, runs) && other.compressed_products == st.compressed_products,
              "recurrence: the same bits with " + std::to_string(threads) + " threads as with 8");
    }
    // Into the copy, never compressed: the bits of today.
    {
        rp::RunsState failed;
        failed.fail_alloc = true;
        const Solved t = run_solve(pn, cols, 8, &failed);
        check(std::strcmp(failed.reason, "alloc") == 0 && failed.compressed_products == 0 && same_bits(t, base),
              std::string("recurrence: a failed reservation leaves the bits of today (reason ") + failed.reason + ")");
    }
    {
        const std::size_t tight = base.rep.bytes + base.rep.apply_extra + 4096U;
        const Solved tight_base = run_solve(pn, cols, 8, nullptr, tight);
        rp::RunsState room;
        const Solved t = run_solve(pn, cols, 8, &room, tight);
        // The joint count needs more room than the runs here (8 C_op bytes): it refuses first ("count_memory").
        std::printf("%-28s decision %s reason %s compressed %lld\n", "tight_budget",
                    tight_base.rep.escalation.probe_decision, room.reason, room.compressed_products);
        check(tight_base.rep.solved && room.compressed_products == 0 && same_bits(t, tight_base),
              std::string("recurrence: a tight budget leaves the bits of today (reason ") + room.reason + ")");
    }
    {
        const Panel p60 = periodic_grid("grid_60_months", 128, 24, 60, 2, false);
        const auto c60 = grid_columns(p60, 128, 24, 2, 7);
        const Solved b60 = run_solve(p60, c60, 8, nullptr);
        rp::RunsState s60;
        const Solved t60 = run_solve(p60, c60, 8, &s60);
        std::printf("%-28s decision %s builds %d reason %s compressed %lld\n", "grid_60_months",
                    b60.rep.escalation.probe_decision, b60.rep.escalation.built ? 1 : 0, s60.reason,
                    s60.compressed_products);
        check(s60.compressed_products == 0 && same_bits(t60, b60),
              std::string("recurrence: 60 months (out of the levels) leaves the bits of today (reason ") + s60.reason + ")");
    }
    // Injected failures after five compressed products (the sixth begun and counted, then stopped before it is
    // applied; round 19, finding 6): the decline or the exception, the record kept apart.
    const std::pair<rp::RunsFail, rp::Decline> declines[] = {
        {rp::RunsFail::NonFinite, rp::Decline::NonFinite}, {rp::RunsFail::Breakdown, rp::Decline::Breakdown},
        {rp::RunsFail::Stall, rp::Decline::Stall},         {rp::RunsFail::Projected, rp::Decline::Projected},
        {rp::RunsFail::Ceiling, rp::Decline::Ceiling},     {rp::RunsFail::Memory, rp::Decline::Memory}};
    for (const auto& kind : declines) {
        rp::RunsState f;
        f.fail = kind.first;
        f.fail_after = 5;
        const Solved t = run_solve(pn, cols, 8, &f);
        check(!t.threw && !t.rep.solved && t.rep.decline == kind.second && f.applied && f.compressed_products == 6 &&
                  f.last_k == 11 && f.started == 12,
              std::string("recurrence: injected ") + rp::decline_name(kind.second) +
                  " after 5 compressed products, the 6th begun (k " +
                  std::to_string(f.last_k) + ", started " + std::to_string(f.started) + ", report iterations " +
                  std::to_string(t.rep.iterations) + ")");
    }
    {
        rp::RunsState f;
        f.fail = rp::RunsFail::Exception;
        f.fail_after = 5;
        const Solved t = run_solve(pn, cols, 8, &f);
        check(t.threw && f.applied && f.compressed_products == 6 && f.last_k == 11 && f.started == 12,
              "recurrence: an injected exception leaves the solve with the record kept (k " + std::to_string(f.last_k) +
                  ")");
        check(f.admitted_report_saved && std::strcmp(f.admitted_report.escalation.probe_decision, "budget") == 0 &&
                  f.admitted_report.escalation.probes > 0 && f.admitted_report.apply_parts > 0,
              "recurrence: the report at the admission is kept for the optimisation log (round 19, finding 2)");
    }
}

// --- Round 19 (finding 1): cancellation inside one time component --------------------------------------------------

// The Astra's mixed kernel (variant 0) and the kernel of the month differences (variant 1), twice (no singleton): firms
// f0 + 0..2 (A, B, C), months t0 + 0..3, workers w0 + 0..5. Variant 0: worker 1 at (A, 0) and (B, 1), worker 2 at
// (A, 2) and (C, 3), worker 3 at (A, 0) and (A, 2), which joins round 13's two time components into one. Variant 1:
// X at (A, 0) and (B, 1), Y at (C, 2) and (A, 3), Z at (A, 0) and (C, 2): X's run of v = -H ends at month 2, where the
// runs of v = -1 of Y and Z begin, so that their month differences meet there.
void add_kernel(Panel& pn, int w0, int f0, int t0, int variant) {
    static const int rows[2][3][4] = {{{0, 0, 1, 1}, {0, 2, 2, 3}, {0, 0, 0, 2}},  // firm, month, firm, month
                                      {{0, 0, 1, 1}, {2, 2, 0, 3}, {0, 0, 2, 2}}};
    for (int copy = 0; copy < 2; ++copy)
        for (int i = 0; i < 3; ++i) {
            const int* r = rows[variant][i];
            pn.add(w0 + 3 * copy + i, f0 + r[0], t0 + r[1]);
            pn.add(w0 + 3 * copy + i, f0 + r[2], t0 + r[3]);
        }
}

// The kernel's directions, one per lane, zero outside the kernel: p_F = s (0, -H, -1) + c and p_T = s (0, H, 0, 1) - c
// (variant 1: s (0, H, 1, 0) - c), so that D2 p = 0 on every row of the kernel: S p = 0 and p'Sp = 0. Lane 3 is zero.
void set_kernel_direction(std::vector<double>& p, const ri::Runs& u, int f0, int t0, int variant) {
    const double lanes[W][3] = {
        {std::ldexp(1.0, 54), 1.0, 0.0},                   // H = 2^54: the Astra's values
        {std::ldexp(1.0, 54), std::ldexp(1.0, -30), 0.0},  // the same times 2^-30: binary fractions
        {std::ldexp(1.0, 60), 1.0, 0.0},
        {0.0, 0.0, 0.0},                                   // the zero lane
        {std::ldexp(1.0, 54), -1.0, 0.0},                  // the opposite direction
        {std::ldexp(1.0, 54), 1.0, std::ldexp(1.0, 40)},   // plus a constant of each component, 2^40
        {std::ldexp(1.0, 53) + 2.0, 1.0, 0.0},             // the prefix's high part rounds (to even)
        {std::ldexp(1.0, 100), 1.0, 0.0}};
    for (int w = 0; w < W; ++w) {
        const double H = lanes[w][0], s = lanes[w][1], c = lanes[w][2];
        const double pf[3] = {0.0, -H, -1.0};
        const double pt[2][4] = {{0.0, H, 0.0, 1.0}, {0.0, H, 1.0, 0.0}};
        for (int f = 0; f < 3; ++f) p[static_cast<std::size_t>(u.offF + f0 + f) * W + w] = s * pf[f] + c;
        for (int t = 0; t < 4; ++t) p[static_cast<std::size_t>(u.offT + t0 + t) * W + w] = s * pt[variant][t] - c;
    }
}

// q = S p through the runs and the curvature on every lane; zero[w]: every q and the curvature exactly zero.
void runs_zero_lanes(const Built& b, const ri::Runs& u, const ri::Team& team, const std::vector<double>& p,
                     std::vector<double>& q, bool* zero) {
    const int m = b.g.m;
    ri::RunsWork work;
    ri::reserve_runs_work(u, W, work);
    q.assign(static_cast<std::size_t>(m) * W, -7.0);
    ri::apply_runs<W>(u, b.g, team, p.data(), q.data(), work);
    std::vector<double> buffer((static_cast<std::size_t>(m) / ri::kVectorUnit + 1U) * W);
    double sigma[W];
    ri::runs_curvature<W>(u, team, buffer.data(), p.data(), q.data(), sigma);
    for (int w = 0; w < W; ++w) {
        bool z = sigma[w] == 0.0;
        for (int i = 0; i < m; ++i) z = z && q[static_cast<std::size_t>(i) * W + static_cast<std::size_t>(w)] == 0.0;
        zero[w] = z;
    }
}

// The negative control: one double per sum, the product as written before round 19 (with one stretch, round 09's
// prototype and its one global prefix is that product); lane w's centred and plain curvature, as written.
RPCG_EXACT_FP void one_double(const Panel& pn, const Built& b, const ri::Runs& u, const std::vector<double>& p,
                              std::vector<double>& bad, int w, double* centred, double* plain) {
    RPCG_EXACT_FP_BODY
    bad.assign(static_cast<std::size_t>(b.g.m) * W, 0.0);
    astra_product(pn, b.g, u, p.data(), 0, bad.data());
    double c = 0.0, s = 0.0;
    for (int i = 0; i < b.g.m; ++i) {
        const double pi = p[static_cast<std::size_t>(i) * W + static_cast<std::size_t>(w)];
        const double pa = p[static_cast<std::size_t>(u.anchor[static_cast<std::size_t>(i)]) * W + static_cast<std::size_t>(w)];
        const double qi = bad[static_cast<std::size_t>(i) * W + static_cast<std::size_t>(w)];
        c += (pi - pa) * qi;
        s += pi * qi;
    }
    *centred = c;
    *plain = s;
}

bool lane_zero(const std::vector<double>& q, int m, int w) {
    for (int i = 0; i < m; ++i)
        if (q[static_cast<std::size_t>(i) * W + static_cast<std::size_t>(w)] != 0.0) return false;
    return true;
}

// The limit of the product's sums on the Astra's mixed kernel (lane 0 of set_kernel_direction with H = 2^k): whether
// q = S p through the runs and its curvature are exactly zero, and the largest k up to which every k' <= k is.
struct KernelLimit {
    int exact_to = -1;     // every k' in [first, exact_to] exact (-1: not even the first)
    int first_off = -1;    // the first k that is not
};

KernelLimit kernel_limit(const Built& b, const ri::Runs& u, const ri::Team& team, int variant, int first, int last) {
    KernelLimit lim;
    for (int k = first; k <= last; ++k) {
        std::vector<double> p(static_cast<std::size_t>(b.g.m) * W, 0.0), q;
        const double H = std::ldexp(1.0, k);
        const double pf[3] = {0.0, -H, -1.0};
        const double pt[2][4] = {{0.0, H, 0.0, 1.0}, {0.0, H, 1.0, 0.0}};
        for (int f = 0; f < 3; ++f) p[static_cast<std::size_t>(u.offF + f) * W] = pf[f];
        for (int t = 0; t < 4; ++t) p[static_cast<std::size_t>(u.offT + t) * W] = pt[variant][t];
        bool zero[W];
        runs_zero_lanes(b, u, team, p, q, zero);
        if (zero[0] && lim.first_off < 0) lim.exact_to = k;
        if (!zero[0] && lim.first_off < 0) lim.first_off = k;
    }
    return lim;
}

// The two kernels alone (round 19, finding 1, the limit the product keeps; the decision of 15dec2026): what the
// product gives on the Astra's lane (H = 2^54: q_F = (1, 0, -1) and a curvature 1 for the kernel written twice, the
// Astra's (1/2, 0, -1/2) and 1/2 per copy), equal to round 09's prototype with one double per sum (one_double); the
// largest H = 2^k up to which the product gives exact zeros (at least 2^52: the ratio of magnitudes inside one stretch
// must pass 53 bits); and, beside it, what the cell product gives on the same directions (exact zeros on lane 0: it
// forms each cell's difference) and on lane 5, shifted by a constant 2^40 per component.
void mixed_kernel() {
    for (int variant : {0, 1}) {
        Panel pn;
        pn.name = variant == 0 ? "mixed_kernel" : "mixed_kernel_differences";
        pn.L = 6;
        pn.F = 3;
        pn.T = 4;
        add_kernel(pn, 0, 0, 0, variant);
        Built b;
        build(pn, 4, b);
        check(b.ok, pn.name + ": geometry");
        if (!b.ok) continue;
        ri::Team team(2, rp::Hooks{}, 32);
        bool ok = false;
        ri::Runs u = runs_of(b, team, 4, &ok);
        check(ok && u.month_components == 1, pn.name + ": one month component (the third worker joins round 13's two)");
        if (!ok) continue;
        const int m = b.g.m;
        std::vector<double> p(static_cast<std::size_t>(m) * W, 0.0), q;
        set_kernel_direction(p, u, 0, 0, variant);
        bool zero[W];
        runs_zero_lanes(b, u, team, p, q, zero);
        int zeros = 0;
        for (int w = 0; w < W; ++w) zeros += zero[w] ? 1 : 0;
        // the product's own values on lane 0 and its curvature (as runs_curvature reads it)
        const double rA = q[static_cast<std::size_t>(u.offF) * W], rC = q[static_cast<std::size_t>(u.offF + 2) * W];
        std::vector<double> buffer((static_cast<std::size_t>(m) / ri::kVectorUnit + 1U) * W);
        double sigma[W];
        ri::runs_curvature<W>(u, team, buffer.data(), p.data(), q.data(), sigma);
        std::vector<double> qf(static_cast<std::size_t>(m) * W, -7.0);
        full_product(b.g, team, p.data(), qf.data());
        check(lane_zero(qf, m, 0), pn.name + ": the cell product gives exact zeros on lane 0 (S p = 0)");
        double cell_shifted = 0.0;  // the cell product on lane 5 (the 2^40 shifts): its largest |q|
        for (int i = 0; i < m; ++i) cell_shifted = std::max(cell_shifted, std::fabs(qf[static_cast<std::size_t>(i) * W + 5]));
        std::vector<double> bad;
        double centred = 0.0, plain = 0.0;
        one_double(pn, b, u, p, bad, 0, &centred, &plain);
        const double qA = bad[static_cast<std::size_t>(u.offF) * W], qC = bad[static_cast<std::size_t>(u.offF + 2) * W];
        const KernelLimit lim = kernel_limit(b, u, team, variant, 40, 60);
        std::printf("%-28s runs: exact zeros on %d of 8 lanes; lane 0 (H = 2^54): q_F[A] %g q_F[C] %g curvature %g "
                    "(round 09's prototype: %g %g %g); exact for H = 2^40..2^%d, not from 2^%d | cells: lane 0 exact, "
                    "lane 5 (2^40 shifts) largest |q| %g\n",
                    pn.name.c_str(), zeros, rA, rC, sigma[0], qA, qC, centred, lim.exact_to, lim.first_off,
                    cell_shifted);
        check(rA == qA && rC == qC, pn.name + ": the product gives round 09's one-double values on lane 0");
        check(lim.exact_to >= 52 && lim.first_off > lim.exact_to,
              pn.name + ": exact zeros up to H = 2^52 at least (the limit: 2^" + std::to_string(lim.first_off) + ")");
        if (variant == 0)
            check(rA == 1.0 && rC == -1.0 && sigma[0] == 1.0,
                  pn.name + ": at H = 2^54 the product gives q_F = (1, 0, -1) and a curvature 1 (twice the Astra's 1/2)");
    }
}

// A family of null directions of S inside one time component: every worker at two consecutive months, each row at a
// firm of its own (each month and its firms are one component of the rows, and the workers join the months into one
// time component); p_T[t] = c_t and p_F[f] = -c_t(f), c_t = +-2^52 for about half of the months and +-2^k, k from 0 to
// 8, for the others. Every difference the product forms is exact and only the sums over the months mix magnitudes:
// with one double per sum (the decision of 15dec2026) the product departs from zero on some lanes, as round 09's
// prototype does; documented: the lanes exact, and every departure at the rounding scale, below 1e-12 times the sum
// over the months of |c_t| N_t (T eps is about 1.6e-14 of it).
void cancellation_family() {
    for (std::uint64_t seed : {19ULL, 20ULL, 21ULL}) {
        Rng rng(seed);
        Panel pn;
        pn.name = "cancellation_" + std::to_string(seed);
        const int T = 70;
        pn.T = T;
        pn.L = 2 * (T - 1);
        pn.F = 2 * pn.L;
        for (int i = 0; i < pn.L; ++i) {
            const int t1 = i % (T - 1);
            pn.add(i, 2 * i, t1);
            pn.add(i, 2 * i + 1, t1 + 1);
        }
        Built b;
        build(pn, 7, b);
        check(b.ok, pn.name + ": geometry");
        if (!b.ok) continue;
        ri::Team team(4, rp::Hooks{}, 8 * 7);
        bool ok = false;
        ri::Runs u = runs_of(b, team, 7, &ok);
        check(ok && u.month_components == 1, pn.name + ": one month component");
        if (!ok) continue;
        const int m = b.g.m;
        std::vector<double> p(static_cast<std::size_t>(m) * W, 0.0), q;
        double scale[W] = {};  // sum over the months of |c_t| N_t
        for (int w = 0; w < W; ++w) {
            if (w == 3) continue;  // the zero lane
            std::vector<double> c(static_cast<std::size_t>(T));
            for (int t = 0; t < T; ++t) {
                const int k = rng.uniform() < 0.5 ? 52 : rng.between(0, 8);
                c[static_cast<std::size_t>(t)] = (rng.uniform() < 0.5 ? -1.0 : 1.0) * std::ldexp(1.0, k);
            }
            for (int t = 0; t < T; ++t) {
                p[static_cast<std::size_t>(u.offT + t) * W + static_cast<std::size_t>(w)] = c[static_cast<std::size_t>(t)];
                scale[w] += std::fabs(c[static_cast<std::size_t>(t)]) * u.month_count[static_cast<std::size_t>(t)];
            }
            for (std::size_t o = 0; o < pn.worker.size(); ++o)
                p[static_cast<std::size_t>(u.offF + pn.firm[o]) * W + static_cast<std::size_t>(w)] =
                    -c[static_cast<std::size_t>(pn.month[o])];
        }
        bool zero[W];
        runs_zero_lanes(b, u, team, p, q, zero);
        int zeros = 0;
        double worst = 0.0;  // the largest departure over the lanes, relative to the lane's scale
        for (int w = 0; w < W; ++w) {
            zeros += zero[w] ? 1 : 0;
            double largest = 0.0;
            for (int i = 0; i < m; ++i) largest = std::max(largest, std::fabs(q[static_cast<std::size_t>(i) * W + w]));
            if (scale[w] > 0.0) worst = std::max(worst, largest / scale[w]);
            else check(largest == 0.0, pn.name + ": the zero lane stays zero");
        }
        int failing = 0;
        std::vector<double> bad;
        for (int w = 0; w < W; ++w) {
            double centred = 0.0, plain = 0.0;
            one_double(pn, b, u, p, bad, w, &centred, &plain);
            failing += (centred == 0.0 && lane_zero(bad, m, w)) ? 0 : 1;
        }
        std::printf("%-28s runs: exact zeros on %d of 8 lanes, the largest departure %.2e of the lane's scale; round 09's "
                    "prototype (one double per sum) departs on %d of 7 nonzero lanes\n",
                    pn.name.c_str(), zeros, worst, failing);
        check(worst <= 1.0e-12, pn.name + ": the departures stay at the rounding scale (" + std::to_string(worst) + ")");
        check(failing > 0, pn.name + ": the family exercises the hazard (round 09's prototype departs on some lane)");
    }
}

// The kernel (twice) at firms 0..2 and months 0..3, then round 17's grid of three workers per initial firm on months
// 4..255 (252 months) and firms 3..3074: admitted by levels (3 075 firms, 256 months), and the joint factor's probe
// closes with "budget" (sum d^2 = 9 216 x 254^2 + 82 = 594 579 538, the Astra's count).
Panel kernel_grid_panel(int variant) {
    Panel pn;
    pn.name = variant == 0 ? "kernel_grid" : "kernel_grid_differences";
    add_kernel(pn, 0, 0, 0, variant);
    const Panel grid = periodic_grid("grid", 128, 24, 252, 3, false);
    for (std::size_t o = 0; o < grid.worker.size(); ++o) pn.add(6 + grid.worker[o], 3 + grid.firm[o], 4 + grid.month[o]);
    pn.L = 6 + grid.L;
    pn.F = 3 + grid.F;
    pn.T = 4 + grid.T;
    return pn;
}

// The kernels inside the grid: the lanes exact through the runs (documented; one double per sum); random directions
// against the reference (structure, product, energy, symmetry); and the recurrence with the runs against the
// recurrence of today, with the same bits on one thread as on eight.
void kernel_grid() {
    for (int variant : {0, 1}) {
        const Panel pn = kernel_grid_panel(variant);
        Built b;
        build(pn, 48, b);
        check(b.ok, pn.name + ": geometry");
        if (!b.ok) continue;
        check(ri::runs_shape(b.g) == ri::RunsReason::Ok, pn.name + ": admitted by levels");
        ri::Team team(4, rp::Hooks{}, 8 * 48);
        ri::Runs u;
        const ri::RunsReason why =
            ri::build_runs(b.g, team, 48, W, true, std::numeric_limits<std::size_t>::max(), u);
        check(why == ri::RunsReason::Ok && u.month_components == 2,
              pn.name + ": built under the cost rule, two month components (" + ri::runs_reason_name(why) + ")");
        if (why != ri::RunsReason::Ok) continue;
        std::vector<double> p(static_cast<std::size_t>(b.g.m) * W, 0.0), q;
        set_kernel_direction(p, u, 0, 0, variant);
        bool zero[W];
        runs_zero_lanes(b, u, team, p, q, zero);
        int zeros = 0;
        for (int w = 0; w < W; ++w) zeros += zero[w] ? 1 : 0;
        // one double per sum (the decision of 15dec2026): the kernel's lanes past 53 bits depart, as alone (documented)
        std::printf("%-28s the kernels inside the grid: exact zeros on %d of 8 lanes (one double per sum)\n",
                    pn.name.c_str(), zeros);
        check(zero[3], pn.name + ": the zero lane stays zero inside the grid");
        if (variant == 0) full_case(pn, 48, 1099511627776.0, 1.0e-14, true);
    }
    const Panel pn = kernel_grid_panel(0);
    const auto cols = grid_columns(pn, 128, 24, 3, 20261219);
    const Solved base = run_solve(pn, cols, 8, nullptr);
    rp::RunsState st;
    const Solved runs = run_solve(pn, cols, 8, &st);
    const double gap = residual_gap(runs, base, cols);
    std::printf("%-28s today: solved %d it %d decision %s | runs: solved %d it %d reason %s k %d compressed %lld gap %.2e\n",
                "kernel_grid_recurrence", base.rep.solved ? 1 : 0, base.rep.iterations, base.rep.escalation.probe_decision,
                runs.rep.solved ? 1 : 0, runs.rep.iterations, st.reason, st.admitted_k, st.compressed_products, gap);
    check(base.rep.solved && std::strcmp(base.rep.escalation.probe_decision, "budget") == 0,
          "kernel_grid recurrence: the recurrence of today closes the probe with budget");
    check(runs.rep.solved && std::strcmp(st.reason, "used") == 0 && st.compressed_products > 0,
          "kernel_grid recurrence: the runs admitted and applied");
    check(gap <= 1.0e-9, "kernel_grid recurrence: the residuals agree with the recurrence of today (" +
                             std::to_string(gap) + ")");
    rp::RunsState single;
    const Solved t1 = run_solve(pn, cols, 1, &single);
    check(same_bits(t1, runs), "kernel_grid recurrence: the same bits on one thread as on eight");
}

// Round 19, section 3: the boundaries of the admission. The probe's remaining steps at exactly kRunsMinRemaining (16)
// admit and the double below refuses; 8 R = C_op passes the cost rule and one run more does not; the iteration reserve
// admits maxiter 3000 (1500 for the attempt and 1500 for the original one) and refuses 2999.
void admission_boundaries() {
    {
        Panel pn;
        pn.name = "admission_boundaries";
        pn.F = 1200;
        pn.T = 180;
        pn.L = 1400;
        Rng rng(1919);
        for (int i = 0; i < pn.L; ++i) {
            const int start = rng.between(0, pn.T - 30);
            const int f1 = rng.below(pn.F), f2 = rng.below(pn.F);
            for (int t = start; t < start + 30; ++t) pn.add(i, t < start + 15 ? f1 : f2, t);
        }
        Built b;
        build(pn, 48, b);
        check(b.ok && ri::runs_shape(b.g) == ri::RunsReason::Ok, pn.name + ": the shape of the runs");
        if (b.ok) {
            ri::Team team(4, rp::Hooks{}, 8 * 48);
            for (double remaining : {16.0, std::nextafter(16.0, 0.0)}) {
                rp::RunsState st;
                rp::Config cfg;
                cfg.blocks = 48;
                cfg.memory_budget = std::numeric_limits<std::size_t>::max();
                cfg.runs = &st;
                rp::Report rep;
                rep.escalation.closed = true;
                rep.escalation.built = false;
                rep.escalation.probe_decision = "budget";
                rep.escalation.probe_remaining = remaining;
                ri::Lane lane[W];
                lane[0].active = true;
                ri::runs_admit<W>(cfg, b.g, team, rep, lane, 1, 6, 0);
                const bool admitted = std::strcmp(st.reason, "used") == 0;
                check(admitted == (remaining >= 16.0) && (admitted || std::strcmp(st.reason, "remaining") == 0),
                      pn.name + ": remaining " + std::to_string(remaining) + " gives " + st.reason);
            }
        }
    }
    for (int extra : {0, 1}) {
        // every worker at two runs of eight months (8 R = C_op); with `extra`, the first worker at three runs
        Panel pn;
        pn.name = extra ? "cost_boundary_plus_one" : "cost_boundary";
        pn.F = 300;
        pn.T = 16;
        pn.L = 400;
        for (int i = 0; i < pn.L; ++i)
            for (int t = 0; t < 16; ++t) {
                int f = t < 8 ? i % pn.F : (i + 1) % pn.F;
                if (extra && i == 0 && t >= 4 && t < 8) f = (i + 2) % pn.F;
                pn.add(i, f, t);
            }
        Built b;
        build(pn, 8, b);
        check(b.ok, pn.name + ": geometry");
        if (!b.ok) continue;
        ri::Team team(2, rp::Hooks{}, 64);
        ri::Runs u;
        const ri::RunsReason why =
            ri::build_runs(b.g, team, 8, W, true, std::numeric_limits<std::size_t>::max(), u, nullptr, kMonth);
        check(why == (extra ? ri::RunsReason::Cost : ri::RunsReason::Ok),
              pn.name + ": 8 R " + (extra ? "> " : "= ") + "C_op gives " + ri::runs_reason_name(why) + " (R " +
                  std::to_string(u.R) + ", C_op " + std::to_string(b.g.C_op) + ")");
    }
    check(std::strcmp(rp::runs_static_scope(true, true, 1.0e-12, 3, 2, false, 3000, 1500), "none") == 0 &&
              std::strcmp(rp::runs_static_scope(true, true, 1.0e-12, 3, 2, false, 2999, 1500), "reserve") == 0,
          "admission boundaries: maxiter 3000 admitted, 2999 refused by the iteration reserve");
}

// Round 19, section 3: a failure during each reservation of the admission. The admission of admission_boundaries()'s
// first panel once with every allocation of the calling thread counted (the structure, its temporaries, the
// workspace and the copy of the report, whose columns allocate too); then once per allocation, that allocation
// failing: the reason alloc, nothing kept (no structure, no workspace, the report's copy not marked as saved, no
// admission step), and, once the record is destroyed, every allocation made inside the window freed (nothing leaks).
// What the recurrence does after a failed reservation (the bits of today) is recurrence()'s check.
void reservation_failures() {
#if !defined(RUNS_UNIT_ALLOC_HOOK)
    std::printf("%-28s skipped: the allocation functions are replaced on POSIX hosts only\n", "reservation_failures");
#else
    Panel pn;
    pn.name = "reservation_failures";
    pn.F = 1200;
    pn.T = 180;
    pn.L = 1400;
    Rng rng(1919);
    for (int i = 0; i < pn.L; ++i) {
        const int start = rng.between(0, pn.T - 30);
        const int f1 = rng.below(pn.F), f2 = rng.below(pn.F);
        for (int t = start; t < start + 30; ++t) pn.add(i, t < start + 15 ? f1 : f2, t);
    }
    Built b;
    build(pn, 48, b);
    check(b.ok && ri::runs_shape(b.g) == ri::RunsReason::Ok, pn.name + ": the shape of the runs");
    if (!b.ok) return;
    ri::Team team(4, rp::Hooks{}, 8 * 48);
    rp::Report rep;  // built outside the window
    rep.escalation.closed = true;
    rep.escalation.built = false;
    rep.escalation.probe_decision = "budget";
    rep.escalation.probe_remaining = 40.0;
    rep.columns.resize(3);
    rep.escalation.columns.resize(3);
    struct Outcome {
        const char* reason = "";
        bool kept = false, saved = false;
        int admitted_k = -2;
        long long allocations = 0, deallocations = 0;
    };
    auto admit = [&](long long fail_at) {
        Outcome o;
        runs_unit_alloc::allocations = 0;
        runs_unit_alloc::deallocations = 0;
        runs_unit_alloc::countdown = fail_at;
        runs_unit_alloc::armed = true;
        {
            rp::RunsState st;
            rp::Config cfg;
            cfg.blocks = 48;
            cfg.memory_budget = std::numeric_limits<std::size_t>::max();
            cfg.runs = &st;
            ri::Lane lane[W];
            lane[0].active = true;
            ri::runs_admit<W>(cfg, b.g, team, rep, lane, 1, 6, 0);
            o.reason = st.reason;
            o.kept = st.runs != nullptr || st.work != nullptr;
            o.saved = st.admitted_report_saved;
            o.admitted_k = st.admitted_k;
        }
        runs_unit_alloc::armed = false;
        runs_unit_alloc::countdown = 0;
        o.allocations = runs_unit_alloc::allocations;
        o.deallocations = runs_unit_alloc::deallocations;
        return o;
    };
    const Outcome whole = admit(0);
    check(std::strcmp(whole.reason, "used") == 0 && whole.saved && whole.admitted_k == 6 && whole.kept &&
              whole.allocations > 10 && whole.deallocations == whole.allocations,
          pn.name + ": the admission without a failure (" + whole.reason + ", " + std::to_string(whole.allocations) +
              " allocations, " + std::to_string(whole.deallocations) + " freed)");
    long long clean = 0;
    for (long long nth = 1; nth <= whole.allocations; ++nth) {
        const Outcome o = admit(nth);
        // the failing allocation is counted and never made: one deallocation fewer than the allocations counted
        const bool ok = std::strcmp(o.reason, "alloc") == 0 && !o.kept && !o.saved && o.admitted_k == -1 &&
                        o.allocations == nth && o.deallocations == nth - 1;
        clean += ok ? 1 : 0;
        if (!ok)
            check(false, pn.name + ": allocation " + std::to_string(nth) + " failing gives " + o.reason + " (kept " +
                             std::to_string(o.kept) + ", saved " + std::to_string(o.saved) + ", k " +
                             std::to_string(o.admitted_k) + ", " + std::to_string(o.allocations) + " allocations, " +
                             std::to_string(o.deallocations) + " freed)");
    }
    check(clean == whole.allocations, pn.name + ": every allocation of the admission failing in turn");
    std::printf("%-28s %lld allocations in the admission, each failing in turn: alloc, nothing kept, nothing leaked "
                "(%lld of %lld)\n",
                "reservation_failures", whole.allocations, clean, whole.allocations);
#endif
}

// The column of the joint factor's natural admission at 12 (the Astra's, round 03) on a ring of `period` firms along
// `along`: ten high frequencies at amplitude 1, five low ones at 2^-s (none when s < 0) and a worker effect. In the
// span of the effects (u* = 0).
std::vector<double> ring_column(const Panel& pn, int period, const std::function<int(int)>& along, int s) {
    const double pi = 3.14159265358979323846;
    std::vector<double> col(pn.worker.size());
    for (std::size_t o = 0; o < col.size(); ++o) {
        const int a = along(pn.firm[o]);
        double high = 0.0, low = 0.0;
        for (int k = 0; k < 10; ++k) high += std::cos(2.0 * pi * (period / 2 - 2 * k) * a / period) / (k + 1);
        for (int k = 0; k < 5 && s >= 0; ++k) low += std::cos(2.0 * pi * (k + 1) * a / period) / (k + 1);
        col[o] = high + (s >= 0 ? std::ldexp(low, -s) : 0.0) + ((pn.worker[o] % 7) - 3);
    }
    return col;
}

// Round 19, section 3: the exits inside the copy with the runs applied, on round 13's grid (the probe at "budget" at 6,
// the runs admitted there), each case against the recurrence of today under the same configuration. One group of eight
// lanes: y, a zero column (Zero), a worker effect (Span), ring_column (a compatible system, u* = 0) and four regressors
// of round 13 (Chat after the admission). With the adapter's tolerances every iterated column leaves by Chat: above a
// million rows Chat's scale sqrt(K n) |v| reaches 1e-12 before test 1's btol |w| = 1e-11 |w| (an admission needs the
// count above its hard budget, so such sizes). The case `test1` raises btol to 1e-6 on both sides (a test of the exit,
// no tolerance of the product): the compatible column then leaves by test 1 after the admission, in energy mode (its
// last error is the low frequencies at 2^-8, of small curvature). `formed` puts in lane 3 the ring's high frequencies
// alone and sets btol to 1e-8, below the energy identity's floor (sqrt(64 eps) |w| ~ 1.2e-7 |w|): the lane's residual
// is formed on the column (formed mode) on both sides and the lane leaves after the admission, by the exit of today
// (measured on 15dec2026: Chat at step 7, the residual formed twice; test 1 in formed mode was not reached). Then a false Chat
// candidate after the admission (the recurrence's chat read as 0 at step 9 on every lane): the replaced residual does
// not confirm it, so the stops (kind and step) are those without it and the attempt makes exactly one replacement more.
// Then the replacements at every step (refresh_period 1). Each case: the same stop column by column as today, the runs
// applied, the residuals within 1e-9 of their column's norm; the first case also with the same bits on one thread as
// on eight.
void exits_within_the_copy() {
    const Panel pn = periodic_grid("grid_r13_exits", 128, 24, 256, 2, false);
    const auto grid = grid_columns(pn, 128, 24, 2, 20261215);
    const std::size_t n = pn.worker.size();
    std::vector<double> span(n);
    for (std::size_t o = 0; o < n; ++o) span[o] = static_cast<double>((pn.worker[o] % 11) - 5);
    const auto along = [](int f) { return f / 24; };
    const std::vector<std::vector<double>> cols_low{grid[0], std::vector<double>(n, 0.0), span,
                                                    ring_column(pn, 128, along, 8), grid[1], grid[2], grid[3], grid[4]};
    std::vector<std::vector<double>> cols_high = cols_low;
    cols_high[3] = ring_column(pn, 128, along, -1);
    struct Case {
        const char* name;
        std::function<void(rp::Config&)> tweak;
        bool high;  // lane 3 holds the ring's high frequencies alone
    };
    const Case cases[] = {
        {"exits", nullptr, false},
        {"test1", [](rp::Config& c) { c.btol = 1.0e-6; }, false},
        {"formed", [](rp::Config& c) { c.btol = 1.0e-8; }, true},
        {"false_chat_candidate", [](rp::Config& c) {
             c.test_recurrence_chat_at = 9;
             c.test_recurrence_chat_value = 0.0;
         }, false},
        {"replaced_every_step", [](rp::Config& c) { c.refresh_period = 1; }, false},
    };
    Solved plain;               // the first case's runs, for the false candidate's comparison
    long long plain_replacements = 0;
    for (const Case& cs : cases) {
        const std::vector<std::vector<double>>& cols = cs.high ? cols_high : cols_low;
        const std::string label = std::string("exits_within_the_copy ") + cs.name;
        const Solved base = run_solve(pn, cols, 8, nullptr, std::numeric_limits<std::size_t>::max(), cs.tweak);
        rp::RunsState st;
        const Solved runs = run_solve(pn, cols, 8, &st, std::numeric_limits<std::size_t>::max(), cs.tweak);
        bool same_stops = base.rep.columns.size() == cols.size() && runs.rep.columns.size() == cols.size();
        std::map<std::string, int> kinds;
        int test1_after = 0, chat_after = 0;
        std::string stops;
        for (std::size_t c = 0; same_stops && c < cols.size(); ++c) {
            const rp::ColumnReport& a = base.rep.columns[c];
            const rp::ColumnReport& r = runs.rep.columns[c];
            same_stops = a.stop == r.stop;
            ++kinds[rp::stop_name(r.stop)];
            test1_after += r.stop == rp::Stop::Test1 && r.iterations > st.admitted_k ? 1 : 0;
            chat_after += r.stop == rp::Stop::Chat && r.iterations > st.admitted_k ? 1 : 0;
            stops += " " + std::string(rp::stop_name(r.stop)) + "@" + std::to_string(r.iterations);
        }
        const double gap = residual_gap(runs, base, cols);
        std::printf("%-28s %s: today solved %d it %d | runs solved %d it %d reason %s k %d compressed %lld "
                    "replacements %lld gap %.2e | stops%s\n",
                    "exits_within_the_copy", cs.name, base.rep.solved ? 1 : 0, base.rep.iterations, runs.rep.solved ? 1 : 0,
                    runs.rep.iterations, st.reason, st.admitted_k, st.compressed_products, st.replacements, gap,
                    stops.c_str());
        check(base.rep.solved && runs.rep.solved && std::strcmp(st.reason, "used") == 0 && st.admitted_k == 6 &&
                  st.compressed_products > 0,
              label + ": both solved, the runs admitted at 6 and applied");
        check(same_stops, label + ": the same stop column by column as the recurrence of today");
        check(gap <= 1.0e-9, label + ": the residuals agree with the recurrence of today (" + std::to_string(gap) + ")");
        const bool test1_case = std::strcmp(cs.name, "test1") == 0;
        check(kinds["zero"] == 1 && kinds["span"] == 1 && chat_after >= 1 && (!test1_case || test1_after >= 1),
              label + (test1_case ? ": Zero, Span, and Test1 and Chat after the admission, in one group"
                                  : ": Zero, Span, and Chat after the admission, in one group"));
        if (test1_case || cs.high) {
            // lane 3: how often its residual was formed on the column, on both sides
            const int formed_today = base.rep.columns.size() > 3 ? base.rep.columns[3].formed_checks : -1;
            const int formed_runs = runs.rep.columns.size() > 3 ? runs.rep.columns[3].formed_checks : -1;
            std::printf("%-28s %s: lane 3's residual formed %d times today, %d with the runs\n", "exits_within_the_copy",
                        cs.name, formed_today, formed_runs);
            if (cs.high)
                check(formed_today > 0 && formed_runs == formed_today && runs.rep.columns.size() > 3 &&
                          runs.rep.columns[3].iterations > st.admitted_k &&
                          runs.rep.columns[3].iterations == base.rep.columns[3].iterations,
                      label + ": lane 3 in formed mode on both sides, leaving after the admission at today's step");
        }
        if (std::strcmp(cs.name, "exits") == 0) {
            plain = runs;
            plain_replacements = st.replacements;
            rp::RunsState one;
            const Solved t1 = run_solve(pn, cols, 1, &one);
            check(same_bits(t1, runs), label + ": the same bits on one thread as on eight");
        }
        if (std::strcmp(cs.name, "false_chat_candidate") == 0) {
            bool unchanged = plain.rep.columns.size() == runs.rep.columns.size();
            for (std::size_t c = 0; unchanged && c < cols.size(); ++c)
                unchanged = plain.rep.columns[c].stop == runs.rep.columns[c].stop &&
                            plain.rep.columns[c].iterations == runs.rep.columns[c].iterations;
            check(unchanged && st.replacements == plain_replacements + 1,
                  label + ": the candidate unconfirmed: the stops of the first case, one replacement more (" +
                      std::to_string(st.replacements) + " against " + std::to_string(plain_replacements) + ")");
        }
        if (std::strcmp(cs.name, "replaced_every_step") == 0)
            check(st.replacements == runs.rep.iterations,
                  label + ": a replacement at every step (" + std::to_string(st.replacements) + ")");
    }
}

// Round 19, section 3: the admission at the late probe (12), the first compressed product at 13. The construction of
// the joint factor's natural admission at 12 (tests/reduced_pcg_joint_unit.cpp, case 10, the Astra's, round 03) on
// geometries whose count exceeds the hard budget: one column, the high frequencies of a ring of firms at amplitude 1, its
// low frequencies at 2^-s and a worker effect, so that the probe at 6 skips or declines on cost before the count and
// the one at 12 counts and closes with "budget". The family (two geometries, s = 4 to 14) is searched in a fixed
// order; the first member whose recurrence of today closes at 12 with "budget" and at least 16 projected steps is the
// case: the runs admitted at 12 after twelve products through the cells, every later product through the runs,
// agreement with the recurrence of today and the same bits on one thread as on eight.
Panel ring_panel(int firms, int per_firm, int months) {
    Panel pn;
    pn.name = "ring";
    pn.F = firms;
    pn.T = months;
    pn.L = firms * per_firm;
    for (int f = 0; f < firms; ++f)
        for (int j = 0; j < per_firm; ++j)
            for (int t = 0; t < months; ++t) pn.add(f * per_firm + j, t < months / 2 ? f : (f + 1) % firms, t);
    return pn;
}

void late_admission() {
    struct Geometry {
        Panel pn;
        int period;                      // the ring's length along which the column varies
        std::function<int(int)> along;   // the firm's position on that ring
    };
    std::vector<Geometry> family;
    family.push_back({periodic_grid("grid_r13", 128, 24, 256, 2, false), 128, [](int f) { return f / 24; }});
    family.push_back({ring_panel(300, 22, 256), 300, [](int f) { return f; }});
    bool found = false;
    for (const Geometry& geo : family) {
        if (found) break;
        for (int s = 4; s <= 14 && !found; s += 2) {
            const Panel& pn = geo.pn;
            const std::vector<std::vector<double>> cols{ring_column(pn, geo.period, geo.along, s)};
            const Solved base = run_solve(pn, cols, 8, nullptr);
            const rp::EscalationReport& er = base.rep.escalation;
            std::printf("%-28s %s s=%d: today solved %d it %d probes %d k %d decision %s remaining %.1f\n",
                        "late_admission_search", pn.name.c_str(), s, base.rep.solved ? 1 : 0, base.rep.iterations,
                        er.probes, er.probe_iteration, er.probe_decision, er.probe_remaining);
            if (!(base.rep.solved && er.probes == 2 && er.probe_iteration == rp::internal::kJointProbeLate &&
                  std::strcmp(er.probe_decision, "budget") == 0 && er.probe_remaining >= 16.0))
                continue;
            found = true;
            rp::RunsState st;
            const Solved runs = run_solve(pn, cols, 8, &st);
            const double gap = residual_gap(runs, base, cols);
            std::printf("%-28s %s s=%d: runs solved %d it %d reason %s probe_k %d k %d full %lld compressed %lld "
                        "gap %.2e | stop today %s@%d, runs %s@%d\n",
                        "late_admission", pn.name.c_str(), s, runs.rep.solved ? 1 : 0, runs.rep.iterations, st.reason,
                        st.probe_k, st.admitted_k, st.full_products, st.compressed_products, gap,
                        rp::stop_name(base.rep.columns[0].stop), base.rep.columns[0].iterations,
                        rp::stop_name(runs.rep.columns[0].stop), runs.rep.columns[0].iterations);
            check(runs.rep.solved && std::strcmp(st.reason, "used") == 0 && st.probe_k == 12 && st.admitted_k == 12 &&
                      st.full_products == 12 && st.compressed_products == runs.rep.iterations - 12,
                  "late_admission: admitted at 12, twelve products through the cells, the 13th on through the runs");
            check(runs.rep.columns[0].stop == base.rep.columns[0].stop,
                  "late_admission: the column leaves by the exit of the recurrence of today");
            check(gap <= 1.0e-9, "late_admission: the residuals agree with the recurrence of today (" +
                                     std::to_string(gap) + ")");
            rp::RunsState one;
            const Solved t1 = run_solve(pn, cols, 1, &one);
            check(same_bits(t1, runs), "late_admission: the same bits on one thread as on eight");
        }
    }
    check(found, "late_admission: a member of the family closes the probe at 12 with budget (missing coverage)");
}

}  // namespace

int main() {
    astra_panels();
    round13();
    full_case(random_panel("gaps_repeats_inversions", 11, 2500, 300, 180, 0.08, 0.05, 0.05, false), 48, 1099511627776.0, 1.0e-14, true);
    full_case(random_panel("returns_no_change", 12, 2500, 300, 180, 0.0, 0.0, 0.0, false, 1200), 48, 1099511627776.0, 1.0e-14, true);
    full_case(random_panel("permuted_months", 13, 2500, 300, 180, 0.02, 0.01, 0.0, true), 48, 1099511627776.0, 1.0e-14, true);
    full_case(random_panel("single_worker_firms", 14, 300, 2000, 120, 0.01, 0.0, 0.0, false), 7, 1099511627776.0, 1.0e-14, true);
    {
        // disconnected components and non-operator segments: two worlds, plus workers with one repeated tuple
        Panel pn = random_panel("two_worlds_nonoperator", 15, 1000, 200, 150, 0.02, 0.0, 0.0, false);
        const int n = static_cast<int>(pn.worker.size());
        for (int o = 0; o < n; ++o)
            if (pn.worker[static_cast<std::size_t>(o)] % 2 == 1) {
                pn.firm[static_cast<std::size_t>(o)] = 200 + pn.firm[static_cast<std::size_t>(o)];  // their own firms
            }
        pn.F = 400;
        for (int k = 0; k < 20; ++k)  // workers whose rows carry one tuple (non-operator segments)
            for (int c = 0; c < 3; ++c) pn.add(pn.L + k, 399 - k, 10 + k);
        pn.L += 20;
        full_case(pn, 48, 1099511627776.0, 1.0e-14, true);
    }
    months_admission();
    determinism();
    refusals();
    levels_and_order();
    lanes_parity();
    threshold_grid();
    recurrence();
    mixed_kernel();
    cancellation_family();
    kernel_grid();
    admission_boundaries();
    reservation_failures();
    exits_within_the_copy();
    late_admission();
    std::printf("%s: %d checks, %d failures\n", failures == 0 ? "PASS" : "FAIL", checks, failures);
    return failures == 0 ? 0 : 1;
}
