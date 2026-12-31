#ifndef HDFE_REDUCED_SCHUR_RUNS_HPP
#define HDFE_REDUCED_SCHUR_RUNS_HPP

// Package F, hypothesis 1 (15dec2026; design of the Astra, rounds 09, 13 and 17, in
// Verifications/pos_2420_20261214/astra/ of the worktree pos-2420-pendentes-20261214; integration
// Verifications/pos_2420_20261214/f/ of the worktree pos-2420-meses-20261215). On by default
// (detail::kReducedPcgRunsBuiltIn); only the CPU adapter sets Config::runs, unless the fit switches them off
// (HdfeOptions::reduced_pcg_runs; reducedpcgruns() in Stata, reduced_pcg_runs in Python; no environment variable), and
// they act only where the admission below takes them. The reduced operator S = D2'(I - P1)D2 of
// reduced_schur_pcg.hpp for two remaining effects, a long one F (firms, more than kRunsMaxShort levels) and a short
// one T (months, kRunsMinShort to kRunsMaxShort levels), applied through the employment runs of each segment of the
// eliminated effect (workers) instead of through its cells. The positions come from the levels alone (round 17, Q5):
// the engine's class of an effect (transposed or private) picks a representation of the same S and does not take
// part; the diagonal and the preconditioner stay the engine's.
//
// A run is a maximal sequence of consecutive cells of one operator segment with the same F code whose T codes
// increase by exactly one: the months [a, b) of one worker at one firm. A gap, a repeated or decreasing T code or
// a change of firm starts another run, and a return to an earlier firm is another run. With p = (p_F, p_T), the
// cell (i, f, t) contributes u = p_F[f] + p_T[t]; (I - P1) removes the worker mean, so u may be shifted by any
// constant of the worker. The product uses
//     d_r = p_F[f_r] - p_F[f_i0]         (f_i0: the firm of the worker's first run)
//     h_t = p_T[t] - p_T[anchor(t)]      (anchor: the smallest month of t's month component)
// both constant shifts of the worker (its months all lie in one month component), so that in exact arithmetic
//     m_i = (sum_r n_r d_r + Y_r) / n_i,    Y_r = sum_{t in [a_r, b_r)} h_t,    v_r = d_r - m_i,
//     q_F[f] = sum_{r at f} (n_r v_r + Y_r),    q_T[t] = N_t h_t + sum_{r containing t} v_r,
// which is S p. The per-component centring keeps large shifts of one component from rounding away another
// component's values (round 09, 2.4). The prefix sums over T (of h, and of the range additions of v as differences)
// restart at every stretch of consecutive months of one month component, and an interval that ends where another
// stretch starts subtracts nothing there: a prefix never carries one component's rounding into another
// (round 13, 1.2, the counterexample h = (0, 2^54, 0, 1)). Inside one stretch every sum is one double.
//
// The reach of the sums (round 19, finding 1, and the decision of 15dec2026). Inside a stretch each sum is one double,
// so a stretch that mixes magnitudes rounds its small terms against its large ones. What
// tests/reduced_pcg_runs_unit.cpp shows, and no more than that: on the Astra's mixed kernel inside one time component
// (p_F = (0, -H, -1), p_T = (0, H, 0, 1), three workers, S p = 0) the product gives exact zeros for H = 2^40 to 2^52
// and no longer from 2^53 (at 2^54, q_F = (1/2, 0, -1/2) and a curvature 1/2), where the cell product gives exact
// zeros; on a family of random null directions with magnitudes from 2^0 to 2^52 its departures from zero stay below
// 1e-12 of the direction's scale; with that kernel inside round 17's grid, the recurrence with the runs and the
// recurrence of today give residuals within 1e-9 of each other. It has not been shown that the recurrence never builds
// a direction on which this rounding matters: what is published has passed the tier's certificate and acceptance
// trigger, as any attempt's result has. Double-double sums give exact zeros on that kernel, but cost 12 % per
// compressed product on the synthetic monthly panel (13.8 ms against 12.3 ms, the median of three interleaved pairs,
// Python CPU, 10 threads; Verifications/pos_2420_20261214/f/provas/resultados/custo_dd_1), above the 10 % the
// coordinator allowed (on the owner's indication: exact zeros on directions of the kernel at such magnitudes are no
// acceptance criterion; the hypothesis is judged by the precision contract's references), so the product keeps one
// double per sum. The curvature p'Sp is read as
// sum_i (p_i - p_anchor(i)) q_i with the firm and month component anchors (S annihilates directions constant on
// each component), whose terms keep the scale of the centred direction (round 09, 2.4).
//
// Determinism: the worker pass runs over fixed blocks of operator segments balanced by runs (a worker is never
// split), each block with its own month differences; the firm pass over fixed items of each firm's run list
// combined in order; the month differences are added in block order. Every partition depends on the data and on
// the number of blocks only, never on the team, so the bits do not depend on the number of threads. No atomic
// operation takes part in a floating-point sum. The kernels are RPCG_EXACT_FP: their sums are those written,
// whatever the flags of the build.
//
// The order of the sums differs from the cell product's (apply_operator): the two agree to rounding, not bit for
// bit. The recurrence run_group_runs<W> below is run_group_joint<W> of reduced_schur_joint.hpp word for word under its
// own name plus three blocks (tests/reduced_pcg_runs_source_contract.py checks it): the search product and its
// curvature through the runs once admitted, the count of the replacements r = g - S x (which stay on the cells), and
// the late admission after the joint factor's probe closed with "budget". solve() reaches it through
// run_group_joint_dispatch only when Config::runs is set; run_group and run_group_joint are the recurrences of today.

#include "reduced_schur_joint.hpp"
#include "reduced_schur_pcg.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace hdfe {
namespace reduced_pcg {
namespace internal {

constexpr int kRunsMinShort = 65;   // below, the short-effect split's range (2..64): left to it
constexpr int kRunsMaxShort = 256;  // the run ends are kept in 16 bits and the month differences per block
constexpr double kRunsMinRemaining = 16.0;  // the probe's projected Jacobi steps left at the admission

// Why a geometry cannot be applied through runs (runs_shape) or why the structure was not built (build_runs).
enum class RunsReason : int {
    Ok = 0,
    Effects,    // not exactly two remaining effects
    Merged,     // merged cells or multiplicities
    Unsorted,   // the rows are not sorted by the eliminated effect
    Levels,     // not exactly one effect above kRunsMaxShort levels and the other within kRunsMinShort..kRunsMaxShort
    Segments,   // a segment outside the operator (L_op < L): kept out of the first candidate (round 17, Q3)
    Empty,      // no operator segment
    Cost,       // 8 R > C_op: the runs do not compress the cells enough
    Memory,     // the structure and its workspace do not fit the room left
};

inline const char* runs_reason_name(RunsReason reason) noexcept {
    switch (reason) {
        case RunsReason::Ok: return "ok";
        case RunsReason::Effects: return "effects";
        case RunsReason::Merged: return "merged";
        case RunsReason::Unsorted: return "unsorted";
        case RunsReason::Levels: return "levels";
        case RunsReason::Segments: return "segments";
        case RunsReason::Empty: return "empty";
        case RunsReason::Cost: return "cost";
        case RunsReason::Memory: return "memory";
    }
    return "ok";
}

struct Runs {
    int jF = -1, jT = -1;            // remaining positions of the long and the short effect
    int offF = 0, offT = 0;          // their offsets in the reduced vector
    int F = 0, T = 0;                // their levels
    int m = 0;                       // F + T
    int L_op = 0;                    // operator segments
    int R = 0;                       // runs
    int blocks = 0;                  // B of the worker pass and of the month differences
    std::vector<int> seg_bounds;     // B + 1 bounds over the operator segments, balanced by runs
    Buffer<int> seg_ptr;             // L_op + 1: first run of each operator segment
    Buffer<int> run_firm;            // R
    Buffer<std::uint16_t> run_begin; // R: first month code
    Buffer<std::uint16_t> run_end;   // R: last month code + 1
    Buffer<int> firm_ptr;            // F + 1
    Buffer<int> firm_run;            // R: the runs of each firm, in increasing order
    Buffer<int> item_firm;           // the firm pass's items: runs of at most item_size entries of one firm
    Buffer<int> item_begin;
    Buffer<int> item_end;
    Buffer<int> item_ptr;            // F + 1: the items of each firm
    std::vector<int> item_blocks;    // 8 B blocks of items balanced by entries
    int items = 0;
    Buffer<int> anchor;              // m: reduced index of the anchor of each level's component (the curvature)
    std::vector<int> month_anchor;   // T: code of the smallest month of each month's component
    std::vector<unsigned char> stretch;   // T: 1 where a stretch of one month component starts
    std::vector<unsigned char> drop_end;  // T + 1: 1 where an interval ending there subtracts nothing
    std::vector<double> month_count;      // T: cells of each month over the operator segments (exact integers)
    int firm_components = 0;
    int month_components = 0;
    std::size_t bytes = 0;           // what the structure holds after its build
    std::size_t peak_bytes = 0;      // its peak during the build, temporaries included
};

// The workspace of the product for W lanes.
struct RunsWork {
    Buffer<double> value;    // R * W: n_r v_r + Y_r
    Buffer<double> diff;     // B * (T + 1) * W: the month differences of each block
    Buffer<double> partial;  // items * W
    Buffer<double> h;        // T * W: the centred month direction
    Buffer<double> prefix;   // T * W: sum of h from the start of the stretch to t, inclusive
    Buffer<double> before;   // T * W: the same sum before t (0 at a stretch start)
    std::size_t bytes = 0;
};

// Timings of build_runs (development measurements only).
struct RunsBuildClock {
    double count = 0.0, fill = 0.0, transpose = 0.0, components = 0.0, total = 0.0;
};

// Positions of the long and the short effect of a two-effect geometry, from the levels alone (round 17, Q5):
// exactly one effect with more than kRunsMaxShort levels (the long one) and the other with kRunsMinShort to
// kRunsMaxShort (the short one), whatever the engine's class of either; false otherwise. `short_position` 0 or 1
// (tests only) names the short one instead, for any levels up to kRunsMaxShort: the product is exact for any
// assignment, only the compression depends on it.
inline bool runs_positions(const Geometry& g, int* jF, int* jT, int short_position = -1) noexcept {
    if (g.nb != 2) return false;
    const int l0 = g.offset[1] - g.offset[0];
    const int l1 = g.offset[2] - g.offset[1];
    if (short_position == 0 || short_position == 1) {
        *jT = short_position;
    } else if (l0 > kRunsMaxShort && l1 >= kRunsMinShort && l1 <= kRunsMaxShort) {
        *jT = 1;
    } else if (l1 > kRunsMaxShort && l0 >= kRunsMinShort && l0 <= kRunsMaxShort) {
        *jT = 0;
    } else {
        return false;
    }
    *jF = 1 - *jT;
    return true;
}

// Whether the geometry has the shape of hypothesis 1: two remaining effects of the levels of runs_positions,
// unmerged cells without multiplicities, rows sorted by the eliminated effect, and every segment an operator segment
// (L_op = L, round 17, Q3), at least one.
inline RunsReason runs_shape(const Geometry& g) noexcept {
    int jF = -1, jT = -1;
    if (g.nb != 2) return RunsReason::Effects;
    if (!runs_positions(g, &jF, &jT)) return RunsReason::Levels;
    if (g.merged || g.mult != nullptr) return RunsReason::Merged;
    if (!g.sorted) return RunsReason::Unsorted;
    if (g.L_op <= 0) return RunsReason::Empty;
    if (g.L_op != g.L) return RunsReason::Segments;
    return RunsReason::Ok;
}

namespace runs_detail {

inline int item_size_for(long long entries, int blocks) noexcept {
    return static_cast<int>(std::max<long long>(1024, entries / (4LL * std::max(1, blocks)) + 1));
}

// Union-find on small integer codes; the root of a set is its smallest code.
inline int find_root(int* parent, int x) noexcept {
    while (parent[x] != x) {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    return x;
}

inline void unite(int* parent, int a, int b) noexcept {
    a = find_root(parent, a);
    b = find_root(parent, b);
    if (a == b) return;
    if (a < b) parent[b] = a;
    else parent[a] = b;
}

}  // namespace runs_detail

// What the structure holds once built (the firm pass's items bounded by F + R / item_size + 1), and the peak of
// its build (the per-block firm histograms and the components' parents beside it), from the dimensions alone.
inline std::size_t runs_structure_bytes(long long R, int F, int T, int L_op, int blocks, std::size_t* peak) noexcept {
    const long double B = std::max(1, blocks);
    const long double items = static_cast<long double>(F) + static_cast<long double>(R) /
                              static_cast<long double>(runs_detail::item_size_for(R, blocks)) + 1.0L;
    long double bytes = 4.0L * (L_op + 1.0L) + 4.0L * R + 2.0L * 2.0L * R + 4.0L * (F + 1.0L) + 4.0L * R +
                        4.0L * 3.0L * items + 4.0L * (F + 1.0L) + 4.0L * (8.0L * B + 1.0L) +
                        4.0L * (F + T) + 4.0L * T + 2.0L * (T + 1.0L) + 8.0L * T + 4.0L * (B + 1.0L) + 4096.0L;
    const long double temporary = 4.0L * B * F + 4.0L * F + 8.0L * 3.0L * B * (T + 1.0L) + 4.0L * B * T;
    const long double cap = static_cast<long double>(std::numeric_limits<std::size_t>::max() / 4);
    if (peak != nullptr) *peak = bytes + temporary > cap ? std::numeric_limits<std::size_t>::max() / 4
                                                         : static_cast<std::size_t>(bytes + temporary);
    return bytes > cap ? std::numeric_limits<std::size_t>::max() / 4 : static_cast<std::size_t>(bytes);
}

// What the product's workspace takes for W lanes.
inline std::size_t runs_work_bytes(long long R, int T, int items, int blocks, int lanes) noexcept {
    const long double W = lanes, B = std::max(1, blocks);
    const long double bytes = 8.0L * W * (static_cast<long double>(R) + B * (T + 1.0L) + items + 3.0L * T) + 6.0L * 64.0L;
    const long double cap = static_cast<long double>(std::numeric_limits<std::size_t>::max() / 4);
    return bytes > cap ? std::numeric_limits<std::size_t>::max() / 4 : static_cast<std::size_t>(bytes);
}

// Counts the runs of every operator segment into u.seg_ptr (its prefix) and returns R. Integer work over the fixed
// blocks of operator segments (g.op_bounds).
inline long long count_runs(const Geometry& g, const Team& team, int jF, int jT, Runs& u) {
    u.L_op = g.L_op;
    u.seg_ptr.allocate(static_cast<std::size_t>(g.L_op) + 1U);
    const int* cF = g.cc[static_cast<std::size_t>(jF)];
    const int* cT = g.cc[static_cast<std::size_t>(jT)];
    const int op_parts = static_cast<int>(g.op_bounds.size()) - 1;
    int* ptr = u.seg_ptr.data();
    team.run(op_parts, [&](int b) {
        for (int s = g.op_bounds[static_cast<std::size_t>(b)]; s < g.op_bounds[static_cast<std::size_t>(b) + 1U]; ++s) {
            const int l = g.op_seg[static_cast<std::size_t>(s)];
            const int c0 = g.cell_ptr[l], c1 = g.cell_ptr[l + 1];
            int runs = c1 > c0 ? 1 : 0;
            for (int c = c0 + 1; c < c1; ++c) runs += (cF[c] != cF[c - 1] || cT[c] != cT[c - 1] + 1) ? 1 : 0;
            ptr[static_cast<std::size_t>(s) + 1U] = runs;
        }
    });
    ptr[0] = 0;
    long long total = 0;
    for (int s = 0; s < g.L_op; ++s) {
        total += ptr[static_cast<std::size_t>(s) + 1U];
        ptr[static_cast<std::size_t>(s) + 1U] = static_cast<int>(std::min<long long>(total, std::numeric_limits<int>::max()));
    }
    return total;
}

// Builds the rest of the structure after count_runs: the runs, the firm transpose and its items, the month counts,
// the components and their anchors, the stretches, and the partition of the worker pass. Every allocation is made
// before the parallel regions (std::bad_alloc reaches the caller); every partition is fixed by the data and by
// `blocks`.
inline void fill_runs(const Geometry& g, const Team& team, int blocks, int jF, int jT, long long R_total, Runs& u,
                      RunsBuildClock* clock = nullptr) {
    using runs_detail::find_root;
    using runs_detail::unite;
    auto t0 = std::chrono::steady_clock::now();
    const int B = std::max(1, blocks);
    u.jF = jF;
    u.jT = jT;
    u.offF = g.offset[static_cast<std::size_t>(jF)];
    u.offT = g.offset[static_cast<std::size_t>(jT)];
    u.F = g.offset[static_cast<std::size_t>(jF) + 1U] - u.offF;
    u.T = g.offset[static_cast<std::size_t>(jT) + 1U] - u.offT;
    u.m = g.m;
    u.R = static_cast<int>(R_total);
    u.blocks = B;
    const int F = u.F, T = u.T, R = u.R;
    const int* cF = g.cc[static_cast<std::size_t>(jF)];
    const int* cT = g.cc[static_cast<std::size_t>(jT)];
    const int op_parts = static_cast<int>(g.op_bounds.size()) - 1;
    const std::size_t T1 = static_cast<std::size_t>(T) + 1U;

    u.run_firm.allocate(static_cast<std::size_t>(R));
    u.run_begin.allocate(static_cast<std::size_t>(R));
    u.run_end.allocate(static_cast<std::size_t>(R));
    // Per block of the fill: runs per firm, the month counts and the coverage of adjacent months as integer
    // differences, and the parents of the month union of the block's workers.
    std::vector<int> firm_count(static_cast<std::size_t>(op_parts) * static_cast<std::size_t>(F), 0);
    std::vector<long long> count_diff(static_cast<std::size_t>(op_parts) * T1, 0);
    std::vector<long long> cover_diff(static_cast<std::size_t>(op_parts) * T1, 0);
    std::vector<int> month_parent(static_cast<std::size_t>(op_parts) * static_cast<std::size_t>(T));
    team.run(op_parts, [&](int b) {
        int* fc = firm_count.data() + static_cast<std::size_t>(b) * static_cast<std::size_t>(F);
        long long* cd = count_diff.data() + static_cast<std::size_t>(b) * T1;
        long long* vd = cover_diff.data() + static_cast<std::size_t>(b) * T1;
        int* mp = month_parent.data() + static_cast<std::size_t>(b) * static_cast<std::size_t>(T);
        for (int t = 0; t < T; ++t) mp[t] = t;
        for (int s = g.op_bounds[static_cast<std::size_t>(b)]; s < g.op_bounds[static_cast<std::size_t>(b) + 1U]; ++s) {
            const int l = g.op_seg[static_cast<std::size_t>(s)];
            const int c0 = g.cell_ptr[l], c1 = g.cell_ptr[l + 1];
            if (c1 <= c0) continue;  // no cell, no run (as count_runs)
            int r = u.seg_ptr[static_cast<std::size_t>(s)];
            int start = c0;
            const int first_month = cT[c0];
            // The segment's last run ends at c1; the loop leaves there instead of stepping past it (round 19,
            // finding 5: c1 may be INT_MAX, and ++c would then overflow).
            for (int c = c0 + 1;; ++c) {
                const bool last = c == c1;
                if (!last && cF[c] == cF[c - 1] && cT[c] == cT[c - 1] + 1) continue;
                const int f = cF[start];
                const int a = cT[start];
                const int e = cT[c - 1] + 1;
                u.run_firm[static_cast<std::size_t>(r)] = f;
                u.run_begin[static_cast<std::size_t>(r)] = static_cast<std::uint16_t>(a);
                u.run_end[static_cast<std::size_t>(r)] = static_cast<std::uint16_t>(e);
                ++fc[f];
                cd[a] += 1;
                cd[e] -= 1;
                if (e - 1 > a) {  // the pairs (t, t + 1), a <= t <= e - 2, are covered
                    vd[a] += 1;
                    vd[e - 1] -= 1;
                }
                unite(mp, first_month, a);
                ++r;
                if (last) break;
                start = c;
            }
        }
    });
    const auto t1 = std::chrono::steady_clock::now();

    // Month counts and the month components (exact integers; the blocks' unions merged in block order).
    u.month_count.assign(static_cast<std::size_t>(T), 0.0);
    std::vector<int> parent(static_cast<std::size_t>(T));
    for (int t = 0; t < T; ++t) parent[static_cast<std::size_t>(t)] = t;
    {
        long long running = 0, covered = 0;
        for (int t = 0; t < T; ++t) {
            long long dc = 0, dv = 0;
            for (int b = 0; b < op_parts; ++b) {
                dc += count_diff[static_cast<std::size_t>(b) * T1 + static_cast<std::size_t>(t)];
                dv += cover_diff[static_cast<std::size_t>(b) * T1 + static_cast<std::size_t>(t)];
            }
            running += dc;
            covered += dv;
            u.month_count[static_cast<std::size_t>(t)] = static_cast<double>(running);
            if (covered > 0 && t + 1 < T) unite(parent.data(), t, t + 1);
        }
        for (int b = 0; b < op_parts; ++b) {
            int* mp = month_parent.data() + static_cast<std::size_t>(b) * static_cast<std::size_t>(T);
            for (int t = 0; t < T; ++t) unite(parent.data(), t, find_root(mp, t));
        }
    }
    std::vector<int>().swap(month_parent);
    std::vector<long long>().swap(count_diff);
    std::vector<long long>().swap(cover_diff);
    u.month_anchor.assign(static_cast<std::size_t>(T), 0);
    u.month_components = 0;
    for (int t = 0; t < T; ++t) {
        const int root = find_root(parent.data(), t);
        u.month_anchor[static_cast<std::size_t>(t)] = root;
        if (root == t) ++u.month_components;
    }
    u.stretch.assign(static_cast<std::size_t>(T), 0);
    u.drop_end.assign(T1, 0);
    for (int t = 0; t < T; ++t)
        u.stretch[static_cast<std::size_t>(t)] =
            (t == 0 || u.month_anchor[static_cast<std::size_t>(t)] != u.month_anchor[static_cast<std::size_t>(t) - 1U]) ? 1 : 0;
    for (int t = 1; t < T; ++t) u.drop_end[static_cast<std::size_t>(t)] = u.stretch[static_cast<std::size_t>(t)];
    u.drop_end[static_cast<std::size_t>(T)] = 1;

    // The firm transpose: per firm, the blocks' runs in block order, so each list is increasing.
    u.firm_ptr.allocate(static_cast<std::size_t>(F) + 1U);
    u.firm_ptr[0] = 0;
    for (int f = 0; f < F; ++f) {
        int total = 0;
        for (int b = 0; b < op_parts; ++b) {
            int& slot = firm_count[static_cast<std::size_t>(b) * static_cast<std::size_t>(F) + static_cast<std::size_t>(f)];
            const int count = slot;
            slot = total;  // the block's offset inside the firm's list
            total += count;
        }
        u.firm_ptr[static_cast<std::size_t>(f) + 1U] = u.firm_ptr[static_cast<std::size_t>(f)] + total;
    }
    u.firm_run.allocate(static_cast<std::size_t>(R));
    team.run(op_parts, [&](int b) {
        int* cursor = firm_count.data() + static_cast<std::size_t>(b) * static_cast<std::size_t>(F);
        const int r0 = u.seg_ptr[static_cast<std::size_t>(g.op_bounds[static_cast<std::size_t>(b)])];
        const int r1 = u.seg_ptr[static_cast<std::size_t>(g.op_bounds[static_cast<std::size_t>(b) + 1U])];
        for (int r = r0; r < r1; ++r) {
            const int f = u.run_firm[static_cast<std::size_t>(r)];
            u.firm_run[static_cast<std::size_t>(u.firm_ptr[static_cast<std::size_t>(f)] + cursor[f]++)] = r;
        }
    });
    std::vector<int>().swap(firm_count);
    // Items of the firm pass.
    const int item_size = runs_detail::item_size_for(R, B);
    u.item_ptr.allocate(static_cast<std::size_t>(F) + 1U);
    u.item_ptr[0] = 0;
    for (int f = 0; f < F; ++f) {
        const int len = u.firm_ptr[static_cast<std::size_t>(f) + 1U] - u.firm_ptr[static_cast<std::size_t>(f)];
        u.item_ptr[static_cast<std::size_t>(f) + 1U] = u.item_ptr[static_cast<std::size_t>(f)] + (len > 0 ? (len - 1) / item_size + 1 : 0);
    }
    u.items = u.item_ptr[static_cast<std::size_t>(F)];
    u.item_firm.allocate(static_cast<std::size_t>(u.items));
    u.item_begin.allocate(static_cast<std::size_t>(u.items));
    u.item_end.allocate(static_cast<std::size_t>(u.items));
    std::vector<int> item_prefix(static_cast<std::size_t>(u.items) + 1U, 0);
    for (int f = 0; f < F; ++f) {
        int it = u.item_ptr[static_cast<std::size_t>(f)];
        const int e1 = u.firm_ptr[static_cast<std::size_t>(f) + 1U];
        for (int a = u.firm_ptr[static_cast<std::size_t>(f)]; a < e1; a += item_size, ++it) {
            u.item_firm[static_cast<std::size_t>(it)] = f;
            u.item_begin[static_cast<std::size_t>(it)] = a;
            u.item_end[static_cast<std::size_t>(it)] = std::min(e1, a + item_size);
            item_prefix[static_cast<std::size_t>(it) + 1U] = item_prefix[static_cast<std::size_t>(it)] +
                (u.item_end[static_cast<std::size_t>(it)] - a);
        }
    }
    u.item_blocks = balanced_bounds(item_prefix.data(), u.items, 8 * B);
    const auto t2 = std::chrono::steady_clock::now();

    // Firm components: the firms of each worker, joined to the firm of its first run.
    {
        std::vector<int> fp(static_cast<std::size_t>(F));
        for (int f = 0; f < F; ++f) fp[static_cast<std::size_t>(f)] = f;
        for (int s = 0; s < g.L_op; ++s) {
            const int r0 = u.seg_ptr[static_cast<std::size_t>(s)];
            const int r1 = u.seg_ptr[static_cast<std::size_t>(s) + 1U];
            const int f0 = u.run_firm[static_cast<std::size_t>(r0)];
            for (int r = r0 + 1; r < r1; ++r) {
                const int f = u.run_firm[static_cast<std::size_t>(r)];
                if (f != f0) unite(fp.data(), f0, f);
            }
        }
        u.anchor.allocate(static_cast<std::size_t>(g.m));
        for (int i = 0; i < g.m; ++i) u.anchor[static_cast<std::size_t>(i)] = i;
        u.firm_components = 0;
        for (int f = 0; f < F; ++f) {
            const int root = find_root(fp.data(), f);
            if (root == f) ++u.firm_components;
            u.anchor[static_cast<std::size_t>(u.offF + f)] = u.offF + root;
        }
        for (int t = 0; t < T; ++t)
            u.anchor[static_cast<std::size_t>(u.offT + t)] = u.offT + u.month_anchor[static_cast<std::size_t>(t)];
    }
    // The worker pass's blocks, balanced by runs.
    u.seg_bounds = balanced_bounds(u.seg_ptr.data(), g.L_op, B);
    const auto t3 = std::chrono::steady_clock::now();
    u.bytes = runs_structure_bytes(R, F, T, g.L_op, B, &u.peak_bytes);
    if (clock != nullptr) {
        clock->fill = std::chrono::duration<double>(t1 - t0).count();
        clock->transpose = std::chrono::duration<double>(t2 - t1).count();
        clock->components = std::chrono::duration<double>(t3 - t2).count();
    }
}

// Reserves the product's workspace for W lanes.
inline void reserve_runs_work(const Runs& u, int lanes, RunsWork& work) {
    const std::size_t W = static_cast<std::size_t>(lanes);
    work.value.allocate(static_cast<std::size_t>(u.R) * W);
    work.diff.allocate(static_cast<std::size_t>(u.blocks) * (static_cast<std::size_t>(u.T) + 1U) * W);
    work.partial.allocate(static_cast<std::size_t>(std::max(1, u.items)) * W);
    work.h.allocate(static_cast<std::size_t>(u.T) * W);
    work.prefix.allocate(static_cast<std::size_t>(u.T) * W);
    work.before.allocate(static_cast<std::size_t>(u.T) * W);
    work.bytes = runs_work_bytes(u.R, u.T, u.items, u.blocks, lanes);
}

// The centred month direction and its prefix sums inside each stretch.
template <int W>
RPCG_EXACT_FP inline void runs_month_prefix(const Runs& u, const double* pT, double* h, double* prefix, double* before) {
    RPCG_EXACT_FP_BODY
    for (int t = 0; t < u.T; ++t) {
        const double* a = pT + static_cast<std::size_t>(u.month_anchor[static_cast<std::size_t>(t)]) * W;
        const double* pt = pT + static_cast<std::size_t>(t) * W;
        double* ht = h + static_cast<std::size_t>(t) * W;
        double* bt = before + static_cast<std::size_t>(t) * W;
        double* qt = prefix + static_cast<std::size_t>(t) * W;
        const bool restart = u.stretch[static_cast<std::size_t>(t)] != 0;
        for (int w = 0; w < W; ++w) {
            ht[w] = pt[w] - a[w];
            bt[w] = restart ? 0.0 : prefix[(static_cast<std::size_t>(t) - 1U) * W + static_cast<std::size_t>(w)];
            qt[w] = bt[w] + ht[w];
        }
    }
}

// One block of the worker pass: for each worker, the mean of its centred values, then n_r v_r + Y_r of each run
// and the range additions of v_r as the block's month differences.
template <int W>
RPCG_EXACT_FP inline void runs_worker_block(const Runs& u, const Geometry& g, const double* pF, const double* prefix,
                                            const double* before, double* value, double* diff, int s0, int s1) {
    RPCG_EXACT_FP_BODY
    const std::size_t width = (static_cast<std::size_t>(u.T) + 1U) * W;
    for (std::size_t i = 0; i < width; ++i) diff[i] = 0.0;
    for (int s = s0; s < s1; ++s) {
        const int l = g.op_seg[static_cast<std::size_t>(s)];
        const int r0 = u.seg_ptr[static_cast<std::size_t>(s)];
        const int r1 = u.seg_ptr[static_cast<std::size_t>(s) + 1U];
        const double* p0 = pF + static_cast<std::size_t>(u.run_firm[static_cast<std::size_t>(r0)]) * W;
        double acc[W];
        for (int w = 0; w < W; ++w) acc[w] = 0.0;
        for (int r = r0; r < r1; ++r) {
            const double* pf = pF + static_cast<std::size_t>(u.run_firm[static_cast<std::size_t>(r)]) * W;
            const int a = u.run_begin[static_cast<std::size_t>(r)];
            const int b = u.run_end[static_cast<std::size_t>(r)];
            const double n = static_cast<double>(b - a);
            const double* hi = prefix + static_cast<std::size_t>(b - 1) * W;
            const double* lo = before + static_cast<std::size_t>(a) * W;
            for (int w = 0; w < W; ++w) {
                const double d = pf[w] - p0[w];
                const double y = hi[w] - lo[w];
                acc[w] += n * d + y;
            }
        }
        const double inv = g.seg_inv[static_cast<std::size_t>(l)];
        double mean[W];
        for (int w = 0; w < W; ++w) mean[w] = acc[w] * inv;
        for (int r = r0; r < r1; ++r) {
            const double* pf = pF + static_cast<std::size_t>(u.run_firm[static_cast<std::size_t>(r)]) * W;
            const int a = u.run_begin[static_cast<std::size_t>(r)];
            const int b = u.run_end[static_cast<std::size_t>(r)];
            const double n = static_cast<double>(b - a);
            const double* hi = prefix + static_cast<std::size_t>(b - 1) * W;
            const double* lo = before + static_cast<std::size_t>(a) * W;
            double* out = value + static_cast<std::size_t>(r) * W;
            double* da = diff + static_cast<std::size_t>(a) * W;
            double* db = diff + static_cast<std::size_t>(b) * W;
            const bool drop = u.drop_end[static_cast<std::size_t>(b)] != 0;
            for (int w = 0; w < W; ++w) {
                const double d = pf[w] - p0[w];
                const double y = hi[w] - lo[w];
                const double v = d - mean[w];
                out[w] = n * v + y;
                da[w] += v;
                if (!drop) db[w] -= v;
            }
        }
    }
}

// One block of items of the firm pass: each item's sum of n_r v_r + Y_r over its runs, in increasing order.
template <int W>
RPCG_EXACT_FP inline void runs_firm_items(const Runs& u, const double* value, double* partial, int i0, int i1) {
    RPCG_EXACT_FP_BODY
    for (int it = i0; it < i1; ++it) {
        double acc[W];
        for (int w = 0; w < W; ++w) acc[w] = 0.0;
        const int e1 = u.item_end[static_cast<std::size_t>(it)];
        for (int a = u.item_begin[static_cast<std::size_t>(it)]; a < e1; ++a) {
#if defined(__GNUC__) || defined(__clang__)
            if (a + 16 < e1)
                __builtin_prefetch(value + static_cast<std::size_t>(u.firm_run[static_cast<std::size_t>(a) + 16U]) * W, 0, 0);
#endif
            const double* src = value + static_cast<std::size_t>(u.firm_run[static_cast<std::size_t>(a)]) * W;
            for (int w = 0; w < W; ++w) acc[w] += src[w];
        }
        double* dst = partial + static_cast<std::size_t>(it) * W;
        for (int w = 0; w < W; ++w) dst[w] = acc[w];
    }
}

// The firms [f0, f1): their items added in order.
template <int W>
RPCG_EXACT_FP inline void runs_firm_sums(const Runs& u, const double* partial, double* qF, int f0, int f1) {
    RPCG_EXACT_FP_BODY
    for (int f = f0; f < f1; ++f) {
        double acc[W];
        for (int w = 0; w < W; ++w) acc[w] = 0.0;
        for (int it = u.item_ptr[static_cast<std::size_t>(f)]; it < u.item_ptr[static_cast<std::size_t>(f) + 1U]; ++it) {
            const double* src = partial + static_cast<std::size_t>(it) * W;
            for (int w = 0; w < W; ++w) acc[w] += src[w];
        }
        double* dst = qF + static_cast<std::size_t>(f) * W;
        for (int w = 0; w < W; ++w) dst[w] = acc[w];
    }
}

// The month pass: the blocks' differences added in block order, their prefix inside each stretch, and
// q_T[t] = N_t h_t + that prefix.
template <int W>
RPCG_EXACT_FP inline void runs_month_pass(const Runs& u, const double* diff, const double* h, double* qT) {
    RPCG_EXACT_FP_BODY
    const std::size_t T1 = static_cast<std::size_t>(u.T) + 1U;
    double running[W];
    for (int w = 0; w < W; ++w) running[w] = 0.0;
    for (int t = 0; t < u.T; ++t) {
        if (u.stretch[static_cast<std::size_t>(t)] != 0)
            for (int w = 0; w < W; ++w) running[w] = 0.0;
        for (int w = 0; w < W; ++w) {
            double total = 0.0;
            for (int b = 0; b < u.blocks; ++b)
                total += diff[(static_cast<std::size_t>(b) * T1 + static_cast<std::size_t>(t)) * W + static_cast<std::size_t>(w)];
            running[w] += total;
        }
        const double count = u.month_count[static_cast<std::size_t>(t)];
        const double* ht = h + static_cast<std::size_t>(t) * W;
        double* qt = qT + static_cast<std::size_t>(t) * W;
        for (int w = 0; w < W; ++w) qt[w] = count * ht[w] + running[w];
    }
}

// out = S in through the runs (m x W, interleaved as everywhere in the tier).
template <int W>
inline void apply_runs(const Runs& u, const Geometry& g, const Team& team, const double* in, double* out,
                       RunsWork& work) {
    const double* pF = in + static_cast<std::size_t>(u.offF) * W;
    const double* pT = in + static_cast<std::size_t>(u.offT) * W;
    double* qF = out + static_cast<std::size_t>(u.offF) * W;
    double* qT = out + static_cast<std::size_t>(u.offT) * W;
    runs_month_prefix<W>(u, pT, work.h.data(), work.prefix.data(), work.before.data());
    const std::size_t block_width = (static_cast<std::size_t>(u.T) + 1U) * W;
    const int blocks = static_cast<int>(u.seg_bounds.size()) - 1;
    team.run(blocks, [&](int b) {
        runs_worker_block<W>(u, g, pF, work.prefix.data(), work.before.data(), work.value.data(),
                             work.diff.data() + static_cast<std::size_t>(b) * block_width,
                             u.seg_bounds[static_cast<std::size_t>(b)], u.seg_bounds[static_cast<std::size_t>(b) + 1U]);
    });
    const int item_blocks = static_cast<int>(u.item_blocks.size()) - 1;
    team.run(item_blocks, [&](int blk) {
        runs_firm_items<W>(u, work.value.data(), work.partial.data(), u.item_blocks[static_cast<std::size_t>(blk)],
                           u.item_blocks[static_cast<std::size_t>(blk) + 1U]);
    });
    const int units = (u.F + kVectorUnit - 1) / kVectorUnit;
    team.run(units, [&](int unit) {
        runs_firm_sums<W>(u, work.partial.data(), qF, unit * kVectorUnit, std::min(u.F, (unit + 1) * kVectorUnit));
    });
    runs_month_pass<W>(u, work.diff.data(), work.h.data(), qT);
}

// The curvature's sums over the reduced levels [i0, i1): acc[w] += (p_i - p_anchor(i)) q_i.
template <int W>
RPCG_EXACT_FP inline void runs_curvature_rows(const Runs& u, int i0, int i1, const double* pv, const double* q,
                                              double* acc) {
    RPCG_EXACT_FP_BODY
    for (int i = i0; i < i1; ++i) {
        const double* pa = pv + static_cast<std::size_t>(u.anchor[static_cast<std::size_t>(i)]) * W;
        const double* pi = pv + static_cast<std::size_t>(i) * W;
        const double* qi = q + static_cast<std::size_t>(i) * W;
        for (int w = 0; w < W; ++w) acc[w] += (pi[w] - pa[w]) * qi[w];
    }
}

// The units' partial sums of the curvature added in unit order, as written.
template <int W>
RPCG_EXACT_FP inline void runs_curvature_total(const double* buffer, int units, double* total) {
    RPCG_EXACT_FP_BODY
    for (int w = 0; w < W; ++w) total[w] = 0.0;
    for (int unit = 0; unit < units; ++unit)
        for (int w = 0; w < W; ++w) total[w] += buffer[static_cast<std::size_t>(unit) * W + static_cast<std::size_t>(w)];
}

// p'Sp per lane from q = S p, with the centred direction, in fixed units added in order (as lane_sums); `buffer`
// holds at least ceil(m / kVectorUnit) * W doubles.
template <int W>
inline void runs_curvature(const Runs& u, const Team& team, double* buffer, const double* pv, const double* q,
                           double* total) {
    const int units = std::max(1, (u.m + kVectorUnit - 1) / kVectorUnit);
    team.run(units, [&](int unit) {
        double acc[W];
        for (int w = 0; w < W; ++w) acc[w] = 0.0;
        runs_curvature_rows<W>(u, unit * kVectorUnit, std::min(u.m, (unit + 1) * kVectorUnit), pv, q, acc);
        std::memcpy(buffer + static_cast<std::size_t>(unit) * W, acc, sizeof(acc));
    });
    runs_curvature_total<W>(buffer, units, total);
}

// Builds the structure for the geometry's long and short effect (runs_positions, the same choice as runs_shape),
// without the rest of runs_shape (tests apply the product to any two-effect unmerged geometry with at most
// kRunsMaxShort months, naming the short effect). Returns Ok, or the reason the structure was not built: Effects,
// Levels (no assignment, or more than kRunsMaxShort months), Merged, Empty, Cost (8 R > C_op, only when
// `cost_rule`), Memory (the structure and its workspace above `room` bytes, counted before their reservation).
// std::bad_alloc reaches the caller.
inline RunsReason build_runs(const Geometry& g, const Team& team, int blocks, int lanes, bool cost_rule,
                             std::size_t room, Runs& u, RunsBuildClock* clock = nullptr, int short_position = -1) {
    const auto t0 = std::chrono::steady_clock::now();
    int jF = -1, jT = -1;
    if (g.nb != 2) return RunsReason::Effects;
    if (!runs_positions(g, &jF, &jT, short_position)) return RunsReason::Levels;
    if (g.merged || g.mult != nullptr) return RunsReason::Merged;
    const int T = g.offset[static_cast<std::size_t>(jT) + 1U] - g.offset[static_cast<std::size_t>(jT)];
    const int F = g.offset[static_cast<std::size_t>(jF) + 1U] - g.offset[static_cast<std::size_t>(jF)];
    if (T < 1 || T > kRunsMaxShort) return RunsReason::Levels;
    if (g.L_op <= 0) return RunsReason::Empty;
    const std::size_t seg_bytes = 4U * (static_cast<std::size_t>(g.L_op) + 1U);
    if (seg_bytes > room) return RunsReason::Memory;
    const long long R = count_runs(g, team, jF, jT, u);
    u.R = static_cast<int>(std::min<long long>(R, std::numeric_limits<int>::max()));  // the trace's, also on a refusal
    const auto t1 = std::chrono::steady_clock::now();
    if (cost_rule && 8LL * R > g.C_op) return RunsReason::Cost;
    // The build's peak (the structure with its temporaries) and the workspace counted as if they coexisted: a
    // bound from the dimensions alone, checked against the room before anything else is reserved.
    std::size_t peak = 0;
    runs_structure_bytes(R, F, T, g.L_op, blocks, &peak);
    const int item_bound = static_cast<int>(std::min<long long>(
        std::numeric_limits<int>::max(), F + R / runs_detail::item_size_for(R, blocks) + 1));
    const std::size_t work = runs_work_bytes(R, T, item_bound, blocks, lanes);
    if (peak > room || work > room - peak) return RunsReason::Memory;
    fill_runs(g, team, blocks, jF, jT, R, u, clock);
    if (clock != nullptr) {
        clock->count = std::chrono::duration<double>(t1 - t0).count();
        clock->total = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
    return RunsReason::Ok;
}

}  // namespace internal

// Tests only (XHDFE_TEST_REDUCED_PCG_RUNS_FAIL, read by the CPU adapter): the failure injected once the attempt has
// started more than RunsState::fail_after compressed products (a decline of the recurrence, an allocation failure or
// an exception), or after the attempt's solve (Trigger, Certificate: the adapter's own).
enum class RunsFail : int {
    None = 0,
    NonFinite,
    Breakdown,
    Stall,
    Projected,
    Ceiling,
    Memory,
    Exception,
    Trigger,
    Certificate,
};

// The record of one attempt with the runs product, owned by the CPU adapter (Config::runs points to it), so that it
// outlives solve() and an exception inside it: the static admission, the late admission, what the recurrence did
// (written before each product), and the structure while the recurrence uses it (the adapter releases it after
// solve(), before the certificate).
struct RunsState {
    bool interval2 = false;
    IntervalReport intervals;
    bool used() const noexcept { return applied || intervals.compressed_products > 0; }
    // The static admission (the adapter): the first condition that failed, or "none".
    const char* scope = "none";
    // The late admission (runs_admit), at most once per attempt.
    bool tried = false;
    int probe_k = -1;                     // the iteration whose probe closed
    const char* probe_decision = "none";  // the joint factor's decision there
    double remaining = 0.0;               // the probe's projected Jacobi steps
    const char* reason = "not_reached";   // used | probe | inactive | remaining | <RunsReason> | alloc | not_reached
    int admitted_k = -1;                  // the iteration after which the runs product began (-1: never)
    // The geometry and the structure (from the admission).
    int L = 0, L_op = 0, F = 0, T = 0, R = 0, firm_components = 0, month_components = 0;
    long long C_op = 0;
    bool firm_transposed = false;         // the engine's class of the long effect (a representation, round 17, Q5)
    std::size_t room = 0, bytes = 0, peak_bytes = 0, work_bytes = 0;
    double build_seconds = 0.0, count_seconds = 0.0, fill_seconds = 0.0, transpose_seconds = 0.0,
           components_seconds = 0.0;
    // The recurrence, written before each search product. A product is counted when it begins: an injected failure
    // after `fail_after` compressed products stops the next one before it is applied (with 5: five completed, the
    // sixth begun and counted, last_k = admission + 5, started = last_k + 1; round 19, finding 6).
    bool applied = false;                 // a compressed product was begun
    int last_k = 0;                       // the iterations completed (the adapter raises it to the report's count
                                          // once solve() returns, e.g. after the joint factor's continuation)
    int started = 0;                      // the search directions begun
    long long full_products = 0;          // search products begun through the cells
    long long compressed_products = 0;    // search products begun through the runs
    long long replacements = 0;           // r = g - S x passes (cells)
    double compressed_seconds = 0.0;      // the compressed products and their curvature
    // Round 19 (finding 2): the attempt's report as it stood at the admission, before the first compressed product.
    // An exception out of solve() loses solve()'s own report; the adapter then moves this one in, so that the
    // optimisation log still records the probe's history (the joint factor, D10, the partition) and the trace its plan.
    Report admitted_report;
    bool admitted_report_saved = false;
    // Tests only.
    RunsFail fail = RunsFail::None;
    long long fail_after = 0;
    bool fail_alloc = false;              // the reservation of the structure fails at the admission
    // The discard (the adapter).
    bool discarded = false;
    const char* discard_reason = "none";
    int discarded_iterations = 0;
    // The structure and its workspace while the recurrence uses them.
    std::unique_ptr<internal::Runs> runs;
    std::unique_ptr<internal::RunsWork> work;
    void release() noexcept {
        runs.reset();
        work.reset();
    }
};

// XHDFE_TEST_REDUCED_PCG_RUNS_FAIL=<kind>[:<after>] (tests only; read once per process): the failure injected after
// `after` compressed products (default 5): nonfinite, breakdown, stall, projected, ceiling, memory, exception (in the
// recurrence), trigger, certificate (the adapter's), or alloc (the reservation at the admission fails).
struct RunsTestFail {
    RunsFail fail = RunsFail::None;
    long long after = 5;
    bool alloc = false;
};

inline const RunsTestFail& runs_test_fail() {
    static const RunsTestFail hook = [] {
        RunsTestFail h;
        const char* e = std::getenv("XHDFE_TEST_REDUCED_PCG_RUNS_FAIL");
        if (e == nullptr) return h;
        const char* colon = std::strchr(e, ':');
        const std::size_t len = colon != nullptr ? static_cast<std::size_t>(colon - e) : std::strlen(e);
        static const std::pair<const char*, RunsFail> kinds[] = {
            {"nonfinite", RunsFail::NonFinite}, {"breakdown", RunsFail::Breakdown}, {"stall", RunsFail::Stall},
            {"projected", RunsFail::Projected}, {"ceiling", RunsFail::Ceiling},     {"memory", RunsFail::Memory},
            {"exception", RunsFail::Exception}, {"trigger", RunsFail::Trigger},     {"certificate", RunsFail::Certificate}};
        for (const auto& k : kinds)
            if (std::strlen(k.first) == len && std::strncmp(e, k.first, len) == 0) h.fail = k.second;
        if (len == 5 && std::strncmp(e, "alloc", 5) == 0) h.alloc = true;
        if (colon != nullptr) {
            char* end = nullptr;
            const long long after = std::strtoll(colon + 1, &end, 10);
            if (end != colon + 1 && *end == '\0' && after >= 0) h.after = after;
        }
        return h;
    }();
    return hook;
}

// The static admission of one attempt (the CPU adapter, before solve()): "none", or the first condition that keeps
// the runs out of it. allow_runs: the regressor's (no cache or mobility profile in effect, whose keys do not carry the
// request, and not the projection of a fit with saved effects); joint: the attempt continues with the joint factor's
// probe (CPU, reghdfe-comparable, D10, a positive tolerance); one group of columns; no short-effect split; and the
// iteration reserve: the experimental attempt (max_iter_tier steps) and the original attempt whole (min(1500,
// maxiter)) within the fit's maxiter (round 13, 1.1.3).
inline const char* runs_static_scope(bool allow_runs, bool joint, double chat_stop, int effects, int cols, bool split,
                                     int max_iter_option, int max_iter_tier) noexcept {
    if (!allow_runs) return "allow_runs";
    if (!joint) return "joint";
    if (!(chat_stop > 0.0)) return "chat_stop";
    if (effects != 3) return "effects";
    if (cols > 8) return "groups";
    if (split) return "split";
    const long long reserve = std::min<long long>(1500, std::max(0, max_iter_option));
    if (static_cast<long long>(max_iter_option) < static_cast<long long>(max_iter_tier) + reserve) return "reserve";
    return "none";
}

// The fields of the trace line `xhdfe reduced_pcg event=runs` (the adapter writes it, trace level 1, when the runs were
// applied or the fit asked for them): the static and the late admission, the structure, what the recurrence did and
// the discard.
// L - L_op is the number of segments outside the operator (round 17, Q3). The counts of products are the record's:
// full_products (the search products through the cells) and compressed_products never borrow the optimisation log's
// codes (round 13, 1.4; round 17, Q1).
inline std::string runs_trace_fields(const RunsState& s) {
    std::ostringstream out;
    out.precision(10);
    const bool in_scope = std::strcmp(s.scope, "none") == 0;
    // As e(opt_diagnostics) says it (record_runs in the adapter): a refusal by the geometry is not eligible either.
    using internal::RunsReason;
    bool eligible = in_scope;
    for (int why = static_cast<int>(RunsReason::Effects); why <= static_cast<int>(RunsReason::Memory); ++why)
        if (std::strcmp(s.reason, internal::runs_reason_name(static_cast<RunsReason>(why))) == 0) eligible = false;
    out << "requested=1 eligible=" << (eligible ? 1 : 0) << " scope=" << s.scope
        << " reason=" << (in_scope ? s.reason : "scope") << " probe_k=" << s.probe_k
        << " probe_decision=" << s.probe_decision << " remaining=" << s.remaining << " k=" << s.admitted_k
        << " L=" << s.L << " L_op=" << s.L_op << " L_outside=" << (s.L - s.L_op) << " C_op=" << s.C_op
        << " F=" << s.F << " T=" << s.T << " R=" << s.R << " firm_transposed=" << (s.firm_transposed ? 1 : 0)
        << " firm_components=" << s.firm_components << " month_components=" << s.month_components
        << " room=" << s.room << " bytes=" << s.bytes << " peak_bytes=" << s.peak_bytes << " work_bytes=" << s.work_bytes
        << " full_products=" << s.full_products << " compressed_products=" << s.compressed_products
        << " replacements=" << s.replacements << " iterations=" << s.last_k << " started=" << s.started
        << " build_seconds=" << s.build_seconds << " count_seconds=" << s.count_seconds
        << " fill_seconds=" << s.fill_seconds << " transpose_seconds=" << s.transpose_seconds
        << " components_seconds=" << s.components_seconds << " compressed_seconds=" << s.compressed_seconds
        << " discarded=" << (s.discarded ? 1 : 0) << " discard_reason=" << s.discard_reason
        << " discarded_iterations=" << s.discarded_iterations;
    return out.str();
}

namespace internal {

// The search product about to start (iteration k + 1): the record kept before it, and a test's injected failure.
inline Decline runs_before_product(RunsState& s, int k, bool compressed) {
    s.last_k = k;
    s.started = k + 1;
    if (compressed) {
        s.applied = true;
        ++s.compressed_products;
    } else {
        ++s.full_products;
    }
    if (!compressed || s.fail == RunsFail::None || s.compressed_products <= s.fail_after) return Decline::None;
    const RunsFail fail = s.fail;
    s.fail = RunsFail::None;
    switch (fail) {
        case RunsFail::NonFinite: return Decline::NonFinite;
        case RunsFail::Breakdown: return Decline::Breakdown;
        case RunsFail::Stall: return Decline::Stall;
        case RunsFail::Projected: return Decline::Projected;
        case RunsFail::Ceiling: return Decline::Ceiling;
        case RunsFail::Memory: throw std::bad_alloc();
        case RunsFail::Exception: throw std::runtime_error("package F test: injected exception");
        default: s.fail = fail; return Decline::None;  // the adapter's (Trigger, Certificate)
    }
}

// The late admission (once per attempt, out of line): at the end of the iteration whose probe closed, the runs are
// built when the decision is exactly "budget" without a factor (one group: a built factor would have been reused),
// some lane is still active, the probe projects at least kRunsMinRemaining steps, the geometry has the shape of
// runs_shape, 8 R <= C_op, and the structure and its workspace fit the room the attempt has left (its budget minus
// what it holds, a checked subtraction). Any refusal or failed reservation leaves nothing allocated and the
// recurrence on the cells.
template <int W>
RPCG_NOINLINE void runs_admit(const Config& cfg, const Geometry& g, const Team& team, const Report& rep,
                              const Lane* lane, int width, int k, long long hinted_applies) {
    RunsState& s = *cfg.runs;
    s.tried = true;
    s.probe_k = k;
    const EscalationReport& er = rep.escalation;
    s.probe_decision = er.probe_decision;
    s.remaining = er.probe_remaining;
    s.L = g.L;
    s.L_op = g.L_op;
    s.C_op = g.C_op;
    if (!er.closed || er.built || std::strcmp(er.probe_decision, "budget") != 0) {
        s.reason = "probe";
        return;
    }
    bool active = false;
    for (int w = 0; w < width; ++w) active = active || lane[w].active;
    if (!active) {
        s.reason = "inactive";
        return;
    }
    if (!(er.probe_remaining >= kRunsMinRemaining)) {
        s.reason = "remaining";
        return;
    }
    const RunsReason shape = runs_shape(g);
    if (shape != RunsReason::Ok) {
        s.reason = runs_reason_name(shape);
        return;
    }
    int jF = -1, jT = -1;
    runs_positions(g, &jF, &jT);
    s.firm_transposed = g.large[static_cast<std::size_t>(jF)] != 0;
    // The levels of the two effects, from the geometry, so that the trace carries them also on a refusal.
    s.F = g.offset[static_cast<std::size_t>(jF) + 1U] - g.offset[static_cast<std::size_t>(jF)];
    s.T = g.offset[static_cast<std::size_t>(jT) + 1U] - g.offset[static_cast<std::size_t>(jT)];
    const std::size_t used = rep.bytes + rep.apply_extra;
    s.room = cfg.memory_budget > used ? cfg.memory_budget - used : 0;
    const auto t0 = std::chrono::steady_clock::now();
    try {
        auto u = std::make_unique<Runs>();
        auto work = std::make_unique<RunsWork>();
        RunsBuildClock clock;
        const RunsReason why = build_runs(g, team, std::max(1, cfg.blocks), W, true, s.room, *u, &clock);
        s.R = u->R;
        s.count_seconds = clock.count;
        s.fill_seconds = clock.fill;
        s.transpose_seconds = clock.transpose;
        s.components_seconds = clock.components;
        if (why != RunsReason::Ok) {
            s.reason = runs_reason_name(why);
            s.build_seconds = seconds_since(t0);
            return;
        }
        if (s.fail_alloc) throw std::bad_alloc();  // tests only
        reserve_runs_work(*u, W, *work);
        s.admitted_report = rep;  // round 19, finding 2 (a copy: inside the protected admission)
        s.admitted_report.hinted_applies = hinted_applies;  // the Report takes them only when the group ends
        s.admitted_report_saved = true;
        s.firm_components = u->firm_components;
        s.month_components = u->month_components;
        s.bytes = u->bytes;
        s.peak_bytes = u->peak_bytes;
        s.work_bytes = work->bytes;
        s.runs = std::move(u);
        s.work = std::move(work);
        s.admitted_k = k;
        s.reason = "used";
    } catch (const std::bad_alloc&) {
        s.release();
        s.reason = "alloc";
    }
    s.build_seconds = seconds_since(t0);
}

// run_group_runs<W>: run_group_joint<W> word for word under its own name plus the three blocks of
// tests/reduced_pcg_runs_source_contract.py
// (generated from them; regenerated and reviewed after any change of run_group_joint).
template <int W>
inline Decline run_group_runs(const Problem& p, const Config& cfg, const Geometry& g, const Team& team,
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
                         "runs")) {
#endif
    team.run(rparts, [&](int b) {
        double* acc = x + static_cast<std::size_t>(b) * mw;
        std::fill(acc, acc + mw, 0.0);
        double st[kStats * W];
        for (int s = 0; s < kStats * W; ++s) st[s] = 0.0;
        // The level mean as hi + delta, so the deviations sum to zero at the
        // precision of the deviations, not of the mean (rhs_segment).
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
#if RPCG_RHS_GROUPS
    }
#endif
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
        // Package F (hypothesis 1): once admitted, the search product goes through the runs and the curvature
        // reads the direction centred on its components; before that, the product and the sums of today. What
        // the attempt did is kept in Config::runs before the product, so that it survives an exception.
        const bool compressed = cfg.runs->runs != nullptr;
        const Decline injected = runs_before_product(*cfg.runs, k, compressed);
        if (injected != Decline::None) return finish(injected);
        if (compressed) {
            const auto runs_t0 = std::chrono::steady_clock::now();
#if RPCG_REDUCED_ORIGIN
            const double* direction = work.origin_plan ? work.origin_plan->right<W>(g, pv) : pv;
            apply_runs<W>(*cfg.runs->runs, g, team, direction, q, *cfg.runs->work);
            if (work.origin_plan) work.origin_plan->left<W>(g, q);
#else
            apply_runs<W>(*cfg.runs->runs, g, team, pv, q, *cfg.runs->work);
#endif
            runs_curvature<W>(*cfg.runs->runs, team, work.units.data(), pv, q, tot);
            cfg.runs->compressed_seconds += seconds_since(runs_t0);
        } else {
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
                const double physical = work.original_value(i, w, xv);
                acc[2 * W + w] += diag[i] * physical * physical;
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
            ++cfg.runs->replacements;  // package F: the replacement stays on the cells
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
        // Package F (hypothesis 1): the iterations done, kept apart from the Report; the late admission, once, at
        // the end of the iteration whose probe closed (6 or 12).
        cfg.runs->last_k = k;
        if (cfg.runs->runs == nullptr && !cfg.runs->tried && rep.escalation.closed)
            runs_admit<W>(cfg, g, team, rep, lane, width, k, work.hinted_applies);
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

#if RPCG_REDUCED_ORIGIN
    if (work.origin_plan) work.origin_plan->restore<W>(x, col0);
#endif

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
        residual_part<W>(p, cfg, g, i0, i1, x, vbar, corr, col, res, width, &rows_ahead);
    });
    rep.residual_seconds += seconds_since(t0);
    store_effects<W>(p, g, team, x, vbar, corr, col0, width);

    report_lanes();
    return Decline::None;
}
// end of run_group_runs

// The recurrence with the runs product for W lanes (src/reduced_schur_runs.cpp); run_group_joint_dispatch
// (src/reduced_schur_joint.cpp) takes it when Config::runs is set.
Decline run_group_runs_dispatch(int lanes, const Problem& p, const Config& cfg, const Geometry& g, const Team& team,
                                Work& work, int col0, int width, Report& rep);

}  // namespace internal
}  // namespace reduced_pcg
}  // namespace hdfe

#endif  // HDFE_REDUCED_SCHUR_RUNS_HPP
