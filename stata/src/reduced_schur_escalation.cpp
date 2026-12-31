// P2a: the preconditioner of the reduced tier's escalation (see reduced_schur_escalation.hpp).
// A translation unit of its own, with Eigen's sparse modules; in a fit its only user is the
// CPU adapter (reduced_schur_pcg.cpp), and only under XHDFE_REDUCED_PCG_ESCALATE.
//
// Everything here runs in a fixed order and the bits do not depend on the team. The values pass
// (G1, perf/g1-joint-values-20261204) runs on the fit's team (FactorEscalation::set_team): each
// column of the triangle is computed whole by one worker, with the serial path's kernel and its
// order of operations, into its own range of the triangle; XHDFE_REDUCED_PCG_JOINT_VALUES_PARALLEL=0
// runs it in series. G2 (perf/g2-probe-pattern-20261206) runs on the same team the probe's segment
// loop (contiguous ranges of operator segments, each written by the serial path's kernel from the
// upper bound of its range, then moved down in increasing order in series) and the pattern's counts
// (each row counted whole by one worker with the serial path's kernel; the column pointers, max_t and
// sort_units then in series, by the serial pass's operations and order);
// XHDFE_REDUCED_PCG_JOINT_PROBE_PARALLEL=0 and XHDFE_REDUCED_PCG_JOINT_PATTERN_PARALLEL=0 run them in
// series. Package E (E1, 15dec2026) runs the probe's transpose on the same team (contiguous intervals
// of operator segments, the counts and cursors per interval and level, the same arrays as the serial
// transpose; XHDFE_REDUCED_PCG_JOINT_TRANSPOSE_PARALLEL=0 runs it in series). The other steps are
// serial. Leo Liu's fixreg assembles the rows of
// the same matrix in parallel with a workspace per thread (assemble_joint,
// crates/fixreg-core/src/operator.rs).
// Non-finite values are detected on the IEEE bits (internal::finite), because the library is
// compiled with -ffast-math.

#include "reduced_schur_escalation.hpp"
#if RPCG_REDUCED_ORIGIN
#include <cfenv>
#include <cstdio>
#include <xmmintrin.h>
#endif
#include "fit_optimisation_log.hpp"
#if RPCG_PAIRED_STATE
#include <iostream>
#include <stdexcept>
#include <xmmintrin.h>
#endif

#include "hdfe/deterministic_parallel.hpp"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <new>
#include <utility>

#include <Eigen/OrderingMethods>
#include <Eigen/SparseCholesky>
#include <Eigen/SparseCore>
#include "bounded_amd.hpp"

namespace hdfe {
namespace reduced_pcg {
namespace escalation {

namespace {

using u64 = std::uint64_t;
using i64 = std::int64_t;
constexpr u64 kU64Max = std::numeric_limits<u64>::max();
// Allocator headers and alignment, charged once per step (Eigen adds up to 64 bytes to each
// of its blocks; the aligned buffers round up to 64 bytes).
constexpr u64 kSlack = 4096;
// S1 (perf/joint-factor-20261130): two of the hard budgets of Leo Liu's fereg 0.5.1 (solve.rs:32-37), declared
// before any measurement, are Constants::max_pattern (the full symmetric pattern with its diagonal, 2 upper - m',
// at most 3e7) and Constants::max_factor (the entries the factor keeps, nnz_L + m', at most 1e8). The third, the
// sum over operator segments of d_l^2 at most 4e8, is read before the engine runs (internal::joint_counts in
// reduced_schur_joint.hpp).

u64 sadd(u64 a, u64 b) noexcept { return a > kU64Max - b ? kU64Max : a + b; }
u64 smul(u64 a, u64 b) noexcept { return (a != 0 && b > kU64Max / a) ? kU64Max : a * b; }
u64 uv(long long v) noexcept { return v > 0 ? static_cast<u64>(v) : 0; }

// Pure byte counts. The forecast must never call admit(): that records
// the step, changes the ledger and can notify an observer.
u64 step_bytes(u64 retained, u64 kept, u64 transient) noexcept {
    return sadd(sadd(retained, kept), sadd(transient, kSlack));
}

struct OrderMemory {
    u64 kept;
    u64 transient;
};

OrderMemory order_memory(u64 live, u64 full) noexcept {
    // Degree, sub, sizes/cursor, nodes, seen, C with AMD's elbow room,
    // AMD's eight work vectors and its permutation.
    const u64 amd_entries = sadd(sadd(full, full / 5), smul(2, live));
    const u64 next = sadd(live, 1);
    const u64 transient = sadd(sadd(smul(4 + 4 + 8 + 4 + 1, live), smul(8, next)),
                               sadd(smul(16, amd_entries), sadd(smul(64, next), smul(8, next))));
    return {smul(8, live), transient};
}

// ceil(log2(v + 1)): the smallest b with 2^b >= v + 1.
u64 log2_ceil_plus1(u64 v) noexcept {
    if (v == kU64Max) return 64;
    const u64 target = v + 1;
    u64 b = 0;
    while (b < 63 && (u64{1} << b) < target) ++b;
    if ((u64{1} << b) < target) ++b;
    return b;
}

double seconds_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

using CholMatrix = Eigen::SparseMatrix<double, Eigen::ColMajor, int>;
using AmdMatrix = Eigen::SparseMatrix<double, Eigen::ColMajor, std::int64_t>;

// Eigen's simplicial LDL' fed with a matrix we already permuted: the preordered analysis and
// factorisation of SimplicialCholeskyBase, which read the upper triangle of `ap` (column k,
// rows i <= k) and copy nothing; no ordering inside (the permutation stays empty).
#if RPCG_REDUCED_ORIGIN
#include "reduced_schur_window_ldlt.hpp"
#else
class PreorderedLdlt : public Eigen::SimplicialLDLT<CholMatrix, Eigen::Upper, Eigen::NaturalOrdering<int>> {
public:
    void analyze(const CholMatrix& ap) { this->analyzePattern_preordered(ap, true); }
    void factor(const CholMatrix& ap) { this->template factorize_preordered<true>(ap); }
    const CholMatrix& lower_matrix() const { return this->m_matrix; }
    const Eigen::VectorXd& diagonal() const { return this->m_diag; }
    Eigen::VectorXd& diagonal_for_tests() { return this->m_diag; }
    void drop_tree() {
        this->m_parent.resize(0);
        this->m_nonZerosPerCol.resize(0);
    }
    // A factor computed into this object's storage (reduced_schur_border.hpp).
    CholMatrix& storage() { return this->m_matrix; }
    Eigen::VectorXd& pivots() { return this->m_diag; }
    void adopt(bool ok) {
        this->m_info = ok ? Eigen::Success : Eigen::NumericalIssue;
        this->Eigen::SparseSolverBase<Eigen::SimplicialLDLT<CholMatrix, Eigen::Upper, Eigen::NaturalOrdering<int>>>::m_isInitialized = true;
        this->m_analysisIsOk = true;
        this->m_factorizationIsOk = true;
    }
};
#endif

inline int bits_set(u64 x) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_popcountll(x);
#else
    int count = 0;
    for (; x != 0; x &= x - 1) ++count;
    return count;
#endif
}

inline int first_bit(u64 x) noexcept {  // x != 0
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_ctzll(x);
#else
    int at = 0;
    for (; (x & 1U) == 0; x >>= 1) ++at;
    return at;
#endif
}

// resize starts the lifetime of every int. Default-initialisation leaves
// the first write to probe_segments or the tail fill. Keep the standard
// allocator's storage, alignment and size limits.
template <class T>
struct ProbeAllocator : std::allocator<T> {
    template <class U> struct rebind { using other = ProbeAllocator<U>; };
    ProbeAllocator() noexcept = default;
    template <class U> ProbeAllocator(const ProbeAllocator<U>&) noexcept {}
    void construct(int* p) noexcept { ::new (static_cast<void*>(p)) int; }
};
using ProbeTable = std::vector<int, ProbeAllocator<int>>;
static_assert(sizeof(ProbeTable) == sizeof(std::vector<int>));

// The probe's private area (note, section 1, step 0; correction 2): per operator segment the
// reduced levels present with their counts (increasing), and the distinct cross pairs of two
// different effects (big index, small index, count), increasing; the transpose level ->
// operator segments, increasing. The geometry is only read.
struct ProbeData {
    ProbeTable u_idx, u_cnt;
    std::vector<i64> u_ptr;
    ProbeTable x_big, x_small, x_cnt;
    std::vector<i64> x_ptr;
    std::vector<i64> tr_ptr;
    ProbeTable tr_seg;
    // Weighted fits (weigh_probe): the weights of the entries u and x and of the operator segments, in two words.
    std::vector<internal::DoubleDouble> u_mass, x_mass, s_mass;
    void clear() {
        std::vector<internal::DoubleDouble>().swap(u_mass);
        std::vector<internal::DoubleDouble>().swap(x_mass);
        std::vector<internal::DoubleDouble>().swap(s_mass);
        ProbeTable().swap(u_idx);
        ProbeTable().swap(u_cnt);
        std::vector<i64>().swap(u_ptr);
        ProbeTable().swap(x_big);
        ProbeTable().swap(x_small);
        ProbeTable().swap(x_cnt);
        std::vector<i64>().swap(x_ptr);
        std::vector<i64>().swap(tr_ptr);
        ProbeTable().swap(tr_seg);
    }

    void zero_tails(i64 du, i64 dx) {
        std::fill(u_idx.begin() + static_cast<std::ptrdiff_t>(du), u_idx.end(), 0);
        std::fill(u_cnt.begin() + static_cast<std::ptrdiff_t>(du), u_cnt.end(), 0);
        std::fill(x_big.begin() + static_cast<std::ptrdiff_t>(dx), x_big.end(), 0);
        std::fill(x_small.begin() + static_cast<std::ptrdiff_t>(dx), x_small.end(), 0);
        std::fill(x_cnt.begin() + static_cast<std::ptrdiff_t>(dx), x_cnt.end(), 0);
    }
};

struct Shape {
    long long widest = 0;   // s
    int live = 0;           // m'
    long long dmax = 0;     // nb C_op: at least sum d_l
    long long xper = 0;     // nb (nb - 1) / 2
    long long xmax = 0;     // C_op xper: at least sum x_l
};

Shape shape_of(const internal::Geometry& g) {
    Shape s;
    for (int t = 0; t < g.L_op; ++t) {
        const int l = g.op_seg[static_cast<std::size_t>(t)];
        s.widest = std::max<long long>(s.widest, g.cell_ptr[l + 1] - g.cell_ptr[l]);
    }
    for (int i = 0; i < g.m; ++i) s.live += g.minv[static_cast<std::size_t>(i)] != 0.0 ? 1 : 0;
    s.dmax = static_cast<long long>(g.nb) * g.C_op;
    s.xper = static_cast<long long>(g.nb) * (g.nb - 1) / 2;
    s.xmax = g.C_op * s.xper;
    return s;
}

// The live maps and 1/sqrt(D) on the live levels (null: g.minv == 0, the integer test).
void live_maps(const internal::Geometry& g, std::vector<int>& live_of_reduced, std::vector<int>& reduced_of_live,
               std::vector<double>& rho) {
    live_of_reduced.assign(static_cast<std::size_t>(g.m), -1);
    reduced_of_live.clear();
    rho.clear();
    int next = 0;
    for (int i = 0; i < g.m; ++i)
        if (g.minv[static_cast<std::size_t>(i)] != 0.0) {
            live_of_reduced[static_cast<std::size_t>(i)] = next++;
        }
    reduced_of_live.resize(static_cast<std::size_t>(next));
    rho.resize(static_cast<std::size_t>(next));
    for (int i = 0; i < g.m; ++i) {
        const int li = live_of_reduced[static_cast<std::size_t>(i)];
        if (li < 0) continue;
        reduced_of_live[static_cast<std::size_t>(li)] = i;
        rho[static_cast<std::size_t>(li)] = 1.0 / std::sqrt(g.diag[static_cast<std::size_t>(i)]);
    }
}

// G2: XHDFE_REDUCED_PCG_JOINT_PROBE_PARALLEL and XHDFE_REDUCED_PCG_JOINT_PATTERN_PARALLEL, exactly "0" keeps the
// probe's segment loop or the pattern's counts in series (the same kernels, the same bits); anything else, or
// nothing, lets the fit's team run them. Each read once per process, as the G1's switch.
bool probe_parallel_switch() {
    namespace opt = hdfe::detail::optimisation;
    const auto request = detail::runtime_cached([] {
        return opt::exact_switch("XHDFE_REDUCED_PCG_JOINT_PROBE_PARALLEL", true);
    });
    opt::configure(opt::Feature::JointProbe, request);
    if (!request) opt::off(opt::Feature::JointProbe);
    return request;
}

bool pattern_parallel_switch() {
    namespace opt = hdfe::detail::optimisation;
    const auto request = detail::runtime_cached([] {
        return opt::exact_switch("XHDFE_REDUCED_PCG_JOINT_PATTERN_PARALLEL", true);
    });
    opt::configure(opt::Feature::JointPattern, request);
    if (!request) opt::off(opt::Feature::JointPattern);
    return request;
}

// Package E (E1, 15dec2026): XHDFE_REDUCED_PCG_JOINT_TRANSPOSE_PARALLEL, exactly "0" keeps the probe's transpose in
// series (the same arrays); anything else, or nothing, lets the fit's team form it. Read once per process; the
// optimisation record has no row of its own for it (the trace's level 2 reports it).
bool transpose_parallel_switch() {
    return detail::runtime_cached([] {
        return hdfe::detail::optimisation::exact_switch("XHDFE_REDUCED_PCG_JOINT_TRANSPOSE_PARALLEL", true).value;
    });
}

// One function for the serial path and the team, never inlined into either caller (as values_columns).
#if defined(__GNUC__) || defined(__clang__)
#define RPCG_STEP_KERNEL __attribute__((noinline))
#else
#define RPCG_STEP_KERNEL
#endif

struct Cross {
    int big, small, cnt;
};

// The probe's segment loop (note, section 1, step 0) on the operator segments [t0, t1): per segment the reduced
// levels present with their counts (increasing) and the distinct cross pairs of two different effects (big index,
// small index, count; increasing), written from the cursors du and dx, which it advances; u_ptr[t + 1] and
// x_ptr[t + 1] receive the cursors after segment t, and `pairs` its dl (dl - 1) / 2. The levels of two effects never
// interleave, so each effect is read apart, and one whose levels already increase from cell to cell (the years of a
// sorted panel) is not sorted. `items` and `cross` have room for the widest segment, so they never grow here. The
// arrays are those of the serial loop of f8bef61b2.
RPCG_STEP_KERNEL void probe_segments(const internal::Geometry& g, int t0, int t1, std::vector<u64>& items,
                                     std::vector<Cross>& cross, ProbeData& d, i64& du, i64& dx, i64& pairs) {
    const int nb = g.nb;
    const int* mult = g.mult;
    const auto rising = [](const int* code, int c0, int c1) {
        for (int c = c0 + 1; c < c1; ++c)
            if (code[c - 1] >= code[c]) return false;
        return true;
    };
    for (int t = t0; t < t1; ++t) {
        const int l = g.op_seg[static_cast<std::size_t>(t)];
        const int c0 = g.cell_ptr[l], c1 = g.cell_ptr[l + 1];
        const i64 d0 = du;
        for (int j = 0; j < nb; ++j) {
            const int off = g.offset[static_cast<std::size_t>(j)];
            const int* code = g.cc[static_cast<std::size_t>(j)];
            if (rising(code, c0, c1)) {
                for (int c = c0; c < c1; ++c, ++du) {
                    d.u_idx[static_cast<std::size_t>(du)] = off + code[c];
                    d.u_cnt[static_cast<std::size_t>(du)] = mult != nullptr ? mult[c] : 1;
                }
                continue;
            }
            items.clear();
            for (int c = c0; c < c1; ++c)
                items.push_back(static_cast<u64>(off + code[c]) << 32 | static_cast<u64>(mult != nullptr ? mult[c] : 1));
            std::sort(items.begin(), items.end());
            for (std::size_t a = 0; a < items.size(); ++du) {
                const u64 idx = items[a] >> 32;
                i64 cnt = 0;
                while (a < items.size() && items[a] >> 32 == idx) cnt += static_cast<i64>(items[a++] & 0xffffffffU);
                d.u_idx[static_cast<std::size_t>(du)] = static_cast<int>(idx);
                d.u_cnt[static_cast<std::size_t>(du)] = static_cast<int>(cnt);  // at most n_l < 2^31
            }
        }
        const i64 dl = du - d0;
        pairs += dl * (dl - 1) / 2;
        d.u_ptr[static_cast<std::size_t>(t) + 1U] = du;
        for (int j2 = 1; j2 < nb; ++j2) {
            const int off2 = g.offset[static_cast<std::size_t>(j2)];
            const int* code2 = g.cc[static_cast<std::size_t>(j2)];
            const auto put = [&](int big, int small, i64 cnt) {
                d.x_big[static_cast<std::size_t>(dx)] = big;
                d.x_small[static_cast<std::size_t>(dx)] = small;
                d.x_cnt[static_cast<std::size_t>(dx)] = static_cast<int>(cnt);
                ++dx;
            };
            if (rising(code2, c0, c1)) {
                for (int c = c0; c < c1; ++c)
                    for (int j1 = 0; j1 < j2; ++j1)
                        put(off2 + code2[c], g.offset[static_cast<std::size_t>(j1)] + g.cc[static_cast<std::size_t>(j1)][c],
                            mult != nullptr ? mult[c] : 1);
            } else if (mult == nullptr) {
                items.clear();
                for (int j1 = 0; j1 < j2; ++j1) {
                    const int off1 = g.offset[static_cast<std::size_t>(j1)];
                    const int* code1 = g.cc[static_cast<std::size_t>(j1)];
                    for (int c = c0; c < c1; ++c)
                        items.push_back(static_cast<u64>(off2 + code2[c]) << 32 | static_cast<u64>(off1 + code1[c]));
                }
                std::sort(items.begin(), items.end());
                for (std::size_t a = 0; a < items.size();) {
                    const u64 key = items[a];
                    const std::size_t from = a;
                    while (a < items.size() && items[a] == key) ++a;
                    put(static_cast<int>(key >> 32), static_cast<int>(key & 0xffffffffU), static_cast<i64>(a - from));
                }
            } else {
                cross.clear();
                for (int j1 = 0; j1 < j2; ++j1) {
                    const int off1 = g.offset[static_cast<std::size_t>(j1)];
                    const int* code1 = g.cc[static_cast<std::size_t>(j1)];
                    for (int c = c0; c < c1; ++c) cross.push_back(Cross{off2 + code2[c], off1 + code1[c], mult[c]});
                }
                std::sort(cross.begin(), cross.end(), [](const Cross& a, const Cross& b) {
                    return a.big != b.big ? a.big < b.big : a.small < b.small;
                });
                for (std::size_t a = 0; a < cross.size();) {
                    const int big = cross[a].big, small = cross[a].small;
                    i64 cnt = 0;
                    while (a < cross.size() && cross[a].big == big && cross[a].small == small) cnt += cross[a++].cnt;
                    put(big, small, cnt);
                }
            }
        }
        d.x_ptr[static_cast<std::size_t>(t) + 1U] = dx;
    }
}

// The pattern's counts (note, section 1, step 1) on the reduced levels [j0, j1): for each live row j (live index
// lj), the distinct live k < j sharing an operator segment with it, written to counts[lj]. `mark` (one entry per live
// level) is the caller's: -1 or another row's mark on entry, left marked. The body is the serial loop's of f8bef61b2.
RPCG_STEP_KERNEL void pattern_counts(const ProbeData& d, const int* live, int j0, int j1, int* mark,
                                     long long* counts) {
    for (int j = j0; j < j1; ++j) {
        const int lj = live[static_cast<std::size_t>(j)];
        if (lj < 0) continue;
        long long t = 0;
        for (i64 e = d.tr_ptr[static_cast<std::size_t>(j)]; e < d.tr_ptr[static_cast<std::size_t>(j) + 1U]; ++e) {
            const int s = d.tr_seg[static_cast<std::size_t>(e)];
            for (i64 pos = d.u_ptr[static_cast<std::size_t>(s)]; pos < d.u_ptr[static_cast<std::size_t>(s) + 1U]; ++pos) {
                const int k = d.u_idx[static_cast<std::size_t>(pos)];
                if (k >= j) break;
                const int lk = live[static_cast<std::size_t>(k)];
                if (lk < 0 || mark[static_cast<std::size_t>(lk)] == lj) continue;
                mark[static_cast<std::size_t>(lk)] = lj;
                ++t;
            }
        }
        counts[static_cast<std::size_t>(lj)] = t;
    }
}

// G2: the fit's team for the probe's segment loop or the pattern's counts, and what the pass did with it
// (TeamReport, kept apart as the G1's counters: the areas reserved, the team the region formed, the workers that
// computed at least one unit).
struct StepTeam {
    int threads = 1;  // the fit's team (1: in series)
    Hooks hooks;      // its observer (threads_used)
    u64 room = 0;     // bytes for the team: what the budget left after the step, the step's transient included
    TeamReport report;
    TransposeReport transpose;  // package E (E1): the probe's transpose, reported to the attempt, never kept here
};

// One worker's areas: for the probe, the kernel's two vectors, reserved before the region for the widest segment and
// at least 128 bytes beyond it (never written there, never grown); for the pattern, its marks (one per live level and
// 128 bytes). The slots of two workers are at least 128 bytes apart by explicit padding, not by an over-aligned type
// (as ValuesArea).
struct ProbeArea {
    std::vector<u64> items;
    std::vector<Cross> cross;
    int ready = 0;        // initialised by its worker, which then ran at least one unit
    int team = 0;         // the size of the team that worker ran in
    double busy = 0.0;    // the seconds of its units
    double longest = 0.0;  // and of its longest unit
    char pad[128];
};

struct PatternArea {
    internal::Buffer<int> mark;
    int ready = 0;
    int team = 0;
    double busy = 0.0;
    double longest = 0.0;
    char pad[128];
};

constexpr u64 kProbePadItems = 16;   // 64-bit words: 128 bytes
constexpr u64 kProbePadCross = 11;   // triples of ints: 132 bytes
constexpr u64 kPatternPadInts = 32;  // 128 bytes

// The bytes of one worker's areas, with the allocators' headers and Buffer's 64-byte alignment.
u64 probe_worker_bytes(u64 widest, u64 nb, u64 xper) {
    return sadd(sadd(smul(8, sadd(smul(widest, nb), kProbePadItems)), smul(12, sadd(smul(widest, xper), kProbePadCross))),
                2 * 64 + sizeof(ProbeArea));
}

u64 pattern_worker_bytes(u64 live) { return sadd(smul(4, live + kPatternPadInts), 64 + sizeof(PatternArea)); }

// The parts of a pass on the team: eight per unit of the deterministic chunk target (max(48, the runtime-visible
// processors), hdfe/deterministic_parallel.hpp), at most `count`, as the G1's values_parts: fixed by the data and
// the machine, never by the team.
int step_parts(long long count) {
    const long long parts = 8LL * static_cast<long long>(hdfe::detail::deterministic_chunk_target());
    return static_cast<int>(std::max<long long>(0, std::min<long long>(count, parts)));
}

// The size of the team the calling worker runs in (1 outside an active region), and whether a region is active.
int step_region_team() noexcept {
#if defined(_OPENMP)
    return omp_get_num_threads();
#else
    return 1;
#endif
}

bool step_in_region() noexcept {
#if defined(_OPENMP)
    return omp_in_parallel() != 0;
#else
    return false;
#endif
}

// The report of a pass that runs in series, as a start.
void reset_report(StepTeam& team) {
    TeamReport& r = team.report;
    r.team = 1;
    r.workers = 1;
    r.areas = 0;
    r.units = 0;
    r.bytes = 0;
    r.room = static_cast<std::size_t>(std::min<u64>(team.room, std::numeric_limits<std::size_t>::max()));
    r.weight = 0;
    r.heaviest = 0;
    r.busy_seconds = 0.0;
    r.longest_seconds = 0.0;
}

// The order the team hands the units out: heaviest first, ties by position (as the G1's).
void heaviest_first(std::vector<int>& order, int units, const std::vector<i64>& weight) {
    std::sort(order.begin(), order.begin() + units, [&](int x, int y) {
        const i64 wx = weight[static_cast<std::size_t>(x)], wy = weight[static_cast<std::size_t>(y)];
        return wx != wy ? wx > wy : x < y;
    });
}

// What the region did: the areas, the team it formed, the workers with a unit, the units, the bytes, the weights and
// the workers' seconds.
template <class Area>
void close_report(StepTeam& team, const Area* area, int workers, int units, u64 bytes, const std::vector<int>& order,
                  const std::vector<i64>& weight) {
    TeamReport& r = team.report;
    int used = 0, formed = 1;
    double busy = 0.0, longest = 0.0;
    for (int k = 0; k < workers; ++k) {
        used += area[k].ready;
        formed = std::max(formed, area[k].team);
        busy += area[k].busy;
        longest = std::max(longest, area[k].longest);
    }
    i64 total = 0, heaviest = 0;
    for (int u = 0; u < units; ++u) {
        const i64 w = weight[static_cast<std::size_t>(order[static_cast<std::size_t>(u)])];
        total += w;
        heaviest = std::max(heaviest, w);
    }
    r.areas = workers;
    r.team = formed;
    r.workers = std::max(1, used);
    r.units = units;
    r.bytes = static_cast<std::size_t>(std::min<u64>(bytes, std::numeric_limits<std::size_t>::max()));
    r.weight = total;
    r.heaviest = heaviest;
    r.busy_seconds = busy;
    r.longest_seconds = longest;
}

#if defined(XHDFE_JOINT_TEAM_TEST_HOOKS)
// Tests only (the probe's negative control): the parts' ranges placed in the opposite order of the parts, the
// pointers left as the serial loop's.
void reverse_ranges(ProbeTable& v, const std::vector<i64>& ptr, const std::vector<int>& bounds, int parts,
                    i64 total) {
    std::vector<int> out(static_cast<std::size_t>(total));
    i64 at = 0;
    for (int p = parts - 1; p >= 0; --p) {
        const i64 b = ptr[static_cast<std::size_t>(bounds[static_cast<std::size_t>(p)])];
        const i64 e = ptr[static_cast<std::size_t>(bounds[static_cast<std::size_t>(p) + 1U])];
        std::copy(v.begin() + b, v.begin() + e, out.begin() + at);
        at += e - b;
    }
    std::copy(out.begin(), out.end(), v.begin());
}
#endif

// G2: the probe's segment loop on the fit's team. Contiguous ranges of operator segments with about equal cells,
// step_parts(L_op) of them, found by one pass over the segments (the first segment whose prefix of cells reaches
// each part's share, internal::part_begin of C_op); those that hold a segment are handed out heaviest first. Each
// range is written by probe_segments, with its worker's own vectors, into the final vectors from the upper bound of
// its place: nb and xper times the cells before it, so that two ranges never meet (dmax and xmax are those bounds
// summed). Then, in series: the pointers and the pairs, from each segment's counts, by the serial loop's operations
// and order; each range moved down to its final place, in increasing order of the parts (it starts at or below its
// bound, so a move never reaches a range not yet moved), then the vectors' tails zeroed as in the serial path.
// Every area is reserved before the region, out of `team.room`: fewer workers when the room is short,
// the serial path (false, the outputs untouched) below two; nothing is reserved inside the region, and the areas are
// freed before the caller's transpose. Never a nested region: inside an active one, in series.
bool probe_on_team(const internal::Geometry& g, const Shape& shape, ProbeData& d, i64& du, i64& dx, i64& pairs,
                   StepTeam& team) {
    reset_report(team);
    const int L = g.L_op;
    namespace opt = hdfe::detail::optimisation;
    constexpr auto feature = opt::Feature::JointProbe;
    if (team.threads < 2 || L < 2) {
        opt::gate(feature, false, "team_or_shape");
        return false;
    }
    if (!probe_parallel_switch()) return false;
    if (step_in_region()) {
        opt::gate(feature, false, "nested");
        return false;
    }
    const int parts = step_parts(L);
    // The parts' bounds, cells before them, weights and order.
    const u64 shared = sadd(smul(4 + 8 + 8 + 4, uv(parts) + 1), 4 * 64);
    const u64 per = probe_worker_bytes(uv(shape.widest), uv(g.nb), uv(shape.xper));
    if (team.room < sadd(shared, smul(2, per))) {
        opt::gate(feature, false, "room");
        return false;
    }
    opt::start(feature);
    int workers = static_cast<int>(std::min<u64>((team.room - shared) / per, static_cast<u64>(team.threads)));
    std::vector<int> bounds, order;
    std::vector<i64> before, weight;
    std::vector<ProbeArea> areas;
    try {
        bounds.resize(static_cast<std::size_t>(parts) + 1U);
        before.resize(static_cast<std::size_t>(parts) + 1U);
        weight.resize(static_cast<std::size_t>(parts));
        order.resize(static_cast<std::size_t>(parts));
        areas.resize(static_cast<std::size_t>(workers));
    } catch (const std::bad_alloc&) {
        opt::reject(feature, "alloc", opt::Serial);
        return false;
    }
    const std::size_t items_room = static_cast<std::size_t>(sadd(smul(uv(shape.widest), uv(g.nb)), kProbePadItems));
    const std::size_t cross_room = static_cast<std::size_t>(sadd(smul(uv(shape.widest), uv(shape.xper)), kProbePadCross));
    int reserved = 0;
    for (; reserved < workers; ++reserved) {
        ProbeArea& slot = areas[static_cast<std::size_t>(reserved)];
        try {
            slot.items.reserve(items_room);
            slot.cross.reserve(cross_room);
        } catch (const std::exception&) {  // std::bad_alloc, or std::length_error above max_size()
            std::vector<u64>().swap(slot.items);
            std::vector<Cross>().swap(slot.cross);
            break;
        }
    }
    if (reserved < 2) {
        opt::reject(feature, "worker_storage", opt::Serial);
        return false;
    }
    workers = reserved;
    bounds[0] = 0;
    before[0] = 0;
    {
        int b = 1;
        i64 prefix = 0;
        for (int t = 0; t <= L && b < parts; ++t) {
            while (b < parts && prefix >= internal::part_begin(g.C_op, b, parts)) {
                bounds[static_cast<std::size_t>(b)] = t;
                before[static_cast<std::size_t>(b)] = prefix;
                ++b;
            }
            if (t < L) {
                const int l = g.op_seg[static_cast<std::size_t>(t)];
                prefix += g.cell_ptr[l + 1] - g.cell_ptr[l];
            }
        }
        bounds[static_cast<std::size_t>(parts)] = L;
        before[static_cast<std::size_t>(parts)] = g.C_op;
    }
    // Only the parts that hold a segment (each with at least two cells), so that every chunk the team hands out
    // writes a segment.
    int units = 0;
    for (int p = 0; p < parts; ++p) {
        weight[static_cast<std::size_t>(p)] = before[static_cast<std::size_t>(p) + 1U] - before[static_cast<std::size_t>(p)];
        if (bounds[static_cast<std::size_t>(p)] < bounds[static_cast<std::size_t>(p) + 1U]) order[static_cast<std::size_t>(units++)] = p;
    }
    heaviest_first(order, units, weight);
    const i64 nb = g.nb, xper = shape.xper;
    const internal::Team crew(workers, team.hooks, units);
    ProbeArea* area = areas.data();
    crew.run(units, [&](int unit) {
        const auto start = std::chrono::steady_clock::now();
        const int part = order[static_cast<std::size_t>(unit)];
        ProbeArea& own = area[internal::thread_slot()];
        if (!own.ready) {
            own.team = step_region_team();
            own.ready = 1;
        }
        i64 cu = nb * before[static_cast<std::size_t>(part)], cx = xper * before[static_cast<std::size_t>(part)];
        i64 unused = 0;  // the pairs follow, in series
        probe_segments(g, bounds[static_cast<std::size_t>(part)], bounds[static_cast<std::size_t>(part) + 1U], own.items,
                       own.cross, d, cu, cx, unused);
        const double seconds = seconds_since(start);
        own.busy += seconds;
        own.longest = std::max(own.longest, seconds);
    });
    close_report(team, area, workers, units, sadd(shared, smul(uv(workers), per)), order, weight);
    std::vector<ProbeArea>().swap(areas);
    // The pointers and the pairs, in series, by the serial loop's operations and order: each segment's counts are the
    // steps of the cursors its part's kernel left, from the part's bounds.
    for (int p = 0; p < parts; ++p) {
        i64 bu = nb * before[static_cast<std::size_t>(p)], bx = xper * before[static_cast<std::size_t>(p)];
        for (int t = bounds[static_cast<std::size_t>(p)]; t < bounds[static_cast<std::size_t>(p) + 1U]; ++t) {
            const i64 dl = d.u_ptr[static_cast<std::size_t>(t) + 1U] - bu;
            bu = d.u_ptr[static_cast<std::size_t>(t) + 1U];
            const i64 xl = d.x_ptr[static_cast<std::size_t>(t) + 1U] - bx;
            bx = d.x_ptr[static_cast<std::size_t>(t) + 1U];
            du += dl;
            pairs += dl * (dl - 1) / 2;
            d.u_ptr[static_cast<std::size_t>(t) + 1U] = du;
            dx += xl;
            d.x_ptr[static_cast<std::size_t>(t) + 1U] = dx;
        }
    }
    // Each range moved down to its final place, in increasing order of the parts.
    const auto move_down = [](ProbeTable& v, i64 to, i64 from, i64 count) {
        if (count > 0 && to != from)
            std::memmove(v.data() + to, v.data() + from, static_cast<std::size_t>(count) * sizeof(int));
    };
    for (int p = 0; p < parts; ++p) {
        const int t0 = bounds[static_cast<std::size_t>(p)], t1 = bounds[static_cast<std::size_t>(p) + 1U];
        if (t0 == t1) continue;
        const i64 fu = d.u_ptr[static_cast<std::size_t>(t0)], nu = d.u_ptr[static_cast<std::size_t>(t1)] - fu;
        const i64 su = nb * before[static_cast<std::size_t>(p)];
        move_down(d.u_idx, fu, su, nu);
        move_down(d.u_cnt, fu, su, nu);
        const i64 fx = d.x_ptr[static_cast<std::size_t>(t0)], nx = d.x_ptr[static_cast<std::size_t>(t1)] - fx;
        const i64 sx = xper * before[static_cast<std::size_t>(p)];
        move_down(d.x_big, fx, sx, nx);
        move_down(d.x_small, fx, sx, nx);
        move_down(d.x_cnt, fx, sx, nx);
    }
    d.zero_tails(du, dx);
#if defined(XHDFE_JOINT_TEAM_TEST_HOOKS)
    if (test_hooks::joint_team().reverse_blocks) {
        reverse_ranges(d.u_idx, d.u_ptr, bounds, parts, du);
        reverse_ranges(d.u_cnt, d.u_ptr, bounds, parts, du);
        reverse_ranges(d.x_big, d.x_ptr, bounds, parts, dx);
        reverse_ranges(d.x_small, d.x_ptr, bounds, parts, dx);
        reverse_ranges(d.x_cnt, d.x_ptr, bounds, parts, dx);
    }
#endif
    return true;
}

// The transpose level -> operator segments, in series: each level's segments in increasing order.
void transpose_serial(const internal::Geometry& g, ProbeData& d, i64 du) {
    d.tr_ptr.assign(static_cast<std::size_t>(g.m) + 1U, 0);
    for (i64 pos = 0; pos < du; ++pos) ++d.tr_ptr[static_cast<std::size_t>(d.u_idx[static_cast<std::size_t>(pos)]) + 1U];
    for (int i = 0; i < g.m; ++i) d.tr_ptr[static_cast<std::size_t>(i) + 1U] += d.tr_ptr[static_cast<std::size_t>(i)];
    d.tr_seg.resize(static_cast<std::size_t>(du));
    std::vector<i64> cursor(d.tr_ptr.begin(), d.tr_ptr.end() - 1);
    for (int t = 0; t < g.L_op; ++t)
        for (i64 pos = d.u_ptr[static_cast<std::size_t>(t)]; pos < d.u_ptr[static_cast<std::size_t>(t) + 1U]; ++pos)
            d.tr_seg[static_cast<std::size_t>(cursor[static_cast<std::size_t>(d.u_idx[static_cast<std::size_t>(pos)])]++)] = t;
}

// A worker's marks in the transpose's three regions, 128 bytes from its neighbours' (as ProbeArea's): in the regions
// of the intervals (the counts, the filling) a worker is marked once it ran an interval with entries; in the region
// of the blocks of levels, once it ran a block.
struct TransposeSlot {
    int ready[3] = {0, 0, 0};
    int team = 0;
    char pad[128];
};

// The parts of the transpose before its limits: the machine's capacity (the deterministic chunk target, max(48, the
// runtime-visible processors)), at most L_op; fixed by the data and the machine, never by the team. Chosen by
// measurement (package E, 15dec2026) over step_parts(L_op), eight times as many: on pf_difficult_10m_3fe at 10
// threads the transpose took 90 ms against 108 ms, with 8 MB of counters against 67 MB.
long long transpose_rule_parts(int L) {
    return std::min<long long>(L, hdfe::detail::deterministic_chunk_target());
}

// Package E (E1, 15dec2026): the transpose on the fit's team, the same two arrays as transpose_serial, element by
// element. P contiguous intervals of [0, L_op), balanced by the entries (u_ptr, internal::part_begin of du): each
// interval counts its entries per level into its own row of P x m counters (32 bits, du checked); the levels'
// totals are summed in 64 bits into tr_ptr and each interval's counts become its cursors within each level, in
// increasing order of the intervals (by blocks of levels, so each row is read contiguously);
// tr_ptr's prefix in series; then each interval fills its segments in increasing order. Within a level the segments
// therefore come out increasing, as transpose_serial leaves them (the values pass sums in that order). No atomics;
// every area is reserved before the regions, out of `team.room`. P = min(the rule's parts, du / m, what the room
// admits): the counters never exceed the output. The room's share is reckoned with the workers' slots of the
// machine's capacity (the deterministic chunk target, as the rule), never with the team asked for, so the same data
// and room give the same P for every team (volta 2, Astra's round 14, finding 4). Below two intervals, the switch
// off, a team of one or above that capacity, a nested region or a failed reservation: false, the serial path (tr_ptr
// and tr_seg untouched).
bool transpose_on_team(const internal::Geometry& g, ProbeData& d, i64 du, StepTeam& team) {
    TransposeReport& r = team.transpose;
    r = TransposeReport();
    const int capacity = hdfe::detail::deterministic_chunk_target();
    const int L = g.L_op;
    const int m = g.m;
    if (!transpose_parallel_switch()) {
        r.limit = "switch";
        return false;
    }
    if (team.threads < 2 || team.threads > capacity) {
        r.limit = "team";
        return false;
    }
    if (L < 2 || m < 1 || du < 2) {
        r.limit = "shape";
        return false;
    }
    if (step_in_region()) {
        r.limit = "nested";
        return false;
    }
    r.rule = transpose_rule_parts(L);
    r.method_cap = du / m;  // m >= 1 above
    // The bytes: the workers' slots of the machine's capacity (and an allocator header), the last bound and the
    // counters' alignment, then per interval its row of counters and its bound. The counters are 32 bits: every
    // count and cursor is at most du, checked here.
    if (static_cast<u64>(du) > static_cast<u64>(std::numeric_limits<std::uint32_t>::max())) {
        r.limit = "shape";
        return false;
    }
    const u64 fixed = sadd(sadd(smul(uv(capacity), sizeof(TransposeSlot)), 64), 4 + 4 * 64);
    const u64 per = sadd(smul(4, uv(m)), 4);
    const u64 int_max = static_cast<u64>(std::numeric_limits<int>::max());
    r.room_cap = team.room > fixed ? static_cast<long long>(std::min<u64>((team.room - fixed) / per, int_max)) : 0;
    long long parts = r.rule;
    r.limit = "rule";
    if (r.method_cap < parts) {
        parts = r.method_cap;
        r.limit = "method";
    }
    if (r.room_cap < parts) {
        parts = r.room_cap;
        r.limit = "room";
    }
    if (parts < 2) return false;
    const int P = static_cast<int>(parts);
    internal::Buffer<std::uint32_t> counts;
    std::vector<int> bounds;
    std::vector<TransposeSlot> slot;
    try {
        counts.allocate(static_cast<std::size_t>(uv(P) * uv(m)));
        bounds.resize(static_cast<std::size_t>(P) + 1U);
        slot.resize(static_cast<std::size_t>(capacity));
        d.tr_ptr.assign(static_cast<std::size_t>(m) + 1U, 0);
        d.tr_seg.resize(static_cast<std::size_t>(du));
    } catch (const std::exception&) {  // std::bad_alloc, or std::length_error above max_size()
        r.limit = "alloc";
        std::vector<i64>().swap(d.tr_ptr);
        ProbeTable().swap(d.tr_seg);
        return false;
    }
    // The intervals: interval p starts at the first segment whose entries before it reach its share.
    bounds[0] = 0;
    for (int p = 1; p < P; ++p) {
        const i64 target = internal::part_begin(du, p, P);
        const auto it = std::lower_bound(d.u_ptr.begin(), d.u_ptr.begin() + L + 1, target);
        bounds[static_cast<std::size_t>(p)] =
            std::max(bounds[static_cast<std::size_t>(p) - 1U], std::min(L, static_cast<int>(it - d.u_ptr.begin())));
    }
    bounds[static_cast<std::size_t>(P)] = L;
    const std::size_t um = static_cast<std::size_t>(m);
    std::uint32_t* const c = counts.data();
    const int* const idx = d.u_idx.data();
    const i64* const ptr = d.u_ptr.data();
    TransposeSlot* const own_slot = slot.data();
    const auto mark = [own_slot](int region) {
        TransposeSlot& own = own_slot[internal::thread_slot()];
        own.team = std::max(own.team, step_region_team());
        own.ready[region] = 1;
    };
    // 1. Each interval's counts, in its own row.
    {
        const internal::Team crew(team.threads, team.hooks, P);
        crew.run(P, [&](int p) {
            std::uint32_t* row = c + static_cast<std::size_t>(p) * um;
            std::fill(row, row + um, 0U);
            const i64 first = ptr[bounds[static_cast<std::size_t>(p)]];
            const i64 last = ptr[bounds[static_cast<std::size_t>(p) + 1U]];
            if (first < last) mark(0);
            for (i64 pos = first; pos < last; ++pos) ++row[static_cast<std::size_t>(idx[pos])];
        });
    }
    // 2. Per block of levels: the totals into tr_ptr[l + 1] (64 bits) and each interval's cursor within the level,
    // in increasing order of the intervals.
    const int blocks = step_parts(m);
    bool reverse = false;
#if defined(XHDFE_JOINT_TEAM_TEST_HOOKS)
    reverse = test_hooks::joint_team().reverse_transpose;
#endif
    {
        i64* const total = d.tr_ptr.data() + 1;
        const internal::Team crew(team.threads, team.hooks, blocks);
        crew.run(blocks, [&](int b) {
            mark(1);
            const std::size_t l0 = static_cast<std::size_t>(internal::part_begin(m, b, blocks));
            const std::size_t l1 = static_cast<std::size_t>(internal::part_begin(m, b + 1, blocks));
            for (int q = 0; q < P; ++q) {
                const int p = reverse ? P - 1 - q : q;
                std::uint32_t* row = c + static_cast<std::size_t>(p) * um;
                for (std::size_t l = l0; l < l1; ++l) {
                    const std::uint32_t n = row[l];
                    row[l] = static_cast<std::uint32_t>(total[l]);
                    total[l] += n;
                }
            }
        });
    }
    for (int i = 0; i < m; ++i) d.tr_ptr[static_cast<std::size_t>(i) + 1U] += d.tr_ptr[static_cast<std::size_t>(i)];
    // 3. Each interval fills its segments, in increasing order, from its cursors.
    {
        const i64* const start = d.tr_ptr.data();
        int* const seg = d.tr_seg.data();
        const internal::Team crew(team.threads, team.hooks, P);
        crew.run(P, [&](int p) {
            if (ptr[bounds[static_cast<std::size_t>(p)]] < ptr[bounds[static_cast<std::size_t>(p) + 1U]]) mark(2);
            std::uint32_t* row = c + static_cast<std::size_t>(p) * um;
            for (int t = bounds[static_cast<std::size_t>(p)]; t < bounds[static_cast<std::size_t>(p) + 1U]; ++t)
                for (i64 pos = ptr[t]; pos < ptr[t + 1]; ++pos) {
                    const std::size_t l = static_cast<std::size_t>(idx[pos]);
                    seg[static_cast<std::size_t>(start[l] + row[l]++)] = t;
                }
        });
    }
    // The largest team formed; the most workers with an interval of entries in one region of the intervals, and the
    // workers of the region of the blocks.
    int in_counts = 0, in_blocks = 0, in_filling = 0, formed = 1;
    for (const TransposeSlot& w : slot) {
        in_counts += w.ready[0];
        in_blocks += w.ready[1];
        in_filling += w.ready[2];
        formed = std::max(formed, w.team);
    }
    r.parts = P;
    r.team = formed;
    r.interval_workers = std::max(1, std::max(in_counts, in_filling));
    r.block_workers = std::max(1, in_blocks);
    r.bytes = static_cast<std::size_t>(
        std::min<u64>(sadd(fixed, smul(uv(P), per)), std::numeric_limits<std::size_t>::max()));
    return true;
}

// The probe (note, section 1, step 0; correction 2): the segment loop on the fit's team when `team` allows it
// (probe_on_team), otherwise in series, both with probe_segments; then the transpose, on the team when `team` allows
// it (transpose_on_team, package E), otherwise in series. With a team, its report receives what the loop and the
// transpose did and the seconds of the three phases (the outputs' reservation, the loop with its pointers and moves,
// the transpose).
void run_probe(const internal::Geometry& g, const Shape& shape, ProbeData& d, Sizes& sizes, StepTeam* team = nullptr) {
    const auto reserve_start = std::chrono::steady_clock::now();
    const int nb = g.nb;
    const int L_op = g.L_op;
    d.u_idx.resize(static_cast<std::size_t>(shape.dmax));
    d.u_cnt.resize(static_cast<std::size_t>(shape.dmax));
    d.u_ptr.assign(static_cast<std::size_t>(L_op) + 1U, 0);
    d.x_big.resize(static_cast<std::size_t>(shape.xmax));
    d.x_small.resize(static_cast<std::size_t>(shape.xmax));
    d.x_cnt.resize(static_cast<std::size_t>(shape.xmax));
    d.x_ptr.assign(static_cast<std::size_t>(L_op) + 1U, 0);
    const auto loop_start = std::chrono::steady_clock::now();
    i64 du = 0, dx = 0, pairs = 0;
    if (team == nullptr || !probe_on_team(g, shape, d, du, dx, pairs, *team)) {
        std::vector<u64> items;
        items.reserve(static_cast<std::size_t>(shape.widest * nb));
        std::vector<Cross> cross;
        cross.reserve(static_cast<std::size_t>(shape.widest * shape.xper));
        probe_segments(g, 0, L_op, items, cross, d, du, dx, pairs);
        d.zero_tails(du, dx);
    }
    sizes.sum_d = du;
    sizes.sum_x = dx;
    sizes.pairs = pairs + dx;
    const auto transpose_start = std::chrono::steady_clock::now();
    // The transpose level -> operator segments, increasing.
    if (team == nullptr || !transpose_on_team(g, d, du, *team)) transpose_serial(g, d, du);
    if (team != nullptr) {
        team->report.reserve_seconds = std::chrono::duration<double>(loop_start - reserve_start).count();
        team->report.loop_seconds = std::chrono::duration<double>(transpose_start - loop_start).count();
        team->report.transpose_seconds = seconds_since(transpose_start);
    }
}

// G2: the pattern's counts on the fit's team. Contiguous ranges of reduced levels with about equal weight (a live
// row: one plus its segments; an inactive level, which pattern_counts skips, nothing), step_parts(m) of them; those
// that hold a live row are handed out heaviest first, and each row is counted whole by one worker with
// pattern_counts and its own marks, into a.p[lj + 1]. A row is never divided: the heaviest unit bounds the pass's
// speed-up (TeamReport::heaviest and longest_seconds). The areas, the fallbacks and the nested region as
// probe_on_team; the marks are the serial pass's transient, which they replace.
bool pattern_on_team(const internal::Geometry& g, const ProbeData& d, const std::vector<int>& live, UpperCsc& a,
                     StepTeam& team) {
    reset_report(team);
    const int m = g.m;
    const int mlive = a.n;
    namespace opt = hdfe::detail::optimisation;
    constexpr auto feature = opt::Feature::JointPattern;
    if (team.threads < 2 || m < 2 || mlive < 2) {
        opt::gate(feature, false, "team_or_shape");
        return false;
    }
    if (!pattern_parallel_switch()) return false;
    if (step_in_region()) {
        opt::gate(feature, false, "nested");
        return false;
    }
    const int parts = step_parts(m);
    // The prefix of the weights, the parts' weights, bounds and order.
    const u64 shared = sadd(sadd(smul(8, uv(m) + 1), smul(8 + 4 + 4, uv(parts) + 1)), 4 * 64);
    const u64 per = pattern_worker_bytes(uv(mlive));
    if (team.room < sadd(shared, smul(2, per))) {
        opt::gate(feature, false, "room");
        return false;
    }
    opt::start(feature);
    int workers = static_cast<int>(std::min<u64>((team.room - shared) / per, static_cast<u64>(team.threads)));
    std::vector<i64> prefix, weight;
    std::vector<int> bounds, order;
    std::vector<PatternArea> areas;
    try {
        prefix.resize(static_cast<std::size_t>(m) + 1U);
        weight.resize(static_cast<std::size_t>(parts));
        bounds.resize(static_cast<std::size_t>(parts) + 1U);
        order.resize(static_cast<std::size_t>(parts));
        areas.resize(static_cast<std::size_t>(workers));
    } catch (const std::bad_alloc&) {
        opt::reject(feature, "alloc", opt::Serial);
        return false;
    }
    int reserved = 0;
    for (; reserved < workers; ++reserved) {
        PatternArea& slot = areas[static_cast<std::size_t>(reserved)];
        try {
            slot.mark.allocate(static_cast<std::size_t>(mlive) + kPatternPadInts);
        } catch (const std::bad_alloc&) {
            slot.mark.release();
            break;
        }
    }
    if (reserved < 2) {
        opt::reject(feature, "worker_storage", opt::Serial);
        return false;
    }
    workers = reserved;
    prefix[0] = 0;
    for (int j = 0; j < m; ++j) {
        const int lj = live[static_cast<std::size_t>(j)];
        const i64 cost = lj >= 0 ? 1 + (d.tr_ptr[static_cast<std::size_t>(j) + 1U] - d.tr_ptr[static_cast<std::size_t>(j)]) : 0;
        prefix[static_cast<std::size_t>(j) + 1U] = prefix[static_cast<std::size_t>(j)] + cost;
    }
    // internal::balanced_bounds on 64-bit weights (as values_on_team).
    const i64 total = prefix[static_cast<std::size_t>(m)];
    bounds[0] = 0;
    bounds[static_cast<std::size_t>(parts)] = m;
    for (int b = 1; b < parts; ++b) {
        const i64 target = internal::part_begin(total, b, parts);
        const int at = static_cast<int>(std::lower_bound(prefix.begin(), prefix.end(), target) - prefix.begin());
        bounds[static_cast<std::size_t>(b)] = std::max(bounds[static_cast<std::size_t>(b) - 1U], std::min(m, at));
    }
    // Only the parts that hold a live row, so that every chunk the team hands out counts a row.
    int units = 0;
    for (int b = 0; b < parts; ++b) {
        weight[static_cast<std::size_t>(b)] = prefix[static_cast<std::size_t>(bounds[static_cast<std::size_t>(b) + 1U])] -
                                              prefix[static_cast<std::size_t>(bounds[static_cast<std::size_t>(b)])];
        if (weight[static_cast<std::size_t>(b)] > 0) order[static_cast<std::size_t>(units++)] = b;
    }
    heaviest_first(order, units, weight);
    const internal::Team crew(workers, team.hooks, units);
    const int* lv = live.data();
    long long* counts = a.p.data() + 1;
    PatternArea* area = areas.data();
    crew.run(units, [&](int unit) {
        const auto start = std::chrono::steady_clock::now();
        const int part = order[static_cast<std::size_t>(unit)];
        PatternArea& own = area[internal::thread_slot()];
        if (!own.ready) {
            std::fill(own.mark.data(), own.mark.data() + mlive, -1);
            own.team = step_region_team();
            own.ready = 1;
        }
        pattern_counts(d, lv, bounds[static_cast<std::size_t>(part)], bounds[static_cast<std::size_t>(part) + 1U],
                       own.mark.data(), counts);
        const double seconds = seconds_since(start);
        own.busy += seconds;
        own.longest = std::max(own.longest, seconds);
    });
    close_report(team, area, workers, units, sadd(shared, smul(uv(workers), per)), order, weight);
    return true;
}

struct ShortPlan;  // reduced_schur_short.hpp
bool short_counts(const internal::Geometry& g, const ProbeData& d, const std::vector<int>& live,
                  const Constants& constants, UpperCsc& a, ShortPlan& p, StepTeam& team);

// Pattern pass (note, section 1, step 1): by rows j of the reduced matrix, the distinct live
// k < j sharing an operator segment; column j of the upper triangle holds them and j.
// Returns false when the triangle would not fit Eigen's int indices. G2: the counts on the fit's team when `team`
// allows it (pattern_on_team), otherwise in series, both with pattern_counts into a.p[lj + 1]; then the column
// pointers, max_t and sort_units in series, by the serial pass's operations and order.
bool run_pattern(const internal::Geometry& g, const ProbeData& d, const std::vector<int>& live, int mlive,
                 UpperCsc& a, long long& max_t, u64& sort_units, StepTeam* team = nullptr, ShortPlan* plan = nullptr,
                 const Constants* constants = nullptr) {
    a.n = mlive;
    a.p.assign(static_cast<std::size_t>(mlive) + 1U, 0);
    const bool planned = team != nullptr && plan != nullptr && short_counts(g, d, live, *constants, a, *plan, *team);
    if (!planned && (team == nullptr || !pattern_on_team(g, d, live, a, *team))) {
        std::vector<int> mark(static_cast<std::size_t>(mlive), -1);
        pattern_counts(d, live.data(), 0, g.m, mark.data(), a.p.data() + 1);
    }
#if defined(XHDFE_JOINT_TEAM_TEST_HOOKS)
    if (team != nullptr && team->report.units > 0 && test_hooks::joint_team().reverse_prefix)
        std::reverse(a.p.begin() + 1, a.p.end());
#endif
    max_t = 0;
    sort_units = 0;
    for (int lj = 0; lj < mlive; ++lj) {
        const long long t = a.p[static_cast<std::size_t>(lj) + 1U];
        a.p[static_cast<std::size_t>(lj) + 1U] = a.p[static_cast<std::size_t>(lj)] + t + 1;
        max_t = std::max(max_t, t);
        sort_units = sadd(sort_units, smul(uv(t), log2_ceil_plus1(uv(t))));
    }
    return a.p[static_cast<std::size_t>(mlive)] <= static_cast<long long>(INT_MAX);
}

// G1: XHDFE_REDUCED_PCG_JOINT_VALUES_PARALLEL, exactly "0" keeps the values pass in series (the
// same kernel, the same bits); anything else, or nothing, lets the fit's team run it. Read once
// per process.
bool values_parallel_switch() {
    namespace opt = hdfe::detail::optimisation;
    const auto request = detail::runtime_cached([] {
        return opt::exact_switch("XHDFE_REDUCED_PCG_JOINT_VALUES_PARALLEL", true);
    });
    opt::configure(opt::Feature::JointValues, request);
    if (!request) opt::off(opt::Feature::JointValues);
    return request;
}

// One function for the serial path and the team, never inlined into either caller.
#if defined(__GNUC__) || defined(__clang__)
#define RPCG_VALUES_KERNEL __attribute__((noinline))
#else
#define RPCG_VALUES_KERNEL
#endif

// Values pass (note, section 1, step 2): per segment the numerator n_l n_ljk - n_lj n_lk in
// exact 64-bit integers (n_l < 2^31), one conversion and one division, added over the
// segments in increasing order; then (s rho_j) rho_k, and the diagonal exactly 1 + delta.
// The live columns of the reduced levels [j0, j1), in increasing order, with one worker's
// areas: spa zero and mark -1 on entry (left so), `touched` with room for max_t entries (the
// pattern pass's largest column). Each column writes only its own range of ai and ax.
RPCG_VALUES_KERNEL void values_columns(const internal::Geometry& g, const ProbeData& d, const int* live,
                                       const double* rho, double diagonal, int j0, int j1, double* spa,
                                       int* mark, int* touched, const long long* ap, int* ai, double* ax) {
    for (int j = j0; j < j1; ++j) {
        const int lj = live[static_cast<std::size_t>(j)];
        if (lj < 0) continue;
        std::size_t nt = 0;
        for (i64 e = d.tr_ptr[static_cast<std::size_t>(j)]; e < d.tr_ptr[static_cast<std::size_t>(j) + 1U]; ++e) {
            const int s = d.tr_seg[static_cast<std::size_t>(e)];
            const int l = g.op_seg[static_cast<std::size_t>(s)];
            const i64 nl = internal::rows_of(g, l);
            const i64 u0 = d.u_ptr[static_cast<std::size_t>(s)], u1 = d.u_ptr[static_cast<std::size_t>(s) + 1U];
            const int* ub = d.u_idx.data() + u0;
            const int* ue = d.u_idx.data() + u1;
            const int* uj = std::lower_bound(ub, ue, j);
            const i64 ntj = d.u_cnt[static_cast<std::size_t>(u0 + (uj - ub))];
            const i64 x0 = d.x_ptr[static_cast<std::size_t>(s)], x1 = d.x_ptr[static_cast<std::size_t>(s) + 1U];
            const int* xb = d.x_big.data() + x0;
            const int* xe = d.x_big.data() + x1;
            const int* xs = std::lower_bound(xb, xe, j);
            const int* xt = std::upper_bound(xs, xe, j);
            i64 xp = x0 + (xs - xb);
            const i64 xq = x0 + (xt - xb);
            for (const int* it = ub; it < uj; ++it) {
                const int k = *it;
                while (xp < xq && d.x_small[static_cast<std::size_t>(xp)] < k) ++xp;
                const i64 njk = (xp < xq && d.x_small[static_cast<std::size_t>(xp)] == k)
                                    ? d.x_cnt[static_cast<std::size_t>(xp)] : 0;
                const int lk = live[static_cast<std::size_t>(k)];
                if (lk < 0) continue;
                const i64 nlk = d.u_cnt[static_cast<std::size_t>(u0 + (it - ub))];
                const i64 numerator = nl * njk - ntj * nlk;
                const double term = static_cast<double>(numerator) / static_cast<double>(nl);
                if (mark[static_cast<std::size_t>(lk)] != lj) {
                    mark[static_cast<std::size_t>(lk)] = lj;
                    touched[nt++] = lk;
                }
                spa[static_cast<std::size_t>(lk)] += term;
            }
        }
        std::sort(touched, touched + nt);
        std::size_t out = static_cast<std::size_t>(ap[static_cast<std::size_t>(lj)]);
        const double rj = rho[static_cast<std::size_t>(lj)];
        for (std::size_t q = 0; q < nt; ++q) {
            const int lk = touched[q];
            ai[out] = lk;
            ax[out] = (spa[static_cast<std::size_t>(lk)] * rj) * rho[static_cast<std::size_t>(lk)];
            spa[static_cast<std::size_t>(lk)] = 0.0;
            ++out;
        }
        ai[out] = lj;
        ax[out] = diagonal;
    }
}

// Weighted fits: the weights behind the counts of the probe (g.cw), added cell by cell into the entries it found.
// Each segment writes only its own entries, so the parts of the team never meet. `cross`: also those of the pairs x.
void weigh_probe(const internal::Geometry& g, ProbeData& d, int threads, const Hooks& hooks, bool cross) {
    const std::size_t segments = static_cast<std::size_t>(g.L_op);
    d.u_mass.assign(static_cast<std::size_t>(d.u_ptr[segments]), internal::DoubleDouble{});
    d.x_mass.assign(cross ? static_cast<std::size_t>(d.x_ptr[segments]) : 0U, internal::DoubleDouble{});
    d.s_mass.assign(segments, internal::DoubleDouble{});
    const int parts = std::max(1, step_parts(g.L_op));
    auto part = [&](int b) {
        const int t1 = static_cast<int>(internal::part_begin(g.L_op, b + 1, parts));
        for (int t = static_cast<int>(internal::part_begin(g.L_op, b, parts)); t < t1; ++t) {
            const int l = g.op_seg[static_cast<std::size_t>(t)];
            const int c0 = g.cell_ptr[l], c1 = g.cell_ptr[l + 1];
            for (int c = c0; c < c1; ++c) internal::dd_add(d.s_mass[static_cast<std::size_t>(t)], g.cw[c], 0.0);
            const int* ub = d.u_idx.data() + d.u_ptr[static_cast<std::size_t>(t)];
            const int* ue = d.u_idx.data() + d.u_ptr[static_cast<std::size_t>(t) + 1U];
            for (int j2 = 0; j2 < g.nb; ++j2) {
                const int off2 = g.offset[static_cast<std::size_t>(j2)];
                const int* code2 = g.cc[static_cast<std::size_t>(j2)];
                for (int c = c0; c < c1; ++c)
                    internal::dd_add(d.u_mass[static_cast<std::size_t>(std::lower_bound(ub, ue, off2 + code2[c]) - d.u_idx.data())],
                                     g.cw[c], 0.0);
                for (int j1 = 0; cross && j1 < j2; ++j1) {
                    const int off1 = g.offset[static_cast<std::size_t>(j1)];
                    const int* code1 = g.cc[static_cast<std::size_t>(j1)];
                    const int* xb = d.x_big.data() + d.x_ptr[static_cast<std::size_t>(t)];
                    const int* xe = d.x_big.data() + d.x_ptr[static_cast<std::size_t>(t) + 1U];
                    for (int c = c0; c < c1; ++c) {
                        const auto big = std::equal_range(xb, xe, off2 + code2[c]);
                        const int* sb = d.x_small.data() + (big.first - d.x_big.data());
                        const int* se = d.x_small.data() + (big.second - d.x_big.data());
                        const int* at = std::lower_bound(sb, se, off1 + code1[c]);
                        internal::dd_add(d.x_mass[static_cast<std::size_t>(at - d.x_small.data())], g.cw[c], 0.0);
                    }
                }
            }
        }
    };
    if (threads < 2 || step_in_region()) {
        for (int b = 0; b < parts; ++b) part(b);
        return;
    }
    const internal::Team crew(threads, hooks, parts);
    crew.run(parts, part);
}

// values_columns with weights. The term of a segment is (W_l w_jk - w_j w_k) / W_l; with the four weights of the pair's
// table, a = w_jk, b = w_j - a, c = w_k - a and the rest, it is (a rest - b c) / W_l, where nothing cancels but the two
// products themselves: b, c and the rest come from sums in two words. The scaled matrix is then as close to a positive
// semidefinite one as with counts, whatever the range of the weights.
RPCG_VALUES_KERNEL void values_columns_weighted(const internal::Geometry& g, const ProbeData& d, const int* live,
                                                const double* rho, double diagonal, int j0, int j1, double* spa,
                                                int* mark, int* touched, const long long* ap, int* ai, double* ax) {
    static_cast<void>(g);
    for (int j = j0; j < j1; ++j) {
        const int lj = live[static_cast<std::size_t>(j)];
        if (lj < 0) continue;
        std::size_t nt = 0;
        for (i64 e = d.tr_ptr[static_cast<std::size_t>(j)]; e < d.tr_ptr[static_cast<std::size_t>(j) + 1U]; ++e) {
            const std::size_t s = static_cast<std::size_t>(d.tr_seg[static_cast<std::size_t>(e)]);
            const internal::DoubleDouble& whole = d.s_mass[s];
            const int* ub = d.u_idx.data() + d.u_ptr[s];
            const int* ue = d.u_idx.data() + d.u_ptr[s + 1U];
            const int* uj = std::lower_bound(ub, ue, j);
            const internal::DoubleDouble* mass = d.u_mass.data() + d.u_ptr[s];
            const internal::DoubleDouble& wj = mass[uj - ub];
            const int* xb = d.x_big.data() + d.x_ptr[s];
            const auto pairs = std::equal_range(xb, d.x_big.data() + d.x_ptr[s + 1U], j);
            i64 xp = pairs.first - d.x_big.data();
            const i64 xq = pairs.second - d.x_big.data();
            for (const int* it = ub; it < uj; ++it) {
                const int k = *it;
                while (xp < xq && d.x_small[static_cast<std::size_t>(xp)] < k) ++xp;
                const int lk = live[static_cast<std::size_t>(k)];
                if (lk < 0) continue;
                const internal::DoubleDouble& wk = mass[it - ub];
                double term;
                if (xp < xq && d.x_small[static_cast<std::size_t>(xp)] == k) {
                    const internal::DoubleDouble& both = d.x_mass[static_cast<std::size_t>(xp)];
                    internal::DoubleDouble rest = whole;
                    internal::dd_add(rest, -wj.hi, -wj.lo);
                    internal::dd_add(rest, -wk.hi, -wk.lo);
                    internal::dd_add(rest, both.hi, both.lo);
                    term = (both.hi / whole.hi) * rest.hi -
                           (internal::mass_difference(wj, both) / whole.hi) * internal::mass_difference(wk, both);
                } else {
                    term = -(wj.hi / whole.hi) * wk.hi;
                }
                if (mark[static_cast<std::size_t>(lk)] != lj) {
                    mark[static_cast<std::size_t>(lk)] = lj;
                    touched[nt++] = lk;
                }
                spa[static_cast<std::size_t>(lk)] += term;
            }
        }
        std::sort(touched, touched + nt);
        std::size_t out = static_cast<std::size_t>(ap[static_cast<std::size_t>(lj)]);
        const double rj = rho[static_cast<std::size_t>(lj)];
        for (std::size_t q = 0; q < nt; ++q) {
            const int lk = touched[q];
            ai[out] = lk;
            ax[out] = (spa[static_cast<std::size_t>(lk)] * rj) * rho[static_cast<std::size_t>(lk)];
            spa[static_cast<std::size_t>(lk)] = 0.0;
            ++out;
        }
        ai[out] = lj;
        ax[out] = diagonal;
    }
}

// G1: the fit's team for the values pass and what the pass did with it. The three counts of the
// team are kept apart (round 1 of the Astra review, 5 December 2026): the areas reserved, the team
// the region formed (the runtime may form fewer threads than the areas: a thread limit, a nested
// level) and the workers that took a live column.
struct ValuesTeam {
    int threads = 1;   // the fit's team (1: in series)
    Hooks hooks;       // its observer (threads_used)
    u64 room = 0;      // bytes for the team: what the budget left after the step, the step's transient included
    int areas = 0;     // out: the workers' areas the room admitted and reserved (0: in series)
    int team = 1;      // out: the team the region formed (1: in series)
    int workers = 1;   // out: the workers that took at least one live column (1: in series)
    int units = 0;     // out: the parts handed out, each with at least one live column (0: in series)
    u64 bytes = 0;     // out: what the team's areas, weights and bounds took (0: in series)
};

// One worker's areas, each with 128 bytes of its own beyond its end; the slots of two workers are at least 128 bytes
// apart by explicit padding, not by an over-aligned type (the aligned operator new of C++17 is not available to every
// target: the macOS Intel slice at its deployment target, see Buffer).
struct ValuesArea {
    internal::Buffer<double> spa;
    internal::Buffer<int> mark;
    internal::Buffer<int> touched;
    int ready = 0;  // initialised by its worker, which then computed at least one live column
    int team = 0;   // the size of the team that worker ran in
    char pad[128];
};

// The parts of the values pass: eight per unit of the deterministic chunk target (max(48, the
// runtime-visible processors), hdfe/deterministic_parallel.hpp), as the tier's other regions
// (Team with 8 * Config::blocks), and at most m: fixed by the data and the machine, never by the
// team; 384 on a host with at most 48 processors.
int values_parts(int m) {
    const long long parts = 8LL * static_cast<long long>(hdfe::detail::deterministic_chunk_target());
    return static_cast<int>(std::min<long long>(m, parts));
}

// The size of the team the calling worker runs in (1 outside an active region).
int values_region_team() noexcept {
#if defined(_OPENMP)
    return omp_get_num_threads();
#else
    return 1;
#endif
}

constexpr u64 kValuesPadDoubles = 16;
constexpr u64 kValuesPadInts = 32;

// The bytes of one worker's areas, with Buffer's 64-byte alignment.
u64 values_worker_bytes(u64 live, u64 max_t) {
    return sadd(sadd(smul(8, live + kValuesPadDoubles), smul(4, live + kValuesPadInts)),
                sadd(smul(4, max_t + kValuesPadInts), 3 * 64 + sizeof(ValuesArea)));
}

// G1: the values pass on the fit's team. Contiguous ranges of reduced levels with about equal
// weight (a live column: 1, plus its segments and its stored entries; an inactive level, which
// values_columns skips, nothing), values_parts(m) of them, those that hold a live column handed
// out heaviest first; each column computed whole by one worker with values_columns.
// Every area is reserved here, before the region, out of the room the step's admission left:
// fewer workers when the room is short, the serial path (false) below two; nothing is
// reserved inside the region. Never a nested region: inside an active one, in series.
bool values_on_team(const internal::Geometry& g, const ProbeData& d, const std::vector<int>& live,
                    const std::vector<double>& rho, double diagonal, long long max_t, UpperCsc& a, ValuesTeam& team,
                    bool skip_numeric) {
    team.areas = 0;
    team.team = 1;
    team.workers = 1;
    team.units = 0;
    team.bytes = 0;
    namespace opt = hdfe::detail::optimisation;
    constexpr auto feature = opt::Feature::JointValues;
    if (team.threads < 2 || g.m < 2) {
        opt::gate(feature, false, "team_or_shape");
        return false;
    }
    if (!values_parallel_switch()) return false;
#if defined(_OPENMP)
    if (omp_in_parallel()) {
        opt::gate(feature, false, "nested");
        return false;
    }
#endif
    const int m = g.m;
    const int mlive = a.n;
    const int parts = values_parts(m);
    // The prefix of the weights, the parts' weights, bounds and order.
    const u64 shared = sadd(sadd(smul(8, uv(m) + 1), smul(8 + 4 + 4, uv(parts) + 1)), 4 * 64);
    const u64 per = values_worker_bytes(uv(mlive), uv(max_t));
    if (team.room < sadd(shared, smul(2, per))) {
        opt::gate(feature, false, "room");
        return false;
    }
    opt::start(feature);
    int workers = static_cast<int>(std::min<u64>((team.room - shared) / per, static_cast<u64>(team.threads)));
    std::vector<i64> prefix, weight;
    std::vector<int> bounds, order;
    std::vector<ValuesArea> areas;
    try {
        prefix.resize(static_cast<std::size_t>(m) + 1U);
        weight.resize(static_cast<std::size_t>(parts));
        bounds.resize(static_cast<std::size_t>(parts) + 1U);
        order.resize(static_cast<std::size_t>(parts));
        areas.resize(static_cast<std::size_t>(workers));
    } catch (const std::bad_alloc&) {
        opt::reject(feature, "alloc", opt::Serial);
        return false;
    }
    int reserved = 0;
    for (; reserved < workers; ++reserved) {
        ValuesArea& slot = areas[static_cast<std::size_t>(reserved)];
        try {
            slot.spa.allocate(static_cast<std::size_t>(mlive) + kValuesPadDoubles);
            slot.mark.allocate(static_cast<std::size_t>(mlive) + kValuesPadInts);
            slot.touched.allocate(static_cast<std::size_t>(max_t) + kValuesPadInts);
        } catch (const std::bad_alloc&) {
            slot.spa.release();
            slot.mark.release();
            slot.touched.release();
            break;
        }
    }
    if (reserved < 2) {
        opt::reject(feature, "worker_storage", opt::Serial);
        return false;
    }
    workers = reserved;
    prefix[0] = 0;
    for (int j = 0; j < m; ++j) {
        const int lj = live[static_cast<std::size_t>(j)];
        i64 cost = 0;
        if (lj >= 0)
            cost = 1 + (d.tr_ptr[static_cast<std::size_t>(j) + 1U] - d.tr_ptr[static_cast<std::size_t>(j)]) +
                   (a.p[static_cast<std::size_t>(lj) + 1U] - a.p[static_cast<std::size_t>(lj)] - 1);
        prefix[static_cast<std::size_t>(j) + 1U] = prefix[static_cast<std::size_t>(j)] + cost;
    }
    // internal::balanced_bounds on 64-bit weights.
    const i64 total = prefix[static_cast<std::size_t>(m)];
    bounds[0] = 0;
    bounds[static_cast<std::size_t>(parts)] = m;
    for (int b = 1; b < parts; ++b) {
        const i64 target = internal::part_begin(total, b, parts);
        const int at = static_cast<int>(std::lower_bound(prefix.begin(), prefix.end(), target) - prefix.begin());
        bounds[static_cast<std::size_t>(b)] = std::max(bounds[static_cast<std::size_t>(b) - 1U], std::min(m, at));
    }
    // Only the parts that hold a live column (each weighs at least 1; a column heavier than a part's share leaves
    // empty parts behind it, and a part may hold inactive levels only), so that every chunk the team hands out
    // computes a live column.
    int units = 0;
    for (int b = 0; b < parts; ++b) {
        weight[static_cast<std::size_t>(b)] = prefix[static_cast<std::size_t>(bounds[static_cast<std::size_t>(b) + 1U])] -
                                              prefix[static_cast<std::size_t>(bounds[static_cast<std::size_t>(b)])];
        if (weight[static_cast<std::size_t>(b)] > 0) order[static_cast<std::size_t>(units++)] = b;
    }
    std::sort(order.begin(), order.begin() + units, [&](int x, int y) {
        const i64 wx = weight[static_cast<std::size_t>(x)], wy = weight[static_cast<std::size_t>(y)];
        return wx != wy ? wx > wy : x < y;
    });
    const internal::Team crew(workers, team.hooks, units);
    const int* lv = live.data();
    const double* rh = rho.data();
    const long long* ap = a.p.data();
    int* ai = a.i.data();
    double* ax = a.x.data();
    ValuesArea* area = areas.data();
    const auto kernel = g.cw != nullptr ? values_columns_weighted : values_columns;
    crew.run(units, [&](int unit) {
        const int part = order[static_cast<std::size_t>(unit)];
        const int j0 = bounds[static_cast<std::size_t>(part)], j1 = bounds[static_cast<std::size_t>(part) + 1U];
        ValuesArea& own = area[internal::thread_slot()];
        if (!own.ready) {
            std::fill(own.spa.data(), own.spa.data() + mlive, 0.0);
            std::fill(own.mark.data(), own.mark.data() + mlive, -1);
            own.team = values_region_team();
            own.ready = 1;
        }
        if (!skip_numeric)
            kernel(g, d, lv, rh, diagonal, j0, j1, own.spa.data(), own.mark.data(), own.touched.data(), ap, ai, ax);
    });
    int used = 0, formed = 1;
    for (int k = 0; k < workers; ++k) {
        used += area[k].ready;
        formed = std::max(formed, area[k].team);
    }
    team.areas = workers;
    team.team = formed;
    team.workers = std::max(1, used);
    team.units = units;
    team.bytes = sadd(shared, smul(uv(workers), per));
    return true;
}

#include "reduced_schur_short.hpp"

// The values pass: on the fit's team when `team` allows it, otherwise in series (the unit level's
// assemble() passes none), both with values_columns; the columns of the short
// effects by blocks when `plan` holds them.
void run_values(const internal::Geometry& g, ProbeData& d, const std::vector<int>& live,
                const std::vector<double>& rho, double delta, long long max_t, UpperCsc& a,
                ValuesTeam* team = nullptr, ShortPlan* plan = nullptr, bool skip_numeric = false) {
    const int mlive = a.n;
    const std::size_t nnz = static_cast<std::size_t>(a.p[static_cast<std::size_t>(mlive)]);
    a.i.resize(nnz);
    a.x.resize(nnz);
    const double diagonal = 1.0 + delta;
    const int threads = team != nullptr ? team->threads : 1;
    const Hooks hooks = team != nullptr ? team->hooks : Hooks{};
    if (team != nullptr && plan != nullptr && plan->ready) {
        const bool cross = g.nb > 2;
        if (g.cw != nullptr) weigh_probe(g, d, threads, hooks, cross);
        if (short_values(g, d, live, rho, diagonal, max_t, a, *plan, *team)) return;
        plan->clear();
        if (g.cw != nullptr && !cross) weigh_probe(g, d, threads, hooks, true);
    } else if (g.cw != nullptr) {
        weigh_probe(g, d, threads, hooks, true);
    }
    if (team != nullptr && values_on_team(g, d, live, rho, diagonal, max_t, a, *team, skip_numeric)) return;
    std::vector<double> spa(static_cast<std::size_t>(mlive), 0.0);
    std::vector<int> mark(static_cast<std::size_t>(mlive), -1);
    std::vector<int> touched(static_cast<std::size_t>(max_t));
    if (skip_numeric) return;
    (g.cw != nullptr ? values_columns_weighted : values_columns)(
        g, d, live.data(), rho.data(), diagonal, 0, g.m, spa.data(), mark.data(), touched.data(), a.p.data(),
        a.i.data(), a.x.data());
}

// The upper triangle of P A P' in Eigen's matrix, rows increasing in every column.
#if RPCG_BAND_ASSEMBLY
#include "band_geometry.hpp"
#if RPCG_GROUNDED_BAND
#include "grounded_values.hpp"
#if RPCG_KERNEL_RIDGE
#include "kernel_projection.hpp"
#endif
#endif

bool explicit_joint_passes() {
    constexpr const char* names[] = {
        "XHDFE_REDUCED_PCG_JOINT_PROBE_PARALLEL", "XHDFE_REDUCED_PCG_JOINT_PATTERN_PARALLEL",
        "XHDFE_REDUCED_PCG_JOINT_TRANSPOSE_PARALLEL", "XHDFE_REDUCED_PCG_JOINT_VALUES_PARALLEL",
    };
    for (const char* name : names)
        if (detail::runtime_value(name) != nullptr) return true;
    return false;
}
#endif

#if RPCG_REDUCED_ORIGIN
#include "reduced_schur_wide_order.hpp"
#endif

void permute_upper(const UpperCsc& a, const std::vector<int>& new_of_live, CholMatrix& ap
#if RPCG_REDUCED_ORIGIN
                   , int threads, const Hooks* hooks, u64 transient, SymbolicReport* report
#endif
                   ) {
    const int n = a.n;
    const i64 nnz = a.p[static_cast<std::size_t>(n)];
    ap.resize(n, n);
    ap.resizeNonZeros(static_cast<Eigen::Index>(nnz));
    int* P = ap.outerIndexPtr();
    int* I = ap.innerIndexPtr();
    double* X = ap.valuePtr();
    std::vector<int> cursor(static_cast<std::size_t>(n) + 1U, 0);
    for (int j = 0; j < n; ++j) {
        const int nj = new_of_live[static_cast<std::size_t>(j)];
        for (i64 q = a.p[static_cast<std::size_t>(j)]; q < a.p[static_cast<std::size_t>(j) + 1U]; ++q) {
            const int ni = new_of_live[static_cast<std::size_t>(a.i[static_cast<std::size_t>(q)])];
            ++cursor[static_cast<std::size_t>(std::max(ni, nj)) + 1U];
        }
    }
    P[0] = 0;
    int widest = 0;
    for (int c = 0; c < n; ++c) {
        widest = std::max(widest, cursor[static_cast<std::size_t>(c) + 1U]);
        P[c + 1] = P[c] + cursor[static_cast<std::size_t>(c) + 1U];
    }
    for (int c = 0; c < n; ++c) cursor[static_cast<std::size_t>(c)] = P[c];
    for (int j = 0; j < n; ++j) {
        const int nj = new_of_live[static_cast<std::size_t>(j)];
        for (i64 q = a.p[static_cast<std::size_t>(j)]; q < a.p[static_cast<std::size_t>(j) + 1U]; ++q) {
            const int ni = new_of_live[static_cast<std::size_t>(a.i[static_cast<std::size_t>(q)])];
            const int c = std::max(ni, nj);
            const int at = cursor[static_cast<std::size_t>(c)]++;
            I[at] = std::min(ni, nj);
            X[at] = a.x[static_cast<std::size_t>(q)];
        }
    }
#if RPCG_REDUCED_ORIGIN
    std::vector<unsigned char> completed;
    if (report && hooks) completed = symbolic_columns::order(n, P, I, X, threads, *hooks, transient, *report);
#endif
    std::vector<std::pair<int, double>> column;
    column.reserve(static_cast<std::size_t>(widest));
    for (int c = 0; c < n; ++c) {
#if RPCG_REDUCED_ORIGIN
        if (!completed.empty() && completed[c] == 1) continue;
#endif
        column.clear();
        for (int q = P[c]; q < P[c + 1]; ++q) column.emplace_back(I[q], X[q]);
        std::sort(column.begin(), column.end(),
                  [](const std::pair<int, double>& u, const std::pair<int, double>& v) { return u.first < v.first; });
        for (int q = P[c]; q < P[c + 1]; ++q) {
            I[q] = column[static_cast<std::size_t>(q - P[c])].first;
            X[q] = column[static_cast<std::size_t>(q - P[c])].second;
        }
    }
}

int tree_dfs(int j, int k, std::vector<int>& head, const std::vector<int>& next, std::vector<int>& post,
             std::vector<int>& stack) {
    int top = 0;
    stack[0] = j;
    while (top >= 0) {
        const int p = stack[static_cast<std::size_t>(top)];
        const int i = head[static_cast<std::size_t>(p)];
        if (i == -1) {
            --top;
            post[static_cast<std::size_t>(k++)] = p;
        } else {
            head[static_cast<std::size_t>(p)] = next[static_cast<std::size_t>(i)];
            stack[static_cast<std::size_t>(++top)] = i;
        }
    }
    return k;
}

int leaf(int i, int j, const std::vector<int>& first, std::vector<int>& maxfirst, std::vector<int>& prevleaf,
         std::vector<int>& ancestor, int& jleaf) {
    jleaf = 0;
    if (i <= j || first[static_cast<std::size_t>(j)] <= maxfirst[static_cast<std::size_t>(i)]) return -1;
    maxfirst[static_cast<std::size_t>(i)] = first[static_cast<std::size_t>(j)];
    const int jprev = prevleaf[static_cast<std::size_t>(i)];
    prevleaf[static_cast<std::size_t>(i)] = j;
    jleaf = jprev == -1 ? 1 : 2;
    if (jleaf == 1) return i;
    int q = jprev;
    while (q != ancestor[static_cast<std::size_t>(q)]) q = ancestor[static_cast<std::size_t>(q)];
    int s = jprev;
    while (s != q) {
        const int sp = ancestor[static_cast<std::size_t>(s)];
        ancestor[static_cast<std::size_t>(s)] = q;
        s = sp;
    }
    return q;
}

// The column counts (Factor::counts) and the elimination tree of the matrix whose upper triangle is (p, i).
std::vector<long long> counts_and_tree(int n, const int* p, const int* i, std::vector<int>& parent) {
    // Elimination tree from the upper view (column k, rows i < k).
    parent.assign(static_cast<std::size_t>(n), -1);
    std::vector<int> ancestor(static_cast<std::size_t>(n), -1);
    for (int k = 0; k < n; ++k)
        for (int q = p[k]; q < p[k + 1]; ++q) {
            int r = i[q];
            while (r != -1 && r < k) {
                const int next = ancestor[static_cast<std::size_t>(r)];
                ancestor[static_cast<std::size_t>(r)] = k;
                if (next == -1) parent[static_cast<std::size_t>(r)] = k;
                r = next;
            }
        }
    // Postorder.
    std::vector<int> post(static_cast<std::size_t>(n), 0);
    {
        std::vector<int> head(static_cast<std::size_t>(n), -1), next(static_cast<std::size_t>(n), -1),
            stack(static_cast<std::size_t>(n), 0);
        for (int j = n - 1; j >= 0; --j) {
            const int pj = parent[static_cast<std::size_t>(j)];
            if (pj == -1) continue;
            next[static_cast<std::size_t>(j)] = head[static_cast<std::size_t>(pj)];
            head[static_cast<std::size_t>(pj)] = j;
        }
        int k = 0;
        for (int j = 0; j < n; ++j)
            if (parent[static_cast<std::size_t>(j)] == -1) k = tree_dfs(j, k, head, next, post, stack);
    }
    // The strictly lower view of the same matrix (its transpose): column c, rows k > c.
    std::vector<int> lp(static_cast<std::size_t>(n) + 1U, 0);
    for (int k = 0; k < n; ++k)
        for (int q = p[k]; q < p[k + 1]; ++q)
            if (i[q] < k) ++lp[static_cast<std::size_t>(i[q]) + 1U];
    for (int c = 0; c < n; ++c) lp[static_cast<std::size_t>(c) + 1U] += lp[static_cast<std::size_t>(c)];
    std::vector<int> li(static_cast<std::size_t>(lp[static_cast<std::size_t>(n)]));
    {
        std::vector<int> cursor(lp.begin(), lp.end() - 1);
        for (int k = 0; k < n; ++k)
            for (int q = p[k]; q < p[k + 1]; ++q)
                if (i[q] < k) li[static_cast<std::size_t>(cursor[static_cast<std::size_t>(i[q])]++)] = k;
    }
    // Column counts (Gilbert, Ng and Peyton; CSparse's cs_counts).
    std::vector<int> maxfirst(static_cast<std::size_t>(n), -1), prevleaf(static_cast<std::size_t>(n), -1),
        first(static_cast<std::size_t>(n), -1);
    std::vector<long long> count(static_cast<std::size_t>(n), 0);
    for (int k = 0; k < n; ++k) {
        int j = post[static_cast<std::size_t>(k)];
        count[static_cast<std::size_t>(j)] = first[static_cast<std::size_t>(j)] == -1 ? 1 : 0;
        for (; j != -1 && first[static_cast<std::size_t>(j)] == -1; j = parent[static_cast<std::size_t>(j)])
            first[static_cast<std::size_t>(j)] = k;
    }
    for (int c = 0; c < n; ++c) ancestor[static_cast<std::size_t>(c)] = c;
    for (int k = 0; k < n; ++k) {
        const int j = post[static_cast<std::size_t>(k)];
        const int pj = parent[static_cast<std::size_t>(j)];
        if (pj != -1) --count[static_cast<std::size_t>(pj)];
        for (int q = lp[static_cast<std::size_t>(j)]; q < lp[static_cast<std::size_t>(j) + 1U]; ++q) {
            int jleaf = 0;
            const int lca = leaf(li[static_cast<std::size_t>(q)], j, first, maxfirst, prevleaf, ancestor, jleaf);
            if (jleaf >= 1) ++count[static_cast<std::size_t>(j)];
            if (jleaf == 2) --count[static_cast<std::size_t>(lca)];
        }
        if (pj != -1) ancestor[static_cast<std::size_t>(j)] = pj;
    }
    for (int j = 0; j < n; ++j) {
        const int pj = parent[static_cast<std::size_t>(j)];
        if (pj != -1) count[static_cast<std::size_t>(pj)] += count[static_cast<std::size_t>(j)];
    }
    return count;
}

#if !RPCG_REDUCED_ORIGIN
#include "reduced_schur_border.hpp"
#endif

// The order of the factor: Eigen's AMD (64-bit indices) on the induced subgraph of the nodes
// that are not dense, then the dense ones in increasing order.
std::vector<int> order_nodes(const UpperCsc& a, int* dense_out, long long* threshold_out,
                             double work_limit, bool& work_refused, long long* dense_entries = nullptr) {
    work_refused = false;
    const int n = a.n;
    std::vector<int> degree(static_cast<std::size_t>(n), 0);
    for (int j = 0; j < n; ++j)
        for (i64 q = a.p[static_cast<std::size_t>(j)]; q < a.p[static_cast<std::size_t>(j) + 1U]; ++q) {
            const int i = a.i[static_cast<std::size_t>(q)];
            if (i == j) continue;
            ++degree[static_cast<std::size_t>(i)];
            ++degree[static_cast<std::size_t>(j)];
        }
    // The reference AMD's rule for dense rows (SuiteSparse AMD: alpha = 10).
    const long long threshold = std::max<long long>(16, static_cast<long long>(10.0 * std::sqrt(static_cast<double>(n))));
    std::vector<int> sub(static_cast<std::size_t>(n), -1);
    int ns = 0, dense = 0;
    for (int j = 0; j < n; ++j) {
        if (degree[static_cast<std::size_t>(j)] > threshold) {
            ++dense;
            if (dense_entries != nullptr) *dense_entries += degree[static_cast<std::size_t>(j)];
        } else {
            sub[static_cast<std::size_t>(j)] = ns++;
        }
    }
    if (dense_out != nullptr) *dense_out = dense;
    if (threshold_out != nullptr) *threshold_out = threshold;
    std::vector<int> live_of_new;
    live_of_new.reserve(static_cast<std::size_t>(n));
    if (ns >= 3) {
        // Degrees inside the subgraph (the diagonal included) and the complete pattern.
        std::vector<i64> size(static_cast<std::size_t>(ns), 1);
        for (int j = 0; j < n; ++j) {
            const int sj = sub[static_cast<std::size_t>(j)];
            if (sj < 0) continue;
            for (i64 q = a.p[static_cast<std::size_t>(j)]; q < a.p[static_cast<std::size_t>(j) + 1U]; ++q) {
                const int i = a.i[static_cast<std::size_t>(q)];
                const int si = sub[static_cast<std::size_t>(i)];
                if (i == j || si < 0) continue;
                ++size[static_cast<std::size_t>(sj)];
                ++size[static_cast<std::size_t>(si)];
            }
        }
        i64 cnz = 0;
        for (int s = 0; s < ns; ++s) cnz += size[static_cast<std::size_t>(s)];
        // The elbow room Eigen's AMD resizes to (Amd.h:98), reserved here so that it does not
        // reallocate (the old and the new block would both be alive).
        const i64 room = cnz + cnz / 5 + 2 * static_cast<i64>(ns);
        AmdMatrix C(ns, ns);
        C.reserve(static_cast<Eigen::Index>(room));
        C.resizeNonZeros(static_cast<Eigen::Index>(cnz));
        std::int64_t* cp = C.outerIndexPtr();
        std::int64_t* ci = C.innerIndexPtr();
        double* cx = C.valuePtr();
        cp[0] = 0;
        for (int s = 0; s < ns; ++s) cp[s + 1] = cp[s] + size[static_cast<std::size_t>(s)];
        std::vector<i64>& cursor = size;  // reused: the next free slot of each column
        for (int s = 0; s < ns; ++s) cursor[static_cast<std::size_t>(s)] = cp[s];
        for (int j = 0; j < n; ++j) {
            const int sj = sub[static_cast<std::size_t>(j)];
            if (sj < 0) continue;
            for (i64 q = a.p[static_cast<std::size_t>(j)]; q < a.p[static_cast<std::size_t>(j) + 1U]; ++q) {
                const int i = a.i[static_cast<std::size_t>(q)];
                const int si = sub[static_cast<std::size_t>(i)];
                if (i == j || si < 0) continue;
                ci[cursor[static_cast<std::size_t>(sj)]] = si;            // rows below the diagonal of column sj
                cx[cursor[static_cast<std::size_t>(sj)]++] = 0.0;
            }
            ci[cursor[static_cast<std::size_t>(sj)]] = sj;                // the diagonal
            cx[cursor[static_cast<std::size_t>(sj)]++] = 1.0;
            for (i64 q = a.p[static_cast<std::size_t>(j)]; q < a.p[static_cast<std::size_t>(j) + 1U]; ++q) {
                const int i = a.i[static_cast<std::size_t>(q)];
                const int si = sub[static_cast<std::size_t>(i)];
                if (i == j || si < 0) continue;
                ci[cursor[static_cast<std::size_t>(si)]] = sj;            // the mirror, after the diagonal of column si
                cx[cursor[static_cast<std::size_t>(si)]++] = 0.0;
            }
        }
        Eigen::PermutationMatrix<Eigen::Dynamic, Eigen::Dynamic, std::int64_t> perm;
        if (work_limit > 0.0) {
            if (!Eigen::internal::bounded_degree_ordering(C, perm, work_limit)) {
                work_refused = true;
                return {};
            }
        } else {
            Eigen::internal::minimum_degree_ordering(C, perm);
        }
        std::vector<int> nodes(static_cast<std::size_t>(ns));
        for (int j = 0; j < n; ++j)
            if (sub[static_cast<std::size_t>(j)] >= 0) nodes[static_cast<std::size_t>(sub[static_cast<std::size_t>(j)])] = j;
        std::vector<char> seen(static_cast<std::size_t>(ns), 0);
        if (perm.size() != ns) return {};
        for (int k = 0; k < ns; ++k) {
            const std::int64_t s = perm.indices()[k];
            if (s < 0 || s >= ns || seen[static_cast<std::size_t>(s)]) return {};
            seen[static_cast<std::size_t>(s)] = 1;
            live_of_new.push_back(nodes[static_cast<std::size_t>(s)]);
        }
    } else {
        for (int j = 0; j < n; ++j)
            if (sub[static_cast<std::size_t>(j)] >= 0) live_of_new.push_back(j);
    }
    for (int j = 0; j < n; ++j)
        if (sub[static_cast<std::size_t>(j)] < 0) live_of_new.push_back(j);
    return live_of_new;
}

}  // namespace

// ---------------------------------------------------------------------------------------
// The factor.

struct Factor::Impl {
    int m = 0;                          // reduced coordinates of an application
    int live = 0;
    std::vector<int> reduced_of_live;   // empty: the identity (an injected matrix)
    std::vector<double> rho;            // empty: 1
#if RPCG_KERNEL_RIDGE
    KernelProjection kernel;
#endif
    std::vector<int> live_of_new;
    std::vector<int> new_of_live;
    std::vector<long long> counts;      // ours, with the diagonal
    PreorderedLdlt ldlt;
    std::vector<double> y;              // live x lanes
    int lanes = 0;
};

Factor::Factor() : impl_(new Impl) {}
Factor::~Factor() = default;

int Factor::live() const noexcept { return impl_->live; }
const std::vector<int>& Factor::live_of_new() const noexcept { return impl_->live_of_new; }
const std::vector<int>& Factor::new_of_live() const noexcept { return impl_->new_of_live; }
const std::vector<long long>& Factor::counts() const noexcept { return impl_->counts; }

std::vector<long long> Factor::eigen_counts() const {
    const CholMatrix& Lm = impl_->ldlt.lower_matrix();
    std::vector<long long> out(static_cast<std::size_t>(impl_->live), 0);
    for (int j = 0; j < impl_->live; ++j) out[static_cast<std::size_t>(j)] = Lm.outerIndexPtr()[j + 1] - Lm.outerIndexPtr()[j];
    return out;
}

std::vector<double> Factor::pivots() const {
    const Eigen::VectorXd& d = impl_->ldlt.diagonal();
    return std::vector<double>(d.data(), d.data() + d.size());
}

void Factor::lower(std::vector<int>& p, std::vector<int>& i, std::vector<double>& x) const {
    const CholMatrix& Lm = impl_->ldlt.lower_matrix();
    const int n = impl_->live;
    p.assign(Lm.outerIndexPtr(), Lm.outerIndexPtr() + n + 1);
    i.assign(Lm.innerIndexPtr(), Lm.innerIndexPtr() + p[static_cast<std::size_t>(n)]);
    x.assign(Lm.valuePtr(), Lm.valuePtr() + p[static_cast<std::size_t>(n)]);
}

namespace {

// The solves with L, D and L' on W interleaved lanes, in the permuted order: L is read once
// for all the lanes, and each lane follows the same operations whatever W is.
template <int W>
RPCG_EXACT_FP void solve_lanes(const CholMatrix& Lm, const Eigen::VectorXd& D, int n, double* y) {
    RPCG_EXACT_FP_BODY
    const int* Lp = Lm.outerIndexPtr();
    const int* Li = Lm.innerIndexPtr();
    const double* Lx = Lm.valuePtr();
    for (int j = 0; j < n; ++j) {
        double yj[W];
        for (int w = 0; w < W; ++w) yj[w] = y[static_cast<std::size_t>(j) * W + w];
        for (int q = Lp[j]; q < Lp[j + 1]; ++q) {
            double* yi = y + static_cast<std::size_t>(Li[q]) * W;
            const double l = Lx[q];
            for (int w = 0; w < W; ++w) yi[w] -= l * yj[w];
        }
    }
    for (int j = 0; j < n; ++j) {
        const double d = D[j];
        for (int w = 0; w < W; ++w) y[static_cast<std::size_t>(j) * W + w] /= d;
    }
    for (int j = n - 1; j >= 0; --j) {
        double acc[W];
        for (int w = 0; w < W; ++w) acc[w] = y[static_cast<std::size_t>(j) * W + w];
        for (int q = Lp[j]; q < Lp[j + 1]; ++q) {
            const double* yi = y + static_cast<std::size_t>(Li[q]) * W;
            const double l = Lx[q];
            for (int w = 0; w < W; ++w) acc[w] -= l * yi[w];
        }
        for (int w = 0; w < W; ++w) y[static_cast<std::size_t>(j) * W + w] = acc[w];
    }
}

#if RPCG_KERNEL_RIDGE
template <int W>
RPCG_EXACT_FP void apply_kernel_lanes(Factor::Impl& f, const double* r, double* z, const bool* lanes) {
    RPCG_EXACT_FP_BODY
    const KernelProjection& plan = f.kernel;
    long double input[kBandCalendar][W] = {}, output[kBandCalendar][W] = {};
    kernel_coefficients<W, false>(plan, r, lanes, input);
    double* y = f.y.data();
    for (int k = 0; k < f.live; ++k) {
        const int j = f.live_of_new[k];
        const int i = f.reduced_of_live.empty() ? j : f.reduced_of_live[j];
        const std::size_t src = static_cast<std::size_t>(i) * W, dst = static_cast<std::size_t>(k) * W;
        const long double diagonal = plan.diagonal[i];
        for (int w = 0; w < W; ++w) {
            double value = 0.0;
            if (lanes[w] && f.rho[j] != 0.0) {
                const long double centered = static_cast<long double>(r[src + w]) - diagonal * kernel_row(plan, i, w, input);
                value = static_cast<double>(centered * f.rho[j]);
            }
            y[dst + w] = value;
        }
    }
    solve_lanes<W>(f.ldlt.lower_matrix(), f.ldlt.diagonal(), f.live, y);
    std::fill(z, z + static_cast<std::size_t>(f.m) * W, 0.0);
    for (int k = 0; k < f.live; ++k) {
        const int j = f.live_of_new[k];
        const int i = f.reduced_of_live.empty() ? j : f.reduced_of_live[j];
        for (int w = 0; w < W; ++w)
            z[static_cast<std::size_t>(i) * W + w] = f.rho[j] * y[static_cast<std::size_t>(k) * W + w];
    }
    kernel_coefficients<W, true>(plan, z, lanes, output);
    for (int j = 0; j <= plan.classes; ++j)
        for (int w = 0; w < W; ++w)
            output[j][w] = plan.inverse_delta * input[j][w] - output[j][w];
    for (int i = 0; i < f.m; ++i) {
        const std::size_t base = static_cast<std::size_t>(i) * W;
        for (int w = 0; w < W; ++w)
            if (lanes[w]) z[base + w] = static_cast<double>(z[base + w] + kernel_row(plan, i, w, output));
    }
}
#endif

template <int W>
RPCG_EXACT_FP void apply_lanes(Factor::Impl& f, const double* r, double* z, const bool* lanes) {
#if RPCG_KERNEL_RIDGE
    if (f.kernel.classes > 0) {
        apply_kernel_lanes<W>(f, r, z, lanes);
        return;
    }
#endif
    RPCG_EXACT_FP_BODY
    const int n = f.live;
    double* y = f.y.data();
    const bool scaled = !f.rho.empty();
    for (int k = 0; k < n; ++k) {
        const int lj = f.live_of_new[static_cast<std::size_t>(k)];
        const int i = f.reduced_of_live.empty() ? lj : f.reduced_of_live[static_cast<std::size_t>(lj)];
        const double s = scaled ? f.rho[static_cast<std::size_t>(lj)] : 1.0;
        for (int w = 0; w < W; ++w)
            y[static_cast<std::size_t>(k) * W + w] = lanes[w] ? s * r[static_cast<std::size_t>(i) * W + w] : 0.0;
    }
    solve_lanes<W>(f.ldlt.lower_matrix(), f.ldlt.diagonal(), n, y);
    std::fill(z, z + static_cast<std::size_t>(f.m) * W, 0.0);
    for (int k = 0; k < n; ++k) {
        const int lj = f.live_of_new[static_cast<std::size_t>(k)];
        const int i = f.reduced_of_live.empty() ? lj : f.reduced_of_live[static_cast<std::size_t>(lj)];
        const double s = scaled ? f.rho[static_cast<std::size_t>(lj)] : 1.0;
        for (int w = 0; w < W; ++w)
            z[static_cast<std::size_t>(i) * W + w] = lanes[w] ? s * y[static_cast<std::size_t>(k) * W + w] : 0.0;
    }
}

}  // namespace

void Factor::apply(const double* r, double* z, int W, const bool* lanes) noexcept {
    Impl& f = *impl_;
    if (f.lanes < W) {
        // Only a unit test asks for more lanes than the build admitted.
        try {
            f.y.assign(static_cast<std::size_t>(f.live) * static_cast<std::size_t>(W), 0.0);
            f.lanes = W;
        } catch (...) {
            std::fill(z, z + static_cast<std::size_t>(f.m) * static_cast<std::size_t>(W), 0.0);
            return;
        }
    }
    switch (W) {
        case 1: apply_lanes<1>(f, r, z, lanes); break;
        case 2: apply_lanes<2>(f, r, z, lanes); break;
        case 4: apply_lanes<4>(f, r, z, lanes); break;
#if RPCG_FIXED_LOOPS
        case 3: apply_lanes<3>(f, r, z, lanes); break;
        case 5: apply_lanes<5>(f, r, z, lanes); break;
        case 6: apply_lanes<6>(f, r, z, lanes); break;
        case 7: apply_lanes<7>(f, r, z, lanes); break;
#endif
        default: apply_lanes<8>(f, r, z, lanes); break;
    }
}

int Factor::scale_smallest_pivots(int count, double factor) {
    Eigen::VectorXd& d = impl_->ldlt.diagonal_for_tests();
    const int n = static_cast<int>(d.size());
    std::vector<int> order(static_cast<std::size_t>(n));
    for (int j = 0; j < n; ++j) order[static_cast<std::size_t>(j)] = j;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return d[a] < d[b]; });
    const int changed = std::max(0, std::min(count, n));
    for (int q = 0; q < changed; ++q) d[order[static_cast<std::size_t>(q)]] *= factor;
    return changed;
}

void Factor::solve_live(const double* b, double* y) const {
    const Impl& f = *impl_;
    std::vector<double> t(static_cast<std::size_t>(f.live));
    for (int k = 0; k < f.live; ++k) t[static_cast<std::size_t>(k)] = b[f.live_of_new[static_cast<std::size_t>(k)]];
    solve_lanes<1>(f.ldlt.lower_matrix(), f.ldlt.diagonal(), f.live, t.data());
    for (int k = 0; k < f.live; ++k) y[f.live_of_new[static_cast<std::size_t>(k)]] = t[static_cast<std::size_t>(k)];
}

// ---------------------------------------------------------------------------------------
// Unit level.

std::vector<long long> column_counts(int n, const int* p, const int* i) {
    std::vector<int> parent;
    return counts_and_tree(n, p, i, parent);
}

std::vector<int> order_with_dense_last(const UpperCsc& a, int* dense, long long* threshold) {
    bool work_refused = false;
    return order_nodes(a, dense, threshold, 0.0, work_refused);
}

Assembly assemble(const internal::Geometry& g, double delta, const Constants* constants, int threads, const Hooks& hooks) {
    Assembly out;
    const Shape shape = shape_of(g);
    live_maps(g, out.live_of_reduced, out.reduced_of_live, out.rho);
    ProbeData d;
    run_probe(g, shape, d, out.sizes);
    long long max_t = 0;
    u64 sort_units = 0;
    ShortPlan plan;
    StepTeam pattern;
    ValuesTeam values;
    pattern.threads = values.threads = threads;
    pattern.hooks = values.hooks = hooks;
    pattern.room = values.room = kU64Max;
    const bool as_built = constants != nullptr;
    if (!run_pattern(g, d, out.live_of_reduced, shape.live, out.a, max_t, sort_units, as_built ? &pattern : nullptr,
                     as_built ? &plan : nullptr, constants)) {
        out.a = UpperCsc();
        return out;
    }
    out.short_columns = plan.ready;
    run_values(g, d, out.live_of_reduced, out.rho, delta, max_t, out.a, as_built ? &values : nullptr, as_built ? &plan : nullptr);
    out.sizes.m = g.m;
    out.sizes.live = shape.live;
    out.sizes.upper = out.a.p[static_cast<std::size_t>(out.a.n)];
    out.sizes.full = 2 * (out.sizes.upper - shape.live) + shape.live;
    return out;
}

ProbePattern probe_and_pattern(const internal::Geometry& g, int threads, const Hooks& hooks, std::uint64_t probe_room,
                               std::uint64_t pattern_room) {
    ProbePattern out;
    const Shape shape = shape_of(g);
    std::vector<int> live_of_reduced, reduced_of_live;
    std::vector<double> rho;
    live_maps(g, live_of_reduced, reduced_of_live, rho);
    ProbeData d;
    StepTeam probe;
    probe.threads = threads > 1 ? threads : 1;
    probe.hooks = hooks;
    probe.room = probe_room;
    run_probe(g, shape, d, out.sizes, &probe);
    out.probe = probe.report;
    out.transpose = probe.transpose;
    StepTeam pattern;
    pattern.threads = probe.threads;
    pattern.hooks = hooks;
    pattern.room = pattern_room;
    UpperCsc a;
    out.fits = run_pattern(g, d, live_of_reduced, shape.live, a, out.max_t, out.sort_units, &pattern);
    out.pattern = pattern.report;
    out.p = std::move(a.p);
    // Only this test entry point exports the complete tables, including
    // their zero tails. Release each private buffer as soon as it is copied.
    const auto publish = [](std::vector<int>& out, ProbeTable& table) {
        out.assign(table.begin(), table.end());
        ProbeTable().swap(table);
    };
    publish(out.u_idx, d.u_idx);
    publish(out.u_cnt, d.u_cnt);
    out.u_ptr = std::move(d.u_ptr);
    publish(out.x_big, d.x_big);
    publish(out.x_small, d.x_small);
    publish(out.x_cnt, d.x_cnt);
    out.x_ptr = std::move(d.x_ptr);
    out.tr_ptr = std::move(d.tr_ptr);
    publish(out.tr_seg, d.tr_seg);
    return out;
}

// The steps after the assembly, shared by the fit's build and the unit tests' injected
// matrices. `admit(step, kept, transient, work, sizes)` is called before a step runs, with the
// sizes known so far, and may refuse it; `release(step)` reports that a step freed its input.
// `fits(kept, transient)`: whether the numeric step would be admitted in memory with these bytes. The team
// (`window_threads` workers reporting to `window_hooks`) changes no bit.
template <class Admit, class Release, class Fits>
FactorResult factor_steps(const UpperCsc& a, const std::vector<int>* given_order, Factor& factor, Admit&& admit,
                          Release&& release, Fits&& fits, int lanes, const Constants& constants, double order_work_limit,
                          const EscalationRequest* request,
                          std::vector<StepRecord>* records, int window_threads = 1, const Hooks* window_hooks = nullptr,
                          bool numeric_skipped = false) {
    FactorResult result;
    Factor::Impl& f = factor.internals();
    const int n = a.n;
    const u64 un = uv(n);
    const u64 upper = uv(a.p[static_cast<std::size_t>(n)]);
    const u64 full = sadd(smul(2, upper - un), un);
    result.sizes.live = n;
    result.sizes.upper = static_cast<long long>(upper);
    result.sizes.full = static_cast<long long>(full);
    auto stop = [&](EscalationStep step, const char* why) {
        result.ok = false;
        result.step = step;
        result.why = why;
        return result;
    };
    auto record = [&](EscalationStep step, double seconds) {
        if (records == nullptr) return;
        for (StepRecord& r : *records)
            if (r.step == step) r.seconds += seconds;
    };
    auto forced = [&](EscalationStep step) {
        return request != nullptr && request->fail_at == static_cast<int>(step);
    };

    long long dense_entries = 0;  // in the rows of the dense nodes, each pair of them twice

    // Order.
    if (forced(EscalationStep::Order)) return stop(EscalationStep::Order, "forced");
    {
        const auto memory = order_memory(un, full);
        if (!admit(EscalationStep::Order, memory.kept, memory.transient,
                   static_cast<u64>(std::ceil(constants.c_ord * static_cast<double>(full))), result.sizes))
            return stop(EscalationStep::Order, "admission");
    }
    // A forecast and the actual admission must agree. Never pass a partial
    // triangle to the ordering even if that invariant is broken.
    if (numeric_skipped) return stop(EscalationStep::Order, "incomplete_values");
    auto t0 = std::chrono::steady_clock::now();
    if (given_order != nullptr) {
        f.live_of_new = *given_order;
    } else {
        bool work_refused = false;
        f.live_of_new = order_nodes(a, &result.sizes.dense, &result.sizes.dense_threshold,
                                    order_work_limit, work_refused, &dense_entries);
        if (work_refused) {
            record(EscalationStep::Order, seconds_since(t0));
            return stop(EscalationStep::Order, "order_work");
        }
    }
    if (static_cast<int>(f.live_of_new.size()) != n) return stop(EscalationStep::Order, "order");
    f.new_of_live.assign(static_cast<std::size_t>(n), -1);
    for (int k = 0; k < n; ++k) {
        const int j = f.live_of_new[static_cast<std::size_t>(k)];
        if (j < 0 || j >= n || f.new_of_live[static_cast<std::size_t>(j)] != -1) return stop(EscalationStep::Order, "order");
        f.new_of_live[static_cast<std::size_t>(j)] = k;
    }
    record(EscalationStep::Order, seconds_since(t0));
#if RPCG_BAND_ASSEMBLY
    if (given_order != nullptr) release(EscalationStep::Order);
#endif

    // Symbolic: the permuted triangle Eigen receives, and our column counts on it.
    if (forced(EscalationStep::Symbolic)) return stop(EscalationStep::Symbolic, "forced");
    CholMatrix ap;
    const u64 symbolic_transient = sadd(sadd(smul(4, un + 1), smul(16, un)),
                                       sadd(sadd(smul(4, un + 1), smul(4, upper)), smul(36, un)));
    {
        // ap (outer, entries) and our counts kept; cursor, the column sort, the lower view
        // (pointers, rows) and the tree's 9 int arrays transient.
        const u64 kept = sadd(sadd(smul(4, un + 1), smul(12, upper)), smul(8, un));
        if (!admit(EscalationStep::Symbolic, kept, symbolic_transient, sadd(full, smul(4, un)), result.sizes))
            return stop(EscalationStep::Symbolic, "admission");
    }
    t0 = std::chrono::steady_clock::now();
#if RPCG_REDUCED_ORIGIN
    const bool origin_scope = request && request->origin_factor && given_order == nullptr && window_hooks;
    SymbolicReport symbolic_report;
    permute_upper(a, f.new_of_live, ap, window_threads, window_hooks, symbolic_transient,
                  origin_scope ? &symbolic_report : nullptr);
    if (origin_scope && request->origin_trace)
        std::fprintf(stderr, "xhdfe reduced_pcg event=symbolic_columns used=%d reason=%s n=%d candidates=%d sorted=%d bytes=%llu reserved=%llu\n",
            static_cast<int>(symbolic_report.sorted > 0), symbolic_report.reason, n, symbolic_report.candidates, symbolic_report.sorted,
            static_cast<unsigned long long>(symbolic_report.bytes), static_cast<unsigned long long>(symbolic_transient));
    f.counts = column_counts(n, ap.outerIndexPtr(), ap.innerIndexPtr());
#else
    // The dense nodes as a border, factored by blocks, when they are few and their rows full enough.
    Border border;
    const int dense = result.sizes.dense;
    bool bordered = constants.dense_border && dense >= kBorderMinNodes && dense <= kBorderMaxNodes &&
                    n - dense >= constants.border_min_tail &&
                    static_cast<long long>(n) * dense <= kBorderMaxSpace * dense_entries;
    if (bordered) {
        border_symbolic(a, f.new_of_live, dense, border, f.counts);
    } else {
        permute_upper(a, f.new_of_live, ap);
        f.counts = column_counts(n, ap.outerIndexPtr(), ap.innerIndexPtr());
    }
#endif
    u64 nnz_l = 0, flops = 0;
    for (const long long c : f.counts) {
        nnz_l = sadd(nnz_l, uv(c - 1));
        flops = sadd(flops, smul(uv(c), uv(c)));
    }
    result.sizes.nnz_l = nnz_l > static_cast<u64>(LLONG_MAX) ? LLONG_MAX : static_cast<long long>(nnz_l);
    result.sizes.flops = flops;
    record(EscalationStep::Symbolic, seconds_since(t0));
#if RPCG_REDUCED_ORIGIN
    release(EscalationStep::Symbolic);
#else
    if (!bordered) release(EscalationStep::Symbolic);  // the border reads the triangle until its numeric step
#endif

    // Numeric: Eigen's preordered LDL' on ap; the counts compared column by column.
    if (forced(EscalationStep::Numeric)) return stop(EscalationStep::Numeric, "forced");
    if (nnz_l > static_cast<u64>(INT_MAX) - un - 1) return stop(EscalationStep::Numeric, "limit");
    {
        // L (outer, entries), D, the tree and the column counts of Eigen, the lanes' workspace
        // kept; the analysis' tags, the factorisation's y, pattern and tags transient.
        const u64 kept = sadd(sadd(smul(4, un + 1), smul(12, nnz_l)),
                              sadd(smul(8 + 4 + 4, un), smul(8, smul(un, uv(lanes)))));
        u64 transient = smul(8 + 4 + 4 + 4, un);
#if !RPCG_REDUCED_ORIGIN
        if (bordered) {
            const u64 extra = border_bytes(n - dense, dense);
            if (fits(kept, sadd(transient, extra))) {
                transient = sadd(transient, extra);
            } else {  // Eigen's step needs less
                bordered = false;
                t0 = std::chrono::steady_clock::now();
                border = Border();
                permute_upper(a, f.new_of_live, ap);
                record(EscalationStep::Symbolic, seconds_since(t0));
                release(EscalationStep::Symbolic);
            }
        }
#else
        static_cast<void>(fits);
#endif
        if (!admit(EscalationStep::Numeric, kept, transient, flops, result.sizes))
            return stop(EscalationStep::Numeric, "admission");
    }
    t0 = std::chrono::steady_clock::now();
#if !RPCG_REDUCED_ORIGIN
    if (bordered) {
        const char* why = nullptr;
        const bool counted = border_numeric(a, f.live_of_new, f.new_of_live, border, f.counts, window_threads,
                                            window_hooks != nullptr ? *window_hooks : Hooks(), f.ldlt, why);
        border = Border();
        release(EscalationStep::Symbolic);
        if (!counted) {
            record(EscalationStep::Numeric, seconds_since(t0));
            return stop(EscalationStep::Numeric, why);
        }
    } else
#endif
    {
    f.ldlt.analyze(ap);
    {
        const int* Lp = f.ldlt.lower_matrix().outerIndexPtr();
        for (int j = 0; j < n; ++j)
            if (static_cast<long long>(Lp[j + 1] - Lp[j]) != f.counts[static_cast<std::size_t>(j)] - 1) {
                record(EscalationStep::Numeric, seconds_since(t0));
                return stop(EscalationStep::Numeric, "counts");
            }
    }
#if RPCG_REDUCED_ORIGIN
    WindowReport window_report;
    const bool window_used = origin_scope && f.ldlt.factor_window(ap, result.sizes.dense, lanes, window_threads, *window_hooks, window_report);
    if (!window_used) f.ldlt.factor(ap);
    if (origin_scope && request->origin_trace)
        std::fprintf(stderr, "xhdfe reduced_pcg event=window_ldlt used=%d reason=%s n=%d dense=%d workers=%d fp_serial=%d bytes=%llu reserved=%llu\n",
            static_cast<int>(window_used), window_report.reason, n, result.sizes.dense, window_report.workers, window_report.fp_serial,
            static_cast<unsigned long long>(window_report.bytes), static_cast<unsigned long long>(window_report.reserved));
#else
    f.ldlt.factor(ap);
#endif
    }
    const bool success = f.ldlt.info() == Eigen::Success;
    f.ldlt.drop_tree();
    { CholMatrix().swap(ap); }
    release(EscalationStep::Numeric);
    record(EscalationStep::Numeric, seconds_since(t0));
    if (!success) return stop(EscalationStep::Numeric, "numeric");

    // Pivots: finite and positive on the IEEE bits, every one; none is pinned.
    if (forced(EscalationStep::Pivot)) return stop(EscalationStep::Pivot, "forced");
    if (!admit(EscalationStep::Pivot, 0, 0, 0, result.sizes)) return stop(EscalationStep::Pivot, "admission");
    t0 = std::chrono::steady_clock::now();
    const Eigen::VectorXd& D = f.ldlt.diagonal();
    double lo = internal::kInf, hi = 0.0;
    for (int j = 0; j < n; ++j) {
        const double d = D[j];
        if (!internal::finite(d) || !(d > 0.0)) {
            record(EscalationStep::Pivot, seconds_since(t0));
            return stop(EscalationStep::Pivot, "pivot");
        }
        lo = std::min(lo, d);
        hi = std::max(hi, d);
    }
    result.sizes.min_pivot = n > 0 ? lo : 0.0;
    result.sizes.max_pivot = hi;
    f.live = n;
    f.lanes = lanes;
    f.y.assign(static_cast<std::size_t>(n) * static_cast<std::size_t>(std::max(1, lanes)), 0.0);
    record(EscalationStep::Pivot, seconds_since(t0));
    result.ok = true;
    return result;
}

FactorResult factor_matrix(const UpperCsc& a, const std::vector<int>* live_of_new, std::unique_ptr<Factor>& factor,
                           const Constants& constants, int threads, const Hooks& hooks) {
    factor.reset(new Factor);
    factor->internals().m = a.n;
    auto admit = [](EscalationStep, u64, u64, u64, const Sizes&) { return true; };
    auto release = [](EscalationStep) {};
    auto fits = [](u64, u64) { return true; };
    return factor_steps(a, live_of_new, *factor, admit, release, fits, 1, constants, 0.0, nullptr, nullptr, threads, &hooks);
}

// ---------------------------------------------------------------------------------------
// The escalation of a fit.

struct BuildContext {
    FactorEscalation& e;
    const internal::Geometry& g;
    const EscalationRequest& req;
    u64 retained = 0;

    // In order: memory, the construction's inequality (cumulative), and at the numeric step the
    // route (step 3b, item 5), so that each refusal names its own cause.
    bool admit(EscalationStep step, u64 kept, u64 transient, u64 work, const bool* route_fits = nullptr) {
        StepRecord* rec = nullptr;
        for (StepRecord& r : e.steps_)
            if (r.step == step) rec = &r;
        const u64 total = step_bytes(retained, kept, transient);
        if (rec != nullptr)
            rec->admitted = total > static_cast<u64>(std::numeric_limits<std::size_t>::max())
                                ? std::numeric_limits<std::size_t>::max() : static_cast<std::size_t>(total);
        if (total > static_cast<u64>(e.available_)) {
            e.reason_ = "memory";
            return false;
        }
        e.units_.construction = sadd(e.units_.construction, work);
        if (e.guard_ && static_cast<long double>(e.units_.construction) >
                            static_cast<long double>(e.constants_.lambda) * static_cast<long double>(e.units_.paid)) {
            e.reason_ = "work";
            return false;
        }
        if (route_fits != nullptr && !*route_fits) {
            e.reason_ = "route";
            return false;
        }
        if (rec != nullptr) rec->ran = true;  // step 3b, item 6: only once the step is admitted
        e.peak_admitted_ = std::max<std::size_t>(e.peak_admitted_, static_cast<std::size_t>(total));
        retained = sadd(retained, kept);
        if (e.step_observer_ != nullptr) e.step_observer_(e.step_context_, step, static_cast<std::size_t>(total));
        return true;
    }
    void release(u64 bytes) { retained = bytes > retained ? 0 : retained - bytes; }

    bool run() {
        const int W = req.lanes;
        const Shape shape = shape_of(g);
        Sizes& sz = e.sizes_;
        sz.m = g.m;
        sz.live = shape.live;
        sz.lanes = W;
        sz.nb = g.nb;
        sz.segments = g.L_op;
        sz.cells = g.C_op;
        sz.widest = shape.widest;
        const u64 uw = uv(W), um = uv(g.m), ulive = uv(shape.live), ul = uv(g.L_op);
        Units& un = e.units_;
        un.iteration = smul(uw, sadd(smul(smul(2, uv(g.nb)), uv(g.C_op)), smul(10, um)));
#if RPCG_DIRECT_BAND
        un.paid = req.direct != nullptr ? req.direct_budget : smul(uv(req.paid_passes), un.iteration);
#else
        un.paid = smul(uv(req.paid_passes), un.iteration);
#endif
        auto refuse = [&](EscalationStep step, const char* why) {
            e.status_ = Status::Refused;
            e.step_ = step;
            if (why != nullptr) e.reason_ = why;
            e.factor_.reset();
            return false;
        };
        auto fail = [&](EscalationStep step, const char* why) {
            e.status_ = Status::Failed;
            e.step_ = step;
            e.reason_ = why;
            e.factor_.reset();
            return false;
        };
        if (req.fail_at == static_cast<int>(EscalationStep::Admission)) return refuse(EscalationStep::Admission, "forced");
        if (shape.live == 0 || g.nb < 1) return refuse(EscalationStep::Admission, "limit");
        // Step 3b, item 5: nothing is built without one restarted step left (a trigger at max_iter).
        if (req.steps_left < 1) return refuse(EscalationStep::Admission, "route");

        e.factor_.reset(new Factor);
        Factor::Impl& f = e.factor_->internals();
        f.m = g.m;

        // Probe, admitted on bounds from the cells and the number of effects (sum d_l <= nb C_op,
        // sum x_l <= C_op nb (nb - 1) / 2), and charged exactly once it ran.
        if (req.fail_at == static_cast<int>(EscalationStep::Probe)) return fail(EscalationStep::Probe, "forced");
        const u64 dmax = uv(shape.dmax), xmax = uv(shape.xmax);
        const u64 maps = sadd(smul(4, um), smul(4 + 8, ulive));
        const u64 probe_kept = sadd(sadd(smul(4 + 4 + 4, dmax), smul(12, xmax)),
                                    sadd(smul(8, ul + 1), sadd(smul(8, ul + 1), smul(8, um + 1))));
        const u64 probe_transient = sadd(sadd(smul(8, smul(uv(shape.widest), uv(g.nb))),
                                              smul(12, smul(uv(shape.widest), uv(shape.xper)))),
                                         smul(8, um));
        const u64 sort_log = log2_ceil_plus1(uv(shape.widest));
        const u64 probe_bound = sadd(smul(uv(g.C_op), sort_log), sadd(dmax, xmax));
        if (!admit(EscalationStep::Probe, sadd(maps, probe_kept), probe_transient, probe_bound))
            return refuse(EscalationStep::Probe, nullptr);
        // G2: what the budget leaves after the bytes a step admitted, plus `transient` (the serial areas a team's
        // replace), as the G1's room of the values pass.
        auto room_after = [&](EscalationStep step, u64 transient) {
            std::size_t admitted = 0;
            for (const StepRecord& r : e.steps_)
                if (r.step == step) admitted = r.admitted;
            const u64 left = e.available_ > admitted ? static_cast<u64>(e.available_ - admitted) : 0;
            return sadd(left, transient);
        };
        auto t0 = std::chrono::steady_clock::now();
        std::vector<int> live_of_reduced;
        live_maps(g, live_of_reduced, f.reduced_of_live, f.rho);
        ProbeData d;
        // G2: the admission above, its units and its decision are those of the serial pass. The team's areas come
        // out of what the budget leaves after the bytes this step admitted, plus the step's own transient (the serial
        // loop's areas they replace; they are freed before the transpose reserves its cursor, which the transient
        // also holds).
        StepTeam probe_crew;
        probe_crew.threads = e.team_threads_;
        probe_crew.hooks = e.team_hooks_;
        probe_crew.room = room_after(EscalationStep::Probe, probe_transient);
#if RPCG_BAND_ASSEMBLY
        BandPlan band;
        if (e.allow_band_
#if RPCG_LINUX_CYCLIC
            && req.direct && req.ground_band
#endif
            ) {
            const auto band_t0 = std::chrono::steady_clock::now();
            try {
#if RPCG_LINUX_CYCLIC
                if (!explicit_joint_passes() && req.periodic_prep_geometry == &g && req.periodic_prep_period > 0) {
                    band = detect_band_prepared(g, shape, probe_kept, e.team_threads_, req.periodic_prep_period,
                                                e.team_hooks_, req.proof_trace, req.proof_audit);
                } else
#elif RPCG_PERIODIC_PREP
                if (!explicit_joint_passes() && req.periodic_prep_geometry == &g && req.periodic_prep_period > 0 &&
                    internal::periodic_prep_enabled()) {
                    band = detect_band_prepared(g, shape, probe_kept, e.team_threads_, req.periodic_prep_period,
                                                e.team_hooks_, internal::periodic_prep_audit(), internal::periodic_prep_audit());
                } else
#endif
                band = explicit_joint_passes() ? band_declined("override")
                                               : detect_band(g, shape, probe_kept, e.team_threads_);
            } catch (const std::bad_alloc&) {
                band = band_declined("memory");
            }
            e.band_report_.reason = band.reason;
            e.band_report_.q = band.q;
            e.band_report_.step = band.step;
            e.band_report_.cycle = band.cycle;
            e.band_report_.detection_seconds = seconds_since(band_t0);
        }
#if RPCG_DIRECT_BAND
        if (req.direct != nullptr && (band.q == 0 || !band.cycle || band.step == 0))
            return refuse(EscalationStep::Probe, band.q == 0 ? band.reason : "irregular");
#if RPCG_GROUNDED_BAND
        if (req.ground_band && (req.direct == nullptr || !band.cycle || band.step < 1 ||
                                band.step >= band.q || g.offset[1] % band.step != 0))
            return refuse(EscalationStep::Probe, "ground_scope");
        if (req.ground_band) req.direct->ground_attempted = true;
#endif
#endif
        if (band.q != 0) {
            sz.sum_d = 2 * g.C_op;
            sz.sum_x = g.C_op;
            sz.pairs = 2 * static_cast<long long>(band.q) * g.C_op;
        } else
#endif
            run_probe(g, shape, d, sz, &probe_crew);
        e.probe_report_ = probe_crew.report;
        if (req.transpose != nullptr) *req.transpose = probe_crew.transpose;  // package E (E1): to the attempt
        un.probe = sadd(smul(uv(g.C_op), sort_log), sadd(uv(sz.sum_d), uv(sz.sum_x)));
        un.construction = un.probe;  // the first step: charged exactly once it ran (at most its bound)
        for (StepRecord& r : e.steps_)
            if (r.step == EscalationStep::Probe) r.seconds += seconds_since(t0);

        // Pattern: work E, exact.
        if (req.fail_at == static_cast<int>(EscalationStep::Pattern)) return fail(EscalationStep::Pattern, "forced");
        un.pattern = uv(sz.pairs);
        UpperCsc a;
        if (!admit(EscalationStep::Pattern, smul(8, ulive + 1), smul(4, ulive), un.pattern))
            return refuse(EscalationStep::Pattern, nullptr);
        t0 = std::chrono::steady_clock::now();
        long long max_t = 0;
        u64 sort_units = 0;
        // G2: as the probe; the step's transient is the serial pass's marks, which the team's replace.
        StepTeam pattern_crew;
        pattern_crew.threads = e.team_threads_;
        pattern_crew.hooks = e.team_hooks_;
        pattern_crew.room = room_after(EscalationStep::Pattern, smul(4, ulive));
        ShortPlan short_plan;
        const bool fits =
#if RPCG_BAND_ASSEMBLY
            band.q != 0 ? band_pattern(band, a, max_t, sort_units) :
#endif
            run_pattern(g, d, live_of_reduced, shape.live, a, max_t, sort_units, &pattern_crew, &short_plan, &e.constants_);
        e.pattern_report_ = pattern_crew.report;
        for (StepRecord& r : e.steps_)
            if (r.step == EscalationStep::Pattern) r.seconds += seconds_since(t0);
        if (!fits) return refuse(EscalationStep::Pattern, "limit");
        const u64 upper = uv(a.p[static_cast<std::size_t>(shape.live)]);
        sz.upper = static_cast<long long>(upper);
        sz.full = static_cast<long long>(sadd(smul(2, upper - ulive), ulive));
        if (static_cast<u64>(sz.full) > e.constants_.max_pattern) return refuse(EscalationStep::Pattern, "nnz");

        // Values: work E + sum t_j ceil(log2(t_j + 1)); the triangle's rows and values kept.
        if (req.fail_at == static_cast<int>(EscalationStep::Values)) return fail(EscalationStep::Values, "forced");
        un.values = sadd(uv(sz.pairs), sort_units);
#if RPCG_GROUNDED_BAND
        if (req.ground_band) {
            e.ground_units_ = sadd(smul(2, upper), ulive);
#if RPCG_KERNEL_RIDGE
            e.ground_units_ = sadd(e.ground_units_, smul(4, ulive));
#endif
            un.values = sadd(un.values, e.ground_units_);
        }
#endif
        const u64 values_transient = sadd(smul(8 + 4, ulive), smul(4, uv(max_t)));
        u64 values_kept = smul(12, upper);
        u64 values_peak = values_transient;
        if (g.cw != nullptr) values_peak = sadd(values_peak, smul(16, sadd(sadd(uv(sz.sum_d), uv(sz.sum_x)), ul)));
#if RPCG_KERNEL_RIDGE
        if (req.ground_band) {
            values_kept = sadd(values_kept, kernel_storage_bytes(ulive));
            values_peak = sadd(values_peak, kernel_stack_bytes(1));
        }
#endif
        if (!admit(EscalationStep::Values, values_kept, values_peak, un.values))
            return refuse(EscalationStep::Values, nullptr);
        // P1 (ENCOMENDA_P1_PORTAS_DO_FATOR.md): one gate, evaluated only once the admission above admitted the step,
        // on the cost still ahead of the factor at the prices of Constants (all zero: no gate), with the guard (as the
        // work's inequality): the values pass, the ordering and the symbolic step against the Jacobi units paid.
        // Refused, the build stops before the values and the ordering run: the step's record goes back to not run;
        // its units stay debited (the ledger as admitted).
        un.ahead = sadd(smul(e.constants_.price_assembly, un.values),
                        sadd(smul(e.constants_.price_order, uv(sz.full)),
                             smul(e.constants_.price_symbolic, sadd(uv(sz.full), smul(4, ulive)))));
        un.ahead_paid = un.paid;
        const bool priced = e.constants_.price_assembly != 0 || e.constants_.price_order != 0 ||
                            e.constants_.price_symbolic != 0;
        if (priced && e.guard_ && un.ahead > un.paid) {
            for (StepRecord& r : e.steps_)
                if (r.step == EscalationStep::Values) r.ran = false;
            return refuse(EscalationStep::Values, "price");
        }
        t0 = std::chrono::steady_clock::now();
        // G1: the admission above, its units and its decision are those of the serial pass. The
        // team's areas come out of what the budget leaves after the bytes this step admitted, plus
        // the step's own transient (the serial areas they replace).
        ValuesTeam crew;
        crew.threads = e.team_threads_;
        crew.hooks = e.team_hooks_;
        {
            std::size_t admitted = 0;
            for (const StepRecord& r : e.steps_)
                if (r.step == EscalationStep::Values) admitted = r.admitted;
            const u64 left = e.available_ > admitted ? static_cast<u64>(e.available_ - admitted) : 0;
            crew.room = sadd(left, values_transient);
        }
#if RPCG_BAND_ASSEMBLY
        std::vector<int> structural_order;
        if (band.q != 0) {
#if RPCG_GROUNDED_BAND
            if (req.ground_band) {
#if RPCG_KERNEL_RIDGE
                if (!f.kernel.prepare(g, band, e.constants_.delta)) return refuse(EscalationStep::Values, "kernel_gram");
#endif
                grounded_values(g, band, f.rho, a, crew);
                e.ground_firms_ = band.step;
            } else
#endif
                band_values(g, band, f.rho, e.constants_.delta, a, crew);
            e.band_report_.assembled = true;
            e.band_report_.values_team = crew.team;
            e.band_report_.values_workers = crew.workers;
            if (band.step != 0) {
                structural_order = std::move(band.firm_at);
                for (int j = g.offset[1]; j < g.m; ++j) structural_order.push_back(j);
                e.band_report_.structural_order = true;
            }
            band = BandPlan{};
            // These counters describe only the general assembly's values pass.
            crew = ValuesTeam{};
            crew.team = 0;
            crew.workers = 0;
        } else
#endif
        {
            bool skip_numeric = false;
#if !defined(XHDFE_JOINT_BAND_ASSEMBLY) && !defined(XHDFE_JOINT_TEAM_TEST_HOOKS)
            // Values and the price gate have already admitted the pass. The
            // probe is the only reservation released before Order. Keep all
            // allocations and recourse: a transient failure takes precedence.
            if (e.cpu_order_forecast_ && e.guard_ && req.fail_at == 0 && g.cw == nullptr &&
                !short_plan.ready && e.step_observer_ == nullptr && !e.keep_assembly_) {
                const auto memory = order_memory(ulive, uv(sz.full));
                const u64 remaining = probe_kept > retained ? 0 : retained - probe_kept;
                skip_numeric = step_bytes(remaining, memory.kept, memory.transient) > static_cast<u64>(e.available_);
            }
#endif
            run_values(g, d, live_of_reduced, f.rho, e.constants_.delta, max_t, a, &crew, &short_plan, skip_numeric);
            e.values_numeric_skipped_ = skip_numeric;
        }
        short_plan.clear();
        e.values_team_ = crew.team;
        e.values_workers_ = crew.workers;
        e.values_areas_ = crew.areas;
        e.values_units_ = crew.units;
        e.values_bytes_ = static_cast<std::size_t>(std::min<u64>(crew.bytes, std::numeric_limits<std::size_t>::max()));
        e.values_room_ = static_cast<std::size_t>(std::min<u64>(crew.room, std::numeric_limits<std::size_t>::max()));
        d.clear();
        release(probe_kept);
        for (StepRecord& r : e.steps_)
            if (r.step == EscalationStep::Values) r.seconds += seconds_since(t0);
        if (e.keep_assembly_) e.kept_ = a;

        // The guarded general ordering need not exceed the trial's allowance
        // for its work estimate. Keep the floor for small factors; a guard-off
        // request or given structural order takes the original path.
        const double order_work_limit = e.guard_
            ? std::max(4.0e6, 4.0 * e.constants_.lambda * static_cast<double>(un.paid)) : 0.0;
        // Order, symbolic, numeric and pivots (shared with the unit tests).
        un.order = static_cast<u64>(std::ceil(e.constants_.c_ord * static_cast<double>(sz.full)));
        un.symbolic = sadd(uv(sz.full), smul(4, ulive));
        const u64 triangle = sadd(smul(8, ulive + 1), smul(12, upper));
        const u64 ap_bytes = sadd(smul(4, ulive + 1), smul(12, upper));
        // Step 3b, item 5: the route, once nnz_L is known and before the factor is paid. The
        // construction with the factor F over lambda, the restart's application with the
        // verdict's operator pass (U_sol / kappa + U_it) and n restarted steps (3 U_it + U_sol /
        // kappa each) must fit in the Jacobi work paid, n at least 1; the ceiling is the largest n
        // <= min(8, max_iter - k_s) that fits. With the guard off (diagnostics) only the 8 and
        // max_iter - k_s bound it. The application's inequality of step 3 is gone.
        bool route_refused = false;
        auto units_of = [](long double v) -> u64 {
            if (!(v > 0.0L)) return 0;
            if (v >= static_cast<long double>(kU64Max)) return kU64Max;
            return static_cast<u64>(std::ceil(v));
        };
        long double route_base = 0.0L;
        auto admit_step = [&](EscalationStep step, u64 kept, u64 transient, u64 work, const Sizes& so_far) {
            if (step != EscalationStep::Numeric) return admit(step, kept, transient, work);
            sz.nnz_l = so_far.nnz_l;
            sz.flops = so_far.flops;
            sz.dense = so_far.dense;
            sz.dense_threshold = so_far.dense_threshold;
            if (sadd(uv(so_far.nnz_l), ulive) > e.constants_.max_factor) {
                e.reason_ = "fill";  // refused before the numeric reservation; the reason survives refuse()
                return false;
            }
            un.factor = work;
            un.solve = smul(uw, sadd(smul(4, uv(so_far.nnz_l)), smul(6, ulive)));
#if RPCG_KERNEL_RIDGE
            if (req.ground_band) un.solve = sadd(un.solve, kernel_solve_units(uw, ulive, uv(e.ground_firms_)));
#endif
            const long double it = static_cast<long double>(un.iteration);
            const long double sol = static_cast<long double>(un.solve) / static_cast<long double>(e.constants_.kappa);
            const long double step_units = 3.0L * it + sol;
            route_base = static_cast<long double>(sadd(un.construction, work)) /
                             static_cast<long double>(e.constants_.lambda) + sol + it;
            un.restart = units_of(sol + it);
            un.step = units_of(step_units);
            int n = std::min(e.constants_.step_ceiling, req.steps_left);
            if (e.guard_) {
                const long double room = static_cast<long double>(un.paid) - route_base;
                const long double fit = room >= step_units ? std::floor(room / step_units) : 0.0L;
                if (fit < (e.constants_.declared_steps ? 1.0L : static_cast<long double>(n))) n = static_cast<int>(fit);
            }
            const bool fits = n >= 1;
            if (fits) {
                e.ceiling_ = n;
                un.route = units_of(route_base + static_cast<long double>(n) * step_units);
            }
            // q_z of the verdict is admitted with the factor.
            u64 recurrence = static_cast<u64>(req.recurrence_bytes);
#if RPCG_KERNEL_RIDGE
            if (req.ground_band) recurrence = sadd(recurrence, kernel_stack_bytes(uw));
#endif
            const bool ok = admit(step, sadd(kept, recurrence), transient, work, &fits);
            if (!ok && std::strcmp(e.reason_, "route") == 0) route_refused = true;
            return ok;
        };
        auto release_step = [&](EscalationStep step) {
#if RPCG_BAND_ASSEMBLY
            // The input permutation used the original Order transient
            // reservation. Release it before the Symbolic admission.
            if (step == EscalationStep::Order) std::vector<int>().swap(structural_order);
#endif
            if (step == EscalationStep::Symbolic) {
                // The triangle lives on, permuted, in ap: freed here (factor_steps reads it no more).
                std::vector<long long>().swap(a.p);
                std::vector<int>().swap(a.i);
                std::vector<double>().swap(a.x);
                release(triangle);
            }
            if (step == EscalationStep::Numeric) release(ap_bytes);  // factor_steps freed ap
        };
        auto fits_step = [&](u64 kept, u64 transient) {  // the numeric step, with the verdict's q_z (admit_step)
            return sadd(sadd(retained, sadd(kept, static_cast<u64>(req.recurrence_bytes))), sadd(transient, kSlack)) <=
                   static_cast<u64>(e.available_);
        };
        const FactorResult result =
            factor_steps(a,
#if RPCG_BAND_ASSEMBLY
                         structural_order.empty() ? nullptr : &structural_order,
#else
                         nullptr,
#endif
                         *e.factor_, admit_step, release_step, fits_step, W, e.constants_, order_work_limit, &req, &e.steps_,
                         e.team_threads_, &e.team_hooks_, e.values_numeric_skipped_);
        sz.dense = result.sizes.dense;
        sz.dense_threshold = result.sizes.dense_threshold;
        sz.nnz_l = result.sizes.nnz_l;
        sz.flops = result.sizes.flops;
        sz.min_pivot = result.sizes.min_pivot;
        sz.max_pivot = result.sizes.max_pivot;
        if (!result.ok) {
            const char* why = result.why;
            if (std::strcmp(why, "admission") == 0) return refuse(result.step, route_refused ? "route" : nullptr);
            if (std::strcmp(why, "limit") == 0) return refuse(result.step, "limit");
            if (std::strcmp(why, "order_work") == 0) return refuse(result.step, why);
            return fail(result.step, why);
        }
        un.debited = units_of(route_base);  // the construction and the restart's application
        e.status_ = Status::Built;
        e.step_ = EscalationStep::None;
        e.reason_ = "none";
        return true;
    }
};

FactorEscalation::FactorEscalation(const Constants& constants) : constants_(constants) {
    // Every step's record exists before a build, so that recording one allocates nothing.
    const EscalationStep order[] = {EscalationStep::Probe,    EscalationStep::Pattern, EscalationStep::Values,
                                    EscalationStep::Order,    EscalationStep::Symbolic, EscalationStep::Numeric,
                                    EscalationStep::Pivot};
    steps_.reserve(sizeof(order) / sizeof(order[0]));
    for (const EscalationStep s : order) {
        StepRecord r;
        r.step = s;
        steps_.push_back(r);
    }
}

FactorEscalation::~FactorEscalation() = default;

bool FactorEscalation::build(const internal::Geometry& g, const EscalationRequest& request) noexcept {
#if RPCG_DIRECT_BAND
#if RPCG_GROUNDED_BAND
    if ((request.ground_band && request.direct == nullptr) ||
        (status_ == Status::Built && request.ground_band != (ground_firms_ > 0))) {
        if (request.direct) request.direct->reason = "ground_mode";
        return false;
    }
#endif
    if (request.direct == nullptr || status_ == Status::Built) return build_impl(g, request);
    auto& report = *request.direct;
    if (!request.guard || !allow_band_ || status_ != Status::None || explicit_joint_passes()) {
        report.reason = "scope_or_override";
        return false;
    }
    try {
        FactorEscalation provisional(constants_);
        provisional.allow_band(allow_band_);
        provisional.set_team(team_threads_, team_hooks_);
        provisional.keep_assembly(keep_assembly_);
        provisional.set_step_observer(step_observer_, step_context_);
        EscalationRequest trial = request;
        trial.memory_used += sizeof(provisional) + provisional.steps_.capacity() * sizeof(StepRecord);
        if (!provisional.build_impl(g, trial)) {
            report.reason = provisional.reason();
            report.refusal_step = static_cast<int>(provisional.step());
            report.transient = provisional.status() == Status::Failed &&
                (std::strcmp(report.reason, "memory") == 0 || std::strcmp(report.reason, "exception") == 0);
            return false;
        }
        *this = std::move(provisional);
#ifdef XHDFE_TIER_FUSED_GRAM
        if (request.ground_band && peak_admitted_ <= available_)
            report.gram_room = available_ - peak_admitted_;
#endif
        return true;
    } catch (const std::bad_alloc&) {
        report.reason = "memory";
        report.transient = true;
        return false;
    }
}

bool FactorEscalation::build_impl(const internal::Geometry& g, const EscalationRequest& request) noexcept {
#endif
    if (status_ == Status::Built) {
        // S1: a later group of the same fit reuses the factor. The construction was paid once; this group is
        // charged its own restart (the application with the verdict's operator pass) and its restarted steps,
        // against its own budget, with the ceiling and the ledger of steps started afresh. Round 02 (Astra): the
        // published ledger follows the group (its paid passes, guard, route and the restart's debit), and a reuse
        // is counted only when admitted.
#if RPCG_DIRECT_BAND
        if (request.direct != nullptr && (!request.guard || !band_report_.structural_order)) {
            request.direct->reason = "reuse_scope";
            return false;
        }
#endif
        debits_ = 0;
        const u64 uw = uv(request.lanes);
        const u64 iteration = smul(uw, sadd(smul(smul(2, uv(g.nb)), uv(g.C_op)), smul(10, uv(g.m))));
        u64 solve = smul(uw, sadd(smul(4, uv(sizes_.nnz_l)), smul(6, uv(sizes_.live))));
#if RPCG_KERNEL_RIDGE
        if (request.ground_band) solve = sadd(solve, kernel_solve_units(uw, uv(sizes_.live), uv(ground_firms_)));
#endif
        const long double it = static_cast<long double>(iteration);
        const long double sol = static_cast<long double>(solve) / static_cast<long double>(constants_.kappa);
        const long double step_units = 3.0L * it + sol;
        const long double base = sol + it;
        auto units_of = [](long double v) -> u64 {
            if (!(v > 0.0L)) return 0;
            if (v >= static_cast<long double>(kU64Max)) return kU64Max;
            return static_cast<u64>(std::ceil(v));
        };
        int n = std::min(constants_.step_ceiling, request.steps_left);
        if (request.guard) {
            const long double budget =
#if RPCG_DIRECT_BAND
                request.direct != nullptr ? static_cast<long double>(request.direct_budget) :
#endif
                static_cast<long double>(uv(request.paid_passes)) * it;
            const long double room = budget - base;
            const long double fit = room >= step_units ? std::floor(room / step_units) : 0.0L;
            if (fit < (constants_.declared_steps ? 1.0L : static_cast<long double>(n))) n = static_cast<int>(fit);
        }
        guard_ = request.guard;
        paid_passes_ = request.paid_passes;
        ceiling_ = std::max(0, n);
        if (ceiling_ < 1) {
            ++reuse_refusals_;
#if RPCG_DIRECT_BAND
            if (request.direct != nullptr) request.direct->reason = "reuse_budget";
#endif
            units_.route = 0;  // round 03 (Astra): no route admitted for this group (trace)
            return false;
        }
        ++reuses_;
        units_.iteration = iteration;
        units_.paid =
#if RPCG_DIRECT_BAND
            request.direct != nullptr ? request.direct_budget :
#endif
            smul(uv(request.paid_passes), iteration);
        units_.route = units_of(base + static_cast<long double>(n) * step_units);
        units_.debited = sadd(units_.debited, units_of(base));  // this group's restart
        return true;
    }
    if (status_ != Status::None) return false;
    ++builds_;
    guard_ = request.guard;
    paid_passes_ = request.paid_passes;
    ceiling_ = 0;
    debits_ = 0;
    m_ = g.m;
    available_ = request.memory_budget > request.memory_used ? request.memory_budget - request.memory_used : 0;
    try {
        BuildContext context{*this, g, request};
        return context.run();
    } catch (const std::bad_alloc&) {
        status_ = Status::Failed;
        reason_ = "memory";
        factor_.reset();
        return false;
    } catch (...) {
        status_ = Status::Failed;
        reason_ = "exception";
        factor_.reset();
        return false;
    }
}

void FactorEscalation::apply(const double* r, double* z, int W, const bool* lanes, const EscalationOperator&) noexcept {
    if (!factor_) {
        // Never reached in a fit (the recurrence applies only a built preconditioner): zeros on the
        // m x W of the last build, so that nothing is ever read from an unwritten z.
        if (z != nullptr && m_ > 0 && W > 0)
            std::fill(z, z + static_cast<std::size_t>(m_) * static_cast<std::size_t>(W), 0.0);
        return;
    }
    factor_->apply(r, z, W, lanes);
}

bool FactorEscalation::debit_step() noexcept {
    // Step 3b, item 5: before every restarted step; beyond the ceiling the escalation fails.
    if (status_ != Status::Built || debits_ >= ceiling_) return false;
    ++debits_;
    units_.debited = sadd(units_.debited, units_.step);
    return true;
}

void FactorEscalation::free_factor() noexcept { factor_.reset(); }

#if defined(XHDFE_JOINT_TEAM_TEST_HOOKS)
namespace test_hooks {
JointTeam& joint_team() noexcept {
    static JointTeam hooks;
    return hooks;
}
}  // namespace test_hooks
#endif

}  // namespace escalation
}  // namespace reduced_pcg
}  // namespace hdfe
