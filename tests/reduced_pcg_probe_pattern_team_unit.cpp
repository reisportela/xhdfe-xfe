// G2 (perf/g2-probe-pattern-20261206; Verifications/g2_probe_pattern_20261206/): the joint factor's probe and pattern
// passes on the fit's team (src/reduced_schur_escalation.cpp: probe_on_team, pattern_on_team), against a frozen copy
// of the serial passes of f8bef61b2 (below, verbatim) and against the engine's own serial path, on synthetic designs
// only. This build defines XHDFE_JOINT_TEAM_TEST_HOOKS (CMake), which gives its copy of the engine the two negative
// controls; no production build defines it.
//   1. vectors: u_idx, u_cnt, u_ptr, x_big, x_small, x_cnt, x_ptr, tr_ptr and tr_seg (whole vectors), sum_d, sum_x,
//      pairs, the column pointers a.p, max_t, sort_units and whether the triangle fits: the frozen reference, the
//      serial path and teams of 1, 2, 8, 16, 24 and 48, element by element; the counters of each pass against the
//      observer behind threads_used;
//   2. geometries: one, two and three effects in the reduced system; with and without multiplicities (merged
//      geometries); a star; a clique; inactive levels; one very wide segment; more parts than segments and levels;
//      panels with heavy rows (the years last, as pf_difficult_10m_3fe) and without (the years first, as liu_g1_50);
//   3. a team the runtime forms smaller than the request (max-active-levels 0 in this process; a thread limit of 3 in
//      a child process, the only place this test sets OMP_THREAD_LIMIT): the same vectors;
//   4. reservations that fail (an allocation of a worker's areas, or of the team's shared areas, throws
//      std::bad_alloc): fewer workers or the serial path, the same vectors, no aligned block left held;
//   5. a room short for the team's areas (one byte below and at what two workers need, and below the request):
//      fewer workers or the serial path, the same vectors;
//   6. inside an active parallel region: the serial path, the same vectors;
//   7. a larger machine (the deterministic chunk target at 200 processors): more parts, the same vectors;
//   8. decisions of build(): with and without the team, at budgets one byte below and at what the probe, the pattern
//      and the values steps admit, at the work boundaries of the three steps, at the pattern's nnz boundary, with
//      every forced failure (fail_at) and a design with no live level: the same status, step and reason, units,
//      sizes, admitted bytes and triangle;
//   9. negative controls: the probe's ranges placed in the opposite order of the parts, and the pattern's counts
//      taken in the opposite order in the prefix, must fail the comparison of 1 on every design where the team runs
//      with at least two units (probe) or with counts that the reversal changes (pattern);
//  10. XHDFE_REDUCED_PCG_JOINT_PROBE_PARALLEL=0 and XHDFE_REDUCED_PCG_JOINT_PATTERN_PARALLEL=0, read once per process
//      (a child process each): that pass in series at every team size, the other on the team, the same vectors.
//  11. package E (E1, 15dec2026): the probe's transpose on the team (transpose_on_team): its report at every design
//      and team (in series below two threads or without two segments; otherwise P = min(the rule's parts, du / m,
//      the room's) with the limit that set it, P >= 2 or the serial path), the room one byte below and at what two
//      and three intervals need, by an independent reckoning of the bytes (the slots of the machine's capacity, the
//      bounds, the counters: never read off the result), the same P and limit for teams of 2, 8, 16, 24 and 48 at
//      each of those rooms (volta 2), both sides of the method's limit across the designs (repeated levels,
//      multiplicities, unequal segments, inactive levels among them), the same vectors throughout; inside an active
//      region, in series with the limit "nested"; the negative control (the intervals' cursors in decreasing order)
//      detected on every design where a level crosses intervals and harmless elsewhere;
//      XHDFE_REDUCED_PCG_JOINT_TRANSPOSE_PARALLEL=0 (a child process): in series at every team.
// POSIX only (the children are spawned). Prints PROBE_PATTERN_TEAM_UNIT PASS <checks> checks, 0 failures.

#include "reduced_pcg_escalation_designs.hpp"
#include "reduced_schur_escalation.hpp"
#include "reduced_schur_pcg.hpp"
#include "hdfe/deterministic_parallel.hpp"
#include "hdfe/parallel_work_observer.hpp"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#if defined(_OPENMP)
#include <omp.h>
#endif

#if !defined(XHDFE_JOINT_TEAM_TEST_HOOKS)
#error "tests/reduced_pcg_probe_pattern_team_unit.cpp needs XHDFE_JOINT_TEAM_TEST_HOOKS (its negative controls)"
#endif

extern char** environ;

// ---------------------------------------------------------------------------------------------------------------
// The program's operator new, plain and aligned: while a target size is set, the allocations of exactly that size
// (plain or aligned, as set) are counted and the chosen one throws std::bad_alloc. Aligned blocks held are counted.
namespace {
std::atomic<long long> g_target{0};
std::atomic<bool> g_target_aligned{false};
std::atomic<long long> g_seen{0};
std::atomic<long long> g_fail_at{0};
std::atomic<long long> g_injected{0};
std::atomic<long long> g_held_aligned{0};

void count(std::size_t bytes, bool aligned) {
    const long long target = g_target.load();
    if (target > 0 && static_cast<long long>(bytes) == target && aligned == g_target_aligned.load()) {
        const long long k = ++g_seen;
        if (k == g_fail_at.load()) {
            ++g_injected;
            throw std::bad_alloc();
        }
    }
}

void* plain_block(std::size_t bytes) {
    void* p = std::malloc(bytes != 0 ? bytes : 1);
    if (p == nullptr) throw std::bad_alloc();
    return p;
}

void* aligned_block(std::size_t bytes, std::size_t alignment) {
    void* p = nullptr;
    if (posix_memalign(&p, std::max(alignment, sizeof(void*)), bytes != 0 ? bytes : 1) != 0 || p == nullptr)
        throw std::bad_alloc();
    ++g_held_aligned;
    return p;
}

void free_aligned(void* p) noexcept {
    if (p == nullptr) return;
    --g_held_aligned;
    std::free(p);
}
}  // namespace

void* operator new(std::size_t bytes) {
    count(bytes, false);
    return plain_block(bytes);
}
void* operator new[](std::size_t bytes) {
    count(bytes, false);
    return plain_block(bytes);
}
void* operator new(std::size_t bytes, const std::nothrow_t&) noexcept { return std::malloc(bytes != 0 ? bytes : 1); }
void* operator new[](std::size_t bytes, const std::nothrow_t&) noexcept { return std::malloc(bytes != 0 ? bytes : 1); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept { std::free(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept { std::free(p); }
void* operator new(std::size_t bytes, std::align_val_t a) {
    count(bytes, true);
    return aligned_block(bytes, static_cast<std::size_t>(a));
}
void* operator new[](std::size_t bytes, std::align_val_t a) {
    count(bytes, true);
    return aligned_block(bytes, static_cast<std::size_t>(a));
}
void* operator new(std::size_t bytes, std::align_val_t a, const std::nothrow_t&) noexcept {
    try {
        return aligned_block(bytes, static_cast<std::size_t>(a));
    } catch (...) {
        return nullptr;
    }
}
void* operator new[](std::size_t bytes, std::align_val_t a, const std::nothrow_t&) noexcept {
    try {
        return aligned_block(bytes, static_cast<std::size_t>(a));
    } catch (...) {
        return nullptr;
    }
}
void operator delete(void* p, std::align_val_t) noexcept { free_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { free_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { free_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { free_aligned(p); }
void operator delete(void* p, std::align_val_t, const std::nothrow_t&) noexcept { free_aligned(p); }
void operator delete[](void* p, std::align_val_t, const std::nothrow_t&) noexcept { free_aligned(p); }

namespace rp = hdfe::reduced_pcg;
namespace re = hdfe::reduced_pcg::escalation;

// ---------------------------------------------------------------------------------------------------------------
// The frozen reference: src/reduced_schur_escalation.cpp of f8bef61b26de745ef31881958bdfb9a57488d521, lines 51-63
// (the saturating arithmetic), 92-131 (ProbeData, Shape, shape_of), 133-152 (live_maps) and 154-266 (run_probe,
// run_pattern), verbatim.
namespace frozen {
using u64 = std::uint64_t;
using i64 = std::int64_t;
constexpr u64 kU64Max = std::numeric_limits<u64>::max();
namespace internal = hdfe::reduced_pcg::internal;
using hdfe::reduced_pcg::escalation::Sizes;
using hdfe::reduced_pcg::escalation::UpperCsc;

// @@FROZEN_BEGIN@@
u64 sadd(u64 a, u64 b) noexcept { return a > kU64Max - b ? kU64Max : a + b; }
u64 smul(u64 a, u64 b) noexcept { return (a != 0 && b > kU64Max / a) ? kU64Max : a * b; }
u64 uv(long long v) noexcept { return v > 0 ? static_cast<u64>(v) : 0; }

// ceil(log2(v + 1)): the smallest b with 2^b >= v + 1.
u64 log2_ceil_plus1(u64 v) noexcept {
    if (v == kU64Max) return 64;
    const u64 target = v + 1;
    u64 b = 0;
    while (b < 63 && (u64{1} << b) < target) ++b;
    if ((u64{1} << b) < target) ++b;
    return b;
}

struct ProbeData {
    std::vector<int> u_idx, u_cnt;
    std::vector<i64> u_ptr;
    std::vector<int> x_big, x_small, x_cnt;
    std::vector<i64> x_ptr;
    std::vector<i64> tr_ptr;
    std::vector<int> tr_seg;
    void clear() {
        std::vector<int>().swap(u_idx);
        std::vector<int>().swap(u_cnt);
        std::vector<i64>().swap(u_ptr);
        std::vector<int>().swap(x_big);
        std::vector<int>().swap(x_small);
        std::vector<int>().swap(x_cnt);
        std::vector<i64>().swap(x_ptr);
        std::vector<i64>().swap(tr_ptr);
        std::vector<int>().swap(tr_seg);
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

void run_probe(const internal::Geometry& g, const Shape& shape, ProbeData& d, Sizes& sizes) {
    const int nb = g.nb;
    const int L_op = g.L_op;
    d.u_idx.resize(static_cast<std::size_t>(shape.dmax));
    d.u_cnt.resize(static_cast<std::size_t>(shape.dmax));
    d.u_ptr.assign(static_cast<std::size_t>(L_op) + 1U, 0);
    d.x_big.resize(static_cast<std::size_t>(shape.xmax));
    d.x_small.resize(static_cast<std::size_t>(shape.xmax));
    d.x_cnt.resize(static_cast<std::size_t>(shape.xmax));
    d.x_ptr.assign(static_cast<std::size_t>(L_op) + 1U, 0);
    std::vector<std::pair<int, int>> items;
    items.reserve(static_cast<std::size_t>(shape.widest * nb));
    struct Cross {
        int big, small, cnt;
    };
    std::vector<Cross> cross;
    cross.reserve(static_cast<std::size_t>(shape.widest * shape.xper));
    i64 du = 0, dx = 0, pairs = 0;
    for (int t = 0; t < L_op; ++t) {
        const int l = g.op_seg[static_cast<std::size_t>(t)];
        const int c0 = g.cell_ptr[l], c1 = g.cell_ptr[l + 1];
        items.clear();
        for (int j = 0; j < nb; ++j) {
            const int off = g.offset[static_cast<std::size_t>(j)];
            const int* code = g.cc[static_cast<std::size_t>(j)];
            for (int c = c0; c < c1; ++c) items.emplace_back(off + code[c], g.mult != nullptr ? g.mult[c] : 1);
        }
        std::sort(items.begin(), items.end(),
                  [](const std::pair<int, int>& a, const std::pair<int, int>& b) { return a.first < b.first; });
        const i64 d0 = du;
        for (std::size_t a = 0; a < items.size();) {
            const int idx = items[a].first;
            i64 cnt = 0;
            while (a < items.size() && items[a].first == idx) cnt += items[a++].second;
            d.u_idx[static_cast<std::size_t>(du)] = idx;
            d.u_cnt[static_cast<std::size_t>(du)] = static_cast<int>(cnt);  // at most n_l < 2^31
            ++du;
        }
        const i64 dl = du - d0;
        pairs += dl * (dl - 1) / 2;
        d.u_ptr[static_cast<std::size_t>(t) + 1U] = du;
        if (nb >= 2) {
            cross.clear();
            for (int j2 = 1; j2 < nb; ++j2) {
                const int off2 = g.offset[static_cast<std::size_t>(j2)];
                const int* code2 = g.cc[static_cast<std::size_t>(j2)];
                for (int j1 = 0; j1 < j2; ++j1) {
                    const int off1 = g.offset[static_cast<std::size_t>(j1)];
                    const int* code1 = g.cc[static_cast<std::size_t>(j1)];
                    for (int c = c0; c < c1; ++c)
                        cross.push_back(Cross{off2 + code2[c], off1 + code1[c], g.mult != nullptr ? g.mult[c] : 1});
                }
            }
            std::sort(cross.begin(), cross.end(), [](const Cross& a, const Cross& b) {
                return a.big != b.big ? a.big < b.big : a.small < b.small;
            });
            for (std::size_t a = 0; a < cross.size();) {
                const int big = cross[a].big, small = cross[a].small;
                i64 cnt = 0;
                while (a < cross.size() && cross[a].big == big && cross[a].small == small) cnt += cross[a++].cnt;
                d.x_big[static_cast<std::size_t>(dx)] = big;
                d.x_small[static_cast<std::size_t>(dx)] = small;
                d.x_cnt[static_cast<std::size_t>(dx)] = static_cast<int>(cnt);
                ++dx;
            }
        }
        d.x_ptr[static_cast<std::size_t>(t) + 1U] = dx;
    }
    sizes.sum_d = du;
    sizes.sum_x = dx;
    sizes.pairs = pairs + dx;
    // The transpose level -> operator segments, increasing.
    d.tr_ptr.assign(static_cast<std::size_t>(g.m) + 1U, 0);
    for (i64 pos = 0; pos < du; ++pos) ++d.tr_ptr[static_cast<std::size_t>(d.u_idx[static_cast<std::size_t>(pos)]) + 1U];
    for (int i = 0; i < g.m; ++i) d.tr_ptr[static_cast<std::size_t>(i) + 1U] += d.tr_ptr[static_cast<std::size_t>(i)];
    d.tr_seg.resize(static_cast<std::size_t>(du));
    std::vector<i64> cursor(d.tr_ptr.begin(), d.tr_ptr.end() - 1);
    for (int t = 0; t < L_op; ++t)
        for (i64 pos = d.u_ptr[static_cast<std::size_t>(t)]; pos < d.u_ptr[static_cast<std::size_t>(t) + 1U]; ++pos)
            d.tr_seg[static_cast<std::size_t>(cursor[static_cast<std::size_t>(d.u_idx[static_cast<std::size_t>(pos)])]++)] = t;
}

// Pattern pass (note, section 1, step 1): by rows j of the reduced matrix, the distinct live
// k < j sharing an operator segment; column j of the upper triangle holds them and j.
// Returns false when the triangle would not fit Eigen's int indices.
bool run_pattern(const internal::Geometry& g, const ProbeData& d, const std::vector<int>& live, int mlive,
                 UpperCsc& a, long long& max_t, u64& sort_units) {
    a.n = mlive;
    a.p.assign(static_cast<std::size_t>(mlive) + 1U, 0);
    std::vector<int> mark(static_cast<std::size_t>(mlive), -1);
    max_t = 0;
    sort_units = 0;
    for (int j = 0; j < g.m; ++j) {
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
        a.p[static_cast<std::size_t>(lj) + 1U] = a.p[static_cast<std::size_t>(lj)] + t + 1;
        max_t = std::max(max_t, t);
        sort_units = sadd(sort_units, smul(uv(t), log2_ceil_plus1(uv(t))));
    }
    return a.p[static_cast<std::size_t>(mlive)] <= static_cast<long long>(INT_MAX);
}
// @@FROZEN_END@@
}  // namespace frozen

namespace {

using escalation_designs::Design;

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

const int kTeams[] = {1, 2, 8, 16, 24, 48};
constexpr std::uint64_t kUnlimited = std::numeric_limits<std::uint64_t>::max();

// ---------------------------------------------------------------------------------------------------------------
// Designs: those of the P2a tests and of the G1's test, and the shapes the order names.

// Workers with rows in every one of `firms` firms: every segment holds all the firms (a clique), each of them wide.
Design clique(int workers, int firms) {
    Design d;
    d.name = "clique";
    d.codes.assign(2, {});
    for (int w = 0; w < workers; ++w)
        for (int f = 0; f < firms; ++f) {
            d.codes[0].push_back(w);
            d.codes[1].push_back((f + w) % firms);
        }
    d.levels = {workers, firms};
    return escalation_designs::finish(d);
}

// A worker-firm-year panel of short spells and one worker with `wide` rows over many firms and all years: one
// segment far wider than a part's share of the cells.
Design wide_segment(unsigned seed, int workers, int firms, int wide) {
    Design d;
    d.name = "wide_segment";
    d.codes.assign(3, {});
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<int> fd(0, firms - 1), rd(2, 5), yd(0, 9);
    for (int k = 0; k < wide; ++k) {
        d.codes[0].push_back(0);
        d.codes[1].push_back(fd(rng));
        d.codes[2].push_back(yd(rng));
    }
    for (int w = 1; w < workers; ++w) {
        const int rows = rd(rng), home = fd(rng), start = yd(rng) % 6;
        for (int k = 0; k < rows; ++k) {
            d.codes[0].push_back(w);
            d.codes[1].push_back(k == rows - 1 ? fd(rng) : home);
            d.codes[2].push_back(start + k);
        }
    }
    d.levels = {workers, firms, 10};
    d.force_merge = 0;
    return escalation_designs::finish(d);
}

// A worker-firm-year panel (as the G1's test): workers with 4 to 8 rows in consecutive years out of 12 and a home
// firm, left with probability `mobility`; with `repeat`, every third row twice (multiplicities, merged geometry).
Design medium_panel(unsigned seed, int workers, int firms, double mobility, bool repeat) {
    Design d;
    d.name = repeat ? "medium_merged" : "medium_unmerged";
    d.codes.assign(3, {});
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<int> rd(4, 8), fd(0, firms - 1), sd(0, 4);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    for (int w = 0; w < workers; ++w) {
        const int rows = rd(rng), home = fd(rng), start = sd(rng);
        for (int k = 0; k < rows; ++k) {
            const int f = u(rng) < mobility ? fd(rng) : home;
            const int copies = repeat && k % 3 == 0 ? 2 : 1;
            for (int c = 0; c < copies; ++c) {
                d.codes[0].push_back(w);
                d.codes[1].push_back(f);
                d.codes[2].push_back(start + k);
            }
        }
    }
    d.levels = {workers, firms, 12};
    d.force_merge = repeat ? 1 : 0;
    return escalation_designs::finish(d);
}

// Individuals with one row per year (10 years) at a random firm. years_first: the years before the firms in the
// reduced order (liu_g1_50); otherwise after them (pf_difficult_10m_3fe): ten rows present in nearly every segment
// come last, the pattern's heavy rows.
Design yearly(unsigned seed, int individuals, int firms, bool years_first) {
    Design d;
    d.name = years_first ? "liu_like" : "pf_like";
    d.codes.assign(3, {});
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<int> fd(0, firms - 1);
    for (int w = 0; w < individuals; ++w)
        for (int t = 0; t < 10; ++t) {
            d.codes[0].push_back(w);
            d.codes[1].push_back(years_first ? t : fd(rng));
            d.codes[2].push_back(years_first ? fd(rng) : t);
        }
    d.levels = years_first ? std::vector<int>{individuals, 10, firms} : std::vector<int>{individuals, firms, 10};
    d.force_merge = 0;
    return escalation_designs::finish(d);
}

// Every firm keeps its own workers (a structurally null level once the worker effect is eliminated) but `live_firms`
// in the middle of the range, which share movers (as the G1's test).
Design stayers(unsigned seed, int firms, int live_firms, int per_firm) {
    Design d;
    d.name = "stayers";
    d.codes.assign(2, {});
    std::mt19937_64 rng(seed);
    int w = 0;
    for (int f = 0; f < firms; ++f)
        for (int s = 0; s < per_firm; ++s, ++w)
            for (int r = 0; r < 3; ++r) {
                d.codes[0].push_back(w);
                d.codes[1].push_back(f);
            }
    const int first = firms / 2;
    for (int k = 0; k + 1 < live_firms; ++k) escalation_designs::edge(d, w, first + k, first + k + 1);
    std::uniform_int_distribution<int> pick(0, live_firms - 1);
    for (int k = 0; k < 4 * live_firms; ++k) {
        const int a = pick(rng), b = pick(rng);
        if (a != b) escalation_designs::edge(d, w, first + a, first + b);
    }
    d.levels = {w, firms};
    return escalation_designs::finish(d);
}

// No live level: every firm keeps its own workers.
Design all_null(int firms, int per_firm) {
    Design d;
    d.name = "all_null";
    d.codes.assign(2, {});
    int w = 0;
    for (int f = 0; f < firms; ++f)
        for (int s = 0; s < per_firm; ++s, ++w)
            for (int r = 0; r < 2; ++r) {
                d.codes[0].push_back(w);
                d.codes[1].push_back(f);
            }
    d.levels = {w, firms};
    return escalation_designs::finish(d);
}

Design merged(Design d, const char* name) {
    d.name = name;
    d.force_merge = 1;
    return d;
}

std::vector<Design> all_designs() {
    using namespace escalation_designs;
    std::vector<Design> out = {star(40),
                               chain(3),
                               chain(200),
                               k4_chain(30),
                               subdivided_kn(12),
                               multiway(7U, 300),
                               merged(multiway(8U, 300), "multiway_merged"),
                               nested(11U, 400),
                               disconnected(),
                               null_levels(5U),
                               panel(3U, 600, 40, 0.3, 0),
                               panel(4U, 600, 40, 0.3, 1),
                               clique(60, 24),
                               wide_segment(20261206U, 3000, 400, 20000),
                               stayers(20261208U, 3000, 6, 2),
                               medium_panel(20261205U, 40000, 8000, 0.3, false),
                               medium_panel(20261206U, 40000, 8000, 0.3, true),
                               yearly(20261207U, 20000, 2000, true),
                               yearly(20261209U, 20000, 2000, false),
                               all_null(40, 3)};
    return out;
}

// ---------------------------------------------------------------------------------------------------------------
// Geometry, as the G1's test and bit gate.

struct Geo {
    std::vector<const int*> codes;
    std::vector<double> one, out;
    const double* in = nullptr;
    double* res = nullptr;
    rp::Problem p;
    rp::Config cfg;
    rp::internal::Geometry g;
    bool ok = false;
};

std::unique_ptr<Geo> geometry(const Design& d) {
    std::unique_ptr<Geo> s(new Geo);
    const int k = static_cast<int>(d.codes.size());
    s->codes.resize(static_cast<std::size_t>(k));
    for (int b = 0; b < k; ++b) s->codes[static_cast<std::size_t>(b)] = d.codes[static_cast<std::size_t>(b)].data();
    s->one.assign(static_cast<std::size_t>(d.n), 1.0);
    s->out.assign(static_cast<std::size_t>(d.n), 0.0);
    s->in = s->one.data();
    s->res = s->out.data();
    s->p.n = d.n;
    s->p.k = k;
    s->p.codes = s->codes.data();
    s->p.levels = d.levels.data();
    s->p.eliminated = d.eliminated;
    s->p.cols = 1;
    s->p.columns = &s->in;
    s->p.residuals = &s->res;
    s->cfg.threads = 1;
    s->cfg.blocks = 48;
    s->cfg.force_merge = d.force_merge;
    const rp::internal::Team team1(1, s->cfg.hooks, 8 * 48);
    std::size_t bytes = 0;
    s->ok = rp::internal::build_geometry(s->p, s->cfg, team1, 2, s->g, &bytes) == rp::Decline::None;
    return s;
}

// ---------------------------------------------------------------------------------------------------------------
// The frozen reference and the comparison of every output.

struct Reference {
    frozen::ProbeData d;
    re::Sizes sizes;
    re::UpperCsc a;
    long long max_t = 0;
    std::uint64_t sort_units = 0;
    bool fits = false;
    long long widest = 0, xper = 0;
};

Reference reference(const rp::internal::Geometry& g) {
    Reference r;
    const frozen::Shape shape = frozen::shape_of(g);
    std::vector<int> live, reduced;
    std::vector<double> rho;
    frozen::live_maps(g, live, reduced, rho);
    frozen::run_probe(g, shape, r.d, r.sizes);
    r.fits = frozen::run_pattern(g, r.d, live, shape.live, r.a, r.max_t, r.sort_units);
    r.widest = shape.widest;
    r.xper = shape.xper;
    return r;
}

// The first output that differs ("" when none).
std::string differs(const Reference& f, const re::ProbePattern& r) {
    if (f.d.u_idx != r.u_idx) return "u_idx";
    if (f.d.u_cnt != r.u_cnt) return "u_cnt";
    if (f.d.u_ptr != r.u_ptr) return "u_ptr";
    if (f.d.x_big != r.x_big) return "x_big";
    if (f.d.x_small != r.x_small) return "x_small";
    if (f.d.x_cnt != r.x_cnt) return "x_cnt";
    if (f.d.x_ptr != r.x_ptr) return "x_ptr";
    if (f.d.tr_ptr != r.tr_ptr) return "tr_ptr";
    if (f.d.tr_seg != r.tr_seg) return "tr_seg";
    if (f.sizes.sum_d != r.sizes.sum_d) return "sum_d";
    if (f.sizes.sum_x != r.sizes.sum_x) return "sum_x";
    if (f.sizes.pairs != r.sizes.pairs) return "pairs";
    if (f.a.p != r.p) return "p";
    if (f.max_t != r.max_t) return "max_t";
    if (f.sort_units != r.sort_units) return "sort_units";
    if (f.fits != r.fits) return "fits";
    return "";
}

void ob_begin(void* c, int team) { static_cast<hdfe::detail::ParallelWorkObserver*>(c)->begin_region(team); }
void ob_observe(void* c) { static_cast<hdfe::detail::ParallelWorkObserver*>(c)->observe_work(); }
void ob_end(void* c) { static_cast<hdfe::detail::ParallelWorkObserver*>(c)->end_region(); }

struct Run {
    re::ProbePattern r;
    int observer_team = 0, observer_workers = 0;
    long long held_after = 0;
};

// threads: the request (1: in series); observe: hooks with an observer.
Run run(const rp::internal::Geometry& g, int threads, bool observe = true, std::uint64_t probe_room = kUnlimited,
        std::uint64_t pattern_room = kUnlimited) {
    Run out;
    const long long held = g_held_aligned.load();
    {
        hdfe::detail::ParallelWorkObserver observer;
        rp::Hooks hooks;
        if (observe) {
            hooks.context = &observer;
            hooks.begin = ob_begin;
            hooks.observe = ob_observe;
            hooks.end = ob_end;
        }
        out.r = re::probe_and_pattern(g, threads, hooks, probe_room, pattern_room);
        out.observer_team = observer.max_team_size();
        out.observer_workers = observer.active_workers();
    }
    out.held_after = g_held_aligned.load() - held;
    return out;
}

int thread_limit() {
#if defined(_OPENMP)
    return omp_get_thread_limit();
#else
    return 1;
#endif
}

int active_levels() {
#if defined(_OPENMP)
    return omp_get_max_active_levels();
#else
    return 0;
#endif
}

// The team a pass's region forms: none below two areas (the serial path); one thread when a single unit is handed
// out or no level may be active; otherwise the areas, up to the thread limit (as the G1's test).
int expected_team(int areas, int units) {
    if (areas < 2) return 1;
    if (units < 2 || active_levels() < 1) return 1;
    return std::min(areas, thread_limit());
}

struct Case {
    Design d;
    std::unique_ptr<Geo> s;
    Reference ref;
    int parts_probe = 0, parts_pattern = 0;
};

int step_parts(long long count) {
    return static_cast<int>(std::min<long long>(count, 8LL * hdfe::detail::deterministic_chunk_target()));
}

std::vector<Case> prepare() {
    std::vector<Case> cases;
    for (Design& d : all_designs()) {
        Case c;
        c.d = std::move(d);
        cases.push_back(std::move(c));
    }
    for (Case& c : cases) {
        c.s = geometry(c.d);
        CHECK(c.s->ok, "%s: the geometry was declined", c.d.name.c_str());
        if (!c.s->ok) continue;
        c.ref = reference(c.s->g);
        c.parts_probe = step_parts(c.s->g.L_op);
        c.parts_pattern = step_parts(c.s->g.m);
        std::printf("DESIGN %-16s rows=%d nb=%d m=%d live=%d L_op=%d C_op=%lld widest=%lld merged=%d sum_d=%lld "
                    "sum_x=%lld pairs=%lld upper=%lld max_t=%lld\n",
                    c.d.name.c_str(), c.d.n, c.s->g.nb, c.s->g.m, static_cast<int>(c.ref.a.n), c.s->g.L_op,
                    c.s->g.C_op, c.ref.widest, c.s->g.merged ? 1 : 0, c.ref.sizes.sum_d, c.ref.sizes.sum_x,
                    c.ref.sizes.pairs, c.ref.a.p.empty() ? 0LL : c.ref.a.p.back(), c.ref.max_t);
    }
    std::fflush(stdout);
    return cases;
}

void check_same(const Case& c, const Run& b, const char* what, int t) {
    const std::string field = differs(c.ref, b.r);
    CHECK(field.empty(), "%s %s t=%d: %s differs from the frozen reference", c.d.name.c_str(), what, t, field.c_str());
    CHECK(b.held_after == 0, "%s %s t=%d: %lld aligned blocks left held", c.d.name.c_str(), what, t, b.held_after);
}

// A pass in series: the counters of the serial path.
void check_serial_pass(const Case& c, const re::TeamReport& p, const char* pass, const char* what, int t) {
    CHECK(p.team == 1 && p.workers == 1 && p.areas == 0 && p.units == 0 && p.bytes == 0 && p.weight == 0,
          "%s %s %s t=%d: serial counters team=%d workers=%d areas=%d units=%d bytes=%zu", c.d.name.c_str(), what, pass,
          t, p.team, p.workers, p.areas, p.units, p.bytes);
}

// A pass on the team with `areas` reserved and at most `parts` parts.
void check_team_pass(const Case& c, const re::TeamReport& p, const char* pass, const char* what, int t, int areas,
                     int parts) {
    CHECK(p.areas == areas, "%s %s %s t=%d: areas %d, expected %d", c.d.name.c_str(), what, pass, t, p.areas, areas);
    CHECK(p.units >= 1 && p.units <= parts, "%s %s %s t=%d: units %d for %d parts", c.d.name.c_str(), what, pass, t,
          p.units, parts);
    CHECK(p.team == expected_team(areas, p.units), "%s %s %s t=%d: team %d, expected %d", c.d.name.c_str(), what, pass,
          t, p.team, expected_team(areas, p.units));
    CHECK(p.workers >= 1 && p.workers <= std::min(p.team, p.units), "%s %s %s t=%d: workers %d for team %d, %d units",
          c.d.name.c_str(), what, pass, t, p.workers, p.team, p.units);
    CHECK(p.bytes > 0 && p.bytes <= p.room, "%s %s %s t=%d: bytes %zu, room %zu", c.d.name.c_str(), what, pass, t,
          p.bytes, p.room);
    CHECK(p.heaviest >= 1 && p.heaviest <= p.weight, "%s %s %s t=%d: heaviest %lld, weight %lld", c.d.name.c_str(),
          what, pass, t, p.heaviest, p.weight);
}

// The probe's team may run when there are at least two operator segments; the pattern's, two levels and two live.
bool probe_eligible(const Case& c) { return c.s->g.L_op >= 2; }
bool pattern_eligible(const Case& c) { return c.s->g.m >= 2 && c.ref.a.n >= 2; }

// The observer sees every region: its team is the largest of the passes', and so are its workers while the
// transpose runs in series. Package E (volta 2): the transpose's counters are the workers with useful units (an
// interval with entries, a block of levels), a lower bound of those the observer counts in its regions.
void check_observer(const Case& c, const Run& b, const char* what, int t) {
    const rp::TransposeReport& tr = b.r.transpose;
    const int team = std::max({b.r.probe.team, b.r.pattern.team, tr.team});
    const int workers = std::max(b.r.probe.workers, b.r.pattern.workers);
    if (tr.parts == 0) {
        CHECK(b.observer_team == team && b.observer_workers == workers, "%s %s t=%d: observer %d/%d, counters %d/%d",
              c.d.name.c_str(), what, t, b.observer_team, b.observer_workers, team, workers);
    } else {
        const int lower = std::max({workers, tr.interval_workers, tr.block_workers});
        CHECK(b.observer_team == team && b.observer_workers >= lower && b.observer_workers <= b.observer_team,
              "%s %s t=%d: observer %d/%d, counters team %d, workers at least %d", c.d.name.c_str(), what, t,
              b.observer_team, b.observer_workers, team, lower);
    }
}

void line(const char* section, const Case& c, int t, const Run& b) {
    const re::TeamReport& p = b.r.probe;
    const re::TeamReport& q = b.r.pattern;
    std::printf("%s %-16s t=%-2d probe=%d/%d/%d/%d pattern=%d/%d/%d/%d observer=%d/%d same=%d\n", section,
                c.d.name.c_str(), t, p.team, p.workers, p.areas, p.units, q.team, q.workers, q.areas, q.units,
                b.observer_team, b.observer_workers, differs(c.ref, b.r).empty() ? 1 : 0);
}

// ---------------------------------------------------------------------------------------------------------------

// 1 and 2: every design, the serial path and every team.
void section_vectors(const std::vector<Case>& cases, bool probe_on, bool pattern_on, const char* tag) {
    for (const Case& c : cases) {
        if (!c.s->ok) continue;
        for (const int t : kTeams) {
            const Run b = run(c.s->g, t);
            check_same(c, b, tag, t);
            if (t < 2 || !probe_on || !probe_eligible(c))
                check_serial_pass(c, b.r.probe, "probe", tag, t);
            else
                check_team_pass(c, b.r.probe, "probe", tag, t, t, c.parts_probe);
            if (t < 2 || !pattern_on || !pattern_eligible(c))
                check_serial_pass(c, b.r.pattern, "pattern", tag, t);
            else
                check_team_pass(c, b.r.pattern, "pattern", tag, t, t, c.parts_pattern);
            check_observer(c, b, tag, t);
            line(tag, c, t, b);
        }
    }
}

// 3: max-active-levels 0, every region of one thread.
void section_reduced(const std::vector<Case>& cases) {
#if defined(_OPENMP)
    const int previous = omp_get_max_active_levels();
    omp_set_max_active_levels(0);
    for (const Case& c : cases) {
        if (!c.s->ok) continue;
        for (const int t : {8, 48}) {
            const Run b = run(c.s->g, t);
            check_same(c, b, "levels0", t);
            if (probe_eligible(c)) {
                check_team_pass(c, b.r.probe, "probe", "levels0", t, t, c.parts_probe);
                CHECK(b.r.probe.team == 1 && b.r.probe.workers == 1, "%s levels0 t=%d: probe team %d",
                      c.d.name.c_str(), t, b.r.probe.team);
            }
            if (pattern_eligible(c)) {
                check_team_pass(c, b.r.pattern, "pattern", "levels0", t, t, c.parts_pattern);
                CHECK(b.r.pattern.team == 1 && b.r.pattern.workers == 1, "%s levels0 t=%d: pattern team %d",
                      c.d.name.c_str(), t, b.r.pattern.team);
            }
            CHECK(b.observer_team == 1, "%s levels0 t=%d: observer team %d", c.d.name.c_str(), t, b.observer_team);
            line("REDUCED", c, t, b);
        }
    }
    omp_set_max_active_levels(previous);
#else
    (void)cases;
    std::printf("NOT_RUN reduced team: no OpenMP\n");
#endif
}

// 4: an allocation of the team's areas fails. The probe's per worker (the kernel's items, then its cross pairs: plain
// allocations of their exact sizes), the probe's shared slots, the pattern's marks per worker (aligned allocations).
void section_injection(const std::vector<Case>& cases) {
    const int t = 8;
    for (const Case& c : cases) {
        if (!c.s->ok) continue;
        if (c.d.name != "medium_unmerged" && c.d.name != "liu_like" && c.d.name != "null_levels" &&
            c.d.name != "multiway_merged")
            continue;
        const long long nb = c.s->g.nb;
        struct Target {
            const char* what;
            long long bytes;
            bool aligned;
            bool probe;   // the pass whose areas the target hits
            bool shared;  // a shared allocation: any failure leaves the pass in series
        };
        std::vector<Target> targets = {
            {"probe_items", (c.ref.widest * nb + 16) * static_cast<long long>(sizeof(std::pair<int, int>)), false, true,
             false},
            {"pattern_marks", (static_cast<long long>(c.ref.a.n) + 32) * static_cast<long long>(sizeof(int)), true,
             false, false}};
        if (c.ref.xper > 0)
            targets.push_back({"probe_cross", (c.ref.widest * c.ref.xper + 11) * 12, false, true, false});
        for (const Target& target : targets) {
            // How many allocations of that size the passes make with no failure: one per worker.
            g_seen = 0;
            g_fail_at = 0;
            g_target_aligned = target.aligned;
            g_target = target.bytes;
            const Run clean = run(c.s->g, t, false);
            g_target = 0;
            const long long seen = g_seen.load();
            CHECK(seen == t, "%s inject %s: %lld allocations of %lld bytes, expected %d", c.d.name.c_str(), target.what,
                  seen, target.bytes, t);
            check_same(c, clean, "inject_clean", t);
            if (seen != t) continue;
            for (long long at = 1; at <= t + 1; ++at) {
                g_seen = 0;
                g_fail_at = at;
                g_target_aligned = target.aligned;
                const long long injected = g_injected.load();
                g_target = target.bytes;
                const Run b = run(c.s->g, t, false);
                g_target = 0;
                g_fail_at = 0;
                const bool fired = at <= t;
                check_same(c, b, "inject", t);
                CHECK(g_injected.load() - injected == (fired ? 1 : 0), "%s inject %s at %lld: %lld failures thrown",
                      c.d.name.c_str(), target.what, at, g_injected.load() - injected);
                const re::TeamReport& p = target.probe ? b.r.probe : b.r.pattern;
                const int areas = fired ? static_cast<int>(at - 1) : t;
                if (areas < 2)
                    check_serial_pass(c, p, target.probe ? "probe" : "pattern", "inject", t);
                else
                    check_team_pass(c, p, target.probe ? "probe" : "pattern", "inject", t, areas,
                                    target.probe ? c.parts_probe : c.parts_pattern);
                std::printf("INJECT %-16s %-13s at=%-2lld areas=%d team=%d workers=%d same=%d held=%lld\n",
                            c.d.name.c_str(), target.what, at, p.areas, p.team, p.workers,
                            differs(c.ref, b.r).empty() ? 1 : 0, b.held_after);
            }
        }
        // The shared slots of each pass: the vector of the workers' areas, one allocation of `t` slots of the engine's
        // area type, whose size the test does not see: every plausible slot size is tried, and a failure that leaves a
        // pass in series with nothing reserved is that pass's shared allocation (any other allocation hit must leave
        // the outputs right as well).
        bool probe_hit = false, pattern_hit = false;
        for (long long slot = 64; slot <= 1024; slot += 8) {
            g_seen = 0;
            g_fail_at = 1;
            g_target_aligned = false;
            const long long before = g_injected.load();
            g_target = slot * t;
            Run b;
            bool threw = false;
            try {
                b = run(c.s->g, t, false);
            } catch (const std::bad_alloc&) {
                threw = true;  // an allocation outside the team's areas: a failure as in series
            }
            g_target = 0;
            g_fail_at = 0;
            if (g_injected.load() == before || threw) continue;
            check_same(c, b, "inject_shared", t);
            const bool probe_serial = b.r.probe.areas == 0 && b.r.probe.units == 0 && b.r.probe.team == 1;
            const bool pattern_serial = b.r.pattern.areas == 0 && b.r.pattern.units == 0 && b.r.pattern.team == 1;
            if (probe_serial && probe_eligible(c)) probe_hit = true;
            if (pattern_serial && pattern_eligible(c)) pattern_hit = true;
            std::printf("INJECT %-16s shared slot_bytes=%lld probe_serial=%d pattern_serial=%d same=%d\n",
                        c.d.name.c_str(), slot, probe_serial ? 1 : 0, pattern_serial ? 1 : 0,
                        differs(c.ref, b.r).empty() ? 1 : 0);
        }
        CHECK(probe_hit && pattern_hit, "%s inject: shared allocations found probe=%d pattern=%d", c.d.name.c_str(),
              probe_hit ? 1 : 0, pattern_hit ? 1 : 0);
    }
}

// 5: rooms short for the team's areas: below and at what two workers need, and between two and the request.
void section_room(const std::vector<Case>& cases) {
    for (const Case& c : cases) {
        if (!c.s->ok) continue;
        if (c.d.name != "medium_merged" && c.d.name != "pf_like" && c.d.name != "wide_segment") continue;
        const int t = 24;
        const Run full = run(c.s->g, t, false);
        // bytes = shared + workers * per: two points give shared and per.
        const Run half = run(c.s->g, t, false, full.r.probe.bytes / 2, full.r.pattern.bytes / 2);
        for (const bool probe : {true, false}) {
            const re::TeamReport& a = probe ? full.r.probe : full.r.pattern;
            const re::TeamReport& h = probe ? half.r.probe : half.r.pattern;
            if (a.areas < 2 || h.areas < 2 || h.areas == a.areas) {
                CHECK(false, "%s room %s: cannot derive the per-worker bytes (%d, %d areas)", c.d.name.c_str(),
                      probe ? "probe" : "pattern", a.areas, h.areas);
                continue;
            }
            const std::uint64_t per = (a.bytes - h.bytes) / static_cast<std::uint64_t>(a.areas - h.areas);
            const std::uint64_t shared = a.bytes - per * static_cast<std::uint64_t>(a.areas);
            const std::uint64_t two = shared + 2 * per;
            struct Point {
                std::uint64_t room;
                int areas;  // 0: in series
            };
            const Point points[] = {{two - 1, 0}, {two, 2}, {two + per - 1, 2}, {two + per, 3}, {shared + 7 * per, 7}};
            for (const Point& pt : points) {
                const Run b = probe ? run(c.s->g, t, true, pt.room, kUnlimited) : run(c.s->g, t, true, kUnlimited, pt.room);
                check_same(c, b, "room", t);
                const re::TeamReport& p = probe ? b.r.probe : b.r.pattern;
                if (pt.areas == 0)
                    check_serial_pass(c, p, probe ? "probe" : "pattern", "room", t);
                else
                    check_team_pass(c, p, probe ? "probe" : "pattern", "room", t, pt.areas,
                                    probe ? c.parts_probe : c.parts_pattern);
                std::printf("ROOM %-16s %-7s room=%llu areas=%d team=%d same=%d\n", c.d.name.c_str(),
                            probe ? "probe" : "pattern", static_cast<unsigned long long>(pt.room), p.areas, p.team,
                            differs(c.ref, b.r).empty() ? 1 : 0);
            }
        }
    }
}

// 6: the passes called from one thread of an active region of two.
void section_nested(const std::vector<Case>& cases) {
#if defined(_OPENMP)
    for (const Case& c : cases) {
        if (!c.s->ok) continue;
        Run b;
        int active = 0, team = 0;
#pragma omp parallel num_threads(2)
        {
#pragma omp master
            {
                active = omp_in_parallel() ? 1 : 0;
                team = omp_get_num_threads();
                b = run(c.s->g, 8, false);
            }
        }
        CHECK(active == 1 && team == 2, "%s nested: the outer region was not active (%d, %d)", c.d.name.c_str(), active,
              team);
        check_same(c, b, "nested", 8);
        check_serial_pass(c, b.r.probe, "probe", "nested", 8);
        check_serial_pass(c, b.r.pattern, "pattern", "nested", 8);
        // Package E (volta 2): the transpose too, with its reason (where the shape would let it run).
        const bool shaped = c.s->g.L_op >= 2 && c.s->g.m >= 1 && c.ref.sizes.sum_d >= 2;
        CHECK(b.r.transpose.parts == 0 && std::strcmp(b.r.transpose.limit, shaped ? "nested" : "shape") == 0,
              "%s nested: transpose parts %d limit %s", c.d.name.c_str(), b.r.transpose.parts, b.r.transpose.limit);
        line("NESTED", c, 8, b);
    }
#else
    (void)cases;
    std::printf("NOT_RUN nested: no OpenMP\n");
#endif
}

// 7: a machine of 200 processors, more parts.
void section_capacity(const std::vector<Case>& cases) {
    for (const Case& c : cases) {
        if (!c.s->ok) continue;
        if (c.d.name != "medium_unmerged" && c.d.name != "liu_like") continue;
        const Run small = run(c.s->g, 24);
        Run large;
        {
            hdfe::detail::ScopedDeterministicParallelCapacity capacity(200);
            large = run(c.s->g, 24);
        }
        check_same(c, large, "capacity200", 24);
        CHECK(small.r.probe.units <= 384 && large.r.probe.units > 384 && small.r.pattern.units <= 384 &&
                  large.r.pattern.units > 384,
              "%s capacity: units %d/%d at 48 processors, %d/%d at 200", c.d.name.c_str(), small.r.probe.units,
              small.r.pattern.units, large.r.probe.units, large.r.pattern.units);
        std::printf("CAPACITY %-16s probe_units=%d->%d pattern_units=%d->%d same=%d\n", c.d.name.c_str(),
                    small.r.probe.units, large.r.probe.units, small.r.pattern.units, large.r.pattern.units,
                    differs(c.ref, large.r).empty() ? 1 : 0);
    }
}

// 8: the decisions of build(), with and without the team.
struct Built {
    bool ok = false;
    re::Status status = re::Status::None;
    rp::EscalationStep step = rp::EscalationStep::None;
    std::string reason;
    std::vector<re::StepRecord> steps;
    re::Units units;
    re::Sizes sizes;
    std::size_t peak = 0;
    re::UpperCsc a;
    re::TeamReport probe, pattern;
};

Built build(const rp::internal::Geometry& g, int threads, std::size_t budget, int fail_at = 0, bool guard = false,
            long long paid = 0, const re::Constants& constants = re::Constants()) {
    Built out;
    re::FactorEscalation e(constants);
    e.keep_assembly(true);
    if (threads > 0) e.set_team(threads, rp::Hooks());
    rp::EscalationRequest req;
    req.lanes = 2;
    req.paid_passes = paid;
    req.guard = guard;
    req.steps_left = 100;
    req.memory_budget = budget;
    req.memory_used = 0;
    req.fail_at = fail_at;
    out.ok = e.build(g, req);
    out.status = e.status();
    out.step = e.step();
    out.reason = e.reason();
    out.steps = e.steps();
    out.units = e.units();
    out.sizes = e.sizes();
    out.peak = e.peak_admitted();
    out.a = e.assembly();
    out.probe = e.probe_report();
    out.pattern = e.pattern_report();
    return out;
}

bool same_bits(double a, double b) { return std::memcmp(&a, &b, sizeof(double)) == 0; }

// Everything but the seconds and the team's counters.
std::string decision_differs(const Built& a, const Built& b) {
    if (a.ok != b.ok || a.status != b.status || a.step != b.step || a.reason != b.reason) return "decision";
    if (a.steps.size() != b.steps.size()) return "steps";
    for (std::size_t k = 0; k < a.steps.size(); ++k)
        if (a.steps[k].step != b.steps[k].step || a.steps[k].ran != b.steps[k].ran ||
            a.steps[k].admitted != b.steps[k].admitted)
            return std::string("step ") + rp::escalation_step_name(a.steps[k].step);
    const re::Units& u = a.units;
    const re::Units& v = b.units;
    if (u.iteration != v.iteration || u.paid != v.paid || u.probe != v.probe || u.pattern != v.pattern ||
        u.values != v.values || u.order != v.order || u.symbolic != v.symbolic || u.factor != v.factor ||
        u.construction != v.construction || u.solve != v.solve || u.restart != v.restart || u.step != v.step ||
        u.route != v.route || u.debited != v.debited)
        return "units";
    const re::Sizes& s = a.sizes;
    const re::Sizes& z = b.sizes;
    if (s.m != z.m || s.live != z.live || s.sum_d != z.sum_d || s.sum_x != z.sum_x || s.pairs != z.pairs ||
        s.upper != z.upper || s.full != z.full || s.dense != z.dense || s.dense_threshold != z.dense_threshold ||
        s.nnz_l != z.nnz_l || s.flops != z.flops || !same_bits(s.min_pivot, z.min_pivot) ||
        !same_bits(s.max_pivot, z.max_pivot))
        return "sizes";
    if (a.peak != b.peak) return "peak";
    if (a.a.n != b.a.n || a.a.p != b.a.p || a.a.i != b.a.i || a.a.x.size() != b.a.x.size() ||
        (!a.a.x.empty() && std::memcmp(a.a.x.data(), b.a.x.data(), a.a.x.size() * sizeof(double)) != 0))
        return "triangle";
    return "";
}

std::size_t admitted(const Built& b, rp::EscalationStep step) {
    for (const re::StepRecord& r : b.steps)
        if (r.step == step) return r.admitted;
    return 0;
}

void decide(const Case& c, const char* what, std::size_t budget, int fail_at = 0, bool guard = false, long long paid = 0,
            const re::Constants& constants = re::Constants()) {
    const Built base = build(c.s->g, 0, budget, fail_at, guard, paid, constants);
    for (const int t : {8, 48}) {
        const Built team = build(c.s->g, t, budget, fail_at, guard, paid, constants);
        const std::string field = decision_differs(base, team);
        CHECK(field.empty(), "%s decision %s t=%d: %s differs (in series %s/%s/%s, on the team %s/%s/%s)",
              c.d.name.c_str(), what, t, field.c_str(), re::status_name(base.status),
              rp::escalation_step_name(base.step), base.reason.c_str(), re::status_name(team.status),
              rp::escalation_step_name(team.step), team.reason.c_str());
        if (t == 48)
            std::printf("DECISION %-16s %-22s budget=%zu fail_at=%d guard=%d paid=%lld -> %s/%s/%s probe=%d/%d "
                        "pattern=%d/%d same=%d\n",
                        c.d.name.c_str(), what, budget, fail_at, guard ? 1 : 0, paid, re::status_name(team.status),
                        rp::escalation_step_name(team.step), team.reason.c_str(), team.probe.team, team.probe.areas,
                        team.pattern.team, team.pattern.areas, field.empty() ? 1 : 0);
    }
}

void section_decisions(const std::vector<Case>& cases) {
    const std::size_t unlimited = std::numeric_limits<std::size_t>::max();
    const rp::EscalationStep order_step = rp::EscalationStep::Order;
    for (const Case& c : cases) {
        if (!c.s->ok) continue;
        const bool large = c.d.name == "medium_merged" || c.d.name == "liu_like" || c.d.name == "pf_like" ||
                           c.d.name == "wide_segment";
        const bool small = c.d.name == "panel_merged" || c.d.name == "nested" || c.d.name == "multiway_merged" ||
                           c.d.name == "null_levels" || c.d.name == "all_null";
        if (!large && !small) continue;
        // The large designs stop at the order step (the factor is not what this test is about).
        const int stop = large ? static_cast<int>(order_step) : 0;
        const Built first = build(c.s->g, 0, unlimited, stop);
        decide(c, "unlimited", unlimited, stop);
        for (const rp::EscalationStep step :
             {rp::EscalationStep::Probe, rp::EscalationStep::Pattern, rp::EscalationStep::Values}) {
            const std::size_t at = admitted(first, step);
            if (at == 0) continue;
            const std::string name = std::string("memory_") + rp::escalation_step_name(step);
            decide(c, (name + "_below").c_str(), at - 1, stop);
            decide(c, (name + "_at").c_str(), at, stop);
        }
        if (first.status == re::Status::Refused && first.step == rp::EscalationStep::Admission) continue;
        // Work: the construction against lambda (1) times the paid units (passes times one iteration's units), on
        // both sides of each step's cumulative charge: the probe is charged its bound at its admission (C_op
        // ceil(log2(s + 1)) + dmax + xmax, the frozen arithmetic), then its exact units; the pattern and the values
        // add theirs.
        const std::uint64_t it = first.units.iteration;
        if (it > 0) {
            const std::uint64_t cop = static_cast<std::uint64_t>(c.s->g.C_op);
            const std::uint64_t probe_bound = frozen::sadd(
                frozen::smul(cop, frozen::log2_ceil_plus1(static_cast<std::uint64_t>(c.ref.widest))),
                frozen::sadd(frozen::smul(static_cast<std::uint64_t>(c.s->g.nb), cop),
                             frozen::smul(cop, static_cast<std::uint64_t>(c.ref.xper))));
            const std::uint64_t charges[] = {probe_bound, first.units.probe + first.units.pattern,
                                             first.units.probe + first.units.pattern + first.units.values};
            const char* names[] = {"work_probe", "work_pattern", "work_values"};
            for (int k = 0; k < 3; ++k) {
                const long long lo = static_cast<long long>(charges[k] / it);
                decide(c, (std::string(names[k]) + "_lo").c_str(), unlimited, stop, true, lo);
                decide(c, (std::string(names[k]) + "_hi").c_str(), unlimited, stop, true, lo + 1);
            }
            decide(c, "work_probe_none", unlimited, stop, true, 0);
        }
        // nnz: the full pattern at the cap and one below it.
        if (first.sizes.full > 0) {
            re::Constants k;
            k.max_pattern = static_cast<unsigned long long>(first.sizes.full) - 1;
            decide(c, "nnz_below", unlimited, stop, false, 0, k);
            k.max_pattern = static_cast<unsigned long long>(first.sizes.full);
            decide(c, "nnz_at", unlimited, stop, false, 0, k);
        }
        // Forced failures, every step of the build (the large designs up to the order step).
        if (small) {
            for (int f = static_cast<int>(rp::EscalationStep::Admission); f <= static_cast<int>(rp::EscalationStep::Pivot);
                 ++f)
                decide(c, (std::string("fail_at_") + rp::escalation_step_name(static_cast<rp::EscalationStep>(f))).c_str(),
                       unlimited, f);
        } else {
            for (const rp::EscalationStep f : {rp::EscalationStep::Probe, rp::EscalationStep::Pattern,
                                               rp::EscalationStep::Values})
                decide(c, (std::string("fail_at_") + rp::escalation_step_name(f)).c_str(), unlimited,
                       static_cast<int>(f));
        }
    }
}

// 9: the negative controls.
// Whether every operator segment holds the same levels, counts and cross pairs as the first.
bool uniform_segments(const Reference& f) {
    const std::vector<std::int64_t>& up = f.d.u_ptr;
    const std::vector<std::int64_t>& xp = f.d.x_ptr;
    const std::size_t L = up.size() - 1;
    for (std::size_t t = 1; t < L; ++t) {
        if (up[t + 1] - up[t] != up[1] - up[0] || xp[t + 1] - xp[t] != xp[1] - xp[0]) return false;
        if (!std::equal(f.d.u_idx.begin() + up[t], f.d.u_idx.begin() + up[t + 1], f.d.u_idx.begin()) ||
            !std::equal(f.d.u_cnt.begin() + up[t], f.d.u_cnt.begin() + up[t + 1], f.d.u_cnt.begin()) ||
            !std::equal(f.d.x_big.begin() + xp[t], f.d.x_big.begin() + xp[t + 1], f.d.x_big.begin()) ||
            !std::equal(f.d.x_small.begin() + xp[t], f.d.x_small.begin() + xp[t + 1], f.d.x_small.begin()) ||
            !std::equal(f.d.x_cnt.begin() + xp[t], f.d.x_cnt.begin() + xp[t + 1], f.d.x_cnt.begin()))
            return false;
    }
    return true;
}

// 11. Package E (E1): the transpose on the team. The rule of the engine (transpose_rule_parts): the machine's
// capacity, the deterministic chunk target, at most L_op.
long long transpose_rule(const Case& c) {
    return std::min<long long>(c.s->g.L_op, hdfe::detail::deterministic_chunk_target());
}

// The bytes of the transpose for P intervals, reckoned here from the engine's layout (not from its result): the
// workers' slots of the machine's capacity (4 x 3 marks + a team + 128 bytes of padding each) and an allocator
// header, the last bound and the counters' alignment, then per interval its row of m counters and its bound.
std::uint64_t transpose_bytes(int m, long long P) {
    const std::uint64_t capacity = static_cast<std::uint64_t>(hdfe::detail::deterministic_chunk_target());
    const std::uint64_t fixed = capacity * (4 * 3 + 4 + 128) + 64 + 4 + 4 * 64;
    return fixed + static_cast<std::uint64_t>(P) * (4ULL * static_cast<std::uint64_t>(m) + 4ULL);
}

// The report of the transpose of one run, against what the engine must have decided.
void check_transpose(const Case& c, const rp::TransposeReport& r, int t, const char* what, bool switched_off = false) {
    const long long du = c.ref.sizes.sum_d;
    const int L = c.s->g.L_op, m = c.s->g.m;
    const char* expect_limit = nullptr;
    long long expect = 0;
    if (switched_off) {
        expect_limit = "switch";
    } else if (t < 2) {
        expect_limit = "team";
    } else if (L < 2 || m < 1 || du < 2) {
        expect_limit = "shape";
    } else {
        const long long rule = transpose_rule(c), method = du / m;
        CHECK(r.rule == rule && r.method_cap == method, "%s %s t=%d transpose: rule %lld method %lld, expected %lld %lld",
              c.d.name.c_str(), what, t, r.rule, r.method_cap, rule, method);
        expect = rule;
        expect_limit = "rule";
        if (method < expect) {
            expect = method;
            expect_limit = "method";
        }
        if (r.room_cap < expect) {
            expect = r.room_cap;
            expect_limit = "room";
        }
    }
    CHECK(std::strcmp(r.limit, expect_limit) == 0, "%s %s t=%d transpose: limit %s, expected %s", c.d.name.c_str(), what,
          t, r.limit, expect_limit);
    if (expect >= 2) {
        CHECK(r.parts == expect && r.team >= 1 && r.team <= t && r.interval_workers >= 1 &&
                  r.interval_workers <= std::min(r.team, r.parts) && r.block_workers >= 1 && r.block_workers <= r.team &&
                  r.bytes == transpose_bytes(c.s->g.m, expect),
              "%s %s t=%d transpose: parts %d (expected %lld) team %d workers %d/%d bytes %zu (expected %llu)",
              c.d.name.c_str(), what, t, r.parts, expect, r.team, r.interval_workers, r.block_workers, r.bytes,
              static_cast<unsigned long long>(transpose_bytes(c.s->g.m, expect)));
        CHECK(r.team == expected_team(t, r.parts), "%s %s t=%d transpose: team %d, expected %d", c.d.name.c_str(), what,
              t, r.team, expected_team(t, r.parts));
    } else {
        CHECK(r.parts == 0 && r.team == 0 && r.interval_workers == 0 && r.block_workers == 0 && r.bytes == 0,
              "%s %s t=%d transpose: in series, but parts %d team %d workers %d/%d bytes %zu", c.d.name.c_str(), what,
              t, r.parts, r.team, r.interval_workers, r.block_workers, r.bytes);
    }
}

// The intervals the engine forms for P parts (as transpose_on_team), and whether some level's segments fall in two
// of them (then the reversed cursors must change tr_seg; otherwise nothing).
bool level_crosses_intervals(const Case& c, int P) {
    const auto& ptr = c.ref.d.u_ptr;
    const int L = c.s->g.L_op;
    const long long du = c.ref.sizes.sum_d;
    std::vector<int> bounds(static_cast<std::size_t>(P) + 1U, L);
    bounds[0] = 0;
    for (int q = 1; q < P; ++q) {
        const long long target = rp::internal::part_begin(du, q, P);
        const auto it = std::lower_bound(ptr.begin(), ptr.begin() + L + 1, static_cast<long long>(target));
        bounds[static_cast<std::size_t>(q)] =
            std::max(bounds[static_cast<std::size_t>(q) - 1U], std::min(L, static_cast<int>(it - ptr.begin())));
    }
    const auto interval = [&](int t) {
        return static_cast<int>(std::upper_bound(bounds.begin(), bounds.end(), t) - bounds.begin()) - 1;
    };
    const auto& tp = c.ref.d.tr_ptr;
    const auto& ts = c.ref.d.tr_seg;
    for (int l = 0; l < c.s->g.m; ++l) {
        const long long b = tp[static_cast<std::size_t>(l)], e = tp[static_cast<std::size_t>(l) + 1U];
        if (e - b >= 2 && interval(ts[static_cast<std::size_t>(b)]) != interval(ts[static_cast<std::size_t>(e - 1)]))
            return true;
    }
    return false;
}

void section_transpose(const std::vector<Case>& cases) {
    int by_rule = 0, by_method = 0, method_serial = 0;
    for (const Case& c : cases) {
        if (!c.s->ok) continue;
        for (const int t : kTeams) {
            const Run b = run(c.s->g, t);
            check_same(c, b, "transpose", t);
            check_transpose(c, b.r.transpose, t, "transpose");
            const rp::TransposeReport& r = b.r.transpose;
            if (t == 8) {
                by_rule += r.parts >= 2 && std::strcmp(r.limit, "rule") == 0 ? 1 : 0;
                by_method += r.parts >= 2 && std::strcmp(r.limit, "method") == 0 ? 1 : 0;
                method_serial += r.parts == 0 && std::strcmp(r.limit, "method") == 0 ? 1 : 0;
            }
            std::printf("TRANSPOSE %-16s t=%-2d parts=%d rule=%lld method=%lld limit=%s team=%d workers=%d/%d "
                        "bytes=%zu same=%d\n",
                        c.d.name.c_str(), t, r.parts, r.rule, r.method_cap, r.limit, r.team, r.interval_workers,
                        r.block_workers, r.bytes, differs(c.ref, b.r).empty() ? 1 : 0);
        }
    }
    // Both sides of the method's limit (du / m), and the rule's, across the designs.
    CHECK(by_rule >= 1 && by_method >= 1 && method_serial >= 1,
          "transpose: designs by the rule %d, by the method %d, in series by the method %d (each at least one)",
          by_rule, by_method, method_serial);
    // The room, by the independent reckoning of the bytes: one byte below and at what two intervals need, and at
    // what three need, for teams of 2, 8, 16, 24 and 48: the same P and limit at each room (volta 2).
    int room_checked = 0;
    for (const Case& c : cases) {
        if (!c.s->ok) continue;
        if (c.d.name != "medium_merged" && c.d.name != "pf_like" && c.d.name != "wide_segment") continue;
        const Run full = run(c.s->g, 8, false);
        CHECK(full.r.transpose.parts >= 3, "%s transpose room: %d parts in an unlimited room (need 3)",
              c.d.name.c_str(), full.r.transpose.parts);
        if (full.r.transpose.parts < 3) continue;
        const int m = c.s->g.m;
        const std::uint64_t rooms[] = {transpose_bytes(m, 2) - 1, transpose_bytes(m, 2), transpose_bytes(m, 3)};
        const int wants[] = {0, 2, 3};
        for (int k = 0; k < 3; ++k) {
            for (const int t : {2, 8, 16, 24, 48}) {
                const Run b = run(c.s->g, t, true, rooms[k], kUnlimited);
                check_same(c, b, "transpose_room", t);
                check_transpose(c, b.r.transpose, t, "transpose_room");
                const rp::TransposeReport& r = b.r.transpose;
                CHECK(r.parts == wants[k] && std::strcmp(r.limit, "room") == 0 && (wants[k] == 0 || r.bytes <= rooms[k]),
                      "%s transpose room=%llu t=%d: parts %d limit %s bytes %zu, expected %d by the room",
                      c.d.name.c_str(), static_cast<unsigned long long>(rooms[k]), t, r.parts, r.limit, r.bytes,
                      wants[k]);
                std::printf("TRANSPOSE_ROOM %-16s room=%llu t=%-2d parts=%d limit=%s same=%d\n", c.d.name.c_str(),
                            static_cast<unsigned long long>(rooms[k]), t, r.parts, r.limit,
                            differs(c.ref, b.r).empty() ? 1 : 0);
                ++room_checked;
            }
        }
    }
    CHECK(room_checked == 45, "transpose room: %d points checked, expected 45", room_checked);
    // The negative control: the intervals' cursors in decreasing order.
    re::test_hooks::JointTeam& hooks = re::test_hooks::joint_team();
    int tried = 0, detected = 0, harmless = 0;
    for (const Case& c : cases) {
        if (!c.s->ok) continue;
        hooks.reverse_transpose = true;
        const Run b = run(c.s->g, 8, false);
        hooks.reverse_transpose = false;
        const int P = b.r.transpose.parts;
        if (P < 2) continue;
        const std::string field = differs(c.ref, b.r);
        if (level_crosses_intervals(c, P)) {
            ++tried;
            detected += field == "tr_seg" ? 1 : 0;
            CHECK(field == "tr_seg", "%s negative transpose: the reversed cursors gave '%s', expected tr_seg",
                  c.d.name.c_str(), field.c_str());
        } else {
            ++harmless;
            CHECK(field.empty(), "%s negative transpose: no level crosses intervals, yet '%s' differs", c.d.name.c_str(),
                  field.c_str());
        }
        std::printf("NEGATIVE transpose %-16s parts=%d detected=%d first=%s\n", c.d.name.c_str(), P,
                    field.empty() ? 0 : 1, field.c_str());
        const Run back = run(c.s->g, 8, false);
        check_same(c, back, "after_negative_transpose", 8);
    }
    CHECK(tried >= 8 && detected == tried, "negative transpose: %d of %d detected (%d harmless)", detected, tried,
          harmless);
    std::printf("NEGATIVE transpose summary %d/%d harmless=%d\n", detected, tried, harmless);
}

void section_negative(const std::vector<Case>& cases) {
    int probe_tried = 0, probe_flagged = 0, pattern_tried = 0, pattern_flagged = 0, uniform = 0;
    re::test_hooks::JointTeam& hooks = re::test_hooks::joint_team();
    for (const Case& c : cases) {
        if (!c.s->ok) continue;
        uniform += c.s->g.L_op >= 2 && uniform_segments(c.ref) ? 1 : 0;
        // The probe: ranges in the opposite order, wherever the team runs with at least two units and the segments
        // do not all hold the same content (then no order of the ranges can be seen).
        hooks.reverse_blocks = true;
        const Run pb = run(c.s->g, 8, false);
        hooks.reverse_blocks = false;
        if (pb.r.probe.units >= 2 && !uniform_segments(c.ref)) {
            ++probe_tried;
            const std::string field = differs(c.ref, pb.r);
            probe_flagged += field.empty() ? 0 : 1;
            CHECK(!field.empty(), "%s negative probe: the ranges in the opposite order were not detected",
                  c.d.name.c_str());
            std::printf("NEGATIVE probe   %-16s units=%d detected=%d first=%s\n", c.d.name.c_str(), pb.r.probe.units,
                        field.empty() ? 0 : 1, field.c_str());
        }
        // The pattern: the counts in the opposite order of the rows, wherever the team runs and the reversal changes
        // them (heterogeneous counts).
        bool palindrome = true;
        const int n = c.ref.a.n;
        for (int lj = 0; lj < n && palindrome; ++lj) {
            const long long t1 = c.ref.a.p[static_cast<std::size_t>(lj) + 1U] - c.ref.a.p[static_cast<std::size_t>(lj)];
            const long long t2 = c.ref.a.p[static_cast<std::size_t>(n - lj)] - c.ref.a.p[static_cast<std::size_t>(n - lj - 1)];
            palindrome = t1 == t2;
        }
        hooks.reverse_prefix = true;
        const Run qb = run(c.s->g, 8, false);
        hooks.reverse_prefix = false;
        if (qb.r.pattern.units >= 1 && !palindrome) {
            ++pattern_tried;
            const std::string field = differs(c.ref, qb.r);
            pattern_flagged += field.empty() ? 0 : 1;
            CHECK(field == "p", "%s negative pattern: the prefix in the opposite order gave '%s', expected p",
                  c.d.name.c_str(), field.c_str());
            std::printf("NEGATIVE pattern %-16s units=%d detected=%d first=%s\n", c.d.name.c_str(), qb.r.pattern.units,
                        field.empty() ? 0 : 1, field.c_str());
        }
        // Without the hooks, the same runs are right again.
        const Run back = run(c.s->g, 8, false);
        check_same(c, back, "after_negative", 8);
    }
    CHECK(probe_tried >= 10 && probe_flagged == probe_tried, "negative probe: %d of %d detected", probe_flagged,
          probe_tried);
    std::printf("NEGATIVE probe: designs whose segments all hold the same content (not eligible): %d\n", uniform);
    CHECK(pattern_tried >= 10 && pattern_flagged == pattern_tried, "negative pattern: %d of %d detected",
          pattern_flagged, pattern_tried);
    std::printf("NEGATIVE summary probe %d/%d pattern %d/%d\n", probe_flagged, probe_tried, pattern_flagged,
                pattern_tried);
}

// ---------------------------------------------------------------------------------------------------------------
// Children: a switch each, and a thread limit of 3.

int child(const std::string& mode) {
    const std::vector<Case> cases = prepare();
    if (mode == "transpose-off") {
        const char* e = std::getenv("XHDFE_REDUCED_PCG_JOINT_TRANSPOSE_PARALLEL");
        CHECK(e != nullptr && std::strcmp(e, "0") == 0, "transpose-off: the switch is not 0 in the child");
        for (const Case& c : cases) {
            if (!c.s->ok) continue;
            for (const int t : kTeams) {
                const Run b = run(c.s->g, t);
                check_same(c, b, "transpose_off", t);
                check_transpose(c, b.r.transpose, t, "transpose_off", true);
            }
        }
    } else if (mode == "probe-off" || mode == "pattern-off") {
        const char* name = mode == "probe-off" ? "XHDFE_REDUCED_PCG_JOINT_PROBE_PARALLEL"
                                               : "XHDFE_REDUCED_PCG_JOINT_PATTERN_PARALLEL";
        const char* e = std::getenv(name);
        CHECK(e != nullptr && std::strcmp(e, "0") == 0, "%s: %s is not 0 in the child", mode.c_str(), name);
        section_vectors(cases, mode != "probe-off", mode != "pattern-off", mode == "probe-off" ? "PROBE0" : "PATTERN0");
    } else if (mode == "thread-limit") {
        CHECK(thread_limit() == 3, "thread-limit: the limit is %d in the child", thread_limit());
        for (const Case& c : cases) {
            if (!c.s->ok) continue;
            for (const int t : {2, 3, 8, 24, 48}) {
                const Run b = run(c.s->g, t);
                check_same(c, b, "limit3", t);
                if (probe_eligible(c)) {
                    check_team_pass(c, b.r.probe, "probe", "limit3", t, t, c.parts_probe);
                    CHECK(b.r.probe.team <= 3, "%s limit3 t=%d: probe team %d", c.d.name.c_str(), t, b.r.probe.team);
                }
                if (pattern_eligible(c)) {
                    check_team_pass(c, b.r.pattern, "pattern", "limit3", t, t, c.parts_pattern);
                    CHECK(b.r.pattern.team <= 3, "%s limit3 t=%d: pattern team %d", c.d.name.c_str(), t,
                          b.r.pattern.team);
                }
                check_observer(c, b, "limit3", t);
                line("LIMIT3", c, t, b);
            }
        }
    } else {
        CHECK(false, "unknown child mode %s", mode.c_str());
    }
    std::printf("PROBE_PATTERN_TEAM_CHILD %s %s %d checks, %d failures\n", mode.c_str(),
                g_failures == 0 ? "PASS" : "FAIL", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}

int spawn(const char* self, const std::string& mode, const std::vector<std::string>& set) {
    const char* drop[] = {"XHDFE_REDUCED_PCG_JOINT_PROBE_PARALLEL=", "XHDFE_REDUCED_PCG_JOINT_PATTERN_PARALLEL=",
                          "XHDFE_REDUCED_PCG_JOINT_VALUES_PARALLEL=", "XHDFE_REDUCED_PCG_JOINT_TRANSPOSE_PARALLEL=",
                          "OMP_THREAD_LIMIT=", "OMP_DYNAMIC=", "OMP_MAX_ACTIVE_LEVELS="};
    std::vector<std::string> env;
    for (char** e = environ; *e != nullptr; ++e) {
        const std::string entry(*e);
        bool keep = true;
        for (const char* d : drop)
            if (entry.compare(0, std::strlen(d), d) == 0) keep = false;
        if (keep) env.push_back(entry);
    }
    env.insert(env.end(), set.begin(), set.end());
    std::vector<std::string> args = {self, "--child", mode};
    std::vector<char*> envp, argv;
    for (std::string& s : env) envp.push_back(&s[0]);
    envp.push_back(nullptr);
    for (std::string& s : args) argv.push_back(&s[0]);
    argv.push_back(nullptr);
    std::fflush(nullptr);
    pid_t pid = 0;
    if (posix_spawn(&pid, self, nullptr, nullptr, argv.data(), envp.data()) != 0) return -1;
    int status = 0;
    if (waitpid(pid, &status, 0) != pid) return -1;
    return WIFEXITED(status) ? WEXITSTATUS(status) : 128 + (WIFSIGNALED(status) ? WTERMSIG(status) : 0);
}

int parent(const char* argv0) {
    for (const char* name : {"XHDFE_REDUCED_PCG_JOINT_PROBE_PARALLEL", "XHDFE_REDUCED_PCG_JOINT_PATTERN_PARALLEL",
                             "XHDFE_REDUCED_PCG_JOINT_TRANSPOSE_PARALLEL"}) {
        const char* sw = std::getenv(name);
        if (sw != nullptr && std::strcmp(sw, "0") == 0) {
            std::printf("PROBE_PATTERN_TEAM_UNIT FAIL: run without %s=0 (a child sets it)\n", name);
            return 1;
        }
    }
#if defined(_OPENMP)
    omp_set_dynamic(0);
#endif
    std::printf("ENVIRONMENT thread_limit=%d max_active_levels=%d chunk_target=%d\n", thread_limit(), active_levels(),
                hdfe::detail::deterministic_chunk_target());
    const std::vector<Case> cases = prepare();
    section_vectors(cases, true, true, "TEAM");
    section_reduced(cases);
    section_injection(cases);
    section_room(cases);
    section_nested(cases);
    section_capacity(cases);
    section_decisions(cases);
    section_negative(cases);
    section_transpose(cases);
#if defined(__linux__)
    const char* self = "/proc/self/exe";
#else
    const char* self = argv0;
#endif
    (void)argv0;
    const int probe_off = spawn(self, "probe-off", {"XHDFE_REDUCED_PCG_JOINT_PROBE_PARALLEL=0"});
    CHECK(probe_off == 0, "the child with XHDFE_REDUCED_PCG_JOINT_PROBE_PARALLEL=0 ended with %d", probe_off);
    const int pattern_off = spawn(self, "pattern-off", {"XHDFE_REDUCED_PCG_JOINT_PATTERN_PARALLEL=0"});
    CHECK(pattern_off == 0, "the child with XHDFE_REDUCED_PCG_JOINT_PATTERN_PARALLEL=0 ended with %d", pattern_off);
    const int transpose_off = spawn(self, "transpose-off", {"XHDFE_REDUCED_PCG_JOINT_TRANSPOSE_PARALLEL=0"});
    CHECK(transpose_off == 0, "the child with XHDFE_REDUCED_PCG_JOINT_TRANSPOSE_PARALLEL=0 ended with %d",
          transpose_off);
#if defined(_OPENMP)
    const int limit = spawn(self, "thread-limit", {"OMP_THREAD_LIMIT=3", "OMP_DYNAMIC=FALSE"});
    CHECK(limit == 0, "the child with OMP_THREAD_LIMIT=3 ended with %d", limit);
#else
    std::printf("NOT_RUN thread limit: no OpenMP\n");
#endif
    std::printf("PROBE_PATTERN_TEAM_UNIT %s %d checks, %d failures\n", g_failures == 0 ? "PASS" : "FAIL", g_checks,
                g_failures);
    return g_failures == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    if (argc >= 3 && std::strcmp(argv[1], "--child") == 0) return child(argv[2]);
    return parent(argv[0]);
}
