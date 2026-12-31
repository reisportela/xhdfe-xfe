// Bit comparison of the two RHS passes before the recurrence reuses the arena.
// Run on small teams too. The system compiler may exercise only split groups.
#include "reduced_schur_pcg.hpp"
#include "reduced_schur_pcg_cuda_controller.hpp"

#include <cstdio>
#include <cstdlib>

#if RPCG_RHS_GROUPS
namespace {
using namespace hdfe::reduced_pcg;
using namespace hdfe::reduced_pcg::internal;
namespace rhs = hdfe::reduced_pcg::internal::rhs_groups;

int cases = 0, active[5] = {}, fallback = 0, fp_retries = 0, ahead = 0;

void require(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "RHS groups failed at case %d: %s\n", cases, message);
        std::exit(1);
    }
}

struct Panel {
    Problem p;
    Config cfg;
    Geometry g;
    int levels[4] = {};
    std::vector<int> codes[4];
    const int* ids[4] = {};
    std::vector<double> values[11];
    const double* columns[11] = {};

    Panel(int effects, int largest, bool sorted, bool merged, int blocks, int threads, bool wide = false) {
        p.k = effects + 1;
        p.eliminated = (largest + 1) % p.k;
        p.cols = 11;
        p.levels = levels;
        p.codes = ids;
        p.columns = columns;
        cfg.rhs_groups = true;
        cfg.force_merge = merged;
        cfg.threads = threads;
        cfg.blocks = blocks;
        for (int j = 0; j < effects; ++j)
            levels[j + (j >= p.eliminated)] = j == largest ? (wide ? 32771 : 101) : 5 + 6 * j;
        const int L = levels[p.eliminated] = 1063;
        std::vector<int> start(L + 1);
        for (int l = 0; l < L; ++l) {
            const int k = l % 521;
            const int rows = k == 0 ? 0 : k == 1 ? 1 : k == 2 ? 256 : k == 3 ? 257 : 2 + l % 9;
            start[l + 1] = start[l] + rows;
        }
        p.n = start.back();
        for (int j = 0; j < p.k; ++j) {
            codes[j].resize(p.n);
            ids[j] = codes[j].data();
        }
        for (int w = 0; w < p.cols; ++w) {
            values[w].resize(p.n);
            columns[w] = values[w].data();
        }
        for (int l = 0; l < L; ++l) {
            for (int i = start[l]; i < start[l + 1]; ++i) {
                const int r = sorted ? i : (i % 2 ? i / 2 : p.n - 1 - i / 2);
                codes[p.eliminated][r] = l;
                for (int j = 0; j < effects; ++j) {
                    const int effect = j + (j >= p.eliminated);
                    const int run = (i - start[l]) / (j == largest ? 5 : 2);
                    codes[effect][r] = (l * 1013 + 13 * run + 7 * j) % levels[effect];
                }
                for (int w = 0; w < p.cols; ++w) {
                    const double u = ((i + 13 * w) * 157 % 997 - 511) / 997.0;
                    double& x = values[w][r];
                    switch (w % 5) {
                        case 0: x = i % 4 == 0 ? 0x1p48 : i % 4 == 2 ? -0x1p48 : u; break;
                        case 1: x = 0x1p32 + u; break;
                        case 2: x = u * 0x1p-200; break;
                        case 3: x = u * 0x1p200; break;
                        default: x = u;
                    }
                    if ((i + w) % 131 == 3) {
                        const std::uint64_t negative_zero = UINT64_C(0x8000000000000000);
                        std::memcpy(&x, &negative_zero, sizeof x);
                    }
                    if ((i + w) % 137 == 11) x = 0.0;
                }
            }
        }
        std::size_t bytes = 0;
        require(build_geometry(p, cfg, Team(threads, {}), 8, g, &bytes) == Decline::None, "geometry");
        require(g.sorted == sorted && g.merged == merged && (g.mult != nullptr) == merged &&
                (merged ? g.C < p.n : g.C == p.n), "permutation or merge");
        require(rows_of(g, 0) == 0 && rows_of(g, 1) == 1 && rows_of(g, 2) == 256 && rows_of(g, 3) == 257, "tails");
    }
};

void allocate(Work& work, const Geometry& g, std::size_t W, int fill) {
    const std::size_t m = g.m, L = g.L;
    work.arena.allocate(W * (4U * m + L));
    work.g.allocate(m * W);
    work.vbar.allocate(L * W);
    work.corr.allocate(L * W);
    work.stats.allocate((g.row_bounds.size() + 1U) * kStats * W);
    for (auto* b : {&work.arena, &work.g, &work.vbar, &work.corr, &work.stats})
        std::memset(b->data(), fill, b->size() * sizeof(double));
}

// As compiled in the original recurrence, including the unmarked reduction.
template <int W>
__attribute__((noinline)) void reference(const Problem& p, const Config& cfg, const Geometry& g, const Team& team,
        const std::vector<int>& rhs_bounds, const double* const* col, int width, const double* origin,
        const AheadHints& hints, Work& work) {
    const int m = g.m;
    const int rparts = static_cast<int>(rhs_bounds.size()) - 1;
    const std::size_t mw = static_cast<std::size_t>(m) * W;
    double* x = work.arena.data();
    double* stats = work.stats.data();
    double* vbar = work.vbar.data();
    double* corr = work.corr.data();
    double* gv = work.g.data();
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
}

template <int W>
void totals(const double* stats, int rparts, long double* result) {
    long double tot[kStats * W];
    for (int s = 0; s < kStats * W; ++s) tot[s] = 0.0L;
    for (int b = 0; b < rparts; ++b)
        for (int s = 0; s < kStats * W; ++s)
            tot[s] += stats[static_cast<std::size_t>(b) * kStats * W + static_cast<std::size_t>(s)];
    std::memcpy(result, tot, sizeof tot);
}

template <int W>
void compare(const Work& a, const Work& b, int width, int parts, std::size_t m, const rhs::Plan& plan) {
    require(!std::memcmp(a.vbar.data(), b.vbar.data(), a.vbar.size() * sizeof(double)), "means");
    require(!std::memcmp(a.corr.data(), b.corr.data(), a.corr.size() * sizeof(double)), "corrections");
    require(!std::memcmp(a.g.data(), b.g.data(), m * W * sizeof(double)), "combined g");
    require(!std::memcmp(a.stats.data(), b.stats.data(), parts * kStats * W * sizeof(double)), "partial statistics");
    long double ta[kStats * W], tb[kStats * W];
    totals<W>(a.stats.data(), parts, ta);
    totals<W>(b.stats.data(), parts, tb);
    static_assert(sizeof(long double) >= 10 && std::numeric_limits<long double>::digits == 64);
    for (int s = 0; s < kStats * W; ++s)
        require(!std::memcmp(ta + s, tb + s, 10), "80-bit total");
    for (int k = 0; k < parts; ++k) {
        const double* x = a.arena.data() + k * m * W;
        const double* y = b.arena.data() + k * m * W;
        if (!plan.groups) {
            require(!std::memcmp(x, y, m * W * sizeof(double)), "original private layout");
            continue;
        }
        int padding = width;
        for (int j = 0; j < plan.groups; ++j) {
            const auto& f = plan.slice[j];
            const int empty = f.stride - f.width;
            for (std::size_t i = 0; i < m; ++i) {
                const double* src = y + m * f.base + i * f.stride;
                require(!std::memcmp(src, x + i * W + f.first, f.width * sizeof(double)), "private g");
                if (empty)
                    require(!std::memcmp(src + f.width, x + i * W + padding, empty * sizeof(double)), "private padding");
            }
            padding += empty;
        }
        require(padding == W, "missing lanes");
    }
}

#ifdef __AVX512F__
constexpr bool single = true;
#else
constexpr bool single = false;
#endif

template <int W>
void exercise(const Panel& d, int threads, int largest, bool fault_test = false) {
    const auto& p = d.p;
    const auto& g = d.g;
    Config cfg = d.cfg;
    cfg.threads = threads;
    const int m = g.m, L = g.L;
    const int parts = std::min(static_cast<int>(g.row_bounds.size()) - 1, (4 * m + L) / m);
    const auto bounds = balanced_bounds(g.row_ptr.data(), L, parts);
    const auto hints = position_hints(g, cfg.prefetch_cells, W);
    const Team team(threads, cfg.hooks, 8 * cfg.blocks);
    Work before, after;
    allocate(before, g, W, 0x69);
    allocate(after, g, W, 0xa5);
    // Reuse both arenas, including a 6 + 5 pair with a different origin.
    for (int step = 0; step < W + (W == 8 ? 2 : 0); ++step) {
        const int col0 = step == W + 1 ? 6 : 0;
        const int width = step < W ? step + 1 : (col0 == 0 ? 6 : 5);
        const double* col[W] = {};
        double origin[W] = {};
        for (int w = 0; w < width; ++w) {
            col[w] = p.columns[col0 + w];
            origin[w] = col[w][0];
        }
        ++cases;
        const auto caller = rhs::controls();
        reference<W>(p, cfg, g, team, bounds, col, width, origin, hints, before);
        const auto plan = rhs::plan(p, cfg, g, W, width, parts, threads, hints);
        const int count = std::max(1, std::min((width + 1) / 2, threads / parts));
        const int expected = count > 1 || single ? count : 0;
        require(plan.groups == expected, "group count");
        if (expected) {
            require(plan.largest == largest, "effect order");
            if (expected == 3 && width >= 7) {
                require(plan.slice[0].width == width - 4 && plan.slice[1].first == width - 4 &&
                        plan.slice[2].first == width - 2 && plan.slice[1].base == 4 && plan.slice[2].base == 6,
                        "three groups of seven or eight columns");
            }
            if (g.merged) require(!plan.ahead, "merged hint");
            if (fault_test) {
                require(plan.ahead == g.cc[largest] + cfg.prefetch_cells, "permuted hint");
                ++ahead;
            }
        }
        Report report;
        const bool used = rhs::run(p, cfg, g, team, after, report, col0, width, W, bounds, col, origin, hints, "unit");
        require(used == (expected != 0) && report.rhs_groups_used == used, "actual route");
        if (used) ++active[expected];
        else {
            ++fallback;
            reference<W>(p, cfg, g, team, bounds, col, width, origin, hints, after);
        }
        compare<W>(before, after, width, parts, m, plan);
        require(caller.matches(rhs::controls()), "caller controls");

        if (!fault_test || width != 7) continue;
        Config off = cfg;
        off.rhs_groups = false;
        Report off_report;
        require(!rhs::run(p, off, g, team, after, off_report, col0, width, W, bounds, col, origin, hints, "unit")
                && !off_report.rhs_groups_used, "disabled");
        Problem excluded = p;
        excluded.weights = p.columns[0];
        require(!rhs::plan(excluded, cfg, g, W, width, parts, threads, hints).groups, "weights");
        Effects effects;
        excluded.weights = nullptr;
        excluded.effects = &effects;
        require(!rhs::plan(excluded, cfg, g, W, width, parts, threads, hints).groups, "recovery");
        if (!used) continue;
        // Reject every unit in the first region, then every unit of the
        // reduction alone. Finally check both regions with no rejection.
        for (int reject : {0, 1, 2}) {
            struct Observations {
                int opened = 0, closed = 0;
                std::atomic<int> parts{0}, reductions{0};
            } seen;
            Hooks hooks;
            hooks.context = &seen;
            hooks.begin = [](void* context, int) { ++static_cast<Observations*>(context)->opened; };
            hooks.observe = [](void* context) {
                auto& s = *static_cast<Observations*>(context);
                if (s.opened == 1) ++s.parts;
                else ++s.reductions;
            };
            hooks.end = [](void* context) { ++static_cast<Observations*>(context)->closed; };
            const Team watched(threads, hooks, 8 * cfg.blocks);
            const auto compatible = [caller, reject](bool combining, int) {
                auto wanted = caller;
                if (reject == static_cast<int>(combining)) wanted.mxcsr ^= 0x40U;
                return wanted.matches(rhs::controls());
            };
            const bool ok = rhs::build(p, g, watched, plan, W, bounds, col, origin, hints, after, compatible);
            require(ok == (reject == 2), "whole region rejection");
            require(seen.opened == (reject == 0 ? 1 : 2) && seen.closed == seen.opened, "observation regions");
            require((seen.parts > 0) == (reject != 0) && seen.parts <= threads, "observed RHS work");
            require((seen.reductions > 0) == (reject == 2) && seen.reductions <= threads, "observed reduction work");
            if (!ok) reference<W>(p, cfg, g, team, bounds, col, width, origin, hints, after);
            compare<W>(before, after, width, parts, m, ok ? plan : rhs::Plan{});
        }
        for (bool join : {false, true}) {
            // Mismatch the expected control for one task, without writing
            // any thread's FP environment. Repeat the entire original pass.
            const auto compatible = [caller, join](bool combining, int unit) {
                auto wanted = caller;
                if (combining == join && unit == 0) wanted.mxcsr ^= 0x40U;
                return wanted.matches(rhs::controls());
            };
            require(!rhs::build(p, g, team, plan, W, bounds, col, origin, hints, after, compatible), "partial acceptance");
            reference<W>(p, cfg, g, team, bounds, col, width, origin, hints, after);
            compare<W>(before, after, width, parts, m, {});
            ++fp_retries;
        }
    }
}
// The host controller of the CUDA tier (29dec2026), stopped at its first product: what its RHS pass left, and the
// residual and the direction that it starts from, with the groups and with its original pass.
struct FirstProduct {
    template <int W>
    void apply(const Geometry&, const Team&, const double*, double*, double*, Work&) { throw *this; }
    template <int W>
    void apply_replacement(const Geometry&, const Team&, const double*, double*, double*, Work&) { throw *this; }
};
int controllers = 0;

template <int W>
void controller(const Panel& d, int threads) {
    const auto& g = d.g;
    Problem p = d.p;
    double* none[11] = {};
    p.residuals = none;
    Config cfg = d.cfg;
    cfg.threads = threads;
    const Team team(threads, cfg.hooks, 8 * cfg.blocks);
    const std::size_t m = g.m;
    const int parts = std::min(static_cast<int>(g.row_bounds.size()) - 1, (4 * g.m + g.L) / g.m);
    for (int width = W; width > W / 2; --width) {
        Work work[2];
        Report report[2];
        for (int grouped : {0, 1}) {
            cfg.rhs_groups = grouped;
            allocate(work[grouped], g, W, grouped ? 0xa5 : 0x69);
            work[grouped].units.allocate((m / kVectorUnit + 1U) * 8U * W);
            work[grouped].prefetch_cells = cfg.prefetch_cells;
            report[grouped].columns.assign(p.cols, ColumnReport{});
            FirstProduct product;
            int steps = 0;
            bool probed = false;
            try {
                hdfe::reduced_cuda_controller::run_group<W, false>(p, cfg, g, team, work[grouped], 0, width,
                    report[grouped], product, 0, &steps, &probed);
            } catch (const FirstProduct&) {}
        }
        const int count = std::max(1, std::min((width + 1) / 2, threads / parts));
        require(!report[0].rhs_groups_used && report[1].rhs_groups_used == (count > 1 || single), "controller route");
        const auto same = [&](const Buffer<double>& a, const Buffer<double>& b, std::size_t from, std::size_t size) {
            return !std::memcmp(a.data() + from, b.data() + from, size * sizeof(double));
        };
        require(same(work[0].vbar, work[1].vbar, 0, work[0].vbar.size()), "controller means");
        require(same(work[0].corr, work[1].corr, 0, work[0].corr.size()), "controller corrections");
        require(same(work[0].g, work[1].g, 0, m * W), "controller g");
        require(same(work[0].stats, work[1].stats, 0, static_cast<std::size_t>(parts) * kStats * W), "controller statistics");
        require(same(work[0].arena, work[1].arena, m * W, 2 * m * W), "controller residual and direction");
        ++controllers;
    }
}
}  // namespace
#endif

int main() {
#if RPCG_RHS_GROUPS
    omp_set_dynamic(0);
    const int threads = std::min({8, omp_get_num_procs(), omp_get_thread_limit()});
    if (threads < 2 && !single) {
        std::puts("SKIP grouped RHS needs two workers without AVX-512");
        return 77;
    }
    for (int effects : {1, 2, 3})
        for (int largest = 0; largest < effects; ++largest)
            for (bool sorted : {false, true})
                for (bool merged : {false, true})
                    for (int parts : {1, 2, 4}) {
                        Panel d(effects, largest, sorted, merged, parts, threads);
                        exercise<1>(d, threads, largest);
                        exercise<2>(d, threads, largest);
                        exercise<4>(d, threads, largest);
                        exercise<8>(d, threads, largest);
                        controller<1>(d, threads);
                        controller<2>(d, threads);
                        controller<4>(d, threads);
                        controller<8>(d, threads);
                    }
    const Panel wide(3, 2, false, false, 1, threads, true);
    for (int t = 1; t <= std::min(4, threads); ++t) exercise<8>(wide, t, 2, t == std::min(4, threads));
    require((active[1] > 0) == single && (single || fallback > 0), "single-group ISA guard");
    for (int groups = 2; groups <= std::min(4, threads); ++groups)
        require(active[groups] > 0, "missing active group count");
    require(ahead > 0 && fp_retries == 2, "hint or retry missing");
    std::printf("RHS_GROUPS_PASS cases=%d active=%d,%d,%d,%d fallback=%d fp_retries=%d controllers=%d\n",
                cases, active[1], active[2], active[3], active[4], fallback, fp_retries, controllers);
    return 0;
#else
    std::puts("SKIP grouped RHS unavailable on this target");
    return 77;
#endif
}
