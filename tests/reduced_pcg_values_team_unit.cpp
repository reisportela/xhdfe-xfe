// G1 (perf/g1-joint-values-20261204; Verifications/g1_montagem_valores_20261204/promocao/): the values pass of
// the joint factor on the fit's team (FactorEscalation::set_team, src/reduced_schur_escalation.cpp), against the
// serial assembly of the unit level (assemble()), on synthetic designs only:
//   1. bits: the triangle (p, i, x) that build() keeps equals assemble()'s, bit for bit, with teams of 1, 2, 3, 8,
//      24 and 48 and without a team; the counters: the team the region formed equals the observer's team, the
//      workers that computed a live column equal the observer's active workers, the areas reserved equal the
//      request (memory unlimited), at most one part per live column is handed out;
//   2. a team the runtime forms smaller than the request (max-active-levels 0 in this process; a thread limit of
//      3 in a child process): the same bits, the team counter and the observer at the formed team, the areas at
//      the request;
//   3. a reservation of the team's areas that fails (the aligned operator new below throws std::bad_alloc on the
//      n-th allocation of the values step): fewer workers or the serial path, the same bits, nothing left held;
//   4. inside an active parallel region: the serial path, no region of the pass, the same bits;
//   5. a larger machine (the deterministic chunk target at 200 processors): more parts, the same bits;
//   6. few live columns among many inactive levels: no worker counted without a live column;
//   7. negative control: the same team path with the order of accumulation inside every column swapped (the
//      eliminated effect's levels reversed, so its segments are added in the opposite order) fails the
//      comparison of 1, on entries whose normalisation is unchanged, while the pattern stays the same;
//   8. XHDFE_REDUCED_PCG_JOINT_VALUES_PARALLEL=0, which is read once per process (a child process): the serial
//      path at every team size, the same bits.
// Every build stops at the order step (EscalationRequest::fail_at), once the triangle is kept: the factor's steps
// are not what this test is about (tests/reduced_pcg_joint_unit.cpp), and on the larger designs their fill makes
// the numeric factor the whole cost of a build.
// POSIX only (the children are spawned; Buffer takes posix_memalign on Apple targets, where 3 is not run).
// Prints VALUES_TEAM_UNIT PASS <checks> checks, 0 failures.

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
#include <vector>

#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#if defined(_OPENMP)
#include <omp.h>
#endif

extern char** environ;

// ---------------------------------------------------------------------------------------------------------------
// The aligned operator new of the program: counts the blocks held and, while the values step is armed (the step
// observer below), counts its allocations and throws std::bad_alloc on the chosen one. Buffer::allocate takes its
// blocks here on every target but Apple's.
namespace {
std::atomic<long long> g_held{0};      // aligned blocks held
std::atomic<bool> g_window{false};     // inside the values step
std::atomic<long long> g_seen{0};      // aligned allocations of the values step
std::atomic<long long> g_fail_at{0};   // the one that fails (1-based; 0: none)
std::atomic<long long> g_injected{0};  // failures thrown

void* aligned_block(std::size_t bytes, std::size_t alignment, bool may_fail) {
    if (may_fail && g_window.load()) {
        const long long k = ++g_seen;
        if (k == g_fail_at.load()) {
            ++g_injected;
            throw std::bad_alloc();
        }
    }
    void* p = nullptr;
    if (posix_memalign(&p, std::max(alignment, sizeof(void*)), bytes != 0 ? bytes : 1) != 0 || p == nullptr)
        throw std::bad_alloc();
    ++g_held;
    return p;
}

void release_block(void* p) noexcept {
    if (p == nullptr) return;
    --g_held;
    std::free(p);
}
}  // namespace

void* operator new(std::size_t bytes, std::align_val_t a) { return aligned_block(bytes, static_cast<std::size_t>(a), true); }
void* operator new[](std::size_t bytes, std::align_val_t a) { return aligned_block(bytes, static_cast<std::size_t>(a), true); }
void* operator new(std::size_t bytes, std::align_val_t a, const std::nothrow_t&) noexcept {
    try {
        return aligned_block(bytes, static_cast<std::size_t>(a), false);
    } catch (...) {
        return nullptr;
    }
}
void* operator new[](std::size_t bytes, std::align_val_t a, const std::nothrow_t&) noexcept {
    try {
        return aligned_block(bytes, static_cast<std::size_t>(a), false);
    } catch (...) {
        return nullptr;
    }
}
void operator delete(void* p, std::align_val_t) noexcept { release_block(p); }
void operator delete[](void* p, std::align_val_t) noexcept { release_block(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { release_block(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { release_block(p); }
void operator delete(void* p, std::align_val_t, const std::nothrow_t&) noexcept { release_block(p); }
void operator delete[](void* p, std::align_val_t, const std::nothrow_t&) noexcept { release_block(p); }

namespace {

namespace rp = hdfe::reduced_pcg;
namespace re = hdfe::reduced_pcg::escalation;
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

const int kTeams[] = {1, 2, 3, 8, 24, 48};

// ---------------------------------------------------------------------------------------------------------------
// Designs: the P2a systems of the bit gate and four larger ones (at least 384 reduced levels, so that every part
// of the values pass is used).

// A worker-firm-year panel: workers with 4 to 8 rows in consecutive years out of 12 and a home firm, left with
// probability `mobility`; with `repeat`, every third row twice (cells with multiplicities, merged geometry).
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

// Individuals with one row per year (10 years) at a random firm: the dense block of years first in the reduced
// order, as in liu_g1_50.
Design liu_like(unsigned seed, int individuals, int firms) {
    Design d;
    d.name = "liu_like";
    d.codes.assign(3, {});
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<int> fd(0, firms - 1);
    for (int w = 0; w < individuals; ++w)
        for (int t = 0; t < 10; ++t) {
            d.codes[0].push_back(w);
            d.codes[1].push_back(t);
            d.codes[2].push_back(fd(rng));
        }
    d.levels = {individuals, 10, firms};
    d.force_merge = 0;
    return escalation_designs::finish(d);
}

// Every firm keeps its own workers (all their rows there: a structurally null level once the worker effect is
// eliminated) but `live_firms` in the middle of the range, which share movers (a chain and random pairs): a few
// live columns among many inactive levels.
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

std::vector<Design> all_designs() {
    using namespace escalation_designs;
    std::vector<Design> out = {star(40),          chain(200),       k4_chain(30),   subdivided_kn(12),
                               multiway(7U, 300), nested(11U, 400), disconnected(), null_levels(5U),
                               panel(3U, 600, 40, 0.3, 0), panel(4U, 600, 40, 0.3, 1), panel(9U, 800, 50, 0.25, 0)};
    out.push_back(medium_panel(20261205U, 40000, 8000, 0.3, false));
    out.push_back(medium_panel(20261206U, 40000, 8000, 0.3, true));
    out.push_back(liu_like(20261207U, 20000, 2000));
    out.push_back(stayers(20261208U, 3000, 6, 2));
    return out;
}

// The same design with the eliminated effect's levels in the opposite order: the same matrix, its segments added in
// the opposite order inside every column.
Design reversed(const Design& d) {
    Design r = d;
    r.name = d.name + "_reversed";
    const int e = d.eliminated;
    const int top = d.levels[static_cast<std::size_t>(e)] - 1;
    for (int& code : r.codes[static_cast<std::size_t>(e)]) code = top - code;
    return r;
}

// ---------------------------------------------------------------------------------------------------------------
// Geometry and builds, as the bit gate (Verifications/g1_montagem_valores_20261204/candidata/portoes/).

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

void ob_begin(void* c, int team) { static_cast<hdfe::detail::ParallelWorkObserver*>(c)->begin_region(team); }
void ob_observe(void* c) { static_cast<hdfe::detail::ParallelWorkObserver*>(c)->observe_work(); }
void ob_end(void* c) { static_cast<hdfe::detail::ParallelWorkObserver*>(c)->end_region(); }

// The step observer of the engine: opens the injection window at the values step's admission and closes it at the
// next step's (the count of the values step stays readable).
void arm(void* fail_at, rp::EscalationStep step, std::size_t) {
    if (step == rp::EscalationStep::Values) {
        g_seen = 0;
        g_fail_at = *static_cast<const long long*>(fail_at);
        g_window = true;
    } else {
        g_window = false;
        g_fail_at = 0;
    }
}

struct Built {
    bool ok = false;
    re::Status status = re::Status::None;
    rp::EscalationStep step = rp::EscalationStep::None;
    std::string reason;
    bool values_ran = false;
    int team = 0, workers = 0, areas = 0, units = 0, live = 0;
    std::size_t bytes = 0, room = 0;
    int observer_team = 0, observer_workers = 0;
    long long seen = 0, injected = 0, held_after = 0;
    re::UpperCsc a;
};

// threads 0: no set_team (the unit tests' engine); fail_at > 0: the injection.
Built build(const rp::internal::Geometry& g, int threads, long long fail_at = 0) {
    Built out;
    const long long held_before = g_held.load();
    const long long injected_before = g_injected.load();
    g_seen = 0;
    {
        hdfe::detail::ParallelWorkObserver observer;
        rp::Hooks hooks;
        hooks.context = &observer;
        hooks.begin = ob_begin;
        hooks.observe = ob_observe;
        hooks.end = ob_end;
        re::FactorEscalation e;
        e.keep_assembly(true);
        if (threads > 0) e.set_team(threads, hooks);
        e.set_step_observer(arm, &fail_at);
        rp::EscalationRequest req;
        req.lanes = 2;
        req.paid_passes = 0;
        req.guard = false;
        req.steps_left = 100;
        req.memory_budget = std::numeric_limits<std::size_t>::max();
        req.memory_used = 0;
        req.fail_at = static_cast<int>(rp::EscalationStep::Order);
        out.ok = e.build(g, req);
        g_window = false;
        g_fail_at = 0;
        out.seen = g_seen.load();
        out.injected = g_injected.load() - injected_before;
        out.status = e.status();
        out.step = e.step();
        out.reason = e.reason();
        for (const re::StepRecord& r : e.steps())
            if (r.step == rp::EscalationStep::Values) out.values_ran = r.ran;
        out.team = e.values_team();
        out.workers = e.values_workers();
        out.areas = e.values_areas();
        out.units = e.values_units();
        out.live = e.sizes().live;
        out.bytes = e.values_bytes();
        out.room = e.values_room();
        out.observer_team = observer.max_team_size();
        out.observer_workers = observer.active_workers();
        out.a = e.assembly();
    }
    out.held_after = g_held.load() - held_before;
    return out;
}

bool same(const re::UpperCsc& a, const re::UpperCsc& b) {
    return a.n == b.n && a.p == b.p && a.i == b.i && a.x.size() == b.x.size() &&
           (a.x.empty() || std::memcmp(a.x.data(), b.x.data(), a.x.size() * sizeof(double)) == 0);
}

std::uint64_t digest(const re::UpperCsc& a) {
    std::uint64_t h = 1469598103934665603ULL;
    auto add = [&h](const void* data, std::size_t bytes) {
        const unsigned char* c = static_cast<const unsigned char*>(data);
        for (std::size_t k = 0; k < bytes; ++k) {
            h ^= c[k];
            h *= 1099511628211ULL;
        }
    };
    add(&a.n, sizeof(a.n));
    add(a.p.data(), a.p.size() * sizeof(long long));
    add(a.i.data(), a.i.size() * sizeof(int));
    add(a.x.data(), a.x.size() * sizeof(double));
    return h;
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

// The team the pass's region forms: none below two areas (the serial path); one thread when a single part is
// handed out or no level may be active; otherwise the areas, up to the thread limit.
int expected_team(int areas, int units) {
    if (areas < 2) return 1;
    if (units < 2 || active_levels() < 1) return 1;
    return std::min(areas, thread_limit());
}

struct Case {
    Design d;
    std::unique_ptr<Geo> s;
    re::UpperCsc ref;  // assemble(): the serial path of the unit level
    std::uint64_t ref_digest = 0;
    Built base;        // build() without a team
};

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
        c.ref = re::assemble(c.s->g, re::Constants().delta).a;
        c.ref_digest = digest(c.ref);
        c.base = build(c.s->g, 0);
        CHECK(c.base.values_ran, "%s: the values step did not run", c.d.name.c_str());
        CHECK(same(c.base.a, c.ref), "%s: build() without a team differs from assemble()", c.d.name.c_str());
        CHECK(c.base.team == 1 && c.base.workers == 1 && c.base.areas == 0 && c.base.units == 0 && c.base.bytes == 0,
              "%s: counters of the serial path %d %d %d %d %zu", c.d.name.c_str(), c.base.team, c.base.workers,
              c.base.areas, c.base.units, c.base.bytes);
        std::printf("DESIGN %-17s rows=%d m=%d live=%d nnz=%zu status=%s step=%s reason=%s digest=%016llx\n",
                    c.d.name.c_str(), c.d.n, c.s->g.m, c.base.live, c.ref.x.size(), re::status_name(c.base.status),
                    rp::escalation_step_name(c.base.step), c.base.reason.c_str(),
                    static_cast<unsigned long long>(c.ref_digest));
    }
    std::fflush(stdout);
    return cases;
}

// The same decision as the build without a team, the same triangle as assemble().
void check_same(const Case& c, const Built& b, const char* what, int t) {
    CHECK(b.values_ran, "%s %s t=%d: the values step did not run", c.d.name.c_str(), what, t);
    CHECK(b.status == c.base.status && b.step == c.base.step && b.reason == c.base.reason,
          "%s %s t=%d: decision %s/%s/%s against %s/%s/%s", c.d.name.c_str(), what, t, re::status_name(b.status),
          rp::escalation_step_name(b.step), b.reason.c_str(), re::status_name(c.base.status),
          rp::escalation_step_name(c.base.step), c.base.reason.c_str());
    CHECK(same(b.a, c.ref), "%s %s t=%d: the triangle differs from the serial assembly", c.d.name.c_str(), what, t);
    CHECK(b.held_after == 0, "%s %s t=%d: %lld aligned blocks left held", c.d.name.c_str(), what, t, b.held_after);
}

// The counters of a pass that ran on the team, with `areas` reserved.
void check_team(const Case& c, const Built& b, const char* what, int t, int areas) {
    const int formed = expected_team(areas, b.units);
    CHECK(b.areas == areas, "%s %s t=%d: areas %d, expected %d", c.d.name.c_str(), what, t, b.areas, areas);
    CHECK(b.units >= 1 && b.units <= b.live, "%s %s t=%d: units %d for %d live columns", c.d.name.c_str(), what, t,
          b.units, b.live);
    CHECK(b.team == formed, "%s %s t=%d: team %d, expected the formed team %d", c.d.name.c_str(), what, t, b.team,
          formed);
    CHECK(b.observer_team == b.team, "%s %s t=%d: observer team %d, counter %d", c.d.name.c_str(), what, t,
          b.observer_team, b.team);
    CHECK(b.workers >= 1 && b.workers <= std::min(b.team, b.units),
          "%s %s t=%d: workers %d for team %d and %d units", c.d.name.c_str(), what, t, b.workers, b.team, b.units);
    CHECK(b.observer_workers == b.workers, "%s %s t=%d: observer workers %d, counter %d", c.d.name.c_str(), what, t,
          b.observer_workers, b.workers);
    CHECK(b.bytes > 0 && b.bytes <= b.room, "%s %s t=%d: bytes %zu, room %zu", c.d.name.c_str(), what, t, b.bytes,
          b.room);
}

// The counters of the serial path, which forms no region.
void check_serial(const Case& c, const Built& b, const char* what, int t) {
    CHECK(b.team == 1 && b.workers == 1 && b.areas == 0 && b.units == 0 && b.bytes == 0,
          "%s %s t=%d: serial counters %d %d %d %d %zu", c.d.name.c_str(), what, t, b.team, b.workers, b.areas,
          b.units, b.bytes);
    CHECK(b.observer_team == 1 && b.observer_workers == 1, "%s %s t=%d: observer %d/%d without a region",
          c.d.name.c_str(), what, t, b.observer_team, b.observer_workers);
}

void line(const char* section, const Case& c, int t, const Built& b) {
    std::printf("%s %-17s t=%-2d team=%-2d workers=%-2d areas=%-2d units=%-4d live=%-6d observer=%d/%d bytes=%zu "
                "same=%d\n",
                section, c.d.name.c_str(), t, b.team, b.workers, b.areas, b.units, b.live, b.observer_team,
                b.observer_workers, b.bytes, same(b.a, c.ref) ? 1 : 0);
}

// ---------------------------------------------------------------------------------------------------------------

void section_bits(const std::vector<Case>& cases) {
    for (const Case& c : cases) {
        if (!c.s->ok) continue;
        for (const int t : kTeams) {
            const Built b = build(c.s->g, t);
            check_same(c, b, "team", t);
            if (t < 2)
                check_serial(c, b, "team", t);
            else
                check_team(c, b, "team", t, t);
            line("TEAM", c, t, b);
        }
    }
}

// max-active-levels 0: every region of one thread, whatever the request.
void section_reduced(const std::vector<Case>& cases) {
#if defined(_OPENMP)
    const int previous = omp_get_max_active_levels();
    omp_set_max_active_levels(0);
    for (const Case& c : cases) {
        if (!c.s->ok) continue;
        for (const int t : {8, 48}) {
            const Built b = build(c.s->g, t);
            check_same(c, b, "levels0", t);
            check_team(c, b, "levels0", t, t);
            CHECK(b.team == 1 && b.observer_team == 1 && b.workers == 1, "%s levels0 t=%d: team %d observer %d",
                  c.d.name.c_str(), t, b.team, b.observer_team);
            line("REDUCED", c, t, b);
        }
    }
    omp_set_max_active_levels(previous);
#else
    (void)cases;
    std::printf("NOT_RUN reduced team: no OpenMP\n");
#endif
}

// The n-th aligned allocation of the values step fails: three per worker (spa, mark, touched).
void section_injection(const std::vector<Case>& cases) {
#if defined(RPCG_BUFFER_POSIX_MEMALIGN)
    (void)cases;
    std::printf("NOT_RUN injection: Buffer takes posix_memalign on this target\n");
#else
    const int t = 8;
    struct Failure {
        long long at;
        int areas;  // the workers left with their three areas
    };
    const Failure failures[] = {{1, 0}, {2, 0}, {3, 0}, {4, 1}, {6, 1}, {7, 2}, {17, 5}, {24, 7}, {25, 8}};
    for (const Case& c : cases) {
        if (!c.s->ok) continue;
        if (c.d.name != "panel_merged" && c.d.name != "medium_unmerged" && c.d.name != "liu_like") continue;
        for (const Failure& f : failures) {
            const Built b = build(c.s->g, t, f.at);
            check_same(c, b, "inject", t);
            const bool fired = f.at <= 3 * t;
            CHECK(b.injected == (fired ? 1 : 0), "%s inject at %lld: %lld failures thrown", c.d.name.c_str(), f.at,
                  b.injected);
            CHECK(b.seen == (fired ? f.at : 3LL * t), "%s inject at %lld: %lld allocations in the step",
                  c.d.name.c_str(), f.at, b.seen);
            if (f.areas < 2)
                check_serial(c, b, "inject", t);
            else
                check_team(c, b, "inject", t, f.areas);
            std::printf("INJECT %-17s at=%-2lld injected=%lld allocations=%lld areas=%d team=%d workers=%d same=%d "
                        "held=%lld\n",
                        c.d.name.c_str(), f.at, b.injected, b.seen, b.areas, b.team, b.workers, same(b.a, c.ref) ? 1 : 0,
                        b.held_after);
        }
    }
#endif
}

// The build called from one thread of an active region of two.
void section_nested(const std::vector<Case>& cases) {
#if defined(_OPENMP)
    for (const Case& c : cases) {
        if (!c.s->ok) continue;
        Built b;
        int active = 0, team = 0;
#pragma omp parallel num_threads(2)
        {
#pragma omp master
            {
                active = omp_in_parallel() ? 1 : 0;
                team = omp_get_num_threads();
                b = build(c.s->g, 8);
            }
        }
        CHECK(active == 1 && team == 2, "%s nested: the outer region was not active (%d, %d threads)",
              c.d.name.c_str(), active, team);
        check_same(c, b, "nested", 8);
        check_serial(c, b, "nested", 8);
        line("NESTED", c, 8, b);
    }
#else
    (void)cases;
    std::printf("NOT_RUN nested: no OpenMP\n");
#endif
}

// A machine of 200 processors: the parts follow the deterministic chunk target (8 x 200), never the team.
void section_capacity(const std::vector<Case>& cases) {
    for (const Case& c : cases) {
        if (!c.s->ok) continue;
        if (c.d.name != "medium_unmerged" && c.d.name != "liu_like") continue;
        const Built small = build(c.s->g, 24);
        Built large;
        {
            hdfe::detail::ScopedDeterministicParallelCapacity capacity(200);
            large = build(c.s->g, 24);
        }
        check_same(c, large, "capacity200", 24);
        check_team(c, large, "capacity200", 24, 24);
        CHECK(small.units <= 384 && large.units > 384 && large.units > small.units,
              "%s capacity: %d units at 48 processors, %d at 200", c.d.name.c_str(), small.units, large.units);
        std::printf("CAPACITY %-17s units_48=%d units_200=%d same=%d\n", c.d.name.c_str(), small.units, large.units,
                    same(large.a, c.ref) ? 1 : 0);
    }
}

// Few live columns among many inactive levels: the team forms, only the workers with a live column count.
void section_inactive(const std::vector<Case>& cases) {
    for (const Case& c : cases) {
        if (!c.s->ok || c.d.name != "stayers") continue;
        CHECK(c.base.live < 48 && c.s->g.m > 384, "stayers: %d live of %d levels", c.base.live, c.s->g.m);
        const Built b = build(c.s->g, 48);
        check_same(c, b, "inactive", 48);
        check_team(c, b, "inactive", 48, 48);
        CHECK(b.workers <= b.live && b.units <= b.live && b.team > b.live,
              "stayers: team %d, %d workers and %d units for %d live columns", b.team, b.workers, b.units, b.live);
        line("INACTIVE", c, 48, b);
    }
}

// Negative control: the triangle of the reversed design is compared with the original's by the check of
// section_bits. Its pattern is the same; where the normalisation of both ends is the same (rho, from the
// diagonal, whose sums also follow the segments), a difference can only come from the order of accumulation.
void section_negative(const std::vector<Case>& cases) {
    long long order_only = 0;
    int flagged = 0, tried = 0;
    for (const Case& c : cases) {
        if (!c.s->ok) continue;
        if (c.d.name != "medium_unmerged" && c.d.name != "medium_merged" && c.d.name != "liu_like" &&
            c.d.name != "multiway" && c.d.name != "nested")
            continue;
        const Design rd = reversed(c.d);
        const std::unique_ptr<Geo> rs = geometry(rd);
        CHECK(rs->ok && rs->g.m == c.s->g.m, "%s: reversed geometry", c.d.name.c_str());
        if (!rs->ok || rs->g.m != c.s->g.m) continue;
        ++tried;
        const re::Assembly orig = re::assemble(c.s->g, re::Constants().delta);
        const re::Assembly rev = re::assemble(rs->g, re::Constants().delta);
        const Built b = build(rs->g, 8);
        CHECK(same(b.a, rev.a), "%s reversed: its own team path differs from its serial assembly", c.d.name.c_str());
        CHECK(b.a.n == c.ref.n && b.a.p == c.ref.p && b.a.i == c.ref.i, "%s reversed: the pattern changed",
              c.d.name.c_str());
        if (!(b.a.n == c.ref.n && b.a.p == c.ref.p && b.a.i == c.ref.i)) continue;
        const bool detected = !same(b.a, c.ref);
        flagged += detected ? 1 : 0;
        std::vector<char> rho_same(static_cast<std::size_t>(c.ref.n), 0);
        int rho_equal = 0;
        for (int li = 0; li < c.ref.n; ++li) {
            rho_same[static_cast<std::size_t>(li)] =
                std::memcmp(&orig.rho[static_cast<std::size_t>(li)], &rev.rho[static_cast<std::size_t>(li)],
                            sizeof(double)) == 0;
            rho_equal += rho_same[static_cast<std::size_t>(li)];
        }
        long long off = 0, both = 0, differ = 0, differ_both = 0;
        double worst = 0.0;
        for (int j = 0; j < c.ref.n; ++j)
            for (long long q = c.ref.p[static_cast<std::size_t>(j)]; q < c.ref.p[static_cast<std::size_t>(j) + 1U];
                 ++q) {
                const int k = c.ref.i[static_cast<std::size_t>(q)];
                if (k == j) continue;
                ++off;
                const double x0 = c.ref.x[static_cast<std::size_t>(q)], x1 = b.a.x[static_cast<std::size_t>(q)];
                const bool eq = std::memcmp(&x0, &x1, sizeof(double)) == 0;
                const bool ends = rho_same[static_cast<std::size_t>(j)] && rho_same[static_cast<std::size_t>(k)];
                both += ends ? 1 : 0;
                differ += eq ? 0 : 1;
                differ_both += (!eq && ends) ? 1 : 0;
                // Normalised entries (the diagonal is 1 + delta): relative above 1, absolute below.
                if (!eq) worst = std::max(worst, std::fabs(x1 - x0) / std::max(std::fabs(x0), 1.0));
            }
        order_only += differ_both;
        CHECK(worst <= 1e-12, "%s reversed: a relative difference of %.3e is not a rounding", c.d.name.c_str(), worst);
        std::printf("NEGATIVE %-17s detected=%d off_diagonal=%lld differ=%lld rho_equal=%d/%d both_ends_equal=%lld "
                    "differ_with_equal_ends=%lld max_rel=%.3e\n",
                    c.d.name.c_str(), detected ? 1 : 0, off, differ, rho_equal, c.ref.n, both, differ_both, worst);
    }
    CHECK(tried == 5, "negative control: %d designs tried", tried);
    CHECK(flagged >= 3, "negative control: the comparison flagged the swapped order in %d designs", flagged);
    CHECK(order_only > 0, "negative control: no difference that only the order of accumulation explains");
}

// ---------------------------------------------------------------------------------------------------------------
// Children: the switch, and a thread limit of 3. Each one checks its own assemble() against the parent's digests.

int child(const std::string& mode, int argc, char** argv) {
    const std::vector<Case> cases = prepare();
    CHECK(static_cast<int>(cases.size()) == argc, "child %s: %d designs, %d digests", mode.c_str(),
          static_cast<int>(cases.size()), argc);
    for (int k = 0; k < std::min(argc, static_cast<int>(cases.size())); ++k)
        CHECK(std::strtoull(argv[k], nullptr, 16) == cases[static_cast<std::size_t>(k)].ref_digest,
              "child %s: %s assembles to another triangle in this process", mode.c_str(),
              cases[static_cast<std::size_t>(k)].d.name.c_str());
    if (mode == "switch-off") {
        const char* e = std::getenv("XHDFE_REDUCED_PCG_JOINT_VALUES_PARALLEL");
        CHECK(e != nullptr && std::strcmp(e, "0") == 0, "switch-off: the switch is not 0 in the child");
        for (const Case& c : cases) {
            if (!c.s->ok) continue;
            for (const int t : kTeams) {
                const Built b = build(c.s->g, t);
                check_same(c, b, "switch0", t);
                check_serial(c, b, "switch0", t);
                CHECK(b.seen == 0, "%s switch0 t=%d: %lld aligned allocations in the step", c.d.name.c_str(), t, b.seen);
                line("SWITCH0", c, t, b);
            }
        }
    } else if (mode == "thread-limit") {
        CHECK(thread_limit() == 3, "thread-limit: the limit is %d in the child", thread_limit());
        for (const Case& c : cases) {
            if (!c.s->ok) continue;
            for (const int t : {2, 3, 8, 24, 48}) {
                const Built b = build(c.s->g, t);
                check_same(c, b, "limit3", t);
                check_team(c, b, "limit3", t, t);
                CHECK(b.team <= 3 && (b.units < 2 || b.team == std::min(t, 3)),
                      "%s limit3 t=%d: team %d with a limit of 3", c.d.name.c_str(), t, b.team);
                line("LIMIT3", c, t, b);
            }
        }
    } else {
        CHECK(false, "unknown child mode %s", mode.c_str());
    }
    std::printf("VALUES_TEAM_CHILD %s %s %d checks, %d failures\n", mode.c_str(), g_failures == 0 ? "PASS" : "FAIL",
                g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}

int spawn(const char* self, const std::string& mode, const std::vector<std::string>& set,
          const std::vector<std::string>& digests) {
    const char* drop[] = {"XHDFE_REDUCED_PCG_JOINT_VALUES_PARALLEL=", "OMP_THREAD_LIMIT=", "OMP_DYNAMIC=",
                          "OMP_MAX_ACTIVE_LEVELS="};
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
    args.insert(args.end(), digests.begin(), digests.end());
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
    const char* sw = std::getenv("XHDFE_REDUCED_PCG_JOINT_VALUES_PARALLEL");
    if (sw != nullptr && std::strcmp(sw, "0") == 0) {
        std::printf("VALUES_TEAM_UNIT FAIL: run without XHDFE_REDUCED_PCG_JOINT_VALUES_PARALLEL=0 (a child sets it)\n");
        return 1;
    }
#if defined(_OPENMP)
    omp_set_dynamic(0);
#endif
    std::printf("ENVIRONMENT thread_limit=%d max_active_levels=%d chunk_target=%d\n", thread_limit(), active_levels(),
                hdfe::detail::deterministic_chunk_target());
    const std::vector<Case> cases = prepare();
    section_bits(cases);
    section_reduced(cases);
    section_injection(cases);
    section_nested(cases);
    section_capacity(cases);
    section_inactive(cases);
    section_negative(cases);
#if defined(__linux__)
    const char* self = "/proc/self/exe";
#else
    const char* self = argv0;
#endif
    std::vector<std::string> digests;
    for (const Case& c : cases) {
        char hex[32];
        std::snprintf(hex, sizeof(hex), "%016llx", static_cast<unsigned long long>(c.ref_digest));
        digests.push_back(hex);
    }
    const int off = spawn(self, "switch-off", {"XHDFE_REDUCED_PCG_JOINT_VALUES_PARALLEL=0"}, digests);
    CHECK(off == 0, "the child with XHDFE_REDUCED_PCG_JOINT_VALUES_PARALLEL=0 ended with %d", off);
#if defined(_OPENMP)
    const int limit = spawn(self, "thread-limit", {"OMP_THREAD_LIMIT=3", "OMP_DYNAMIC=FALSE"}, digests);
    CHECK(limit == 0, "the child with OMP_THREAD_LIMIT=3 ended with %d", limit);
#else
    std::printf("NOT_RUN thread limit: no OpenMP\n");
#endif
    std::printf("VALUES_TEAM_UNIT %s %d checks, %d failures\n", g_failures == 0 ? "PASS" : "FAIL", g_checks,
                g_failures);
    return g_failures == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    // G2 (perf/g2-probe-pattern-20261206): this test is about the values pass alone, and its observer would also see
    // the regions of the probe's and the pattern's passes; those two stay in series here (read once per process, set
    // before any build, inherited by the children). tests/reduced_pcg_probe_pattern_team_unit.cpp covers them.
    // Package E (E1, 15dec2026): the probe's transpose on the team likewise.
    setenv("XHDFE_REDUCED_PCG_JOINT_PROBE_PARALLEL", "0", 1);
    setenv("XHDFE_REDUCED_PCG_JOINT_PATTERN_PARALLEL", "0", 1);
    setenv("XHDFE_REDUCED_PCG_JOINT_TRANSPOSE_PARALLEL", "0", 1);
    if (argc >= 3 && std::strcmp(argv[1], "--child") == 0) return child(argv[2], argc - 3, argv + 3);
    return parent(argv[0]);
}
