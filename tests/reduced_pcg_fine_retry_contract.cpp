// The one repetition on the coarse blocks (package D, item 2.5, 23 November 2026;
// pre-registered in round 05, rp::solve_with_coarse_retry, which the CPU adapter
// of src/reduced_schur_pcg.cpp calls in place of rp::solve). When an attempt that
// had taken a factor above 1 declines for memory, solve() runs once more with
// factor 1, from group zero, the first Report released, and only the second
// result is published. Acceptance tests (the second auditor's design, round 05,
// with his addition of round 08), each on a real allocation failure (the
// operator new replacements below), with one thread and 48 base blocks:
//   (a) ceiling   the counterexample of round 04: 524 288 rows, effects i / 4 and
//                 i mod 65 536, three columns; from the allocation of the work
//                 buffer `stats` on, one live byte less above those at the
//                 start of the attempt than a fit at factor 8 asks for
//                 (measured first; until 24dec2026 the constant 31 735 837 of
//                 round 04, which new fields in the structures of solve() left
//                 16 bytes short). Factor 1 is solved under the cap;
//                 an explicit factor 8 takes the finer blocks (proved: the
//                 declined attempt reports factor 8 and 384 blocks) and then
//                 declines for memory (rhs_bounds); with the repetition the fit
//                 completes, on the coarse blocks, with the bits of a fresh
//                 factor-1 run. The live bytes are measured from before the
//                 first attempt and the cap keeps applying through the
//                 repetition (round 09, E.6): nothing of the first attempt, its
//                 Report included, may be alive when the repetition starts.
//   (b) group 2   nine columns (two groups of columns) and 20 small levels: the
//                 rhs_bounds of the second group fails once in an attempt at
//                 factor 8: exactly one repetition, the residuals of every column
//                 equal byte for byte to a fresh factor-1 run, the same report
//                 (iterations, stop, tau and chat of every column) and the same
//                 value of a certificate measure computed from the residuals.
//   (c) automatic the automatic request (rp::kApplyFineAuto) on a panel whose
//                 operator cells reach the rule's threshold at factor 2
//                 (2 097 152 cells over 48 blocks): the rule chooses 2, the
//                 attempt takes 96 blocks, its rhs_bounds fails once, and the
//                 repetition gives the bits of a fresh factor-1 run.
//   (d) record     (round 09, A) the repetition's record is complete when the
//                 caller's `fresh` runs, before the second solve(), so that an
//                 exception where the repetition starts (Config::
//                 test_throw_retry_start) leaves it: the automatic request on the
//                 panel of (c), the first attempt declined for memory
//                 (Config::test_fine_memory): `fresh` sees the repetition with the
//                 first factor 2, its 96 blocks and the rule's factor 2, then the
//                 exception leaves solve_with_coarse_retry.
// Negative controls: the same test built against a copy of the header in which
// solve_with_coarse_retry returns the first report (the repetition disabled)
// must fail (a), (b) and (c); against a copy in which the first Report is not
// released before the repetition, it must fail the check that nothing of the
// first attempt is alive (round 09, E.6). On a build without the kernel of the
// segment pass the finer blocks never apply: the test prints FINE_RETRY_SKIP and
// returns 77, never a PASS.
// Synthetic data only.
//
// Build (one command line, from the repository root; no Eigen needed):
//   c++ -std=gnu++17 -O2 -march=native -fopenmp -I src
//       tests/reduced_pcg_fine_retry_contract.cpp src/reduced_schur_joint.cpp src/reduced_schur_runs.cpp
//       -o reduced_pcg_fine_retry_contract
// Prints FINE_RETRY_PASS with the number of checks, or FINE_RETRY_FAIL.

#include "reduced_schur_pcg.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <random>
#include <string>
#include <vector>

namespace meter {
constexpr int kMaxEvents = 1 << 16;
int kind[kMaxEvents];
std::size_t size[kMaxEvents];
int events = 0;

std::atomic<long long> live{0};
long long live_at_arm = 0;  // the live bytes when the attempt starts
bool armed = false;
int seen[2] = {0, 0};       // allocations of each kind so far in the attempt (0 plain, 1 aligned)
int fail_kind = -1;         // inject once: the fail_index-th allocation of fail_kind throws
int fail_index = -1;
int cap_from = -1;          // from the cap_from-th aligned allocation on, the live bytes above
long long cap = -1;         // live_at_arm may not exceed cap
long long peak = 0;         // the most live bytes above live_at_arm that an allocation asked for, over the attempt
long long peak_after = 0;   // and over the allocations that a cap from peak_from on would judge
int peak_from = -1;
int injected = 0;

inline void* allocate(std::size_t bytes, std::size_t align, int k) {
    if (armed) {
        const int index = seen[k]++;
        if (k == fail_kind && index == fail_index) {
            fail_kind = -1;  // once
            ++injected;
            throw std::bad_alloc();
        }
        const long long asked = live.load() - live_at_arm + static_cast<long long>(bytes);
        peak = std::max(peak, asked);
        if (peak_from >= 0 && seen[1] > peak_from) peak_after = std::max(peak_after, asked);
        if (cap >= 0 && cap_from >= 0 && seen[1] > cap_from &&
            live.load() - live_at_arm + static_cast<long long>(bytes) > cap) {
            ++injected;
            throw std::bad_alloc();
        }
    }
    const std::size_t header = std::max<std::size_t>(64, align);
    const std::size_t total = (bytes + 2 * header - 1) / header * header;
    void* base = std::aligned_alloc(header, total);
    if (base == nullptr) throw std::bad_alloc();
    char* block = static_cast<char*>(base) + header;
    std::memcpy(block - 8, &header, sizeof(header));
    std::memcpy(block - 16, &bytes, sizeof(bytes));
    live.fetch_add(static_cast<long long>(bytes));
    if (armed && events < kMaxEvents) {
        kind[events] = k;
        size[events] = bytes;
        ++events;
    }
    return block;
}

inline void* allocate_nothrow(std::size_t bytes, std::size_t align, int k) noexcept {
    try {
        return allocate(bytes, align, k);
    } catch (...) {
        return nullptr;
    }
}

inline void release(void* ptr) noexcept {
    if (ptr == nullptr) return;
    char* block = static_cast<char*>(ptr);
    std::size_t header = 0, bytes = 0;
    std::memcpy(&header, block - 8, sizeof(header));
    std::memcpy(&bytes, block - 16, sizeof(bytes));
    live.fetch_sub(static_cast<long long>(bytes));
    std::free(block - header);
}

// The start of an attempt: counts, events and the live baseline from here.
void arm() {
    events = 0;
    peak = peak_after = 0;
    seen[0] = seen[1] = 0;
    live_at_arm = live.load();
    armed = true;
}
}  // namespace meter

void* operator new(std::size_t s) { return meter::allocate(s, alignof(std::max_align_t), 0); }
void* operator new[](std::size_t s) { return meter::allocate(s, alignof(std::max_align_t), 0); }
void* operator new(std::size_t s, std::align_val_t a) { return meter::allocate(s, static_cast<std::size_t>(a), 1); }
void* operator new[](std::size_t s, std::align_val_t a) { return meter::allocate(s, static_cast<std::size_t>(a), 1); }
void* operator new(std::size_t s, const std::nothrow_t&) noexcept {
    return meter::allocate_nothrow(s, alignof(std::max_align_t), 0);
}
void* operator new[](std::size_t s, const std::nothrow_t&) noexcept {
    return meter::allocate_nothrow(s, alignof(std::max_align_t), 0);
}
void* operator new(std::size_t s, std::align_val_t a, const std::nothrow_t&) noexcept {
    return meter::allocate_nothrow(s, static_cast<std::size_t>(a), 1);
}
void* operator new[](std::size_t s, std::align_val_t a, const std::nothrow_t&) noexcept {
    return meter::allocate_nothrow(s, static_cast<std::size_t>(a), 1);
}
void operator delete(void* p) noexcept { meter::release(p); }
void operator delete[](void* p) noexcept { meter::release(p); }
void operator delete(void* p, std::size_t) noexcept { meter::release(p); }
void operator delete[](void* p, std::size_t) noexcept { meter::release(p); }
void operator delete(void* p, std::align_val_t) noexcept { meter::release(p); }
void operator delete[](void* p, std::align_val_t) noexcept { meter::release(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { meter::release(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { meter::release(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept { meter::release(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept { meter::release(p); }
void operator delete(void* p, std::align_val_t, const std::nothrow_t&) noexcept { meter::release(p); }
void operator delete[](void* p, std::align_val_t, const std::nothrow_t&) noexcept { meter::release(p); }

namespace {

namespace rp = hdfe::reduced_pcg;

int checks = 0;
int failures = 0;
void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok) {
        ++failures;
        std::printf("FAIL %s\n", what.c_str());
    }
}

struct Design {
    int n = 0;
    std::vector<std::vector<int>> codes;
    std::vector<int> levels;
    std::vector<std::vector<double>> cols;
};

// Rows i = 0 .. n-1, effects i / 4 and i mod `second` (no cell repeated), three
// random columns: the first effect is eliminated, the second remains, large.
Design quarters(unsigned seed, int n, int second) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> normal(0.0, 1.0);
    Design d;
    d.n = n;
    d.codes.assign(2, std::vector<int>(static_cast<std::size_t>(n)));
    d.levels = {n / 4, second};
    std::vector<double> a(static_cast<std::size_t>(n / 4)), b(static_cast<std::size_t>(second));
    for (double& v : a) v = normal(rng);
    for (double& v : b) v = normal(rng);
    std::vector<double> y(static_cast<std::size_t>(n)), x1(static_cast<std::size_t>(n)), x2(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        d.codes[0][static_cast<std::size_t>(i)] = i / 4;
        d.codes[1][static_cast<std::size_t>(i)] = i % second;
        x1[static_cast<std::size_t>(i)] = normal(rng);
        x2[static_cast<std::size_t>(i)] = 1.0e3 + normal(rng);
        y[static_cast<std::size_t>(i)] = a[static_cast<std::size_t>(i / 4)] + b[static_cast<std::size_t>(i % second)] +
                                         0.5 * x1[static_cast<std::size_t>(i)] + 0.3 * normal(rng);
    }
    d.cols = {y, x1, x2};
    return d;
}

// Worker-firm-year panel with `extra` regressors besides y: 2 to 8 rows per
// worker, a home firm and moves in a share of the rows; 20 years (small levels).
Design panel(unsigned seed, int workers, int firms, int extra) {
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<int> rows_dist(2, 8), firm_dist(0, firms - 1), start_dist(0, 12);
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    std::normal_distribution<double> normal(0.0, 1.0);
    Design d;
    d.codes.assign(3, {});
    d.levels = {workers, firms, 20};
    std::vector<double> wfe(static_cast<std::size_t>(workers)), ffe(static_cast<std::size_t>(firms));
    for (double& v : wfe) v = normal(rng);
    for (double& v : ffe) v = normal(rng);
    d.cols.assign(static_cast<std::size_t>(1 + extra), {});
    for (int u = 0; u < workers; ++u) {
        const int rows = rows_dist(rng), home = firm_dist(rng), start = start_dist(rng);
        for (int r = 0; r < rows; ++r) {
            const int firm = unit(rng) < 0.15 ? firm_dist(rng) : home;
            d.codes[0].push_back(u);
            d.codes[1].push_back(firm);
            d.codes[2].push_back(start + r);
            double fitted = wfe[static_cast<std::size_t>(u)] + ffe[static_cast<std::size_t>(firm)] + 0.01 * (start + r);
            for (int j = 1; j <= extra; ++j) {
                const double x = (j % 2 == 0 ? 1.0e3 : 0.0) + normal(rng);
                d.cols[static_cast<std::size_t>(j)].push_back(x);
                fitted += 0.1 * j * x;
            }
            d.cols[0].push_back(fitted + 0.3 * normal(rng));
        }
    }
    d.n = static_cast<int>(d.cols[0].size());
    return d;
}

struct Run {
    rp::Report rep;
    std::vector<std::vector<double>> res;
    rp::CoarseRetry retry;
    rp::CoarseRetry retry_at_fresh;          // the record as `fresh` saw it (round 09, A)
    long long retained_at_repetition = -1;   // live bytes above the baseline when the repetition starts
    int fresh_calls = 0;
    int iterated_first_group = 0;   // columns of the first group that iterated in the first attempt
    int iterated_second_group = 0;  // columns of the second group that iterated in the first attempt
    bool threw = false;
};

struct IterationSeen {
    std::vector<int> columns;  // iterations seen per column, first attempt only
    bool first_attempt = true;
};

void on_iteration(void* context, int column, int, double, double) {
    auto* seen = static_cast<IterationSeen*>(context);
    if (seen->first_attempt && column >= 0 && column < static_cast<int>(seen->columns.size())) ++seen->columns[static_cast<std::size_t>(column)];
}

// One fit through solve_with_coarse_retry (retry = true) or solve (retry =
// false), the meter armed once, at its start: the cap, when given, applies from
// the first attempt's cap_from-th aligned allocation on, through the repetition,
// to the live bytes above those before the first attempt (round 09, E.6: re-arming
// at the repetition would hide a first Report kept alive).
Run fit(const Design& d, rp::Config cfg, bool retry, int fail_kind = -1, int fail_index = -1, int cap_from = -1,
        long long cap = -1) {
    Run run;
    run.res.assign(d.cols.size(), std::vector<double>(static_cast<std::size_t>(d.n), 0.0));
    std::vector<const int*> codes;
    for (const auto& c : d.codes) codes.push_back(c.data());
    std::vector<const double*> cols;
    std::vector<double*> res;
    for (std::size_t c = 0; c < d.cols.size(); ++c) {
        cols.push_back(d.cols[c].data());
        res.push_back(run.res[c].data());
    }
    rp::Problem p;
    p.n = d.n;
    p.k = static_cast<int>(d.codes.size());
    p.codes = codes.data();
    p.levels = d.levels.data();
    p.eliminated = 0;
    p.cols = static_cast<int>(d.cols.size());
    p.columns = cols.data();
    p.residuals = res.data();
    IterationSeen seen;
    seen.columns.assign(d.cols.size(), 0);
    cfg.iteration_context = &seen;
    cfg.on_iteration = &on_iteration;
    meter::fail_kind = fail_kind;
    meter::fail_index = fail_index;
    meter::cap_from = cap_from;
    meter::cap = cap;
    meter::injected = 0;
    meter::arm();
    try {
        if (retry) {
            run.rep = rp::solve_with_coarse_retry(p, cfg, run.retry, [&]() {
                ++run.fresh_calls;
                seen.first_attempt = false;
                run.retry_at_fresh = run.retry;
                run.retained_at_repetition = meter::live.load() - meter::live_at_arm;
            });
        } else {
            run.rep = rp::solve(p, cfg);
        }
    } catch (const std::bad_alloc&) {
        run.threw = true;
    }
    meter::armed = false;
    meter::cap = -1;
    meter::fail_kind = -1;
    const int per_group = (p.cols + ((p.cols + 7) / 8) - 1) / ((p.cols + 7) / 8);
    for (int c = 0; c < p.cols; ++c) {
        if (seen.columns[static_cast<std::size_t>(c)] == 0) continue;
        if (c < per_group) ++run.iterated_first_group; else ++run.iterated_second_group;
    }
    return run;
}

std::vector<std::size_t> sizes_of(int k) {
    std::vector<std::size_t> out;
    for (int e = 0; e < meter::events; ++e)
        if (meter::kind[e] == k) out.push_back(meter::size[e]);
    return out;
}

bool same_bits(const Run& a, const Run& b) {
    if (a.threw || b.threw || !a.rep.solved || !b.rep.solved) return false;
    for (std::size_t c = 0; c < a.res.size(); ++c)
        if (std::memcmp(a.res[c].data(), b.res[c].data(), a.res[c].size() * sizeof(double)) != 0) return false;
    return true;
}

bool same_report(const Run& a, const Run& b) {
    if (a.rep.iterations != b.rep.iterations || a.rep.columns.size() != b.rep.columns.size() ||
        a.rep.apply_parts != b.rep.apply_parts || a.rep.apply_fine_used != b.rep.apply_fine_used)
        return false;
    for (std::size_t c = 0; c < a.rep.columns.size(); ++c) {
        const rp::ColumnReport& x = a.rep.columns[c];
        const rp::ColumnReport& y = b.rep.columns[c];
        if (x.stop != y.stop || x.iterations != y.iterations || std::memcmp(&x.tau, &y.tau, sizeof(double)) != 0 ||
            std::memcmp(&x.chat, &y.chat, sizeof(double)) != 0)
            return false;
    }
    return true;
}

// A certificate measure of the residuals (the adapter driver's: the largest,
// over the columns, of sqrt(sum over effects and levels of the squared level
// sums of the residual) over sqrt(k n) times the column's norm).
double certificate_measure(const Design& d, const Run& r) {
    double worst = 0.0;
    for (std::size_t c = 0; c < d.cols.size(); ++c) {
        long double num = 0.0L, sq = 0.0L;
        for (std::size_t b = 0; b < d.codes.size(); ++b) {
            std::vector<long double> sums(static_cast<std::size_t>(d.levels[b]), 0.0L);
            for (int i = 0; i < d.n; ++i) sums[static_cast<std::size_t>(d.codes[b][static_cast<std::size_t>(i)])] += r.res[c][static_cast<std::size_t>(i)];
            for (long double s : sums) num += s * s;
        }
        for (int i = 0; i < d.n; ++i) sq += static_cast<long double>(d.cols[c][static_cast<std::size_t>(i)]) * d.cols[c][static_cast<std::size_t>(i)];
        const long double scale = std::sqrt(static_cast<long double>(d.codes.size()) * d.n) * std::sqrt(sq);
        worst = std::max(worst, scale > 0.0L ? static_cast<double>(std::sqrt(num) / scale) : 0.0);
    }
    return worst;
}

std::string outcome(const Run& r) {
    if (r.threw) return "threw";
    return std::string(r.rep.solved ? "solved" : "declined") + "/" + rp::decline_name(r.rep.decline) + "/" +
           std::to_string(r.rep.iterations) + "it/factor " + std::to_string(r.rep.apply_fine_used) + "/" +
           std::to_string(r.rep.apply_parts) + " blocks";
}

rp::Config base() {
    rp::Config cfg;
    cfg.threads = 1;
    cfg.blocks = 48;
    return cfg;
}

// (a) The ceiling of round 04, measured.
void ceiling() {
    const Design d = quarters(20261123, 524288, 65536);
    rp::Config one = base();
    rp::Config eight = base();
    eight.apply_fine = 8;
    // The aligned allocations of each factor without a cap: the factor's own
    // private blocks are the one aligned allocation factor 8 adds, after
    // `stats`, so `stats` has the same index in both.
    const Run fresh1 = fit(d, one, false);
    const std::vector<std::size_t> aligned1 = sizes_of(1);
    const Run fresh8 = fit(d, eight, false);
    const std::vector<std::size_t> aligned8 = sizes_of(1);
    const int stats = static_cast<int>(aligned1.size()) - 1;
    check(fresh1.rep.solved && fresh8.rep.solved && fresh8.rep.apply_parts == 8 * 48 && stats >= 0 &&
              aligned8.size() == aligned1.size() + 1 && aligned8[static_cast<std::size_t>(stats)] == aligned1[static_cast<std::size_t>(stats)],
          "(a) the two factors without a cap: " + outcome(fresh1) + ", " + outcome(fresh8) + ", aligned allocations " +
              std::to_string(aligned1.size()) + " and " + std::to_string(aligned8.size()));
    // The cap: one byte less than factor 8 asks for after `stats`, so that the last of its allocations fails, after the
    // finer blocks have theirs (a lower one refuses those, and the attempt goes on at factor 1). A whole fit at factor 1,
    // the wrapper of the repetition included, must fit under it.
    fit(d, one, true);
    const long long coarse = meter::peak;
    meter::peak_from = stats;
    fit(d, eight, false);
    const long long cap = meter::peak_after - 1;
    meter::peak_from = -1;
    check(stats >= 0 && coarse <= cap, "(a) a ceiling separates the factors: a fit at factor 1 asks for at most " +
                                           std::to_string(coarse) + " bytes, one at factor 8 for " + std::to_string(cap + 1));
    const Run capped1 = fit(d, one, false, -1, -1, stats, cap);
    const Run capped8 = fit(d, eight, false, -1, -1, stats, cap);
    check(capped1.rep.solved && same_bits(fresh1, capped1),
          "(a) factor 1 under the cap is solved with its bits: " + outcome(capped1));
    check(!capped8.rep.solved && capped8.rep.decline == rp::Decline::Memory && capped8.rep.apply_fine_used == 8 &&
              capped8.rep.apply_parts == 8 * 48,
          "(a) the counterexample: factor 8 under the cap takes 384 blocks and then declines for memory: " + outcome(capped8));
    const Run retried = fit(d, eight, true, -1, -1, stats, cap);
    check(retried.retry.ran && retried.fresh_calls == 1 && retried.retry.first_factor == 8 && retried.retry.first_parts == 8 * 48,
          "(a) one repetition after factor 8 (first factor " + std::to_string(retried.retry.first_factor) + ", " +
              std::to_string(retried.retry.first_parts) + " blocks, " + std::to_string(retried.fresh_calls) + " repetitions)");
    check(retried.rep.solved && retried.rep.apply_fine_used == 1 && retried.rep.apply_parts == 48 && same_bits(fresh1, retried) &&
              same_report(fresh1, retried),
          "(a) the fit completes in the tier on the coarse blocks with the bits of factor 1: " + outcome(retried));
    check(retried.retained_at_repetition == 0,
          "(a) nothing of the first attempt is alive when the repetition starts: " +
              std::to_string(retried.retained_at_repetition) + " bytes above the baseline");
    std::printf("  (a) ceiling %lld bytes from stats (aligned allocation %d; factor 1 asks for %lld): factor 1 %s; factor 8 "
                "%s; with the repetition %s after a first attempt at factor %d (%d blocks, %d iterations)\n",
                cap, stats, coarse, outcome(capped1).c_str(), outcome(capped8).c_str(), outcome(retried).c_str(),
                retried.retry.first_factor, retried.retry.first_parts, retried.retry.discarded_iterations);
}

// (b) Nine columns, the second group's rhs_bounds.
void second_group() {
    const Design d = panel(20261124, 80000, 40000, 8);
    rp::Config one = base();
    rp::Config eight = base();
    eight.apply_fine = 8;
    const Run fresh1 = fit(d, one, false);
    const Run fresh8 = fit(d, eight, false);
    const std::vector<std::size_t> plain8 = sizes_of(0);
    // After the reservation of the finer blocks, the only allocations of the
    // attempt are the rhs_bounds of each group (run_group), so the last two plain
    // allocations of a factor-8 run are those of the first and second group.
    const int last = static_cast<int>(plain8.size()) - 1;
    check(fresh1.rep.solved && fresh8.rep.solved && fresh8.rep.groups == 2 && fresh8.rep.apply_fine_used == 8 &&
              fresh8.rep.apply_parts == 8 * 48 && d.levels[2] == 20 && last >= 1 &&
              plain8[static_cast<std::size_t>(last)] == plain8[static_cast<std::size_t>(last) - 1U],
          "(b) the design: 9 columns in 2 groups, 20 small levels, factor 8 on 384 blocks: " + outcome(fresh8) +
              ", groups " + std::to_string(fresh8.rep.groups));
    const Run once8 = fit(d, eight, false, 0, last);
    check(!once8.rep.solved && once8.rep.decline == rp::Decline::Memory && once8.rep.apply_fine_used == 8 &&
              once8.iterated_first_group == 5 && once8.iterated_second_group == 0,
          "(b) the failure of the second group's rhs_bounds declines factor 8 for memory after the first group ran: " +
              outcome(once8) + ", columns iterated " + std::to_string(once8.iterated_first_group) + " and " +
              std::to_string(once8.iterated_second_group));
    const Run retried = fit(d, eight, true, 0, last);
    check(retried.retry.ran && retried.fresh_calls == 1 && retried.retry.first_factor == 8 &&
              retried.iterated_first_group == 5 && retried.iterated_second_group == 0,
          "(b) exactly one repetition, after the first group of the first attempt (" +
              std::to_string(retried.fresh_calls) + " repetitions, first factor " + std::to_string(retried.retry.first_factor) + ")");
    check(retried.rep.solved && same_bits(fresh1, retried) && same_report(fresh1, retried),
          "(b) every column equal byte for byte to a fresh factor-1 run, the same report: " + outcome(retried));
    check(retried.retained_at_repetition == 0,
          "(b) nothing of the first attempt is alive when the repetition starts: " +
              std::to_string(retried.retained_at_repetition) + " bytes above the baseline");
    const double m1 = certificate_measure(d, fresh1);
    const double mr = certificate_measure(d, retried);
    check(std::memcmp(&m1, &mr, sizeof(double)) == 0 && m1 <= 8.0e-9,
          "(b) the same certificate measure: " + std::to_string(m1) + " and " + std::to_string(mr));
    std::printf("  (b) %d rows, 9 columns: rhs_bounds of group 2 (plain allocation %d) failed once in the attempt at "
                "factor 8 (first group: %d columns iterated); repetition %s; certificate measure %.3e (fresh factor 1 "
                "%.3e)\n",
                d.n, last, retried.iterated_first_group, outcome(retried).c_str(), mr, m1);
}

// (c) The automatic request reaches the repetition.
void automatic() {
    const Design d = quarters(20261125, 1 << 21, 1 << 17);
    rp::Config one = base();
    rp::Config autoc = base();
    autoc.apply_fine = rp::kApplyFineAuto;
    const Run fresh1 = fit(d, one, false);
    const Run freshA = fit(d, autoc, false);
    const std::vector<std::size_t> plain = sizes_of(0);
    const int last = static_cast<int>(plain.size()) - 1;
    check(fresh1.rep.solved && freshA.rep.solved && freshA.rep.apply_fine_rule == 2 && freshA.rep.apply_fine_used == 2 &&
              freshA.rep.apply_parts == 2 * 48 && freshA.rep.groups == 1 && last >= 0,
          "(c) the automatic rule chooses 2 on 2 097 152 cells over 48 blocks: rule " +
              std::to_string(freshA.rep.apply_fine_rule) + ", " + outcome(freshA));
    const Run retried = fit(d, autoc, true, 0, last);
    check(retried.retry.ran && retried.fresh_calls == 1 && retried.retry.first_factor == 2 && retried.retry.first_parts == 96,
          "(c) one repetition after the automatic factor 2 (first factor " + std::to_string(retried.retry.first_factor) + ")");
    check(retried.rep.solved && retried.rep.apply_fine_used == 1 && same_bits(fresh1, retried) && same_report(fresh1, retried),
          "(c) the repetition gives the bits of a fresh factor-1 run: " + outcome(retried));
    check(retried.retained_at_repetition == 0,
          "(c) nothing of the first attempt is alive when the repetition starts: " +
              std::to_string(retried.retained_at_repetition) + " bytes above the baseline");
    // (d) the record survives an exception where the repetition starts (round 09, A)
    rp::Config thrown = autoc;
    thrown.test_fine_memory = true;
    thrown.test_throw_retry_start = true;
    const Run threw = fit(d, thrown, true);
    check(threw.threw && threw.fresh_calls == 1 && threw.retry_at_fresh.ran && threw.retry_at_fresh.first_factor == 2 &&
              threw.retry_at_fresh.first_parts == 96 && threw.retry_at_fresh.first_rule == 2 && threw.retry.ran,
          "(d) the record is complete when fresh runs and survives the exception: threw " + std::to_string(threw.threw) +
              ", repetitions " + std::to_string(threw.fresh_calls) + ", first factor " +
              std::to_string(threw.retry_at_fresh.first_factor) + ", blocks " + std::to_string(threw.retry_at_fresh.first_parts) +
              ", rule " + std::to_string(threw.retry_at_fresh.first_rule));
    std::printf("  (d) exception where the repetition starts: the record seen by fresh: factor %d, %d blocks, rule %d\n",
                threw.retry_at_fresh.first_factor, threw.retry_at_fresh.first_parts, threw.retry_at_fresh.first_rule);
    std::printf("  (c) automatic request: rule %d, %d blocks; rhs_bounds failed once; repetition %s\n",
                freshA.rep.apply_fine_rule, freshA.rep.apply_parts, outcome(retried).c_str());
}

}  // namespace

int main() {
    if (!rp::internal::kHintedSegmentKernel) {
        // Round 09, E.6: never a PASS without a check.
        std::printf("FINE_RETRY_SKIP no kernel of the segment pass in this build: the finer blocks never apply\n");
        return 77;
    }
    ceiling();
    second_group();
    automatic();
    if (failures == 0) {
        std::printf("FINE_RETRY_PASS %d checks\n", checks);
        return 0;
    }
    std::printf("FINE_RETRY_FAIL %d of %d checks\n", failures, checks);
    return 1;
}
