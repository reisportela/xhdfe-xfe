// The finer blocks of the reduced tier's segment pass (rp::Config::apply_fine,
// package A, item A1) and the allocations of rp::solve() (corrections M6 and
// Q1/Q2 of 23 November 2026). What solve() guarantees, and only that: (i) every
// allocation up to the factor's additions is made as in 2.34.2, in its order;
// (ii) a failure of an allocation the factor adds costs nothing, the coarse
// blocks run with their buffers untouched; (iii) from then on the attempt holds
// more bytes than the coarse blocks would (the bounds, and the finer private
// blocks less the coarse ones), and an allocation that fails later declines the
// attempt as in the release, also where the coarse blocks would have had room.
// Checked here:
//   order       factor 8 allocates first every buffer factor 1 allocates, in
//               the same order and of the same sizes, and its own private blocks
//               after them (one aligned allocation more), and its bounds (one
//               plain allocation more); in the joint sequence of plain and
//               aligned allocations, factor 8's are factor 1's with its bounds
//               and then its private blocks inserted right after factor 1's last
//               work buffer;
//   additions   a failure injected at an allocation the factor adds (its bounds,
//               its private blocks) gives an attempt solved on the coarse blocks
//               with the bits of factor 1;
//   charged     the allocations the factor adds, as the trace sees them, add up
//               to Report::apply_extra (the bytes admission charged);
//   mandatory   a failure injected at any aligned or plain allocation of factor
//               1 gives, with factor 8, what factor 1 gives for the same
//               injection: every one declines the attempt for memory
//               (Decline::Memory, not an exception) with both, the first plain
//               allocation (rep.columns.assign, before solve()'s try) included
//               since package E (E4, 23nov2026; before it, that one left solve()
//               as an exception);
//   pressure    on the first design only: with the live bytes capped, from the
//               first work buffer of the attempt on, at factor 1's peak there,
//               factor 8 is solved on the coarse blocks with the bits of factor
//               1. That holds on this design because the room left under the
//               cap after factor 1's last work buffer is only what factor 1
//               asks for next, the bounds of its first group's right-hand-side
//               pass (rhs_bounds, 24 bytes on this panel): less than the 1 540
//               bytes of the finer bounds, whose allocation therefore fails
//               (room and bounds are printed, and the room is checked); it is
//               not a guarantee of solve() (iii). On the frozen candidate of
//               22nov2026, which took the finer blocks before the mandatory
//               buffers, this attempt declined for memory.
// Two designs: a worker-firm-year panel of about 500 000 rows with 20 small
// levels (all checks), and a panel of 524 288 rows whose two effects are i / 4
// and i mod 65 536, so that the one effect that remains is large and no small
// level is left (order, additions, charged). In both the remaining large effect
// is large enough for the kernel of the segment pass
// (rp::internal::hinted_effects), the condition of the finer blocks. On a build
// without the kernel the factor never applies and the test says so and passes.
// Every operator new of the process goes through the replacements below (each
// block carries a header with its size); the attempt runs with one thread, so
// the order of the allocations is that of the code. Synthetic data only.
//
// Build (one command line, from the repository root; no Eigen needed):
//   c++ -std=gnu++17 -O2 -march=native -fopenmp -I src
//       tests/reduced_pcg_fine_alloc_contract.cpp src/reduced_schur_joint.cpp src/reduced_schur_runs.cpp
//       -o reduced_pcg_fine_alloc_contract
// Prints FINE_ALLOC_PASS, or FINE_ALLOC_FAIL with the failed checks.

#include "reduced_schur_pcg.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace meter {
// The allocations of one recorded attempt: kind (0 plain, 1 aligned), size, and
// the live bytes after it. Fixed arrays: recording never allocates.
constexpr int kMaxEvents = 1 << 16;
int kind[kMaxEvents];
std::size_t size[kMaxEvents];
long long live_after[kMaxEvents];
int events = 0;
bool overflow = false;

std::atomic<long long> live{0};
long long live_at_arm = 0;  // the live bytes when the attempt starts
bool armed = false;      // count, record and inject only inside the attempt
int seen[2] = {0, 0};    // allocations of each kind so far in the attempt
int fail_kind = -1;      // inject: the fail_index-th allocation of fail_kind throws
int fail_index = -1;
int cap_from = -1;       // pressure: from the cap_from-th aligned allocation on, the
long long cap = -1;      // live bytes above live_at_arm may not exceed cap
int injected = 0;

inline void* allocate(std::size_t bytes, std::size_t align, int k) {
    if (armed) {
        const int index = seen[k]++;
        if (k == fail_kind && index == fail_index) {
            ++injected;
            throw std::bad_alloc();
        }
        if (cap >= 0 && seen[1] > cap_from && cap_from >= 0 &&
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
    const long long now = live.fetch_add(static_cast<long long>(bytes)) + static_cast<long long>(bytes);
    if (armed) {
        if (events < kMaxEvents) {
            kind[events] = k;
            size[events] = bytes;
            live_after[events] = now - live_at_arm;
            ++events;
        } else {
            overflow = true;
        }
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

// Worker-firm-year panel (the unit test's mobility_panel): 2 to 8 rows per
// worker, a home firm, a move to a random firm in a share of the rows.
Design panel(unsigned seed, int workers, int firms, int years, double mobility) {
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<int> rows_dist(2, 8), firm_dist(0, firms - 1), start_dist(0, years - 8);
    std::uniform_real_distribution<double> unit(0.0, 1.0);
    std::normal_distribution<double> normal(0.0, 1.0);
    Design d;
    d.codes.assign(3, {});
    d.levels = {workers, firms, years};
    std::vector<double> wfe(static_cast<std::size_t>(workers)), ffe(static_cast<std::size_t>(firms));
    for (double& v : wfe) v = normal(rng);
    for (double& v : ffe) v = normal(rng);
    std::vector<double> y, x1, x2;
    for (int u = 0; u < workers; ++u) {
        const int rows = rows_dist(rng), home = firm_dist(rng), start = start_dist(rng);
        for (int r = 0; r < rows; ++r) {
            const int firm = unit(rng) < mobility ? firm_dist(rng) : home;
            d.codes[0].push_back(u);
            d.codes[1].push_back(firm);
            d.codes[2].push_back(start + r);
            const double a = normal(rng);
            x1.push_back(a);
            x2.push_back(1.0e3 + normal(rng));
            y.push_back(wfe[static_cast<std::size_t>(u)] + ffe[static_cast<std::size_t>(firm)] + 0.01 * (start + r) +
                        0.5 * a + 0.3 * normal(rng));
        }
    }
    d.n = static_cast<int>(y.size());
    d.cols = {y, x1, x2};
    return d;
}

struct Run {
    rp::Report rep;
    std::vector<std::vector<double>> res;
    int injected = 0;
    bool threw = false;  // std::bad_alloc left solve() (an allocation before its try)
};

// One attempt with the meter armed; the trace stays in meter:: until the next.
Run attempt(const Design& d, const rp::Config& cfg, int fail_kind = -1, int fail_index = -1, int cap_from = -1,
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
    meter::events = 0;
    meter::overflow = false;
    meter::seen[0] = meter::seen[1] = 0;
    meter::fail_kind = fail_kind;
    meter::fail_index = fail_index;
    meter::cap_from = cap_from;
    meter::cap = cap;
    meter::injected = 0;
    meter::live_at_arm = meter::live.load();
    meter::armed = true;
    try {
        run.rep = rp::solve(p, cfg);
    } catch (const std::bad_alloc&) {
        run.threw = true;
    }
    meter::armed = false;
    run.injected = meter::injected;
    return run;
}

std::vector<std::size_t> sizes_of(int k) {
    std::vector<std::size_t> out;
    for (int e = 0; e < meter::events; ++e)
        if (meter::kind[e] == k) out.push_back(meter::size[e]);
    return out;
}

// The joint trace of the last attempt: kind and size of every allocation, plain
// and aligned together, in the order of the code.
std::vector<std::pair<int, std::size_t>> joint() {
    std::vector<std::pair<int, std::size_t>> out;
    for (int e = 0; e < meter::events; ++e) out.emplace_back(meter::kind[e], meter::size[e]);
    return out;
}

bool same_result(const Run& a, const Run& b) {
    if (a.threw || b.threw) return a.threw && b.threw;
    if (a.rep.solved != b.rep.solved || a.rep.decline != b.rep.decline || a.rep.iterations != b.rep.iterations)
        return false;
    if (!a.rep.solved) return true;
    for (std::size_t c = 0; c < a.res.size(); ++c)
        if (std::memcmp(a.res[c].data(), b.res[c].data(), a.res[c].size() * sizeof(double)) != 0) return false;
    return true;
}

std::string outcome(const Run& r) {
    if (r.threw) return "threw";
    return std::string(r.rep.solved ? "solved" : "declined") + "/" + rp::decline_name(r.rep.decline) + "/" +
           std::to_string(r.rep.iterations) + "it/" + std::to_string(r.rep.apply_parts) + "blocks";
}

// The single insertion that turns `base` into `with`: its index, or -1.
int insertion(const std::vector<std::size_t>& base, const std::vector<std::size_t>& with) {
    if (with.size() != base.size() + 1) return -1;
    std::size_t p = 0;
    while (p < base.size() && base[p] == with[p]) ++p;
    for (std::size_t i = p; i < base.size(); ++i)
        if (base[i] != with[i + 1]) return -1;
    return static_cast<int>(p);
}

// The second design: rows i = 0 .. n-1, effects i / 4 and i mod 65 536 (no
// cell repeated), three random columns. The first effect is eliminated and the
// second remains, large: no small level is left.
Design quarters(unsigned seed, int n) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> normal(0.0, 1.0);
    Design d;
    d.n = n;
    d.codes.assign(2, std::vector<int>(static_cast<std::size_t>(n)));
    d.levels = {n / 4, 65536};
    std::vector<double> a(static_cast<std::size_t>(n / 4)), b(65536);
    for (double& v : a) v = normal(rng);
    for (double& v : b) v = normal(rng);
    std::vector<double> y(static_cast<std::size_t>(n)), x1(static_cast<std::size_t>(n)), x2(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        d.codes[0][static_cast<std::size_t>(i)] = i / 4;
        d.codes[1][static_cast<std::size_t>(i)] = i % 65536;
        x1[static_cast<std::size_t>(i)] = normal(rng);
        x2[static_cast<std::size_t>(i)] = 1.0e3 + normal(rng);
        y[static_cast<std::size_t>(i)] = a[static_cast<std::size_t>(i / 4)] + b[static_cast<std::size_t>(i % 65536)] +
                                         0.5 * x1[static_cast<std::size_t>(i)] + 0.3 * normal(rng);
    }
    d.cols = {y, x1, x2};
    return d;
}

// The checks of the header on one design; `full` adds mandatory and pressure.
void scenarios(const Design& d, const char* name, bool full) {
    rp::Config one;
    one.threads = 1;
    one.blocks = 48;
    one.atol = 1.0e-11;
    one.btol = 1.0e-11;
    one.trigger = 1.0e-11;
    one.max_iter = 1500;
    rp::Config eight = one;
    eight.apply_fine = 8;
    const std::string tag = std::string(name) + ": ";

    const Run r1 = attempt(d, one);
    const std::vector<std::size_t> a1 = sizes_of(1), p1 = sizes_of(0);
    const std::vector<std::pair<int, std::size_t>> j1 = joint();
    // Factor 1's live bytes (above the start of the attempt) after each event,
    // and the event of each aligned allocation.
    std::vector<long long> live1(meter::live_after, meter::live_after + meter::events);
    std::vector<int> aligned_event;
    for (int e = 0; e < meter::events; ++e)
        if (meter::kind[e] == 1) aligned_event.push_back(e);
    long long peak1 = 0;
    for (long long v : live1) peak1 = std::max(peak1, v);
    const bool overflow1 = meter::overflow;
    const Run r8 = attempt(d, eight);
    const std::vector<std::size_t> a8 = sizes_of(1), p8 = sizes_of(0);
    const std::vector<std::pair<int, std::size_t>> j8 = joint();
    const bool overflow8 = meter::overflow;
    std::printf("%sn=%d, %zu effects; factor 1: %s, %zu aligned and %zu plain allocations, peak %lld bytes; factor 8: %s, "
                "%zu aligned and %zu plain, extra %zu bytes charged\n",
                tag.c_str(), d.n, d.levels.size(), outcome(r1).c_str(), a1.size(), p1.size(), peak1, outcome(r8).c_str(),
                a8.size(), p8.size(), r8.rep.apply_extra);
    check(!overflow1 && !overflow8, tag + "the trace overflowed");
    check(r1.rep.solved && r8.rep.solved, tag + "factor 1 or 8 not solved: " + outcome(r1) + ", " + outcome(r8));
    if (r8.rep.apply_parts == r1.rep.apply_parts) {
        // No kernel in this build (or the design no longer reaches it): nothing to test.
        check(!rp::internal::kHintedSegmentKernel, tag + "the finer blocks did not apply where the kernel exists: " + outcome(r8));
        std::printf("%sfiner blocks not available in this build\n", tag.c_str());
        return;
    }
    check(r8.rep.apply_parts == 8 * r1.rep.apply_parts && r8.rep.hinted_applies > 0,
          tag + "factor 8 did not run the finer blocks through the kernel: " + outcome(r8));

    // The work buffers of the attempt as factor 1 allocates them (2.34.2's
    // order), the last aligned allocations of the attempt: g, arena, vbar and
    // corr (of one size), the private blocks, one partial per large effect,
    // units, stats.
    const int last_work = static_cast<int>(a1.size()) - 1;
    const int first_work = last_work - 6 - r1.rep.large_effects;
    check(first_work >= 0 && a1[static_cast<std::size_t>(first_work) + 2] == a1[static_cast<std::size_t>(first_work) + 3],
          tag + "the work buffers were not found in factor 1's trace");

    // order: factor 1's buffers first, in order, then the factor's own.
    const int pa = insertion(a1, a8);
    const int pp = insertion(p1, p8);
    check(pa >= 0, tag + "order: factor 8's aligned allocations are not factor 1's plus one");
    check(pp >= 0, tag + "order: factor 8's plain allocations are not factor 1's plus one (the bounds)");
    if (pa >= 0) {
        std::printf("%sorder: the factor's private blocks are aligned allocation %d of %zu (%zu bytes); factor 1's work "
                    "buffers are allocations %d to %d\n",
                    tag.c_str(), pa, a8.size(), a8[static_cast<std::size_t>(pa)], first_work, last_work);
        check(pa > last_work, tag + "order: the factor's private blocks come before a work buffer of factor 1");
    }
    // order, plain and aligned together: factor 1's trace with the bounds and
    // then the private blocks inserted right after its last work buffer.
    if (pa >= 0 && pp >= 0 && first_work >= 0) {
        const auto after = static_cast<std::ptrdiff_t>(aligned_event[static_cast<std::size_t>(last_work)]) + 1;
        std::vector<std::pair<int, std::size_t>> want(j1.begin(), j1.begin() + after);
        want.emplace_back(0, p8[static_cast<std::size_t>(pp)]);
        want.emplace_back(1, a8[static_cast<std::size_t>(pa)]);
        want.insert(want.end(), j1.begin() + after, j1.end());
        check(j8 == want, tag + "order: factor 8's allocations, plain and aligned together, are not factor 1's with the "
                                "bounds and then the private blocks inserted right after its last work buffer");
    }

    // charged: what the factor adds, as allocated, is what admission charged.
    if (pa >= 0 && pp >= 0) {
        const std::size_t added = a8[static_cast<std::size_t>(pa)] + p8[static_cast<std::size_t>(pp)];
        std::printf("%scharged: the factor allocated %zu + %zu = %zu bytes, Report::apply_extra %zu\n", tag.c_str(),
                    a8[static_cast<std::size_t>(pa)], p8[static_cast<std::size_t>(pp)], added, r8.rep.apply_extra);
        check(added == r8.rep.apply_extra, tag + "charged: the factor allocated " + std::to_string(added) +
                                               " bytes, admission charged " + std::to_string(r8.rep.apply_extra));
    }

    // additions: a failure at each allocation the factor adds.
    if (pa >= 0) {
        const Run f = attempt(d, eight, 1, pa);
        check(f.injected == 1 && f.rep.solved && f.rep.apply_parts == r1.rep.apply_parts && same_result(f, r1),
              tag + "additions: a failure at the finer private blocks gives " + outcome(f) +
                  " (expected the coarse blocks, factor-1 bits)");
    }
    if (pp >= 0) {
        const Run f = attempt(d, eight, 0, pp);
        check(f.injected == 1 && f.rep.solved && f.rep.apply_parts == r1.rep.apply_parts && same_result(f, r1),
              tag + "additions: a failure at the finer bounds gives " + outcome(f) + " (expected the coarse blocks, factor-1 bits)");
    }
    if (!full) return;

    // mandatory: every aligned and every plain allocation of factor 1, the same
    // allocation with factor 8 (after the factor's own, one index further). Every
    // one declines for memory, the first plain allocation (Report::columns,
    // before solve()'s try) included (package E, E4).
    if (pa >= 0 && pp >= 0) {
        check(!j1.empty() && j1[0] == std::make_pair(0, d.cols.size() * sizeof(rp::ColumnReport)),
              tag + "mandatory: factor 1's first allocation is not Report::columns");
        int compared = 0, thrown = 0, memory = 0;
        for (int k = 0; k < 2; ++k) {
            const std::vector<std::size_t>& base = k == 1 ? a1 : p1;
            const int at = k == 1 ? pa : pp;
            for (int i = 0; i < static_cast<int>(base.size()); ++i) {
                const Run f1 = attempt(d, one, k, i);
                const Run f8 = attempt(d, eight, k, i < at ? i : i + 1);
                const bool threw = f1.threw || f8.threw;
                const bool declined = !f1.threw && !f8.threw && !f1.rep.solved && !f8.rep.solved &&
                                      f1.rep.decline == rp::Decline::Memory && f8.rep.decline == rp::Decline::Memory;
                ++compared;
                thrown += threw ? 1 : 0;
                memory += declined ? 1 : 0;
                check(f1.injected == 1 && f8.injected == 1 && same_result(f1, f8) && declined,
                      tag + "mandatory: " + (k == 1 ? "aligned" : "plain") + " allocation " + std::to_string(i) +
                          ": factor 1 " + outcome(f1) + ", factor 8 " + outcome(f8) +
                          " (expected a decline for memory with both)");
            }
        }
        std::printf("%smandatory: %d allocations injected with factor 1 and 8 (%zu aligned, %zu plain); %d left solve() as "
                    "an exception with either factor, %d declined for memory with both\n",
                    tag.c_str(), compared, a1.size(), p1.size(), thrown, memory);
        check(thrown == 0 && memory == compared,
              tag + "mandatory: an exception left solve(), or an allocation did not decline for memory");
    }

    // pressure (this design only; see the header): live bytes capped, from the
    // first work buffer on, at factor 1's peak over the same span.
    {
        long long cap = 0;
        if (first_work >= 0)
            for (std::size_t e = static_cast<std::size_t>(aligned_event[static_cast<std::size_t>(first_work)]); e < live1.size(); ++e)
                cap = std::max(cap, live1[e]);
        if (first_work >= 0) {
            const Run c1 = attempt(d, one, -1, -1, first_work, cap);
            const Run c8 = attempt(d, eight, -1, -1, first_work, cap);
            std::printf("%spressure: cap %lld live bytes from aligned allocation %d on: factor 1 %s, factor 8 %s (%d refused)\n",
                        tag.c_str(), cap, first_work, outcome(c1).c_str(), outcome(c8).c_str(), c8.injected);
            check(c1.injected == 0 && same_result(c1, r1), tag + "pressure: factor 1 does not fit its own peak: " + outcome(c1));
            check(c8.rep.solved && c8.rep.apply_parts == r1.rep.apply_parts && same_result(c8, r1),
                  tag + "pressure: factor 8 under factor 1's peak gives " + outcome(c8) +
                      " (expected the coarse blocks, factor-1 bits)");
            // Why: the room left under the cap after factor 1's last work buffer,
            // where factor 8 asks for its finer bounds, against those bounds.
            const auto last = static_cast<std::size_t>(aligned_event[static_cast<std::size_t>(last_work)]);
            const long long room = cap - live1[last];
            const std::size_t bounds = pp >= 0 ? p8[static_cast<std::size_t>(pp)] : 0;
            std::printf("%spressure: after its last work buffer factor 1 asks next for a %s allocation of %zu bytes; room "
                        "left under the cap %lld bytes, the finer bounds %zu bytes\n",
                        tag.c_str(), last + 1 < j1.size() && j1[last + 1].first == 1 ? "aligned" : "plain",
                        last + 1 < j1.size() ? j1[last + 1].second : 0, room, bounds);
            check(pp >= 0 && room < static_cast<long long>(bounds),
                  tag + "pressure: the room left under the cap (" + std::to_string(room) + " bytes) holds the finer bounds");
        }
    }
}

}  // namespace

int main() {
    scenarios(panel(20261123, 100000, 70000, 20, 0.15), "panel", true);
    scenarios(quarters(20261124, 524288), "no small level", false);
    std::printf("%s %d checks\n", failures ? "FINE_ALLOC_FAIL" : "FINE_ALLOC_PASS", checks);
    return failures ? 1 : 0;
}
