// P1 (pacote/2410-20261207; Verifications/pacote_seguinte_20261207/ENCOMENDA_P1_PORTAS_DO_FATOR.md): the gate of the
// joint factor's build at the values admission (src/reduced_schur_escalation.cpp, BuildContext::run), on P2a's
// synthetic systems (tests/reduced_pcg_escalation_designs.hpp):
//   1. the product's prices are 3, 40 and 60; Constants() has none;
//   2. the left side, price_assembly values + price_order nnz_f + price_symbolic (nnz_f + 4 m'), recomputed here from
//      the build's own units and sizes, and the paid units it was set against;
//   3. a refusal at the gate: Refused at values, reason price; the values step's record not run, the later steps
//      neither, no factor; the units as the values admission left them (construction = probe + pattern + values)
//      and the sizes of the assembly's pattern, those of the build without prices; the step observer saw the
//      probe, the pattern and the values admitted by today's rule, nothing after;
//   4. the boundary of the strict inequality on each term alone (its price one iteration's units, the others zero,
//      so that the left side is the term's count times one iteration): paid passes equal to the count pass, one
//      fewer is refused at the gate;
//   5. today's admission first: where the build without prices is refused at values by the work, saturated prices
//      leave that refusal (work) and every field as they were;
//   6. the guard off (a forced probe): saturated prices, nothing paid, the build without prices;
//   7. a build that passes the gate (the product's prices at the smallest paid passes that admit it, and with
//      unlimited passes): status, step, reason, every field of Units but the gate's two, Sizes, the step records,
//      the peak, the triangle, the permutation, our counts and Eigen's, the pivots and L bit for bit those of the
//      build with Constants(); one pass fewer than that smallest is refused at the gate; the same with a team of 8;
//   8. the recurrence (the joint unit's section 10: chain(97), a column the probe at 12 builds for, no hook): with
//      a price that refuses, the engine stops at values (price), the attempt is closed and no group is handed off,
//      and the residuals are bit for bit those of the recurrence without the joint factor.
// Build, from the worktree root (the flags of the tier's unit tests, plus the library's OpenMP definition):
//   c++ -std=gnu++17 -O3 -DNDEBUG -march=native -mtune=native -ffast-math -fno-finite-math-only -funroll-loops
//     -ftree-vectorize -fomit-frame-pointer -fno-signed-zeros -fno-trapping-math -fassociative-math
//     -freciprocal-math -fopenmp -DHDFE_USE_OPENMP -I src -I include -I tests -isystem r/xhdfe/src/eigen
//     tests/reduced_pcg_price_gate_unit.cpp src/reduced_schur_escalation.cpp src/reduced_schur_joint.cpp
//     src/reduced_schur_runs.cpp -o reduced_pcg_price_gate_unit
// Prints PRICE_GATE_UNIT PASS <checks> checks, 0 failures.

#include "reduced_pcg_escalation_designs.hpp"
#include "reduced_schur_escalation.hpp"
#include "reduced_schur_joint.hpp"
#include "reduced_schur_pcg.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

namespace rp = hdfe::reduced_pcg;
namespace re = hdfe::reduced_pcg::escalation;
using namespace escalation_designs;
using u64 = std::uint64_t;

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

constexpr unsigned long long kSaturated = ~0ULL;

rp::Config config(int threads = 1) {
    rp::Config c;
    c.threads = threads;
    c.blocks = 48;
    c.atol = 1.0e-11;
    c.btol = 1.0e-11;
    c.trigger = 1.0e-11;
    c.max_iter = 1500;
    c.chat_stop = 0.1 * c.trigger;  // D10, as the adapter sets it
    return c;
}

// The reduced geometry of a design (as the joint unit's section 9 builds it).
struct System {
    Design d;
    std::vector<const int*> codes;
    std::vector<double> one, out;
    const double* in = nullptr;
    double* res = nullptr;
    rp::Problem p;
    rp::internal::Geometry g;
    bool ok = false;
};

void make_system(System& s, int lanes) {
    const int k = static_cast<int>(s.d.codes.size());
    s.codes.resize(static_cast<std::size_t>(k));
    for (int b = 0; b < k; ++b) s.codes[static_cast<std::size_t>(b)] = s.d.codes[static_cast<std::size_t>(b)].data();
    s.one.assign(static_cast<std::size_t>(s.d.n), 1.0);
    s.out.assign(static_cast<std::size_t>(s.d.n), 0.0);
    s.in = s.one.data();
    s.res = s.out.data();
    s.p.n = s.d.n;
    s.p.k = k;
    s.p.codes = s.codes.data();
    s.p.levels = s.d.levels.data();
    s.p.eliminated = s.d.eliminated;
    s.p.cols = 1;
    s.p.columns = &s.in;
    s.p.residuals = &s.res;
    rp::Config cfg = config(1);
    cfg.force_merge = s.d.force_merge;
    const rp::internal::Team team(1, cfg.hooks, 8 * 48);
    std::size_t bytes = 0;
    s.ok = rp::internal::build_geometry(s.p, cfg, team, lanes, s.g, &bytes) == rp::Decline::None;
}

// What one build left, the factor included.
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
    std::vector<rp::EscalationStep> observed;
    bool factor = false;
    std::vector<int> live_of_new;
    std::vector<long long> counts, eigen_counts;
    std::vector<double> pivots;
    std::vector<int> lp, li;
    std::vector<double> lx;
};

void observe(void* context, rp::EscalationStep step, std::size_t) {
    static_cast<std::vector<rp::EscalationStep>*>(context)->push_back(step);
}

Built build(const System& s, int lanes, long long paid, bool guard, const re::Constants& constants, int threads = 0) {
    Built out;
    re::FactorEscalation e(constants);
    e.keep_assembly(true);
    e.set_step_observer(observe, &out.observed);
    if (threads > 0) e.set_team(threads, rp::Hooks());
    rp::EscalationRequest req;
    req.lanes = lanes;
    req.paid_passes = paid;
    req.guard = guard;
    req.steps_left = 100;
    req.recurrence_bytes = static_cast<std::size_t>(s.g.m) * static_cast<std::size_t>(lanes) * sizeof(double) + 64U;
    out.ok = e.build(s.g, req);
    out.status = e.status();
    out.step = e.step();
    out.reason = e.reason();
    out.steps = e.steps();
    out.units = e.units();
    out.sizes = e.sizes();
    out.peak = e.peak_admitted();
    out.a = e.assembly();
    if (const re::Factor* f = e.factor()) {
        out.factor = true;
        out.live_of_new = f->live_of_new();
        out.counts = f->counts();
        out.eigen_counts = f->eigen_counts();
        out.pivots = f->pivots();
        f->lower(out.lp, out.li, out.lx);
    }
    return out;
}

bool same_doubles(const std::vector<double>& a, const std::vector<double>& b) {
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0);
}

bool same_bits(double a, double b) { return std::memcmp(&a, &b, sizeof(double)) == 0; }

// Everything but the seconds and the gate's two fields; "" when equal.
std::string differs(const Built& a, const Built& b) {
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
    if (s.m != z.m || s.live != z.live || s.lanes != z.lanes || s.nb != z.nb || s.segments != z.segments ||
        s.cells != z.cells || s.widest != z.widest || s.sum_d != z.sum_d || s.sum_x != z.sum_x || s.pairs != z.pairs ||
        s.upper != z.upper || s.full != z.full || s.dense != z.dense || s.dense_threshold != z.dense_threshold ||
        s.nnz_l != z.nnz_l || s.flops != z.flops || !same_bits(s.min_pivot, z.min_pivot) ||
        !same_bits(s.max_pivot, z.max_pivot))
        return "sizes";
    if (a.peak != b.peak) return "peak";
    if (a.a.n != b.a.n || a.a.p != b.a.p || a.a.i != b.a.i || !same_doubles(a.a.x, b.a.x)) return "triangle";
    if (a.observed != b.observed) return "observer";
    if (a.factor != b.factor || a.live_of_new != b.live_of_new || a.counts != b.counts ||
        a.eigen_counts != b.eigen_counts || !same_doubles(a.pivots, b.pivots) || a.lp != b.lp || a.li != b.li ||
        !same_doubles(a.lx, b.lx))
        return "factor";
    return "";
}

std::size_t admitted(const Built& b, rp::EscalationStep step) {
    for (const re::StepRecord& r : b.steps)
        if (r.step == step) return r.admitted;
    return 0;
}

bool ran(const Built& b, rp::EscalationStep step) {
    for (const re::StepRecord& r : b.steps)
        if (r.step == step) return r.ran;
    return false;
}

u64 sadd(u64 a, u64 b) { return a > ~u64{0} - b ? ~u64{0} : a + b; }
u64 smul(u64 a, u64 b) { return (a != 0 && b > ~u64{0} / a) ? ~u64{0} : a * b; }

u64 left_side(const re::Constants& c, const re::Units& u, const re::Sizes& s) {
    const u64 full = static_cast<u64>(s.full), live = static_cast<u64>(s.live);
    return sadd(smul(c.price_assembly, u.values), sadd(smul(c.price_order, full), smul(c.price_symbolic, sadd(full, smul(4, live)))));
}

re::Constants prices(unsigned long long assembly, unsigned long long order, unsigned long long symbolic) {
    re::Constants c;
    c.price_assembly = assembly;
    c.price_order = order;
    c.price_symbolic = symbolic;
    return c;
}

const char* name_of(const Built& b) { return re::status_name(b.status); }

// 3: a refusal at the gate, against the build without prices at the same paid passes (which goes further).
void check_refused(const char* what, const Built& r, const Built& free_build, const re::Constants& c) {
    CHECK(!r.ok && r.status == re::Status::Refused && r.step == rp::EscalationStep::Values && r.reason == "price",
          "%s: expected refused/values/price, got %s/%s/%s", what, name_of(r), rp::escalation_step_name(r.step),
          r.reason.c_str());
    CHECK(ran(r, rp::EscalationStep::Probe) && ran(r, rp::EscalationStep::Pattern) && !ran(r, rp::EscalationStep::Values) &&
              !ran(r, rp::EscalationStep::Order) && !ran(r, rp::EscalationStep::Symbolic) &&
              !ran(r, rp::EscalationStep::Numeric) && !ran(r, rp::EscalationStep::Pivot),
          "%s: the step records (probe and pattern run, values and later not)", what);
    for (const rp::EscalationStep step : {rp::EscalationStep::Probe, rp::EscalationStep::Pattern, rp::EscalationStep::Values})
        CHECK(admitted(r, step) == admitted(free_build, step), "%s: the bytes admitted at %s", what,
              rp::escalation_step_name(step));
    for (const rp::EscalationStep step : {rp::EscalationStep::Order, rp::EscalationStep::Symbolic,
                                          rp::EscalationStep::Numeric, rp::EscalationStep::Pivot})
        CHECK(admitted(r, step) == 0, "%s: nothing admitted at %s", what, rp::escalation_step_name(step));
    const std::vector<rp::EscalationStep> seen = {rp::EscalationStep::Probe, rp::EscalationStep::Pattern,
                                                  rp::EscalationStep::Values};
    CHECK(r.observed == seen, "%s: the observer saw %zu steps (probe, pattern and values expected)", what, r.observed.size());
    const re::Units& u = r.units;
    const re::Units& f = free_build.units;
    CHECK(u.iteration == f.iteration && u.paid == f.paid && u.probe == f.probe && u.pattern == f.pattern &&
              u.values == f.values && u.construction == sadd(sadd(f.probe, f.pattern), f.values) && u.order == 0 &&
              u.symbolic == 0 && u.factor == 0 && u.solve == 0 && u.restart == 0 && u.step == 0 && u.route == 0 &&
              u.debited == 0,
          "%s: the units as the values admission left them", what);
    CHECK(u.ahead == left_side(c, f, free_build.sizes) && u.ahead_paid == f.paid && u.ahead > u.ahead_paid,
          "%s: the left side %llu against %llu (recomputed %llu)", what, static_cast<unsigned long long>(u.ahead),
          static_cast<unsigned long long>(u.ahead_paid),
          static_cast<unsigned long long>(left_side(c, f, free_build.sizes)));
    const re::Sizes& s = r.sizes;
    const re::Sizes& z = free_build.sizes;
    CHECK(s.m == z.m && s.live == z.live && s.lanes == z.lanes && s.nb == z.nb && s.segments == z.segments &&
              s.cells == z.cells && s.widest == z.widest && s.sum_d == z.sum_d && s.sum_x == z.sum_x &&
              s.pairs == z.pairs && s.upper == z.upper && s.full == z.full && s.dense == 0 && s.nnz_l == 0 &&
              s.flops == 0,
          "%s: the sizes of the assembly's pattern, nothing after", what);
    std::size_t peak = 0;
    for (const rp::EscalationStep step : seen) peak = std::max(peak, admitted(free_build, step));
    CHECK(r.peak == peak, "%s: the peak (%zu) is the largest of the three admissions (%zu)", what, r.peak, peak);
    CHECK(!r.factor && r.a.n == 0, "%s: no factor and no triangle kept", what);
}

}  // namespace

int main() {
    // 1. The product's prices; none by default.
    {
        const re::Constants product = re::product_constants();
        const re::Constants none;
        CHECK(product.price_assembly == 3 && product.price_order == 40 && product.price_symbolic == 60,
              "the product's prices must be 3, 40 and 60");
        CHECK(none.price_assembly == 0 && none.price_order == 0 && none.price_symbolic == 0,
              "Constants() must carry no price");
        const re::Constants rest = re::product_constants();
        CHECK(rest.lambda == none.lambda && rest.kappa == none.kappa && rest.c_ord == none.c_ord &&
                  same_bits(rest.delta, none.delta) && rest.step_ceiling == none.step_ceiling &&
                  rest.max_pattern == none.max_pattern && rest.max_factor == none.max_factor,
              "the product's other constants must be the defaults");
    }

    const std::vector<Design> designs = {chain(200), k4_chain(30), subdivided_kn(12), multiway(7U, 300), nested(11U, 400),
                                         null_levels(5U), panel(3U, 600, 40, 0.3, 0), panel(4U, 600, 40, 0.3, 1),
                                         panel(9U, 800, 50, 0.25, 0)};
    const re::Constants none;
    const re::Constants product = re::product_constants();
    int refused_designs = 0, boundary_designs = 0, work_first_designs = 0, passed_designs = 0;
    for (const Design& d : designs) {
        for (const int lanes : {1, 8}) {
            System s;
            s.d = d;
            make_system(s, lanes);
            CHECK(s.ok, "%s: the geometry", d.name.c_str());
            if (!s.ok) continue;
            const long long unlimited = 1000000000000LL;
            const Built base = build(s, lanes, unlimited, true, none);
            if (base.status != re::Status::Built) {
                std::printf("%-15s W=%d: no build without prices (%s/%s/%s): skipped\n", d.name.c_str(), lanes,
                            name_of(base), rp::escalation_step_name(base.step), base.reason.c_str());
                continue;
            }
            const u64 it = base.units.iteration;
            const u64 values = base.units.values;
            const u64 full = static_cast<u64>(base.sizes.full), live = static_cast<u64>(base.sizes.live);
            // 2 and 7: the product's prices with unlimited passes, alone and on a team of 8.
            const Built priced = build(s, lanes, unlimited, true, product);
            std::string field = differs(priced, base);
            CHECK(field.empty(), "%s W=%d: the product's prices with unlimited passes: %s differs", d.name.c_str(), lanes,
                  field.c_str());
            const u64 ahead = left_side(product, base.units, base.sizes);
            CHECK(priced.units.ahead == ahead && priced.units.ahead_paid == base.units.paid,
                  "%s W=%d: the left side %llu (recomputed %llu)", d.name.c_str(), lanes,
                  static_cast<unsigned long long>(priced.units.ahead), static_cast<unsigned long long>(ahead));
            CHECK(base.units.ahead == 0 && base.units.ahead_paid == base.units.paid,
                  "%s W=%d: Constants(): the left side 0", d.name.c_str(), lanes);
            const Built priced_team = build(s, lanes, unlimited, true, product, 8);
            field = differs(priced_team, base);
            CHECK(field.empty() && priced_team.units.ahead == ahead, "%s W=%d: on a team of 8: %s differs", d.name.c_str(),
                  lanes, field.c_str());
            // 7: the smallest paid passes the gate admits with the product's prices, and one fewer.
            const long long at = static_cast<long long>((ahead + it - 1) / it);
            const Built free_at = build(s, lanes, at, true, none);
            const Built gate_at = build(s, lanes, at, true, product);
            field = differs(gate_at, free_at);
            CHECK(field.empty(), "%s W=%d: at the smallest admitted passes (%lld): %s differs (%s/%s/%s against %s/%s/%s)",
                  d.name.c_str(), lanes, at, field.c_str(), name_of(gate_at), rp::escalation_step_name(gate_at.step),
                  gate_at.reason.c_str(), name_of(free_at), rp::escalation_step_name(free_at.step), free_at.reason.c_str());
            if (free_at.status == re::Status::Built) ++passed_designs;
            const Built free_below = build(s, lanes, at - 1, true, none);
            const Built gate_below = build(s, lanes, at - 1, true, product);
            const bool today_admits_values = ran(free_below, rp::EscalationStep::Values);
            if (today_admits_values) {
                check_refused((d.name + " product, one pass below").c_str(), gate_below, free_below, product);
                const Built gate_below_team = build(s, lanes, at - 1, true, product, 8);
                field = differs(gate_below_team, gate_below);
                CHECK(field.empty(), "%s W=%d: the refusal on a team of 8: %s differs", d.name.c_str(), lanes, field.c_str());
                ++refused_designs;
            } else {
                // Today's admission refuses first: its decision, unchanged.
                field = differs(gate_below, free_below);
                CHECK(field.empty(), "%s W=%d: below, refused by today's admission: %s differs", d.name.c_str(), lanes,
                      field.c_str());
            }
            std::printf("%-15s W=%d: it %llu values %llu full %llu live %llu ahead %llu: at %lld passes %s/%s/%s, "
                        "%lld: %s/%s/%s (without prices %s/%s/%s)\n",
                        d.name.c_str(), lanes, static_cast<unsigned long long>(it), static_cast<unsigned long long>(values),
                        static_cast<unsigned long long>(full), static_cast<unsigned long long>(live),
                        static_cast<unsigned long long>(ahead), at, name_of(gate_at),
                        rp::escalation_step_name(gate_at.step), gate_at.reason.c_str(), at - 1, name_of(gate_below),
                        rp::escalation_step_name(gate_below.step), gate_below.reason.c_str(), name_of(free_below),
                        rp::escalation_step_name(free_below.step), free_below.reason.c_str());
            // 4. The boundary of each term alone: its price one iteration's units.
            const struct { const char* name; re::Constants c; u64 count; } terms[] = {
                {"assembly", prices(it, 0, 0), values},
                {"order", prices(0, it, 0), full},
                {"symbolic", prices(0, 0, it), full + 4 * live}};
            for (const auto& term : terms) {
                const long long equal = static_cast<long long>(term.count);
                const Built eq = build(s, lanes, equal, true, term.c);
                const Built eq_free = build(s, lanes, equal, true, none);
                field = differs(eq, eq_free);
                CHECK(eq.units.ahead == eq.units.ahead_paid && field.empty(),
                      "%s W=%d %s: left == paid (%llu, %llu) must pass the gate: %s differs", d.name.c_str(), lanes,
                      term.name, static_cast<unsigned long long>(eq.units.ahead),
                      static_cast<unsigned long long>(eq.units.ahead_paid), field.c_str());
                const Built over = build(s, lanes, equal - 1, true, term.c);
                const Built over_free = build(s, lanes, equal - 1, true, none);
                if (ran(over_free, rp::EscalationStep::Values)) {
                    check_refused((d.name + " " + term.name + ", left one iteration above paid").c_str(), over, over_free,
                                  term.c);
                    ++boundary_designs;
                } else {
                    field = differs(over, over_free);
                    CHECK(field.empty(), "%s W=%d %s: below, today's refusal: %s differs", d.name.c_str(), lanes,
                          term.name, field.c_str());
                }
            }
            // 5. Today's admission first: the paid passes where the build without prices is refused at values by the
            //    work; saturated prices leave everything as it was.
            const u64 charged = sadd(sadd(base.units.probe, base.units.pattern), base.units.values);
            bool found = false;
            for (long long pp = 0; pp <= static_cast<long long>(charged / it) + 1 && !found; ++pp) {
                const Built f = build(s, lanes, pp, true, none);
                if (!(f.status == re::Status::Refused && f.step == rp::EscalationStep::Values && f.reason == "work"))
                    continue;
                found = true;
                const Built g = build(s, lanes, pp, true, prices(kSaturated, kSaturated, kSaturated));
                field = differs(g, f);
                CHECK(field.empty() && g.reason == "work" && g.units.ahead == 0,
                      "%s W=%d: today's work refusal at values (%lld passes) must stay with saturated prices: %s differs "
                      "(%s/%s/%s)",
                      d.name.c_str(), lanes, pp, field.c_str(), name_of(g), rp::escalation_step_name(g.step),
                      g.reason.c_str());
                ++work_first_designs;
            }
            // 6. The guard off: saturated prices, nothing paid.
            const Built off_free = build(s, lanes, 0, false, none);
            const Built off_priced = build(s, lanes, 0, false, prices(kSaturated, kSaturated, kSaturated));
            field = differs(off_priced, off_free);
            CHECK(field.empty() && off_priced.status == re::Status::Built,
                  "%s W=%d: the guard off must leave no gate: %s differs (%s)", d.name.c_str(), lanes, field.c_str(),
                  name_of(off_priced));
        }
    }
    CHECK(refused_designs > 0, "no design reached a refusal at the gate with the product's prices");
    CHECK(boundary_designs >= 3, "the boundary of the terms was reached on %d designs only", boundary_designs);
    CHECK(work_first_designs > 0, "no design reached today's work refusal at values");
    CHECK(passed_designs > 0, "no design was built at the smallest passes the gate admits");
    std::printf("designs: refused at the gate %d, boundaries %d, today's work first %d, built at the smallest %d\n",
                refused_designs, boundary_designs, work_first_designs, passed_designs);

    // 8. The recurrence: the joint unit's section 10 (chain(97), the high-frequency column; the probe at 12 builds
    //    without prices). A price that refuses: the engine stops at values (price), the attempt is closed, no group,
    //    and the residuals are those of the recurrence without the joint factor, bit for bit.
    {
        const Design d = chain(97);
        std::vector<double> col(static_cast<std::size_t>(d.n));
        const double pi = 3.14159265358979323846;
        for (int i = 0; i < d.n; ++i) {
            const int w = d.codes[0][static_cast<std::size_t>(i)], j = d.codes[1][static_cast<std::size_t>(i)];
            double v = 0.0;
            for (int k = 0; k < 10; ++k) v += std::cos((50 + 3 * k) * pi * j / 96.0) / (k + 1);
            double low = 0.0;
            for (int k = 0; k < 5; ++k) low += std::cos((k + 2) * pi * j / 96.0) / (k + 1);
            col[static_cast<std::size_t>(i)] = v + std::ldexp(low, -8) + ((w % 7) - 3);
        }
        const int k = static_cast<int>(d.codes.size());
        std::vector<const int*> codes(static_cast<std::size_t>(k));
        for (int b = 0; b < k; ++b) codes[static_cast<std::size_t>(b)] = d.codes[static_cast<std::size_t>(b)].data();
        struct Solved {
            rp::Report rep;
            std::vector<double> res;
            re::Status status = re::Status::None;
            rp::EscalationStep step = rp::EscalationStep::None;
            std::string reason;
            u64 ahead = 0, ahead_paid = 0;
        };
        auto solve = [&](re::FactorEscalation* engine, int threads) {
            Solved out;
            out.res.assign(static_cast<std::size_t>(d.n), 0.0);
            const double* in = col.data();
            double* res = out.res.data();
            rp::Problem p;
            p.n = d.n;
            p.k = k;
            p.codes = codes.data();
            p.levels = d.levels.data();
            p.eliminated = d.eliminated;
            p.cols = 1;
            p.columns = &in;
            p.residuals = &res;
            rp::Config cfg = config(threads);
            cfg.force_merge = d.force_merge;
            if (engine != nullptr) {
                cfg.escalation = engine;
                cfg.escalation_tol = 1.0e-9;
            }
            out.rep = rp::solve(p, cfg);
            if (engine != nullptr) {
                out.status = engine->status();
                out.step = engine->step();
                out.reason = engine->reason();
                out.ahead = engine->units().ahead;
                out.ahead_paid = engine->units().ahead_paid;
            }
            return out;
        };
        for (const int threads : {1, 8}) {
            const Solved off = solve(nullptr, threads);
            re::FactorEscalation free_engine;
            const Solved free_run = solve(&free_engine, threads);
            re::FactorEscalation refusing(prices(kSaturated, kSaturated, kSaturated));
            const Solved refused = solve(&refusing, threads);
            re::FactorEscalation product_engine(product);
            const Solved product_run = solve(&product_engine, threads);
            const rp::EscalationReport& er = refused.rep.escalation;
            std::printf("recurrence t=%d: without prices %s groups %d; refusing %s/%s/%s decision %s probes %d groups %d "
                        "closed %d (ahead %llu, paid %llu); product %s/%s/%s decision %s groups %d (ahead %llu, paid %llu)\n",
                        threads, re::status_name(free_run.status), free_run.rep.escalation.groups,
                        re::status_name(refused.status), rp::escalation_step_name(refused.step), refused.reason.c_str(),
                        er.probe_decision, er.probes, er.groups, er.closed ? 1 : 0,
                        static_cast<unsigned long long>(refused.ahead), static_cast<unsigned long long>(refused.ahead_paid),
                        re::status_name(product_run.status), rp::escalation_step_name(product_run.step),
                        product_run.reason.c_str(), product_run.rep.escalation.probe_decision,
                        product_run.rep.escalation.groups, static_cast<unsigned long long>(product_run.ahead),
                        static_cast<unsigned long long>(product_run.ahead_paid));
            CHECK(free_run.status == re::Status::Built && free_run.rep.escalation.groups == 1,
                  "recurrence t=%d: without prices the probe at 12 must build (the control)", threads);
            CHECK(refused.status == re::Status::Refused && refused.step == rp::EscalationStep::Values &&
                      refused.reason == "price" && std::strcmp(er.probe_decision, "refused") == 0 && er.closed &&
                      er.groups == 0 && !er.built,
                  "recurrence t=%d: the refusal at the gate must close the attempt with no group", threads);
            CHECK(refused.rep.solved == off.rep.solved && refused.rep.decline == off.rep.decline &&
                      refused.rep.iterations == off.rep.iterations && same_doubles(refused.res, off.res),
                  "recurrence t=%d: after the refusal at the gate the residuals must be those without the joint factor",
                  threads);
        }
    }

    std::printf("PRICE_GATE_UNIT %s %d checks, %d failures\n", g_failures == 0 ? "PASS" : "FAIL", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
