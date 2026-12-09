// G7 stage 3 (perf/g7-auto-20261206): slopesolver(auto)'s trigger rule (src/slope_auto.hpp, ENCOMENDA_ETAPA3.md
// point 3 as pre-registered in Verifications/g7_declives_20261205/etapa3/traco_01/PRE_REGISTO_REGRA.txt).
//   1. replay: the readings of the four G7 cells' trace (tests/fixtures/slope_auto_trigger_g7.txt; six phases, 840
//      decisions) give, phase by phase, the decisions recorded by the trace's analysis: the same iterations, k and
//      remaining, the same decision, the same h (always finite; the analysis's +inf is the flat flag), and q within
//      1e-12 relative;
//   2. the rule on synthetic readings: fewer than three readings, deferrals (non-monotone, u2 <= 1, non-finite), two
//      flat intervals (flagged, h finite, remaining >= k on both sides of k), h = k and h = k - 1, remaining 15 and
//      16, the spacing W = lcm(12, check_interval), a restart on a suspension of the acceleration.
// Prints SLOPE_AUTO_TRIGGER_UNIT PASS <checks> checks, 0 failures, or the failures and exits 1.

#include "slope_auto.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace {

using hdfe::detail::SlopeTrigger;
using hdfe::detail::SlopeTriggerCheck;
using hdfe::detail::SlopeTriggerDecision;
using hdfe::detail::SlopeTriggerEvaluation;
using hdfe::detail::SlopeTriggerRow;
using hdfe::detail::slope_trigger_evaluate;
using hdfe::detail::slope_trigger_replay;

long long g_checks = 0;
long long g_failures = 0;

void require(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL %s\n", what.c_str());
    }
}

const char* name(SlopeTriggerDecision d) {
    switch (d) {
    case SlopeTriggerDecision::None: return "none";
    case SlopeTriggerDecision::Defer: return "defer";
    case SlopeTriggerDecision::Wait: return "wait";
    case SlopeTriggerDecision::Fire: return "fire";
    }
    return "invalid";
}

struct Expected {
    int iter = 0, k = 0, remaining = 0;
    std::string decision;
    double q = 0.0;
    std::string h;
};

struct Phase {
    std::string cell;
    int index = 0, check_interval = 1, budget = 0, iterations = 0;
    std::vector<SlopeTriggerCheck> checks;
    std::vector<Expected> expected;
};

double g_q_max_rel = 0.0;

void replay(const Phase& p) {
    const std::vector<SlopeTriggerRow> rows = slope_trigger_replay(p.checks, p.check_interval, p.budget);
    const std::string where = p.cell + " phase " + std::to_string(p.index);
    require(rows.size() == p.expected.size(), where + ": " + std::to_string(rows.size()) + " decisions, expected " +
                                                  std::to_string(p.expected.size()));
    const std::size_t n = std::min(rows.size(), p.expected.size());
    for (std::size_t i = 0; i < n; ++i) {
        const SlopeTriggerRow& r = rows[i];
        const Expected& e = p.expected[i];
        const std::string at = where + " iter " + std::to_string(e.iter);
        require(r.iter == e.iter && r.k == e.k && r.remaining == e.remaining, at + ": iter/k/remaining");
        require(e.decision == name(r.evaluation.decision),
                at + ": decision " + name(r.evaluation.decision) + ", expected " + e.decision);
        if (e.decision == "defer") continue;
        require(hdfe::detail::ieee_finite(r.evaluation.h), at + ": h not finite");
        if (e.h == "inf") {
            // The analysis wrote +inf for two flat intervals; the rule now flags them and keeps h finite.
            require(r.evaluation.flat && r.evaluation.h == static_cast<double>(r.remaining), at + ": flat");
        } else {
            require(!r.evaluation.flat && r.evaluation.h == std::strtod(e.h.c_str(), nullptr),
                    at + ": h " + std::to_string(r.evaluation.h) + ", expected " + e.h);
        }
        const double rel = std::abs(r.evaluation.q - e.q) / e.q;
        g_q_max_rel = std::max(g_q_max_rel, rel);
        require(rel <= 1e-12, at + ": q relative difference " + std::to_string(rel));
    }
}

void fixture(const char* path) {
    std::ifstream in(path);
    require(static_cast<bool>(in), std::string("fixture readable: ") + path);
    std::vector<Phase> phases;
    std::string line;
    long long decisions = 0;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream s(line);
        std::string kind;
        s >> kind;
        if (kind == "phase") {
            Phase p;
            s >> p.cell >> p.index >> p.check_interval >> p.budget >> p.iterations;
            phases.push_back(p);
        } else if (kind == "check") {
            std::string ue, tol;
            int suspended = 0;
            SlopeTriggerCheck c;
            s >> c.iter >> ue >> tol >> suspended;
            c.update_error = std::strtod(ue.c_str(), nullptr);
            c.tol = std::strtod(tol.c_str(), nullptr);
            c.suspended = suspended != 0;
            phases.back().checks.push_back(c);
        } else if (kind == "decision") {
            Expected e;
            std::string q;
            s >> e.iter >> e.k >> e.remaining >> e.decision >> q >> e.h;
            e.q = std::strtod(q.c_str(), nullptr);
            phases.back().expected.push_back(e);
            ++decisions;
        } else {
            require(false, "unknown fixture line: " + line);
        }
    }
    require(phases.size() == 6 && decisions == 840, "fixture: six phases and 840 decisions");
    for (const Phase& p : phases) replay(p);
}

void synthetic() {
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    // Deferrals.
    for (const auto& u : std::vector<std::vector<double>>{{10, 20, 5}, {10, 5, 8}, {10, 5, 1}, {10, 5, 0.5},
                                                          {inf, 5, 2}, {10, nan, 2}, {10, 5, inf}}) {
        const SlopeTriggerEvaluation e = slope_trigger_evaluate(u[0], u[1], u[2], 12, 37, 1000);
        require(e.decision == SlopeTriggerDecision::Defer, "deferral on a non-admissible triple");
    }
    // Two flat intervals: q = 1, flagged, h finite (the remaining budget); the decision is remaining >= k (and >= 16),
    // on both sides of k, with no infinity formed on the way.
    {
        const SlopeTriggerEvaluation e = slope_trigger_evaluate(100, 100, 100, 12, 37, 1000);
        require(e.q == 1.0 && e.flat && e.h == 1000.0 && hdfe::detail::ieee_finite(e.h) &&
                    e.decision == SlopeTriggerDecision::Fire, "flat: remaining 1000 >= k 37 fires, h finite");
        const SlopeTriggerEvaluation at = slope_trigger_evaluate(100, 100, 100, 12, 37, 37);
        require(at.flat && at.decision == SlopeTriggerDecision::Fire, "flat: remaining = k fires");
        const SlopeTriggerEvaluation below = slope_trigger_evaluate(100, 100, 100, 12, 37, 36);
        require(below.flat && below.h == 36.0 && below.decision == SlopeTriggerDecision::Wait,
                "flat: remaining = k - 1 waits");
        require(slope_trigger_evaluate(100, 100, 100, 12, 10, 15).decision == SlopeTriggerDecision::Wait,
                "flat: remaining 15 waits even with k 10");
        require(!slope_trigger_evaluate(100, 100, 50, 12, 25, 1000).flat, "one flat interval is not flat");
    }
    // One flat interval: q is the faster contraction, finite h.
    {
        const SlopeTriggerEvaluation e = slope_trigger_evaluate(100, 100, 50, 12, 25, 1000);
        require(std::abs(e.q - std::pow(0.5, 1.0 / 12.0)) <= 1e-15 && hdfe::detail::ieee_finite(e.h),
                "one flat interval");
    }
    // A very fast contraction (q about 1e-24): h = 1, finite; it waits for k = 37.
    {
        const SlopeTriggerEvaluation e = slope_trigger_evaluate(1e300, 1e10, 2, 12, 37, 1000);
        require(!e.flat && e.q > 0.0 && e.q < 1e-20 && e.h == 1.0 && e.decision == SlopeTriggerDecision::Wait,
                "a very fast contraction: h = 1, waits");
    }
    // h exactly k fires, h = k - 1 waits. u2 = q^-h with q = 1/2^(1/12): h = 12 log2(u2).
    {
        const double q = std::pow(0.5, 1.0 / 12.0);
        const SlopeTriggerEvaluation a = slope_trigger_evaluate(2.0 * 2.0 * 64.0, 2.0 * 64.0, 64.0, 12, 0, 1000);
        require(std::abs(a.q - q) <= 1e-15, "q of a geometric triple");
        const int h = static_cast<int>(a.h);
        require(slope_trigger_evaluate(256, 128, 64, 12, h, 1000).decision == SlopeTriggerDecision::Fire, "h = k fires");
        require(slope_trigger_evaluate(256, 128, 64, 12, h + 1, 1000).decision == SlopeTriggerDecision::Wait,
                "h = k - 1 waits");
    }
    // At least 16 iterations left.
    require(slope_trigger_evaluate(100, 100, 100, 12, 10, 15).decision == SlopeTriggerDecision::Wait,
            "remaining 15 waits");
    require(slope_trigger_evaluate(100, 100, 100, 12, 10, 16).decision == SlopeTriggerDecision::Fire,
            "remaining 16 fires");
    // Spacing.
    require(SlopeTrigger(1).spacing() == 12 && SlopeTrigger(5).spacing() == 60 && SlopeTrigger(8).spacing() == 24 &&
                SlopeTrigger(0).spacing() == 12,
            "W = lcm(12, check_interval)");
    require(SlopeTrigger(5).is_reading(0) && SlopeTrigger(5).is_reading(60) && !SlopeTrigger(5).is_reading(12),
            "readings at iter % W == 0");
    // Fewer than three readings: no decision; a suspension restarts the history.
    {
        std::vector<SlopeTriggerCheck> checks;
        for (int it = 0; it <= 48; ++it) checks.push_back({it, 1e-3 * std::pow(0.999, it), 1e-8, false});
        std::vector<SlopeTriggerRow> rows = slope_trigger_replay(checks, 1, 100000);
        require(rows.size() == 3 && rows[0].iter == 24 && rows[2].iter == 48, "decisions from the third reading");
        checks[30].suspended = true;  // a suspension at a non-reading check
        rows = slope_trigger_replay(checks, 1, 100000);
        require(rows.size() == 1 && rows[0].iter == 24, "a suspension restarts the history");
        for (auto& c : checks) c.suspended = c.iter >= 30;  // still suspended: no second restart
        rows = slope_trigger_replay(checks, 1, 100000);
        require(rows.size() == 1, "no restart while the suspension lasts");
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s tests/fixtures/slope_auto_trigger_g7.txt\n", argv[0]);
        return 2;
    }
    fixture(argv[1]);
    synthetic();
    std::printf("q: largest relative difference to the recorded analysis %.3g\n", g_q_max_rel);
    if (g_failures != 0) {
        std::printf("SLOPE_AUTO_TRIGGER_UNIT FAIL %lld of %lld checks\n", g_failures, g_checks);
        return 1;
    }
    std::printf("SLOPE_AUTO_TRIGGER_UNIT PASS %lld checks, 0 failures\n", g_checks);
    return 0;
}
