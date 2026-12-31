#pragma once
// slopesolver(auto) (G7 stage 3): the trigger rule that decides, between iterations of the CPU mixed sweeps, whether
// the fit makes its one attempt of the mixed network (schur), and the hand-over between the sweeps
// (absorb_fixed_effects_v6_mixed_impl in fe_absorption.cpp) and the regressor that runs the attempt
// (hdfe_regressor_v11.cpp). The rule reads only its arguments: no environment, no clock, no machine load.

#include "hdfe/ieee_bits.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

namespace hdfe::detail {

enum class SlopeTriggerDecision { None, Defer, Wait, Fire };

struct SlopeTriggerEvaluation {
    SlopeTriggerDecision decision = SlopeTriggerDecision::None;  // None: fewer than three readings in the phase
    double u0 = 0.0, u1 = 0.0, u2 = 0.0;  // the three readings, the oldest first
    double q = 0.0;                        // the fastest observed contraction per iteration (0 when not computed)
    bool flat = false;                     // two flat intervals: q = 1, no contraction to extrapolate
    double h = 0.0;                        // the predicted further iterations (finite); remaining when flat
};

// The rule on three successive readings u = update_error / tol of one phase, spaced w iterations apart. It defers
// (no decision) unless the three are finite and u0 >= u1 >= u2 > 1. Otherwise q = min(u1 / u0, u2 / u1)^(1 / w), the
// faster of the two observed contractions. For q < 1 it predicts h = ceil(log(u2) / -log(q)) further iterations and
// fires when min(h, remaining) >= k; with two flat intervals (q >= 1: the prediction is unbounded) it fires when
// remaining >= k, without forming an infinity (these units are compiled with -ffast-math). Either way it needs
// remaining >= 16 (the first periodic check of the network); k counts the iterations spent in the phase and
// remaining = maxiter() - P, P the iterations spent in the fit.
inline SlopeTriggerEvaluation slope_trigger_evaluate(double u0, double u1, double u2, int w, int k,
                                                     int remaining) noexcept {
    SlopeTriggerEvaluation e;
    e.u0 = u0;
    e.u1 = u1;
    e.u2 = u2;
    // IEEE bit-level guards: the including translation units are compiled with -ffast-math.
    if (!(ieee_finite(u0) && ieee_finite(u1) && ieee_finite(u2)) || !(u0 >= u1 && u1 >= u2 && u2 > 1.0)) {
        e.decision = SlopeTriggerDecision::Defer;
        return e;
    }
    e.q = std::pow(std::min(u1 / u0, u2 / u1), 1.0 / static_cast<double>(w));
    bool reach = false;
    if (e.q >= 1.0) {
        e.flat = true;
        e.h = static_cast<double>(remaining);
        reach = remaining >= k;
    } else {
        // For finite readings u0 >= u1 >= u2 > 1, 0 < q < 1: -log(q) > 0 and h is finite (at most about 710 / 2^-53).
        // A q flushed to zero (a ratio below the normal range under flush-to-zero) is an immediate contraction: h = 0.
        e.h = e.q > 0.0 ? std::ceil(std::log(u2) / (-std::log(e.q))) : 0.0;
        reach = std::min(e.h, static_cast<double>(remaining)) >= static_cast<double>(k);
    }
    e.decision = reach && remaining >= 16 ? SlopeTriggerDecision::Fire : SlopeTriggerDecision::Wait;
    return e;
}

// The readings of one phase (one call of the mixed absorber: the primary solve or a refinement stage): the convergence
// checks with iter % W == 0 (iter 0-based, from 0), W = lcm(12, check_interval). A new phase starts a new trigger;
// restart() empties the history when the acceleration is suspended.
class SlopeTrigger {
public:
    explicit SlopeTrigger(int check_interval) noexcept : w_(std::lcm(12, std::max(1, check_interval))) {}
    int spacing() const noexcept { return w_; }
    bool is_reading(int iter) const noexcept { return iter >= 0 && iter % w_ == 0; }
    void restart() noexcept { count_ = 0; }
    // The reading of iteration iter, u = update_error / tol, with remaining = maxiter() - P after it.
    SlopeTriggerEvaluation add(int iter, double u, int remaining) noexcept {
        if (count_ < 3) {
            u_[count_++] = u;
        } else {
            u_[0] = u_[1];
            u_[1] = u_[2];
            u_[2] = u;
        }
        if (count_ < 3) return SlopeTriggerEvaluation{};
        return slope_trigger_evaluate(u_[0], u_[1], u_[2], w_, iter + 1, remaining);
    }

private:
    int w_;
    int count_ = 0;
    double u_[3] = {0.0, 0.0, 0.0};
};

// The rule replayed on the checks of one phase, as the sweeps apply it: a check whose acceleration was suspended while
// the previous one was not restarts the history; every reading with three in the history gives one row. phase_budget is
// the phase's own maximum (maxiter() less the iterations of the earlier phases of the fit).
struct SlopeTriggerCheck {
    int iter = 0;
    double update_error = 0.0;
    double tol = 0.0;
    bool suspended = false;
};
struct SlopeTriggerRow {
    int iter = 0;
    int k = 0;
    int remaining = 0;
    SlopeTriggerEvaluation evaluation;
};
inline std::vector<SlopeTriggerRow> slope_trigger_replay(const std::vector<SlopeTriggerCheck>& checks,
                                                         int check_interval, int phase_budget) {
    SlopeTrigger trigger(check_interval);
    bool suspended = false;
    std::vector<SlopeTriggerRow> rows;
    for (const SlopeTriggerCheck& c : checks) {
        if (c.suspended && !suspended) trigger.restart();
        suspended = c.suspended;
        if (!trigger.is_reading(c.iter)) continue;
        const int remaining = phase_budget - (c.iter + 1);
        const SlopeTriggerEvaluation e = trigger.add(c.iter, c.update_error / c.tol, remaining);
        if (e.decision != SlopeTriggerDecision::None) rows.push_back(SlopeTriggerRow{c.iter, c.iter + 1, remaining, e});
    }
    return rows;
}

// The hand-over of one fit. The regressor sets it (ScopedSlopeAutoHandover) around the primary absorption of an
// eligible slopesolver(auto) fit; the mixed sweeps of that absorption and of its refinement stages read it. attempt
// holds the fit's one network attempt (schur; SlopeAutoAttempt, mixed_network.hpp): it receives maxiter() - P (the
// network takes at most min(1500, that) iterations); accepted, the regressor keeps its result; declined, the sweeps'
// state and their budget stay as they were. The definitions of everything below live in the translation unit that
// compiles mixed_network_impl.hpp, so that the sweeps' unit (fe_absorption.cpp) holds only the calls.
struct SlopeAutoAttempt;
struct SlopeAutoHandover {
    SlopeAutoAttempt* attempt = nullptr;
    int max_iter = 0;              // maxiter() of the fit (M)
    int phases = 0;                // phases (calls of the mixed absorber) started in the fit
    bool fired = false;            // the one attempt of the fit was made
    bool accepted = false;         // and the network's result was accepted
    int fire_phase = 0;            // 1-based phase of the trigger
    int fire_phase_iteration = 0;  // k: iterations of that phase at the trigger
    int fire_iteration = 0;        // P: iterations of the fit at the trigger
    int network_iterations = 0;    // iterations begun by the attempt (the network writes it; a memory decline reads it)
    // The current phase's trigger (slope_auto_open_phase): its readings, the phase's own maximum (maxiter() less the
    // earlier phases' iterations) and tolerance, the acceleration's suspension, a firing reading not yet taken.
    SlopeTrigger trigger{1};
    int phase_max_iter = 0;
    double phase_tol = 0.0;
    bool suspended = false;
    bool pending = false;
    bool open = false;
};

#if defined(_MSC_VER)
#define XHDFE_SLOPE_AUTO_COLD __declspec(noinline)
#elif defined(__GNUC__)
#define XHDFE_SLOPE_AUTO_COLD __attribute__((noinline, cold))
#else
#define XHDFE_SLOPE_AUTO_COLD
#endif

// The calling thread's hand-over: confined to the host thread that runs the fit, as ScopedGpuBackendOverride;
// nullptr outside the primary absorption of an eligible fit. OpenMP workers never read it.
SlopeAutoHandover* slope_auto_handover_current() noexcept;

class ScopedSlopeAutoHandover {
public:
    explicit ScopedSlopeAutoHandover(SlopeAutoHandover* handover) noexcept;
    ~ScopedSlopeAutoHandover() noexcept;
    ScopedSlopeAutoHandover(const ScopedSlopeAutoHandover&) = delete;
    ScopedSlopeAutoHandover& operator=(const ScopedSlopeAutoHandover&) = delete;

private:
    SlopeAutoHandover* previous_ = nullptr;
};

// The sweeps' side, called by absorb_fixed_effects_v6_mixed_impl (the loops test only the phase's constant flag):
//   slope_auto_open_phase  arms the current phase (handover.phases) when the fit's attempt is still to be made and the
//                          phase is eligible (unweighted, on the CPU, stopping on update_error); false: the loops
//                          run as today;
//   slope_auto_observe     the update_error that the stopping test of iteration iter has just computed, after that
//                          test; a suspension of the acceleration restarts the readings; true when the trigger fires;
//   slope_auto_take        after a firing reading, at the end of the iteration: the fit's one attempt, with the
//                          calling thread's OpenMP settings restored after it; true when accepted (the loop stops).
XHDFE_SLOPE_AUTO_COLD bool slope_auto_open_phase(SlopeAutoHandover& handover, int max_iter, double tol,
                                                 int check_interval, bool eligible) noexcept;
XHDFE_SLOPE_AUTO_COLD bool slope_auto_observe(SlopeAutoHandover& handover, int iter, double update_error,
                                              bool suspended) noexcept;
XHDFE_SLOPE_AUTO_COLD bool slope_auto_take(SlopeAutoHandover& handover, int iter);

// True once the fit's network attempt was accepted: the sweeps and the continuation stop and the regressor publishes
// the network's result.
inline bool slope_auto_handed_over() noexcept {
    const SlopeAutoHandover* handover = slope_auto_handover_current();
    return handover != nullptr && handover->accepted;
}

// True on the calling thread during the primary absorption of a fit with regressors and without saved effects, which the
// regressor marks. Only there may absorb_fixed_effects_v6 refine a certified but slow first solve on CUDA (its
// slow_primary). The same absorber also serves the projection of a fit with saved effects and the refinement of stored
// residuals, which stay out.
inline bool& slope_slow_refine_scope() noexcept {
    static thread_local bool open = false;
    return open;
}

class ScopedSlopeSlowRefine {
public:
    explicit ScopedSlopeSlowRefine(bool open) noexcept : previous_(slope_slow_refine_scope()) {
        slope_slow_refine_scope() = open;
    }
    ~ScopedSlopeSlowRefine() noexcept { slope_slow_refine_scope() = previous_; }
    ScopedSlopeSlowRefine(const ScopedSlopeSlowRefine&) = delete;
    ScopedSlopeSlowRefine& operator=(const ScopedSlopeSlowRefine&) = delete;

private:
    bool previous_;
};

#if defined(XHDFE_SLOPE_AUTO_TEST_HOOKS)
// Test builds only (no production build defines XHDFE_SLOPE_AUTO_TEST_HOOKS; tests/slope_auto_contract.py): controls of
// the hand-over that the rule and the data cannot reach on a small panel.
//   fire_at          > 0: the first reading with k >= fire_at fires whatever the rule says (remaining >= 16 still)
//   first_phase      the trigger is evaluated from this phase on (a large value: never)
//   decline_stage    1 the attempt declines after the network's preparation, before assembly; 2 after assembly;
//                    3 after decline_iterations iterations; 4 a worker of the assembly throws std::bad_alloc;
//                    5 the network throws a std::logic_error after its preparation (neither a decline nor memory)
//   second_dispatch  the regressor runs its absorption dispatch a second time in the same fit and publishes that
//                    second result (no route of the product does so for a fit that auto can arm)
//   record           the test observer below appends its readings
struct SlopeAutoTestHooks {
    int fire_at = 0;
    int first_phase = 1;
    int decline_stage = 0;
    int decline_iterations = 0;
    int second_dispatch = 0;
    int record = 0;
};
SlopeAutoTestHooks& slope_auto_test_hooks() noexcept;

// The test observer (ENCOMENDA_ETAPA3.md, Emenda 1, point 4): with record != 0, every convergence check of a mixed
// sweeps' phase that carries the hand-over appends one reading, armed or not, the converging check included: the
// phase, the iteration (0-based), the loop (1 accelerated, 0 plain) and its suspension, u = update_error / tol, the
// sweep's defect sqrt(d1sq) = ||G(gx) - gx|| where the loop computes it (the accelerated loop's Irons-Tuck
// statistics; NaN in the plain loop, which computes no defect) and the working data's norm curr_norm. The rule reads
// none of it.
struct SlopeAutoTestReading {
    int phase = 0;
    int iter = 0;
    int accelerated = 0;
    int suspended = 0;
    double u = 0.0;
    double defect = 0.0;
    double curr_norm = 0.0;
};
std::vector<SlopeAutoTestReading>& slope_auto_test_readings() noexcept;
void slope_auto_test_record(const SlopeAutoHandover& handover, int iter, bool accelerated, bool suspended, double u,
                            double defect, double curr_norm);
#endif

}  // namespace hdfe::detail
