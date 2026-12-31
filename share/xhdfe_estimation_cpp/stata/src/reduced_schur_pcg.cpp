// The reduced-system tier (on by default; XHDFE_REDUCED_PCG=0 turns it off):
// the adapter between the regressor and the self-contained kernel of
// reduced_schur_pcg.hpp. A translation unit of its own, so that the code
// generated for fe_absorption.cpp does not change with the tier.

#include "reduced_schur_pcg_entry.hpp"
#include "ssor_auto_scope.hpp"
#if HDFE_POST_ABSORB_ENABLED
#include "audit/ordinary_certification.hpp"
#endif
#ifdef XHDFE_TIER_PRECODE
#include "tier_precode.hpp"
#endif
#include "fe_absorption_cuda.hpp"
#include "fit_optimisation_log.hpp"
#include "retained_fe_codes.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>
#include <memory>
#include <new>
#include <numeric>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "hdfe/deterministic_parallel.hpp"
#include "hdfe/ieee_bits.hpp"
#include "hdfe/parallel_work_observer.hpp"
#include "reduced_schur_escalation.hpp"
#include "reduced_schur_pcg.hpp"
#ifdef HDFE_USE_CUDA
#include "reduced_schur_pcg_cuda_layout.hpp"
#endif
#include "reduced_schur_runs.hpp"
#include "sparse_rank.hpp"

namespace hdfe {
namespace detail {
namespace {

namespace rp = hdfe::reduced_pcg;

#if defined(XHDFE_STATA_BUILD_CPU)
constexpr char kSsorSetup[] = "XHDFE_REDUCED_PCG_SSOR_SETUP";

bool ssor_setup_enabled(const HdfeOptions& options, const ReducedPcgOutcome* outcome, bool& requested) {
    const auto* controls = active_runtime_controls();
    if (!controls || !controls->keyed() || !optimisation::current || !outcome ||
        outcome->device_products || outcome->keep_effects || options.retain_fixed_effects ||
        options.weighted_cpu_route || options.tolerance_mode != ToleranceMode::ReghdfeComparable ||
        effective_gpu_backend() != GpuBackend::Cpu) return false;
    const auto& backend = (*optimisation::current)[optimisation::Feature::Backend].request;
    if (backend && *backend != static_cast<int>(GpuBackend::Cpu)) return false;
    // Only the fit or session can override this default, including on replay.
    const auto* setting = controls->find(kSsorSetup);
    if (!setting || (setting->origin != RuntimeOrigin::Option &&
                     setting->origin != RuntimeOrigin::StataGlobal)) return true;
    requested = true;
    optimisation::observe_setting(setting);
    return setting->value == "1";
}
#endif

#if HDFE_CERTIFICATE_COMPACT_STATA
constexpr char kCertificateCompact[] = "XHDFE_CERTIFICATE_COMPACT";

bool certificate_compact_enabled(bool& requested) {
    // Read only the fit or session setting. Neither the compatibility mode
    // nor a snapshot with an environmental origin can supply this switch.
    const auto* setting = active_runtime_controls()->find(kCertificateCompact);
    if (!setting || (setting->origin != RuntimeOrigin::Option &&
                     setting->origin != RuntimeOrigin::StataGlobal)) return true;
    requested = true;
    optimisation::observe_setting(setting);
    return setting->value == "1";
}

bool certificate_compact_scope(const HdfeOptions& options, const ReducedPcgOutcome* outcome) {
    const auto* controls = active_runtime_controls();
    if (std::strcmp(XHDFE_STATA_BUILD_CPU, "native") != 0 || !controls ||
        !controls->keyed() || !optimisation::current || !outcome ||
        outcome->device_products || outcome->keep_effects || options.retain_fixed_effects ||
        options.weighted_cpu_route || !options.auto_intent || !options.comparable_intent ||
        options.tolerance_mode != ToleranceMode::ReghdfeComparable) return false;
    const auto& backend = (*optimisation::current)[optimisation::Feature::Backend].request;
    return (!backend || *backend == static_cast<int>(GpuBackend::Cpu)) &&
           effective_gpu_backend() == GpuBackend::Cpu;
}
#endif

#if RPCG_LINUX_CYCLIC
// These switches belong to a Stata call or session only, including on replay.
constexpr char kPanel[] = "XHDFE_EXPERIMENT_PANEL";
constexpr char kPanelAudit[] = "XHDFE_EXPERIMENT_PANEL_AUDIT";
constexpr char kParallelProof[] = "XHDFE_EXPERIMENT_PERIODIC_PROOF";
bool panel_switch(const char* key) {
    const auto* controls = active_runtime_controls();
    const auto* s = controls && controls->keyed() ? controls->find(key) : nullptr;
    if (!s || (s->origin != RuntimeOrigin::Option && s->origin != RuntimeOrigin::StataGlobal)) return false;
    optimisation::observe_setting(s);
    return s->value == "1";
}
#endif

#if RPCG_RHS_GROUPS
constexpr char kRhsGroups[] = "XHDFE_REDUCED_PCG_RHS_GROUPS";

bool rhs_groups_enabled(bool& requested) {
    // Only a Stata fit or session can override the default. Do not query
    // the process environment, even with environment compatibility enabled.
    const auto* controls = active_runtime_controls();
    const auto* setting = controls ? controls->find(kRhsGroups) : nullptr;
    if (!setting || setting->origin == RuntimeOrigin::Environment) return true;
    requested = true;
    optimisation::observe_setting(setting);
    return setting->value == "1";
}
#endif

#if RPCG_FULL_DIAGONAL
constexpr char kFullDiagonal[] = "XHDFE_REDUCED_PCG_FULL_DIAGONAL";

// XHDFE_STATA_BUILD_CPU is set by the build script from the flags used.
// Check the fit's request as well as the effective backend: a CPU override
// cannot qualify a fit originally requested on the device.
const RuntimeControls* full_diagonal_controls() noexcept {
    const auto* controls = active_runtime_controls();
    if (std::strcmp(XHDFE_STATA_BUILD_CPU, "native") != 0 || !controls ||
        controls->legacy_environment() || !controls->keyed() || !optimisation::current) return nullptr;
    const auto& backend = (*optimisation::current)[optimisation::Feature::Backend].request;
    if (backend && *backend != static_cast<int>(GpuBackend::Cpu)) return nullptr;
    return controls;
}
#endif

struct AutomaticSsorTrial {
    bool selected = false;
    const char* status = "auto_ineligible";
    int test_failure = 0;
};

thread_local int fit_depth = 0;
thread_local bool final_printed = false;
thread_local int accepted_team = 0;
thread_local int accepted_workers = 0;
// Point 13 (ReducedPcgFinalKeep): touched only while the trace is on.
thread_local bool final_keeping = false;    // the fit's final lines are kept, not printed
thread_local bool final_kept = false;       // the first of them is in final_kept_fields
thread_local bool final_deferred = false;   // it waits for the end of the outermost fit
thread_local const char* final_fallback = nullptr;
thread_local std::string final_kept_fields;

void emit_final(const std::string& fields) {
    std::ostringstream line;
    line << "xhdfe reduced_pcg event=final " << fields << '\n';
    std::cerr << line.str();
}

bool companion_enabled() {
    namespace opt = optimisation;
    const auto enabled = runtime_cached([] { return opt::exact_switch("XHDFE_REDUCED_PCG_COMPANION", false); });
    opt::inherited(opt::Feature::Companion, enabled);
    if (!enabled) opt::off(opt::Feature::Companion);
    return enabled;
}

// XHDFE_REDUCED_PCG_CHAT_STOP: "0" keeps the tier's stopping rule before D10
// (pre-registration Verifications/perf_stata_path_20261114/d10/); anything
// else, or nothing, applies D10 wherever its scope holds
// (reduced_pcg_chat_stop_applies). Read once per process; the stop, the
// declines and the cache tag all follow this one reading.
bool chat_stop_switch() {
    const auto on = runtime_cached([] { return optimisation::exact_switch("XHDFE_REDUCED_PCG_CHAT_STOP", true); });
    optimisation::inherited(optimisation::Feature::ChatStop, on);
    if (!on) optimisation::off(optimisation::Feature::ChatStop);
    return on;
}

// S1 (perf/joint-factor-20261130): the process value of the joint factor's switch,
// XHDFE_REDUCED_PCG_JOINT: exactly "0" off, exactly "1" on, anything else or nothing the built-in
// value (kReducedPcgJointBuiltIn, on). Read once per process, in this one place; a fit's own request
// (HdfeOptions::reduced_pcg_joint) overrides it (reduced_pcg_joint_effective).
bool joint_switch() {
    const auto on = runtime_cached([] {
        return optimisation::exact_switch("XHDFE_REDUCED_PCG_JOINT", kReducedPcgJointBuiltIn);
    });
    optimisation::inherited(optimisation::Feature::Joint, on);
    if (!on) optimisation::off(optimisation::Feature::Joint);
    return on;
}

// XHDFE_REDUCED_PCG_JOINT_NULL: exactly "0" keeps the refusal of a column whose verdict only the exact null
// directions of the reduced system exceed (rp::Config::joint_null), as before 23dec2026; read once per process.
bool joint_null_switch() {
    return runtime_cached([] { return optimisation::exact_switch("XHDFE_REDUCED_PCG_JOINT_NULL", true); });
}

// XHDFE_REDUCED_PCG_FIXED_LOOPS: exactly "0" keeps the generic loop of the operator and the equal groups of columns
// (rp::Config::fixed_loops); read once per process, and only in the builds that offer the other ones.
bool fixed_loops_switch() {
    return RPCG_FIXED_LOOPS &&
           runtime_cached([] { return optimisation::exact_switch("XHDFE_REDUCED_PCG_FIXED_LOOPS", true); });
}

// XHDFE_REDUCED_PCG_JOINT_BLOCKS: exactly "0" keeps the general passes of the joint factor and Eigen's factorisation
// for all of it (rp::escalation::Constants), as before 24dec2026; read once per process.
bool joint_blocks_switch() {
    return runtime_cached([] { return optimisation::exact_switch("XHDFE_REDUCED_PCG_JOINT_BLOCKS", true); });
}

// XHDFE_REDUCED_PCG_NARROW: exactly "0" keeps the memory and the price of the joint factor by the columns of the fit
// (rp::cpu_admission_budget, rp::Config::narrow_groups), as before 24dec2026; read once per process.
bool narrow_switch() {
    return runtime_cached([] { return optimisation::exact_switch("XHDFE_REDUCED_PCG_NARROW", true); });
}

rp::escalation::Constants joint_constants() {
    rp::escalation::Constants constants = rp::escalation::product_constants();
    constants.dense_border = constants.short_columns = joint_blocks_switch();
    constants.declared_steps = narrow_switch();
    return constants;
}

// XHDFE_REDUCED_PCG_WEIGHTS: exactly "0" keeps weighted fits out of the tier; read once per process.
bool weights_switch() {
    return runtime_cached([] { return optimisation::exact_switch("XHDFE_REDUCED_PCG_WEIGHTS", true); });
}

// Up to this ratio between weights the sums of the heaviest level round to 1.5e-11 of the lightest rows, and one solve
// is enough. Beyond it the tier solves again on the residuals, at most this many times (Config::weighted_passes). Of
// 2000 random panels, 88 took five to twelve passes and nearly all the others at most four (24dec2026).
constexpr double kPlainWeights = 65536.0;
constexpr int kWeightedPasses = 12;

// The power of two that brings the largest weight into [1, 2): weights times 2^k are then the same numbers. 0 when the
// tier does not take the weights: one that is not positive and finite, or two more than 2^80 apart, beyond which the
// sums in two words no longer tell a segment from its part. `ratio`: the largest over the smallest.
double tier_weight_scale(const Eigen::VectorXd& weights, const rp::internal::Team& team, int blocks, double& ratio) {
    const int n = static_cast<int>(weights.size()), parts = std::max(1, std::min(blocks, n));
    std::vector<double> least(static_cast<std::size_t>(parts)), most(static_cast<std::size_t>(parts), 0.0);
    std::vector<char> refused(static_cast<std::size_t>(parts), 0);
    team.run(parts, [&](int b) {
        const int i0 = static_cast<int>(rp::internal::part_begin(n, b, parts));
        const int i1 = static_cast<int>(rp::internal::part_begin(n, b + 1, parts));
        double low = weights[i0], high = low;
        bool usable = true;
        for (int i = i0; i < i1; ++i) {
            const double w = weights[i];
            usable = usable && w > 0.0 && hdfe::detail::ieee_finite(w);
            low = std::min(low, w);
            high = std::max(high, w);
        }
        least[static_cast<std::size_t>(b)] = low;
        most[static_cast<std::size_t>(b)] = high;
        refused[static_cast<std::size_t>(b)] = usable ? 0 : 1;
    });
    if (std::find(refused.begin(), refused.end(), 1) != refused.end()) return 0.0;
    const double low = *std::min_element(least.begin(), least.end()), high = *std::max_element(most.begin(), most.end());
    const double scale = std::ldexp(1.0, -std::ilogb(high));
    ratio = high / low;
    return hdfe::detail::ieee_finite(scale) && low * scale >= std::ldexp(1.0, -80) ? scale : 0.0;
}

// S1, tests only: XHDFE_TEST_REDUCED_PCG_JOINT, comma-separated, read once and only while S1
// applies: "force" makes the probe at 6 accept whatever its rate and the work (the hard budgets
// and the memory still hold; rp::Config::test_joint_force), "fail:STEP" makes the build fail at
// STEP (admission, probe, pattern, values, order, symbolic, numeric, pivot) or the continuation
// fail right after the restart's application (restart). With any of them the cache key carries
// one more word (reduced_pcg_joint_hook_word).
struct JointTestHooks {
    bool force = false;
    int fail_at = 0;
    bool memory_after_build = false;  // round 02 (Astra): a memory decline in a later group after Built
    bool count_fail = false;          // round 02 (Astra): the count fails (a transient failure)
    bool fine_alloc_once = false;     // round 03 (Astra): the finer blocks fail in the joint attempt only
    bool second_engine_fail = false;  // round 03 (Astra): the engine of the coarse repetition cannot be created
    bool any = false;
};

const JointTestHooks& joint_test_hooks() {
    static const JointTestHooks hooks = [] {
        JointTestHooks h;
        const char* e = std::getenv("XHDFE_TEST_REDUCED_PCG_JOINT");
        if (e == nullptr) return h;
        std::string rest(e);
        while (!rest.empty()) {
            const std::size_t comma = rest.find(',');
            const std::string item = rest.substr(0, comma);
            rest = comma == std::string::npos ? std::string() : rest.substr(comma + 1);
            if (item == "force") {
                h.force = true;
                h.any = true;
            } else if (item == "memory_after_build") {
                h.memory_after_build = true;
                h.any = true;
            } else if (item == "count_fail") {
                h.count_fail = true;
                h.any = true;
            } else if (item == "fine_alloc_once") {
                h.fine_alloc_once = true;
                h.any = true;
            } else if (item == "second_engine_fail") {
                h.second_engine_fail = true;
                h.any = true;
            } else if (item.rfind("fail:", 0) == 0) {
                const std::string step = item.substr(5);
                for (int s = static_cast<int>(rp::EscalationStep::Admission);
                     s <= static_cast<int>(rp::EscalationStep::Restart); ++s)
                    if (step == rp::escalation_step_name(static_cast<rp::EscalationStep>(s))) {
                        h.fail_at = s;
                        h.any = true;
                    }
            }
        }
        return h;
    }();
    return hooks;
}

// S1 reads the fit's effective tolerance (the verdict's theta); it applies only when that is
// finite and positive.
bool joint_tolerance_ok(double tol) {
    return hdfe::detail::ieee_finite(tol) && tol > 0.0;
}

// XHDFE_REDUCED_PCG_PREFETCH: how many cells ahead the segment pass of the
// tier's operator requests the rows of the effects that do not fit in cache
// (rp::Config::prefetch_cells). "0" keeps the loop of 2.34.1 for every
// shape; an integer from 1 to 4096 replaces the default distance; anything
// else, or nothing, keeps the default. The bits of the fit do not depend on
// it. Read once per process.
int prefetch_cells_switch(int fallback) {
    const int value = runtime_cached([] {
        const char* e = runtime_value("XHDFE_REDUCED_PCG_PREFETCH");
        if (e == nullptr || e[0] == '\0') return -1;
        char* end = nullptr;
        const long parsed = std::strtol(e, &end, 10);
        if (end == e || *end != '\0' || parsed < 0 || parsed > 4096) return -1;
        return static_cast<int>(parsed);
    });
    return optimisation::env_tuning("XHDFE_REDUCED_PCG_PREFETCH",
        value >= 0 ? value : fallback, value >= 0 ? optimisation::Environment : optimisation::Builtin);
}

// XHDFE_REDUCED_PCG_APPLY_FINE (package A, item A1, 22nov2026; package D,
// 23nov2026): the process value of the finer blocks of the segment pass
// (rp::Config::apply_fine), for a fit that makes no request of its own
// (HdfeOptions::reduced_pcg_apply_fine): "auto" or an integer from 0 to 8, 0
// read as 1 (rp::parse_apply_fine_request), otherwise the built-in value
// kReducedPcgApplyFineBuiltIn. A factor above 1 changes the last bits of the
// fits the kernel takes; 1 keeps the blocks and the bits of 2.34.2 (the key of a
// fit the tier can take carries the partition since package D, 3.1, at 1 too).
// Read once per process.
struct ApplyFineProcess {
    int value = kReducedPcgApplyFineBuiltIn;
    bool from_environment = false;
};

ApplyFineProcess apply_fine_process() {
    return runtime_cached([] {
        ApplyFineProcess p;
        const int parsed = rp::parse_apply_fine_request(runtime_value("XHDFE_REDUCED_PCG_APPLY_FINE"));
        if (parsed != 0) {
            p.value = parsed;
            p.from_environment = true;
        }
        return p;
    });
}

static_assert(rp::kApplyFineAuto == kReducedPcgApplyFineAuto,
              "the automatic request has one value in the kernel and in HdfeOptions");
static_assert(kReducedPcgApplyFineBuiltIn == kReducedPcgApplyFineAuto ||
                  (kReducedPcgApplyFineBuiltIn >= 1 && kReducedPcgApplyFineBuiltIn <= rp::kMaxApplyFine),
              "the built-in value of the finer blocks is automatic or a factor from 1 to 8");

// A request of the fit itself: automatic or an explicit factor from 1 to 8.
bool fit_requests_apply_fine(const HdfeOptions& options) {
    const int asked = options.reduced_pcg_apply_fine;
    return asked == kReducedPcgApplyFineAuto || (asked >= 1 && asked <= rp::kMaxApplyFine);
}

// XHDFE_TEST_REDUCED_PCG_DECLINE: decline at a fixed stage (tests only);
// bad_alloc throws std::bad_alloc during the adapter's setup, which only the
// last-resort exit below can turn into a decline. Package D: fine_alloc makes
// the reservation of the finer blocks fail (the coarse blocks run), fine_memory
// makes an attempt that took the finer blocks decline for memory (the
// repetition on the coarse blocks follows), fine_retry_throw does the same and
// then throws std::bad_alloc where the repetition starts (round 09, A).
int forced_decline_stage() {
    static const int stage = [] {
        const char* e = std::getenv("XHDFE_TEST_REDUCED_PCG_DECLINE");
        if (e == nullptr) return 0;
        const std::string value(e);
        if (value == "geometry") return 1;
        if (value == "iterate") return 2;
        if (value == "residuals") return 3;
        if (value == "certificate") return 4;
        if (value == "bad_alloc") return 5;
        if (value == "fine_alloc") return 6;
        if (value == "fine_memory") return 7;
        if (value == "fine_retry_throw") return 8;  // round 09, A: fine_memory, then a throw where the repetition starts
        return 0;
    }();
    return stage;
}

// The adapter's last exit, reached when the setup or the reporting of a
// decline throws: the attempt is declined and the outcome says so without
// allocating (a decline already recorded keeps its reason and iterations);
// the final trace line is written only if that still works.
std::optional<AbsorptionResult> decline_last_resort(ReducedPcgOutcome* outcome, const char* reason,
                                                    int iterations) noexcept {
    if (outcome != nullptr && outcome->status != 2) {
        outcome->status = 2;
        outcome->reason = reason;
        outcome->iterations = iterations;
    }
    try {
        const char* recorded = outcome != nullptr ? outcome->reason : reason;
        const int spent = outcome != nullptr ? outcome->iterations : iterations;
        reduced_pcg_final_line(std::string("status=declined reason=") + recorded +
                               " column=-1 iterations=" + std::to_string(spent) + " rel=-1");
    } catch (...) {
    }
    return std::nullopt;
}

// The two tolerance formulas of src/fe_absorption.cpp, restated for this
// unit (keep them in step with the originals):
// effective_absorption_tolerance (fe_absorption.cpp:435-441) and
// krylov_parity_tolerance (fe_absorption.cpp:443-455) as MLSMR sees it,
// i.e. with absorption_method = Mlsmr.
double effective_tolerance(const HdfeOptions& options) {
    if (options.tol > 0.0 && options.tolerance_mode == ToleranceMode::ReghdfeComparable)
        return std::min(options.tol, 1.0e-9);
    return options.tol;
}

double mlsmr_parity_tolerance(const HdfeOptions& options) {
    const double tol = effective_tolerance(options);
    const bool parity_mode = options.tolerance_mode == ToleranceMode::ReghdfeComparable ||
                             options.tolerance_mode == ToleranceMode::StrictResidual;
    if (tol > 0.0 && parity_mode && options.ordinary_krylov_parity_floor) return std::min(tol, 1.0e-11);
    return tol;
}

void observer_begin(void* context, int team) {
    static_cast<ParallelWorkObserver*>(context)->begin_region(team);
}
void observer_observe(void* context) {
    static_cast<ParallelWorkObserver*>(context)->observe_work();
}
void observer_end(void* context) {
    static_cast<ParallelWorkObserver*>(context)->end_region();
}

struct CompactCodes {
    std::vector<int> codes;
    int levels = 0;
    int min_id = 0;  // of the raw ids, for the certificate (certify_tier_absorption)
    int max_id = 0;
};

struct CompactTimings {
    bool enabled;
    double presize = 0.0;
    double range = 0.0;
    double zero = 0.0;
    double mark = 0.0;
    double count = 0.0;
    double ranks = 0.0;
    double remap = 0.0;
    double sparse_index = 0.0;
    double sparse_remap = 0.0;
    double sorted = 0.0;
};

// The sorted branch of compact_codes(): a sort of (id, row) pairs, codes in
// increasing order of the ids; returns the number of distinct ids.
int sorted_compact_codes(const int* src, int n, int* codes) {
    std::vector<std::pair<int, int>> keyed(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) keyed[static_cast<std::size_t>(i)] = {src[i], i};
    std::sort(keyed.begin(), keyed.end());
    int next = -1;
    int previous = 0;
    for (std::size_t i = 0; i < keyed.size(); ++i) {
        if (next < 0 || keyed[i].first != previous) {
            ++next;
            previous = keyed[i].first;
        }
        codes[static_cast<std::size_t>(keyed[i].second)] = next;
    }
    return next + 1;
}

// Codes 0..G-1 in increasing order of the raw ids, so G is the number of
// distinct ids (num_levels_present of the absorbers' indexers): a dense remap
// over [min, max] when that range is at most 2n; otherwise the same ranks from
// the bitmap index of src/sparse_rank.hpp on the team when it fits its budget
// or from the CPU tier's ordered or radix pass when it does not. A sort of
// (id, row) pairs remains the fallback and the XHDFE_SPARSE_RANK=0 path.
// `presized`, when the caller sized it to n beforehand (on the team, beside the
// other effects' vectors: see the caller), becomes the code vector instead of
// a vector value-initialised here, in series.
CompactCodes compact_codes(const Eigen::VectorXi& raw, const rp::internal::Team& team, int blocks,
                           std::vector<int>* presized = nullptr, CompactTimings* timings = nullptr,
                           bool cpu_sort = false) {
    rp::internal::ProfileLaps laps(timings && timings->enabled);
    CompactCodes out;
    const int n = static_cast<int>(raw.size());
    if (presized != nullptr && presized->size() == static_cast<std::size_t>(n))
        out.codes = std::move(*presized);
    else
        out.codes.resize(static_cast<std::size_t>(n));
    if (n == 0) return out;
    const int* src = raw.data();
    const int parts = std::max(1, std::min(blocks, n));
    std::vector<int> low(static_cast<std::size_t>(parts)), high(static_cast<std::size_t>(parts));
    team.run(parts, [&](int b) {
        const int i0 = static_cast<int>(rp::internal::part_begin(n, b, parts));
        const int i1 = static_cast<int>(rp::internal::part_begin(n, b + 1, parts));
        int lo = src[i0], hi = src[i0];
        for (int i = i0 + 1; i < i1; ++i) {
            lo = std::min(lo, src[i]);
            hi = std::max(hi, src[i]);
        }
        low[static_cast<std::size_t>(b)] = lo;
        high[static_cast<std::size_t>(b)] = hi;
    });
    const int min_id = *std::min_element(low.begin(), low.end());
    const int max_id = *std::max_element(high.begin(), high.end());
    out.min_id = min_id;
    out.max_id = max_id;
    const long long range = static_cast<long long>(max_id) - static_cast<long long>(min_id) + 1LL;
    if (timings) laps.lap(timings->range);
    if (range > 0 && range <= 2LL * n) {
        const std::size_t size = static_cast<std::size_t>(range);
        std::unique_ptr<std::atomic<unsigned char>[]> seen(new std::atomic<unsigned char>[size]);
        // The flags, the ranks and the remap over [min, max] in `parts` fixed
        // ranges of ids on the team (30nov2026; serial before): the counts of
        // the ranges, their prefix, then the ranks of each range in increasing
        // order of the ids, the remap the serial loop formed.
        const long long id_range = static_cast<long long>(size);
        team.run(parts, [&](int b) {
            const std::size_t g0 = static_cast<std::size_t>(rp::internal::part_begin(id_range, b, parts));
            const std::size_t g1 = static_cast<std::size_t>(rp::internal::part_begin(id_range, b + 1, parts));
            for (std::size_t i = g0; i < g1; ++i) seen[i].store(0, std::memory_order_relaxed);
        });
        if (timings) laps.lap(timings->zero);
        team.run(parts, [&](int b) {
            const int i0 = static_cast<int>(rp::internal::part_begin(n, b, parts));
            const int i1 = static_cast<int>(rp::internal::part_begin(n, b + 1, parts));
            for (int i = i0; i < i1; ++i) {
                std::atomic<unsigned char>& flag = seen[static_cast<std::size_t>(src[i] - min_id)];
                if (flag.load(std::memory_order_relaxed) == 0) flag.store(1, std::memory_order_relaxed);
            }
        });
        if (timings) laps.lap(timings->mark);
        std::unique_ptr<int[]> remap(new int[size]);
        std::vector<int> first_rank(static_cast<std::size_t>(parts) + 1U, 0);
        team.run(parts, [&](int b) {
            const std::size_t g0 = static_cast<std::size_t>(rp::internal::part_begin(id_range, b, parts));
            const std::size_t g1 = static_cast<std::size_t>(rp::internal::part_begin(id_range, b + 1, parts));
            int present = 0;
            for (std::size_t g = g0; g < g1; ++g) present += seen[g].load(std::memory_order_relaxed) != 0 ? 1 : 0;
            first_rank[static_cast<std::size_t>(b) + 1U] = present;
        });
        for (int b = 0; b < parts; ++b)
            first_rank[static_cast<std::size_t>(b) + 1U] += first_rank[static_cast<std::size_t>(b)];
        if (timings) laps.lap(timings->count);
        team.run(parts, [&](int b) {
            const std::size_t g0 = static_cast<std::size_t>(rp::internal::part_begin(id_range, b, parts));
            const std::size_t g1 = static_cast<std::size_t>(rp::internal::part_begin(id_range, b + 1, parts));
            int rank = first_rank[static_cast<std::size_t>(b)];
            for (std::size_t g = g0; g < g1; ++g)
                remap[g] = seen[g].load(std::memory_order_relaxed) != 0 ? rank++ : -1;
        });
        const int next = first_rank[static_cast<std::size_t>(parts)];
        if (timings) laps.lap(timings->ranks);
        team.run(parts, [&](int b) {
            const int i0 = static_cast<int>(rp::internal::part_begin(n, b, parts));
            const int i1 = static_cast<int>(rp::internal::part_begin(n, b + 1, parts));
            for (int i = i0; i < i1; ++i)
                out.codes[static_cast<std::size_t>(i)] = remap[static_cast<std::size_t>(src[i] - min_id)];
        });
        out.levels = next;
        if (timings) laps.lap(timings->remap);
        return out;
    }
    const auto sparse_t0 = std::chrono::steady_clock::now();
    bool allocation_failed = false;
    if (sparse_rank::enabled()) {
        const auto verify = [&] {
            if (!sparse_rank::verify_enabled()) return;
            std::vector<int> ref(static_cast<std::size_t>(n));
            const int ref_levels = sorted_compact_codes(src, n, ref.data());
            sparse_rank::verify_check(ref_levels == out.levels, "tier_codes", "levels");
            sparse_rank::verify_check(ref == out.codes, "tier_codes", "codes");
            sparse_rank::verify_ok("tier_codes");
        };
        const auto run = [&team](int units, auto&& body) { team.run(units, body); };
        sparse_rank::Index index;
        if (sparse_rank::build_index(src, n, min_id, max_id, run, index)) {
            if (timings) laps.lap(timings->sparse_index);
            sparse_rank::map_ranks(src, n, index, out.codes.data(), run);
            if (timings) laps.lap(timings->sparse_remap);
            out.levels = index.levels;
            index.clear();
            verify();
            sparse_rank::profile_line("tier_codes", "bitmap", "index", n, min_id, max_id,
                                      out.levels, team.threads(), sparse_t0);
            return out;
        }
        if (timings) laps.lap(timings->sparse_index);
        if (cpu_sort && team.threads() > 1 && parts > 1 && effective_gpu_backend() == GpuBackend::Cpu) {
            const auto sorted = sparse_rank::sort_sparse_codes(
                src, n, out.codes.data(), out.levels, team, low, high);
            if (sorted.path) {
                if (timings) laps.lap(timings->sorted);
                verify();
                sparse_rank::profile_line("tier_codes", sorted.path, "bitmap_budget", n, min_id, max_id,
                                          out.levels, sorted.team, sparse_t0, sorted.workers);
                return out;
            }
            allocation_failed = sorted.allocation_failed;
        }
    }
    out.levels = sorted_compact_codes(src, n, out.codes.data());
    if (timings) laps.lap(timings->sorted);
    sparse_rank::profile_line("tier_codes", "serial", allocation_failed ? "memory" : sparse_rank::serial_reason(),
                              n, min_id, max_id, out.levels, 1, sparse_t0);
    return out;
}

double since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

#ifdef HDFE_STATA_RETAINED_FE
// Only an eligible attempt pays for the ranks. The original scan shift
// still indexes the table, including the empty levels at either end.
bool retained_ranks(retained_fe::Dimension& col, const rp::internal::Team& team, int blocks,
                    rp::internal::ProfileLaps& laps, CompactTimings& timings) {
    int* table = col.table.get();
    if (!table) return true;
    // At most one counter per part: a single pass avoids two team launches.
    if (col.groups <= blocks) {
        int next = 0;
        for (int g = 0; g < col.groups; ++g) table[g] = table[g] > 0 ? next++ : -1;
        laps.lap(timings.ranks);
        return next == col.levels;
    }
    std::vector<int> first(static_cast<std::size_t>(blocks) + 1U, 0);
    team.run(blocks, [&](int b) {
        const int lo = deterministic_parallel_chunk_begin(col.groups, b, blocks);
        const int hi = deterministic_parallel_chunk_end(col.groups, b, blocks);
        int count = 0;
        for (int g = lo; g < hi; ++g) count += table[g] > 0;
        first[b + 1] = count;
    });
    for (int b = 0; b < blocks; ++b) first[b + 1] += first[b];
    laps.lap(timings.count);
    if (first.back() != col.levels) return false;
    team.run(blocks, [&](int b) {
        const int lo = deterministic_parallel_chunk_begin(col.groups, b, blocks);
        const int hi = deterministic_parallel_chunk_end(col.groups, b, blocks);
        int rank = first[b];
        for (int g = lo; g < hi; ++g) table[g] = table[g] > 0 ? rank++ : -1;
    });
    laps.lap(timings.ranks);
    return true;
}

struct RetainedAttempt {
    retained_fe::Delivery* delivery = retained_fe::Delivery::active;
    retained_fe::Offer offer;
    int attempt = 0, direct = 0, tables = 0, verified = 0;
    bool requested = false, accepted = false;

    RetainedAttempt(const retained_fe::Columns& fes, int n, const HdfeOptions& options,
                    const ReducedPcgOutcome* outcome, bool allowed) noexcept {
        if (!delivery) return;
        auto packet = std::move(delivery->pending);
        if (delivery->fit != optimisation::current || delivery->owner != &fes ||
            delivery->options != &options || delivery->rows != n || n <= 0) {
            retained_fe::Delivery::active = nullptr;
            delivery = nullptr;
            return;
        }
        attempt = ++delivery->attempts;
        // Only profiling needs to recognise subsequent attempts.
        if (!delivery->profile) retained_fe::Delivery::active = nullptr;
        if (!packet || attempt != 1 || !packet->bound || packet->fields.size() != fes.size() ||
            !allowed || !outcome || outcome->device_products || options.weighted_cpu_route ||
            options.weights_are_frequencies || !options.auto_intent || !options.comparable_intent ||
            options.tolerance_mode != ToleranceMode::ReghdfeComparable) return;
        requested = packet->requested;
        offer = std::move(packet);
    }

    ~RetainedAttempt() {
        if (delivery && delivery->profile)
            std::fprintf(stderr, "cpu_profile label=retained_fe_codes attempt=%d retry=%d"
                         " direct=%d tables=%d declined=%zu verified=%d failed=%d accepted=%d\n",
                         attempt, attempt > 1, direct, tables, delivery->owner->size() - direct - tables,
                         verified, delivery->failed, accepted);
    }

    bool inconsistent() const {
        if (!offer->verify) return false;
        delivery->failed = true;
        throw retained_fe::VerificationFailure{};
    }

    // The usual presized vector stays with the caller until every row and
    // any requested comparison have succeeded. On a miss compact_codes
    // overwrites all its entries, even after an interrupted remap.
    bool apply(const retained_fe::Columns& fes, std::size_t d, int n, const rp::internal::Team& team,
               int blocks, std::vector<int>& presized, CompactTimings& timings, CompactCodes& out) {
        if (!offer) return false;
        auto col = std::move(offer->fields[d]);
        if (!col.matches(fes, d, n) || presized.size() != static_cast<std::size_t>(n)) return false;
        try {
            rp::internal::ProfileLaps laps(timings.enabled);
            if (!retained_ranks(col, team, blocks, laps, timings)) return inconsistent();
            const int* const raw = col.raw;
            const int* const table = col.table.get();
            int* const codes = presized.data();
            const unsigned minimum = col.minimum, width = col.maximum - col.minimum;
            std::vector<unsigned char> invalid(static_cast<std::size_t>(blocks));
            team.run(blocks, [&](int b) {
                const int lo = deterministic_parallel_chunk_begin(n, b, blocks);
                const int hi = deterministic_parallel_chunk_end(n, b, blocks);
                unsigned bad = 0;
                if (!table) {
                    for (int i = lo; i < hi; ++i) {
                        const unsigned offset = static_cast<unsigned>(raw[i]) - minimum;
                        bad |= offset > width;
                        codes[i] = static_cast<int>(offset);
                    }
                } else {
                    for (int i = lo; i < hi; ++i) {
                        if (static_cast<unsigned>(raw[i]) - minimum > width) { bad = 1; break; }
                        const int rank = table[raw[i] - col.shift];
                        bad |= static_cast<unsigned>(rank) >= static_cast<unsigned>(col.levels);
                        codes[i] = rank;
                    }
                }
                invalid[b] = bad != 0;
            });
            const bool had_table = bool(col.table);
            col.table.reset();
            laps.lap(timings.remap);
            if (std::find(invalid.begin(), invalid.end(), 1) != invalid.end()) return inconsistent();
            if (offer->verify) {
                const rp::internal::Team proof(team.threads(), {}, 8 * blocks);
                const auto ref = compact_codes(fes[d], proof, blocks);
                if (ref.levels != col.levels || ref.min_id != col.minimum ||
                    ref.max_id != col.maximum || ref.codes != presized) return inconsistent();
                ++verified;
            }
            out = CompactCodes{std::move(presized), col.levels, col.minimum, col.maximum};
            if (had_table) ++tables;
            else ++direct;
            return true;
        } catch (const std::bad_alloc&) {
            return false;
        }
    }
};
#endif

// XHDFE_SHARED_FE_CODING: "0" makes the attempt's certificate number the
// identifiers again, as before phase 2 of the Stata-path plan (design note
// Verifications/perf_stata_path_20261114/fase2/DESENHO_FASE2.md, section 6);
// anything else, or nothing, hands it the attempt's codes. Read once per process.
bool shared_fe_coding_enabled() {
    namespace opt = optimisation;
    const auto request = runtime_cached([] { return opt::exact_switch("XHDFE_SHARED_FE_CODING", true); });
    return opt::env_tuning("XHDFE_SHARED_FE_CODING", request.value, request.source);
}

}  // namespace

bool reduced_pcg_enabled() {
    const auto enabled = runtime_cached([] { return optimisation::exact_switch("XHDFE_REDUCED_PCG", true); });
    optimisation::inherited(optimisation::Feature::Reduced, enabled);
    if (!enabled) optimisation::off(optimisation::Feature::Reduced);
    return enabled;
}

int reduced_pcg_trace_level() {
    return runtime_cached([] {
        const char* e = runtime_value("XHDFE_REDUCED_PCG_TRACE");
        // An empty value is level 0; e[1] is read only after e[0] proved non-empty.
        if (e == nullptr || e[0] == '\0' || e[1] != '\0') return 0;
        return e[0] == '1' ? 1 : (e[0] == '2' ? 2 : 0);
    });
}

bool reduced_pcg_effective(const HdfeOptions& options) {
    switch (options.reduced_pcg) {
        case ReducedPcgRequest::On:
            return true;
        case ReducedPcgRequest::Off:
            return false;
        case ReducedPcgRequest::Default:
        default:
            return reduced_pcg_enabled();
    }
}

bool reduced_pcg_chat_stop_applies(const HdfeOptions& options, double accept_trigger) {
    if (!chat_stop_switch()) return false;
    // The certificate's limit (certify_absorption_result, fe_absorption.cpp:
    // 24997-24999): D10 applies only when the trigger is the threshold in force.
    const double certificate_limit = std::max(8.0 * std::max(0.0, effective_tolerance(options)),
                                              64.0 * std::numeric_limits<double>::epsilon());
    return accept_trigger > 0.0 && certificate_limit >= accept_trigger;
}

bool reduced_pcg_split_effective(const HdfeOptions& options) noexcept {
    if (options.reduced_pcg_split != ReducedPcgRequest::Default)
        return options.reduced_pcg_split == ReducedPcgRequest::On;
    const auto enabled = runtime_cached([] { return optimisation::exact_switch("XHDFE_REDUCED_PCG_SPLIT", false); });
    optimisation::inherited(optimisation::Feature::Split, enabled);
    if (!enabled) optimisation::off(optimisation::Feature::Split);
    return enabled;
}

bool reduced_pcg_runs_effective(const HdfeOptions& options) noexcept {
    if (options.reduced_pcg_runs == ReducedPcgRequest::Default) return kReducedPcgRunsBuiltIn;
    return options.reduced_pcg_runs == ReducedPcgRequest::On;
}

bool reduced_pcg_joint_enabled() {
    return joint_switch();
}

bool reduced_pcg_joint_effective(const HdfeOptions& options) {
    switch (options.reduced_pcg_joint) {
        case ReducedPcgRequest::On:
            return true;
        case ReducedPcgRequest::Off:
            return false;
        case ReducedPcgRequest::Default:
        default:
            return joint_switch();
    }
}

bool reduced_pcg_joint_applies(const HdfeOptions& options, double accept_trigger) {
    return reduced_pcg_joint_effective(options) && reduced_pcg_chat_stop_applies(options, accept_trigger) &&
           joint_tolerance_ok(effective_tolerance(options));
}

bool reduced_pcg_joint_null_enabled() { return joint_null_switch(); }

#if RPCG_RHS_GROUPS
bool reduced_pcg_rhs_groups_enabled(bool& requested) { return rhs_groups_enabled(requested); }
#endif

bool reduced_pcg_fixed_loops_enabled() { return fixed_loops_switch(); }

bool reduced_pcg_joint_blocks_enabled() { return joint_blocks_switch(); }

bool reduced_pcg_narrow_enabled() { return narrow_switch(); }

bool reduced_pcg_weights_enabled() { return weights_switch(); }

std::uint64_t reduced_pcg_joint_hook_word() {
    // "JOINT" in the high bytes; the force flag and the failing step in the low ones.
    const JointTestHooks& h = joint_test_hooks();
    if (!h.any) return 0;
    return 0x4a4f494e54000000ULL | (h.force ? 0x100ULL : 0ULL) | (h.memory_after_build ? 0x200ULL : 0ULL) |
           (h.count_fail ? 0x400ULL : 0ULL) | (h.fine_alloc_once ? 0x800ULL : 0ULL) |
           (h.second_engine_fail ? 0x1000ULL : 0ULL) | static_cast<std::uint64_t>(h.fail_at);
}

int reduced_pcg_apply_fine_request(const HdfeOptions& options) {
    return fit_requests_apply_fine(options) ? options.reduced_pcg_apply_fine : apply_fine_process().value;
}

int reduced_pcg_apply_fine_source(const HdfeOptions& options) {
    if (fit_requests_apply_fine(options)) return 1;
    if (!apply_fine_process().from_environment) return 3;
    const auto source = optimisation::setting_source("XHDFE_REDUCED_PCG_APPLY_FINE", optimisation::Environment);
    return source == optimisation::Option ? 1 : source == optimisation::Global ? 4 : 2;
}

int reduced_pcg_apply_fine_effective(const HdfeOptions& options) {
    const int fine = reduced_pcg_apply_fine_request(options);
    if (fine == 1 || !rp::internal::kHintedSegmentKernel ||
        prefetch_cells_switch(rp::Config().prefetch_cells) <= 0)
        return 1;
    return fine;
}

std::uint64_t reduced_pcg_apply_fine_auto_rule() {
    return (static_cast<std::uint64_t>(rp::internal::kAutoApplyFineRuleVersion) << 56) ^
           (static_cast<std::uint64_t>(rp::kMaxApplyFine) << 48) ^
           static_cast<std::uint64_t>(rp::internal::kAutoApplyFineMinCells);
}

ReducedPcgFitScope::ReducedPcgFitScope() : ReducedPcgFitScope(reduced_pcg_enabled()) {}

ReducedPcgFitScope::ReducedPcgFitScope(bool enabled) {
    if (!enabled || reduced_pcg_trace_level() <= 0) return;
    counted_ = true;
    if (fit_depth++ == 0) final_printed = false;
}

ReducedPcgFitScope::~ReducedPcgFitScope() {
    if (!counted_) return;
    if (--fit_depth == 0 && final_deferred) {
        // The line ReducedPcgFinalKeep::publish deferred: the fit's own when
        // it ended with estimates, the line of the code before otherwise.
        final_deferred = false;
        try {
            if (completed_ || final_fallback == nullptr) {
                emit_final(final_kept_fields);
            } else {
                emit_final(final_fallback);
            }
        } catch (...) {
        }
        final_fallback = nullptr;
        final_kept_fields.clear();
        return;
    }
    if (fit_depth == 0 && !final_printed) {
        final_printed = true;
        try {
            emit_final("status=ineligible reason=not_reached");
        } catch (...) {
        }
    }
}

void reduced_pcg_final_line(const std::string& fields) {
    // The caller holds the fit's effective switch on (see the header).
    if (reduced_pcg_trace_level() <= 0) return;
    if (final_keeping) {
        if (!final_kept) {
            final_kept_fields = fields;
            final_kept = true;
        }
        return;
    }
    if (fit_depth > 0 && final_printed) return;
    final_printed = true;
    emit_final(fields);
}

ReducedPcgFinalKeep::ReducedPcgFinalKeep(bool armed) {
    if (!armed || reduced_pcg_trace_level() <= 0 || final_keeping) return;
    if (fit_depth > 0 && final_printed) return;
    active_ = true;
    final_keeping = true;
    final_kept = false;
}

ReducedPcgFinalKeep::~ReducedPcgFinalKeep() {
    if (!active_) return;
    final_keeping = false;
    final_kept = false;
}

void ReducedPcgFinalKeep::release() noexcept {
    if (!active_) return;
    active_ = false;
    final_keeping = false;
    if (!final_kept) return;
    final_kept = false;
    // What reduced_pcg_final_line would have done with the line, later.
    if (!(fit_depth > 0 && final_printed)) {
        final_printed = true;
        try {
            emit_final(final_kept_fields);
        } catch (...) {
        }
    }
    final_kept_fields.clear();
}

bool ReducedPcgFinalKeep::publish(const char* fallback) noexcept {
    if (!active_) return false;
    active_ = false;
    final_keeping = false;
    if (!final_kept) return false;
    final_kept = false;
    if (fit_depth <= 0) {
        // No public fit to wait for: printed now.
        try {
            emit_final(final_kept_fields);
        } catch (...) {
        }
        final_kept_fields.clear();
        return true;
    }
    final_printed = true;
    final_deferred = true;
    final_fallback = fallback;
    return true;
}

void reduced_pcg_restart_final_line() noexcept {
    if (!final_deferred) return;
    final_deferred = false;
    final_printed = false;
    final_fallback = nullptr;
    final_kept_fields.clear();
}

void reduced_pcg_forget_observation() {
    accepted_team = 0;
    accepted_workers = 0;
}

void reduced_pcg_fold_observation(int& team, int& workers) {
    team = std::max(team, accepted_team);
    workers = std::max(workers, accepted_workers);
    accepted_team = 0;
    accepted_workers = 0;
}

#ifdef HDFE_USE_CUDA
void reduced_pcg_record_cuda_observation(int team, int workers) noexcept {
    accepted_team = std::max(accepted_team, team);
    accepted_workers = std::max(accepted_workers, workers);
}
#endif

// Package G (G3, 15dec2026; Astra's round 21): the teams of the joint factor's probe, pattern and values in the
// optimisation log, for the CPU adapter (record_partitions) and the CUDA controller (record_joint). `used`: the
// attempt applied the factor; `built`: the factor existed, so a discard is `failure`'s, else the escalation's own
// reason; `alternative`: what the caller's attempt did in its place.
void fold_joint_teams(const hdfe::reduced_pcg::escalation::FactorEscalation& escalation, bool accepted, bool used,
                      bool built, const char* failure, optimisation::Alternative alternative) noexcept {
    using namespace optimisation;
    if (!current) return;
    const auto fold_team = [&](Feature feature, int team, int workers) {
        if (team <= 0) return;
        auto& row = (*current)[feature];
        row.effective = team;
        if (workers > 1) {
            if (accepted && used) row.accept(team);
            else row.reject(built ? failure : escalation.reason(), alternative);
        } else if (row.attempts > row.rejected) {
            row.reject("serial_team", Serial);
        } else if (row.fallback == NoAlternative) {
            row.fallback = Serial;
        }
    };
    fold_team(Feature::JointProbe, escalation.probe_report().team, escalation.probe_report().workers);
    fold_team(Feature::JointPattern, escalation.pattern_report().team, escalation.pattern_report().workers);
    fold_team(Feature::JointValues, escalation.values_team(), escalation.values_workers());
}

namespace {

// Package F (round 19, finding 4): the trace of an accepted attempt that applied the runs product (finish() of
// attempt_reduced_pcg), with the output, order and keeping of finish() and reduced_pcg_final_line() but nothing
// printed and nothing marked until everything is built: the pending lines and the final line are formed first
// (a failed allocation then leaves no line of the attempt out and final_printed unchanged, so the repetition after
// the discard prints its own), and final_printed turns true only once its line is out. std::cerr does not throw.
void runs_accept_lines(std::string& pending, std::string& fields) {
    if (reduced_pcg_trace_level() <= 0) return;
    const bool keep = final_keeping;
    const bool print = !keep && !(fit_depth > 0 && final_printed);
    std::string line;
    if (print) line = "xhdfe reduced_pcg event=final " + fields + "\n";
    std::cerr << pending;
    if (keep) {
        if (!final_kept) {
            final_kept_fields.swap(fields);
            final_kept = true;
        }
        return;
    }
    if (!print) return;
    std::cerr << line;
    final_printed = true;
}

// Package F: the optimisation log's row of the runs product (HdfeOptions::reduced_pcg_runs) after an attempt that the
// regressor let take it. Used only when the attempt's result is the one published, with its compressed products as the
// effective value; a discarded attempt is a rejection whose alternative is the repetition from the original data
// (Refit). Otherwise, why the runs did not act: a static condition or the geometry (ineligible), or the recurrence or
// the joint factor's probe before the admission (not triggered); `cells` is the alternative of an accepted attempt
// (none when the split served the products: record_partitions).
void record_runs(const rp::RunsState& s, int probes, bool accepted, const char* failure,
                 optimisation::Alternative cells) noexcept {
    using namespace optimisation;
    if (!current) return;
    const auto is = [](const char* a, const char* b) { return std::strcmp(a, b) == 0; };
    if (s.interval2) {
        const auto& r = s.intervals;
        optimisation::tuning("interval2_compressed_products", r.compressed_products, Automatic);
        optimisation::tuning("interval2_rejected_products", r.rejected_products, Automatic);
        optimisation::tuning("interval2_full_search_products", r.full_search_products, Automatic);
        if (r.compressed_products > 0) {
            optimisation::start(Feature::Runs);
            if (accepted) {
                accept(Feature::Runs, static_cast<double>(r.compressed_products));
                if (r.rejected_products > 0) state(Feature::Runs, None, "partial_numeric_fallback", FullOperator);
            }
            else reject(Feature::Runs, failure, Refit);
        } else if (!is(r.scope, "none")) {
            gate(Feature::Runs, false, r.scope, cells);
        } else if (is(r.reason, "alloc") || r.rejected_products > 0) {
            optimisation::start(Feature::Runs);
            reject(Feature::Runs, r.rejected_products > 0 ? "numeric" : r.reason, cells);
        } else if (is(r.reason, "ready")) {
            gate(Feature::Runs, true);
            state(Feature::Runs, NotTriggered, "unused", cells);
        } else {
            gate(Feature::Runs, false, r.reason, cells);
        }
        return;
    }
    if (s.applied) {
        optimisation::start(Feature::Runs);
        if (accepted) accept(Feature::Runs, static_cast<double>(s.compressed_products));
        else reject(Feature::Runs, failure, Refit);
    } else if (!is(s.scope, "none")) {
        // The trace's words, except where another row or an option already names the condition.
        gate(Feature::Runs, false, is(s.scope, "effects") ? "fe_count" : is(s.scope, "groups") ? "columns" :
                                   is(s.scope, "reserve") ? "maxiter" : s.scope, cells);
    } else if (is(s.reason, "alloc")) {
        optimisation::start(Feature::Runs);
        reject(Feature::Runs, s.reason, cells);
    } else if (is(s.reason, "not_reached") || is(s.reason, "probe") || is(s.reason, "inactive") ||
               is(s.reason, "remaining") || is(s.reason, "used")) {
        gate(Feature::Runs, true);
        state(Feature::Runs, NotTriggered, is(s.reason, "used") ? "unused" :
              is(s.reason, "not_reached") && probes > 0 ? "probe" : s.reason, cells);
    } else {
        gate(Feature::Runs, false, s.reason, cells);  // the geometry: levels, merged, segments, cost, memory, ...
    }
}

// S1: what the joint attempt hands back to absorb_reduced_pcg (round 02, Astra).
struct JointAttempt {
#if RPCG_LINUX_CYCLIC
    bool physical_blocks = false;
#endif
    bool retry = false;      // discarded whole: the tier runs once more without S1, from the original data
    bool transient = false;  // S1 met a failure a fresh fit might not meet (memory, exception): no cache entry
    const char* reason = nullptr;  // package G (G3): why it was discarded, for the optimisation log
#if RPCG_DIRECT_BAND
    bool allow_direct = true;
    bool used_direct = false;
    int direct_steps = 0;
#endif
#if RPCG_GROUNDED_BAND
    bool allow_ground = false;
    bool ground_attempted = false;
#endif
};

#ifdef HDFE_USE_CUDA
// ReducedPcgOutcome::device_products: the products of a weighted attempt on the card. The recurrence and the joint factor
// hand over rows of their own; these two slices are the ones the card reads and writes.
class DeviceProducts final : public rp::ProductDevice {
public:
    void prepare(const rp::internal::Geometry& g, const rp::internal::Team& team, int lanes, std::size_t budget,
                 std::size_t held) override {
        operator_.reset();  // before the rows it has page-locked
        if (g.C_op == 0) return;
        lanes_ = lanes;
        count_ = static_cast<std::size_t>(g.m) * static_cast<std::size_t>(lanes);
        rows_.allocate(2U * count_);
        reduced_cuda::Options options;
        options.lanes = lanes;
        options.host_budget = budget;
        options.host_reserved = held;
        options.run = [&team](int parts, const std::function<void(int)>& body) { team.run(parts, body); };
        auto made = std::make_unique<reduced_cuda::Operator>(reduced_cuda::view_of(g), options, nullptr);
        made->register_host(rows_.data(), 2U * count_);
        made->begin_group(lanes);  // every lane: those without a column hold zeros
        operator_ = std::move(made);
    }
    bool apply(const rp::internal::Team& team, int lanes, const double* in, double* out) override {
        if (!operator_ || lanes != lanes_) return false;
        copy(team, in, rows_.data());
        operator_->apply(rows_.data(), rows_.data() + count_);
        copy(team, rows_.data() + count_, out);
        ++calls_;
        return true;
    }
    int calls() const noexcept { return calls_; }

private:
    void copy(const rp::internal::Team& team, const double* from, double* to) const {
        constexpr std::size_t unit = 16384;
        team.run(static_cast<int>((count_ + unit - 1U) / unit), [&](int u) {
            const std::size_t first = static_cast<std::size_t>(u) * unit;
            std::memcpy(to + first, from + first, std::min(unit, count_ - first) * sizeof(double));
        });
    }

    rp::internal::Buffer<double> rows_;
    std::unique_ptr<reduced_cuda::Operator> operator_;  // after rows_: it lets go of them first
    std::size_t count_ = 0;
    int lanes_ = 0;
    int calls_ = 0;
};
#endif

#if RPCG_LINUX_CYCLIC
// Only the solver sees the positional worker codes. The certificate, cluster
// mapping and every subsequent attempt keep the original compact codes.
struct PhysicalBlocks {
    rp::internal::Buffer<int> ordinal;
    const int* columns[3] = {};
    const int* const* original = nullptr;
    std::size_t reserved = 0;

    const char* prepare(rp::Problem& p, rp::Config& cfg, const rp::internal::Team& team, int blocks) {
        if (!cfg.direct_band || !cfg.ground_band || !cfg.periodic_search || p.effects ||
            p.weights || p.k != 3 || p.eliminated != 0 || cfg.device) return "scope";
        const int L = p.levels[0], firms = p.levels[1], q = p.levels[2];
        if (q < 2 || q > 64 || firms < 2*q || firms > L || firms >= p.n ||
            static_cast<long long>(L)*q != p.n) return "shape";
        const int* const key = p.codes[0];
        const int* const firm = p.codes[1];
        const int* const year = p.codes[2];
        const int parts = std::min(L, blocks);
        std::atomic<unsigned> flags{0};
        team.run(parts, [&](int b) {
            const int begin = static_cast<int>(rp::internal::part_begin(L,b,parts));
            const int end = static_cast<int>(rp::internal::part_begin(L,b+1,parts));
            unsigned bits = 0;
            for (int l=begin; l<end; ++l) {
                const int start = l*q;
                const int id = key[start];
                bits |= id != l;
                for (int j=0; j<q; ++j) {
                    const int i = start+j;
                    if (key[i] != id || year[i] != j || (i>=firms && firm[i] != firm[i-firms])) {
                        bits |= 2;
                        break;
                    }
                }
                if (bits & 2) break;
            }
            flags.fetch_or(bits, std::memory_order_relaxed);
        });
        const auto shape = flags.load(std::memory_order_relaxed);
        if (shape & 2) return "layout";
        if (shape == 0) return "identity";

        // Check each leader once. Duplicates would split one true worker into
        // two effects. Check the first cycle of firms in a disjoint bit range.
        using Word = std::atomic<unsigned long long>;
        const std::size_t words = (static_cast<std::size_t>(L)+firms+63)/64;
        const std::size_t bytes = sizeof(int)*static_cast<std::size_t>(p.n);
        if (bytes+words*sizeof(Word)+4096 > cfg.memory_budget) return "memory";
        try {
            std::unique_ptr<Word[]> seen(new Word[words]);
            team.run(parts,[&](int b) {
                const auto end = static_cast<std::size_t>(rp::internal::part_begin(words,b+1,parts));
                for (std::size_t j=rp::internal::part_begin(words,b,parts); j<end; ++j)
                    seen[j].store(0,std::memory_order_relaxed);
            });
            auto first = [&](int id, int limit, std::size_t base) {
                if (static_cast<unsigned>(id) >= static_cast<unsigned>(limit)) return false;
                const std::size_t k = base+id;
                const auto bit = 1ULL << (k%64);
                return (seen[k/64].fetch_or(bit,std::memory_order_relaxed)&bit)==0;
            };
            team.run(parts,[&](int b) {
                const int begin = static_cast<int>(rp::internal::part_begin(L,b,parts));
                const int end = static_cast<int>(rp::internal::part_begin(L,b+1,parts));
                for (int l=begin;l<end;++l) {
                    if (!first(key[l*q],L,0) || (l<firms && !first(firm[l],firms,L))) {
                        flags.fetch_or(4,std::memory_order_relaxed);
                        break;
                    }
                }
            });
            if (flags.load(std::memory_order_relaxed)&4) return "duplicate";
            ordinal.allocate(p.n);
        } catch (const std::bad_alloc&) {
            return "memory";
        }
        team.run(parts,[&](int b) {
            const int begin = static_cast<int>(rp::internal::part_begin(L,b,parts));
            const int end = static_cast<int>(rp::internal::part_begin(L,b+1,parts));
            for (int l=begin;l<end;++l) std::fill_n(ordinal.data()+l*q,q,l);
        });
        original=p.codes;
        columns[0]=ordinal.data();
        columns[1]=firm;
        columns[2]=year;
        reserved=bytes;
        cfg.memory_budget-=reserved;
        p.codes=columns;
        return "applied";
    }

    void restore(rp::Problem& p, rp::Config& cfg) noexcept {
        if (!original) return;
        p.codes=original;
        original=nullptr;
        cfg.memory_budget+=reserved;
        ordinal.release();
    }
};
#endif

// The attempt itself. Whatever it throws, the setup included, reaches the
// handlers of absorb_reduced_pcg below. Invariant: a value is returned if and
// only if the outcome says accepted (status 1).
std::optional<AbsorptionResult> attempt_reduced_pcg(
    const Eigen::Ref<const Eigen::VectorXd>& y,
    const Eigen::Ref<const Eigen::MatrixXd>& X,
    const std::vector<Eigen::VectorXi>& fes,
    const Eigen::VectorXd* weights,
    const HdfeOptions& options,
    double accept_trigger,
    ReducedPcgOutcome* outcome,
    int& declined_iterations,
    bool joint,
    JointAttempt* joint_info,
    [[maybe_unused]] bool allow_compact,
    bool allow_split = true,
    rp::RunsState* runs = nullptr,
    bool allow_runs = false,
    bool* ssor_bypassed = nullptr,
    AutomaticSsorTrial* automatic_ssor = nullptr,
    bool allow_cpu_sort = true) {
#ifdef HDFE_STATA_RETAINED_FE
    // Consume even on the earliest setup exception or a declined attempt.
    RetainedAttempt retained(fes, static_cast<int>(y.size()), options, outcome, allow_compact);
#endif
    bool ssor_trial = ssor_bypassed != nullptr;
    const auto start = std::chrono::steady_clock::now();
    // S1: whether the attempt was asked to use it (`joint` turns false if its engine cannot be created).
    const bool joint_requested = joint;
    bool engine_creation_failed = false;
    const int trace = reduced_pcg_trace_level();
    const int n = static_cast<int>(y.size());
    const int p = static_cast<int>(X.cols());
    const int cols = 1 + p;
    const int k = static_cast<int>(fes.size());
    const int stage = forced_decline_stage();

    // The attempt reports to a private observer, published on acceptance only.
    ParallelWorkObserver observer;
    if (stage == 5) throw std::bad_alloc();
    rp::Hooks hooks;
    hooks.context = &observer;
    hooks.begin = observer_begin;
    hooks.observe = observer_observe;
    hooks.end = observer_end;
    const int threads = std::max(1, options.num_threads);
    const int blocks = std::max(1, deterministic_parallel_chunk_count(std::max(1, n)));
    const rp::internal::Team team(threads, hooks, 8 * blocks);

    std::ostringstream lines;
    lines.precision(10);
    rp::Report report;
#if RPCG_LINUX_CYCLIC
    const bool panel = (k == 2 || k == 3) && panel_switch(kPanel);
    const bool audit_panel = panel && trace > 0 && panel_switch(kPanelAudit);
#endif
    // S1: the joint factor of this attempt (only when `joint`); it lives as long as the attempt so
    // that the trace can read it after a decline.
    std::unique_ptr<rp::escalation::FactorEscalation> escalation;
#ifdef HDFE_USE_CUDA
    std::unique_ptr<DeviceProducts> device;  // ReducedPcgOutcome::device_products
#endif
    // Package D: the finer blocks this fit asks for (automatic or a factor from 1
    // to 8), and the repetition on the coarse blocks after a memory decline.
    const int fine_request = reduced_pcg_apply_fine_request(options);
    rp::CoarseRetry retry;
    std::size_t budget = 0;  // the admission budget, for the plan line
    // D10's target for this attempt (0: the rule before D10), one decade below
    // the trigger, when the switch is on and the trigger is the threshold in force.
    const double chat_stop = reduced_pcg_chat_stop_applies(options, accept_trigger) ? 0.1 * accept_trigger : 0.0;
    double compact_seconds = 0.0, certificate_seconds = 0.0;
    // Level 1 alone has a fixed set of phases. The CPU profiler also
    // requests the setup breakdown at level 1.
    CompactTimings compact_timings{trace >= 2 || (trace > 0 && sparse_rank::profile_enabled())};
    int eliminated = -1;
    bool runs_judged = false;  // package F: the static admission of the runs product has been decided
    std::vector<int> levels(static_cast<std::size_t>(k), 0);
    // The solver already reports the split and joint applications. Fold this
    // attempt at its final decision, including refusals before its certificate.
    const auto record_partitions = [&](bool accepted, const char* failure) noexcept {
        using namespace optimisation;
        if (!current) return;
        // The full operator served the search products unless the split or the two-effect interval product did.
        const long long split_products = report.split_applies + report.ssor.products;
        const bool interval_products = runs != nullptr && runs->intervals.compressed_products > 0;
        const Alternative cells = accepted && split_products == 0 && !interval_products ? FullOperator : NoAlternative;
        if (retry.ran) {
            optimisation::start(Feature::Fine);
            reject(Feature::Fine, "memory", Coarse);
        }
        if (report.apply_parts > 0) {
            gate(Feature::Fine, true);
            if (report.apply_fine_alloc_failed) {
                optimisation::start(Feature::Fine);
                reject(Feature::Fine, "alloc", Coarse);
            }
            if (report.hinted_applies > 0
#if defined(XHDFE_PERIODIC_PCG_SEARCH) && RPCG_HINTED_SEGMENT_KERNEL
                || report.periodic_products > 0
#endif
#if RPCG_PERIODIC_VERIFICATION
                || report.periodic_verification_products > 0
#endif
            ) {
                optimisation::start(Feature::Fine);
                if (!accepted) reject(Feature::Fine, failure);
                else if (report.apply_fine_used > 1) accept(Feature::Fine, report.apply_fine_used);
                else (*current)[Feature::Fine].effective = 1.0;
            }
        }
        if (report.split_reason != rp::kSplitOff && !report.ssor.auto_selected) {
            const auto code = report.split_reason;
            const auto why = rp::split_reason_name(code);
            const bool admitted = code == rp::kSplitUsed || code == rp::kSplitUnused ||
                                  code == rp::kSplitGeometry || code == rp::kSplitAlloc;
            gate(Feature::Split, admitted, why);
            if (code == rp::kSplitUnused) state(Feature::Split, NotTriggered, "unused", cells);
            else if (admitted) {
                optimisation::start(Feature::Split);
                if (accepted && split_products > 0) accept(Feature::Split, split_products);
                else reject(Feature::Split, code == rp::kSplitUsed ? failure : why,
                            accepted ? FullOperator : NoAlternative);
            } else if (accepted) {
                state(Feature::Split, Ineligible, why, FullOperator);
            }
        }
        if (report.escalation.probes > 0
#if RPCG_DIRECT_BAND
            || report.escalation.direct.groups > 0
#endif
        ) {
            optimisation::start(Feature::Joint);
            if (accepted && report.escalation.applications > 0) {
                accept(Feature::Joint, report.escalation.applications);
            } else if (report.escalation.built) {
                reject(Feature::Joint, failure);
            } else if (escalation && escalation->status() != rp::escalation::Status::None) {
                reject(Feature::Joint, escalation->reason(), cells);
            } else {
                // Package F (round 17, Q1): an accepted attempt whose search products went through the runs did not
                // continue on the full operator; the truth about its products is in event=runs.
                const bool runs_applied = runs != nullptr && runs->used();
                state(Feature::Joint, NotTriggered, report.escalation.probe_decision,
                      runs_applied ? NoAlternative : cells);
            }
        }
        // The regressor has written why when it kept the runs out (allow_runs).
        if (report.ssor.auto_selected) {
            state(Feature::Joint, NotTriggered, "ssor_auto");
            state(Feature::Runs, NotTriggered, "ssor_auto");
        } else if (runs != nullptr && allow_runs) {
            if (runs_judged) record_runs(*runs, report.escalation.probes, accepted, failure, cells);
            else state(Feature::Runs, NotTriggered, "not_reached");
        }
        if (escalation && !report.ssor.auto_selected) {
            fold_joint_teams(*escalation, accepted, report.escalation.applications > 0, report.escalation.built,
                             failure, cells);
        }
        if (chat_stop > 0.0 && report.apply_parts > 0) {
            optimisation::start(Feature::ChatStop);
            if (accepted) accept(Feature::ChatStop, chat_stop);
            else reject(Feature::ChatStop, failure);
        }
        if ((*current)[Feature::Companion].request == 1.0 && report.hinted_applies > 0) {
            optimisation::start(Feature::Companion);
            if (accepted) accept(Feature::Companion, accept_trigger);
            else reject(Feature::Companion, failure);
        }
    };
    auto phases = [&]() {
        if (trace <= 0) return;
        const double iterate = report.split_seconds > 0.0 && !ssor_trial && !report.ssor.auto_selected
            ? std::max(0.0, report.iterate_seconds - report.split_seconds) : report.iterate_seconds;
        const std::pair<const char*, double> phase[] = {
            {"codes", compact_seconds},           {"geometry", report.geometry_seconds},
            {"rhs", report.rhs_seconds},          {"iterate", iterate},
            {"recover", report.recover_seconds},  {"residuals", report.residual_seconds},
            {"certificate", certificate_seconds}};
        for (const auto& entry : phase)
            lines << "xhdfe reduced_pcg event=phase name=" << entry.first << " seconds=" << entry.second << '\n';
        const std::pair<const char*, double> setup[] = {
            {"codes_presize", compact_timings.presize},
            {"codes_range", compact_timings.range},
            {"codes_zero", compact_timings.zero},
            {"codes_mark", compact_timings.mark},
            {"codes_count", compact_timings.count},
            {"codes_ranks", compact_timings.ranks},
            {"codes_remap", compact_timings.remap},
            {"codes_sparse_index", compact_timings.sparse_index},
            {"codes_sparse_remap", compact_timings.sparse_remap},
            {"codes_sorted", compact_timings.sorted},
            {"geometry_small_diagonal", report.small_diagonal_seconds},
            {"split_cell_count", report.split_pair.cell_count},
            {"split_cell_fill", report.split_pair.cell_fill},
            {"split_transpose_count", report.split_pair.transpose_count},
            {"split_transpose_fill", report.split_pair.transpose_fill},
            {"ssor_pair_count", report.ssor.pair_count_seconds},
            {"ssor_expand", report.ssor.expand_seconds},
            {"ssor_degree_order", report.ssor.degree_order_seconds},
            {"ssor_coloring", report.ssor.coloring_seconds},
            {"ssor_color_order", report.ssor.color_order_seconds},
            {"ssor_neighbours", report.ssor.neighbours_seconds},
            {"ssor_schedule", report.ssor.schedule_seconds},
            {"ssor_pivots", report.ssor.pivots_seconds},
            {"ssor_scale", report.ssor.scale_seconds},
            {"ssor_workspace", report.ssor.workspace_seconds}};
        for (const auto& entry : setup)
            if (compact_timings.enabled && entry.second > 0.0)
                lines << "xhdfe reduced_pcg event=phase name=" << entry.first << " seconds=" << entry.second << '\n';
#if defined(XHDFE_PERIODIC_PCG_SEARCH) && RPCG_HINTED_SEGMENT_KERNEL
#if RPCG_LINUX_CYCLIC
        if (panel || report.periodic_segments || report.periodic_products || report.periodic_detection_seconds != 0.0)
#endif
        {
            lines << "xhdfe reduced_pcg event=periodic_search period=" << report.periodic_segments
                  << " applications=" << report.periodic_products
                  << " detection_seconds=" << report.periodic_detection_seconds << '\n';
        }
#endif
#if RPCG_PERIODIC_VERIFICATION
        const char* product_names[] = {"search", "replace", "energy"};
        for (int i = 0; i < 3; ++i) {
            const auto& pass = report.joint_products[i];
            lines << "xhdfe reduced_pcg event=verification_product kind=" << product_names[i]
                  << " calls=" << pass.calls << " periodic=" << pass.periodic << " seconds=" << pass.seconds
                  << " words=" << pass.words << " mismatches=" << pass.mismatches
                  << " audit_failures=" << pass.audit_failures
#ifdef XHDFE_SOLVE_CERT
                  << " five=" << pass.five << " degree=" << pass.degree << " min_tail=" << pass.min_tail
                  << " max_tail=" << pass.max_tail << " old_words=" << pass.old_words
                  << " old_mismatches=" << pass.old_mismatches
#endif
                  << '\n';
        }
#endif
        if (report.split_seconds > 0.0)
            lines << "xhdfe reduced_pcg event=phase name=split_build seconds=" << report.split_seconds << '\n';
    };
    auto plan = [&]() {
        if (trace <= 0) return;
        lines << "xhdfe reduced_pcg event=plan n=" << n << " nfe=" << k << " cols=" << cols
              << " eliminated=" << eliminated << " levels=";
        for (int b = 0; b < k; ++b) lines << (b ? "," : "") << levels[static_cast<std::size_t>(b)];
        lines << " cells=" << report.cells << " segments=" << report.segments
              << " operator_segments=" << report.operator_segments << " sorted=" << (report.sorted ? 1 : 0)
              << " merged=" << (report.merged ? 1 : 0) << " large=" << report.large_effects
              << " groups=" << report.groups << " lanes=" << report.lanes << " bytes=" << report.bytes
              << " budget=" << budget
              << " team=" << threads << " blocks=" << blocks << " companion=" << (companion_enabled() ? 1 : 0);
        if (report.single_small_applies > 0)
            lines << " single_small_applies=" << report.single_small_applies;
#ifdef HDFE_USE_CUDA
        if (device) lines << " device_products=" << device->calls();
#endif
        if (chat_stop > 0.0) lines << " chat_stop=" << chat_stop;
        // Only when the fit's request is not 1: with it at 1 the line is that of
        // 2.34.2. The factor asked for ("auto", then the factor the automatic
        // rule chose), the one in force, its blocks and the bytes the finer
        // blocks took beside the bound; a failed reservation of the finer blocks;
        // the repetition on the coarse blocks and what the first attempt did.
        if (fine_request != 1) {
            lines << " apply_fine=";
            if (fine_request == kReducedPcgApplyFineAuto) {
                // After a repetition the rule's factor is the first attempt's
                // (the repetition ran with factor 1 and no rule; round 09, A).
                lines << "auto apply_fine_rule=" << (retry.ran ? retry.first_rule : report.apply_fine_rule);
            } else {
                lines << fine_request;
            }
            // Round 11: what the fit reports (e(reduced_pcg_fine_used)): 0 when the
            // attempt never chose a partition (a decline or an exception before it,
            // whose Report keeps its default factor 1 with no blocks).
            lines << " apply_fine_used=" << (report.apply_parts > 0 ? report.apply_fine_used : 0)
                  << " apply_parts=" << report.apply_parts << " apply_extra=" << report.apply_extra;
            if (report.apply_fine_alloc_failed) lines << " apply_fine_alloc_failed=1";
        }
        if (retry.ran)
            lines << " fine_retry=1 fine_retry_reason=memory fine_retry_factor=" << retry.first_factor
                  << " fine_retry_parts=" << retry.first_parts << " fine_retry_iterations=" << retry.discarded_iterations
                  << " fine_retry_hinted_applies=" << retry.discarded_hinted_applies;
        if (report.split_reason != rp::kSplitOff)
            lines << " split=" << rp::split_reason_name(report.split_reason)
                  << " split_cells=" << report.split_cells << " split_cost=" << report.split_cost
                  << " split_applies=" << report.split_applies << " split_bytes=" << report.split_bytes
                  << " split_seconds=" << report.split_seconds << " split_geometry=" << report.split_geometry_seconds
                  << " split_border=" << report.split_border_seconds << " split_block=" << report.split_block_seconds;
        lines << '\n';
    };
    auto column_lines = [&](const std::vector<double>* rel) {
        if (trace <= 0) return;
        for (int c = 0; c < static_cast<int>(report.columns.size()); ++c) {
            const rp::ColumnReport& col = report.columns[static_cast<std::size_t>(c)];
            lines << "xhdfe reduced_pcg event=column col=" << c << " iterations=" << col.iterations
                  << " first_tau_pass=" << col.first_tau_pass << " reason=" << rp::stop_name(col.stop);
            bool no_tau = report.ssor.products > 0;
#if RPCG_DIRECT_BAND
            const auto& er = report.escalation;
            no_tau = no_tau || (er.direct.groups > 0 && c < static_cast<int>(er.columns.size()) &&
                                er.columns[static_cast<std::size_t>(c)].escalated);
#endif
            if (no_tau) lines << " tau=not_evaluated";
            else lines << " tau=" << col.tau;
            lines << " chat=" << col.chat << " s_rel=" << col.s_rel
                  << " formed_checks=" << col.formed_checks;
            if (rel != nullptr) lines << " rel=" << (*rel)[static_cast<std::size_t>(c)];
            if (joint && c < static_cast<int>(report.escalation.columns.size())) {
                const rp::JointColumn& jc = report.escalation.columns[static_cast<std::size_t>(c)];
                lines << " escalated=" << (jc.escalated ? 1 : 0) << " reopened=" << (jc.reopened ? 1 : 0)
                      << " exit=" << jc.exit << " restarted=" << jc.restarted << " energy=" << jc.energy
                      << " t=" << jc.t << " l=" << jc.l << " evaluations=" << jc.evaluations;
            }
            lines << '\n';
        }
    };
    // S1 (round 02, Astra): a failure a fresh fit might not meet: the count's or the engine's allocation, an
    // exception in the engine, the restarted recurrence's q_z, or the engine that could not be created. A refusal by
    // a budget, a cost or an admission in bytes is deterministic and is not one.
    bool earlier_transient = false;  // in a first attempt that the coarse repetition replaced
    auto s1_transient_of = [&](const rp::Report& r) {
        if (!escalation) return false;
        const rp::EscalationReport& er = r.escalation;
        const bool engine_failed = escalation->status() == rp::escalation::Status::Failed &&
                                   (std::strcmp(escalation->reason(), "memory") == 0 ||
                                    std::strcmp(escalation->reason(), "exception") == 0);
#if RPCG_DIRECT_BAND
        if (er.direct.transient) return true;
#endif
        return std::strcmp(er.probe_decision, "memory") == 0 || engine_failed ||
               (er.failed && std::strcmp(er.failure, "memory") == 0);
    };
    auto s1_transient = [&]() {
        return joint_requested && (engine_creation_failed || earlier_transient || s1_transient_of(report));
    };
    // S1: what the probe and the joint factor did (trace only; nothing when S1 is off).
    auto joint_lines = [&]() {
        if (trace <= 0 || !joint_requested) return;
        if (!escalation) {
            // Round 03: the engine could not be created (at the start, or for the coarse repetition).
            lines << "xhdfe reduced_pcg event=joint engine=unavailable transient=" << (s1_transient() ? 1 : 0) << '\n';
            return;
        }
        const rp::EscalationReport& er = report.escalation;
        const auto& u = escalation->units();
        const auto& s = escalation->sizes();
#if RPCG_BAND_ASSEMBLY
        const auto& band = escalation->band_report();
#if RPCG_LINUX_CYCLIC
        if (panel || band.assembled || band.q || band.cycle || band.step || band.structural_order ||
            band.values_team || band.values_workers || band.detection_seconds != 0.0 ||
            std::strcmp(band.reason, "scope") != 0)
#endif
        {
        lines << "xhdfe reduced_pcg event=joint_band reason=" << band.reason << " assembled=" << band.assembled
              << " calendar=" << band.q << " cycle=" << band.cycle << " start_step=" << band.step
              << " structural_order=" << band.structural_order << " values_team=" << band.values_team
              << " values_workers=" << band.values_workers << " detection_seconds=" << band.detection_seconds
              << " factor_status=" << rp::escalation::status_name(escalation->status()) << '\n';
        }
#endif
#if RPCG_DIRECT_BAND
        const auto& direct = er.direct;
        if (direct.admissions || direct.refused || direct.groups)
            lines << "xhdfe reduced_pcg event=joint_direct policy=fixed_geometry"
                  << " k=" << (direct.groups > 0 ? 0 : -1)
                  << " admissions=" << direct.admissions << " groups=" << direct.groups
                  << " active_columns=" << direct.active_columns << " jacobi_steps=" << direct.jacobi_steps
                  << " diameter=" << direct.diameter << " envelope=" << direct.envelope
                  << " count_units=" << direct.count_units << " geometry_units=" << direct.geometry_units
                  << " seg_work=" << direct.seg_work << " seg_sum=" << direct.seg_sum
                  << " count_seconds=" << direct.count_seconds << " build_seconds=" << direct.build_seconds
                  << " u_budget_spendable=" << (direct.groups > 0 ? u.paid : 0)
                  << " refusal_step=" << rp::escalation_step_name(static_cast<rp::EscalationStep>(direct.refusal_step))
                  << " reason=" << (direct.reason[0] ? direct.reason : "none")
                  << " failure=" << er.failure << '\n';
#endif
#if RPCG_GROUNDED_BAND
        if (er.direct.ground_attempted || (joint_info && joint_info->ground_attempted)) {
            const int d = escalation->ground_firms();
            lines << "xhdfe reduced_pcg event=ground_basis nullity=" << (d > 0 ? d + 1 : 0)
                  << " stride=" << d << " ground_units=" << escalation->ground_units()
#if RPCG_KERNEL_RIDGE
                  << " kernel_ridge=" << (d > 0 ? escalation->delta() : 0.0)
                  << " projected_solve_units=" << (d > 0 && escalation->status() == rp::escalation::Status::Built ?
                      u.solve - s.lanes * (4ULL * s.nnz_l + 6ULL * s.live) : 0)
#endif
                  << " factor_ridge=" << (d > 0 ? 0.0 : escalation->delta())
                  << " verdict_ridge=" << escalation->delta() << " normalized_diag="
                  << (d > 0 ? 1.0 : 1.0 + escalation->delta()) << " anchor_year=" << (d > 0 ? 0 : -1)
                  << " reason=" << (er.direct.reason[0] ? er.direct.reason : "none")
                  << " anchor_firm_positions=";
            for (int j = 0; j < d; ++j) lines << (j > 0 ? "," : "") << j;
            if (d == 0) lines << "none";
            lines << '\n';
        }
#endif
        lines << "xhdfe reduced_pcg event=joint decision=" << er.probe_decision << " probes=" << er.probes
              << " probe_k=" << er.probe_iteration << " rate=" << er.probe_rate << " remaining=" << er.probe_remaining
              << " seg_work=" << er.seg_work << " seg_sum=" << er.seg_sum << " seg_over=" << (er.seg_over ? 1 : 0)
              << " count_seconds=" << er.count_seconds << " budget_units=" << er.budget_units
              << " status=" << rp::escalation::status_name(escalation->status())
              << " step=" << rp::escalation_step_name(escalation->step()) << " reason=" << escalation->reason()
              << " guard=" << (escalation->guarded() ? 1 : 0) << " paid_passes=" << escalation->paid_passes()
              << " u_iteration=" << u.iteration << " u_construction=" << u.construction << " u_solve=" << u.solve
              << " u_route=" << u.route << " u_debited=" << u.debited << " builds=" << escalation->builds()
              << " reuses=" << escalation->reuses() << " reuse_refusals=" << escalation->reuse_refusals()
              << " available_bytes=" << escalation->available_bytes()
              << " admitted_bytes=" << escalation->peak_admitted() << " build_seconds=" << er.build_seconds
              << " precondition_seconds=" << er.precondition_seconds << " transient=" << (s1_transient() ? 1 : 0);
        // G1: the values pass's team (trace level 2 only: the level-1 lines are compared with frozen modules by
        // tests/reduced_pcg_trace_final_contract.py and stay as they were).
        if (trace >= 2)
            lines << " values_team=" << escalation->values_team() << " values_workers=" << escalation->values_workers()
                  << " values_areas=" << escalation->values_areas() << " values_units=" << escalation->values_units()
                  << " values_bytes=" << escalation->values_bytes() << " values_room=" << escalation->values_room()
                  << " values_numeric_skipped=" << (escalation->values_numeric_skipped() ? 1 : 0);
        // G2: the probe's and the pattern's teams, and the probe's three phases (trace level 2 only, as the G1's).
        if (trace >= 2) {
            const auto team_fields = [&](const char* pass, const rp::escalation::TeamReport& r) {
                lines << ' ' << pass << "_team=" << r.team << ' ' << pass << "_workers=" << r.workers << ' ' << pass
                      << "_areas=" << r.areas << ' ' << pass << "_units=" << r.units << ' ' << pass
                      << "_bytes=" << r.bytes << ' ' << pass << "_room=" << r.room << ' ' << pass
                      << "_weight=" << r.weight << ' ' << pass << "_heaviest=" << r.heaviest << ' ' << pass
                      << "_busy_seconds=" << r.busy_seconds << ' ' << pass << "_longest_seconds=" << r.longest_seconds;
            };
            const rp::escalation::TeamReport& probe = escalation->probe_report();
            team_fields("probe", probe);
            lines << " probe_reserve_seconds=" << probe.reserve_seconds << " probe_loop_seconds=" << probe.loop_seconds
                  << " probe_transpose_seconds=" << probe.transpose_seconds;
            // Package E (E1): the transpose's intervals and why (the rule, the method's du / m, the room), or why
            // it ran in series; kept in the attempt's report (er), not in the escalation's object.
            const auto& tr = er.transpose;
            lines << " probe_transpose_parts=" << tr.parts << " probe_transpose_rule=" << tr.rule
                  << " probe_transpose_method_cap=" << tr.method_cap << " probe_transpose_room_cap=" << tr.room_cap
                  << " probe_transpose_limit=" << tr.limit << " probe_transpose_team=" << tr.team
                  << " probe_transpose_interval_workers=" << tr.interval_workers
                  << " probe_transpose_block_workers=" << tr.block_workers << " probe_transpose_bytes=" << tr.bytes;
            team_fields("pattern", escalation->pattern_report());
        }
        // P1: the gate at the values admission, its left side and the paid units it was set against (trace level 2
        // only, as the G1's).
        if (trace >= 2) lines << " u_ahead=" << u.ahead << " u_ahead_paid=" << u.ahead_paid;
        lines << " steps=";
        // Every step of the build the engine admitted, with its seconds (where a refusal's time went).
        bool first_step = true;
        for (const auto& step : escalation->steps()) {
            if (!step.ran) continue;
            lines << (first_step ? "" : ",") << rp::escalation_step_name(step.step) << ':' << step.seconds;
            first_step = false;
        }
        if (first_step) lines << "none";
        lines << '\n';
        if (s.m > 0)
            lines << "xhdfe reduced_pcg event=joint_factor m=" << s.m << " live=" << s.live << " lanes=" << s.lanes
                  << " operator_segments=" << s.segments << " cells=" << s.cells << " widest=" << s.widest
                  << " upper=" << s.upper << " full=" << s.full << " dense=" << s.dense << " nnz_l=" << s.nnz_l
                  << " flops=" << s.flops << " min_pivot=" << s.min_pivot << " max_pivot=" << s.max_pivot
                  << " delta=" << escalation->delta() << '\n';
        lines << "xhdfe reduced_pcg event=joint_restart groups=" << er.groups << " k=" << er.restart_iteration
              << " theta=" << er.theta << " ceiling=" << er.ceiling << " steps=" << er.steps
              << " applications=" << er.applications << " operator_passes=" << er.operator_passes
              << " energy_passes=" << er.verdict_passes << " reopened=" << er.reopened << " kept=" << er.kept
              << " failed=" << (er.failed ? 1 : 0) << " failure=" << er.failure
              << " failure_column=" << er.failure_column << " failure_iteration=" << er.failure_iteration
              << " records=" << er.record_count << " records_dropped=" << er.records_dropped
              << " columns_lost=" << (er.columns_lost ? 1 : 0) << '\n';
        if (er.null_classes > 0)
            lines << "xhdfe reduced_pcg event=joint_null columns=" << er.null_lanes << " directions=" << er.null_classes
                  << " build_seconds=" << er.null_seconds << '\n';
        for (int i = 0; i < er.record_count; ++i) {
            const rp::VerdictRecord& v = er.records[i];
            lines << "xhdfe reduced_pcg event=joint_verdict col=" << v.column << " k=" << v.iteration
                  << " restart=" << (v.restart ? 1 : 0) << " replaced=" << (v.replaced ? 1 : 0)
                  << " candidate=" << (v.candidate ? 1 : 0) << " operator_pass=" << (v.operator_pass ? 1 : 0)
                  << " passed=" << (v.passed ? 1 : 0) << " chat=" << v.chat << " s=" << v.s << " rz=" << v.rz
                  << " energy=" << v.energy << " t=" << v.t << " l=" << v.l << '\n';
        }
    };
    auto finish = [&](const std::string& fields) {
        if (runs != nullptr && runs->used()) {
            // Package F (round 19, finding 4): only the accepted attempt with compressed products comes here (its
            // declines are discards, which print no final line); everything is built before anything is printed.
            std::string pending = trace > 0 ? lines.str() : std::string();
            std::string final_fields = fields + " seconds=" + std::to_string(since(start));
            lines.str("");
            runs_accept_lines(pending, final_fields);
            return;
        }
        if (trace > 0) {
            std::cerr << lines.str();
            lines.str("");
        }
        reduced_pcg_final_line(fields + " seconds=" + std::to_string(since(start)));
    };
    // S1: an attempt whose joint factor was built and that does not end accepted is discarded
    // whole (no outcome, no final line); absorb_reduced_pcg repeats it once without S1, from the
    // original data. Only the trace keeps what it did and why it was discarded.
    auto discard_joint = [&](const char* reason, double rel) -> std::optional<AbsorptionResult> {
        declined_iterations = report.iterations;
#if RPCG_DIRECT_BAND
        if (joint_info->used_direct) declined_iterations = std::max(declined_iterations, joint_info->direct_steps);
#endif
        joint_info->retry = true;
        joint_info->reason = reason;  // a literal of the callers: it outlives the attempt
        if (std::strcmp(reason, "memory") == 0 || std::strcmp(reason, "exception") == 0 || s1_transient())
            joint_info->transient = true;
        if (trace > 0) {
            try {  // the repetition is already asked for: the trace never stops it
                plan();
                phases();
                column_lines(nullptr);
                joint_lines();
                lines << "xhdfe reduced_pcg event=joint_discarded reason=" << reason
                      << " column=" << report.decline_column << " iterations=" << report.iterations << " rel=" << rel
                      << " seconds=" << since(start) << '\n';
                std::cerr << lines.str();
                lines.str("");
            } catch (...) {
            }
        }
        return std::nullopt;
    };
    // The factor existed (the probe took it, or the engine holds it after an exception left solve()):
    // a refused or failed build changed nothing the recurrence reads and held no memory after it.
    auto joint_built = [&]() {
        return joint && joint_info != nullptr &&
               (report.escalation.built ||
#if RPCG_GROUNDED_BAND
                joint_info->ground_attempted ||
#endif
                (escalation && escalation->status() == rp::escalation::Status::Built));
    };
    // Package F (hypothesis 1; round 17, finding 1): an attempt that applied the runs product and does not end
    // accepted is discarded whole. The discard is marked without allocating; the optimisation log records the decline
    // as for any attempt (record_partitions), the structure is released, and the trace keeps what the attempt did,
    // with no final line. absorb_reduced_pcg then withdraws the attempt's acceptances (its inner Phase) and repeats
    // the tier of today once, from the original data. The iterations stay in the record (round 17, finding 2).
    auto interval_line = [&]() {
        if (trace <= 0 || runs == nullptr || !runs->interval2) return;
        const auto& r = runs->intervals;
        lines << "xhdfe reduced_pcg event=interval2 scope=" << r.scope << " reason=" << r.reason
              << " levels=" << (levels.size() == 2 && eliminated >= 0 ? levels[1 - eliminated] : 0)
              << " intervals=" << r.intervals << " complete=" << r.complete << " extra_bytes=" << r.extra_bytes
              << " peak_bytes=" << r.peak_bytes
              << " build_seconds=" << r.build_seconds << " compressed_products=" << r.compressed_products
              << " full_search_products=" << r.full_search_products << " rejected_products=" << r.rejected_products
              << " single_small_applies=" << report.single_small_applies
              << " discarded=" << (runs->discarded ? 1 : 0) << " discard_reason=" << runs->discard_reason
              << " discarded_iterations=" << runs->discarded_iterations << '\n';
    };
    auto discard_runs = [&](const char* reason, double rel) -> std::optional<AbsorptionResult> {
        runs->discarded = true;
        runs->discard_reason = reason;
        runs->discarded_iterations = std::max(report.iterations, runs->last_k);
        runs->release();
        record_partitions(false, reason);
        if (trace > 0) {
            try {  // the repetition is already asked for: the trace never stops it
                // Round 19 (finding 4): what an accepted path had begun to write and not printed goes; the attempt's
                // lines are written once, here.
                lines.str("");
                plan();
                phases();
                column_lines(nullptr);
                joint_lines();
                if (runs->interval2) interval_line();
                else lines << "xhdfe reduced_pcg event=runs " << rp::runs_trace_fields(*runs) << " rel=" << rel << '\n';
                std::cerr << lines.str();
                lines.str("");
            } catch (...) {
            }
        }
        return std::nullopt;
    };
    // The runs' line: where they were applied, or where the fit asked for them; any other fit keeps its trace.
    auto runs_line = [&]() {
        if (runs != nullptr && runs->interval2) {
            interval_line();
            return;
        }
        if (trace > 0 && runs != nullptr && (runs->applied || options.reduced_pcg_runs == ReducedPcgRequest::On))
            lines << "xhdfe reduced_pcg event=runs " << rp::runs_trace_fields(*runs) << '\n';
    };
    // Package F (round 19, finding 2): an exception out of solve() after compressed products leaves `report` as it
    // was before solve(); the record's copy from the admission takes its place (moved: no allocation), so that
    // record_partitions and the trace still see the probe's history. Never once solve() has returned.
    bool solve_returned = false;
    auto restore_admitted_report = [&]() noexcept {
        if (runs != nullptr && runs->applied && runs->admitted_report_saved && !solve_returned) {
            report = std::move(runs->admitted_report);
            runs->admitted_report_saved = false;
        }
    };
    auto ssor_line = [&](const char* action, const char* reason, double rel) noexcept {
        if ((!ssor_trial && !automatic_ssor) || trace <= 0) return;
        try {
            std::ostringstream line;
            line.precision(10);
            line << "xhdfe reduced_pcg event=ssor action=" << action << " reason=" << reason
                 << " mode=" << (automatic_ssor ? "auto" : "explicit")
                 << " phase=" << report.ssor.reason << " edges=" << report.ssor.edges
                 << " colors=" << report.ssor.colors << " extra_bytes=" << report.ssor.extra_bytes
                 << " parallel_colors=" << report.ssor.parallel_colors
                 << " serial_tail_rows=" << report.ssor.serial_tail_rows
                 << " balanced_blocks=" << report.ssor.balanced_blocks
                 << " threads=" << report.ssor.threads << " workers=" << report.ssor.workers
                 << " iterations=" << report.ssor.iterations << " products=" << report.ssor.products
                 << " confirmations=" << report.ssor.confirmations
                 << " short_levels=" << report.ssor.short_levels
                 << " sparse_border=" << report.ssor.sparse_border
                 << " border_terms=" << report.ssor.border_terms
                 << " build_seconds=" << report.ssor.build_seconds
                 << " solve_seconds=" << report.ssor.solve_seconds
                 << " confirm_seconds=" << report.ssor.confirm_seconds
                 << " rel=" << rel << " seconds=" << since(start) << '\n';
            std::cerr << line.str();
        } catch (...) {
        }
    };
    // The outcome is recorded first, without allocating; the trace after it.
    auto decline = [&](const char* reason, double rel) -> std::optional<AbsorptionResult> {
        if (runs != nullptr && runs->used()) return discard_runs(reason, rel);
        record_partitions(false, reason);
#if RPCG_LINUX_CYCLIC
        if (joint_info && joint_info->physical_blocks) return discard_joint(reason, rel);
#endif
        if (ssor_trial) {
            ssor_line("fallback", reason, rel);
            return std::nullopt;
        }
        if (automatic_ssor && automatic_ssor->selected) {
            automatic_ssor->status = "auto_fallback";
            ssor_line("fallback", reason, rel);
            return std::nullopt;
        }
        if (joint_built()) return discard_joint(reason, rel);
        declined_iterations = report.iterations;
        if (outcome != nullptr) {
            outcome->status = 2;
            outcome->reason = reason;
            outcome->iterations = report.iterations;
            if (joint_requested) outcome->joint_transient = s1_transient();
        }
        plan();
        phases();
        if (report.decline != rp::Decline::None || report.solved) column_lines(nullptr);
        joint_lines();
        runs_line();
        std::ostringstream fields;
        fields.precision(10);
        fields << "status=declined reason=" << reason << " column=" << report.decline_column
               << " iterations=" << report.iterations << " rel=" << rel;
        finish(fields.str());
        return std::nullopt;
    };

    try {
        auto t0 = std::chrono::steady_clock::now();
        std::vector<CompactCodes> compact(static_cast<std::size_t>(k));
        std::vector<const int*> code_ptrs(static_cast<std::size_t>(k));
        // Every effect's code vector sized at once, one per worker (30nov2026):
        // std::vector value-initialises in series, and on fresh pages that was
        // most of this phase on long panels (0.34-0.41 s of each effect's
        // 0.41-0.51 s at 173 M rows). The codes are formed as before. Team::run
        // does not carry exceptions out of its region: a failed allocation is
        // marked there and thrown here, where it was thrown before.
#ifdef XHDFE_TIER_PRECODE
        TierPrecode* precode = std::exchange(precode_tier, nullptr);
        const bool use_precode = precode && stage == 0 && joint_requested && joint_info && joint_info->allow_ground &&
            !ssor_trial && outcome && outcome->raw_stats && precode->team == threads && precode->matches(fes, n);
        double precode_verify_seconds = 0.0;
        if (use_precode) {
            const auto proof_start = std::chrono::steady_clock::now();
            if (precode->audit) {
                const rp::internal::Team proof_team(threads, {}, 8 * blocks);
                for (int b = 0; b < k; ++b) {
                    const auto reference = compact_codes(fes[b], proof_team, blocks);
                    std::size_t mismatches = 0;
                    const bool valid = reference.levels == precode->levels[b] && reference.min_id == precode->min_id[b] &&
                        reference.max_id == precode->max_id[b] && reference.codes.size() == precode->codes[b].size();
                    if (valid) for (int i = 0; i < n; ++i) mismatches += reference.codes[i] != precode->codes[b][i];
                    std::cerr << "cpu_profile label=precode_codes dim=" << b << " words=" << n << " levels=" << precode->levels[b]
                              << " min=" << precode->min_id[b] << " max=" << precode->max_id[b]
                              << " mismatches=" << (valid ? mismatches : static_cast<std::size_t>(n)) << '\n';
                    if (!valid || mismatches) throw std::runtime_error("Precode differs from compact_codes");
                }
                precode_verify_seconds = since(proof_start);
            }
            for (int b = 0; b < k; ++b) {
                compact[b] = CompactCodes{std::move(precode->codes[b]), precode->levels[b], precode->min_id[b], precode->max_id[b]};
                levels[b] = compact[b].levels;
                code_ptrs[b] = compact[b].codes.data();
            }
            precode->discard();
            if (trace > 0 || precode->audit)
                std::cerr << "cpu_profile label=precode_compact used=1 dims=" << k << " audit_seconds=" << precode_verify_seconds << '\n';
        } else {
            if (precode) precode->discard();
#endif
        rp::internal::ProfileLaps presize_laps(compact_timings.enabled);
        std::vector<std::vector<int>> presized(static_cast<std::size_t>(k));
        {
            std::vector<char> failed(static_cast<std::size_t>(k), 0);
            team.run(k, [&](int b) {
                try {
                    presized[static_cast<std::size_t>(b)].resize(
                        static_cast<std::size_t>(fes[static_cast<std::size_t>(b)].size()));
                } catch (...) {
                    failed[static_cast<std::size_t>(b)] = 1;
                }
            });
            if (std::find(failed.begin(), failed.end(), 1) != failed.end()) throw std::bad_alloc();
        }
        presize_laps.lap(compact_timings.presize);
        // The weighted device recurrence has a temporary CPU backend override.
        // Leave that call, the precode reference and mixed-network coding alone.
        const bool cpu_sort = allow_cpu_sort && options.comparable_intent &&
            options.tolerance_mode == ToleranceMode::ReghdfeComparable && !options.weighted_cpu_route &&
            outcome && !outcome->device_products && !outcome->keep_effects;
        for (int b = 0; b < k; ++b) {
            const auto d = static_cast<std::size_t>(b);
#ifdef HDFE_STATA_RETAINED_FE
            if (!retained.apply(fes, d, n, team, blocks, presized[d], compact_timings, compact[d]))
#endif
                compact[d] = compact_codes(fes[d], team, blocks, &presized[d], &compact_timings, cpu_sort);
            levels[d] = compact[d].levels;
            code_ptrs[d] = compact[d].codes.data();
        }
#ifdef HDFE_STATA_RETAINED_FE
        retained.offer.reset();
#endif
        compact_seconds = since(t0);
#ifdef XHDFE_TIER_PRECODE
        }
        if (use_precode) compact_seconds = since(t0) - precode_verify_seconds;
#endif
        eliminated = 0;
        for (int b = 1; b < k; ++b)
            if (levels[static_cast<std::size_t>(b)] > levels[static_cast<std::size_t>(eliminated)]) eliminated = b;

#ifdef XHDFE_TIER_RAW_STATS
        TierRawStats* raw = outcome != nullptr && stage == 0 ? outcome->raw_stats : nullptr;
        if (raw) raw->start_attempt();
#endif
        AbsorptionResult result;
        result.y_tilde.resize(n);
        result.X_tilde.resize(n, p);
        std::vector<const double*> columns(static_cast<std::size_t>(cols));
        std::vector<double*> residuals(static_cast<std::size_t>(cols));
        columns[0] = y.data();
        residuals[0] = result.y_tilde.data();
        for (int j = 0; j < p; ++j) {
            columns[static_cast<std::size_t>(j) + 1U] = X.col(j).data();
            residuals[static_cast<std::size_t>(j) + 1U] = result.X_tilde.col(j).data();
        }

        double weight_ratio = 1.0;
        rp::Problem problem;
        problem.n = n;
        problem.k = k;
        problem.codes = code_ptrs.data();
        problem.levels = levels.data();
        problem.eliminated = eliminated;
        problem.cols = cols;
        problem.columns = columns.data();
        problem.residuals = residuals.data();
        if (weights != nullptr) {
            problem.weights = weights->data();
            problem.weight_scale = tier_weight_scale(*weights, team, blocks, weight_ratio);
            if (!(problem.weight_scale > 0.0)) return decline("weights", -1.0);
        }
        rp::Effects effects;
        if (outcome != nullptr && outcome->keep_effects) {
            result.fe_alpha_y.resize(static_cast<std::size_t>(k));
            result.fe_alpha_X.resize(static_cast<std::size_t>(k));
            for (int b = 0; b < k; ++b) {
                Eigen::VectorXd& of_y = result.fe_alpha_y[static_cast<std::size_t>(b)];
                Eigen::MatrixXd& of_X = result.fe_alpha_X[static_cast<std::size_t>(b)];
                of_y.resize(levels[static_cast<std::size_t>(b)]);
                of_X.resize(levels[static_cast<std::size_t>(b)], p);
                effects.of.push_back(of_y.data());
                for (int j = 0; j < p; ++j) effects.of.push_back(of_X.col(j).data());
            }
            problem.effects = &effects;
        }

        HdfeOptions mlsmr_view = options;
        mlsmr_view.absorption_method = AbsorptionMethod::Mlsmr;
        mlsmr_view.weight_spread = 0.0;  // weights far apart: the passes below, not MLSMR's lower floor
        rp::Config config;
        config.profile_setup = compact_timings.enabled;
#if HDFE_POST_ABSORB_ENABLED
        PostAbsorbCertificate post_certificate;
#endif
#if RPCG_PERIODIC_VERIFICATION
        config.profile_products = trace > 0;
        const char* product_audit = std::getenv("XHDFE_PERIODIC_VERIFY_AUDIT");
        config.audit_products = product_audit && std::strcmp(product_audit, "1") == 0;
#endif
        config.threads = threads;
        config.blocks = blocks;
        config.fixed_loops = fixed_loops_switch();
        config.atol = mlsmr_parity_tolerance(mlsmr_view);
        config.btol = config.atol;
        config.trigger = accept_trigger;
        config.companion = companion_enabled();
        config.chat_stop = chat_stop;
#ifdef HDFE_USE_CUDA
        if (outcome != nullptr && outcome->device_products && weights != nullptr) {
            device = std::make_unique<DeviceProducts>();
            config.device = device.get();
            config.fixed_loops = false;
        }
#endif
        // The floor of MLSMR in this mode. The moments are read against the weighted norm of what is left, which the
        // heavy rows dominate: at 1e-9 the directions that only light rows determine stay 1e-9 sqrt(max w / min w) away
        // (24dec2026: half the units weighing 2^24 left standard errors 6e-7 away).
        if (weights != nullptr) config.moment_stop = std::max(config.atol, 64.0 * std::numeric_limits<double>::epsilon());
        if (weights != nullptr && chat_stop > 0.0)
            (weight_ratio > kPlainWeights ? config.weighted_passes : config.passes_on_demand) = kWeightedPasses;
        config.prefetch_cells = prefetch_cells_switch(config.prefetch_cells);
        config.apply_fine = fine_request;  // rp::kApplyFineAuto for the automatic request
        config.max_iter = std::max(1, std::min(1500, options.max_iter));
        // The columns and the identifiers of the fit (rp::admission_budget, rp::cpu_admission_budget).
        config.narrow_groups = narrow_switch();
        config.memory_budget = config.narrow_groups ? rp::cpu_admission_budget(n, cols, k, weights != nullptr)
                                                    : rp::admission_budget(n, cols, k);
#ifdef XHDFE_TIER_FUSED_GRAM
        if (outcome != nullptr && stage == 0) config.fused_gram = outcome->fused_gram;
        if (config.fused_gram) config.fused_gram->discard();
#endif
        budget = config.memory_budget;
        config.hooks = hooks;
        config.force_decline_geometry = stage == 1;
        config.force_decline_iterate = stage == 2;
        config.test_fail_fine_alloc = stage == 6 || (joint && joint_test_hooks().fine_alloc_once);
        config.test_fine_memory = stage == 7 || stage == 8;
        config.test_throw_retry_start = stage == 8;

        // Package D, 2.5: one repetition on the coarse blocks when an attempt
        // that took a factor above 1 declines for memory, with the observation
        // of the attempt forgotten (a fresh observer for the repetition; what the
        // compaction of the codes observed is kept apart and folded back below).
        const int compact_team = observer.max_team_size();
        const int compact_workers = observer.active_workers();
        // Round 09, A: the repetition is published to the outcome where it
        // starts (`retry` is filled by then), so that an exception inside it
        // still reports it: the fit writes no cache entry, and e() and the trace
        // agree. The copies after the call repeat the same values.
        if (joint) {
            try {
                // P1: the product's prices of the gate at the values admission.
                escalation.reset(new rp::escalation::FactorEscalation(joint_constants()));
                escalation->set_team(threads, hooks);  // G1: the values pass on the attempt's team
            } catch (const std::bad_alloc&) {
                // Round 02 (Astra): the tier runs without S1, as without the switch; the fit writes no cache entry.
                escalation.reset();
                joint = false;
                engine_creation_failed = true;
            }
        }
        if (joint) {
            const JointTestHooks& test = joint_test_hooks();
            if (stage == 0 && !test.any) escalation->enable_cpu_order_forecast();
            config.escalation = escalation.get();
            config.escalation_tol = effective_tolerance(options);
            config.joint_null = joint_null_switch() && effective_gpu_backend() == GpuBackend::Cpu;
            config.test_joint_force = test.force;
            config.test_joint_fail = test.fail_at;
            config.test_joint_memory_after_build = test.memory_after_build;
            config.test_joint_count_fail = test.count_fail;
        }
        config.split_short = allow_split && weights == nullptr && k == 3 && (!joint_requested || joint) &&
                             !options.retain_fixed_effects && reduced_pcg_split_effective(options);
        config.use_ssor = ssor_trial;
#if RPCG_RHS_GROUPS
        // allow_runs excludes configured caches, mobility profiles and the
        // savefe projection. Leave the weighted device's CPU override alone.
        bool rhs_requested = false;
#if RPCG_FULL_DIAGONAL
        bool diagonal_requested = false;
#endif
        if (allow_runs && allow_split && !ssor_trial && !config.split_short && !config.companion &&
            options.auto_intent && options.comparable_intent && options.tolerance_mode == ToleranceMode::ReghdfeComparable &&
            !options.retain_fixed_effects && !options.weighted_cpu_route && !options.reduced_pcg_ssor &&
            !weights && outcome && !outcome->device_products && !outcome->keep_effects &&
            k >= 2 && (k <= 4 || RPCG_FULL_DIAGONAL) && effective_gpu_backend() == GpuBackend::Cpu) {
            if (k <= 4) config.rhs_groups = rhs_groups_enabled(rhs_requested);
            const bool profile = trace > 0 ? compact_timings.enabled : sparse_rank::profile_enabled();
            if (k <= 4) config.rhs_groups_trace = profile;
#if RPCG_FULL_DIAGONAL
            // Coverage depends only on the geometry, independently of the
            // RHS width, number of effects and grouped-RHS request.
            if (const auto* diagonal_controls = full_diagonal_controls()) {
                config.full_diagonal = true;
                config.full_diagonal_trace = profile;
                const auto* setting = diagonal_controls->find(kFullDiagonal);
                if (setting && (setting->origin == RuntimeOrigin::Option || setting->origin == RuntimeOrigin::StataGlobal)) {
                    optimisation::observe_setting(setting);
                    diagonal_requested = true;
                    config.full_diagonal = setting->value == "1";
                }
#if RPCG_LINUX_CYCLIC
                // Private balanced-panel experiment. Inherit all the CPU,
                // delivery, cache and arithmetic exclusions of the RHS path.
                if (config.full_diagonal && config.rhs_groups && k == 2 && eliminated == 0 &&
                    stage == 0 && !joint_test_hooks().any && !config.device && !problem.effects &&
                    chat_stop > 0.0 && levels[1] == 10 && static_cast<long long>(levels[0])*10 == n) {
                    const char* mode = runtime_value("XHDFE_ABSORPTION_CACHE_MODE");
                    if (panel && mode && std::strcmp(mode,"off")==0) {
                        config.balanced = 7;
                        config.balanced_trace = trace>0;
                        config.balanced_audit=audit_panel;
                    }
                }
#endif
            }
#endif
        }
#endif
#if RPCG_REDUCED_ORIGIN
        config.origin_shift = joint && allow_runs && stage == 0 && !ssor_trial &&
            !options.retain_fixed_effects && !options.reduced_pcg_ssor && !joint_test_hooks().any &&
            options.tolerance_mode == ToleranceMode::ReghdfeComparable && effective_gpu_backend() == GpuBackend::Cpu &&
            chat_stop > 0.0 && std::getenv("XHDFE_TEST_REDUCED_PCG_RUNS_FAIL") == nullptr;
        config.origin_trace = trace > 0;
#endif
        config.auto_ssor = automatic_ssor && joint && !config.split_short && !config.companion;
        if (config.auto_ssor) {
            config.auto_ssor_selected = &automatic_ssor->selected;
            config.auto_ssor_test = automatic_ssor->test_failure;
        }
#if defined(XHDFE_STATA_BUILD_CPU)
        bool setup_requested = false;
        if (config.use_ssor || config.auto_ssor) {
            config.ssor_setup = ssor_setup_enabled(options, outcome, setup_requested);
            config.ssor_setup_trace = trace >= 2 || sparse_rank::profile_enabled();
        }
#endif
#if defined(XHDFE_PERIODIC_PCG_SEARCH) && RPCG_HINTED_SEGMENT_KERNEL
        config.periodic_search = config.escalation != nullptr && k == 3 && stage == 0 && !options.retain_fixed_effects &&
            weights == nullptr &&
            options.tolerance_mode == ToleranceMode::ReghdfeComparable &&
            effective_gpu_backend() == GpuBackend::Cpu;
#if RPCG_LINUX_CYCLIC
        // A cheap rejection only. exact_incidence_period verifies all rows and
        // the transpose. detect_band then proves the cyclic topology and step.
        if (config.periodic_search) {
            const char* mode = runtime_value("XHDFE_ABSORPTION_CACHE_MODE");
            const int firms = levels[1], q = levels[2];
            config.periodic_search = panel &&
                mode && std::strcmp(mode, "off") == 0 && eliminated == 0 &&
                // The first savefe projection clears retain_fixed_effects.
                // Its delivery flag survives, and allow_runs also excludes
                // secondary projections, active caches and mobility profiles.
                allow_runs && outcome && !outcome->device_products &&
                !outcome->keep_effects && !problem.effects &&
                options.auto_intent && options.comparable_intent && !options.weighted_cpu_route &&
                joint_info && joint_info->allow_direct && joint_info->allow_ground &&
                !joint_test_hooks().any && !config.split_short && !config.use_ssor &&
                !options.reduced_pcg_ssor && !config.runs && !config.companion &&
                !config.on_iteration && chat_stop > 0.0 && q >= 2 && q <= 64 &&
                firms >= 2*q && static_cast<long long>(levels[0])*q == n;
            if (config.periodic_search) {
                const int period = firms / std::gcd(firms, q);
                config.periodic_search = levels[0] / q >= period &&
                    std::equal(code_ptrs[1], code_ptrs[1] + q, code_ptrs[1] + period*q);
                config.pair_pass = !config.periodic_search && q == 10;
                config.pair_trace = trace > 0;
                config.parallel_proof = config.periodic_search && panel_switch(kParallelProof);
                config.proof_trace = trace > 0;
                config.proof_audit = audit_panel;
            }
        }
#endif
#endif
        if (optimisation::current) {
            using namespace optimisation;
            const auto& split = (*current)[Feature::Split];
            if (split.request == 0.0) off(Feature::Split);
            else if (!config.split_short) {
                gate(Feature::Split, false, !allow_split ? "joint_restart" : weights != nullptr ? "weights" :
                     options.retain_fixed_effects ? "savefe" : k != 3 ? "fe_count" : "joint_unavailable");
            }
            if (engine_creation_failed) {
                optimisation::start(Feature::Joint);
                reject(Feature::Joint, "alloc", FullOperator);
            }
        }
        // Package F (hypothesis 1): the static admission of the runs product; only then does the recurrence take
        // run_group_runs (Config::runs), whose late admission waits for the probe's "budget".
        if (runs != nullptr) {
#if RPCG_SHORT_INTERVALS
            if (k == 2) {
                runs->interval2 = true;
                auto& interval = runs->intervals;
                const rp::RunsTestFail& hook = rp::runs_test_fail();
                const long long reserve = std::min<long long>(1500, std::max(0, options.max_iter));
                interval.scope = !allow_runs ? "allow_runs"
                    : options.retain_fixed_effects ? "savefe"
                    : options.tolerance_mode != ToleranceMode::ReghdfeComparable ? "tolerance_mode"
                    : effective_gpu_backend() != GpuBackend::Cpu ? "backend"
                    : !(chat_stop > 0.0) ? "chat_stop"
                    : cols != 3 ? "columns"
                    : config.split_short || config.use_ssor || config.companion ? "scope"
                    : static_cast<long long>(options.max_iter) < config.max_iter + reserve ? "maxiter"
                    : stage != 0 || joint_test_hooks().any || (joint_requested && !joint) ? "test_or_joint"
                    : hook.fail != rp::RunsFail::None && hook.fail != rp::RunsFail::Certificate &&
                        hook.fail != rp::RunsFail::Trigger ? "test_hook"
                    : "none";
                runs_judged = true;
                if (std::strcmp(interval.scope, "none") == 0) {
                    interval.test_fail_alloc = hook.alloc;
                    runs->fail = hook.fail;
                    config.intervals = &interval;
                }
            } else
#endif
            {
                runs->scope = rp::runs_static_scope(allow_runs, joint, chat_stop, k, cols, config.split_short,
                                                    options.max_iter, config.max_iter);
                runs_judged = true;
                if (std::strcmp(runs->scope, "none") == 0) {
                    const rp::RunsTestFail& hook = rp::runs_test_fail();  // tests only
                    runs->fail = hook.fail;
                    runs->fail_after = hook.after;
                    runs->fail_alloc = hook.alloc;
                    config.runs = runs;
                }
            }
        }
        // S1 (round 02, Astra): no repetition on the coarse blocks once the joint factor existed; the memory decline
        // then discards the attempt and the tier runs once more without S1, from the original data. Package F (round
        // 17, finding 3): nor once the runs product was applied, a veto read before anything else.
#if RPCG_BAND_ASSEMBLY
        if (escalation != nullptr)
            escalation->allow_band(config.periodic_search && !config.split_short && !config.use_ssor &&
                                   config.runs == nullptr && !config.companion);
#endif
#if RPCG_DIRECT_BAND
        if (joint_info && joint_info->allow_direct && config.periodic_search && !config.split_short &&
            !config.use_ssor && !options.reduced_pcg_ssor && !config.runs && !config.companion &&
            !joint_test_hooks().any) {
            const char* cache = runtime_value("XHDFE_ABSORPTION_CACHE_MODE");
            config.direct_band = cache && std::strcmp(cache, "off") == 0;
            config.direct_started = &joint_info->used_direct;
            config.direct_steps = &joint_info->direct_steps;
#if RPCG_GROUNDED_BAND
            config.ground_band = config.direct_band && joint_info->allow_ground;
            config.ground_attempted = &joint_info->ground_attempted;
#endif
        }
#endif
#if HDFE_POST_ABSORB_ENABLED
        bool certificate_flag_found = false;
        if (post_absorb_enabled() && rp::internal::periodic_prep_enabled() && config.ground_band &&
            config.fused_gram && use_precode && raw && X.outerStride() == n && X.innerStride() == 1 &&
            raw->matches(y.data(), X.data(), n, X.cols()) && shared_fe_coding_enabled() &&
            !ordinary_audit_enabled() && audit_flag("XHDFE_CERTIFICATE_TEAM", true, &certificate_flag_found)) {
            bool same_codes = true;
            for (const auto& c : compact)
                same_codes = same_codes && sparse_rank::indexer_numbers_by_rank(n, c.min_id, c.max_id, c.levels);
            if (same_codes) config.post_certificate = &post_certificate;
        }
#endif
#if RPCG_LINUX_CYCLIC
        PhysicalBlocks physical;
        if (config.direct_band && config.ground_band) {
            const auto begin = std::chrono::steady_clock::now();
            const char* reason = physical.prepare(problem,config,team,blocks);
            if (physical.original) {
                config.physical_blocks = joint_info->physical_blocks = true;
                budget = config.memory_budget;
            }
            if (trace > 0) std::fprintf(stderr,
                "xhdfe reduced_pcg event=physical_blocks reason=%s bytes=%zu seconds=%.9g\n",
                reason,physical.reserved,since(begin));
        }
#endif
        auto allow_coarse = [&](const rp::Report& first) {
#if RPCG_LINUX_CYCLIC
            if (config.physical_blocks) return false;
#endif
            if (ssor_trial || first.ssor.auto_selected) return false;
            if (automatic_ssor && first.ssor.auto_considered) automatic_ssor->status = "auto_rejected";
            if (runs != nullptr && runs->used()) return false;
            if (!escalation) return true;
            earlier_transient = earlier_transient || s1_transient_of(first);
            return !(first.escalation.built || escalation->status() == rp::escalation::Status::Built);
        };
        report = rp::solve_with_coarse_retry(problem, config, retry, [&]() {
#if RPCG_LINUX_CYCLIC
            physical.restore(problem,config);
#endif
            config.auto_ssor = false;
#if RPCG_LINUX_CYCLIC
            config.balanced = 0;
#endif
#if RPCG_RHS_GROUPS
            config.rhs_groups = false;
            config.rhs_groups_trace = false;
#endif
#if RPCG_FULL_DIAGONAL
            config.full_diagonal = false;
            config.full_diagonal_trace = false;
#endif
#if RPCG_REDUCED_ORIGIN
            config.origin_shift = false;
#endif
#ifdef XHDFE_TIER_FUSED_GRAM
            if (config.fused_gram) config.fused_gram->discard();
            config.fused_gram = nullptr;
#endif
            if (outcome != nullptr) {
                outcome->fine_retry = true;
                outcome->fine_retry_factor = retry.first_factor;
                outcome->fine_retry_parts = retry.first_parts;
                outcome->fine_retry_iterations = retry.discarded_iterations;
            }
            observer.reset();
            // Package F (round 17, finding 3): the repetition on the coarse blocks runs as today, without the runs
            // (allow_coarse refuses it once a compressed product was applied).
            config.runs = nullptr;
            config.intervals = nullptr;
            if (runs != nullptr) runs->release();
#if RPCG_DIRECT_BAND
            config.direct_band = false;
#if HDFE_POST_ABSORB_ENABLED
            config.post_certificate = nullptr;
            post_certificate.discard("coarse_retry");
#endif
#endif
            // S1: the repetition on the coarse blocks (only when no factor existed) starts with an engine of its own
            // (solve_with_coarse_retry copies the config after this call). Round 03 (Astra): published first; if the
            // engine cannot be created the repetition runs without S1 and the fit writes no cache entry.
            if (escalation) {
                try {
                    if (joint_test_hooks().second_engine_fail) throw std::bad_alloc();  // tests only
                    escalation.reset(new rp::escalation::FactorEscalation(joint_constants()));
                    escalation->set_team(threads, hooks);
                    if (stage == 0 && !joint_test_hooks().any) escalation->enable_cpu_order_forecast();
                    config.escalation = escalation.get();
                } catch (const std::bad_alloc&) {
                    escalation.reset();
                    config.escalation = nullptr;
                    config.split_short = false;
                    engine_creation_failed = true;
                }
            }
        }, allow_coarse);
#if RPCG_LINUX_CYCLIC
        physical.restore(problem,config);
        if (config.physical_blocks && report.solved &&
            (!report.escalation.direct.ground_attempted || report.escalation.direct.groups == 0 ||
             report.escalation.direct.refused || report.escalation.failed || report.escalation.reopened))
            return decline("physical_direct", -1.0);
#endif
        solve_returned = true;
#if defined(XHDFE_STATA_BUILD_CPU)
        if (config.ssor_setup_trace && report.ssor.colors > 0)
            std::fprintf(stderr, "xhdfe reduced_pcg event=ssor_setup path=%s wide=%d colors=%d\n",
                         report.ssor.setup_used ? "byte" : "int", int(report.ssor.setup_wide), report.ssor.colors);
#endif
        if (automatic_ssor && report.ssor.auto_considered) {
            automatic_ssor->status = "auto_rejected";
            if (!report.ssor.auto_selected) ssor_line("bypass", report.ssor.reason, -1.0);
        }
        if (ssor_trial && report.ssor.normal_route) {
            // Propagate the ordinary result even on a stall. Retrying here would
            // repeat the entire ordinary attempt and its iteration budget.
            *ssor_bypassed = true;
            if (outcome != nullptr) outcome->ssor_status = report.ssor.reason;
            ssor_line("bypass", report.ssor.reason, -1.0);
            ssor_trial = false;
        }
        // Package F (round 19, finding 6): the record's count of completed iterations is the report's once solve()
        // has returned (the joint factor's continuation, when S1 took over, runs outside run_group_runs' loop).
        if (runs != nullptr) runs->last_k = std::max(runs->last_k, report.iterations);
        if (outcome != nullptr) {
            outcome->fine_used = report.apply_parts > 0 ? report.apply_fine_used : 0;
            outcome->fine_parts = report.apply_parts;
            outcome->hinted_applies = report.hinted_applies;
            outcome->fine_alloc_failed = report.apply_fine_alloc_failed;
            outcome->split_transient = report.split_reason == rp::kSplitMemory || report.split_reason == rp::kSplitAlloc;
            outcome->fine_retry = retry.ran;
            outcome->fine_retry_factor = retry.first_factor;
            outcome->fine_retry_parts = retry.first_parts;
            outcome->fine_retry_iterations = retry.discarded_iterations;
        }
        if (escalation) escalation->free_factor();  // the factor and its workspace, before the certificate
        if (runs != nullptr) runs->release();         // package F: the runs and their workspace, likewise
        if (!report.solved) return decline(rp::decline_name(report.decline), -1.0);
#ifdef HDFE_USE_CUDA
        if (device && device->calls() == 0) return decline("no_gpu_work", -1.0);
#endif
        if ((ssor_trial || report.ssor.auto_selected) && report.ssor.products == 0)
            return decline("no_products", -1.0);
        if (stage == 3) return decline("forced", -1.0);

        if (problem.effects != nullptr) {
            if (effects.columns == cols) {
                result.fe_group_ids.resize(static_cast<std::size_t>(k));  // the certificate may take the codes over
                std::vector<char> failed(static_cast<std::size_t>(k), 0);
                team.run(k, [&](int b) {
                    try {
                        result.fe_group_ids[static_cast<std::size_t>(b)] = compact[static_cast<std::size_t>(b)].codes;
                    } catch (...) {
                        failed[static_cast<std::size_t>(b)] = 1;
                    }
                });
                if (std::find(failed.begin(), failed.end(), 1) != failed.end()) throw std::bad_alloc();
            } else {  // a path that does not hand them over: the caller recovers the effects
                result.fe_alpha_y.clear();
                result.fe_alpha_X.clear();
            }
        }

        result.iterations = report.iterations;
        result.converged = true;
        result.fe_levels = levels;  // distinct ids per effect, in the input order (feeds the DoF)
        HdfeOptions certificate_options = options;
        certificate_options.parallel_observer = &observer;
        certificate_options.certify_weighted_tier = weights != nullptr;
#if HDFE_CERTIFICATE_COMPACT_STATA
        bool compact_requested = false, compact_used = false;
#endif
        t0 = std::chrono::steady_clock::now();
        if (shared_fe_coding_enabled()) {
            // The geometry and the solver's workspace are gone: the certificate may
            // take the codes over (code_ptrs is not read again). Whatever it takes
            // dies with its indexers, inside this try.
            std::vector<TierFeCodes> tier_codes(static_cast<std::size_t>(k));
            for (int b = 0; b < k; ++b) {
                CompactCodes& c = compact[static_cast<std::size_t>(b)];
                tier_codes[static_cast<std::size_t>(b)] = TierFeCodes{&c.codes, c.levels, c.min_id, c.max_id};
            }
#ifdef XHDFE_TIER_RAW_STATS
            if (raw && X.outerStride() == n && raw->matches(y.data(), X.data(), n, X.cols()) && config.fused_gram &&
                config.fused_gram->groups == 2 && !retry.ran && !report.apply_fine_alloc_failed &&
                report.iterations == 1 && report.escalation.direct.groups == 2 && report.escalation.direct.ground_attempted &&
                report.escalation.reopened == 0 && report.periodic_segments > 0) {
                certify_tier_raw_stats(y, X, fes, certificate_options, result, tier_codes, *raw
#if HDFE_POST_ABSORB_ENABLED
                    , config.post_certificate
#endif
                    );
            } else
#endif
#if HDFE_CERTIFICATE_COMPACT_STATA
            if (allow_compact && !weights && certificate_compact_scope(options, outcome)) {
                compact_used = certify_tier_cpu_compact(y, X, fes, certificate_options, result, tier_codes,
                                                       certificate_compact_enabled(compact_requested));
            } else
#endif
            certify_tier_absorption(y, X, fes, certificate_options, result, tier_codes, weights);
        } else {
            certify_absorption_result(y, X, fes, weights, certificate_options, {}, result);
        }
        certificate_seconds = since(t0);
        // With weights, also the certificate counted by rows, as the regressor's retry reads it.
        const double rel = std::max(result.abs_residual_rel, result.weighted_level_rel);
        if (stage == 4) return decline("forced", rel);
        const bool certified = result.converged && result.precision_certified &&
                               result.weighted_gs_moments_met && hdfe::detail::ieee_finite(rel);
        if (!certified) return decline("certificate", rel);
        if (!(rel <= accept_trigger)) return decline("trigger", rel);
        if (report.ssor.auto_selected && automatic_ssor && automatic_ssor->test_failure == 3)
            return decline("certificate", rel);
        // Package F, tests only (XHDFE_TEST_REDUCED_PCG_RUNS_FAIL=certificate|trigger): the refusals after compressed
        // products.
        if (runs != nullptr && runs->used() && runs->fail == rp::RunsFail::Certificate) return decline("certificate", rel);
        if (runs != nullptr && runs->used() && runs->fail == rp::RunsFail::Trigger) return decline("trigger", rel);

        // The attempt's team as it stands at the decision, before the
        // trace-only work below; published last, to the fit through
        // reduced_pcg_fold_observation.
        const int decided_team = retry.ran ? std::max(compact_team, observer.max_team_size())
                                           : observer.max_team_size();
        const int decided_workers = retry.ran ? std::max(compact_workers, observer.active_workers())
                                              : observer.active_workers();
        std::vector<double> per_column;
        if (trace >= 2) {
            // The unchanged certificate on each column alone, after the decision.
            per_column.resize(static_cast<std::size_t>(cols));
            const Eigen::MatrixXd empty(n, 0);
            for (int c = 0; c < cols; ++c) {
                AbsorptionResult single;
                single.y_tilde = c == 0 ? result.y_tilde : Eigen::VectorXd(result.X_tilde.col(c - 1));
                single.X_tilde = Eigen::MatrixXd(n, 0);
                single.converged = true;
                const Eigen::VectorXd original = c == 0 ? Eigen::VectorXd(y) : Eigen::VectorXd(X.col(c - 1));
                certify_absorption_result(original, empty, fes, weights, certificate_options, {}, single);
                per_column[static_cast<std::size_t>(c)] = single.abs_residual_rel;
            }
        }
        plan();
        phases();
        column_lines(trace >= 2 ? &per_column : nullptr);
        joint_lines();
        runs_line();
        std::ostringstream fields;
        fields.precision(10);
        fields << "status=accepted reason=none iterations=" << report.iterations << " rel=" << rel;
        finish(fields.str());
        if (ssor_trial || report.ssor.auto_selected) ssor_line("accepted", "none", rel);
        // Nothing below can throw: the publication and the accepted outcome
        // come last, so that a failure above is a decline with nothing published.
        accepted_team = std::max(accepted_team, decided_team);
        accepted_workers = std::max(accepted_workers, decided_workers);
        if (outcome != nullptr) {
            outcome->status = 1;
            outcome->reason = "none";
            outcome->iterations = report.iterations;
            outcome->ssor_products = report.ssor.products;
            if (ssor_trial) outcome->ssor_status = "used";
            if (joint_requested) outcome->joint_transient = s1_transient();
        }
        if (report.ssor.auto_selected && automatic_ssor) automatic_ssor->status = "auto_used";
#ifdef XHDFE_TIER_FUSED_GRAM
        if (config.fused_gram)
            config.fused_gram->publish(!retry.ran && !report.apply_fine_alloc_failed &&
                                      report.iterations == 1 && report.escalation.direct.groups == 2 &&
                                      report.escalation.direct.active_columns == cols &&
                                      report.escalation.reopened == 0 && report.periodic_segments > 0);
#endif
#ifdef XHDFE_TIER_RAW_STATS
        if (raw) raw->accepted = raw->norms_used && raw->sums_used;
#endif
        record_partitions(true, "none");
#if RPCG_LINUX_CYCLIC
        if (report.panel_applied || report.periodic_products || report.escalation.direct.groups)
            optimisation::setting_used(kPanel);
        if (report.proof_applied) optimisation::setting_used(kParallelProof);
        if (audit_panel && (report.proof_applied || report.calendar_checked)) optimisation::setting_used(kPanelAudit);
#endif
#if defined(XHDFE_STATA_BUILD_CPU)
        if (setup_requested && report.ssor.setup_used && report.ssor.products > 0)
            optimisation::setting_used(kSsorSetup);
#endif
#if RPCG_RHS_GROUPS
        // Only the accepted solve reports use. An earlier attempt may have
        // completed the RHS and then failed the iteration or certificate.
        if (rhs_requested && report.rhs_groups_used) optimisation::setting_used(kRhsGroups);
#endif
#if RPCG_FULL_DIAGONAL
        if (diagonal_requested && report.full_diagonal_used) optimisation::setting_used(kFullDiagonal);
#endif
#if HDFE_CERTIFICATE_COMPACT_STATA
        if (compact_requested && compact_used) optimisation::setting_used(kCertificateCompact);
#endif
#ifdef HDFE_STATA_RETAINED_FE
        retained.accepted = true;
        if (retained.requested && (retained.direct || retained.tables)) optimisation::setting_used(retained_fe::key);
#endif
        return result;
#ifdef HDFE_STATA_RETAINED_FE
    } catch (const retained_fe::VerificationFailure&) {
        throw;
#endif
    } catch (const std::bad_alloc&) {
        restore_admitted_report();  // package F (round 19, finding 2)
        return decline("memory", -1.0);
#ifdef HDFE_USE_CUDA
    } catch (const reduced_cuda::Error& error) {
        restore_admitted_report();
        if (device) report.iterations = std::max(report.iterations, device->calls());  // solve() never returned its report
        return decline(error.kind() == reduced_cuda::ErrorKind::Memory   ? "memory"
                       : error.kind() == reduced_cuda::ErrorKind::Pinned ? "pinned"
                       : error.kind() == reduced_cuda::ErrorKind::Fatal  ? "exception" : "gpu_unavailable", -1.0);
#endif
    } catch (const std::exception&) {
        restore_admitted_report();
        return decline("exception", -1.0);
    }
}

// A repeated attempt reports afresh; what the fit asked of it stays.
void start_again(ReducedPcgOutcome& outcome) {
    const bool keep_effects = outcome.keep_effects, device_products = outcome.device_products;
    outcome = ReducedPcgOutcome{};
    outcome.keep_effects = keep_effects;
    outcome.device_products = device_products;
}

// The tier's attempts of today: S1 where it applies, and its one repetition without S1. Package F: `runs`, when
// given, is passed to the attempt that may take the runs product (with the static admission's inputs); with it null
// this is the code of today.
std::optional<AbsorptionResult> absorb_reduced_pcg_attempts(
    const Eigen::Ref<const Eigen::VectorXd>& y,
    const Eigen::Ref<const Eigen::MatrixXd>& X,
    const std::vector<Eigen::VectorXi>& fes,
    const Eigen::VectorXd* weights,
    const HdfeOptions& options,
    double accept_trigger,
    ReducedPcgOutcome* outcome,
    bool allow_joint,
    rp::RunsState* runs,
    bool allow_runs,
    bool allow_compact,
    AutomaticSsorTrial* automatic_ssor = nullptr
#if RPCG_GROUNDED_BAND
    , bool allow_ground = true
#endif
    ) {
    // Iterations of the attempt as its last decline recorded them.
    int declined_iterations = 0;
    try {
        // S1: where it applies, the attempt may continue with the joint factor; if it fails once the
        // factor exists, it is discarded whole and the tier runs once more without S1, from the
        // original data, so the fit gets the tier's result without S1, bit for bit.
        const bool joint = allow_joint && reduced_pcg_joint_applies(options, accept_trigger);
        if (optimisation::current) {
            using namespace optimisation;
            auto& row = (*current)[Feature::Joint];
            if (row.request == 0.0) off(Feature::Joint);
            else gate(Feature::Joint, joint, allow_joint ? "stop_rule_or_scope" : "savefe");
        }
        if (!joint && weights == nullptr && options.reduced_pcg_ssor && runs == nullptr &&
            !reduced_pcg_runs_effective(options) && allow_joint && fes.size() == 3 &&
            !options.retain_fixed_effects && reduced_pcg_split_effective(options) &&
            options.tolerance_mode == ToleranceMode::ReghdfeComparable &&
            accept_trigger == 1.0e-11 && reduced_pcg_chat_stop_applies(options, accept_trigger) &&
            forced_decline_stage() == 0) {
            optimisation::ReplaceableAttempt trial;
            std::optional<AbsorptionResult> experimental;
            bool bypassed = false;
            try {
                experimental = attempt_reduced_pcg(y, X, fes, weights, options, accept_trigger, outcome, declined_iterations,
                                                  false, nullptr, allow_compact, true, nullptr, false, &bypassed);
#ifdef HDFE_STATA_RETAINED_FE
            } catch (const retained_fe::VerificationFailure&) {
                throw;
#endif
            } catch (const std::exception&) {
                if (bypassed) throw;
                if (reduced_pcg_trace_level() > 0)
                    std::cerr << "xhdfe reduced_pcg event=ssor action=fallback reason=setup_exception\n";
            }
            if (experimental || bypassed) return experimental;
            trial.replace("ssor", optimisation::FullOperator);
            if (outcome != nullptr) start_again(*outcome);
            auto regular = attempt_reduced_pcg(y, X, fes, weights, options, accept_trigger, outcome, declined_iterations,
                                               false, nullptr, allow_compact);
            if (outcome != nullptr) {
                outcome->split_transient = true;
                outcome->ssor_status = "fallback";
            }
            return regular;
        }
        if (!joint)
            return attempt_reduced_pcg(y, X, fes, weights, options, accept_trigger, outcome, declined_iterations, false, nullptr,
                                       allow_compact, true, runs, allow_runs, nullptr, nullptr, /*exclude savefe projection*/ allow_joint);
        JointAttempt info;
#if RPCG_LINUX_CYCLIC
        const auto initial_ssor = automatic_ssor ? *automatic_ssor : AutomaticSsorTrial{};
#endif
#if RPCG_GROUNDED_BAND
        info.allow_ground = allow_ground;
#endif
        std::optional<AbsorptionResult> result;
        // Package G (G3): what the joint attempt accepts in the optimisation log (the sparse index of its codes,
        // for example) leaves it before the repetition without S1; an attempt that stands keeps it.
        optimisation::ReplaceableAttempt joint_attempt;
        try {
            result = attempt_reduced_pcg(y, X, fes, weights, options, accept_trigger, outcome, declined_iterations, true, &info,
                                         allow_compact, true, runs, allow_runs, nullptr, automatic_ssor);
        } catch (...) {
            if (!info.retry) throw;  // the handlers below, as without S1
            info.transient = true;   // the discard was asked for: the repetition still runs
        }
        if (!info.retry) return result;
        joint_attempt.replace(info.reason != nullptr ? info.reason : "exception", optimisation::FullOperator);
#if RPCG_LINUX_CYCLIC
        if (info.physical_blocks) {
            if (automatic_ssor) *automatic_ssor = initial_ssor;
            if (outcome) start_again(*outcome);
            if (reduced_pcg_trace_level() > 0) std::fprintf(stderr,
                "xhdfe reduced_pcg event=physical_retry reason=%s steps=%d target=original\n",
                info.reason ? info.reason : "exception", info.direct_steps);
            auto regular = absorb_reduced_pcg_attempts(y,X,fes,weights,options,accept_trigger,outcome,
                allow_joint,runs,allow_runs,allow_compact,automatic_ssor,false);
            if (outcome) {
                outcome->joint_transient = outcome->joint_transient || info.transient;
                if (!regular) outcome->iterations += info.direct_steps;
            }
            return regular;
        }
#endif
#if RPCG_GROUNDED_BAND
        if (info.ground_attempted) {
            const int discarded = info.direct_steps;
            const bool transient = info.transient ||
                (outcome != nullptr && (outcome->fine_retry || outcome->fine_alloc_failed));
            if (outcome != nullptr) start_again(*outcome);
            if (reduced_pcg_trace_level() > 0) {
                try {
                    std::cerr << "xhdfe reduced_pcg event=ground_retry reason="
                              << (info.reason ? info.reason : "exception") << " discarded_steps=" << discarded
                              << " transient=" << transient << " target=direct_ridge\n";
                } catch (...) {
                }
            }
            // The previous plugin's route, including its own existing fallback.
            // The explicit false prevents a new grounded attempt.
            auto regular = absorb_reduced_pcg_attempts(y, X, fes, weights, options, accept_trigger, outcome,
                                                       allow_joint, runs, allow_runs, allow_compact, nullptr, false);
            if (outcome != nullptr) {
                outcome->joint_transient = outcome->joint_transient || transient;
                if (!regular) outcome->iterations += discarded;
            }
            if (optimisation::current)
                (*optimisation::current)[optimisation::Feature::Joint].fallback = optimisation::FullOperator;
            return regular;
        }
#endif
#if RPCG_DIRECT_BAND
        if (info.used_direct) {
            const int discarded = info.direct_steps;
            const bool transient = info.transient ||
                (outcome != nullptr && (outcome->fine_retry || outcome->fine_alloc_failed));
            if (outcome != nullptr) start_again(*outcome);
            if (reduced_pcg_trace_level() > 0) {
                try {
                    std::cerr << "xhdfe reduced_pcg event=joint_direct_retry reason="
                              << (info.reason ? info.reason : "exception") << " discarded_steps=" << discarded
                              << " transient=" << transient << " target=joint_probe\n";
                } catch (...) {
                }
            }
            JointAttempt ordinary;
            ordinary.allow_direct = false;
            optimisation::ReplaceableAttempt ordinary_attempt;
            try {
                result = attempt_reduced_pcg(y, X, fes, weights, options, accept_trigger, outcome, declined_iterations,
                                             true, &ordinary, allow_compact, true, runs, allow_runs);
            } catch (...) {
                if (!ordinary.retry) throw;
                ordinary.transient = true;
            }
            if (outcome != nullptr) outcome->joint_transient = outcome->joint_transient || transient;
            if (optimisation::current)
                (*optimisation::current)[optimisation::Feature::Joint].fallback = optimisation::FullOperator;
            if (!ordinary.retry) {
                if (!result && outcome != nullptr) outcome->iterations += discarded;
                return result;
            }
            ordinary_attempt.replace(ordinary.reason ? ordinary.reason : "exception", optimisation::FullOperator);
            ordinary.transient = ordinary.transient || transient;
            ordinary.direct_steps = discarded;
            info = ordinary;
        }
#endif
        // Round 03 (Astra): a transient fallback of the discarded attempt's partition (the finer blocks not
        // reserved, or the repetition on the coarse blocks) keeps the fit out of the cache as well.
        const bool fine_transient = outcome != nullptr && (outcome->fine_retry || outcome->fine_alloc_failed);
        if (outcome != nullptr) {
            start_again(*outcome);
            outcome->joint_transient = info.transient || fine_transient;  // kept through the repetition
        }
        if (reduced_pcg_trace_level() > 0) {
            try {
                std::cerr << "xhdfe reduced_pcg event=joint_retry transient="
                          << (info.transient || fine_transient ? 1 : 0) << '\n';
            } catch (...) {
            }
        }
        declined_iterations = 0;
        // A discarded joint continuation repeats the original tier with the full operator.
        auto fallback = attempt_reduced_pcg(y, X, fes, weights, options, accept_trigger, outcome, declined_iterations,
                                            false, nullptr, allow_compact, /*allow_split=*/false);
        if (fallback && optimisation::current) {
            auto& log = *optimisation::current;
            log[optimisation::Feature::Joint].fallback = optimisation::FullOperator;
            // Package F: the runs, where the discarded attempt had not started them: the cells served the fit.
            if (runs != nullptr && allow_runs && log[optimisation::Feature::Runs].attempts == 0)
                log[optimisation::Feature::Runs].fallback = optimisation::FullOperator;
        }
        return fallback;
#ifdef HDFE_STATA_RETAINED_FE
    } catch (const retained_fe::VerificationFailure&) {
        throw;
#endif
    } catch (const std::bad_alloc&) {
        return decline_last_resort(outcome, "memory", declined_iterations);
    } catch (const std::exception&) {
        return decline_last_resort(outcome, "exception", declined_iterations);
    }
}

}  // namespace

static std::optional<AbsorptionResult> absorb_reduced_pcg_route(
    const Eigen::Ref<const Eigen::VectorXd>& y,
    const Eigen::Ref<const Eigen::MatrixXd>& X,
    const std::vector<Eigen::VectorXi>& fes,
    const Eigen::VectorXd* weights,
    const HdfeOptions& options,
    double accept_trigger,
    ReducedPcgOutcome* outcome,
    bool allow_joint,
    bool allow_runs,
    AutomaticSsorTrial* automatic_ssor) {
    // At entry allow_runs excludes configured caches, profiles and the
    // savefe projection. Keep that admission separate from the runs switch
    // and from repetitions without the compressed operator.
    const bool allow_compact = allow_runs;
    // Package F, hypothesis 1: switched off for the fit, or kept out by the regressor (which has written why in the
    // optimisation log): the attempts without the runs, exactly.
    if (!allow_runs || weights != nullptr || !reduced_pcg_runs_effective(options))
        return absorb_reduced_pcg_attempts(y, X, fes, weights, options, accept_trigger, outcome,
                                           allow_joint, nullptr, false, allow_compact, automatic_ssor);
    // The record of the attempt is owned here, so that it outlives the attempt and any exception inside it. What the
    // attempt accepts in the optimisation log leaves it if the attempt is repeated without the runs (round 17,
    // finding 1; package G's class): the withdrawal of S1's attempt, inside, has run by then.
    rp::RunsState runs;
    optimisation::ReplaceableAttempt runs_attempt;
    std::optional<AbsorptionResult> result;
    bool escaped = false;
    try {
        result = absorb_reduced_pcg_attempts(y, X, fes, weights, options, accept_trigger, outcome,
                                            allow_joint, &runs, allow_runs, allow_compact, automatic_ssor);
    } catch (...) {
        if (!runs.used()) throw;  // no compressed product: the handlers of today's callers
        escaped = true;
    }
    if (!runs.used() || result) return result;
    // The attempt applied the runs product and did not end accepted: discarded whole (marked by its own decline, or
    // here after an exception), its acceptances withdrawn once, the outcome reset in full (keeping runs_transient
    // to the end), and the tier of today repeated once from the original data, with S1 available and no runs.
    if (!runs.discarded) {
        runs.discarded = true;
        runs.discard_reason = escaped ? "exception" : (outcome != nullptr && outcome->reason[0] != '\0' ? outcome->reason
                                                                                                        : "declined");
        runs.discarded_iterations = runs.last_k;
        // the attempt's own decline did not get to it
        record_runs(runs, 0, false, runs.discard_reason, optimisation::NoAlternative);
    }
    runs.release();
    runs_attempt.replace(runs.discard_reason, optimisation::Refit);
    if (outcome != nullptr) {
        start_again(*outcome);
        outcome->runs_transient = true;
    }
    if (reduced_pcg_trace_level() > 0) {
        try {
            std::cerr << "xhdfe reduced_pcg event=" << (runs.interval2 ? "interval2_retry" : "runs_retry")
                      << " reason=" << runs.discard_reason
                      << " discarded_iterations=" << runs.discarded_iterations << " compressed_products="
                      << (runs.interval2 ? runs.intervals.compressed_products : runs.compressed_products) << '\n';
        } catch (...) {
        }
    }
    try {
        auto repeated = absorb_reduced_pcg_attempts(y, X, fes, weights, options, accept_trigger, outcome, allow_joint, nullptr,
                                                    false, allow_compact);
        if (outcome != nullptr) outcome->runs_transient = true;
        return repeated;
    } catch (...) {
        if (outcome != nullptr) outcome->runs_transient = true;
        throw;
    }
}

static bool automatic_ssor_allowed(const HdfeOptions& options, std::size_t effects,
                                    double accept_trigger, bool allow_joint, bool allow_runs, bool keeps_effects) {
    // The regressor admits the ordinary tier only after checking the effective
    // sample and its weights, slopes and instruments. allow_runs keeps every
    // configured cache/profile and the savefe projection out of this selector.
    // Weights, more effects and the saved effects of the tier alone (keeps_effects)
    // enter since 24dec2026.
    if (automatic_ssor_request() != AutomaticSsorRequest::DefaultAlternatives ||
        !allow_joint || !allow_runs || effects < 3 || (options.retain_fixed_effects && !keeps_effects) ||
        options.reduced_pcg_ssor || options.tolerance_mode != ToleranceMode::ReghdfeComparable ||
        accept_trigger != 1.0e-11 || effective_gpu_backend() != GpuBackend::Cpu ||
        !reduced_pcg_joint_applies(options, accept_trigger) || reduced_pcg_split_effective(options) ||
        !reduced_pcg_runs_effective(options) || forced_decline_stage() != 0 ||
        options.max_iter < 3000 || joint_test_hooks().any ||
        std::getenv("XHDFE_TEST_REDUCED_PCG_RUNS_FAIL") != nullptr)
        return false;
#ifdef XHDFE_TIER_PRECODE
    if (precode_tier != nullptr) return false;  // the existing reader owns the input codes
#endif
    // Only the built-in alternatives may be superseded, even when an explicit
    // setting asks for the same value as its default.
    for (const char* name : {"XHDFE_REDUCED_PCG", "XHDFE_REDUCED_PCG_JOINT", "XHDFE_REDUCED_PCG_SPLIT",
                             "XHDFE_REDUCED_PCG_RUNS", "XHDFE_REDUCED_PCG_COMPANION", "XHDFE_REDUCED_PCG_CHAT_STOP"})
        if (runtime_value(name) != nullptr) return false;
    return true;
}

#if defined(_MSC_VER)
__declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
std::optional<AbsorptionResult> absorb_reduced_pcg(
    const Eigen::Ref<const Eigen::VectorXd>& y,
    const Eigen::Ref<const Eigen::MatrixXd>& X,
    const std::vector<Eigen::VectorXi>& fes,
    const HdfeOptions& options,
    double accept_trigger,
    ReducedPcgOutcome* outcome,
    bool allow_joint,
    bool allow_runs,
    const Eigen::VectorXd* weights) {
    if (!automatic_ssor_allowed(options, fes.size(), accept_trigger, allow_joint, allow_runs,
                                outcome != nullptr && outcome->keep_effects))
        return absorb_reduced_pcg_route(y, X, fes, weights, options, accept_trigger, outcome, allow_joint, allow_runs, nullptr);

    AutomaticSsorTrial automatic;
    const char* test = std::getenv("XHDFE_TEST_REDUCED_PCG_SSOR_AUTO");
    if (test && std::strcmp(test, "build") == 0) automatic.test_failure = 1;
    if (test && std::strcmp(test, "solve") == 0) automatic.test_failure = 2;
    if (test && std::strcmp(test, "certificate") == 0) automatic.test_failure = 3;
    const ReducedPcgOutcome input = outcome ? *outcome : ReducedPcgOutcome{};
    optimisation::ReplaceableAttempt trial;
    std::optional<AbsorptionResult> result;
    try {
        result = absorb_reduced_pcg_route(y, X, fes, weights, options, accept_trigger, outcome, allow_joint, allow_runs, &automatic);
    } catch (const std::exception&) {
        if (!automatic.selected) throw;
    }
    if (!result && automatic.selected) {
        trial.replace("ssor_auto", optimisation::FullOperator);
        if (outcome) *outcome = input;
#ifdef XHDFE_TIER_RAW_STATS
        if (input.raw_stats) input.raw_stats->start_attempt();
#endif
#ifdef XHDFE_TIER_FUSED_GRAM
        if (input.fused_gram) input.fused_gram->discard();
#endif
        if (reduced_pcg_trace_level() > 0) std::cerr << "xhdfe reduced_pcg event=ssor action=retry mode=auto\n";
        automatic.status = "auto_fallback";
        result = absorb_reduced_pcg_route(y, X, fes, weights, options, accept_trigger, outcome, allow_joint, allow_runs, nullptr);
    }
    if (outcome) outcome->ssor_status = automatic.status;
    return result;
}

}  // namespace detail
}  // namespace hdfe

#include "mixed_network_impl.hpp"
