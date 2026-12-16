// The reduced-system tier (on by default; XHDFE_REDUCED_PCG=0 turns it off):
// the adapter between the regressor and the self-contained kernel of
// reduced_schur_pcg.hpp. A translation unit of its own, so that the code
// generated for fe_absorption.cpp does not change with the tier.

#include "reduced_schur_pcg_entry.hpp"
#include "fit_optimisation_log.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>
#include <memory>
#include <new>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "hdfe/deterministic_parallel.hpp"
#include "hdfe/ieee_bits.hpp"
#include "hdfe/parallel_work_observer.hpp"
#include "reduced_schur_escalation.hpp"
#include "reduced_schur_pcg.hpp"
#include "reduced_schur_runs.hpp"
#include "sparse_rank.hpp"

namespace hdfe {
namespace detail {
namespace {

namespace rp = hdfe::reduced_pcg;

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
// (phase 1 of the Stata-path plan), and a sort of (id, row) pairs when it does
// not or XHDFE_SPARSE_RANK=0. Deterministic, and independent of the team.
// `presized`, when the caller sized it to n beforehand (on the team, beside the
// other effects' vectors: see the caller), becomes the code vector instead of
// a vector value-initialised here, in series.
CompactCodes compact_codes(const Eigen::VectorXi& raw, const rp::internal::Team& team, int blocks,
                           std::vector<int>* presized = nullptr) {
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
        team.run(parts, [&](int b) {
            const int i0 = static_cast<int>(rp::internal::part_begin(n, b, parts));
            const int i1 = static_cast<int>(rp::internal::part_begin(n, b + 1, parts));
            for (int i = i0; i < i1; ++i) {
                std::atomic<unsigned char>& flag = seen[static_cast<std::size_t>(src[i] - min_id)];
                if (flag.load(std::memory_order_relaxed) == 0) flag.store(1, std::memory_order_relaxed);
            }
        });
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
        team.run(parts, [&](int b) {
            const std::size_t g0 = static_cast<std::size_t>(rp::internal::part_begin(id_range, b, parts));
            const std::size_t g1 = static_cast<std::size_t>(rp::internal::part_begin(id_range, b + 1, parts));
            int rank = first_rank[static_cast<std::size_t>(b)];
            for (std::size_t g = g0; g < g1; ++g)
                remap[g] = seen[g].load(std::memory_order_relaxed) != 0 ? rank++ : -1;
        });
        const int next = first_rank[static_cast<std::size_t>(parts)];
        team.run(parts, [&](int b) {
            const int i0 = static_cast<int>(rp::internal::part_begin(n, b, parts));
            const int i1 = static_cast<int>(rp::internal::part_begin(n, b + 1, parts));
            for (int i = i0; i < i1; ++i)
                out.codes[static_cast<std::size_t>(i)] = remap[static_cast<std::size_t>(src[i] - min_id)];
        });
        out.levels = next;
        return out;
    }
    const auto sparse_t0 = std::chrono::steady_clock::now();
    if (sparse_rank::enabled()) {
        const auto run = [&team](int units, auto&& body) { team.run(units, body); };
        sparse_rank::Index index;
        if (sparse_rank::build_index(src, n, min_id, max_id, run, index)) {
            sparse_rank::map_ranks(src, n, index, out.codes.data(), run);
            out.levels = index.levels;
            index.clear();
            if (sparse_rank::verify_enabled()) {
                std::vector<int> ref(static_cast<std::size_t>(n));
                const int ref_levels = sorted_compact_codes(src, n, ref.data());
                sparse_rank::verify_check(ref_levels == out.levels, "tier_codes", "levels");
                sparse_rank::verify_check(ref == out.codes, "tier_codes", "codes");
                sparse_rank::verify_ok("tier_codes");
            }
            sparse_rank::profile_line("tier_codes", "bitmap", "index", n, min_id, max_id,
                                      out.levels, team.threads(), sparse_t0);
            return out;
        }
    }
    out.levels = sorted_compact_codes(src, n, out.codes.data());
    sparse_rank::profile_line("tier_codes", "serial", sparse_rank::serial_reason(), n, min_id,
                              max_id, out.levels, 1, sparse_t0);
    return out;
}

double since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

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
    bool retry = false;      // discarded whole: the tier runs once more without S1, from the original data
    bool transient = false;  // S1 met a failure a fresh fit might not meet (memory, exception): no cache entry
    const char* reason = nullptr;  // package G (G3): why it was discarded, for the optimisation log
};

// The attempt itself. Whatever it throws, the setup included, reaches the
// handlers of absorb_reduced_pcg below. Invariant: a value is returned if and
// only if the outcome says accepted (status 1).
std::optional<AbsorptionResult> attempt_reduced_pcg(
    const Eigen::Ref<const Eigen::VectorXd>& y,
    const Eigen::Ref<const Eigen::MatrixXd>& X,
    const std::vector<Eigen::VectorXi>& fes,
    const HdfeOptions& options,
    double accept_trigger,
    ReducedPcgOutcome* outcome,
    int& declined_iterations,
    bool joint,
    JointAttempt* joint_info,
    bool allow_split = true,
    rp::RunsState* runs = nullptr,
    bool allow_runs = false) {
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
    // S1: the joint factor of this attempt (only when `joint`); it lives as long as the attempt so
    // that the trace can read it after a decline.
    std::unique_ptr<rp::escalation::FactorEscalation> escalation;
    // Package D: the finer blocks this fit asks for (automatic or a factor from 1
    // to 8), and the repetition on the coarse blocks after a memory decline.
    const int fine_request = reduced_pcg_apply_fine_request(options);
    rp::CoarseRetry retry;
    std::size_t budget = 0;  // the admission budget, for the plan line
    // D10's target for this attempt (0: the rule before D10), one decade below
    // the trigger, when the switch is on and the trigger is the threshold in force.
    const double chat_stop = reduced_pcg_chat_stop_applies(options, accept_trigger) ? 0.1 * accept_trigger : 0.0;
    double compact_seconds = 0.0, certificate_seconds = 0.0;
    int eliminated = -1;
    bool runs_judged = false;  // package F: the static admission of the runs product has been decided
    std::vector<int> levels(static_cast<std::size_t>(k), 0);
    // The solver already reports the split and joint applications. Fold this
    // attempt at its final decision, including refusals before its certificate.
    const auto record_partitions = [&](bool accepted, const char* failure) noexcept {
        using namespace optimisation;
        if (!current) return;
        // What an accepted attempt used in place of a step that did not act: the full operator over the cells, unless
        // the short-effect split served the search products; its own row (Split) then says so.
        const Alternative cells = accepted && report.split_applies == 0 ? FullOperator : NoAlternative;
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
            if (report.hinted_applies > 0) {
                optimisation::start(Feature::Fine);
                if (!accepted) reject(Feature::Fine, failure);
                else if (report.apply_fine_used > 1) accept(Feature::Fine, report.apply_fine_used);
                else (*current)[Feature::Fine].effective = 1.0;
            }
        }
        if (report.split_reason != rp::kSplitOff) {
            const auto code = report.split_reason;
            const auto why = rp::split_reason_name(code);
            const bool admitted = code == rp::kSplitUsed || code == rp::kSplitUnused ||
                                  code == rp::kSplitGeometry || code == rp::kSplitAlloc;
            gate(Feature::Split, admitted, why);
            if (code == rp::kSplitUnused) state(Feature::Split, NotTriggered, "unused", cells);
            else if (admitted) {
                optimisation::start(Feature::Split);
                if (accepted && report.split_applies > 0) accept(Feature::Split, report.split_applies);
                else reject(Feature::Split, code == rp::kSplitUsed ? failure : why,
                            accepted ? FullOperator : NoAlternative);
            } else if (accepted) {
                state(Feature::Split, Ineligible, why, FullOperator);
            }
        }
        if (report.escalation.probes > 0) {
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
                const bool runs_applied = runs != nullptr && runs->applied;
                state(Feature::Joint, NotTriggered, report.escalation.probe_decision,
                      runs_applied ? NoAlternative : cells);
            }
        }
        // The regressor has written why when it kept the runs out (allow_runs).
        if (runs != nullptr && allow_runs) {
            if (runs_judged) record_runs(*runs, report.escalation.probes, accepted, failure, cells);
            else state(Feature::Runs, NotTriggered, "not_reached");
        }
        if (escalation) {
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
        const double iterate = report.split_seconds > 0.0
            ? std::max(0.0, report.iterate_seconds - report.split_seconds) : report.iterate_seconds;
        const std::pair<const char*, double> phase[] = {
            {"codes", compact_seconds},           {"geometry", report.geometry_seconds},
            {"rhs", report.rhs_seconds},          {"iterate", iterate},
            {"recover", report.recover_seconds},  {"residuals", report.residual_seconds},
            {"certificate", certificate_seconds}};
        for (const auto& entry : phase)
            lines << "xhdfe reduced_pcg event=phase name=" << entry.first << " seconds=" << entry.second << '\n';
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
                  << " first_tau_pass=" << col.first_tau_pass << " reason=" << rp::stop_name(col.stop)
                  << " tau=" << col.tau << " chat=" << col.chat << " s_rel=" << col.s_rel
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
                  << " values_bytes=" << escalation->values_bytes() << " values_room=" << escalation->values_room();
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
        if (runs != nullptr && runs->applied) {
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
                (escalation && escalation->status() == rp::escalation::Status::Built));
    };
    // Package F (hypothesis 1; round 17, finding 1): an attempt that applied the runs product and does not end
    // accepted is discarded whole. The discard is marked without allocating; the optimisation log records the decline
    // as for any attempt (record_partitions), the structure is released, and the trace keeps what the attempt did,
    // with no final line. absorb_reduced_pcg then withdraws the attempt's acceptances (its inner Phase) and repeats
    // the tier of today once, from the original data. The iterations stay in the record (round 17, finding 2).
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
                lines << "xhdfe reduced_pcg event=runs " << rp::runs_trace_fields(*runs) << " rel=" << rel << '\n';
                std::cerr << lines.str();
                lines.str("");
            } catch (...) {
            }
        }
        return std::nullopt;
    };
    // The runs' line: where they were applied, or where the fit asked for them; any other fit keeps its trace.
    auto runs_line = [&]() {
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
    // The outcome is recorded first, without allocating; the trace after it.
    auto decline = [&](const char* reason, double rel) -> std::optional<AbsorptionResult> {
        if (runs != nullptr && runs->applied) return discard_runs(reason, rel);
        record_partitions(false, reason);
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
        for (int b = 0; b < k; ++b) {
            compact[static_cast<std::size_t>(b)] =
                compact_codes(fes[static_cast<std::size_t>(b)], team, blocks, &presized[static_cast<std::size_t>(b)]);
            levels[static_cast<std::size_t>(b)] = compact[static_cast<std::size_t>(b)].levels;
            code_ptrs[static_cast<std::size_t>(b)] = compact[static_cast<std::size_t>(b)].codes.data();
        }
        compact_seconds = since(t0);
        eliminated = 0;
        for (int b = 1; b < k; ++b)
            if (levels[static_cast<std::size_t>(b)] > levels[static_cast<std::size_t>(eliminated)]) eliminated = b;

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

        rp::Problem problem;
        problem.n = n;
        problem.k = k;
        problem.codes = code_ptrs.data();
        problem.levels = levels.data();
        problem.eliminated = eliminated;
        problem.cols = cols;
        problem.columns = columns.data();
        problem.residuals = residuals.data();

        HdfeOptions mlsmr_view = options;
        mlsmr_view.absorption_method = AbsorptionMethod::Mlsmr;
        rp::Config config;
        config.threads = threads;
        config.blocks = blocks;
        config.atol = mlsmr_parity_tolerance(mlsmr_view);
        config.btol = config.atol;
        config.trigger = accept_trigger;
        config.companion = companion_enabled();
        config.chat_stop = chat_stop;
        config.prefetch_cells = prefetch_cells_switch(config.prefetch_cells);
        config.apply_fine = fine_request;  // rp::kApplyFineAuto for the automatic request
        config.max_iter = std::max(1, std::min(1500, options.max_iter));
        // The columns and the identifiers of the fit (rp::admission_budget).
        config.memory_budget = rp::admission_budget(n, cols, k);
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
                escalation.reset(new rp::escalation::FactorEscalation(rp::escalation::product_constants()));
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
            config.escalation = escalation.get();
            config.escalation_tol = effective_tolerance(options);
            config.test_joint_force = test.force;
            config.test_joint_fail = test.fail_at;
            config.test_joint_memory_after_build = test.memory_after_build;
            config.test_joint_count_fail = test.count_fail;
        }
        config.split_short = allow_split && k == 3 && (!joint_requested || joint) &&
                             !options.retain_fixed_effects && reduced_pcg_split_effective(options);
        if (optimisation::current) {
            using namespace optimisation;
            const auto& split = (*current)[Feature::Split];
            if (split.request == 0.0) off(Feature::Split);
            else if (!config.split_short) {
                gate(Feature::Split, false, !allow_split ? "joint_restart" :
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
        // S1 (round 02, Astra): no repetition on the coarse blocks once the joint factor existed; the memory decline
        // then discards the attempt and the tier runs once more without S1, from the original data. Package F (round
        // 17, finding 3): nor once the runs product was applied, a veto read before anything else.
        auto allow_coarse = [&](const rp::Report& first) {
            if (runs != nullptr && runs->applied) return false;
            if (!escalation) return true;
            earlier_transient = earlier_transient || s1_transient_of(first);
            return !(first.escalation.built || escalation->status() == rp::escalation::Status::Built);
        };
        report = rp::solve_with_coarse_retry(problem, config, retry, [&]() {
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
            if (runs != nullptr) runs->release();
            // S1: the repetition on the coarse blocks (only when no factor existed) starts with an engine of its own
            // (solve_with_coarse_retry copies the config after this call). Round 03 (Astra): published first; if the
            // engine cannot be created the repetition runs without S1 and the fit writes no cache entry.
            if (escalation) {
                try {
                    if (joint_test_hooks().second_engine_fail) throw std::bad_alloc();  // tests only
                    escalation.reset(new rp::escalation::FactorEscalation(rp::escalation::product_constants()));
                    escalation->set_team(threads, hooks);
                    config.escalation = escalation.get();
                } catch (const std::bad_alloc&) {
                    escalation.reset();
                    config.escalation = nullptr;
                    config.split_short = false;
                    engine_creation_failed = true;
                }
            }
        }, allow_coarse);
        solve_returned = true;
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
        if (stage == 3) return decline("forced", -1.0);

        result.iterations = report.iterations;
        result.converged = true;
        result.fe_levels = levels;  // distinct ids per effect, in the input order (feeds the DoF)
        HdfeOptions certificate_options = options;
        certificate_options.parallel_observer = &observer;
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
            certify_tier_absorption(y, X, fes, certificate_options, result, tier_codes);
        } else {
            certify_absorption_result(y, X, fes, nullptr, certificate_options, {}, result);
        }
        certificate_seconds = since(t0);
        const double rel = result.abs_residual_rel;
        if (stage == 4) return decline("forced", rel);
        const bool certified = result.converged && result.precision_certified &&
                               hdfe::detail::ieee_finite(rel);
        if (!certified) return decline("certificate", rel);
        if (!(rel <= accept_trigger)) return decline("trigger", rel);
        // Package F, tests only (XHDFE_TEST_REDUCED_PCG_RUNS_FAIL=certificate|trigger): the refusals after compressed
        // products.
        if (runs != nullptr && runs->applied && runs->fail == rp::RunsFail::Certificate) return decline("certificate", rel);
        if (runs != nullptr && runs->applied && runs->fail == rp::RunsFail::Trigger) return decline("trigger", rel);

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
                certify_absorption_result(original, empty, fes, nullptr, certificate_options, {}, single);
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
        // Nothing below can throw: the publication and the accepted outcome
        // come last, so that a failure above is a decline with nothing published.
        accepted_team = std::max(accepted_team, decided_team);
        accepted_workers = std::max(accepted_workers, decided_workers);
        if (outcome != nullptr) {
            outcome->status = 1;
            outcome->reason = "none";
            outcome->iterations = report.iterations;
            if (joint_requested) outcome->joint_transient = s1_transient();
        }
        record_partitions(true, "none");
        return result;
    } catch (const std::bad_alloc&) {
        restore_admitted_report();  // package F (round 19, finding 2)
        return decline("memory", -1.0);
    } catch (const std::exception&) {
        restore_admitted_report();
        return decline("exception", -1.0);
    }
}

// The tier's attempts of today: S1 where it applies, and its one repetition without S1. Package F: `runs`, when
// given, is passed to the attempt that may take the runs product (with the static admission's inputs); with it null
// this is the code of today.
std::optional<AbsorptionResult> absorb_reduced_pcg_attempts(
    const Eigen::Ref<const Eigen::VectorXd>& y,
    const Eigen::Ref<const Eigen::MatrixXd>& X,
    const std::vector<Eigen::VectorXi>& fes,
    const HdfeOptions& options,
    double accept_trigger,
    ReducedPcgOutcome* outcome,
    bool allow_joint,
    rp::RunsState* runs,
    bool allow_runs) {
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
        if (!joint)
            return attempt_reduced_pcg(y, X, fes, options, accept_trigger, outcome, declined_iterations, false, nullptr,
                                       true, runs, allow_runs);
        JointAttempt info;
        std::optional<AbsorptionResult> result;
        // Package G (G3): what the joint attempt accepts in the optimisation log (the sparse index of its codes,
        // for example) leaves it before the repetition without S1; an attempt that stands keeps it.
        optimisation::ReplaceableAttempt joint_attempt;
        try {
            result = attempt_reduced_pcg(y, X, fes, options, accept_trigger, outcome, declined_iterations, true, &info,
                                         true, runs, allow_runs);
        } catch (...) {
            if (!info.retry) throw;  // the handlers below, as without S1
            info.transient = true;   // the discard was asked for: the repetition still runs
        }
        if (!info.retry) return result;
        joint_attempt.replace(info.reason != nullptr ? info.reason : "exception", optimisation::FullOperator);
        // Round 03 (Astra): a transient fallback of the discarded attempt's partition (the finer blocks not
        // reserved, or the repetition on the coarse blocks) keeps the fit out of the cache as well.
        const bool fine_transient = outcome != nullptr && (outcome->fine_retry || outcome->fine_alloc_failed);
        if (outcome != nullptr) {
            *outcome = ReducedPcgOutcome{};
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
        auto fallback = attempt_reduced_pcg(y, X, fes, options, accept_trigger, outcome, declined_iterations,
                                            false, nullptr, /*allow_split=*/false);
        if (fallback && optimisation::current) {
            auto& log = *optimisation::current;
            log[optimisation::Feature::Joint].fallback = optimisation::FullOperator;
            // Package F: the runs, where the discarded attempt had not started them: the cells served the fit.
            if (runs != nullptr && allow_runs && log[optimisation::Feature::Runs].attempts == 0)
                log[optimisation::Feature::Runs].fallback = optimisation::FullOperator;
        }
        return fallback;
    } catch (const std::bad_alloc&) {
        return decline_last_resort(outcome, "memory", declined_iterations);
    } catch (const std::exception&) {
        return decline_last_resort(outcome, "exception", declined_iterations);
    }
}

}  // namespace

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
    bool allow_runs) {
    // Package F, hypothesis 1: switched off for the fit, or kept out by the regressor (which has written why in the
    // optimisation log): the attempts without the runs, exactly.
    if (!allow_runs || !reduced_pcg_runs_effective(options))
        return absorb_reduced_pcg_attempts(y, X, fes, options, accept_trigger, outcome, allow_joint, nullptr, false);
    // The record of the attempt is owned here, so that it outlives the attempt and any exception inside it. What the
    // attempt accepts in the optimisation log leaves it if the attempt is repeated without the runs (round 17,
    // finding 1; package G's class): the withdrawal of S1's attempt, inside, has run by then.
    rp::RunsState runs;
    optimisation::ReplaceableAttempt runs_attempt;
    std::optional<AbsorptionResult> result;
    bool escaped = false;
    try {
        result = absorb_reduced_pcg_attempts(y, X, fes, options, accept_trigger, outcome, allow_joint, &runs, allow_runs);
    } catch (...) {
        if (!runs.applied) throw;  // no compressed product: the handlers of today's callers
        escaped = true;
    }
    if (!runs.applied || result) return result;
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
        *outcome = ReducedPcgOutcome{};
        outcome->runs_transient = true;
    }
    if (reduced_pcg_trace_level() > 0) {
        try {
            std::cerr << "xhdfe reduced_pcg event=runs_retry reason=" << runs.discard_reason
                      << " discarded_iterations=" << runs.discarded_iterations << " compressed_products="
                      << runs.compressed_products << '\n';
        } catch (...) {
        }
    }
    try {
        auto repeated = absorb_reduced_pcg_attempts(y, X, fes, options, accept_trigger, outcome, allow_joint, nullptr,
                                                    false);
        if (outcome != nullptr) outcome->runs_transient = true;
        return repeated;
    } catch (...) {
        if (outcome != nullptr) outcome->runs_transient = true;
        throw;
    }
}

}  // namespace detail
}  // namespace hdfe

#include "mixed_network_impl.hpp"
