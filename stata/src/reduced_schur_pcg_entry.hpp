#ifndef HDFE_REDUCED_SCHUR_PCG_ENTRY_HPP
#define HDFE_REDUCED_SCHUR_PCG_ENTRY_HPP

// The reduced-system tier (on by default; XHDFE_REDUCED_PCG=0 turns it off).
// Included only by src/reduced_schur_pcg.cpp, which implements it, and by
// src/hdfe_regressor_v11.cpp, which calls it once per ordinary absorption.

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include "fe_absorption.hpp"
#include "hdfe/hdfe_regressor.hpp"

#ifdef XHDFE_TIER_FUSED_GRAM
#include "tier_gram.hpp"
#endif
#ifdef XHDFE_TIER_RAW_STATS
#include "tier_raw_stats.hpp"
#endif

namespace hdfe {
namespace detail {
#ifdef XHDFE_TIER_RAW_STATS
void certify_tier_raw_stats(const Eigen::Ref<const Eigen::VectorXd>& y,
                            const Eigen::Ref<const Eigen::MatrixXd>& X,
                            const std::vector<Eigen::VectorXi>& fes, const HdfeOptions& options,
                            AbsorptionResult& result, std::vector<TierFeCodes>& codes, TierRawStats& raw
#if HDFE_POST_ABSORB_ENABLED
                            , PostAbsorbCertificate* fused_certificate = nullptr
#endif
                            );
#endif

// The process switch: the tier is on unless XHDFE_REDUCED_PCG is exactly 0
// (read once per process).
bool reduced_pcg_enabled();

// The effective switch of one fit: on when the fit requests it
// (HdfeOptions::reduced_pcg == On), off when it requests Off, otherwise the
// process switch. Every decision the regressor takes for a particular fit
// (entry, cache tag, observation fold, diagnostics) reads this, never the
// process switch alone.
bool reduced_pcg_effective(const HdfeOptions& options);

// D10 (pre-registration Verifications/perf_stata_path_20261114/d10/): true when
// the process switch XHDFE_REDUCED_PCG_CHAT_STOP (read once; "0" turns it off)
// is on and the attempt's acceptance threshold in force is the trigger, that is
// when the certificate's limit for these options is not below accept_trigger.
// Then the attempt stops its columns on the confirmed chat at 0.1 accept_trigger
// instead of tau, and the fit's absorption-cache key carries D10's tag; otherwise
// both are as before D10, bit for bit.
bool reduced_pcg_chat_stop_applies(const HdfeOptions& options, double accept_trigger);

// S1 (perf/joint-factor-20261130): the built-in value of the joint factor's switch (on), the process
// value (the environment variable XHDFE_REDUCED_PCG_JOINT, read once: exactly "0" off, exactly "1" on,
// anything else or nothing the built-in value), and the fit's effective switch: its own request
// (HdfeOptions::reduced_pcg_joint, On or Off), else the process value.
constexpr bool kReducedPcgJointBuiltIn = true;
bool reduced_pcg_joint_enabled();
bool reduced_pcg_joint_effective(const HdfeOptions& options);

// S1: true when the fit's effective switch is on, D10 applies to these options and trigger, and the
// fit's effective tolerance is finite and positive. Then the CPU attempt may continue with the joint
// factor of the reduced system (except the E1 projection of a fit with saved effects), and the fit's
// absorption-cache key carries S1's tag; with the switch off both are as before S1, bit for bit.
bool reduced_pcg_joint_applies(const HdfeOptions& options, double accept_trigger);

// Where the CUDA tier may go on with the CPU's joint factor; cols counts the outcome. Chosen for the fit, it waits for a
// stall: the first attempt keeps the diagonal, whose iterations cost little on the device, and only if it stalls does the
// tier start again, with the factor or not at all. A factor that the probe asks for and the engine then refuses costs
// such a fit too much (29dec2026: 0.4 s became 0.9 where the diagonal took 67 iterations).
constexpr bool reduced_pcg_joint_cuda_form(std::size_t effects, long long cols) noexcept {
    return effects >= 2 && effects <= 4 && cols >= 2;
}
// A setting that asks for it has the probe in the only attempt, as on the CPU; not with three effects and four to six
// regressors, the forms of the device controller.
constexpr bool reduced_pcg_joint_cuda_on_request(std::size_t effects, long long cols) noexcept {
    return reduced_pcg_joint_cuda_form(effects, cols) && !(effects == 3 && cols >= 5 && cols <= 7);
}

// True unless XHDFE_REDUCED_PCG_JOINT_NULL=0: the joint factor's verdict is read without the exact null directions of
// the reduced system when only they refuse a column. The cache key follows it (a fit with the switch off keeps the
// key, and the bits, it had before 23dec2026).
bool reduced_pcg_joint_null_enabled();

// True unless a Stata fit or session turns the grouped right-hand sides off (optsettings(reduced_pcg_rhs_groups(off)));
// `requested`: it set them. The CPU and CUDA tiers read it, where the build offers the pass.
bool reduced_pcg_rhs_groups_enabled(bool& requested);

// True where the build offers the operator's loops for a number of effects known at compile time and
// XHDFE_REDUCED_PCG_FIXED_LOOPS is not 0. They change the last bits of a transform, so the cache key follows them.
bool reduced_pcg_fixed_loops_enabled();

// True unless XHDFE_REDUCED_PCG_JOINT_BLOCKS=0: the CPU tier's joint factor assembles the columns of its short effects,
// and factors its dense nodes, by blocks (reduced_schur_short.hpp, reduced_schur_border.hpp). The factor is the same to
// rounding, so the last bits of a transform change and the cache key follows it.
bool reduced_pcg_joint_blocks_enabled();

// True unless XHDFE_REDUCED_PCG_NARROW=0: a fit of few columns has the memory of a full group in the CPU tier, and its
// joint factor the price of a group of four. Another preconditioner may serve it, so the cache key follows it.
bool reduced_pcg_narrow_enabled();

// True unless XHDFE_REDUCED_PCG_WEIGHTS=0: the CPU tier serves weighted fits (reduced_schur_weighted.hpp). The cache
// key follows it.
bool reduced_pcg_weights_enabled();

// S1: 0, or the one more word the cache key carries while an S1 test hook
// (XHDFE_TEST_REDUCED_PCG_JOINT) is active; read only where S1 applies.
std::uint64_t reduced_pcg_joint_hook_word();

// The built-in values (package D, 23nov2026), one place each, read by the code
// and by the tests: the finer blocks of the CPU tier's segment pass for a fit
// with no request and no process value (kReducedPcgApplyFineAuto or a factor
// from 1 to 8; 1 = the blocks of 2.34.2), and the CUDA variant of the tier for
// a fit with no request and no process value (false = off, as in 2.34.2).
// Changing one is a one-line edit here plus the documentation (xhdfe.sthlp, the
// Python and R documentation). The third built-in value, the first touch of the
// pages the Stata plugin reads, is kParallelReadPretouchBuiltIn in
// stata/src/xhdfe_plugin.cpp.
// 2.37.0 (30nov2026, owner's decision: the defaults are the fastest validated combination): the automatic rule of
// the finer blocks and the CUDA variant of the tier are on by default (before: 1 and off).
constexpr int kReducedPcgApplyFineBuiltIn = kReducedPcgApplyFineAuto;
constexpr bool kReducedPcgCudaBuiltIn = true;

// Package D (23nov2026): the finer blocks of one fit. The request in force is
// the fit's own (HdfeOptions::reduced_pcg_apply_fine) when it has one, else the
// process value: XHDFE_REDUCED_PCG_APPLY_FINE when it is auto or an integer from
// 0 to 8 (0 read as 1), else kReducedPcgApplyFineBuiltIn (read once per
// process). It is kReducedPcgApplyFineAuto or a factor from 1 to 8. Its source:
// 1 the fit's request, 2 the environment variable, 3 the built-in value.
int reduced_pcg_apply_fine_request(const HdfeOptions& options);
int reduced_pcg_apply_fine_source(const HdfeOptions& options);
// The request in force where it can take effect in this build and process: 1
// when it is 1, when XHDFE_REDUCED_PCG_PREFETCH=0 keeps the loop, or in a build
// without the kernel (non-GCC); otherwise the request (automatic or a factor
// from 2 to 8). The fit's absorption-cache key carries it, with the base blocks
// of the partition, on every CPU fit the tier can take by its options (package
// D, 3.1, with rounds 09 and 11: reduced_pcg_partition_keyed() in
// hdfe_regressor_v11.cpp), the automatic request distinct from every factor.
int reduced_pcg_apply_fine_effective(const HdfeOptions& options);
// Package D, 3.1: the signature of the automatic rule (its version, its
// starting factor and its threshold of cells per finer block), which the
// absorption-cache key carries for the automatic request, so that a change of
// the rule invalidates the entries written under the former one.
std::uint64_t reduced_pcg_apply_fine_auto_rule();

// What one attempt did, for the fit's read-only diagnostics: status 1 when
// it published the fit (then, and only then, the adapter returns a value), 2
// when it declined; the reason ("none" when accepted), a static string so that
// recording it never allocates; the iterations the attempt spent.
struct ReducedPcgOutcome {
#ifdef XHDFE_TIER_RAW_STATS
    TierRawStats* raw_stats = nullptr;
#endif
#ifdef XHDFE_TIER_FUSED_GRAM
    TierGram* fused_gram = nullptr;
#endif
    bool keep_effects = false;  // input: an accepted result also has fe_group_ids and the effects of each column (fe_alpha_*)
    bool device_products = false;  // input: a weighted fit on the card (2 to 5 effects); its products S x, one at least, are there
    int status = 0;
    const char* reason = "";
    int iterations = 0;
    // Package D (23nov2026), the finer blocks of the attempt that ran its
    // solver (all zero or false when none did): the factor it chose (1 = the
    // coarse blocks) and their number, the applications of the operator that
    // went through the kernel of the segment pass, whether the reservation of
    // the finer blocks failed so that the coarse ones ran, and whether the
    // attempt was repeated on the coarse blocks after a memory decline (then
    // the factor, blocks and iterations of the discarded first attempt).
    int fine_used = 0;
    int fine_parts = 0;
    long long hinted_applies = 0;
    bool fine_alloc_failed = false;
    bool fine_retry = false;
    int fine_retry_factor = 0;
    int fine_retry_parts = 0;
    int fine_retry_iterations = 0;
    long long ssor_products = 0;
    const char* ssor_status = "ineligible";
    // S1 (round 02, Astra): the joint factor met a failure a fresh fit might not meet (an allocation, an
    // exception); the result is the tier's without S1 and the fit writes no absorption-cache entry.
    bool joint_transient = false;
    bool split_transient = false;  // memory refusal or failed reservation; suppresses the cache write
    bool joint_cuda_requested = false;  // input: the Stata fit admitted this route
    bool joint_cuda_automatic = false;  // input: chosen for the fit, with no setting
    bool joint_cuda_on_stall = false;   // input: chosen for the fit, but only if the attempt without it stalls
    int joint_cuda_stalled = -1;        // input of the attempt that follows such a stall: the column that stalled
    int declined_column = -1;           // the column of a declined CUDA attempt, where one is known
    std::string stalled_line;           // trace only: the final line of the attempt that stalled, kept while the second runs
    int joint_cuda_discarded = 0;        // begun search steps of a declined hybrid attempt that a setting asked for
    int joint_cuda_applications = 0;     // factor applications in the certified CUDA transform
    // Package F, hypothesis 1 (HdfeOptions::reduced_pcg_runs): an attempt that applied the runs product was discarded
    // and repeated on the cells; the fit writes no absorption-cache entry.
    bool runs_transient = false;
};

// Explicit per-fit options override the default, which reads the process
// environment once and is off unless XHDFE_REDUCED_PCG_SPLIT is exactly "1".
bool reduced_pcg_split_effective(const HdfeOptions& options) noexcept;

// The device controller of the CUDA tier (HdfeOptions::reduced_pcg_device), in the builds that have it: the built-in
// value, that of a fit with no request and no setting. It acts only where the controller's scope holds.
constexpr bool kReducedPcgDeviceBuiltIn = true;

// Package F, hypothesis 1: the runs product of the CPU tier. The built-in value
// (on) is that of a fit with no request of its own, in every interface, and the
// next line is its only switch. Off (HdfeOptions::reduced_pcg_runs) gives the
// order of the sums without the runs, bit for bit. No environment variable is read.
constexpr bool kReducedPcgRunsBuiltIn = true;
bool reduced_pcg_runs_effective(const HdfeOptions& options) noexcept;

// XHDFE_REDUCED_PCG_TRACE (stderr): 1 prints plan, phase, column and final
// lines at constant cost; 2 adds the verified rel of each column. Read once,
// and only while the tier is on.
int reduced_pcg_trace_level();

// While the tier and its trace are on, every public fit prints exactly one
// "xhdfe reduced_pcg event=final" line: the tier's own, or
// "status=ineligible reason=not_reached" when the fit never reached it.
// Nested fits (zero weights, group()) share the line of the outer fit. The
// regressor passes the fit's effective switch; the default constructor uses
// the process switch. complete() marks a fit that ends with estimates; it only
// matters for a line ReducedPcgFinalKeep::publish deferred to the end of the fit.
class ReducedPcgFitScope {
public:
    ReducedPcgFitScope();
    explicit ReducedPcgFitScope(bool enabled);
    ~ReducedPcgFitScope();
    ReducedPcgFitScope(const ReducedPcgFitScope&) = delete;
    ReducedPcgFitScope& operator=(const ReducedPcgFitScope&) = delete;
    void complete() noexcept { completed_ = true; }

private:
    bool counted_ = false;
    bool completed_ = false;
};

// The final line of the current public fit (fields after "event=final"),
// unless that fit printed one already. Called only for a fit whose effective
// switch is on (by the tier, or by the regressor under that switch).
void reduced_pcg_final_line(const std::string& fields);

// Point 13 (17nov2026): correction E1 recomputes the projection of a fit with
// saved effects (hdfe_regressor_v11.cpp, publish_savefe_projection). While an
// armed keep is alive, the first final line of the fit (the projection's
// attempt) is kept instead of printed, and the destructor drops it. publish()
// makes it the fit's final line, printed when the outermost fit ends: the kept
// line if that fit ended with estimates (ReducedPcgFitScope::complete), else
// `fallback`, the line printed before the correction. A keep is armed only
// with the trace on and the fit's final line still to print; it allocates
// nothing otherwise, and nothing in it is read by any computation.
class ReducedPcgFinalKeep {
public:
    explicit ReducedPcgFinalKeep(bool armed);
    ~ReducedPcgFinalKeep();
    ReducedPcgFinalKeep(const ReducedPcgFinalKeep&) = delete;
    ReducedPcgFinalKeep& operator=(const ReducedPcgFinalKeep&) = delete;
    // True when a line was kept and is now the fit's final line; false when
    // nothing was kept (the caller then prints its own line).
    bool publish(const char* fallback) noexcept;
    // Package D (D4, 14dec2026): prints the kept line now, as if it had never been
    // kept, and disarms the keep (the regressor holds the final line of an accepted
    // CUDA attempt until a normal-equation restart can no longer replace it). Does
    // nothing when nothing was kept.
    void release() noexcept;

private:
    bool active_ = false;
};
// 23dec2026: the fit runs again without the projection whose line publish()
// deferred (FullScopeRetreat, hdfe_regressor_v11.cpp); the final line is again
// the one still to print. Does nothing when no line was deferred.
void reduced_pcg_restart_final_line() noexcept;

// The attempt reports to a private observer, so that a declined one leaves
// the fit's diagnostics untouched. An accepted attempt's team and active
// workers are folded into threads_used and the active-worker count when the
// fit ends its parallel observation; the start of an observation forgets them.
void reduced_pcg_forget_observation();
void reduced_pcg_fold_observation(int& team, int& workers);
#ifdef HDFE_USE_CUDA
// Private observation publication for the opt-in CUDA tier; no CPU solver change.
void reduced_pcg_record_cuda_observation(int team, int workers) noexcept;
bool reduced_pcg_cuda_enabled() noexcept;
// The CUDA variant's request of one fit: on when the fit requests it
// (HdfeOptions::reduced_pcg_cuda == On), off when it requests Off, otherwise
// the process switch above (XHDFE_REDUCED_PCG_CUDA exactly 1 on, exactly 0 off,
// otherwise kReducedPcgCudaBuiltIn; read once per process). Only the
// regressor's entry to the tier reads it, for a
// reghdfe-comparable fit that requests CUDA; the tier's effective switch
// (reduced_pcg_effective) must be on as well.
inline bool reduced_pcg_cuda_effective(const HdfeOptions& options) noexcept {
    switch (options.reduced_pcg_cuda) {
        case ReducedPcgRequest::On:
            return true;
        case ReducedPcgRequest::Off:
            return false;
        case ReducedPcgRequest::Default:
        default:
            return reduced_pcg_cuda_enabled();
    }
}
std::optional<AbsorptionResult> absorb_reduced_pcg_cuda(
    const Eigen::Ref<const Eigen::VectorXd>& y,
    const Eigen::Ref<const Eigen::MatrixXd>& X,
    const std::vector<Eigen::VectorXi>& fes,
    const HdfeOptions& options, double accept_trigger, ReducedPcgOutcome* outcome);
#endif

// Exact elimination of the effect with the most levels and Jacobi PCG on the
// Schur complement of the others, certified by certify_absorption_result.
// Returns the result when it is certified and its verified abs_residual_rel
// is at most accept_trigger; otherwise nothing, and the caller runs its own
// chain from the original data. No slopes, two or more effects (the CUDA
// variant: 2 to 5, unit weights). `weights`, when given, are positive; the
// accepted fit is then the weighted projection, without the runs, the split,
// the SSOR and the periodic products, which need unit weights.
// The outcome, when given, receives the status, reason and iterations.
// allow_joint false keeps the attempt out of S1 whatever the switch (the
// regressor passes false for the E1 projection of a fit with saved effects).
// allow_runs (package F, hypothesis 1) is true only when the fit has no
// absorption cache, structure cache or mobility profile in effect and is not
// that projection; the runs product still needs the fit's effective switch
// (reduced_pcg_runs_effective) and its own admission.
std::optional<AbsorptionResult> absorb_reduced_pcg(
    const Eigen::Ref<const Eigen::VectorXd>& y,
    const Eigen::Ref<const Eigen::MatrixXd>& X,
    const std::vector<Eigen::VectorXi>& fes,
    const HdfeOptions& options,
    double accept_trigger,
    ReducedPcgOutcome* outcome = nullptr,
    bool allow_joint = true,
    bool allow_runs = false,
    const Eigen::VectorXd* weights = nullptr);

}  // namespace detail
}  // namespace hdfe

#endif  // HDFE_REDUCED_SCHUR_PCG_ENTRY_HPP
