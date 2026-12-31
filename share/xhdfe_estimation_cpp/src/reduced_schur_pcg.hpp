#ifndef HDFE_REDUCED_SCHUR_PCG_HPP
#define HDFE_REDUCED_SCHUR_PCG_HPP

// R1 (on by default since the 2.32 candidate, XHDFE_REDUCED_PCG=0 turns it off;
// design and audit in Verifications/perf_reduced_system_20261113/r1/).
//
// Exact elimination of one fixed effect (e) and Jacobi-preconditioned
// conjugate gradients on the Schur complement of the remaining effects:
//     S x = g,  S = D2'(I - P1)D2,  g = D2'(I - P1)v,
// where P1 replaces each value by the mean of its level of e. The columns of
// a group are independent recurrences that share each traversal of the
// geometry. The observations are read only to form g (with the norms the
// stopping rule needs) and, at the end, to form the residuals
// v - D1 a1 - D2 x with a1 = mean over each level of e of (v - D2 x).
//
// Self-contained on purpose (plain pointers and sizes, the standard library
// and OpenMP), unit weights only. Every floating-point reduction runs over a
// partition fixed by the data and by Config::blocks, never by the team, and
// adds its partials in partition order: the bits do not depend on the number
// of threads. Non-finite values are detected on the IEEE bits, because the
// core is compiled with -ffast-math.

#include <algorithm>
#include <atomic>
#include <stdexcept>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <new>
#include <type_traits>
#include <utility>
#include <vector>

#ifdef XHDFE_TIER_FUSED_GRAM
#include "tier_gram.hpp"
#endif

#if defined(_OPENMP)
#include <omp.h>
#endif

// Buffer's 64-byte blocks (17nov2026): the aligned operator new of C++17 is not
// available to the macOS Intel slice at its deployment target (10.12), so Apple
// targets take them from posix_memalign and give them back with std::free. A test
// build can force that branch elsewhere with XHDFE_REDUCED_PCG_POSIX_MEMALIGN.
#if defined(__APPLE__) || defined(XHDFE_REDUCED_PCG_POSIX_MEMALIGN)
#define RPCG_BUFFER_POSIX_MEMALIGN 1
#include <cstdlib>
#endif

// Arithmetic as written inside the row-level kernels, whatever the flags of
// the build (the core uses -ffast-math): (v - hi) - (small + s) must not be
// reassociated into v - (hi + small + s), which would bring back eps |mean|
// per row on a column dominated by a constant. Same attributes as
// XHDFE_EXACT_FP (include/hdfe/deterministic_parallel.hpp), restated so that
// this header stays self-contained.
#if defined(__clang__)
#define RPCG_EXACT_FP
#define RPCG_EXACT_FP_BODY _Pragma("float_control(precise, on)") _Pragma("clang fp contract(off)")
#elif defined(__GNUC__)
#define RPCG_EXACT_FP                                                      \
    __attribute__((optimize("fp-contract=off", "no-associative-math",      \
                            "no-reciprocal-math", "signed-zeros",          \
                            "no-unsafe-math-optimizations")))
#define RPCG_EXACT_FP_BODY
#else
#define RPCG_EXACT_FP
#define RPCG_EXACT_FP_BODY
#endif

// The kernel of the operator's segment pass for large effects
// (internal::hinted_segment_part) needs the vector types of GCC, and is offered
// only where its sums are known to be the loop's. With Clang they are not: the
// loop's sums over four remaining effects come out reassociated under the
// build's fast-math flags and the kernel's do not (Clang 20, 21nov2026), so
// Clang builds keep the loop for every shape.
#if defined(__GNUC__) && !defined(__clang__)
#define RPCG_HINTED_SEGMENT_KERNEL 1
#else
#define RPCG_HINTED_SEGMENT_KERNEL 0
#endif

#if RPCG_HINTED_SEGMENT_KERNEL && defined(__linux__) && defined(__x86_64__) && defined(_OPENMP) && \
    !defined(__INTEL_COMPILER) && !defined(__INTEL_LLVM_COMPILER) && !defined(__NVCOMPILER) && \
    !defined(__PGI) && !defined(__CUDACC__)
#define RPCG_RHS_GROUPS 1
#include <cstdio>
#else
#define RPCG_RHS_GROUPS 0
#endif

// The unweighted small diagonal contracts its update on this Stata build.
// The adapter additionally checks the resolved CPU mode ("native").
#if RPCG_RHS_GROUPS && defined(XHDFE_STATA_BUILD_CPU) && defined(HDFE_USE_OPENMP) && \
    __GNUC__ == 11 && __GNUC_MINOR__ == 5 && __GNUC_PATCHLEVEL__ == 0 && defined(__FMA__) && \
    defined(__OPTIMIZE__) && defined(NDEBUG) && __FINITE_MATH_ONLY__ == 0 && !defined(XHDFE_FP_CONTRACT_OFF)
#define RPCG_FULL_DIAGONAL 1
#else
#define RPCG_FULL_DIAGONAL 0
#endif

// Config::fixed_loops: loops of the operator with the number of effects known at compile time. Plain C++; offered
// only where it has been measured (Apple clang on arm64, 23dec2026).
#if defined(__APPLE__) && defined(__aarch64__) && !RPCG_HINTED_SEGMENT_KERNEL
#define RPCG_FIXED_LOOPS 1
#include <arm_neon.h>
#else
#define RPCG_FIXED_LOOPS 0
#endif

#if defined(_WIN64) && defined(_OPENMP) && defined(__x86_64__) && RPCG_HINTED_SEGMENT_KERNEL
#define RPCG_SHORT_INTERVALS 1
#else
#define RPCG_SHORT_INTERVALS 0
#endif

// Private CPU experiment. Keep the same definition in all reduced-tier units.
#if defined(XHDFE_LINUX_CYCLIC_STUDY) && RPCG_FULL_DIAGONAL && defined(XHDFE_PERIODIC_PCG_SEARCH)
#define RPCG_LINUX_CYCLIC 1
#else
#define RPCG_LINUX_CYCLIC 0
#endif
#if RPCG_LINUX_CYCLIC || (defined(XHDFE_JOINT_BAND_ASSEMBLY) && defined(XHDFE_PERIODIC_PCG_SEARCH) && \
    defined(_WIN64) && defined(__x86_64__) && !defined(__clang__) && __GNUC__ == 13 && __GNUC_MINOR__ == 2)
#define RPCG_BAND_ASSEMBLY 1
#else
#define RPCG_BAND_ASSEMBLY 0
#endif

#if RPCG_LINUX_CYCLIC
#define RPCG_DIRECT_BAND 1
#elif defined(XHDFE_JOINT_DIRECT_BAND) && defined(XHDFE_JOINT_BAND_ASSEMBLY) && defined(XHDFE_PERIODIC_PCG_SEARCH) && \
    defined(_WIN64) && defined(__x86_64__) && !defined(__clang__) && __GNUC__ == 13 && __GNUC_MINOR__ == 2 && \
    RPCG_HINTED_SEGMENT_KERNEL
#define RPCG_DIRECT_BAND 1
#else
#define RPCG_DIRECT_BAND 0
#endif

#if RPCG_DIRECT_BAND && defined(XHDFE_JOINT_GROUNDED_BAND)
#define RPCG_GROUNDED_BAND 1
#else
#define RPCG_GROUNDED_BAND 0
#endif

#if RPCG_GROUNDED_BAND && defined(XHDFE_JOINT_KERNEL_RIDGE)
#define RPCG_KERNEL_RIDGE 1
#else
#define RPCG_KERNEL_RIDGE 0
#endif

#if RPCG_KERNEL_RIDGE && defined(XHDFE_JOINT_PERIODIC_VERIFICATION)
#define RPCG_PERIODIC_VERIFICATION 1
#else
#define RPCG_PERIODIC_VERIFICATION 0
#endif
#if defined(XHDFE_PERIODIC_PREP) && defined(XHDFE_SOLVE_CERT) && RPCG_PERIODIC_VERIFICATION
#define RPCG_PERIODIC_PREP 1
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#else
#define RPCG_PERIODIC_PREP 0
#endif

// Initially qualify the new reduced coordinate and factor kernels only on
// the established Windows OpenMP/GCC band-kernel build family.
#if RPCG_DIRECT_BAND && defined(_OPENMP) && !RPCG_LINUX_CYCLIC
#define RPCG_REDUCED_ORIGIN 1
#include <cstdio>
#else
#define RPCG_REDUCED_ORIGIN 0
#endif

namespace hdfe {
namespace reduced_pcg {

// Why a column stopped.
enum class Stop : int {
    None = 0,
    Zero,   // a zero column: no iteration
    Span,   // in the span of the eliminated effect: no iteration
    Test2,  // tau <= atol, confirmed on the replaced residual
    Test1,  // compatible system, confirmed on the replaced residual
    Chat,   // chat <= Config::chat_stop, confirmed on the replaced residual (D10)
};

// Why the whole attempt was declined (control returns to the caller's chain).
enum class Decline : int {
    None = 0,
    Input,
    Memory,
    Stall,
    Ceiling,
    Projected,
    NonFinite,
    Breakdown,
    Forced,
    // S1: the recurrence had continued with the joint factor and that continuation failed; the
    // CPU adapter repeats the attempt once without S1, so the fit gets the result of today.
    Joint,
    Ssor,
    Weights,  // a level weighs too much against its term of S for the operator's rounding (kWeightedSpread)
};

inline const char* stop_name(Stop stop) noexcept {
    switch (stop) {
        case Stop::Zero: return "zero";
        case Stop::Span: return "span";
        case Stop::Test2: return "test2";
        case Stop::Test1: return "test1";
        case Stop::Chat: return "chat";
        case Stop::None:
        default: return "none";
    }
}

inline const char* decline_name(Decline decline) noexcept {
    switch (decline) {
        case Decline::Input: return "input";
        case Decline::Memory: return "memory";
        case Decline::Stall: return "stall";
        case Decline::Ceiling: return "ceiling";
        case Decline::Projected: return "projected";
        case Decline::NonFinite: return "nonfinite";
        case Decline::Breakdown: return "breakdown";
        case Decline::Forced: return "forced";
        case Decline::Joint: return "joint";
        case Decline::Ssor: return "ssor";
        case Decline::Weights: return "weights";
        case Decline::None:
        default: return "none";
    }
}

// S1 (perf/joint-factor-20261130): the joint factor of the reduced system;
// declared below, implemented in reduced_schur_escalation.cpp (the engine of P2a).
class Escalation;
// Package F, hypothesis 1: the record of an attempt with the runs product (reduced_schur_runs.hpp).
struct RunsState;

// CPU interval product for one short remaining effect. The adapter owns this
// record so that a discarded attempt retains its diagnostic and can be retried.
struct IntervalReport {
    const char* scope = "not_reached";
    const char* reason = "not_reached";
    int intervals = 0;
    int complete = 0;
    std::size_t extra_bytes = 0;
    std::size_t peak_bytes = 0;
    double build_seconds = 0.0;
    long long compressed_products = 0;
    long long full_search_products = 0;
    long long rejected_products = 0;
    bool test_fail_alloc = false;
};

// Parallel-work observer, as three callbacks.
struct Hooks {
    void* context = nullptr;
    void (*begin)(void*, int) = nullptr;
    void (*observe)(void*) = nullptr;
    void (*end)(void*) = nullptr;
};

namespace internal {
struct Geometry;
class Team;
}  // namespace internal

// The products S x of a weighted fit on a device, for the recurrence of the CPU (25dec2026): set only by the CPU adapter,
// for a fit that asked for the card. prepare() receives the geometry of each solve, the budget of the attempt and the bytes
// that memory_bound() has already charged to it; apply() is false for rows of another stride, whose product the team then
// forms. Whatever either throws declines the attempt.
struct ProductDevice {
    virtual ~ProductDevice() = default;
    virtual void prepare(const internal::Geometry& g, const internal::Team& team, int lanes, std::size_t budget,
                         std::size_t held) = 0;
    virtual bool apply(const internal::Team& team, int lanes, const double* in, double* out) = 0;
};

struct Config {
#if RPCG_REDUCED_ORIGIN
    bool origin_shift = false;
    bool origin_trace = false;
#endif
#ifdef XHDFE_TIER_FUSED_GRAM
    hdfe::detail::TierGram* fused_gram = nullptr;
#if HDFE_POST_ABSORB_ENABLED
    hdfe::detail::PostAbsorbCertificate* post_certificate = nullptr;
#endif
#endif
#if RPCG_PERIODIC_VERIFICATION
    bool profile_products = false;
    bool audit_products = false;
#endif
    bool profile_setup = false;      // trace-only setup intervals, independent of periodic verification
    int threads = 1;
    int blocks = 48;                 // logical partition, independent of `threads`
    double atol = 1.0e-11;           // Krylov floor of the mode
    double btol = 1.0e-11;
    double trigger = 1.0e-11;        // acceptance trigger: reported as chat, a stop condition only with `companion`
    bool companion = false;          // also require chat <= trigger before a column stops (study switch)
    // D10 (pre-registration Verifications/perf_stata_path_20261114/d10/, reading B):
    // when positive, a column stops when its chat, confirmed on the replaced
    // residual, is at most chat_stop, and tau <= atol is no longer an exit on any
    // path; Zero, Span and test 1 stay; the stall and projection declines read
    // chat / chat_stop. 0 keeps the rule before D10, bit for bit.
    double chat_stop = 0.0;
    double moment_stop = 0.0;        // weighted fits: a Chat exit also needs weighted_moments() <= 1 at this limit
    int weighted_passes = 1;         // weights far apart: solves of a group, each on the residuals of the one before,
                                     // until one finds nothing left to do
    int passes_on_demand = 1;        // other weights: the same, only for a group whose single solve cannot reach the stop
                                     // (effects a thousand times larger than what varies within them), and the next ones
    // The joint factor asked for by a group of one to three columns (24dec2026): priced as for a group of four, because
    // most of an iteration is reading the indices, whatever the columns (ten million rows, three remaining effects:
    // 6.9 ms with two columns, 13 with eight), and with the count's limit of a full group.
    bool narrow_groups = false;
    int max_iter = 1500;
    int stall_window = 50;
    int refresh_period = 50;
    double floor_factor = 64.0;
    double merge_threshold = 0.8;
    int merge_sample_stride = 64;
    bool dominant_origin = true;     // certificate scale rule of reghdfe-comparable
    // Segment pass of the operator (apply_operator, phase A). Where an effect's
    // rows of the reduced vector do not fit in cache (internal::kPrefetchMinBytes)
    // and no cell is repeated, the pass goes through a kernel that requests those
    // rows this many cells ahead (software prefetch) and adds the rows as
    // vectors (internal::hinted_segment_part; GCC builds only). 0 keeps the loop
    // of 2.34.1 for every shape. The kernel forms the same sums in the same
    // order, so the bits do not depend on this field: checked by the unit
    // test (21nov2026, Verifications/fereg_liu_study_20261121/).
    int prefetch_cells = 48;
    // Package A, item A1 (22nov2026): the partition of the segment pass that
    // solve() chooses has this many times the blocks of the other passes (2 to
    // kMaxApplyFine), as far as the private blocks of the small effects stay
    // within internal::kFinePrivateBytes and the bytes the finer blocks need at
    // their peak fit memory_budget beside memory_bound(), and only where the
    // kernel of that pass is eligible (internal::hinted_effects); otherwise it
    // has the blocks of the other passes. The kernel may then apply the chosen
    // partition in none of the applications (Report::hinted_applies). The sums of the
    // small effects are grouped by block, so a factor above 1 changes their last
    // bits (the number of threads still does not). Any other value keeps the
    // blocks, the bits and the admission of 2.34.2. kApplyFineAuto (package D,
    // 23nov2026) asks for the factor of the automatic rule of the data
    // (internal::automatic_apply_fine), to which the rules above then apply.
    int apply_fine = 1;
    // Admission: an attempt whose memory_bound() exceeds this is declined
    // (Decline::Memory) before it allocates; the adapter sets admission_budget().
    std::size_t memory_budget = std::numeric_limits<std::size_t>::max();
    int force_effect_class = -1;     // tests: -1 automatic, 0 all private, 1 all transposed
    int force_merge = -1;            // tests: -1 automatic, 0 never, 1 always
    bool force_decline_geometry = false;
    bool force_decline_iterate = false;
    int test_zero_curvature_at = -1; // tests: read the curvature p'Sp as 0 at this iteration
    int test_recurrence_chat_at = -1;          // tests: at this iteration the recurrence's chat reads as
    double test_recurrence_chat_value = 0.0;   // this value (a candidate, or none, before the replacement)
    Hooks hooks;
    // Tests: called for every active column after every iteration.
    void* iteration_context = nullptr;
    void (*on_iteration)(void*, int column, int iteration, double tau, double chat) = nullptr;
    // Tests (package D, 23nov2026): the reservation of the finer blocks fails,
    // so the coarse blocks run (Report::apply_fine_alloc_failed); an attempt that
    // took the finer blocks declines for memory before its first group of
    // columns (Decline::Memory, with Report::apply_fine_used above 1).
    bool test_fail_fine_alloc = false;
    bool test_fine_memory = false;
    // Tests (package D, round 09, A): solve_with_coarse_retry throws
    // std::bad_alloc where the repetition starts, after `fresh` (the failure of
    // the repetition's first allocation as it was before E4), so that a test sees
    // the record of the repetition survive an exception.
    bool test_throw_retry_start = false;
    // S1 (perf/joint-factor-20261130; Verifications/fator_conjunto_20261130/ENCOMENDA_S1_v*.md): the
    // joint factor of the reduced system. At a read-only probe of the first group's
    // recurrence (iterations 6 and 12, D10 applying) the projected work of the
    // Jacobi iterations left is compared with the factor's construction; when it pays, the
    // factor is built once for the geometry and every lane of every group continues with it
    // through the restarted recurrence of P2a, leaving only by its energy verdict
    // (Verifications/perf_sergio_20261121/briefs/P2A_STEP3B_ENERGY_STOP.md). Null (the
    // default) is the recurrence of today. Set by the CPU adapter for the CPU solve(), and by
    // the CUDA adapter for its solve<true>(), which takes the search products from the device.
    Escalation* escalation = nullptr;
    // The fit's effective tolerance, set with `escalation`: theta = 0.1 min(escalation_tol, 1e-9).
    double escalation_tol = 0.0;
    // The verdict of a column refused only for its component along the exact null directions of S is read again
    // without it (internal::NullDirections). false: the refusal stands, as before 23dec2026. Inside the CUDA tier too
    // (29dec2026): where the factor enters, the host recomputes the residual of the columns still active; those that
    // had stopped by Chat and are reopened keep their last confirmed residual, which the device may have computed.
    bool joint_null = false;
    // The CUDA tier's second attempt, after one that stalled without the factor: the column that had stalled (-1: any
    // other attempt). It declines as a stall as soon as the factor can no longer enter.
    int joint_stalled_column = -1;
    // The operator's loops for a number of effects known at compile time, and groups of 8 columns with a last one at
    // its own width (RPCG_FIXED_LOOPS builds only; elsewhere it has no effect). The last bits change.
    bool fixed_loops = false;
    // Tests only (XHDFE_TEST_REDUCED_PCG_JOINT): the probe at 6 accepts whatever its rate and
    // the cost lower bound (the hard budgets and the engine's admission still apply), and the
    // continuation or the build fails at this EscalationStep (0: never; Restart: right after the
    // restart's application, so the attempt declines with Decline::Joint).
    bool test_joint_force = false;
    int test_joint_fail = 0;
    // Tests only (round 02, Astra): solve() throws std::bad_alloc before a later group once the joint factor
    // exists (a memory decline after Built), and the probe reads its count as failed (a transient failure).
    bool test_joint_memory_after_build = false;
    bool test_joint_count_fail = false;
    bool split_short = false;           // experimental short-effect product for the Jacobi recurrence
    bool test_fail_split_alloc = false; // tests only: fail a reservation after building the paired geometry
    bool use_ssor = false;
    bool auto_ssor = false;             // consider SSOR before starting the default recurrence
    bool ssor_setup = false;            // byte colours and short blocks in the Stata CPU adapter
    bool ssor_setup_trace = false;
    bool* auto_ssor_selected = nullptr;  // notify the adapter even if the selected solver throws
    int auto_ssor_test = 0;              // tests only: 1 setup refusal, 2 iteration decline, 3 certificate decline
    // Package F, hypothesis 1 (reduced_schur_runs.hpp): set only by the CPU adapter, with `escalation`, where the
    // fit's switch (HdfeOptions::reduced_pcg_runs) and the static admission allow it; then solve() takes
    // run_group_runs, which may apply the search product through the employment runs after the joint factor's probe
    // closed with "budget". Null is the recurrence without them. The CUDA tier never reads it.
    RunsState* runs = nullptr;
    IntervalReport* intervals = nullptr;
    ProductDevice* device = nullptr;    // weighted fits only; needs fixed_loops off (rows of 1, 2, 4 or 8 lanes)
#if defined(XHDFE_PERIODIC_PCG_SEARCH) && RPCG_HINTED_SEGMENT_KERNEL
    bool periodic_search = false;
#endif
#if RPCG_DIRECT_BAND
    bool direct_band = false;
#if RPCG_LINUX_CYCLIC
    bool parallel_proof = false;
    bool proof_trace = false;
    bool proof_audit = false;
    bool physical_blocks = false;
    bool pair_pass = false;
    bool pair_trace = false;
    int balanced = 0;
    bool balanced_trace = false;
    bool balanced_audit = false;
#endif
    bool* direct_started = nullptr;
    int* direct_steps = nullptr;
#endif
#if RPCG_GROUNDED_BAND
    bool ground_band = false;
    bool* ground_attempted = nullptr;
#endif
    // Set by the CPU adapter for an eligible attempt. Standalone callers
    // retain the original recurrence unless they opt into the grouped RHS.
    bool rhs_groups = false;
    bool rhs_groups_trace = false;
    bool full_diagonal = false;  // only the native Stata CPU adapter opts in
    bool full_diagonal_trace = false;
};

// The effects of every column, on request (Problem::effects): column - residual = their sum, by row. Along the directions
// that change no fitted value they are where the solver left them.
struct Effects {
    std::vector<double*> of;  // k x cols pointers, by effect and then column, to levels[b] values each
    int columns = 0;          // written by the last solve(); fewer than cols: none is usable
};

struct Problem {
    int n = 0;
    int k = 0;                               // fixed effects, 2..5
    const int* const* codes = nullptr;       // k arrays of n codes in [0, levels[b])
    const int* levels = nullptr;             // k
    int eliminated = 0;
    int cols = 0;
    const double* const* columns = nullptr;  // cols arrays of n
    double* const* residuals = nullptr;      // cols arrays of n, written when solved
    Effects* effects = nullptr;
    const double* weights = nullptr;         // n positive finite weights; null: one everywhere
    double weight_scale = 1.0;               // the power of two that multiplies them
    int pass = 0;                            // above 0: the columns are the residuals of an earlier pass (Config::weighted_passes)
    bool last_pass = true;                   // false: another follows, so a recurrence that cannot go on leaves its x to it
};

struct ColumnReport {
    Stop stop = Stop::None;
    int iterations = 0;
    int first_tau_pass = -1;   // first iteration with tau <= atol (-1: never)
    double tau = 0.0;
    double chat = 0.0;         // predicted certificate at the stop
    double s_rel = 0.0;        // current residual norm over the column norm
    int formed_checks = 0;     // passes over the column to measure the formed residual
};

// S1 (trace only): what a column did with the joint factor (EscalationReport::columns, sized at the first hand-off;
// ColumnReport keeps the layout it has without S1).
struct JointColumn {
    int restarted = 0;         // iterations after the hand-off (0: Jacobi throughout)
    bool escalated = false;    // continued with the joint factor
    bool reopened = false;     // it had stopped (Chat, or Test1 failing its first term) and reopened
    const char* exit = "none"; // chat (its verdict) | test1 | kept_test1 | none
    double energy = -1.0;      // sqrt(max(r'z, 0)) / s at its last application (-1: none)
    double t = -1.0;           // t / s at its last operator pass of the verdict (-1: none)
    double l = -1.0;           // L / s there (negative: z'Sz read below zero)
    int evaluations = 0;       // verdicts read
};

// S1 (as P2a, step 3b): one application of the restarted recurrence on one lane (trace only).
struct VerdictRecord {
    int column = -1;
    int iteration = -1;          // k (the hand-off's application: the hand-off's iteration)
    bool restart = false;        // the application at the hand-off
    bool new_start = false;      // read again without its null part here: its directions start again
    bool replaced = false;       // r was the replaced residual g - S x
    bool candidate = false;      // Chat confirmed on it: the verdict was read
    bool operator_pass = false;  // sqrt(max(r'z, 0)) <= theta s: q_z = S z formed, t and L read
    bool passed = false;
    double chat = 0.0;
    double s = 0.0;              // the lane's s as evaluate reads it
    double rz = 0.0;             // r'z
    double energy = 0.0;         // sqrt(max(r'z, 0)) / s
    double t = -1.0;             // t / s (-1: not read)
    double l = -1.0;             // L / s (-1: not read; negative: z'Sz below zero)
};
constexpr int kVerdictRecords = 72;  // (ceiling 8 + the hand-off) x 8 lanes

// S1: what the probe and the joint factor did in one attempt (the CPU recurrence writes it;
// inert elsewhere).
// Package E (E1, 15dec2026): the joint factor's transpose (level -> operator segments) on the fit's team, as the
// build of the attempt ran it. The intervals of [0, L_op) that ran (0: in series); the parts the rule gives; the two
// limits, the method's (du / m: the counters, one per interval and level, never exceed the output) and the room's
// (the counters' bytes the room admits); why the intervals are what they are ("rule", "method" or "room"), or why the
// transpose ran in series ("switch", "team", "shape", "nested", "alloc", or the limit that left fewer than two
// intervals); the largest team its regions formed; the workers that ran an interval with entries in the regions of
// the intervals (the counts and the filling) and those that ran a block of levels in the region of the cursors; the
// bytes reserved (counters, bounds and the workers' slots). Kept in the attempt's report (EscalationReport), never in
// the escalation's object, whose size the CUDA controller debits at its admission. The trace (level 2) prints it.
struct TransposeReport {
    int parts = 0;
    long long rule = 0;
    long long method_cap = 0;
    long long room_cap = 0;
    const char* limit = "not_run";
    int team = 0;
    int interval_workers = 0;
    int block_workers = 0;
    std::size_t bytes = 0;
};

#if RPCG_DIRECT_BAND
struct DirectBandReport {
#if RPCG_GROUNDED_BAND
    bool ground_attempted = false;
#endif
    const char* reason = "";
    int refusal_step = 0;
    bool refused = false;
    bool transient = false;
    int diameter = 0;
    int admissions = 0;
    int groups = 0;
    int active_columns = 0;
    int jacobi_steps = 0;
#ifdef XHDFE_TIER_FUSED_GRAM
    std::size_t gram_room = 0;
#endif
    unsigned long long envelope = 0, count_units = 0, geometry_units = 0;
    unsigned long long seg_work = 0, seg_sum = 0;
    double count_seconds = 0.0, build_seconds = 0.0;
};
#endif

struct EscalationReport {
#if RPCG_DIRECT_BAND
    DirectBandReport direct;
#endif
    // The probe (first group only; at most one decision per attempt).
    int probe_iteration = -1;            // k of the decision (-1: no probe was read)
    double probe_rate = 0.0;             // the slowest contraction of the active lanes there
    double probe_remaining = 0.0;        // R: the iterations it projects with Jacobi
    const char* probe_decision = "none"; // skip | cost | budget | refused | group_refused | built | reused | none
    int probes = 0;                      // probes read in the attempt (every group, steps 6 and 12)
    unsigned long long seg_work = 0;     // sum over operator segments of d_l^2 (the hard budget's measure)
    unsigned long long seg_sum = 0;      // sum of d_l
    unsigned long long seg_limit = 0;    // that budget (joint_seg_limit)
    bool seg_over = false;               // the count passed the hard budget and stopped (seg_work, seg_sum partial)
    double count_seconds = 0.0;          // the parallel count of seg_work
    double count_units = 0.0;            // its charge, in P2a's access units
    bool counted = false;                // the count ran (at most once per attempt)
    bool closed = false;                 // a hard budget or a refused build ended S1 for the attempt
    bool built = false;                  // the factor exists (built by an earlier probe of the attempt)
    double budget_units = 0.0;           // the last probe's budget, 0.8 R U_it, in P2a's units
    double mu[4][8] = {};                // the current group's chat / chat_stop at 3, 6, 7 and 12 (per lane)
    // The factor and the restarted recurrence (as P2a, step 3b).
    int groups = 0;                      // groups whose lanes continued with the factor
    int restart_iteration = -1;          // of the first group
    int applications = 0;                // applications of the factor (all lanes of a group at once)
    bool failed = false;                 // the restarted recurrence failed: the attempt declined
    const char* failure = "none";        // restart_rho | budget | ceiling | nonfinite | breakdown | memory | forced
    int failure_column = -1;
    int failure_iteration = -1;
    double build_seconds = 0.0;          // the build of the factor (serial)
    double precondition_seconds = 0.0;   // its applications (serial)
    double theta = 0.0;                  // the verdict's theta (0: no verdict)
    int ceiling = 0;                     // restarted steps the route admitted, per group
    int steps = 0;                       // restarted steps taken, all groups
    int reopened = 0;                    // lanes reopened at the hand-off
    int kept = 0;                        // Test1 lanes kept closed on their first term
    int operator_passes = 0;             // after the hand-off: steps and replacements
    int verdict_passes = 0;              // operator passes of the verdict (q_z = S z)
    VerdictRecord records[kVerdictRecords];
    int record_count = 0;
    int records_dropped = 0;
    std::vector<JointColumn> columns;    // per column of the fit, once a group handed off (trace only)
    bool columns_lost = false;           // they could not be reserved (trace only)
    TransposeReport transpose;           // package E (E1): the build's transpose (trace only)
    int null_lanes = 0;                  // columns read without their exact null component (Config::joint_null)
    int null_classes = 0;                // its directions
    double null_seconds = 0.0;           // building them
};

enum SplitReason : int {
    kSplitOff,
    kSplitUsed,
    kSplitUnused,     // admitted, but no search direction after the joint decision (or no iterations)
    kSplitShape,
    kSplitStop,
    kSplitCost,
    kSplitCounts,
    kSplitMemory,
    kSplitGeometry,
    kSplitAlloc,
};

inline const char* split_reason_name(SplitReason reason) noexcept {
    switch (reason) {
        case kSplitUsed: return "used";
        case kSplitUnused: return "unused";
        case kSplitShape: return "shape";
        case kSplitStop: return "stop";
        case kSplitCost: return "cost";
        case kSplitCounts: return "counts";
        case kSplitMemory: return "memory";
        case kSplitGeometry: return "geometry";
        case kSplitAlloc: return "alloc";
        case kSplitOff: return "off";
    }
    return "off";
}

struct Report {
    int weighted_passes = 0;  // Config::weighted_passes: the most a group ran
#if RPCG_PERIODIC_VERIFICATION
    long long periodic_verification_products = 0;
    struct ProductProfile {
        long long calls = 0, periodic = 0, words = 0, mismatches = 0, audit_failures = 0;
#ifdef XHDFE_SOLVE_CERT
        long long five = 0, old_words = 0, old_mismatches = 0;
        int degree = 0, min_tail = 0, max_tail = 0;
#endif
        double seconds = 0.0;
    } joint_products[3];
#endif
    bool solved = false;
    Decline decline = Decline::None;
    int decline_column = -1;
    int iterations = 0;
    std::vector<ColumnReport> columns;
    int segments = 0;
    int operator_segments = 0;
    long long cells = 0;
    bool sorted = false;
    bool merged = false;
    int large_effects = 0;
    int groups = 0;
    int lanes = 0;
    std::size_t bytes = 0;
    double geometry_seconds = 0.0;
    double small_diagonal_seconds = 0.0;
    double rhs_seconds = 0.0;
    double iterate_seconds = 0.0;
    double recover_seconds = 0.0;
    double residual_seconds = 0.0;
    long long hinted_applies = 0;  // applies of the operator that went through internal::hinted_segment_part
    long long single_small_applies = 0;  // applies with one small effect, three columns and unit cells
    int apply_parts = 0;           // blocks of the partition solve() chose for the operator's segment pass (Config::apply_fine)
    int apply_fine_used = 1;       // the factor of those blocks (1: the coarse blocks)
    std::size_t apply_extra = 0;   // bytes the finer blocks took at their peak beside memory_bound() (0: none)
    int apply_fine_rule = 0;       // package D: the factor the automatic rule chose (0: an explicit request)
#if defined(XHDFE_PERIODIC_PCG_SEARCH) && RPCG_HINTED_SEGMENT_KERNEL
    int periodic_segments = 0;
    long long periodic_products = 0;
    double periodic_detection_seconds = 0.0;
#if RPCG_LINUX_CYCLIC
    bool panel_applied = false;
    bool proof_applied = false;
    bool calendar_checked = false;
#endif
#endif
    bool apply_fine_alloc_failed = false;  // package D: the reservation of the finer blocks failed; the coarse ones ran
    EscalationReport escalation;           // S1 (inert unless Config::escalation is set)
    SplitReason split_reason = kSplitOff;
    long long split_cells = 0;
    long long split_applies = 0;
    double split_cost = 0.0;
    std::size_t split_bytes = 0;           // admission bound for the extra geometry and border
    double split_seconds = 0.0;           // construction time, included in iterate_seconds
    double split_geometry_seconds = 0.0;
    double split_border_seconds = 0.0;
    double split_block_seconds = 0.0;
    struct {
        double cell_count = 0.0;
        double cell_fill = 0.0;
        double transpose_count = 0.0;
        double transpose_fill = 0.0;
    } split_pair;
    struct {
        const char* reason = "not_reached";
        bool normal_route = false;
        bool auto_considered = false;
        bool auto_selected = false;
        bool setup_used = false;
        bool setup_wide = false;
        bool sparse_border = false;
        std::size_t border_terms = 0;
        int short_levels = 0;
        long long edges = 0;
        std::size_t extra_bytes = 0;
        int colors = 0;
        int parallel_colors = 0;
        int serial_tail_rows = 0;
        int balanced_blocks = 0;
        int threads = 0;
        int workers = 0;
        int iterations = 0;
        int confirmations = 0;
        long long products = 0;
        double build_seconds = 0.0;
        double pair_count_seconds = 0.0;
        double expand_seconds = 0.0;
        double degree_order_seconds = 0.0;
        double coloring_seconds = 0.0;
        double color_order_seconds = 0.0;
        double neighbours_seconds = 0.0;
        double schedule_seconds = 0.0;
        double pivots_seconds = 0.0;
        double scale_seconds = 0.0;
        double workspace_seconds = 0.0;
        double solve_seconds = 0.0;
        double confirm_seconds = 0.0;
    } ssor;
    bool rhs_groups_used = false;  // at least one group completed both passes in this solve
    bool full_diagonal_used = false;  // at least one nonempty part and effect used the representative
};

// Admission budget of one attempt (2.32): 16 bytes per row for every numeric
// column and every fixed-effect identifier of the fit, and at least 1 GiB.
// What an attempt allocates is dominated by per-row index structures (codes,
// cells, permutation, scratch) that scale with the identifiers rather than the
// columns: a budget on the columns alone (16 n cols) kept narrow fits on large
// data out of the tier (one regressor on ready: bound 1.86 GB, budget 1.48 GB).
inline std::size_t admission_budget(int n, int cols, int fixed_effects) noexcept {
    const std::size_t rows = static_cast<std::size_t>(std::max(0, n));
    const std::size_t per_row = 16U * (static_cast<std::size_t>(std::max(0, cols)) +
                                       static_cast<std::size_t>(std::max(0, fixed_effects)));
    if (per_row != 0 && rows > std::numeric_limits<std::size_t>::max() / per_row)
        return std::numeric_limits<std::size_t>::max();
    return std::max(std::size_t{1} << 30, rows * per_row);
}

// The same for the CPU tier (24dec2026), by what it allocates: a fit of few columns counts as a full group of eight,
// because the structures per row, the joint factor and the graph of the SSOR do not depend on the columns; the factor
// keeps entries per row for every pair of effects, so the pairs count where they are more than the effects; and weights
// are one more column and go behind each of those entries. Held to its own column, a fit of ten million rows with one
// regressor and weights lost the factor (7.8 s against 0.4) and one of 46 million the graph (9.8 s against 3.0). The
// pairs count up to 24, about what MLSMR, where a refused fit goes, takes per row: with ten million rows, its peak was
// 8.3 GB where the tier's was 5.4 (three effects and weights) and 8.5 where it was 9.1 (six).
inline std::size_t cpu_admission_budget(int n, int cols, int fixed_effects, bool weighted) noexcept {
    const std::size_t effects = static_cast<std::size_t>(std::max(0, fixed_effects));
    const std::size_t entries = std::max(effects, effects * (effects > 0 ? effects - 1 : 0) / 2) * (weighted ? 2U : 1U);
    return admission_budget(n, std::max(8, cols + (weighted ? 1 : 0)),
                            static_cast<int>(std::max(effects, std::min<std::size_t>(24, entries))));
}

// The finest Config::apply_fine (package A, correction M8): the team hands out
// the units of a pass in 8 * blocks chunks (internal::Team), so above 8 the
// dispatch is no finer and only the grouping of the sums would change.
constexpr int kMaxApplyFine = 8;

// Config::apply_fine for the automatic request (package D, 23nov2026); the same
// value as hdfe::kReducedPcgApplyFineAuto, which the adapter passes through.
constexpr int kApplyFineAuto = -1;

// XHDFE_REDUCED_PCG_APPLY_FINE as a request (package D, 23nov2026): "auto"
// gives kApplyFineAuto; the decimal digits of an integer from 0 to
// kMaxApplyFine and nothing else give that factor, 0 read as 1 (as before
// package D); anything else (no value, empty, a sign, a space, other
// characters, 9 and above) gives 0: no request, so the caller applies its
// built-in value.
inline int parse_apply_fine_request(const char* text) noexcept {
    if (text == nullptr) return 0;
    if (std::strcmp(text, "auto") == 0) return kApplyFineAuto;
    int value = 0;
    const char* c = text;
    for (; *c >= '0' && *c <= '9'; ++c) {
        value = value * 10 + (*c - '0');
        if (value > kMaxApplyFine) return 0;
    }
    if (c == text || *c != '\0') return 0;
    return value < 1 ? 1 : value;
}

namespace internal {

constexpr double kEps = std::numeric_limits<double>::epsilon();
constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr int kVectorUnit = 4096;
constexpr int kStats = 5;  // sum v^2, sum (v - mean_l)^2, sum v, sum (v - v0), sum (v - v0)^2
// hinted_segment_part takes the operator's segment pass when an effect's rows of
// the reduced vector take at least this many bytes (levels * lanes * 8), about
// where they stop fitting in a core's cache. A rule of the data and the columns
// only, and a cautious one. On synthetic mobility panels of 3 M rows (21nov2026,
// 1 and 16 threads) the kernel saved 11 to 32 % of an iteration at 8 lanes at
// every size from 0.1 to 9 MB; at 4 lanes it was within 2 % of the loop up to
// 0.5 MB and saved 14 to 26 % from 1.5 MB at 16 threads. Shapes below the
// threshold keep the loop of 2.34.1 until they are measured on real panels.
constexpr std::size_t kPrefetchMinBytes = std::size_t{2} << 20;
// The effects the hinted kernels hold in fixed arrays: with more remaining (six or
// more effects in the fit) every caller below takes the plain loops of any length.
constexpr int kMaxRemaining = 4;
constexpr bool kHintedSegmentKernel = RPCG_HINTED_SEGMENT_KERNEL != 0;
// Config::apply_fine is halved until the private blocks of the small effects
// (blocks * small levels * lanes * 8 bytes, zeroed and added at every
// application) fit in this many bytes: the accumulators stay near the cores.
// A rule of the data and the columns only.
constexpr std::size_t kFinePrivateBytes = std::size_t{4} << 20;
// The automatic request of the finer blocks (package D, 23nov2026), a rule of
// the data only, never of the threads: from kMaxApplyFine, the factor is halved
// while the cells of the operator's segments per finer block, C_op / (B *
// factor) with B the base blocks of the operator, stay below this many. A
// performance hypothesis fixed before any measurement of the binary that
// carries it. An explicit factor never goes through it.
constexpr long long kAutoApplyFineMinCells = 16384;
// The version of the rule's form (package D, 3.1): the absorption-cache key of
// an automatic request carries it with the threshold and the starting factor
// (reduced_pcg_apply_fine_auto_rule), so that entries written under another
// rule are not read. Bump it with any change of automatic_apply_fine() other
// than those two constants.
constexpr int kAutoApplyFineRuleVersion = 1;

inline int automatic_apply_fine(long long operator_cells, int base_blocks) noexcept {
    if (base_blocks < 1 || operator_cells < 1) return 1;
    int factor = kMaxApplyFine;
    while (factor > 1 && operator_cells < kAutoApplyFineMinCells * base_blocks * factor) factor /= 2;
    return factor;
}

inline bool finite(double value) noexcept {
    std::uint64_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return (bits & UINT64_C(0x7ff0000000000000)) != UINT64_C(0x7ff0000000000000);
}

inline long long part_begin(long long n, int b, int parts) noexcept {
    const long long base = n / parts;
    const long long extra = n % parts;
    return static_cast<long long>(b) * base + std::min<long long>(b, extra);
}

inline double seconds_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// Adjacent setup intervals on the calling thread only, outside team work.
struct ProfileLaps {
    explicit ProfileLaps(bool enabled) : enabled_(enabled) {
        if (enabled_) start_ = std::chrono::steady_clock::now();
    }

    void lap(double& seconds) {
        if (!enabled_) return;
        const auto end = std::chrono::steady_clock::now();
        seconds += std::chrono::duration<double>(end - start_).count();
        start_ = end;
    }

private:
    bool enabled_;
    std::chrono::steady_clock::time_point start_{};
};

// 64-byte aligned array; allocation failure throws std::bad_alloc.
template <class T>
class Buffer {
public:
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    Buffer(Buffer&& other) noexcept : data_(other.data_), size_(other.size_) {
        other.data_ = nullptr;
        other.size_ = 0;
    }
    Buffer& operator=(Buffer&& other) noexcept {
        if (this != &other) {
            release();
            data_ = other.data_;
            size_ = other.size_;
            other.data_ = nullptr;
            other.size_ = 0;
        }
        return *this;
    }
    ~Buffer() { release(); }

    void allocate(std::size_t count) {
        release();
        if (count == 0) count = 1;
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(T)) throw std::bad_alloc();
#if defined(RPCG_BUFFER_POSIX_MEMALIGN)
        void* block = nullptr;
        if (posix_memalign(&block, 64, count * sizeof(T)) != 0 || block == nullptr) throw std::bad_alloc();
        data_ = static_cast<T*>(block);
#else
        data_ = static_cast<T*>(::operator new(count * sizeof(T), std::align_val_t(64)));
#endif
        size_ = count;
    }
    void zero() noexcept {
        if (data_ != nullptr) std::memset(static_cast<void*>(data_), 0, size_ * sizeof(T));
    }
    void release() noexcept {
        if (data_ != nullptr) {
#if defined(RPCG_BUFFER_POSIX_MEMALIGN)
            std::free(data_);
#else
            ::operator delete(data_, std::align_val_t(64));
#endif
            data_ = nullptr;
            size_ = 0;
        }
    }
    T* data() noexcept { return data_; }
    const T* data() const noexcept { return data_; }
    std::size_t size() const noexcept { return size_; }
    T& operator[](std::size_t i) noexcept { return data_[i]; }
    const T& operator[](std::size_t i) const noexcept { return data_[i]; }

private:
    T* data_ = nullptr;
    std::size_t size_ = 0;
};

// The team the caller resolved. Work units are fixed by the data; the team
// takes them in contiguous chunks (at most `chunk_target` per region, a number
// fixed by the configuration, never by the team), so a region with many small
// units does not pay one dispatch per unit. Every unit is still computed on
// its own and combined by its caller in a fixed order: the chunking changes
// who computes what, never the bits. Each participating worker reports once
// per region to the observer hooks.
class Team {
public:
    Team(int threads, const Hooks& hooks, int chunk_target = 384)
        : threads_(std::max(1, threads)), hooks_(hooks), chunk_target_(std::max(1, chunk_target)) {}
    int threads() const noexcept { return threads_; }

    // Only the grouped RHS returns this type. A worker can decline a unit
    // after checking its FP controls, then complete a later one.
    enum class UnitResult { Skipped, Completed };

    template <class Body>
    void run(int units, Body&& body) const {
        if (units <= 0) return;
        constexpr bool deferred = std::is_same_v<decltype(body(std::declval<int&>())), UnitResult>;
        const int chunks = std::min(units, chunk_target_);
        if (hooks_.begin != nullptr) hooks_.begin(hooks_.context, threads_);
        const int team = threads_;
#if defined(_OPENMP)
#pragma omp parallel num_threads(team) if (team > 1 && chunks > 1)
#endif
        {
            bool observed = false;
#if defined(_OPENMP)
#pragma omp for schedule(dynamic, 1) nowait
#endif
            for (int chunk = 0; chunk < chunks; ++chunk) {
                if (!deferred && !observed) {
                    if (hooks_.observe != nullptr) hooks_.observe(hooks_.context);
                    observed = true;
                }
                const int u1 = static_cast<int>(part_begin(units, chunk + 1, chunks));
                for (int unit = static_cast<int>(part_begin(units, chunk, chunks)); unit < u1; ++unit) {
                    if constexpr (deferred) {
                        if (body(unit) == UnitResult::Completed && !observed) {
                            if (hooks_.observe != nullptr) hooks_.observe(hooks_.context);
                            observed = true;
                        }
                    } else body(unit);
                }
            }
        }
        if (hooks_.end != nullptr) hooks_.end(hooks_.context);
    }

private:
    int threads_;
    Hooks hooks_;
    int chunk_target_;
};

inline int thread_slot() noexcept {
#if defined(_OPENMP)
    return omp_get_thread_num();
#else
    return 0;
#endif
}

// Contiguous ranges of `count` items with about equal weight; `prefix` has
// count + 1 non-decreasing entries. Fixed by the data and `parts` only.
inline std::vector<int> balanced_bounds(const int* prefix, int count, int parts) {
    parts = std::max(1, parts);
    std::vector<int> bounds(static_cast<std::size_t>(parts) + 1U, count);
    bounds[0] = 0;
    const long long first = count > 0 ? prefix[0] : 0;
    const long long total = count > 0 ? static_cast<long long>(prefix[count]) - first : 0;
    for (int b = 1; b < parts; ++b) {
        const long long target = first + part_begin(total, b, parts);
        const int* it = std::lower_bound(prefix, prefix + count + 1, target,
                                         [](int value, long long t) { return value < t; });
        const int at = std::min(count, static_cast<int>(it - prefix));
        bounds[static_cast<std::size_t>(b)] = std::max(bounds[static_cast<std::size_t>(b) - 1U], at);
    }
    return bounds;
}

// A double-double accumulator (the border of the split, the weights of segments and cells).
struct DoubleDouble {
    double hi = 0.0;
    double lo = 0.0;
};

RPCG_EXACT_FP inline void exact_two_sum(double a, double b, double& s, double& e) noexcept {
    RPCG_EXACT_FP_BODY
    s = a + b;
    const double bb = s - a;
    e = (a - (s - bb)) + (b - bb);
}

// acc += hi + lo.
RPCG_EXACT_FP inline void dd_add(DoubleDouble& acc, double hi, double lo) noexcept {
    RPCG_EXACT_FP_BODY
    double s = 0.0, e = 0.0;
    exact_two_sum(acc.hi, hi, s, e);
    e += acc.lo + lo;
    const double sum = s + e;
    acc.lo = e - (sum - s);
    acc.hi = sum;
}

struct Transpose {
    Buffer<int> ptr;                 // levels + 1
    Buffer<int> seg;                 // entry -> level of e of its cell
    std::vector<Buffer<int>> other;  // entry -> code of every other remaining effect
    Buffer<int> mult;                // merged geometry only
    Buffer<double> cw;               // weighted fits only: the weight of the cell
    Buffer<int> item_level;
    Buffer<int> item_begin;
    Buffer<int> item_end;
    Buffer<int> item_ptr;            // levels + 1: the items of each level
    std::vector<int> item_blocks;    // contiguous blocks of items with about equal entries
    int items = 0;
    bool has_mult = false;
};

constexpr int kSplitMaxShort = 64;
// Only the SSOR graph route handles long calendars. The split search
// operator keeps its original size, buffers and single-word mask.
constexpr int kSsorMaxShort = 256;
constexpr int kAutoSsorMinLarge = 4096;
constexpr int kGraphEffects = 16;  // the remaining effects build_graph reads

struct Geometry {
    int n = 0, k = 0, e = 0, nb = 0, L = 0, m = 0;
    std::vector<int> remaining;      // effect of each remaining position j
    std::vector<int> offset;         // nb + 1 offsets in the reduced vector
    bool sorted = false;
    bool merged = false;
    bool copied = false;
    Buffer<int> perm;                // position in segment order -> row (unsorted only)
    Buffer<int> row_ptr;             // L + 1, positions in segment order
    Buffer<int> cell_ptr_own;        // L + 1 (merged only)
    const int* cell_ptr = nullptr;   // row_ptr or cell_ptr_own
    std::vector<Buffer<int>> cell_code_own;
    std::vector<const int*> cc;      // nb: code of remaining effect j at cell c
    Buffer<int> mult_own;
    const int* mult = nullptr;       // null: multiplicity one everywhere
    long long C = 0;
    long long C_op = 0;
    Buffer<int> op_seg;              // segments with more than one distinct cell
    int L_op = 0;
    std::vector<int> op_bounds;      // blocks over operator segments, by cells
    std::vector<int> all_bounds;     // blocks over all segments, by cells
    std::vector<int> row_bounds;     // blocks over all segments, by rows
    std::vector<char> large;         // per remaining position
    std::vector<int> small_list;     // positions with private accumulators
    std::vector<int> small_offset;   // their offsets in a private block
    std::vector<int> small_target;   // private index -> reduced index
    int small_levels = 0;
    std::vector<Transpose> tr;       // per remaining position (large ones filled)
    Buffer<double> seg_inv;          // L: 1/n_l (0 for empty levels)
    Buffer<double> diag;             // m: S_jj
    Buffer<double> minv;             // m: 1/S_jj, 0 on null levels
    int split_large = -1;            // transposed effect eligible for the short-effect split
    long long split_pair_cells = 0;  // (eliminated, large) cells in segments spanning large levels
    int graph_large = -1;            // the large effect of the SSOR graph where the split has none (build_graph)
    // Weighted fits (reduced_schur_weighted.hpp); null, empty and zero for unit weights.
    Buffer<double> cw_own;
    const double* cw = nullptr;      // the weight of each cell; seg_inv is then 1/W_l and diag, minv those of S
    double weight_norm = 0.0;        // sqrt(sum of the squared weights of the rows)
    double weight_sum = 0.0;         // sum of the weights of the rows
    Buffer<double> level_scale;      // m: S_jj with weights of one over S_jj, 0 on null levels
};

inline int rows_of(const Geometry& g, int l) noexcept {
    return g.row_ptr[static_cast<std::size_t>(l) + 1U] - g.row_ptr[static_cast<std::size_t>(l)];
}

inline int row_at(const Geometry& g, int position) noexcept {
    return g.sorted ? position : g.perm[static_cast<std::size_t>(position)];
}

inline bool same_tuple(const Problem& p, const Geometry& g, int a, int b) noexcept {
    for (int j = 0; j < g.nb; ++j) {
        const int* codes = p.codes[g.remaining[static_cast<std::size_t>(j)]];
        if (codes[a] != codes[b]) return false;
    }
    return true;
}

// Sorts the rows of segment l by their tuple of remaining codes and returns
// the number of distinct tuples; `scratch` holds at least n_l ints.
inline int sort_segment_tuples(const Problem& p, const Geometry& g, int l, int* scratch) {
    const int r0 = g.row_ptr[static_cast<std::size_t>(l)];
    const int r1 = g.row_ptr[static_cast<std::size_t>(l) + 1U];
    for (int r = r0; r < r1; ++r) scratch[r - r0] = row_at(g, r);
    std::sort(scratch, scratch + (r1 - r0), [&](int a, int b) {
        for (int j = 0; j < g.nb; ++j) {
            const int* codes = p.codes[g.remaining[static_cast<std::size_t>(j)]];
            if (codes[a] != codes[b]) return codes[a] < codes[b];
        }
        return a < b;
    });
    int distinct = r1 > r0 ? 1 : 0;
    for (int i = 1; i < r1 - r0; ++i)
        if (!same_tuple(p, g, scratch[i - 1], scratch[i])) ++distinct;
    return distinct;
}

inline int lanes_for(int cols) {
    int w = 1;
    while (w < cols && w < 8) w *= 2;
    return w;
}

// The lanes of a group of at most 8 columns: its own width where the recurrences are built at every width
// (RPCG_FIXED_LOOPS: a vector there holds two doubles, so that the empty lanes of 8 cost time), else lanes_for's.
inline int group_lanes_for(int width, bool exact) { return exact ? std::max(1, std::min(8, width)) : lanes_for(width); }

// Effect class: private accumulators when their reduction (2 P m_j W 8 bytes,
// W = 8 so the class does not depend on the columns) costs less than a
// transposed stream (4 nb C bytes).
inline bool is_large(long double mj, long double nb, long double C, int blocks, int forced) {
    if (forced == 0) return false;
    if (forced == 1) return true;
    return 2.0L * blocks * mj * 64.0L > 4.0L * nb * C;
}

// Upper bound of what the attempt allocates, from shapes only (C = n).
inline std::size_t memory_bound(const Problem& p, const Geometry& g, const Config& cfg,
                                bool merge, int lanes) {
    const long double n = p.n, L = g.L, m = g.m, nb = g.nb;
    const int B = std::max(1, cfg.blocks);
    const long double C = n, mu = merge ? 1.0L : 0.0L, W = lanes;
    long double bytes = 0.0L;
    if (!g.sorted) bytes += 8.0L * n;                                  // permutation, radix buffer
    if (!g.sorted || merge) bytes += 4.0L * (nb + mu) * C + 4.0L * (L + 1.0L);
    bytes += 4.0L * mu * n;  // segment-sort scratch: the merge sample, then the merge passes (never both)
    bytes += 4.0L * (L + 1.0L) + 8.0L * L + 4.0L * L + 4.0L * L;       // pointers, 1/n_l, lists
    long double small_levels = 0.0L;
    for (int j = 0; j < g.nb; ++j) {
        const long double mj = p.levels[g.remaining[static_cast<std::size_t>(j)]];
        if (is_large(mj, nb, C, B, cfg.force_effect_class)) {
            bytes += 4.0L * (mj + 1.0L) + 4.0L * (nb + mu) * C + 4.0L * B * mj +
                     16.0L * (mj + C / 1024.0L + 1.0L) + 8.0L * W * (mj + C / 1024.0L + 1.0L);
        } else {
            small_levels += mj;
        }
    }
    bytes += 16.0L * m;                                                // diagonal, its inverse
    bytes += 8.0L * W * (5.0L * m + 3.0L * L);                         // g, x, r, p, q, T, vbar, corr
    bytes += 8.0L * W * B * small_levels + 9.0L * B * small_levels;    // private blocks
    if (p.weights != nullptr) {
        // The weights of the cells and of their transposed entries, the segments' in two words, and the small effects'
        // counts and weights while the diagonal is formed.
        bytes += 8.0L * C + 16.0L * L + 32.0L * B * small_levels;
        for (int j = 0; j < g.nb; ++j)
            if (is_large(p.levels[g.remaining[static_cast<std::size_t>(j)]], nb, C, B, cfg.force_effect_class)) bytes += 8.0L * C;
        if (cfg.device != nullptr) bytes += 16.0L * W * m;             // the page-locked rows of its products
    }
    if (bytes > static_cast<long double>(std::numeric_limits<std::size_t>::max() / 2))
        return std::numeric_limits<std::size_t>::max();
    return static_cast<std::size_t>(bytes);
}

// Stable LSD radix sort (8-bit digits) of the rows by their level of e, over
// fixed blocks of positions: inside each level the rows keep the input order.
inline void radix_by_eliminated(const Problem& p, Geometry& g, const Team& team, int blocks) {
    const int n = p.n;
    const int* key = p.codes[g.e];
    int bits = 1;
    while (bits < 31 && (1LL << bits) < static_cast<long long>(g.L)) ++bits;
    const int passes = (bits + 7) / 8;
    Buffer<int> spare;
    g.perm.allocate(static_cast<std::size_t>(n));
    spare.allocate(static_cast<std::size_t>(n));
    const int parts = std::max(1, std::min(blocks, n));
    std::vector<int> hist(static_cast<std::size_t>(parts) * 256U);
    int* src = g.perm.data();
    int* dst = spare.data();
    for (int pass = 0; pass < passes; ++pass) {
        const int shift = 8 * pass;
        const bool identity = pass == 0;
        std::fill(hist.begin(), hist.end(), 0);
        team.run(parts, [&](int b) {
            int* h = hist.data() + static_cast<std::size_t>(b) * 256U;
            const int i0 = static_cast<int>(part_begin(n, b, parts));
            const int i1 = static_cast<int>(part_begin(n, b + 1, parts));
            for (int i = i0; i < i1; ++i) ++h[(key[identity ? i : src[i]] >> shift) & 255];
        });
        int position = 0;
        for (int digit = 0; digit < 256; ++digit) {
            for (int b = 0; b < parts; ++b) {
                int& slot = hist[static_cast<std::size_t>(b) * 256U + static_cast<std::size_t>(digit)];
                const int count = slot;
                slot = position;
                position += count;
            }
        }
        team.run(parts, [&](int b) {
            int* cursor = hist.data() + static_cast<std::size_t>(b) * 256U;
            const int i0 = static_cast<int>(part_begin(n, b, parts));
            const int i1 = static_cast<int>(part_begin(n, b + 1, parts));
            for (int i = i0; i < i1; ++i) {
                const int row = identity ? i : src[i];
                dst[cursor[(key[row] >> shift) & 255]++] = row;
            }
        });
        std::swap(src, dst);
    }
    if (src != g.perm.data())
        std::memcpy(g.perm.data(), src, sizeof(int) * static_cast<std::size_t>(n));
}

// Level pointers of e from keys that never decrease along the positions.
template <class KeyAt>
inline void fill_level_pointers(int n, int L, KeyAt key_at, int* ptr, const Team& team, int blocks) {
    const int first = key_at(0);
    const int last = key_at(n - 1);
    for (int level = 0; level <= first; ++level) ptr[level] = 0;
    for (int level = last + 1; level <= L; ++level) ptr[level] = n;
    const int parts = std::max(1, std::min(blocks, n));
    team.run(parts, [&](int b) {
        const int i0 = std::max(1, static_cast<int>(part_begin(n, b, parts)));
        const int i1 = static_cast<int>(part_begin(n, b + 1, parts));
        for (int i = i0; i < i1; ++i) {
            const int before = key_at(i - 1);
            const int now = key_at(i);
            for (int level = before + 1; level <= now; ++level) ptr[level] = i;
        }
    });
}

// Weighted fits (reduced_schur_weighted.hpp).
inline double row_weight(const Problem& p, int row) noexcept;
inline void weigh_segments(const Problem& p, Geometry& g, const Team& team, int blocks,
                           std::vector<DoubleDouble>& segment);
inline long long weighted_large_diagonal(Geometry& g, const Transpose& t, int j, const Team& team,
                                         const std::vector<DoubleDouble>& segment, std::vector<char>& partial);
inline void weighted_small_diagonal(Geometry& g, const Team& team, const std::vector<DoubleDouble>& segment,
                                    std::vector<char>& partial);

#if RPCG_RHS_GROUPS
// The diagonal and the grouped RHS check the same controls on each worker.
namespace rhs_groups {
struct Controls {
    unsigned short x87;
    unsigned mxcsr;
    bool valid() const noexcept {
        return (x87 & 0x0c3fU) == 0x003fU && (mxcsr & 0x7f80U) == 0x1f80U;
    }
    bool matches(Controls other) const noexcept { return x87 == other.x87 && mxcsr == other.mxcsr; }
};

inline Controls controls() noexcept {
    Controls fp;
    __asm__ __volatile__("fnstcw %0" : "=m"(fp.x87) : : "memory");
    __asm__ __volatile__("stmxcsr %0" : "=m"(fp.mxcsr) : : "memory");
    fp.mxcsr &= ~0x3fU;  // exclude exception status flags, retain FTZ and DAZ
    return fp;
}
}  // namespace rhs_groups
#endif

#if RPCG_FULL_DIAGONAL
namespace full_diagonal {
// GCC 11.5 in the native plugin forms 1/nl, multiplies it by nlj,
// then fuses the product by (nl - nlj) with the addition. With one
// cell per level nlj is 1. Keep one dependent update per segment.
RPCG_EXACT_FP __attribute__((noinline)) inline double representative(int m, int segments) noexcept {
    RPCG_EXACT_FP_BODY
    const double inverse = 1.0 / static_cast<double>(m);
    const double rest = static_cast<double>(m - 1);
    double sum = 0.0;
    for (int s = 0; s < segments; ++s) sum = std::fma(inverse, rest, sum);
    return sum;
}

// Each segment must have m cells and contain every level. Above a word,
// require increasing codes as well, so no additional workspace is needed.
inline bool complete(const Geometry& g, int j, int m, int first, int end) noexcept {
    const int* const code = g.cc[j];
    if (m <= 64) {
        const auto all = m == 64 ? ~std::uint64_t{0} : (std::uint64_t{1} << m) - 1;
        for (int s = first; s < end; ++s) {
            const int l = g.op_seg[s];
            const int c0 = g.cell_ptr[l], c1 = g.cell_ptr[l + 1];
            if (c1 - c0 != m) return false;
            std::uint64_t seen = 0;
            for (int c = c0; c < c1; ++c) {
                if (static_cast<unsigned>(code[c]) >= static_cast<unsigned>(m)) return false;
                seen |= std::uint64_t{1} << code[c];
            }
            if (seen != all) return false;
        }
    } else {
        for (int s = first; s < end; ++s) {
            const int l = g.op_seg[s];
            const int c0 = g.cell_ptr[l], c1 = g.cell_ptr[l + 1];
            if (c1 - c0 != m) return false;
            for (int c = c0; c < c1; ++c) if (code[c] != c - c0) return false;
        }
    }
    return true;
}

// All admitted effects in the part have the length of its first segment.
// A failed check, including at the last cell, leaves that effect untouched.
// In mixed parts only, mark the first private flag of each completed
// effect with 2 until the other effects have run the original loop.
__attribute__((noinline)) inline int prepare(const Geometry& g, int b, double* sum, char* flag,
                                            rhs_groups::Controls caller) noexcept {
    const int first = g.op_bounds[b], end = g.op_bounds[b + 1];
    if (first == end) return 0;
    const int l = g.op_seg[first];
    const int m = g.cell_ptr[l + 1] - g.cell_ptr[l];
    if (m < 2 || !caller.valid() || !caller.matches(rhs_groups::controls())) return 0;
    int accepted = 0;
    double value = 0.0;
    for (std::size_t q = 0; q < g.small_list.size(); ++q) {
        const int j = g.small_list[q];
        if (g.offset[j + 1] - g.offset[j] != m || !complete(g, j, m, first, end)) continue;
        if (!accepted) value = representative(m, end - first);
        const int base = g.small_offset[q];
        std::fill_n(sum + base, m, value);
        std::fill_n(flag + base, m, char{1});
        ++accepted;
    }
    if (accepted && accepted != static_cast<int>(g.small_list.size()))
        for (int base : g.small_offset) if (flag[base]) flag[base] = 2;
    return accepted;
}

inline void trace(const Geometry& g, bool requested, long long used, long long cells) noexcept {
    long long parts = 0;
    for (std::size_t i = 1; i < g.op_bounds.size(); ++i)
        parts += g.op_bounds[i] != g.op_bounds[i - 1];
    const int effects = static_cast<int>(g.small_list.size());
    const long long eligible = g.merged || g.mult ? 0 : parts * effects;
    const long long total = g.merged || g.mult ? 0 : g.C_op * effects;
    std::fprintf(stderr, "xhdfe reduced_pcg event=full_diagonal requested=%d used=%d merged=%d nonempty_parts=%lld "
                 "effects=%d eligible_pairs=%lld used_pairs=%lld refused_pairs=%lld "
                 "eligible_cells=%lld used_cells=%lld refused_cells=%lld\n",
                 requested, used != 0, g.merged, parts, effects, eligible, used, eligible - used, total, cells, total - cells);
}
}  // namespace full_diagonal
#endif

inline Decline build_geometry(const Problem& p, const Config& cfg, const Team& team, int lanes,
                              Geometry& g, std::size_t* bytes_out, Report* report = nullptr) {
    const int n = p.n;
    const int B = std::max(1, cfg.blocks);
    g.n = n;
    g.k = p.k;
    g.e = p.eliminated;
    g.nb = p.k - 1;
    g.L = p.levels[g.e];
    // Point 19 (17nov2026): the reduced vector is indexed by int throughout the
    // tier, so the levels of the effects that are not eliminated must sum to at
    // most INT_MAX. The sum is formed in 64 bits before g.offset and g.m (and the
    // admission below) read it; one that does not fit declines the attempt
    // (Decline::Input) before anything is allocated, and the caller runs its
    // chain. Every sum that fits is formed exactly as before.
    long long reduced_levels = 0;
    for (int b = 0; b < p.k; ++b)
        if (b != g.e) reduced_levels += p.levels[b];
    if (reduced_levels > static_cast<long long>(std::numeric_limits<int>::max())) return Decline::Input;
    g.offset.assign(1, 0);
    for (int b = 0; b < p.k; ++b) {
        if (b == g.e) continue;
        g.remaining.push_back(b);
        g.offset.push_back(g.offset.back() + p.levels[b]);
    }
    g.m = g.offset.back();
    const int* key = p.codes[g.e];

    {
        const int parts = std::max(1, std::min(B, n));
        std::vector<char> ok(static_cast<std::size_t>(parts), 1);
        team.run(parts, [&](int b) {
            const int i0 = std::max(1, static_cast<int>(part_begin(n, b, parts)));
            const int i1 = static_cast<int>(part_begin(n, b + 1, parts));
            char good = 1;
            for (int i = i0; i < i1; ++i) good = static_cast<char>(good & (key[i - 1] <= key[i]));
            ok[static_cast<std::size_t>(b)] = good;
        });
        g.sorted = std::all_of(ok.begin(), ok.end(), [](char v) { return v != 0; });
    }

    // Admission from shapes, with the merge assumed possible.
    *bytes_out = memory_bound(p, g, cfg, cfg.force_merge != 0, lanes);
    if (*bytes_out > cfg.memory_budget) return Decline::Memory;

    if (!g.sorted) radix_by_eliminated(p, g, team, B);
    g.row_ptr.allocate(static_cast<std::size_t>(g.L) + 1U);
    if (g.sorted) {
        fill_level_pointers(n, g.L, [&](int i) { return key[i]; }, g.row_ptr.data(), team, B);
    } else {
        const int* perm = g.perm.data();
        fill_level_pointers(n, g.L, [&](int i) { return key[perm[i]]; }, g.row_ptr.data(), team, B);
    }
    int max_rows = 1;
    {
        const int parts = std::max(1, std::min(B, g.L));
        std::vector<int> widest(static_cast<std::size_t>(parts), 1);
        team.run(parts, [&](int b) {
            int w = 1;
            const int l1 = static_cast<int>(part_begin(g.L, b + 1, parts));
            for (int l = static_cast<int>(part_begin(g.L, b, parts)); l < l1; ++l) w = std::max(w, rows_of(g, l));
            widest[static_cast<std::size_t>(b)] = w;
        });
        for (int w : widest) max_rows = std::max(max_rows, w);
    }
    g.row_bounds = balanced_bounds(g.row_ptr.data(), g.L, B);
    const int row_parts = static_cast<int>(g.row_bounds.size()) - 1;

    // Merge when a deterministic sample of segments (one in `stride`)
    // projects at most merge_threshold * N cells.
    bool merge = cfg.force_merge == 1;
    if (cfg.force_merge == -1) {
        // The sampled segments (one in `stride`) in B fixed ranges on the team
        // (30nov2026; one loop before): integer counts, so the decision is the
        // loop's. Each range sorts in its own slice of scratch, as long as its
        // widest sampled segment (at most n ints in all), allocated before the
        // region.
        const int stride = std::max(1, cfg.merge_sample_stride);
        const int samples = g.L > 0 ? (g.L - 1) / stride + 1 : 0;
        const int sample_parts = std::max(1, std::min(B, samples));
        std::vector<std::size_t> slice(static_cast<std::size_t>(sample_parts) + 1U, 0);
        for (int b = 0; b < sample_parts; ++b) {
            int widest = 0;
            const int s1 = static_cast<int>(part_begin(samples, b + 1, sample_parts));
            for (int s = static_cast<int>(part_begin(samples, b, sample_parts)); s < s1; ++s)
                widest = std::max(widest, rows_of(g, s * stride));
            slice[static_cast<std::size_t>(b) + 1U] = slice[static_cast<std::size_t>(b)] + static_cast<std::size_t>(widest);
        }
        std::vector<int> scratch(std::max<std::size_t>(1U, slice[static_cast<std::size_t>(sample_parts)]));
        std::vector<long long> part_rows(static_cast<std::size_t>(sample_parts), 0), part_cells(static_cast<std::size_t>(sample_parts), 0);
        team.run(sample_parts, [&](int b) {
            int* own = scratch.data() + slice[static_cast<std::size_t>(b)];
            long long rows = 0, cells = 0;
            const int s1 = static_cast<int>(part_begin(samples, b + 1, sample_parts));
            for (int s = static_cast<int>(part_begin(samples, b, sample_parts)); s < s1; ++s) {
                const int l = s * stride;
                if (rows_of(g, l) == 0) continue;
                rows += rows_of(g, l);
                cells += sort_segment_tuples(p, g, l, own);
            }
            part_rows[static_cast<std::size_t>(b)] = rows;
            part_cells[static_cast<std::size_t>(b)] = cells;
        });
        long long sampled_rows = 0, sampled_cells = 0;
        for (int b = 0; b < sample_parts; ++b) {
            sampled_rows += part_rows[static_cast<std::size_t>(b)];
            sampled_cells += part_cells[static_cast<std::size_t>(b)];
        }
        merge = sampled_rows > 0 && static_cast<long double>(sampled_cells) <=
                                        static_cast<long double>(cfg.merge_threshold) * sampled_rows;
    }
    g.merged = merge;
    g.copied = merge || !g.sorted;

    // Cells, and the number of distinct cells of each segment.
    g.cc.assign(static_cast<std::size_t>(g.nb), nullptr);
    // Every entry is written by one of the two passes below (each covers all
    // segments), so the array is not zeroed in series first (30nov2026).
    std::unique_ptr<int[]> distinct(new int[std::max<std::size_t>(1U, static_cast<std::size_t>(g.L))]);
    if (merge) {
        // Scratch of the segment sorts: one slice per block of segments, as
        // long as the block's largest segment, so at most n ints in all and the
        // same for every team and schedule; allocated before the parallel
        // regions and kept for both passes. Scratch only: the sorts, and so
        // every bit downstream, do not depend on where it lives.
        std::vector<std::size_t> slice(static_cast<std::size_t>(row_parts) + 1U, 0);
        for (int b = 0; b < row_parts; ++b) {
            int widest = 0;
            for (int l = g.row_bounds[static_cast<std::size_t>(b)];
                 l < g.row_bounds[static_cast<std::size_t>(b) + 1U]; ++l)
                widest = std::max(widest, rows_of(g, l));
            slice[static_cast<std::size_t>(b) + 1U] = slice[static_cast<std::size_t>(b)] + static_cast<std::size_t>(widest);
        }
        Buffer<int> scratch;
        scratch.allocate(slice[static_cast<std::size_t>(row_parts)]);
        team.run(row_parts, [&](int b) {
            int* s = scratch.data() + slice[static_cast<std::size_t>(b)];
            for (int l = g.row_bounds[static_cast<std::size_t>(b)];
                 l < g.row_bounds[static_cast<std::size_t>(b) + 1U]; ++l)
                distinct[static_cast<std::size_t>(l)] = sort_segment_tuples(p, g, l, s);
        });
        g.cell_ptr_own.allocate(static_cast<std::size_t>(g.L) + 1U);
        g.cell_ptr_own[0] = 0;
        for (int l = 0; l < g.L; ++l)
            g.cell_ptr_own[static_cast<std::size_t>(l) + 1U] =
                g.cell_ptr_own[static_cast<std::size_t>(l)] + distinct[static_cast<std::size_t>(l)];
        g.C = g.cell_ptr_own[static_cast<std::size_t>(g.L)];
        g.cell_code_own.resize(static_cast<std::size_t>(g.nb));
        for (int j = 0; j < g.nb; ++j)
            g.cell_code_own[static_cast<std::size_t>(j)].allocate(static_cast<std::size_t>(g.C));
        g.mult_own.allocate(static_cast<std::size_t>(g.C));
        if (p.weights != nullptr) g.cw_own.allocate(static_cast<std::size_t>(g.C));
        team.run(row_parts, [&](int b) {
            int* s = scratch.data() + slice[static_cast<std::size_t>(b)];
            for (int l = g.row_bounds[static_cast<std::size_t>(b)];
                 l < g.row_bounds[static_cast<std::size_t>(b) + 1U]; ++l) {
                const int rows = rows_of(g, l);
                if (rows == 0) continue;
                sort_segment_tuples(p, g, l, s);
                int c = g.cell_ptr_own[static_cast<std::size_t>(l)];
                int count = 1;
                for (int i = 1; i <= rows; ++i) {
                    if (i < rows && same_tuple(p, g, s[i - 1], s[i])) {
                        ++count;
                        continue;
                    }
                    for (int j = 0; j < g.nb; ++j)
                        g.cell_code_own[static_cast<std::size_t>(j)][static_cast<std::size_t>(c)] =
                            p.codes[g.remaining[static_cast<std::size_t>(j)]][s[i - 1]];
                    g.mult_own[static_cast<std::size_t>(c)] = count;
                    if (p.weights != nullptr) {
                        DoubleDouble mass;
                        for (int a = i - count; a < i; ++a) dd_add(mass, row_weight(p, s[a]), 0.0);
                        g.cw_own[static_cast<std::size_t>(c)] = mass.hi;
                    }
                    ++c;
                    count = 1;
                }
            }
        });
        g.cell_ptr = g.cell_ptr_own.data();
        g.mult = g.mult_own.data();
        for (int j = 0; j < g.nb; ++j)
            g.cc[static_cast<std::size_t>(j)] = g.cell_code_own[static_cast<std::size_t>(j)].data();
    } else {
        g.cell_ptr = g.row_ptr.data();
        g.C = n;
        if (g.copied) {
            g.cell_code_own.resize(static_cast<std::size_t>(g.nb));
            for (int j = 0; j < g.nb; ++j)
                g.cell_code_own[static_cast<std::size_t>(j)].allocate(static_cast<std::size_t>(n));
            const int parts = std::max(1, std::min(B, n));
            team.run(parts, [&](int b) {
                const int i0 = static_cast<int>(part_begin(n, b, parts));
                const int i1 = static_cast<int>(part_begin(n, b + 1, parts));
                for (int j = 0; j < g.nb; ++j) {
                    const int* codes = p.codes[g.remaining[static_cast<std::size_t>(j)]];
                    int* out = g.cell_code_own[static_cast<std::size_t>(j)].data();
                    for (int i = i0; i < i1; ++i) out[i] = codes[g.perm[static_cast<std::size_t>(i)]];
                }
            });
            for (int j = 0; j < g.nb; ++j)
                g.cc[static_cast<std::size_t>(j)] = g.cell_code_own[static_cast<std::size_t>(j)].data();
        } else {
            for (int j = 0; j < g.nb; ++j)
                g.cc[static_cast<std::size_t>(j)] = p.codes[g.remaining[static_cast<std::size_t>(j)]];
        }
        // A segment whose cells all carry one tuple contributes nothing.
        team.run(row_parts, [&](int b) {
            for (int l = g.row_bounds[static_cast<std::size_t>(b)];
                 l < g.row_bounds[static_cast<std::size_t>(b) + 1U]; ++l) {
                const int c0 = g.cell_ptr[l], c1 = g.cell_ptr[l + 1];
                int many = 0;
                for (int c = c0 + 1; c < c1 && many == 0; ++c)
                    for (int j = 0; j < g.nb && many == 0; ++j)
                        many = g.cc[static_cast<std::size_t>(j)][c] != g.cc[static_cast<std::size_t>(j)][c0];
                distinct[static_cast<std::size_t>(l)] = c1 > c0 ? 1 + many : 0;
            }
        });
    }

    // Operator segments and the partitions over them.
    // The list of operator segments and the prefix of their cells in B fixed
    // ranges of segments on the team (30nov2026; serial loops before): integer
    // counts and sums, so the same list, prefix and bounds.
    g.L_op = 0;
    {
        const int parts = std::max(1, std::min(B, g.L));
        std::vector<int> first_op(static_cast<std::size_t>(parts) + 1U, 0);
        std::vector<long long> first_cell(static_cast<std::size_t>(parts) + 1U, 0);
        team.run(parts, [&](int b) {
            int count = 0;
            long long cells = 0;
            const int l1 = static_cast<int>(part_begin(g.L, b + 1, parts));
            for (int l = static_cast<int>(part_begin(g.L, b, parts)); l < l1; ++l)
                if (distinct[static_cast<std::size_t>(l)] >= 2) {
                    ++count;
                    cells += g.cell_ptr[l + 1] - g.cell_ptr[l];
                }
            first_op[static_cast<std::size_t>(b) + 1U] = count;
            first_cell[static_cast<std::size_t>(b) + 1U] = cells;
        });
        for (int b = 0; b < parts; ++b) {
            first_op[static_cast<std::size_t>(b) + 1U] += first_op[static_cast<std::size_t>(b)];
            first_cell[static_cast<std::size_t>(b) + 1U] += first_cell[static_cast<std::size_t>(b)];
        }
        g.L_op = first_op[static_cast<std::size_t>(parts)];
        g.op_seg.allocate(static_cast<std::size_t>(g.L_op));
        std::unique_ptr<int[]> prefix(new int[static_cast<std::size_t>(g.L_op) + 1U]);
        prefix[0] = 0;
        team.run(parts, [&](int b) {
            int s = first_op[static_cast<std::size_t>(b)];
            long long reached = first_cell[static_cast<std::size_t>(b)];
            const int l1 = static_cast<int>(part_begin(g.L, b + 1, parts));
            for (int l = static_cast<int>(part_begin(g.L, b, parts)); l < l1; ++l)
                if (distinct[static_cast<std::size_t>(l)] >= 2) {
                    g.op_seg[static_cast<std::size_t>(s)] = l;
                    reached += g.cell_ptr[l + 1] - g.cell_ptr[l];
                    prefix[static_cast<std::size_t>(s) + 1U] = static_cast<int>(reached);
                    ++s;
                }
        });
        g.C_op = prefix[static_cast<std::size_t>(g.L_op)];
        g.op_bounds = balanced_bounds(prefix.get(), g.L_op, B);
        g.all_bounds = balanced_bounds(g.cell_ptr, g.L, B);
    }
    const int op_parts = static_cast<int>(g.op_bounds.size()) - 1;

    g.seg_inv.allocate(static_cast<std::size_t>(g.L));
    {
        const int parts = std::max(1, std::min(B, g.L));
        team.run(parts, [&](int b) {
            const int l1 = static_cast<int>(part_begin(g.L, b + 1, parts));
            for (int l = static_cast<int>(part_begin(g.L, b, parts)); l < l1; ++l)
                g.seg_inv[static_cast<std::size_t>(l)] = rows_of(g, l) > 0 ? 1.0 / static_cast<double>(rows_of(g, l)) : 0.0;
        });
    }
    std::vector<DoubleDouble> segment_mass;
    if (p.weights != nullptr) weigh_segments(p, g, team, B, segment_mass);  // seg_inv becomes 1/W_l

    g.large.assign(static_cast<std::size_t>(g.nb), 0);
    g.tr.resize(static_cast<std::size_t>(g.nb));
    for (int j = 0; j < g.nb; ++j) {
        const int mj = p.levels[g.remaining[static_cast<std::size_t>(j)]];
        const bool large = is_large(mj, g.nb, static_cast<long double>(g.C), B, cfg.force_effect_class);
        g.large[static_cast<std::size_t>(j)] = large ? 1 : 0;
        if (!large) {
            g.small_list.push_back(j);
            g.small_offset.push_back(g.small_levels);
            for (int lev = 0; lev < mj; ++lev) g.small_target.push_back(g.offset[static_cast<std::size_t>(j)] + lev);
            g.small_levels += mj;
        }
    }

    if ((cfg.split_short || cfg.auto_ssor) && cfg.chat_stop > 0.0 && p.weights == nullptr && !g.merged && g.nb == 2 &&
        g.large[0] + g.large[1] == 1) {
        const int short_pos = g.large[0] ? 1 : 0;
        const int levels = p.levels[g.remaining[static_cast<std::size_t>(short_pos)]];
        const int large_levels = p.levels[g.remaining[static_cast<std::size_t>(1 - short_pos)]];
        if (levels >= 2 && levels <= (cfg.use_ssor ? kSsorMaxShort : kSplitMaxShort) &&
            (cfg.split_short || large_levels >= kAutoSsorMinLarge))
            g.split_large = 1 - short_pos;
    }
    // The automatic SSOR of a weighted fit, or of one with several short effects.
    if (cfg.auto_ssor && cfg.chat_stop > 0.0 && cfg.weighted_passes == 1 && g.split_large < 0 &&
        (p.weights != nullptr || g.nb > 2) && g.nb <= kGraphEffects && g.small_levels >= 2 &&
        g.small_levels <= kSsorMaxShort && static_cast<int>(g.small_list.size()) + 1 == g.nb) {
        const int pos = static_cast<int>(std::find(g.large.begin(), g.large.end(), 1) - g.large.begin());
        if (p.levels[g.remaining[static_cast<std::size_t>(pos)]] >= kAutoSsorMinLarge) g.graph_large = pos;
    }

    g.diag.allocate(static_cast<std::size_t>(g.m));
    g.diag.zero();
    std::vector<char> partial(static_cast<std::size_t>(std::max(1, g.m)), 0);

    // Transposes of the large effects, their work items and their diagonal.
    const int item_size = static_cast<int>(std::max<long long>(1024, g.C_op / (4LL * B) + 1));
    for (int j = 0; j < g.nb; ++j) {
        if (!g.large[static_cast<std::size_t>(j)]) continue;
        Transpose& t = g.tr[static_cast<std::size_t>(j)];
        const int mj = p.levels[g.remaining[static_cast<std::size_t>(j)]];
        const int* code = g.cc[static_cast<std::size_t>(j)];
        // Each block zeroes its own counters on the team (30nov2026; the array
        // was value-initialised in series before).
        std::unique_ptr<int[]> cursor(new int[std::max<std::size_t>(1U, static_cast<std::size_t>(op_parts) * static_cast<std::size_t>(mj))]);
        team.run(op_parts, [&](int b) {
            int* cnt = cursor.get() + static_cast<std::size_t>(b) * static_cast<std::size_t>(mj);
            std::fill(cnt, cnt + mj, 0);
            for (int s = g.op_bounds[static_cast<std::size_t>(b)]; s < g.op_bounds[static_cast<std::size_t>(b) + 1U]; ++s) {
                const int l = g.op_seg[static_cast<std::size_t>(s)];
                for (int c = g.cell_ptr[l]; c < g.cell_ptr[l + 1]; ++c) ++cnt[code[c]];
            }
        });
        t.ptr.allocate(static_cast<std::size_t>(mj) + 1U);
        t.ptr[0] = 0;
        const int level_units = (mj + kVectorUnit - 1) / kVectorUnit;
        // Each level's count over the blocks on the team, then their prefix
        // (integers: the loop's pointers; 30nov2026).
        team.run(level_units, [&](int unit) {
            const int lv1 = std::min(mj, (unit + 1) * kVectorUnit);
            for (int lev = unit * kVectorUnit; lev < lv1; ++lev) {
                int total = 0;
                for (int b = 0; b < op_parts; ++b)
                    total += cursor[static_cast<std::size_t>(b) * static_cast<std::size_t>(mj) + static_cast<std::size_t>(lev)];
                t.ptr[static_cast<std::size_t>(lev) + 1U] = total;
            }
        });
        for (int lev = 0; lev < mj; ++lev) t.ptr[static_cast<std::size_t>(lev) + 1U] += t.ptr[static_cast<std::size_t>(lev)];
        team.run(level_units, [&](int unit) {
            const int lv1 = std::min(mj, (unit + 1) * kVectorUnit);
            for (int lev = unit * kVectorUnit; lev < lv1; ++lev) {
                int position = t.ptr[static_cast<std::size_t>(lev)];
                for (int b = 0; b < op_parts; ++b) {
                    int& slot = cursor.get()[static_cast<std::size_t>(b) * static_cast<std::size_t>(mj) + static_cast<std::size_t>(lev)];
                    const int count = slot;
                    slot = position;
                    position += count;
                }
            }
        });
        const std::size_t entries = static_cast<std::size_t>(t.ptr[static_cast<std::size_t>(mj)]);
        t.seg.allocate(entries);
        t.other.resize(static_cast<std::size_t>(g.nb));
        for (int jj = 0; jj < g.nb; ++jj)
            if (jj != j) t.other[static_cast<std::size_t>(jj)].allocate(entries);
        t.has_mult = g.mult != nullptr;
        if (t.has_mult) t.mult.allocate(entries);
        if (g.cw != nullptr) t.cw.allocate(entries);
        // The fresh entry arrays first touched in order on the team before the
        // scatter writes them in the order of the cells (30nov2026): a
        // request ahead is dropped on a page not yet mapped, and the faults
        // then come one at a time from every worker. The scatter overwrites
        // every entry.
        {
            const int touch_parts = std::max(1, std::min(B, static_cast<int>(std::min<std::size_t>(entries, 1U << 30))));
            team.run(touch_parts, [&](int b) {
                const std::size_t e0 = static_cast<std::size_t>(part_begin(static_cast<long long>(entries), b, touch_parts));
                const std::size_t e1 = static_cast<std::size_t>(part_begin(static_cast<long long>(entries), b + 1, touch_parts));
                std::memset(static_cast<void*>(t.seg.data() + e0), 0, (e1 - e0) * sizeof(int));
                for (int jj = 0; jj < g.nb; ++jj)
                    if (jj != j)
                        std::memset(static_cast<void*>(t.other[static_cast<std::size_t>(jj)].data() + e0), 0, (e1 - e0) * sizeof(int));
                if (t.has_mult) std::memset(static_cast<void*>(t.mult.data() + e0), 0, (e1 - e0) * sizeof(int));
                if (g.cw != nullptr) std::memset(static_cast<void*>(t.cw.data() + e0), 0, (e1 - e0) * sizeof(double));
            });
        }
        // The entries a cell `ahead` on will write, requested before (their
        // cursor two `ahead` on): it changes no position (30nov2026).
        const int ahead = cfg.prefetch_cells;
        const long long look_end = static_cast<long long>(g.C) - 2LL * ahead;
        team.run(op_parts, [&](int b) {
            int* cur = cursor.get() + static_cast<std::size_t>(b) * static_cast<std::size_t>(mj);
            for (int s = g.op_bounds[static_cast<std::size_t>(b)]; s < g.op_bounds[static_cast<std::size_t>(b) + 1U]; ++s) {
                const int l = g.op_seg[static_cast<std::size_t>(s)];
                for (int c = g.cell_ptr[l]; c < g.cell_ptr[l + 1]; ++c) {
#if defined(__GNUC__) || defined(__clang__)
                    if (ahead > 0 && c < look_end) {
                        __builtin_prefetch(cur + code[c + 2 * ahead], 1, 3);
                        const std::size_t next = static_cast<std::size_t>(cur[code[c + ahead]]);
                        if (next < entries) {
                            __builtin_prefetch(t.seg.data() + next, 1, 3);
                            for (int jj = 0; jj < g.nb; ++jj)
                                if (jj != j) __builtin_prefetch(t.other[static_cast<std::size_t>(jj)].data() + next, 1, 3);
                        }
                    }
#endif
                    const std::size_t pos = static_cast<std::size_t>(cur[code[c]]++);
                    t.seg[pos] = l;
                    for (int jj = 0; jj < g.nb; ++jj)
                        if (jj != j) t.other[static_cast<std::size_t>(jj)][pos] = g.cc[static_cast<std::size_t>(jj)][c];
                    if (t.has_mult) t.mult[pos] = g.mult[c];
                    if (g.cw != nullptr) t.cw[pos] = g.cw[c];
                }
            }
        });
        // The items of each level (runs of item_size entries) on the team: their
        // number per level, its prefix, then each level's items in place
        // (30nov2026; push_back over the levels before). The same items.
        t.item_ptr.allocate(static_cast<std::size_t>(mj) + 1U);
        t.item_ptr[0] = 0;
        team.run(level_units, [&](int unit) {
            const int lv1 = std::min(mj, (unit + 1) * kVectorUnit);
            for (int lev = unit * kVectorUnit; lev < lv1; ++lev) {
                const int len = t.ptr[static_cast<std::size_t>(lev) + 1U] - t.ptr[static_cast<std::size_t>(lev)];
                t.item_ptr[static_cast<std::size_t>(lev) + 1U] = len > 0 ? (len - 1) / item_size + 1 : 0;
            }
        });
        for (int lev = 0; lev < mj; ++lev)
            t.item_ptr[static_cast<std::size_t>(lev) + 1U] += t.item_ptr[static_cast<std::size_t>(lev)];
        t.items = t.item_ptr[static_cast<std::size_t>(mj)];
        const std::size_t items = static_cast<std::size_t>(t.items);
        t.item_level.allocate(items);
        t.item_begin.allocate(items);
        t.item_end.allocate(items);
        team.run(level_units, [&](int unit) {
            const int lv1 = std::min(mj, (unit + 1) * kVectorUnit);
            for (int lev = unit * kVectorUnit; lev < lv1; ++lev) {
                std::size_t it = static_cast<std::size_t>(t.item_ptr[static_cast<std::size_t>(lev)]);
                const int e1 = t.ptr[static_cast<std::size_t>(lev) + 1U];
                for (int a = t.ptr[static_cast<std::size_t>(lev)]; a < e1; a += item_size, ++it) {
                    t.item_level[it] = lev;
                    t.item_begin[it] = a;
                    t.item_end[it] = std::min(e1, a + item_size);
                }
            }
        });
        // Blocks of items balanced by entries, the units of phase B: a level
        // list is one item (or a few), so one unit per item would cost one
        // dispatch per level of the effect.
        {
            std::vector<int> prefix(items + 1U, 0);
            for (std::size_t it = 0; it < items; ++it)
                prefix[it + 1U] = prefix[it] + (t.item_end[it] - t.item_begin[it]);
            t.item_blocks = balanced_bounds(prefix.data(), t.items, 8 * B);
        }
        // S_jj = sum_l n_lj (n_l - n_lj) / n_l: n_lj aggregates the run of
        // entries of segment l inside the list of level j before squaring.
        const int off = g.offset[static_cast<std::size_t>(j)];
        if (g.cw != nullptr) {
            const long long pairs = weighted_large_diagonal(g, t, j, team, segment_mass, partial);
            if (j == g.graph_large) g.split_pair_cells = pairs;
            continue;
        }
        // A run with n_lj < n_l is one cell of the two-effect operator.
        // Tally it only for the split; the ordinary diagonal has the same sums.
        std::atomic<long long> total_pairs{0};
        auto diagonal = [&](auto tally) {
            constexpr bool count_pairs = decltype(tally)::value;
            team.run(level_units, [&](int unit) {
                long long pair_cells = 0;
                const int lv1 = std::min(mj, (unit + 1) * kVectorUnit);
                for (int lev = unit * kVectorUnit; lev < lv1; ++lev) {
                    double sum = 0.0;
                    char nonzero = 0;
                    int a = t.ptr[static_cast<std::size_t>(lev)];
                    const int e1 = t.ptr[static_cast<std::size_t>(lev) + 1U];
                    while (a < e1) {
                        const int l = t.seg[static_cast<std::size_t>(a)];
                        long long nlj = 0;
                        while (a < e1 && t.seg[static_cast<std::size_t>(a)] == l) {
                            nlj += t.has_mult ? t.mult[static_cast<std::size_t>(a)] : 1;
                            ++a;
                        }
                        const long long nl = rows_of(g, l);
                        if (nlj < nl) {
                            if constexpr (count_pairs) ++pair_cells;
                            nonzero = 1;
                            sum += static_cast<double>(nlj) * static_cast<double>(nl - nlj) / static_cast<double>(nl);
                        }
                    }
                    g.diag[static_cast<std::size_t>(off + lev)] = sum;
                    partial[static_cast<std::size_t>(off + lev)] = nonzero;
                }
                if constexpr (count_pairs) total_pairs.fetch_add(pair_cells, std::memory_order_relaxed);
            });
        };
        if (j == g.split_large || j == g.graph_large) {
            diagonal(std::true_type{});
            g.split_pair_cells = total_pairs.load(std::memory_order_relaxed);
        } else {
            diagonal(std::false_type{});
        }
    }

    // Diagonal of the small effects, per block of operator segments, levels
    // aggregated inside each segment before squaring; blocks added in order.
#if RPCG_FULL_DIAGONAL
    long long full_pairs = 0, full_cells = 0;
#endif
    ProfileLaps diagonal_laps(cfg.profile_setup && report != nullptr && g.small_levels > 0);
    if (g.small_levels > 0 && g.cw != nullptr) {
        weighted_small_diagonal(g, team, segment_mass, partial);
    } else if (g.small_levels > 0) {
        const std::size_t width = static_cast<std::size_t>(g.small_levels);
        std::vector<double> block_sum(static_cast<std::size_t>(op_parts) * width, 0.0);
        std::vector<char> block_flag(static_cast<std::size_t>(op_parts) * width, 0);
        std::vector<long long> counter(static_cast<std::size_t>(op_parts) * width, 0);
#if RPCG_FULL_DIAGONAL
        const bool check_full = cfg.full_diagonal && !g.merged && !g.mult;
        const auto caller = check_full ? rhs_groups::controls() : rhs_groups::Controls{};
        std::atomic<long long> used_pairs{0}, used_cells{0};
#endif
        team.run(op_parts, [&](int b) {
            double* sum = block_sum.data() + static_cast<std::size_t>(b) * width;
            char* flag = block_flag.data() + static_cast<std::size_t>(b) * width;
            long long* cnt = counter.data() + static_cast<std::size_t>(b) * width;
#if RPCG_FULL_DIAGONAL
            bool mixed = false;
            if (check_full) {
                const int done = full_diagonal::prepare(g, b, sum, flag, caller);
                if (done) {
                    used_pairs.fetch_add(done, std::memory_order_relaxed);
                    if (cfg.full_diagonal_trace) {
                        const int first = g.op_bounds[b];
                        const long long count = static_cast<long long>(g.op_bounds[b + 1] - first) * rows_of(g, g.op_seg[first]);
                        used_cells.fetch_add(count * done, std::memory_order_relaxed);
                    }
                    if (done == static_cast<int>(g.small_list.size())) return;
                    mixed = true;
                }
            }
#endif
            for (int s = g.op_bounds[static_cast<std::size_t>(b)]; s < g.op_bounds[static_cast<std::size_t>(b) + 1U]; ++s) {
                const int l = g.op_seg[static_cast<std::size_t>(s)];
                const long long nl = rows_of(g, l);
                for (std::size_t q = 0; q < g.small_list.size(); ++q) {
                    const int j = g.small_list[q];
                    const int base = g.small_offset[q];
#if RPCG_FULL_DIAGONAL
                    if (mixed && flag[base] == 2) continue;
#endif
                    for (int c = g.cell_ptr[l]; c < g.cell_ptr[l + 1]; ++c)
                        cnt[base + g.cc[static_cast<std::size_t>(j)][c]] += g.mult != nullptr ? g.mult[c] : 1;
                    for (int c = g.cell_ptr[l]; c < g.cell_ptr[l + 1]; ++c) {
                        const int idx = base + g.cc[static_cast<std::size_t>(j)][c];
                        const long long nlj = cnt[idx];
                        if (nlj == 0) continue;  // already taken from this segment
                        if (nlj < nl) {
                            flag[idx] = 1;
                            sum[idx] += static_cast<double>(nlj) * static_cast<double>(nl - nlj) / static_cast<double>(nl);
                        }
                        cnt[idx] = 0;
                    }
                }
            }
#if RPCG_FULL_DIAGONAL
            if (mixed) for (int base : g.small_offset) if (flag[base] == 2) flag[base] = 1;
#endif
        });
#if RPCG_FULL_DIAGONAL
        full_pairs = used_pairs.load(std::memory_order_relaxed);
        full_cells = used_cells.load(std::memory_order_relaxed);
        if (report) report->full_diagonal_used = full_pairs != 0;
#endif
        for (int idx = 0; idx < g.small_levels; ++idx) {
            double sum = 0.0;
            char nonzero = 0;
            for (int b = 0; b < op_parts; ++b) {
                sum += block_sum[static_cast<std::size_t>(b) * width + static_cast<std::size_t>(idx)];
                nonzero = static_cast<char>(nonzero | block_flag[static_cast<std::size_t>(b) * width + static_cast<std::size_t>(idx)]);
            }
            const int target = g.small_target[static_cast<std::size_t>(idx)];
            g.diag[static_cast<std::size_t>(target)] = sum;
            partial[static_cast<std::size_t>(target)] = nonzero;
        }
    }
    if (report) diagonal_laps.lap(report->small_diagonal_seconds);
#if RPCG_FULL_DIAGONAL
    if (cfg.full_diagonal_trace && !g.cw)
        full_diagonal::trace(g, cfg.full_diagonal, full_pairs, full_cells);
#endif
    // Exact integer test: S_jj = 0 iff every segment touching j lies in j.
    g.minv.allocate(static_cast<std::size_t>(g.m));
    for (int i = 0; i < g.m; ++i)
        g.minv[static_cast<std::size_t>(i)] =
            partial[static_cast<std::size_t>(i)] != 0 ? 1.0 / g.diag[static_cast<std::size_t>(i)] : 0.0;
    if (p.weights != nullptr)
        for (int i = 0; i < g.m; ++i)
            if (partial[static_cast<std::size_t>(i)] == 2) return Decline::Weights;  // level_state
    return Decline::None;
}

// ---------------------------------------------------------------------------
// Solver for one group of W lanes.

struct Split;
struct Ssor;

#if RPCG_SHORT_INTERVALS
constexpr int kIntervalMaxShort = 256;
struct ShortInterval { std::uint16_t begin, end; };  // [begin,end)
struct ShortIntervals {
    Buffer<int> ptr;                  // first interval of each operator segment
    Buffer<ShortInterval> ranges;
    Buffer<int> counts;               // number of cells containing each level
};
#endif

#if defined(XHDFE_PAIRED_TILES) && defined(XHDFE_PERIODIC_AVX2) && defined(XHDFE_PERIODIC_RESIDUAL) &&     defined(XHDFE_TIER_FUSED_GRAM) && RPCG_DIRECT_BAND && RPCG_GROUNDED_BAND && RPCG_PERIODIC_VERIFICATION &&     RPCG_HINTED_SEGMENT_KERNEL && defined(XHDFE_PERIODIC_PCG_SEARCH) && defined(_WIN64) &&     defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
#define RPCG_PAIRED_STATE 1
#include "paired_tiles_state.hpp"
#else
#define RPCG_PAIRED_STATE 0
#endif

#if RPCG_REDUCED_ORIGIN
#include "reduced_schur_origin.hpp"
#endif

struct Work {
#if RPCG_REDUCED_ORIGIN
    std::unique_ptr<ReducedOriginPlan> origin_plan;
#endif
#if RPCG_PAIRED_STATE
    PairedTilesState paired;
#endif
    Buffer<double> g;        // m * W
    Buffer<double> arena;    // W * (4m + L): x, r, p, q, T; private blocks of the RHS pass
    Buffer<double> vbar;     // L * W: level means of v, rounded (hi)
    Buffer<double> corr;     // L * W: mean of (v - hi) per level, then that minus the mean of D2 x
    Buffer<double> priv;     // op_parts * small_levels * W
    std::vector<Buffer<double>> partials;  // per large effect: items * W
    Buffer<double> units;    // vector units * 8 * W
    Buffer<double> stats;    // row parts * kStats * W
    int prefetch_cells = 0;  // Config::prefetch_cells of the solve (0: the loop of 2.34.1)
    bool fixed_loops = false;  // Config::fixed_loops, in the builds that offer it
    long long hinted_applies = 0;  // applies whose segment pass went through hinted_segment_part
    bool single_small_three_rhs = false;
#if RPCG_LINUX_CYCLIC
    bool pair_pass = false;
    long long pair_products = 0;
    int balanced = 0;
    int balanced_rhs = 0;
    bool balanced_audit = false;
    long long balanced_products = 0;
#endif
    long long single_small_applies = 0;
    double lane_step[8] = {};  // Lane::step and the stop of the lanes of the last group solved
    Stop lane_stop[8] = {};
    double lane_reach[8] = {};  // Config::weighted_passes: the largest |x| of these lanes in the passes so far, and the
    double lane_least[8] = {};  // size below which what is left of their columns no longer counts (weighted_scales)
#if RPCG_SHORT_INTERVALS
    ShortIntervals intervals;
#endif
    // Blocks of hinted_segment_part when the CPU solve() chose finer ones
    // (Config::apply_fine) and sized `priv` for them; null: g.op_bounds. Kept
    // here and not in the Geometry, which the CUDA controller shares and counts:
    // the controller never sets them.
    const int* apply_bounds = nullptr;
    int apply_parts = 0;
    std::unique_ptr<Split>* split_storage = nullptr;  // null unless the split passed shape and cost admission
    Ssor* ssor = nullptr;
    ProductDevice* device = nullptr;  // Config::device, once it holds the geometry
#if defined(XHDFE_PERIODIC_PCG_SEARCH) && RPCG_HINTED_SEGMENT_KERNEL
    int periodic_segments = 0;
#if RPCG_LINUX_CYCLIC
    bool period_proved = false;
#endif
#ifdef XHDFE_SOLVE_CERT
    int periodic_degree = 0;
    bool periodic_five_enabled = false;
    long long periodic_five_products = 0;
#endif
    long long periodic_products = 0;
#if RPCG_PERIODIC_VERIFICATION
    long long periodic_verification_products = 0;
#endif
#endif
    double original_value(int i, int w, double z) const noexcept {
#if RPCG_REDUCED_ORIGIN
        if (origin_plan) return origin_plan->value(i, w, z);
#endif
        return z;
    }
    double origin_energy(double original, int w) const noexcept {
#if RPCG_REDUCED_ORIGIN
        if (origin_plan) return origin_plan->energy_base(original, w);
#endif
        return original;
    }
    template <int W>
    const double* original_vector(const Geometry& g, const double* z) {
#if RPCG_REDUCED_ORIGIN
        if (origin_plan) return origin_plan->original_vector<W>(g, z);
#endif
        return z;
    }
};

template <int W>
inline void gather_cell(const Geometry& g, const double* in, int c, double* u) {
    for (int w = 0; w < W; ++w) u[w] = 0.0;
    for (int j = 0; j < g.nb; ++j) {
        const double* src = in + static_cast<std::size_t>(g.offset[static_cast<std::size_t>(j)] +
                                                          g.cc[static_cast<std::size_t>(j)][c]) * W;
        for (int w = 0; w < W; ++w) u[w] += src[w];
    }
}

#if RPCG_HINTED_SEGMENT_KERNEL
// A row of W lanes as one value: a vector type of GCC, unaligned and allowed
// to alias double.
template <int W>
struct LaneRow;
template <>
struct LaneRow<1> {
    typedef double type __attribute__((may_alias));
};
template <>
struct LaneRow<2> {
    typedef double type __attribute__((vector_size(16), aligned(8), may_alias));
};
template <>
struct LaneRow<4> {
    typedef double type __attribute__((vector_size(32), aligned(8), may_alias));
};
template <>
struct LaneRow<8> {
    typedef double type __attribute__((vector_size(64), aligned(8), may_alias));
};

// One part of the operator's segment pass for the shapes of
// Config::prefetch_cells: multiplicity one everywhere and at least one effect
// whose rows of `in` do not fit in cache. The sums of the loop in
// apply_operator as GCC compiles it, lane by lane and in the same order, here
// kept as written: the same bits (tests/reduced_schur_pcg_unit.cpp). Each row is
// one vector addition (left to the vectoriser, the second gather of that loop
// came out as W scalar additions per row); the rows of the effects in `hinted`
// are requested `ahead` cells before they are gathered; and the cell loop
// reads its pointers from this frame. Cells are visited in increasing order,
// so the hint runs across segments and parts; a segment uses it when all its
// cells have a cell `ahead` positions on, which leaves out only the last cells
// of the codes.
template <int W>
RPCG_EXACT_FP inline void hinted_segment_part(const Geometry& g, const int* bounds, const double* in, double* T,
                                              double* mine, int b, const int* hinted, int hints, int ahead) {
    RPCG_EXACT_FP_BODY
    typedef typename LaneRow<W>::type Row;
    const int nb = g.nb;
    const double* row[kMaxRemaining];
    const int* code[kMaxRemaining];
    for (int j = 0; j < nb; ++j) {
        row[j] = in + static_cast<std::size_t>(g.offset[static_cast<std::size_t>(j)]) * W;
        code[j] = g.cc[static_cast<std::size_t>(j)];
    }
    const double* ahead_row[kMaxRemaining];
    const int* ahead_code[kMaxRemaining];
    for (int q = 0; q < hints; ++q) {
        ahead_row[q] = row[hinted[q]];
        ahead_code[q] = code[hinted[q]] + ahead;
    }
    const int smalls = mine != nullptr ? static_cast<int>(g.small_list.size()) : 0;
    double* small_row[kMaxRemaining];
    const int* small_code[kMaxRemaining];
    for (int q = 0; q < smalls; ++q) {
        small_row[q] = mine + static_cast<std::size_t>(g.small_offset[static_cast<std::size_t>(q)]) * W;
        small_code[q] = code[g.small_list[static_cast<std::size_t>(q)]];
    }
    const long long ahead_end = g.C - ahead;
    for (int s = bounds[b]; s < bounds[b + 1]; ++s) {
        const int l = g.op_seg[static_cast<std::size_t>(s)];
        const int c0 = g.cell_ptr[l], c1 = g.cell_ptr[l + 1];
        const bool look = c1 <= ahead_end;
        Row t = {};
        for (int c = c0; c < c1; ++c) {
            if (look)
                for (int q = 0; q < hints; ++q)
                    __builtin_prefetch(ahead_row[q] + static_cast<std::size_t>(ahead_code[q][c]) * W, 0, 3);
            Row u = {};
            for (int j = 0; j < nb; ++j)
                u += *reinterpret_cast<const Row*>(row[j] + static_cast<std::size_t>(code[j][c]) * W);
            t += u;
        }
        t *= g.seg_inv[static_cast<std::size_t>(l)];
        std::memcpy(T + static_cast<std::size_t>(l) * W, &t, sizeof(Row));
        if (smalls == 0) continue;
        for (int c = c0; c < c1; ++c) {
            Row u = {};
            for (int j = 0; j < nb; ++j)
                u += *reinterpret_cast<const Row*>(row[j] + static_cast<std::size_t>(code[j][c]) * W);
            const Row d = u - t;
            for (int q = 0; q < smalls; ++q)
                *reinterpret_cast<Row*>(small_row[q] + static_cast<std::size_t>(small_code[q][c]) * W) += d;
        }
    }
}

// For one remaining small effect and three RHS, code is the row index in
// both vectors. Unit multiplicity removes the general gather and scatter
// loops. Keep the two cell traversals and every lane's accumulation in order.
RPCG_EXACT_FP inline void single_small_segment_part(const Geometry& g, const double* in,
                                                    double* T, double* mine, int b) {
    RPCG_EXACT_FP_BODY
    using Row = LaneRow<4>::type;
    const int* code = g.cc[0];
    for (int s = g.op_bounds[b]; s < g.op_bounds[b + 1]; ++s) {
        const int l = g.op_seg[static_cast<std::size_t>(s)];
        const int c0 = g.cell_ptr[l], c1 = g.cell_ptr[l + 1];
        Row t = {};
        for (int c = c0; c < c1; ++c) {
            Row u = {};
            u += *reinterpret_cast<const Row*>(in + static_cast<std::size_t>(code[c]) * 4U);
            t += u;
        }
        t *= g.seg_inv[static_cast<std::size_t>(l)];
        std::memcpy(T + static_cast<std::size_t>(l) * 4U, &t, sizeof(Row));
        for (int c = c0; c < c1; ++c) {
            const std::size_t index = static_cast<std::size_t>(code[c]) * 4U;
            Row u = {};
            u += *reinterpret_cast<const Row*>(in + index);
            *reinterpret_cast<Row*>(mine + index) += u - t;
        }
    }
}
#endif

#if RPCG_SHORT_INTERVALS
// Admit only increasing, unit cells of one short effect. A complete segment
// proves that all reduced levels belong to the same connected component.
inline void build_short_intervals(const Geometry& g, const Config& cfg, const Team& team,
                                  const Report& rep, Work& work) {
    IntervalReport& report = *cfg.intervals;
    if (!work.single_small_three_rhs || !g.sorted || g.merged || g.m < 2 || g.m > kIntervalMaxShort ||
        g.L_op != g.L || g.C_op != g.C || g.L_op <= 0) {
        report.reason = "shape";
        return;
    }
    if (8LL * g.L_op > g.C_op) {
        report.reason = "cost";
        return;
    }
    const std::size_t ptr_bytes = (static_cast<std::size_t>(g.L_op) + 1U) * sizeof(int);
    if (rep.bytes > cfg.memory_budget || rep.apply_extra > cfg.memory_budget - rep.bytes ||
        ptr_bytes > cfg.memory_budget - rep.bytes - rep.apply_extra) {
        report.reason = "memory";
        return;
    }
    const std::size_t room = cfg.memory_budget - rep.bytes - rep.apply_extra;
    try {
        if (report.test_fail_alloc) throw std::bad_alloc();
        ShortIntervals trial;
        trial.ptr.allocate(static_cast<std::size_t>(g.L_op) + 1U);
        trial.ptr[0] = 0;
        const int* code = g.cc[0];
        const int blocks = static_cast<int>(g.op_bounds.size()) - 1;
        team.run(blocks, [&](int b) {
            for (int s = g.op_bounds[b]; s < g.op_bounds[b + 1]; ++s) {
                const int l = g.op_seg[s];
                const int c0 = g.cell_ptr[l], c1 = g.cell_ptr[l + 1];
                int previous = code[c0];
                int count = 1;
                bool ordered = previous >= 0 && previous < g.m;
                for (int c = c0 + 1; c < c1 && ordered; ++c) {
                    ordered = code[c] > previous && code[c] < g.m;
                    if (code[c] != previous + 1) ++count;
                    previous = code[c];
                }
                trial.ptr[s + 1] = ordered ? count : 0;
            }
        });
        int ranges = 0;
        for (int s = 0; s < g.L_op; ++s) {
            const int count = trial.ptr[s + 1];
            if (count == 0) {
                report.reason = "order";
                return;
            }
            ranges += count;
            trial.ptr[s + 1] = ranges;
            if (rows_of(g, g.op_seg[s]) == g.m) ++report.complete;
        }
        report.intervals = ranges;
        if (report.complete == 0) {
            report.reason = "coverage";
            return;
        }
        if (8LL * ranges > g.C_op) {
            report.reason = "cost";
            return;
        }
        const std::size_t extra = ptr_bytes + static_cast<std::size_t>(ranges) * sizeof(ShortInterval) +
                                  static_cast<std::size_t>(g.m) * sizeof(int);
        const std::size_t diff_size = static_cast<std::size_t>(blocks) * g.m;
        const std::size_t peak = extra + diff_size * sizeof(int);
        if (peak > room) {
            report.reason = "memory";
            return;
        }
        trial.ranges.allocate(static_cast<std::size_t>(ranges));
        trial.counts.allocate(static_cast<std::size_t>(g.m));
        std::vector<int> count_diff(diff_size, 0);
        team.run(blocks, [&](int b) {
            int* diff = count_diff.data() + static_cast<std::size_t>(b) * g.m;
            for (int s = g.op_bounds[b]; s < g.op_bounds[b + 1]; ++s) {
                const int l = g.op_seg[s];
                const int c0 = g.cell_ptr[l], c1 = g.cell_ptr[l + 1];
                int r = trial.ptr[s];
                int begin = code[c0];
                for (int c = c0 + 1; c < c1; ++c) {
                    if (code[c] == code[c - 1] + 1) continue;
                    const int end = code[c - 1] + 1;
                    trial.ranges[r++] = {static_cast<std::uint16_t>(begin), static_cast<std::uint16_t>(end)};
                    ++diff[begin];
                    --diff[end];  // a later cell in the same segment follows end
                    begin = code[c];
                }
                const int end = code[c1 - 1] + 1;
                trial.ranges[r] = {static_cast<std::uint16_t>(begin), static_cast<std::uint16_t>(end)};
                ++diff[begin];
                if (end < g.m) --diff[end];
            }
        });
        int count = 0;
        for (int t = 0; t < g.m; ++t) {
            for (int b = 0; b < blocks; ++b) count += count_diff[static_cast<std::size_t>(b) * g.m + t];
            trial.counts[t] = count;
        }
        work.intervals = std::move(trial);
        report.extra_bytes = extra;
        report.peak_bytes = peak;
        report.reason = "ready";
    } catch (const std::bad_alloc&) {
        report.reason = "alloc";
    }
}

using IntervalRow = LaneRow<4>::type;

RPCG_EXACT_FP inline bool interval_prefix(int m, const double* in, IntervalRow* h, IntervalRow* prefix,
                                        bool* nonzero) {
    RPCG_EXACT_FP_BODY
    const IntervalRow anchor = *reinterpret_cast<const IntervalRow*>(in);
    prefix[0] = IntervalRow{};
    for (int t = 0; t < m; ++t) {
        const IntervalRow row = *reinterpret_cast<const IntervalRow*>(in + static_cast<std::size_t>(t) * 4U);
        h[t] = row - anchor;
        prefix[t + 1] = prefix[t] + h[t];
        for (int w = 0; w < 4; ++w) {
            if (!finite(h[t][w]) || !finite(prefix[t + 1][w])) return false;
            nonzero[w] = nonzero[w] || row[w] != 0.0;
        }
    }
    return true;
}

// For h[t]=p[t]-p[0], the contribution of a segment on its levels is
// h[t]-mean_l(h). Add the constant -mean_l(h) as two endpoint updates.
RPCG_EXACT_FP inline void interval_segment_part(const Geometry& g, const ShortIntervals& intervals,
                                                const IntervalRow* prefix, double* mine, int b) {
    RPCG_EXACT_FP_BODY
    auto* diff = reinterpret_cast<IntervalRow*>(mine);
    std::fill(mine, mine + static_cast<std::size_t>(g.m) * 4U, 0.0);
    for (int s = g.op_bounds[b]; s < g.op_bounds[b + 1]; ++s) {
        const int r0 = intervals.ptr[s], r1 = intervals.ptr[s + 1];
        IntervalRow total = {};
        for (int r = r0; r < r1; ++r) {
            const ShortInterval range = intervals.ranges[r];
            total += prefix[range.end] - prefix[range.begin];
        }
        const IntervalRow mean = total * g.seg_inv[g.op_seg[s]];
        for (int r = r0; r < r1; ++r) {
            const ShortInterval range = intervals.ranges[r];
            diff[range.begin] -= mean;
            if (range.end < g.m) diff[range.end] += mean;
        }
    }
}

// Sum the blocks in order, prefix their differences and add N[t]*h[t].
// Use the centred direction for curvature as S annihilates constants.
RPCG_EXACT_FP inline bool interval_finish(int m, int blocks, const ShortIntervals& intervals,
                                         const IntervalRow* h, const double* priv, double* out,
                                         double* curvature, const bool* nonzero) {
    RPCG_EXACT_FP_BODY
    const auto* diff = reinterpret_cast<const IntervalRow*>(priv);
    IntervalRow running = {}, sigma = {};
    for (int t = 0; t < m; ++t) {
        IntervalRow step = {};
        for (int b = 0; b < blocks; ++b) step += diff[static_cast<std::size_t>(b) * m + t];
        running += step;
        const IntervalRow q = h[t] * static_cast<double>(intervals.counts[t]) + running;
        std::memcpy(out + static_cast<std::size_t>(t) * 4U, &q, sizeof(q));
        for (int w = 0; w < 4; ++w)
            if (!finite(q[w])) return false;
        sigma += h[t] * q;
    }
    for (int w = 0; w < 4; ++w)
        if (!finite(sigma[w]) || (nonzero[w] && !(sigma[w] > 0.0))) return false;
    std::memcpy(curvature, &sigma, sizeof(sigma));
    return true;
}

inline bool try_short_interval_search(const Config& cfg, const Geometry& g, const Team& team,
                                      const double* in, double* out, Work& work, double* curvature) {
    if (cfg.intervals == nullptr) return false;
    IntervalReport& report = *cfg.intervals;
    if (work.intervals.ranges.size() != 0) {
        IntervalRow h[kIntervalMaxShort], prefix[kIntervalMaxShort + 1];
        bool nonzero[4] = {};
        if (interval_prefix(g.m, in, h, prefix, nonzero)) {
            const int blocks = static_cast<int>(g.op_bounds.size()) - 1;
            const std::size_t width = static_cast<std::size_t>(g.m) * 4U;
            team.run(blocks, [&](int b) {
                interval_segment_part(g, work.intervals, prefix, work.priv.data() + static_cast<std::size_t>(b) * width, b);
            });
            if (interval_finish(g.m, blocks, work.intervals, h, work.priv.data(), out, curvature, nonzero)) {
                ++report.compressed_products;
                return true;
            }
        }
        // The original cell product will overwrite these scratch buffers.
        ++report.rejected_products;
    }
    ++report.full_search_products;
    return false;
}
#endif

#if defined(XHDFE_PERIODIC_PCG_SEARCH) && RPCG_HINTED_SEGMENT_KERNEL
#include "periodic_operator.hpp"
#if RPCG_PERIODIC_PREP || RPCG_LINUX_CYCLIC
#include "periodic_prep.hpp"
#endif
#endif

// The bounds balanced_bounds() gives over the cells of the operator segments
// (their prefix ends at g.C_op), with the cells read as the bounds are placed
// instead of from a prefix of L_op + 1 ints: building the bounds of the finer
// blocks of the segment pass (Config::apply_fine) then costs those bounds and
// no other allocation (their private blocks are counted apart, in solve()).
inline std::vector<int> operator_cell_bounds(const Geometry& g, int parts) {
    parts = std::max(1, parts);
    const int count = g.L_op;
    std::vector<int> bounds(static_cast<std::size_t>(parts) + 1U, count);
    bounds[0] = 0;
    const long long total = count > 0 ? g.C_op : 0;
    long long reached = 0;  // the prefix at index `at`
    int at = 0;
    for (int b = 1; b < parts; ++b) {
        const long long target = part_begin(total, b, parts);
        while (at < count && reached < target) {
            const int l = g.op_seg[static_cast<std::size_t>(at)];
            reached += g.cell_ptr[l + 1] - g.cell_ptr[l];
            ++at;
        }
        bounds[static_cast<std::size_t>(b)] = std::max(bounds[static_cast<std::size_t>(b) - 1U], at);
    }
    return bounds;
}

// The remaining effects whose rows hinted_segment_part requests ahead, into
// hinted[], and their number; 0 where the segment pass keeps the loop (a build
// without the kernel, Config::prefetch_cells 0, cells with multiplicities, more
// than kMaxRemaining remaining effects, or none large enough). The rule of
// apply_operator, shared with solve(), which sizes the blocks of that pass.
inline int hinted_effects(const Geometry& g, int ahead, std::size_t lanes, int* hinted) noexcept {
    int hints = 0;
#if RPCG_HINTED_SEGMENT_KERNEL
    if (ahead > 0 && ahead < g.C && g.mult == nullptr && g.cw == nullptr && g.nb <= kMaxRemaining)
        for (int j = 0; j < g.nb; ++j) {
            const std::size_t levels = static_cast<std::size_t>(g.offset[static_cast<std::size_t>(j) + 1U] -
                                                                g.offset[static_cast<std::size_t>(j)]);
            if (levels * lanes * sizeof(double) >= kPrefetchMinBytes) hinted[hints++] = j;
        }
#else
    (void)g;
    (void)ahead;
    (void)lanes;
    (void)hinted;
#endif
    return hints;
}

#if RPCG_FIXED_LOOPS
// The two traversals of apply_operator_raw below for cells of multiplicity one and up to three remaining effects
// (Config::fixed_loops, 23dec2026): the number of effects NB, of effects with private sums SM and of lanes W are known
// at compile time and every pointer is read once, not at every cell. Same partition, same terms and same order of the
// sums, which the build's fast-math flags are kept from changing here.
template <int NB>
RPCG_EXACT_FP inline double cell_value(const double* a, const double* b, const double* c, int w) noexcept {
    RPCG_EXACT_FP_BODY
    if constexpr (NB == 1) return a[w];
    else if constexpr (NB == 2) return a[w] + b[w];
    else return a[w] + b[w] + c[w];
}

template <int W, int NB, int SM>
RPCG_EXACT_FP inline void fixed_segments(const Geometry& g, const double* in, double* T, double* mine, int s0, int s1) {
    RPCG_EXACT_FP_BODY
    const double* src[3] = {in, in, in};
    const int* code[3] = {g.cc[0], g.cc[0], g.cc[0]};
    for (int j = 0; j < NB; ++j) {
        src[j] = in + static_cast<std::size_t>(g.offset[static_cast<std::size_t>(j)]) * W;
        code[j] = g.cc[static_cast<std::size_t>(j)];
    }
    double* sums[SM > 0 ? SM : 1] = {};
    const int* at[SM > 0 ? SM : 1] = {};
    for (int q = 0; q < SM; ++q) {
        sums[q] = mine + static_cast<std::size_t>(g.small_offset[static_cast<std::size_t>(q)]) * W;
        at[q] = g.cc[static_cast<std::size_t>(g.small_list[static_cast<std::size_t>(q)])];
    }
    const int* const op_seg = g.op_seg.data();
    const int* const cell_ptr = g.cell_ptr;
    const double* const seg_inv = g.seg_inv.data();
    for (int s = s0; s < s1; ++s) {
        const int l = op_seg[s];
        const int c0 = cell_ptr[l], c1 = cell_ptr[l + 1];
        double t[W] = {};
        for (int c = c0; c < c1; ++c) {
            const double* x0 = src[0] + static_cast<std::size_t>(code[0][c]) * W;
            const double* x1 = NB > 1 ? src[1] + static_cast<std::size_t>(code[1][c]) * W : x0;
            const double* x2 = NB > 2 ? src[2] + static_cast<std::size_t>(code[2][c]) * W : x0;
            for (int w = 0; w < W; ++w) t[w] += cell_value<NB>(x0, x1, x2, w);
        }
        const double inv = seg_inv[l];
        for (int w = 0; w < W; ++w) t[w] *= inv;
        std::memcpy(T + static_cast<std::size_t>(l) * W, t, sizeof(t));
        if constexpr (SM > 0) {
            for (int c = c0; c < c1; ++c) {
                const double* x0 = src[0] + static_cast<std::size_t>(code[0][c]) * W;
                const double* x1 = NB > 1 ? src[1] + static_cast<std::size_t>(code[1][c]) * W : x0;
                const double* x2 = NB > 2 ? src[2] + static_cast<std::size_t>(code[2][c]) * W : x0;
                double v[W];
                for (int w = 0; w < W; ++w) v[w] = cell_value<NB>(x0, x1, x2, w) - t[w];
                for (int q = 0; q < SM; ++q) {
                    double* dst = sums[q] + static_cast<std::size_t>(at[q][c]) * W;
                    for (int w = 0; w < W; ++w) dst[w] += v[w];
                }
            }
        }
    }
}

// Last: of three effects, the third is the item's own, and its term comes after the other two.
template <int W, int NB, bool Last>
RPCG_EXACT_FP inline void fixed_items(const Geometry& g, const Transpose& t, int j, const double* in, const double* T,
                                      double* part, int i0, int i1) {
    RPCG_EXACT_FP_BODY
    const double* const own = in + static_cast<std::size_t>(g.offset[static_cast<std::size_t>(j)]) * W;
    const double* src[2] = {own, own};  // the other effects, in their order
    const int* code[2] = {nullptr, nullptr};
    for (int jj = 0, k = 0; jj < NB; ++jj) {
        if (jj == j) continue;
        src[k] = in + static_cast<std::size_t>(g.offset[static_cast<std::size_t>(jj)]) * W;
        code[k++] = t.other[static_cast<std::size_t>(jj)].data();
    }
    const int* const seg = t.seg.data();
    for (int it = i0; it < i1; ++it) {
        const double* x0 = own + static_cast<std::size_t>(t.item_level[static_cast<std::size_t>(it)]) * W;
        const int e0 = t.item_begin[static_cast<std::size_t>(it)], e1 = t.item_end[static_cast<std::size_t>(it)];
        double sum[W] = {};
        for (int a = e0; a < e1; ++a) {
            if (a + 16 < e1) __builtin_prefetch(T + static_cast<std::size_t>(seg[a + 16]) * W, 0, 0);
            const double* Tl = T + static_cast<std::size_t>(seg[a]) * W;
            const double* x1 = NB > 1 ? src[0] + static_cast<std::size_t>(code[0][a]) * W : x0;
            const double* x2 = NB > 2 ? src[1] + static_cast<std::size_t>(code[1][a]) * W : x0;
            for (int w = 0; w < W; ++w)
                sum[w] += (Last ? cell_value<NB>(x1, x2, x0, w) : cell_value<NB>(x0, x1, x2, w)) - Tl[w];
        }
        std::memcpy(part + static_cast<std::size_t>(it) * W, sum, sizeof(sum));
    }
}

// False when the shape has no loop of its own: the generic one runs.
template <int W>
inline bool fixed_segment_part(const Geometry& g, const double* in, double* T, double* mine, int s0, int s1) {
    const int sm = static_cast<int>(g.small_list.size());
    if (g.mult != nullptr || sm > g.nb) return false;
    switch (g.nb * 10 + sm) {
        case 10: fixed_segments<W, 1, 0>(g, in, T, mine, s0, s1); return true;
        case 11: fixed_segments<W, 1, 1>(g, in, T, mine, s0, s1); return true;
        case 20: fixed_segments<W, 2, 0>(g, in, T, mine, s0, s1); return true;
        case 21: fixed_segments<W, 2, 1>(g, in, T, mine, s0, s1); return true;
        case 22: fixed_segments<W, 2, 2>(g, in, T, mine, s0, s1); return true;
        case 30: fixed_segments<W, 3, 0>(g, in, T, mine, s0, s1); return true;
        case 31: fixed_segments<W, 3, 1>(g, in, T, mine, s0, s1); return true;
        case 32: fixed_segments<W, 3, 2>(g, in, T, mine, s0, s1); return true;
        case 33: fixed_segments<W, 3, 3>(g, in, T, mine, s0, s1); return true;
        default: return false;
    }
}

template <int W>
inline bool fixed_item_part(const Geometry& g, const Transpose& t, int j, const double* in, const double* T, double* part,
                            int i0, int i1) {
    if (g.mult != nullptr || t.has_mult) return false;
    switch (g.nb) {
        case 1: fixed_items<W, 1, false>(g, t, j, in, T, part, i0, i1); return true;
        case 2: fixed_items<W, 2, false>(g, t, j, in, T, part, i0, i1); return true;
        case 3:
            if (j == 2) fixed_items<W, 3, true>(g, t, j, in, T, part, i0, i1);
            else fixed_items<W, 3, false>(g, t, j, in, T, part, i0, i1);
            return true;
        default: return false;
    }
}
#endif

// With weights (reduced_schur_weighted.hpp).
template <int W>
inline void apply_weighted(const Geometry& g, const Team& team, const double* in, double* out, double* T, Work& work);

#if RPCG_LINUX_CYCLIC
// The dispatcher proves that each segment has ten unit cells and each item
// belongs to a firm. Keep the sum order of the generic two-effect operator.
RPCG_EXACT_FP inline void pair_segment(const Geometry& g, const int* bounds, const double* in, double* T,
                                       double* mine, int b, int ahead) {
    RPCG_EXACT_FP_BODY
    using Row = LaneRow<8>::type;
    const auto* f = reinterpret_cast<const Row*>(in);
    const auto* y = f + g.offset[1];
    auto* dst = reinterpret_cast<Row*>(mine);
    const int* firms = g.cc[0];
    const int* dates = g.cc[1];
    for (int s = bounds[b]; s < bounds[b + 1]; ++s) {
        const int l = g.op_seg[s], start = g.cell_ptr[l];
        Row sum = {}, v[10];
        const bool pre = start + 10 <= g.C - ahead;
        for (int j = 0; j < 10; ++j) {
            const int i = start + j;
            if (pre) __builtin_prefetch(f + firms[i + ahead], 0, 3);
            Row a = {};
            a += f[firms[i]];
            a += y[dates[i]];
            v[j] = a;
            sum += a;
        }
        sum *= g.seg_inv[l];
        std::memcpy(T + static_cast<std::size_t>(l) * 8, &sum, sizeof(Row));
        for (int j = 0; j < 10; ++j) dst[dates[start + j]] += v[j] - sum;
    }
}

RPCG_EXACT_FP inline void pair_items(const Geometry& g, const Transpose& t, const double* in, const double* T,
                                     double* part, int block) {
    RPCG_EXACT_FP_BODY
    using Row = LaneRow<8>::type;
    const auto* rows = reinterpret_cast<const Row*>(in);
    const auto* mean = reinterpret_cast<const Row*>(T);
    const auto* year = rows + g.offset[1];
    const int* seg = t.seg.data();
    const int* date = t.other[1].data();
    for (int it = t.item_blocks[block]; it < t.item_blocks[block + 1]; ++it) {
        Row base = {}, acc = {};
        base += rows[t.item_level[it]];
        const int end = t.item_end[it];
        for (int a = t.item_begin[it]; a < end; ++a) {
            if (end - a > 16) __builtin_prefetch(mean + seg[a + 16], 0, 0);
            acc += (base + year[date[a]]) - mean[seg[a]];
        }
        std::memcpy(part + static_cast<std::size_t>(it) * 8, &acc, sizeof(Row));
    }
}
#endif

#if RPCG_LINUX_CYCLIC
// One complete visit to every period per segment, in an identical order.
// Check the represented sample, never the number of rows alone.
inline bool rectangular(const Geometry& g, const Team& team) {
    if (!g.sorted || g.nb != 1 || g.m != 10 || g.small_levels != 10 ||
        g.small_list.size() != 1 || g.small_list[0] != 0 || g.small_offset[0] ||
        g.large[0] || g.cw || g.mult || g.merged || g.L_op != g.L || g.L < 2 ||
        g.C != g.n || g.C_op != g.C || g.cell_ptr != g.row_ptr.data() ||
        static_cast<long long>(g.L)*10 != g.n || g.cell_ptr[g.L] != g.n ||
        !full_diagonal::complete(g,0,10,0,1)) return false;
    const auto fp = rhs_groups::controls();
    if (!fp.valid()) return false;
    std::atomic<bool> ok{true};
    team.run(static_cast<int>(g.op_bounds.size())-1,[&](int b) {
        if (!fp.matches(rhs_groups::controls())) { ok.store(false,std::memory_order_relaxed); return; }
        for (int l=g.op_bounds[b];l<g.op_bounds[b+1];++l) {
            if (g.op_seg[l]!=l || g.cell_ptr[l]!=10*l || g.seg_inv[l]!=g.seg_inv[0] ||
                std::memcmp(g.cc[0]+10*l,g.cc[0],10*sizeof(int))) {
                ok.store(false,std::memory_order_relaxed);
                return;
            }
        }
    });
    return ok.load(std::memory_order_relaxed);
}

// For one small effect no transpose consumes T. Reuse the same ten
// deviations, keeping the exact number and order of additions per block.
RPCG_EXACT_FP inline void calendar_product(const Geometry& g,const double* in,double* mine,int count) {
    RPCG_EXACT_FP_BODY
    using Row = LaneRow<8>::type;
    const auto* v = reinterpret_cast<const Row*>(in);
    Row mean{}, d[10], a[10]{};
    for (int j=0;j<10;++j) mean += v[g.cc[0][j]];
    mean *= g.seg_inv[0];
    for (int j=0;j<10;++j) d[j] = v[j]-mean;
    for (int l=0;l<count;++l) {
#pragma GCC unroll 10
        for (int j=0;j<10;++j) a[j] += d[j];
    }
    std::memcpy(mine,a,sizeof(a));
}
#endif

// out = S in. Phase A by segment (means of D2 in, private blocks of the small
// effects); phase B by level of each large effect, with an owner per item.
// SplitPair is only for build_split_pair(): one large effect at offset zero,
// with counts on both traversals. Only the transpose is specialised.
template <int W, bool SplitPair = false>
inline void apply_operator_raw(const Geometry& g, const Team& team, const double* in, double* out,
                           double* T, Work& work
#if defined(XHDFE_PERIODIC_PCG_SEARCH) && RPCG_HINTED_SEGMENT_KERNEL
                           , bool search_direction = false
#if RPCG_PERIODIC_VERIFICATION
                           , bool verify_direction = false
#endif
#endif
                           ) {
    if (g.cw != nullptr) {
        if (work.device != nullptr && work.device->apply(team, W, in, out)) return;
        return apply_weighted<W>(g, team, in, out, T, work);
    }
    const int op_parts = static_cast<int>(g.op_bounds.size()) - 1;
    const std::size_t small_width = static_cast<std::size_t>(g.small_levels) * W;
    double* priv = work.priv.data();
    int priv_parts = op_parts;  // the blocks whose private sums the combination below adds
#if RPCG_HINTED_SEGMENT_KERNEL
    // The shapes of Config::prefetch_cells go through hinted_segment_part.
    const int ahead = work.prefetch_cells;
    int hinted[kMaxRemaining];
    const int hints = hinted_effects(g, ahead, static_cast<std::size_t>(W), hinted);
#if RPCG_LINUX_CYCLIC
    const bool paired = W == 8 && !SplitPair && work.pair_pass && hints == 1;
    if (paired) ++work.pair_products;
#endif
#if defined(XHDFE_PERIODIC_PCG_SEARCH) && RPCG_HINTED_SEGMENT_KERNEL
    const bool requested = search_direction
#if RPCG_PERIODIC_VERIFICATION
        || verify_direction
#endif
        ;
    const int periodic = !SplitPair && requested && hints > 0 ? work.periodic_segments : 0;
#ifdef XHDFE_SOLVE_CERT
    const bool five = periodic > 0 && work.periodic_five_enabled && work.periodic_degree == 5;
#endif
#endif
    if (hints > 0) {
        const int* bounds = g.op_bounds.data();
        if (work.apply_bounds != nullptr) {
            bounds = work.apply_bounds;
            priv_parts = work.apply_parts;
        }
#if defined(XHDFE_PERIODIC_PCG_SEARCH) && RPCG_HINTED_SEGMENT_KERNEL
        if (periodic > 0) {
#if RPCG_PERIODIC_VERIFICATION
            if (verify_direction) ++work.periodic_verification_products;
            else
#endif
                ++work.periodic_products;
#ifdef XHDFE_SOLVE_CERT
            if (five) ++work.periodic_five_products;
#endif
            const int parts = std::min(priv_parts, periodic);
            team.run(parts, [&](int b) {
                periodic_centre_part<W>(g, in, T, static_cast<int>(part_begin(periodic, b, parts)),
                                        static_cast<int>(part_begin(periodic, b + 1, parts)));
            });
            team.run(priv_parts, [&](int b) {
                periodic_small_part<W>(g, T, priv + static_cast<std::size_t>(b) * small_width,
                                       bounds[b], bounds[b + 1], periodic);
            });
        } else
#endif
        {
            ++work.hinted_applies;
            team.run(priv_parts, [&](int b) {
                double* mine = small_width > 0 ? priv + static_cast<std::size_t>(b) * small_width : nullptr;
                if (mine != nullptr) std::fill(mine, mine + small_width, 0.0);
#if RPCG_LINUX_CYCLIC
                if (paired) return pair_segment(g, bounds, in, T, mine, b, ahead);
#endif
                hinted_segment_part<W>(g, bounds, in, T, mine, b, hinted, hints, ahead);
            });
        }
    }
#if RPCG_LINUX_CYCLIC
    else if (W==8 && !SplitPair && (work.balanced & 1)) {
        ++work.balanced_products;
        team.run(op_parts,[&](int b) {
            calendar_product(g,in,priv+static_cast<std::size_t>(b)*80,g.op_bounds[b+1]-g.op_bounds[b]);
        });
    }
#endif
    else if (W == 4 && !SplitPair && work.single_small_three_rhs) {
        ++work.single_small_applies;
        team.run(op_parts, [&](int b) {
            double* mine = priv + static_cast<std::size_t>(b) * small_width;
            std::fill(mine, mine + small_width, 0.0);
            single_small_segment_part(g, in, T, mine, b);
        });
    } else
#endif
    team.run(op_parts, [&](int b) {
        double* mine = small_width > 0 ? priv + static_cast<std::size_t>(b) * small_width : nullptr;
        if (mine != nullptr) std::fill(mine, mine + small_width, 0.0);
#if RPCG_FIXED_LOOPS
        if (!SplitPair && work.fixed_loops &&
            fixed_segment_part<W>(g, in, T, mine, g.op_bounds[static_cast<std::size_t>(b)],
                                  g.op_bounds[static_cast<std::size_t>(b) + 1U])) return;
#endif
        for (int s = g.op_bounds[static_cast<std::size_t>(b)]; s < g.op_bounds[static_cast<std::size_t>(b) + 1U]; ++s) {
            const int l = g.op_seg[static_cast<std::size_t>(s)];
            const int c0 = g.cell_ptr[l], c1 = g.cell_ptr[l + 1];
            double t[W];
            for (int w = 0; w < W; ++w) t[w] = 0.0;
            for (int c = c0; c < c1; ++c) {
                double u[W];
                gather_cell<W>(g, in, c, u);
                const double mc = g.mult != nullptr ? static_cast<double>(g.mult[c]) : 1.0;
                for (int w = 0; w < W; ++w) t[w] += mc * u[w];
            }
            const double inv = g.seg_inv[static_cast<std::size_t>(l)];
            double* Tl = T + static_cast<std::size_t>(l) * W;
            for (int w = 0; w < W; ++w) {
                t[w] *= inv;
                Tl[w] = t[w];
            }
            if (mine == nullptr) continue;
            for (int c = c0; c < c1; ++c) {
                double u[W];
                gather_cell<W>(g, in, c, u);
                const double mc = g.mult != nullptr ? static_cast<double>(g.mult[c]) : 1.0;
                for (std::size_t q = 0; q < g.small_list.size(); ++q) {
                    const int j = g.small_list[q];
                    double* dst = mine + static_cast<std::size_t>(g.small_offset[q] + g.cc[static_cast<std::size_t>(j)][c]) * W;
                    for (int w = 0; w < W; ++w) dst[w] += mc * (u[w] - t[w]);
                }
            }
        }
    });
    if (small_width > 0) {
        const int units = (g.small_levels + kVectorUnit - 1) / kVectorUnit;
        team.run(units, [&](int unit) {
            const int i1 = std::min(g.small_levels, (unit + 1) * kVectorUnit);
            for (int idx = unit * kVectorUnit; idx < i1; ++idx) {
                double acc[W];
                for (int w = 0; w < W; ++w) acc[w] = 0.0;
                for (int b = 0; b < priv_parts; ++b) {
                    const double* src = priv + static_cast<std::size_t>(b) * small_width + static_cast<std::size_t>(idx) * W;
                    for (int w = 0; w < W; ++w) acc[w] += src[w];
                }
                double* dst = out + static_cast<std::size_t>(g.small_target[static_cast<std::size_t>(idx)]) * W;
                for (int w = 0; w < W; ++w) dst[w] = acc[w];
            }
        });
    }
    for (int j = 0; j < g.nb; ++j) {
        if (!g.large[static_cast<std::size_t>(j)]) continue;
        const Transpose& t = g.tr[static_cast<std::size_t>(j)];
        double* part = work.partials[static_cast<std::size_t>(j)].data();
        const int off = g.offset[static_cast<std::size_t>(j)];
        const int item_blocks = static_cast<int>(t.item_blocks.size()) - 1;
        team.run(item_blocks, [&](int blk) {
#if RPCG_LINUX_CYCLIC
            if (paired) return pair_items(g, t, in, T, part, blk);
#endif
#if RPCG_FIXED_LOOPS
            if (!SplitPair && work.fixed_loops &&
                fixed_item_part<W>(g, t, j, in, T, part, t.item_blocks[static_cast<std::size_t>(blk)],
                                   t.item_blocks[static_cast<std::size_t>(blk) + 1U])) return;
#endif
            for (int it = t.item_blocks[static_cast<std::size_t>(blk)];
                 it < t.item_blocks[static_cast<std::size_t>(blk) + 1U]; ++it) {
                const int lev = t.item_level[static_cast<std::size_t>(it)];
                const int e0 = t.item_begin[static_cast<std::size_t>(it)];
                const int e1 = t.item_end[static_cast<std::size_t>(it)];
#if defined(XHDFE_PERIODIC_PCG_SEARCH) && RPCG_HINTED_SEGMENT_KERNEL
                if (periodic > 0) {
#ifdef XHDFE_SOLVE_CERT
                    if (five) periodic_large_five<W>(g, t, T, e0, e1, part + static_cast<std::size_t>(it) * W);
                    else
#endif
                    periodic_large_item<W>(g, t, T, e0, e1, periodic, part + static_cast<std::size_t>(it) * W);
                    continue;
                }
#endif
                double pair_u[W];
                if constexpr (SplitPair) {
                    const double* src = in + static_cast<std::size_t>(lev) * W;
                    for (int w = 0; w < W; ++w) pair_u[w] = 0.0 + src[w];
                }
                double acc[W];
                for (int w = 0; w < W; ++w) acc[w] = 0.0;
                for (int a = e0; a < e1; ++a) {
#if defined(__GNUC__)
                    if (a + 16 < e1)
                        __builtin_prefetch(T + static_cast<std::size_t>(t.seg[static_cast<std::size_t>(a) + 16U]) * W, 0, 0);
#endif
                    double u[W];
                    if constexpr (!SplitPair) {
                        for (int w = 0; w < W; ++w) u[w] = 0.0;
                        for (int jj = 0; jj < g.nb; ++jj) {
                            const int code = jj == j ? lev : t.other[static_cast<std::size_t>(jj)][static_cast<std::size_t>(a)];
                            const double* src = in + static_cast<std::size_t>(g.offset[static_cast<std::size_t>(jj)] + code) * W;
                            for (int w = 0; w < W; ++w) u[w] += src[w];
                        }
                    }
                    const double* value = SplitPair ? pair_u : u;
                    const double* Tl = T + static_cast<std::size_t>(t.seg[static_cast<std::size_t>(a)]) * W;
                    const double mc = SplitPair || t.has_mult ? static_cast<double>(t.mult[static_cast<std::size_t>(a)]) : 1.0;
                    for (int w = 0; w < W; ++w) acc[w] += mc * (value[w] - Tl[w]);
                }
                double* dst = part + static_cast<std::size_t>(it) * W;
                for (int w = 0; w < W; ++w) dst[w] = acc[w];
            }
        });
        const int mj = g.offset[static_cast<std::size_t>(j) + 1U] - off;
        const int units = (mj + kVectorUnit - 1) / kVectorUnit;
        team.run(units, [&](int unit) {
            const int lv1 = std::min(mj, (unit + 1) * kVectorUnit);
            for (int lev = unit * kVectorUnit; lev < lv1; ++lev) {
                double acc[W];
                for (int w = 0; w < W; ++w) acc[w] = 0.0;
                for (int it = t.item_ptr[static_cast<std::size_t>(lev)]; it < t.item_ptr[static_cast<std::size_t>(lev) + 1U]; ++it) {
                    const double* src = part + static_cast<std::size_t>(it) * W;
                    for (int w = 0; w < W; ++w) acc[w] += src[w];
                }
                double* dst = out + static_cast<std::size_t>(off + lev) * W;
                for (int w = 0; w < W; ++w) dst[w] = acc[w];
            }
        });
    }
}

template <int W, bool SplitPair = false>
inline void apply_operator(const Geometry& g, const Team& team, const double* in, double* out,
                           double* T, Work& work
#if defined(XHDFE_PERIODIC_PCG_SEARCH) && RPCG_HINTED_SEGMENT_KERNEL
                           , bool search_direction = false
#if RPCG_PERIODIC_VERIFICATION
                           , bool verify_direction = false
#endif
#endif
                           ) {
#if RPCG_REDUCED_ORIGIN
    if (!SplitPair && work.origin_plan) in = work.origin_plan->right<W>(g, in);
#endif
    apply_operator_raw<W, SplitPair>(g, team, in, out, T, work
#if defined(XHDFE_PERIODIC_PCG_SEARCH) && RPCG_HINTED_SEGMENT_KERNEL
                                     , search_direction
#if RPCG_PERIODIC_VERIFICATION
                                     , verify_direction
#endif
#endif
                                     );
#if RPCG_LINUX_CYCLIC
    // Outside timed calls only. Compare every partial and every output
    // word, including residual replacement products, with the original code.
    if constexpr (W==8 && !SplitPair) {
        if (work.balanced_audit && (work.balanced & 1)) {
            const auto bytes=(g.op_bounds.size()-1)*80;
            std::vector<double> saved(work.priv.data(),work.priv.data()+bytes);
            alignas(64) double ref[80];
            const int mode=work.balanced;
            work.balanced=0;
            apply_operator_raw<8>(g,team,in,ref,T,work,search_direction);
            work.balanced=mode;
            const bool same=std::memcmp(ref,out,sizeof(ref))==0 &&
                std::memcmp(saved.data(),work.priv.data(),bytes*sizeof(double))==0;
            std::fprintf(stderr,"xhdfe reduced_pcg event=calendar_check_product search=%d words=%zu equal=%d\n",
                         int(search_direction),bytes+80,int(same));
        }
    }
#endif
#if RPCG_REDUCED_ORIGIN
    if (!SplitPair && work.origin_plan) work.origin_plan->left<W>(g, out);
#endif
}

#if RPCG_PERIODIC_VERIFICATION
#include "verification_products.hpp"
#endif

// The split represents S_LL by the cells of the eliminated and large
// effects. It forms S_LS[f,s] = sum_l (n_lfs - n_lf n_ls / n_l) and
// S_SS[s,u] = delta_su n_s - sum_l n_ls n_lu / n_l once. The dense terms
// read directions relative to an active level in each effect, cancelling
// constant directions even with rounding in the stored border. Only the
// Jacobi search direction uses this representation of the Schur operator.
struct Split {
    int off_L = 0, off_S = 0;
    int m_L = 0, t = 0;
    int anchor_L = 0, anchor_S = 0;
    int units = 0;
    Geometry g2;
    Work work2;
    Buffer<double> border;       // m_L x t, row major
    Buffer<double> short_block;  // t x t
    Buffer<double> part;         // units x t x W, partial sums of S_LS' p_L
    const int* short_at = nullptr;  // build_graph: the reduced index of each short level (null: off_S + s)
};

// a / b as hi + lo, for integers a >= 0 and b > 0 held exactly (below 2^53):
// the remainder a - hi b of the rounded quotient is exact.
RPCG_EXACT_FP inline void dd_quotient(double a, double b, double& hi, double& lo) noexcept {
    RPCG_EXACT_FP_BODY
    hi = a / b;
    const double rem = std::fma(-hi, b, a);
    lo = rem / b;
}

// whole - (acc.hi + acc.lo), rounded once.
RPCG_EXACT_FP inline double dd_difference(double whole, const DoubleDouble& acc) noexcept {
    RPCG_EXACT_FP_BODY
    double s = 0.0, e = 0.0;
    exact_two_sum(whole, -acc.hi, s, e);
    return s + (e - acc.lo);
}

// Row f of S_LS. Read n_lf and the short codes at f from the transpose.
// When the short codes of a segment are distinct, n_ls = 1 and the mask
// provides its levels. Otherwise count n_ls and n_lfs from the segment.
RPCG_EXACT_FP inline void split_border_level(const Geometry& g, const Transpose& tg, int jS, const int* code_L,
                                              const int* code_S, const std::uint64_t* short_mask, int t, int f,
                                              double* row) {
    RPCG_EXACT_FP_BODY
    long long whole[kSsorMaxShort];
    DoubleDouble frac[kSsorMaxShort];
    int rows_s[kSsorMaxShort];
    int rows_fs[kSsorMaxShort];
    int touched[kSsorMaxShort];
    for (int s = 0; s < t; ++s) {
        whole[s] = 0;
        frac[s] = DoubleDouble{};
        rows_s[s] = 0;
        rows_fs[s] = 0;
    }
    const int* short_code = tg.other[static_cast<std::size_t>(jS)].data();
    int a = tg.ptr[static_cast<std::size_t>(f)];
    const int e1 = tg.ptr[static_cast<std::size_t>(f) + 1U];
    while (a < e1) {
        const int l = tg.seg[static_cast<std::size_t>(a)];
        const int a0 = a;
        long long nlf = 0;
        while (a < e1 && tg.seg[static_cast<std::size_t>(a)] == l) {
            nlf += tg.has_mult ? tg.mult[static_cast<std::size_t>(a)] : 1;
            ++a;
        }
        const int r0 = g.row_ptr[static_cast<std::size_t>(l)];
        const int r1 = g.row_ptr[static_cast<std::size_t>(l) + 1U];
        if (nlf >= r1 - r0) continue;  // every row of the segment in f: not in the border
        const double nl = static_cast<double>(r1 - r0);
        const std::uint64_t mask = short_mask ? short_mask[l] : 0;
        if (mask != 0) {
            std::uint64_t at_f = 0;
            for (int b = a0; b < a; ++b) at_f |= std::uint64_t{1} << short_code[static_cast<std::size_t>(b)];
            double hi = 0.0, lo = 0.0;
            dd_quotient(static_cast<double>(nlf), nl, hi, lo);
            for (int s = 0; s < t; ++s) {
                if (!((mask >> s) & 1U)) continue;
                whole[s] += static_cast<long long>((at_f >> s) & 1U);
                dd_add(frac[s], hi, lo);
            }
        } else {
            int count = 0;
            for (int r = r0; r < r1; ++r) {
                const int s = code_S[r];
                if (rows_s[s]++ == 0) touched[count++] = s;
                if (code_L[r] == f) ++rows_fs[s];
            }
            for (int x = 0; x < count; ++x) {
                const int s = touched[x];
                whole[s] += rows_fs[s];
                double hi = 0.0, lo = 0.0;
                dd_quotient(static_cast<double>(nlf * static_cast<long long>(rows_s[s])), nl, hi, lo);
                dd_add(frac[s], hi, lo);
                rows_s[s] = 0;
                rows_fs[s] = 0;
            }
        }
    }
    for (int s = 0; s < t; ++s) row[s] = dd_difference(static_cast<double>(whole[s]), frac[s]);
}

// For long calendars, apply first differences to the level counts before
// forming their outer product. A run with constant multiplicity contributes
// only at its endpoints. Two prefix sums recover the original Gram block.
// Counts include repeated periods, and periods need not be sorted or adjacent.
RPCG_EXACT_FP inline void calendar_block_part(const Geometry& g, const int* code, int t,
                                             int lo, int hi, DoubleDouble* acc, long long* totals) {
    RPCG_EXACT_FP_BODY
    int rows[kSsorMaxShort]{}, delta[kSsorMaxShort], index[kSsorMaxShort];
    for (int l = lo; l < hi; ++l) {
        const int begin = g.row_ptr[l], end = g.row_ptr[l + 1], n = end - begin;
        if (n < 2) continue;
        int first = t, last = -1;
        for (int i = begin; i < end; ++i) {
            const int s = code[i];
            ++rows[s];
            first = std::min(first, s);
            last = std::max(last, s);
        }
        if (first == last) {
            rows[first] = 0;
            continue;
        }
        int len = 0, prev = 0;
        for (int s = first; s <= std::min(t - 1, last + 1); ++s) {
            const int v = rows[s];
            totals[s] += v;
            if (v != prev) {
                index[len] = s;
                delta[len++] = v - prev;
            }
            prev = v;
            rows[s] = 0;
        }
        for (int i = 0; i < len; ++i) {
            for (int j = i; j < len; ++j) {
                const long long z = static_cast<long long>(delta[i]) * delta[j];
                double h = 0.0, e = 0.0;
                dd_quotient(static_cast<double>(z < 0 ? -z : z), static_cast<double>(n), h, e);
                dd_add(acc[index[i] * t + index[j]], z < 0 ? -h : h, z < 0 ? -e : e);
            }
        }
    }
    for (int i = 0; i < t; ++i)
        for (int j = 0; j < i; ++j) acc[i*t + j] = acc[j*t + i];
    for (int i = 0; i < t; ++i)
        for (int j = 1; j < t; ++j) {
            const auto v = acc[i*t + j - 1];
            dd_add(acc[i*t + j], v.hi, v.lo);
        }
    for (int i = 1; i < t; ++i)
        for (int j = 0; j < t; ++j) {
            const auto v = acc[(i - 1)*t + j];
            dd_add(acc[i*t + j], v.hi, v.lo);
        }
}

// Segments of at most this many rows enter S_SS through exact integer sums by
// class of n_l (short_block_part); longer ones through double-double.
constexpr int kSplitClasses = 64;

struct ShortBlockGroups {
    int consecutive = 0, gaps = 0, repeated = 0, small = 0;
};

inline int short_block_first(std::uint64_t bits) noexcept {  // bits != 0
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_ctzll(bits);
#else
    int first = 0;
    for (; (bits & 1U) == 0; bits >>= 1) ++first;
    return first;
#endif
}

// One block of segments: sum_l n_ls n_lu / n_l for s <= u and sum_l n_ls, over
// the segments with two or more levels of S (a segment with one level adds
// n_ls - n_ls^2 / n_l = 0 to every entry). The numerators of the segments of
// n_l <= kSplitClasses rows are added exactly as integers in the class of n_l
// (`classes`, kSplitClasses + 1 blocks of t x t), each class divided once at
// the end; longer segments add their quotients in double-double. The result
// goes to `acc` in double-double, s <= u.
RPCG_EXACT_FP inline void short_block_part(const Geometry& g, const int* code_S, int t, int l0, int l1,
                                           DoubleDouble* acc, long long* count, long long* classes,
                                           std::uint64_t* short_mask, bool use_runs,
                                           ShortBlockGroups* groups) {
    RPCG_EXACT_FP_BODY
    const std::size_t tt = static_cast<std::size_t>(t) * static_cast<std::size_t>(t);
    for (std::size_t i = 0; i < (static_cast<std::size_t>(kSplitClasses) + 1U) * tt; ++i) classes[i] = 0;
    int rows_s[kSplitMaxShort];
    int touched[kSplitMaxShort];
    for (int s = 0; s < t; ++s) rows_s[s] = 0;
    for (int l = l0; l < l1; ++l) {
        const int r0 = g.row_ptr[static_cast<std::size_t>(l)];
        const int r1 = g.row_ptr[static_cast<std::size_t>(l) + 1U];
        const int nl = r1 - r0;
        if (use_runs && nl <= t) {
            std::uint64_t mask = 0, twice = 0;
            for (int r = r0; r < r1; ++r) {
                const std::uint64_t bit = std::uint64_t{1} << code_S[r];
                twice |= mask & bit;
                mask |= bit;
            }
            if (twice == 0) {
                short_mask[l] = mask;
                if (nl < 2) {
                    if (groups) ++groups->small;
                    continue;
                }
                const int first = short_block_first(mask);
                const std::uint64_t packed = mask >> first;
                if ((packed & (packed + 1U)) == 0) {
                    // Class zero is unused. The last possible slot is below t*t.
                    ++classes[(nl - 2) * t + first];
                    continue;
                }
                if (groups) ++groups->gaps;
                long long* cls = classes + static_cast<std::size_t>(nl) * tt;
                for (std::uint64_t rest = mask; rest != 0; rest &= rest - 1) {
                    const int s = short_block_first(rest);
                    ++count[s];
                    for (std::uint64_t tail = rest; tail != 0; tail &= tail - 1)
                        ++cls[s * t + short_block_first(tail)];
                }
                continue;
            }
        }
        // Repeated levels (necessarily so for nl > t) retain the original order.
        if (groups) ++groups->repeated;
        int distinct = 0;
        for (int r = r0; r < r1; ++r) {
            const int s = code_S[r];
            if (rows_s[s]++ == 0) touched[distinct++] = s;
        }
        std::uint64_t mask = 0;
        if (distinct == r1 - r0)
            for (int x = 0; x < distinct; ++x) mask |= std::uint64_t{1} << touched[x];
        short_mask[l] = mask;
        if (distinct >= 2) {
            long long* cls = nl <= kSplitClasses ? classes + static_cast<std::size_t>(nl) * tt : nullptr;
            for (int x = 0; x < distinct; ++x) {
                const int s = touched[x];
                count[s] += rows_s[s];
                for (int y = x; y < distinct; ++y) {
                    const int u = touched[y];
                    const std::size_t at = static_cast<std::size_t>(std::min(s, u)) * static_cast<std::size_t>(t) +
                                           static_cast<std::size_t>(std::max(s, u));
                    const long long numerator = static_cast<long long>(rows_s[s]) * rows_s[u];
                    if (cls != nullptr) {
                        cls[at] += numerator;
                    } else {
                        double hi = 0.0, lo = 0.0;
                        dd_quotient(static_cast<double>(numerator), static_cast<double>(nl), hi, lo);
                        dd_add(acc[at], hi, lo);
                    }
                }
            }
        }
        for (int x = 0; x < distinct; ++x) rows_s[touched[x]] = 0;
    }
    if (use_runs) {
        for (int nl = 2; nl <= t; ++nl) {
            long long* cls = classes + static_cast<std::size_t>(nl) * tt;
            for (int first = 0; first + nl <= t; ++first) {
                long long& slot = classes[(nl - 2) * t + first];
                const long long n = slot;
                if (n == 0) continue;
                slot = 0;
                if (groups) groups->consecutive += static_cast<int>(n);
                for (int s = first; s < first + nl; ++s) {
                    count[s] += n;
                    for (int u = s; u < first + nl; ++u) cls[s * t + u] += n;
                }
            }
        }
    }
    for (int nl = 2; nl <= kSplitClasses; ++nl) {
        const long long* cls = classes + static_cast<std::size_t>(nl) * tt;
        for (std::size_t at = 0; at < tt; ++at) {
            if (cls[at] == 0) continue;
            double hi = 0.0, lo = 0.0;
            dd_quotient(static_cast<double>(cls[at]), static_cast<double>(nl), hi, lo);
            dd_add(acc[at], hi, lo);
        }
    }
}

constexpr int kSplitStackRows = 64;

// The codes are in segment order, because the original geometry is unmerged.
// Short segments use a small list, long ones sort in preallocated scratch.
// Count and fill use the same traversal; the cells are stored by large code.
inline int split_segment_cells(const int* code, int rows, int* scratch, int* levels, int* mult) {
    int distinct = 0;
    if (rows <= kSplitStackRows) {
        std::pair<int, int> seen[kSplitStackRows];
        for (int i = 0; i < rows; ++i) {
            int j = 0;
            while (j < distinct && seen[j].first != code[i]) ++j;
            if (j == distinct) seen[distinct++] = {code[i], 1};
            else ++seen[j].second;
        }
        if (levels != nullptr) {
            std::sort(seen, seen + distinct);
            for (int j = 0; j < distinct; ++j) {
                levels[j] = seen[j].first;
                mult[j] = seen[j].second;
            }
        }
        return distinct;
    }
    std::copy_n(code, rows, scratch);
    std::sort(scratch, scratch + rows);
    for (int i = 0; i < rows;) {
        const int begin = i++;
        while (i < rows && scratch[i] == scratch[begin]) ++i;
        if (levels != nullptr) {
            levels[distinct] = scratch[begin];
            mult[distinct] = i - begin;
        }
        ++distinct;
    }
    return distinct;
}

// Build the cells of S_LL and read its transpose from runs of the original
// large transpose. A segment with only one large level contributes no cells.
inline bool build_split_pair(const Geometry& g, const Config& cfg, const Team& team,
                             const std::vector<std::size_t>& scratch_at, Geometry& pair, Report& rep) {
    const int pos = g.split_large;
    const int* code = g.cc[static_cast<std::size_t>(pos)];
    const Transpose& from = g.tr[static_cast<std::size_t>(pos)];
    const int m = g.offset[static_cast<std::size_t>(pos) + 1U] - g.offset[static_cast<std::size_t>(pos)];
    const int B = std::max(1, cfg.blocks);
    const int parts = static_cast<int>(g.row_bounds.size()) - 1;
    pair.nb = 1;
    pair.L = g.L;
    pair.offset = {0, m};
    pair.large.assign(1, 1);

    Buffer<int> scratch;
    scratch.allocate(scratch_at.back());
    pair.cell_ptr_own.allocate(static_cast<std::size_t>(g.L) + 1U);
    pair.cell_ptr_own[0] = 0;
    ProfileLaps laps(cfg.profile_setup);
    team.run(parts, [&](int b) {
        int* own = scratch.data() + scratch_at[static_cast<std::size_t>(b)];
        for (int l = g.row_bounds[b]; l < g.row_bounds[b + 1]; ++l) {
            const int count = split_segment_cells(code + g.row_ptr[l], rows_of(g, l), own, nullptr, nullptr);
            pair.cell_ptr_own[static_cast<std::size_t>(l) + 1U] = count > 1 ? count : 0;
        }
    });
    for (int l = 0; l < g.L; ++l) {
        int& end = pair.cell_ptr_own[static_cast<std::size_t>(l) + 1U];
        if (end > 0) ++pair.L_op;
        end += pair.cell_ptr_own[l];
    }
    pair.C_op = pair.C = pair.cell_ptr_own[g.L];
    laps.lap(rep.split_pair.cell_count);
    if (pair.C_op != g.split_pair_cells) return false;
    pair.cell_ptr = pair.cell_ptr_own.data();
    pair.cell_code_own.resize(1);
    pair.cell_code_own[0].allocate(static_cast<std::size_t>(pair.C));
    pair.mult_own.allocate(static_cast<std::size_t>(pair.C));
    pair.cc.assign(1, pair.cell_code_own[0].data());
    pair.mult = pair.mult_own.data();
    team.run(parts, [&](int b) {
        int* own = scratch.data() + scratch_at[static_cast<std::size_t>(b)];
        for (int l = g.row_bounds[b]; l < g.row_bounds[b + 1]; ++l) {
            const int start = pair.cell_ptr[l];
            if (start == pair.cell_ptr[l + 1]) continue;
            split_segment_cells(code + g.row_ptr[l], rows_of(g, l), own,
                                pair.cell_code_own[0].data() + start, pair.mult_own.data() + start);
        }
    });
    laps.lap(rep.split_pair.cell_fill);
    scratch.release();

    // SSOR only assembles the graph. The original geometry serves all D10 checks.
    std::vector<int> prefix;
    if (!cfg.use_ssor) {
        pair.op_seg.allocate(static_cast<std::size_t>(pair.L_op));
        prefix.resize(static_cast<std::size_t>(pair.L_op) + 1U, 0);
        int segment = 0;
        for (int l = 0; l < g.L; ++l) {
            if (pair.cell_ptr[l] == pair.cell_ptr[l + 1]) continue;
            pair.op_seg[segment++] = l;
            prefix[segment] = pair.cell_ptr[l + 1];
        }
        pair.op_bounds = balanced_bounds(prefix.data(), pair.L_op, B);
        pair.seg_inv.allocate(static_cast<std::size_t>(g.L));
        std::memcpy(pair.seg_inv.data(), g.seg_inv.data(), sizeof(double) * static_cast<std::size_t>(g.L));
    }

    pair.tr.resize(1);
    Transpose& t = pair.tr[0];
    t.has_mult = true;
    t.other.resize(1);
    t.ptr.allocate(static_cast<std::size_t>(m) + 1U);
    auto each_run = [&](int level, auto&& emit) {
        int a = from.ptr[level];
        const int end = from.ptr[static_cast<std::size_t>(level) + 1U];
        while (a < end) {
            const int l = from.seg[a];
            int multiplicity = 0;
            do {
                multiplicity += from.has_mult ? from.mult[a] : 1;
                ++a;
            } while (a < end && from.seg[a] == l);
            if (multiplicity < rows_of(g, l)) emit(l, multiplicity);
        }
    };
    const int units = (m - 1) / kVectorUnit + 1;
    ProfileLaps transpose_laps(cfg.profile_setup);
    team.run(units, [&](int unit) {
        const int lo = unit * kVectorUnit;
        const int hi = lo + std::min(kVectorUnit, m - lo);
        for (int lev = lo; lev < hi; ++lev) {
            int count = 0;
            each_run(lev, [&](int, int) { ++count; });
            t.ptr[static_cast<std::size_t>(lev) + 1U] = count;
        }
    });
    t.ptr[0] = 0;
    for (int lev = 0; lev < m; ++lev) t.ptr[static_cast<std::size_t>(lev) + 1U] += t.ptr[lev];
    transpose_laps.lap(rep.split_pair.transpose_count);
    if (t.ptr[m] != pair.C_op) return false;
    t.seg.allocate(static_cast<std::size_t>(pair.C_op));
    t.mult.allocate(static_cast<std::size_t>(pair.C_op));

    const int item_size = static_cast<int>(std::max<long long>(1024, pair.C_op / (4LL * B) + 1));
    if (!cfg.use_ssor) t.item_ptr.allocate(static_cast<std::size_t>(m) + 1U);
    team.run(units, [&](int unit) {
        const int lo = unit * kVectorUnit;
        const int hi = lo + std::min(kVectorUnit, m - lo);
        for (int lev = lo; lev < hi; ++lev) {
            int a = t.ptr[lev];
            each_run(lev, [&](int l, int multiplicity) {
                t.seg[a] = l;
                t.mult[a++] = multiplicity;
            });
            if (cfg.use_ssor) continue;
            const int len = a - t.ptr[lev];
            t.item_ptr[static_cast<std::size_t>(lev) + 1U] = len > 0 ? (len - 1) / item_size + 1 : 0;
        }
    });
    transpose_laps.lap(rep.split_pair.transpose_fill);
    if (cfg.use_ssor) return true;
    t.item_ptr[0] = 0;
    for (int lev = 0; lev < m; ++lev) t.item_ptr[static_cast<std::size_t>(lev) + 1U] += t.item_ptr[lev];
    t.items = t.item_ptr[m];
    t.item_level.allocate(static_cast<std::size_t>(t.items));
    t.item_begin.allocate(static_cast<std::size_t>(t.items));
    t.item_end.allocate(static_cast<std::size_t>(t.items));
    team.run(units, [&](int unit) {
        const int lo = unit * kVectorUnit;
        const int hi = lo + std::min(kVectorUnit, m - lo);
        for (int lev = lo; lev < hi; ++lev) {
            int at = t.item_ptr[lev];
            const int end = t.ptr[static_cast<std::size_t>(lev) + 1U];
            for (int a = t.ptr[lev]; a < end; ++at) {
                t.item_level[at] = lev;
                t.item_begin[at] = a;
                a += std::min(item_size, end - a);
                t.item_end[at] = a;
            }
        }
    });
    prefix.resize(static_cast<std::size_t>(t.items) + 1U);
    for (int it = 0; it < t.items; ++it)
        prefix[static_cast<std::size_t>(it) + 1U] = prefix[it] + (t.item_end[it] - t.item_begin[it]);
    t.item_blocks = balanced_bounds(prefix.data(), t.items, 8 * B);
    return true;
}

// Count directed pairs of original cells in each eliminated segment. This is
// an upper bound on the expanded graph work after the large levels collapse;
// the SSOR builder still counts the actual pairs and admits its storage.
inline long long segment_pair_upper_bound(const Geometry& g, const Team& team) {
    const int parts = std::max(1, std::min(g.L, static_cast<int>(g.all_bounds.size()) - 1));
    std::atomic<long long> total{0};
    team.run(parts, [&](int b) {
        long long pairs = 0;
        const int end = static_cast<int>(part_begin(g.L, b + 1, parts));
        for (int l = static_cast<int>(part_begin(g.L, b, parts)); l < end; ++l) {
            const long long cells = g.cell_ptr[l + 1] - g.cell_ptr[l];
            pairs += cells * (cells - 1);
        }
        total.fetch_add(pairs, std::memory_order_relaxed);
    });
    // At most C(C-1), with C <= INT_MAX. Integer addition is exact regardless
    // of which worker completes each segment block first.
    return total.load(std::memory_order_relaxed);
}

inline SplitReason split_admission(const Geometry& g, const Config& cfg, Report& rep,
                                    bool auto_pair_work_fits = false) {
    if (!(cfg.chat_stop > 0.0)) return kSplitStop;
    if (g.split_large < 0 || g.C_op == 0) return kSplitShape;
    const int jL = g.split_large;
    const int m = g.offset[jL + 1] - g.offset[jL];
    const int t = g.m - m;
    const long double cost = 2.2L * g.split_pair_cells + static_cast<long double>(m) * t;
    rep.split_cells = g.split_pair_cells;
    rep.split_cost = static_cast<double>(cost / g.C_op);
    // The Jacobi split streams the entire border on every application.
    // SSOR can skip empty positions. Permit low-mobility panels with a
    // wider sparse border, still subject to the full assembly budgets.
    if (cfg.use_ssor && (4.0L * g.split_pair_cells <= g.C_op || (cfg.auto_ssor && auto_pair_work_fits)) &&
        static_cast<long double>(m) * t <= 3.0L * g.C_op)
        return kSplitUnused;
    return cost <= 0.8L * g.C_op ? kSplitUnused : kSplitCost;
}

// Reserve and form the alternative operator after the original workspace has
// been admitted. No allocation inside a Team region can escape as an exception.
inline SplitReason build_split(const Geometry& g, const Config& cfg, const Team& team, int lanes,
                               Report& rep, std::unique_ptr<Split>& storage) {
    const int jL = g.split_large;
    const int jS = 1 - jL;
    const int off_L = g.offset[jL];
    const int off_S = g.offset[jS];
    const int m = g.offset[jL + 1] - off_L;
    const int t = g.offset[jS + 1] - off_S;
    if (t > (cfg.use_ssor ? kSsorMaxShort : kSplitMaxShort)) return kSplitShape;
    const bool calendar = t > kSplitMaxShort;
    auto first_moved = [&](int offset, int levels) {
        for (int i = 0; i < levels; ++i)
            if (g.minv[static_cast<std::size_t>(offset + i)] > 0.0) return i;
        return -1;
    };
    const int anchor_L = first_moved(off_L, m);
    const int anchor_S = first_moved(off_S, t);
    if (anchor_L < 0 || anchor_S < 0) return kSplitShape;

    const int row_parts = static_cast<int>(g.row_bounds.size()) - 1;
    std::vector<int> widest(static_cast<std::size_t>(row_parts));
    team.run(row_parts, [&](int b) {
        int max_rows = 0;
        for (int l = g.row_bounds[b]; l < g.row_bounds[b + 1]; ++l)
            max_rows = std::max(max_rows, rows_of(g, l));
        widest[b] = max_rows;
    });
    std::vector<std::size_t> scratch_at(static_cast<std::size_t>(row_parts) + 1U, 0);
    for (int b = 0; b < row_parts; ++b) {
        // The products of two counts must be exactly representable in double.
        if (widest[b] > (1 << 26)) return kSplitCounts;
        scratch_at[static_cast<std::size_t>(b) + 1U] =
            scratch_at[b] + (widest[b] > kSplitStackRows ? static_cast<std::size_t>(widest[b]) : 0U);
    }

    const int units = (m - 1) / kVectorUnit + 1;
    const int parts = static_cast<int>(g.all_bounds.size()) - 1;
    const long double cells = g.split_pair_cells;
    const long double items = m + cells / 1024.0L + 1.0L;
    const long double tt = static_cast<long double>(t) * t;
    // Cells and transpose, segment/level pointers and bounds, part/item
    // buffers, sorting scratch, mask and per-block accumulators of S_SS.
    const long double bytes = 4096.0L + 96.0L * std::max(1, cfg.blocks) + 16.0L * cells +
        28.0L * g.L + 8.0L * m + (16.0L + 8.0L * lanes) * items + 4.0L * scratch_at.back() +
        8.0L * (static_cast<long double>(m) * t + tt + static_cast<long double>(units) * t * lanes) +
        parts * (sizeof(long long) * t + (sizeof(DoubleDouble) +
                 (calendar ? 0U : sizeof(long long) * (kSplitClasses + 1))) * tt);
    const std::size_t used = rep.bytes + rep.apply_extra;
    if (used > cfg.memory_budget || bytes > static_cast<long double>(cfg.memory_budget - used))
        return kSplitMemory;
    rep.split_bytes = static_cast<std::size_t>(std::ceil(bytes));

    auto split = std::make_unique<Split>();
    split->off_L = off_L;
    split->off_S = off_S;
    split->m_L = m;
    split->t = t;
    split->anchor_L = anchor_L;
    split->anchor_S = anchor_S;
    split->units = units;
    auto t0 = std::chrono::steady_clock::now();
    if (!build_split_pair(g, cfg, team, scratch_at, split->g2, rep)) return kSplitGeometry;
    rep.split_geometry_seconds = seconds_since(t0);
    if (!cfg.use_ssor) {
        split->work2.prefetch_cells = 0;
        split->work2.partials.resize(1);
        split->work2.partials[0].allocate(static_cast<std::size_t>(split->g2.tr[0].items) * lanes);
    }
    split->border.allocate(static_cast<std::size_t>(m) * t);
    const std::size_t block_size = static_cast<std::size_t>(t) * t;
    split->short_block.allocate(block_size);
    if (!cfg.use_ssor) split->part.allocate(static_cast<std::size_t>(units) * t * lanes);
    if (cfg.test_fail_split_alloc) throw std::bad_alloc();

    const int* code_L = g.cc[jL];
    const int* code_S = g.cc[jS];
    Buffer<std::uint64_t> short_mask;
    if (!calendar) short_mask.allocate(static_cast<std::size_t>(g.L));
    const bool use_runs = cfg.use_ssor && cfg.ssor_setup && !calendar;
    const bool trace_groups = use_runs && cfg.ssor_setup_trace;
    std::atomic<int> consecutive{0}, gaps{0}, repeated{0}, small{0};
    t0 = std::chrono::steady_clock::now();
    {
        const std::size_t class_size = (static_cast<std::size_t>(kSplitClasses) + 1U) * block_size;
        std::vector<DoubleDouble> acc(static_cast<std::size_t>(parts) * block_size);
        std::vector<long long> count(static_cast<std::size_t>(parts) * t, 0);
        Buffer<long long> classes;
        if (!calendar) classes.allocate(static_cast<std::size_t>(parts) * class_size);
        team.run(parts, [&](int b) {
            if (calendar) {
                calendar_block_part(g, code_S, t, g.all_bounds[b], g.all_bounds[b + 1],
                                    acc.data() + static_cast<std::size_t>(b) * block_size,
                                    count.data() + static_cast<std::size_t>(b) * t);
                return;
            }
            ShortBlockGroups groups;
            short_block_part(g, code_S, t, g.all_bounds[b], g.all_bounds[b + 1],
                             acc.data() + static_cast<std::size_t>(b) * block_size,
                             count.data() + static_cast<std::size_t>(b) * t,
                             classes.data() + static_cast<std::size_t>(b) * class_size, short_mask.data(),
                             use_runs, trace_groups ? &groups : nullptr);
            if (trace_groups) {
                consecutive.fetch_add(groups.consecutive, std::memory_order_relaxed);
                gaps.fetch_add(groups.gaps, std::memory_order_relaxed);
                repeated.fetch_add(groups.repeated, std::memory_order_relaxed);
                small.fetch_add(groups.small, std::memory_order_relaxed);
            }
        });
        double* block = split->short_block.data();
        for (int s = 0; s < t; ++s) {
            for (int u = s; u < t; ++u) {
                const std::size_t at = static_cast<std::size_t>(s) * t + u;
                DoubleDouble total;
                long long n_s = 0;
                for (int b = 0; b < parts; ++b) {
                    const DoubleDouble& piece = acc[static_cast<std::size_t>(b) * block_size + at];
                    dd_add(total, piece.hi, piece.lo);
                    if (s == u) n_s += count[static_cast<std::size_t>(b) * t + s];
                }
                const double value = dd_difference(static_cast<double>(n_s), total);
                block[at] = value;
                block[static_cast<std::size_t>(u) * t + s] = value;
            }
        }
    }
    rep.split_block_seconds = seconds_since(t0);
    if (trace_groups)
        std::fprintf(stderr, "xhdfe reduced_pcg event=split_block_groups levels=%d groups=%d "
                     "consecutive=%d gaps=%d repeated=%d small=%d\n",
                     t, g.L, consecutive.load(std::memory_order_relaxed), gaps.load(std::memory_order_relaxed),
                     repeated.load(std::memory_order_relaxed), small.load(std::memory_order_relaxed));

    t0 = std::chrono::steady_clock::now();
    const Transpose& large = g.tr[jL];
    double* border = split->border.data();
    team.run(units, [&](int unit) {
        const int lo = unit * kVectorUnit;
        const int hi = lo + std::min(kVectorUnit, m - lo);
        for (int f = lo; f < hi; ++f)
            split_border_level(g, large, jS, code_L, code_S, short_mask.data(), t, f,
                               border + static_cast<std::size_t>(f) * t);
    });
    rep.split_border_seconds = seconds_since(t0);
    storage = std::move(split);
    return kSplitUsed;
}

// One unit of levels of L of the border's product: q_L[f] += S_LS[f, :] dS
// (dS = p_S - p_S[anchor_S]), and part += S_LS[f, :]' (p_L[f] - p_L[anchor_L]).
template <int W>
RPCG_EXACT_FP inline void border_unit(const Split& sp, const double* p_L, const double* dS, double* q_L, int unit,
                                      double* part) {
    RPCG_EXACT_FP_BODY
    const int t = sp.t;
    for (int i = 0; i < t * W; ++i) part[i] = 0.0;
    const double* border = sp.border.data();
    const int f0 = unit * kVectorUnit;
    const int f1 = f0 + std::min(kVectorUnit, sp.m_L - f0);
    for (int f = f0; f < f1; ++f) {
        const double* row = border + static_cast<std::size_t>(f) * static_cast<std::size_t>(t);
        double acc[W];
        for (int w = 0; w < W; ++w) acc[w] = 0.0;
        double dL[W];
        const double* anchor = p_L + static_cast<std::size_t>(sp.anchor_L) * W;
        for (int w = 0; w < W; ++w) dL[w] = p_L[static_cast<std::size_t>(f) * W + static_cast<std::size_t>(w)] - anchor[w];
        for (int s = 0; s < t; ++s) {
            const double b = row[s];
            for (int w = 0; w < W; ++w) {
                acc[w] += b * dS[s * W + w];
                part[s * W + w] += b * dL[w];
            }
        }
        double* q = q_L + static_cast<std::size_t>(f) * W;
        for (int w = 0; w < W; ++w) q[w] += acc[w];
    }
}

// The short part of the product: q_S = sum over units of the parts, in order,
// plus S_SS dS.
template <int W>
RPCG_EXACT_FP inline void short_product(const Split& sp, const double* dS, double* q_S) {
    RPCG_EXACT_FP_BODY
    const int t = sp.t;
    const double* part = sp.part.data();
    const double* block = sp.short_block.data();
    for (int s = 0; s < t; ++s) {
        for (int w = 0; w < W; ++w) {
            double sum = 0.0;
            for (int unit = 0; unit < sp.units; ++unit)
                sum += part[(static_cast<std::size_t>(unit) * static_cast<std::size_t>(t) + static_cast<std::size_t>(s)) * W +
                            static_cast<std::size_t>(w)];
            for (int u = 0; u < t; ++u) sum += block[s * t + u] * dS[u * W + w];
            q_S[static_cast<std::size_t>(s) * W + static_cast<std::size_t>(w)] = sum;
        }
    }
}

// out = S in through the split (Config::split_short). T is the scratch of the
// segment means, as in apply_operator: the two-effect geometry has the same
// segments as g.
template <int W>
inline void apply_split(Split& sp, const Team& team, const double* in, double* out, double* T) {
    const double* p_L = in + static_cast<std::size_t>(sp.off_L) * W;
    const double* p_S = in + static_cast<std::size_t>(sp.off_S) * W;
    double* q_L = out + static_cast<std::size_t>(sp.off_L) * W;
    double* q_S = out + static_cast<std::size_t>(sp.off_S) * W;
    apply_operator<W, true>(sp.g2, team, p_L, q_L, T, sp.work2);
    double dS[kSplitMaxShort * W];
    const double* anchor = p_S + static_cast<std::size_t>(sp.anchor_S) * W;
    for (int s = 0; s < sp.t; ++s)
        for (int w = 0; w < W; ++w)
            dS[s * W + w] = p_S[static_cast<std::size_t>(s) * W + static_cast<std::size_t>(w)] - anchor[w];
    double* part = sp.part.data();
    const std::size_t stride = static_cast<std::size_t>(sp.t) * W;
    team.run(sp.units, [&](int unit) {
        border_unit<W>(sp, p_L, dS, q_L, unit, part + static_cast<std::size_t>(unit) * stride);
    });
    short_product<W>(sp, dS, q_S);
}

// Keep the full operator while the joint factor can still be selected.
// A closed probe without a factor cannot re-enter it in a later group.
template <int W>
inline void apply_search_direction(const Config& cfg, const Geometry& g, const Team& team,
                                   const double* in, double* out, double* T, Work& work, Report& rep) {
    if (work.split_storage != nullptr &&
        (cfg.escalation == nullptr || (rep.escalation.closed && !rep.escalation.built))) {
        if (rep.split_reason == kSplitUnused) {
            const auto t0 = std::chrono::steady_clock::now();
            try {
                rep.split_reason = build_split(g, cfg, team, W, rep, *work.split_storage);
            } catch (const std::bad_alloc&) {
                rep.split_reason = kSplitAlloc;
            }
            rep.split_seconds = seconds_since(t0);
        }
        if (rep.split_reason == kSplitUsed) {
            apply_split<W>(**work.split_storage, team, in, out, T);
            ++rep.split_applies;
            return;
        }
        work.split_storage = nullptr;
    }
#if defined(XHDFE_PERIODIC_PCG_SEARCH) && RPCG_HINTED_SEGMENT_KERNEL
    apply_operator<W>(g, team, in, out, T, work, true);
#else
    apply_operator<W>(g, team, in, out, T, work);
#endif
}

// Per-lane sums over the reduced vector, in fixed units added in order. The
// body updates level i and adds its contributions to acc[s * W + w].
template <int W, int S, class Body>
inline void lane_sums(int m, const Team& team, Work& work, double* total, Body&& body) {
    const int units = std::max(1, (m + kVectorUnit - 1) / kVectorUnit);
    double* buffer = work.units.data();
    team.run(units, [&](int unit) {
        double acc[S * W];
        for (int s = 0; s < S * W; ++s) acc[s] = 0.0;
        const int i1 = std::min(m, (unit + 1) * kVectorUnit);
        for (int i = unit * kVectorUnit; i < i1; ++i) body(i, acc);
        std::memcpy(buffer + static_cast<std::size_t>(unit) * S * W, acc, sizeof(acc));
    });
    for (int s = 0; s < S * W; ++s) total[s] = 0.0;
    for (int unit = 0; unit < units; ++unit)
        for (int s = 0; s < S * W; ++s) total[s] += buffer[static_cast<std::size_t>(unit) * S * W + static_cast<std::size_t>(s)];
}

// Rows of a vector over the reduced levels (x, or a private copy of g) that a
// pass visiting items in increasing order reads or adds to, requested
// Config::prefetch_cells items before (the distance of the operator's segment
// pass; 30nov2026), with code[j][i] the code of remaining effect j at item i:
// only for the effects whose rows do not fit in cache (kPrefetchMinBytes, the
// rule of hinted_effects). Used only inside RPCG_EXACT_FP kernels (rhs_segment,
// residual_rows), where the compiler may not reassociate the sums: a request
// placed in a loop compiled under the build's fast-math flags changed the bits
// of the recovery of a1 in one merged shape (contract, 30nov2026), so that loop
// has none. A request adds no term to any sum and changes no order: the bits are
// those of the kernels without it (tests/reduced_pcg_ahead_hints_contract.py).
// GCC and Clang builds; no effect is hinted elsewhere or with prefetch_cells 0.
struct AheadHints {
    int hints = 0;
    int offset[kMaxRemaining] = {};
    const int* code_ahead[kMaxRemaining] = {};
    long long last = 0;  // the items below this one have an item `ahead` on
};

inline AheadHints ahead_hints(const Geometry& g, const int* const* code, long long items, int ahead,
                              std::size_t lanes) noexcept {
    AheadHints h;
#if defined(__GNUC__) || defined(__clang__)
    if (ahead > 0 && ahead < items && g.nb <= kMaxRemaining)
        for (int j = 0; j < g.nb; ++j) {
            const std::size_t levels = static_cast<std::size_t>(g.offset[static_cast<std::size_t>(j) + 1U] -
                                                                g.offset[static_cast<std::size_t>(j)]);
            if (levels * lanes * sizeof(double) < kPrefetchMinBytes) continue;
            h.offset[h.hints] = g.offset[static_cast<std::size_t>(j)];
            h.code_ahead[h.hints] = code[j] + ahead;
            ++h.hints;
        }
    h.last = h.hints > 0 ? items - ahead : 0;
#else
    (void)g;
    (void)code;
    (void)items;
    (void)ahead;
    (void)lanes;
#endif
    return h;
}

// Items = positions of the RHS pass (rhs_segment): cells only where every cell
// is one row (no merge), so g.cc gives the code of each position in order.
inline AheadHints position_hints(const Geometry& g, int ahead, std::size_t lanes) noexcept {
    if (g.merged || g.mult != nullptr) return AheadHints{};
    return ahead_hints(g, g.cc.data(), g.C, ahead, lanes);
}

// Items = rows, in row order (p.codes): the gathers of residual_rows.
inline AheadHints row_hints(const Problem& p, const Geometry& g, int ahead, std::size_t lanes) noexcept {
    const int* code[kMaxRemaining] = {};
    if (g.nb > kMaxRemaining) return AheadHints{};
    for (int j = 0; j < g.nb; ++j) code[j] = p.codes[g.remaining[static_cast<std::size_t>(j)]];
    return ahead_hints(g, code, g.n, ahead, lanes);
}

// One segment of the RHS pass: the level mean as hi + delta (hi the rounded
// mean, delta the mean of v - hi), the deviations (v - hi) - delta scattered
// into the private copy `acc` of g, and the per-column sums in `st`. `hints`
// (position_hints, may be null) only requests rows of `acc` ahead.
template <int W>
RPCG_EXACT_FP inline void rhs_segment(const Problem& p, const Geometry& g, int l, const double* const* col,
                                      int width, const double* origin, double* mean, double* delta,
                                      double* acc, double* st, const AheadHints* hints = nullptr) {
    RPCG_EXACT_FP_BODY
    const int r0 = g.row_ptr[static_cast<std::size_t>(l)];
    const int r1 = g.row_ptr[static_cast<std::size_t>(l) + 1U];
    for (int w = 0; w < W; ++w) {
        mean[w] = 0.0;
        delta[w] = 0.0;
    }
    if (r0 == r1) return;
    const int* perm = g.sorted ? nullptr : g.perm.data();
    for (int rr = r0; rr < r1; ++rr) {
        const int row = perm != nullptr ? perm[rr] : rr;
        for (int w = 0; w < width; ++w) mean[w] += col[w][row];
    }
    const double inv = g.seg_inv[static_cast<std::size_t>(l)];
    for (int w = 0; w < width; ++w) mean[w] *= inv;
    for (int rr = r0; rr < r1; ++rr) {
        const int row = perm != nullptr ? perm[rr] : rr;
        for (int w = 0; w < width; ++w) delta[w] += col[w][row] - mean[w];
    }
    for (int w = 0; w < width; ++w) delta[w] *= inv;
    for (int rr = r0; rr < r1; ++rr) {
#if defined(__GNUC__) || defined(__clang__)
        if (hints != nullptr && rr < hints->last)
            for (int q = 0; q < hints->hints; ++q)
                __builtin_prefetch(acc + static_cast<std::size_t>(hints->offset[q] + hints->code_ahead[q][rr]) * W, 1, 3);
#endif
        const int row = perm != nullptr ? perm[rr] : rr;
        double d[W];
        for (int w = 0; w < width; ++w) {
            const double v = col[w][row];
            d[w] = (v - mean[w]) - delta[w];
            const double shifted = v - origin[w];
            st[0 * W + w] += v * v;
            st[1 * W + w] += d[w] * d[w];
            st[2 * W + w] += v;
            st[3 * W + w] += shifted;
            st[4 * W + w] += shifted * shifted;
        }
        for (int j = 0; j < g.nb; ++j) {
            const int code = p.codes[g.remaining[static_cast<std::size_t>(j)]][row];
            double* dst = acc + static_cast<std::size_t>(g.offset[static_cast<std::size_t>(j)] + code) * W;
            for (int w = 0; w < width; ++w) dst[w] += d[w];
        }
    }
}

// Rows [i0, i1) of v - D1 a1 - D2 x as (v - hi) - (small + D2 x), small =
// delta - mean(D2 x) of the row's level of e. Writes `res` (when given) or
// adds the squares of the masked lanes to `acc`. `hints` (row_hints, may be
// null) only requests rows of `x` ahead.
template <int W>
RPCG_EXACT_FP inline void residual_rows(const Problem& p, const Geometry& g, int i0, int i1, const double* x,
                                        const double* hi_table, const double* small_table,
                                        const double* const* col, double* const* res, int width,
                                        const bool* mask, double* acc, const AheadHints* hints = nullptr) {
    RPCG_EXACT_FP_BODY
    const int* key = p.codes[g.e];
    for (int i = i0; i < i1; ++i) {
#if defined(__GNUC__) || defined(__clang__)
        if (hints != nullptr && i < hints->last)
            for (int q = 0; q < hints->hints; ++q)
                __builtin_prefetch(x + static_cast<std::size_t>(hints->offset[q] + hints->code_ahead[q][i]) * W, 0, 3);
#endif
        double s[W];
        for (int w = 0; w < W; ++w) s[w] = 0.0;
        for (int j = 0; j < g.nb; ++j) {
            const double* src = x + static_cast<std::size_t>(g.offset[static_cast<std::size_t>(j)] +
                                                             p.codes[g.remaining[static_cast<std::size_t>(j)]][i]) * W;
            for (int w = 0; w < W; ++w) s[w] += src[w];
        }
        const double* hi = hi_table + static_cast<std::size_t>(key[i]) * W;
        const double* small = small_table + static_cast<std::size_t>(key[i]) * W;
        if (res != nullptr) {
            for (int w = 0; w < width; ++w) res[w][i] = (col[w][i] - hi[w]) - (small[w] + s[w]);
        } else {
            for (int w = 0; w < width; ++w) {
                if (!mask[w]) continue;
                const double d = (col[w][i] - hi[w]) - (small[w] + s[w]);
                acc[w] += d * d;
            }
        }
    }
}

#if RPCG_FIXED_LOOPS
// rhs_segment and residual_rows over tables of consecutive rows (Config::fixed_loops, 24dec2026): the columns of a
// group are copied, by row, into a table that stays in the first level of cache, and each loop runs over the table
// with the lanes side by side. Every sum keeps its terms and their order, so the bits are those of the two functions.
constexpr int kTableRows = 256;

template <int W>
inline void rows_to_table(const double* const* col, int r0, int rows, double* table) noexcept {
    int w = 0;
    for (; w + 1 < W; w += 2) {
        const double* const a = col[w] + r0;
        const double* const b = col[w + 1] + r0;
        double* out = table + w;
        int i = 0;
        for (; i + 1 < rows; i += 2, out += 2 * W) {
            const float64x2_t x = vld1q_f64(a + i), y = vld1q_f64(b + i);
            vst1q_f64(out, vzip1q_f64(x, y));
            vst1q_f64(out + W, vzip2q_f64(x, y));
        }
        if (i < rows) {
            out[0] = a[i];
            out[1] = b[i];
        }
    }
    if (w < W)
        for (int i = 0; i < rows; ++i) table[static_cast<std::size_t>(i) * W + w] = col[w][r0 + i];
}

template <int W>
inline void table_to_rows(const double* table, int r0, int rows, double* const* col) noexcept {
    int w = 0;
    for (; w + 1 < W; w += 2) {
        double* const a = col[w] + r0;
        double* const b = col[w + 1] + r0;
        const double* from = table + w;
        int i = 0;
        for (; i + 1 < rows; i += 2, from += 2 * W) {
            const float64x2_t x = vld1q_f64(from), y = vld1q_f64(from + W);
            vst1q_f64(a + i, vzip1q_f64(x, y));
            vst1q_f64(b + i, vzip2q_f64(x, y));
        }
        if (i < rows) {
            a[i] = from[0];
            b[i] = from[1];
        }
    }
    if (w < W)
        for (int i = 0; i < rows; ++i) col[w][r0 + i] = table[static_cast<std::size_t>(i) * W + w];
}

template <int W>
RPCG_EXACT_FP inline void weighted_rhs_segment(const Problem& p, const Geometry& g, int l, const double* const* col,
                                               int width, const double* origin, double* mean, double* delta,
                                               double* acc, double* st);  // reduced_schur_weighted.hpp

// Segments [l0, l1) of sorted rows, W columns: rhs_segment, or weighted_rhs_segment.
template <int W, bool Weighted>
RPCG_EXACT_FP inline void rhs_tables(const Problem& p, const Geometry& g, int l0, int l1, const double* const* col,
                                     const double* origin, double* vbar, double* corr, double* acc, double* st,
                                     const AheadHints* hints) {
    RPCG_EXACT_FP_BODY
    double table[kTableRows * W], away[kTableRows * W], mass[Weighted ? kTableRows : 1];
    const int* const row_ptr = g.row_ptr.data();
    int l = l0;
    while (l < l1) {
        const int r0 = row_ptr[l];
        int last = l + 1;
        while (last < l1 && row_ptr[last + 1] - r0 <= kTableRows) ++last;
        const int rows = row_ptr[last] - r0;
        if (rows > kTableRows) {  // one segment longer than the table
            double* const hi = vbar + static_cast<std::size_t>(l) * W;
            double* const small = corr + static_cast<std::size_t>(l) * W;
            if constexpr (Weighted) weighted_rhs_segment<W>(p, g, l, col, W, origin, hi, small, acc, st);
            else rhs_segment<W>(p, g, l, col, W, origin, hi, small, acc, st, hints);
            ++l;
            continue;
        }
        rows_to_table<W>(col, r0, rows, table);
        if constexpr (Weighted)
            for (int i = 0; i < rows; ++i) mass[i] = row_weight(p, r0 + i);
        for (; l < last; ++l) {
            const int i0 = row_ptr[l] - r0, i1 = row_ptr[l + 1] - r0;
            double mean[W] = {}, delta[W] = {};
            if (i0 < i1) {
                const double inv = g.seg_inv[static_cast<std::size_t>(l)];
                for (int i = i0; i < i1; ++i) {
                    const double* const v = table + static_cast<std::size_t>(i) * W;
                    if constexpr (Weighted) for (int w = 0; w < W; ++w) mean[w] += mass[i] * v[w];
                    else for (int w = 0; w < W; ++w) mean[w] += v[w];
                }
                for (int w = 0; w < W; ++w) mean[w] *= inv;
                for (int i = i0; i < i1; ++i) {
                    const double* const v = table + static_cast<std::size_t>(i) * W;
                    if constexpr (Weighted) for (int w = 0; w < W; ++w) delta[w] += mass[i] * (v[w] - mean[w]);
                    else for (int w = 0; w < W; ++w) delta[w] += v[w] - mean[w];
                }
                for (int w = 0; w < W; ++w) delta[w] *= inv;
                for (int i = i0; i < i1; ++i)
                    for (int w = 0; w < W; ++w)
                        away[static_cast<std::size_t>(i) * W + w] =
                            (table[static_cast<std::size_t>(i) * W + w] - mean[w]) - delta[w];
            }
            std::memcpy(vbar + static_cast<std::size_t>(l) * W, mean, sizeof(mean));
            std::memcpy(corr + static_cast<std::size_t>(l) * W, delta, sizeof(delta));
        }
        double raw[W], left[W], sum[W], shifted_sum[W], shifted_sq[W];
        for (int w = 0; w < W; ++w) {
            raw[w] = st[0 * W + w];
            left[w] = st[1 * W + w];
            sum[w] = st[2 * W + w];
            shifted_sum[w] = st[3 * W + w];
            shifted_sq[w] = st[4 * W + w];
        }
        for (int i = 0; i < rows; ++i) {
            const double* const v = table + static_cast<std::size_t>(i) * W;
            double* const d = away + static_cast<std::size_t>(i) * W;
            for (int w = 0; w < W; ++w) raw[w] += v[w] * v[w];
            if constexpr (Weighted) {
                for (int w = 0; w < W; ++w) {
                    const double dev = d[w];
                    d[w] = mass[i] * dev;
                    left[w] += d[w] * dev;
                }
                for (int w = 0; w < W; ++w) st[5 * W + w] += (mass[i] * v[w]) * v[w];
            } else {
                for (int w = 0; w < W; ++w) left[w] += d[w] * d[w];
            }
            for (int w = 0; w < W; ++w) sum[w] += v[w];
        }
        for (int i = 0; i < rows; ++i) {
            const double* const v = table + static_cast<std::size_t>(i) * W;
            for (int w = 0; w < W; ++w) {
                const double shifted = v[w] - origin[w];
                shifted_sum[w] += shifted;
                shifted_sq[w] += shifted * shifted;
            }
        }
        for (int w = 0; w < W; ++w) {
            st[0 * W + w] = raw[w];
            st[1 * W + w] = left[w];
            st[2 * W + w] = sum[w];
            st[3 * W + w] = shifted_sum[w];
            st[4 * W + w] = shifted_sq[w];
        }
        for (int j = 0; j < g.nb; ++j) {
            const int* const code = p.codes[g.remaining[static_cast<std::size_t>(j)]] + r0;
            double* const sums = acc + static_cast<std::size_t>(g.offset[static_cast<std::size_t>(j)]) * W;
            for (int i = 0; i < rows; ++i) {
                double* const to = sums + static_cast<std::size_t>(code[i]) * W;
                const double* const d = away + static_cast<std::size_t>(i) * W;
                for (int w = 0; w < W; ++w) to[w] += d[w];
            }
        }
    }
}

// Rows [i0, i1), W columns, the residuals written.
template <int W>
RPCG_EXACT_FP inline void residual_tables(const Problem& p, const Geometry& g, int i0, int i1, const double* x,
                                          const double* hi_table, const double* small_table,
                                          const double* const* col, double* const* res) {
    RPCG_EXACT_FP_BODY
    double table[kTableRows * W], effects[kTableRows * W];
    const int* const key = p.codes[g.e];
    for (int r0 = i0; r0 < i1; r0 += kTableRows) {
        const int rows = std::min(kTableRows, i1 - r0);
        rows_to_table<W>(col, r0, rows, table);
        std::fill(effects, effects + static_cast<std::size_t>(rows) * W, 0.0);
        for (int j = 0; j < g.nb; ++j) {
            const int* const code = p.codes[g.remaining[static_cast<std::size_t>(j)]] + r0;
            const double* const values = x + static_cast<std::size_t>(g.offset[static_cast<std::size_t>(j)]) * W;
            for (int i = 0; i < rows; ++i) {
                const double* const from = values + static_cast<std::size_t>(code[i]) * W;
                double* const s = effects + static_cast<std::size_t>(i) * W;
                for (int w = 0; w < W; ++w) s[w] += from[w];
            }
        }
        for (int i = 0; i < rows; ++i) {
            const double* const hi = hi_table + static_cast<std::size_t>(key[r0 + i]) * W;
            const double* const small = small_table + static_cast<std::size_t>(key[r0 + i]) * W;
            double* const v = table + static_cast<std::size_t>(i) * W;
            const double* const s = effects + static_cast<std::size_t>(i) * W;
            for (int w = 0; w < W; ++w) v[w] = (v[w] - hi[w]) - (small[w] + s[w]);
        }
        table_to_rows<W>(table, r0, rows, res);
    }
}
#endif

#if RPCG_RHS_GROUPS
// C1. Split only the columns of a part. The private tables share its m * W
// doubles, and the next pass still reads each column's parts in order.
namespace rhs_groups {
struct Slice {
    int first = 0, width = 0, stride = 0, base = 0;
};

struct Plan {
    int groups = 0, effects = 0, largest = 0;
#if RPCG_LINUX_CYCLIC
    bool calendar = false;
#endif
    Slice slice[4];
    const int* code[3] = {};
    int offset[3] = {};
    const int* ahead = nullptr;
    long long last = 0;
};

inline Plan plan(const Problem& p, const Config& cfg, const Geometry& g, int W, int width, int parts,
                 int threads, const AheadHints& hints) noexcept {
    Plan z;
    if (!cfg.rhs_groups || p.weights || p.effects || cfg.device || g.cw || g.nb < 1 || g.nb > 3 ||
        width < 1 || width > W || !(W == 1 || W == 2 || W == 4 || W == 8) || parts < 1) return z;
    const int groups = std::max(1, std::min((width + 1) / 2, threads / parts));
#ifndef __AVX512F__
    if (groups == 1) return z;
#endif
    // Three slices occupy 4 + 2 + 2 lanes. With eight columns an even
    // 3 + 3 + 2 split would need ten lanes after rounding the strides.
    int first = 0, base = 0;
    for (int j = 0; j < groups; ++j) {
        const int stride = groups == 3 ? (j == 0 ? 4 : 2) : W / groups;
        const int n = groups == 3 && j == 0 ? std::max(2, width - 4) : (width - first + groups - j - 1) / (groups - j);
        if (n <= 0 || n > stride) return Plan{};
        z.slice[j] = {first, n, stride, base};
        first += n;
        base += stride;
    }
    if (first != width || base != W) return Plan{};
    z.groups = groups;
    z.effects = g.nb;
#if RPCG_LINUX_CYCLIC
    z.calendar = (cfg.balanced & 2) && W==8 && groups==1 && (width==5 || width==6);
#endif
    for (int j = 1; j < g.nb; ++j)
        if (g.offset[j + 1] - g.offset[j] > g.offset[z.largest + 1] - g.offset[z.largest]) z.largest = j;
    for (int j = 0; j < g.nb; ++j) {
        const int k = j == 0 ? z.largest : j == z.largest ? 0 : j;
        z.code[j] = p.codes[g.remaining[k]];
        z.offset[j] = g.offset[k];
    }
    // The hint addresses a position, even on permuted rows. position_hints
    // supplies no such pointer when cells have been merged.
    for (int j = 0; j < hints.hints; ++j)
        if (hints.offset[j] == z.offset[0]) {
            z.ahead = hints.code_ahead[j];
            z.last = hints.last;
        }
    return z;
}

// One segment of up to 256 rows takes at most 16 KiB. Only a split pass
// stages the two tables of 512 levels, at most 16 KiB each with C <= 4.
constexpr int kRows = 256;
constexpr int kLevels = 512;

#if RPCG_LINUX_CYCLIC
// The same five statistics and two-part worker means as segments<8,1>.
// Reuse period accumulators instead of addressing them through each row.
template<int Width>
RPCG_EXACT_FP __attribute__((noinline)) inline void calendar_rhs(
        const Geometry& g, int first, int end, const double* const* col,
        const double* origin, double* hi, double* lo, double* acc, double* st) {
    RPCG_EXACT_FP_BODY
    using V = LaneRow<8>::type;
    V sums[10]{}, stats[kStats]{}, org{};
    std::memcpy(&org,origin,Width*sizeof(double));
    for (int l=first;l<end;++l) {
        V v[10],m{},d{};
        const int base=10*l;
        for (int j=0;j<10;++j) {
            const int r=base+j;
            V a={col[0][r],col[1][r],col[2][r],col[3][r],col[4][r],0.,0.,0.};
            if constexpr(Width==6) a[5]=col[5][r];
            v[j]=a;
            m+=a;
        }
        const double inv=g.seg_inv[l];
        m*=inv;
        for(int j=0;j<10;++j)d+=v[j]-m;
        d*=inv;
        for(int j=0;j<10;++j) {
            const V x=(v[j]-m)-d, y=v[j]-org;
            stats[0]+=v[j]*v[j];
            stats[1]+=x*x;
            stats[2]+=v[j];
            stats[3]+=y;
            stats[4]+=y*y;
            sums[j]+=x;
        }
        const std::size_t pos=static_cast<std::size_t>(l-first)*8;
        std::memcpy(hi+pos,&m,sizeof(m));
        std::memcpy(lo+pos,&d,sizeof(d));
    }
    for(int j=0;j<10;++j)std::memcpy(acc+g.cc[0][j]*8,sums+j,sizeof(V));
    std::memcpy(st,stats,sizeof(stats));
}
#endif

template <int C, int E>
RPCG_EXACT_FP __attribute__((noinline)) void segments(
        const Problem& p, const Geometry& g, const Plan& z, const AheadHints& hints, int first, int end,
        const double* const* col, int width, const double* origin, double* hi, double* lo, double* acc, double* st) {
    RPCG_EXACT_FP_BODY
    using V = typename LaneRow<C>::type;
    alignas(64) V values[kRows];
    V org{}, s[kStats];
    std::memcpy(&org, origin, sizeof(double) * width);
    std::memcpy(s, st, sizeof s);
    const int* perm = g.sorted ? nullptr : g.perm.data();
    const int* ptr = g.row_ptr.data();
    double* table[E];
    for (int j = 0; j < E; ++j) table[j] = acc + static_cast<std::size_t>(z.offset[j]) * C;
    for (int l = first; l < end; ++l) {
        const int a = ptr[l], b = ptr[l + 1];
        const std::size_t local = static_cast<std::size_t>(l - first) * C;
        if (b - a > kRows) {
            std::memcpy(st, s, sizeof s);
            rhs_segment<C>(p, g, l, col, width, origin, hi + local, lo + local, acc, st, &hints);
            std::memcpy(s, st, sizeof s);
            continue;
        }
        V m{}, d{};
        if (a < b) {
            for (int i = a; i < b; ++i) {
                const int r = perm ? perm[i] : i;
                V v{};
                if constexpr (C == 1) v = col[0][r];
                else {
                    v[0] = col[0][r];
                    if (width >= 2) v[1] = col[1][r];
                    if constexpr (C >= 4) {
                        if (width >= 3) v[2] = col[2][r];
                        if (width >= 4) v[3] = col[3][r];
                    }
                    if constexpr (C == 8) {
                        if (width >= 5) v[4] = col[4][r];
                        if (width >= 6) v[5] = col[5][r];
                        if (width >= 7) v[6] = col[6][r];
                        if (width >= 8) v[7] = col[7][r];
                    }
                }
                values[i - a] = v;
                m += v;
            }
            const double inv = g.seg_inv[l];
            m *= inv;
            for (int i = a; i < b; ++i) d += values[i - a] - m;
            d *= inv;
            // Keep the largest effect's running sum in a register. Each
            // original row contributes once, in order, even after a merge.
            for (int i = a; i < b;) {
                const int k = z.code[0][perm ? perm[i] : i];
                double* dst = table[0] + static_cast<std::size_t>(k) * C;
                V q;
                std::memcpy(&q, dst, sizeof q);
                do {
                    if (i < z.last) __builtin_prefetch(table[0] + static_cast<std::size_t>(z.ahead[i]) * C, 1, 3);
                    const int r = perm ? perm[i] : i;
                    const V v = values[i - a], x = (v - m) - d, y = v - org;
                    s[0] += v * v;
                    s[1] += x * x;
                    s[2] += v;
                    s[3] += y;
                    s[4] += y * y;
                    q += x;
                    for (int j = 1; j < E; ++j) {
                        double* u = table[j] + static_cast<std::size_t>(z.code[j][r]) * C;
                        V value;
                        std::memcpy(&value, u, sizeof value);
                        value += x;
                        std::memcpy(u, &value, sizeof value);
                    }
                    ++i;
                } while (i < b && z.code[0][perm ? perm[i] : i] == k);
                std::memcpy(dst, &q, sizeof q);
            }
        }
        std::memcpy(hi + local, &m, sizeof m);
        std::memcpy(lo + local, &d, sizeof d);
    }
    std::memcpy(st, s, sizeof s);
}

// Only the last slice owns the unused lanes of the original W-wide result.
inline void copy_slice(double* dst, const double* src, const Slice& f, int W, bool last) {
    std::memcpy(dst + f.first, src, static_cast<std::size_t>(f.width) * sizeof(double));
    if (last) std::fill(dst + f.first + f.width, dst + W, 0.0);
}

template <int C>
inline void part(const Problem& p, const Geometry& g, const Plan& z, int j, int W, int l0, int l1,
                 const double* const* col, const double* origin, const AheadHints& hints, double* acc,
                 double* vbar, double* corr, double* stats) {
    const Slice f = z.slice[j];
    const bool last = j + 1 == z.groups;
    double* priv = acc + static_cast<std::size_t>(g.m) * f.base;
    std::fill(priv, priv + static_cast<std::size_t>(g.m) * C, 0.0);
    alignas(64) double st[kStats * C] = {};
    auto block = [&](int a, int b, double* hi, double* lo) {
        const double* const* v = col + f.first;
        const double* o = origin + f.first;
#if RPCG_LINUX_CYCLIC
        if constexpr(C==8) {
            if (z.calendar) {
                if (f.width==6) calendar_rhs<6>(g,a,b,v,o,hi,lo,priv,st);
                else calendar_rhs<5>(g,a,b,v,o,hi,lo,priv,st);
                return;
            }
        }
#endif
        if (z.effects == 1) segments<C, 1>(p, g, z, hints, a, b, v, f.width, o, hi, lo, priv, st);
        else if (z.effects == 2) segments<C, 2>(p, g, z, hints, a, b, v, f.width, o, hi, lo, priv, st);
        else segments<C, 3>(p, g, z, hints, a, b, v, f.width, o, hi, lo, priv, st);
    };
    if (z.groups == 1) {
        block(l0, l1, vbar + static_cast<std::size_t>(l0) * W, corr + static_cast<std::size_t>(l0) * W);
    } else if constexpr (C <= 4) {
        alignas(64) double hi[kLevels * C], lo[kLevels * C];
        while (l0 < l1) {
            const int end = l0 + std::min(kLevels, l1 - l0);
            block(l0, end, hi, lo);
            for (int l = l0; l < end; ++l) {
                copy_slice(vbar + static_cast<std::size_t>(l) * W, hi + (l - l0) * C, f, W, last);
                copy_slice(corr + static_cast<std::size_t>(l) * W, lo + (l - l0) * C, f, W, last);
            }
            l0 = end;
        }
    }
    for (int s = 0; s < kStats; ++s) copy_slice(stats + s * W, st + s * C, f, W, last);
}

template <int C>
RPCG_EXACT_FP __attribute__((noinline)) void combine(const Slice& f, bool last, int W, std::size_t m,
        int parts, const double* x, double* gv, std::size_t begin, std::size_t end) {
    RPCG_EXACT_FP_BODY
    using V = typename LaneRow<C>::type;
    for (std::size_t i = begin; i < end; ++i) {
        V sum{};
        for (int b = 0; b < parts; ++b) {
            V term;
            std::memcpy(&term, x + static_cast<std::size_t>(b) * m * W + static_cast<std::size_t>(f.base) * m + i * C, sizeof term);
            sum += term;
        }
        double local[C];
        std::memcpy(local, &sum, sizeof sum);
        copy_slice(gv + i * W, local, f, W, last);
    }
}

template <class Operation>
inline void dispatch(int stride, Operation&& op) {
    switch (stride) {
        case 1: op(std::integral_constant<int, 1>{}); break;
        case 2: op(std::integral_constant<int, 2>{}); break;
        case 4: op(std::integral_constant<int, 4>{}); break;
        case 8: op(std::integral_constant<int, 8>{}); break;
    }
}

// Both passes have to finish with the caller's controls. A false return
// hands the entire group back to the original pass, which initialises all
// destinations itself. The check is made on workers that receive work.
template <class Compatible>
inline bool build(const Problem& p, const Geometry& g, const Team& team, const Plan& z, int W,
                  const std::vector<int>& bounds, const double* const* col, const double* origin,
                  const AheadHints& hints, Work& work, const Compatible& compatible) {
    const int parts = static_cast<int>(bounds.size()) - 1;
    const std::size_t m = g.m;
    std::atomic<bool> retry{false};
    team.run(parts * z.groups, [&](int u) {
        if (!compatible(false, u)) {
            retry.store(true, std::memory_order_relaxed);
            return Team::UnitResult::Skipped;
        }
        const int j = u / parts, b = u % parts;
        dispatch(z.slice[j].stride, [&](auto c) {
            part<decltype(c)::value>(p, g, z, j, W, bounds[b], bounds[b + 1], col, origin, hints,
                       work.arena.data() + static_cast<std::size_t>(b) * m * W, work.vbar.data(), work.corr.data(),
                       work.stats.data() + static_cast<std::size_t>(b) * kStats * W);
        });
        return Team::UnitResult::Completed;
    });
    if (retry.load(std::memory_order_relaxed)) return false;
    const int units = static_cast<int>((m + kVectorUnit - 1) / kVectorUnit);
    team.run(units, [&](int u) {
        if (!compatible(true, u)) {
            retry.store(true, std::memory_order_relaxed);
            return Team::UnitResult::Skipped;
        }
        const std::size_t begin = static_cast<std::size_t>(u) * kVectorUnit, end = std::min(m, begin + kVectorUnit);
        for (int j = 0; j < z.groups; ++j) {
            const Slice& f = z.slice[j];
            dispatch(f.stride, [&](auto c) {
                combine<decltype(c)::value>(f, j + 1 == z.groups, W, m, parts, work.arena.data(), work.g.data(), begin, end);
            });
        }
        return Team::UnitResult::Completed;
    });
    return !retry.load(std::memory_order_relaxed);
}

inline bool run(const Problem& p, const Config& cfg, const Geometry& g, const Team& team, Work& work,
                Report& rep, int col0, int width, int W, const std::vector<int>& bounds,
                const double* const* col, const double* origin, const AheadHints& hints, const char* route) {
    if (!cfg.rhs_groups && !cfg.rhs_groups_trace) return false;
    const int parts = static_cast<int>(bounds.size()) - 1;
    const Plan z = plan(p, cfg, g, W, width, parts, team.threads(), hints);
    const Controls caller = controls();
    const bool used = z.groups && caller.valid() && build(p, g, team, z, W, bounds, col, origin, hints, work,
        [caller](bool, int) { return caller.matches(controls()); });
    if (used) rep.rhs_groups_used = true;
#if RPCG_LINUX_CYCLIC
    if (used && z.calendar) {
        ++work.balanced_rhs;
        if (cfg.balanced_audit) {
            const std::size_t count=static_cast<std::size_t>(g.L)*W;
            const std::size_t stat_count=static_cast<std::size_t>(parts)*W*kStats;
            const std::size_t rhs_count=static_cast<std::size_t>(g.m)*W;
            std::vector<double> hi(work.vbar.data(),work.vbar.data()+count);
            std::vector<double> lo(work.corr.data(),work.corr.data()+count);
            std::vector<double> st(work.stats.data(),work.stats.data()+stat_count);
            std::vector<double> rhs(work.g.data(),work.g.data()+rhs_count);
            Plan ref=z;
            ref.calendar=false;
            const bool same=build(p,g,team,ref,W,bounds,col,origin,hints,work,
                    [caller](bool,int){return caller.matches(controls());}) &&
                std::memcmp(hi.data(),work.vbar.data(),count*sizeof(double))==0 &&
                std::memcmp(lo.data(),work.corr.data(),count*sizeof(double))==0 &&
                std::memcmp(st.data(),work.stats.data(),stat_count*sizeof(double))==0 &&
                std::memcmp(rhs.data(),work.g.data(),rhs_count*sizeof(double))==0;
            std::memcpy(work.vbar.data(),hi.data(),count*sizeof(double));
            std::memcpy(work.corr.data(),lo.data(),count*sizeof(double));
            std::memcpy(work.stats.data(),st.data(),stat_count*sizeof(double));
            std::memcpy(work.g.data(),rhs.data(),rhs_count*sizeof(double));
            std::fprintf(stderr,"xhdfe reduced_pcg event=calendar_check_rhs col=%d words=%zu equal=%d\n",
                         col0,2*count+stat_count+rhs_count,int(same));
        }
    }
#endif
    if (cfg.rhs_groups_trace)
        std::fprintf(stderr, "xhdfe reduced_pcg event=rhs_groups route=%s col0=%d width=%d lanes=%d remaining=%d "
                     "sorted=%d merged=%d requested_threads=%d parts=%d groups=%d used=%d reason=%s\n",
                     route, col0, width, W, g.nb, g.sorted, g.merged, team.threads(), parts, used ? z.groups : 0,
                     used, used ? "none" : !cfg.rhs_groups ? "off" : !z.groups ? "scope" : "fp_controls");
    return used;
}
}  // namespace rhs_groups
#endif

// A part of the RHS pass, segments [l0, l1), and one of the residual pass, rows [i0, i1): by tables where the build and
// Config::fixed_loops offer them, otherwise segment by segment and row by row.
template <int W>
inline void rhs_part(const Problem& p, const Config& cfg, const Geometry& g, int l0, int l1, const double* const* col,
                     int width, const double* origin, double* vbar, double* corr, double* acc, double* st,
                     const AheadHints* hints) {
#if RPCG_FIXED_LOOPS
    if (cfg.fixed_loops && g.sorted && width == W) return rhs_tables<W, false>(p, g, l0, l1, col, origin, vbar, corr, acc, st, hints);
#else
    (void)cfg;
#endif
    for (int l = l0; l < l1; ++l)
        rhs_segment<W>(p, g, l, col, width, origin, vbar + static_cast<std::size_t>(l) * W,
                       corr + static_cast<std::size_t>(l) * W, acc, st, hints);
}

#if RPCG_LINUX_CYCLIC
RPCG_EXACT_FP inline void calendar_residuals(const Geometry& g,int first,int end,const double* x,
        const double* hi,const double* lo,const double* const* col,double* const* res,int width) {
    RPCG_EXACT_FP_BODY
    double period[8][10];
    for(int w=0;w<width;++w)
        for(int t=0;t<10;++t) period[w][t]=0.0+x[8*g.cc[0][t]+w];
    for(int l=first;l<end;++l) {
        const std::size_t base=static_cast<std::size_t>(l)*8;
        for(int w=0;w<width;++w) {
            const double a=hi[base+w], b=lo[base+w];
            const double* src=col[w]+l*10;
            double* dst=res[w]+l*10;
#pragma omp simd
            for(int t=0;t<10;++t) dst[t]=(src[t]-a)-(b+period[w][t]);
        }
    }
}
#endif

template <int W>
inline void residual_part(const Problem& p, const Config& cfg, const Geometry& g, int i0, int i1, const double* x,
                          const double* vbar, const double* corr, const double* const* col, double* const* res, int width,
                          const AheadHints* hints) {
#if RPCG_LINUX_CYCLIC
    if (W==8 && (cfg.balanced & 4)) {
        const int first=i0/10+(i0%10!=0), end=i1/10;
        if (first < end) {
            residual_rows<W>(p,g,i0,first*10,x,vbar,corr,col,res,width,nullptr,nullptr,hints);
            calendar_residuals(g,first,end,x,vbar,corr,col,res,width);
            residual_rows<W>(p,g,end*10,i1,x,vbar,corr,col,res,width,nullptr,nullptr,hints);
            return;
        }
    }
#endif
#if RPCG_FIXED_LOOPS
    if (cfg.fixed_loops && width == W) return residual_tables<W>(p, g, i0, i1, x, vbar, corr, col, res);
#else
    (void)cfg;
#endif
    residual_rows<W>(p, g, i0, i1, x, vbar, corr, col, res, width, nullptr, nullptr, hints);
}

struct Lane {
    bool active = false;   // still iterating
    Stop stop = Stop::None;
    int column = -1;
    int iterations = 0;
    int first_tau_pass = -1;
    int formed_checks = 0;
    double v2 = 0.0, vnorm = 0.0, w2 = 0.0, wnorm = 0.0, denom = 0.0;
    double rho = 0.0, alpha_prev = 0.0, beta = 0.0, a2 = 0.0, s2 = 0.0;
    bool formed = false;   // the energy identity is at its rounding floor: s is measured on the formed residual
    double s_formed = 0.0;
    double tau = kInf, chat = kInf;
    double best = kInf, best_prev = kInf;
    bool have_prev = false;
    double moments = 0.0;  // weighted fits: weighted_moments(), the residual over its limit
    double step = 0.0;     // weighted fits: the largest alpha, at most 1 over the least eigenvalue of M^-1 S
    double least = kInf;   // weighted fits: the least rho of the pass
    bool detached = false; // weighted fits: the residual of x is no longer that of the recurrence (pass_is_over)
};

// Problem::effects, once residual_rows has formed the residuals of these columns from x, vbar and corr.
template <int W>
inline void store_effects(const Problem& p, const Geometry& g, const Team& team, const double* x, const double* vbar,
                          const double* corr, int col0, int width) {
    if (p.effects == nullptr) return;
    double* const* to = p.effects->of.data() + col0;
    const int parts = static_cast<int>(g.all_bounds.size()) - 1;
    team.run(parts, [&](int b) {
        for (int l = g.all_bounds[static_cast<std::size_t>(b)]; l < g.all_bounds[static_cast<std::size_t>(b) + 1U]; ++l) {
            const std::size_t at = static_cast<std::size_t>(l) * W;
            for (int w = 0; w < width; ++w) {
                double& out = to[g.e * p.cols + w][l];
                const double value = rows_of(g, l) == 0 ? 0.0 : vbar[at + w] + corr[at + w];
                out = p.pass > 0 ? out + value : value;
            }
        }
    });
    for (int j = 0; j < g.nb; ++j) {
        const int off = g.offset[static_cast<std::size_t>(j)], count = g.offset[static_cast<std::size_t>(j) + 1U] - off;
        for (int w = 0; w < width; ++w) {
            double* out = to[g.remaining[static_cast<std::size_t>(j)] * p.cols + w];
            if (p.pass > 0) for (int i = 0; i < count; ++i) out[i] += x[static_cast<std::size_t>(off + i) * W + w];
            else for (int i = 0; i < count; ++i) out[i] = x[static_cast<std::size_t>(off + i) * W + w];
        }
    }
    if (p.pass == 0) p.effects->columns += width;
}

// ||v - D1 a1(x) - D2 x||^2 per masked lane, formed from the data: the small
// part of a1(x), delta - mean(D2 x), into T for every segment (T is free
// between operator applications), then one pass over the rows of the masked
// columns, in fixed blocks, as (v - hi) - (that + D2 x).
inline double weighted_moments(const Config& cfg, const Lane& ln, double rho, double s) noexcept;
inline void weighted_step(Lane& ln, double alpha, double most) noexcept;
inline bool nothing_left(const Config& cfg, const Lane& ln) noexcept;
inline bool pass_is_over(Lane& ln) noexcept;
template <int W>
inline void weighted_reach(const Problem& p, const Geometry& g, const Team& team, Work& work, const double* x);
template <int W>
inline void weighted_residual_sq(const Problem& p, const Geometry& g, const Team& team, Work& work, const double* x,
                                 const double* vbar, const double* corr, double* T, const double* const* col,
                                 const bool* mask, double* out);  // with weights (reduced_schur_weighted.hpp)

template <int W>
inline void formed_residual_sq(const Problem& p, const Geometry& g, const Team& team, Work& work,
                               const double* x, const double* vbar, const double* corr, double* T,
                               const double* const* col, const bool* mask, double* out) {
    if (p.weights != nullptr) return weighted_residual_sq<W>(p, g, team, work, x, vbar, corr, T, col, mask, out);
    const int all_parts = static_cast<int>(g.all_bounds.size()) - 1;
    team.run(all_parts, [&](int b) {
        for (int l = g.all_bounds[static_cast<std::size_t>(b)]; l < g.all_bounds[static_cast<std::size_t>(b) + 1U]; ++l) {
            if (rows_of(g, l) == 0) continue;
            double t[W];
            for (int w = 0; w < W; ++w) t[w] = 0.0;
            for (int c = g.cell_ptr[l]; c < g.cell_ptr[l + 1]; ++c) {
                double u[W];
                gather_cell<W>(g, x, c, u);
                const double mc = g.mult != nullptr ? static_cast<double>(g.mult[c]) : 1.0;
                for (int w = 0; w < W; ++w) t[w] += mc * u[w];
            }
            const double inv = g.seg_inv[static_cast<std::size_t>(l)];
            const double* delta = corr + static_cast<std::size_t>(l) * W;
            double* small = T + static_cast<std::size_t>(l) * W;
            for (int w = 0; w < W; ++w) small[w] = delta[w] - t[w] * inv;
        }
    });
    const int n = p.n;
    const int parts = std::max(1, std::min(static_cast<int>(g.row_bounds.size()) - 1, n));
    double* partial = work.stats.data();
    team.run(parts, [&](int b) {
        double acc[W];
        for (int w = 0; w < W; ++w) acc[w] = 0.0;
        const int i0 = static_cast<int>(part_begin(n, b, parts));
        const int i1 = static_cast<int>(part_begin(n, b + 1, parts));
        residual_rows<W>(p, g, i0, i1, x, vbar, T, col, nullptr, W, mask, acc);
        std::memcpy(partial + static_cast<std::size_t>(b) * W, acc, sizeof(acc));
    });
    for (int w = 0; w < W; ++w) out[w] = 0.0;
    for (int b = 0; b < parts; ++b)
        for (int w = 0; w < W; ++w) out[w] += partial[static_cast<std::size_t>(b) * W + static_cast<std::size_t>(w)];
}

#include "reduced_schur_weighted.hpp"

}  // namespace internal

#include "reduced_schur_ssor.hpp"

// ---------------------------------------------------------------------------------------
// S1: the joint factor (perf/joint-factor-20261130). The engine is P2a's
// (reduced_schur_escalation.{hpp,cpp}, authenticated copy of the parked worktree
// perf-sergio-20261121, header 9c6c0189...): M = D^1/2 (A + delta I) D^1/2 on the live levels,
// delta = 2^-30, an exact two-pass assembly, AMD with the dense nodes last, Eigen's simplicial
// LDL'. What changes against P2a is only when it is asked for (a read-only probe of the first
// group at iterations 6 and 12, against the projected Jacobi work, behind the hard budgets of
// Leo Liu's fereg 0.5.1, solve.rs:32-37) and that every group of the fit uses it.

// Steps of the build, in the order they run; a refusal or a failure names one.
enum class EscalationStep : int {
    None = 0,
    Admission,
    Probe,
    Pattern,
    Values,
    Order,
    Symbolic,
    Numeric,
    Pivot,
    Restart,
};

inline const char* escalation_step_name(EscalationStep step) noexcept {
    switch (step) {
        case EscalationStep::Admission: return "admission";
        case EscalationStep::Probe: return "probe";
        case EscalationStep::Pattern: return "pattern";
        case EscalationStep::Values: return "values";
        case EscalationStep::Order: return "order";
        case EscalationStep::Symbolic: return "symbolic";
        case EscalationStep::Numeric: return "numeric";
        case EscalationStep::Pivot: return "pivot";
        case EscalationStep::Restart: return "restart";
        case EscalationStep::None:
        default: return "none";
    }
}

// The tier's own operator S, handed to every application for an arm that needs it (the
// double application M^-1 S M^-1 of P2a's unit tests); a fit never calls it.
struct EscalationOperator {
    void* context = nullptr;
    void (*apply)(void* context, const double* in, double* out) = nullptr;  // out = S in, m x W
};

// What the recurrence hands the engine when it asks for the factor. `paid_passes` is the
// engine's work budget in Jacobi iterations: P2a passed the passes already paid; S1 passes the
// share of the projected ones the probe allows (internal::kJointMargin of R).
struct EscalationRequest {
#if RPCG_REDUCED_ORIGIN
    bool origin_factor = false;
    bool origin_trace = false;
#endif
    int lanes = 1;                    // W
    long long paid_passes = 0;        // the work budget, in Jacobi iterations of W lanes
    std::size_t memory_budget = std::numeric_limits<std::size_t>::max();  // the attempt's admission budget
    std::size_t memory_used = 0;      // what the attempt admitted before it (Report::bytes)
    int fail_at = 0;                  // tests: the EscalationStep at which the build fails
    bool guard = true;                // false: the work admission is not applied (diagnostics only)
    int steps_left = 0;               // max_iter - k at the hand-off
    std::size_t recurrence_bytes = 0; // what the restarted recurrence allocates beside the factor
    TransposeReport* transpose = nullptr;  // package E (E1): where the build reports its transpose (trace)
#if RPCG_DIRECT_BAND
    DirectBandReport* direct = nullptr;  // experimental; the usual paid_passes stay zero
    unsigned long long direct_budget = 0;  // fixed envelope remaining after the setup debits
#endif
#if RPCG_GROUNDED_BAND
    bool ground_band = false;
#endif
#if RPCG_PERIODIC_PREP || RPCG_LINUX_CYCLIC
    const internal::Geometry* periodic_prep_geometry = nullptr;
    int periodic_prep_period = 0;
#if RPCG_LINUX_CYCLIC
    bool proof_trace = false;
    bool proof_audit = false;
#endif
#endif
};

class Escalation {
public:
    virtual ~Escalation() = default;
    // Builds the factor for this geometry and W lanes, each step admitted before it runs and
    // the route before the numeric factor; true when it is ready (at once when it was built
    // before in this fit); false when it was refused or failed. Never throws.
    virtual bool build(const internal::Geometry& g, const EscalationRequest& request) noexcept = 0;
    // z = M^-1 r on the lanes marked in `lanes` (m x W, interleaved), 0 on the other lanes and
    // on the structurally null coordinates; serial and in a fixed order, so the bits do not
    // depend on the team.
    virtual void apply(const double* r, double* z, int W, const bool* lanes,
                       const EscalationOperator& op) noexcept = 0;
    // The shift delta of M = S + delta D on the live levels, which the verdict reads.
    virtual double delta() const noexcept = 0;
    // The restarted steps the route admitted (0 unless built), and the ledger's debit before
    // each of them, false beyond that ceiling.
    virtual int ceiling() const noexcept = 0;
    virtual bool debit_step() noexcept = 0;
    // What the attempt's memory budget still admits beside the factor.
    virtual std::size_t room() const noexcept { return 0; }
};

namespace internal {

template <int W>
inline Decline run_group(const Problem& p, const Config& cfg, const Geometry& g, const Team& team,
                         Work& work, int col0, int width, Report& rep) {
    const int m = g.m, L = g.L, n = p.n;
    double* gv = work.g.data();
    double* x = work.arena.data();
    double* r = x + static_cast<std::size_t>(m) * W;
    double* pv = r + static_cast<std::size_t>(m) * W;
    double* q = pv + static_cast<std::size_t>(m) * W;
    double* T = q + static_cast<std::size_t>(m) * W;
    double* vbar = work.vbar.data();
    double* corr = work.corr.data();
    const double* minv = g.minv.data();
    const double* diag = g.diag.data();
    const double* col[W];
    double* res[W];
    double origin[W];
    for (int w = 0; w < W; ++w) {
        col[w] = w < width ? p.columns[col0 + w] : nullptr;
        res[w] = w < width ? p.residuals[col0 + w] : nullptr;
        origin[w] = w < width ? col[w][0] : 0.0;
    }

    // RHS pass, by segment: the level means, the deviations scattered into
    // private copies of g (in the arena, before x, r, p, q and T use it), and
    // the per-column sums of the stopping rule and of the certificate scale.
    auto t0 = std::chrono::steady_clock::now();
    const int rhs_parts = std::max(1, std::min(static_cast<int>(g.row_bounds.size()) - 1,
                                               std::max(1, (4 * m + L) / std::max(1, m))));
    const std::vector<int> rhs_bounds = balanced_bounds(g.row_ptr.data(), L, rhs_parts);
    const int rparts = static_cast<int>(rhs_bounds.size()) - 1;
    const std::size_t mw = static_cast<std::size_t>(m) * W;
    double* stats = work.stats.data();
    const AheadHints hints = position_hints(g, work.prefetch_cells, static_cast<std::size_t>(W));
#if RPCG_RHS_GROUPS
    if (!rhs_groups::run(p, cfg, g, team, work, rep, col0, width, W, rhs_bounds, col, origin, hints,
                         work.ssor ? "ssor" : "jacobi")) {
#endif
    if (p.weights != nullptr) weighted_rhs<W>(p, cfg, g, team, rhs_bounds, col, width, origin, vbar, corr, gv, x, stats);
    else team.run(rparts, [&](int b) {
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
#if RPCG_RHS_GROUPS
    }
#endif
    Lane lane[W];
    int k = 0;
    bool iterating = false;
    bool halted = false;  // the pass ends here, and the next one starts from the residuals of its x
    std::chrono::steady_clock::time_point t_iterate{};
    // The reports of this group's columns, on every exit: a declined attempt
    // still shows how far each column got (iterations, tau, chat).
    auto report_lanes = [&]() {
        for (int w = 0; w < width; ++w) {
            const Lane& ln = lane[w];
            ColumnReport& out = rep.columns[static_cast<std::size_t>(col0 + w)];
            out.stop = ln.active ? Stop::None : ln.stop;
            out.iterations = ln.active ? k : ln.iterations;
            out.first_tau_pass = ln.first_tau_pass;
            work.lane_step[w] = ln.step;
            work.lane_stop[w] = out.stop;
            out.formed_checks = ln.formed_checks;
            const bool trivial = ln.stop == Stop::Zero || ln.stop == Stop::Span;
            out.tau = trivial ? 0.0 : ln.tau;
            out.chat = trivial ? 0.0 : ln.chat;
            const double s = trivial ? ln.wnorm : (ln.formed ? ln.s_formed : std::sqrt(std::max(0.0, ln.s2)));
            out.s_rel = ln.vnorm > 0.0 ? s / ln.vnorm : 0.0;
            rep.iterations = std::max(rep.iterations, out.iterations);
        }
    };
    auto finish = [&](Decline decline) {
        if (iterating) rep.iterate_seconds += seconds_since(t_iterate);
        report_lanes();
        return decline;
    };
    if (p.weights != nullptr) {
        const Decline scaled = weighted_scales<W>(p, cfg, g, work, rparts, col0, width, lane, &rep.decline_column);
        if (scaled != Decline::None) return finish(scaled);
    } else {
        long double tot[kStats * W];
        for (int s = 0; s < kStats * W; ++s) tot[s] = 0.0L;
        for (int b = 0; b < rparts; ++b)
            for (int s = 0; s < kStats * W; ++s)
                tot[s] += stats[static_cast<std::size_t>(b) * kStats * W + static_cast<std::size_t>(s)];
        // Denominator of the certificate (certify_absorption_result,
        // fe_absorption.cpp:24812-24858): sqrt(K n) times the column norm, the
        // centred one in the dominant-origin case of reghdfe-comparable.
        const long double op_norm = std::sqrt(static_cast<long double>(p.k) * static_cast<long double>(n));
        for (int w = 0; w < width; ++w) {
            Lane& ln = lane[w];
            ln.column = col0 + w;
            const long double raw = tot[0 * W + w];
            const long double sum = tot[2 * W + w];
            long double norm_sq = raw;
            if (cfg.dominant_origin && n > 0 && sum * (sum / n) > (1.0L - 1.0L / 1024.0L) * raw) {
                const long double s1 = tot[3 * W + w];
                const long double centered = tot[4 * W + w] - s1 * (s1 / n);
                if (centered > 0.0L && centered < raw / 1024.0L) norm_sq = centered;
            }
            ln.v2 = static_cast<double>(raw);
            ln.vnorm = std::sqrt(ln.v2);
            ln.w2 = static_cast<double>(tot[1 * W + w]);
            ln.wnorm = std::sqrt(ln.w2);
            ln.denom = static_cast<double>(op_norm * std::sqrt(norm_sq));
            // A non-finite input or sum is never read as a zero or a span.
            if (!finite(ln.v2) || !finite(ln.w2) || !finite(static_cast<double>(sum)) ||
                !finite(static_cast<double>(tot[4 * W + w]))) {
                rep.decline_column = ln.column;
                return finish(Decline::NonFinite);
            }
            if (!(raw > 0.0L)) {
                ln.stop = Stop::Zero;
            } else if (ln.wnorm <= cfg.btol * ln.vnorm) {
                ln.stop = Stop::Span;
            } else {
                ln.active = true;
            }
        }
    }
    rep.rhs_seconds += seconds_since(t0);

    // Lockstep PCG from x = 0: r = g, p = M+ r; the lanes never mix.
    t_iterate = std::chrono::steady_clock::now();
    iterating = true;
    if (work.ssor != nullptr) {
        const Decline d = run_ssor<W>(cfg, g, team, work, x, r, pv, q, T, lane, width, k, rep);
        if (d != Decline::None) return finish(d);
    } else {
    bool live[W];
    for (int w = 0; w < W; ++w) live[w] = lane[w].active;
    std::fill(x, x + mw, 0.0);
    std::fill(q, q + mw, 0.0);
    double tot[8 * W];
    lane_sums<W, 2>(m, team, work, tot, [&](int i, double* acc) {
        const std::size_t base = static_cast<std::size_t>(i) * W;
        for (int w = 0; w < W; ++w) {
            const double rv = live[w] ? gv[base + w] : 0.0;
            r[base + w] = rv;
            pv[base + w] = minv[i] * rv;
            acc[0 * W + w] += minv[i] * rv * rv;
            acc[1 * W + w] += rv * rv;
        }
    });
    if (p.weights != nullptr) weighted_chat<W>(g, team, work, r, tot + W);
    for (int w = 0; w < width; ++w) {
        Lane& ln = lane[w];
        if (!ln.active) continue;
        ln.rho = tot[0 * W + w];
        ln.s2 = ln.w2;
        if (!finite(ln.rho) || !finite(tot[1 * W + w])) {
            rep.decline_column = ln.column;
            return finish(Decline::NonFinite);
        }
        ln.chat = std::sqrt(tot[1 * W + w]) / ln.denom;
        if (!(ln.rho > 0.0) || (p.pass > 0 && nothing_left(cfg, ln))) {
            // tau = 0: no preconditioned residual left (whatever remains lies
            // on null levels, which no x can change). The certificate judges.
            ln.tau = 0.0;
            ln.first_tau_pass = 0;
            if (cfg.chat_stop > 0.0) {
                // D10: r = g is formed exactly here, so chat needs no other
                // confirmation; above the target the column stays active and
                // the first step declines (Breakdown: nothing to reduce).
                if (ln.chat <= cfg.chat_stop) {
                    ln.stop = Stop::Chat;
                    ln.active = false;
                }
            } else {
                ln.stop = Stop::Test2;
                ln.active = false;
            }
        }
    }

    // Stop measures of one lane. The compatible-system exit is LSQR's test1
    // in the coordinates of the preconditioned reduced operator: PCG with
    // M = diag(S) is CG on B^'B^, B^ = (I - P1) D2 M^(-1/2), in y = M^(1/2) x;
    // for min ||w - B^ y|| the test reads ||w - B^ y|| <= btol ||w|| +
    // atol ||B^|| ||y||, with ||B^|| estimated by A^ and ||y|| = sqrt(x'Mx)
    // (MLSMR applies the same rule to its own operator, fe_absorption.cpp:
    // 22319-22324). ||w|| <= ||v||, so it is never looser than the original norm.
    const int max_iter = std::max(1, cfg.max_iter);
    auto evaluate = [&](Lane& ln, double rho, double rr, double xmx) {
        const double s = ln.formed ? ln.s_formed : (ln.s2 > 0.0 ? std::sqrt(ln.s2) : 0.0);
        const double a = std::sqrt(std::max(0.0, ln.a2));
        if (!(rho > 0.0)) ln.tau = 0.0;
        else ln.tau = (s > 0.0 && a > 0.0) ? std::sqrt(rho) / (a * s) : kInf;
        ln.chat = std::sqrt(std::max(0.0, rr)) / ln.denom;
        const bool test2 = ln.tau <= cfg.atol;
        const bool test1 = (ln.formed || ln.s2 > 0.0) &&
                           s <= cfg.btol * ln.wnorm + cfg.atol * a * std::sqrt(std::max(0.0, xmx));
        if (test2 && ln.first_tau_pass < 0) ln.first_tau_pass = k;
        const bool companion_ok = !cfg.companion || ln.chat <= cfg.trigger;
        if (cfg.chat_stop > 0.0) {
            // D10: the target replaces test 2; test 1 stays.
            if (cfg.moment_stop > 0.0) ln.moments = weighted_moments(cfg, ln, rho, s);
            const bool test_chat = ln.chat <= cfg.chat_stop && ln.moments <= 1.0;
            ln.stop = companion_ok ? (test_chat ? Stop::Chat : (test1 ? Stop::Test1 : Stop::None)) : Stop::None;
        } else {
            ln.stop = companion_ok ? (test2 ? Stop::Test2 : (test1 ? Stop::Test1 : Stop::None)) : Stop::None;
        }
        return ln.stop != Stop::None;
    };
    auto any_active = [&]() {
        for (int w = 0; w < W; ++w)
            if (lane[w].active) return true;
        return false;
    };
    while (any_active()) {
        if (k >= max_iter) {
            for (int w = 0; w < W; ++w)
                if (lane[w].active) {
                    rep.decline_column = lane[w].column;
                    break;
                }
            return finish(Decline::Ceiling);
        }
        bool compressed = false;
#if RPCG_SHORT_INTERVALS
        if constexpr (W == 4) compressed = try_short_interval_search(cfg, g, team, pv, q, work, tot);
#endif
        if (!compressed) {
            apply_search_direction<W>(cfg, g, team, pv, q, T, work, rep);
            lane_sums<W, 1>(m, team, work, tot, [&](int i, double* acc) {
                const std::size_t base = static_cast<std::size_t>(i) * W;
                for (int w = 0; w < W; ++w) acc[w] += pv[base + w] * q[base + w];
            });
        }
        double alpha[W];
        double rho_old[W];
        for (int w = 0; w < W; ++w) {
            alpha[w] = 0.0;
            rho_old[w] = lane[w].rho;
            Lane& ln = lane[w];
            if (!ln.active) continue;
            // Curvature is checked before the division.
            const double sigma = cfg.test_zero_curvature_at == k + 1 ? 0.0 : tot[w];
            if (!finite(sigma)) {
                rep.decline_column = ln.column;
                return finish(Decline::NonFinite);
            }
            if (!(sigma > 0.0)) {
                if (!p.last_pass) {
                    halted = true;
                    break;
                }
                rep.decline_column = ln.column;
                return finish(Decline::Breakdown);
            }
            alpha[w] = ln.rho / sigma;
        }
        if (halted) break;
        lane_sums<W, 3>(m, team, work, tot, [&](int i, double* acc) {
            const std::size_t base = static_cast<std::size_t>(i) * W;
            for (int w = 0; w < W; ++w) {
                const double xv = x[base + w] + alpha[w] * pv[base + w];
                const double rv = r[base + w] - alpha[w] * q[base + w];
                x[base + w] = xv;
                r[base + w] = rv;
                acc[0 * W + w] += minv[i] * rv * rv;
                acc[1 * W + w] += rv * rv;
                acc[2 * W + w] += diag[i] * xv * xv;
            }
        });
        if (p.weights != nullptr) weighted_chat<W>(g, team, work, r, tot + W);
        ++k;
        bool candidate[W];
        bool enter_formed[W];
        bool any_candidate = false, any_enter = false;
        for (int w = 0; w < W; ++w) {
            candidate[w] = false;
            enter_formed[w] = false;
            Lane& ln = lane[w];
            if (!ln.active) continue;
            const double rho_new = tot[0 * W + w];
            // Trace of the CG Lanczos matrix T_k: 1/alpha_i + beta_(i-1)/alpha_(i-1).
            ln.a2 += 1.0 / alpha[w] + (k > 1 ? ln.beta / ln.alpha_prev : 0.0);
            if (cfg.weighted_passes > 1) weighted_step(ln, alpha[w], 2.0 * g.nb * k);
            if (!ln.formed) ln.s2 -= alpha[w] * rho_old[w];  // energy identity
            if (!finite(rho_new) || !finite(ln.s2) || !finite(ln.a2) || !finite(alpha[w])) {
                rep.decline_column = ln.column;
                return finish(Decline::NonFinite);
            }
            ln.beta = rho_new / rho_old[w];
            ln.alpha_prev = alpha[w];
            ln.rho = rho_new;
            if (!ln.formed && !(ln.s2 > cfg.floor_factor * kEps * ln.w2)) {
                enter_formed[w] = true;
                any_enter = true;
            }
            double rr = tot[1 * W + w];
            if (cfg.test_recurrence_chat_at == k) {
                const double forced = cfg.test_recurrence_chat_value * ln.denom;
                rr = forced * forced;
            }
            candidate[w] = evaluate(ln, rho_new, rr, tot[2 * W + w]);
            any_candidate = any_candidate || candidate[w];
        }
        const bool periodic = k % std::max(1, cfg.refresh_period) == 0;
        const bool refresh = any_candidate || periodic || any_enter;
        if (refresh) {
            // Residual replacement: r := g - S x. The search direction is kept
            // (no restart), so the recurrence and the Lanczos trace continue.
            apply_operator<W>(g, team, x, q, T, work);
            bool act[W];
            for (int w = 0; w < W; ++w) act[w] = lane[w].active;
            double fresh[5 * W];
            lane_sums<W, 5>(m, team, work, fresh, [&](int i, double* acc) {
                const std::size_t base = static_cast<std::size_t>(i) * W;
                for (int w = 0; w < W; ++w) {
                    if (!act[w]) continue;
                    const double rv = gv[base + w] - q[base + w];
                    r[base + w] = rv;
                    const double xv = x[base + w];
                    acc[0 * W + w] += minv[i] * rv * rv;
                    acc[1 * W + w] += rv * rv;
                    acc[2 * W + w] += diag[i] * xv * xv;
                    acc[3 * W + w] += xv * gv[base + w];
                    acc[4 * W + w] += xv * rv;
                }
            });
            if (p.weights != nullptr) weighted_chat<W>(g, team, work, r, fresh + W);
            bool formed_mask[W];
            bool any_formed = false;
            for (int w = 0; w < W; ++w) {
                formed_mask[w] = false;
                Lane& ln = lane[w];
                if (!ln.active) continue;
                const double rho_new = fresh[0 * W + w];
                if (!finite(rho_new)) {
                    rep.decline_column = ln.column;
                    return finish(Decline::NonFinite);
                }
                if (cfg.weighted_passes > 1) ln.detached = rho_new > 4.0 * ln.rho;
                ln.beta = rho_new / rho_old[w];
                ln.rho = rho_new;
                if (!ln.formed) {
                    ln.s2 = ln.w2 - (fresh[3 * W + w] + fresh[4 * W + w]);
                    if (!(ln.s2 > cfg.floor_factor * kEps * ln.w2)) enter_formed[w] = true;
                }
                // Near the span of the effects both energy formulas cancel:
                // the exit is decided on the formed residual of the lane.
                if (ln.formed || enter_formed[w]) {
                    formed_mask[w] = true;
                    any_formed = true;
                }
            }
            if (any_formed) {
                double sq[W];
                formed_residual_sq<W>(p, g, team, work, x, vbar, corr, T, col, formed_mask, sq);
                for (int w = 0; w < W; ++w) {
                    if (!formed_mask[w]) continue;
                    Lane& ln = lane[w];
                    if (!finite(sq[w])) {
                        rep.decline_column = ln.column;
                        return finish(Decline::NonFinite);
                    }
                    if (!ln.formed && !(cfg.chat_stop > 0.0)) {
                        // A new measure of tau: the progress window starts
                        // again (with D10 the window reads chat, whose scale
                        // does not change here).
                        ln.best = kInf;
                        ln.have_prev = false;
                    }
                    ln.formed = true;
                    ln.s_formed = std::sqrt(std::max(0.0, sq[w]));
                    ++ln.formed_checks;
                }
            }
            for (int w = 0; w < W; ++w) {
                Lane& ln = lane[w];
                if (!ln.active) continue;
                candidate[w] = evaluate(ln, ln.rho, fresh[1 * W + w], fresh[2 * W + w]);
            }
        }
        for (int w = 0; w < W; ++w) {
            Lane& ln = lane[w];
            if (!ln.active) continue;
            if (cfg.on_iteration != nullptr)
                cfg.on_iteration(cfg.iteration_context, ln.column, k, ln.tau, ln.chat);
            if (candidate[w] && refresh) {
                ln.active = false;
                ln.iterations = k;
                continue;
            }
            ln.stop = Stop::None;
            if (cfg.weighted_passes > 1 && pass_is_over(ln)) {
                ln.active = false;
                ln.iterations = k;
                continue;
            }
            // Progress: distance to the stop (1 = passes); stall and projection
            // are read at the periodic replacements only.
            const double measure = cfg.chat_stop > 0.0 ? std::max(ln.chat / cfg.chat_stop, ln.moments)
                                   : cfg.companion       ? std::max(ln.tau / cfg.atol, ln.chat / cfg.trigger)
                                                         : ln.tau / cfg.atol;
            if (measure < ln.best) ln.best = measure;
            const int window = std::max(1, cfg.stall_window);
            if (periodic && k % window == 0) {
                if (ln.have_prev) {
                    if (!(ln.best <= 0.5 * ln.best_prev)) {
                        if (!p.last_pass) {
                            halted = true;
                            break;
                        }
                        rep.decline_column = ln.column;
                        return finish(Decline::Stall);
                    }
                    const double rate = std::pow(ln.best / ln.best_prev, 1.0 / window);
                    if (ln.best > 1.0 && rate > 0.0 && rate < 1.0) {
                        const double projected = k + std::log(1.0 / ln.best) / std::log(rate);
                        if (projected > max_iter) {
                            if (!p.last_pass) {
                                halted = true;
                                break;
                            }
                            rep.decline_column = ln.column;
                            return finish(Decline::Projected);
                        }
                    }
                }
                ln.best_prev = ln.best;
                ln.have_prev = true;
            }
        }
        if (halted) break;
        bool still[W];
        for (int w = 0; w < W; ++w) still[w] = lane[w].active;
        lane_sums<W, 1>(m, team, work, tot, [&](int i, double* acc) {
            static_cast<void>(acc);
            const std::size_t base = static_cast<std::size_t>(i) * W;
            for (int w = 0; w < W; ++w)
                pv[base + w] = still[w] ? minv[i] * r[base + w] + lane[w].beta * pv[base + w] : 0.0;
        });
        if (cfg.force_decline_iterate) return finish(Decline::Forced);
    }
    }
    for (int w = 0; w < W && halted; ++w)
        if (lane[w].active) {
            lane[w].active = false;
            lane[w].iterations = k;
        }
    if (cfg.weighted_passes > 1) weighted_reach<W>(p, g, team, work, x);
    rep.iterate_seconds += seconds_since(t_iterate);
    iterating = false;

    // a1 = mean over each level of e of (v - D2 x) = hi + (delta - mean(D2 x)),
    // on every segment; hi stays in vbar, the small part replaces delta.
    t0 = std::chrono::steady_clock::now();
    const int all_parts = static_cast<int>(g.all_bounds.size()) - 1;
    if (p.weights != nullptr) weighted_recover<W>(g, team, x, corr, corr);
    else team.run(all_parts, [&](int b) {
        for (int l = g.all_bounds[static_cast<std::size_t>(b)]; l < g.all_bounds[static_cast<std::size_t>(b) + 1U]; ++l) {
            if (rows_of(g, l) == 0) continue;
            double t[W];
            for (int w = 0; w < W; ++w) t[w] = 0.0;
            for (int c = g.cell_ptr[l]; c < g.cell_ptr[l + 1]; ++c) {
                double u[W];
                gather_cell<W>(g, x, c, u);
                const double mc = g.mult != nullptr ? static_cast<double>(g.mult[c]) : 1.0;
                for (int w = 0; w < W; ++w) t[w] += mc * u[w];
            }
            const double inv = g.seg_inv[static_cast<std::size_t>(l)];
            double* small = corr + static_cast<std::size_t>(l) * W;
            for (int w = 0; w < W; ++w) small[w] -= t[w] * inv;
        }
    });
    rep.recover_seconds += seconds_since(t0);

    // Residuals in row order: (v - hi) - ((delta - mean(D2 x)) + D2 x).
    t0 = std::chrono::steady_clock::now();
    const int parts = std::max(1, std::min(static_cast<int>(g.row_bounds.size()) - 1, n));
    const AheadHints rows_ahead = row_hints(p, g, work.prefetch_cells, static_cast<std::size_t>(W));
    team.run(parts, [&](int b) {
        const int i0 = static_cast<int>(part_begin(n, b, parts));
        const int i1 = static_cast<int>(part_begin(n, b + 1, parts));
        residual_part<W>(p, cfg, g, i0, i1, x, vbar, corr, col, res, width, &rows_ahead);
    });
    rep.residual_seconds += seconds_since(t0);
    store_effects<W>(p, g, team, x, vbar, corr, col0, width);

    report_lanes();
    return Decline::None;
}

}  // namespace internal

// Builds the geometry (tests): S_jj for every remaining level, in the order
// of the reduced vector, and the null levels as zeros of the inverse.
inline std::vector<double> schur_diagonal(const Problem& p, const Config& cfg) {
    internal::Team team(cfg.threads, cfg.hooks, 8 * std::max(1, cfg.blocks));
    internal::Geometry g;
    std::size_t bytes = 0;
    std::vector<double> out;
    if (internal::build_geometry(p, cfg, team, 1, g, &bytes) != Decline::None) return out;
    out.resize(static_cast<std::size_t>(g.m));
    for (int i = 0; i < g.m; ++i)
        out[static_cast<std::size_t>(i)] = g.minv[static_cast<std::size_t>(i)] > 0.0 ? g.diag[static_cast<std::size_t>(i)] : 0.0;
    return out;
}

namespace internal {
// S1 (perf/joint-factor-20261130): run_group with the joint factor's probe (run_group_joint<W>,
// src/reduced_schur_joint.hpp; defined in src/reduced_schur_joint.cpp). solve() takes it before entering a
// group, only when Config::escalation is set; run_group is the recurrence without S1, as it was.
Decline run_group_joint_dispatch(int lanes, const Problem& p, const Config& cfg, const Geometry& g, const Team& team,
                                 Work& work, int col0, int width, Report& rep);

// Config::weighted_passes. The sums of a heavy level round to 2^-52 of its weight times the column, which the light
// rows beside it may not afford, and the recurrence does not see it: its residual is of those sums. The same solve on
// the residuals rounds to that share of them, and its first residual is read from the rows. A group ends at the pass
// that finds nothing left to do; a pass whose recurrence cannot go on hands its x to the next one.
inline Decline weighted_group_passes(int lanes, const Problem& p, const Config& cfg, const Geometry& g, const Team& team,
                                     Work& work, int col0, int width, Report& rep) {
    int done[8] = {};
    for (int w = 0; w < width; ++w) done[w] = rep.columns[static_cast<std::size_t>(col0 + w)].iterations;  // passes_on_demand
    for (int pass = 0; pass < cfg.weighted_passes; ++pass) {
        Problem now = p;
        Config left = cfg;
        now.pass = pass;
        now.last_pass = pass + 1 == cfg.weighted_passes;
        if (pass > 0) now.columns = p.residuals;
        left.max_iter = cfg.max_iter - *std::max_element(done, done + width);
        if (left.max_iter < 1) return Decline::Ceiling;
        Decline d = Decline::None;
        if (cfg.escalation != nullptr) {
            d = run_group_joint_dispatch(lanes, now, left, g, team, work, col0, width, rep);
        } else {
            switch (lanes) {
                case 1: d = run_group<1>(now, left, g, team, work, col0, width, rep); break;
                case 2: d = run_group<2>(now, left, g, team, work, col0, width, rep); break;
                case 4: d = run_group<4>(now, left, g, team, work, col0, width, rep); break;
#if RPCG_FIXED_LOOPS
                case 3: d = run_group<3>(now, left, g, team, work, col0, width, rep); break;
                case 5: d = run_group<5>(now, left, g, team, work, col0, width, rep); break;
                case 6: d = run_group<6>(now, left, g, team, work, col0, width, rep); break;
                case 7: d = run_group<7>(now, left, g, team, work, col0, width, rep); break;
#endif
                default: d = run_group<8>(now, left, g, team, work, col0, width, rep); break;
            }
        }
        bool settled = pass > 0;
        for (int w = 0; w < width; ++w) {
            ColumnReport& column = rep.columns[static_cast<std::size_t>(col0 + w)];
            settled = settled && column.iterations == 0 && column.stop != Stop::None;
            column.iterations = done[w] += column.iterations;
            rep.iterations = std::max(rep.iterations, column.iterations);
        }
        rep.weighted_passes = std::max(rep.weighted_passes, pass + 1);
        if (d != Decline::None || settled) return d;
    }
    return Decline::Weights;
}
}  // namespace internal

inline Report solve(const Problem& p, const Config& requested) {
    Config cfg = requested;
    Report rep;
    // Package E, E4 (23nov2026): the reports of the columns are the one
    // allocation before the try below; its failure declines the attempt for
    // memory, like any other, instead of leaving solve() as an exception.
    try {
        rep.columns.assign(static_cast<std::size_t>(std::max(0, p.cols)), ColumnReport{});
    } catch (const std::bad_alloc&) {
        rep.decline = Decline::Memory;
        return rep;
    }
    bool valid = p.n > 0 && p.k >= 2 && p.cols > 0 && p.codes != nullptr &&
                 p.levels != nullptr && p.columns != nullptr && p.residuals != nullptr &&
                 p.eliminated >= 0 && p.eliminated < p.k;
    for (int b = 0; valid && b < p.k; ++b) valid = p.levels[b] >= 1 && p.codes[b] != nullptr;
    if (p.weights != nullptr && p.k - 1 > internal::kWeightedEffects) valid = false;
    if (!valid) {
        rep.decline = Decline::Input;
        return rep;
    }
    const internal::Team team(cfg.threads, cfg.hooks, 8 * std::max(1, cfg.blocks));
    const int groups = (p.cols + 7) / 8;
    // Config::fixed_loops: groups of 8, and the last one runs at its own width. Otherwise equal groups, all at the
    // width of the first: 11 columns were two groups of 6 and 5, each of 8 lanes.
    const bool exact = RPCG_FIXED_LOOPS && cfg.fixed_loops;
    const int per_group = exact ? std::min(8, p.cols) : (p.cols + groups - 1) / groups;
    const int lanes = internal::group_lanes_for(per_group, exact);
    rep.groups = groups;
    rep.lanes = lanes;
    try {
        auto t0 = std::chrono::steady_clock::now();
        internal::Geometry g;
        const Decline geometry = internal::build_geometry(p, cfg, team, lanes, g, &rep.bytes, &rep);
        rep.geometry_seconds = internal::seconds_since(t0);
        rep.sorted = g.sorted;
        rep.merged = g.merged;
        rep.segments = g.L;
        rep.operator_segments = g.L_op;
        rep.cells = g.C;
        for (int j = 0; j < g.nb && geometry == Decline::None; ++j) rep.large_effects += g.large[static_cast<std::size_t>(j)];
        if (geometry != Decline::None) {
            rep.decline = geometry;
            return rep;
        }
        if (cfg.force_decline_geometry) {
            rep.decline = Decline::Forced;
            return rep;
        }
        internal::Work work;
        work.prefetch_cells = std::max(0, cfg.prefetch_cells);
        work.fixed_loops = exact;
#if RPCG_HINTED_SEGMENT_KERNEL
        work.single_small_three_rhs = p.cols == 3 && lanes == 4 && g.nb == 1 && g.mult == nullptr &&
            g.small_levels == g.m && g.small_list.size() == 1 && g.small_list.front() == 0 &&
            g.offset.front() == 0 && g.small_offset.front() == 0;
#endif
        const std::size_t W = static_cast<std::size_t>(lanes);
        const std::size_t m = static_cast<std::size_t>(g.m), L = static_cast<std::size_t>(g.L);
        const int op_parts = static_cast<int>(g.op_bounds.size()) - 1;
        work.g.allocate(m * W);
        work.arena.allocate(W * (4U * m + L));
        work.vbar.allocate(L * W);
        work.corr.allocate(L * W);
        work.priv.allocate(static_cast<std::size_t>(op_parts) * static_cast<std::size_t>(g.small_levels) * W);
        work.partials.resize(static_cast<std::size_t>(g.nb));
        for (int j = 0; j < g.nb; ++j)
            if (g.large[static_cast<std::size_t>(j)])
                work.partials[static_cast<std::size_t>(j)].allocate(static_cast<std::size_t>(g.tr[static_cast<std::size_t>(j)].items) * W);
        work.units.allocate((m / internal::kVectorUnit + 1U) * 8U * W);
        work.stats.allocate((g.row_bounds.size() + 1U) * (p.weights != nullptr ? internal::kWeightedStats : internal::kStats) * W);
        if (cfg.device != nullptr && g.cw != nullptr) {
            t0 = std::chrono::steady_clock::now();
            cfg.device->prepare(g, team, lanes, cfg.memory_budget, rep.bytes);
            work.device = cfg.device;
            rep.geometry_seconds += internal::seconds_since(t0);
        }
        // Config::apply_fine: finer blocks for the kernel of the segment pass,
        // where the kernel runs and under the 4 MiB rule. (i) Every allocation up
        // to here is made as in 2.34.2, in its order. (ii) A failure of an
        // allocation the factor adds (its bounds, its private blocks) costs
        // nothing: the coarse blocks run with their buffers untouched and the
        // bounds released. (iii) Once the finer private blocks replace the coarse
        // ones, the attempt holds more bytes than the coarse blocks would: 4 per
        // bound (parts + 1 of them) and (parts - op_parts) * small levels * lanes
        // doubles; an allocation that fails later (the bounds of each group's
        // right-hand side, anything inside the iterations) declines the attempt as
        // in the release, also where the coarse blocks would have had room.
        // Admission charges the peak of the replacement, where the finer private
        // blocks, as Buffer reserves them (at least one double), coexist with the
        // coarse ones and the bounds: those bytes must fit the budget beside
        // memory_bound().
        std::vector<int> fine_bounds;
        rep.apply_parts = op_parts;
        int asked = cfg.apply_fine >= 2 && cfg.apply_fine <= kMaxApplyFine ? cfg.apply_fine : 1;
        if (cfg.apply_fine == kApplyFineAuto) {
            // Package D: the automatic request; the rules below apply to its factor.
            asked = internal::automatic_apply_fine(g.C_op, op_parts);
            rep.apply_fine_rule = asked;
        }
        if (asked > 1 && g.L_op > 0) {
            int hinted[internal::kMaxRemaining];
            int fine = asked;
            const std::size_t width = static_cast<std::size_t>(g.small_levels) * W * sizeof(double);
            while (fine > 1 && static_cast<std::size_t>(fine) * static_cast<std::size_t>(op_parts) * width >
                                   internal::kFinePrivateBytes)
                fine /= 2;
            const int parts = fine * op_parts;
            const std::size_t fine_doubles =
                std::max<std::size_t>(1U, static_cast<std::size_t>(parts) * static_cast<std::size_t>(g.small_levels) * W);
            const std::size_t extra = fine_doubles * sizeof(double) +
                                      sizeof(int) * (static_cast<std::size_t>(parts) + 1U);
            if (fine > 1 && internal::hinted_effects(g, work.prefetch_cells, W, hinted) > 0 &&
                rep.bytes <= cfg.memory_budget && extra <= cfg.memory_budget - rep.bytes) {
                try {
                    if (cfg.test_fail_fine_alloc) throw std::bad_alloc();
                    fine_bounds = internal::operator_cell_bounds(g, parts);
                    internal::Buffer<double> fine_priv;
                    fine_priv.allocate(static_cast<std::size_t>(parts) * static_cast<std::size_t>(g.small_levels) * W);
                    work.priv = std::move(fine_priv);  // releases the coarse blocks
                    work.apply_bounds = fine_bounds.data();
                    work.apply_parts = parts;
                    rep.apply_parts = parts;
                    rep.apply_fine_used = fine;
                    rep.apply_extra = extra;
                } catch (const std::bad_alloc&) {
                    std::vector<int>().swap(fine_bounds);
                    rep.apply_fine_alloc_failed = true;
                }
            }
        }
#if defined(XHDFE_PERIODIC_PCG_SEARCH) && RPCG_HINTED_SEGMENT_KERNEL
        int periodic_hinted[internal::kMaxRemaining];
        if (cfg.periodic_search && cfg.escalation != nullptr &&
            !cfg.split_short && !cfg.use_ssor && !cfg.runs && !cfg.companion &&
            internal::hinted_effects(g, work.prefetch_cells, W, periodic_hinted) > 0) {
            t0 = std::chrono::steady_clock::now();
#ifdef XHDFE_SOLVE_CERT
#if RPCG_PERIODIC_PREP
            if (cfg.direct_band && cfg.ground_band && internal::periodic_prep_enabled()) {
                work.periodic_segments = internal::prepared_incidence_period(g, team, &work.periodic_degree,
                    cfg.profile_products || internal::periodic_prep_audit());
            } else
#endif
            work.periodic_segments = internal::exact_incidence_period(g, &work.periodic_degree);
#else
#if RPCG_LINUX_CYCLIC
            if (cfg.direct_band && cfg.ground_band && cfg.parallel_proof) {
                work.periodic_segments = internal::prepared_incidence_period(
                    g, team, nullptr, cfg.proof_trace, cfg.proof_audit, &work.period_proved);
                rep.proof_applied = work.period_proved;
            } else
#endif
            work.periodic_segments = internal::exact_incidence_period(g);
#endif
            rep.periodic_segments = work.periodic_segments;
            rep.periodic_detection_seconds = internal::seconds_since(t0);
        }
#endif
        if (cfg.test_fine_memory && rep.apply_fine_used > 1) throw std::bad_alloc();
        std::unique_ptr<internal::Split> split;
        if (cfg.split_short) {
            rep.split_reason = internal::split_admission(g, cfg, rep);
            if (rep.split_reason == kSplitUnused) work.split_storage = &split;
        }
        // The adapter discards the whole trial and repeats the ordinary tier on
        // any refusal, including a failure of its final absorption certificate.
        std::unique_ptr<internal::Ssor> ssor;
        if (cfg.auto_ssor && !cfg.split_short && !cfg.use_ssor && !cfg.companion) {
            rep.ssor.auto_considered = true;
            // Weights, or several short effects: the graph comes from build_graph, under the same admission.
            const bool graph = g.split_large < 0;
            const int pos = graph ? g.graph_large : g.split_large;
            bool periodic = false;
#if defined(XHDFE_PERIODIC_PCG_SEARCH) && RPCG_HINTED_SEGMENT_KERNEL
            periodic = work.periodic_segments > 0;
#endif
            if (periodic) {
                rep.ssor.reason = "periodic";
            } else if (pos < 0 || g.C_op == 0) {
                rep.ssor.reason = "shape";
            } else {
                const int large = g.offset[pos + 1] - g.offset[pos];
                const int short_effect = g.m - large;
                const bool low_mobility = g.split_pair_cells > 0 && 4LL * g.split_pair_cells <= g.C_op;
                const bool border_fits = static_cast<long long>(large) * short_effect <= 3LL * g.C_op;
                // Preserve the established admission. Only a new automatic
                // candidate with a fitting border needs to count the pairs;
                // retain the decision through the split's admission below.
                const bool auto_pair_work_fits = !low_mobility && g.split_pair_cells > 0 && border_fits &&
                    internal::segment_pair_upper_bound(g, team) <= 2LL * g.C_op;
                if (!low_mobility && !auto_pair_work_fits) {
                    rep.ssor.reason = "mobility";
                } else if (!border_fits) {
                    rep.ssor.reason = "border";
                } else {
                    Config experimental = cfg;
                    experimental.split_short = experimental.use_ssor = true;
                    experimental.escalation = nullptr;
                    experimental.runs = nullptr;
#if defined(XHDFE_PERIODIC_PCG_SEARCH) && RPCG_HINTED_SEGMENT_KERNEL
                    experimental.periodic_search = false;
#endif
#if RPCG_DIRECT_BAND
                    experimental.direct_band = false;
#endif
#if RPCG_GROUNDED_BAND
                    experimental.ground_band = false;
#endif
                    experimental.test_fail_split_alloc |= cfg.auto_ssor_test == 1;
                    experimental.force_decline_iterate |= cfg.auto_ssor_test == 2;
                    Report trial;
                    trial.bytes = rep.bytes;
                    trial.apply_extra = rep.apply_extra;
                    trial.ssor.auto_considered = true;
                    if (graph) experimental.split_short = false;
                    if (graph) experimental.passes_on_demand = 1;  // on a stall the ordinary tier starts again
                    else trial.split_reason = internal::split_admission(g, experimental, trial, auto_pair_work_fits);
                    const auto begin = std::chrono::steady_clock::now();
                    try {
                        if (graph)
                            trial.split_reason = internal::build_graph(g, experimental, team, trial, split);
                        else if (trial.split_reason == kSplitUnused)
                            trial.split_reason = internal::build_split(g, experimental, team, lanes, trial, split);
                        trial.split_seconds = internal::seconds_since(begin);
                        if (split) {
                            ssor = std::make_unique<internal::Ssor>();
                            trial.ssor.reason = internal::build_ssor(g, *split, experimental, team, lanes, trial, *ssor);
                        } else {
                            trial.ssor.reason = split_reason_name(trial.split_reason);
                        }
                    } catch (const std::bad_alloc&) {
                        trial.ssor.reason = "alloc";
                    } catch (const std::exception&) {
                        trial.ssor.reason = "setup_exception";
                    }
                    trial.ssor.build_seconds = internal::seconds_since(begin);
                    rep.ssor = trial.ssor;
                    if (std::strcmp(trial.ssor.reason, "ready") == 0) {
                        rep.split_reason = trial.split_reason;
                        rep.split_cells = trial.split_cells;
                        rep.split_cost = trial.split_cost;
                        rep.split_bytes = trial.split_bytes;
                        rep.split_seconds = trial.split_seconds;
                        rep.split_geometry_seconds = trial.split_geometry_seconds;
                        rep.split_border_seconds = trial.split_border_seconds;
                        rep.split_block_seconds = trial.split_block_seconds;
                        rep.split_pair = trial.split_pair;
                        rep.ssor.auto_selected = true;
                        cfg = experimental;
                        if (graph) split.reset();
                        else work.split_storage = &split;
                        work.ssor = ssor.get();
                        if (cfg.auto_ssor_selected) *cfg.auto_ssor_selected = true;
                    } else {
                        ssor.reset();
                        split.reset();
                    }
                }
            }
        } else if (cfg.use_ssor && cfg.split_short && !cfg.escalation && !cfg.runs &&
            (rep.split_reason == kSplitCost || rep.split_reason == kSplitShape)) {
            // The original recurrence owns this solve, including any refusal.
            rep.ssor.normal_route = true;
            rep.ssor.reason = split_reason_name(rep.split_reason);
        } else if (cfg.use_ssor) {
            rep.ssor.reason = "scope";
            if (work.split_storage == nullptr || cfg.escalation != nullptr || cfg.runs != nullptr ||
                !(cfg.chat_stop > 0.0)) {
                rep.decline = Decline::Ssor;
                return rep;
            }
            const auto ssor_start = std::chrono::steady_clock::now();
            rep.ssor.reason = "alloc";
            try {
                rep.split_reason = internal::build_split(g, cfg, team, lanes, rep, split);
                rep.split_seconds = internal::seconds_since(ssor_start);
                if (split) {
                    ssor = std::make_unique<internal::Ssor>();
                    rep.ssor.reason = internal::build_ssor(g, *split, cfg, team, lanes, rep, *ssor);
                } else {
                    rep.ssor.reason = split_reason_name(rep.split_reason);
                }
            } catch (const std::bad_alloc&) {
                rep.ssor.reason = "alloc";
            }
            rep.ssor.build_seconds = internal::seconds_since(ssor_start);
            if (std::strcmp(rep.ssor.reason, "ready") != 0) {
                rep.decline = Decline::Ssor;
                return rep;
            }
            work.ssor = ssor.get();
        }
#if RPCG_SHORT_INTERVALS
        if (cfg.intervals != nullptr) {
            const auto begin = std::chrono::steady_clock::now();
            internal::build_short_intervals(g, cfg, team, rep, work);
            cfg.intervals->build_seconds = internal::seconds_since(begin);
            rep.geometry_seconds += cfg.intervals->build_seconds;
        }
#endif
#if RPCG_REDUCED_ORIGIN
        if (cfg.origin_shift && cfg.escalation && !work.ssor && !cfg.split_short && !cfg.use_ssor &&
            !cfg.companion && !cfg.intervals && work.periodic_segments == 0 && cfg.auto_ssor_test == 0) {
            const auto begin = std::chrono::steady_clock::now();
            const std::size_t used = rep.bytes + rep.apply_extra;
            const std::size_t room = cfg.memory_budget > used ? cfg.memory_budget - used : 0;
            try {
                if (room >= sizeof(internal::ReducedOriginPlan) + 64) {
                    auto plan = std::make_unique<internal::ReducedOriginPlan>();
                    if (plan->prepare(p, g, team, cfg, lanes, room)) {
                        rep.bytes += plan->bytes;
                        work.origin_plan = std::move(plan);
                    }
                }
            } catch (const std::bad_alloc&) {
                // Nothing in the original recurrence has been modified.
            }
            if (cfg.origin_trace && !work.origin_plan)
                std::fprintf(stderr, "xhdfe reduced_pcg event=origin_plan status=declined\n");
            rep.geometry_seconds += internal::seconds_since(begin);
        }
#endif
#if RPCG_LINUX_CYCLIC
        if (cfg.balanced) {
            const auto begin = std::chrono::steady_clock::now();
            const bool eligible = lanes==8 && cfg.full_diagonal && !cfg.device && !cfg.runs &&
                !cfg.split_short && !cfg.use_ssor && !work.ssor && !cfg.companion &&
                !p.weights && !p.effects && !cfg.periodic_search && internal::rectangular(g,team);
            if (cfg.balanced_trace)
                std::fprintf(stderr,"xhdfe reduced_pcg event=calendar_check requested=%d eligible=%d seconds=%.9g\n",
                             cfg.balanced,int(eligible),internal::seconds_since(begin));
            if (!eligible) cfg.balanced=0;
            work.balanced=cfg.balanced;
            work.balanced_audit=eligible && cfg.balanced_audit;
        }
        if (cfg.pair_pass && lanes == 8 && !cfg.device && !cfg.runs && !cfg.split_short &&
            !cfg.use_ssor && !work.ssor && !cfg.companion && !cfg.periodic_search &&
            !p.weights && !p.effects && g.nb == 2 && g.sorted && !g.merged && !g.mult && !g.cw &&
            g.C == p.n && g.C_op == g.C && g.L_op == g.L && g.cell_ptr == g.row_ptr.data() &&
            g.large[0] && !g.large[1] && g.offset[0] == 0 && !g.tr[0].has_mult &&
            g.small_levels == 10 && g.small_list.size() == 1 && g.small_list[0] == 1 &&
            g.small_offset[0] == 0 && static_cast<long long>(g.L) * 10 == g.C) {
            std::atomic<bool> ok{true};
            team.run(op_parts, [&](int part) {
                for (int l = g.op_bounds[part]; l < g.op_bounds[part + 1]; ++l) {
                    if (g.op_seg[l] != l || g.cell_ptr[l] != 10*l) {
                        ok.store(false, std::memory_order_relaxed);
                        return;
                    }
                }
            });
            work.pair_pass = ok.load(std::memory_order_relaxed) && g.cell_ptr[g.L] == g.C;
        }
#endif
        if (p.effects != nullptr) p.effects->columns = 0;
        for (int group = 0; group < groups; ++group) {
            const int col0 = group * per_group;
            const int width = std::min(per_group, p.cols - col0);
            const int group_lanes = exact ? internal::group_lanes_for(width, true) : lanes;
            Decline d = Decline::None;
            try {
                if (cfg.weighted_passes > 1) {
                    d = internal::weighted_group_passes(group_lanes, p, cfg, g, team, work, col0, width, rep);
                } else if (cfg.escalation != nullptr) {
                    if (cfg.test_joint_memory_after_build && group > 0 && rep.escalation.built) throw std::bad_alloc();
                    d = internal::run_group_joint_dispatch(group_lanes, p, cfg, g, team, work, col0, width, rep);
                } else {
                    switch (group_lanes) {
                        case 1: d = internal::run_group<1>(p, cfg, g, team, work, col0, width, rep); break;
                        case 2: d = internal::run_group<2>(p, cfg, g, team, work, col0, width, rep); break;
                        case 4: d = internal::run_group<4>(p, cfg, g, team, work, col0, width, rep); break;
#if RPCG_FIXED_LOOPS
                        case 3: d = internal::run_group<3>(p, cfg, g, team, work, col0, width, rep); break;
                        case 5: d = internal::run_group<5>(p, cfg, g, team, work, col0, width, rep); break;
                        case 6: d = internal::run_group<6>(p, cfg, g, team, work, col0, width, rep); break;
                        case 7: d = internal::run_group<7>(p, cfg, g, team, work, col0, width, rep); break;
#endif
                        default: d = internal::run_group<8>(p, cfg, g, team, work, col0, width, rep); break;
                    }
                }
                if (cfg.passes_on_demand > cfg.weighted_passes &&
                    (d == Decline::Stall || d == Decline::Projected || d == Decline::Breakdown)) {
                    cfg.weighted_passes = cfg.passes_on_demand;
                    rep.decline_column = -1;
                    d = internal::weighted_group_passes(group_lanes, p, cfg, g, team, work, col0, width, rep);
                }
            } catch (const std::bad_alloc&) {
                // The report of the memory decline below keeps the passes made, as any other decline's does (round
                // 22 of the Astra, finding 2: the optimisation log lost the finer blocks' and the companion's attempts).
                rep.hinted_applies = work.hinted_applies;
                rep.single_small_applies = work.single_small_applies;
#if defined(XHDFE_PERIODIC_PCG_SEARCH) && RPCG_HINTED_SEGMENT_KERNEL
                rep.periodic_products = work.periodic_products;
#endif
#if RPCG_PERIODIC_VERIFICATION
                rep.periodic_verification_products = work.periodic_verification_products;
#endif
                throw;
            }
            rep.hinted_applies = work.hinted_applies;
            rep.single_small_applies = work.single_small_applies;
#if defined(XHDFE_PERIODIC_PCG_SEARCH) && RPCG_HINTED_SEGMENT_KERNEL
            rep.periodic_products = work.periodic_products;
#endif
#if RPCG_PERIODIC_VERIFICATION
            rep.periodic_verification_products = work.periodic_verification_products;
#endif
            if (d != Decline::None) {
                rep.decline = d;
                return rep;
            }
        }
#if RPCG_LINUX_CYCLIC
        rep.panel_applied = work.pair_products > 0 || work.balanced_products > 0 || work.balanced_rhs > 0;
        rep.calendar_checked = work.balanced_audit && work.balanced_products > 0;
        if (cfg.balanced_trace)
            std::fprintf(stderr,"xhdfe reduced_pcg event=calendar_result mode=%d products=%lld rhs=%d residuals=%d\n",
                         cfg.balanced,work.balanced_products,work.balanced_rhs,int((cfg.balanced & 4)!=0));
        if (cfg.pair_trace)
            std::fprintf(stderr, "xhdfe reduced_pcg event=pair_pass eligible=%d products=%lld\n",
                         int(work.pair_pass), work.pair_products);
#endif
        rep.solved = true;
    } catch (const std::bad_alloc&) {
        rep.solved = false;
        rep.decline = Decline::Memory;
    }
    return rep;
}

// What the first attempt did when solve_with_coarse_retry() repeated it.
struct CoarseRetry {
    bool ran = false;
    int first_factor = 0;                    // its Report::apply_fine_used
    int first_parts = 0;                     // its Report::apply_parts
    int first_rule = 0;                      // its Report::apply_fine_rule (the automatic rule's factor, else 0)
    int discarded_iterations = 0;            // its Report::iterations
    long long discarded_hinted_applies = 0;  // its Report::hinted_applies
};

// Package D, 2.5 (23nov2026; pre-registered in round 05): the one repetition on
// the coarse blocks. When the attempt had taken a factor above 1
// (Report::apply_fine_used > 1) and declined for memory, solve() runs once more
// with factor 1: the first Report, its columns included, is released first,
// then `fresh` is called (the adapter gives the repetition a fresh observer),
// and the repetition starts from group zero and writes every column again from
// the problem's columns. Only the repetition's Report is returned; what the
// first attempt did is kept in `retry`, filled before `fresh` is called, so
// that the caller can publish the repetition where it starts and the record
// survives an exception inside it (round 09, A). Never more than once, never
// after another decline; a declined repetition is returned as such.
// S1 (round 02, Astra): `allow` is asked before the repetition; false returns the first attempt's memory
// decline as it is (the CPU adapter refuses the repetition once the joint factor existed, and repeats the whole
// tier without S1 instead). The overload without it below allows it always, as before.
template <class Fresh, class Allow>
inline Report solve_with_coarse_retry(const Problem& p, const Config& cfg, CoarseRetry& retry, Fresh&& fresh,
                                      Allow&& allow) {
    Report rep = solve(p, cfg);
    if (rep.solved || rep.decline != Decline::Memory || rep.apply_fine_used <= 1) return rep;
    if (!allow(static_cast<const Report&>(rep))) return rep;
    retry.ran = true;
    retry.first_factor = rep.apply_fine_used;
    retry.first_parts = rep.apply_parts;
    retry.first_rule = rep.apply_fine_rule;
    retry.discarded_iterations = rep.iterations;
    retry.discarded_hinted_applies = rep.hinted_applies;
    rep = Report{};  // the first report, its columns included, released before the repetition
    fresh();
    if (cfg.test_throw_retry_start) throw std::bad_alloc();
    Config coarse = cfg;
    coarse.apply_fine = 1;
    return solve(p, coarse);
}

template <class Fresh>
inline Report solve_with_coarse_retry(const Problem& p, const Config& cfg, CoarseRetry& retry, Fresh&& fresh) {
    return solve_with_coarse_retry(p, cfg, retry, std::forward<Fresh>(fresh), [](const Report&) { return true; });
}

}  // namespace reduced_pcg
}  // namespace hdfe

#endif  // HDFE_REDUCED_SCHUR_PCG_HPP
