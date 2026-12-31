#ifndef HDFE_REDUCED_SCHUR_ESCALATION_HPP
#define HDFE_REDUCED_SCHUR_ESCALATION_HPP

// P2a (XHDFE_REDUCED_PCG_ESCALATE, off by default): the preconditioner the reduced tier's
// CPU recurrence escalates to at a stall or a projection decline (src/reduced_schur_pcg.hpp,
// internal::run_group_escalating). Design: Verifications/perf_sergio_20261121/p2_escalada/
// DESENHO_P2.md as amended by AUDITORIA_DESENHO_P2.md and astra/ronda03_adjudicacao.md;
// brief briefs/P2A_ESCALATION_CODE.md (corrections 2 to 6).
//
// M = D^1/2 (A + delta I) D^1/2 on the structurally non-null levels (the tier's exact integer
// test, g.minv == 0 exactly on the null ones), A = D^-1/2 S D^-1/2 the normalised reduced
// matrix, D = diag(S) the tier's g.diag, delta = 2^-30 (a declared experimental constant with
// no guarantee attached). Built in a fixed order (on the fit's team the probe's segment loop by ranges of segments,
// the pattern's counts by rows, the values pass by columns and, package E, the probe's transpose by intervals of
// segments; the other steps in series; the bits do not depend on the team), in steps, each admitted in memory
// (peak, before it allocates, checked 64-bit counts) and in work (the construction against the
// Jacobi work paid, no serial premium) before it runs; before the numeric factor, the whole
// route (step 3b, briefs/P2A_STEP3B_ENERGY_STOP.md item 5: construction, the restart's
// application and at least one restarted step) against the same work, which sets the ceiling
// of restarted steps:
//   probe     per operator segment, in a private area (the geometry is read only): the levels
//             present and their counts, the cross counts between effects, the transpose
//             level -> segments;
//   pattern   the pattern of one triangle, by rows of the reduced matrix;
//   values    its values: per segment the numerator n_l n_ljk - n_lj n_lk in exact 64-bit
//             integers, one conversion, one division, added over the segments in increasing
//             order; normalised by D, the diagonal exactly 1 + delta;
//   order     Eigen's AMD (64-bit indices) on the nodes that are not dense, the dense nodes
//             (degree above max(16, 10 sqrt(m'))) last, in increasing order;
//   symbolic  exact column counts (Gilbert-Ng-Peyton) on the permuted matrix Eigen receives;
//   numeric   Eigen's simplicial LDL', no reordering inside, on that same matrix; its column
//             counts must equal ours column by column, info() must be Success, and every
//             pivot finite and positive on its IEEE bits, or the factor is refused. No pivot
//             is ever pinned.
// Triangle convention: the matrix is kept as its upper triangle in compressed columns (column j
// holds the rows i <= j, increasing, the diagonal last), which is what Eigen's preordered
// analysis and factorisation read; the strictly lower view of the same permuted matrix (its
// transpose) feeds the column counts. Eigen's L is strictly lower: its count of column j is
// our count, which includes the diagonal, minus one.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "reduced_schur_pcg.hpp"

namespace hdfe {
namespace reduced_pcg {
namespace escalation {

// The constants of the admission (R2, section 4.3; note, section 5). lambda and kappa convert
// work units into Jacobi-equivalent units and c_ord prices the ordering per entry; the three
// are measured in step 4 of the brief (calibration on development designs, after the
// auditor's release). Until then they hold the provisional value 1: an access of the build or
// of the application counts as an access of the Jacobi pass. Declared here, never fitted.
struct Constants {
    double lambda = 1.0;
    double kappa = 1.0;
    double c_ord = 1.0;
    double delta = 0x1p-30;
    int step_ceiling = 8;  // step 3b, item 5: restarted steps at most (the declared n_pred = 8)
    // S1: the hard budgets of Leo Liu's fereg 0.5.1 (solve.rs:32-37) in the engine's measures: the full symmetric
    // pattern with its diagonal (2 upper - m') and the factor's entries (nnz_L + m'). Fixed; tests set them to
    // reach the exact boundaries on small systems.
    unsigned long long max_pattern = 30000000ULL;
    unsigned long long max_factor = 100000000ULL;
    // P1 (pacote/2410-20261207, Verifications/pacote_seguinte_20261207/ENCOMENDA_P1_PORTAS_DO_FATOR.md): the prices of
    // the gate at the values admission, in Jacobi units, of the cost still ahead of the factor: per unit of the
    // values pass (Units::values), per entry of the full pattern for the ordering (nnz_f) and per unit of the
    // symbolic step (nnz_f + 4 m'). Apart from lambda, kappa and c_ord, which keep the ledger as it was. All zero
    // (the default, the unit tests): no gate. A fit's engine takes the product's (product_constants()).
    unsigned long long price_assembly = 0;
    unsigned long long price_order = 0;
    unsigned long long price_symbolic = 0;
    // The dense nodes of the ordering factored by blocks (reduced_schur_border.hpp) when at least border_min_tail
    // nodes come before them; false: by Eigen's steps, as before 24dec2026. The CPU tier sets this and short_columns
    // from XHDFE_REDUCED_PCG_JOINT_BLOCKS; the CUDA controller, where they were not tested, turns both off.
    bool dense_border = true;
    int border_min_tail = 1024;
    // The columns of the short effects assembled by blocks (reduced_schur_short.hpp) from short_min_cells cells on, when
    // one long effect remains; false: by the general passes, as before 24dec2026.
    bool short_columns = true;
    long long short_min_cells = 1LL << 18;
    // Once its construction is admitted, with a step at least, the factor may take the declared steps: stopped by the
    // budget one step before the end, the attempt lost the factor and started again without it (24dec2026, one
    // regressor). The CPU tier sets this from XHDFE_REDUCED_PCG_NARROW.
    bool declared_steps = false;
};

// P1: the product's prices, set from the 2.40.0 census of the joint factor
// (Verifications/pacote_seguinte_20261207/censo_2400/). Fixed: neither fitted nor a switch.
constexpr unsigned long long kPriceAssembly = 3;
constexpr unsigned long long kPriceOrder = 40;
constexpr unsigned long long kPriceSymbolic = 60;

// The constants of a fit's engine: the defaults with the product's prices.
inline Constants product_constants() noexcept {
    Constants c;
    c.price_assembly = kPriceAssembly;
    c.price_order = kPriceOrder;
    c.price_symbolic = kPriceSymbolic;
    return c;
}

// One triangle of a symmetric matrix in compressed columns: column j holds the rows i <= j in
// increasing order, the diagonal last.
struct UpperCsc {
    int n = 0;
    std::vector<long long> p;  // n + 1
    std::vector<int> i;
    std::vector<double> x;
};

// Deterministic work units (accesses), saturating at 2^64 - 1.
struct Units {
    std::uint64_t iteration = 0;      // one Jacobi iteration or replacement, W lanes: W (2 nb C_op + 10 m)
    std::uint64_t paid = 0;           // the passes paid times `iteration`
    std::uint64_t probe = 0;          // C_op ceil(log2(s + 1)) + sum d_l + sum x_l (a bound before the probe)
    std::uint64_t pattern = 0;        // E
    std::uint64_t values = 0;         // E + sum_j t_j ceil(log2(t_j + 1))
    std::uint64_t order = 0;          // c_ord nnz_f
    std::uint64_t symbolic = 0;       // nnz_f + 4 m'
    std::uint64_t factor = 0;         // F = sum_j c_j^2
    std::uint64_t construction = 0;   // the sum of the steps admitted so far
    std::uint64_t solve = 0;          // one application, W lanes: W (4 nnz_L + 6 m')
    // Step 3b (item 5), rounded up when lambda or kappa make them fractional.
    std::uint64_t restart = 0;        // the restart's application with the verdict's pass: solve / kappa + iteration
    std::uint64_t step = 0;           // a restarted step: 3 iteration + solve / kappa
    std::uint64_t route = 0;          // construction / lambda + restart + ceiling x step, as admitted
    std::uint64_t debited = 0;        // construction / lambda + restart + the steps debited so far
    // P1: the gate, once the admission of the values admitted the step: the cost still ahead of the factor at the
    // prices of Constants, price_assembly values + price_order nnz_f + price_symbolic (nnz_f + 4 m'), and the paid
    // units it was set against. Set by the build only (a later group's reuse changes neither); 0 when the build did
    // not reach the gate.
    std::uint64_t ahead = 0;
    std::uint64_t ahead_paid = 0;
};

struct Sizes {
    int m = 0;                   // reduced levels
    int live = 0;                // m': the structurally non-null ones
    int lanes = 0;               // W
    int nb = 0;
    long long segments = 0;      // operator segments
    long long cells = 0;         // C_op
    long long widest = 0;        // s: cells of the largest operator segment
    long long sum_d = 0;         // sum over operator segments of the levels present
    long long sum_x = 0;         // and of the distinct cross pairs
    long long pairs = 0;         // E = sum d_l (d_l - 1) / 2 + sum x_l
    long long upper = 0;         // stored entries of the triangle, the diagonal included
    long long full = 0;          // nnz_f: entries of the whole symmetric pattern
    int dense = 0;               // dense nodes ordered last
    long long dense_threshold = 0;
    long long nnz_l = 0;         // strictly lower entries of L
    std::uint64_t flops = 0;     // F = sum_j c_j^2 (c_j with the diagonal)
    double min_pivot = 0.0;
    double max_pivot = 0.0;
};

enum class Status : int { None = 0, Built, Refused, Failed };

inline const char* status_name(Status status) noexcept {
    switch (status) {
        case Status::Built: return "built";
        case Status::Refused: return "refused";
        case Status::Failed: return "failed";
        case Status::None:
        default: return "none";
    }
}

// Per step: the bytes admitted (what the escalation holds from earlier steps plus this step's
// own peak, the quantity checked against the budget) and the seconds it ran.
struct StepRecord {
    EscalationStep step = EscalationStep::None;
    bool ran = false;
    std::size_t admitted = 0;
    double seconds = 0.0;
};

// G2 (perf/g2-probe-pattern-20261206): what the probe's segment loop or the pattern's counts did with the fit's team
// (trace, level 2), the counters kept apart as the G1's: the team its region formed (1 in series, 0 not run), the
// workers that computed at least one unit (1 in series), the workers' areas the memory room admitted and reserved (0
// in series), the units handed out, each with work (0 in series), the bytes the team's areas took and the room they
// were drawn from; the units' total weight and the heaviest unit's (the probe: cells; the pattern: one plus the
// segments of each live row; 0 in series), and the seconds the workers spent in their units and in the longest one
// (0 in series): the heaviest unit bounds the pass's speed-up, since a unit is never divided. threads_used comes from
// the hooks' observer, never from these. The team's areas replace the step's serial transient and come out of what
// the budget left after the step's admission, so peak_admitted() does not count them (as the G1's). The probe also
// reports the seconds of its three phases: output reservation (only the pointers zeroed), the segment loop
// (on the team: the region, the pointers and the moves) and the transpose (on the team since package E, in series when
// it declines; its own report, TransposeReport, lives in the attempt's report, never in this one).
struct TeamReport {
    int team = 0;
    int workers = 0;
    int areas = 0;
    int units = 0;
    std::size_t bytes = 0;
    std::size_t room = 0;
    long long weight = 0;
    long long heaviest = 0;
    double busy_seconds = 0.0;
    double longest_seconds = 0.0;
    double reserve_seconds = 0.0;
    double loop_seconds = 0.0;
    double transpose_seconds = 0.0;
};

// The factor of A + delta I and its application (unit level: the tests reach it directly,
// with an injected matrix or an injected permutation; a fit reaches it only through
// FactorEscalation).
class Factor;

#if RPCG_BAND_ASSEMBLY
struct BandReport {
    const char* reason = "scope";
    int q = 0;
    int step = 0;
    bool cycle = false;
    bool assembled = false;
    bool structural_order = false;
    int values_team = 0;
    int values_workers = 0;
    double detection_seconds = 0.0;
};
#endif

class FactorEscalation final : public Escalation {
public:
    explicit FactorEscalation(const Constants& constants = Constants());
    ~FactorEscalation() override;
    FactorEscalation(const FactorEscalation&) = delete;
    FactorEscalation& operator=(const FactorEscalation&) = delete;

    bool build(const internal::Geometry& g, const EscalationRequest& request) noexcept override;
    // Without a factor (never in a fit) z is written as zeros on the m x W of the last build.
    void apply(const double* r, double* z, int W, const bool* lanes,
               const EscalationOperator& op) noexcept override;
    double delta() const noexcept override { return constants_.delta; }
    std::size_t room() const noexcept override {
        return status_ == Status::Built && available_ > peak_admitted_ ? available_ - peak_admitted_ : 0;
    }
    int ceiling() const noexcept override { return status_ == Status::Built ? ceiling_ : 0; }
    bool debit_step() noexcept override;
    // Frees the factor and its workspace (the adapter calls it once the recurrence is done);
    // what the report needs stays.
    void free_factor() noexcept;

    Status status() const noexcept { return status_; }
    EscalationStep step() const noexcept { return step_; }       // where it stopped (None when built)
    const char* reason() const noexcept { return reason_; }      // memory | work | order_work | price | route | limit | numeric | pivot | counts | forced | exception | none
    int steps_debited() const noexcept { return debits_; }
    const Sizes& sizes() const noexcept { return sizes_; }
    const Units& units() const noexcept { return units_; }
    const Constants& constants() const noexcept { return constants_; }
    const std::vector<StepRecord>& steps() const noexcept { return steps_; }
    std::size_t available_bytes() const noexcept { return available_; }  // the budget left by the attempt
    std::size_t peak_admitted() const noexcept { return peak_admitted_; }
    int builds() const noexcept { return builds_; }     // builds that ran (at most one)
    int reuses() const noexcept { return reuses_; }     // later groups that found it built
    int reuse_refusals() const noexcept { return reuse_refusals_; }  // S1: later groups with no room for a step
    bool guarded() const noexcept { return guard_; }
    long long paid_passes() const noexcept { return paid_passes_; }

    // G1 (perf/g1-joint-values-20261204): the fit's team for the values pass, `threads` workers reporting to
    // `hooks` (the observer behind threads_used). Without it (unit tests) the pass runs in series; the bits do
    // not depend on it.
    void set_team(int threads, const Hooks& hooks) noexcept {
        team_threads_ = threads > 1 ? threads : 1;
        team_hooks_ = hooks;
    }
    // Only the ordinary CPU adapter enables the Order forecast. The CUDA
    // controller also uses set_team, as do the stand-alone assembly tests.
    void enable_cpu_order_forecast() noexcept { cpu_order_forecast_ = true; }
    bool values_numeric_skipped() const noexcept { return values_numeric_skipped_; }
    // The values pass of the build (trace, level 2): the team its region formed (1 in series, 0 not run), the
    // workers that took at least one live column (1 in series), the workers' areas the memory room admitted
    // and reserved (0 in series), the parts handed out, each with a live column (0 in series), the bytes the
    // team's areas took and the room they were drawn from. threads_used comes from the hooks' observer, never
    // from these. The team's areas replace the step's serial transient and come out of what the budget left after
    // the step's admission, so peak_admitted() (admitted_bytes, as in the serial build) does not count them; on
    // the team the pass's own peak is available_bytes() - values_room() + values_bytes(), never above
    // available_bytes(); in series it is the step's admitted bytes. When the numerical kernel was skipped,
    // the team and worker counts describe the actual preparation of their workspaces.
    int values_team() const noexcept { return values_team_; }
    int values_workers() const noexcept { return values_workers_; }
    int values_areas() const noexcept { return values_areas_; }
    int values_units() const noexcept { return values_units_; }
    std::size_t values_bytes() const noexcept { return values_bytes_; }
    std::size_t values_room() const noexcept { return values_room_; }
    // G2: the probe's and the pattern's passes of the build on the same team (TeamReport; team 0: not run).
    const TeamReport& probe_report() const noexcept { return probe_report_; }
    const TeamReport& pattern_report() const noexcept { return pattern_report_; }
#if RPCG_BAND_ASSEMBLY
    void allow_band(bool value) noexcept { allow_band_ = value; }
    const BandReport& band_report() const noexcept { return band_report_; }
#endif
#if RPCG_GROUNDED_BAND
    int ground_firms() const noexcept { return ground_firms_; }
    unsigned long long ground_units() const noexcept { return ground_units_; }
#endif

    // Tests: called at the start of every step, once it is admitted, with the bytes admitted.
    void set_step_observer(void (*observer)(void*, EscalationStep, std::size_t), void* context) noexcept {
        step_observer_ = observer;
        step_context_ = context;
    }
    // Tests: the normalised triangle the assembly produced (kept only when asked before build()).
    void keep_assembly(bool keep) noexcept { keep_assembly_ = keep; }
    const UpperCsc& assembly() const noexcept { return kept_; }
    const Factor* factor() const noexcept { return factor_.get(); }

private:
#if RPCG_DIRECT_BAND
    FactorEscalation& operator=(FactorEscalation&&) noexcept = default;
    bool build_impl(const internal::Geometry& g, const EscalationRequest& request) noexcept;
#endif
    Constants constants_;
    Status status_ = Status::None;
    EscalationStep step_ = EscalationStep::None;
    const char* reason_ = "none";
    Sizes sizes_;
    Units units_;
    std::vector<StepRecord> steps_;
    std::size_t available_ = 0;
    std::size_t peak_admitted_ = 0;
    int builds_ = 0;
    int reuses_ = 0;
    int reuse_refusals_ = 0;
    bool guard_ = true;
    // Use the existing padding before paid_passes_: sizeof(*this) enters the memory budget.
    bool cpu_order_forecast_ = false;
    bool values_numeric_skipped_ = false;
    long long paid_passes_ = 0;
    int ceiling_ = 0;      // step 3b: restarted steps the route admitted
    int debits_ = 0;       // and debited
    int m_ = 0;            // reduced levels of the last build (apply without a factor)
    int team_threads_ = 1;
    Hooks team_hooks_;
    int values_team_ = 0;
    int values_workers_ = 0;
    int values_areas_ = 0;
    int values_units_ = 0;
    std::size_t values_bytes_ = 0;
    std::size_t values_room_ = 0;
    TeamReport probe_report_;
    TeamReport pattern_report_;
#if RPCG_BAND_ASSEMBLY
    bool allow_band_ = false;
    BandReport band_report_;
#endif
#if RPCG_GROUNDED_BAND
    int ground_firms_ = 0;
    unsigned long long ground_units_ = 0;
#endif
    void (*step_observer_)(void*, EscalationStep, std::size_t) = nullptr;
    void* step_context_ = nullptr;
    bool keep_assembly_ = false;
    UpperCsc kept_;
    std::unique_ptr<Factor> factor_;

    friend struct BuildContext;
};

// ---------------------------------------------------------------------------------------
// Unit level (tests). The pieces of the build, reachable on their own.

// The assembly of the normalised triangle on the live levels (pattern and values passes after
// the probe), with no admission. live_of_reduced[i] is the live index of reduced level i or
// -1 on a null level; rho[j] = 1 / sqrt(D) of live level j.
struct Assembly {
    UpperCsc a;
    std::vector<int> live_of_reduced;
    std::vector<int> reduced_of_live;
    std::vector<double> rho;
    Sizes sizes;
    bool short_columns = false;  // assembled by blocks (reduced_schur_short.hpp)
};
// With `constants`, by the passes of the build on a team of `threads` workers, whatever their room; without, by the
// general passes in series.
Assembly assemble(const internal::Geometry& g, double delta, const Constants* constants = nullptr, int threads = 1,
                  const Hooks& hooks = Hooks());

// G2: the probe and the pattern passes of the build on a team of `threads` workers reporting to `hooks` (1: in
// series), each with its own room in bytes for the team's areas, with no admission; every output of the two passes
// (the probe's vectors whole, the sums of `sizes`, the pattern's column pointers, max_t and sort_units, and whether
// the triangle fits Eigen's int indices) and what each pass did with the team.
struct ProbePattern {
    std::vector<int> u_idx, u_cnt;
    std::vector<std::int64_t> u_ptr;
    std::vector<int> x_big, x_small, x_cnt;
    std::vector<std::int64_t> x_ptr;
    std::vector<std::int64_t> tr_ptr;
    std::vector<int> tr_seg;
    Sizes sizes;  // sum_d, sum_x and pairs
    std::vector<long long> p;
    bool fits = false;
    long long max_t = 0;
    std::uint64_t sort_units = 0;
    TeamReport probe, pattern;
    TransposeReport transpose;  // package E (E1): the probe's transpose
};
ProbePattern probe_and_pattern(const internal::Geometry& g, int threads, const Hooks& hooks, std::uint64_t probe_room,
                               std::uint64_t pattern_room);

#if defined(XHDFE_JOINT_TEAM_TEST_HOOKS)
// G2, tests only (defined by the build of tests/reduced_pcg_probe_pattern_team_unit.cpp, by no production build): the
// negative controls. On the team, the probe's ranges placed in the opposite order of the parts (the pointers as the
// serial loop's), the pattern's counts taken in the opposite order of the rows in the prefix, and (package E) the
// transpose's cursors given to its intervals in decreasing order.
namespace test_hooks {
struct JointTeam {
    bool reverse_blocks = false;
    bool reverse_prefix = false;
    // Package E (E1): the transpose's cursors given to the intervals in decreasing order (each level's segments then
    // come out of order wherever the level crosses intervals).
    bool reverse_transpose = false;
};
JointTeam& joint_team() noexcept;
}  // namespace test_hooks
#endif

// The ordering: Eigen's AMD on the nodes that are not dense, the dense ones last in
// increasing order. Returns live_of_new; `dense` receives how many were ordered last.
std::vector<int> order_with_dense_last(const UpperCsc& a, int* dense, long long* threshold);

// The exact column counts (with the diagonal) of the Cholesky factor of the matrix whose upper
// triangle is given in compressed columns (p, i of n columns), by Gilbert, Ng and Peyton.
std::vector<long long> column_counts(int n, const int* p, const int* i);

// Factor of the injected triangle `a` (already normalised and shifted), ordered by
// `live_of_new` (or by order_with_dense_last when it is null). Unit level only: a fit never
// reaches it. On success, `factor` is ready to apply; `why` names a refusal otherwise.
struct FactorResult {
    bool ok = false;
    EscalationStep step = EscalationStep::None;
    const char* why = "none";
    Sizes sizes;
};
FactorResult factor_matrix(const UpperCsc& a, const std::vector<int>* live_of_new, std::unique_ptr<Factor>& factor,
                           const Constants& constants = Constants(), int threads = 1, const Hooks& hooks = Hooks());

class Factor {
public:
    Factor();
    ~Factor();
    Factor(const Factor&) = delete;
    Factor& operator=(const Factor&) = delete;

    int live() const noexcept;
    // y = (A + delta I)^-1 b on the live coordinates, in live order, for one lane (tests).
    void solve_live(const double* b, double* y) const;
    // z = M^-1 r on the reduced coordinates (m x W interleaved), the lanes marked in `lanes`.
    void apply(const double* r, double* z, int W, const bool* lanes) noexcept;

    // Introspection (tests): the permutation, our column counts, Eigen's, the pivots, L.
    const std::vector<int>& live_of_new() const noexcept;
    const std::vector<int>& new_of_live() const noexcept;
    const std::vector<long long>& counts() const noexcept;       // ours, with the diagonal
    std::vector<long long> eigen_counts() const;                  // Eigen's L, strictly lower
    std::vector<double> pivots() const;
    // L in compressed columns, strictly lower (rows increasing), in the permuted order.
    void lower(std::vector<int>& p, std::vector<int>& i, std::vector<double>& x) const;
    // Tests only (step 3b, wrong factors that stay positive definite): multiplies the `count`
    // smallest pivots of D by `factor` (ties by position), so that the factor is no longer the
    // one of A + delta I; returns how many it changed.
    int scale_smallest_pivots(int count, double factor);

    struct Impl;  // defined in reduced_schur_escalation.cpp
    Impl& internals() noexcept { return *impl_; }

private:
    std::unique_ptr<Impl> impl_;
};

}  // namespace escalation
}  // namespace reduced_pcg
}  // namespace hdfe

#endif  // HDFE_REDUCED_SCHUR_ESCALATION_HPP
