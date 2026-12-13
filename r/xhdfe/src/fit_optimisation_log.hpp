#pragma once

#include <array>
#include <cstddef>
#include <cstdlib>
#include <map>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

#include "hdfe/audit_environment.hpp"

namespace hdfe::detail::optimisation {

// The Stata adapter owns this record. The current record is borrowed only on
// its calling thread. Dispatch sites are outside solver loops and work teams.
// Native callers without a Stata record retain their existing options and ABI.
#define XHDFE_OPTIMISATION_ROWS(X) \
    X(Method, absorption_method) X(Auto, auto_method) X(Retry, auto_retry) \
    X(EarlyRouting, early_routing) X(Preconditioner, preconditioner) \
    X(Acceleration, acceleration) X(Symmetric, symmetric_sweep) X(Jacobi, jacobi_relaxation) \
    X(Reduced, reduced_pcg) X(CudaReduced, reduced_pcg_cuda) X(Fine, reduced_pcg_fine) \
    X(Joint, reduced_pcg_joint) X(Split, reduced_pcg_split) X(Device, reduced_pcg_device) \
    X(ChatStop, reduced_pcg_chat_stop) X(CudaReplace, reduced_pcg_cuda_residual) \
    X(Tiled, tiled_normal) X(Slope, slope_solver) X(Scores, slope_scores) \
    X(Csr, slope_csr_owner) X(SlopeCg, slope_cg_accept) X(SlopeFuse, slope_fuse) \
    X(Backend, gpu_backend) X(WeightedCpu, weighted_cpu_route) X(CudaTail, cuda_tail) \
    X(CudaTree, cuda_exact_tree) X(CudaWeighted, cuda_weighted_completion) \
    X(Threads, threads) X(AutoTeam, auto_team) X(FusedRead, fused_read) \
    X(Read, parallel_read) X(Pretouch, read_pretouch) X(WideRead, wide_id_read) \
    X(Huge, huge_pages) X(Cache, absorption_cache) X(FeCache, fe_structure_cache) \
    X(Mobility, mobility_profile) X(Recovery, fe_recovery) \
    X(SavefeProjection, savefe_projection) X(Residuals, stored_residuals) \
    X(GroupDirect, group_individual_direct) X(GroupCudaRef, group_cuda_reference) \
    X(Packed, packed_layout) X(Cluster, cluster_fusion) X(Multiway, cluster_shared_passes) \
    X(Stats, fit_stats_chunked) X(Collinearity, collinearity_fixed) X(Dof, dof_observed_prefix) \
    X(InputCopy, absorption_input_copy) X(SparseRank, sparse_rank) \
    X(ExactCpu, exact_cpu_projection) X(WeightedCells, weighted_cell_projection) \
    X(MlsmrBatch, mlsmr_rhs) X(N1, precision_continuation) X(CgRestart, cg_restart) \
    X(JointProbe, joint_probe_team) X(JointPattern, joint_pattern_team) X(JointValues, joint_values_team) \
    X(SlopeIndex, slope_team_indexers) X(MultiwayInputCopy, multiway_input_copies) \
    X(MultiwayScoreCopy, multiway_score_copies) X(TlsBlocks, tls_column_blocks) \
    X(MlsmrDomains, mlsmr_domains) X(MlsmrBlock, mlsmr_block_elimination) \
    X(MlsmrCsr, mlsmr_csr_domains) X(MlsmrSchur, mlsmr_parallel_schur) \
    X(MlsmrArena, mlsmr_ac_arena) X(MlsmrBucket, mlsmr_ac_buckets) \
    X(MlsmrDedup, mlsmr_ac_dedup) X(MlsmrProducts, mlsmr_factor_products) \
    X(MlsmrApply, mlsmr_parallel_apply) X(MlsmrDisjoint, mlsmr_disjoint_apply) \
    X(PackedFused, packed_fused) X(PackedPolish, packed_polish) X(CgHandoff, cg_handoff) \
    X(CudaAdaptiveCg, cuda_adaptive_cg) X(GroupFuse, group_fused_operator) \
    X(AutoShape, auto_two_fe_shape) X(AutoFullProbe, auto_mlsmr_full_probe) \
    X(MlsmrSkip, mlsmr_skip_pairs) X(CudaAccuracy, cuda_accuracy_retry) \
    X(CudaForwardProbe, cuda_forward_probe) X(Companion, reduced_pcg_companion) \
    X(KrylovGate, krylov_probe) X(MlsmrGate, mlsmr_difficulty_gate) \
    X(JointCuda, reduced_pcg_joint_cuda)

enum class Feature : unsigned char {
#define X(id, name) id,
    XHDFE_OPTIMISATION_ROWS(X)
#undef X
    Count
};

inline constexpr const char* names[] = {
#define X(id, name) #name,
    XHDFE_OPTIMISATION_ROWS(X)
#undef X
};
#undef XHDFE_OPTIMISATION_ROWS

enum Source : unsigned char { Builtin = 0, Option = 1, Global = 2, Environment = 3, Automatic = 4 };
enum Reason : unsigned char {
    None = 0, NotEvaluated = 1, Off = 2, Ineligible = 3, NotTriggered = 4,
    Declined = 5, CacheProvenance = 6, Unavailable = 7, Unverified = 8, Inert = 9
};
enum Alternative : unsigned char {
    NoAlternative = 0, Baseline = 1, Conventional = 2, Cpu = 3, Cuda = 4,
    Coarse = 5, FullOperator = 6, HostController = 7, Map = 8, Mlsmr = 9,
    Refit = 10, Cache = 11, Serial = 12
};

// Requests and effective values can be booleans, enum values, or quantities.
// Defined separately from those values, the eligibility and usage bits can be
// unknown (-1). Both eligible and ineligible phases give eligibility 2.
struct Row {
    std::optional<double> request;
    std::optional<double> effective;
    Source source = Builtin;
    int eligible = -1;
    int attempts = 0;
    int rejected = 0;
    int accepted = 0;
    int used = 0;
    Reason reason = NotEvaluated;
    Alternative fallback = NoAlternative;
    const char* detail = "not_evaluated";

    void configure(double value, Source origin) noexcept {
        request = value;
        source = origin;
    }
    void gate(bool ok, const char* why = "scope") noexcept {
        const int status = ok ? 1 : 0;
        if (eligible < 0) eligible = status;
        else if (eligible != status) eligible = 2;
        if (attempts == 0 && !used) {
            state(ok ? NotTriggered : Ineligible, ok ? "not_triggered" : why);
        }
    }
    void state(Reason code, const char* why, Alternative replacement = NoAlternative) noexcept {
        reason = code;
        detail = why;
        fallback = replacement;
    }
    void start() noexcept {
        gate(true);
        ++attempts;
    }
    void accept(double value = 1.0) noexcept {
        ++accepted;
        used = 1;
        effective = value;
        if (rejected == 0) state(None, "none");
    }
    void reject(const char* why, Alternative replacement = NoAlternative) noexcept {
        ++rejected;
        state(Declined, why, replacement);
    }
};

struct FitLog {
    static constexpr auto size = static_cast<std::size_t>(Feature::Count);
    std::array<Row, size> rows{};
    struct Tuning {
        double value;
        Source source;
    };
    std::map<std::string_view, Tuning> tunings;
    std::map<const RuntimeSetting*, const char*> setting_outcomes;
    std::vector<std::pair<int, int>> mlsmr_skipped_pairs;
    bool tuning_failed = false;
    Row& operator[](Feature feature) noexcept { return rows[static_cast<std::size_t>(feature)]; }
    const Row& operator[](Feature feature) const noexcept { return rows[static_cast<std::size_t>(feature)]; }
};

inline thread_local FitLog* current = nullptr;

class Scope {
public:
    explicit Scope(FitLog* next) noexcept : previous_(current) { current = next; }
    ~Scope() { current = previous_; }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;

private:
    FitLog* previous_;
};

// Keep the evidence of attempts when abandoning a phase and restore the
// contributions of earlier accepted phases. No record is stored in a cache.
class Contributions {
public:
    Contributions() noexcept : log_(current) {
        if (log_) {
            for (std::size_t i = 0; i < FitLog::size; ++i) {
                const Row& row = log_->rows[i];
                previous_[i] = {row.effective.value_or(0.0), row.used, row.accepted, row.effective.has_value()};
            }
        }
    }
    void discard(const char* reason) const noexcept {
        if (!log_) return;
        for (std::size_t i = 0; i < FitLog::size; ++i) {
            Row& row = log_->rows[i];
            const auto& prior = previous_[i];
            if (row.accepted > prior.accepted) row.reject(reason, Refit);
            row.used = prior.used;
            if (prior.has_effective) row.effective = prior.effective;
            else row.effective.reset();
            row.accepted = prior.accepted;
        }
    }

private:
    struct Contribution {
        double effective;
        int used;
        int accepted;
        bool has_effective;
    };
    FitLog* log_;
    std::array<Contribution, FitLog::size> previous_;
};

struct Switch {
    bool value;
    Source source;
    constexpr operator bool() const noexcept { return value; }
};

inline void observe_setting(const RuntimeSetting* setting) noexcept {
    if (!current) return;
    try {
        current->setting_outcomes.try_emplace(setting, "consulted");
    } catch (...) {
        current->tuning_failed = true;
    }
}

inline Source setting_source(std::string_view name, Source fallback) noexcept {
    if (const auto* controls = active_runtime_controls()) {
        if (const auto* setting = controls->find(name)) {
            observe_setting(setting);
            if (setting->origin == RuntimeOrigin::StataGlobal) return Global;
            if (setting->origin == RuntimeOrigin::Environment) return Environment;
            return Option;
        }
    }
    return fallback;
}

inline void setting_used(std::string_view name) noexcept {
    if (!current) return;
    if (const auto* controls = active_runtime_controls()) {
        if (const auto* setting = controls->find(name)) {
            try {
                current->setting_outcomes.insert_or_assign(setting, "used");
            } catch (...) {
                current->tuning_failed = true;
            }
        }
    }
}

// Used in existing process-cached readers. The caller chooses which spellings
// are recognised, preserving that reader's policy and lifetime.
inline Switch exact_switch(const char* name, bool builtin, bool recognise_on = true,
                           bool recognise_off = true) noexcept {
    const char* raw = runtime_value(name);
    if (raw != nullptr) {
        const std::string_view value(raw);
        if (recognise_on && value == "1") return {true, setting_source(name, Environment)};
        if (recognise_off && value == "0") return {false, setting_source(name, Environment)};
    }
    return {builtin, Builtin};
}

inline Switch leading_zero_switch(const char* name) noexcept {
    const char* raw = runtime_value(name);
    if (raw != nullptr && raw[0] == '0') return {false, setting_source(name, Environment)};
    return {true, raw != nullptr && *raw ? setting_source(name, Environment) : Builtin};
}

inline void configure(Feature feature, double value, Source source) noexcept {
    if (current) (*current)[feature].configure(value, source);
}

inline void configure(Feature feature, Switch request) noexcept {
    configure(feature, request.value, request.source);
}

inline void inherited(Feature feature, Switch request) noexcept {
    if (current) {
        Row& row = (*current)[feature];
        if (!row.request) row.configure(request.value, request.source);
    }
}

inline double tuning(std::string_view name, double value, Source source) noexcept {
    if (!current) return value;
    try {
        current->tunings.insert_or_assign(name, FitLog::Tuning{value, source});
    } catch (...) {
        current->tuning_failed = true;
    }
    return value;
}

template <typename Number>
inline Number env_tuning(std::string_view name, Number value, Source source) noexcept {
    if (current && name.substr(0, 6) == "XHDFE_") {
        const auto key = name.substr(6);
        if (key.find("TRACE") == std::string_view::npos &&
            key.find("DIAG") == std::string_view::npos &&
            key.find("TEST_") == std::string_view::npos &&
            key != "MLSMR_LOCKSTEP_CHECK" && key != "MLSMR_LOCKSTEP_SCAN") {
            tuning(key, value, setting_source(name, source));
        }
    }
    return value;
}

inline void state(Feature feature, Reason code, const char* reason,
                  Alternative fallback = NoAlternative) noexcept {
    if (current) (*current)[feature].state(code, reason, fallback);
}

inline void gate(Feature feature, bool eligible, const char* why = "scope") noexcept {
    if (current) (*current)[feature].gate(eligible, why);
}

inline void start(Feature feature) noexcept {
    if (current) (*current)[feature].start();
}

inline void accept(Feature feature, double value = 1.0) noexcept {
    if (current) (*current)[feature].accept(value);
}

inline void reject(Feature feature, const char* reason,
                   Alternative fallback = NoAlternative) noexcept {
    if (current) (*current)[feature].reject(reason, fallback);
}

inline void off(Feature feature) noexcept {
    state(feature, Off, "off", Baseline);
}

inline void skip_mlsmr_pair(int first, int second) noexcept {
    if (!current) return;
    try {
        current->mlsmr_skipped_pairs.emplace_back(first, second);
    } catch (...) {
        current->tuning_failed = true;
    }
}

inline void cache_provenance(Feature feature) noexcept {
    if (!current) return;
    Row& row = (*current)[feature];
    if (row.attempts == 0 && row.eligible < 0 && row.request != 0.0) {
        row.used = -1;
        row.state(CacheProvenance, "cache_provenance", Cache);
    }
}

}  // namespace hdfe::detail::optimisation
