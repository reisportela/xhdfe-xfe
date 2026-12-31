#pragma once

#if defined(XHDFE_STATA_BUILD_CPU) && defined(HDFE_USE_OPENMP)
#define HDFE_STATA_RETAINED_FE 1

#include "fit_optimisation_log.hpp"
#include <Eigen/Core>
#include <cstddef>
#include <exception>
#include <memory>
#include <utility>
#include <vector>

namespace hdfe::detail::retained_fe {

inline constexpr char key[] = "XHDFE_RETAINED_FE_CODES";
using Columns = std::vector<Eigen::VectorXi>;

struct Dimension {
    std::size_t index = 0;
    const Eigen::VectorXi* column = nullptr;
    const int* raw = nullptr;
    int n = 0, shift = 0, groups = 0, levels = 0, minimum = 0, maximum = 0;
    // Only for gaps. Initially the final counts, then the ranks in the
    // same storage, both indexed relative to the original scan minimum.
    std::unique_ptr<int[]> table;

    bool matches(const Columns& fes, std::size_t d, int rows) const noexcept {
        const long long range = 1LL + maximum - minimum;
        return index == d && d < fes.size() && column == &fes[d] && raw && raw == fes[d].data() &&
            n == rows && n == fes[d].size() && n > 0 && shift >= 0 && minimum >= shift &&
            maximum >= minimum && maximum - shift < groups && levels > 0 && levels <= range &&
            range <= 2LL * n && bool(table) == (range != levels);
    }
};

struct Packet {
    const optimisation::FitLog* fit = optimisation::current;
    const Columns* owner = nullptr;
    int n = 0;
    bool requested = false, verify = false, profile = false, bound = false;
    std::vector<Dimension> fields;

    // Only after the last move into fes_work. These columns remain const
    // throughout the attempt, also when the first one doubles as a cluster.
    bool bind(const Columns& source, const Columns& stable, int rows) noexcept {
        if (bound || fit != optimisation::current || owner != &source || n <= 0 || n != rows ||
            fields.size() != stable.size() || fields.size() != source.size() || fields.size() < 2 ||
            ((source.front().size() == n) != (&source == &stable))) return false;
        for (std::size_t d = 0; d < fields.size(); ++d) {
            auto& field = fields[d];
            if (!field.levels) continue;
            if (stable[d].size() != n || field.index != d) return false;
            field.column = &stable[d];
            field.raw = stable[d].data();
            field.n = n;
        }
        owner = &stable;
        bound = true;
        return true;
    }
};
using Offer = std::unique_ptr<Packet>;

struct VerificationFailure final : std::exception {
    const char* what() const noexcept override { return "Retained FE codes differ from compact_codes"; }
};

// Scope of one CPU tier call. Only a diagnostic counter and a sticky
// verification failure can outlive the first attempt, never its tables.
// In particular no saved copy of the tier outcome can restore an offer.
struct Delivery {
    inline static thread_local Delivery* active = nullptr;
    Offer pending;
    const Columns* owner;
    const void* options;
    const optimisation::FitLog* fit;
    int rows, attempts = 0;
    bool profile, failed = false;

    Delivery(Offer& source, const void* request) noexcept
        : pending(std::move(source)), owner(pending ? pending->owner : nullptr),
          options(request), fit(pending ? pending->fit : nullptr),
          rows(pending ? pending->n : 0), profile(pending && pending->profile) {
        // A nested call cannot borrow or reinstate its caller's offer.
        if (auto* older = std::exchange(active, pending ? this : nullptr)) older->pending.reset();
    }
    ~Delivery() { if (active == this) active = nullptr; }
    Delivery(const Delivery&) = delete;
    Delivery& operator=(const Delivery&) = delete;
};

}  // namespace hdfe::detail::retained_fe
#endif
