#pragma once
#include "fe_absorption.hpp"
#include <chrono>
#include <map>
#include <string>

namespace hdfe::rcpu {
using Clock = std::chrono::steady_clock;
inline double elapsed(Clock::time_point t) {
    return std::chrono::duration<double>(Clock::now()-t).count();
}
using Codes = std::vector<Eigen::VectorXi>;
inline std::size_t bytes(const Codes& a) {
    std::size_t n = 0;
    for (auto& v : a) n += v.size()*sizeof(int);
    return n;
}
struct Geometry {
    std::vector<int> effects, selection, kept, levels;
    int first = 0, count = 0;
    bool drop = true;
    Codes raw, filtered;
    std::size_t payload() const {
        return bytes(raw)+bytes(filtered)+sizeof(int)*(selection.size()+kept.size()+levels.size()+effects.size());
    }
};
struct Projection {
    std::map<std::string,std::string> key;
    // The full model remains part of an exact hit. In subset mode, only
    // these inputs may vary under the same absorption contract.
    std::map<std::string,std::string> model;
    // Typed snapshot indices. The first column is a transport slot during
    // preparation. Its role as an outcome is decided only by a later fit.
    std::vector<int> rhs;
    bool subsets = false;
    bool prepared = false;
    detail::AbsorptionResult value;
    AbsorptionMethod method = AbsorptionMethod::Auto;
    bool refined = false;
    int team = 0;
    std::size_t columns() const { return value.X_tilde.cols()+1; }
    std::size_t payload() const {
        return (value.y_tilde.size()+value.X_tilde.size())*sizeof(double)
             + (value.fe_levels.size()+value.sweep_order_used.size()+rhs.size())*sizeof(int)
             + value.raw_original_norm_sq.size()*sizeof(long double);
    }

    // A different model must map injectively into one certified solve.
    // The snapshot and the ordered, marked and filtered FE geometry are shared.
    bool covers(const Projection& request, std::vector<int>& positions) const {
        if (!subsets || !request.subsets || request.rhs.size()>rhs.size()) return false;
        std::map<int,int> available;
        for (int j=0;j<static_cast<int>(rhs.size());++j)
            if (!available.emplace(rhs[j],j).second) return false;
        for (int id:request.rhs) {
            const auto it=available.find(id);
            if (it==available.end()) return false;
            positions.push_back(it->second);
            available.erase(it);
        }
        return true;
    }
};
// The prepared block is immutable. Lend its two contiguous buffers to a
// fit in the same order, restoring them on every exit, including a retry.
// The fit gets its own copy of the small diagnostic fields.
struct ProjectionLoan {
    detail::AbsorptionResult& stored;
    detail::AbsorptionResult& work;
    ProjectionLoan(detail::AbsorptionResult& source, detail::AbsorptionResult& destination)
        : stored(source), work(destination) {
        detail::AbsorptionResult metadata;
        exchange();
        try {
            metadata = stored;
        } catch (...) {
            exchange();
            throw;
        }
        exchange();
        work = std::move(metadata);
        exchange();
    }
    ProjectionLoan(const ProjectionLoan&) = delete;
    ProjectionLoan& operator=(const ProjectionLoan&) = delete;
    ~ProjectionLoan() { exchange(); }
private:
    void exchange() noexcept {
        std::swap(stored.y_tilde, work.y_tilde);
        std::swap(stored.X_tilde, work.X_tilde);
    }
};
struct RetryFit {};
struct Fit {
    const void* owner = nullptr;
    std::shared_ptr<Geometry> geometry;
    std::shared_ptr<Projection> projection;
    std::shared_ptr<Projection> replacement;
    std::vector<int> positions;
    std::vector<const double*> columns;
    bool structure_hit = false, projection_hit = false;
    bool preparing = false, borrowed = false;
    const char* reason = "columns";
    int readers = 0, workers = 0;
    int project_threads = 0, project_workers = 0, project_method = 0;
    std::size_t checked = 0, copied = 0;
    double verify = 0, materialise = 0, prepare = 0, absorb = 0, inference = 0, publish = 0;
    Clock::time_point begin;

    // Discard a provisional hit without changing the published entry.
    void miss(const char* why) {
        projection_hit = false;
        borrowed = false;
        reason = why;
        positions.clear();
        projection = std::move(replacement);
    }
};
// Only the top-level Stata call owns a fit. Nested core calls cannot see
// another estimator's entry. No worker keeps pointers past the call.
inline thread_local Fit* current = nullptr;
struct Scope {
    Fit* previous;
    explicit Scope(Fit* f) : previous(current) { current = f; }
    ~Scope() { current = previous; }
};
}  // namespace hdfe::rcpu
