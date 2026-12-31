#pragma once

#include <Eigen/Core>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <utility>
#include <vector>

// The Linux Stata reader lends only a cluster column. Keep the Windows
// precode and residual protocols under XHDFE_TIER_BUFFERS alone.
#if defined(XHDFE_STATA_BUILD_CPU) && !defined(XHDFE_TIER_BUFFERS) && \
    defined(__linux__) && defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__) && \
    !defined(__INTEL_COMPILER) && !defined(__INTEL_LLVM_COMPILER) && !defined(__NVCOMPILER) && \
    !defined(__PGI) && !defined(__CUDACC__) && defined(HDFE_USE_OPENMP) && defined(_OPENMP) && \
    __GNUC__ == 11 && __GNUC_MINOR__ == 5 && __GNUC_PATCHLEVEL__ == 0 && defined(__FMA__) && \
    defined(__OPTIMIZE__) && defined(NDEBUG) && __FINITE_MATH_ONLY__ == 0 && !defined(XHDFE_FP_CONTRACT_OFF)
#include <omp.h>
#define HDFE_STATA_CLUSTER_VIEW 1
#endif

#if defined(XHDFE_TIER_BUFFERS) || defined(HDFE_STATA_CLUSTER_VIEW)
#define HDFE_FIT_CLUSTER_VIEW 1
#endif

namespace hdfe::detail {

inline constexpr char kClusterView[] = "XHDFE_CLUSTER_VIEW";

struct BufferInput {
    const void* owner = nullptr;
    const Eigen::VectorXi* cluster = nullptr;
    std::size_t d = static_cast<std::size_t>(-1);
    const int* data = nullptr;
    Eigen::Index n = 0;
    bool audit = false;

    bool matches(const void* estimator, const std::vector<Eigen::VectorXi>& fes, Eigen::Index rows) const noexcept {
        return owner && owner == estimator && d < fes.size() && cluster == &fes[d] &&
               data && cluster->data() == data && n == rows && cluster->size() == rows;
    }
};

inline thread_local const BufferInput* buffer_input = nullptr;

class ScopedBufferInput {
public:
    explicit ScopedBufferInput(const BufferInput* input) noexcept : previous_(std::exchange(buffer_input, input)) {}
    ~ScopedBufferInput() { buffer_input = previous_; }
    ScopedBufferInput(const ScopedBufferInput&) = delete;
    ScopedBufferInput& operator=(const ScopedBufferInput&) = delete;
private:
    const BufferInput* previous_;
};

// Nonowning in both ordinary representations. An explicit recourse creates
// a real vector only if this fit needs a consumer of the owning container.
class FitClusterView {
public:
    FitClusterView(const std::vector<Eigen::VectorXi>* owned, const Eigen::VectorXi* single = nullptr,
                   bool log = false) noexcept : owned_(owned), single_(single), log_(log) {}
    FitClusterView(const FitClusterView&) = delete;
    FitClusterView& operator=(const FitClusterView&) = delete;

    std::size_t size() const noexcept { return owned_ ? owned_->size() : single_ ? 1 : 0; }
    bool empty() const noexcept { return size() == 0; }
    const Eigen::VectorXi* begin() const noexcept { return owned_ ? owned_->data() : single_; }
    const Eigen::VectorXi* end() const noexcept { return empty() ? begin() : begin() + size(); }
    const Eigen::VectorXi& operator[](std::size_t i) const noexcept { return begin()[i]; }
    const Eigen::VectorXi& front() const noexcept { return (*this)[0]; }
    const Eigen::VectorXi* borrowed() const noexcept { return single_; }
    const std::vector<Eigen::VectorXi>* owned() const noexcept { return owned_; }

#ifdef HDFE_STATA_CLUSTER_VIEW
    void set_copy_threads(int threads) const noexcept { copy_threads_ = threads; }
#endif

    const std::vector<Eigen::VectorXi>* materialize(const char* reason) const {
        if (single_) {
#ifdef HDFE_STATA_CLUSTER_VIEW
            // Use the full resolved team, including after a filter or a
            // restart. A smaller team could change the next workers' FP state.
            if (copy_threads_ > 1 && !omp_in_parallel()) {
                const Eigen::Index n = single_->size();
                fallback_.emplace_back(n);
                const int* src = single_->data();
                int* dst = fallback_.front().data();
#pragma omp parallel for schedule(static) num_threads(copy_threads_)
                for (Eigen::Index i = 0; i < n; ++i) dst[i] = src[i];
            } else
#endif
            {
                fallback_.emplace_back(*single_);
            }
            if (log_) std::cerr << "cpu_profile label=cluster_view_recourse reason=" << reason
                                << " rows=" << single_->size() << '\n';
            owned_ = &fallback_;
            single_ = nullptr;
        }
        return owned_;
    }

private:
    mutable const std::vector<Eigen::VectorXi>* owned_ = nullptr;
    mutable const Eigen::VectorXi* single_ = nullptr;
    mutable std::vector<Eigen::VectorXi> fallback_;
#ifdef HDFE_STATA_CLUSTER_VIEW
    mutable int copy_threads_ = 1;
#endif
    bool log_ = false;
};

inline std::uint64_t residual_digest(const Eigen::VectorXd& data) noexcept {
    std::uint64_t digest = UINT64_C(14695981039346656037);
    for (Eigen::Index i = 0; i < data.size(); ++i) {
        std::uint64_t word;
        std::memcpy(&word, data.data() + i, sizeof(word));
        digest = (digest ^ word) * UINT64_C(1099511628211);
    }
    return digest;
}

}  // namespace hdfe::detail
