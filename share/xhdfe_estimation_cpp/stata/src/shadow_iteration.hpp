#ifndef READY_RESIDENT_SHADOW_ITERATION_HPP
#define READY_RESIDENT_SHADOW_ITERATION_HPP

#include "cuda_support.hpp"
#include "reduced_schur_pcg_cuda.hpp"

#include <memory>

namespace resident_test {

enum class Stage { Initial, Search, Step, Replace, Advance, Complete };

struct Auditor {
    virtual ~Auditor() = default;
    virtual void record(Stage stage, int k, unsigned mask, const double* vectors, std::size_t size,
                        const double* sums, int nsum) = 0;
};

struct Residence {
    Auditor* audit = nullptr;
    bool timing = false;
    bool lockstep = false;
    int search_calls = 0, replacement_calls = 0, partial_downloads = 0, formed_downloads = 0;
    std::size_t seed_bytes = 0, partial_bytes = 0, formed_bytes = 0, final_bytes = 0, extra_device_bytes = 0;
    std::size_t compared_stages = 0, compared_partials = 0, audit_bytes = 0;
    double setup_ms = 0, wait_partials_ms = 0, fold_ms = 0, formed_ms = 0, final_ms = 0;
};

struct Mismatch : std::runtime_error { using std::runtime_error::runtime_error; };

class Iteration {
public:
    Iteration(hdfe::detail::reduced_cuda::Operator& op, int m, int lanes, const double* rhs,
              const double* minv, const double* diag, Residence& trace);
    Iteration(const Iteration&) = delete;
    Iteration& operator=(const Iteration&) = delete;

    void initialise(unsigned live, double* totals);
    void search(double* totals);
    void step(const double* alpha, double* totals);
    void replace(unsigned live, double* totals);
    void advance(unsigned live, const double* beta);
    void copy_x(double* host_x, bool formed);
    void observe(Stage stage, int k, unsigned live, const double* totals, int nsum);
    void compare(Stage stage, int k, const double* host, const double* expect, const double* observed, int nsum,
                 const double* host_partials);
    // Borrowed until this iteration arena is destroyed. Consumers run on
    // stream(), after the final advance/fold and before fallback can begin.
    const double* terminal_x() const noexcept { return x_; }
    cudaStream_t stream() const noexcept { return stream_; }

private:
    void fold(double* totals, int nsum);

    hdfe::detail::reduced_cuda::Operator& op_;
    Residence& trace_;
    cudaStream_t stream_;
    int rows_, lanes_, units_;
    std::size_t mw_;
    DeviceBuffer<double> memory_;
    double *x_, *r_, *p_, *q_, *g_, *minv_, *diag_, *partial_;
    PinnedRows partial_host_;
    std::unique_ptr<PinnedRows> audit_rows_;
    DrainStream drain_;
};

template <int W, class Lane>
unsigned mask_of(const Lane (&lane)[W]) {
    unsigned mask = 0;
    for (int w = 0; w < W; ++w)
        if (lane[w].active) mask |= 1U << w;
    return mask;
}

template <int W>
unsigned mask_of(const bool (&lane)[W]) {
    unsigned mask = 0;
    for (int w = 0; w < W; ++w)
        if (lane[w]) mask |= 1U << w;
    return mask;
}

}  // namespace resident_test

#endif
