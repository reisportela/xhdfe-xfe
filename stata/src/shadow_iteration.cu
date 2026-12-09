#include "shadow_iteration.hpp"

#include <algorithm>
#include <cstring>

namespace resident_test {
namespace {

constexpr int unit_rows = 4096;
constexpr int tile_rows = 64;
constexpr int lane_threads = 128;
constexpr int vector_threads = 256;

enum class Pass { Initial, Dot, Step, Replace };

#if defined(XHDFE_READY_MATCH_NATIVE_FP)
constexpr bool match_stata_w8 = true;
#else
constexpr bool match_stata_w8 = false;
#endif

#if defined(XHDFE_READY_MATCH_COMPILED_FOLD)
constexpr bool match_compiled_fold = true;
#else
constexpr bool match_compiled_fold = false;
#endif

struct Parameters {
    const double* g;
    const double* minv;
    const double* diag;
    double *x, *r, *p, *q, *partial;
    int rows;
    unsigned active;
    double scale[8];
};

// Same summands and serial order as lane_sums(): one partial per 4096
// coordinates, each in strictly increasing row order. A tile in shared
// memory lets the CTA produce independent summands with coalesced accesses;
// one thread per (sum, lane) performs the original left fold over the tiles.
template <int W, Pass P>
__global__ void lane_blocks(Parameters s) {
    constexpr int S = P == Pass::Initial ? 2 : P == Pass::Dot ? 1 : P == Pass::Step ? 3 : 5;
    constexpr bool native = match_stata_w8 && W == 8;
    constexpr bool have_products = native && (P == Pass::Dot || P == Pass::Replace);
    __shared__ double term[S][tile_rows * W];
    __shared__ double multiplier[have_products ? S : 1][have_products ? tile_rows * W : 1];
    const unsigned tid = threadIdx.x;
    const int unit0 = static_cast<int>(static_cast<long long>(blockIdx.x) * unit_rows);
    const int count = min(unit_rows, s.rows - unit0);
    double acc = 0.0;
    const unsigned sum = tid / W;
    const unsigned lane = tid % W;
    for (int tile = 0; tile < count; tile += tile_rows) {
        const int length = min(count - tile, tile_rows);
        for (unsigned a = tid; a < static_cast<unsigned>(length * W); a += lane_threads) {
            const int i = unit0 + tile + static_cast<int>(a / W);
            const unsigned w = a % W;
            const std::size_t e = static_cast<std::size_t>(i) * W + w;
            const bool live = s.active & (1U << w);
            if constexpr (P == Pass::Initial) {
                const double rv = live ? s.g[e] : 0.0;
                const double d = s.minv[i];
                s.r[e] = rv;
                s.p[e] = d * rv;
                term[0][a] = native ? d * (rv * rv) : d * rv * rv;
                term[1][a] = rv * rv;
            } else if constexpr (P == Pass::Dot) {
                if constexpr (native) {
                    term[0][a] = s.p[e];
                    multiplier[0][a] = s.q[e];
                } else {
                    term[0][a] = s.p[e] * s.q[e];
                }
            } else {
                double rv = 0.0, xv = 0.0;
                if constexpr (P == Pass::Step) {
                    if constexpr (native) {
                        xv = __fma_rn(s.scale[w], s.p[e], s.x[e]);
                        rv = __fma_rn(-s.scale[w], s.q[e], s.r[e]);
                    } else {
                        xv = s.x[e] + s.scale[w] * s.p[e];
                        rv = s.r[e] - s.scale[w] * s.q[e];
                    }
                    s.x[e] = xv;
                    s.r[e] = rv;
                } else if (live) {
                    rv = s.g[e] - s.q[e];
                    s.r[e] = rv;
                    xv = s.x[e];
                }
                term[1][a] = rv * rv;
                if constexpr (native && P == Pass::Replace) {
                    term[0][a] = rv * rv;
                    term[2][a] = xv * xv;
                    term[3][a] = xv;
                    term[4][a] = xv;
                    multiplier[0][a] = s.minv[i];
                    multiplier[2][a] = s.diag[i];
                    multiplier[3][a] = live ? s.g[e] : 0.0;
                    multiplier[4][a] = rv;
                } else {
                    term[0][a] = native ? s.minv[i] * (rv * rv) : s.minv[i] * rv * rv;
                    term[2][a] = native ? s.diag[i] * (xv * xv) : s.diag[i] * xv * xv;
                }
                if constexpr (!native && P == Pass::Replace) {
                    term[3][a] = live ? xv * s.g[e] : 0.0;
                    term[4][a] = live ? xv * rv : 0.0;
                }
            }
        }
        __syncthreads();
        if (sum < S && (P != Pass::Replace || (s.active & (1U << lane)))) {
            for (int j = 0; j < length; ++j) {
                const int index = j * W + lane;
                if constexpr (have_products) {
                    if (P == Pass::Dot || sum != 1) acc = __fma_rn(term[sum][index], multiplier[sum][index], acc);
                    else acc += term[sum][index];
                } else {
                    acc += term[sum][index];
                }
            }
        }
        __syncthreads();
    }
    if (sum < S) s.partial[static_cast<std::size_t>(blockIdx.x) * S * W + tid] = acc;
}

template <Pass P>
void launch(const Parameters& s, int lanes, int units, cudaStream_t stream) {
    switch (lanes) {
        case 1: lane_blocks<1, P><<<units, lane_threads, 0, stream>>>(s); break;
        case 2: lane_blocks<2, P><<<units, lane_threads, 0, stream>>>(s); break;
        case 4: lane_blocks<4, P><<<units, lane_threads, 0, stream>>>(s); break;
        case 8: lane_blocks<8, P><<<units, lane_threads, 0, stream>>>(s); break;
        default: throw std::logic_error("unsupported iteration stride");
    }
    check(cudaGetLastError(), "ordered lane kernels");
}

__global__ void next_direction(Parameters s, int lanes, std::size_t count) {
    const std::size_t e = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (e >= count) return;
    const int w = static_cast<int>(e % lanes);
    if (s.active & (1U << w)) {
        const double old = s.scale[w] * s.p[e];
        s.p[e] = match_stata_w8 && lanes == 8 ? __fma_rn(s.minv[e / lanes], s.r[e], old) : s.minv[e / lanes] * s.r[e] + old;
    } else {
        s.p[e] = 0.0;
    }
}

std::size_t workspace_count(int rows, int lanes, int units) {
    return (5 * static_cast<std::size_t>(lanes) + 2) * rows + 5 * static_cast<std::size_t>(lanes) * units;
}

std::size_t admitted_workspace(const hdfe::detail::reduced_cuda::Operator& op, int rows, int lanes, int units) {
    const auto& adm = op.admission();
    const auto count = workspace_count(rows, lanes, units);
    if (adm.budget && (adm.allocated_iteration > adm.budget ||
                       count > (adm.budget - adm.allocated_iteration) / sizeof(double)))
        throw std::bad_alloc();
    return count;
}

bool use_adjacent_pairs(int lanes, int nsum) noexcept {
    return match_compiled_fold && lanes == 8 && (nsum == 3 || nsum == 5);
}

void ordered_totals(double* totals, const double* blocks, int units, int lanes, int nsum) {
    const int slots = lanes * nsum;
    std::fill(totals, totals + slots, 0.0);
    int u = 0;
    if (use_adjacent_pairs(lanes, nsum)) {
        // The frozen GCC Stata binary reassociates its outer 3/5-sum folds
        // in adjacent pairs. The emitted main loop ends at
        // 2 + ((units - 3) & ~1), with one or two serial tail blocks.
        for (; u + 2 < units; u += 2) {
            const auto base = static_cast<std::size_t>(u) * slots;
            for (int i = 0; i < slots; ++i)
                totals[i] += blocks[base + i] + blocks[base + slots + i];
        }
    }
    for (; u < units; ++u)
        for (int i = 0; i < slots; ++i)
            totals[i] += blocks[static_cast<std::size_t>(u) * slots + i];
}

}  // namespace

Iteration::Iteration(hdfe::detail::reduced_cuda::Operator& op, int m, int lanes, const double* rhs,
                     const double* minv, const double* diag, Residence& trace)
    : op_(op), trace_(trace), stream_(op.test_stream()), rows_(m), lanes_(lanes),
      units_(static_cast<int>((static_cast<long long>(m) + unit_rows - 1) / unit_rows)),
      mw_(static_cast<std::size_t>(m) * lanes), memory_(admitted_workspace(op, m, lanes, units_)),
      x_(memory_.data()), r_(x_ + mw_), p_(r_ + mw_), q_(p_ + mw_), g_(q_ + mw_),
      minv_(g_ + mw_), diag_(minv_ + m), partial_(diag_ + m),
      partial_host_(5 * static_cast<std::size_t>(units_) * lanes),
      audit_rows_(trace.audit || trace.lockstep ? std::make_unique<PinnedRows>(4 * mw_) : nullptr), drain_{stream_} {
    const auto bytes_m = static_cast<std::size_t>(m) * sizeof(double);
    const auto bytes_mw = mw_ * sizeof(double);
    const auto start = trace_.timing ? Clock::now() : Clock::time_point{};
    check(cudaMemcpyAsync(g_, rhs, bytes_mw, cudaMemcpyHostToDevice, stream_), "upload Schur RHS");
    check(cudaMemcpyAsync(minv_, minv, bytes_m, cudaMemcpyHostToDevice, stream_), "upload inverse Schur diagonal");
    check(cudaMemcpyAsync(diag_, diag, bytes_m, cudaMemcpyHostToDevice, stream_), "upload Schur diagonal");
    check(cudaMemsetAsync(x_, 0, bytes_mw, stream_), "initialise x");
    check(cudaMemsetAsync(q_, 0, bytes_mw, stream_), "initialise q");
    if (trace_.timing) {
        check(cudaStreamSynchronize(stream_), "initial uploads");
        trace_.setup_ms += elapsed_ms(start);
    }
    trace_.seed_bytes += bytes_mw + 2 * bytes_m;
    trace_.extra_device_bytes = std::max(trace_.extra_device_bytes, workspace_count(m, lanes, units_) * sizeof(double));
}

void Iteration::fold(double* totals, int nsum) {
    const int slots = nsum * lanes_;
    const auto bytes = static_cast<std::size_t>(units_) * slots * sizeof(double);
    auto start = trace_.timing ? Clock::now() : Clock::time_point{};
    check(cudaMemcpyAsync(partial_host_.data(), partial_, bytes, cudaMemcpyDeviceToHost, stream_), "download lane partials");
    check(cudaStreamSynchronize(stream_), "lane partials ready");
    if (trace_.timing) {
        trace_.wait_partials_ms += elapsed_ms(start);
        start = Clock::now();
    }
    ordered_totals(totals, partial_host_.data(), units_, lanes_, nsum);
    if (trace_.timing) trace_.fold_ms += elapsed_ms(start);
    ++trace_.partial_downloads;
    trace_.partial_bytes += bytes;
}

void Iteration::initialise(unsigned live, double* totals) {
    launch<Pass::Initial>({g_, minv_, diag_, x_, r_, p_, q_, partial_, rows_, live, {}}, lanes_, units_, stream_);
    fold(totals, 2);
}

void Iteration::search(double* totals) {
    op_.test_apply_device(p_, q_);
    ++trace_.search_calls;
    launch<Pass::Dot>({g_, minv_, diag_, x_, r_, p_, q_, partial_, rows_, 0, {}}, lanes_, units_, stream_);
    fold(totals, 1);
}

void Iteration::step(const double* alpha, double* totals) {
    Parameters s{g_, minv_, diag_, x_, r_, p_, q_, partial_, rows_, 0, {}};
    std::copy(alpha, alpha + lanes_, s.scale);
    launch<Pass::Step>(s, lanes_, units_, stream_);
    fold(totals, 3);
}

void Iteration::replace(unsigned live, double* totals) {
    op_.test_apply_device(x_, q_);
    ++trace_.replacement_calls;
    launch<Pass::Replace>({g_, minv_, diag_, x_, r_, p_, q_, partial_, rows_, live, {}}, lanes_, units_, stream_);
    fold(totals, 5);
}

void Iteration::advance(unsigned live, const double* beta) {
    Parameters s{g_, minv_, diag_, x_, r_, p_, q_, partial_, rows_, live, {}};
    std::copy(beta, beta + lanes_, s.scale);
    const auto blocks = static_cast<unsigned>((mw_ + vector_threads - 1) / vector_threads);
    next_direction<<<blocks, vector_threads, 0, stream_>>>(s, lanes_, mw_);
    check(cudaGetLastError(), "next search direction");
}

void Iteration::copy_x(double* host_x, bool formed) {
    const auto bytes = mw_ * sizeof(double);
    const auto start = trace_.timing ? Clock::now() : Clock::time_point{};
    check(cudaMemcpyAsync(host_x, x_, bytes, cudaMemcpyDeviceToHost, stream_), "download iterate x");
    check(cudaStreamSynchronize(stream_), "iterate x ready");
    if (formed) {
        ++trace_.formed_downloads;
        trace_.formed_bytes += bytes;
        if (trace_.timing) trace_.formed_ms += elapsed_ms(start);
    } else {
        trace_.final_bytes += bytes;
        if (trace_.timing) trace_.final_ms += elapsed_ms(start);
    }
}

void Iteration::observe(Stage stage, int k, unsigned live, const double* totals, int nsum) {
    if (!trace_.audit) return;
    check(cudaMemcpyAsync(audit_rows_->data(), x_, 4 * mw_ * sizeof(double), cudaMemcpyDeviceToHost, stream_), "audit shadow vectors");
    check(cudaStreamSynchronize(stream_), "shadow vectors ready for audit");
    trace_.audit->record(stage, k, live, audit_rows_->data(), 4 * mw_, totals, nsum * lanes_);
}

void Iteration::compare(Stage stage, int k, const double* host, const double* expect, const double* observed, int nsum,
                        const double* host_partials) {
    const auto fail = [&](const std::string& part, int column) {
        throw Mismatch("stage=" + std::to_string(static_cast<int>(stage)) + " iteration=" + std::to_string(k) +
                       " part=" + part + " lane=" + std::to_string(column));
    };
    const auto bytes = 4 * mw_ * sizeof(double);
    check(cudaMemcpyAsync(audit_rows_->data(), x_, bytes, cudaMemcpyDeviceToHost, stream_), "read lockstep vectors");
    check(cudaStreamSynchronize(stream_), "lockstep vectors ready");
    if (std::memcmp(audit_rows_->data(), host, bytes)) {
        constexpr const char* vect[] = {"x", "r", "p", "q"};
        for (std::size_t i = 0; i < 4 * mw_; ++i)
            if (std::memcmp(audit_rows_->data() + i, host + i, sizeof(double)))
                fail(vect[i / mw_], static_cast<int>(i % lanes_));
    }
    double compiled[5 * 8];
    if (nsum) {
        const std::size_t count = static_cast<std::size_t>(units_) * nsum * lanes_;
        const auto* actual = partial_host_.data();
        if (std::memcmp(host_partials, actual, count * sizeof(double))) {
            for (std::size_t i = 0; i < count; ++i)
                if (std::memcmp(host_partials + i, actual + i, sizeof(double)))
                    fail("individual_partial", static_cast<int>(i % lanes_));
        }
        trace_.compared_partials += count;
        if (use_adjacent_pairs(lanes_, nsum)) {
            ordered_totals(compiled, host_partials, units_, lanes_, nsum);
            expect = compiled;
        }
    }
    for (int i = 0; i < nsum * lanes_; ++i)
        if (std::memcmp(expect + i, observed + i, sizeof(double)))
            fail("ordered_total_" + std::to_string(i / lanes_), i % lanes_);
    ++trace_.compared_stages;
    trace_.audit_bytes += bytes;
}

}  // namespace resident_test
