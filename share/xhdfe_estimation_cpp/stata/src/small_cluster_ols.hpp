#pragma once

#include <algorithm>
#include <emmintrin.h>
#include <new>
#include <vector>

#include "hdfe/deterministic_parallel.hpp"
#include "hdfe/x87_precision.hpp"

namespace hdfe::detail {

struct SmallClusterFp {
    unsigned short x87 = 0;
    unsigned mxcsr = 0;
    bool eligible() const noexcept {
        const unsigned short precision = x87 & 0x0300u;
        return mxcsr == 0x1f80u && (x87 & 0x0c3fu) == 0x003fu &&
            (precision == 0x0200u || precision == 0x0300u);
    }
    bool operator==(const SmallClusterFp& other) const noexcept {
        return x87 == other.x87 && mxcsr == other.mxcsr;
    }
};

inline SmallClusterFp small_cluster_fp() noexcept {
    return {x87::control_word(), _mm_getcsr() & ~0x3fu};
}

// Published only after every chunk has verified the same ordered cluster as
// the first effect. The prefix counts actual runs, including gaps in raw IDs.
struct SmallClusterPlan {
    const int* ids = nullptr;
    const int* first_effect = nullptr;
    const double* design = nullptr;
    const double* response = nullptr;
    int rows = 0, threads = 0, chunks = 0, groups = 0;
    SmallClusterFp caller;
    std::vector<int> first_run;
    std::vector<SmallClusterFp> fp;
    bool moments_ready = false, ready = false;

    bool prepare(const int* cluster, const int* effect, int n, int team, int parts) {
        caller = small_cluster_fp();
        if (!cluster || !effect || n <= 1 || team <= 1 || team > parts || !caller.eligible() ||
            cluster[0] != effect[0] || cluster[n - 1] != effect[n - 1] || cluster[0] < 0) return false;
        const long long range = static_cast<long long>(cluster[n - 1]) - cluster[0] + 1;
        if (range <= 0 || range > 50000000LL || range > 2LL * n) return false;
        try {
            first_run.assign(static_cast<std::size_t>(parts) + 1, 0);
            fp.resize(team);
        } catch (const std::bad_alloc&) {
            return false;
        }
        ids = cluster; first_effect = effect; rows = n; threads = team; chunks = parts;
        return true;
    }

    bool scan(int chunk, int begin, int end) noexcept {
        int starts = 0;
        for (int i = begin; i < end; ++i) {
            const int id = ids[i];
            if (id != first_effect[i] || (i > 0 && id < ids[i - 1])) return false;
            starts += i == 0 || id != ids[i - 1];
        }
        first_run[chunk + 1] = starts;
        return true;
    }

    void finish(const double* y, const double* X) noexcept {
        for (int b = 0; b < chunks; ++b) first_run[b + 1] += first_run[b];
        groups = first_run.back();
        response = y; design = X; ready = groups > 1;
    }
};

struct SmallGramPart {
    double sx[2] = {}, xy[2] = {}, xx[3] = {};
};

// The per-element order of both the rank pass and the OLS moment pass.
XHDFE_EXACT_FP inline SmallGramPart small_gram_part(const double* y, const double* x0, const double* x1,
                                                   int begin, int end) {
    XHDFE_EXACT_FP_BODY
    SmallGramPart part;
    for (int i = begin; i < end; ++i) {
        const double a = x0[i], b = x1[i], v = y[i];
        part.sx[0] += a;
        part.sx[1] += b;
        part.xy[0] += a * v;
        part.xy[1] += b * v;
        part.xx[0] += a * a;
        part.xx[1] += b * a;
        part.xx[2] += b * b;
    }
    return part;
}

struct SmallBoundaryRun { int begin = 0, end = 0, index = -1; };
struct SmallResidualPart {
    long double rss = 0.0L;
    int complete = 0;
    bool covered = false;
    SmallBoundaryRun boundary;
};

// Retain the original RSS partition. Within a complete run, accumulate x*u
// and u in row order as the contiguous cluster path does. A split run is
// owned by its first chunk and its score alone is repaired after all residuals.
XHDFE_EXACT_FP inline SmallResidualPart small_residual_part(const SmallClusterPlan& plan, int chunk,
    const double* y, const double* x0, const double* x1, const double* beta,
    double* residual, double* scores, double* sum_u) {
    XHDFE_EXACT_FP_BODY
    SmallResidualPart out;
    const int begin = deterministic_parallel_chunk_begin(plan.rows, chunk, plan.chunks);
    const int end = deterministic_parallel_chunk_end(plan.rows, chunk, plan.chunks);
    const int* ids = plan.ids;
    int index = plan.first_run[chunk];
    const __m128d coefficients = _mm_loadu_pd(beta);
    for (int i = begin; i < end;) {
        const int start = i, id = ids[i];
        const bool owner = i > begin || i == 0 || ids[i - 1] != id;
        const bool split = end < plan.rows && ids[end] == id;
        const bool direct = owner && !split;
        __m128d score = _mm_setzero_pd();
        double u_sum = 0.0;
        do {
            const __m128d x = _mm_setr_pd(x0[i], x1[i]);
            const __m128d product = _mm_add_pd(_mm_setzero_pd(), _mm_mul_pd(x, coefficients));
            const __m128d fitted = _mm_add_sd(product, _mm_unpackhi_pd(product, product));
            const double u = _mm_cvtsd_f64(_mm_sub_sd(_mm_set_sd(y[i]), fitted));
            residual[i] = u;
            // The frozen fast-math build reduces the original Kahan loop to
            // this ordered x87 sum, which has its own parity test.
            out.rss += static_cast<long double>(u) * static_cast<long double>(u);
            if (direct) {
                score = _mm_add_pd(score, _mm_mul_pd(x, _mm_set1_pd(u)));
                u_sum += u;
            }
            ++i;
        } while (i < end && ids[i] == id);
        if (owner) {
            if (index >= plan.first_run[chunk + 1]) return out;
            if (direct) {
                _mm_storeu_pd(scores + static_cast<std::size_t>(index) * 2, score);
                sum_u[index] = u_sum;
                ++out.complete;
            } else {
                const int finish = static_cast<int>(std::upper_bound(ids + end, ids + plan.rows, id) - ids);
                out.boundary = {start, finish, index};
            }
            ++index;
        }
    }
    out.covered = index == plan.first_run[chunk + 1];
    return out;
}

}  // namespace hdfe::detail
