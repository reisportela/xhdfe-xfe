#include "xhdfe_rgpu_absorb.cuh"

#include <cub/cub.cuh>
#include <math_constants.h>

#include <cfloat>
#include <cmath>
#include <limits>
#include <vector>

namespace {

using namespace rgpu;
constexpr int batch_size = 8;
constexpr int group_lanes = 8;
constexpr int max_parts = 512;

struct Retained {
    const int* codes;
    int offset;
};

struct Scale {
    double raw_norm;
    double abs_norm;
    double within_norm;
    double shifted_mean;
    int exponent;
    int range_lost;
    bool dominant_origin;
};

struct State {
    double rho;
    double step;
    double beta;
    int active;
};

struct Totals {
    double a, b, c;
};

struct Add {
    template<class T>
    __device__ T operator()(T a, T b) const { return a + b; }

    __device__ Totals operator()(Totals a, Totals b) const {
        return {a.a + b.a, a.b + b.b, a.c + b.c};
    }
};

struct Maximum {
    __device__ double operator()(double a, double b) const { return fmax(a, b); }
};

struct SumAndMaximum {
    __device__ Totals operator()(Totals a, Totals b) const {
        return {a.a + b.a, fmax(a.b, b.b), 0.0};
    }
};

template<class T, class Sample, class Join>
__global__ void reduce_parts(int n, Sample sample, Join join, T* parts) {
    using Reduce = cub::BlockReduce<T, threads>;
    __shared__ typename Reduce::TempStorage scratch;
    T total{};
    RGPU_GRID_LOOP(i, n) total = join(total, sample(static_cast<int>(i), blockIdx.y));
    const T sum = Reduce(scratch).Reduce(total, join);
    if (threadIdx.x == 0) parts[blockIdx.y * gridDim.x + blockIdx.x] = sum;
}

template<class T, class Join>
__global__ void reduce_columns(const T* partials, int parts, Join join, T* totals) {
    using Reduce = cub::BlockReduce<T, threads>;
    __shared__ typename Reduce::TempStorage scratch;
    T total{};
    for (int i = threadIdx.x; i < parts; i += threads) total = join(total, partials[blockIdx.x * parts + i]);
    const T sum = Reduce(scratch).Reduce(total, join);
    if (threadIdx.x == 0) totals[blockIdx.x] = sum;
}

template<class T, class Sample, class Join = Add>
cudaError_t reduce(int n, int q, Sample sample, Totals* work, T* output,
                   cudaStream_t stream, Join join = {}) {
    const int parts = std::min(max_parts, blocks(n, 8 * threads));
    auto* partials = reinterpret_cast<T*>(work);
    reduce_parts<<<dim3(parts, q), threads, 0, stream>>>(n, sample, join, partials);
    RGPU_TRY(cudaGetLastError());
    reduce_columns<<<q, threads, 0, stream>>>(partials, parts, join, output);
    return cudaGetLastError();
}

struct RawMaximum {
    const double* v;
    int n;
    __device__ double operator()(int i, int c) const { return fabs(v[std::size_t(c) * n + i]); }
};

struct RawStats {
    const double* v;
    const Scale* scale;
    int n;
    __device__ Totals operator()(int i, int c) const {
        const double* column = v + std::size_t(c) * n;
        const int exponent = scale[c].exponent;
        const double value = scalbn(column[i], -exponent);
        return {value, value * value, value - scalbn(column[0], -exponent)};
    }
};

struct CentredSquares {
    const double* v;
    const Scale* scale;
    int n;
    __device__ double operator()(int i, int c) const {
        if (!scale[c].dominant_origin) return 0.0;
        const double* column = v + std::size_t(c) * n;
        const int exponent = scale[c].exponent;
        const double delta = (scalbn(column[i], -exponent) - scalbn(column[0], -exponent)) - scale[c].shifted_mean;
        return delta * delta;
    }
};

struct Dot {
    const double* a;
    const double* b;
    int n;
    __device__ double operator()(int i, int c) const {
        const auto k = std::size_t(c) * n + i;
        return a[k] * b[k];
    }
};

struct Signal {
    const double* values;
    int n;
    __device__ Totals operator()(int i, int c) const {
        const double value = values[std::size_t(c) * n + i];
        return {value * value, fabs(value), 0.0};
    }
};

struct ScaledNormal {
    const double* values;
    const double* diagonal;
    int n;
    __device__ double operator()(int i, int c) const {
        const double value = values[std::size_t(c) * n + i];
        return diagonal[i] > 0.0 ? (value / diagonal[i]) * value : 0.0;
    }
};

struct FeSquares {
    const double* group_sums;
    const int* ptr;
    int n;
    __device__ Totals operator()(int i, int c) const {
        const double sum = group_sums[std::size_t(c) * n + i];
        const double squared = sum * sum;
        return {squared, squared / (ptr[i + 1] - ptr[i]), 0.0};
    }
};

__global__ void set_exponents(const double* maximum, Scale* scale) {
    const int c = threadIdx.x;
    scale[c].exponent = maximum[c] > 0.0 ? ilogb(maximum[c]) : 0;
    scale[c].range_lost = 0;
}

__global__ void set_origin(const Totals* values, Scale* scale, int n) {
    const int c = threadIdx.x;
    const Totals v = values[c];
    scale[c].raw_norm = sqrt(v.b);
    scale[c].dominant_origin = (v.a / n) * v.a > (1.0 - 1.0 / 1024.0) * v.b;
    scale[c].shifted_mean = v.c / n;
}

__global__ void set_abs_norm(const double* centred, Scale* scale) {
    const int c = threadIdx.x;
    const double norm = sqrt(centred[c]);
    const double raw = scale[c].raw_norm;
    scale[c].abs_norm = norm > 0.0 && norm < raw / 32.0 ? norm : raw;
}

__global__ void set_within_norm(const Totals* values, Scale* scale) {
    const int c = threadIdx.x;
    scale[c].within_norm = sqrt(values[c].a);
    if (values[c].a == 0.0 && values[c].b > 0.0) scale[c].range_lost = 1;
}

__device__ int2 range_of(RgpuGroups g, int tile) {
    return g.tiles ? g.tiles[tile] : make_int2(g.indptr[tile], g.indptr[tile + 1]);
}

__device__ double sum_lanes(double value) {
    for (int offset = group_lanes / 2; offset > 0; offset /= 2)
        value += __shfl_down_sync(0xffffffff, value, offset, group_lanes);
    return value;
}

__global__ void sum_rows(RgpuGroups g, int n, const double* row_values,
                         const int* subtract_codes, const double* subtract_means, int subtract_levels,
                         double* sums, int stride, bool mean) {
    const int lane = threadIdx.x % group_lanes;
    const int first = (blockIdx.x * blockDim.x + threadIdx.x) / group_lanes;
    const int step = blockDim.x * gridDim.x / group_lanes;
    const double* column = row_values + std::size_t(blockIdx.y) * n;
    const double* means = subtract_means ? subtract_means + std::size_t(blockIdx.y) * subtract_levels : nullptr;
    double* target = sums + std::size_t(blockIdx.y) * stride;
    for (std::int64_t i = first; i - (first % (32 / group_lanes)) < g.tile_count; i += step) {
        double total = 0.0;
        int width = 1;
        if (i < g.tile_count) {
            const auto range = range_of(g, static_cast<int>(i));
            width = range.y - range.x;
            for (std::int64_t j = std::int64_t(range.x) + lane; j < range.y; j += group_lanes) {
                const int row = g.indices[j];
                total += means ? column[row] - means[subtract_codes[row]] : column[row];
            }
        }
        total = sum_lanes(total);
        if (lane == 0 && i < g.tile_count) target[i] = mean ? total / width : total;
    }
}

__global__ void merge_tiles(RgpuGroups g, const double* tiles, double* sums, int stride, bool mean) {
    const int lane = threadIdx.x % group_lanes;
    const int first = (blockIdx.x * blockDim.x + threadIdx.x) / group_lanes;
    const int step = blockDim.x * gridDim.x / group_lanes;
    const double* partial = tiles + std::size_t(blockIdx.y) * g.tile_count;
    double* target = sums + std::size_t(blockIdx.y) * stride;
    for (std::int64_t i = first; i - (first % (32 / group_lanes)) < g.levels; i += step) {
        double total = 0.0;
        double correction = 0.0;
        if (i < g.levels) {
            for (std::int64_t pos = std::int64_t(g.tile_ptr[i]) + lane; pos < g.tile_ptr[i + 1]; pos += group_lanes) {
                const double value = partial[pos] - correction;
                const double next = total + value;
                correction = (next - total) - value;
                total = next;
            }
        }
        total = sum_lanes(total);
        if (lane == 0 && i < g.levels) target[i] = mean ? total / (g.indptr[i + 1] - g.indptr[i]) : total;
    }
}

cudaError_t group_sum(const RgpuGroups& g, int n, int q, const double* rows, double* output,
                       int stride, double* tile_scratch, cudaStream_t stream, bool mean = false,
                       const RgpuGroups* subtract = nullptr, const double* subtract_means = nullptr) {
    const auto grid = dim3(blocks(g.tile_count, threads / group_lanes), q);
    const int* subtract_codes = subtract ? subtract->codes : nullptr;
    const int subtract_levels = subtract ? subtract->levels : 0;
    if (!g.tiles) {
        sum_rows<<<grid, threads, 0, stream>>>(g, n, rows, subtract_codes, subtract_means,
                                               subtract_levels, output, stride, mean);
        return cudaGetLastError();
    }
    sum_rows<<<grid, threads, 0, stream>>>(g, n, rows, subtract_codes, subtract_means,
                                           subtract_levels, tile_scratch, g.tile_count, false);
    RGPU_TRY(cudaGetLastError());
    merge_tiles<<<dim3(blocks(g.levels, threads / group_lanes), q), threads, 0, stream>>>(
        g, tile_scratch, output, stride, mean);
    return cudaGetLastError();
}

using Key = std::uint64_t;

__device__ Key pairing(RgpuGroups eliminated, RgpuGroups group, int offset) {
    const int row = group.indices[offset];
    return (Key(group.codes[row]) << 32) | Key(eliminated.codes[row]);
}

__global__ void make_pairs(RgpuGroups a, RgpuGroups g, int n, Key* keys, int* unordered) {
    bool not_sorted = false;
    RGPU_GRID_LOOP(i, n) {
        keys[i] = pairing(a, g, i);
        if (i > 0) not_sorted |= keys[i] < pairing(a, g, i - 1);
    }
    if (__any_sync(0xffffffff, not_sorted) && (threadIdx.x & 31) == 0) atomicExch(unordered, 1);
}

__device__ int run_length(const Key* keys, int i, int n) {
    const Key value = keys[i];
    if (i + 1 == n || keys[i + 1] != value) return 1;
    int lo = 1;
    std::int64_t hi = 2;
    while (i + hi < n && keys[i + hi] == value) {
        lo = static_cast<int>(hi);
        hi *= 2;
    }
    int end = static_cast<int>(min(hi, static_cast<std::int64_t>(n - i)));
    while (end - lo > 1) {
        const int mid = lo + (end - lo) / 2;
        if (keys[i + mid] == value) lo = mid;
        else end = mid;
    }
    return end;
}

__global__ void diagonal_tiles(RgpuGroups a, RgpuGroups group, const Key* keys, int n, double* tiles) {
    const int lane = threadIdx.x % group_lanes;
    const int first = (blockIdx.x * blockDim.x + threadIdx.x) / group_lanes;
    const int step = blockDim.x * gridDim.x / group_lanes;
    for (std::int64_t i = first; i - (first % (32 / group_lanes)) < group.tile_count; i += step) {
        double total = 0.0;
        if (i < group.tile_count) {
            const auto range = range_of(group, static_cast<int>(i));
            for (std::int64_t j = std::int64_t(range.x) + lane; j < range.y; j += group_lanes) {
                const Key key = keys[j];
                if (j > 0 && key == keys[j - 1]) continue;
                const auto other = static_cast<int>(key & 0xffffffffu);
                const int degree = a.indptr[other + 1] - a.indptr[other];
                const int count = run_length(keys, j, n);
                // The positive form avoids cancellation, and exact nesting gives a zero diagonal.
                total += double(count) * (degree - count) / degree;
            }
        }
        total = sum_lanes(total);
        if (lane == 0 && i < group.tile_count) tiles[i] = total;
    }
}

__global__ void anchor_columns(const double* input, Scale* scales, RgpuGroups a, int n, double* output) {
    const auto column_offset = std::size_t(blockIdx.y) * n;
    const double* column = input + column_offset;
    const int exponent = scales[blockIdx.y].exponent;
    const double underflow_boundary = exponent > 0 ? scalbn(DBL_MIN, exponent) : 0.0;
    bool lost = false;
    RGPU_GRID_LOOP(i, n) {
        const int anchor = a.indices[a.indptr[a.codes[i]]];
        const double raw = column[i];
        const double normalised = scalbn(raw, -exponent);
        if (fabs(raw) < underflow_boundary) lost |= scalbn(normalised, exponent) != raw;
        output[column_offset + i] = normalised - scalbn(column[anchor], -exponent);
    }
    if (__any_sync(0xffffffff, lost) && (threadIdx.x & 31) == 0)
        atomicExch(&scales[blockIdx.y].range_lost, 1);
}

__global__ void project_rows(double* values, int n, RgpuGroups g, const double* means) {
    double* column = values + std::size_t(blockIdx.y) * n;
    const double* average = means + std::size_t(blockIdx.y) * g.levels;
    RGPU_GRID_LOOP(i, n) column[i] -= average[g.codes[i]];
}

__global__ void sum_effects(const Retained* retained, int count, const double* coef,
                            int levels, int n, double* output) {
    const double* column = coef + std::size_t(blockIdx.y) * levels;
    double* target = output + std::size_t(blockIdx.y) * n;
    RGPU_GRID_LOOP(i, n) {
        double value = 0.0;
        for (int g = 0; g < count; ++g) value += column[retained[g].offset + retained[g].codes[i]];
        target[i] = value;
    }
}

__global__ void recover(double* values, const double* anchored, const Scale* scales, int n,
                        RgpuGroups a, const double* means) {
    const auto offset = std::size_t(blockIdx.y) * n;
    const int exponent = scales[blockIdx.y].exponent;
    RGPU_GRID_LOOP(i, n) {
        const double projected = means ? values[offset + i] - means[std::size_t(blockIdx.y) * a.levels + a.codes[i]] : 0.0;
        const double within = anchored[offset + i] - projected;
        // Certify the values the caller will actually receive, even for subnormals.
        values[offset + i] = scalbn(scalbn(within, exponent), -exponent);
    }
}

__global__ void restore(double* output, const double* within, const Scale* scales, int n) {
    const auto offset = std::size_t(blockIdx.y) * n;
    const int exponent = scales[blockIdx.y].exponent;
    RGPU_GRID_LOOP(i, n) output[offset + i] = scalbn(within[offset + i], exponent);
}

__device__ double relative(double norm, double scale) {
    if (!isfinite(norm) || !isfinite(scale)) return CUDART_INF;
    if (norm == 0.0) return 0.0;
    return scale > 0.0 ? norm / scale : CUDART_INF;
}

__global__ void start_pcg(State* states, const double* rho, const Scale* scales,
                          double threshold, int* active) {
    const int c = threadIdx.x;
    const bool moving = relative(sqrt(rho[c]), scales[c].within_norm) > threshold;
    states[c] = {rho[c], 0.0, 0.0, moving && isfinite(rho[c])};
    if (states[c].active) atomicExch(active, 1);
}

__global__ void pcg_step(State* states, const double* denominator) {
    const int c = threadIdx.x;
    auto& state = states[c];
    const double b = denominator[c];
    if (state.active && b > 0.0 && isfinite(b)) {
        state.step = state.rho / b;
        state.active = isfinite(state.step);
    } else {
        state.active = 0;
    }
}

__global__ void update_solution(double* x, double* r, const double* p, const double* ap, int n,
                                const State* states) {
    const State state = states[blockIdx.y];
    if (!state.active) return;
    const auto offset = std::size_t(blockIdx.y) * n;
    RGPU_GRID_LOOP(i, n) {
        x[offset + i] = fma(state.step, p[offset + i], x[offset + i]);
        r[offset + i] = fma(-state.step, ap[offset + i], r[offset + i]);
    }
}

__global__ void update_state(State* states, const double* rho, const Scale* scales, double threshold,
                             int* active) {
    const int c = threadIdx.x;
    auto& state = states[c];
    if (!state.active) return;
    const double next = rho[c];
    state.beta = next / state.rho;
    state.rho = next;
    state.active = isfinite(state.beta) && relative(sqrt(next), scales[c].within_norm) > threshold;
    if (state.active) atomicExch(active, 1);
}

template<bool Restart>
__global__ void search_direction(double* p, const double* r, const double* diagonal, int n,
                                 const State* states) {
    const State state = states[blockIdx.y];
    const auto offset = std::size_t(blockIdx.y) * n;
    RGPU_GRID_LOOP(i, n) {
        double direction = 0.0;
        if (state.active && diagonal[i] > 0.0) {
            direction = r[offset + i] / diagonal[i];
            if constexpr (!Restart) direction = fma(state.beta, p[offset + i], direction);
        }
        p[offset + i] = direction;
    }
}

__global__ void combine_moments(const Totals* effect, Totals* all) {
    const int c = threadIdx.x;
    const Totals moments = effect[c];
    all[c].a += moments.a;
    all[c].b = isfinite(moments.b) ? fmax(all[c].b, moments.b) : CUDART_INF;
}

__global__ void certificate(const Scale* scales, const Totals* totals, const double* normal_squares,
                            const double* within_squares,
                            int count, int n, int q, double threshold, double abs_limit, double moment_limit,
                            RgpuAbsorption* result) {
    RgpuAbsorption summary{};
    summary.certified = 1;
    const double operator_norm = sqrt(double(n) * count);
    for (int c = 0; c < q; ++c) {
        const double abs_rel = relative(sqrt(totals[c].a), operator_norm * scales[c].abs_norm);
        const double moment = sqrt(totals[c].b);
        const double moment_rel = relative(moment, scales[c].raw_norm);
        const double signal = sqrt(within_squares[c]);
        // The published collinearity cut excludes annihilated columns from
        // a relative comparison with their numerically vanishing projection.
        const double reference = normal_squares ? scales[c].within_norm : scales[c].abs_norm;
        const double signal_rel = signal > sqrt(1e-9) * reference ? relative(moment, signal) : 0.0;
        const double normal_rel = normal_squares ? relative(sqrt(normal_squares[c]), scales[c].within_norm) : 0.0;
        summary.abs_residual_rel = fmax(summary.abs_residual_rel, abs_rel);
        summary.fe_moments_rel = fmax(summary.fe_moments_rel, moment_rel);
        summary.fe_moments_within_rel = fmax(summary.fe_moments_within_rel, signal_rel);
        summary.schur_residual_rel = fmax(summary.schur_residual_rel, normal_rel);
        summary.certified &= abs_rel <= abs_limit && moment_rel <= moment_limit && normal_rel <= threshold;
        summary.input_range_lost |= scales[c].range_lost;
    }
    summary.certified &= !summary.input_range_lost;
    *result = summary;
}

// Used only when the caller requests a word-for-word comparison.
__global__ void check_action(const double* x, const double* y, int m, int* different) {
    const std::size_t offset = std::size_t(blockIdx.y) * m;
    RGPU_GRID_LOOP(i, m) {
        if (__double_as_longlong(x[offset+i]) != __double_as_longlong(y[offset+i]))
            atomicExch(different, 1);
    }
}

struct Solver {
    const RgpuGroups* effects;
    int count;
    int eliminated;
    int n;
    int m;
    int q;
    const double* diagonal;
    const Retained* retained;
    double* work;
    double* means;
    double* tiles;
    double* solution;
    double* search;
    double* residual;
    double* action;
    Scale* scales;
    State* states;
    Totals* reductions;
    Totals* effect_totals;
    Totals* all_totals;
    double* partial;
    double* within_squares;
    int* active;
    RgpuAbsorption* device_report;
    cudaStream_t stream;
    int project_mode;
    double* reference;

    cudaError_t known_scale(const double* raw) const {
        RGPU_TRY(reduce(n, q, RawMaximum{raw, n}, reductions, partial, stream, Maximum{}));
        set_exponents<<<1, q, 0, stream>>>(partial, scales);
        RGPU_TRY(cudaGetLastError());
        RGPU_TRY(reduce(n, q, RawStats{raw, scales, n}, reductions, effect_totals, stream));
        set_origin<<<1, q, 0, stream>>>(effect_totals, scales, n);
        RGPU_TRY(cudaGetLastError());
        RGPU_TRY(reduce(n, q, CentredSquares{raw, scales, n}, reductions, partial, stream));
        set_abs_norm<<<1, q, 0, stream>>>(partial, scales);
        return cudaGetLastError();
    }

    cudaError_t initialise(const double* raw, double* anchored) const {
        const auto a = effects[eliminated];
        RGPU_TRY(known_scale(raw));
        anchor_columns<<<dim3(blocks(n), q), threads, 0, stream>>>(raw, scales, a, n, anchored);
        RGPU_TRY(cudaGetLastError());
        RGPU_TRY(group_sum(a, n, q, anchored, means, a.levels, tiles, stream, true));
        project_rows<<<dim3(blocks(n), q), threads, 0, stream>>>(anchored, n, a, means);
        RGPU_TRY(cudaGetLastError());
        RGPU_TRY(reduce(n, q, Signal{anchored, n}, reductions, effect_totals, stream, SumAndMaximum{}));
        set_within_norm<<<1, q, 0, stream>>>(effect_totals, scales);
        RGPU_TRY(cudaGetLastError());
        if (!m) return cudaSuccess;
        RGPU_TRY(cudaMemsetAsync(solution, 0, std::size_t(m) * q * sizeof(double), stream));
        return transpose(anchored, residual, false);
    }

    cudaError_t transpose(const double* values, double* target, bool projected) const {
        int offset = 0;
        const auto* a = projected ? effects + eliminated : nullptr;
        for (int g = 0; g < count; ++g) {
            if (g == eliminated) continue;
            RGPU_TRY(group_sum(effects[g], n, q, values, target + offset, m, tiles, stream,
                               false, a, projected ? means : nullptr));
            offset += effects[g].levels;
        }
        return cudaSuccess;
    }

    cudaError_t potential(const double* values) const {
        sum_effects<<<dim3(blocks(n), q), threads, 0, stream>>>(retained, count - 1, values, m, n, work);
        RGPU_TRY(cudaGetLastError());
        const auto a = effects[eliminated];
        return group_sum(a, n, q, work, means, a.levels, tiles, stream, true);
    }

    cudaError_t iterate(double threshold, int maxiter, int& iterations) const {
        RGPU_TRY(reduce(m, q, ScaledNormal{residual, diagonal, m}, reductions, partial, stream));
        RGPU_TRY(cudaMemsetAsync(active, 0, sizeof(int), stream));
        start_pcg<<<1, q, 0, stream>>>(states, partial, scales, threshold, active);
        RGPU_TRY(cudaGetLastError());
        const auto grid = dim3(blocks(m), q);
        search_direction<true><<<grid, threads, 0, stream>>>(search, residual, diagonal, m, states);
        RGPU_TRY(cudaGetLastError());
        int moving = 0;
        RGPU_TRY(read_scalar(active, &moving, stream));
        while (moving && iterations < maxiter) {
            ++iterations;
            RGPU_TRY(potential(search));
            if (project_mode && count == 3) {
                if (reference) RGPU_TRY(transpose(work, reference, true));
                // potential() will regenerate work before the next step or verification.
                // Subtract in the same precision, once per row instead of once per gather.
                project_rows<<<dim3(blocks(n), q), threads, 0, stream>>>(work, n, effects[eliminated], means);
                RGPU_TRY(cudaGetLastError());
                RGPU_TRY(transpose(work, action, false));
                if (reference) {
                    // The loop has already read 'active'; update_state resets it below.
                    RGPU_TRY(cudaMemsetAsync(active, 0, sizeof(int), stream));
                    check_action<<<grid, threads, 0, stream>>>(action, reference, m, active);
                    RGPU_TRY(cudaGetLastError());
                    int different = 0;
                    RGPU_TRY(read_scalar(active, &different, stream));
                    if (different) return cudaErrorInvalidValue;
                }
            } else {
                RGPU_TRY(transpose(work, action, true));
            }
            RGPU_TRY(reduce(m, q, Dot{search, action, m}, reductions, partial, stream));
            pcg_step<<<1, q, 0, stream>>>(states, partial);
            RGPU_TRY(cudaGetLastError());
            update_solution<<<grid, threads, 0, stream>>>(solution, residual, search, action, m, states);
            RGPU_TRY(cudaGetLastError());
            RGPU_TRY(reduce(m, q, ScaledNormal{residual, diagonal, m}, reductions, partial, stream));
            RGPU_TRY(cudaMemsetAsync(active, 0, sizeof(int), stream));
            update_state<<<1, q, 0, stream>>>(states, partial, scales, threshold, active);
            RGPU_TRY(cudaGetLastError());
            search_direction<false><<<grid, threads, 0, stream>>>(search, residual, diagonal, m, states);
            RGPU_TRY(cudaGetLastError());
            RGPU_TRY(read_scalar(active, &moving, stream));
        }
        return cudaSuccess;
    }

    cudaError_t measure(const double* anchored, double threshold, double abs_limit, double moment_limit,
                        RgpuAbsorption& report) const {
        const auto a = effects[eliminated];
        if (m) RGPU_TRY(potential(solution));
        recover<<<dim3(blocks(n), q), threads, 0, stream>>>(work, anchored, scales, n, a, m ? means : nullptr);
        RGPU_TRY(cudaGetLastError());
        RGPU_TRY(reduce(n, q, Dot{work, work, n}, reductions, within_squares, stream));
        if (m) {
            RGPU_TRY(transpose(work, residual, false));
            RGPU_TRY(reduce(m, q, ScaledNormal{residual, diagonal, m}, reductions, partial, stream));
        }
        RGPU_TRY(cudaMemsetAsync(all_totals, 0, q * sizeof(Totals), stream));
        for (int g = 0; g < count; ++g) {
            const auto& effect = effects[g];
            RGPU_TRY(group_sum(effect, n, q, work, means, effect.levels, tiles, stream));
            RGPU_TRY(reduce(effect.levels, q, FeSquares{means, effect.indptr, effect.levels},
                           reductions, effect_totals, stream));
            combine_moments<<<1, q, 0, stream>>>(effect_totals, all_totals);
            RGPU_TRY(cudaGetLastError());
        }
        certificate<<<1, 1, 0, stream>>>(scales, all_totals, m ? partial : nullptr, within_squares,
            count, n, q, threshold, abs_limit, moment_limit, device_report);
        RGPU_TRY(cudaGetLastError());
        return read_scalar(device_report, &report, stream);
    }
};

} // namespace

extern "C" int xhdfe_rgpu_make_diagonal(const RgpuGroups* effects, int count, int eliminated,
                                       int n, double* output, cudaStream_t stream) {
    Buffer<Key> pairs(stream), sorted(stream);
    Buffer<double> sums(stream);
    Buffer<int> unordered(stream);
    int tile_count = 0;
    for (int g = 0; g < count; ++g) if (g != eliminated && effects[g].tiles)
        tile_count = std::max(tile_count, effects[g].tile_count);
    RGPU_TRY(pairs.allocate(n));
    RGPU_TRY(unordered.allocate(1));
    if (tile_count) RGPU_TRY(sums.allocate(tile_count));
    const auto a = effects[eliminated];
    int offset = 0;
    for (int g = 0; g < count; ++g) {
        if (g == eliminated) continue;
        const auto effect = effects[g];
        RGPU_TRY(cudaMemsetAsync(unordered.data, 0, sizeof(int), stream));
        make_pairs<<<blocks(n), threads, 0, stream>>>(a, effect, n, pairs.data, unordered.data);
        RGPU_TRY(cudaGetLastError());
        int inversion = 0;
        RGPU_TRY(read_scalar(unordered.data, &inversion, stream));
        const Key* keys = pairs.data;
        if (inversion) {
            if (!sorted.data) RGPU_TRY(sorted.allocate(n));
            RGPU_TRY(with_workspace(stream, [&](void* work, std::size_t& bytes) {
                return cub::DeviceRadixSort::SortKeys(work, bytes, pairs.data, sorted.data, n, 0, 63, stream);
            }));
            keys = sorted.data;
        }
        diagonal_tiles<<<blocks(effect.tile_count, threads / group_lanes), threads, 0, stream>>>(
            a, effect, keys, n, effect.tiles ? sums.data : output + offset);
        RGPU_TRY(cudaGetLastError());
        if (effect.tiles) {
            merge_tiles<<<blocks(effect.levels, threads / group_lanes), threads, 0, stream>>>(
                effect, sums.data, output + offset, effect.levels, false);
            RGPU_TRY(cudaGetLastError());
        }
        offset += effect.levels;
    }
    return cudaSuccess;
}

static int solve_columns(const double* original, double* within, int n, int cols,
                               const RgpuGroups* effects, int count, int eliminated,
                               const double* diagonal, double tol, int maxiter, RgpuAbsorption* result,
                               int project_mode, cudaStream_t stream) {
    try {
        *result = {};
        result->certified = 1;
        const int cap = std::min(batch_size, cols);
        const auto a = effects[eliminated];
        std::vector<Retained> retained;
        retained.reserve(count - 1);
        int m = 0;
        int tile_count = 0;
        for (int g = 0; g < count; ++g) {
            if (effects[g].tiles) tile_count = std::max(tile_count, effects[g].tile_count);
            if (g != eliminated) {
                retained.push_back({effects[g].codes, m});
                m += effects[g].levels;
            }
        }
        Buffer<double> work(stream), means(stream), tiles(stream), solution(stream), search(stream),
            residual(stream), action(stream), partial(stream), within_squares(stream);
        Buffer<Scale> scales(stream);
        Buffer<State> states(stream);
        Buffer<Totals> reductions(stream), effect_totals(stream), all_totals(stream);
        Buffer<int> active(stream);
        Buffer<Retained> device_retained(stream);
        Buffer<RgpuAbsorption> report(stream);
        RGPU_TRY(work.allocate(std::size_t(n) * cap));
        RGPU_TRY(means.allocate(std::size_t(a.levels) * cap));
        if (tile_count) RGPU_TRY(tiles.allocate(std::size_t(tile_count) * cap));
        Buffer<double> reference(stream);
        if (project_mode == 2 && count == 3 && m) RGPU_TRY(reference.allocate(std::size_t(m) * cap));
        RGPU_TRY(scales.allocate(cap));
        RGPU_TRY(reductions.allocate(max_parts * cap));
        RGPU_TRY(effect_totals.allocate(cap));
        RGPU_TRY(all_totals.allocate(cap));
        RGPU_TRY(partial.allocate(cap));
        RGPU_TRY(within_squares.allocate(cap));
        RGPU_TRY(report.allocate(1));
        if (m) {
            RGPU_TRY(solution.allocate(std::size_t(m) * cap));
            RGPU_TRY(search.allocate(std::size_t(m) * cap));
            RGPU_TRY(residual.allocate(std::size_t(m) * cap));
            RGPU_TRY(action.allocate(std::size_t(m) * cap));
            RGPU_TRY(states.allocate(cap));
            RGPU_TRY(active.allocate(1));
            RGPU_TRY(device_retained.allocate(retained.size()));
            RGPU_TRY(cudaMemcpyAsync(device_retained.data, retained.data(), retained.size() * sizeof(Retained),
                                     cudaMemcpyHostToDevice, stream));
        }
        const double threshold = std::min(tol, 1e-11);
        const double moment_limit = std::max(std::min(tol, 1e-9), 64.0 * std::numeric_limits<double>::epsilon());
        const double abs_limit = std::max(8.0 * std::min(tol, 1e-9), 64.0 * std::numeric_limits<double>::epsilon());
        for (int col = 0; col < cols;) {
            const int q = std::min(cap, cols - col);
            const Solver solver{effects, count, eliminated, n, m, q, diagonal, device_retained.data,
                work.data, means.data, tiles.data, solution.data, search.data, residual.data, action.data,
                scales.data, states.data, reductions.data, effect_totals.data, all_totals.data,
                partial.data, within_squares.data, active.data, report.data, stream, project_mode, reference.data};
            const auto start = std::size_t(col) * n;
            RGPU_TRY(solver.initialise(original + start, within + start));
            int iterations = 0;
            int refinements = 0;
            RgpuAbsorption batch{};
            if (m) RGPU_TRY(solver.iterate(threshold, maxiter, iterations));
            RGPU_TRY(solver.measure(within + start, threshold, abs_limit, moment_limit, batch));
            if (m && batch.schur_residual_rel > threshold && iterations < maxiter) {
                ++refinements;
                RGPU_TRY(solver.iterate(threshold, maxiter, iterations));
                RGPU_TRY(solver.measure(within + start, threshold, abs_limit, moment_limit, batch));
            }
            result->iterations = std::max(result->iterations, iterations);
            result->refinements = std::max(result->refinements, refinements);
            result->abs_residual_rel = std::max(result->abs_residual_rel, batch.abs_residual_rel);
            result->fe_moments_rel = std::max(result->fe_moments_rel, batch.fe_moments_rel);
            result->fe_moments_within_rel = std::max(result->fe_moments_within_rel, batch.fe_moments_within_rel);
            result->schur_residual_rel = std::max(result->schur_residual_rel, batch.schur_residual_rel);
            result->input_range_lost |= batch.input_range_lost;
            if (!batch.certified) {
                result->certified = 0;
                return cudaSuccess;
            }
            restore<<<dim3(blocks(n), q), threads, 0, stream>>>(within + start, work.data, scales.data, n);
            RGPU_TRY(cudaGetLastError());
            col += q;
        }
        return cudaStreamSynchronize(stream);
    } catch (const std::bad_alloc&) {
        return cudaErrorMemoryAllocation;
    }
}

extern "C" int xhdfe_rgpu_solve(const double* original, double* within, int n, int cols,
                               const RgpuGroups* effects, int count, int eliminated,
                               const double* diagonal, double tol, int maxiter, RgpuAbsorption* result,
                               cudaStream_t stream) {
    return solve_columns(original, within, n, cols, effects, count, eliminated, diagonal, tol, maxiter, result, 0, stream);
}

extern "C" int xhdfe_rgpu_solve_project(const double* original, double* within, int n, int cols,
                                       const RgpuGroups* effects, int count, int eliminated,
                                       const double* diagonal, double tol, int maxiter, RgpuAbsorption* result,
                                       int project_mode, cudaStream_t stream) {
    if (count != 3 || (project_mode != 1 && project_mode != 2)) return cudaErrorInvalidValue;
    return solve_columns(original, within, n, cols, effects, count, eliminated, diagonal, tol, maxiter, result, project_mode, stream);
}
