namespace {
constexpr int tile = 4096;
constexpr int warps = 8;
constexpr int score_lanes = 8;

__device__ double warp_sum(double value, int width) {
    for (int step = width / 2; step > 0; step /= 2)
        value += __shfl_down_sync(0xffffffffu, value, step, width);
    return value;
}

__device__ double block_sum(double value, double* scratch) {
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    value = warp_sum(value, 32);
    if (lane == 0)
        scratch[warp] = value;
    __syncthreads();
    if (warp == 0)
        value = warp_sum(lane < warps ? scratch[lane] : 0.0, 32);
    // The callers may reuse the same scratch space for the next sum.
    __syncthreads();
    return value;
}

__device__ void add_compensated(double value, double& sum, double& correction) {
    const double total = sum + value;
    correction += fabs(sum) >= fabs(value) ? (sum - total) + value : (value - total) + sum;
    sum = total;
}

__device__ int find_root(int* parent, int vertex) {
    int next = atomicAdd(parent + vertex, 0);
    while (next != vertex) {
        const int grandparent = atomicAdd(parent + next, 0);
        atomicMin(parent + vertex, grandparent);
        vertex = next;
        next = grandparent;
    }
    return vertex;
}
}  // namespace

// Is the coarse code constant inside every level of the fine effect?
extern "C" __global__ void functional_mapping(
    const int* fine, const int* coarse, const int* indptr, const int* indices,
    long long n, int* violation) {
    __shared__ int done;
    if (threadIdx.x == 0)
        done = atomicAdd(violation, 0);
    __syncthreads();
    if (done)
        return;
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int differs = i < n && coarse[i] != coarse[indices[indptr[fine[i]]]];
    if (__syncthreads_or(differs) && threadIdx.x == 0)
        atomicExch(violation, 1);
}

// Contract each large-side vertex into its first small-side neighbour. This
// preserves the components and requires parents only on the smaller side.
extern "C" __global__ void union_bipartite(
    const int* small, const int* big, const int* indptr, const int* indices,
    long long first, long long stop, int* parent) {
    const long long i = first + static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= stop)
        return;
    int a = small[i];
    int b = small[indices[indptr[big[i]]]];
    while (a != b) {
        a = find_root(parent, a);
        b = find_root(parent, b);
        if (a == b)
            break;
        const int hi = max(a, b);
        const int lo = min(a, b);
        if (atomicCAS(parent + hi, hi, lo) == hi)
            break;
    }
}

extern "C" __global__ void form_residual(
    const double* y, const double* x, const int* kept, const double* beta, int k,
    long long n, double* residual, double* formation) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    double value = 0.0;
    double envelope = fabs(y[i]);
    for (int j = 0; j < k; ++j) {
        const double product = x[kept[j] * n + i] * beta[j];
        value += product;
        envelope += fabs(product);
    }
    residual[i] = y[i] - value;
    formation[i] = envelope;
}

extern "C" __global__ void original_moments(
    const double* y, const double* x, const int* kept, int k, long long n,
    const double* residual, const double* formation, double* partials) {
    __shared__ double scratch[warps];
    const int j = blockIdx.y;
    const long long first = static_cast<long long>(tile) * blockIdx.x;
    const long long end = min(first + tile, n);
    double total[4] = {};
    if (j < k) {
        const double* column = x + kept[j] * n;
        double correction = 0.0;
        for (long long i = first + threadIdx.x; i < end; i += blockDim.x) {
            const double original = column[i];
            const double u = residual[i];
            const double term = original * u;
            add_compensated(term, total[0], correction);
            correction += __fma_rn(original, u, -term);
            total[1] += original * original;
            total[2] += fabs(term);
            total[3] += fabs(original) * formation[i];
        }
        total[0] += correction;
    } else {
        for (long long i = first + threadIdx.x; i < end; i += blockDim.x)
            total[0] += y[i] * y[i];
    }
    for (int m = 0; m < (j < k ? 4 : 1); ++m) {
        const double value = block_sum(total[m], scratch);
        if (threadIdx.x == 0)
            partials[(4LL * j + m) * gridDim.x + blockIdx.x] = value;
    }
}

extern "C" __global__ void combine_moments(
    const double* partials, int k, int chunks, double* totals) {
    const int j = blockIdx.x;
    const int m = blockIdx.y;
    if (j == k && m > 0)
        return;
    __shared__ double scratch[warps];
    const double* input = partials + (4LL * j + m) * chunks;
    double value = 0.0;
    for (int i = threadIdx.x; i < chunks; i += blockDim.x)
        value += input[i];
    value = block_sum(value, scratch);
    if (threadIdx.x == 0)
        totals[4 * j + m] = value;
}

// One subwarp per group. Membership is in stable estimation sample order.
// Keep product rounding in the correction before merging the lanes.
extern "C" __global__ void cluster_scores(
    const double* x, const double* residual, const double* scale, const int* kept,
    const int* indptr, const int* indices, long long n, int k,
    long long first, int batch, int include_mean, double* scores) {
    const int lane = threadIdx.x % score_lanes;
    const long long offset =
        (static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x) / score_lanes;
    const int j = blockIdx.y;
    double sum = 0.0;
    double correction = 0.0;
    if (offset < batch) {
        const long long group = first + offset;
        const long long start = indptr[group];
        const long long stop = indptr[group + 1];
        if (j < k) {
            const double* column = x + kept[j] * n;
            for (long long i = start + lane; i < stop; i += score_lanes) {
                const int row = indices[i];
                const double value = column[row] * residual[row];
                add_compensated(value, sum, correction);
                correction += __fma_rn(column[row], residual[row], -value);
            }
        } else if (include_mean) {
            for (long long i = start + lane; i < stop; i += score_lanes)
                add_compensated(residual[indices[i]], sum, correction);
        }
    }
    for (int step = score_lanes / 2; step > 0; step /= 2) {
        const double other_sum = __shfl_down_sync(0xffffffffu, sum, step, score_lanes);
        const double other_correction =
            __shfl_down_sync(0xffffffffu, correction, step, score_lanes);
        if (lane < step) {
            add_compensated(other_sum, sum, correction);
            correction += other_correction;
        }
    }
    if (lane == 0 && offset < batch) {
        const double total = sum + correction;
        scores[j * static_cast<long long>(batch) + offset] = j < k ? total / scale[j] : total;
    }
}

extern "C" __global__ void row_scores(
    const double* x, const double* residual, const double* scale, const int* kept,
    long long n, int k, long long first, int batch, double* scores) {
    const long long offset = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (offset >= batch)
        return;
    const long long i = first + offset;
    const int j = blockIdx.y;
    const double u = residual[i];
    scores[j * static_cast<long long>(batch) + offset] =
        j < k ? (x[kept[j] * n + i] / scale[j]) * u : u;
}

extern "C" __global__ void recovered_constant(
    const double* origins, const double* offsets, const int* kept, const double* beta,
    int k, double* output) {
    double hi = origins[0];
    double lo = offsets[0];
    for (int j = 0; j < k; ++j) {
        const int col = kept[j] + 1;
        const double high_product = origins[col] * beta[j];
        const double low_product = offsets[col] * beta[j];
        add_compensated(-high_product, hi, lo);
        add_compensated(-low_product, hi, lo);
        add_compensated(-__fma_rn(origins[col], beta[j], -high_product), hi, lo);
        add_compensated(-__fma_rn(offsets[col], beta[j], -low_product), hi, lo);
    }
    *output = hi + lo;
}
