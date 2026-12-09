#include "xhdfe_rgpu_absorb.cuh"

#include <cub/cub.cuh>

#include <memory>
#include <vector>

namespace {

using namespace rgpu;
using Counting = cub::CountingInputIterator<int>;

__global__ void start_keep(bool* keep, const bool* selection, int n) {
    RGPU_GRID_LOOP(i, n) keep[i] = !selection || selection[i];
}

__global__ void keep_finite(bool* keep, const double* column, int n) {
    RGPU_GRID_LOOP(i, n) keep[i] = keep[i] && isfinite(column[i]);
}

__global__ void compare_selection(const bool* a, const bool* b, int n, int* differs) {
    bool different = false;
    RGPU_GRID_LOOP(i, n) different |= a[i] != b[i];
    if (__any_sync(0xffffffff, different) && (threadIdx.x & 31) == 0) atomicExch(differs, 1);
}

__global__ void compare_keys(const double* source, const int* rows, const double* captured,
                             int n, int* differs) {
    bool different = false;
    RGPU_GRID_LOOP(i, n) different |= source[rows[i]] != captured[i];
    if (__any_sync(0xffffffff, different) && (threadIdx.x & 31) == 0) atomicExch(differs, 1);
}

__global__ void gather(const double* source, const int* rows, double* target, int n) {
    RGPU_GRID_LOOP(i, n) target[i] = source[rows[i]];
}

__global__ void sort_inputs(const double* source, const int* rows, double* keys, int* order, int n) {
    RGPU_GRID_LOOP(i, n) {
        const double value = source[rows[i]];
        keys[i] = value == 0.0 ? 0.0 : value;
        order[i] = static_cast<int>(i);
    }
}

struct KeyChange {
    const double* keys;
    __device__ int operator()(int i) const { return i == 0 || keys[i] != keys[i - 1]; }
};

struct CodeChange {
    const int* codes;
    const int* indices;
    __device__ int operator()(int i) const {
        return i == 0 || codes[indices[i]] != codes[indices[i - 1]];
    }
};

template<class Predicate>
cudaError_t scan_by_index(int n, Predicate predicate, int* prefix, cudaStream_t stream) {
    using Input = cub::TransformInputIterator<int, Predicate, Counting>;
    return with_workspace(stream, [&](void* scratch, std::size_t& bytes) {
        return cub::DeviceScan::InclusiveSum(scratch, bytes, Input(Counting(0), predicate),
                                            prefix, n, stream);
    });
}

__global__ void write_ranks(const int* order, const int* inclusive, int* codes, int n) {
    RGPU_GRID_LOOP(i, n) codes[order[i]] = inclusive[i] - 1;
}

__global__ void write_ptr(const int* codes, const int* order, int* ptr, int n, int levels) {
    RGPU_GRID_LOOP(i, n) {
        const int code = codes[order[i]];
        if (i == 0 || code != codes[order[i - 1]]) ptr[code] = static_cast<int>(i);
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) ptr[levels] = n;
}

__device__ void enqueue(int row, int* removed, int* queue, int* count) {
    if (atomicCAS(removed + row, 0, 1) == 0) queue[atomicAdd(count, 1)] = row;
}

__global__ void seed(RgpuGroups group, int* degrees, int* removed, int* queue, int* count) {
    RGPU_GRID_LOOP(g, group.levels) {
        const int first = group.indptr[g];
        const int degree = group.indptr[g + 1] - first;
        degrees[g] = degree;
        if (degree == 1) enqueue(group.indices[first], removed, queue, count);
    }
}

// Each group crosses degree one at most once. Only inspect its CSR once the
// whole wave has finished, when its last row may also have been removed.
__global__ void drop_incidence(const int* queue, int size, const int* codes, int* degree,
                               int* transitions, int* transition_count) {
    RGPU_GRID_LOOP(i, size) {
        const int g = codes[queue[i]];
        const unsigned peers = __match_any_sync(__activemask(), g);
        if ((threadIdx.x & 31) == __ffs(peers) - 1) {
            const int decrement = __popc(peers);
            if (atomicSub(degree + g, decrement) - decrement == 1)
                transitions[atomicAdd(transition_count, 1)] = g;
        }
    }
}

__global__ void find_last(RgpuGroups group, const int* degree, const int* transitions,
                          const int* transition_count, int* removed, int* next, int* next_count) {
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int stride = blockDim.x * gridDim.x / 32;
    const int count = *transition_count;
    for (std::int64_t i = warp; i < count; i += stride) {
        const int g = transitions[i];
        if (degree[g] != 1) continue;
        const int end = group.indptr[g + 1];
        for (std::int64_t j = group.indptr[g]; j < end; j += 32) {
            const int row = j + lane < end ? group.indices[j + lane] : -1;
            const unsigned live = __ballot_sync(0xffffffff, row >= 0 && atomicAdd(removed + row, 0) == 0);
            if (live) {
                if (lane == __ffs(live) - 1) enqueue(row, removed, next, next_count);
                break;
            }
        }
    }
}

__global__ void make_positions(const int* removed, const int* old_rows, int* prefix,
                               bool* keep, int n) {
    RGPU_GRID_LOOP(i, n) {
        if (removed[i]) {
            keep[old_rows[i]] = false;
            prefix[i] = -1;
        } else {
            prefix[i] = static_cast<int>(i) - prefix[i];
        }
    }
}

__global__ void write_rows(const int* rows, const int* positions, int n, int* output) {
    RGPU_GRID_LOOP(i, n) {
        const int j = positions[i];
        if (j >= 0) output[j] = rows[i];
    }
}

struct Alive {
    const int* positions;
    __device__ bool operator()(int row) const { return positions[row] >= 0; }
};

__global__ void compact_codes(const int* positions, const int* prefix, int* indices,
                              int* codes, int n) {
    RGPU_GRID_LOOP(i, n) {
        const int row = positions[indices[i]];
        codes[row] = prefix[i] - 1;
        indices[i] = row;
    }
}

struct TileCount {
    const int* ptr;
    __device__ int operator()(int g) const { return 1 + (ptr[g + 1] - ptr[g] - 1) / tile_size; }
};

__global__ void tile_ranges(const int* ptr, const int* tile_ptr, int levels, int n, int2* ranges) {
    RGPU_GRID_LOOP(i, n) {
        int lo = 0;
        int hi = levels;
        while (hi - lo > 1) {
            const int middle = lo + (hi - lo) / 2;
            if (tile_ptr[middle] <= i) lo = middle;
            else hi = middle;
        }
        const int start = ptr[lo] + (static_cast<int>(i) - tile_ptr[lo]) * tile_size;
        ranges[i] = make_int2(start, start + min(tile_size, ptr[lo + 1] - start));
    }
}

} // namespace

extern "C" const char* xhdfe_rgpu_error(int code) {
    return cudaGetErrorString(static_cast<cudaError_t>(code));
}

extern "C" int xhdfe_rgpu_abs_abi() { return 2; }

extern "C" int xhdfe_rgpu_start_keep(bool* keep, const bool* selection, int n, cudaStream_t stream) {
    start_keep<<<blocks(n), threads, 0, stream>>>(keep, selection, n);
    return cudaGetLastError();
}

extern "C" int xhdfe_rgpu_keep_finite(bool* keep, const double* column, int n, cudaStream_t stream) {
    keep_finite<<<blocks(n), threads, 0, stream>>>(keep, column, n);
    return cudaGetLastError();
}

extern "C" int xhdfe_rgpu_select_rows(const bool* keep, int n, int* rows, int* count, cudaStream_t stream) {
    Buffer<int> result(stream);
    RGPU_TRY(result.allocate(1));
    RGPU_TRY(with_workspace(stream, [&](void* scratch, std::size_t& bytes) {
        return cub::DeviceSelect::Flagged(scratch, bytes, Counting(0), keep, rows, result.data, n, stream);
    }));
    return read_scalar(result.data, count, stream);
}

extern "C" int xhdfe_rgpu_equal_selection(const bool* a, const bool* b, int n, int* different,
                                          cudaStream_t stream) {
    Buffer<int> flag(stream);
    RGPU_TRY(flag.allocate(1));
    RGPU_TRY(cudaMemsetAsync(flag.data, 0, sizeof(int), stream));
    compare_selection<<<blocks(n), threads, 0, stream>>>(a, b, n, flag.data);
    RGPU_TRY(cudaGetLastError());
    return read_scalar(flag.data, different, stream);
}

extern "C" int xhdfe_rgpu_equal_keys(const double* source, const int* rows, const double* captured,
                                     int n, int* different, cudaStream_t stream) {
    Buffer<int> flag(stream);
    RGPU_TRY(flag.allocate(1));
    RGPU_TRY(cudaMemsetAsync(flag.data, 0, sizeof(int), stream));
    compare_keys<<<blocks(n), threads, 0, stream>>>(source, rows, captured, n, flag.data);
    RGPU_TRY(cudaGetLastError());
    return read_scalar(flag.data, different, stream);
}

extern "C" int xhdfe_rgpu_gather(const double* column, const int* rows, double* output, int n,
                                 cudaStream_t stream) {
    gather<<<blocks(n), threads, 0, stream>>>(column, rows, output, n);
    return cudaGetLastError();
}

extern "C" int xhdfe_rgpu_encode(const double* source, const int* rows, int n, int* codes,
                                 int* indices, int* levels, cudaStream_t stream) {
    Buffer<double> keys(stream), sorted(stream);
    Buffer<int> order(stream), prefix(stream);
    RGPU_TRY(keys.allocate(n));
    RGPU_TRY(sorted.allocate(n));
    RGPU_TRY(order.allocate(n));
    RGPU_TRY(prefix.allocate(n));
    sort_inputs<<<blocks(n), threads, 0, stream>>>(source, rows, keys.data, order.data, n);
    RGPU_TRY(cudaGetLastError());
    RGPU_TRY(with_workspace(stream, [&](void* scratch, std::size_t& bytes) {
        return cub::DeviceRadixSort::SortPairs(scratch, bytes, keys.data, sorted.data, order.data,
                                             indices, n, 0, 64, stream);
    }));
    RGPU_TRY(scan_by_index(n, KeyChange{sorted.data}, prefix.data, stream));
    write_ranks<<<blocks(n), threads, 0, stream>>>(indices, prefix.data, codes, n);
    RGPU_TRY(cudaGetLastError());
    return read_scalar(prefix.data + n - 1, levels, stream);
}

extern "C" int xhdfe_rgpu_make_ptr(const int* codes, const int* indices, int n, int levels,
                                   int* ptr, cudaStream_t stream) {
    write_ptr<<<blocks(n), threads, 0, stream>>>(codes, indices, ptr, n, levels);
    return cudaGetLastError();
}

extern "C" int xhdfe_rgpu_peel(const RgpuGroups* groups, int n_groups, const int* rows, int n,
                               bool* keep, int* positions, int* remaining, int* waves,
                               cudaStream_t stream) {
    try {
        Buffer<int> removed(stream), queue0(stream), queue1(stream), transitions(stream), control(stream);
        RGPU_TRY(removed.allocate(n));
        RGPU_TRY(queue0.allocate(n));
        RGPU_TRY(queue1.allocate(n));
        RGPU_TRY(transitions.allocate(n));
        RGPU_TRY(control.allocate(2));
        RGPU_TRY(cudaMemsetAsync(removed.data, 0, n * sizeof(int), stream));
        RGPU_TRY(cudaMemsetAsync(control.data, 0, 2 * sizeof(int), stream));
        std::vector<std::unique_ptr<Buffer<int>>> degrees;
        degrees.reserve(n_groups);
        for (int g = 0; g < n_groups; ++g) {
            auto degree = std::make_unique<Buffer<int>>(stream);
            RGPU_TRY(degree->allocate(groups[g].levels));
            seed<<<blocks(groups[g].levels), threads, 0, stream>>>(
                groups[g], degree->data, removed.data, queue0.data, control.data);
            RGPU_TRY(cudaGetLastError());
            degrees.push_back(std::move(degree));
        }
        int* queue = queue0.data;
        int* next = queue1.data;
        int size = 0;
        int total = 0;
        *waves = 0;
        RGPU_TRY(read_scalar(control.data, &size, stream));
        while (size > 0) {
            if (size > n - total) return cudaErrorInvalidValue;
            total += size;
            ++*waves;
            RGPU_TRY(cudaMemsetAsync(control.data, 0, sizeof(int), stream));
            for (int g = 0; g < n_groups; ++g) {
                RGPU_TRY(cudaMemsetAsync(control.data + 1, 0, sizeof(int), stream));
                drop_incidence<<<blocks(size), threads, 0, stream>>>(
                    queue, size, groups[g].codes, degrees[g]->data, transitions.data, control.data + 1);
                RGPU_TRY(cudaGetLastError());
                find_last<<<blocks(size, threads / 32), threads, 0, stream>>>(
                    groups[g], degrees[g]->data, transitions.data, control.data + 1,
                    removed.data, next, control.data);
                RGPU_TRY(cudaGetLastError());
            }
            RGPU_TRY(read_scalar(control.data, &size, stream));
            std::swap(queue, next);
        }
        *remaining = n - total;
        if (total > 0 && total < n) {
            RGPU_TRY(with_workspace(stream, [&](void* scratch, std::size_t& bytes) {
                return cub::DeviceScan::InclusiveSum(scratch, bytes, removed.data, positions, n, stream);
            }));
            make_positions<<<blocks(n), threads, 0, stream>>>(removed.data, rows, positions, keep, n);
            RGPU_TRY(cudaGetLastError());
        }
        return cudaSuccess;
    } catch (const std::bad_alloc&) {
        return cudaErrorMemoryAllocation;
    }
}

extern "C" int xhdfe_rgpu_compact_rows(const int* rows, const int* positions, int old_n,
                                       int* output, cudaStream_t stream) {
    write_rows<<<blocks(old_n), threads, 0, stream>>>(rows, positions, old_n, output);
    return cudaGetLastError();
}

extern "C" int xhdfe_rgpu_compact_codes(const int* old_codes, const int* old_indices,
                                        const int* positions, int old_n, int n,
                                        int* codes, int* indices, int* levels, cudaStream_t stream) {
    Buffer<int> result(stream), prefix(stream);
    RGPU_TRY(result.allocate(1));
    RGPU_TRY(prefix.allocate(n));
    RGPU_TRY(with_workspace(stream, [&](void* scratch, std::size_t& bytes) {
        return cub::DeviceSelect::If(scratch, bytes, old_indices, indices, result.data,
                                    old_n, Alive{positions}, stream);
    }));
    RGPU_TRY(scan_by_index(n, CodeChange{old_codes, indices}, prefix.data, stream));
    compact_codes<<<blocks(n), threads, 0, stream>>>(positions, prefix.data, indices, codes, n);
    RGPU_TRY(cudaGetLastError());
    return read_scalar(prefix.data + n - 1, levels, stream);
}

extern "C" int xhdfe_rgpu_tile_prefix(const int* ptr, int levels, int* prefix, int* n, cudaStream_t stream) {
    RGPU_TRY(cudaMemsetAsync(prefix, 0, sizeof(int), stream));
    RGPU_TRY(scan_by_index(levels, TileCount{ptr}, prefix + 1, stream));
    return read_scalar(prefix + levels, n, stream);
}

extern "C" int xhdfe_rgpu_make_tiles(const int* ptr, const int* tile_ptr, int levels, int n,
                                     int2* tiles, cudaStream_t stream) {
    tile_ranges<<<blocks(n), threads, 0, stream>>>(ptr, tile_ptr, levels, n, tiles);
    return cudaGetLastError();
}
