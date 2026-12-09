#pragma once

#include <algorithm>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

// The Python owner keeps these views and the current CUDA stream alive.
struct RgpuGroups {
    const int* codes;
    const int* indices;
    const int* indptr;
    const int* tile_ptr;
    const int2* tiles;
    int levels;
    int tile_count;
};

struct RgpuAbsorption {
    double abs_residual_rel;
    double fe_moments_rel;
    double schur_residual_rel;
    int iterations;
    int refinements;
    int certified;
    double fe_moments_within_rel;
    int input_range_lost;
};

namespace rgpu {

constexpr int threads = 256;
constexpr int tile_size = 256;

inline int blocks(int size, int work_per_block = threads) {
    return std::min(8192, 1 + (size - 1) / work_per_block);
}

template<class T>
class Buffer {
public:
    explicit Buffer(cudaStream_t stream) : stream_(stream) {}
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { if (data) cudaFreeAsync(data, stream_); }

    cudaError_t allocate(std::size_t count) {
        return cudaMallocAsync(reinterpret_cast<void**>(&data), count * sizeof(T), stream_);
    }

    T* data = nullptr;

private:
    cudaStream_t stream_;
};

template<class T>
cudaError_t read_scalar(const T* device, T* host, cudaStream_t stream) {
    const auto rc = cudaMemcpyAsync(host, device, sizeof(T), cudaMemcpyDeviceToHost, stream);
    return rc == cudaSuccess ? cudaStreamSynchronize(stream) : rc;
}

template<class Call>
cudaError_t with_workspace(cudaStream_t stream, Call call) {
    std::size_t bytes = 0;
    auto rc = call(nullptr, bytes);
    if (rc != cudaSuccess) return rc;
    Buffer<char> scratch(stream);
    rc = scratch.allocate(std::max<std::size_t>(1, bytes));
    return rc == cudaSuccess ? call(scratch.data, bytes) : rc;
}

} // namespace rgpu

#define RGPU_TRY(call)                            \
    do {                                          \
        const cudaError_t status = (call);         \
        if (status != cudaSuccess) return status; \
    } while (false)

#define RGPU_GRID_LOOP(index, size)                                             \
    for (std::int64_t index = blockIdx.x * blockDim.x + threadIdx.x;             \
         index < (size); index += blockDim.x * gridDim.x)
