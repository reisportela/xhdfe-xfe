#ifndef READY_RESIDENT_TEST_CUDA_SUPPORT_HPP
#define READY_RESIDENT_TEST_CUDA_SUPPORT_HPP

#include <cuda_runtime.h>

#include <chrono>
#include <cstddef>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace resident_test {

using Clock = std::chrono::steady_clock;

inline double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

inline void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

inline void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

inline void identify_h100() {
    int count = 0;
    check(cudaGetDeviceCount(&count), "cudaGetDeviceCount");
    require(count > 0, "no CUDA device");
    cudaDeviceProp properties{};
    check(cudaGetDeviceProperties(&properties, 0), "cudaGetDeviceProperties");
    require(properties.major == 9 && properties.minor == 0 &&
            std::string(properties.name).find("H100") != std::string::npos, "expected an H100");
    check(cudaSetDevice(0), "cudaSetDevice");
    check(cudaFree(nullptr), "initialise CUDA context");
    std::size_t free = 0, total = 0;
    check(cudaMemGetInfo(&free, &total), "cudaMemGetInfo");
    std::printf("CUDA_PROBE count=%d name=\"%s\" sm=%d%d free_bytes=%zu total_bytes=%zu\n",
                count, properties.name, properties.major, properties.minor, free, total);
}

template<typename T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t count) {
        check(cudaMalloc(reinterpret_cast<void**>(&data_), count * sizeof(T)), "device buffer allocation");
    }
    ~DeviceBuffer() { (void)cudaFree(data_); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    T* data() const noexcept { return data_; }
private:
    T* data_ = nullptr;
};

class PinnedRows {
public:
    explicit PinnedRows(std::size_t count) {
        check(cudaMallocHost(reinterpret_cast<void**>(&data_), count * sizeof(double)), "page-locked vector allocation");
    }
    ~PinnedRows() { (void)cudaFreeHost(data_); }
    PinnedRows(const PinnedRows&) = delete;
    PinnedRows& operator=(const PinnedRows&) = delete;
    double* data() const noexcept { return data_; }
private:
    double* data_ = nullptr;
};

struct DrainStream {
    cudaStream_t stream;
    ~DrainStream() { (void)cudaStreamSynchronize(stream); }
};

struct Event {
    Event() { check(cudaEventCreate(&event), "create event"); }
    ~Event() { (void)cudaEventDestroy(event); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
    void record(cudaStream_t stream) { check(cudaEventRecord(event, stream), "record event"); }
    double until(const Event& next) const {
        float value = 0;
        check(cudaEventElapsedTime(&value, event, next.event), "read elapsed event time");
        return value;
    }
    cudaEvent_t event = nullptr;
};

}  // namespace resident_test

#endif
