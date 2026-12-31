#pragma once

#include "tier_raw_stats.hpp"
#include <cfloat>

#if defined(XHDFE_RAW_SCAN) && defined(XHDFE_TIER_RAW_STATS) && defined(HDFE_USE_OPENMP) && \
    defined(XHDFE_X87_PRECISION_CONTROL) && defined(_WIN64) && defined(__x86_64__) && \
    defined(__GNUC__) && !defined(__clang__) && __GNUC__ == 13 && __GNUC_MINOR__ == 2 && \
    LDBL_MANT_DIG == 64 && LDBL_MAX_EXP == 16384
#define HDFE_LOCAL_RAW_SCAN_ENABLED 1
#include <emmintrin.h>
#else
#define HDFE_LOCAL_RAW_SCAN_ENABLED 0
#endif

namespace hdfe::detail {

struct RawScanPartials {
    std::array<std::array<long double, kRawChunks>, kRawColumns> means{};
    std::array<long double, kRawChunks> counts{};
    std::array<std::array<double, kRawChunks>, kRawColumns> norms{}, sums{};
    long double serial_y = 0.0L;
};

#if HDFE_LOCAL_RAW_SCAN_ENABLED

inline bool raw_scan_same_extended(const long double& a, const long double& b) noexcept {
    static_assert(sizeof(long double) >= 10);
    std::uint16_t exponent;
    std::memcpy(&exponent, reinterpret_cast<const unsigned char*>(&a) + 8, 2);
    return (exponent & 0x7fffu) != 0x7fffu && std::memcmp(&a, &b, 10) == 0;
}

// The frozen GCC 13.2 raw_squares and raw_sum both accumulate pairs in a
// single SSE2 accumulator. The seven-pair unroll prefix starts with a load
// instead of adding to +0. Preserve this detail, the horizontal addition,
// and the scalar remainder (including signed zeros and denormals).
__attribute__((noipa)) inline void raw_scan_pair(const double* values, int begin, int end,
                                                double& norm, double& sum) {
    const int pairs = (end - begin) / 2;
    const int paired_end = begin + 2 * pairs;
    int i = begin;
    __m128d sx = _mm_setzero_pd();
    __m128d ss = _mm_setzero_pd();
    if ((pairs & 7) == 7) {
        sx = _mm_loadu_pd(values + i);
        ss = sx;
        __asm__("mulpd %1,%0" : "+x"(ss) : "x"(sx));
        i += 2;
    }
    for (; i < paired_end; i += 2) {
        const __m128d value = _mm_loadu_pd(values + i);
        __m128d square = value;
        __asm__("mulpd %1,%0" : "+x"(square) : "x"(value));
        __asm__("addpd %1,%0" : "+x"(ss) : "x"(square));
        __asm__("addpd %1,%0" : "+x"(sx) : "x"(value));
    }
    if (pairs) {
        const __m128d high_ss = _mm_unpackhi_pd(ss, ss);
        __m128d high_sx = _mm_unpackhi_pd(sx, sx);
        __asm__("addsd %1,%0" : "+x"(ss) : "x"(high_ss));
        __asm__("addsd %1,%0" : "+x"(high_sx) : "x"(sx));
        sx = high_sx;
    }
    if (i < end) {
        const __m128d value = _mm_load_sd(values + i);
        __m128d square = value;
        __asm__("mulsd %1,%0" : "+x"(square) : "x"(value));
        __asm__("addsd %1,%0" : "+x"(ss) : "x"(square));
        __asm__("addsd %1,%0" : "+x"(sx) : "x"(value));
    }
    norm = _mm_cvtsd_f64(ss);
    sum = _mm_cvtsd_f64(sx);
}

template <class Kahan>
__attribute__((noipa)) bool raw_scan_chunk(const double* values, int begin, int end,
                                          long double& mean_term, double& norm, double& sum) {
    Kahan block;
    if (!raw_validated_mean(values, begin, end, block)) return false;
    mean_term = block.sum;
    raw_scan_pair(values, begin, end, norm, sum);
    return true;
}

template <class Kahan>
__attribute__((noipa)) bool raw_scan_serial(const double* values, int n, long double& result) {
    Kahan serial;
    // Keep the original addition to the initial +0 in the serial pass, even
    // if GCC elides the first addition for an accumulator known to be zero.
    __asm__ __volatile__("" : "+t"(serial.sum));
    if (!raw_validated_mean(values, 0, n, serial)) return false;
    result = serial.sum;
    return true;
}

#endif
} // namespace hdfe::detail
