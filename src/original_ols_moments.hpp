#pragma once

#include "hdfe/deterministic_parallel.hpp"

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cfloat>
#include <vector>

#ifdef XHDFE_TEST_ORIGINAL_NORMAL_SHADOW
#include <cstdint>
#include <cstring>
#endif

// This experiment is qualified with the GNU x87 long-double representation
// and arithmetic. The reference loop serves all other targets.
#if defined(__linux__) && defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__) && \
    !defined(__INTEL_COMPILER) && !defined(__INTEL_LLVM_COMPILER) && !defined(__NVCOMPILER) && \
    !defined(__PGI) && !defined(__CUDACC__) && LDBL_MANT_DIG == 64 && LDBL_MAX_EXP == 16384 && \
    __SIZEOF_LONG_DOUBLE__ == 16 && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
#define XHDFE_ORIGINAL_OLS_TILING_X87 1
#else
#define XHDFE_ORIGINAL_OLS_TILING_X87 0
#endif

#if XHDFE_ORIGINAL_OLS_TILING_X87
namespace hdfe::detail {

struct OriginalOlsMomentInput {
    const double* y;
    const double* X;
    const double* within_y;
    const double* within_X;
    const double* coefficients;
    const double* residuals;
    const int* kept;
    Eigen::Index x_stride;
    Eigen::Index within_stride;
    Eigen::Index within_columns;
    int p;
};

// The exact-FP attribute prevents GCC from inlining the Eigen accessors and
// std::abs(long double). Resolve the views before entering this kernel.
XHDFE_EXACT_FP
inline void collect_original_ols_block_tiled_raw(
    const OriginalOlsMomentInput& f, int first, int end, long double* out) {
    XHDFE_EXACT_FP_BODY
    // 2 KiB of long-double scratch on the qualified target. Each output
    // continues its row-ordered sum through every tile in this block.
    constexpr int tile_rows = 128;
    std::array<long double, tile_rows> formation;
    long double yy = out[4*f.p];
    for (int tile_first = first; tile_first < end;) {
        const int rows = std::min(tile_rows, end - tile_first);
        for (int row = 0; row < rows; ++row) {
            const int i = tile_first + row;
            long double scale = __builtin_fabsl(static_cast<long double>(f.within_y[i]));
            for (Eigen::Index j = 0; j < f.within_columns; ++j)
                scale += __builtin_fabsl(static_cast<long double>(f.within_X[j*f.within_stride+i]) *
                                          f.coefficients[j]);
            formation[row] = scale;
            yy += static_cast<long double>(f.y[i])*f.y[i];
        }
        for (int j = 0; j < f.p; ++j) {
            const double* const column = f.X + static_cast<Eigen::Index>(f.kept[j])*f.x_stride + tile_first;
            const double* const residuals = f.residuals + tile_first;
            long double* const moments = out + 4*j;
            long double xu = moments[0];
            long double xx = moments[1];
            long double abs_xu = moments[2];
            long double abs_x_formation = moments[3];
            for (int row = 0; row < rows; ++row) {
                const long double x = column[row];
                const long double u = residuals[row];
                xu += x*u;
                xx += x*x;
                abs_xu += __builtin_fabsl(x*u);
                abs_x_formation += __builtin_fabsl(x)*formation[row];
            }
            moments[0] = xu;
            moments[1] = xx;
            moments[2] = abs_xu;
            moments[3] = abs_x_formation;
        }
        tile_first += rows;
    }
    out[4*f.p] = yy;
}

inline void collect_original_ols_block_tiled(
    const Eigen::Ref<const Eigen::VectorXd>& y,
    const Eigen::Ref<const Eigen::MatrixXd>& X,
    const Eigen::Ref<const Eigen::VectorXd>& within_y,
    const Eigen::Ref<const Eigen::MatrixXd>& within_X,
    const std::vector<int>& kept,
    const Eigen::VectorXd& coefficients, const Eigen::VectorXd& residuals,
    int first, int end, long double* out) {
    const OriginalOlsMomentInput view{y.data(), X.data(), within_y.data(), within_X.data(), coefficients.data(),
                                     residuals.data(), kept.data(), X.outerStride(), within_X.outerStride(),
                                     within_X.cols(), static_cast<int>(kept.size())};
    collect_original_ols_block_tiled_raw(view, first, end, out);
}

#ifdef XHDFE_TEST_ORIGINAL_NORMAL_SHADOW
inline bool same_original_ols_moment_bits(const long double& first, const long double& second) {
    // The last six bytes are ABI padding. The first ten include the sign.
    return std::memcmp(&first, &second, 10) == 0;
}

inline std::uint64_t original_ols_moment_digest(const std::vector<long double>& values) noexcept {
    std::uint64_t digest = 14695981039346656037ULL;
    for (const auto& value : values) {
        const auto* bytes = reinterpret_cast<const unsigned char*>(&value);
        for (int i = 0; i < 10; ++i) {
            digest ^= bytes[i];
            digest *= 1099511628211ULL;
        }
    }
    return digest;
}
#endif

}  // namespace hdfe::detail
#endif
