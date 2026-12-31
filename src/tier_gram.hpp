#ifndef HDFE_LOCAL_TIER_GRAM_HPP
#define HDFE_LOCAL_TIER_GRAM_HPP

#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>

#include "hdfe/deterministic_parallel.hpp"
#include "post_absorb.hpp"

namespace hdfe::detail {

constexpr int kTierGramSlopes = 10;
constexpr int kTierGramFirstGroup = 6;
constexpr int kTierGramChunks = 48;
constexpr int kTierGramTile = 128;
constexpr std::array<int, kTierGramSlopes> kTierGramOrder = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};

struct TierGramChunk {
    double xx[kTierGramSlopes * (kTierGramSlopes + 1) / 2] = {};
    double xy[kTierGramSlopes] = {};
    double x[kTierGramSlopes] = {};
};

struct TierGram {
    using Chunks = std::array<TierGramChunk, kTierGramChunks>;
    static constexpr std::size_t bytes = sizeof(Chunks);

    std::unique_ptr<Chunks> parts;
    const double* y = nullptr;
    const double* x = nullptr;
    int rows = 0;
    int groups = 0;
    bool published = false;
    bool consumed = false;
#if HDFE_POST_ABSORB_ENABLED
    bool post_absorb_paired = false;
    unsigned post_absorb_fp = 0;
#endif

    void discard() noexcept { *this = TierGram{}; }

    bool begin_group(int first, int width, int n, int cols, double* const* outputs,
                     bool direct, std::size_t room) noexcept {
        const bool start = first == 0 && width == kTierGramFirstGroup;
        const bool last = first == kTierGramFirstGroup && width == cols - first;
        if (!direct || cols != 1 + kTierGramSlopes || deterministic_parallel_chunk_count(n) != kTierGramChunks ||
            (!start && !last) || !outputs || !outputs[0] || !outputs[1] || room < bytes) {
            discard();
            return false;
        }
        const auto first_x = reinterpret_cast<std::uintptr_t>(outputs[1]);
        for (int j = 1; j < cols; ++j) {
            if (reinterpret_cast<std::uintptr_t>(outputs[j]) != first_x + static_cast<std::size_t>(j - 1) * n * sizeof(double)) {
                discard();
                return false;
            }
        }
        if (start) {
            discard();
            parts.reset(new (std::nothrow) Chunks{});
            if (!parts) return false;
            rows = n;
            y = outputs[0];
            x = outputs[1];
            return true;
        }
        if (parts && groups == 1 && rows == n && outputs[0] == y && outputs[1] == x) return true;
        discard();
        return false;
    }

    void finish_group() noexcept { ++groups; }

    void publish(bool certified) noexcept {
        if (certified && parts && groups == 2) published = true;
        else discard();
    }

    bool take(int n, int chunks, const double* yy, const double* xx) noexcept {
        if (!published || consumed || groups != 2 || !parts || n != rows || chunks != kTierGramChunks ||
            yy != y || xx != x) return false;
        consumed = true;
        return true;
    }
};

inline bool tier_gram_same_word(double a, double b) noexcept {
    std::uint64_t first, second;
    std::memcpy(&first, &a, sizeof(first));
    std::memcpy(&second, &b, sizeof(second));
    return first == second && (first & UINT64_C(0x7ff0000000000000)) != UINT64_C(0x7ff0000000000000);
}

template <int First, int Last>
XHDFE_EXACT_FP inline void accumulate_tier_gram(int begin, int end, double* const* column,
                                              TierGramChunk& part) {
    XHDFE_EXACT_FP_BODY
    for (int i = begin; i < end; ++i) {
        double x[Last];
        for (int j = 0; j < Last; ++j) x[j] = column[j + 1][i];
        const double y = column[0][i];
        for (int j = First; j < Last; ++j) {
            part.x[j] += x[j];
            part.xy[j] += x[j] * y;
            double* lower = part.xx + j * (j + 1) / 2;
            for (int k = 0; k <= j; ++k) lower[k] += x[j] * x[k];
        }
    }
}

}  // namespace hdfe::detail

#endif
