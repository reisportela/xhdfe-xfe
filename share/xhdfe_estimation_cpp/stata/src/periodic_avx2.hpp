// Included in the joint recurrence after its portable periodic kernels.
#ifndef HDFE_LOCAL_PERIODIC_AVX2_HPP
#define HDFE_LOCAL_PERIODIC_AVX2_HPP

#define RPCG_AVX2_FP __attribute__((target("avx2,no-fma"))) RPCG_EXACT_FP
#define RPCG_AVX2_INLINE RPCG_AVX2_FP __attribute__((always_inline)) inline

inline bool periodic_avx2_supported() noexcept {
    unsigned eax, ebx, ecx, edx;
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx) ||
        (ecx & ((1u << 27) | (1u << 28))) != ((1u << 27) | (1u << 28))) return false;
    unsigned xcr0, high;
    __asm__ volatile("xgetbv" : "=a"(xcr0), "=d"(high) : "c"(0));
    if ((xcr0 & 6u) != 6u) return false;
    return __get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx) && (ebx & (1u << 5));
}

struct PeriodicAvx2Dispatch {
    bool supported = false;
    bool disabled = false;

    bool enabled(bool scope, bool compatible, int lanes, int first, int width) const noexcept {
        return supported && !disabled && scope && compatible && lanes == 8 &&
            ((first == 0 && width == 6) || (first == 6 && width == 5));
    }
};

inline PeriodicAvx2Dispatch periodic_avx2_dispatch() noexcept {
    const char* value = std::getenv("XHDFE_PERIODIC_AVX2_DISABLE");
    return {periodic_avx2_supported(), value && std::strcmp(value, "1") == 0};
}

RPCG_AVX2_INLINE void avx2_residual_column(const double* col, double* res, int i, int destination,
                                          double hi, double small, __m256d s) {
    const __m256d v = _mm256_loadu_pd(col + i);
    const __m256d d = _mm256_sub_pd(_mm256_sub_pd(v, _mm256_set1_pd(hi)),
                                   _mm256_add_pd(_mm256_set1_pd(small), s));
    _mm256_storeu_pd(res + destination, d);
}

// Transpose four rows of the eight-lane cached sums into contiguous row
// vectors for the column-major inputs and outputs. No horizontal reduction.
template <int Width, bool Local = false>
RPCG_AVX2_FP int periodic_residual_rows_avx2(const PeriodicResidualLayout& layout, int begin, int end,
                                             const double* scratch, const double* vbar, const double* corr,
                                             const double* const* col, double* const* res) {
    static_assert(Width == 5 || Width == 6);
    constexpr int W = 8;
    int segment = begin / layout.rows;
    int within = begin % layout.rows;
    int profile = segment % layout.period;
    int vectors = 0;
    for (int i = begin; i < end;) {
        const int count = std::min(end - i, layout.rows - within);
        const double* hi = vbar + static_cast<std::size_t>(segment) * W;
        const double* small = corr + static_cast<std::size_t>(segment) * W;
        const double* s = scratch + static_cast<std::size_t>(profile * layout.rows + within) * W;
        const int tail = i + count;
        const int vector_end = tail - count % 4;
        vectors += count / 4;
        for (; i < vector_end; i += 4, s += 4 * W) {
            const int destination = Local ? i - begin : i;
            const __m256d a = _mm256_loadu_pd(s);
            const __m256d b = _mm256_loadu_pd(s + W);
            const __m256d c = _mm256_loadu_pd(s + 2 * W);
            const __m256d d = _mm256_loadu_pd(s + 3 * W);
            const __m256d lo01 = _mm256_unpacklo_pd(a, b), hi01 = _mm256_unpackhi_pd(a, b);
            const __m256d lo23 = _mm256_unpacklo_pd(c, d), hi23 = _mm256_unpackhi_pd(c, d);
            avx2_residual_column(col[0], res[0], i, destination, hi[0], small[0], _mm256_permute2f128_pd(lo01, lo23, 0x20));
            avx2_residual_column(col[1], res[1], i, destination, hi[1], small[1], _mm256_permute2f128_pd(hi01, hi23, 0x20));
            avx2_residual_column(col[2], res[2], i, destination, hi[2], small[2], _mm256_permute2f128_pd(lo01, lo23, 0x31));
            avx2_residual_column(col[3], res[3], i, destination, hi[3], small[3], _mm256_permute2f128_pd(hi01, hi23, 0x31));
            avx2_residual_column(col[4], res[4], i, destination, hi[4], small[4], _mm256_setr_pd(s[4], s[W + 4], s[2 * W + 4], s[3 * W + 4]));
            if constexpr (Width == 6)
                avx2_residual_column(col[5], res[5], i, destination, hi[5], small[5], _mm256_setr_pd(s[5], s[W + 5], s[2 * W + 5], s[3 * W + 5]));
        }
        for (; i < tail; ++i, s += W)
            for (int w = 0; w < Width; ++w) res[w][Local ? i - begin : i] = (col[w][i] - hi[w]) - (small[w] + s[w]);
        within = 0;
        ++segment;
        if (++profile == layout.period) profile = 0;
    }
    return vectors;
}

// Pack the independent products for one regressor as xy followed by its
// lower triangle. Padded lanes have both operands cleared before multiplication.
template <int Valid>
RPCG_AVX2_INLINE __m256d avx2_gram_add(__m256d acc, __m256d x, __m256d factor) {
    static_assert(Valid >= 1 && Valid <= 4);
    if constexpr (Valid < 4) {
        const __m256d mask = _mm256_castsi256_pd(_mm256_setr_epi64x(
            -1, Valid >= 2 ? -1 : 0, Valid >= 3 ? -1 : 0, 0));
        x = _mm256_and_pd(x, mask);
        factor = _mm256_and_pd(factor, mask);
    }
    return _mm256_add_pd(acc, _mm256_mul_pd(x, factor));
}

template <int J>
struct Avx2GramRow {
    static constexpr int terms = J + 2;
    __m256d first, second, third;

    RPCG_AVX2_INLINE void load(const hdfe::detail::TierGramChunk& part) {
        double packed[12] = {};
        packed[0] = part.xy[J];
        std::memcpy(packed + 1, part.xx + J * (J + 1) / 2, (J + 1) * sizeof(double));
        first = _mm256_loadu_pd(packed);
        if constexpr (terms > 4) second = _mm256_loadu_pd(packed + 4);
        if constexpr (terms > 8) third = _mm256_loadu_pd(packed + 8);
    }

    RPCG_AVX2_INLINE void add(double value, __m256d factors0, __m256d factors1, __m256d factors2) {
        const __m256d x = _mm256_set1_pd(value);
        first = avx2_gram_add<(terms < 4 ? terms : 4)>(first, x, factors0);
        if constexpr (terms > 4) second = avx2_gram_add<(terms < 8 ? terms - 4 : 4)>(second, x, factors1);
        if constexpr (terms > 8) third = avx2_gram_add<terms - 8>(third, x, factors2);
    }

    RPCG_AVX2_INLINE void store(hdfe::detail::TierGramChunk& part) const {
        double packed[12];
        _mm256_storeu_pd(packed, first);
        if constexpr (terms > 4) _mm256_storeu_pd(packed + 4, second);
        if constexpr (terms > 8) _mm256_storeu_pd(packed + 8, third);
        part.xy[J] = packed[0];
        std::memcpy(part.xx + J * (J + 1) / 2, packed + 1, (J + 1) * sizeof(double));
    }
};

template <int First>
RPCG_AVX2_FP void accumulate_avx2_gram(int begin, int end, double* const* column,
                                      hdfe::detail::TierGramChunk& part) {
    static_assert(First == 0 || First == 5);
    constexpr int Last = First + 5;
    Avx2GramRow<First> a;
    Avx2GramRow<First + 1> b;
    Avx2GramRow<First + 2> c;
    Avx2GramRow<First + 3> d;
    Avx2GramRow<First + 4> e;
    a.load(part); b.load(part); c.load(part); d.load(part); e.load(part);
    __m256d sum = _mm256_loadu_pd(part.x + First);
    double last_sum = part.x[First + 4];
    for (int i = begin; i < end; ++i) {
        double x[Last];
        for (int j = 0; j < Last; ++j) x[j] = column[j + 1][i];
        const __m256d factors0 = _mm256_setr_pd(column[0][i], x[0], x[1], x[2]);
        __m256d factors1, factors2;
        if constexpr (First == 0) {
            // x6..x10 have not been residualized yet.
            factors1 = _mm256_setr_pd(x[3], x[4], 0.0, 0.0);
            factors2 = _mm256_setzero_pd();
        } else {
            factors1 = _mm256_setr_pd(x[3], x[4], x[5], x[6]);
            factors2 = _mm256_setr_pd(x[7], x[8], x[9], 0.0);
        }
        a.add(x[First], factors0, factors1, factors2);
        b.add(x[First + 1], factors0, factors1, factors2);
        c.add(x[First + 2], factors0, factors1, factors2);
        d.add(x[First + 3], factors0, factors1, factors2);
        e.add(x[First + 4], factors0, factors1, factors2);
        sum = _mm256_add_pd(sum, _mm256_setr_pd(x[First], x[First + 1], x[First + 2], x[First + 3]));
        last_sum += x[First + 4];
    }
    a.store(part); b.store(part); c.store(part); d.store(part); e.store(part);
    _mm256_storeu_pd(part.x + First, sum);
    part.x[First + 4] = last_sum;
}

// Audit the exact previous periodic function on the same tile, retaining the
// actual AVX2 outputs for the Gram and downstream certificate.
template <int W>
PeriodicResidualWords audit_avx2_periodic_rows(const PeriodicResidualLayout& layout, int begin, int end,
                                               const double* scratch, const double* vbar, const double* corr,
                                               const double* const* col, double* const* res, int width) {
    const int size = end - begin;
    double actual[W][hdfe::detail::kTierGramTile];
    for (int w = 0; w < width; ++w) std::memcpy(actual[w], res[w] + begin, static_cast<std::size_t>(size) * sizeof(double));
    periodic_residual_rows<W>(layout, begin, end, scratch, vbar, corr, col, res, width);
    PeriodicResidualWords check;
    for (int w = 0; w < width; ++w) {
        check.words += size;
        check.mismatches += verification_word_mismatches(actual[w], res[w] + begin, size);
        std::memcpy(res[w] + begin, actual[w], static_cast<std::size_t>(size) * sizeof(double));
    }
    return check;
}

inline PeriodicResidualWords audit_avx2_gram(int first, const hdfe::detail::TierGramChunk& actual,
                                              const hdfe::detail::TierGramChunk& reference) {
    const int lower = first * (first + 1) / 2, end = (first + 5) * (first + 6) / 2;
    PeriodicResidualWords check;
    check.words = 10 + end - lower;
    check.mismatches = verification_word_mismatches(actual.x + first, reference.x + first, 5) +
        verification_word_mismatches(actual.xy + first, reference.xy + first, 5) +
        verification_word_mismatches(actual.xx + lower, reference.xx + lower, end - lower);
    return check;
}

#endif
