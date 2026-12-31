// Included inside reduced_pcg::internal, after the reference periodic kernels.
#ifndef HDFE_LOCAL_PERIODIC_FIVE_HPP
#define HDFE_LOCAL_PERIODIC_FIVE_HPP

template <int W>
RPCG_EXACT_FP inline void periodic_five_rows(const double* const (&rows)[5], int count, double* dst) {
    RPCG_EXACT_FP_BODY
    constexpr int width = W == 1 ? 1 : 2;
    using Row = typename LaneRow<width>::type;
    const int repeats = count / 5;
    const int tail = count % 5;
    // A pair's five values fit in the registers of the portable x86-64
    // build. Lanes are independent; every lane keeps each original addition.
    for (int w = 0; w < W; w += width) {
        const Row a = *reinterpret_cast<const Row*>(rows[0] + w);
        const Row b = *reinterpret_cast<const Row*>(rows[1] + w);
        const Row c = *reinterpret_cast<const Row*>(rows[2] + w);
        const Row d = *reinterpret_cast<const Row*>(rows[3] + w);
        const Row e = *reinterpret_cast<const Row*>(rows[4] + w);
        Row acc = {};
        for (int k = 0; k < repeats; ++k) {
            acc += a;
            acc += b;
            acc += c;
            acc += d;
            acc += e;
        }
        if (tail >= 1) acc += a;
        if (tail >= 2) acc += b;
        if (tail >= 3) acc += c;
        if (tail >= 4) acc += d;
        std::memcpy(dst + w, &acc, sizeof(Row));
    }
}

template <int W>
RPCG_EXACT_FP inline void periodic_large_five(const Geometry& g, const Transpose& t, const double* centres,
                                            int e0, int e1, double* dst) {
    RPCG_EXACT_FP_BODY
    const int q = g.small_levels;
    const auto* const short_code = t.other[g.small_list[0]].data();
    const double* rows[5];
    // exact_incidence_period has verified five entries in the first period
    // of every nonempty item and the whole repeated sequence, including tail.
    for (int j = 0; j < 5; ++j)
        rows[j] = centres + (static_cast<std::size_t>(t.seg[e0 + j]) * q + short_code[e0 + j]) * W;
    periodic_five_rows<W>(rows, e1 - e0, dst);
}

#endif
