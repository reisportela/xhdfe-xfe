// Included in the joint factor with the certified band geometry.
struct KernelProjection {
    int firms = 0, classes = 0;
    std::vector<unsigned char> coordinate;
    std::vector<double> diagonal;
    long double inv_sum[kBandCalendar] = {}, share_year[kBandCalendar] = {};
    long double schur = 0.0L, inverse_delta = 0.0L;

    RPCG_EXACT_FP bool prepare(const internal::Geometry& g, const BandPlan& band, double delta) {
        RPCG_EXACT_FP_BODY
        firms = g.offset[1];
        classes = band.step;
        if (classes < 1 || classes >= band.q || !(delta > 0) || !internal::finite(delta)) return false;
        coordinate.resize(g.m);
        diagonal.assign(g.diag.data(), g.diag.data() + g.m);
        long double firm[kBandCalendar] = {}, year[kBandCalendar] = {};
        for (int i = 0; i < g.m; ++i) {
            if (!(diagonal[i] > 0.0) || !internal::finite(diagonal[i])) return false;
            const int j = (i < firms ? band.position[i] : i - firms) % classes;
            coordinate[i] = static_cast<unsigned char>(j);
            (i < firms ? firm[j] : year[j]) += diagonal[i];
        }
        for (int j = 0; j < classes; ++j) {
            if (!(firm[j] > 0 && year[j] > 0)) return false;
            const long double total = firm[j] + year[j];
            inv_sum[j] = 1.0L / total;
            share_year[j] = year[j] / total;
            schur += firm[j] * share_year[j];
        }
        inverse_delta = 1.0L / delta;
        return schur > 0.0L && internal::finite(static_cast<double>(schur)) &&
            internal::finite(static_cast<double>(inverse_delta));
    }

    template <int W>
    RPCG_EXACT_FP void solve_arrow(long double (&b)[kBandCalendar][W]) const {
        RPCG_EXACT_FP_BODY
        for (int w = 0; w < W; ++w) {
            long double year = b[classes][w];
            for (int j = 0; j < classes; ++j) year += share_year[j] * b[j][w];
            year /= schur;
            for (int j = 0; j < classes; ++j) b[j][w] = inv_sum[j] * b[j][w] + share_year[j] * year;
            b[classes][w] = year;
        }
    }
};

inline u64 kernel_solve_units(u64 lanes, u64 levels, u64 classes) {
    return smul(lanes, sadd(smul(16, levels), smul(12, classes + 1)));
}

inline u64 kernel_storage_bytes(u64 levels) {
    return sadd(sizeof(KernelProjection), smul(levels, sizeof(double) + sizeof(unsigned char)));
}

inline u64 kernel_stack_bytes(u64 lanes) {
    return sadd(256, smul(smul(2 * kBandCalendar, lanes), sizeof(long double)));
}

template <int W, bool Weighted>
RPCG_EXACT_FP void kernel_coefficients(const KernelProjection& plan, const double* r, const bool* active,
                                     long double (&coef)[kBandCalendar][W]) {
    RPCG_EXACT_FP_BODY
    for (int i = 0; i < plan.firms; ++i) {
        const int c = plan.coordinate[i];
        const std::size_t base = static_cast<std::size_t>(i) * W;
        const long double weight = Weighted ? plan.diagonal[i] : 1.0L;
        for (int w = 0; w < W; ++w)
            if (active[w]) coef[c][w] += weight * r[base + w];
    }
    for (int i = plan.firms; i < static_cast<int>(plan.coordinate.size()); ++i) {
        const int c = plan.coordinate[i];
        const std::size_t base = static_cast<std::size_t>(i) * W;
        const long double weight = Weighted ? plan.diagonal[i] : 1.0L;
        for (int w = 0; w < W; ++w) {
            if (!active[w]) continue;
            const long double value = weight * r[base + w];
            coef[c][w] -= value;
            coef[plan.classes][w] += value;
        }
    }
    plan.solve_arrow<W>(coef);
}

template <int W>
RPCG_EXACT_FP inline long double kernel_row(const KernelProjection& plan, int i, int w,
                                           const long double (&coef)[kBandCalendar][W]) {
    RPCG_EXACT_FP_BODY
    const long double base = coef[plan.coordinate[i]][w];
    return i < plan.firms ? base : coef[plan.classes][w] - base;
}
