// Included in reduced_pcg::internal. For a strongly affine within column,
// choose a starting coordinate in the short effect. The solution remains z
// during the recurrence; x = a + z is used for the original norm and recovery.
// The component projection is Q = I - D C (C'DC)^-1 C', with C the separate
// component indicators of each remaining effect and D the reduced diagonal.
struct ReducedOriginPlan {
    struct Moments {
        long double cross = 0.0L, short2 = 0.0L, within2 = 0.0L, max_abs = 0.0L;
    };

    struct Column {
        std::vector<double> origin, rhs;
        double shifted_w2 = 0.0;
    };

    int start = 0, end = 0, selected = 0;
    std::size_t bytes = 0;
    bool trace = false;
    const Column* active[8] = {};
    bool shifted_group = false;
    std::vector<Column> columns;
    std::vector<int> component;
    std::vector<long double> mass, sum;
    std::vector<double> direction, physical;

    static int root(std::vector<int>& parent, int i) noexcept {
        while (parent[i] != i) {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        return i;
    }

    static void join(std::vector<int>& parent, std::vector<int>& size, int a, int b) noexcept {
        a = root(parent, a);
        b = root(parent, b);
        if (a == b) return;
        if (size[a] < size[b]) std::swap(a, b);
        parent[b] = a;
        size[a] += size[b];
    }

    // Both moments are within the eliminated effect; offsets of individual
    // segments and the sign of the affine trend have no bearing on the fit.
    static RPCG_EXACT_FP Moments moments_part(const Geometry& g, const int* codes,
                                               const double* v, int lo, int hi) {
        RPCG_EXACT_FP_BODY
        Moments out;
        for (int l = lo; l < hi; ++l) {
            const int begin = g.row_ptr[l], end = g.row_ptr[l + 1];
            if (begin == end) continue;
            const int t0 = codes[begin];
            const long double v0 = static_cast<long double>(v[begin]);
            long double t = 0.0L, y = 0.0L, tt = 0.0L, ty = 0.0L, yy = 0.0L;
            for (int i = begin; i < end; ++i) {
                const long double dt = codes[i] - t0;
                const long double dv = static_cast<long double>(v[i]) - v0;
                t += dt;
                y += dv;
                tt += dt * dt;
                ty += dt * dv;
                yy += dv * dv;
                out.max_abs = std::max(out.max_abs, std::fabs(static_cast<long double>(v[i])));
            }
            const long double n = end - begin;
            out.cross += ty - t * y / n;
            out.short2 += tt - t * t / n;
            out.within2 += yy - y * y / n;
        }
        return out;
    }

    // Form D2' M1 (v - D2 a) from the rows in their original segment order.
    static RPCG_EXACT_FP long double shifted_part(const Geometry& g, const int* codes, const double* v,
                                                  const double* origin, int lo, int hi, long double* acc) {
        RPCG_EXACT_FP_BODY
        long double square = 0.0L;
        for (int l = lo; l < hi; ++l) {
            const int begin = g.row_ptr[l], end = g.row_ptr[l + 1];
            if (begin == end) continue;
            const long double v0 = static_cast<long double>(v[begin]);
            const long double a0 = static_cast<long double>(origin[codes[begin]]);
            long double sum = 0.0L;
            for (int i = begin; i < end; ++i)
                sum += (static_cast<long double>(v[i]) - v0) - (static_cast<long double>(origin[codes[i]]) - a0);
            const long double mean = sum / (end - begin);
            for (int i = begin; i < end; ++i) {
                const long double d = ((static_cast<long double>(v[i]) - v0) -
                    (static_cast<long double>(origin[codes[i]]) - a0)) - mean;
                acc[g.offset[0] + g.cc[0][i]] += d;
                acc[g.offset[1] + g.cc[1][i]] += d;
                square += d * d;
            }
        }
        return square;
    }

    // An acceleration gate: the affine component should remove at least
    // 63/64 of the eliminated-effect residual sum of squares. This is a
    // dimensionless signal-strength screen, independent of solver tolerances.
    // The existing span threshold is used only to avoid preparing trivial
    // columns; the original lane decision still takes precedence.
    static RPCG_EXACT_FP bool promising(const Moments& moments, int n, double btol, long double& slope) {
        RPCG_EXACT_FP_BODY
        if (!(moments.short2 > 0.0L) || !(moments.within2 > 0.0L) ||
            !finite(static_cast<double>(moments.short2)) || !finite(static_cast<double>(moments.within2)) ||
            !finite(static_cast<double>(moments.cross)) || !finite(static_cast<double>(moments.max_abs))) return false;
        if (!(std::sqrt(moments.within2) > 2.0L * btol * std::sqrt(static_cast<long double>(n)) * moments.max_abs))
            return false;
        slope = moments.cross / moments.short2;
        return finite(static_cast<double>(slope)) && slope * moments.cross >= (63.0L / 64.0L) * moments.within2;
    }

    template <class T>
    static std::size_t storage(const std::vector<T>& values) noexcept {
        return values.capacity() * sizeof(T) + (values.capacity() > 0 ? 64U : 0U);
    }

    RPCG_EXACT_FP bool prepare(const Problem& p, const Geometry& g, const Team& team,
                               const Config& cfg, int lanes, std::size_t room) {
        RPCG_EXACT_FP_BODY
        trace = cfg.origin_trace;
        if (g.nb != 2 || !g.sorted || g.merged || g.mult || g.C != p.n || g.L_op == 0 ||
            g.large[0] == g.large[1] || cfg.threads < 2 || lanes < 1 || lanes > 8) return false;
        const int short_pos = g.large[0] ? 1 : 0;
        start = g.offset[short_pos];
        end = g.offset[short_pos + 1];
        const int levels = end - start;
        if (levels < 2 || levels > kSsorMaxShort) return false;
        const int requested_parts = std::max(1, std::min(static_cast<int>(g.row_bounds.size()) - 1,
            static_cast<int>(4LL + g.L / std::max(1, g.m))));
        if (p.cols > std::numeric_limits<int>::max() / requested_parts) return false;

        // Upper-bound even the case where every column selects an origin.
        // The shifted RHS scratch is recycled between columns. Include the
        // temporary union-find arrays and the vectors used by Q and recovery.
        const long double m = g.m, W = lanes, P = requested_parts, K = p.cols;
        const long double peak = sizeof(ReducedOriginPlan) + 32 * 64 +
            K * (sizeof(Column) + 2 * 64 + sizeof(double) * (m + levels)) +
            (P + 1) * sizeof(int) + P * K * sizeof(Moments) +
            P * (m + 1) * sizeof(long double) +
            m * (4 * sizeof(int) + 2 * sizeof(long double)) +
            m * W * (sizeof(long double) + 2 * sizeof(double));
        if (peak > static_cast<long double>(room)) return false;
        for (int c = 0; c < p.cols; ++c) if (p.columns[c] == nullptr) return false;
        columns.resize(static_cast<std::size_t>(p.cols));
        const auto bounds = balanced_bounds(g.row_ptr.data(), g.L, requested_parts);
        const int parts = static_cast<int>(bounds.size()) - 1;
        const int* codes = g.cc[short_pos];
        std::vector<Moments> partial(static_cast<std::size_t>(parts) * p.cols);
        team.run(parts * p.cols, [&](int unit) {
            const int c = unit / parts, b = unit % parts;
            partial[unit] = moments_part(g, codes, p.columns[c], bounds[b], bounds[b + 1]);
        });
        long double weight = 0.0L, weighted = 0.0L;
        for (int t = 0; t < levels; ++t) {
            const long double d = g.diag[start + t];
            if (!finite(static_cast<double>(d)) || d < 0.0L) return false;
            weight += d;
            weighted += d * t;
        }
        if (!(weight > 0.0L)) return false;
        const long double reference = weighted / weight;

        std::vector<long double> scratch, square;
        for (int c = 0; c < p.cols; ++c) {
            Moments total;
            for (int b = 0; b < parts; ++b) {
                const Moments& local = partial[static_cast<std::size_t>(c) * parts + b];
                total.cross += local.cross;
                total.short2 += local.short2;
                total.within2 += local.within2;
                total.max_abs = std::max(total.max_abs, local.max_abs);
            }
            long double slope = 0.0L;
            if (!promising(total, p.n, cfg.btol, slope)) continue;
            Column column;
            column.origin.resize(static_cast<std::size_t>(levels));
            for (int t = 0; t < levels; ++t) {
                column.origin[t] = static_cast<double>(slope * (t - reference));
                if (!finite(column.origin[t])) return false;
            }
            scratch.assign(static_cast<std::size_t>(parts) * g.m, 0.0L);
            square.resize(static_cast<std::size_t>(parts));
            team.run(parts, [&](int b) {
                square[b] = shifted_part(g, codes, p.columns[c], column.origin.data(), bounds[b], bounds[b + 1],
                    scratch.data() + static_cast<std::size_t>(b) * g.m);
            });
            long double w2 = 0.0L;
            for (long double s : square) w2 += s;
            if (!(w2 >= 0.0L) || !(w2 <= total.within2 / 64.0L) || !finite(static_cast<double>(w2))) continue;
            column.shifted_w2 = static_cast<double>(w2);
            column.rhs.resize(static_cast<std::size_t>(g.m));
            for (int i = 0; i < g.m; ++i) {
                long double value = 0.0L;
                for (int b = 0; b < parts; ++b) value += scratch[static_cast<std::size_t>(b) * g.m + i];
                column.rhs[i] = static_cast<double>(value);
                if (!finite(column.rhs[i])) return false;
            }
            columns[c] = std::move(column);
            ++selected;
            if (trace) std::fprintf(stderr, "xhdfe reduced_pcg event=origin_selected col=%d effect=%d slope=%.17g within2=%.17g shifted_w2=%.17g\n",
                c, g.remaining[short_pos], static_cast<double>(slope), static_cast<double>(total.within2), static_cast<double>(w2));
        }
        if (selected == 0) return false;

        std::vector<int> parent(g.m), size(g.m, 1), root_index(g.m, -1);
        std::vector<long double> root_mass(g.m, 0.0L);
        for (int i = 0; i < g.m; ++i) parent[i] = i;
        for (int l = 0; l < g.L; ++l) {
            const int begin = g.cell_ptr[l], end = g.cell_ptr[l + 1];
            if (begin == end) continue;
            for (int b = 0; b < g.nb; ++b) {
                const int off = g.offset[b], first = off + g.cc[b][begin];
                for (int i = begin + 1; i < end; ++i) join(parent, size, first, off + g.cc[b][i]);
            }
        }
        for (int i = 0; i < g.m; ++i) {
            const double d = g.diag[i];
            if (!finite(d) || d < 0.0) return false;
            parent[i] = root(parent, i);
            root_mass[parent[i]] += d;
        }
        mass.reserve(static_cast<std::size_t>(g.m));
        for (int i = 0; i < g.m; ++i) {
            if (!(root_mass[i] > 0.0L)) continue;
            if (!finite(static_cast<double>(root_mass[i]))) return false;
            root_index[i] = static_cast<int>(mass.size());
            mass.push_back(root_mass[i]);
        }
        if (mass.empty()) return false;
        component.resize(static_cast<std::size_t>(g.m));
        for (int i = 0; i < g.m; ++i) component[i] = root_index[parent[i]];
        sum.resize(mass.size() * lanes);
        direction.resize(static_cast<std::size_t>(g.m) * lanes);
        physical.resize(static_cast<std::size_t>(g.m) * lanes);
        bytes = sizeof(ReducedOriginPlan) + 64 + storage(columns) + storage(component) + storage(mass) +
            storage(sum) + storage(direction) + storage(physical);
        for (const Column& c : columns) bytes += storage(c.origin) + storage(c.rhs);
        const std::size_t temporary = storage(bounds) + storage(partial) + storage(scratch) + storage(square) +
            storage(parent) + storage(size) + storage(root_index) + storage(root_mass);
        if (bytes > room || temporary > room - bytes) return false;
        if (trace) std::fprintf(stderr, "xhdfe reduced_pcg event=origin_plan status=ready effect=%d levels=%d selected=%d components=%zu bytes=%zu peak=%zu\n",
            g.remaining[short_pos], levels, selected, mass.size(), bytes, bytes + temporary);
        return true;
    }

    template <int W>
    RPCG_EXACT_FP void collect(const Geometry& g, const double* in, bool weighted) {
        RPCG_EXACT_FP_BODY
        std::fill(sum.begin(), sum.end(), 0.0L);
        for (int i = 0; i < g.m; ++i) {
            const int c = component[i];
            if (c < 0) continue;
            const long double d = weighted ? static_cast<long double>(g.diag[i]) : 1.0L;
            for (int w = 0; w < W; ++w)
                sum[static_cast<std::size_t>(c) * W + w] += d * static_cast<long double>(in[static_cast<std::size_t>(i) * W + w]);
        }
    }

    template <int W>
    RPCG_EXACT_FP const double* right(const Geometry& g, const double* in) {
        RPCG_EXACT_FP_BODY
        collect<W>(g, in, true);
        for (int i = 0; i < g.m; ++i) {
            const int c = component[i];
            const std::size_t base = static_cast<std::size_t>(i) * W;
            for (int w = 0; w < W; ++w) {
                const long double shift = c < 0 ? 0.0L : sum[static_cast<std::size_t>(c) * W + w] / mass[c];
                direction[base + w] = static_cast<double>(static_cast<long double>(in[base + w]) - shift);
            }
        }
        return direction.data();
    }

    template <int W>
    RPCG_EXACT_FP void left(const Geometry& g, double* out) {
        RPCG_EXACT_FP_BODY
        collect<W>(g, out, false);
        for (int i = 0; i < g.m; ++i) {
            const int c = component[i];
            if (c < 0) continue;
            const long double share = static_cast<long double>(g.diag[i]) / mass[c];
            const std::size_t base = static_cast<std::size_t>(i) * W;
            for (int w = 0; w < W; ++w)
                out[base + w] = static_cast<double>(static_cast<long double>(out[base + w]) -
                    share * sum[static_cast<std::size_t>(c) * W + w]);
        }
    }

    template <int W>
    void begin_group(const Geometry& g, double* rhs, int col0, int width, const bool* live) {
        shifted_group = false;
        std::fill(active, active + 8, nullptr);
        for (int w = 0; w < width; ++w) {
            const Column& column = columns[col0 + w];
            if (!live[w] || column.rhs.empty()) continue;
            active[w] = &column;
            shifted_group = true;
            for (int i = 0; i < g.m; ++i) rhs[static_cast<std::size_t>(i) * W + w] = column.rhs[i];
            if (trace) std::fprintf(stderr, "xhdfe reduced_pcg event=origin_group col0=%d width=%d col=%d lane=%d\n", col0, width, col0 + w, w);
        }
        left<W>(g, rhs);
    }

    double energy_base(double original, int w) const noexcept {
        return active[w] ? active[w]->shifted_w2 : original;
    }

    double value(int i, int w, double z) const noexcept {
        return active[w] && i >= start && i < end ? z + active[w]->origin[i - start] : z;
    }

    template <int W>
    const double* original_vector(const Geometry& g, const double* z) {
        if (!shifted_group) return z;
        std::copy(z, z + static_cast<std::size_t>(g.m) * W, physical.begin());
        for (int i = start; i < end; ++i) {
            const std::size_t base = static_cast<std::size_t>(i) * W;
            for (int w = 0; w < W; ++w) physical[base + w] = value(i, w, z[base + w]);
        }
        return physical.data();
    }

    template <int W>
    void restore(double* z, int col0) noexcept {
        if (!shifted_group) return;
        for (int i = start; i < end; ++i) {
            const std::size_t base = static_cast<std::size_t>(i) * W;
            for (int w = 0; w < W; ++w) z[base + w] = value(i, w, z[base + w]);
        }
        if (trace) for (int w = 0; w < W; ++w) if (active[w])
            std::fprintf(stderr, "xhdfe reduced_pcg event=origin_restored col0=%d col=%d\n", col0, col0 + w);
        std::fill(active, active + 8, nullptr);
        shifted_group = false;
    }
};
