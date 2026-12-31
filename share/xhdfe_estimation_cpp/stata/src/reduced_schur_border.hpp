// The dense part of the joint factor (24dec2026). Included by reduced_schur_escalation.cpp inside its unnamed
// namespace.
//
// The ordering leaves the nodes of high degree for the end: the years of a panel of workers and firms, or its months.
// They are at most a few hundred, and their rows hold most of the entries of L. Eigen's symbolic and numeric steps
// read them entry by entry, one row after the other. Here the nodes before them (the leading block K) are factored as
// Eigen does, and the border by blocks, on the fit's team:
//     A = [ K  B ]      K = L1 D1 L1',      Y = L1^-1 B,      C - Y' D1^-1 Y = L2 D2 L2',
//         [ B' C ]      L = [ L1  0 ; Y' D1^-1  L2 ].
// L keeps the pattern, the column counts and the storage of Eigen's (strictly lower, compressed columns, rows
// increasing), so nothing that reads the factor changes. The order of the sums does, and with it the last bits. The
// parts of every sum are fixed by the data and the machine, never by the team.

constexpr int kBorderLanes = 8;          // border nodes in a block of Y
constexpr int kBorderMinNodes = 8;
constexpr int kBorderMaxNodes = 1024;
constexpr int kBorderPart = 1024;        // of them, at least, in one part of the sums
constexpr long long kBorderMaxSpace = 16;  // Y holds at most this many places per entry of the border in A

struct Border {
    int tail = 0;    // the nodes of the leading block
    int nodes = 0;   // the nodes of the border
    int words = 0;   // 64-bit words of a row of `mask`
    int blocks = 0;  // blocks of kBorderLanes border nodes
    bool from_lead = false;      // some entry of B is stored in a column of the leading block
    CholMatrix lead;             // K permuted: its upper triangle, rows increasing
    std::vector<int> parent;     // K's elimination tree, -1 at a root
    std::vector<int> below;      // entries of each column of L1
    internal::Buffer<u64> mask;  // tail x words: the border rows of each leading column of L
    std::vector<u64> corner;     // nodes x words: the rows of each border column of L
};

inline bool in_block(const u64* mask, int block) noexcept {
    return ((mask[block >> 3] >> ((block & 7) * 8)) & 0xffU) != 0;
}

// What the numeric step of the border holds beyond Eigen's own transient; the masks and K fit in what the symbolic
// step admitted for the whole permuted triangle (kBorderMaxSpace places of one bit per entry of twelve bytes).
int border_parts(int tail) {
    return std::max(1, std::min(hdfe::detail::deterministic_chunk_target(), tail / kBorderPart));
}

u64 border_bytes(int tail, int nodes) {
    const u64 blocks = uv((nodes + kBorderLanes - 1) / kBorderLanes);
    const u64 tile = 8ULL * kBorderLanes * kBorderLanes;
    return sadd(sadd(smul(smul(uv(tail), blocks), 8ULL * kBorderLanes),
                     smul(uv(border_parts(tail)), smul(blocks * (blocks + 1) / 2, tile))),
                sadd(smul(8, smul(uv(nodes), uv(nodes))), smul(16, uv(nodes))));
}

// K permuted with its rows increasing, by two bucket passes instead of a sort of every column.
void permute_lead(const UpperCsc& a, const std::vector<int>& new_of_live, int tail, CholMatrix& lead) {
    const std::size_t size = static_cast<std::size_t>(tail) + 1U;
    std::vector<int> row(size, 0), column(size, 0);
    const auto each = [&](auto&& body) {
        for (int j = 0; j < a.n; ++j) {
            const int nj = new_of_live[static_cast<std::size_t>(j)];
            if (nj >= tail) continue;
            for (i64 q = a.p[static_cast<std::size_t>(j)]; q < a.p[static_cast<std::size_t>(j) + 1U]; ++q) {
                const int ni = new_of_live[static_cast<std::size_t>(a.i[static_cast<std::size_t>(q)])];
                if (ni < tail) body(std::min(ni, nj), std::max(ni, nj), a.x[static_cast<std::size_t>(q)]);
            }
        }
    };
    each([&](int r, int c, double) {
        ++row[static_cast<std::size_t>(r) + 1U];
        ++column[static_cast<std::size_t>(c) + 1U];
    });
    for (int c = 0; c < tail; ++c) {
        row[static_cast<std::size_t>(c) + 1U] += row[static_cast<std::size_t>(c)];
        column[static_cast<std::size_t>(c) + 1U] += column[static_cast<std::size_t>(c)];
    }
    const std::size_t nnz = static_cast<std::size_t>(row[static_cast<std::size_t>(tail)]);
    std::vector<int> to(nnz);
    std::vector<double> value(nnz);
    std::vector<int> cursor(row.begin(), row.end() - 1);
    each([&](int r, int c, double x) {
        const std::size_t at = static_cast<std::size_t>(cursor[static_cast<std::size_t>(r)]++);
        to[at] = c;
        value[at] = x;
    });
    lead.resize(tail, tail);
    lead.resizeNonZeros(static_cast<Eigen::Index>(nnz));
    std::copy(column.begin(), column.end(), lead.outerIndexPtr());
    std::copy(column.begin(), column.end() - 1, cursor.begin());
    int* I = lead.innerIndexPtr();
    double* X = lead.valuePtr();
    for (int r = 0; r < tail; ++r)
        for (int q = row[static_cast<std::size_t>(r)]; q < row[static_cast<std::size_t>(r) + 1U]; ++q) {
            const int at = cursor[static_cast<std::size_t>(to[static_cast<std::size_t>(q)])]++;
            I[at] = r;
            X[at] = value[static_cast<std::size_t>(q)];
        }
}

// The symbolic step: K's tree and counts by the general algorithm, the border's rows as masks passed from each column
// to its parent (the pattern of a column below its parent is in the parent's). `counts` receives the column counts of
// the whole factor, the diagonal included: those of column_counts on the whole matrix.
void border_symbolic(const UpperCsc& a, const std::vector<int>& new_of_live, int nodes, Border& b,
                     std::vector<long long>& counts) {
    const int n = a.n, tail = n - nodes, words = (nodes + 63) / 64;
    b.tail = tail;
    b.nodes = nodes;
    b.words = words;
    b.blocks = (nodes + kBorderLanes - 1) / kBorderLanes;
    permute_lead(a, new_of_live, tail, b.lead);
    const std::vector<long long> inside = counts_and_tree(tail, b.lead.outerIndexPtr(), b.lead.innerIndexPtr(), b.parent);
    b.mask.allocate(static_cast<std::size_t>(tail) * static_cast<std::size_t>(words));
    b.mask.zero();
    b.corner.assign(static_cast<std::size_t>(nodes) * static_cast<std::size_t>(words), 0);
    u64* mask = b.mask.data();
    const auto set = [&](int lo, int hi) {  // lo < hi, hi in the border
        const std::size_t w = static_cast<std::size_t>((hi - tail) / 64);
        const u64 bit = u64{1} << ((hi - tail) % 64);
        if (lo < tail) mask[static_cast<std::size_t>(lo) * static_cast<std::size_t>(words) + w] |= bit;
        else b.corner[static_cast<std::size_t>(lo - tail) * static_cast<std::size_t>(words) + w] |= bit;
    };
    b.from_lead = false;
    for (int j = 0; j < n; ++j) {
        const int nj = new_of_live[static_cast<std::size_t>(j)];
        for (i64 q = a.p[static_cast<std::size_t>(j)]; q < a.p[static_cast<std::size_t>(j) + 1U]; ++q) {
            const int ni = new_of_live[static_cast<std::size_t>(a.i[static_cast<std::size_t>(q)])];
            if (ni == nj || (ni < tail && nj < tail)) continue;
            b.from_lead = b.from_lead || nj < tail;
            set(std::min(ni, nj), std::max(ni, nj));
        }
    }
    counts.assign(static_cast<std::size_t>(n), 1);
    b.below.resize(static_cast<std::size_t>(tail));
    for (int i = 0; i < tail; ++i) {
        const u64* own = mask + static_cast<std::size_t>(i) * static_cast<std::size_t>(words);
        const int up = b.parent[static_cast<std::size_t>(i)];
        int rows = 0, lowest = -1;
        for (int w = 0; w < words; ++w) {
            rows += bits_set(own[w]);
            if (lowest < 0 && own[w] != 0) lowest = 64 * w + first_bit(own[w]);
        }
        if (up >= 0) {
            u64* to = mask + static_cast<std::size_t>(up) * static_cast<std::size_t>(words);
            for (int w = 0; w < words; ++w) to[w] |= own[w];
        } else if (lowest >= 0) {
            u64* to = b.corner.data() + static_cast<std::size_t>(lowest) * static_cast<std::size_t>(words);
            for (int w = 0; w < words; ++w) to[w] |= own[w];
            to[lowest / 64] &= ~(u64{1} << (lowest % 64));
        }
        b.below[static_cast<std::size_t>(i)] = static_cast<int>(inside[static_cast<std::size_t>(i)] - 1);
        counts[static_cast<std::size_t>(i)] = inside[static_cast<std::size_t>(i)] + rows;
    }
    for (int h = 0; h < nodes; ++h) {
        const u64* own = b.corner.data() + static_cast<std::size_t>(h) * static_cast<std::size_t>(words);
        int rows = 0, lowest = -1;
        for (int w = 0; w < words; ++w) {
            rows += bits_set(own[w]);
            if (lowest < 0 && own[w] != 0) lowest = 64 * w + first_bit(own[w]);
        }
        if (lowest >= 0) {
            u64* to = b.corner.data() + static_cast<std::size_t>(lowest) * static_cast<std::size_t>(words);
            for (int w = 0; w < words; ++w) to[w] |= own[w];
            to[lowest / 64] &= ~(u64{1} << (lowest % 64));
        }
        counts[static_cast<std::size_t>(tail + h)] = 1 + rows;
    }
}

// tile += u v', kBorderLanes on a side.
inline void add_tile(double* tile, const double* u, const double* v) noexcept {
    for (int r = 0; r < kBorderLanes; ++r) {
        const double x = u[r];
        double* row = tile + r * kBorderLanes;
        for (int c = 0; c < kBorderLanes; ++c) {
#if defined(__aarch64__)
            row[c] = __builtin_fma(x, v[c], row[c]);
#else
            row[c] += x * v[c];
#endif
        }
    }
}

// The numeric step, into the storage of `ldlt`. False with `why` set when the entries of L1 are not the counted ones;
// a zero pivot is reported by ldlt.info(), as Eigen's.
bool border_numeric(const UpperCsc& a, const std::vector<int>& live_of_new, const std::vector<int>& new_of_live,
                    const Border& b, const std::vector<long long>& counts, int threads, const Hooks& hooks,
                    PreorderedLdlt& ldlt, const char*& why) {
    const int n = a.n, tail = b.tail, nodes = b.nodes, words = b.words, blocks = b.blocks;
    constexpr std::size_t lanes = kBorderLanes;
    CholMatrix& L = ldlt.storage();
    Eigen::VectorXd& D = ldlt.pivots();
    L.resize(n, n);
    int* Lp = L.outerIndexPtr();
    Lp[0] = 0;
    for (int j = 0; j < n; ++j) Lp[j + 1] = Lp[j] + static_cast<int>(counts[static_cast<std::size_t>(j)] - 1);
    L.resizeNonZeros(static_cast<Eigen::Index>(Lp[n]));
    D.resize(n);
    int* Li = L.innerIndexPtr();
    double* Lx = L.valuePtr();

    // K = L1 D1 L1', row by row (the up-looking algorithm of Eigen's factorize_preordered, after Davis' LDL).
    {
        const int* P = b.lead.outerIndexPtr();
        const int* I = b.lead.innerIndexPtr();
        const double* X = b.lead.valuePtr();
        std::vector<double> y(static_cast<std::size_t>(tail), 0.0);
        std::vector<int> pattern(static_cast<std::size_t>(tail)), tag(static_cast<std::size_t>(tail), -1),
            filled(static_cast<std::size_t>(tail), 0);
        for (int k = 0; k < tail; ++k) {
            int top = tail;
            tag[static_cast<std::size_t>(k)] = k;
            for (int q = P[k]; q < P[k + 1]; ++q) {
                int i = I[q];
                y[static_cast<std::size_t>(i)] += X[q];
                int length = 0;
                for (; i >= 0 && tag[static_cast<std::size_t>(i)] != k; i = b.parent[static_cast<std::size_t>(i)]) {
                    pattern[static_cast<std::size_t>(length++)] = i;
                    tag[static_cast<std::size_t>(i)] = k;
                }
                while (length > 0) pattern[static_cast<std::size_t>(--top)] = pattern[static_cast<std::size_t>(--length)];
            }
            double d = y[static_cast<std::size_t>(k)];
            y[static_cast<std::size_t>(k)] = 0.0;
            for (; top < tail; ++top) {
                const int i = pattern[static_cast<std::size_t>(top)];
                const double yi = y[static_cast<std::size_t>(i)];
                y[static_cast<std::size_t>(i)] = 0.0;
                const double l = yi / D[i];
                int& have = filled[static_cast<std::size_t>(i)];
                if (have >= b.below[static_cast<std::size_t>(i)]) {
                    why = "counts";
                    return false;
                }
                const int end = Lp[i] + have;
                for (int p = Lp[i]; p < end; ++p) y[static_cast<std::size_t>(Li[p])] -= Lx[p] * yi;
                d -= l * yi;
                Li[end] = k;
                Lx[end] = l;
                ++have;
            }
            D[k] = d;
            if (d == 0.0) {
                ldlt.adopt(false);
                return true;
            }
        }
        if (filled != b.below) {
            why = "counts";
            return false;
        }
    }

    // Y = L1^-1 B, a block of border nodes at a time, each whole on one worker.
    const std::size_t rows = static_cast<std::size_t>(tail) * lanes;
    internal::Buffer<double> store;
    store.allocate(static_cast<std::size_t>(blocks) * rows);
    double* const Y = store.data();
    const u64* const mask = b.mask.data();
    const auto solve = [&](int q) {
        double* y = Y + static_cast<std::size_t>(q) * rows;
        for (int i = 0; i < tail; ++i) {
            const int begin = Lp[i], end = begin + b.below[static_cast<std::size_t>(i)];
            if (begin == end || !in_block(mask + static_cast<std::size_t>(i) * static_cast<std::size_t>(words), q)) continue;
            const double* from = y + static_cast<std::size_t>(i) * lanes;
            for (int p = begin; p < end; ++p) {
                double* to = y + static_cast<std::size_t>(Li[p]) * lanes;
                const double l = Lx[p];
                for (std::size_t w = 0; w < lanes; ++w) to[w] -= l * from[w];
            }
        }
    };
    const internal::Team crew(threads, hooks, std::max(blocks, 8 * hdfe::detail::deterministic_chunk_target()));
    crew.run(blocks, [&](int q) {
        double* y = Y + static_cast<std::size_t>(q) * rows;
        std::memset(static_cast<void*>(y), 0, rows * sizeof(double));
        const int last = std::min(nodes, (q + 1) * kBorderLanes);
        for (int h = q * kBorderLanes; h < last; ++h) {
            const int j = live_of_new[static_cast<std::size_t>(tail + h)];
            for (i64 e = a.p[static_cast<std::size_t>(j)]; e < a.p[static_cast<std::size_t>(j) + 1U]; ++e) {
                const int i = new_of_live[static_cast<std::size_t>(a.i[static_cast<std::size_t>(e)])];
                if (i < tail) y[static_cast<std::size_t>(i) * lanes + static_cast<std::size_t>(h % kBorderLanes)] = a.x[static_cast<std::size_t>(e)];
            }
        }
        if (!b.from_lead) solve(q);
    });
    if (b.from_lead) {
        const int parts = std::max(1, step_parts(n));
        crew.run(parts, [&](int part) {
            const int j1 = static_cast<int>(internal::part_begin(n, part + 1, parts));
            for (int j = static_cast<int>(internal::part_begin(n, part, parts)); j < j1; ++j) {
                const int nj = new_of_live[static_cast<std::size_t>(j)];
                if (nj >= tail) continue;
                for (i64 e = a.p[static_cast<std::size_t>(j)]; e < a.p[static_cast<std::size_t>(j) + 1U]; ++e) {
                    const int h = new_of_live[static_cast<std::size_t>(a.i[static_cast<std::size_t>(e)])] - tail;
                    if (h < 0) continue;
                    Y[static_cast<std::size_t>(h / kBorderLanes) * rows + static_cast<std::size_t>(nj) * lanes +
                      static_cast<std::size_t>(h % kBorderLanes)] = a.x[static_cast<std::size_t>(e)];
                }
            }
        });
        crew.run(blocks, solve);
    }

    // Y' D1^-1 Y by tiles, the parts of the leading nodes added in order.
    const int parts = border_parts(tail);
    const std::size_t tiles = static_cast<std::size_t>(blocks) * (static_cast<std::size_t>(blocks) + 1U) / 2U;
    const std::size_t area = tiles * lanes * lanes;
    internal::Buffer<double> sums;
    sums.allocate(static_cast<std::size_t>(parts) * area);
    crew.run(parts, [&](int part) {
        double* own = sums.data() + static_cast<std::size_t>(part) * area;
        std::memset(static_cast<void*>(own), 0, area * sizeof(double));
        int here[kBorderMaxNodes / kBorderLanes];
        const int i1 = static_cast<int>(internal::part_begin(tail, part + 1, parts));
        for (int i = static_cast<int>(internal::part_begin(tail, part, parts)); i < i1; ++i) {
            const u64* bits = mask + static_cast<std::size_t>(i) * static_cast<std::size_t>(words);
            int count = 0;
            for (int q = 0; q < blocks; ++q)
                if (in_block(bits, q)) here[count++] = q;
            const double inverse = 1.0 / D[i];
            for (int s = 0; s < count; ++s) {
                const std::size_t q1 = static_cast<std::size_t>(here[s]);
                const double* y1 = Y + q1 * rows + static_cast<std::size_t>(i) * lanes;
                double u[kBorderLanes];
                for (std::size_t w = 0; w < lanes; ++w) u[w] = y1[w] * inverse;
                double* line = own + q1 * (q1 + 1U) / 2U * lanes * lanes;
                for (int t = 0; t <= s; ++t) {
                    const std::size_t q2 = static_cast<std::size_t>(here[t]);
                    add_tile(line + q2 * lanes * lanes, u, Y + q2 * rows + static_cast<std::size_t>(i) * lanes);
                }
            }
        }
    });
    for (int part = 1; part < parts; ++part) {
        const double* from = sums.data() + static_cast<std::size_t>(part) * area;
        for (std::size_t e = 0; e < area; ++e) sums[e] += from[e];
    }

    // C - Y' D1^-1 Y = L2 D2 L2', dense, its lower triangle by rows.
    const std::size_t side = static_cast<std::size_t>(nodes);
    std::vector<double> dense(side * side, 0.0), column(side, 0.0);
    for (int h = 0; h < nodes; ++h) {
        const int j = live_of_new[static_cast<std::size_t>(tail + h)];
        for (i64 e = a.p[static_cast<std::size_t>(j)]; e < a.p[static_cast<std::size_t>(j) + 1U]; ++e) {
            const int k = new_of_live[static_cast<std::size_t>(a.i[static_cast<std::size_t>(e)])] - tail;
            if (k >= 0) dense[static_cast<std::size_t>(std::max(h, k)) * side + static_cast<std::size_t>(std::min(h, k))] = a.x[static_cast<std::size_t>(e)];
        }
    }
    for (std::size_t r = 0; r < side; ++r)
        for (std::size_t c = 0; c <= r; ++c) {
            const std::size_t q1 = r / lanes, q2 = c / lanes;
            dense[r * side + c] -= sums[(q1 * (q1 + 1U) / 2U + q2) * lanes * lanes + (r % lanes) * lanes + c % lanes];
        }
    for (std::size_t k = 0; k < side; ++k) {
        const double d = dense[k * side + k];
        D[tail + static_cast<int>(k)] = d;
        if (d == 0.0) {
            ldlt.adopt(false);
            return true;
        }
        for (std::size_t r = k + 1U; r < side; ++r) column[r] = dense[r * side + k];
        for (std::size_t r = k + 1U; r < side; ++r) {
            const double l = column[r] / d;
            double* row = dense.data() + r * side;
            row[k] = l;
            if (l == 0.0) continue;
            for (std::size_t c = k + 1U; c <= r; ++c) row[c] -= l * column[c];
        }
    }

    // Y' D1^-1 and L2 into the columns of L.
    crew.run(parts, [&](int part) {
        const int i1 = static_cast<int>(internal::part_begin(tail, part + 1, parts));
        for (int i = static_cast<int>(internal::part_begin(tail, part, parts)); i < i1; ++i) {
            const u64* bits = mask + static_cast<std::size_t>(i) * static_cast<std::size_t>(words);
            int at = Lp[i] + b.below[static_cast<std::size_t>(i)];
            const double d = D[i];
            for (int w = 0; w < words; ++w)
                for (u64 left = bits[w]; left != 0; left &= left - 1) {
                    const int h = 64 * w + first_bit(left);
                    Li[at] = tail + h;
                    Lx[at++] = Y[static_cast<std::size_t>(h / kBorderLanes) * rows + static_cast<std::size_t>(i) * lanes +
                                 static_cast<std::size_t>(h % kBorderLanes)] / d;
                }
        }
    });
    for (int h = 0; h < nodes; ++h) {
        const u64* bits = b.corner.data() + static_cast<std::size_t>(h) * static_cast<std::size_t>(words);
        int at = Lp[tail + h];
        for (int w = 0; w < words; ++w)
            for (u64 left = bits[w]; left != 0; left &= left - 1) {
                const int k = 64 * w + first_bit(left);
                Li[at] = tail + k;
                Lx[at++] = dense[static_cast<std::size_t>(k) * side + static_cast<std::size_t>(h)];
            }
    }
    ldlt.adopt(true);
    return true;
}
