// The columns of the short effects in the assembly of the joint factor (24dec2026). Included by
// reduced_schur_escalation.cpp inside its unnamed namespace.
//
// With one long effect left (the firms) and short ones (years, months), nearly all the work of the pattern and values
// passes is in the columns of the short levels: pattern_counts and values_columns read every segment once per short
// level, entry by entry, into areas as long as the matrix. Here the pairs of two short levels are added by segments
// into dense blocks, and the pairs of a firm with a short level into a dense row, in the same reading of the firm's
// segments as its pairs with other firms. The triangle has the places of pattern_counts, and every term is formed as
// in values_columns (values_columns_weighted with weights): only last bits change. The parts are fixed by the data and
// the machine, never by the team.

constexpr int kShortLevels = 512;           // of all the short effects together
constexpr int kShortEffects = 6;            // remaining effects at most, the long one included
constexpr int kShortCells = 1024;           // cells per short level, at least
constexpr u64 kShortBlocks = 1ULL << 25;    // bytes of the blocks of pairs of short levels, about

struct ShortSegment {
    i64 first;               // of the segment's entries in ProbeData::u_idx
    double inverse;          // 1/n_l, or 1/W_l with weights
    int cut[kShortEffects];  // the end of each remaining effect's entries, from `first`
};

struct ShortPlan {
    bool ready = false;
    int lone = -1;                     // position of the long effect
    int levels = 0;                    // short levels, numbered effect by effect
    int words = 0;                     // 64-bit words of a set of them
    int base[kShortEffects] = {};      // the number of each short effect's first level
    std::vector<int> column;           // reduced level -> number, -1 on the long effect
    std::vector<int> reduced;          // number -> reduced level
    std::vector<u64> live, after;      // the live ones, and those after the long effect in the reduced order
    internal::Buffer<ShortSegment> segment;
    internal::Buffer<u64> have;        // long levels x words: the live short levels that share a segment with each
    std::vector<u64> pairs;            // levels x words: the same for each short level
    std::vector<int> bounds;           // the units of long levels
    std::vector<int> entry;            // units x levels: the unit's first row among a short column's long rows
    std::vector<int> rows;             // the long rows of each short column
    u64 bytes = 0;                     // held between the two passes
    void clear() { *this = ShortPlan(); }
};

inline int set_bits(const u64* set, int words) noexcept {
    int count = 0;
    for (int w = 0; w < words; ++w) count += bits_set(set[w]);
    return count;
}

template <class Body>
inline void each_bit(const u64* set, int words, Body&& body) {
    for (int w = 0; w < words; ++w)
        for (u64 left = set[w]; left != 0; left &= left - 1) body(64 * w + first_bit(left));
}

bool short_shape(const internal::Geometry& g, const Constants& constants, ShortPlan& p) {
    if (!constants.short_columns || g.nb < 2 || g.nb > kShortEffects || g.C_op < constants.short_min_cells) return false;
    p.lone = -1;
    p.levels = 0;
    for (int j = 0; j < g.nb; ++j) {
        const int mj = g.offset[static_cast<std::size_t>(j) + 1U] - g.offset[static_cast<std::size_t>(j)];
        if (g.large[static_cast<std::size_t>(j)] != 0) {
            if (p.lone >= 0 || g.tr[static_cast<std::size_t>(j)].ptr.data() == nullptr) return false;
            p.lone = j;
            p.base[j] = -1;
        } else {
            if (mj > kShortLevels - p.levels || g.C_op / kShortCells < mj) return false;
            p.base[j] = p.levels;
            p.levels += mj;
        }
    }
    return p.lone >= 0 && p.levels > 0;
}

// One worker's areas; `ready` as in ValuesArea.
struct ShortArea {
    internal::Buffer<int> mark, touched;
    internal::Buffer<double> spa, row, term;
    internal::Buffer<internal::DoubleDouble> both;
    std::vector<u64> pairs;
    int ready = 0, team = 0;
    char pad[128];
};

// The counts of the pattern pass, into a.p as pattern_counts leaves them, and the plan of the values pass. False when
// the shape is another one, or the room or the memory too short: nothing is left behind.
bool short_counts(const internal::Geometry& g, const ProbeData& d, const std::vector<int>& live,
                  const Constants& constants, UpperCsc& a, ShortPlan& p, StepTeam& team) {
    p.ready = false;
    if (!short_shape(g, constants, p) || !pattern_parallel_switch() || !values_parallel_switch()) return false;
    const int lone = p.lone, off = g.offset[static_cast<std::size_t>(lone)];
    const int longs = g.offset[static_cast<std::size_t>(lone) + 1U] - off;
    const int levels = p.levels, words = p.words = (levels + 63) / 64, L = g.L_op;
    const int segment_parts = step_parts(L), units = step_parts(longs);
    const std::size_t set = static_cast<std::size_t>(words);
    const u64 held = sadd(smul(sizeof(ShortSegment), uv(L)),
                          sadd(smul(smul(8, uv(words)), uv(longs) + uv(levels)),
                               sadd(smul(4, smul(uv(units), uv(levels) + 1)), smul(4, uv(g.m) + 2 * uv(levels)))));
    const u64 shared = sadd(held, smul(smul(8, uv(words)), uv(L)));
    const u64 per = sadd(sadd(smul(4, uv(longs) + kPatternPadInts), smul(smul(8, uv(words)), uv(levels))),
                         sizeof(ShortArea) + 256);
    if (team.room < sadd(shared, per)) return false;
    const int asked = step_in_region() ? 1 : std::max(1, team.threads);
    const int workers = static_cast<int>(std::min<u64>((team.room - shared) / per, static_cast<u64>(asked)));
    internal::Buffer<u64> seen;  // segments x words: the short levels of each
    std::vector<ShortArea> areas;
    try {
        p.column.assign(static_cast<std::size_t>(g.m), -1);
        p.reduced.resize(static_cast<std::size_t>(levels));
        p.live.assign(set, 0);
        p.after.assign(set, 0);
        p.pairs.assign(static_cast<std::size_t>(levels) * set, 0);
        p.entry.assign(static_cast<std::size_t>(units) * static_cast<std::size_t>(levels), 0);
        p.rows.assign(static_cast<std::size_t>(levels), 0);
        p.bounds.assign(static_cast<std::size_t>(units) + 1U, longs);
        p.segment.allocate(static_cast<std::size_t>(L));
        p.have.allocate(static_cast<std::size_t>(longs) * set);
        seen.allocate(static_cast<std::size_t>(L) * set);
        areas.resize(static_cast<std::size_t>(workers));
        for (ShortArea& area : areas) {
            area.mark.allocate(static_cast<std::size_t>(longs) + kPatternPadInts);
            area.pairs.assign(p.pairs.size(), 0);
        }
    } catch (const std::bad_alloc&) {
        p.clear();
        return false;
    }
    p.bytes = held;
    for (int j = 0; j < g.nb; ++j) {
        if (j == lone) continue;
        const int first = g.offset[static_cast<std::size_t>(j)];
        for (int i = first; i < g.offset[static_cast<std::size_t>(j) + 1U]; ++i) {
            const int h = p.base[j] + i - first;
            p.column[static_cast<std::size_t>(i)] = h;
            p.reduced[static_cast<std::size_t>(h)] = i;
            const u64 bit = u64{1} << (h & 63);
            if (live[static_cast<std::size_t>(i)] >= 0) p.live[static_cast<std::size_t>(h >> 6)] |= bit;
            if (j > lone) p.after[static_cast<std::size_t>(h >> 6)] |= bit;
        }
    }
    namespace opt = hdfe::detail::optimisation;
    if (workers > 1) opt::start(opt::Feature::JointPattern);
    const internal::Team crew(workers, team.hooks, std::max(segment_parts, units));
    const auto enter = [&](ShortArea& own) {
        if (own.ready) return;
        std::fill(own.mark.data(), own.mark.data() + longs, -1);
        own.team = step_region_team();
        own.ready = 1;
    };
    // The segments: where each effect's entries end, and the short levels that meet in each.
    crew.run(segment_parts, [&](int part) {
        ShortArea& own = areas[static_cast<std::size_t>(internal::thread_slot())];
        enter(own);
        const int s1 = static_cast<int>(internal::part_begin(L, part + 1, segment_parts));
        for (int s = static_cast<int>(internal::part_begin(L, part, segment_parts)); s < s1; ++s) {
            ShortSegment& r = p.segment[static_cast<std::size_t>(s)];
            u64* bits = seen.data() + static_cast<std::size_t>(s) * set;
            for (int w = 0; w < words; ++w) bits[w] = 0;
            const i64 first = d.u_ptr[static_cast<std::size_t>(s)], last = d.u_ptr[static_cast<std::size_t>(s) + 1U];
            r.first = first;
            r.inverse = g.seg_inv[static_cast<std::size_t>(g.op_seg[static_cast<std::size_t>(s)])];
            i64 at = first;
            for (int j = 0; j < g.nb; ++j) {
                const int stop = g.offset[static_cast<std::size_t>(j) + 1U];
                for (; at < last && d.u_idx[static_cast<std::size_t>(at)] < stop; ++at)
                    if (j != lone) {
                        const int h = p.column[static_cast<std::size_t>(d.u_idx[static_cast<std::size_t>(at)])];
                        bits[h >> 6] |= u64{1} << (h & 63);
                    }
                r.cut[j] = static_cast<int>(at - first);
            }
            each_bit(bits, words, [&](int h) {
                u64* to = own.pairs.data() + static_cast<std::size_t>(h) * set;
                for (int w = 0; w < words; ++w) to[w] |= bits[w];
            });
        }
    });
    // Units of long levels with about equal segments.
    const i64* tr = d.tr_ptr.data() + off;
    const i64 total = tr[longs] - tr[0] + longs;
    p.bounds[0] = 0;
    for (int b = 1; b < units; ++b) {
        const i64 target = internal::part_begin(total, b, units);
        int lo = p.bounds[static_cast<std::size_t>(b) - 1U], hi = longs;
        while (lo < hi) {
            const int mid = lo + (hi - lo) / 2;
            if (tr[mid] - tr[0] + mid < target) lo = mid + 1;
            else hi = mid;
        }
        p.bounds[static_cast<std::size_t>(b)] = lo;
    }
    long long* counts = a.p.data() + 1;
    crew.run(units, [&](int unit) {
        ShortArea& own = areas[static_cast<std::size_t>(internal::thread_slot())];
        enter(own);
        int* mark = own.mark.data();
        int* rows = p.entry.data() + static_cast<std::size_t>(unit) * static_cast<std::size_t>(levels);
        for (int f = p.bounds[static_cast<std::size_t>(unit)]; f < p.bounds[static_cast<std::size_t>(unit) + 1U]; ++f) {
            u64* mine = p.have.data() + static_cast<std::size_t>(f) * set;
            for (int w = 0; w < words; ++w) mine[w] = 0;
            const int j = off + f, lj = live[static_cast<std::size_t>(j)];
            if (lj < 0) continue;
            long long t = 0;
            for (i64 e = tr[f]; e < tr[f + 1]; ++e) {
                const std::size_t s = static_cast<std::size_t>(d.tr_seg[static_cast<std::size_t>(e)]);
                const ShortSegment& r = p.segment[s];
                const u64* bits = seen.data() + s * set;
                for (int w = 0; w < words; ++w) mine[w] |= bits[w];
                for (const int* it = d.u_idx.data() + r.first + (lone > 0 ? r.cut[lone - 1] : 0); *it < j; ++it) {
                    if (mark[*it - off] == f || live[static_cast<std::size_t>(*it)] < 0) continue;
                    mark[*it - off] = f;
                    ++t;
                }
            }
            for (int w = 0; w < words; ++w) {
                mine[w] &= p.live[static_cast<std::size_t>(w)];
                t += bits_set(mine[w] & ~p.after[static_cast<std::size_t>(w)]);
            }
            each_bit(mine, words, [&](int h) { ++rows[h]; });
            counts[static_cast<std::size_t>(lj)] = t;
        }
    });
    for (const ShortArea& area : areas)
        for (std::size_t e = 0; e < p.pairs.size(); ++e) p.pairs[e] |= area.pairs[e];
    for (int h = 0; h < levels; ++h) {
        u64* with = p.pairs.data() + static_cast<std::size_t>(h) * set;  // from here on, the live levels before h
        for (int w = 0; w < words; ++w)
            with[w] &= p.live[static_cast<std::size_t>(w)] &
                       (w < h >> 6 ? ~u64{0} : w > h >> 6 ? u64{0} : (u64{1} << (h & 63)) - 1U);
        int sum = 0;
        for (int unit = 0; unit < units; ++unit) {
            int& at = p.entry[static_cast<std::size_t>(unit) * static_cast<std::size_t>(levels) + static_cast<std::size_t>(h)];
            const int here = at;
            at = sum;
            sum += here;
        }
        const int lh = live[static_cast<std::size_t>(p.reduced[static_cast<std::size_t>(h)])];
        const bool after = ((p.after[static_cast<std::size_t>(h >> 6)] >> (h & 63)) & 1U) != 0;
        p.rows[static_cast<std::size_t>(h)] = after ? sum : 0;
        if (lh >= 0) counts[static_cast<std::size_t>(lh)] = set_bits(with, words) + p.rows[static_cast<std::size_t>(h)];
    }
    TeamReport& report = team.report;
    reset_report(team);
    report.workers = 0;
    for (const ShortArea& area : areas) {
        report.team = std::max(report.team, area.team);
        report.workers += area.ready;
    }
    report.workers = std::max(1, report.workers);
    report.areas = workers;
    report.units = units;
    report.bytes = static_cast<std::size_t>(sadd(shared, smul(uv(workers), per)));
    p.ready = true;
    return true;
}

// The term of one segment for a pair of levels with cells in common: values_columns' with counts, one product by 1/n_l
// in place of the division, and values_columns_weighted's with weights.
struct ShortCounts {
    using Mass = i64;
    const internal::Geometry& g;
    const ProbeData& d;
    double value(i64 at) const noexcept { return static_cast<double>(d.u_cnt[static_cast<std::size_t>(at)]); }
    i64 whole(int s) const noexcept { return internal::rows_of(g, g.op_seg[static_cast<std::size_t>(s)]); }
    i64 mass(i64 at) const noexcept { return d.u_cnt[static_cast<std::size_t>(at)]; }
    i64 pair(i64 x) const noexcept { return d.x_cnt[static_cast<std::size_t>(x)]; }
    static double round(i64 mass) noexcept { return static_cast<double>(mass); }
    void add(i64& sum, const internal::Transpose& t, int c) const noexcept {
        sum += t.has_mult ? t.mult[static_cast<std::size_t>(c)] : 1;
    }
    static bool none(i64 mass) noexcept { return mass == 0; }
    static double term(i64 n, i64 j, i64 k, i64 both, double inverse) noexcept {
        return static_cast<double>(n * both - j * k) * inverse;
    }
};

struct ShortWeights {
    using Mass = internal::DoubleDouble;
    const internal::Geometry& g;
    const ProbeData& d;
    double value(i64 at) const noexcept { return d.u_mass[static_cast<std::size_t>(at)].hi; }
    const Mass& whole(int s) const noexcept { return d.s_mass[static_cast<std::size_t>(s)]; }
    const Mass& mass(i64 at) const noexcept { return d.u_mass[static_cast<std::size_t>(at)]; }
    const Mass& pair(i64 x) const noexcept { return d.x_mass[static_cast<std::size_t>(x)]; }
    static double round(const Mass& mass) noexcept { return mass.hi; }
    void add(Mass& sum, const internal::Transpose& t, int c) const noexcept {
        internal::dd_add(sum, t.cw[static_cast<std::size_t>(c)], 0.0);
    }
    static bool none(const Mass& mass) noexcept { return mass.hi == 0.0; }
    static double term(const Mass& n, const Mass& j, const Mass& k, const Mass& both, double inverse) noexcept {
        Mass rest = n;
        internal::dd_add(rest, -j.hi, -j.lo);
        internal::dd_add(rest, -k.hi, -k.lo);
        internal::dd_add(rest, both.hi, both.lo);
        return (both.hi * inverse) * rest.hi - (internal::mass_difference(j, both) * inverse) * internal::mass_difference(k, both);
    }
};

// The pairs of two short levels over the segments [s0, s1), into the lower triangle of `block` (levels x levels).
template <class Data>
RPCG_VALUES_KERNEL void short_block(const internal::Geometry& g, const ProbeData& d, const ShortPlan& p,
                                    const Data& data, int s0, int s1, double* block) {
    const std::size_t levels = static_cast<std::size_t>(p.levels);
    const bool several = g.nb > 2;
    int name[kShortLevels], where[kShortLevels];  // the segment's short levels, and the place of each among them
    i64 entry[kShortLevels];
    double value[kShortLevels], term[kShortLevels];
    for (int s = s0; s < s1; ++s) {
        const ShortSegment& r = p.segment[static_cast<std::size_t>(s)];
        int count = 0;
        for (int j = 0; j < g.nb; ++j) {
            if (j == p.lone) continue;
            for (i64 at = r.first + (j > 0 ? r.cut[j - 1] : 0); at < r.first + r.cut[j]; ++at, ++count) {
                name[count] = p.column[static_cast<std::size_t>(d.u_idx[static_cast<std::size_t>(at)])];
                value[count] = data.value(at);
                entry[count] = at;
            }
        }
        if (count < 2) continue;
        const bool run = name[count - 1] - name[0] == count - 1;
        if (!several) {
            for (int x = 1; x < count; ++x) {
                const double w = -(value[x] * r.inverse);
                double* row = block + static_cast<std::size_t>(name[x]) * levels;
                if (run) {
                    row += name[0];
                    for (int y = 0; y < x; ++y) row[y] += w * value[y];
                } else {
                    for (int y = 0; y < x; ++y) row[name[y]] += w * value[y];
                }
            }
            continue;
        }
        for (int x = 0; x < count; ++x) where[name[x]] = x;
        i64 at = d.x_ptr[static_cast<std::size_t>(s)];
        const i64 last = d.x_ptr[static_cast<std::size_t>(s) + 1U];
        for (int x = 1; x < count; ++x) {
            const double w = -(value[x] * r.inverse);
            for (int y = 0; y < x; ++y) term[y] = w * value[y];
            const int big = p.reduced[static_cast<std::size_t>(name[x])];
            while (at < last && d.x_big[static_cast<std::size_t>(at)] < big) ++at;
            for (; at < last && d.x_big[static_cast<std::size_t>(at)] == big; ++at) {
                const int small = p.column[static_cast<std::size_t>(d.x_small[static_cast<std::size_t>(at)])];
                if (small < 0) continue;
                const int y = where[small];
                term[y] = Data::term(data.whole(s), data.mass(entry[x]), data.mass(entry[y]), data.pair(at), r.inverse);
            }
            double* row = block + static_cast<std::size_t>(name[x]) * levels;
            for (int y = 0; y < x; ++y) row[name[y]] += term[y];
        }
    }
}

// The columns of the long levels [f0, f1) and their rows in the columns of the short ones.
template <class Data>
RPCG_VALUES_KERNEL void short_rows(const internal::Geometry& g, const ProbeData& d, const ShortPlan& p,
                                   const Data& data, const int* live, const double* rho, double diagonal, int f0,
                                   int f1, ShortArea& own, const long long* start, int* entry, const long long* ap,
                                   int* ai, double* ax) {
    const int lone = p.lone, off = g.offset[static_cast<std::size_t>(lone)], levels = p.levels, words = p.words;
    const internal::Transpose& t = g.tr[static_cast<std::size_t>(lone)];
    const int* index = d.u_idx.data();
    double* spa = own.spa.data();
    double* row = own.row.data();
    double* term = own.term.data();
    typename Data::Mass* both = reinterpret_cast<typename Data::Mass*>(own.both.data());
    int* mark = own.mark.data();
    int* touched = own.touched.data();
    for (int f = f0; f < f1; ++f) {
        const int j = off + f, lj = live[static_cast<std::size_t>(j)];
        if (lj < 0) continue;
        for (int h = 0; h < levels; ++h) row[h] = 0.0;
        std::size_t nt = 0;
        int c = t.ptr[static_cast<std::size_t>(f)];
        const int end = t.ptr[static_cast<std::size_t>(f) + 1U];
        for (i64 e = d.tr_ptr[static_cast<std::size_t>(j)]; e < d.tr_ptr[static_cast<std::size_t>(j) + 1U]; ++e) {
            const int s = d.tr_seg[static_cast<std::size_t>(e)];
            const ShortSegment& r = p.segment[static_cast<std::size_t>(s)];
            const int l = t.seg[static_cast<std::size_t>(c)];
            typename Data::Mass mine{};
            int stop = c;
            do data.add(mine, t, stop++);
            while (stop < end && t.seg[static_cast<std::size_t>(stop)] == l);
            const double w = -(Data::round(mine) * r.inverse);
            for (i64 at = r.first + (lone > 0 ? r.cut[lone - 1] : 0); index[at] < j; ++at) {
                const int k = index[at] - off;
                if (mark[k] != f) {
                    mark[k] = f;
                    touched[nt++] = k;
                }
                spa[k] += w * data.value(at);
            }
            for (int q = 0; q < g.nb; ++q) {
                if (q == lone) continue;
                const i64 first = r.first + (q > 0 ? r.cut[q - 1] : 0);
                const int count = static_cast<int>(r.first + r.cut[q] - first);  // at least one: f has cells here
                const int shift = p.base[q] - g.offset[static_cast<std::size_t>(q)];
                const int low = index[first] + shift;
                const bool run = index[first + count - 1] - index[first] == count - 1;
                if (run) {
                    for (int x = 0; x < count; ++x) term[low + x] = w * data.value(first + x);
                } else {
                    for (int x = 0; x < count; ++x) term[index[first + x] + shift] = w * data.value(first + x);
                }
                const int* code = t.other[static_cast<std::size_t>(q)].data();
                const auto meet = [&](int h, const typename Data::Mass& cells) {
                    const i64 at = run ? first + (h - low)
                                       : std::lower_bound(index + first, index + first + count, h - shift) - index;
                    term[h] = Data::term(data.whole(s), mine, data.mass(at), cells, r.inverse);
                };
                if (stop - c == 1) {
                    meet(p.base[q] + code[c], mine);
                } else {
                    for (int x = c; x < stop; ++x) data.add(both[p.base[q] + code[x]], t, x);
                    for (int x = c; x < stop; ++x) {
                        const int h = p.base[q] + code[x];
                        if (Data::none(both[h])) continue;
                        meet(h, both[h]);
                        both[h] = typename Data::Mass{};
                    }
                }
                if (run) {
                    for (int x = 0; x < count; ++x) row[low + x] += term[low + x];
                } else {
                    for (int x = 0; x < count; ++x) row[index[first + x] + shift] += term[index[first + x] + shift];
                }
            }
            c = stop;
        }
        const double rj = rho[static_cast<std::size_t>(lj)];
        const u64* mine = p.have.data() + static_cast<std::size_t>(f) * static_cast<std::size_t>(words);
        std::size_t out = static_cast<std::size_t>(ap[static_cast<std::size_t>(lj)]);
        each_bit(mine, words, [&](int h) {
            const int lh = live[static_cast<std::size_t>(p.reduced[static_cast<std::size_t>(h)])];
            const double rh = rho[static_cast<std::size_t>(lh)];
            if (((p.after[static_cast<std::size_t>(h >> 6)] >> (h & 63)) & 1U) != 0) {
                const std::size_t at = static_cast<std::size_t>(start[h] + entry[h]++);
                ai[at] = lj;
                ax[at] = (row[h] * rh) * rj;
            } else {
                ai[out] = lh;
                ax[out++] = (row[h] * rj) * rh;
            }
        });
        std::sort(touched, touched + nt);
        for (std::size_t q = 0; q < nt; ++q) {
            const int k = touched[q], lk = live[static_cast<std::size_t>(off + k)];
            ai[out] = lk;
            ax[out++] = (spa[k] * rj) * rho[static_cast<std::size_t>(lk)];
            spa[k] = 0.0;
        }
        ai[out] = lj;
        ax[out] = diagonal;
    }
}

// The values pass on the plan of short_counts, a.p already in place. False when the room or the memory is too short.
bool short_values(const internal::Geometry& g, const ProbeData& d, const std::vector<int>& live,
                  const std::vector<double>& rho, double diagonal, long long max_t, UpperCsc& a, ShortPlan& p,
                  ValuesTeam& team) {
    const int levels = p.levels, words = p.words, L = g.L_op;
    const int longs = g.offset[static_cast<std::size_t>(p.lone) + 1U] - g.offset[static_cast<std::size_t>(p.lone)];
    const std::size_t area = static_cast<std::size_t>(levels) * static_cast<std::size_t>(levels);
    const int units = static_cast<int>(p.bounds.size()) - 1;
    const int parts = static_cast<int>(std::max<u64>(1, std::min<u64>(uv(std::min(L, hdfe::detail::deterministic_chunk_target())),
                                                                      kShortBlocks / (8 * static_cast<u64>(area)))));
    const u64 shared = sadd(p.bytes, sadd(smul(8, smul(uv(parts), static_cast<u64>(area))), smul(16, uv(levels))));
    const u64 per = sadd(sadd(smul(8 + 4, uv(longs) + kValuesPadInts), smul(4, uv(max_t) + kValuesPadInts)),
                         sadd(smul(8 + 8 + 16, uv(levels) + kValuesPadInts), sizeof(ShortArea) + 6 * 64));
    if (team.room < sadd(shared, per)) return false;
    const int asked = step_in_region() ? 1 : std::max(1, team.threads);
    const int workers = static_cast<int>(std::min<u64>((team.room - shared) / per, static_cast<u64>(asked)));
    internal::Buffer<double> blocks;
    std::vector<ShortArea> areas;
    std::vector<long long> start;
    try {
        start.resize(static_cast<std::size_t>(levels));
        blocks.allocate(static_cast<std::size_t>(parts) * area);
        areas.resize(static_cast<std::size_t>(workers));
        for (ShortArea& own : areas) {
            own.spa.allocate(static_cast<std::size_t>(longs) + kValuesPadDoubles);
            own.mark.allocate(static_cast<std::size_t>(longs) + kValuesPadInts);
            own.touched.allocate(static_cast<std::size_t>(max_t) + kValuesPadInts);
            own.row.allocate(static_cast<std::size_t>(levels) + kValuesPadDoubles);
            own.term.allocate(static_cast<std::size_t>(levels) + kValuesPadDoubles);
            own.both.allocate(static_cast<std::size_t>(levels) + kValuesPadDoubles);
        }
    } catch (const std::bad_alloc&) {
        return false;
    }
    namespace opt = hdfe::detail::optimisation;
    if (workers > 1) opt::start(opt::Feature::JointValues);
    const long long* ap = a.p.data();
    int* ai = a.i.data();
    double* ax = a.x.data();
    // The columns of the short levels: those before the long effect, the long ones, those after it, the diagonal.
    for (int h = 0; h < levels; ++h) {
        const int lh = live[static_cast<std::size_t>(p.reduced[static_cast<std::size_t>(h)])];
        if (lh < 0) continue;
        const u64* with = p.pairs.data() + static_cast<std::size_t>(h) * static_cast<std::size_t>(words);
        int before = 0;
        for (int w = 0; w < words; ++w) before += bits_set(with[w] & ~p.after[static_cast<std::size_t>(w)]);
        start[static_cast<std::size_t>(h)] = ap[static_cast<std::size_t>(lh)] + before;
    }
    const internal::Team crew(workers, team.hooks, std::max(units, std::max(parts, levels)));
    const auto pass = [&](const auto& data) {
        crew.run(parts, [&](int part) {
            double* block = blocks.data() + static_cast<std::size_t>(part) * area;
            std::fill(block, block + area, 0.0);
            short_block(g, d, p, data, static_cast<int>(internal::part_begin(L, part, parts)),
                        static_cast<int>(internal::part_begin(L, part + 1, parts)), block);
        });
        crew.run(units, [&](int unit) {
            ShortArea& own = areas[static_cast<std::size_t>(internal::thread_slot())];
            if (!own.ready) {
                std::fill(own.spa.data(), own.spa.data() + longs, 0.0);
                std::fill(own.mark.data(), own.mark.data() + longs, -1);
                std::memset(static_cast<void*>(own.both.data()), 0, static_cast<std::size_t>(levels) * sizeof(internal::DoubleDouble));
                own.team = values_region_team();
                own.ready = 1;
            }
            short_rows(g, d, p, data, live.data(), rho.data(), diagonal, p.bounds[static_cast<std::size_t>(unit)],
                       p.bounds[static_cast<std::size_t>(unit) + 1U], own, start.data(),
                       p.entry.data() + static_cast<std::size_t>(unit) * static_cast<std::size_t>(levels), ap, ai, ax);
        });
    };
    if (g.cw != nullptr) pass(ShortWeights{g, d});
    else pass(ShortCounts{g, d});
    crew.run(levels, [&](int h) {
        const int lh = live[static_cast<std::size_t>(p.reduced[static_cast<std::size_t>(h)])];
        if (lh < 0) return;
        double* row = blocks.data() + static_cast<std::size_t>(h) * static_cast<std::size_t>(levels);
        for (int part = 1; part < parts; ++part) {
            const double* from = row + static_cast<std::size_t>(part) * area;
            for (int k = 0; k < h; ++k) row[k] += from[k];
        }
        const double rh = rho[static_cast<std::size_t>(lh)];
        std::size_t before = static_cast<std::size_t>(ap[static_cast<std::size_t>(lh)]);
        std::size_t after = static_cast<std::size_t>(start[static_cast<std::size_t>(h)] + p.rows[static_cast<std::size_t>(h)]);
        each_bit(p.pairs.data() + static_cast<std::size_t>(h) * static_cast<std::size_t>(words), words, [&](int k) {
            const int lk = live[static_cast<std::size_t>(p.reduced[static_cast<std::size_t>(k)])];
            const bool late = ((p.after[static_cast<std::size_t>(k >> 6)] >> (k & 63)) & 1U) != 0;
            std::size_t& out = late ? after : before;
            ai[out] = lk;
            ax[out++] = (row[k] * rh) * rho[static_cast<std::size_t>(lk)];
        });
        ai[after] = lh;
        ax[after] = diagonal;
    });
    int used = 0, formed = 1;
    for (const ShortArea& own : areas) {
        used += own.ready;
        formed = std::max(formed, own.team);
    }
    team.areas = workers;
    team.team = formed;
    team.workers = std::max(1, used);
    team.units = units;
    team.bytes = sadd(shared, smul(uv(workers), per));
    return true;
}
