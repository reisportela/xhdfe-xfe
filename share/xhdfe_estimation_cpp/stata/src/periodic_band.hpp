// Included beside detect_band in the joint factor's anonymous namespace.
#ifndef HDFE_LOCAL_PERIODIC_BAND_HPP
#define HDFE_LOCAL_PERIODIC_BAND_HPP

bool periodic_band_topology(const internal::Geometry& g, int period, int q, int m, const internal::Team& team,
                            std::vector<int>& successor, std::vector<int>& predecessor, std::vector<int>& starts,
                            int& workers, int& heads, int& tails, int& first_head) {
    workers = 0;
    heads = tails = 0;
    first_head = -1;
    if (period <= 0 || period >= g.L || q < 2 || q != g.small_levels || period > g.L / q || g.small_list.size() != 1 ||
        g.small_list[0] != 1 || g.large.size() != 2 || !g.large[0] || g.large[1] || g.cc.size() != 2 ||
        !g.cc[0] || !g.cc[1] || g.cell_ptr != g.row_ptr.data() || g.row_ptr.size() != static_cast<std::size_t>(g.L) + 1U ||
        g.op_seg.size() != static_cast<std::size_t>(g.L) || g.seg_inv.size() != static_cast<std::size_t>(g.L) ||
        g.cell_ptr[0] != 0 || g.cell_ptr[g.L] != g.C || g.op_seg[0] != 0 || g.op_seg[g.L - 1] != g.L - 1 ||
        !internal::periodic_transpose_shape(g, 0, 1, m)) return false;
    const auto& t = g.tr[0];
    const int* firms = g.cc[0], *years = g.cc[1];
    const int full = g.L / period, tail = g.L % period;
    const int parts = std::min(internal::kPeriodicPrepParts, m);
    int slots[internal::kPeriodicPrepParts];
    int block_heads[internal::kPeriodicPrepParts] = {}, block_tails[internal::kPeriodicPrepParts] = {};
    int block_first[internal::kPeriodicPrepParts];
    bool ok[internal::kPeriodicPrepParts] = {};
    team.run(parts, [&](int b) {
        slots[b] = internal::thread_slot();
        block_first[b] = -1;
        const int begin = static_cast<int>(internal::part_begin(m, b, parts)), end = static_cast<int>(internal::part_begin(m, b + 1, parts));
        for (int firm = begin; firm < end; ++firm) {
            const int first = t.ptr[firm], finish = t.ptr[firm + 1];
            if (first < 0 || finish <= first || finish > g.C || t.seg[first] >= period) return;
            int prior = -1, pred = -1, succ = -1;
            long long occurrences = 0;
            for (int a = first; a < finish && t.seg[a] < period; ++a) {
                const int l = t.seg[a], j = t.other[1][a];
                if (l <= prior || l < 0 || j < 0 || j >= q || firms[l * q + j] != firm || years[l * q + j] != j) return;
                prior = l;
                const int c = l * q + j;
                if (j == 0) occurrences += full + (l < tail ? 1 : 0);
                else {
                    const int f = firms[c - 1];
                    if (f < 0 || f >= m || f == firm || (pred >= 0 && pred != f)) return;
                    pred = f;
                }
                if (j + 1 < q) {
                    const int f = firms[c + 1];
                    if (f < 0 || f >= m || f == firm || (succ >= 0 && succ != f)) return;
                    succ = f;
                }
            }
            if (occurrences > std::numeric_limits<int>::max()) return;
            predecessor[firm] = pred; successor[firm] = succ; starts[firm] = static_cast<int>(occurrences);
            if (pred < 0) { ++block_heads[b]; block_first[b] = firm; }
            if (succ < 0) ++block_tails[b];
        }
        ok[b] = true;
    });
    for (int b = 0; b < parts; ++b) {
        if (!ok[b]) return false;
        heads += block_heads[b]; tails += block_tails[b];
        if (block_first[b] >= 0) first_head = block_first[b];
    }
    // The full transpose proof covers every cell exactly once. The repeated
    // topology need only prove the stricter per-firm segment order here.
    workers = internal::periodic_prep_workers(slots, parts);
    return true;
}

#endif
