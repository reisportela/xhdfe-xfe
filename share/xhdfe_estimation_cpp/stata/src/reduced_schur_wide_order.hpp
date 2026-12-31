// Ordering the wide columns of permuted upper CSC in disjoint workspaces.
struct SymbolicReport {
    const char* reason = "disabled";
    int candidates = 0, sorted = 0, duplicate = 0, incompatible = 0;
    int team = 0, workers = 0;
    std::uint64_t bytes = 0, reserved = 0;
    double fill_seconds = 0.0, wide_seconds = 0.0, serial_seconds = 0.0, counts_seconds = 0.0;
};

namespace symbolic_columns {
struct Area {
    std::unique_ptr<int[]> marks;
    std::unique_ptr<double[]> values;
    int team = 0;
};

bool wide(int n, int column, int width) noexcept {
    if (width < std::max(64, n / 8)) return false;
    int bits = 0;
    for (unsigned w = static_cast<unsigned>(width); w; w >>= 1) ++bits;
    return static_cast<std::uint64_t>(width) * bits > static_cast<std::uint64_t>(column) + 1 + width;
}

// Completed columns are 1. Duplicate or incompatible columns are left
// untouched (2 or 3) and handled by the original sort after releasing areas.
std::vector<unsigned char> order(int n, const int* P, int* I, double* X, int threads, const Hooks& hooks,
                                 std::uint64_t reserved, SymbolicReport& report) {
    report.reserved = reserved;
    if (n <= 0 || threads < 2) {
        report.reason = "shape_or_team";
        return {};
    }
#if !defined(_OPENMP)
    report.reason = "no_openmp";
    return {};
#else
    if (omp_in_parallel()) {
        report.reason = "nested";
        return {};
    }
    int widest = 0;
    for (int c = 0; c < n; ++c) {
        const int length = P[c+1] - P[c];
        widest = std::max(widest, length);
        if (wide(n, c, length)) ++report.candidates;
    }
    if (report.candidates < 2) {
        report.reason = "shape_or_team";
        return {};
    }
    // The existing symbolic reservation covers the cursor, old sort workspace,
    // and the subsequent lower view and tree. The latter are not live here.
    // Count all new marks/values, column lists, flags, and allocation overhead.
    const std::uint64_t un = static_cast<std::uint64_t>(n);
    const std::uint64_t cursor = 4 * (un + 1);
    const std::uint64_t shared = cursor + 4ULL * report.candidates + un + 4 * 64;
    const std::uint64_t per = 12 * un + sizeof(Area) + 2 * 64;
    const std::uint64_t serial = cursor + un + sizeof(std::pair<int, double>) * static_cast<std::uint64_t>(widest) + 4 * 64;
    if (reserved < shared || reserved < serial || (reserved - shared) / per < 2) {
        report.reason = "room";
        return {};
    }
    const int workers = static_cast<int>(std::min<std::uint64_t>(std::min(threads, report.candidates), (reserved - shared) / per));
    std::vector<int> columns;
    std::vector<unsigned char> completed;
    std::vector<Area> areas;
    try {
        columns.resize(static_cast<std::size_t>(report.candidates));
        completed.resize(static_cast<std::size_t>(n));
        areas.resize(static_cast<std::size_t>(workers));
        for (auto& a : areas) {
            a.marks.reset(new int[static_cast<std::size_t>(n)]);
            a.values.reset(new double[static_cast<std::size_t>(n)]);
            std::fill(a.marks.get(), a.marks.get() + n, -1);
        }
    } catch (const std::bad_alloc&) {
        report.reason = "allocation";
        return {};
    }
    report.bytes = cursor + 4ULL*columns.capacity() + completed.capacity() + 4*64
                 + areas.capacity()*sizeof(Area) + static_cast<std::uint64_t>(workers)*(12*un + 2*64);
    if (report.bytes > reserved || serial - un + completed.capacity() > reserved) {
        report.reason = "room";
        return {};
    }
    int at = 0;
    for (int c = 0; c < n; ++c)
        if (wide(n, c, P[c+1] - P[c])) columns[at++] = c;

    const internal::Team crew(workers, hooks, report.candidates);
    crew.run(report.candidates, [&](int unit) {
        auto& own = areas[static_cast<std::size_t>(internal::thread_slot())];
        own.team = omp_get_num_threads();
        const int c = columns[static_cast<std::size_t>(unit)];
        int* marks = own.marks.get();
        double* values = own.values.get();
        const int start = P[c], end = P[c+1], length = end - start;
        for (int q = start; q < end; ++q) {
            const int row = I[q];
            if (row < 0 || row > c) { completed[c] = 3; return; }
            if (marks[row] == c) { completed[c] = 2; return; }
            marks[row] = c;
            values[row] = X[q];
        }
        // Check the count before changing even one entry of this column.
        if (std::count(marks, marks + c + 1, c) != length) { completed[c] = 3; return; }
        int dest = start;
        for (int row = 0; row <= c; ++row) {
            if (marks[row] != c) continue;
            I[dest] = row;
            X[dest++] = values[row];
        }
        completed[c] = 1;
    });
    for (const auto& a : areas) {
        report.team = std::max(report.team, a.team);
        report.workers += a.team != 0;
    }
    for (int c : columns) {
        report.sorted += completed[c] == 1;
        report.duplicate += completed[c] == 2;
        report.incompatible += completed[c] == 3;
    }
    report.reason = report.sorted > 0 ? "used" : "columns_incompatible";
    return completed;
#endif
}
} // namespace symbolic_columns
