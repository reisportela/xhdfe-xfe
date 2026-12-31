// Windowed adaptation of Eigen 3.4.0, SimplicialCholesky_impl.h.
// Copyright (C) 2008-2012 Gael Guennebaud <gael.guennebaud@inria.fr>
// This Source Code Form is subject to the terms of the Mozilla
// Public License v. 2.0. If a copy of the MPL was not distributed
// with this file, You can obtain one at http://mozilla.org/MPL/2.0/.
/*
NOTE: these functions have been adapted from the LDL library:
LDL Copyright (c) 2005 by Timothy A. Davis.  All Rights Reserved.
The author of LDL, Timothy A. Davis., has executed a license with Google LLC
to permit distribution of this code and derivative works as part of Eigen under
the Mozilla Public License v. 2.0, as stated at the top of this file.
*/

struct WindowReport {
    const char* reason = "disabled";
    int dense = 0, team = 0, workers = 0, blocks = 0, last = 0, fp_serial = 0;
    std::uint64_t bytes = 0, reserved = 0;
    std::uint64_t prefix_updates = 0, prepared_updates = 0, remaining_updates = 0;
    double prefix_seconds = 0.0, prepare_seconds = 0.0, commit_seconds = 0.0;
};

class PreorderedLdlt : public Eigen::SimplicialLDLT<CholMatrix, Eigen::Upper, Eigen::NaturalOrdering<int>> {
public:
    void analyze(const CholMatrix& ap) { this->analyzePattern_preordered(ap, true); }
    void factor(const CholMatrix& ap) { this->template factorize_preordered<true>(ap); }
    const CholMatrix& lower_matrix() const { return this->m_matrix; }
    const Eigen::VectorXd& diagonal() const { return this->m_diag; }
    Eigen::VectorXd& diagonal_for_tests() { return this->m_diag; }
    void drop_tree() {
        this->m_parent.resize(0);
        this->m_nonZerosPerCol.resize(0);
    }

    // False means no numeric row was touched, and the original Eigen method
    // may run. True includes numerical failure, reported by info() as before.
    bool factor_window(const CholMatrix& ap, int dense, int lanes, int threads, const Hooks& hooks,
                       WindowReport& report) {
        constexpr int width = 4;
        const int n = static_cast<int>(ap.rows());
        report.dense = dense;
        if (n <= 0 || dense < width || dense >= n || threads < width || lanes <= 0 || lanes > 8) {
            report.reason = "shape_or_team";
            return false;
        }
#if !defined(_OPENMP)
        report.reason = "no_openmp";
        return false;
#else
        if (omp_in_parallel()) {
            report.reason = "nested";
            return false;
        }
        // The numeric ledger reserves the future n*lanes doubles as well as
        // 20*n bytes of symbolic and factor scratch. Neither Eigen's numeric
        // scratch nor f.y is present while these four row workspaces live.
        const std::uint64_t live = static_cast<std::uint64_t>(n);
        const std::uint64_t reserved = live * (20 + 8 * static_cast<std::uint64_t>(lanes));
        report.reserved = reserved;
        if (live * 68 > reserved) {
            report.reason = "reservation";
            return false;
        }
        constexpr unsigned csr_control = 0xffc0U;
        constexpr unsigned csr_exception_masks = 0x1f80U;
        const unsigned csr = _mm_getcsr() & csr_control;
        const int rounding = std::fegetround();
        if (rounding < 0 || (csr & csr_exception_masks) != csr_exception_masks) {
            report.reason = "fp_mode";
            return false;
        }
        std::vector<double> y;
        std::vector<int> pattern, tags, frontier;
        try {
            const std::size_t count = static_cast<std::size_t>(n) * width;
            y.resize(count);
            pattern.resize(count);
            tags.resize(count);
            frontier.resize(static_cast<std::size_t>(n));
            report.bytes = 8ULL * y.capacity() + 4ULL * (pattern.capacity() + tags.capacity() + frontier.capacity());
            if (report.bytes > reserved) {
                report.reason = "reservation";
                return false;
            }
            this->m_diag.resize(n);
        } catch (const std::bad_alloc&) {
            report.reason = "allocation";
            return false;
        }
        const int tail = n - dense;
        const int* Lp = this->m_matrix.outerIndexPtr();
        const auto start = std::chrono::steady_clock::now();
        bool ok = true;
        for (int k = 0; k < tail; ++k) {
            this->m_nonZerosPerCol[k] = 0;
            const int top = row_pattern(ap, k, y.data(), pattern.data(), tags.data());
            ok = finish_row<false>(k, n, top, y.data(), pattern.data(), nullptr, 0, report.prefix_updates);
            if (!ok) break;
        }
        report.prefix_seconds = elapsed(start);
        const internal::Team crew(width, hooks, width);
        for (int b = tail; ok && b < n;) {
            const int count = std::min(width, n - b);
            ++report.blocks;
            report.last = count;
            std::copy(this->m_nonZerosPerCol.data(), this->m_nonZerosPerCol.data() + b, frontier.data());
            int tops[width] = {}, teams[width] = {}, workers[width] = {};
            bool matching[width] = {};
            std::uint64_t work[width] = {};
            const auto prepare_start = std::chrono::steady_clock::now();
            auto prepare = [&](int slot) {
                const std::size_t offset = static_cast<std::size_t>(slot) * n;
                double* own_y = y.data() + offset;
                int* own_pattern = pattern.data() + offset;
                tops[slot] = row_pattern(ap, b + slot, own_y, own_pattern, tags.data() + offset);
                work[slot] = prepare_prefix(b, n, tops[slot], own_y, own_pattern, frontier.data(), Lp);
            };
            crew.run(count, [&](int slot) {
                teams[slot] = omp_get_num_threads();
                workers[slot] = omp_get_thread_num();
                matching[slot] = ((_mm_getcsr() & csr_control) == csr && std::fegetround() == rounding);
                if (matching[slot]) prepare(slot);
            });
            bool observed[width] = {};
            for (int slot = 0; slot < count; ++slot) {
                report.team = std::max(report.team, teams[slot]);
                observed[workers[slot]] = true;
                if (!matching[slot]) {
                    ++report.fp_serial;
                    prepare(slot);
                }
                report.prepared_updates += work[slot];
            }
            report.workers = std::max(report.workers, static_cast<int>(std::count(observed, observed + width, true)));
            report.prepare_seconds += elapsed(prepare_start);
            const auto commit_start = std::chrono::steady_clock::now();
            for (int slot = 0; slot < count; ++slot) {
                const int k = b + slot;
                const std::size_t offset = static_cast<std::size_t>(slot) * n;
                this->m_nonZerosPerCol[k] = 0;
                ok = finish_row<true>(k, n, tops[slot], y.data() + offset, pattern.data() + offset,
                                      frontier.data(), b, report.remaining_updates);
                if (!ok) break;
            }
            report.commit_seconds += elapsed(commit_start);
            b += count;
        }
        this->m_info = ok ? Eigen::Success : Eigen::NumericalIssue;
        this->m_factorizationIsOk = true;
        report.reason = ok ? "used" : "pivot_zero";
        return true;
#endif
    }

private:
    static double elapsed(std::chrono::steady_clock::time_point start) {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    }

    // Reach in the same elimination tree, in the same order as Eigen's
    // factorize_preordered. Each row owns its scatter and tag arrays.
    int row_pattern(const CholMatrix& ap, int k, double* y, int* pattern, int* tags) const {
        const int n = static_cast<int>(ap.rows());
        y[k] = 0.0;
        int top = n;
        tags[k] = k;
        for (CholMatrix::InnerIterator it(ap, k); it; ++it) {
            int i = it.index();
            if (i <= k) {
                y[i] += Eigen::numext::conj(it.value());
                Eigen::Index len;
                for (len = 0; tags[i] != k; i = this->m_parent[i]) {
                    pattern[len++] = i;
                    tags[i] = k;
                }
                while (len > 0) pattern[--top] = pattern[--len];
            }
        }
        return top;
    }

    std::uint64_t prepare_prefix(int b, int n, int top, double* y, const int* pattern,
                                 const int* frontier, const int* Lp) const {
        const int* Li = this->m_matrix.innerIndexPtr();
        const double* Lx = this->m_matrix.valuePtr();
        std::uint64_t updates = 0;
        for (; top < n; ++top) {
            const Eigen::Index i = pattern[top];
            if (i >= b) continue;
            const double yi = y[i];
            const Eigen::Index p2 = Lp[i] + frontier[i];
            for (Eigen::Index p = Lp[i]; p < p2; ++p)
                y[Li[p]] -= Eigen::numext::conj(Lx[p]) * yi;
            // The value at i cannot receive a later contribution in the
            // topological pattern. Leave it for the sequential D/insert pass.
            updates += static_cast<std::uint64_t>(frontier[i]);
        }
        return updates;
    }

    template <bool Window>
    bool finish_row(int k, int n, int top, double* y, const int* pattern, const int* frontier,
                    int b, std::uint64_t& updates) {
        const int* Lp = this->m_matrix.outerIndexPtr();
        int* Li = this->m_matrix.innerIndexPtr();
        double* Lx = this->m_matrix.valuePtr();
        double d = Eigen::numext::real(y[k]) * this->m_shiftScale + this->m_shiftOffset;
        y[k] = 0.0;
        for (; top < n; ++top) {
            const Eigen::Index i = pattern[top];
            const double yi = y[i];
            y[i] = 0.0;
            const double l_ki = yi / Eigen::numext::real(this->m_diag[i]);
            const Eigen::Index p2 = Lp[i] + this->m_nonZerosPerCol[i];
            Eigen::Index p = Lp[i];
            if constexpr (Window) {
                if (i < b) p += frontier[i];
            }
            updates += static_cast<std::uint64_t>(p2 - p);
            for (; p < p2; ++p) y[Li[p]] -= Eigen::numext::conj(Lx[p]) * yi;
            d -= Eigen::numext::real(l_ki * Eigen::numext::conj(yi));
            Li[p] = k;
            Lx[p] = l_ki;
            ++this->m_nonZerosPerCol[i];
        }
        this->m_diag[k] = d;
        return d != 0.0;
    }
};
