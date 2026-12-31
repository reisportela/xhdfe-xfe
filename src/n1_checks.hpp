#ifndef HDFE_N1_NORMAL_HPP
#define HDFE_N1_NORMAL_HPP

#include <algorithm>
#include <cfloat>
#include <cstdint>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <vector>

#include <Eigen/Dense>

#include "hdfe/ieee_bits.hpp"

namespace hdfe { namespace detail {

inline thread_local bool n1_capture_active = false;

struct N1Failure : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct N1RefinementBudget {
    int maximum;
    bool used = false;
    int remaining(int completed, const N1Failure& failure) {
        if (used || completed >= maximum)
            throw N1Failure(std::string(failure.what()) +
                (used ? "; the single N1 refinement was exhausted" :
                        "; no absorption iteration budget remains"));
        used = true;
        return maximum - completed;
    }
};

struct ScopedN1Capture {
    bool previous;
    // Per-row evidence is captured only when `enable` is true (audit mode);
    // the default fit keeps the free normal-equation defect check instead.
    explicit ScopedN1Capture(bool enable = true) : previous(n1_capture_active) {
        if (enable) n1_capture_active = true;
    }
    ~ScopedN1Capture() { n1_capture_active = previous; }
    ScopedN1Capture(const ScopedN1Capture&) = delete;
    ScopedN1Capture& operator=(const ScopedN1Capture&) = delete;
};

// Private evidence from the same rows and coefficients used to form u.
// Acceptance is relative to ||score||_W ||u||_W, plus a separate arithmetic
// allowance; the scale of the fitted values never replaces ||u||_W.
struct N1NormalCoordinate {
    long double moment = 0;
    long double score_sq = 0;
    long double absolute_products = 0;
    long double formation_products = 0;
};

struct N1NormalChunk {
    long double residual_sq = 0;
    long double within_y_sq = 0;
    std::vector<long double> within_x_sq;
    std::vector<N1NormalCoordinate> coordinates;
    int rows = 0;
    bool finite = true;

    explicit N1NormalChunk(int p = 0)
        : within_x_sq(p, 0), coordinates(p) {}

    template<class Score, class Actual, class Coefficient>
    void add(double y, double residual, double weight, int p,
             Score score, Actual actual, Coefficient coefficient) {
        ++rows;
        finite = finite && ieee_finite(y) && ieee_finite(residual) &&
                 ieee_finite(weight);
        const long double w = weight, u = residual;
        long double formation = std::abs(static_cast<long double>(y));
        for (int j = 0; j < p; ++j) {
            const double x_value = actual(j);
            finite = finite && ieee_finite(x_value);
            const double b_value = coefficient(j);
            finite = finite && ieee_finite(b_value);
            const long double x = x_value, b = b_value;
            formation += std::abs(x * b);
            within_x_sq[j] += x * x;
        }
        residual_sq += w * u * u;
        within_y_sq += static_cast<long double>(y) * y;
        for (int j = 0; j < p; ++j) {
            const double s_value = score(j);
            finite = finite && ieee_finite(s_value);
            const long double s = s_value, ws = w * s;
            auto& c = coordinates[j];
            c.moment += ws * u;
            c.score_sq += ws * s;
            c.absolute_products += std::abs(ws * u);
            c.formation_products += std::abs(ws) * formation;
        }
    }
};

struct N1NormalEvidence {
    std::vector<N1NormalChunk> chunks;
    int columns = 0;

    N1NormalEvidence(int count, int p) : columns(p) {
        chunks.reserve(count);
        for (int k = 0; k < count; ++k) chunks.emplace_back(p);
    }

    // gamma_k bounds k rounded operations. A bound outside its domain is
    // inconclusive, never an excuse to reject or tighten the solver.
    static long double gamma(long double k) {
        const long double ku = k *
            (std::numeric_limits<double>::epsilon() / 2.0L);
        return ku < 1 ? ku / (1 - ku) :
            std::numeric_limits<long double>::infinity();
    }

    struct Summary {
        long double rss = 0;
        long double y_sq = 0;
        std::vector<long double> x_sq;
    };

    Summary summary() const {
        Summary out;
        out.x_sq.assign(columns, 0);
        for (const auto& chunk : chunks) {
            if (!chunk.finite)
                throw N1Failure("N1: non-finite estimation residual; no estimates returned");
            out.rss += chunk.residual_sq;
            out.y_sq += chunk.within_y_sq;
            for (int j = 0; j < columns; ++j)
                out.x_sq[j] += chunk.within_x_sq[j];
        }
        return out;
    }

    void require(double tolerance) const {
        long double rss = 0;
        int longest = 0;
        std::vector<N1NormalCoordinate> totals(columns);
        for (const auto& chunk : chunks) {
            if (!chunk.finite)
                throw N1Failure(
                    "N1: non-finite estimation residual; no estimates returned");
            rss += chunk.residual_sq;
            longest = std::max(longest, chunk.rows);
            for (int j = 0; j < columns; ++j) {
                totals[j].moment += chunk.coordinates[j].moment;
                totals[j].score_sq += chunk.coordinates[j].score_sq;
                totals[j].absolute_products += chunk.coordinates[j].absolute_products;
                totals[j].formation_products += chunk.coordinates[j].formation_products;
            }
        }
        const long double accumulation = gamma(longest + chunks.size() + 4);
        const long double formation = gamma(2.L * columns + 2);
        for (int j = 0; j < columns; ++j) {
            const auto& c = totals[j];
            const long double scale = std::sqrt(c.score_sq) * std::sqrt(rss);
            const long double arithmetic =
                accumulation * c.absolute_products +
                (4 * accumulation + formation) * c.formation_products;
            const long double defect = std::abs(c.moment);
            if (defect > tolerance * scale + arithmetic) {
                std::ostringstream message;
                message << "N1: normal equation failed at column " << j + 1
                        << " (defect=" << defect << ", limit="
                        << tolerance * scale << ", arithmetic=" << arithmetic
                        << "); no estimates returned";
                throw N1Failure(message.str());
            }
        }
    }
};

// Keep the signed group sums already formed by the absorption certificate.
// The three extra columns per moment contain ||d||_W^2, ||Wd||^2 and the
// actual number of summands; no incidence structure or new RHS is constructed.
struct N1FeEvidence {
    using Matrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic,
                                 Eigen::RowMajor>;
    struct Block {
        Matrix sums;
        int rhs_count;
        int moment_count;
        int extras;
        int chunks;
    };
    std::vector<Block> blocks;

    void add_block(Matrix sums, int rhs_count, int moment_count,
                   int extras, int chunks) {
        blocks.push_back({std::move(sums), rhs_count, moment_count, extras, chunks});
    }

    void require(const Eigen::VectorXd& beta, const std::vector<int>& columns,
                 const N1NormalEvidence& normal, double tolerance) const {
        if (beta.size() != static_cast<int>(columns.size()) ||
            normal.columns != beta.size())
            throw N1Failure("N1: inconsistent fitted-column evidence; no estimates returned");
        const auto norms = normal.summary();
        long double formation_norm = std::sqrt(norms.y_sq);
        for (int j = 0; j < beta.size(); ++j)
            formation_norm += std::abs(static_cast<long double>(beta[j])) *
                              std::sqrt(norms.x_sq[j]);
        for (std::size_t dim = 0; dim < blocks.size(); ++dim) {
            const auto& block = blocks[dim];
            for (int moment = 0; moment < block.moment_count; ++moment) {
                const int base = moment * block.rhs_count;
                for (int group = 0; group < block.sums.rows(); ++group) {
                    long double value = block.sums(group, base);
                    long double absolute = std::abs(value);
                    for (int j = 0; j < beta.size(); ++j) {
                        if (columns[j] < 0 || columns[j] + 1 >= block.rhs_count)
                            throw N1Failure("N1: invalid absorbed-column evidence; no estimates returned");
                        const long double term = static_cast<long double>(beta[j]) *
                            block.sums(group, base + columns[j] + 1);
                        value -= term;
                        absolute += std::abs(term);
                    }
                    const double diagonal = block.sums(group, block.extras + 3 * moment);
                    const double operator_sq = block.sums(group, block.extras + 3 * moment + 1);
                    const double count = block.sums(group, block.extras + 3 * moment + 2);
                    if (!ieee_finite(static_cast<double>(value)) ||
                        !ieee_finite(diagonal) || !ieee_finite(operator_sq) ||
                        diagonal < 0 || operator_sq < 0)
                        throw N1Failure("N1: non-finite FE moment; no estimates returned");
                    const long double accumulation = N1NormalEvidence::gamma(count + block.chunks + 2);
                    const long double arithmetic =
                        accumulation * std::sqrt(static_cast<long double>(operator_sq)) * formation_norm +
                        N1NormalEvidence::gamma(2 * beta.size() + 2) * absolute;
                    const long double scale = std::sqrt(static_cast<long double>(diagonal)) *
                                              std::sqrt(norms.rss);
                    if (std::abs(value) > tolerance * scale + arithmetic) {
                        std::ostringstream message;
                        message << "N1: FE moment failed at block " << dim + 1
                                << ", group " << group + 1 << ", moment " << moment + 1
                                << " (defect=" << std::abs(value) << ", limit="
                                << tolerance * scale << ", arithmetic=" << arithmetic
                                << "); no estimates returned";
                        throw N1Failure(message.str());
                    }
                }
            }
        }
    }
};

// A row of the mixed savefe reconstruction. Each slope takes one product,
// and summing t intercept and slope terms takes at most t-1 additions.
struct N1SlopeRoundoff {
    long double magnitude = 0;
    std::uint64_t terms = 0;
    std::uint64_t products = 0;
    bool finite = true;

#if LDBL_MAX_EXP == DBL_MAX_EXP
    int shift = 0;
#endif
    void include_magnitude(long double value) {
#if LDBL_MAX_EXP == DBL_MAX_EXP
        // At most two terms per int-indexed dimension. Keep room for the sum.
        if (!shift && (magnitude > 0x1p1021 || std::abs(value) > 0x1p1021)) {
            shift = 34;
            magnitude *= 0x1p-34;
        }
        if (shift) value *= 0x1p-34;
#endif
        magnitude += std::abs(value);
    }

    void add_intercept(long double value) {
        finite = finite && ieee_finite(static_cast<double>(value));
        include_magnitude(value);
        ++terms;
    }

    long double add_slope(double beta, double z) {
        const long double product = static_cast<long double>(beta) * z;
        finite = finite && ieee_finite(beta) && ieee_finite(z) &&
                 ieee_finite(static_cast<double>(product));
        include_magnitude(product);
        ++terms;
        ++products;
        return product;
    }

    long double allowance() const {
        const auto bound = N1NormalEvidence::gamma(
            static_cast<long double>(products) + (terms ? terms - 1 : 0)) * magnitude;
#if LDBL_MAX_EXP == DBL_MAX_EXP
        return shift ? bound * 0x1p34 : bound;
#else
        return bound;
#endif
    }
};

struct N1ReconstructionEvidence {
    long double error_sq = 0;
    long double scale_sq = 0;
    long double arithmetic_sq = 0;
    bool finite = true;

#if LDBL_MAX_EXP == DBL_MAX_EXP
    // Each sum is in units of 2^(2*shift). Keep separate units: a large,
    // correctly fitted row must not erase a small defect on a different row.
    int error_shift = 0, scale_shift = 0, arithmetic_shift = 0;

    static void merge(long double& total, int& shift, long double part, int units) noexcept {
        if (part == 0) return;
        if (total == 0) shift = units;
        if (units > shift) {
            total = std::ldexp(static_cast<double>(total), 2 * (shift - units));
            shift = units;
        }
        total += std::ldexp(static_cast<double>(part), 2 * (units - shift));
    }

    static void add_squares(long double& total, int& shift, double a, double b,
                            int units, double weight) noexcept {
        const double largest = std::max(std::abs(a), std::abs(b));
        if (largest == 0 || weight == 0) return;
        if (largest > 0x1p200 || largest < 0x1p-200 ||
            weight > 0x1p200 || weight < 0x1p-200) {
            const int h = std::ilogb(largest);
            int k = std::ilogb(weight);
            if (k % 2 != 0) --k;
            a = std::ldexp(a, -h);
            b = std::ldexp(b, -h);
            weight = std::ldexp(weight, -k);
            units += h + k / 2;
        }
        merge(total, shift, weight * (a * a + b * b), units);
    }
#endif

    void append(const N1ReconstructionEvidence& other) noexcept {
        finite = finite && other.finite;
#if LDBL_MAX_EXP == DBL_MAX_EXP
        merge(error_sq, error_shift, other.error_sq, other.error_shift);
        merge(scale_sq, scale_shift, other.scale_sq, other.scale_shift);
        merge(arithmetic_sq, arithmetic_shift, other.arithmetic_sq, other.arithmetic_shift);
#else
        error_sq += other.error_sq;
        scale_sq += other.scale_sq;
        arithmetic_sq += other.arithmetic_sq;
#endif
    }

    // `partial` and `fe_total` use the fixed pre-recovery intercept gauge;
    // published intercept/FE shifts cancel before entering this evidence.
    // The scale never includes magnitudes of cancelling individual alphas.
    void add(double partial, double fe_total, double published_u, double ols_u,
             double weight, long double operations, const N1SlopeRoundoff* slopes = nullptr) {
        finite = finite && ieee_finite(partial) && ieee_finite(fe_total) &&
                 ieee_finite(published_u) && ieee_finite(ols_u);
        finite = finite && ieee_finite(weight) && weight >= 0 && (!slopes || slopes->finite);
        if (!finite || weight == 0) return;
#if LDBL_MAX_EXP == DBL_MAX_EXP
        const double bound = slopes ? static_cast<double>(slopes->allowance()) : 0.;
        if (!ieee_finite(bound)) { finite = false; return; }
        const double largest = std::max({std::abs(partial), std::abs(fe_total),
                                         std::abs(ols_u), std::abs(published_u), bound});
        if (largest == 0) return;
        const int h = largest > 0x1p200 || largest < 0x1p-200 ? std::ilogb(largest) : 0;
        const double a = std::ldexp(partial, -h), b = std::ldexp(fe_total, -h);
        const double c = std::ldexp(ols_u, -h), d = std::ldexp(published_u, -h);
        const double defect = std::max(std::abs(a - b - c), std::abs(a - b - d));
        const double allowance = N1NormalEvidence::gamma(operations) *
            (std::abs(a) + std::abs(b) + std::abs(c)) + std::ldexp(bound, -h);
        const double excess = std::max(0., defect - allowance);
        add_squares(error_sq, error_shift, excess, 0., h, weight);
        add_squares(scale_sq, scale_shift, partial, ols_u, 0, weight);
        add_squares(arithmetic_sq, arithmetic_shift, allowance, 0., h, weight);
#else
        const long double error = static_cast<long double>(partial) - fe_total - ols_u;
        const long double identity = static_cast<long double>(partial) - fe_total - published_u;
        const long double magnitude = std::abs(static_cast<long double>(partial)) +
            std::abs(static_cast<long double>(fe_total)) + std::abs(static_cast<long double>(ols_u));
        long double arithmetic = N1NormalEvidence::gamma(operations) * magnitude;
        if (slopes) arithmetic += slopes->allowance();
        const long double excess = std::max(0.0L, std::max(std::abs(error), std::abs(identity)) - arithmetic);
        error_sq += weight * excess * excess;
        scale_sq += weight * (static_cast<long double>(partial) * partial +
                              static_cast<long double>(ols_u) * ols_u);
        arithmetic_sq += weight * arithmetic * arithmetic;
#endif
    }

    void require(double tolerance) const {
        bool failed = !finite || !ieee_finite(tolerance) || tolerance < 0.0;
#if LDBL_MAX_EXP == DBL_MAX_EXP
        const double defect = std::sqrt(static_cast<double>(error_sq));
        const double scale = std::sqrt(static_cast<double>(scale_sq));
        if (!failed && defect > 0) {
            if (scale == 0 || tolerance == 0) {
                failed = true;
            } else {
                // Compare without materialising a potentially unrepresentable
                // product or quotient. The two norms need not share units.
                int e = 0, s = 0, t = 0, adjustment = 0;
                const double lhs = std::frexp(static_cast<double>(defect), &e);
                const double rhs = std::frexp(std::frexp(static_cast<double>(scale), &s) *
                                              std::frexp(tolerance, &t), &adjustment);
                e += error_shift;
                s += scale_shift + t + adjustment;
                failed = e > s || (e == s && lhs > rhs);
            }
        }
#else
        const long double defect = std::sqrt(error_sq);
        const long double scale = std::sqrt(scale_sq);
        failed = failed || defect > tolerance * scale;
#endif
        if (failed) {
            std::ostringstream message;
            message << "N1: published FE reconstruction failed (defect=" << defect;
#if LDBL_MAX_EXP == DBL_MAX_EXP
            message << "*2^" << error_shift << ", limit=" << tolerance << "*" << scale
                    << "*2^" << scale_shift;
#else
            message << ", limit=" << tolerance * scale;
#endif
            message << "); no estimates returned";
            throw N1Failure(message.str());
        }
    }
};

}} // namespace hdfe::detail
#endif
