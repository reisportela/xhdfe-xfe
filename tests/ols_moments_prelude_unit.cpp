// run_ols_fast_from_xtx_moments (src/ols.cpp, perf/fora-iteracoes-20261206) repeats the first 28 lines of
// run_ols_fast_from_xtx above eight columns: the refusal of clustered inference, the dimension checks, the origin
// shift (with the response's own shift when centre_response is set and there are no weights) and the wide normal
// equations. On the same inputs the two must take the same branch and leave the same bits; this test keeps the copy
// from diverging in silence. Without explicit threads (and below the parallel row threshold) the OLS forms its own
// normal equations by the same product in both, so the normal branch is compared too. Cases, at ten columns:
//   normal (unweighted, analytic weights), origin shift (a column of ones and a column at 1e8 from the origin;
//   centre_response on and off; with weights), wide normal equations (a near copy, s = 1e-6), and the two refusals.
// Each case first checks, by the prelude's own criteria on the normal equations it is given (a column of ones and
// 1 - corr^2 <= 2^-13; the normalised LDLT's rcond below 1e-8), that it lies in the branch it is meant to reach.
#include <Eigen/Dense>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>

#include "ols_precision.hpp"

namespace hdfe {
namespace detail {
// Declared here as in src/hdfe_regressor_v11.cpp, its only caller.
OlsResult run_ols_fast_from_xtx_moments(const Eigen::VectorXd& y, const Eigen::Ref<const Eigen::MatrixXd>& X,
    const Eigen::VectorXd* weights, StandardErrorType se_type, double total_sum_squares,
    double within_sum_squares, const Eigen::MatrixXd& xtx, const Eigen::VectorXd& xty, double n_effective,
    bool weights_are_frequencies, bool num_threads_explicit, ParallelWorkObserver* parallel_observer,
    bool centre_response);
}  // namespace detail
}  // namespace hdfe

namespace {

using hdfe::StandardErrorType;
using hdfe::detail::OlsResult;

int failures = 0;
int checks = 0;

bool same_bits(const Eigen::MatrixXd& a, const Eigen::MatrixXd& b) {
    return a.rows() == b.rows() && a.cols() == b.cols() &&
           (a.size() == 0 || std::memcmp(a.data(), b.data(), sizeof(double) * static_cast<std::size_t>(a.size())) == 0);
}

bool same_bits(double a, double b) { return std::memcmp(&a, &b, sizeof(double)) == 0; }

bool same_result(const OlsResult& a, const OlsResult& b) {
    return same_bits(a.coefficients, b.coefficients) && same_bits(a.std_errors, b.std_errors) &&
           same_bits(a.tvalues, b.tvalues) && same_bits(a.pvalues, b.pvalues) && same_bits(a.conf_int, b.conf_int) &&
           same_bits(a.residuals, b.residuals) && same_bits(a.covariance, b.covariance) &&
           same_bits(a.xtx_inv, b.xtx_inv) && same_bits(a.cov_scale, b.cov_scale) &&
           same_bits(a.df_resid, b.df_resid) && same_bits(a.rss, b.rss) && same_bits(a.tss, b.tss) &&
           same_bits(a.within_tss, b.within_tss) && same_bits(a.r2, b.r2) && same_bits(a.r2_within, b.r2_within) &&
           same_bits(a.sigma2, b.sigma2) && a.nobs == b.nobs && a.num_clusters == b.num_clusters;
}

void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what.c_str());
    failures += ok ? 0 : 1;
    ++checks;
}

struct Case {
    Eigen::VectorXd y;
    Eigen::MatrixXd X;
    Eigen::VectorXd w;
    bool weighted = false;
    Eigen::MatrixXd xtx;
    Eigen::VectorXd xty;
    double tss = 0.0;
};

Case make_case(int kind, bool weighted, std::uint32_t seed) {
    constexpr int n = 4000;
    constexpr int p = 10;
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> normal(0.0, 1.0);
    std::uniform_real_distribution<double> uniform(0.2, 3.0);
    Case c;
    c.X.resize(n, p);
    for (int j = 0; j < p; ++j) {
        for (int i = 0; i < n; ++i) {
            c.X(i, j) = normal(rng);
        }
    }
    if (kind == 1) {  // origin shift: a column of ones and a column far from the origin
        c.X.col(p - 1).setOnes();
        c.X.col(0).array() += 1e8;
    } else if (kind == 2) {  // wide normal equations: a near copy
        for (int i = 0; i < n; ++i) {
            c.X(i, p - 1) = c.X(i, p - 2) + 1e-6 * normal(rng);
        }
    }
    c.y.resize(n);
    for (int i = 0; i < n; ++i) {
        double value = normal(rng);
        for (int j = 0; j < p; ++j) {
            value += (1.0 - 2.0 * j / (p - 1.0)) * c.X(i, j);
        }
        c.y(i) = value;
    }
    c.weighted = weighted;
    c.w = Eigen::VectorXd::Ones(n);
    if (weighted) {
        for (int i = 0; i < n; ++i) {
            c.w(i) = uniform(rng);
        }
    }
    const Eigen::MatrixXd wx = c.X.array().colwise() * c.w.array();
    c.xtx = c.X.transpose() * wx;
    c.xty = wx.transpose() * c.y;
    const double mean = c.y.dot(c.w) / c.w.sum();
    c.tss = ((c.y.array() - mean).square() * c.w.array()).sum();
    return c;
}

bool has_ones_column(const Case& c) {
    for (int j = 0; j < c.X.cols(); ++j) {
        if ((c.X.col(j).array() == 1.0).all()) {
            return true;
        }
    }
    return false;
}

// The origin-shift criterion of find_ols_origin_shift for column 0 against the column of ones (the last).
bool shift_criterion(const Case& c) {
    const int k = static_cast<int>(c.X.cols()) - 1;
    const double corr = std::abs(c.xtx(0, k)) / std::sqrt(c.xtx(0, 0)) / std::sqrt(c.xtx(k, k));
    return has_ones_column(c) && 1.0 - corr * corr <= 0x1p-13;
}

// The criterion of normal_equations_need_wide: the normalised LDLT's reciprocal condition below 1e-8.
bool wide_criterion(const Case& c) {
    const Eigen::VectorXd scale = c.xtx.diagonal().array().sqrt();
    Eigen::MatrixXd normalised = c.xtx;
    normalised.array().colwise() /= scale.array();
    normalised.array().rowwise() /= scale.transpose().array();
    const Eigen::LDLT<Eigen::MatrixXd> factor(normalised);
    return factor.info() != Eigen::Success || !factor.isPositive() || !(factor.rcond() >= 1e-8);
}

void compare(const char* name, const Case& c, StandardErrorType se, bool centre) {
    const Eigen::VectorXd* w = c.weighted ? &c.w : nullptr;
    const double n_eff = c.weighted ? c.w.sum() : static_cast<double>(c.X.rows());
    const OlsResult a = hdfe::detail::run_ols_fast_from_xtx(c.y, c.X, w, se, c.tss, c.tss, c.xtx, c.xty, n_eff,
                                                            false, false, nullptr, centre);
    const OlsResult b = hdfe::detail::run_ols_fast_from_xtx_moments(c.y, c.X, w, se, c.tss, c.tss, c.xtx, c.xty,
                                                                    n_eff, false, false, nullptr, centre);
    check(same_result(a, b), std::string(name) + ": the same bits from both entries");
}

std::string refusal(bool moments, const Case& c, const Eigen::MatrixXd& xtx, StandardErrorType se) {
    try {
        if (moments) {
            hdfe::detail::run_ols_fast_from_xtx_moments(c.y, c.X, nullptr, se, c.tss, c.tss, xtx, c.xty, 0.0, false,
                                                        false, nullptr, false);
        } else {
            hdfe::detail::run_ols_fast_from_xtx(c.y, c.X, nullptr, se, c.tss, c.tss, xtx, c.xty, 0.0, false, false,
                                                nullptr, false);
        }
    } catch (const std::exception& error) {
        return error.what();
    }
    return "<no refusal>";
}

}  // namespace

int main() {
    const Case normal = make_case(0, false, 20261207u);
    const Case normal_w = make_case(0, true, 20261208u);
    const Case shift = make_case(1, false, 20261209u);
    const Case shift_w = make_case(1, true, 20261210u);
    const Case wide = make_case(2, false, 20261211u);
    const Case wide_w = make_case(2, true, 20261212u);
    check(!has_ones_column(normal) && !wide_criterion(normal) && !has_ones_column(normal_w) &&
              !wide_criterion(normal_w), "the normal cases reach the normal branch");
    check(shift_criterion(shift) && shift_criterion(shift_w), "the origin-shift cases meet the shift criterion");
    check(!has_ones_column(wide) && wide_criterion(wide) && !has_ones_column(wide_w) && wide_criterion(wide_w),
          "the wide cases meet the wide criterion");
    compare("normal, unweighted", normal, StandardErrorType::Homoskedastic, false);
    compare("normal, robust, analytic weights", normal_w, StandardErrorType::Robust, false);
    compare("origin shift, centre_response off", shift, StandardErrorType::Homoskedastic, false);
    compare("origin shift, centre_response on", shift, StandardErrorType::Homoskedastic, true);
    compare("origin shift, robust, centre_response on", shift, StandardErrorType::Robust, true);
    compare("origin shift, analytic weights, centre_response on", shift_w, StandardErrorType::Homoskedastic, true);
    compare("wide normal equations, unweighted", wide, StandardErrorType::Homoskedastic, false);
    compare("wide normal equations, robust, analytic weights", wide_w, StandardErrorType::Robust, false);
    check(refusal(false, normal, normal.xtx, StandardErrorType::Cluster) ==
              refusal(true, normal, normal.xtx, StandardErrorType::Cluster) &&
          refusal(true, normal, normal.xtx, StandardErrorType::Cluster) != "<no refusal>",
          "clustered inference: the same refusal");
    const Eigen::MatrixXd small = normal.xtx.topLeftCorner(9, 9);
    check(refusal(false, normal, small, StandardErrorType::Homoskedastic) ==
              refusal(true, normal, small, StandardErrorType::Homoskedastic) &&
          refusal(true, normal, small, StandardErrorType::Homoskedastic) != "<no refusal>",
          "normal equations of the wrong size: the same refusal");
    std::printf("OLS_MOMENTS_PRELUDE_UNIT %s %d checks %d failures\n", failures == 0 ? "PASS" : "FAIL", checks,
                failures);
    return failures == 0 ? 0 : 1;
}
