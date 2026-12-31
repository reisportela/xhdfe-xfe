// Corrections of 27dec2026 to fits through the public entry point:
//  - without absorbed effects, a regressor whose mean is so large that centring the Gram matrix in
//    double cancels its variation is not collinear with the constant, and the influences of
//    Driscoll-Kraay do not come from the inverse that was rounded in the original coordinates; a
//    literal constant is, however many rows there are;
//  - with several ways of clustering, an explicit constant follows the rule of a recovered one, an
//    omitted column stays out of the correction, and so do the zeros of a singular slope block;
//  - the degrees of freedom asked for reach the classical inference with importance weights.
// The references are exact: rational for the design of 40 rows (x = 2^m + t, y = 5 + 2t + u, with t
// and u in {-1, 1}), closed forms or the translated fit for the others.
#include "hdfe/hdfe_regressor_v11.hpp"
#include "hdfe/ieee_bits.hpp"
#include <Eigen/Eigenvalues>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using Eigen::MatrixXd;
using Eigen::VectorXd;
using Eigen::VectorXi;
using Results = hdfe::HdfeResults;
using SE = hdfe::StandardErrorType;
using Groups = std::vector<VectorXi>;

namespace {

// Exceptions, not assert(): the production flags define NDEBUG.
void check(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}

void near(double got, double reference, const std::string& what, double relative = 1e-9) {
    if (hdfe::detail::ieee_finite(got) && std::abs(got - reference) <= 1e-12 + relative * std::abs(reference)) return;
    std::ostringstream message;
    message.precision(17);
    message << what << ": " << got << " against " << reference;
    throw std::runtime_error(message.str());
}

struct Fit {
    SE se = SE::Homoskedastic;
    Groups clusters;
    int bandwidth = -1;
    const VectorXd* weights = nullptr;
    bool frequency = false;
    Groups effects;
    double t_df = -1.0;
    bool importance = false;
    const MatrixXd* instruments = nullptr;

    // With instruments, the first column of X is endogenous.
    Results run(const VectorXd& y, const MatrixXd& X) const {
        hdfe::HdfeOptions options;
        options.se_type = se;
        options.dkraay_bandwidth = bandwidth;
        options.weights_are_frequencies = frequency;
        options.ssc_t_df = t_df;
        hdfe::v11::HdfeRegressorV11 regressor(options);
        regressor.fit(y, X, effects, weights, clusters.empty() ? nullptr : &clusters, instruments,
                      instruments ? std::vector<int>{0} : std::vector<int>{});
        if (importance) regressor.apply_importance_weights(*weights);
        check(regressor.results().converged && regressor.results().precision_certified, "convergence");
        return regressor.results();
    }
};

// The covariance (a, b \ b, c) in the coordinates (x - M, 1), taken to (x, 1).
void covariance(const Results& r, double M, double a, double b, double c, const std::string& what, double relative = 1e-9) {
    near(r.covariance(0, 0), a, what + ", V(x,x)", relative);
    near(r.covariance(0, 1), b - M * a, what + ", V(x,_cons)", relative);
    near(r.covariance(1, 0), b - M * a, what + ", V(_cons,x)", relative);
    near(r.covariance(1, 1), c - 2 * M * b + M * M * a, what + ", V(_cons,_cons)", relative);
}

double farthest(const MatrixXd& got, const MatrixXd& reference) {
    const VectorXd scale = reference.diagonal().cwiseSqrt().cwiseInverse();
    return (scale.asDiagonal() * (got - reference) * scale.asDiagonal()).cwiseAbs().maxCoeff();
}

void semidefinite(const MatrixXd& V, const std::string& what) {
    const VectorXd scale = V.diagonal().cwiseSqrt().cwiseInverse();
    check(V.diagonal().minCoeff() > 0 &&
          Eigen::SelfAdjointEigenSolver<MatrixXd>(scale.asDiagonal() * V * scale.asDiagonal()).eigenvalues()[0] >= -1e-12,
          what + ": not semidefinite");
}

struct Design {
    MatrixXd X;
    VectorXd y, w;
    VectorXi g, h, tt, pair;
};

// The rows of tests/stata/large_mean_psd_contract.do. With four rows: two periods of two rows each.
Design design(int m, int n) {
    Design d{MatrixXd(n, 1), VectorXd(n), VectorXd(n), VectorXi(n), VectorXi(n), VectorXi(n), VectorXi(n)};
    for (int i = 0; i < n; ++i) {
        const int j = n == 4 ? 2 * (i % 2) + i / 2 : i;
        const int t = j % 2 ? -1 : 1, u = (j / 2) % 2 ? -1 : 1;
        d.X(i, 0) = std::ldexp(1.0, m) + t;
        d.y[i] = 5 + 2 * t + u;
        d.w[i] = 1 + (j + 1) % 3;
        d.g[i] = 1 + j / 4;
        d.h[i] = 1 + 3 * (j + 1) % 7;
        d.tt[i] = 1 + (n == 4 ? j / 2 : j % 4);
        d.pair[i] = 1 + j / 2;
    }
    return d;
}

void large_mean(int m) {
    const Design d = design(m, 40);
    const double M = std::ldexp(1.0, m);
    enum Flag { no, yes, any };
    auto fit = [&](const Fit& options, Flag psd_fixed, double a, double b, double c, const std::string& name) {
        const Results r = options.run(d.y, d.X);
        const std::string what = name + ", m=" + std::to_string(m);
        check(r.omitted_reason.at(0) == 0, what + ": x omitted");
        const bool weighted = options.weights != nullptr;
        near(r.coefficients[0], weighted ? 3199.0 / 1599 : 2.0, what + ", b(x)");
        near(r.coefficients[1], weighted ? (8035.0 - 3199.0 * M) / 1599 : 5.0 - 2.0 * M, what + ", b(_cons)");
        near(r.rss, weighted ? (options.frequency ? 127840.0 : 63920.0) / 1599 : 40.0, what + ", rss");
        check(psd_fixed == any || r.vcv_psd_fixed == (psd_fixed == yes), what + ": psd flag");
        covariance(r, M, a, b, c, what);
    };
    fit({SE::Homoskedastic}, no, 1.0 / 38, 0, 1.0 / 38, "classical");
    fit({SE::Robust}, no, 1.0 / 38, 0, 1.0 / 38, "robust");
    fit({SE::Cluster, {d.g}}, no, 0, 0, 0, "cluster g");
    fit({SE::Cluster, {d.h}}, no, 637.0 / 60800, 0, 91.0 / 12160, "cluster h");
    fit({SE::Cluster, {d.tt}, 2}, no, 39.0 / 152, 0, 65.0 / 152, "dkraay 2");
    // Several ways: positive definite matrices, then two that are negative definite before the correction.
    // With a large mean the first two are singular as represented, and rounding can ask for the correction.
    const Flag definite = m <= 20 ? no : any;
    fit({SE::Cluster, {d.h, d.tt}}, definite, 91.0 / 304, 0, 2249.0 / 7600, "cluster h tt");
    fit({SE::Cluster, {d.g, d.h, d.tt}}, definite, 403.0 / 1520, 0, 1989.0 / 7600, "cluster g h tt");
    fit({SE::Cluster, {d.g, d.h}}, yes, 0, 0, 0, "cluster g h");
    fit({SE::Cluster, {d.g, d.h, d.pair}}, yes, 0, 0, 0, "cluster g h pair");
    fit({SE::Homoskedastic, {}, -1, &d.w}, no, 1278400.0 / 48579219, 31960.0 / 48579219, 1278400.0 / 48579219, "aweights");
    fit({SE::Cluster, {d.h}, -1, &d.w, true}, no, 2842101207113.0 / 169968015193626, 65815272880.0 / 84984007596813,
        2307642866879.0 / 169968015193626, "fweights, cluster h");
    fit({SE::Robust, {}, -1, &d.w}, no, 3793046737840.0 / 124207395718419, 28060316800.0 / 124207395718419,
        3793046737840.0 / 124207395718419, "pweights");
}

void four_rows() {
    const Design d = design(27, 4);
    for (const int bandwidth : {1, 2})
        covariance(Fit{SE::Cluster, {d.tt}, bandwidth}.run(d.y, d.X), 0x1p27, 0, 0, bandwidth == 1 ? 1.5 : 0.75,
                   "four rows, dkraay " + std::to_string(bandwidth));
}

// What must still be omitted: a constant, whatever its size, and one of two proportional columns.
void omissions() {
    const Design d = design(50, 40);
    for (const Groups& clusters : {Groups{}, Groups{d.h}, Groups{d.h, d.tt}}) {
        const Fit options{clusters.empty() ? SE::Homoskedastic : SE::Cluster, clusters};
        MatrixXd X(40, 2);
        X << d.X, 2 * d.X;
        const Results twice = options.run(d.y, X);
        check(twice.omitted_reason.at(0) == 0 && twice.omitted_reason.at(1) != 0, "proportional columns");
        near(twice.coefficients[0], 2.0, "kept column");
        X.col(0).array() -= 0x1p50;
        X.col(1).setConstant(0x1p30);
        const Results constant = options.run(d.y, X);
        check(constant.omitted_reason.at(0) == 0 && constant.omitted_reason.at(1) != 0, "constant column");
        near(constant.coefficients[0], 2.0, "column beside a constant");
    }
}

// The rounding that centring leaves on the diagonal of a constant grows with the rows, since all its
// terms are equal: from some tens of thousands on, a literal constant could pass for a regressor, and
// the regression then refused the design. The fit is the one without the column, also where a row of
// zero weight holds another value; one that weighs makes it a regressor.
void literal_constants() {
    const int n = 100000;
    std::uint64_t state = 4711;
    auto draw = [&] {   // uniform in [-1, 1)
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<double>(static_cast<std::int64_t>(state >> 12)) * 0x1p-51 - 1.0;
    };
    MatrixXd kept(n, 2), z(n, 1);
    VectorXd y(n), w(n);
    VectorXi g(n);
    for (int i = 0; i < n; ++i) {
        kept.row(i) << draw(), draw();
        z(i, 0) = kept(i, 0) + draw();
        y[i] = 1 + kept(i, 0) - 2 * kept(i, 1) + draw();
        w[i] = 1.5 + draw();
        g[i] = i % 20;
    }
    w[17] = 0;
    for (const bool iv : {false, true}) {
        for (const SE se : {SE::Homoskedastic, SE::Robust, SE::Cluster}) {
            for (const bool weighted : {false, true}) {
                Fit options{se, se == SE::Cluster ? Groups{g} : Groups{}, -1, weighted ? &w : nullptr};
                if (iv) options.instruments = &z;
                const Results without = options.run(y, kept);
                for (const double value : {0.1, 0.001, 1.0 / 3}) {
                    for (int position = iv ? 1 : 0; position <= 2; ++position) {
                        std::vector<int> columns{0, 1, 2, 3};
                        columns.erase(columns.begin() + position);
                        MatrixXd X(n, 3);
                        X(Eigen::all, std::vector<int>(columns.begin(), columns.begin() + 2)) = kept;
                        X.col(position).setConstant(value);
                        if (weighted) X(17, position) = 5;
                        const std::string what = std::string(iv ? "iv, " : "") + "constant " + std::to_string(value) +
                            " in column " + std::to_string(position + 1) + (weighted ? ", weights" : "");
                        const Results r = options.run(y, X);
                        check(r.omitted_reason.at(position) != 0 && r.coefficients[position] == 0, what + ": not omitted");
                        check(farthest(r.covariance(columns, columns), without.covariance) <= 1e-12 &&
                              (r.coefficients(columns) - without.coefficients).cwiseAbs().maxCoeff() <= 1e-12,
                              what + ": not the fit without it");
                        X(18, position) = 1 + value;
                        check(options.run(y, X).omitted_reason.at(position) == 0, what + ": omitted, though it varies");
                    }
                }
            }
        }
    }
    // Equal within each block of rows that a sum may take, but not from one block to the next: a regressor.
    const int rows = 7680;
    MatrixXd X(rows, 1);
    y.resize(rows);
    g.resize(rows);
    for (int i = 0; i < rows; ++i) {
        const int sign = (i / 160) % 2 ? 1 : -1;
        X(i, 0) = 0x1p30 + sign;
        y[i] = 5 + 2 * sign + ((i / 2) % 2 ? -1 : 1);
        g[i] = i % 5;
    }
    for (const Groups& clusters : {Groups{}, Groups{g}}) {
        const Results r = Fit{clusters.empty() ? SE::Homoskedastic : SE::Cluster, clusters}.run(y, X);
        check(r.omitted_reason.at(0) == 0, "constant within blocks: omitted");
        near(r.coefficients[0], 2.0, "constant within blocks");
    }
}

// Means that are not powers of two. In double, the centred diagonal is then sometimes positive by
// rounding alone, which kept x with a covariance of Driscoll-Kraay that was wrong. The reference is the
// fit on x - M, which this grid represents. The margin of the screening is reached at a mean of 2^23
// standard deviations: from there on the influences have full precision; below it, the inverse still has
// the digits that the contract needs.
void inexact_means() {
    const int n = 240;
    std::uint64_t state = 20261227;
    auto draw = [&] {   // uniform on a grid of 2^-10 in [-2, 2)
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<double>(static_cast<std::int64_t>(state >> 52) - 2048) / 1024.0;
    };
    VectorXi id(n), tt(n);
    for (int i = 0; i < n; ++i) { id[i] = 1 + i % 12; tt[i] = 1 + i / 12; }
    // The standard deviation is about 1.15, so 0x1p23 * 1.15 is the border.
    for (const double M : {0x1p23 + 0.5, 0x1p23 * 1.4 + 0.75, 98765432.125, 300000007.5, 1234567890.25, 27000000001.5,
                           1798365600123.25, 4398046511104.25}) {
        for (int sample = 0; sample < 4; ++sample) {
            MatrixXd X(n, 1), T(n, 1);
            VectorXd y(n), w(n);
            for (int i = 0; i < n; ++i) {
                T(i, 0) = draw();
                X(i, 0) = M + T(i, 0);
                w[i] = 2.5 + draw();
                y[i] = 1 + 0.5 * T(i, 0) + draw() + draw() * (tt[i] % 3);
            }
            for (const int bandwidth : {-1, 1, 4}) {
                for (const VectorXd* weights : {static_cast<const VectorXd*>(nullptr), static_cast<const VectorXd*>(&w)}) {
                    const Fit options{SE::Cluster, {bandwidth < 0 ? id : tt}, bandwidth, weights};
                    const Results r = options.run(y, X), c = options.run(y, T);
                    const std::string what = "mean " + std::to_string(M) + ", bandwidth " + std::to_string(bandwidth);
                    check(r.omitted_reason.at(0) == 0, what + ": x omitted");
                    near(r.coefficients[0], c.coefficients[0], what);
                    covariance(r, M, c.covariance(0, 0), c.covariance(0, 1), c.covariance(1, 1), what,
                               M < 0x1p23 * 1.2 ? 2e-8 : 1e-12);
                }
            }
        }
    }
}

// Sixty rows, clusters of three and four groups: the slope has a positive variance and the constant a
// negative one before the correction. The numbers are the closed form of the rule for one slope.
void explicit_constant() {
    MatrixXd X(60, 3);
    VectorXd y(60), w(60);
    VectorXi a(60), b(60);
    for (int j = 1; j <= 60; ++j) {
        const int x = j % 5 - 2, u = (j % 3 - 1) * (x + (j % 2 ? 1 : -1) * (1 - x));
        X.row(j - 1) << x, 2 * x, (j * j) % 11 + 1000;
        y[j - 1] = 2 + x + u;
        w[j - 1] = 1 + (x == 0);
        a[j - 1] = 1 + j % 3;
        b[j - 1] = 1 + j % 4;
    }
    for (const bool frequency : {false, true}) {
        const std::string what = frequency ? "sixty rows, fweights" : "sixty rows";
        const Fit options{SE::Cluster, {a, b}, -1, frequency ? &w : nullptr, frequency};
        Fit constant_effect = options;
        constant_effect.effects = {VectorXi::Ones(60)};
        const Results r = options.run(y, X.leftCols(1));
        check(r.vcv_psd_fixed, what + ": psd flag");
        near(r.covariance(0, 0), frequency ? 71.0 / 420 : 59.0 / 348, what + ", V(x,x)");
        near(r.covariance(0, 1), frequency ? 0.062010228563325242433 : 0.064744675486351926971, what + ", V(x,_cons)");
        near(r.covariance(1, 1), frequency ? 0.022746658415772561398 : 0.024724945853116796706, what + ", V(_cons,_cons)");
        near(r.std_errors[1], std::sqrt(r.covariance(1, 1)), what + ", se(_cons)");
        MatrixXd two(60, 2);
        two << X.col(0), X.col(2);
        for (const MatrixXd& regressors : {MatrixXd(X.leftCols(1)), two}) {
            const Results mine = options.run(y, regressors), theirs = constant_effect.run(y, regressors);
            check(mine.vcv_psd_fixed && theirs.vcv_psd_fixed, what + ": psd flags");
            check(farthest(mine.covariance, theirs.covariance) <= 1e-9, what + ": not the matrix of a constant effect");
            semidefinite(mine.covariance, what);
        }
    }
    // The correction takes the decision of a constant effect also when the terms of the covariance are 2^54
    // times larger than the covariance itself: residuals that cancel within each cell of the clusters.
    MatrixXd x(16, 1), z(16, 1);
    VectorXi first(16), second(16);
    for (const bool negative : {false, true}) {
        for (const int power : {0, 24, 27, 30}) {
            VectorXd response(16);
            for (int i = 0; i < 16; ++i) {
                first[i] = i / 8; second[i] = (i / 4) % 2; x(i, 0) = 1 - 2 * ((i / 2) % 2); z(i, 0) = 2 * x(i, 0);
                const double A = 2 * first[i] - 1, B = 2 * second[i] - 1, noise = std::ldexp(i % 2 ? -1.0 : 1.0, power);
                response[i] = 5 + 2 * x(i, 0) + noise +
                              (negative ? A * (1 + x(i, 0)) + 2 * A * B : 2 * A * (1 + x(i, 0)) + A * B * (x(i, 0) - 1));
            }
            for (const MatrixXd* instruments : {static_cast<const MatrixXd*>(nullptr), static_cast<const MatrixXd*>(&z)}) {
                Fit options{SE::Cluster, {first, second}};
                options.instruments = instruments;
                Fit constant_effect = options;
                constant_effect.effects = {VectorXi::Ones(16)};
                const std::string what = "sixteen rows, 2^" + std::to_string(power) + (negative ? ", negative" : ", correlation");
                const Results mine = options.run(response, x), theirs = constant_effect.run(response, x);
                check(mine.vcv_psd_fixed && theirs.vcv_psd_fixed, what + ": psd flags");
                near(mine.covariance(0, 0), negative ? 15.0 / 28 : 45.0 / 28, what + ", V(x,x)");
                check(farthest(mine.covariance, theirs.covariance) <= 1e-9, what + ": not the matrix of a constant effect");
                semidefinite(mine.covariance, what);
            }
        }
    }
    const Results mean = Fit{SE::Cluster, {a, b}}.run(y, MatrixXd(60, 0));
    check(mean.covariance(0, 0) >= 0 && hdfe::detail::ieee_finite(mean.std_errors[0]), "constant only");
}

// Regressors balanced within each cell of the clusters, and residuals that are constant in it: the slope
// has a covariance of zero, and what is computed for it is rounding. The variance of the constant is that
// of the mean of the residuals; the repair used to multiply it by a quotient of two roundings.
void null_slope() {
    std::uint64_t state = 72;
    auto draw = [&](int range) {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<int>((state >> 33) % static_cast<std::uint64_t>(range));
    };
    auto variance = [](const VectorXd& u, const VectorXi& a, const VectorXi& b, int smallest, int slopes) {
        const int n = static_cast<int>(u.size());
        const VectorXd centred = u.array() - u.mean();
        double sum = 0;
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                sum += centred[i] * centred[j] * ((a[i] == a[j]) + (b[i] == b[j]) - (a[i] == a[j] && b[i] == b[j]));
        return sum / n / n * (n - 1) / (n - slopes - 1) * smallest / (smallest - 1);
    };
    // Twelve rows: x = 72 + t, y = 5 + 2t + A, V(_cons,_cons) = 11/20.
    MatrixXd x(12, 1);
    VectorXd y(12);
    VectorXi a(12), b(12);
    for (int i = 0; i < 12; ++i) {
        a[i] = i / 6; b[i] = (i / 3) % 2; x(i, 0) = 72 + i % 3 - 1;
        y[i] = 5 + 2 * (i % 3 - 1) + 2 * a[i] - 1;
    }
    for (const Groups& effects : {Groups{}, Groups{VectorXi::Ones(12)}})
        near(Fit{SE::Cluster, {a, b}, -1, nullptr, false, effects}.run(y, x).covariance(1, 1), 0.55,
             std::to_string(effects.size()) + " effects, twelve rows");
    int fits = 0, refused = 0;
    for (int sample = 0; sample < 600; ++sample) {
        const int ga = 2 + draw(3), gb = 2 + draw(3), half = 1 + draw(3), n = ga * gb * 2 * half;
        VectorXd shocks_a(ga), shocks_b(gb), t(half), u(n);
        for (int i = 0; i < ga; ++i) shocks_a[i] = (draw(4096) - 2048) / 1024.0;
        for (int i = 0; i < gb; ++i) shocks_b[i] = (draw(4096) - 2048) / 1024.0;
        for (int i = 0; i < half; ++i) t[i] = (1 + draw(2048)) / 1024.0;
        const double mean = 1 + draw(1 << 20) / 1024.0;
        x.resize(n, 1); y.resize(n); a.resize(n); b.resize(n);
        for (int i = 0; i < n; ++i) {
            const int cell = i / (2 * half), k = i % (2 * half);
            const double value = k < half ? t[k] : -t[k - half];
            a[i] = cell / gb; b[i] = cell % gb;
            u[i] = shocks_a[a[i]] + shocks_b[b[i]];
            x(i, 0) = mean + value;
            y[i] = 5 + 2 * value + u[i];
        }
        const double exact = variance(u, a, b, std::min(ga, gb), 1);
        if (!(exact > 1e-3)) continue;
        for (const Groups& effects : {Groups{}, Groups{VectorXi::Ones(n)}}) {
            const Fit options{SE::Cluster, {a, b}, -1, nullptr, false, effects};
            Results r;
            // With a constant effect, some of these are still refused: the scores cancel below the range check.
            if (effects.empty()) r = options.run(y, x);
            else try { r = options.run(y, x); } catch (const std::runtime_error&) { ++refused; continue; }
            // Where the matrix without effects comes out semidefinite it keeps what the inverse in the original
            // coordinates gives, which with these means has lost some digits.
            near(r.covariance(1, 1), exact, std::to_string(effects.size()) + " effects, sample " + std::to_string(sample),
                 effects.empty() ? 1e-4 : 1e-9);
            ++fits;
        }
    }
    check(fits > 900 && refused < 60, "null slope: " + std::to_string(fits) + " fits, " + std::to_string(refused) + " refused");
}

// A column that is omitted, between two that are kept, leaves the others and the constant as they are
// without it. Its row of zeros used to leave the correction a nearly zero eigenvalue to divide by, in
// one data set in fifty; hence the number of data sets.
void beside_an_omitted_column() {
    const int n = 120;
    std::uint64_t state = 615;
    auto draw = [&] {   // the sum of four uniforms, on a grid of 2^-10
        double sum = 0;
        for (int k = 0; k < 4; ++k) {
            state = state * 6364136223846793005ULL + 1442695040888963407ULL;
            sum += static_cast<double>(static_cast<std::int64_t>(state >> 54) - 512) / 512.0;
        }
        return sum;
    };
    auto group = [&](int levels) {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<int>((state >> 33) % static_cast<std::uint64_t>(levels));
    };
    int corrected = 0;
    for (int sample = 0; sample < 300; ++sample) {
        MatrixXd X(n, 4), kept(n, 3);
        VectorXd y(n), w(n);
        VectorXi a(n), b(n), id(n);
        for (int i = 0; i < n; ++i) {
            a[i] = group(6); b[i] = group(8); id[i] = i % 12;
            const double x1 = draw() + 0.25 * a[i], x2 = draw() - 0.25 * b[i] + 50, x3 = draw() + 500;
            X.row(i) << x1, 2 * x1, x2, x3;
            kept.row(i) << x1, x2, x3;
            w[i] = 1 + group(8) / 8.0;
            y[i] = x1 - 0.5 * x2 + 0.25 * x3 + 0.5 * draw() + 0.125 * a[i];
        }
        for (const bool effects : {true, false}) {
            for (const VectorXd* weights : {static_cast<const VectorXd*>(nullptr), static_cast<const VectorXd*>(&w)}) {
                const Fit options{SE::Cluster, {a, b}, -1, weights, false, effects ? Groups{id} : Groups{}};
                const Results without = options.run(y, kept);
                if (!without.vcv_psd_fixed) continue;
                ++corrected;
                const Results with = options.run(y, X);
                check(with.omitted_reason.at(1) != 0 && with.vcv_psd_fixed, "omitted column");
                const std::vector<int> columns{0, 2, 3, 4};
                const MatrixXd V = with.covariance(columns, columns);
                check(farthest(V, without.covariance) <= 1e-9, "the omitted column moved the covariance");
                semidefinite(V, "beside an omitted column");
            }
        }
    }
    check(corrected > 600, "too few corrected fits: " + std::to_string(corrected));
}

// With the groups of one way nested in those of the other, the covariance of the two ways is that of the
// wider one alone. Two groups and four slopes make the slope block singular: its zeros come out of the
// decomposition as rounding of either sign, and dividing by a positive one could give the constant any
// variance, in one data set in a hundred.
void nested_clusters() {
    const int n = 60;
    std::uint64_t state = 1453;
    auto draw = [&] {   // the sum of four uniforms, on a grid of 2^-10
        double sum = 0;
        for (int k = 0; k < 4; ++k) {
            state = state * 6364136223846793005ULL + 1442695040888963407ULL;
            sum += static_cast<double>(static_cast<std::int64_t>(state >> 54) - 512) / 512.0;
        }
        return sum;
    };
    for (int sample = 0; sample < 600; ++sample) {
        MatrixXd X(n, 4);
        VectorXd y(n);
        VectorXi a(n), b(n), id(n);
        for (int i = 0; i < n; ++i) {
            a[i] = draw() > 0;
            b[i] = 2 * a[i] + (draw() > 0);
            id[i] = i % 6;
            for (int k = 0; k < 4; ++k) X(i, k) = (sample % 2 ? 100000 : 0) + draw();
            y[i] = X(i, 0) - X(i, 1) + X(i, 2) + draw();
        }
        for (const Groups& effects : {Groups{}, Groups{VectorXi::Ones(n)}, Groups{id}}) {
            const Results wider = Fit{SE::Cluster, {a}, -1, nullptr, false, effects}.run(y, X);
            const Results both = Fit{SE::Cluster, {a, b}, -1, nullptr, false, effects}.run(y, X);
            check(farthest(both.covariance, wider.covariance) <= 1e-4,
                  "sample " + std::to_string(sample) + ", " + std::to_string(effects.size()) + " effects: se(_cons) " +
                      std::to_string(both.std_errors[4]) + " instead of " + std::to_string(wider.std_errors[4]));
        }
    }
}

// ssc_t_df with importance weights and the classical variance: only the inference moves.
void importance_weights() {
    VectorXi id(600);
    VectorXd y(600), w = VectorXd::Ones(600);
    MatrixXd X(600, 1);
    for (int i = 0; i < 600; ++i) {
        const int k = (i / 40) % 3;
        id[i] = 1 + i % 40;
        X(i, 0) = k == 0 ? 1 : k == 1 ? -1 : 0;
        y[i] = id[i] + X(i, 0) / 8 + (k == 2 ? -2 : 1);
    }
    auto fit = [&](double t_df) { return Fit{SE::Homoskedastic, {}, -1, &w, false, {id}, t_df, true}.run(y, X); };
    const Results own = fit(-1), asked = fit(12);
    check(own.df_resid == 559 && asked.df_resid == 12 && asked.df_resid_unadj == 559, "iweights: degrees of freedom");
    near(asked.rss, 1200, "iweights: rss");
    near(asked.covariance(0, 0), 3.0 / 559, "iweights: variance");
    check(own.covariance.size() == 4 && asked.covariance.size() == 4 &&
          std::memcmp(own.covariance.data(), asked.covariance.data(), 4 * sizeof(double)) == 0, "iweights: same covariance");
    // The two-sided probability and the 95% interval of (1/8) / sqrt(3/559) with 12 degrees of freedom.
    near(asked.pvalues[0], 0.11367469602803672, "iweights: p-value");
    near(asked.conf_int(0, 0), -0.03461534733804688, "iweights: lower limit");
    near(asked.conf_int(0, 1), 0.2846153473380469, "iweights: upper limit");
    w.setConstant(2.0);
    w[0] = 2.5;
    const Results whole = fit(-1), fractional = fit(12);
    check(whole.df_resid == 1159 && fractional.df_resid == 12 && fractional.df_resid_unadj == 1159.5,
          "iweights: a sum that is not an integer");
}

}  // namespace

int main() {
    int failures = 0;
    auto section = [&](const char* name, auto&& body) {
        try {
            body();
            std::cout << "PASS " << name << '\n';
        } catch (const std::exception& error) {
            ++failures;
            std::cout << "FAIL " << name << ": " << error.what() << '\n';
        }
    };
    section("large mean", [] { for (const int m : {0, 10, 20, 24, 25, 26, 27, 30, 40, 50}) large_mean(m); });
    section("four rows", four_rows);
    section("omissions", omissions);
    section("literal constants", literal_constants);
    section("inexact means", inexact_means);
    section("explicit constant", explicit_constant);
    section("beside an omitted column", beside_an_omitted_column);
    section("nested clusters", nested_clusters);
    section("null slope", null_slope);
    section("importance weights", importance_weights);
    return failures;
}
