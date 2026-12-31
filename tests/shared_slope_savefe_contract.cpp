#include "hdfe/hdfe_regressor_v11.hpp"
#include "hdfe/ieee_bits.hpp"
#include "../src/n1_checks.hpp"
#include <Eigen/QR>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>

static void near(double x, double expected) {
    if (!hdfe::detail::ieee_finite(x) || std::abs(x-expected) >= 1e-10)
        throw std::runtime_error("shared slope reference");
}

static void trial(int n, int M, bool reverse, int mode, bool save) {
    const bool weighted=mode!=0;
    Eigen::VectorXd y(n), w(n), z(n), q(n), u(n), bz(n), bq(n), a(n);
    Eigen::VectorXi g(n);
    Eigen::MatrixXd X(n,1);
    const bool five = n == 5;
    const bool mixed = n == 12;
    const double b = five && weighted ? 509./317 : 2.;
    const double c = !weighted ? 5. : five ? 3437./951 : mixed ? 14./3 : 23./5;
    const double rss = mode==0 ? (five ? 20. : mixed ? 16. : 8.)
                     : mode==1 ? (five ? 8000./317 : mixed ? 292./25 : 768./125)
                               : (five ? 24000./317 : mixed ? 584./25 : 384./25);
    for (int i=0; i<n; ++i) {
        const int j=i%4;
        const int t=five && i==4 ? 0 : 1-2*(j%2);
        q[i]=five && i==4 ? 0 : 1-2*(j/2);
        const double s=t*q[i];
        const int group = five ? 1 : 1+i/4;
        const int d = group % 2 ? -1 : 1;
        const bool deficient = mixed && group == 3;
        g[i] = group;
        z[i] = deficient ? 2*q[i] : M+t;
        X(i,0)=t+s;
        w[i]=five ? i+1 : deficient ? 1 : j+1;
        if (five) {
            y[i]=5+2*X(i,0)+3*t+q[i]+(i==4 ? -4 : 1);
            u[i]=weighted ? (i==4 ? -960. : 1200./w[i])/317 : (i==4 ? -4 : 1);
            bz[i]=weighted ? 901./317 : 3;
            bq[i]=weighted ? 42./317 : 1;
            a[i]=(weighted ? 1277./317 : 5.)-c-M*bz[i];
        } else if (!deficient) {
            y[i]=5+2*X(i,0)+d*(1+3*t+s)+q[i];
            u[i]=weighted ? 48*d*s/(25*w[i]) : d*s;
            bz[i]=weighted ? 64.*d/25 : 3*d;
            bq[i]=weighted ? 1-7.*d/25 : 1;
            a[i]=5+(weighted ? 4.*d/5 : d)-c-M*bz[i];
        } else {
            y[i]=5+2*X(i,0)+3*q[i]+t-s;
            u[i]=t-s; a[i]=5-c;
            bz[i]=reverse ? 1.5 : 0;
            bq[i]=reverse ? 0 : 3;
        }
    }
    // Ten full groups, starting with 11. The dense CPU index has no rows
    // at 10 and the first-appearance index numbers group 11 first.
    if (n == 40) {
        g.array() -= 1;
        g.head(4).setConstant(11);
    }
    std::vector<Eigen::VectorXi> fes{g,g};
    std::vector<hdfe::detail::HeterogeneousSlopeTerm> terms(2);
    terms[0].fe_index=0; terms[0].include_intercept=true;
    terms[1].fe_index=1; terms[1].shares_intercept=true;
    terms[1].intercept_fe_index=0;
    terms[0].values=reverse ? z : q;
    terms[1].values=reverse ? q : z;
    const auto* wp=weighted ? &w : nullptr;
    hdfe::HdfeOptions o;
    o.num_threads=1;
    if (n == 40) {
        o.num_threads = 2;
        o.sweep_order_override = {1, 0};
        o.symmetric_sweep = true;
    }
    o.weights_are_frequencies=mode==2;
    o.retain_fixed_effects=save;
    o.fe_tolerance=1e-6;
    hdfe::v11::HdfeRegressorV11 model(o);
    model.fit(y,X,fes,wp,nullptr,nullptr,{},&terms);
    const auto& r=model.results();
    if (!r.converged || !r.precision_certified || r.nobs!=n ||
        r.omitted_reason.at(0)!=0 || r.residuals.size()!=n)
        throw std::runtime_error("fit");
    near(r.coefficients[0],b);
    near(r.coefficients[1],c);
    near(r.rss,n == 40 ? 5*rss : rss);
    for (int i=0;i<n;++i) near(r.residuals[i],u[i]);
    if (!save) return;
    const auto& f=r.fe_save_effects;
    if (!r.fe_recovery_converged || f.size()!=3 || r.fe_effects.size()!=2)
        throw std::runtime_error("recovery");
    if (five && weighted) {
        // Weighted projection of x on [1,t,q] is (-8/65, 187/325, -81/325).
        // With z=M+t, condition the recovery reference on the published b and c.
        const double raw_error = (f[0]-a).cwiseAbs().maxCoeff();
        a.array() += (8./65 + M*187./325)*(r.coefficients[0]-b) - (r.coefficients[1]-c);
        const double conditional_error = (f[0]-a).cwiseAbs().maxCoeff();
        std::cout << "SHARED_SAVEFE_ALPHA M=" << M << " order=" << (reverse ? "zq" : "qz")
                  << " weight=" << (mode == 1 ? "aw" : "fw") << std::setprecision(17)
                  << " raw=" << raw_error << " conditional=" << conditional_error << '\n';
        const double exact_alpha = 1277./317 - c - M*901./317;
        if (!hdfe::detail::ieee_finite(raw_error) ||
            raw_error > 1e-8*std::max(1.,std::abs(exact_alpha)))
            throw std::runtime_error("shared slope raw intercept");
    }
    for (int i=0;i<n;++i) {
        const double sq=f[reverse ? 2 : 1][i], sz=f[reverse ? 1 : 2][i];
        near(sq,bq[i]); near(sz,bz[i]); near(f[0][i],a[i]);
        const double d=f[0][i]+sq*q[i]+sz*z[i];
        near(y[i]-r.coefficients[0]*X(i,0)-r.coefficients[1]-d,u[i]);
        near(r.fe_effects[0][i]+r.fe_effects[1][i],d);
    }
}

// C2. The two spellings of g#c.(a b) have the same representation in
// the core. The Stata test additionally checks their distinct column names.
using Slope = hdfe::detail::HeterogeneousSlopeTerm;

static void c2_pair(const Eigen::VectorXd& y, const Eigen::MatrixXd& x,
                    const std::vector<Eigen::VectorXi>& fes, const std::vector<Slope>& slopes,
                    bool constant, const Eigen::VectorXd& oracle, bool tight) {
    hdfe::HdfeOptions o;
    o.num_threads = 2;
    o.fit_intercept = constant;
    if (tight) o.tol = o.fe_tolerance = 1e-12;
    Eigen::VectorXd plain;
    for (bool save : {false, true}) {
        o.retain_fixed_effects = save;
        hdfe::v11::HdfeRegressorV11 model(o);
        model.fit(y, x, fes, nullptr, nullptr, nullptr, {}, slopes.empty() ? nullptr : &slopes);
        const auto& r = model.results();
        if (!r.converged || !r.precision_certified || r.nobs != y.size() ||
            r.omitted_reason.at(0) != 0 || r.coefficients.size() != 1 + constant ||
            r.residuals.size() != y.size() || !hdfe::detail::ieee_all_finite(r.residuals) ||
            !hdfe::detail::ieee_all_finite(r.coefficients))
            throw std::runtime_error("fit");
        if (!save) {
            plain = r.residuals;
            continue;
        }
        if (!r.fe_recovery_converged || r.fe_effects.size() != fes.size())
            throw std::runtime_error("recovery");

        // Reconstruct from the exported coefficients, including the zero
        // slots of excluded slopes. Plain FE models export contributions.
        const auto& saved = slopes.empty() ? r.fe_effects : r.fe_save_effects;
        for (const auto& column : saved)
            if (column.size() != y.size() || !hdfe::detail::ieee_all_finite(column))
                throw std::runtime_error("saved column");
        Eigen::VectorXd total = Eigen::VectorXd::Zero(y.size());
        std::size_t slot = 0;
        for (std::size_t d = 0; d < fes.size(); ++d) {
            const auto term = std::find_if(slopes.begin(), slopes.end(),
                [d](const Slope& s) { return s.fe_index == static_cast<int>(d); });
            if (term == slopes.end() || term->include_intercept) total += saved.at(slot++);
            if (term != slopes.end()) total.array() += saved.at(slot++).array() * term->values.array();
        }
        if (slot != saved.size()) throw std::runtime_error("extra saved column");
        Eigen::VectorXd partial = y - x * r.coefficients[0];
        if (constant) partial.array() -= r.coefficients[1];
        const Eigen::VectorXd defect = partial - total - r.residuals;
        const double worst = defect.cwiseAbs().maxCoeff();
        const double relative = defect.norm() / std::hypot(partial.norm(), r.residuals.norm());
        std::cout << "SHARED_C2_ERROR residual=" << std::setprecision(17) << worst
                  << " relative=" << relative << std::endl;
        // Compare savefe with the plain fit in this build. For ordinary FEs
        // the two paths can round differently. The before/after comparison
        // of each path separately belongs to the two-build audit.
        const bool same_bits = std::memcmp(plain.data(), r.residuals.data(), y.size()*sizeof(double)) == 0;
        if (slopes.empty()) {
            std::cout << "SHARED_C2_PLAIN_FE savefe_vs_plain_same_bits=" << same_bits
                      << " max_abs=" << (r.residuals - plain).cwiseAbs().maxCoeff() << std::endl;
        } else if (!same_bits) {
            throw std::runtime_error("residual bits");
        }
        if (oracle.size() && (r.residuals - oracle).cwiseAbs().maxCoeff() >= 1e-8)
            throw std::runtime_error("explicit OLS");
        if (!hdfe::detail::ieee_finite(relative) || (tight ? worst >= 1e-9 : relative > 1e-6))
            throw std::runtime_error("reconstruction");
    }
}

static int c2_cases() {
    int failures = 0;
    for (int M : {0, 2020, 40}) {
        const bool crossed = M == 40;
        for (int design = 1; design <= (crossed ? 6 : 9); ++design) {
            const bool simple = crossed && design <= 2;
            const bool constant = crossed || design <= 6 || design == 9;
            const bool three = !crossed && (design == 4 || design == 6);
            const int n = simple ? 6000 : (crossed ? 256 : (design == 3 ? 52 : 60));
            Eigen::VectorXd y(n), a(n), b(n), c(n);
            Eigen::MatrixXd x(n, 1);
            Eigen::VectorXi g(n), id(n), f(n), h(n);
            const int seed = crossed ? 2612 : (design <= 6 ? 1000*design+1 : 7001);
            std::mt19937 rng(seed);
            // The two plain e26 controls use the full dimensions. Shuffle
            // independently to cross id and f while keeping each level repeated.
            if (simple) {
                for (int i = 0; i < n; ++i) {
                    id[i] = 1 + i%600;
                    f[i] = 1 + i%40;
                    g[i] = 1 + (i+1)%12;
                    h[i] = 1 + (i+1)/5%7;
                }
                std::shuffle(id.data(), id.data()+n, rng);
                std::shuffle(f.data(), f.data()+n, rng);
            }
            // Fixed integer draws avoid library-dependent normal generators.
            auto draw = [&]() { return (static_cast<int>(rng() % 2001) - 1000) / 512.; };
            for (int i = 0; i < n; ++i) {
                if (!simple) {
                    id[i] = 1 + i%4;
                    f[i] = 1 + i/4%4;
                    g[i] = crossed ? 1 + i/16%4 : 1 + i%6;
                    h[i] = 1 + i/64;
                }
                a[i] = M + draw();
                b[i] = M + draw();
                c[i] = M + draw();
                x(i,0) = draw();
                if (crossed) {
                    if (!simple) {
                        a[i] = M + 4*(a[i]-M);
                        b[i] = M + 4*(b[i]-M);
                    }
                    x(i,0) += 0.01*id[i];
                    y[i] = 1 + x(i,0) + 0.002*id[i] + 0.05*f[i] + 0.1*h[i]
                         + 0.01*g[i]*(a[i]-M) - 0.02*g[i]*(b[i]-M) + draw();
                } else if (design <= 6) {
                    if (design == 1 && g[i] == 1) a[i] = M;
                    if (design == 2 && g[i] == 2) b[i] = M+1;
                    if (design == 4 && g[i] == 3) c[i] = M-2;
                    y[i] = 1 + x(i,0) + 0.3*g[i] + 0.01*g[i]*(a[i]-M)
                         - 0.02*g[i]*(b[i]-M) + draw();
                } else {
                    y[i] = 1 + x(i,0) + (0.3 + 0.01*g[i])*a[i] - (0.2 + 0.02*g[i])*b[i] + draw();
                }
            }
            std::vector<Eigen::VectorXi> fes;
            std::vector<Slope> slopes;
            if (simple) {
                fes = {id, f};
                if (design == 2) fes.push_back(h);
            } else {
                if (crossed && design == 5) fes.push_back(id);
                if (crossed && design == 6) fes.push_back(h);
                const int owner = static_cast<int>(fes.size());
                const int count = three ? 3 : (crossed && design >= 5 ? 1 : 2);
                for (int j = 0; j < count; ++j) {
                    fes.push_back(g);
                    Slope term;
                    term.fe_index = owner + j;
                    term.values = j == 0 ? a : (j == 1 ? b : c);
                    term.include_intercept = j == 0 && constant && !(crossed && design == 5);
                    term.shares_intercept = j > 0 && constant && design != 9;
                    if (term.shares_intercept) term.intercept_fe_index = owner;
                    slopes.push_back(term);
                }
                if (crossed && design == 4) fes.push_back(h);
            }

            Eigen::VectorXd oracle;
            if (!crossed) {
                // Explicit level indicators and interactions. With no
                // intercept use (a, b-a), which retains the original span.
                const int width = constant + (three ? 3 : 2);
                Eigen::MatrixXd full = Eigen::MatrixXd::Zero(n, 1 + 6*width);
                full.col(0) = x;
                for (int i = 0; i < n; ++i) {
                    int col = 1 + (g[i]-1)*width;
                    if (constant) full(i, col++) = 1;
                    full(i, col++) = constant ? a[i]-M : a[i];
                    full(i, col++) = constant ? b[i]-M : b[i]-a[i];
                    if (three) full(i, col) = c[i]-M;
                }
                const Eigen::VectorXd beta = full.colPivHouseholderQr().solve(y);
                oracle = y - full*beta;
            }
            for (bool tight : {false, true}) {
                std::cout << "SHARED_C2_START " << (crossed ? "e26" : (design <= 6 ? "e25" : "e27"))
                          << " case=" << design << " M=" << M << (tight ? " tight" : " default") << std::endl;
                try {
                    c2_pair(y, x, fes, slopes, constant, oracle, tight);
                } catch (const std::exception& e) {
                    std::cerr << "SHARED_C2_FAIL " << e.what() << std::endl;
                    ++failures;
                }
            }
        }
    }
    return failures;
}

// D02. Exercise the verifier directly, without changing the estimator or
// depending on the rounding order of a particular absorption backend.
static void reconstruction_controls() {
    using hdfe::detail::N1ReconstructionEvidence;
    using hdfe::detail::N1SlopeRoundoff;
    auto reject = [](const N1ReconstructionEvidence& evidence, double tolerance) {
        try {
            evidence.require(tolerance);
        } catch (const hdfe::detail::N1Failure&) {
            return;
        }
        throw std::runtime_error("N1 accepted invalid reconstruction evidence");
    };

    // Two products and their sum. The two effects cancel, but the
    // arithmetic allowance uses the sum of their absolute magnitudes.
    N1SlopeRoundoff terms;
    terms.add_slope(1., 100000.);
    terms.add_slope(-1., 100000.);
    const long double u = std::numeric_limits<double>::epsilon()/2.L;
    const long double expected = (3*u/(1-3*u))*200000;
    if (terms.magnitude != 200000 || terms.allowance() != expected)
        throw std::runtime_error("N1 slope roundoff");
    N1ReconstructionEvidence with_terms, plain;
    with_terms.add(1., 0., 1.+1e-11, 1., 1., 10, &terms);
    plain.add(1., 0., 1.+1e-11, 1., 1., 10);
    if (with_terms.scale_sq != plain.scale_sq || with_terms.scale_sq != 2 ||
        with_terms.error_sq != 0 || plain.error_sq <= 0)
        throw std::runtime_error("N1 reconstruction scale");
    with_terms.require(1e-12);
    reject(plain, 1e-12);
    plain.require(1e-6);

    // Check both residual channels independently, with and without an
    // intercept. The second row has a different weight and the true error.
    for (bool intercept : {false, true}) {
        auto row = terms;
        if (intercept) {
            row.add_intercept(-3.);
            if (row.allowance() != (4*u/(1-4*u))*200003)
                throw std::runtime_error("N1 intercept roundoff");
        }
        const double effect = intercept ? -3. : 0.;
        for (double error : {0.13, 2.4}) for (bool published : {false, true}) {
            N1ReconstructionEvidence wrong;
            wrong.add(effect+1., effect, 1., 1., 1., 10, &row);
            wrong.add(effect+1., effect, published ? 1.+error : 1.,
                      published ? 1. : 1.+error, 3., 10, &row);
            reject(wrong, 1e-6);
            reject(wrong, 1e-12);
        }
    }

    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    auto reject_row = [&](const N1SlopeRoundoff& row, double weight) {
        N1ReconstructionEvidence invalid;
        invalid.add(1., 0., 1., 1., weight, 10, &row);
        reject(invalid, 1e-6);
        reject(invalid, 1e-12);
    };
    N1SlopeRoundoff bad_intercept, bad_beta, bad_value;
    bad_intercept.add_intercept(inf);
    bad_beta.add_slope(nan, 1.);
    bad_value.add_slope(1., inf);
    reject_row(bad_intercept, 1.);
    reject_row(bad_beta, 1.);
    reject_row(bad_value, 1.);
    for (double weight : {nan, inf, -1.}) reject_row(terms, weight);
    std::cout << "SHARED_C2_N1_CONTROLS_OK" << std::endl;
}

int main() {
    for (int n : {5,8,12}) for (int M : {40,2020})
        for (bool rev : {false,true}) for (int w : {0,1,2})
            for (bool save : {false,true}) trial(n,M,rev,w,save);
    trial(8,16384,true,0,true);
    for (bool rev : {false,true}) {
        trial(40,2020,rev,0,true);
        trial(40,2020,rev,1,true);
    }
    reconstruction_controls();
    return c2_cases() != 0;
}
