// An effect and the slopes on the same identifiers are swept as one projection, however absorb() writes them, and so are more
// than seven slopes. Factorial designs with exact answers: b = 2 and the residual is a contrast of plus and minus one.
#include "hdfe/hdfe_regressor_v11.hpp"
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Slope = hdfe::detail::HeterogeneousSlopeTerm;

void check(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}

// Column j of the two-level factorial on 32 rows, j = 1, ..., 31: orthogonal contrasts of plus and minus one.
double contrast(int row, int j) {
    int sign = 1;
    for (int bit = 0; bit < 5; ++bit)
        if ((j >> bit) & 1 && (row >> bit) & 1) sign = -sign;
    return sign;
}

struct Design {
    Eigen::VectorXd y, u, level;
    Eigen::MatrixXd x, slopes;
    Eigen::VectorXi g, h, cluster;
};

// `levels` levels of 32 rows, then levels of one, two and k rows, whose residuals are zero. The k slopes have mean M.
Design design(int levels, int k, double M, bool small) {
    const int extra = small ? 3 + k : 0, n = 32 * levels + extra;
    Design d{Eigen::VectorXd(n), Eigen::VectorXd(n), Eigen::VectorXd(n), Eigen::MatrixXd(n, 1), Eigen::MatrixXd(n, k),
             Eigen::VectorXi(n), Eigen::VectorXi(n), Eigen::VectorXi(n)};
    for (int i = 0; i < n; ++i) {
        const bool full = i < 32 * levels;
        const int left = i - 32 * levels, r = full ? i % 32 : left;
        const int g = full ? i / 32 : levels + (left < 1 ? 0 : left < 3 ? 1 : 2);
        d.g[i] = g;
        d.h[i] = contrast(r, 28) > 0;  // a second effect, orthogonal to x and to the residual
        d.cluster[i] = i % 7;
        d.x(i, 0) = contrast(r, 30);
        d.u[i] = full ? contrast(r, 31) : 0.0;
        d.level[i] = 5.0 + g % 5;
        d.y[i] = d.level[i] + 2.0 * d.x(i, 0) + d.u[i];
        for (int j = 0; j < k; ++j) {
            const double t = full ? contrast(r, j + 1) : (r + 1) * (j + 1) % 7 - 3;
            d.slopes(i, j) = M + t;
            d.y[i] += (1 + g % 3) * (j % 2 ? -1 : 1) * t;
        }
        if (full) d.y[i] += 0.5 * contrast(r, 28);
        else d.h[i] = 0;
    }
    return d;
}

Slope slope(int dim, const Eigen::VectorXd& values, bool intercept = false, int owner = -1) {
    Slope s;
    s.fe_index = dim;
    s.values = values;
    s.include_intercept = intercept;
    s.shares_intercept = owner >= 0;
    s.intercept_fe_index = owner;
    return s;
}

struct Form {
    std::string name;
    std::vector<Eigen::VectorXi> fes;
    std::vector<Slope> slopes;
    int plain;  // the dimension of the plain effect of g, or -1
};

std::vector<Form> forms(const Design& d) {
    const int k = static_cast<int>(d.slopes.cols());
    std::vector<Form> out;
    auto add = [&](std::string name, std::string order, bool own) {
        Form f{std::move(name), {}, {}, -1};
        for (char c : order) {
            const int dim = static_cast<int>(f.fes.size());
            if (c == 'h') { f.fes.push_back(d.h); continue; }
            if (c == 'g') { f.fes.push_back(d.g); f.plain = dim; continue; }
            for (int j = 0; j < k; ++j) {
                f.fes.push_back(d.g);
                f.slopes.push_back(slope(dim + j, d.slopes.col(j), own && j == 0, own && j > 0 ? dim : -1));
            }
        }
        out.push_back(std::move(f));
    };
    add("g##c.(z) h", "sh", true);
    add("g g#c.(z) h", "gsh", false);
    add("g#c.(z) h g", "shg", false);
    add("h g##c.(z) g", "hsg", true);
    return out;
}

hdfe::HdfeOptions options(int threads, bool save) {
    hdfe::HdfeOptions o;
    o.num_threads = threads;
    o.drop_singletons = false;
    o.retain_fixed_effects = save;
    o.se_type = hdfe::StandardErrorType::Cluster;
    return o;
}

struct Fit {
    hdfe::HdfeResults r;
};

Fit fit(const Design& d, const Form& f, const hdfe::HdfeOptions& o, const Eigen::VectorXd* w) {
    hdfe::v11::HdfeRegressorV11 model(o);
    const std::vector<Eigen::VectorXi> clusters{d.cluster};
    model.fit(d.y, d.x, f.fes, w, &clusters, nullptr, {}, &f.slopes);
    return {model.results()};
}

int fits = 0;

void trial(int levels, int k, double M, bool small, int threads, bool weighted) {
    const Design d = design(levels, k, M, small);
    // Equal weights within each level leave the exact answer as it is.
    Eigen::VectorXd w(d.g.size());
    for (int i = 0; i < w.size(); ++i) w[i] = weighted ? 1 + d.g[i] % 4 : 1;
    const std::string where = " levels=" + std::to_string(levels) + " k=" + std::to_string(k) + " M=" + std::to_string(M) +
                              (small ? " small" : "") + (weighted ? " weighted" : "") + " threads=" + std::to_string(threads);
    const std::vector<Form> all = forms(d);
    std::vector<Fit> plain_fits;
    for (const Form& f : all) {
        for (bool save : {false, true}) {
            const Fit one = fit(d, f, options(threads, save), weighted ? &w : nullptr);
            const auto& r = one.r;
            ++fits;
            check(r.converged && r.precision_certified, f.name + where + ": not certified");
            check(std::abs(r.coefficients[0] - 2.0) < 1e-10, f.name + where + ": b");
            check((r.residuals - d.u).cwiseAbs().maxCoeff() < 1e-8, f.name + where + ": residuals");
            // The effect and its slopes are one projection, beside a second effect orthogonal to them.
            check(r.num_iterations <= 12, f.name + where + ": " + std::to_string(r.num_iterations) + " iterations");
            if (!save) { plain_fits.push_back(one); continue; }
            check(r.residuals == plain_fits.back().r.residuals, f.name + where + ": residuals change with saved effects");
            check(r.fe_recovery_converged && r.fe_effects.size() == f.fes.size(), f.name + where + ": saved effects");
            Eigen::VectorXd total = Eigen::VectorXd::Constant(d.y.size(), r.coefficients[1]) + d.x.col(0) * r.coefficients[0];
            for (const auto& e : r.fe_effects) total += e;
            check((d.y - total - r.residuals).cwiseAbs().maxCoeff() < 2e-5, f.name + where + ": reconstruction");
            // The slopes themselves, in the full levels, and one saved column per intercept and per slope.
            const std::size_t columns = f.fes.size() + (f.name.find("##") != std::string::npos);
            check(r.fe_save_effects.size() == columns, f.name + where + ": saved columns");
            std::size_t slot = 0;
            for (std::size_t dim = 0; dim < f.fes.size(); ++dim) {
                const Slope* s = nullptr;
                int j = 0;
                for (std::size_t t = 0; t < f.slopes.size(); ++t)
                    if (f.slopes[t].fe_index == static_cast<int>(dim)) { s = &f.slopes[t]; j = static_cast<int>(t); }
                if (!s || s->include_intercept) ++slot;
                if (!s) continue;
                for (int i = 0; i < 32 * levels; i += 31)
                    check(std::abs(r.fe_save_effects[slot][i] - (1 + d.g[i] % 3) * (j % 2 ? -1 : 1)) < 1e-5,
                          f.name + where + ": saved slope");
                ++slot;
            }
        }
        // One model, whatever its writing: the same coefficients and covariance. The degrees of freedom count the terms as
        // they are written: an effect of its own beside g##c.(z), and a slope that is constant in its level beside an effect.
        const auto &a = plain_fits.front().r, &b = plain_fits.back().r;
        const double scale = std::sqrt(a.covariance(0, 0));
        check((a.coefficients - b.coefficients).cwiseAbs().maxCoeff() < 1e-8 * std::max(1.0, std::abs(a.coefficients[1])),
              f.name + where + ": coefficients against g##c.(z)");
        if (!small && f.name.find("##") == std::string::npos) {
            check(a.df_a == b.df_a && a.df_resid == b.df_resid, f.name + where + ": degrees of freedom");
            check(std::abs(a.covariance(0, 0) - b.covariance(0, 0)) <= 1e-8 * scale * scale, f.name + where + ": covariance");
        }
    }
}
}  // namespace

int main() try {
    for (double M : {0.0, 40.0, 2010.0}) {
        for (bool weighted : {false, true}) trial(6, 1, M, true, 1, weighted);
        for (int k : {2, 6, 7, 8, 9, 15, 16}) trial(4, k, M, true, 1, k % 2 == 0);
    }
    for (int k : {1, 2, 7, 8, 25}) trial(3, k, 2010.0, false, 1, false);
    // Teams, numbers of levels around the chunks of the reductions, and rows around the start of the acceleration.
    for (int levels : {1, 2, 63, 64, 65, 257}) trial(levels, 2, 2010.0, false, 4, false);
    for (int levels : {6249, 6250, 6251}) trial(levels, 1, 2010.0, false, 4, false);
    {
        const Design d = design(130, 3, 2010.0, true);
        const Form f = forms(d)[1];
        check(fit(d, f, options(1, false), nullptr).r.residuals == fit(d, f, options(4, false), nullptr).r.residuals,
              "the residuals change with the threads");
    }
    // Negative control: term by term, the same fit runs out of iterations, and the refusal says what to write.
#if defined(_WIN32)
    check(_putenv_s("XHDFE_MIXED_FUSE_SLOPES", "0") == 0, "cannot disable fusion");
#else
    check(setenv("XHDFE_MIXED_FUSE_SLOPES", "0", 1) == 0, "cannot disable fusion");
#endif
    {
        const Design d = design(6, 1, 2010.0, false);
        hdfe::HdfeOptions o = options(1, false);
        o.max_iter = 5000;
        std::string message;
        try { fit(d, forms(d)[1], o, nullptr); } catch (const std::exception& e) { message = e.what(); }
        check(message.find("did not converge") != std::string::npos, "the negative control converged: " + message);
        check(message.find("write an effect and its slopes as one term") != std::string::npos, "no advice: " + message);
    }
#if defined(_WIN32)
    check(_putenv_s("XHDFE_MIXED_FUSE_SLOPES", "") == 0, "cannot restore fusion");
#else
    check(unsetenv("XHDFE_MIXED_FUSE_SLOPES") == 0, "cannot restore fusion");
#endif
    std::cout << "JOINT_EFFECT_SLOPE_PASS " << fits << " fits\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "JOINT_EFFECT_SLOPE_FAIL " << e.what() << '\n';
    return 1;
}
