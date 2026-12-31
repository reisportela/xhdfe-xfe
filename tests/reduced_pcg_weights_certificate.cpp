// What the reduced tier asks of a weighted fit before it accepts it (src/reduced_schur_pcg.cpp, 24dec2026): the
// certificate, the moments on the scale of the weights, and the certificate counted by rows
// (AbsorptionResult::weighted_level_rel). The first is scaled by the sum of the squared weights, which one large weight
// dominates. A residual left in any level, the lightest included, has to be refused by one of the three.
//
// Four workers' panels with weights of one, of 2^0 to 2^20 by row, with one level 2^20 times heavier and with one level
// 2^20 times lighter. The residuals are projected to rounding by plain sweeps; then every level of every effect gets a
// constant that puts the count by rows at 3 times the trigger (refused) or at a third of it (accepted).
//
// Compile with the flags of the core and link the core's objects (CMake: libxhdfe.a) and OpenMP:
//   c++ -std=c++17 -O2 -Iinclude -Isrc -I<eigen> tests/reduced_pcg_weights_certificate.cpp <libxhdfe.a> <openmp>

#include "fe_absorption.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace hdfe;
using namespace hdfe::detail;

namespace {

constexpr double kTrigger = 1.0e-11;

struct Reading {
    bool accepted = false;
    double frobenius = 0.0, rows = 0.0;
};

Reading read(const Eigen::VectorXd& y, const std::vector<Eigen::VectorXi>& fes, const Eigen::VectorXd& w,
             const Eigen::VectorXd& left) {
    HdfeOptions options;
    options.num_threads = 2;
    options.tol = 1e-8;
    options.tolerance_mode = ToleranceMode::ReghdfeComparable;
    options.certify_weighted_tier = true;
    AbsorptionResult result;
    result.y_tilde = left;
    result.X_tilde.resize(y.size(), 0);
    result.converged = true;
    certify_absorption_result(y, Eigen::MatrixXd(y.size(), 0), fes, &w, options, {}, result);
    const double rel = std::max(result.abs_residual_rel, result.weighted_level_rel);
    return {result.converged && result.precision_certified && result.weighted_gs_moments_met && rel <= kTrigger,
            result.abs_residual_rel, result.weighted_level_rel};
}

}  // namespace

int main() {
    int checks = 0, failures = 0, unseen = 0;
    const auto check = [&](bool ok, const char* what, int kind, int effect, int level, const Reading& r) {
        ++checks;
        if (ok) return;
        ++failures;
        std::printf("FAIL %s: weights %d, effect %d, level %d: %.2e, by rows %.2e\n", what, kind, effect, level, r.frobenius,
                    r.rows);
    };
    const int n = 600, levels[3] = {120, 24, 5};
    std::mt19937_64 rng(24122026);
    std::normal_distribution<double> normal;
    std::uniform_real_distribution<double> uniform;
    std::vector<Eigen::VectorXi> fes(3, Eigen::VectorXi(n));
    for (int i = 0; i < n; ++i) {
        fes[0][i] = i / 5;
        fes[1][i] = uniform(rng) < 0.4 ? static_cast<int>(rng() % 24) : (i / 5) % 24;
        fes[2][i] = i % 5;
    }
    for (int kind = 0; kind < 4; ++kind) {
        Eigen::VectorXd w(n), y(n), left(n);
        for (int i = 0; i < n; ++i) {
            w[i] = kind == 1 ? std::exp2(20.0 * uniform(rng)) : 1.0;
            if (kind == 2 && fes[1][i] == 7) w[i] = std::ldexp(1.0, 20);
            if (kind == 3 && fes[1][i] == 7) w[i] = std::ldexp(1.0, -20);
            left[i] = normal(rng);
        }
        for (int sweep = 0; sweep < 20000; ++sweep)
            for (int d = 0; d < 3; ++d) {
                std::vector<double> sum(levels[d], 0.0), mass(levels[d], 0.0);
                for (int i = 0; i < n; ++i) sum[fes[d][i]] += w[i] * left[i], mass[fes[d][i]] += w[i];
                for (int i = 0; i < n; ++i) left[i] -= sum[fes[d][i]] / mass[fes[d][i]];
            }
        for (int i = 0; i < n; ++i) y[i] = left[i] + std::sin(fes[0][i]) + 2.0 * std::cos(fes[1][i]) + 0.1 * fes[2][i];
        const Reading clean = read(y, fes, w, left);
        check(clean.accepted && clean.rows <= 1e-14, "the projection", kind, -1, -1, clean);
        const Reading units = read(y, fes, Eigen::VectorXd(w * std::ldexp(1.0, -30)), left);
        check(units.accepted && std::abs(units.rows - clean.rows) <= 1e-15, "other units", kind, -1, -1, units);
        for (int d = 0; d < 3; ++d)
            for (int l = 0; l < levels[d]; ++l) {
                Eigen::VectorXd shifted = left;
                for (int i = 0; i < n; ++i)
                    if (fes[d][i] == l) shifted[i] += 1e-6;
                const double per_unit = read(y, fes, w, shifted).rows / 1e-6;  // linear in the constant
                for (const double times : {3.0, 1.0 / 3.0}) {
                    shifted = left;
                    for (int i = 0; i < n; ++i)
                        if (fes[d][i] == l) shifted[i] += times * kTrigger / per_unit;
                    const Reading r = read(y, fes, w, shifted);
                    check(r.accepted == (times < 1.0), times > 1.0 ? "accepted" : "refused", kind, d, l, r);
                    unseen += times > 1.0 && r.frobenius <= kTrigger;
                }
            }
    }
    check(unseen > 100, "a control: the certificate alone refuses them all", -1, -1, -1, {});
    std::printf("REDUCED_PCG_WEIGHTS_CERTIFICATE %s: %d checks, %d failures; %d of the levels refused only by rows\n",
                failures ? "FAIL" : "PASS", checks, failures, unseen);
    return failures != 0;
}
