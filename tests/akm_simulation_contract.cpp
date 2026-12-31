#include "hdfe/akm_kss.hpp"
#include "hdfe/ieee_bits.hpp"
#include "../stata/src/xhdfe_akm_id.hpp"

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace {
using hdfe::akm::AkmOptions;
using hdfe::detail::ieee_finite;
using hdfe::detail::ieee_isnan;

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

template <class Call>
void expect_rejection(const char* parameter, Call call) {
    try {
        call();
    } catch (const std::runtime_error& error) {
        if (std::string(error.what()).find(parameter) != std::string::npos) return;
        throw;
    }
    throw std::runtime_error(std::string("accepted invalid ") + parameter);
}

struct Panel {
    Eigen::VectorXd y;
    Eigen::MatrixXd z;
    Eigen::VectorXi worker, firm;
    AkmOptions options;

    Panel() : y(120), z(120, 1), worker(120), firm(120) {
        options.num_threads = 2;
        for (int i = 0; i < 120; ++i) {
            const double x = i + 1;
            worker[i] = 1 + i / 4;
            firm[i] = 1 + i % 4;
            z(i, 0) = x / 20 + std::sin(x);
            y[i] = x + 2 * z(i, 0) + std::cos(2 * x);
        }
    }

    hdfe::akm::AkmKssResult fit() const {
        return hdfe::akm::akm_kss_decompose(y, worker, firm, nullptr, options);
    }
};

void se_count(Panel& data) {
    auto& o = data.options;
    o.compute_se = true;
    o.eig_trace_nsim = 0;
    for (int n : {1, 0, -1}) {
        o.se_nsim = n;
        expect_rejection("se_nsim", [&] { data.fit(); });
    }
    o.se_nsim = 2;
    o.seed = 3;
    const auto fit = data.fit();
    check(fit.converged && ieee_finite(fit.se_var_psi) && fit.se_var_psi > 0,
          "two simulations with inactive trace");

    o.compute_se = false;
    o.se_nsim = 0;
    const auto point = data.fit();
    check(point.converged && point.kss.var_psi == fit.kss.var_psi,
          "inactive simulation count changed the point estimate");
}

void trace_count(Panel& data) {
    auto& o = data.options;
    o.compute_se = true;
    o.eigen_diagnostics = true;
    o.se_nsim = 20;
    for (int n : {0, -1}) {
        o.eig_trace_nsim = n;
        expect_rejection("eig_trace_nsim", [&] { data.fit(); });
    }
    o.eig_trace_nsim = 1;
    const auto fit = data.fit();
    check(fit.converged && ieee_finite(fit.eig_share1[0]) &&
          std::abs(fit.eig_share1[0] - 0.75) < 1e-10, "one trace draw");

    // The C++ API only runs legacy eigen diagnostics with compute_se.
    o.compute_se = false;
    o.se_nsim = 0;
    o.eig_trace_nsim = 0;
    const auto point = data.fit();
    check(point.converged && point.kss.var_psi == fit.kss.var_psi,
          "inactive legacy diagnostics");
    o.sigma_centering = hdfe::akm::SigmaCentering::PersonYear;
    const auto projection = data.fit();
    check(projection.converged && projection.projection_inference &&
          ieee_finite(projection.se_var_psi), "person-year projection without simulations");
}

void se_nonfinite(Panel& data) {
    auto& o = data.options;
    o.compute_se = true;
    o.se_nsim = 200;
    data.y *= 1e80;
    const auto overflow = data.fit();
    check(ieee_isnan(overflow.se_var_psi) &&
          overflow.notes.find("var(psi) was non-finite") != std::string::npos,
          "non-finite simulated variance must give a missing SE and a note");

    // Pure worker-by-firm interaction on a balanced panel. For these two
    // draws the simulated variance exceeds 4*SUM by approximately 0.474.
    o.se_nsim = 2;
    o.seed = 3;
    for (int i = 0; i < 120; ++i) {
        data.y[i] = (data.worker[i] + data.firm[i]) % 2 ? -1 : 1;
    }
    const auto negative = data.fit();
    check(negative.se_var_psi == 0 &&
          negative.notes.find("var(psi) was negative") != std::string::npos,
          "finite negative variance must still be truncated with a warning");
    data.y.setZero();
    const auto zero = data.fit();
    check(zero.se_var_psi == 0 && zero.notes.find("var(psi) was") == std::string::npos,
          "exact zero variance");
}

void ids(Panel& data, bool graph_only) {
    const double limit = std::numeric_limits<int>::max();
    const double inf = std::numeric_limits<double>::infinity();
    const auto fit = [&](double worker, double firm) {
        data.worker[0] = xhdfe_akm::checked_id(worker, "worker");
        data.firm[0] = xhdfe_akm::checked_id(firm, "firm");
        if (graph_only) {
            hdfe::akm::LeaveOutSetOptions options;
            options.num_threads = 2;
            return hdfe::akm::leave_out_connected_set(data.worker, data.firm, nullptr, options);
        }
        return data.fit().sample;
    };
    const auto valid = fit(1, 1);
    check(valid.n_workers == 30 && valid.n_firms == 4 && valid.n_obs == 120,
          "exact integer identifiers");
    check(xhdfe_akm::checked_id(0, "worker") == 0 &&
          xhdfe_akm::checked_id(limit, "firm") == std::numeric_limits<int>::max(),
          "identifier endpoints");
    for (double bad : {1 + 1e-7, std::nextafter(1., 2.), 1.5, -1., limit + 1,
                       std::numeric_limits<double>::denorm_min(), inf, -inf,
                       std::numeric_limits<double>::quiet_NaN()}) {
        expect_rejection("worker", [&] { fit(bad, 1); });
        expect_rejection("firm", [&] { fit(1, bad); });
    }
}

void gelbach_missing(const Panel& data) {
    hdfe::gelbach::GelbachOptions options;
    options.num_threads = 2;
    const auto result = hdfe::gelbach::decompose(
        data.y, data.z, Eigen::MatrixXd(120, 0), {}, {data.worker, data.firm},
        1, nullptr, options);
    check(result.converged && !result.intercept_inference_available &&
          ieee_isnan(result.delta(1, 0)) && ieee_isnan(result.cov(1, 1)) &&
          ieee_isnan(result.total[1]) && ieee_isnan(result.total_cov(1, 1)),
          "common-FE intercept must remain unavailable");
    check(ieee_finite(result.total_cov(0, 0)) && result.total_cov(0, 0) > 0,
          "slope inference with common FEs");
}
}  // namespace

int main(int argc, char** argv) {
    try {
        check(argc == 2, "expected one case name");
        const std::string name = argv[1];
        Panel data;
        if (name == "se_count") se_count(data);
        else if (name == "trace_count") trace_count(data);
        else if (name == "se_nonfinite") se_nonfinite(data);
        else if (name == "akm_id" || name == "graph_id") ids(data, name == "graph_id");
        else if (name == "gelbach_missing") gelbach_missing(data);
        else throw std::runtime_error("unknown case " + name);
        std::cout << "AKM_SIMULATION_CONTRACT PASS " << name << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "AKM_SIMULATION_CONTRACT FAIL " << error.what() << '\n';
        return 1;
    }
}
