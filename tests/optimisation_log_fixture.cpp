// Package G (G2, G3, 15dec2026): one fit whose optimisation log belongs to the caller, as the Stata adapter's does
// (src/fit_optimisation_log.hpp), for tests/optimisation_retry_log_contract.py and
// tests/reduced_pcg_joint_adapter_contract.py --log-fixture. Built against the library under test:
//   c++ -std=gnu++17 -O2 -fopenmp -DHDFE_USE_OPENMP -DNDEBUG -I<src> -I<include> -isystem <eigen>
//       tests/optimisation_log_fixture.cpp <libxhdfe.a> -o <fixture>
//   <fixture> <retry|joint> <threads>
// Synthetic designs:
//   retry  Astra's pair of round 15 (L23): a crossed panel of 64 x 64 x 4 (three effects, two regressors), the
//          reduced tier off, the gate opened by the caller's environment (XHDFE_AUTO_MLSMR_DEFAULT_MAX_FES=1,
//          XHDFE_SCHWARZ_NMIN=1, XHDFE_SCHWARZ_MSWITCH=0, XHDFE_GATE_KRYLOV=1): the gate's Jacobi-PCG probe gives
//          the primary projection, and the cold MLSMR retry can replace it;
//   joint  the decline_sparse design of tests/stata/optimisation_diagnostics.do (identifiers spread over more than
//          2n values in three effects, so that the tier's codes take the sparse index) with ten regressors (two
//          groups of columns), the tier on, clustered by worker; the caller's environment discards the joint
//          attempt (XHDFE_TEST_REDUCED_PCG_JOINT), or turns the factor or the tier off.
// Prints one line LOG {json} per row of the log with an attempt or a use, then RESULT {json}: the method, the
// iterations, the marks and FNV-1a digests of b and V, or the error's text.
#include "fit_optimisation_log.hpp"
#include "hdfe/hdfe_regressor_v11.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::string digest(const double* data, std::size_t n) {
    std::uint64_t hash = UINT64_C(1469598103934665603);
    const auto* bytes = reinterpret_cast<const unsigned char*>(data);
    for (std::size_t i = 0; i < n * sizeof(double); ++i) hash = (hash ^ bytes[i]) * UINT64_C(1099511628211);
    char text[17];
    std::snprintf(text, sizeof(text), "%016llx", static_cast<unsigned long long>(hash));
    return text;
}

std::string clean(std::string s) {
    for (char& c : s)
        if (c == '"' || c == '\\' || c == '\n') c = ' ';
    return s.substr(0, 300);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "usage: optimisation_log_fixture retry|joint threads\n";
        return 2;
    }
    const std::string design(argv[1]);
    std::vector<Eigen::VectorXi> fes, clusters;
    Eigen::VectorXd y;
    Eigen::MatrixXd X;
    hdfe::HdfeOptions options;
    options.num_threads = std::atoi(argv[2]);
    options.num_threads_explicit = true;
    // The tier and the retry run only in this mode, with the parity floor the Python and Stata adapters request.
    options.tolerance_mode = hdfe::ToleranceMode::ReghdfeComparable;
    options.ordinary_krylov_parity_floor = true;
    std::mt19937_64 rng(20261215);
    std::normal_distribution<double> noise;
    if (design == "retry") {
        const int n = 64 * 64 * 4;
        Eigen::VectorXi a(n), b(n), c(n);
        y.resize(n);
        X.resize(n, 2);
        for (int i = 0; i < n; ++i) {
            a(i) = i % 64;
            b(i) = (i / 64) % 64;
            c(i) = i / 4096;
            X(i, 0) = noise(rng);
            X(i, 1) = noise(rng) + 0.1 * b(i);
            y(i) = X(i, 0) - 0.5 * X(i, 1) + std::sin(a(i)) + std::cos(b(i)) + c(i) + noise(rng);
        }
        fes = {a, b, c};
        options.reduced_pcg = hdfe::ReducedPcgRequest::Off;
    } else if (design == "joint") {
        const int n = 49152;
        Eigen::VectorXi worker(n), firm(n), year(n);
        std::uniform_real_distribution<double> uniform;
        y.resize(n);
        X.resize(n, 10);
        for (int i = 0; i < n; ++i) {
            worker(i) = 401 * (i / 24) + 11;
            firm(i) = 6007 * static_cast<int>(83 * uniform(rng)) + 5;
            year(i) = 100003 * static_cast<int>(13 * uniform(rng)) + 1;
            y(i) = std::sin(worker(i)) + std::cos(firm(i)) + (year(i) % 13) / 10.0 + noise(rng);
            for (int j = 0; j < 10; ++j) {
                X(i, j) = noise(rng) + (j % 3) * (firm(i) % 7) / 10.0;
                y(i) += (j % 2 ? -0.25 : 0.5) * X(i, j);
            }
        }
        fes = {worker, firm, year};
        clusters = {worker};
        options.se_type = hdfe::StandardErrorType::Cluster;
        // The tier follows the process switch, so that the caller can turn it off (XHDFE_REDUCED_PCG=0).
    } else {
        std::cerr << "unknown design " << design << '\n';
        return 2;
    }
    hdfe::v11::HdfeRegressorV11 model(options);
    hdfe::detail::optimisation::FitLog log;
    std::string failure;
    {
        hdfe::detail::optimisation::Scope scope(&log);
        try {
            model.fit(y, X, fes, nullptr, clusters.empty() ? nullptr : &clusters);
        } catch (const std::exception& error) {
            failure = error.what();
        }
    }
    for (std::size_t i = 0; i < log.rows.size(); ++i) {
        const auto& row = log.rows[i];
        if (row.attempts == 0 && row.used == 0) continue;
        std::ostringstream out;
        out.precision(17);
        out << "LOG {\"name\": \"" << hdfe::detail::optimisation::names[i] << "\", \"attempts\": " << row.attempts
            << ", \"accepted\": " << row.accepted << ", \"rejected\": " << row.rejected << ", \"used\": " << row.used
            << ", \"effective\": ";
        if (row.effective) out << *row.effective;
        else out << "null";
        out << ", \"reason\": " << static_cast<int>(row.reason) << ", \"fallback\": " << static_cast<int>(row.fallback)
            << ", \"detail\": \"" << clean(row.detail) << "\"}";
        std::cout << out.str() << '\n';
    }
    const auto& r = model.results();
    if (!failure.empty()) {
        std::cout << "RESULT {\"error\": \"" << clean(failure) << "\"}" << std::endl;
        return 0;
    }
    std::cout << "RESULT {\"tier_status\": " << model.reduced_pcg_status() << ", \"tier_reason\": \""
              << clean(model.reduced_pcg_reason()) << "\", \"retry_status\": "
              << r.auto_routing_retry_status << ", \"method\": " << static_cast<int>(model.absorption_method_used())
              << ", \"iterations\": "
              << r.num_iterations << ", \"converged\": " << (r.converged ? "true" : "false") << ", \"certified\": "
              << (r.precision_certified ? "true" : "false") << ", \"b\": \""
              << digest(r.coefficients.data(), static_cast<std::size_t>(r.coefficients.size())) << "\", \"V\": \""
              << digest(r.covariance.data(), static_cast<std::size_t>(r.covariance.size())) << "\"}" << std::endl;
    return 0;
}
