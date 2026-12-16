// Package D (D4, 14dec2026): one call of fit() or partial_out() in strict-residual on the data file the contract
// writes (tests/strict_partial_out_cache_contract.py), with the absorption cache the environment names. Built by
// the harness against the library under test, as tests/absorption_cache_migration_fixture.cpp is:
//   c++ -std=gnu++17 -O2 -fopenmp -march=native -DHDFE_USE_OPENMP -DNDEBUG -I<include> -isystem <eigen>
//       tests/strict_partial_out_cache_fixture.cpp <libxhdfe.a> -o <fixture>
//   <fixture> <data.bin> fit|partial mlsmr|auto <max_iter>
// Prints one line: the outcome, the cache hit flag, iterations, the method, the strict maximum when known, and an
// FNV-1a digest of the outputs (b, V, residuals for fit; y~ and X~ for partial_out).
#include "hdfe/hdfe_regressor_v11.hpp"

#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::uint64_t add_bytes(std::uint64_t hash, const void* data, std::size_t size) {
    const auto* bytes = static_cast<const unsigned char*>(data);
    for (std::size_t i = 0; i < size; ++i) hash = (hash ^ bytes[i]) * UINT64_C(1099511628211);
    return hash;
}

template <class T>
std::uint64_t add(std::uint64_t hash, const T& a) {
    return add_bytes(hash, a.data(), static_cast<std::size_t>(a.size()) * sizeof(typename T::Scalar));
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 5) return 2;
    const std::string data(argv[1]), call(argv[2]), method(argv[3]);
    const int max_iter = std::stoi(argv[4]);
    std::ifstream in(data, std::ios::binary);
    std::int32_t n = 0, k = 0;
    in.read(reinterpret_cast<char*>(&n), 4);
    in.read(reinterpret_cast<char*>(&k), 4);
    Eigen::VectorXd y(n);
    Eigen::MatrixXd X(n, k);
    std::vector<Eigen::VectorXi> fes(2, Eigen::VectorXi(n));
    in.read(reinterpret_cast<char*>(y.data()), sizeof(double) * n);
    in.read(reinterpret_cast<char*>(X.data()), sizeof(double) * n * k);
    for (auto& fe : fes) in.read(reinterpret_cast<char*>(fe.data()), sizeof(int) * n);
    if (!in) return 3;

    hdfe::HdfeOptions options;
    options.num_threads = 2;
    options.num_threads_explicit = true;
    options.tolerance_mode = hdfe::ToleranceMode::StrictResidual;
    options.tol = 1e-8;
    options.max_iter = max_iter;
    if (method == "mlsmr") options.absorption_method = hdfe::AbsorptionMethod::Mlsmr;
    hdfe::v11::HdfeRegressorV11 model(options);
    std::uint64_t hash = UINT64_C(1469598103934665603);
    std::cout << std::setprecision(17);
    try {
        if (call == "partial") {
            const auto result = model.partial_out(y, X, fes);
            hash = add(add(hash, result.y_tilde), result.X_tilde);
            std::cout << "D4_STRICT call=partial outcome=estimates hit=" << model.reduced_pcg_fine().cache_hit
                      << " iterations=" << result.iterations
                      << " method=" << static_cast<int>(model.absorption_method_used())
                      << " strict_max=" << result.strict_cpu_max_abs_mean
                      << " certified=" << result.precision_certified << " digest=" << std::hex << hash << '\n';
        } else {
            model.fit(y, X, fes);
            const auto& r = model.results();
            hash = add(add(add(hash, r.coefficients), r.covariance), r.residuals);
            std::cout << "D4_STRICT call=fit outcome=estimates hit=" << model.reduced_pcg_fine().cache_hit
                      << " iterations=" << r.num_iterations
                      << " method=" << static_cast<int>(model.absorption_method_used())
                      << " strict_max=NA certified=" << r.precision_certified << " digest=" << std::hex << hash
                      << '\n';
        }
    } catch (const std::exception& error) {
        std::string what = error.what();
        for (char& c : what) if (c == '\n') c = ' ';
        std::cout << "D4_STRICT call=" << call << " outcome=refused hit=" << model.reduced_pcg_fine().cache_hit
                  << " error=\"" << what << "\"\n";
    }
    return 0;
}
