// Package E (E2, 15dec2026): one partial_out() call for tests/fe_structure_cache_route_contract.py, which writes the
// data and names the FE-structure cache in the environment (off, cold or warm). Built against the library under
// test:
//   c++ -std=gnu++17 -O2 -fopenmp -DHDFE_USE_OPENMP -DNDEBUG -I<include> -isystem <eigen>
//       tests/fe_structure_cache_partial_fixture.cpp <libxhdfe.a> -o <fixture>
//   <fixture> <data.bin> <reghdfe-comparable|strict-residual|xhdfe-fast> [threads, default 2]
// (package E, volta 3: the threads argument; an explicit team of two or more crashed partial_out() when every row was
// pruned, an inherited defect of build_lookup_compact_team fixed in package G, G0: the total pruning runs at one
// thread and at two)
// data.bin: int32 n, k, nfe, clusters (0 or 1), fweights (0 or 1), drop_singletons (0 or 1); y (n doubles); X (n x k
// doubles, by column); the nfe effects (n int32 each); the cluster (n int32) when clusters is 1; the frequency
// weights (n doubles) when fweights is 1 (package E, volta 2: the last two header words and the weights). Prints one
// line, RESULT {json}: the declared method, the iterations, convergence and certification, the retained rows, the
// absorbed degrees of freedom and the counts per effect, and SHA-like FNV-1a digests of y~, X~ and the sample; or
// RESULT {"error": ...}.
#include "hdfe/hdfe_regressor_v11.hpp"

#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::uint64_t add_bytes(std::uint64_t hash, const void* data, std::size_t size) {
    const auto* bytes = static_cast<const unsigned char*>(data);
    for (std::size_t i = 0; i < size; ++i) hash = (hash ^ bytes[i]) * UINT64_C(1099511628211);
    return hash;
}

template <class T>
std::string digest(const T& a) {
    const std::uint64_t h = add_bytes(UINT64_C(1469598103934665603), a.data(),
                                      static_cast<std::size_t>(a.size()) * sizeof(typename T::value_type));
    char text[17];
    std::snprintf(text, sizeof(text), "%016llx", static_cast<unsigned long long>(h));
    return text;
}

template <class T>
std::string list(const std::vector<T>& v) {
    std::ostringstream out;
    out << '[';
    for (std::size_t i = 0; i < v.size(); ++i) out << (i ? "," : "") << v[i];
    out << ']';
    return out.str();
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3 && argc != 4) return 2;
    std::ifstream in(argv[1], std::ios::binary);
    std::int32_t n = 0, k = 0, nfe = 0, has_cluster = 0, has_fweights = 0, drop = 1;
    in.read(reinterpret_cast<char*>(&n), 4);
    in.read(reinterpret_cast<char*>(&k), 4);
    in.read(reinterpret_cast<char*>(&nfe), 4);
    in.read(reinterpret_cast<char*>(&has_cluster), 4);
    in.read(reinterpret_cast<char*>(&has_fweights), 4);
    in.read(reinterpret_cast<char*>(&drop), 4);
    Eigen::VectorXd y(n);
    Eigen::MatrixXd X(n, k);
    std::vector<Eigen::VectorXi> fes(static_cast<std::size_t>(nfe), Eigen::VectorXi(n));
    std::vector<Eigen::VectorXi> clusters;
    in.read(reinterpret_cast<char*>(y.data()), sizeof(double) * n);
    in.read(reinterpret_cast<char*>(X.data()), sizeof(double) * static_cast<std::size_t>(n) * k);
    for (auto& fe : fes) in.read(reinterpret_cast<char*>(fe.data()), sizeof(int) * n);
    if (has_cluster) {
        clusters.emplace_back(n);
        in.read(reinterpret_cast<char*>(clusters[0].data()), sizeof(int) * n);
    }
    Eigen::VectorXd weights;
    if (has_fweights) {
        weights.resize(n);
        in.read(reinterpret_cast<char*>(weights.data()), sizeof(double) * n);
    }
    if (!in) return 3;
    const std::string mode(argv[2]);
    hdfe::HdfeOptions options;
    options.num_threads = argc == 4 ? std::atoi(argv[3]) : 2;
    options.num_threads_explicit = true;
    options.tolerance_mode = mode == "strict-residual" ? hdfe::ToleranceMode::StrictResidual
                           : mode == "xhdfe-fast" ? hdfe::ToleranceMode::XhdfeFast
                                                  : hdfe::ToleranceMode::ReghdfeComparable;
    if (has_cluster) options.se_type = hdfe::StandardErrorType::Cluster;
    options.drop_singletons = drop != 0;
    options.weights_are_frequencies = has_fweights != 0;
    hdfe::v11::HdfeRegressorV11 model(options);
    try {
        const auto result = model.partial_out(y, X, fes, has_fweights ? &weights : nullptr,
                                              has_cluster ? &clusters : nullptr);
        const auto& r = model.results();
        std::vector<double> yt(result.y_tilde.data(), result.y_tilde.data() + result.y_tilde.size());
        std::vector<double> xt(result.X_tilde.data(), result.X_tilde.data() + result.X_tilde.size());
        std::vector<int> sample(r.sample_index.begin(), r.sample_index.end());
        std::cout << "RESULT {\"method\": " << static_cast<int>(model.absorption_method_used())
                  << ", \"iterations\": " << result.iterations
                  << ", \"converged\": " << (result.converged ? "true" : "false")
                  << ", \"certified\": " << (result.precision_certified ? "true" : "false")
                  << ", \"nobs\": " << result.y_tilde.size() << ", \"df_a\": " << r.df_a
                  << ", \"fe_levels\": " << list(r.fe_num_levels) << ", \"fe_redundant\": " << list(r.fe_redundant)
                  << ", \"df_a_nested\": " << r.df_a_nested << ", \"y\": \"" << digest(yt) << "\", \"X\": \""
                  << digest(xt) << "\", \"sample\": \"" << digest(sample) << "\"}" << std::endl;
    } catch (const std::exception& error) {
        std::string what(error.what());
        for (char& ch : what)
            if (ch == '"' || ch == '\\' || ch == '\n') ch = ' ';
        std::cout << "RESULT {\"error\": \"" << what.substr(0, 300) << "\"}" << std::endl;
    }
    return 0;
}
