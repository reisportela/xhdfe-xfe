// Package G (G0, 15dec2026): one fit() or partial_out() call on a sample whose every row the singleton scan prunes,
// for tests/empty_sample_team_contract.py. Built against the library under test:
//   c++ -std=gnu++17 -O2 -fopenmp -DHDFE_USE_OPENMP -DNDEBUG -I<include> -isystem <eigen>
//       tests/empty_sample_team_fixture.cpp <libxhdfe.a> -o <fixture>
//   <fixture> <fit|partial> <threads> <auto|gs|sgs|jacobi|schwarz|lsmr|mlsmr> <none|aw|fw> <0|1 cluster>
//             <reghdfe-comparable|xhdfe-fast|strict-residual> <one|allpruned|cascade> [slope 0|1|2]
// The designs (synthetic): one, twelve rows of one effect whose groups are all singletons; allpruned, twelve rows of
// three effects of distinct identifiers; cascade, a chain (5000+k, 7000+k), (5001+k, 7000+k), k = 0..19, of two
// effects that the scan removes wave by wave. The optional slope: 0 none (the default), 1 a heterogeneous slope on
// the first effect with its intercept, 2 the slope alone (as R's xhdfe_demean with fe[x] and fe[[x]]). The team is an
// explicit request; the structure cache comes from the environment (XHDFE_FE_STRUCTURE_CACHE,
// XHDFE_FE_STRUCTURE_MODE), as for any C++ caller. Prints one line,
// RESULT {json}: the outcome ("estimates" or "refused" with the error's text), the retained rows, the absorbed degrees
// of freedom and the counts per effect, the declared method, the iterations, convergence and certification, and
// FNV-1a digests of y~ and X~ (partial_out()) or b (fit()) and of the sample. A crash prints nothing.
#include "hdfe/hdfe_regressor_v11.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

std::string digest(const void* data, std::size_t size) {
    char text[17];
    std::snprintf(text, sizeof(text), "%016llx",
                  static_cast<unsigned long long>(add_bytes(UINT64_C(1469598103934665603), data, size)));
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
    if (argc != 8 && argc != 9) {
        std::cerr << "usage: empty_sample_team_fixture fit|partial threads method weights cluster tolerance design "
                     "[slope 0|1|2]\n";
        return 2;
    }
    const std::string consumer(argv[1]), method(argv[3]), wtype(argv[4]), tol(argv[6]), design(argv[7]);
    const int threads = std::atoi(argv[2]);
    const bool with_cluster = std::atoi(argv[5]) != 0;
    const int slope_kind = argc == 9 ? std::atoi(argv[8]) : 0;
    std::vector<std::vector<int>> ids;
    if (design == "one" || design == "allpruned") {
        ids.resize(design == "one" ? 1U : 3U);
        for (std::size_t d = 0; d < ids.size(); ++d)
            for (int i = 0; i < 12; ++i) ids[d].push_back(100 * static_cast<int>(d + 1) + static_cast<int>(d + 3) * i);
    } else if (design == "cascade") {
        ids.resize(2);
        for (int k = 0; k < 20; ++k) {
            for (int r = 0; r < 2; ++r) {
                ids[0].push_back(5000 + k + r);
                ids[1].push_back(7000 + k);
            }
        }
    } else {
        std::cerr << "unknown design " << design << '\n';
        return 2;
    }
    const int n = static_cast<int>(ids[0].size());
    Eigen::VectorXd y(n);
    Eigen::MatrixXd X(n, 2);
    for (int i = 0; i < n; ++i) {
        y(i) = 0.5 * i - 0.25 * (i % 3) + 1.0 / (1 + i);
        X(i, 0) = (i % 5) - 2.0 + 0.01 * i;
        X(i, 1) = 1.0 / (2 + i);
    }
    std::vector<Eigen::VectorXi> fes;
    for (const auto& v : ids) fes.push_back(Eigen::Map<const Eigen::VectorXi>(v.data(), n));
    Eigen::VectorXd w = Eigen::VectorXd::Ones(n);
    if (wtype == "aw")
        for (int i = 0; i < n; ++i) w(i) = 0.5 + (i % 4) * 0.25;
    std::vector<Eigen::VectorXi> clusters;
    if (with_cluster) {
        Eigen::VectorXi c(n);
        for (int i = 0; i < n; ++i) c(i) = i / 2;
        clusters.push_back(c);
    }
    hdfe::HdfeOptions options;
    options.num_threads = threads;
    options.num_threads_explicit = true;
    options.tolerance_mode = tol == "strict-residual" ? hdfe::ToleranceMode::StrictResidual
                           : tol == "xhdfe-fast" ? hdfe::ToleranceMode::XhdfeFast
                                                 : hdfe::ToleranceMode::ReghdfeComparable;
    options.absorption_method = method == "gs" ? hdfe::AbsorptionMethod::GaussSeidel
                              : method == "sgs" ? hdfe::AbsorptionMethod::SymmetricGaussSeidel
                              : method == "jacobi" ? hdfe::AbsorptionMethod::Jacobi
                              : method == "schwarz" ? hdfe::AbsorptionMethod::Schwarz
                              : method == "lsmr" ? hdfe::AbsorptionMethod::Lsmr
                              : method == "mlsmr" ? hdfe::AbsorptionMethod::Mlsmr
                                                  : hdfe::AbsorptionMethod::Auto;
    options.weights_are_frequencies = wtype == "fw";
    if (with_cluster) options.se_type = hdfe::StandardErrorType::Cluster;
    hdfe::v11::HdfeRegressorV11 model(options);
    const Eigen::VectorXd* w_ptr = wtype == "none" ? nullptr : &w;
    const std::vector<Eigen::VectorXi>* c_ptr = with_cluster ? &clusters : nullptr;
    std::vector<hdfe::detail::HeterogeneousSlopeTerm> slopes;
    if (slope_kind > 0) {
        hdfe::detail::HeterogeneousSlopeTerm slope;
        slope.fe_index = 0;
        slope.values.resize(n);
        for (int i = 0; i < n; ++i) slope.values(i) = 0.3 + 0.1 * (i % 4);
        slope.include_intercept = slope_kind == 1;
        slopes.push_back(slope);
    }
    const std::vector<hdfe::detail::HeterogeneousSlopeTerm>* s_ptr = slopes.empty() ? nullptr : &slopes;
    std::ostringstream out;
    try {
        const auto& r = model.results();
        if (consumer == "partial") {
            const auto result = model.partial_out(y, X, fes, w_ptr, c_ptr, s_ptr);
            out << "{\"status\": \"estimates\", \"nobs\": " << result.y_tilde.size()
                << ", \"converged\": " << (result.converged ? "true" : "false")
                << ", \"certified\": " << (result.precision_certified ? "true" : "false")
                << ", \"iterations\": " << result.iterations << ", \"y\": \""
                << digest(result.y_tilde.data(), sizeof(double) * static_cast<std::size_t>(result.y_tilde.size()))
                << "\", \"X\": \""
                << digest(result.X_tilde.data(), sizeof(double) * static_cast<std::size_t>(result.X_tilde.size()))
                << "\"";
        } else {
            model.fit(y, X, fes, w_ptr, c_ptr, nullptr, {}, s_ptr);
            out << "{\"status\": \"estimates\", \"nobs\": " << r.nobs << ", \"b\": \""
                << digest(r.coefficients.data(), sizeof(double) * static_cast<std::size_t>(r.coefficients.size()))
                << "\"";
        }
        out << ", \"method\": " << static_cast<int>(model.absorption_method_used()) << ", \"df_a\": " << r.df_a
            << ", \"df_a_nested\": " << r.df_a_nested << ", \"fe_levels\": " << list(r.fe_num_levels)
            << ", \"fe_redundant\": " << list(r.fe_redundant) << ", \"sample\": \""
            << digest(r.sample_index.data(), sizeof(r.sample_index[0]) * r.sample_index.size()) << "\"}";
    } catch (const std::exception& error) {
        std::string what(error.what());
        for (char& ch : what)
            if (ch == '"' || ch == '\\' || ch == '\n') ch = ' ';
        out.str("");
        out << "{\"status\": \"refused\", \"error\": \"" << what.substr(0, 300) << "\"}";
    }
    std::cout << "RESULT " << out.str() << std::endl;
    return 0;
}
