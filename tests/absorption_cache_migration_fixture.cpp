// The executable is linked to either cache generation by the test driver.
#include "hdfe/hdfe_regressor_v11.hpp"

#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

std::uint64_t add_bytes(std::uint64_t hash, const void* data, std::size_t size) {
    const auto* bytes = static_cast<const unsigned char*>(data);
    for (std::size_t i = 0; i < size; ++i) {
        hash = (hash ^ bytes[i]) * UINT64_C(1099511628211);
    }
    return hash;
}

template <class T>
std::uint64_t add(std::uint64_t hash, const T& a) {
    const Eigen::Index shape[] = {a.rows(), a.cols()};
    return add_bytes(add_bytes(hash, shape, sizeof(shape)), a.data(),
                     static_cast<std::size_t>(a.size()) * sizeof(typename T::Scalar));
}

void canonicalise(Eigen::VectorXi& fe, int levels) {
    std::vector<int> group(static_cast<std::size_t>(levels), -1);
    int next = 0;
    for (Eigen::Index i = 0; i < fe.size(); ++i) {
        int& code = group[static_cast<std::size_t>(fe[i])];
        if (code < 0) code = next++;
        fe[i] = code;
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    const std::string family(argv[1]), verb(argv[2]);
    const bool partial = verb == "partial" || verb == "partial_capture";
    const bool capture = verb == "capture" || verb == "partial_capture";
    const bool iv = family == "weighted3_iv";
    const bool weighted = iv || family == "weighted4" || family == "partial_weighted";
    const int dimensions = family == "weighted4" ? 4 : (family == "partial_weighted" ? 2 : 3);
    constexpr int n = 7200;
    std::vector<Eigen::VectorXi> fes(static_cast<std::size_t>(dimensions), Eigen::VectorXi(n));
    Eigen::VectorXd y(n), w(n);
    Eigen::MatrixXd x(n, iv ? 1 : 2), z(n, 1);
    std::mt19937_64 rng(20261124);
    std::normal_distribution<double> normal(0.0, 1.0);
    for (int i = 0; i < n; ++i) {
        fes[0][i] = i / 12;
        fes[1][i] = static_cast<int>(rng() % 100);
        if (dimensions >= 3) fes[2][i] = i % 12;
        if (dimensions == 4) fes[3][i] = static_cast<int>(rng() % 31);
        z(i, 0) = normal(rng);
        x(i, 0) = 0.7 * z(i, 0) + normal(rng);
        if (!iv) x(i, 1) = normal(rng);
        // Package E (E4): the product rounded on its own, as the legacy executable computed it (a multiplication
        // and a separate addition). A fused multiply-add here, as compilers with FMA contraction emit, changed y in
        // about a thousand rows by up to 1.78e-15, and with it the inputs' signature: the records of the two
        // generations stopped meeting. 0.7*z + normal keeps its fusion, as in the legacy executable.
        const volatile double scaled = 0.81 * x(i, 0);
        y[i] = scaled + std::cos(fes[0][i]) + std::sin(fes[1][i]) + normal(rng);
        w[i] = 1.0 + (i % 9) / 16.0;
    }
    const int max_levels[] = {600, 100, 12, 31};
    for (int d = 0; d < dimensions; ++d) canonicalise(fes[d], max_levels[d]);
    // Package E (E4): the fingerprint of the inputs, which the test compares with the legacy inputs' before it
    // classifies a read.
    std::uint64_t inputs = add(add(add(add(UINT64_C(1469598103934665603), y), x), z), w);
    for (const auto& fe : fes) inputs = add(inputs, fe);

    hdfe::HdfeOptions options;
    options.num_threads = 2;
    options.num_threads_explicit = true;
    options.retain_fixed_effects = capture;
    options.reduced_pcg = hdfe::ReducedPcgRequest::Off;
    options.ordinary_auto_routing_retry = false;
    options.ordinary_auto_early_routing = false;
    options.fit_intercept = family != "shared";
    if (family == "strict") options.tolerance_mode = hdfe::ToleranceMode::StrictResidual;
    if (family == "fast") options.tolerance_mode = hdfe::ToleranceMode::XhdfeFast;
    if (family == "shared") options.absorption_method = hdfe::AbsorptionMethod::GaussSeidel;
    options.partial_out_allow_mlsmr_repair = family == "partial_weighted";
    hdfe::v11::HdfeRegressorV11 model(options);
    std::uint64_t hash = UINT64_C(1469598103934665603);
    std::size_t alpha_y = 0, alpha_x = 0, ids = 0, masses = 0;
    if (partial) {
        const auto result = model.partial_out(y, x, fes, weighted ? &w : nullptr);
        if (!result.converged || !result.precision_certified) return 3;
        hash = add(add(hash, result.y_tilde), result.X_tilde);
        alpha_y = result.fe_alpha_y.size();
        alpha_x = result.fe_alpha_X.size();
        ids = result.fe_group_ids.size();
        masses = result.fe_weight_sums.size();
        if (capture) {
            for (const auto& values : result.fe_alpha_y) hash = add(hash, values);
            for (const auto& values : result.fe_alpha_X) hash = add(hash, values);
            for (const auto& values : result.fe_group_ids) {
                const auto size = values.size();
                hash = add_bytes(hash, &size, sizeof(size));
                hash = add_bytes(hash, values.data(), size * sizeof(int));
            }
            for (const auto& values : result.fe_weight_sums) hash = add(hash, values);
        }
    } else {
        model.fit(y, x, fes, weighted ? &w : nullptr, nullptr,
                  iv ? &z : nullptr, iv ? std::vector<int>{0} : std::vector<int>{});
        const auto& result = model.results();
        if (!result.converged || !result.precision_certified) return 4;
        hash = add(add(add(hash, result.coefficients), result.covariance), result.residuals);
        for (const auto& effect : result.fe_effects) hash = add(hash, effect);
    }
    std::cout << "CACHE_MIGRATION ok=1 hit=" << model.reduced_pcg_fine().cache_hit
              << " iterations=" << model.results().num_iterations
              << " alpha_y=" << alpha_y << " alpha_X=" << alpha_x << " ids=" << ids << " masses=" << masses
              << " hash=" << std::hex << hash << " inputs=" << inputs << '\n';
}
