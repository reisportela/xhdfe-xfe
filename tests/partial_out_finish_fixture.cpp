// partial_out() on each panel of a data file, called as xfepout and as R's xhdfe_demean() call it, for
// tests/partial_out_finish_contract.py. Built against the library under test:
//   c++ -std=gnu++17 -O2 -fopenmp -march=native -DHDFE_USE_OPENMP -DNDEBUG -I<include> -isystem <eigen>
//       tests/partial_out_finish_fixture.cpp <libxhdfe.a> -o <fixture>      (with a CUDA library, its CUDA libraries too)
//   <fixture> <panels> <columns> <threads> <xfepout|auto|symmetric|mlsmr> <max_iter> [tolerance]
// A panel is five int32 (rows, regressors, effects, 1 with weights, 1 when they are frequencies), its tolerance, y, X, the
// weights and the effects. One line comes out per panel; <columns> receives y~ and X~ of each accepted one.
#include "hdfe/hdfe_regressor_v11.hpp"

#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

template <class T>
static void take(std::ifstream& in, T* data, Eigen::Index size) {
    in.read(reinterpret_cast<char*>(data), static_cast<std::streamsize>(sizeof(T)) * size);
}

static std::uint64_t digest(std::uint64_t hash, const double* data, Eigen::Index size) {
    const auto* bytes = reinterpret_cast<const unsigned char*>(data);
    for (Eigen::Index i = 0; i < size * 8; ++i) hash = (hash ^ bytes[i]) * UINT64_C(1099511628211);
    return hash;
}

int main(int argc, char** argv) {
    if (argc != 6 && argc != 7) return 2;
    std::ifstream in(argv[1], std::ios::binary);
    std::ofstream columns(argv[2], std::ios::binary);
    const std::string call(argv[4]);
    std::cout << std::setprecision(6);
    std::int32_t head[5];
    for (int panel = 0; take(in, head, 5), in; ++panel) {
        const Eigen::Index n = head[0], k = head[1];
        double tol = 0.0;
        Eigen::VectorXd y(n), w(head[3] ? n : 0);
        Eigen::MatrixXd X(n, k);
        std::vector<Eigen::VectorXi> fes(static_cast<std::size_t>(head[2]), Eigen::VectorXi(n));
        take(in, &tol, 1);
        take(in, y.data(), n);
        take(in, X.data(), n * k);
        take(in, w.data(), w.size());
        for (auto& fe : fes) take(in, fe.data(), n);
        if (!in) return 3;

        hdfe::HdfeOptions options;
        options.tolerance_mode = hdfe::ToleranceMode::ReghdfeComparable;
        options.tol = argc == 7 ? std::stod(argv[6]) : tol;
        options.max_iter = std::stoi(argv[5]);
        options.num_threads = std::stoi(argv[3]);
        options.drop_singletons = false;
        options.ordinary_krylov_parity_floor = true;
        options.weights_are_frequencies = head[4] != 0;
        options.absorption_method = call == "auto"    ? hdfe::AbsorptionMethod::Auto
                                    : call == "mlsmr" ? hdfe::AbsorptionMethod::Mlsmr
                                                      : hdfe::AbsorptionMethod::SymmetricGaussSeidel;
        options.partial_out_allow_mlsmr_repair = call == "xfepout";
        hdfe::v11::HdfeRegressorV11 model(options);
        std::cout << "PANEL " << panel;
        const auto started = std::chrono::steady_clock::now();
        try {
            const auto result = model.partial_out(y, X, fes, head[3] ? &w : nullptr);
            const std::chrono::duration<double> took = std::chrono::steady_clock::now() - started;
            const auto hash = digest(digest(UINT64_C(1469598103934665603), result.y_tilde.data(), n),
                                     result.X_tilde.data(), n * k);
            columns.write(reinterpret_cast<const char*>(result.y_tilde.data()), n * 8);
            columns.write(reinterpret_cast<const char*>(result.X_tilde.data()), n * k * 8);
            std::cout << " method=" << static_cast<int>(model.absorption_method_used()) << " mlsmr=" << result.mlsmr_used
                      << " iterations=" << result.iterations << " status=" << result.auto_routing_retry_status
                      << " primary=" << result.auto_routing_retry_primary_method
                      << " sweeps=" << result.auto_routing_retry_primary_iterations
                      << " residual=" << result.abs_residual_rel << " gpu=" << result.gpu_used
                      << " hit=" << model.reduced_pcg_fine().cache_hit << " tier=" << model.reduced_pcg_reason()
                      << " seconds=" << took.count() << " digest=" << std::hex << hash << std::dec << '\n';
        } catch (const std::exception& error) {
            std::string what = error.what();
            for (char& c : what) if (c == '\n') c = ' ';
            std::cout << " refused=" << what << '\n';
        }
    }
    return 0;
}
