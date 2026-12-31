#include "../src/reduced_schur_pcg.hpp"

#include <iostream>
#include <stdexcept>

namespace rp = hdfe::reduced_pcg;

namespace hdfe::reduced_pcg::internal {
Decline run_group_joint_dispatch(int, const Problem&, const Config&, const Geometry&, const Team&,
                                Work&, int, int, Report&) {
    throw std::logic_error("unexpected joint factor in SSOR smoke");
}
}  // namespace hdfe::reduced_pcg::internal

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

int main() {
    constexpr int firms = 2048, workers = 10 * firms, years = 6, columns = 5;
    constexpr int rows = workers * years;
    std::vector<int> worker(rows), firm(rows), year(rows);
    std::vector<std::vector<double>> data(columns, std::vector<double>(rows));
    for (int w = 0; w < workers; ++w) {
        const bool mover = (w % 4) == 0;
        const int from = (mover ? w / 4 : w) % firms;
        const int to = (from + 1 + (from % 17) + 97 * (w / (4 * firms))) % firms;
        for (int s = 0; s < years; ++s) {
            const int i = w * years + s;
            worker[i] = w;
            firm[i] = mover && s >= (w / 4) % 4 + 1 ? to : from;
            year[i] = s;
            for (int c = 0; c < columns; ++c) {
                const double noise = std::sin(i * (0.171 + 0.01 * c));
                data[c][i] = 0.02 * (w % 79) + 0.1 * (firm[i] % 37) + 0.15 * s + noise;
            }
        }
    }

    std::vector<std::vector<double>> base(columns, std::vector<double>(rows));
    std::vector<std::vector<double>> candidate = base, serial = base;
    const int* codes[] = {worker.data(), firm.data(), year.data()};
    const int levels[] = {workers, firms, years};
    const double* input[columns]{};
    double* output[columns]{};
    for (int c = 0; c < columns; ++c) {
        input[c] = data[c].data();
        output[c] = base[c].data();
    }
    rp::Problem prob{rows, 3, codes, levels, 0, columns, input, output};
    rp::Config cfg;
    cfg.threads = 4;
    cfg.chat_stop = 1e-12;
    cfg.split_short = true;
    cfg.force_merge = 0;
    cfg.memory_budget = rp::admission_budget(rows, columns, 3);
    require(rp::solve(prob, cfg).solved, "baseline failed");
    for (int c = 0; c < columns; ++c) output[c] = candidate[c].data();
    cfg.use_ssor = true;
    const auto fit = rp::solve(prob, cfg);
    std::cout << "ssor " << fit.ssor.reason << " split=" << rp::split_reason_name(fit.split_reason)
              << " steps=" << fit.ssor.iterations << " batches=" << fit.ssor.confirmations
              << " threads=" << fit.ssor.threads << " workers=" << fit.ssor.workers << '\n';
    require(fit.solved && fit.ssor.products > 0 && fit.ssor.confirmations > 0, "SSOR failed");
#ifdef _OPENMP
    require(fit.ssor.threads == 4 && fit.ssor.workers == 4, "requested team did not work");
#endif
    for (const auto& col : fit.columns)
        require(col.stop == rp::Stop::Chat && col.chat <= cfg.chat_stop, "unconfirmed D10 stop");
    for (int c = 0; c < columns; ++c) output[c] = serial[c].data();
    cfg.threads = 1;
    const auto one = rp::solve(prob, cfg);
    require(one.solved && one.iterations == fit.iterations, "serial convergence changed");
    double error = 0.0;
    for (int c = 0; c < columns; ++c) {
        for (int i = 0; i < rows; ++i) {
            require(serial[c][i] == candidate[c][i], "different residual bits across teams");
            error = std::max(error, std::abs(candidate[c][i] - base[c][i]));
        }
    }
    std::cout << "max residual difference " << error << '\n';
    require(error <= 1e-8, "residuals differ from baseline");
    cfg.max_iter = 1;
    require(!rp::solve(prob, cfg).solved, "one-step budget incorrectly accepted");
}
