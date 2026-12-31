// Independent Gram construction. Compare against direct uncompressed counts,
// including ragged histories, gaps, repeated periods and the last byte index.
#include "../src/reduced_schur_pcg.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace rp = hdfe::reduced_pcg;
namespace kernel = rp::internal;

static void calendar_check(int t) {
    constexpr int n = 48;
    kernel::Geometry g;
    g.row_ptr.allocate(n + 1);
    g.row_ptr[0] = 0;
    std::vector<int> period;
    std::vector<long long> totals(t), expected_count(t);
    std::vector<long double> reference(t*t);
    std::vector<kernel::DoubleDouble> observed(t*t);
    for (int l = 0; l < n; ++l) {
        std::vector<int> c(t);
        const int length = l == 0 ? 0 : (l % 4 == 0 ? t : 1 + (l*73) % (2*t));
        for (int j = 0; j < length; ++j) {
            const int s = l % 4 == 0 ? j : l % 4 == 1 ? t-1 : (j*17 + 3*l + j/4) % t;
            period.push_back(s);
            ++c[s];
        }
        g.row_ptr[l+1] = static_cast<int>(period.size());
        if (std::count_if(c.begin(), c.end(), [](int v){ return v != 0; }) < 2) continue;
        for (int s = 0; s < t; ++s) {
            expected_count[s] += c[s];
            for (int u = s; u < t; ++u)
                reference[s*t+u] += static_cast<long double>(c[s]) * c[u] / length;
        }
    }
    kernel::calendar_block_part(g, period.data(), t, 0, n, observed.data(), totals.data());
    if (totals != expected_count) throw std::runtime_error("calendar totals");
    long double worst = 0.0;
    for (int s = 0; s < t; ++s) {
        for (int u = s; u < t; ++u) {
            const auto v = observed[s*t+u];
            const auto expected = reference[s*t+u];
            const auto diff = std::abs((static_cast<long double>(v.hi) + v.lo) - expected);
            worst = std::max(worst, diff / std::max(1.0L, std::abs(expected)));
        }
    }
    if (!(worst < 2e-14L)) throw std::runtime_error("calendar cross product");
    std::cout << "calendar " << t << " max error " << static_cast<double>(worst) << '\n';
}

int main() {
    for (int t : {2, 64, 65, 180, 256}) calendar_check(t);
    return 0;
}
