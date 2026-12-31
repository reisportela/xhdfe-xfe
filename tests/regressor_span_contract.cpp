// The regressors of a group()/individual() fit with aggregation(sum) can contain a constant that the individual effects do not.
// HdfeResults::tss_centred is then the total sum of squares about the mean, which a caller cannot infer from the fit. No other
// result reads it. Factorial designs with exact answers.
#include "hdfe/hdfe_regressor_v11.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Aggregation = hdfe::v11::GroupAggregation;

void check(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}

hdfe::HdfeOptions options(int threads) {
    hdfe::HdfeOptions o;
    o.num_threads = threads;
    o.drop_singletons = false;
    o.tolerance_mode = hdfe::ToleranceMode::ReghdfeComparable;
    return o;
}

struct Teams {
    Eigen::VectorXd y, w;
    Eigen::MatrixXd x;  // the two indicators of h, ones, another regressor and the two indicators of k
    Eigen::VectorXi team, person;
};

// Teams {0}, {1} and {0, 1}, whose memberships do not contain the constant, or pairs, which do. One row per member.
Teams teams(int count, bool pairs) {
    std::vector<int> team, person;
    for (int g = 0; g < count; ++g)
        for (int p = 0; p < 2; ++p)
            if (pairs || g % 3 == 2 || g % 3 == p) { team.push_back(g); person.push_back(p + (pairs ? 2 * (g % 3) : 0)); }
    const int n = static_cast<int>(team.size());
    Teams d{Eigen::VectorXd(n), Eigen::VectorXd(n), Eigen::MatrixXd(n, 6), Eigen::VectorXi(n), Eigen::VectorXi(n)};
    for (int i = 0; i < n; ++i) {
        const int g = team[static_cast<std::size_t>(i)], h = g / 3 % 2, k = g / 6 % 2;
        d.team[i] = g;
        d.person[i] = person[static_cast<std::size_t>(i)];
        d.x.row(i) << 1 - h, h, 1, std::cos(g + 1.0), 1 - k, k;
        d.y[i] = 10 + h + g % 3 + std::sin(3.0 * g);
        d.w[i] = 1 + g % 4;
    }
    return d;
}

hdfe::HdfeResults grouped(const Teams& d, const std::vector<int>& columns, const std::vector<int>& indicators,
                          Aggregation aggregation, const Eigen::VectorXd* w, int threads) {
    Eigen::MatrixXd x(d.y.size(), static_cast<int>(columns.size()));
    for (std::size_t j = 0; j < columns.size(); ++j) x.col(static_cast<int>(j)) = d.x.col(columns[j]);
    hdfe::HdfeOptions o = options(threads);
    o.factor_indicators = indicators;
    hdfe::v11::HdfeRegressorV11 model(o);
    model.fit_grouped(d.y, x, {d.person}, d.team, &d.person, aggregation, w);
    return model.results();
}

void totals(int count, bool weighted, int threads) {
    const Teams d = teams(count, false), pairs = teams(count, true);
    const Eigen::VectorXd* w = weighted ? &d.w : nullptr;
    // One row per team. Weights enter the totals scaled to add up to the number of teams.
    double sw = 0, swy = 0, swyy = 0, swc = 0;
    for (int i = 0; i < d.y.size(); ++i)
        if (i == 0 || d.team[i] != d.team[i - 1]) {
            const double a = weighted ? d.w[i] : 1;
            sw += a; swy += a * d.y[i]; swyy += a * d.y[i] * d.y[i];
        }
    for (int i = 0; i < d.y.size(); ++i)
        if (i == 0 || d.team[i] != d.team[i - 1]) swc += (weighted ? d.w[i] : 1) * std::pow(d.y[i] - swy / sw, 2);
    const double about_zero = swyy * count / sw, about_mean = swc * count / sw;
    const std::string where = " teams=" + std::to_string(count) + (weighted ? " weighted" : "");
    auto near = [](double a, double b) { return std::abs(a - b) <= 1e-10 * std::abs(b); };

    const auto plain = grouped(d, {0, 1, 3}, {}, Aggregation::Sum, w, threads);
    const auto factor = grouped(d, {0, 1, 3}, {1, 1, 0}, Aggregation::Sum, w, threads);
    const auto ones = grouped(d, {2, 1, 3}, {0, 1, 0}, Aggregation::Sum, w, threads);
    check(!plain.model_has_constant && std::isnan(plain.tss_centred) && near(plain.tss, about_zero), "no indicators" + where);
    check(!factor.model_has_constant && near(factor.tss_centred, about_mean), "every indicator" + where);
    check(!ones.model_has_constant && near(ones.tss, about_mean) && ones.tss_centred == ones.tss, "a column of ones" + where);
    // The total about the mean is one more result: the others keep their bits.
    check(factor.tss == plain.tss && factor.r2 == plain.r2 && factor.rss == plain.rss && factor.sigma2 == plain.sigma2 &&
              factor.r2_within == plain.r2_within && factor.tss_within == plain.tss_within && factor.df_resid == plain.df_resid &&
              factor.coefficients.head(3) == plain.coefficients.head(3) && factor.residuals == plain.residuals,
          "the other results" + where);
    check(near(grouped(d, {0, 1, 4, 5}, {1, 1, 2, 2}, Aggregation::Sum, w, threads).tss_centred, about_mean) &&
              near(grouped(d, {0, 4, 5, 3}, {1, 2, 2, 0}, Aggregation::Sum, w, threads).tss_centred, about_mean) &&
              near(grouped(d, {4, 0, 5, 1}, {2, 1, 2, 1}, Aggregation::Sum, w, threads).tss_centred, about_mean),
          "two factors, one or both complete" + where);
    check(std::isnan(grouped(d, {0, 3}, {1, 0}, Aggregation::Sum, w, threads).tss_centred), "one indicator" + where);
    check(std::isnan(grouped(d, {0, 1, 3}, {1, 2, 0}, Aggregation::Sum, w, threads).tss_centred), "two incomplete factors" + where);
    check(std::isnan(grouped(d, {0, 1, 3}, {1, 1, 1}, Aggregation::Sum, w, threads).tss_centred), "not an indicator" + where);
    check(std::isnan(grouped(d, {0, 1, 3}, {1, 1, 0}, Aggregation::Mean, w, threads).tss_centred), "mean" + where);
    const auto uniform = grouped(pairs, {0, 1, 3}, {1, 1, 0}, Aggregation::Sum, weighted ? &pairs.w : nullptr, threads);
    check(uniform.model_has_constant && std::isnan(uniform.tss_centred), "pairs" + where);
}
}  // namespace

int main() try {
    for (int threads : {1, 4})
        for (int count : {48, 600})
            for (bool weighted : {false, true}) totals(count, weighted, threads);
    std::cout << "REGRESSOR_SPAN_CONTRACT PASS\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    return 1;
}
