// Student-t between the exact tail and the expansion for large degrees of freedom (23dec2026).
//
// Where long double is binary64 (Apple arm64) the exact two-sided tail loses digits as df grows, and the
// quantile of a confidence interval was refused ("inverse failed its tail postcondition") at some df from
// 40,001 up to the switch at 100,000: a fit with that many residual degrees of freedom left no estimates.
// binary64 now switches at 20,000 (student::asymptotic_min_df); a wider type keeps 100,000, bit for bit.
//
// The references come from a 70-digit evaluation of the incomplete beta function (continued fraction) and
// of its inverse, independent of this code. Both instantiations are read: the public one and binary64, so
// that a host with an 80-bit long double also checks what Apple arm64 runs.
#include "hdfe/student_t_detail.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>

namespace student = hdfe::detail::student_t_internal;

namespace {

constexpr double kLimit = 5e-12;  // the limit of tests/student_t_precision.cpp
constexpr std::array<double, 7> kT = {0.5, 1.0, 1.96, 2.576, 3.29, 4.5, 6.0};
constexpr std::array<double, 5> kLevel = {90.0, 95.0, 99.0, 99.9, 99.99};

struct Tail { double df; double p[7]; };
struct Critical { double df; double q[5]; };

constexpr Tail kTail[] = {
    {2.0, {6.66666666666666630e-01, 4.22649730810374213e-01, 1.89057309601732282e-01, 1.23412700046227647e-01, 8.12815248453517825e-02, 4.60019079942760173e-02, 2.66714732154247694e-02}},
    {3.0, {6.51447964848151040e-01, 3.91002218955770642e-01, 1.44852208564853646e-01, 8.20642228705180804e-02, 4.60780019678134548e-02, 2.04904123444534098e-02, 9.27271489228466764e-03}},
    {10.0, {6.27893605742972927e-01, 3.40893132302059865e-01, 7.84362402476997123e-02, 2.76050812324792269e-02, 8.15002497266573665e-03, 1.14310508680406518e-03, 1.32108860354785600e-04}},
    {100.0, {6.18173565830886562e-01, 3.19724155784123387e-01, 5.27789013662296677e-02, 1.14570194134662965e-02, 1.38430395860328066e-03, 1.83846115476155284e-05, 3.17249150280285689e-08}},
    {1000.0, {6.17185080833874800e-01, 3.17552418084672328e-01, 5.02731849557487218e-02, 1.01376239336078335e-02, 1.03685895886775200e-03, 7.59307102649824418e-06, 2.75536917337746901e-09}},
    {10000.0, {6.17086079323233450e-01, 3.17334704330429151e-01, 5.00235202318330477e-02, 1.00092834899974288e-02, 1.00534014576670878e-03, 6.87209785387846673e-06, 2.04161847292261546e-09}},
    {19999.0, {6.17080578705216265e-01, 3.17322606852849021e-01, 5.00096556916884843e-02, 1.00021733845478324e-02, 1.00360618017198496e-03, 6.83364155653105627e-06, 2.00714735223728949e-09}},
    {20000.0, {6.17080578430155735e-01, 3.17322606247907091e-01, 5.00096549984054284e-02, 1.00021730290585868e-02, 1.00360609350969780e-03, 6.83363963764871944e-06, 2.00714564112263470e-09}},
    {20001.0, {6.17080578155122739e-01, 3.17322605643025668e-01, 5.00096543051917058e-02, 1.00021726736048942e-02, 1.00360600685608079e-03, 6.83363771895867350e-06, 2.00714393018033912e-09}},
    {40001.0, {6.17077827882941632e-01, 3.17316556941992955e-01, 5.00027224076661642e-02, 9.99861848345513088e-03, 1.00273971562077260e-03, 6.81447189082002957e-06, 1.99009761368562056e-09}},
    {70001.0, {6.17076649146256595e-01, 3.17313964525823888e-01, 4.99997515290207042e-02, 9.99709536261690450e-03, 1.00236857137172577e-03, 6.80627026962385755e-06, 1.98283004984401223e-09}},
    {99999.0, {6.17076177665420111e-01, 3.17312927588307203e-01, 4.99985632220310006e-02, 9.99648616010651025e-03, 1.00222014133462462e-03, 6.80299183994048235e-06, 1.97992952324353208e-09}},
    {100000.0, {6.17076177654418023e-01, 3.17312927564110003e-01, 4.99985631943016401e-02, 9.99648614589081046e-03, 1.00222013787112972e-03, 6.80299176345169366e-06, 1.97992945560176269e-09}},
    {100001.0, {6.17076177643416157e-01, 3.17312927539913303e-01, 4.99985631665728278e-02, 9.99648613167539515e-03, 1.00222013440770421e-03, 6.80299168696443472e-06, 1.97992938796134780e-09}},
    {400000.0, {6.17075352502903907e-01, 3.17311112789347316e-01, 4.99964835189119980e-02, 9.99542000233559491e-03, 1.00196039844892650e-03, 6.79725701147083442e-06, 1.97486196815908125e-09}},
};

constexpr Critical kCritical[] = {
    {2.0, {2.9199855803537256, 4.3026527297494637, 9.9248432009182928, 31.599054576443621, 99.992499843744525}},
    {3.0, {2.3533634348018238, 3.1824463052837095, 5.8409093097333571, 12.923978636687483, 28.000130010948975}},
    {10.0, {1.8124611228116765, 2.2281388519862748, 3.1692726726169513, 4.586893858702636, 6.2110508912906628}},
    {100.0, {1.6602343260853396, 1.9839715185235522, 2.6258905214380177, 3.3904913111642299, 4.053336701201518}},
    {1000.0, {1.6463788172854648, 1.9623390808264085, 2.580754698065951, 3.3002826484239129, 3.9063437367013814}},
    {10000.0, {1.645006018069243, 1.9602012398906263, 2.5763210466685287, 3.2914999659416049, 3.8921619835698356}},
    {19999.0, {1.6449298227694502, 1.9600826110898155, 2.5760751653114475, 3.2910133076963342, 3.8913768332778438}},
    {20000.0, {1.6449298189594816, 1.9600826051581353, 2.5760751530172552, 3.2910132833642565, 3.8913767940234525}},
    {20001.0, {1.6449298151498943, 1.9600825992270481, 2.5760751407242917, 3.2910132590346119, 3.8913767547729874}},
    {40001.0, {1.6448917211154279, 1.9600232916021927, 2.5759522196877409, 3.2907699850106988, 3.8909842951722968}},
    {70001.0, {1.6448753950610153, 1.9599978742209396, 2.5758995407428005, 3.2906657309918685, 3.8908161137645934}},
    {99999.0, {1.6448688649373511, 1.9599877077718448, 2.5758784704000526, 3.2906240323849176, 3.8907488469554186}},
    {100000.0, {1.6448688647849696, 1.9599877075346097, 2.5758784699083752, 3.2906240314118826, 3.8907488453857568}},
    {100001.0, {1.6448688646325915, 1.9599877072973793, 2.5758784694167076, 3.2906240304388672, 3.8907488438161262}},
    {400000.0, {1.644857436383218, 1.9599699152357706, 2.5758415949731148, 3.2905510559818851, 3.8906311250993912}},
};

double tail(double level) { return (100.0 - level) / 200.0; }

bool near(double got, double want) {
    return hdfe::detail::ieee_finite(got) && std::abs(got - want) <= kLimit * std::max(1.0, std::abs(want));
}

// The switch: 20,000 in binary64, 100,000 (as before) in a wider type.
static_assert(student::asymptotic_min_df<double>() == 2e4, "binary64 switch");
static_assert(student::asymptotic_min_df<long double>() ==
                  (std::numeric_limits<long double>::digits > std::numeric_limits<double>::digits ? 1e5L : 2e4L),
              "long double switch");

int references() {
    int bad = 0;
    for (const auto& row : kTail)
        for (std::size_t i = 0; i < kT.size(); ++i) {
            const double got = student::two_sided_probability(kT[i], row.df);
            const double got64 = student::two_sided_probability_with_real<double>(kT[i], row.df);
            // Small tails also in relative terms: a p-value of 1e-9 has to keep its digits.
            const double relative = std::max(std::abs(got / row.p[i] - 1.0), std::abs(got64 / row.p[i] - 1.0));
            if (!near(got, row.p[i]) || !near(got64, row.p[i]) || !(relative <= 1e-9)) {
                std::fprintf(stderr, "FAIL: tail df=%.0f t=%g want=%.17g got=%.17g got64=%.17g\n", row.df, kT[i],
                             row.p[i], got, got64);
                ++bad;
            }
        }
    for (const auto& row : kCritical)
        for (std::size_t i = 0; i < kLevel.size(); ++i) {
            const double got = student::inverse_survival(tail(kLevel[i]), row.df);
            const double got64 = student::inverse_survival_checked<double>(tail(kLevel[i]), row.df);
            if (!near(got, row.q[i]) || !near(got64, row.q[i])) {
                std::fprintf(stderr, "FAIL: critical df=%.0f level=%g want=%.17g got=%.17g got64=%.17g\n", row.df,
                             kLevel[i], row.q[i], got, got64);
                ++bad;
            }
        }
    return bad;
}

// Every integer up to 21,000, then every 13th up to 400,000, at the levels of ordinary intervals: no refusal,
// and a critical value that falls with df (the expansion joins the exact tail without a step).
int sweep(long* fits) {
    int bad = 0;
    for (const double level : {90.0, 95.0, 99.0, 99.9}) {
        double previous = std::numeric_limits<double>::infinity();
        for (long df = 2; df <= 400000; df += df < 21000 ? 1 : 13) {
            ++*fits;
            try {
                const double got = student::inverse_survival(tail(level), static_cast<double>(df));
                const double got64 = student::inverse_survival_checked<double>(tail(level), static_cast<double>(df));
                if (!(got > 0.0) || !(got <= previous + 1e-13) || !near(got64, got)) {
                    if (++bad <= 10)
                        std::fprintf(stderr, "FAIL: df=%ld level=%g q=%.17g q64=%.17g before=%.17g\n", df, level, got,
                                     got64, previous);
                }
                previous = got;
            } catch (const std::runtime_error& error) {
                if (++bad <= 10) std::fprintf(stderr, "FAIL: df=%ld level=%g refused: %s\n", df, level, error.what());
            }
        }
    }
    return bad;
}

}  // namespace

int main() {
    long fits = 0;
    const int bad = references() + sweep(&fits);
    if (bad != 0) {
        std::fprintf(stderr, "STUDENT_T_LARGE_DF_FAIL %d\n", bad);
        return 1;
    }
    std::printf("STUDENT_T_LARGE_DF_PASS references=%zu sweep=%ld working_digits=%d\n",
                std::size(kTail) * kT.size() + std::size(kCritical) * kLevel.size(), fits,
                std::numeric_limits<student::WorkingReal>::digits);
    return 0;
}
