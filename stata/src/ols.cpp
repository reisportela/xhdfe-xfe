#include "ols.hpp"

#if defined(XHDFE_LOCAL_CLUSTER_SCORES) && defined(XHDFE_TIER_FUSED_GRAM) && defined(XHDFE_TIER_BUFFERS) &&     defined(HDFE_USE_OPENMP) && defined(_WIN64) && defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__) &&     __GNUC__ == 13 && __GNUC_MINOR__ == 2
#define HDFE_LOCAL_CLUSTER_SCORES_ENABLED 1
#else
#define HDFE_LOCAL_CLUSTER_SCORES_ENABLED 0
#endif
#if HDFE_LOCAL_CLUSTER_SCORES_ENABLED
#include <cstring>
#include <emmintrin.h>
#include "small_cluster_ols.hpp"
#endif
#include "fit_optimisation_log.hpp"
#include "fe_absorption_cuda.hpp"
#include "mixed_network.hpp"
#include "wide_float.hpp"
#include "wide_covariance.hpp"
#include "ols_precision.hpp"
#include "n1_checks.hpp"
#include "group_forward_certificate.hpp"
#include "exact_binary_products.hpp"
#include "moment_kernels.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <limits>
#include <new>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <memory>
#include <vector>

#include "hdfe/deterministic_parallel.hpp"
#include "hdfe/parallel_work_observer.hpp"
#include "hdfe/ieee_bits.hpp"

#if defined(XHDFE_STATA_BUILD_CPU) || (defined(XHDFE_EXPERIMENT_HC_COLUMNS) && XHDFE_EXPERIMENT_HC_COLUMNS == 1)
#include "hdfe/x87_precision.hpp"
#endif

#ifdef HDFE_USE_OPENMP
#include <omp.h>
#endif

#ifndef M_SQRT1_2
#define M_SQRT1_2 0.70710678118654752440084436210485
#endif

namespace hdfe {
namespace detail {

// Phase 5b: the one reader of XHDFE_CLUSTER_SHARED_PASSES (once per process); "0"
// keeps today's passes of multi-way clustering everywhere.
bool cluster_shared_passes_enabled() {
    namespace opt = optimisation;
    const auto on = runtime_cached([] { return opt::exact_switch("XHDFE_CLUSTER_SHARED_PASSES", true); });
    opt::inherited(opt::Feature::Multiway, on);
    if (!on) opt::off(opt::Feature::Multiway);
    return on;
}

// The one reader of XHDFE_FUSED_PASSES (once per process); "0" keeps the separate passes everywhere.
bool fused_passes_enabled() {
    return runtime_cached([] { return optimisation::exact_switch("XHDFE_FUSED_PASSES", true); });
}

namespace {
// C1: the depth of the OlsComparableScope instances open on this thread.
thread_local int ols_comparable_depth = 0;
thread_local bool ols_device_fit = false;  // the innermost OlsDeviceFitScope

bool ols_fused_cluster_switch() {
    namespace opt = optimisation;
    const auto on = runtime_cached([] { return opt::exact_switch("XHDFE_OLS_FUSED_CLUSTER", true); });
    opt::inherited(opt::Feature::Cluster, on);
    if (!on) opt::off(opt::Feature::Cluster);
    return on;
}
}  // namespace

OlsComparableScope::OlsComparableScope(bool on) noexcept : on_(on) {
    if (on_) ++ols_comparable_depth;
}

OlsComparableScope::~OlsComparableScope() {
    if (on_) --ols_comparable_depth;
}

OlsDeviceFitScope::OlsDeviceFitScope(bool on) noexcept : previous_(ols_device_fit) { ols_device_fit = on; }

OlsDeviceFitScope::~OlsDeviceFitScope() { ols_device_fit = previous_; }

bool ols_fused_cluster_active() noexcept {
    return ols_comparable_depth > 0 && ols_fused_cluster_switch();
}

bool ols_comparable_scope_active() noexcept {
    return ols_comparable_depth > 0;
}

// Defined in fe_absorption.cpp: 0/off/false/no and 1/on/true/yes, anything else the default.
bool mlsmr_env_enabled(const char* name, bool default_value);
bool mlsmr_env_enabled(const char* name, bool default_value, optimisation::Source* source, bool record = true);

namespace {

// The cluster_passes lines of phase 5b, on the cpu_profile channel.
bool ols_profile_enabled() {
    return runtime_cached([] {
        const char* raw = runtime_value("XHDFE_PROFILE_CPU");
        return raw != nullptr && *raw != '\0' && *raw != '0';
    });
}

// Low-memory package L3.1-C, C1: without weights the multi-way OLS stage and the
// covariance rebuild read y, X and the scores where they are; their copies were
// scaled by sqrt(w) only when there were weights, and are still made then.
// XHDFE_MULTIWAY_INPUT_COPY=1 restores the three copies. Read once per process.
bool multiway_input_copy_enabled() {
    namespace opt = optimisation;
    const auto request = runtime_cached([] {
        opt::Source source = opt::Builtin;
        const bool on = mlsmr_env_enabled("XHDFE_MULTIWAY_INPUT_COPY", false, &source);
        return opt::Switch{on, source};
    });
    opt::configure(opt::Feature::MultiwayInputCopy, request);
    return request;
}

void record_multiway_input_copy(bool copied, bool weighted, int copies) noexcept {
    namespace opt = optimisation;
    if (!opt::current) return;
    auto& row = (*opt::current)[opt::Feature::MultiwayInputCopy];
    if (weighted) {
        row.gate(false, "weights_require_scaling");
        row.fallback = opt::Baseline;
    } else if (copied) {
        row.state(opt::Off, "legacy_copy", opt::Baseline);
    } else {
        row.start();
        row.accept(row.effective.value_or(0.0));
    }
    if (copied) row.effective = row.effective.value_or(0.0) + copies;
}

// Phase timings on the cpu_profile channel (XHDFE_PROFILE_CPU=1).
struct OlsPhaseTimer {
    explicit OlsPhaseTimer(const char* label)
        : label_(label), start_(std::chrono::steady_clock::now()) {}
    ~OlsPhaseTimer() {
        if (ols_profile_enabled()) {
            std::fprintf(stderr, "cpu_profile label=%s ms=%g\n", label_,
                         1000.0 * std::chrono::duration<double>(
                                      std::chrono::steady_clock::now() - start_)
                                      .count());
        }
    }
    const char* label_;
    std::chrono::steady_clock::time_point start_;
};

struct KahanSum {
    long double sum = 0.0L;
    long double c = 0.0L;
    void add(long double value) {
        const long double y = value - c;
        const long double t = sum + y;
        c = (t - sum) - y;
        sum = t;
    }
};

inline int deterministic_ols_chunk_count(int n) {
    return deterministic_parallel_chunk_count(n);
}

inline int deterministic_ols_chunk_begin(int n, int chunk, int chunks) {
    return deterministic_parallel_chunk_begin(n, chunk, chunks);
}

inline int deterministic_ols_chunk_end(int n, int chunk, int chunks) {
    return deterministic_parallel_chunk_end(n, chunk, chunks);
}

class ObservedOlsRegion {
public:
    ObservedOlsRegion(ParallelWorkObserver* observer,
                      bool has_work,
                      int expected_team)
        : observer_(has_work ? observer : nullptr) {
        if (observer_ != nullptr) {
            observer_->begin_region(std::max(1, expected_team));
        }
    }

    ~ObservedOlsRegion() noexcept(false) {
        if (observer_ != nullptr) {
            observer_->end_region();
        }
    }

    void observe_work() const noexcept {
        if (observer_ != nullptr) {
            observer_->observe_work();
        }
    }

private:
    ParallelWorkObserver* observer_ = nullptr;
};

double weighted_sum_of_squares(const Eigen::VectorXd& values, const Eigen::VectorXd* weights) {
    const int n = static_cast<int>(values.size());
    if (n == 0) {
        return 0.0;
    }
    const double* v = values.data();
    KahanSum sum;
    if (!weights) {
        for (int i = 0; i < n; ++i) {
            const long double vi = static_cast<long double>(v[i]);
            sum.add(vi * vi);
        }
        return static_cast<double>(sum.sum);
    }
    const double* w = weights->data();
    for (int i = 0; i < n; ++i) {
        const long double vi = static_cast<long double>(v[i]);
        sum.add(vi * vi * static_cast<long double>(w[i]));
    }
    return static_cast<double>(sum.sum);
}

double weighted_sum_of_squares_with_n1(
    const Eigen::VectorXd& y,
    const Eigen::Ref<const Eigen::MatrixXd>& score_design,
    const Eigen::Ref<const Eigen::MatrixXd>* actual_design,
    const Eigen::VectorXd& coefficients,
    const Eigen::VectorXd& residuals,
    const Eigen::VectorXd* weights,
    N1NormalChunk& evidence) {
    const int n = static_cast<int>(residuals.size());
    const int p = static_cast<int>(score_design.cols());
    KahanSum sum;
    for (int i = 0; i < n; ++i) {
        const double u = residuals[i];
        const double w = weights ? (*weights)[i] : 1.0;
        const long double u_wide = static_cast<long double>(u);
        sum.add(u_wide * u_wide * static_cast<long double>(w));
        evidence.add(
            y[i], u, w, p,
            [&](int j) { return score_design(i, j); },
            [&](int j) {
                return actual_design ? (*actual_design)(i, j)
                                     : score_design(i, j);
            },
            [&](int j) { return coefficients[j]; });
    }
    return static_cast<double>(sum.sum);
}

double normal_cdf(double x) {
    return 0.5 * std::erfc(-x * M_SQRT1_2);
}



struct OlsInferenceRangeError:std::runtime_error {
    explicit OlsInferenceRangeError(const char* reason):std::runtime_error(
        std::string("OLS inference numerical range could not be preserved: ")+reason+
        "; no estimates returned") {}
};

bool inference_nonzero(double value) {
    return (ieee_bits_detail::bits(value)&0x7fffffffffffffffULL)!=0;
}

bool inference_nonzero(const OlsWide& value) {
    return inference_nonzero(value.hi) || inference_nonzero(value.lo);
}

bool inference_bad_product(double value) {
    return !ieee_finite(value) || std::abs(value)<std::numeric_limits<double>::min();
}

// Mark small totals for adaptive range inspection: subnormal summands can
// hide in a normal total. Crossing this margin alone never rejects a fit.
double inference_meat_floor(int rows) {
    return (std::numeric_limits<double>::min()*std::max(1,rows))/
        std::numeric_limits<double>::epsilon();
}

bool inference_score_term_risk(double weight,double residual,double x,bool squared,bool frequency) {
    if (!(weight>0) || !inference_nonzero(residual) || !inference_nonzero(x)) return false;
    int lower=0,upper=0;
    auto include=[&](double value,int copies) {
        const int stored=static_cast<int>((ieee_bits_detail::bits(value)>>52)&0x7ff);
        const int low=stored ? stored-1023 : -1074,high=stored ? stored-1023 : -1023;
        lower+=copies*std::min(0,low);upper+=copies*std::max(0,high+1);
    };
    include(weight,squared ? (frequency ? 1 : 2) : 1);
    include(residual,squared ? 2 : 1);include(x,squared ? 2 : 1);
    return lower<-1022 || upper>=1024;
}

bool inference_score_present(const Eigen::Ref<const Eigen::MatrixXd>& X,
    const Eigen::VectorXd& residuals,const Eigen::VectorXd* weights,
    const Eigen::VectorXi* clusters,int column,bool inspect_range=false,bool frequency=false) {
    const int n=static_cast<int>(X.rows());
    if (!clusters) {
        for (int row=0;row<n;++row)
            if ((!weights || (*weights)[row]>0) && inference_nonzero(residuals[row]) &&
                (column<0 || inference_nonzero(X(row,column)))) {
                if (!inspect_range || inference_score_term_risk(weights ? (*weights)[row] : 1.0,
                    residuals[row],column<0 ? 1.0 : X(row,column),true,frequency)) return true;
            }
        return false;
    }
    // Only suspect zero columns reach this scan. One exact accumulator per
    // group preserves cancellation without allocating one per cluster.
    bool sorted=true;
    for (int row=1;row<n;++row) sorted=sorted && (*clusters)[row]>=(*clusters)[row-1];
    std::vector<int> order;
    if (!sorted) {
        order.resize(n);std::iota(order.begin(),order.end(),0);
        std::sort(order.begin(),order.end(),[&](int a,int b) {
            return (*clusters)[a]<(*clusters)[b] || ((*clusters)[a]==(*clusters)[b] && a<b);
        });
    }
    auto row_at=[&](int i) {return order.empty() ? i : order[i];};
    for (int begin=0;begin<n;) {
        const int id=(*clusters)[row_at(begin)];ExactBinaryProducts<> score;
        int end=begin;bool product_risk=false;
        do {
            const int row=row_at(end++);
            score.add_product(std::array<double,3>{weights ? (*weights)[row] : 1.0,
                residuals[row],column<0 ? 1.0 : X(row,column)});
            if (inspect_range) product_risk=product_risk || inference_score_term_risk(
                weights ? (*weights)[row] : 1.0,residuals[row],column<0 ? 1.0 : X(row,column),false,false);
        } while (end<n && (*clusters)[row_at(end)]==id);
        if (!score.valid()) return true;
        if (!score.exactly_zero()) {
            if (!inspect_range || product_risk) return true;
            const auto interval=score.interval();
            const long double lower=std::min(std::abs(interval.first),std::abs(interval.second));
            const long double upper=std::max(std::abs(interval.first),std::abs(interval.second));
            if (!(lower>=0x1p-511L) || !(upper<0x1p512L)) return true;
        }
        begin=end;
    }
    return false;
}

template<class Derived>
bool inference_meat_needs_wide(const Eigen::MatrixBase<Derived>& meat,
    const Eigen::Ref<const Eigen::MatrixXd>& X,const Eigen::VectorXd& residuals,
    const Eigen::VectorXd* weights,const Eigen::VectorXi* clusters,bool scale_loss=false,bool frequency=false,
    bool implicit_ones=false,bool judge_terms=false) {
    const double floor=inference_meat_floor(static_cast<int>(X.rows()));
    bool positive=false;
    for (int j=0;j<meat.rows();++j) {
        const double diagonal=meat(j,j);
        if (!ieee_finite(diagonal) || diagonal<0) return true;
        // L3.1-C, C2: the meat's last column may be a column of ones that X does not
        // hold; inference_score_present reads column -1 as ones.
        const int column=(implicit_ones && j==X.cols()) ? -1 : j;
        if (inference_nonzero(diagonal)) {
            positive=true;
            if (diagonal<floor && inference_score_present(X,residuals,weights,clusters,column,true,frequency)) return true;
        }
        else if (inference_score_present(X,residuals,weights,clusters,column)) return true;
    }
    // All-zero meat is safe only after each column's exact support/cancellation
    // check. A lost scalar on an irrelevant row must not revoke that zero.
    if (!scale_loss || !positive) return false;
    if (!judge_terms) return true;
    // A weighted residual below the normal range is out by less than DBL_MIN, and
    // the largest weighted regressor of the column bounds what that moves.
    const double heaviest=weights ? weights->maxCoeff() : 1.0;
    for (int j=0;j<meat.rows();++j) {
        const double largest=(implicit_ones && j==X.cols()) ? 1.0 : X.col(j).cwiseAbs().maxCoeff();
        if (inference_nonzero(meat(j,j)) && !(meat(j,j)>=floor*std::max(1.0,largest*largest*heaviest))) return true;
    }
    return false;
}

void require_cluster_auxiliary_range(double u2,const Eigen::Ref<const Eigen::MatrixXd>& X,
    const Eigen::VectorXd& residuals,const Eigen::VectorXd* weights,const Eigen::VectorXi& clusters) {
    if (!ieee_finite(u2) || u2<0 ||
        (inference_nonzero(u2) && u2<inference_meat_floor(static_cast<int>(X.rows())) &&
            inference_score_present(X,residuals,weights,&clusters,-1,true)) ||
        (!inference_nonzero(u2) && inference_score_present(X,residuals,weights,&clusters,-1)))
        throw OlsInferenceRangeError("cluster residual-total square lost range");
}

// Tiny/huge off-diagonal operands can lose range in B*M or (B*M)*B even
// when the resulting diagonal is finite. Only the small matrices are read.
template<class Bread,class Meat>
bool inference_sandwich_needs_wide(const Eigen::MatrixBase<Bread>& bread,
    const Eigen::MatrixBase<Meat>& meat) {
    int low_b=2048,high_b=-2048,low_m=2048,high_m=-2048;
    auto inspect=[](double value,int& low,int& high) {
        if (!ieee_finite(value)) return false;
        if (inference_nonzero(value)) {
            const int stored=static_cast<int>((ieee_bits_detail::bits(value)>>52)&0x7ff);
            low=std::min(low,stored ? stored-1023 : -1074);
            high=std::max(high,stored ? stored-1023 : -1023);
        }
        return true;
    };
    for (int j=0;j<bread.rows();++j) for (int k=0;k<bread.cols();++k)
        if (!inspect(bread(j,k),low_b,high_b) || !inspect(meat(j,k),low_m,high_m)) return true;
    if (high_m==-2048) return false;
    if (high_b==-2048) return true;
    int margin=3;for (int size=std::max(1,static_cast<int>(bread.rows()))-1;size;size>>=1) ++margin;
    return low_b+low_m<-1022 || 2*low_b+low_m<-1022 ||
        high_b+high_m+margin>=1024 || 2*high_b+high_m+2*margin>=1024;
}

OlsWide wide_inference_product(const OlsWide& a,const OlsWide& b,bool& loss) {
    const OlsWide value=a*b;
    loss=loss || !value.finite() ||
        (inference_nonzero(a) && inference_nonzero(b) && inference_bad_product(value.value()));
    return value;
}

OlsWide wide_inference_add(const OlsWide& a,const OlsWide& b,bool& loss) {
    const OlsWide value=a+b;
    if (!value.finite()) loss=true;
    else if (inference_bad_product(value.value()) && (inference_nonzero(a) || inference_nonzero(b))) {
        ExactBinaryProducts<> exact;
        for (double part:{a.hi,a.lo,b.hi,b.lo}) exact.add_product(std::array<double,1>{part});
        if (!exact.valid() || !exact.exactly_zero()) loss=true;
    }
    return value;
}

// The terms of a total. The wide route scales every coordinate and the response
// to at most one, so a term that falls below the normal range moves its total by
// less than the smallest normal number: it is not a loss by itself, it asks for
// the check of the totals it enters. A value that is not finite is a loss.
struct WideTermRange {
    bool loss=false,small=false;
    OlsWide product(const OlsWide& a,const OlsWide& b) {
        const OlsWide value=a*b;
        if (!value.finite()) loss=true;
        else if (inference_nonzero(a) && inference_nonzero(b) && inference_bad_product(value.value())) small=true;
        return value;
    }
    OlsWide sum(const OlsWide& a,const OlsWide& b) {
        bool lost=false;const OlsWide value=wide_inference_add(a,b,lost);
        if (!value.finite()) loss=true;
        else if (lost) small=true;
        return value;
    }
};

OlsWide checked_inference_product(const OlsWide& a,const OlsWide& b) {
    bool loss=false;const auto value=wide_inference_product(a,b,loss);
    if (loss) throw OlsInferenceRangeError("wide inference product underflow/overflow");
    return value;
}

OlsWide checked_inference_add(const OlsWide& a,const OlsWide& b) {
    bool loss=false;const auto value=wide_inference_add(a,b,loss);
    if (loss) throw OlsInferenceRangeError("wide inference sum lost a nonzero value");
    return value;
}

template<class Derived>
bool normal_equations_need_wide(const Eigen::MatrixBase<Derived>& gram) {
    const int p=static_cast<int>(gram.rows());Eigen::VectorXd scale(p);
    for(int j=0;j<p;++j) {
        if(!ieee_finite(gram(j,j)) || !(gram(j,j)>0)) return true;
        scale[j]=std::sqrt(gram(j,j));
    }
    if(p<2) return false;
    Eigen::MatrixXd normalized=gram;
    normalized.array().colwise()/=scale.array();
    normalized.array().rowwise()/=scale.transpose().array();
    if(!ieee_all_finite(normalized)) return true;
    Eigen::LDLT<Eigen::MatrixXd> factor(normalized);
    if(factor.info()!=Eigen::Success || !factor.isPositive()) return true;
    if(!ieee_all_finite(factor.vectorD()) ||
       (factor.vectorD().array()<=0.0).any()) return true;
    const double reciprocal=factor.rcond();
    // Solver selection only: no rank, estimator or convergence target changes.
    return !ieee_finite(reciprocal) || reciprocal<1e-8;
}

struct OlsResponseOriginShift;

OlsResult run_ols_wide(const Eigen::VectorXd& y,const Eigen::Ref<const Eigen::MatrixXd>& X,
    const Eigen::VectorXd* weights,const Eigen::VectorXi* cluster,
    const std::vector<Eigen::VectorXi>* multiway,StandardErrorType se_type,
    double tss,double within_tss,double n_effective,bool frequency,
    const Eigen::Ref<const Eigen::MatrixXd>* residual_design,ParallelWorkObserver* observer,
    ClusterDofMethod g_df=ClusterDofMethod::Min,bool g_adj=true,
    const Eigen::MatrixXd* score_low=nullptr,
    const Eigen::VectorXd* normalization_means=nullptr,
    Eigen::VectorXd* intercept_covariance=nullptr,
    OlsWideCovariance* covariance_wide=nullptr,
    DkraayInfluences* dkraay_influences=nullptr,
    const OlsResponseOriginShift* response_shift=nullptr);

constexpr double kOlsOriginShiftBand = 0x1p-13;

struct OlsOriginShift {
    int constant = -1;
    Eigen::VectorXd origins;
};

struct OlsResponseOriginShift {
    OlsOriginShift design;
    double response;
};

template<class Derived>
std::optional<OlsOriginShift> find_ols_origin_shift(
    const Eigen::MatrixBase<Derived>& gram,
    const Eigen::Ref<const Eigen::MatrixXd>& X) {
    const int n = static_cast<int>(X.rows()), p = static_cast<int>(X.cols());
    if (n == 0 || p < 2) return std::nullopt;
    int constant = -1;
    for (int j = 0; j < p; ++j) {
        if (X(0,j) == 1.0 && X(n-1,j) == 1.0 && (X.col(j).array() == 1.0).all()) {
            constant = j;
            break;
        }
    }
    if (constant < 0 || !(gram(constant,constant) > 0.0)) return std::nullopt;
    OlsOriginShift shift{constant, Eigen::VectorXd::Zero(p)};
    bool needed = false;
    for (int j = 0; j < p; ++j) {
        if (j == constant || !(gram(j,j) > 0.0)) continue;
        const double correlation = std::abs(gram(j,constant)) /
            std::sqrt(gram(j,j)) / std::sqrt(gram(constant,constant));
        const double origin = gram(j,constant) / gram(constant,constant);
        // Arithmetic dispatch only, using the existing IV Gram band.
        if (ieee_finite(correlation) && ieee_finite(origin) && origin != 0.0 &&
            1.0 - correlation * correlation <= kOlsOriginShiftBand) {
            shift.origins[j] = origin;
            needed = true;
        }
    }
    return needed ? std::optional<OlsOriginShift>(std::move(shift)) : std::nullopt;
}

OlsResult run_ols_origin_shifted(
    const OlsOriginShift& shift,
    const Eigen::VectorXd& y, const Eigen::Ref<const Eigen::MatrixXd>& X,
    const Eigen::VectorXd* weights, const Eigen::VectorXi* cluster,
    const std::vector<Eigen::VectorXi>* multiway, StandardErrorType se_type,
    double tss, double within_tss, double n_effective, bool frequency,
    const Eigen::Ref<const Eigen::MatrixXd>* residual_design,
    bool explicit_threads, ParallelWorkObserver* observer,
    ClusterDofMethod g_df = ClusterDofMethod::Min, bool g_adj = true,
    ClusterPasses* passes = nullptr) {
    Eigen::MatrixXd shifted = X, actual;
    if (residual_design) actual = *residual_design;
    auto subtract_origins = [&](Eigen::MatrixXd& matrix) {
        for (int j = 0; j < matrix.cols(); ++j) {
            if (shift.origins[j] == 0.0) continue;
            const OlsWide origin(shift.origins[j]);
            for (int i = 0; i < matrix.rows(); ++i) {
                const OlsWide value = OlsWide(matrix(i,j)) - origin;
                if (!value.finite() || value.lo != 0.0) return false;
                matrix(i,j) = value.hi;
            }
        }
        return true;
    };
    if (!subtract_origins(shifted) || (residual_design && !subtract_origins(actual))) {
        return run_ols_wide(y,X,weights,cluster,multiway,se_type,tss,within_tss,
                            n_effective,frequency,residual_design,observer,g_df,g_adj);
    }
    std::optional<Eigen::Ref<const Eigen::MatrixXd>> actual_ref;
    if (residual_design) actual_ref.emplace(actual);
    // Phase 5b: the same carrier and the same cluster list through the recursion;
    // the wide fallback above produces nothing.
    OlsResult result = multiway
        ? run_ols_multiway_with_score_low(y,shifted,weights,multiway,se_type,
            tss,within_tss,g_df,g_adj,n_effective,actual_ref ? &*actual_ref : nullptr,
            explicit_threads,observer,nullptr,nullptr,nullptr,nullptr,passes)
        : run_ols_with_score_low(y,shifted,weights,cluster,se_type,tss,within_tss,
            n_effective,frequency,actual_ref ? &*actual_ref : nullptr,
            explicit_threads,observer,nullptr);

    const int p = static_cast<int>(X.cols()), c = shift.constant;
    OlsWide intercept(result.coefficients[c]);
    for (int j = 0; j < p; ++j)
        intercept -= OlsWide(shift.origins[j]) * OlsWide(result.coefficients[j]);
    result.coefficients[c] = intercept.value();
    // A congruence in the small coefficient space, retaining cancellation.
    auto restore_covariance = [&](Eigen::MatrixXd& matrix) {
        std::vector<OlsWide> row(static_cast<std::size_t>(p)), column(static_cast<std::size_t>(p));
        for (int j = 0; j < p; ++j) {
            row[j] = OlsWide(matrix(c,j));
            column[j] = OlsWide(matrix(j,c));
            for (int k = 0; k < p; ++k) {
                row[j] -= OlsWide(shift.origins[k]) * OlsWide(matrix(k,j));
                column[j] -= OlsWide(matrix(j,k)) * OlsWide(shift.origins[k]);
            }
        }
        OlsWide diagonal = row[c];
        for (int j = 0; j < p; ++j)
            diagonal -= row[j] * OlsWide(shift.origins[j]);
        for (int j = 0; j < p; ++j) {
            matrix(c,j) = row[j].value();
            matrix(j,c) = column[j].value();
        }
        matrix(c,c) = diagonal.value();
    };
    restore_covariance(result.xtx_inv);
    restore_covariance(result.covariance);
    if (result.cluster_ux.size() == p) {
        for (int j = 0; j < p; ++j)
            result.cluster_ux[j] = (OlsWide(result.cluster_ux[j]) +
                OlsWide(shift.origins[j]) * OlsWide(result.cluster_u2)).value();
    }
    if (!ieee_all_finite(result.coefficients) || !ieee_all_finite(result.covariance) ||
        !ieee_all_finite(result.xtx_inv))
        throw OlsInferenceRangeError("OLS origin transformation exceeded its numerical range");
    result.std_errors = result.covariance.diagonal().array().cwiseMax(0.0).sqrt();
    constexpr double z = 1.959963984540054;
    for (int j = 0; j < p; ++j) {
        const double se = result.std_errors[j], b = result.coefficients[j];
        result.tvalues[j] = se > 0.0 ? b / se : 0.0;
        result.pvalues[j] = se > 0.0 ? 2 * (1 - normal_cdf(std::abs(result.tvalues[j]))) : 1.0;
        result.conf_int(j,0) = b - z * se;
        result.conf_int(j,1) = b + z * se;
    }
    return result;
}

// Use an observed origin, with a deterministic tie break across rows and chunks.
double nearer_ols_origin(double candidate, double current, double mean) {
    const double distance = std::abs(candidate - mean);
    const double current_distance = std::abs(current - mean);
    return (distance < current_distance ||
            (distance == current_distance && candidate < current)) ? candidate : current;
}

double nearest_ols_origin(const double* values, int begin, int end, double mean) {
    double origin = values[begin];
    for (int i = begin + 1; i < end; ++i)
        origin = nearer_ols_origin(values[i], origin, mean);
    return origin;
}

bool exact_ols_translation(const double* values, int begin, int end, double origin) {
    const auto subnormal = [](double value) {
        const auto bits = ieee_bits_detail::bits(value);
        return (bits & ieee_bits_detail::kExponentMask) == 0 &&
               (bits & ieee_bits_detail::kFractionMask) != 0;
    };
    if (subnormal(origin)) return false;
    if (origin == 0.0) return true;
    for (int i = begin; i < end; ++i) {
        const OlsWide value = OlsWide::pair(values[i], -origin);
        if (!value.finite() || inference_nonzero(value.lo) || subnormal(values[i]) ||
            subnormal(value.hi) || (!inference_nonzero(value.hi) && values[i] != origin))
            return false;
    }
    return true;
}

std::optional<OlsResult> try_ols_response_origin_shift(
    OlsOriginShift shift, const Eigen::VectorXd& y,
    const Eigen::Ref<const Eigen::MatrixXd>& X, double response_mean,
    double tss, double within_tss, double n_effective, StandardErrorType se_type,
    const Eigen::VectorXi* cluster, const std::vector<Eigen::VectorXi>* multiway,
    ClusterDofMethod g_df, bool g_adj, ParallelWorkObserver* observer) {
    const int n = static_cast<int>(X.rows()), p = static_cast<int>(X.cols());
    if (p > 8 || n <= p || n1_capture_active) return std::nullopt;
    const double rms = std::sqrt(tss) / std::sqrt(static_cast<double>(n));
    // rms² / (rms² + mean²) <= kOlsOriginShiftBand, without squaring the mean.
    if (!ieee_finite(response_mean) || response_mean == 0.0 || !ieee_finite(rms) ||
        rms > std::abs(response_mean) *
                  std::sqrt(kOlsOriginShiftBand / (1.0 - kOlsOriginShiftBand))) {
        return std::nullopt;
    }

    double response_origin = response_mean;
    const int chunks = deterministic_ols_chunk_count(n);
    Eigen::MatrixXd nearest(p + 1, chunks);
    int exact = 1;
    int threads = 1;
#ifdef HDFE_USE_OPENMP
    threads = std::max(1, omp_get_max_threads());
#endif
    {
        ObservedOlsRegion observed(observer, chunks > 0, threads);
#ifdef HDFE_USE_OPENMP
#pragma omp parallel num_threads(threads) reduction(&:exact)
#endif
        {
#ifdef HDFE_USE_OPENMP
#pragma omp for schedule(static)
#endif
            for (int chunk = 0; chunk < chunks; ++chunk) {
                observed.observe_work();
                const int begin = deterministic_ols_chunk_begin(n, chunk, chunks);
                const int end = deterministic_ols_chunk_end(n, chunk, chunks);
                for (int j = 0; j < p; ++j) {
                    if (shift.origins[j] != 0.0)
                        nearest(j, chunk) =
                            nearest_ols_origin(X.col(j).data(), begin, end, shift.origins[j]);
                }
                nearest(p, chunk) = nearest_ols_origin(y.data(), begin, end, response_mean);
            }
#ifdef HDFE_USE_OPENMP
#pragma omp single
#endif
            {
                for (int j = 0; j < p; ++j) {
                    const double mean = shift.origins[j];
                    if (mean == 0.0) continue;
                    double origin = nearest(j, 0);
                    for (int chunk = 1; chunk < chunks; ++chunk)
                        origin = nearer_ols_origin(nearest(j, chunk), origin, mean);
                    shift.origins[j] = origin;
                }
                response_origin = nearest(p, 0);
                for (int chunk = 1; chunk < chunks; ++chunk)
                    response_origin = nearer_ols_origin(nearest(p, chunk), response_origin, response_mean);
            }
#ifdef HDFE_USE_OPENMP
#pragma omp for schedule(static)
#endif
            for (int chunk = 0; chunk < chunks; ++chunk) {
                const int begin = deterministic_ols_chunk_begin(n, chunk, chunks);
                const int end = deterministic_ols_chunk_end(n, chunk, chunks);
                for (int j = 0; j < p; ++j)
                    exact &= exact_ols_translation(X.col(j).data(), begin, end, shift.origins[j]);
                exact &= exact_ols_translation(y.data(), begin, end, response_origin);
            }
        }
    }
    if (!exact) return std::nullopt;
    const OlsResponseOriginShift origins{std::move(shift), response_origin};
    try {
        // Restore the constant before rounding the slope coefficients. A one-ULP
        // slope error multiplied by the original regressor level can otherwise
        // dominate the constant even with exact centring and an accurate fit.
        return run_ols_wide(y,X,nullptr,cluster,multiway,se_type,tss,within_tss,n_effective,
            false,nullptr,observer,g_df,g_adj,nullptr,nullptr,nullptr,nullptr,nullptr,&origins);
    } catch (const std::runtime_error&) {
        // A declined arithmetic route leaves the normal OLS path and its errors intact.
        return std::nullopt;
    }
}

template <int P>
OlsResult run_ols_fast_impl(const Eigen::VectorXd& y,
                            const Eigen::Ref<const Eigen::MatrixXd>& X,
                            const Eigen::VectorXd* weights,
                            StandardErrorType se_type,
                            double total_sum_squares,
                            double within_sum_squares,
                            double n_effective,
                            bool weights_are_frequencies,
                            ParallelWorkObserver* parallel_observer) {
    static_assert(P > 0, "P must be positive");
    if (se_type == StandardErrorType::Cluster) {
        throw std::runtime_error("run_ols_fast_impl does not support clustered inference");
    }
    const int n = static_cast<int>(y.size());
    if (X.rows() != n || X.cols() != P) {
        throw std::runtime_error("run_ols_fast_impl called with inconsistent dimensions");
    }

    const double* y_ptr = y.data();
    const double* w_ptr = weights ? weights->data() : nullptr;
    const Eigen::Index x_rows = X.rows();
    const double* x_ptrs[P];
    for (int j = 0; j < P; ++j) {
        x_ptrs[j] = X.data() + static_cast<Eigen::Index>(j) * x_rows;
    }

    int threads = 1;
#ifdef HDFE_USE_OPENMP
    threads = std::max(1, omp_get_max_threads());
#endif

    using MatPP = Eigen::Matrix<double, P, P>;
    using VecP = Eigen::Matrix<double, P, 1>;

    const int chunks = deterministic_ols_chunk_count(n);
    std::vector<MatPP> xtx_tls(static_cast<std::size_t>(chunks), MatPP::Zero());
    std::vector<VecP> xty_tls(static_cast<std::size_t>(chunks), VecP::Zero());

    {
        ObservedOlsRegion observed(
            parallel_observer, chunks > 0, threads);
#ifdef HDFE_USE_OPENMP
#pragma omp parallel for schedule(static) num_threads(threads)
#endif
        for (int chunk = 0; chunk < chunks; ++chunk) {
            observed.observe_work();
            MatPP& xtx_local = xtx_tls[static_cast<std::size_t>(chunk)];
            VecP& xty_local = xty_tls[static_cast<std::size_t>(chunk)];
            const int begin = deterministic_ols_chunk_begin(n, chunk, chunks);
            const int end = deterministic_ols_chunk_end(n, chunk, chunks);
            for (int i = begin; i < end; ++i) {
                const double w = w_ptr ? w_ptr[i] : 1.0;
                const double yi = y_ptr[i];
                double xvals[P];
                for (int j = 0; j < P; ++j) {
                    xvals[j] = x_ptrs[j][i];
                }
                for (int j = 0; j < P; ++j) {
                    xty_local(j) += w * xvals[j] * yi;
                    for (int k = 0; k <= j; ++k) {
                        xtx_local(j, k) += w * xvals[j] * xvals[k];
                    }
                }
            }
        }
    }

    MatPP xtx = MatPP::Zero();
    VecP xty = VecP::Zero();
    for (int chunk = 0; chunk < chunks; ++chunk) {
        xtx.noalias() += xtx_tls[static_cast<std::size_t>(chunk)];
        xty.noalias() += xty_tls[static_cast<std::size_t>(chunk)];
    }
    for (int j = 0; j < P; ++j) {
        for (int k = j + 1; k < P; ++k) {
            xtx(j, k) = xtx(k, j);
        }
    }

    if (auto shift = find_ols_origin_shift(xtx, X))
        return run_ols_origin_shifted(*shift,y,X,weights,nullptr,nullptr,se_type,
            total_sum_squares,within_sum_squares,n_effective,weights_are_frequencies,
            nullptr,false,parallel_observer);
    if(normal_equations_need_wide(xtx))
        return run_ols_wide(y,X,weights,nullptr,nullptr,se_type,total_sum_squares,
            within_sum_squares,n_effective,weights_are_frequencies,nullptr,parallel_observer);
    Eigen::LDLT<MatPP> solver;
    solver.compute(xtx);
    if (solver.info() != Eigen::Success) {
        throw std::runtime_error("Failed to factorize X'X; matrix may be singular");
    }
    VecP beta = solver.solve(xty);
    MatPP xtx_inv = solver.solve(MatPP::Identity());

    Eigen::VectorXd residuals(n);
    double* resid_ptr = residuals.data();
    std::shared_ptr<N1NormalEvidence> n1_normal;
    if (n1_capture_active) {
        n1_normal = std::make_shared<N1NormalEvidence>(chunks, P);
    }

    std::vector<long double> rss_tls(static_cast<std::size_t>(chunks), 0.0L);
    std::atomic<bool> inference_scale_loss{false};
    std::vector<MatPP> meat_tls;
    if (se_type == StandardErrorType::Robust) {
        meat_tls.assign(static_cast<std::size_t>(chunks), MatPP::Zero());
    }

    {
        ObservedOlsRegion observed(
            parallel_observer, chunks > 0, threads);
#ifdef HDFE_USE_OPENMP
#pragma omp parallel for schedule(static) num_threads(threads)
#endif
        for (int chunk = 0; chunk < chunks; ++chunk) {
            observed.observe_work();
            N1NormalChunk* n1_chunk =
                n1_normal ? &n1_normal->chunks[static_cast<std::size_t>(chunk)]
                          : nullptr;
            KahanSum rss_local;
            MatPP meat_local = MatPP::Zero();
            const int begin = deterministic_ols_chunk_begin(n, chunk, chunks);
            const int end = deterministic_ols_chunk_end(n, chunk, chunks);
            for (int i = begin; i < end; ++i) {
                double xvals[P];
                for (int j = 0; j < P; ++j) {
                    xvals[j] = x_ptrs[j][i];
                }
                double fitted = 0.0;
                for (int j = 0; j < P; ++j) {
                    fitted += xvals[j] * beta(j);
                }
                const double u = y_ptr[i] - fitted;
                resid_ptr[i] = u;

                const double w = w_ptr ? w_ptr[i] : 1.0;
                rss_local.add(static_cast<long double>(w) *
                              static_cast<long double>(u) * static_cast<long double>(u));
                if (n1_chunk) {
                    n1_chunk->add(
                        y_ptr[i], u, w, P,
                        [&](int j) { return xvals[j]; },
                        [&](int j) { return xvals[j]; },
                        [&](int j) { return beta(j); });
                }

                if (se_type == StandardErrorType::Robust) {
                    // fweight: replication semantics -> linear w in the robust meat;
                    // aweight/pweight: w^2 (matches Stata/areg/reghdfe).
                    const double w2 =
                        w_ptr ? (weights_are_frequencies ? w : (w * w)) : 1.0;
                    const double scale = w2 * u * u;
                    if (inference_nonzero(u) && w>0 && inference_bad_product(scale))
                        for (int j=0;j<P;++j) if (inference_nonzero(xvals[j])) {
                            inference_scale_loss.store(true,std::memory_order_relaxed);break;
                        }
                    for (int j = 0; j < P; ++j) {
                        for (int k = 0; k <= j; ++k) {
                            meat_local(j, k) += scale * xvals[j] * xvals[k];
                        }
                    }
                }
            }

            rss_tls[static_cast<std::size_t>(chunk)] = rss_local.sum;
            if (se_type == StandardErrorType::Robust) {
                meat_tls[static_cast<std::size_t>(chunk)] = std::move(meat_local);
            }
        }
    }

    long double rss = 0.0L;
    for (long double v : rss_tls) {
        rss += v;
    }
    const double rss_d = static_cast<double>(rss);

    MatPP meat = MatPP::Zero();
    if (se_type == StandardErrorType::Robust) {
        for (int chunk = 0; chunk < chunks; ++chunk) {
            meat.noalias() += meat_tls[static_cast<std::size_t>(chunk)];
        }
        for (int j = 0; j < P; ++j) {
            for (int k = j + 1; k < P; ++k) {
                meat(j, k) = meat(k, j);
            }
        }
    }

    if (se_type==StandardErrorType::Robust &&
        (inference_meat_needs_wide(meat,X,residuals,weights,nullptr,
             inference_scale_loss.load(std::memory_order_relaxed),weights_are_frequencies) ||
         inference_sandwich_needs_wide(xtx_inv,meat))) {
        n1_normal.reset();
        return run_ols_wide(y,X,weights,nullptr,nullptr,se_type,total_sum_squares,
            within_sum_squares,n_effective,weights_are_frequencies,nullptr,parallel_observer);
    }

    const double df_resid = std::max(0.0, n_effective - static_cast<double>(P));
    const double sigma2 = (df_resid > 0.0) ? rss_d / df_resid : 0.0;

    Eigen::MatrixXd covariance = Eigen::MatrixXd::Zero(P, P);
    if (se_type == StandardErrorType::Homoskedastic) {
        covariance = sigma2 * xtx_inv;
    } else {
        covariance = xtx_inv * meat * xtx_inv;
    }

    Eigen::VectorXd std_errors = covariance.diagonal().array().cwiseMax(0.0).sqrt();
    Eigen::VectorXd tvalues = Eigen::VectorXd::Zero(P);
    Eigen::VectorXd pvalues = Eigen::VectorXd::Zero(P);
    Eigen::MatrixXd conf_int(P, 2);
    constexpr double kZ = 1.959963984540054;
    for (int j = 0; j < P; ++j) {
        if (std_errors(j) > 0) {
            tvalues(j) = beta(j) / std_errors(j);
            const double tail = 1.0 - normal_cdf(std::abs(tvalues(j)));
            pvalues(j) = 2.0 * tail;
        } else {
            tvalues(j) = 0.0;
            pvalues(j) = 1.0;
        }
        conf_int(j, 0) = beta(j) - kZ * std_errors(j);
        conf_int(j, 1) = beta(j) + kZ * std_errors(j);
    }

    OlsResult result;
    result.coefficients = Eigen::VectorXd(beta);
    result.std_errors = std::move(std_errors);
    result.tvalues = std::move(tvalues);
    result.pvalues = std::move(pvalues);
    result.conf_int = std::move(conf_int);
    result.residuals = std::move(residuals);
    result.covariance = std::move(covariance);
    result.xtx_inv = std::move(xtx_inv);
    result.df_resid = df_resid;
    result.rss = rss_d;
    result.tss = total_sum_squares;
    result.within_tss = within_sum_squares;
    const double missing_r2 = std::numeric_limits<double>::quiet_NaN();
    result.r2 = (total_sum_squares > 0.0)
                    ? 1.0 - rss_d / total_sum_squares
                    : missing_r2;
    result.r2_within = (within_sum_squares > 0.0)
                           ? 1.0 - rss_d / within_sum_squares
                           : missing_r2;
    result.sigma2 = sigma2;
    result.nobs = n;
    result.n1_normal = std::move(n1_normal);
    return result;
}

template <int P>
OlsResult run_ols_fast_from_xtx_impl(const Eigen::VectorXd& y,
                                     const Eigen::Ref<const Eigen::MatrixXd>& X,
                                     const Eigen::VectorXd* weights,
                                     StandardErrorType se_type,
                                     double total_sum_squares,
                                     double within_sum_squares,
                                     const Eigen::Matrix<double, P, P>& xtx,
                                     const Eigen::Matrix<double, P, 1>& xty,
                                     double n_effective,
                                     bool weights_are_frequencies,
                                     ParallelWorkObserver* parallel_observer) {
    static_assert(P > 0, "P must be positive");
    if (se_type == StandardErrorType::Cluster) {
        throw std::runtime_error("run_ols_fast_from_xtx_impl does not support clustered inference");
    }
    const int n = static_cast<int>(y.size());
    if (X.rows() != n || X.cols() != P) {
        throw std::runtime_error("run_ols_fast_from_xtx_impl called with inconsistent dimensions");
    }

    const double* y_ptr = y.data();
    const double* w_ptr = weights ? weights->data() : nullptr;
    const Eigen::Index x_rows = X.rows();
    const double* x_ptrs[P];
    for (int j = 0; j < P; ++j) {
        x_ptrs[j] = X.data() + static_cast<Eigen::Index>(j) * x_rows;
    }

    Eigen::LDLT<Eigen::Matrix<double, P, P>> solver;
    solver.compute(xtx);
    if (solver.info() != Eigen::Success) {
        throw std::runtime_error("Failed to factorize X'X; matrix may be singular");
    }
    Eigen::Matrix<double, P, 1> beta = solver.solve(xty);
    Eigen::Matrix<double, P, P> xtx_inv =
        solver.solve(Eigen::Matrix<double, P, P>::Identity());

    Eigen::VectorXd residuals(n);
    double* resid_ptr = residuals.data();

    int threads = 1;
#ifdef HDFE_USE_OPENMP
    threads = std::max(1, omp_get_max_threads());
#endif

    const int chunks = deterministic_ols_chunk_count(n);
    std::shared_ptr<N1NormalEvidence> n1_normal;
    if (n1_capture_active) {
        n1_normal = std::make_shared<N1NormalEvidence>(chunks, P);
    }
    std::vector<long double> rss_tls(static_cast<std::size_t>(chunks), 0.0L);
    std::atomic<bool> inference_scale_loss{false};
    std::vector<Eigen::Matrix<double, P, P>> meat_tls;
    if (se_type == StandardErrorType::Robust) {
        meat_tls.assign(static_cast<std::size_t>(chunks),
                        Eigen::Matrix<double, P, P>::Zero());
    }

    {
        ObservedOlsRegion observed(
            parallel_observer, chunks > 0, threads);
#ifdef HDFE_USE_OPENMP
#pragma omp parallel for schedule(static) num_threads(threads)
#endif
        for (int chunk = 0; chunk < chunks; ++chunk) {
            observed.observe_work();
            N1NormalChunk* n1_chunk =
                n1_normal ? &n1_normal->chunks[static_cast<std::size_t>(chunk)]
                          : nullptr;
            KahanSum rss_local;
            Eigen::Matrix<double, P, P> meat_local =
                Eigen::Matrix<double, P, P>::Zero();
            const int begin = deterministic_ols_chunk_begin(n, chunk, chunks);
            const int end = deterministic_ols_chunk_end(n, chunk, chunks);
            for (int i = begin; i < end; ++i) {
                double xvals[P];
                for (int j = 0; j < P; ++j) {
                    xvals[j] = x_ptrs[j][i];
                }
                double fitted = 0.0;
                for (int j = 0; j < P; ++j) {
                    fitted += xvals[j] * beta(j);
                }
                const double u = y_ptr[i] - fitted;
                resid_ptr[i] = u;

                const double w = w_ptr ? w_ptr[i] : 1.0;
                rss_local.add(static_cast<long double>(w) *
                              static_cast<long double>(u) * static_cast<long double>(u));
                if (n1_chunk) {
                    n1_chunk->add(
                        y_ptr[i], u, w, P,
                        [&](int j) { return xvals[j]; },
                        [&](int j) { return xvals[j]; },
                        [&](int j) { return beta(j); });
                }

                if (se_type == StandardErrorType::Robust) {
                    // fweight: replication semantics -> linear w in the robust meat;
                    // aweight/pweight: w^2 (matches Stata/areg/reghdfe).
                    const double w2 =
                        w_ptr ? (weights_are_frequencies ? w : (w * w)) : 1.0;
                    const double scale = w2 * u * u;
                    if (inference_nonzero(u) && w>0 && inference_bad_product(scale))
                        for (int j=0;j<P;++j) if (inference_nonzero(xvals[j])) {
                            inference_scale_loss.store(true,std::memory_order_relaxed);break;
                        }
                    for (int j = 0; j < P; ++j) {
                        for (int k = 0; k <= j; ++k) {
                            meat_local(j, k) += scale * xvals[j] * xvals[k];
                        }
                    }
                }
            }

            rss_tls[static_cast<std::size_t>(chunk)] = rss_local.sum;
            if (se_type == StandardErrorType::Robust) {
                meat_tls[static_cast<std::size_t>(chunk)] = std::move(meat_local);
            }
        }
    }

    long double rss = 0.0L;
    for (long double v : rss_tls) {
        rss += v;
    }
    const double rss_d = static_cast<double>(rss);

    Eigen::Matrix<double, P, P> meat = Eigen::Matrix<double, P, P>::Zero();
    if (se_type == StandardErrorType::Robust) {
        for (int chunk = 0; chunk < chunks; ++chunk) {
            meat.noalias() += meat_tls[static_cast<std::size_t>(chunk)];
        }
        for (int j = 0; j < P; ++j) {
            for (int k = j + 1; k < P; ++k) {
                meat(j, k) = meat(k, j);
            }
        }
    }

    if (se_type==StandardErrorType::Robust &&
        (inference_meat_needs_wide(meat,X,residuals,weights,nullptr,
             inference_scale_loss.load(std::memory_order_relaxed),weights_are_frequencies) ||
         inference_sandwich_needs_wide(xtx_inv,meat))) {
        n1_normal.reset();
        return run_ols_wide(y,X,weights,nullptr,nullptr,se_type,total_sum_squares,
            within_sum_squares,n_effective,weights_are_frequencies,nullptr,parallel_observer);
    }

    const double df_resid = std::max(0.0, n_effective - static_cast<double>(P));
    const double sigma2 = (df_resid > 0.0) ? rss_d / df_resid : 0.0;

    Eigen::MatrixXd covariance = Eigen::MatrixXd::Zero(P, P);
    if (se_type == StandardErrorType::Homoskedastic) {
        covariance = sigma2 * xtx_inv;
    } else {
        covariance = xtx_inv * meat * xtx_inv;
    }

    Eigen::VectorXd std_errors = covariance.diagonal().array().cwiseMax(0.0).sqrt();
    Eigen::VectorXd tvalues = Eigen::VectorXd::Zero(P);
    Eigen::VectorXd pvalues = Eigen::VectorXd::Zero(P);
    Eigen::MatrixXd conf_int(P, 2);
    constexpr double kZ = 1.959963984540054;
    for (int j = 0; j < P; ++j) {
        if (std_errors(j) > 0) {
            tvalues(j) = beta(j) / std_errors(j);
            const double tail = 1.0 - normal_cdf(std::abs(tvalues(j)));
            pvalues(j) = 2.0 * tail;
        } else {
            tvalues(j) = 0.0;
            pvalues(j) = 1.0;
        }
        conf_int(j, 0) = beta(j) - kZ * std_errors(j);
        conf_int(j, 1) = beta(j) + kZ * std_errors(j);
    }

    OlsResult result;
    result.coefficients = Eigen::VectorXd(beta);
    result.std_errors = std::move(std_errors);
    result.tvalues = std::move(tvalues);
    result.pvalues = std::move(pvalues);
    result.conf_int = std::move(conf_int);
    result.residuals = std::move(residuals);
    result.covariance = std::move(covariance);
    result.xtx_inv = std::move(xtx_inv);
    result.df_resid = df_resid;
    result.rss = rss_d;
    result.tss = total_sum_squares;
    result.within_tss = within_sum_squares;
    const double missing_r2 = std::numeric_limits<double>::quiet_NaN();
    result.r2 = (total_sum_squares > 0.0)
                    ? 1.0 - rss_d / total_sum_squares
                    : missing_r2;
    result.r2_within = (within_sum_squares > 0.0)
                           ? 1.0 - rss_d / within_sum_squares
                           : missing_r2;
    result.sigma2 = sigma2;
    result.nobs = n;
    result.n1_normal = std::move(n1_normal);
    return result;
}

// C1 (perf/cpu-overheads-20261130), exact since 1dec2026: the meat, u_g'u_g and sum u_g score_g of the contiguous
// cluster path, with the former passes' bits in any design. The rows are split into the request-independent blocks
// of deterministic_ols_chunk_count(n); a block owns the clusters (runs: the identifiers are non-decreasing) that
// begin in it, reading past its end to finish the last one. On the team, a first pass counts each block's clusters
// and a second forms each cluster's score and u_g with the former passes' expressions (one thread, observation
// order), into one array in cluster order, written before it is read (no serial zero fill). The calling thread then
// sums the meat (rank updates), u_g^2 and u_g score_g in cluster order with the former passes' own operations. The
// earlier association by block partial sums moved V by up to 1.1e-7 relative in a nearly collinear design (Astra
// round 06), so the sums stay serial: what the team saves is the former passes' run bookkeeping and their serial
// stretches. Kept out of line so that the former passes compile as before.
struct FusedClusterMeat {
    Eigen::MatrixXd meat;  // lower triangle; the upper stays zero, as with the former rank updates
    Eigen::VectorXd ux;    // only when wanted
    double u2 = 0.0;
    int clusters = 0;
};

#if defined(_MSC_VER)
#define XHDFE_OLS_NOINLINE __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
#define XHDFE_OLS_NOINLINE __attribute__((noinline))
#else
#define XHDFE_OLS_NOINLINE
#endif

namespace {
// The first row of the first cluster that begins in [first, last), or last.
inline int first_owned_run(const int* cluster_ids, int first, int last) {
    int start = first;
    while (start < last && start > 0 && cluster_ids[start] == cluster_ids[start - 1]) {
        ++start;
    }
    return start;
}

// The square roots of `count` weights, from a row that is a multiple of eight. With AVX-512, Eigen 3.4 takes them from
// an estimate and two Newton steps (psqrt<Packet8d>), up to a unit in the last place away, and ends on the product of
// three factors, which GCC groups under -fassociative-math by the code around it: (w r) c up to 2.43.0, and (r c) w
// once scale_by_root_weights had it, which moved the last digits of V (24dec2026). Here the order is written down, and
// the last count % 8 roots are the scalar ones, as Eigen leaves them. Other targets keep Eigen's expression.
void root_weights(const double* weights, Eigen::Index count, double* root) {
#if defined(__GNUC__) && !defined(__clang__) && defined(EIGEN_VECTORIZE_AVX512) && EIGEN_FAST_MATH
    const Eigen::Index packets = count - count % 8;
    const __m512d three_halves = _mm512_set1_pd(1.5);
    for (Eigen::Index i = 0; i < packets; i += 8) {
        const __m512d w = _mm512_loadu_pd(weights + i);
        const __m512d half = _mm512_mul_pd(w, _mm512_set1_pd(-0.5));
        const __mmask8 tiny = _mm512_cmp_pd_mask(w, _mm512_set1_pd(std::numeric_limits<double>::min()), _CMP_LT_OQ) &
                              _mm512_cmp_pd_mask(w, _mm512_setzero_pd(), _CMP_GE_OQ);
        __m512d r = _mm512_rsqrt14_pd(w);
        r = _mm512_mul_pd(r, _mm512_fmadd_pd(half, _mm512_mul_pd(r, r), three_halves));
        const __m512d c = _mm512_fmadd_pd(half, _mm512_mul_pd(r, r), three_halves);
        __m512d value = _mm512_mul_pd(w, r);
        __asm__("" : "+v"(value));  // the compiler does not regroup what it cannot see
        _mm512_storeu_pd(root + i, _mm512_mask_mov_pd(_mm512_mul_pd(value, c), tiny, _mm512_setzero_pd()));
    }
    for (Eigen::Index i = packets; i < count; ++i) root[i] = std::sqrt(weights[i]);
#else
    Eigen::Map<Eigen::ArrayXd>(root, count) = Eigen::Map<const Eigen::ArrayXd>(weights, count).sqrt();
#endif
}

Eigen::VectorXd root_weights(const Eigen::VectorXd& weights) {
    Eigen::VectorXd root(weights.size());
    root_weights(weights.data(), weights.size(), root.data());
    return root;
}

// sqrt(w) and the columns of X times it, by blocks of rows on a team: each value is that of the serial expressions
// sqrt_weights = root_weights(w), WX = X and WX.col(j) *= sqrt_weights.
void scale_by_root_weights(const Eigen::VectorXd& weights, const Eigen::Ref<const Eigen::MatrixXd>& X, int threads,
                           ParallelWorkObserver* parallel_observer, Eigen::VectorXd& root, Eigen::MatrixXd& scaled) {
    constexpr Eigen::Index kRows = Eigen::Index(1) << 14;
    const Eigen::Index n = weights.size(), p = X.cols();
    const double* const x = X.data();
    const Eigen::Index stride = X.outerStride();
    root.resize(n);
    scaled.resize(n, p);
    double* const out = scaled.data();
    const Eigen::Index blocks = n / kRows + (n % kRows != 0);
    const int team = static_cast<int>(std::max<Eigen::Index>(1, std::min<Eigen::Index>(threads, blocks)));
    ObservedOlsRegion observed(parallel_observer, blocks > 0, team);
#ifdef HDFE_USE_OPENMP
#pragma omp parallel for schedule(static) num_threads(team)
#endif
    for (Eigen::Index block = 0; block < blocks; ++block) {
        observed.observe_work();
        const Eigen::Index first = block * kRows, count = std::min(kRows, n - first);
        root_weights(weights.data() + first, count, root.data() + first);
        for (Eigen::Index j = 0; j < p; ++j) {
            Eigen::Map<Eigen::ArrayXd>(out + j * n + first, count) =
                Eigen::Map<const Eigen::ArrayXd>(x + j * stride + first, count) * root.segment(first, count).array();
        }
    }
}

// The score and u_g of the cluster in rows [start, end), in observation order, with the former passes' expressions.
// The former passes and C1 both call this one out-of-line function, so they run the same instructions on every
// target: when each path had its own inlined copy, the compiler contracted u_g's weighted sum into an FMA in one and
// not in the other, and a weighted fit could differ in the last bit of V (Astra round 07, 1dec2026).
#if HDFE_LOCAL_CLUSTER_SCORES_ENABLED
// A two-column boundary repair passes a known width and no weights. Prevent
// GCC from cloning the routine and re-associating its sums across rows.
__attribute__((noipa))
#endif
XHDFE_OLS_NOINLINE void cluster_run_sums(const Eigen::Ref<const Eigen::MatrixXd>& WX,
                                         const Eigen::VectorXd& residuals, const Eigen::VectorXd* sqrt_weights,
                                         int start, int end, int p, double* score, double& u_sum,
                                         std::atomic<bool>& scale_loss) {
    double run_score[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double run_u_sum = 0.0;
    for (int obs = start; obs < end; ++obs) {
        const double scaled_u = sqrt_weights ? residuals(obs) * (*sqrt_weights)(obs) : residuals(obs);
        if (sqrt_weights && inference_nonzero(residuals(obs)) && inference_nonzero((*sqrt_weights)(obs)) &&
            inference_bad_product(scaled_u)) {
            scale_loss.store(true, std::memory_order_relaxed);
        }
        for (int j = 0; j < p; ++j) {
            run_score[j] += WX(obs, j) * scaled_u;
        }
        double u_score = scaled_u;
        if (sqrt_weights) {
            u_score *= (*sqrt_weights)(obs);
        }
        run_u_sum += u_score;
    }
    for (int j = 0; j < p; ++j) {
        score[j] = run_score[j];
    }
    u_sum = run_u_sum;
}

#if HDFE_MOMENT_KERNELS
// Whether the kernels of moment_kernels.hpp sum these scores: in reghdfe-comparable fits.
bool score_kernels(int p) {
    return p >= 1 && p <= moments::kColumns && ols_comparable_scope_active() && fused_passes_enabled();
}

// The columns of X as a kernel takes them.
struct ScoreColumns {
    const double* column[moments::kColumns];
    ScoreColumns(const Eigen::Ref<const Eigen::MatrixXd>& X, int p) {
        for (int j = 0; j < moments::kColumns; ++j) {
            column[j] = X.data() + static_cast<Eigen::Index>(std::min(j, p - 1)) * X.outerStride();
        }
    }
};

// The scores of a run of rows by the kernels. A run where a residual and the root of a weight multiply to something
// out of the normal range is summed again by the loops: false.
struct RunKernels {
    moments::RunSums plain = nullptr;
    moments::WeightedRunSums weighted = nullptr;
    ScoreColumns columns;
    const double* residuals;
    const double* root;

    RunKernels(const Eigen::Ref<const Eigen::MatrixXd>& WX, const Eigen::VectorXd& u, const Eigen::VectorXd* sqrt_weights, int p)
        : columns(WX, p), residuals(u.data()), root(sqrt_weights ? sqrt_weights->data() : nullptr) {
        if (!score_kernels(p)) return;
        if (root) weighted = moments::weighted_run_sums_of(p);
        else plain = moments::run_sums_of(p);
    }
    bool ready() const { return plain != nullptr || weighted != nullptr; }
    bool operator()(int p, int start, int end, double* score, double& total) const {
        if (plain) {
            plain(columns.column, residuals, p, start, end, score, total);
            return true;
        }
        return weighted(columns.column, residuals, root, p, start, end, score, total);
    }
};
#endif

// The meat's lower triangle (rank updates; the upper stays zero), u_g'u_g and, when wanted, sum u_g score_g, in
// cluster order: the former passes' combination, shared with C1 for the same reason.
XHDFE_OLS_NOINLINE void combine_cluster_runs(const double* scores, const double* u_sums, long long runs, int p,
                                             Eigen::MatrixXd& meat, Eigen::VectorXd* ux, double& u2,
                                             [[maybe_unused]] bool kernels = false) {
#if HDFE_MOMENT_KERNELS
    if (kernels) {
        moments::Sums sums;
        moments::add_table(scores, u_sums, p, runs, sums);
        meat = Eigen::MatrixXd::Zero(p, p);
        for (int j = 0; j < p; ++j) {
            for (int k = 0; k <= j; ++k) {
                meat(j, k) = sums.xx[j][k];
            }
        }
        if (ux) {
            *ux = Eigen::Map<const Eigen::VectorXd>(sums.xy, p);
        }
        u2 = moments::sum_of_squares(u_sums, runs);
        return;
    }
#endif
    meat = Eigen::MatrixXd::Zero(p, p);
    auto meat_lower = meat.selfadjointView<Eigen::Lower>();
    if (ux) {
        *ux = Eigen::VectorXd::Zero(p);
    }
    double cluster_u2 = 0.0;
    for (long long r = 0; r < runs; ++r) {
        const Eigen::Map<const Eigen::VectorXd> score(scores + static_cast<std::size_t>(r) * static_cast<std::size_t>(p),
                                                      p);
        meat_lower.rankUpdate(score, 1.0);
        const double ug = u_sums[static_cast<std::size_t>(r)];
        cluster_u2 += ug * ug;
        if (ux) {
            ux->noalias() += ug * score;
        }
    }
    u2 = cluster_u2;
}

// F3 and N11 share the proved Linux GCC target. Keep the Eigen combination
// available for every other build and for the non-fused paths.
#if defined(__linux__) && defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__) && \
    !defined(__INTEL_COMPILER) && !defined(__INTEL_LLVM_COMPILER) && !defined(__NVCOMPILER) && \
    !defined(__PGI) && !defined(__CUDACC__) && defined(__FMA__) && !defined(XHDFE_FP_CONTRACT_OFF) && \
    defined(HDFE_USE_OPENMP) && defined(_OPENMP) && !HDFE_MOMENT_KERNELS && !HDFE_LOCAL_CLUSTER_SCORES_ENABLED
#define HDFE_CLUSTER_FIXED_SUM 1

constexpr char kClusterFixedSum[] = "XHDFE_CLUSTER_FIXED_SUM";

bool cluster_fixed_sum_enabled() {
    if (const auto* controls = active_runtime_controls()) {
        const auto* setting = controls->find(kClusterFixedSum);
        if (!setting || setting->origin == RuntimeOrigin::Environment) return true;
        optimisation::observe_setting(setting);
        return setting->value == "1";
    }
#if defined(XHDFE_STATA_BUILD_CPU)
    return true;
#else
    // The standalone Python contract runs the two arms in separate processes.
    return runtime_cached([] { return optimisation::exact_switch(kClusterFixedSum, true); });
#endif
}

template<int P, bool WithUX>
XHDFE_EXACT_FP XHDFE_OLS_NOINLINE void combine_cluster_runs_fixed(
    const double* scores, const double* u_sums, long long runs,
    Eigen::MatrixXd& meat, Eigen::VectorXd* ux, double& u2) {
    XHDFE_EXACT_FP_BODY
    static_assert(P >= 1 && P <= 8);
    double xx[P * (P + 1) / 2] = {};
    std::array<double, WithUX ? P : 0> cross{};
    double square = 0.0;
    const double* s = scores;
    for (long long r = 0; r < runs; ++r, s += P) {
        const double ug = u_sums[r];
        int at = 0;
        for (int j = 0; j < P; ++j) {
            for (int k = 0; k <= j; ++k, ++at)
                xx[at] = std::fma(s[k], s[j], xx[at]);
            if constexpr (WithUX) cross[j] = std::fma(s[j], ug, cross[j]);
        }
        square = std::fma(ug, ug, square);
    }
    meat = Eigen::MatrixXd::Zero(P, P);
    int at = 0;
    for (int j = 0; j < P; ++j)
        for (int k = 0; k <= j; ++k, ++at) meat(j, k) = xx[at];
    if constexpr (WithUX) {
        *ux = Eigen::VectorXd::Zero(P);
        for (int j = 0; j < P; ++j) (*ux)(j) = cross[j];
    }
    u2 = square;
}

template<bool WithUX>
constexpr auto fixed_cluster_sums = std::array{
    &combine_cluster_runs_fixed<1, WithUX>, &combine_cluster_runs_fixed<2, WithUX>,
    &combine_cluster_runs_fixed<3, WithUX>, &combine_cluster_runs_fixed<4, WithUX>,
    &combine_cluster_runs_fixed<5, WithUX>, &combine_cluster_runs_fixed<6, WithUX>,
    &combine_cluster_runs_fixed<7, WithUX>, &combine_cluster_runs_fixed<8, WithUX>
};
#endif
#if defined(HDFE_CLUSTER_FIXED_SUM) && defined(XHDFE_STATA_BUILD_CPU) && \
    __GNUC__ == 11 && __GNUC_MINOR__ == 5 && __GNUC_PATCHLEVEL__ == 0 && \
    defined(__OPTIMIZE__) && defined(__NO_MATH_ERRNO__) && defined(__SSE2_MATH__) && \
    defined(__GCC_IEC_559) && __GCC_IEC_559 == 0 && __FINITE_MATH_ONLY__ == 0 && \
    __FLT_EVAL_METHOD__ == 0 && defined(EIGEN_VECTORIZE_AVX512)
#define HDFE_STATA_WIDE_CLUSTER_SUM 1

constexpr char kClusterColumns[] = "XHDFE_CLUSTER_COLUMNS";

// Each pair (column, level) has one owner and one ordered FMA chain.
XHDFE_EXACT_FP XHDFE_OLS_NOINLINE void accumulate_cluster_column(
    const double* x, const double* u, const int* ids, int minimum, int n, double* sums) {
    XHDFE_EXACT_FP_BODY
    for (int i = 0; i < n; ++i) {
        double& value = sums[ids[i] - minimum];
        value = std::fma(x[i], u[i], value);
    }
}

struct ClusterColumns {
    using Clock = std::chrono::steady_clock;
    bool profile = false, attempted = false, accepted = false;
    int workers_accum = 0, workers_transpose = 0, team = 0;
    std::size_t bytes = 0;
    double ms = 0.0;
    const char* reason = "scope";

    XHDFE_OLS_NOINLINE bool run(const Eigen::Ref<const Eigen::MatrixXd>& X, const Eigen::VectorXd& residuals,
             const int* ids, int minimum, int range, double* scores, double* u_sums,
             uint8_t* seen, int& count, ParallelWorkObserver* observer) {
        const auto* controls = active_runtime_controls();
        const auto* fit = optimisation::current;
        if (!controls || !controls->keyed() || !fit) return false;
        const auto* setting = controls->find(kClusterColumns);
        if (!setting || (setting->origin != RuntimeOrigin::Option && setting->origin != RuntimeOrigin::StataGlobal))
            return false;
        optimisation::observe_setting(setting);
        if (setting->value != "1") return false;
        profile = ols_profile_enabled();
        const int threads = omp_get_max_threads();
        if (threads < 2 || threads > range || omp_in_parallel() || !ols_comparable_scope_active() ||
            ols_device_fit || std::strcmp(XHDFE_STATA_BUILD_CPU, "native") != 0 ||
            effective_gpu_backend() != GpuBackend::Cpu) return false;
        const auto& backend = (*fit)[optimisation::Feature::Backend];
        if (backend.request != static_cast<int>(GpuBackend::Cpu) || backend.effective.value_or(0.0) != 0.0)
            return false;
        const unsigned csr = _mm_getcsr() & ~0x3fu;
        const unsigned short word = x87::control_word();
        reason = "fp_controls";
        if ((csr & 0x7f80u) != 0x1f80u || (word & 0x0c3fu) != 0x003fu) return false;

        const int p = static_cast<int>(X.cols()), n = static_cast<int>(X.rows());
        const std::size_t cells = static_cast<std::size_t>(range) * p;
        reason = "memory_cap";
        if (cells > (128U * 1024U * 1024U) / sizeof(double)) return false;
        attempted = true;
        Clock::time_point start;
        if (profile) start = Clock::now();
        std::unique_ptr<double[]> table(new (std::nothrow) double[cells]);
        reason = "allocation";
        if (!table) return false;
        bytes = cells * sizeof(double);
        const double* const u = residuals.data();
        std::atomic<bool> incompatible{false};
        int accum = 0, transpose = 0;
        {
            ObservedOlsRegion observed(observer, true, threads);
#pragma omp parallel num_threads(threads) reduction(+:accum,transpose)
            {
                if (omp_get_thread_num() == 0) team = omp_get_num_threads();
                if (omp_get_num_threads() != threads || (_mm_getcsr() & ~0x3fu) != csr ||
                    x87::control_word() != word) incompatible.store(true, std::memory_order_relaxed);
                // No output, including the serial path's zeroed tables, is
                // touched until all workers have passed the same checks.
#pragma omp barrier
                if (!incompatible.load(std::memory_order_relaxed)) {
#pragma omp for schedule(static)
                    for (int j = 0; j < p + 2; ++j) {
                        if (j < p) {
                            double* const column = table.get() + static_cast<std::size_t>(j) * range;
                            std::fill_n(column, range, 0.0);
                            accumulate_cluster_column(X.col(j).data(), u, ids, minimum, n, column);
                        } else if (j == p) {
                            for (int i = 0; i < n; ++i) u_sums[ids[i] - minimum] += u[i];
                        } else {
                            for (int i = 0; i < n; ++i) {
                                const int g = ids[i] - minimum;
                                if (!seen[g]) {
                                    seen[g] = 1;
                                    ++count;
                                }
                            }
                        }
                        observed.observe_work();
                        accum = 1;
                    }
#pragma omp for schedule(static)
                    for (int g = 0; g < range; ++g) {
                        double* const dst = scores + static_cast<std::size_t>(g) * p;
                        for (int j = 0; j < p; ++j)
                            dst[j] = table[static_cast<std::size_t>(j) * range + g];
                        if (!transpose) observed.observe_work();
                        transpose = 1;
                    }
                }
            }
        }
        workers_accum = accum;
        workers_transpose = transpose;
        if (profile) ms = 1000.0 * std::chrono::duration<double>(Clock::now() - start).count();
        if (incompatible.load(std::memory_order_relaxed)) {
            reason = "fp_team";
            return false;
        }
        reason = "inference_range_wide_refit";
        return true;
    }

    void accept() {
        if (!workers_accum) return;
        accepted = true;
        reason = "none";
        optimisation::setting_used(kClusterColumns);
    }

    ~ClusterColumns() {
        if (profile)
            std::fprintf(stderr, "cpu_profile label=cluster_columns used=%d attempted=%d reason=%s team=%d "
                         "workers_accum=%d workers_transpose=%d bytes=%zu ms=%g\n",
                         accepted, attempted, reason, team, workers_accum, workers_transpose, bytes, ms);
    }
};

// N9: one ordered chain per entry. Only dense tables have a presence mask.
template<int P, bool WithUX, bool Dense>
XHDFE_EXACT_FP XHDFE_OLS_NOINLINE void combine_wide_clusters(
    const double* scores, const double* u_sums, int slots, const uint8_t* seen,
    Eigen::MatrixXd& meat, Eigen::VectorXd& ux, double& u2) {
    XHDFE_EXACT_FP_BODY
    static_assert(P >= 9 && P <= 16);
    double xx[P * (P + 1) / 2] = {};
    std::array<double, WithUX ? P : 0> cross{};
    double square = 0.0;
    for (int g = 0; g < slots; ++g) {
        if constexpr (Dense) {
            if (!seen[g]) continue;
        }
        const double* s = scores + static_cast<std::size_t>(g) * P;
        const double ug = u_sums[g];
        int at = 0;
        for (int j = 0; j < P; ++j) {
            for (int k = 0; k <= j; ++k, ++at)
                xx[at] = std::fma(s[k], s[j], xx[at]);
            if constexpr (WithUX) cross[j] = std::fma(s[j], ug, cross[j]);
        }
        square = std::fma(ug, ug, square);
    }
    int at = 0;
    for (int j = 0; j < P; ++j)
        for (int k = 0; k <= j; ++k, ++at) meat(j, k) = xx[at];
    if constexpr (WithUX) {
        for (int j = 0; j < P; ++j) ux(j) = cross[j];
    }
    u2 = square;
}

template<bool WithUX, bool Dense>
constexpr auto wide_cluster_sums = std::array{
    &combine_wide_clusters<9, WithUX, Dense>, &combine_wide_clusters<10, WithUX, Dense>,
    &combine_wide_clusters<11, WithUX, Dense>, &combine_wide_clusters<12, WithUX, Dense>,
    &combine_wide_clusters<13, WithUX, Dense>, &combine_wide_clusters<14, WithUX, Dense>,
    &combine_wide_clusters<15, WithUX, Dense>, &combine_wide_clusters<16, WithUX, Dense>
};

// Time only the combination. An exception can unwind the attempt before
// the range checks finish, without identifying the eventual fallback.
struct WideClusterSum {
    using Clock = std::chrono::steady_clock;
    const int columns;
    const int groups;
    const int slots;
    const bool dense;
    const bool ordered;
    bool fixed = false;
    bool profile = false;
    bool accepted = false;
    Clock::time_point start;
    double ms = 0.0;

    WideClusterSum(int p, int count, int size, bool is_dense, bool rising, bool weighted)
        : columns(p), groups(count), slots(size), dense(is_dense), ordered(rising) {
        if (p < 9 || p > 16 || weighted || !ols_comparable_scope_active() || omp_in_parallel() ||
            std::strcmp(XHDFE_STATA_BUILD_CPU, "native") != 0) return;
        const auto* controls = active_runtime_controls();
        const auto* fit = optimisation::current;
        if (!controls || !controls->keyed() || !fit || effective_gpu_backend() != GpuBackend::Cpu) return;
        const auto& backend = (*fit)[optimisation::Feature::Backend];
        if (backend.request != static_cast<int>(GpuBackend::Cpu) || backend.effective.value_or(0.0) != 0.0)
            return;
        fixed = cluster_fixed_sum_enabled();
        profile = ols_profile_enabled();
        if (profile) start = Clock::now();
    }

    void stop() {
        if (profile) ms = 1000.0 * std::chrono::duration<double>(Clock::now() - start).count();
    }

    void accept() {
        accepted = true;
        if (fixed) {
            const auto* setting = active_runtime_controls()->find(kClusterFixedSum);
            if (setting && setting->origin != RuntimeOrigin::Environment)
                optimisation::setting_used(kClusterFixedSum);
        }
    }

    ~WideClusterSum() {
        if (profile)
            std::fprintf(stderr, "cpu_profile label=cluster_wide_sum used=%d path=%s columns=%d groups=%d "
                         "slots=%d sparse=%d ordered=%d order=%s reason=%s ms=%g\n",
                         fixed && accepted, fixed ? "fixed" : "eigen", columns, groups, slots,
                         !dense, ordered, dense ? "id" : "first", accepted ? "none" : "not_accepted", ms);
    }
};
#endif
}  // namespace

XHDFE_OLS_NOINLINE FusedClusterMeat fused_cluster_meat(
    const Eigen::Ref<const Eigen::MatrixXd>& WX, const Eigen::VectorXd& residuals,
    const Eigen::VectorXd* sqrt_weights, const int* cluster_ids, int n, int p, int threads,
    ParallelWorkObserver* parallel_observer, std::atomic<bool>& scale_loss, bool want_ux,
    [[maybe_unused]] bool fixed_sum = false) {
    std::optional<OlsPhaseTimer> phase;
    if (ols_profile_enabled()) phase.emplace("ols_cluster_run_setup");
    const int blocks = deterministic_ols_chunk_count(n);
    std::vector<long long> block_first_run(static_cast<std::size_t>(blocks) + 1U, 0LL);
    {
        ObservedOlsRegion observed(parallel_observer, blocks > 0, threads);
#ifdef HDFE_USE_OPENMP
#pragma omp parallel for schedule(static) num_threads(threads)
#endif
        for (int block = 0; block < blocks; ++block) {
            observed.observe_work();
            const int first = deterministic_ols_chunk_begin(n, block, blocks);
            const int last = deterministic_ols_chunk_end(n, block, blocks);
            long long runs = 0;
            for (int i = first_owned_run(cluster_ids, first, last); i < last; ++i) {
                if (i == 0 || cluster_ids[i] != cluster_ids[i - 1]) {
                    ++runs;
                }
            }
            block_first_run[static_cast<std::size_t>(block) + 1U] = runs;
        }
    }
    for (int block = 0; block < blocks; ++block) {
        block_first_run[static_cast<std::size_t>(block) + 1U] += block_first_run[static_cast<std::size_t>(block)];
    }
    const long long total_runs = block_first_run[static_cast<std::size_t>(blocks)];
    std::unique_ptr<double[]> run_scores(new double[static_cast<std::size_t>(total_runs) * static_cast<std::size_t>(p) + 1U]);
    std::unique_ptr<double[]> run_u_sums(new double[static_cast<std::size_t>(total_runs) + 1U]);
    double* const scores = run_scores.get();
    double* const u_sums = run_u_sums.get();
#if HDFE_MOMENT_KERNELS
    const RunKernels run_sums(WX, residuals, sqrt_weights, p);
    const bool kernels = run_sums.ready();
#else
    constexpr bool kernels = false;
#endif
    if (phase) phase.emplace("ols_cluster_scores");
    {
        ObservedOlsRegion observed(parallel_observer, blocks > 0, threads);
#ifdef HDFE_USE_OPENMP
#pragma omp parallel for schedule(static) num_threads(threads)
#endif
        for (int block = 0; block < blocks; ++block) {
            observed.observe_work();
            const int first = deterministic_ols_chunk_begin(n, block, blocks);
            const int last = deterministic_ols_chunk_end(n, block, blocks);
            long long r = block_first_run[static_cast<std::size_t>(block)];
            int start = first_owned_run(cluster_ids, first, last);
            while (start < last) {
                const int id = cluster_ids[start];
                int end = start + 1;
                while (end < n && cluster_ids[end] == id) {
                    ++end;
                }
#if HDFE_MOMENT_KERNELS
                if (kernels && run_sums(p, start, end, scores + static_cast<std::size_t>(r) * static_cast<std::size_t>(p),
                                        u_sums[static_cast<std::size_t>(r)])) {
                    ++r;
                    start = end;
                    continue;
                }
#endif
                cluster_run_sums(WX, residuals, sqrt_weights, start, end, p,
                                 scores + static_cast<std::size_t>(r) * static_cast<std::size_t>(p),
                                 u_sums[static_cast<std::size_t>(r)], scale_loss);
                ++r;
                start = end;
            }
        }
    }
    // The former passes' combination, on the calling thread in cluster order.
    FusedClusterMeat out;
    if (phase) phase.emplace("ols_cluster_combine");
#if defined(HDFE_CLUSTER_FIXED_SUM)
    if (fixed_sum) {
        const auto& sums = want_ux ? fixed_cluster_sums<true> : fixed_cluster_sums<false>;
        sums[p - 1](scores, u_sums, total_runs, out.meat, want_ux ? &out.ux : nullptr, out.u2);
    } else
#endif
    {
        combine_cluster_runs(scores, u_sums, total_runs, p, out.meat, want_ux ? &out.ux : nullptr, out.u2, kernels);
    }
    phase.reset();
    out.clusters = static_cast<int>(total_runs);
    return out;
}

// The widest design whose clustered scores candidate 4 (perf/fora-iteracoes-20261206) sums on the team, run by run
// (a worker's stack holds one run's scores).
constexpr int kClusterRunsTeamMaxCols = 64;
#if HDFE_LOCAL_CLUSTER_SCORES_ENABLED
#include "cluster_scores.hpp"

struct SmallRunScores {
    const SmallClusterPlan* plan = nullptr;
    const double* residual = nullptr;
    std::unique_ptr<double[]> scores, u;

    bool valid(const Eigen::Ref<const Eigen::MatrixXd>& X, const Eigen::VectorXd& errors,
               const Eigen::VectorXi* clusters, const Eigen::VectorXd* weights, const Eigen::VectorXd* sqrt_weights) const {
        return plan && plan->ready && !weights && !sqrt_weights && clusters && clusters->data() == plan->ids &&
            clusters->size() == plan->rows && X.data() == plan->design && X.rows() == plan->rows && X.cols() == 2 &&
            X.outerStride() == plan->rows && X.innerStride() == 1 && errors.data() == residual && errors.size() == plan->rows &&
            small_cluster_fp() == plan->caller && !omp_in_parallel() && omp_get_max_threads() == plan->threads;
    }
};

bool fuse_small_run_scores(SmallRunScores& out, const SmallClusterPlan& plan, const Eigen::VectorXd& y,
    const Eigen::Ref<const Eigen::MatrixXd>& X, const Eigen::VectorXi& clusters, const Eigen::VectorXd& beta,
    Eigen::VectorXd& residuals, double& rss, int threads, ParallelWorkObserver* observer) {
    if (!plan.ready || local_cluster_switch("XHDFE_LOCAL_CLUSTER_SCORES_DISABLE") ||
        plan.design != X.data() || plan.response != y.data() || plan.ids != clusters.data() ||
        plan.rows != y.size() || clusters.size() != y.size() || X.rows() != y.size() || X.cols() != 2 ||
        X.outerStride() != y.size() || X.innerStride() != 1 || beta.size() != 2 ||
        plan.threads != threads || plan.chunks != deterministic_ols_chunk_count(plan.rows) ||
        omp_in_parallel() || !(small_cluster_fp() == plan.caller)) return false;
    std::vector<SmallResidualPart> part(static_cast<std::size_t>(plan.chunks));
    std::unique_ptr<double[]> scores(new double[static_cast<std::size_t>(plan.groups) * 2]);
    std::unique_ptr<double[]> u(new double[plan.groups]);
    std::atomic<bool> compatible{true};
    {
        ObservedOlsRegion observed(observer, true, threads);
#pragma omp parallel num_threads(threads)
        {
            const int slot = omp_get_thread_num();
            if (omp_get_num_threads() != threads || !(small_cluster_fp() == plan.fp[slot]))
                compatible.store(false, std::memory_order_relaxed);
#pragma omp barrier
            if (compatible.load(std::memory_order_relaxed)) {
#pragma omp for schedule(static)
                for (int b = 0; b < plan.chunks; ++b) {
                    observed.observe_work();
                    part[b] = small_residual_part(plan, b, y.data(), X.data(), X.data() + X.outerStride(),
                        beta.data(), residuals.data(), scores.get(), u.get());
                }
            }
        }
    }
    if (!compatible.load(std::memory_order_relaxed)) return false;
    int complete = 0, boundaries = 0;
    long long boundary_rows = 0;
    long double rss_acc = 0.0L;
    for (const auto& value : part) {
        if (!value.covered) return false;
        complete += value.complete;
        rss_acc += value.rss;
        if (value.boundary.index >= 0) {
            ++boundaries;
            boundary_rows += value.boundary.end - value.boundary.begin;
        }
    }
    if (complete + boundaries != plan.groups) return false;
    if (boundaries > 0) {
        std::atomic<bool> scale_loss{false};
        ObservedOlsRegion observed(observer, true, threads);
#pragma omp parallel num_threads(threads)
        {
            const int slot = omp_get_thread_num();
            if (omp_get_num_threads() != threads || !(small_cluster_fp() == plan.fp[slot]))
                compatible.store(false, std::memory_order_relaxed);
#pragma omp barrier
            if (compatible.load(std::memory_order_relaxed)) {
#pragma omp for schedule(static)
                for (int b = 0; b < plan.chunks; ++b) {
                    const auto& run = part[b].boundary;
                    if (run.index >= 0) {
                        observed.observe_work();
                        cluster_run_sums(X, residuals, nullptr, run.begin, run.end, 2,
                            scores.get() + static_cast<std::size_t>(run.index) * 2, u[run.index], scale_loss);
                    }
                }
            }
        }
        if (!compatible.load(std::memory_order_relaxed) || scale_loss.load(std::memory_order_relaxed)) return false;
    }
    out.plan = &plan;
    out.residual = residuals.data();
    out.scores = std::move(scores);
    out.u = std::move(u);
    rss = static_cast<double>(rss_acc);
    if (ols_profile_enabled())
        std::fprintf(stderr, "cpu_profile label=small_cluster_residual_scores used=1 rows=%d groups=%d chunks=%d complete=%d boundary_groups=%d boundary_rows=%lld\n",
            plan.rows, plan.groups, plan.chunks, complete, boundaries, boundary_rows);
    return true;
}
#endif

#if (defined(XHDFE_STATA_BUILD_CPU) || (defined(XHDFE_EXPERIMENT_HC_COLUMNS) && XHDFE_EXPERIMENT_HC_COLUMNS == 1)) && \
    defined(HDFE_CLUSTER_FIXED_SUM) && __GNUC__ == 11 && __GNUC_MINOR__ == 5 && __GNUC_PATCHLEVEL__ == 0 && \
    defined(__OPTIMIZE__) && defined(__NO_MATH_ERRNO__) && defined(__SSE2_MATH__) && \
    defined(__GCC_IEC_559) && __GCC_IEC_559 == 0 && __FINITE_MATH_ONLY__ == 0 && \
    __FLT_EVAL_METHOD__ == 0 && defined(EIGEN_VECTORIZE_AVX512)
#define HDFE_HC_COLUMNS 1

#if defined(XHDFE_STATA_BUILD_CPU)
constexpr char kHcColumns[] = "XHDFE_HC_COLUMNS";

bool hc_columns_requested() {
    // The standalone experiment's build flag never enables a Stata fit.
    const auto* controls = active_runtime_controls();
    if (!controls || !controls->keyed() || !optimisation::current) return false;
    const auto* setting = controls->find(kHcColumns);
    if (!setting || (setting->origin != RuntimeOrigin::Option && setting->origin != RuntimeOrigin::StataGlobal))
        return false;
    optimisation::observe_setting(setting);
    return setting->value == "1";
}
#endif

// Eigen's column-major lower rank update first rounds w * x_col. Only the
// final multiply and add contract. Keep a single ordered chain per entry.
XHDFE_EXACT_FP XHDFE_OLS_NOINLINE double hc_entry(const double* u, const double* col,
                                                  const double* row, int n, bool& loss) {
    XHDFE_EXACT_FP_BODY
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        const double w = u[i] * u[i];
        if (row == col && inference_nonzero(u[i]) && inference_bad_product(w) && inference_nonzero(col[i]))
            loss = true;
        const double scaled = w * col[i];
        sum = std::fma(scaled, row[i], sum);
    }
    return sum;
}

int hc_columns(const Eigen::Ref<const Eigen::MatrixXd>& X, const Eigen::VectorXd& residuals,
               Eigen::MatrixXd& meat, bool& scale_loss, ParallelWorkObserver* observer) {
    const int p = static_cast<int>(X.cols()), n = static_cast<int>(X.rows());
    const int count = p * (p + 1) / 2;
    const int threads = omp_get_max_threads();
    if (threads < 2 || threads > count || omp_in_parallel() || !ols_comparable_scope_active() ||
        ols_device_fit || effective_gpu_backend() != GpuBackend::Cpu) return 0;
#if defined(XHDFE_STATA_BUILD_CPU)
    if (std::strcmp(XHDFE_STATA_BUILD_CPU, "native") != 0) return 0;
#endif
    if (const auto* fit = optimisation::current) {
        const auto& backend = (*fit)[optimisation::Feature::Backend].request;
        if (backend && *backend != static_cast<int>(GpuBackend::Cpu)) return 0;
    }
    const unsigned csr = _mm_getcsr() & ~0x3fu;
    const unsigned short word = x87::control_word();
    if ((csr & 0x7f80u) != 0x1f80u || (word & 0x0c3fu) != 0x003fu) return 0;

    // Keep the result private until every worker has confirmed the controls.
    struct Entry { int row, col; double sum; };
    Entry entries[16 * 17 / 2];
    int next = 0;
    for (int col = 0; col < p; ++col)
        for (int row = col; row < p; ++row) entries[next++] = {row, col, 0.0};
    bool compatible = true, loss = false;
    int workers = 0;
    {
        ObservedOlsRegion observed(observer, true, threads);
#pragma omp parallel num_threads(threads) reduction(&&:compatible) reduction(||:loss) reduction(+:workers)
        {
            compatible = omp_get_num_threads() == threads && (_mm_getcsr() & ~0x3fu) == csr &&
                         x87::control_word() == word;
#pragma omp for schedule(static)
            for (int k = 0; k < count; ++k) {
                if (!compatible) continue;
                auto& entry = entries[k];
                entry.sum = hc_entry(residuals.data(), X.col(entry.col).data(), X.col(entry.row).data(), n, loss);
                observed.observe_work();
                workers = 1;
            }
        }
    }
    if (!compatible || workers != threads) return 0;
    for (int k = 0; k < count; ++k) meat(entries[k].row, entries[k].col) = entries[k].sum;
    scale_loss = loss;
    return workers;
}
#endif

Eigen::MatrixXd compute_covariance(const Eigen::MatrixXd& xtx_inv,
                                    const Eigen::Ref<const Eigen::MatrixXd>& WX,
                                    const Eigen::Ref<const Eigen::MatrixXd>& original_X,
                                    const Eigen::VectorXd& residuals,
                                    const Eigen::VectorXd* original_weights,
                                    const Eigen::VectorXd* sqrt_weights,
                                    const Eigen::VectorXi* clusters,
                                    StandardErrorType se_type,
                                    double sigma2,
                                    double df_resid,
                                    double n_effective,
                                    int* num_clusters_out,
                                    Eigen::VectorXd* cluster_ux_out,
                                    double* cluster_u2_out,
                                    bool weights_are_frequencies,
                                    bool num_threads_explicit,
                                    ParallelWorkObserver* parallel_observer
#if HDFE_LOCAL_CLUSTER_SCORES_ENABLED
                                     , LocalClusterScores* prepared = nullptr, SmallRunScores* small = nullptr
#endif
                                    ) {
    const int p = static_cast<int>(WX.cols());
    const int n = static_cast<int>(WX.rows());
    Eigen::MatrixXd cov = Eigen::MatrixXd::Zero(p, p);
    if (num_clusters_out) {
        *num_clusters_out = 0;
    }
    if (cluster_ux_out) {
        cluster_ux_out->resize(0);
    }
    if (cluster_u2_out) {
        *cluster_u2_out = 0.0;
    }
    if (se_type == StandardErrorType::Homoskedastic) {
        cov = sigma2 * xtx_inv;
        return cov;
    }

    if (se_type == StandardErrorType::Robust) {
        Eigen::MatrixXd meat = Eigen::MatrixXd::Zero(p, p);
        auto meat_lower = meat.selfadjointView<Eigen::Lower>();
        bool scale_loss=false;
#if defined(HDFE_HC_COLUMNS)
        int hc_workers = 0;
#if defined(XHDFE_STATA_BUILD_CPU)
        const bool hc_requested = hc_columns_requested();
#else
        constexpr bool hc_requested = true;
#endif
        if (hc_requested && num_threads_explicit && n >= 262144 && p >= 9 && p <= 16 && !clusters &&
            !original_weights && !sqrt_weights && !weights_are_frequencies &&
            WX.data() == original_X.data() && WX.outerStride() == original_X.outerStride())
            hc_workers = hc_columns(WX, residuals, meat, scale_loss, parallel_observer);
        if (!hc_workers)
#endif
        for (int i = 0; i < n; ++i) {
            // WX already carries sqrt(w), so WX_i WX_i' = w*xx'. For aweight/pweight
            // the robust meat needs w^2*xx' (scale by u*sqrt(w) -> u^2*w). For fweight
            // (replication) it needs w*xx' (scale by u -> u^2), matching Stata/areg/reghdfe.
            const double scaled_u = (sqrt_weights && !weights_are_frequencies)
                                        ? residuals(i) * (*sqrt_weights)(i)
                                        : residuals(i);
            const double w = scaled_u * scaled_u;
            if (inference_nonzero(residuals(i)) && (!original_weights || (*original_weights)[i]>0) &&
                inference_bad_product(w))
                for (int j=0;j<p;++j) if (inference_nonzero(original_X(i,j))) {scale_loss=true;break;}
            meat_lower.rankUpdate(WX.row(i).transpose(), w);
        }
        if (inference_meat_needs_wide(meat,original_X,residuals,original_weights,nullptr,scale_loss,weights_are_frequencies) ||
            inference_sandwich_needs_wide(xtx_inv,meat)) throw OlsInferenceRangeError("HC meat");
        cov = xtx_inv * meat_lower * xtx_inv;
        if (!ieee_all_finite(cov)) throw OlsInferenceRangeError("covariance scaling overflow");
#if defined(HDFE_HC_COLUMNS)
#if defined(XHDFE_STATA_BUILD_CPU)
        if (hc_workers) optimisation::setting_used(kHcColumns);
#endif
        if (hc_requested && ols_profile_enabled())
            std::fprintf(stderr, "cpu_profile label=hc_columns used=%d rows=%d columns=%d workers=%d pairs=%d\n",
                         hc_workers > 0, n, p, hc_workers, hc_workers ? p * (p + 1) / 2 : 0);
#endif
        return cov;
    }

    if (!clusters) {
        throw std::runtime_error("Cluster-robust errors requested but no cluster vector was provided");
    }
    if (clusters->size() != n) {
        throw std::runtime_error("Cluster vector length must equal the number of observations");
    }
    std::optional<OlsPhaseTimer> phase;
    phase.emplace("ols_cluster_scan");
#if HDFE_LOCAL_CLUSTER_SCORES_ENABLED
    const bool prepared_valid = prepared && prepared->valid(WX, residuals, clusters, original_weights, sqrt_weights) &&
        original_X.data() == WX.data() && cluster_ux_out && cluster_u2_out && !weights_are_frequencies &&
        num_threads_explicit && ols_fused_cluster_active();
    const bool small_valid = small && small->valid(WX, residuals, clusters, original_weights, sqrt_weights) &&
        original_X.data() == WX.data() && cluster_ux_out && cluster_u2_out && !weights_are_frequencies &&
        num_threads_explicit && ols_fused_cluster_active();
    if (prepared && prepared->ready && !prepared_valid) {
        cluster_score_refusal(*prepared, "consumer_scope");
        prepared->release();
    }
#endif
    int min_id = (*clusters)(0);
    int max_id = (*clusters)(0);
    int adjacent_matches = 0;
    bool nondecreasing = true;
    // Minima, counts and order tests are exact: a team takes the rows by
    // blocks, each block comparing its first row with the row before it.
    int scan_threads = 1;
#ifdef HDFE_USE_OPENMP
    scan_threads = (num_threads_explicit || n >= 4194304) && !omp_in_parallel()
                       ? std::max(1, omp_get_max_threads())
                       : 1;
#endif
    const int* const cluster_ids = clusters->data();
#if HDFE_LOCAL_CLUSTER_SCORES_ENABLED
    if (small_valid) {
        min_id = cluster_ids[0];
        max_id = cluster_ids[n - 1];
        adjacent_matches = n - small->plan->groups;
        nondecreasing = true;
    } else if (prepared_valid) {
        min_id = prepared->min_id;
        max_id = prepared->max_id;
        adjacent_matches = prepared->matches;
        nondecreasing = true;
    } else
#endif
    if (scan_threads > 1) {
        const int blocks = deterministic_ols_chunk_count(n);
        std::vector<int> low(static_cast<std::size_t>(blocks), cluster_ids[0]);
        std::vector<int> high(static_cast<std::size_t>(blocks), cluster_ids[0]);
        std::vector<int> matches(static_cast<std::size_t>(blocks), 0);
        std::vector<uint8_t> rising(static_cast<std::size_t>(blocks), 1);
#ifdef HDFE_USE_OPENMP
#pragma omp parallel for schedule(static) num_threads(scan_threads)
#endif
        for (int block = 0; block < blocks; ++block) {
            const int first = std::max(1, deterministic_ols_chunk_begin(n, block, blocks));
            const int last = deterministic_ols_chunk_end(n, block, blocks);
            int minimum = cluster_ids[first - 1];
            int maximum = cluster_ids[first - 1];
            int equal = 0;
            bool ordered = true;
            int before = cluster_ids[first - 1];
            for (int i = first; i < last; ++i) {
                const int v = cluster_ids[i];
                minimum = std::min(minimum, v);
                maximum = std::max(maximum, v);
                equal += v == before ? 1 : 0;
                ordered = ordered && v >= before;
                before = v;
            }
            low[static_cast<std::size_t>(block)] = minimum;
            high[static_cast<std::size_t>(block)] = maximum;
            matches[static_cast<std::size_t>(block)] = equal;
            rising[static_cast<std::size_t>(block)] = ordered ? 1 : 0;
        }
        for (int block = 0; block < blocks; ++block) {
            min_id = std::min(min_id, low[static_cast<std::size_t>(block)]);
            max_id = std::max(max_id, high[static_cast<std::size_t>(block)]);
            adjacent_matches += matches[static_cast<std::size_t>(block)];
            nondecreasing = nondecreasing && rising[static_cast<std::size_t>(block)] != 0;
        }
    } else {
        int prev_id = (*clusters)(0);
        for (int i = 1; i < n; ++i) {
            const int v = (*clusters)(i);
            min_id = std::min(min_id, v);
            max_id = std::max(max_id, v);
            if (v == prev_id) {
                ++adjacent_matches;
            }
            if (v < prev_id) {
                nondecreasing = false;
            }
            prev_id = v;
        }
    }
    const long long range_ll =
        static_cast<long long>(max_id) - static_cast<long long>(min_id) + 1LL;
    constexpr long long kDenseRangeCap = 50000000LL;
    const bool dense_ok =
        min_id >= 0 && range_ll > 0 && range_ll <= kDenseRangeCap &&
        range_ll <= static_cast<long long>(n) * 2LL;
    const int range = dense_ok ? static_cast<int>(range_ll) : 0;

    std::atomic<bool> inference_scale_loss{false};
    std::vector<double> aggregated;
    std::vector<double> aggregated_u;
    int next_cluster = 0;
    if (nondecreasing && p <= 8) {
        // N11: the runs follow the map's first-occurrence order. Only the
        // run number indexes the scores. Keep OLS after CUDA on its old path.
#if defined(HDFE_CLUSTER_FIXED_SUM)
        const bool sparse_runs = !dense_ok && p >= 1 && !original_weights && !sqrt_weights &&
            !weights_are_frequencies && ols_comparable_scope_active() && !omp_in_parallel() &&
            effective_gpu_backend() == GpuBackend::Cpu;
#else
        constexpr bool sparse_runs = false;
#endif
        bool fixed_sum = false;
        if ((dense_ok || sparse_runs) && ols_fused_cluster_active()) try {
#if defined(HDFE_CLUSTER_FIXED_SUM)
            // The final sum alone, also in an ordinary fit that ran on the device (OlsDeviceFitScope); sparse_runs, which
            // forms the scores, stays on the CPU.
            fixed_sum = p >= 1 && !original_weights && !sqrt_weights && !weights_are_frequencies &&
                        !omp_in_parallel() && (effective_gpu_backend() == GpuBackend::Cpu || ols_device_fit) &&
                        cluster_fixed_sum_enabled();
#endif
            optimisation::start(optimisation::Feature::Cluster);
            // C1: reghdfe-comparable fits; the former passes follow below for every other fit.
            int fused_threads = 1;
#ifdef HDFE_USE_OPENMP
            fused_threads = (num_threads_explicit || n >= 4194304)
                                ? std::max(1, omp_get_max_threads())
                                : std::min(std::max(1, omp_get_max_threads()), 8);
#endif
            phase.emplace("ols_cluster_fused");
            FusedClusterMeat fused;
#if HDFE_LOCAL_CLUSTER_SCORES_ENABLED
            if (small_valid) {
                fused.clusters = small->plan->groups;
                std::optional<OlsPhaseTimer> combine;
                if (ols_profile_enabled()) combine.emplace("ols_cluster_combine");
                combine_cluster_runs(small->scores.get(), small->u.get(), fused.clusters, p, fused.meat,
                                     cluster_ux_out ? &fused.ux : nullptr, fused.u2);
                combine.reset();
                if (ols_profile_enabled())
                    std::fprintf(stderr, "cpu_profile label=small_cluster_meat used=1 groups=%d\n", fused.clusters);
            } else
#endif
            fused = fused_cluster_meat(WX, residuals, sqrt_weights, cluster_ids, n, p,
                                       fused_threads, parallel_observer, inference_scale_loss,
                                       cluster_ux_out != nullptr, fixed_sum);
            phase.emplace("ols_cluster_checks");
            const int G = fused.clusters;
            if (num_clusters_out) {
                *num_clusters_out = G;
            }
            if (cluster_u2_out) require_cluster_auxiliary_range(fused.u2,original_X,residuals,original_weights,*clusters);
            if (cluster_u2_out) {
                *cluster_u2_out = fused.u2;
            }
            if (cluster_ux_out) {
                *cluster_ux_out = std::move(fused.ux);
            }
            double scale = 1.0;
            if (G > 1 && df_resid > 0.0) {
                scale = (static_cast<double>(G) / (G - 1.0)) *
                        ((n_effective - 1.0) / df_resid);
            }
            if (inference_meat_needs_wide(fused.meat,original_X,residuals,original_weights,clusters,
                    inference_scale_loss.load(std::memory_order_relaxed)) ||
                inference_sandwich_needs_wide(xtx_inv,fused.meat)) throw OlsInferenceRangeError("cluster meat");
            cov =xtx_inv * fused.meat.selfadjointView<Eigen::Lower>() * xtx_inv;
            cov *= scale;
            if (!ieee_all_finite(cov)) throw OlsInferenceRangeError("covariance scaling overflow");
            optimisation::accept(optimisation::Feature::Cluster, 1);
            if (sparse_runs && ols_profile_enabled())
                std::fprintf(stderr, "cpu_profile label=ols_cluster_sparse_fused used=1 rows=%d columns=%d groups=%d\n",
                             n, p, G);
#if defined(HDFE_CLUSTER_FIXED_SUM)
            if (fixed_sum) {
                optimisation::setting_used(kClusterFixedSum);
                if (ols_profile_enabled())
                    std::fprintf(stderr, "cpu_profile label=cluster_fixed_sum used=1 columns=%d groups=%d sparse=%d\n",
                                 p, G, sparse_runs);
            }
#endif
            return cov;
        } catch (const OlsInferenceRangeError&) {
            optimisation::reject(optimisation::Feature::Cluster, "inference_range_wide_refit", optimisation::Refit);
            if (fixed_sum && ols_profile_enabled())
                std::fprintf(stderr, "cpu_profile label=cluster_fixed_sum used=0 reason=inference_range_wide_refit columns=%d sparse=%d\n",
                             p, sparse_runs);
            throw;
        }
    }
    if (dense_ok) {
        const double run_frac =
            (n > 1) ? static_cast<double>(adjacent_matches) / static_cast<double>(n - 1) : 0.0;
        constexpr double kRunFastThreshold = 0.20;
        const bool use_run_fast = (run_frac >= kRunFastThreshold);
#if defined(HDFE_STATA_WIDE_CLUSTER_SUM)
        ClusterColumns column_pass;
#endif
        if (nondecreasing && p <= 8) {
            phase.emplace("ols_cluster_runs");
            std::vector<int> run_starts;
            std::vector<int> run_ends;
            if (scan_threads > 1) {
                // A run begins where the identifier changes: count the
                // beginnings by block, place the blocks, fill them.
                const int blocks = deterministic_ols_chunk_count(n);
                std::vector<int> begin(static_cast<std::size_t>(blocks) + 1U, 0);
#ifdef HDFE_USE_OPENMP
#pragma omp parallel for schedule(static) num_threads(scan_threads)
#endif
                for (int block = 0; block < blocks; ++block) {
                    const int first = deterministic_ols_chunk_begin(n, block, blocks);
                    const int last = deterministic_ols_chunk_end(n, block, blocks);
                    int found = 0;
                    for (int i = first; i < last; ++i) {
                        found += (i == 0 || cluster_ids[i] != cluster_ids[i - 1]) ? 1 : 0;
                    }
                    begin[static_cast<std::size_t>(block) + 1U] = found;
                }
                for (int block = 0; block < blocks; ++block) {
                    begin[static_cast<std::size_t>(block) + 1U] +=
                        begin[static_cast<std::size_t>(block)];
                }
                const int runs = begin[static_cast<std::size_t>(blocks)];
                run_starts.resize(static_cast<std::size_t>(runs));
                run_ends.resize(static_cast<std::size_t>(runs));
                int* const starts = run_starts.data();
                int* const ends = run_ends.data();
#ifdef HDFE_USE_OPENMP
#pragma omp parallel for schedule(static) num_threads(scan_threads)
#endif
                for (int block = 0; block < blocks; ++block) {
                    const int first = deterministic_ols_chunk_begin(n, block, blocks);
                    const int last = deterministic_ols_chunk_end(n, block, blocks);
                    int position = begin[static_cast<std::size_t>(block)];
                    for (int i = first; i < last; ++i) {
                        if (i == 0 || cluster_ids[i] != cluster_ids[i - 1]) {
                            starts[position] = i;
                            if (position > 0) {
                                ends[position - 1] = i;
                            }
                            ++position;
                        }
                    }
                }
                if (runs > 0) {
                    ends[runs - 1] = n;
                }
            } else {
                run_starts.reserve(static_cast<std::size_t>(range));
                run_ends.reserve(static_cast<std::size_t>(range));
                int i = 0;
                while (i < n) {
                    const int start = i;
                    do {
                        ++i;
                    } while (i < n && (*clusters)(i) == (*clusters)(start));
                    run_starts.push_back(start);
                    run_ends.push_back(i);
                }
            }
            next_cluster = static_cast<int>(run_starts.size());
            std::vector<double> run_scores(
                static_cast<std::size_t>(next_cluster) * static_cast<std::size_t>(p));
            std::vector<double> run_u_sums(static_cast<std::size_t>(next_cluster));
            phase.emplace("ols_cluster_scores");

            // Per-run scores are each accumulated serially by one thread in
            // observation order and combined serially in run order below, so
            // the result is bit-identical at any thread count. The historical
            // 8-thread cap remains an auto-only performance heuristic below
            // the large-n gate. An explicit request is honored up to the
            // OpenMP runtime capacity.
            int cluster_threads = 1;
#ifdef HDFE_USE_OPENMP
            cluster_threads =
                (num_threads_explicit || n >= 4194304)
                    ? std::max(1, omp_get_max_threads())
                    : std::min(std::max(1, omp_get_max_threads()), 8);
#endif
            {
                ObservedOlsRegion observed(
                    parallel_observer, next_cluster > 0, cluster_threads);
#ifdef HDFE_USE_OPENMP
#pragma omp parallel for schedule(static) num_threads(cluster_threads)
#endif
                for (int r = 0; r < next_cluster; ++r) {
                    observed.observe_work();
                    cluster_run_sums(WX, residuals, sqrt_weights, run_starts[static_cast<std::size_t>(r)],
                                     run_ends[static_cast<std::size_t>(r)], p,
                                     run_scores.data() + static_cast<std::size_t>(r) * static_cast<std::size_t>(p),
                                     run_u_sums[static_cast<std::size_t>(r)], inference_scale_loss);
                }
            }

            phase.emplace("ols_cluster_meat");
            Eigen::MatrixXd meat;
            Eigen::VectorXd cluster_ux;
            double cluster_u2 = 0.0;
            combine_cluster_runs(run_scores.data(), run_u_sums.data(), next_cluster, p, meat,
                                 cluster_ux_out ? &cluster_ux : nullptr, cluster_u2);
            auto meat_lower = meat.selfadjointView<Eigen::Lower>();
            phase.emplace("ols_cluster_checks");
            double scale = 1.0;
            const int G = next_cluster;
            if (num_clusters_out) {
                *num_clusters_out = G;
            }
            if (cluster_u2_out) require_cluster_auxiliary_range(cluster_u2,original_X,residuals,original_weights,*clusters);
            if (cluster_u2_out) {
                *cluster_u2_out = cluster_u2;
            }
            if (cluster_ux_out) {
                *cluster_ux_out = std::move(cluster_ux);
            }
            if (G > 1 && df_resid > 0.0) {
                scale = (static_cast<double>(G) / (G - 1.0)) *
                        ((n_effective - 1.0) / df_resid);
            }
            if (inference_meat_needs_wide(meat,original_X,residuals,original_weights,clusters,
                    inference_scale_loss.load(std::memory_order_relaxed)) ||
                inference_sandwich_needs_wide(xtx_inv,meat)) throw OlsInferenceRangeError("cluster meat");
            cov = xtx_inv * meat_lower * xtx_inv;
            cov *= scale;
            if (!ieee_all_finite(cov)) throw OlsInferenceRangeError("covariance scaling overflow");
            return cov;
        }
        // perf/fora-iteracoes-20261206, candidate 4: above eight columns (to kClusterRunsTeamMaxCols), with the
        // identifiers nondecreasing (every cluster one run of rows) and runs (the run-fast test), in reghdfe-comparable
        // fits (the switch of C1), the runs are summed on the team below; their tables are zeroed on the team too
        // (the same zeros, written by blocks instead of by one thread).
        const bool runs_on_team = use_run_fast && nondecreasing && p > 8 && p <= kClusterRunsTeamMaxCols &&
                                  ols_fused_cluster_active();
#if HDFE_LOCAL_CLUSTER_SCORES_ENABLED
        const bool use_local_scores = prepared_valid && runs_on_team;
        if (prepared_valid && !use_local_scores) {
            cluster_score_refusal(*prepared, "consumer_route");
            prepared->release();
        }
#endif
        int run_threads = 1;
#ifdef HDFE_USE_OPENMP
        run_threads = (num_threads_explicit || n >= 4194304)
                          ? std::max(1, omp_get_max_threads())
                          : std::min(std::max(1, omp_get_max_threads()), 8);
#endif
        std::unique_ptr<double[]> team_scores;
        std::unique_ptr<double[]> team_u_sums;
        if (runs_on_team) {
            optimisation::start(optimisation::Feature::Cluster);
#if HDFE_LOCAL_CLUSTER_SCORES_ENABLED
            if (!use_local_scores) {
#endif
            const std::ptrdiff_t cells = static_cast<std::ptrdiff_t>(range) * static_cast<std::ptrdiff_t>(p);
            team_scores.reset(new double[static_cast<std::size_t>(cells)]);
            team_u_sums.reset(new double[static_cast<std::size_t>(range)]);
            double* const zero_scores = team_scores.get();
            double* const zero_u = team_u_sums.get();
            ObservedOlsRegion observed(parallel_observer, cells > 0, run_threads);
#ifdef HDFE_USE_OPENMP
#pragma omp parallel num_threads(run_threads)
#endif
            {
                observed.observe_work();
#ifdef HDFE_USE_OPENMP
#pragma omp for schedule(static) nowait
#endif
                for (std::ptrdiff_t k = 0; k < cells; ++k) {
                    zero_scores[k] = 0.0;
                }
#ifdef HDFE_USE_OPENMP
#pragma omp for schedule(static)
#endif
                for (int g = 0; g < range; ++g) {
                    zero_u[g] = 0.0;
                }
            }
#if HDFE_LOCAL_CLUSTER_SCORES_ENABLED
            }
#endif
        } else {
            aggregated.assign(static_cast<std::size_t>(range) * static_cast<std::size_t>(p), 0.0);
            aggregated_u.assign(static_cast<std::size_t>(range), 0.0);
        }
        double* const cluster_scores =
#if HDFE_LOCAL_CLUSTER_SCORES_ENABLED
            use_local_scores ? prepared->scores.get() :
#endif
            runs_on_team ? team_scores.get() : aggregated.data();
        double* const cluster_u_sums =
#if HDFE_LOCAL_CLUSTER_SCORES_ENABLED
            use_local_scores ? prepared->u.get() :
#endif
            runs_on_team ? team_u_sums.get() : aggregated_u.data();
        std::vector<uint8_t> seen(
#if HDFE_LOCAL_CLUSTER_SCORES_ENABLED
            use_local_scores ? 0U :
#endif
            static_cast<std::size_t>(range), 0);
#if HDFE_LOCAL_CLUSTER_SCORES_ENABLED
        if (use_local_scores) {
            next_cluster = range;
        } else
#endif
        if (use_run_fast) {
            int i = 0;
            if (p <= 8) {
                while (i < n) {
                    const int idx = (*clusters)(i) - min_id;
                    if (!seen[static_cast<std::size_t>(idx)]) {
                        seen[static_cast<std::size_t>(idx)] = 1;
                        ++next_cluster;
                    }

                    double run_score[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
                    double run_u = 0.0;
                    do {
                        const double scaled_u =
                            sqrt_weights ? residuals(i) * (*sqrt_weights)(i) : residuals(i);
                        if (sqrt_weights && inference_nonzero(residuals(i)) &&
                            inference_nonzero((*sqrt_weights)(i)) && inference_bad_product(scaled_u))
                            inference_scale_loss.store(true,std::memory_order_relaxed);
                        for (int j = 0; j < p; ++j) {
                            run_score[j] += WX(i, j) * scaled_u;
                        }
                        double u_score = scaled_u;
                        if (sqrt_weights) {
                            u_score *= (*sqrt_weights)(i);
                        }
                        run_u += u_score;
                        ++i;
                    } while (i < n && ((*clusters)(i) - min_id) == idx);

                    double* score = aggregated.data() +
                                    static_cast<std::size_t>(idx) * static_cast<std::size_t>(p);
                    for (int j = 0; j < p; ++j) {
                        score[static_cast<std::size_t>(j)] += run_score[j];
                    }
                    aggregated_u[static_cast<std::size_t>(idx)] += run_u;
                }
            } else if (runs_on_team) {
                // A worker takes the runs that begin in its blocks of rows (each whole, to its end), sums each in
                // observation order with the statements of the serial loop below, and adds it to that cluster's
                // zeroed entries, which no other run touches; the meat below combines the clusters in cluster order,
                // as before.
                const int blocks = deterministic_ols_chunk_count(n);
                std::vector<int> block_runs(static_cast<std::size_t>(blocks), 0);
                uint8_t* const seen_ids = seen.data();
#if HDFE_MOMENT_KERNELS
                const RunKernels run_sums(WX, residuals, sqrt_weights, p);
#endif
                {
                    ObservedOlsRegion observed(parallel_observer, blocks > 0, run_threads);
#ifdef HDFE_USE_OPENMP
#pragma omp parallel for schedule(static) num_threads(run_threads)
#endif
                    for (int block = 0; block < blocks; ++block) {
                        observed.observe_work();
                        const int first = deterministic_ols_chunk_begin(n, block, blocks);
                        const int last = deterministic_ols_chunk_end(n, block, blocks);
                        double run_score[kClusterRunsTeamMaxCols];
                        int runs = 0;
                        int row = first_owned_run(cluster_ids, first, last);
                        while (row < last) {
                            const int idx = cluster_ids[row] - min_id;
                            for (int j = 0; j < p; ++j) {
                                run_score[j] = 0.0;
                            }
                            double run_u = 0.0;
#if HDFE_MOMENT_KERNELS
                            bool summed = false;
                            if (run_sums.ready()) {
                                int end = row;
                                do {
                                    ++end;
                                } while (end < n && (cluster_ids[end] - min_id) == idx);
                                summed = run_sums(p, row, end, run_score, run_u);
                                if (summed) {
                                    row = end;
                                } else {
                                    std::fill_n(run_score, p, 0.0);
                                    run_u = 0.0;
                                }
                            }
                            if (!summed)
#endif
                            do {
                                const double scaled_u =
                                    sqrt_weights ? residuals(row) * (*sqrt_weights)(row) : residuals(row);
                                if (sqrt_weights && inference_nonzero(residuals(row)) &&
                                    inference_nonzero((*sqrt_weights)(row)) && inference_bad_product(scaled_u))
                                    inference_scale_loss.store(true,std::memory_order_relaxed);
                                for (int j = 0; j < p; ++j) {
                                    run_score[j] += WX(row, j) * scaled_u;
                                }
                                double u_score = scaled_u;
                                if (sqrt_weights) {
                                    u_score *= (*sqrt_weights)(row);
                                }
                                run_u += u_score;
                                ++row;
                            } while (row < n && (cluster_ids[row] - min_id) == idx);

                            double* score = cluster_scores +
                                            static_cast<std::size_t>(idx) * static_cast<std::size_t>(p);
                            for (int j = 0; j < p; ++j) {
                                score[static_cast<std::size_t>(j)] += run_score[j];
                            }
                            cluster_u_sums[static_cast<std::size_t>(idx)] += run_u;
                            seen_ids[static_cast<std::size_t>(idx)] = 1;
                            ++runs;
                        }
                        block_runs[static_cast<std::size_t>(block)] = runs;
                    }
                }
                for (int block = 0; block < blocks; ++block) {
                    next_cluster += block_runs[static_cast<std::size_t>(block)];
                }
            } else {
                std::vector<double> run_score(static_cast<std::size_t>(p), 0.0);
                while (i < n) {
                    const int idx = (*clusters)(i) - min_id;
                    if (!seen[static_cast<std::size_t>(idx)]) {
                        seen[static_cast<std::size_t>(idx)] = 1;
                        ++next_cluster;
                    }

                    std::fill(run_score.begin(), run_score.end(), 0.0);
                    double run_u = 0.0;
                    do {
                        const double scaled_u =
                            sqrt_weights ? residuals(i) * (*sqrt_weights)(i) : residuals(i);
                        if (sqrt_weights && inference_nonzero(residuals(i)) &&
                            inference_nonzero((*sqrt_weights)(i)) && inference_bad_product(scaled_u))
                            inference_scale_loss.store(true,std::memory_order_relaxed);
                        for (int j = 0; j < p; ++j) {
                            run_score[static_cast<std::size_t>(j)] += WX(i, j) * scaled_u;
                        }
                        double u_score = scaled_u;
                        if (sqrt_weights) {
                            u_score *= (*sqrt_weights)(i);
                        }
                        run_u += u_score;
                        ++i;
                    } while (i < n && ((*clusters)(i) - min_id) == idx);

                    double* score = aggregated.data() +
                                    static_cast<std::size_t>(idx) * static_cast<std::size_t>(p);
                    for (int j = 0; j < p; ++j) {
                        score[static_cast<std::size_t>(j)] +=
                            run_score[static_cast<std::size_t>(j)];
                    }
                    aggregated_u[static_cast<std::size_t>(idx)] += run_u;
                }
            }
        } else {
#if defined(HDFE_STATA_WIDE_CLUSTER_SUM)
            const bool by_column = !nondecreasing && num_threads_explicit && n >= 262144 && p >= 9 && p <= 16 &&
                !original_weights && !sqrt_weights && !weights_are_frequencies &&
                WX.data() == original_X.data() && WX.outerStride() == original_X.outerStride() &&
                column_pass.run(WX, residuals, cluster_ids, min_id, range, cluster_scores, cluster_u_sums,
                                seen.data(), next_cluster, parallel_observer);
            if (!by_column)
#endif
            for (int i = 0; i < n; ++i) {
                const int idx = (*clusters)(i) - min_id;
                if (!seen[static_cast<std::size_t>(idx)]) {
                    seen[static_cast<std::size_t>(idx)] = 1;
                    ++next_cluster;
                }
                const double scaled_u =
                    sqrt_weights ? residuals(i) * (*sqrt_weights)(i) : residuals(i);
                if (sqrt_weights && inference_nonzero(residuals(i)) &&
                    inference_nonzero((*sqrt_weights)(i)) && inference_bad_product(scaled_u))
                    inference_scale_loss.store(true,std::memory_order_relaxed);
                double* score = aggregated.data() +
                                static_cast<std::size_t>(idx) * static_cast<std::size_t>(p);
                for (int j = 0; j < p; ++j) {
                    score[static_cast<std::size_t>(j)] += WX(i, j) * scaled_u;
                }
                double u_score = scaled_u;
                if (sqrt_weights) {
                    u_score *= (*sqrt_weights)(i);
                }
                aggregated_u[static_cast<std::size_t>(idx)] += u_score;
            }
        }
        Eigen::MatrixXd meat = Eigen::MatrixXd::Zero(p, p);
        auto meat_lower = meat.selfadjointView<Eigen::Lower>();
        Eigen::VectorXd cluster_ux;
        if (cluster_ux_out) {
            cluster_ux = Eigen::VectorXd::Zero(p);
        }
        double cluster_u2 = 0.0;
#if defined(HDFE_STATA_WIDE_CLUSTER_SUM)
        WideClusterSum wide_sum(p, next_cluster, range, true, nondecreasing,
                                original_weights || sqrt_weights || weights_are_frequencies);
        if (wide_sum.fixed) {
            const auto& sums = cluster_ux_out ? wide_cluster_sums<true, true> : wide_cluster_sums<false, true>;
            sums[p - 9](cluster_scores, cluster_u_sums, range, seen.data(), meat, cluster_ux, cluster_u2);
        } else
#endif
#if HDFE_LOCAL_CLUSTER_SCORES_ENABLED
        const bool meat_ready = use_local_scores && local_cluster_meat(*prepared, meat, cluster_ux, cluster_u2, parallel_observer);
        if (use_local_scores && !meat_ready && prepared->trace)
            std::fprintf(stderr, "cpu_profile label=local_cluster_meat used=0 reason=fp_team\n");
        if (!meat_ready)
#endif
#if HDFE_MOMENT_KERNELS
        // A cluster without rows has zero scores, which change no sum.
        if (runs_on_team && score_kernels(p)) {
            combine_cluster_runs(cluster_scores, cluster_u_sums, range, p, meat, cluster_ux_out ? &cluster_ux : nullptr,
                                 cluster_u2, true);
        } else
#endif
        for (int g = 0; g < range; ++g) {
            if (
#if HDFE_LOCAL_CLUSTER_SCORES_ENABLED
                !use_local_scores &&
#endif
                !seen[static_cast<std::size_t>(g)]) {
                continue;
            }
            const Eigen::Map<const Eigen::VectorXd> score(
                cluster_scores + static_cast<std::size_t>(g) * static_cast<std::size_t>(p), p);
            meat_lower.rankUpdate(score, 1.0);
            const double ug = cluster_u_sums[static_cast<std::size_t>(g)];
            cluster_u2 += ug * ug;
            if (cluster_ux_out) {
                cluster_ux.noalias() += ug * score;
            }
        }
#if defined(HDFE_STATA_WIDE_CLUSTER_SUM)
        wide_sum.stop();
#endif
        double scale = 1.0;
        const int G = next_cluster;
        if (num_clusters_out) {
            *num_clusters_out = G;
        }
        if (cluster_u2_out) require_cluster_auxiliary_range(cluster_u2,original_X,residuals,original_weights,*clusters);
        if (cluster_u2_out) {
            *cluster_u2_out = cluster_u2;
        }
        if (cluster_ux_out) {
            *cluster_ux_out = std::move(cluster_ux);
        }
        if (G > 1 && df_resid > 0.0) {
            scale = (static_cast<double>(G) / (G - 1.0)) *
                    ((n_effective - 1.0) / df_resid);
        }
        if (inference_meat_needs_wide(meat,original_X,residuals,original_weights,clusters,
                inference_scale_loss.load(std::memory_order_relaxed)) ||
            inference_sandwich_needs_wide(xtx_inv,meat)) throw OlsInferenceRangeError("cluster meat");
        cov = xtx_inv * meat_lower * xtx_inv;
        cov *= scale;
        if (!ieee_all_finite(cov)) throw OlsInferenceRangeError("covariance scaling overflow");
        if (runs_on_team) optimisation::accept(optimisation::Feature::Cluster, 2);
#if defined(HDFE_STATA_WIDE_CLUSTER_SUM)
        wide_sum.accept();
        column_pass.accept();
#endif
        return cov;
    }

    // Remaining sparse cases build and combine the scores in series.
    // Both intervals are already part of ols_cluster_scan.
    std::optional<OlsPhaseTimer> sparse_phase;
    if (ols_profile_enabled()) sparse_phase.emplace("ols_cluster_sparse_serial_scores");
    std::unordered_map<int, int> cluster_map;
    cluster_map.reserve(static_cast<std::size_t>(n));
    aggregated.reserve(static_cast<std::size_t>(n) * static_cast<std::size_t>(p) /
                       static_cast<std::size_t>(8));
    aggregated_u.reserve(static_cast<std::size_t>(n) / static_cast<std::size_t>(8));
    for (int i = 0; i < n; ++i) {
        const int raw_id = (*clusters)(i);
        auto it = cluster_map.find(raw_id);
        int cluster_idx;
        if (it == cluster_map.end()) {
            cluster_idx = next_cluster;
            ++next_cluster;
            cluster_map.emplace(raw_id, cluster_idx);
            aggregated.resize(static_cast<std::size_t>(next_cluster) * static_cast<std::size_t>(p),
                              0.0);
            aggregated_u.resize(static_cast<std::size_t>(next_cluster), 0.0);
        } else {
            cluster_idx = it->second;
        }
        const double scaled_u = sqrt_weights ? residuals(i) * (*sqrt_weights)(i) : residuals(i);
        if (sqrt_weights && inference_nonzero(residuals(i)) &&
            inference_nonzero((*sqrt_weights)(i)) && inference_bad_product(scaled_u))
            inference_scale_loss.store(true,std::memory_order_relaxed);
        double* score = aggregated.data() +
                        static_cast<std::size_t>(cluster_idx) * static_cast<std::size_t>(p);
        for (int j = 0; j < p; ++j) {
            score[static_cast<std::size_t>(j)] += WX(i, j) * scaled_u;
        }
        double u_score = scaled_u;
        if (sqrt_weights) {
            u_score *= (*sqrt_weights)(i);
        }
        aggregated_u[static_cast<std::size_t>(cluster_idx)] += u_score;
    }
    if (sparse_phase) sparse_phase.emplace("ols_cluster_sparse_serial_combine");
    Eigen::MatrixXd meat = Eigen::MatrixXd::Zero(p, p);
    auto meat_lower = meat.selfadjointView<Eigen::Lower>();
    Eigen::VectorXd cluster_ux;
    if (cluster_ux_out) {
        cluster_ux = Eigen::VectorXd::Zero(p);
    }
    double cluster_u2 = 0.0;
#if defined(HDFE_STATA_WIDE_CLUSTER_SUM)
    WideClusterSum wide_sum(p, next_cluster, next_cluster, false, nondecreasing,
                            original_weights || sqrt_weights || weights_are_frequencies);
    if (wide_sum.fixed) {
        const auto& sums = cluster_ux_out ? wide_cluster_sums<true, false> : wide_cluster_sums<false, false>;
        sums[p - 9](aggregated.data(), aggregated_u.data(), next_cluster, nullptr, meat, cluster_ux, cluster_u2);
    } else
#endif
    for (int g = 0; g < next_cluster; ++g) {
        const Eigen::Map<const Eigen::VectorXd> score(
            aggregated.data() + static_cast<std::size_t>(g) * static_cast<std::size_t>(p), p);
        meat_lower.rankUpdate(score, 1.0);
        const double ug = aggregated_u[static_cast<std::size_t>(g)];
        cluster_u2 += ug * ug;
        if (cluster_ux_out) {
            cluster_ux.noalias() += ug * score;
        }
    }
#if defined(HDFE_STATA_WIDE_CLUSTER_SUM)
    wide_sum.stop();
#endif
    sparse_phase.reset();
    double scale = 1.0;
    const int G = next_cluster;
    if (num_clusters_out) {
        *num_clusters_out = G;
    }
    if (cluster_u2_out) require_cluster_auxiliary_range(cluster_u2,original_X,residuals,original_weights,*clusters);
    if (cluster_u2_out) {
        *cluster_u2_out = cluster_u2;
    }
    if (cluster_ux_out) {
        *cluster_ux_out = std::move(cluster_ux);
    }
    if (G > 1 && df_resid > 0.0) {
        scale = (static_cast<double>(G) / (G - 1.0)) *
                ((n_effective - 1.0) / df_resid);
    }
    if (inference_meat_needs_wide(meat,original_X,residuals,original_weights,clusters,
            inference_scale_loss.load(std::memory_order_relaxed)) ||
        inference_sandwich_needs_wide(xtx_inv,meat)) throw OlsInferenceRangeError("cluster meat");
    cov = xtx_inv * meat_lower * xtx_inv;
    cov *= scale;
    if (!ieee_all_finite(cov)) throw OlsInferenceRangeError("covariance scaling overflow");
#if defined(HDFE_STATA_WIDE_CLUSTER_SUM)
    wide_sum.accept();
#endif
    return cov;
}

// WX is a view (L3.1-C, C1): the caller's matrix without weights, its scaled copy with them.
// C2: wx_ones / x_ones say that WX / original_X carry, after their columns, a column of
// ones they do not hold. wx_ones only without weights, where that column of WX is 1.0:
// each row then adds scaled_u to the last sum, the same double that 1.0 * scaled_u gives,
// fused or not, into the same sum in the same row order.
Eigen::MatrixXd compute_cluster_meat(const Eigen::Ref<const Eigen::MatrixXd>& WX,
                                     const Eigen::Ref<const Eigen::MatrixXd>& original_X,
                                     const Eigen::VectorXd& residuals,
                                     const Eigen::VectorXd* original_weights,
                                     const Eigen::VectorXd* sqrt_weights,
                                     const Eigen::VectorXi& clusters,
                                     int* num_clusters_out,
                                     bool wx_ones,
                                     bool x_ones,
                                     bool judge_terms = false,
                                     bool rounded_residuals = false) {
    const int px = static_cast<int>(WX.cols());  // columns read from WX
    const int p = px + (wx_ones ? 1 : 0);         // width of the scores and of the meat
    const int n = static_cast<int>(WX.rows());
    if (clusters.size() != n) {
        throw std::runtime_error("Cluster vector length must equal the number of observations");
    }
    if (wx_ones && sqrt_weights) {
        throw std::logic_error("implicit column of ones with weighted scores in multiway meat");
    }
    int min_id = clusters(0);
    int max_id = clusters(0);
    int adjacent_matches = 0;
    for (int i = 1; i < n; ++i) {
        const int v = clusters(i);
        min_id = std::min(min_id, v);
        max_id = std::max(max_id, v);
        if (v == clusters(i - 1)) {
            ++adjacent_matches;
        }
    }
    const long long range_ll =
        static_cast<long long>(max_id) - static_cast<long long>(min_id) + 1LL;
    constexpr long long kDenseRangeCap = 50000000LL;
    const bool dense_ok =
        min_id >= 0 && range_ll > 0 && range_ll <= kDenseRangeCap &&
        range_ll <= static_cast<long long>(n) * 2LL;
    const int range = dense_ok ? static_cast<int>(range_ll) : 0;

    bool scale_loss=rounded_residuals;
    std::vector<double> aggregated;
    int next_cluster = 0;
    if (dense_ok) {
        const double run_frac =
            (n > 1) ? static_cast<double>(adjacent_matches) / static_cast<double>(n - 1) : 0.0;
        constexpr double kRunFastThreshold = 0.20;
        const bool use_run_fast = (run_frac >= kRunFastThreshold);
        aggregated.assign(static_cast<std::size_t>(range) * static_cast<std::size_t>(p), 0.0);
        std::vector<uint8_t> seen(static_cast<std::size_t>(range), 0);
        if (use_run_fast) {
            int i = 0;
            if (p <= 8) {
                while (i < n) {
                    const int idx = clusters(i) - min_id;
                    if (!seen[static_cast<std::size_t>(idx)]) {
                        seen[static_cast<std::size_t>(idx)] = 1;
                        ++next_cluster;
                    }

                    double run_score[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
                    do {
                        const double scaled_u =
                            sqrt_weights ? residuals(i) * (*sqrt_weights)(i) : residuals(i);
                        if (sqrt_weights && inference_nonzero(residuals(i)) &&
                            inference_nonzero((*sqrt_weights)(i)) && inference_bad_product(scaled_u)) scale_loss=true;
                        for (int j = 0; j < px; ++j) {
                            run_score[j] += WX(i, j) * scaled_u;
                        }
                        if (wx_ones) run_score[px] += scaled_u;
                        ++i;
                    } while (i < n && (clusters(i) - min_id) == idx);

                    double* score = aggregated.data() +
                                    static_cast<std::size_t>(idx) * static_cast<std::size_t>(p);
                    for (int j = 0; j < p; ++j) {
                        score[static_cast<std::size_t>(j)] += run_score[j];
                    }
                }
            } else {
                std::vector<double> run_score(static_cast<std::size_t>(p), 0.0);
                while (i < n) {
                    const int idx = clusters(i) - min_id;
                    if (!seen[static_cast<std::size_t>(idx)]) {
                        seen[static_cast<std::size_t>(idx)] = 1;
                        ++next_cluster;
                    }

                    std::fill(run_score.begin(), run_score.end(), 0.0);
                    do {
                        const double scaled_u =
                            sqrt_weights ? residuals(i) * (*sqrt_weights)(i) : residuals(i);
                        if (sqrt_weights && inference_nonzero(residuals(i)) &&
                            inference_nonzero((*sqrt_weights)(i)) && inference_bad_product(scaled_u)) scale_loss=true;
                        for (int j = 0; j < px; ++j) {
                            run_score[static_cast<std::size_t>(j)] += WX(i, j) * scaled_u;
                        }
                        if (wx_ones) run_score[static_cast<std::size_t>(px)] += scaled_u;
                        ++i;
                    } while (i < n && (clusters(i) - min_id) == idx);

                    double* score = aggregated.data() +
                                    static_cast<std::size_t>(idx) * static_cast<std::size_t>(p);
                    for (int j = 0; j < p; ++j) {
                        score[static_cast<std::size_t>(j)] +=
                            run_score[static_cast<std::size_t>(j)];
                    }
                }
            }
        } else {
            for (int i = 0; i < n; ++i) {
                const int idx = clusters(i) - min_id;
                if (!seen[static_cast<std::size_t>(idx)]) {
                    seen[static_cast<std::size_t>(idx)] = 1;
                    ++next_cluster;
                }
                const double scaled_u =
                    sqrt_weights ? residuals(i) * (*sqrt_weights)(i) : residuals(i);
                if (sqrt_weights && inference_nonzero(residuals(i)) &&
                    inference_nonzero((*sqrt_weights)(i)) && inference_bad_product(scaled_u)) scale_loss=true;
                double* score = aggregated.data() +
                                static_cast<std::size_t>(idx) * static_cast<std::size_t>(p);
                for (int j = 0; j < px; ++j) {
                    score[static_cast<std::size_t>(j)] += WX(i, j) * scaled_u;
                }
                if (wx_ones) score[static_cast<std::size_t>(px)] += scaled_u;
            }
        }
        Eigen::MatrixXd meat = Eigen::MatrixXd::Zero(p, p);
        auto meat_lower = meat.selfadjointView<Eigen::Lower>();
        for (int g = 0; g < range; ++g) {
            if (!seen[static_cast<std::size_t>(g)]) {
                continue;
            }
            const Eigen::Map<const Eigen::VectorXd> score(
                aggregated.data() + static_cast<std::size_t>(g) * static_cast<std::size_t>(p), p);
            meat_lower.rankUpdate(score, 1.0);
        }
        if (num_clusters_out) {
            *num_clusters_out = next_cluster;
        }
        if (inference_meat_needs_wide(meat,original_X,residuals,original_weights,&clusters,scale_loss,false,x_ones,judge_terms))
            throw OlsInferenceRangeError("multiway component meat");
        return meat.selfadjointView<Eigen::Lower>();
    }

    std::unordered_map<int, int> cluster_map;
    cluster_map.reserve(static_cast<std::size_t>(n));
    aggregated.reserve(static_cast<std::size_t>(n) * static_cast<std::size_t>(p) /
                       static_cast<std::size_t>(8));
    for (int i = 0; i < n; ++i) {
        const int raw_id = clusters(i);
        auto it = cluster_map.find(raw_id);
        int cluster_idx;
        if (it == cluster_map.end()) {
            cluster_idx = next_cluster;
            ++next_cluster;
            cluster_map.emplace(raw_id, cluster_idx);
            aggregated.resize(static_cast<std::size_t>(next_cluster) * static_cast<std::size_t>(p),
                              0.0);
        } else {
            cluster_idx = it->second;
        }
        const double scaled_u = sqrt_weights ? residuals(i) * (*sqrt_weights)(i) : residuals(i);
        if (sqrt_weights && inference_nonzero(residuals(i)) &&
            inference_nonzero((*sqrt_weights)(i)) && inference_bad_product(scaled_u)) scale_loss=true;
        double* score = aggregated.data() +
                        static_cast<std::size_t>(cluster_idx) * static_cast<std::size_t>(p);
        for (int j = 0; j < px; ++j) {
            score[static_cast<std::size_t>(j)] += WX(i, j) * scaled_u;
        }
        if (wx_ones) score[static_cast<std::size_t>(px)] += scaled_u;
    }
    Eigen::MatrixXd meat = Eigen::MatrixXd::Zero(p, p);
    auto meat_lower = meat.selfadjointView<Eigen::Lower>();
    for (int g = 0; g < next_cluster; ++g) {
        const Eigen::Map<const Eigen::VectorXd> score(
            aggregated.data() + static_cast<std::size_t>(g) * static_cast<std::size_t>(p), p);
        meat_lower.rankUpdate(score, 1.0);
    }
    if (num_clusters_out) {
        *num_clusters_out = next_cluster;
    }
    if (inference_meat_needs_wide(meat,original_X,residuals,original_weights,&clusters,scale_loss,false,x_ones,judge_terms))
        throw OlsInferenceRangeError("multiway component meat");
    return meat.selfadjointView<Eigen::Lower>();
}

Eigen::VectorXi combine_clusters(const std::vector<Eigen::VectorXi>& clusters,
                                 const std::vector<int>& dims) {
    if (dims.empty()) {
        throw std::runtime_error("Cannot combine an empty set of cluster dimensions");
    }
    const int n = clusters[static_cast<std::size_t>(dims[0])].size();
    for (const int d : dims) {
        if (clusters[static_cast<std::size_t>(d)].size() != n) {
            throw std::runtime_error("All cluster vectors must have the same length");
        }
    }
    if (dims.size() == 1) {
        return clusters[static_cast<std::size_t>(dims[0])];
    }

    Eigen::VectorXi current = clusters[static_cast<std::size_t>(dims[0])];
    for (std::size_t pos = 1; pos < dims.size(); ++pos) {
        const Eigen::VectorXi& next = clusters[static_cast<std::size_t>(dims[pos])];
        std::unordered_map<std::uint64_t, int> map;
        map.reserve(static_cast<std::size_t>(n));
        Eigen::VectorXi combined(n);
        int next_id = 0;
        for (int i = 0; i < n; ++i) {
            const std::uint32_t a = static_cast<std::uint32_t>(current(i));
            const std::uint32_t b = static_cast<std::uint32_t>(next(i));
            const std::uint64_t key = (static_cast<std::uint64_t>(a) << 32) | b;
            auto it = map.find(key);
            if (it == map.end()) {
                map.emplace(key, next_id);
                combined(i) = next_id;
                ++next_id;
            } else {
                combined(i) = it->second;
            }
        }
        current = std::move(combined);
    }
    return current;
}

Eigen::MatrixXd compute_covariance_multiway(const Eigen::MatrixXd& xtx_inv,
                                            const Eigen::Ref<const Eigen::MatrixXd>& WX,
                                            const Eigen::Ref<const Eigen::MatrixXd>& original_X,
                                            const Eigen::VectorXd& residuals,
                                            const Eigen::VectorXd* original_weights,
                                            const Eigen::VectorXd* sqrt_weights,
                                            const std::vector<Eigen::VectorXi>& clusters,
                                            double df_resid,
                                            double n_effective,
                                            int* num_clusters_out,
                                            ClusterDofMethod g_df,
                                            bool g_adj,
                                            const char* site = nullptr,
                                            ClusterPasses* produce = nullptr,
                                            const ClusterPasses* consume = nullptr,
                                            bool wx_ones = false,
                                            bool x_ones = false,
                                            bool judge_terms = false,
                                            bool rounded_residuals = false) {
    // C2 (L3.1-C): wx_ones / x_ones, see compute_cluster_meat. judge_terms: a term
    // below the normal range is judged against its total instead of refusing the meat.
    const int p = static_cast<int>(WX.cols()) + (wx_ones ? 1 : 0);
    const int n = static_cast<int>(WX.rows());
    const int m = static_cast<int>(clusters.size());
    if (m <= 0) {
        throw std::runtime_error("At least one cluster dimension is required");
    }
    if (m > 20) {
        throw std::runtime_error("Multi-way clustering supports up to 20 cluster dimensions");
    }
    for (const auto& c : clusters) {
        if (c.size() != n) {
            throw std::runtime_error("Cluster vector length must equal the number of observations");
        }
    }

    // Phase 5b (DESENHO_FASE5B.md): with a carrier the distinct counts are the G of
    // the meats of one dimension, which run anyway; the producer keeps the G of every
    // mask, and the pair when asked, in a local pending state moved into the carrier
    // only after the last range check below; a consumer lends the producer's pair to
    // mask 3. The vectors the meats and their dispatcher see are today's, element by
    // element; anything else about the carrier, or the switch off, gives today's code.
    if (!cluster_shared_passes_enabled()) {
        produce = nullptr;
        consume = nullptr;
    }
    const std::size_t masks = (static_cast<std::size_t>(1) << m) - 1;
    const bool consuming = consume && consume->ready && consume->source == &clusters &&
                           consume->mask_counts.size() == masks;
    const bool producing = !consuming && produce && !produce->ready && produce->source == nullptr &&
                           produce->mask_counts.empty() && produce->pair.size() == 0;
    const bool shared = consuming || producing;
    const bool lend_pair = consuming && m == 2 && consume->pair.size() == n;
    std::vector<int> pending_counts;
    Eigen::VectorXi pending_pair;

    int min_clusters = std::numeric_limits<int>::max();
    if (!shared) {
        for (const auto& c : clusters) {
            std::unordered_map<int, int> uniq;
            uniq.reserve(static_cast<std::size_t>(n));
            for (int i = 0; i < n; ++i) {
                uniq.emplace(c(i), 1);
            }
            min_clusters = std::min(min_clusters, static_cast<int>(uniq.size()));
        }
        if (num_clusters_out) {
            *num_clusters_out = (min_clusters == std::numeric_limits<int>::max()) ? 0 : min_clusters;
        }
    } else {
        pending_counts.assign(masks, 0);
    }

    Eigen::MatrixXd meat_total = Eigen::MatrixXd::Zero(p, p);
    const std::uint64_t max_mask = (static_cast<std::uint64_t>(1) << m);
    std::vector<int> dims;
    dims.reserve(static_cast<std::size_t>(m));
    const bool captured =
        producing && produce->want_pair && m == 2 && produce->network &&
        produce->network->clusters == &clusters && !wx_ones && !x_ones &&
        !original_weights && !sqrt_weights && WX.data() == original_X.data() &&
        produce->network->form(original_X, residuals, g_df, g_adj);
    if (captured) {
        pending_counts = produce->network->counts;
        meat_total = produce->network->raw.topLeftCorner(p,p);
    }
    for (std::uint64_t mask = 1; !captured && mask < max_mask; ++mask) {
        dims.clear();
        for (int j = 0; j < m; ++j) {
            if (mask & (static_cast<std::uint64_t>(1) << j)) {
                dims.push_back(j);
            }
        }
        const Eigen::VectorXi* lent = (lend_pair && mask == 3) ? &consume->pair : nullptr;
        Eigen::VectorXi combined;
        if (!lent) combined = combine_clusters(clusters, dims);
        int G = 0;
        Eigen::MatrixXd meat = compute_cluster_meat(WX,original_X,residuals,original_weights,sqrt_weights,
                                                    lent ? *lent : combined,&G,wx_ones,x_ones,
                                                    judge_terms,rounded_residuals);
        if (shared) pending_counts[static_cast<std::size_t>(mask - 1)] = G;
        if (producing && produce->want_pair && m == 2 && mask == 3) pending_pair = std::move(combined);
        double scale = 1.0;
        if (g_df == ClusterDofMethod::Conventional && g_adj && G > 1) {
            scale = static_cast<double>(G) / (G - 1.0);
        }
        const double sign = (dims.size() % 2 == 1) ? 1.0 : -1.0;
        meat_total.noalias() += sign * scale * meat;
    }
    if (shared) {
        // The minimum over the masks of one dimension: today's count, exactly.
        for (int d = 0; d < m; ++d) {
            min_clusters = std::min(min_clusters, pending_counts[(static_cast<std::size_t>(1) << d) - 1]);
        }
        if (num_clusters_out) {
            *num_clusters_out = (min_clusters == std::numeric_limits<int>::max()) ? 0 : min_clusters;
        }
    }

    double scale = 1.0;
    if (df_resid > 0.0) {
        scale *= (n_effective - 1.0) / df_resid;
    }
    if (g_df == ClusterDofMethod::Min && g_adj && min_clusters > 1) {
        scale *= static_cast<double>(min_clusters) / (min_clusters - 1.0);
    }

    if (inference_sandwich_needs_wide(xtx_inv,meat_total)) throw OlsInferenceRangeError("multiway sandwich products");
    Eigen::MatrixXd cov = xtx_inv * meat_total * xtx_inv;
    cov *= scale;
    if (!ieee_all_finite(cov)) throw OlsInferenceRangeError("multiway covariance scaling overflow");
    if (captured) produce->network->consumed = true;
    if (producing) {
        // Published only now, after the last check: ownership moves, nothing is copied.
        produce->mask_counts = std::move(pending_counts);
        produce->pair = std::move(pending_pair);
        produce->source = &clusters;
        produce->ready = true;
    }
    if (site && ols_profile_enabled()) {
        std::fprintf(stderr, "cpu_profile label=cluster_passes site=%s counts=%s pair=%s\n", site,
                     shared ? "carrier" : "recount",
                     captured ? "scores" : lend_pair ? "shared" : "built");
    }
    return cov;
}

bool wide_augmented_meat_positive_definite(const std::vector<OlsWide>& meat,
    const std::vector<OlsWide>& cross, OlsWide total, int p) {
    // The augmented score meat is congruent to the full IV covariance.
    // Classify before the weak-design bread amplifies binary64 rounding.
    // Strict LDL' pivots: no eigenvalue floor and no fit refusal on uncertainty.
    const int q = p + 1;
    std::vector<OlsWide> lower(static_cast<std::size_t>(q)*q), diagonal(q);
    for (int k=0;k<q;++k) {
        OlsWide pivot = k<p ? meat[static_cast<std::size_t>(k)*p+k] : total;
        for (int j=0;j<k;++j) {
            const OlsWide value = lower[static_cast<std::size_t>(k)*q+j];
            pivot -= value*value*diagonal[j];
        }
        if (!pivot.finite() || !(pivot>OlsWide(0))) return false;
        diagonal[k] = pivot;
        for (int i=k+1;i<q;++i) {
            OlsWide value = i<p ? meat[static_cast<std::size_t>(i)*p+k] : cross[k];
            for (int j=0;j<k;++j)
                value -= lower[static_cast<std::size_t>(i)*q+j]*
                         lower[static_cast<std::size_t>(k)*q+j]*diagonal[j];
            value = value/pivot;
            if (!value.finite()) return false;
            lower[static_cast<std::size_t>(i)*q+k] = value;
        }
    }
    return true;
}

OlsResult run_ols_wide(const Eigen::VectorXd& y,const Eigen::Ref<const Eigen::MatrixXd>& X,
    const Eigen::VectorXd* weights,const Eigen::VectorXi* cluster,
    const std::vector<Eigen::VectorXi>* multiway,StandardErrorType se_type,
    double tss,double within_tss,double n_effective,bool frequency,
    const Eigen::Ref<const Eigen::MatrixXd>* residual_design,ParallelWorkObserver* observer,
    ClusterDofMethod g_df,bool g_adj,const Eigen::MatrixXd* score_low,
    const Eigen::VectorXd* normalization_means,
    Eigen::VectorXd* intercept_covariance,
    OlsWideCovariance* covariance_wide,
    DkraayInfluences* dkraay_influences,
    const OlsResponseOriginShift* selected_origins) {
    using Number=OlsWide;
    using Matrix=std::vector<Number>;
    const int n=static_cast<int>(y.size()),p=static_cast<int>(X.cols());
    const std::size_t square=static_cast<std::size_t>(p)*p;
    auto fail=[](const char* why) {throw std::runtime_error(std::string("OLS extended precision: ")+why+"; no estimates returned");};
    if(!ieee_all_finite(y) || !ieee_all_finite(X)) fail("input is not finite");
    if(weights && (weights->size()!=n || !ieee_all_finite(*weights) || weights->minCoeff()<0)) fail("invalid weights");
    if(residual_design && !ieee_all_finite(*residual_design)) fail("actual-regressor design is not finite");
    if(score_low && (score_low->rows()!=n || score_low->cols()!=p || !ieee_all_finite(*score_low))) fail("invalid score low part");
    const bool capture_intercept = normalization_means && intercept_covariance;
    const bool retain_covariance = covariance_wide && capture_intercept;
    const bool retain_cluster_covariance = retain_covariance && multiway &&
                                            se_type == StandardErrorType::Cluster;
    const bool retain_dkraay = dkraay_influences && cluster && !multiway &&
                              se_type == StandardErrorType::Cluster;
    if (dkraay_influences && !retain_dkraay) fail("DK requires one time-cluster vector");
    if (retain_covariance) covariance_wide->values.setZero(p+1, p+1);
    if(capture_intercept && (normalization_means->size()!=p || !ieee_all_finite(*normalization_means))) fail("invalid intercept normalization means");
    auto score_coordinate=[&](int row,int column) {
        return score_low ? Number::pair(X(row,column),(*score_low)(row,column)) : Number(X(row,column));
    };
    std::vector<double> scales(p),origins(p,0.0);
    std::vector<Number> shifts(p);
    int constant=selected_origins ? selected_origins->design.constant : -1;
    if (!selected_origins) for(int j=0;j<p && constant<0;++j)
        if(X(0,j)!=0.0 && (X.col(j).array()==X(0,j)).all() &&
           (!score_low || (score_low->col(j).array()==(*score_low)(0,j)).all())) constant=j;
    if(constant>=0) for(int j=0;j<p;++j) if(j!=constant) {
        origins[j]=selected_origins ? selected_origins->design.origins[j] : X(0,j);
        shifts[j]=Number(origins[j])/score_coordinate(0,constant);
    }
    auto coordinate=[&](int row,int column,bool actual) {
        const bool original=actual && residual_design;
        Number value=original ? Number((*residual_design)(row,column)) : score_coordinate(row,column);
        if(constant>=0 && column!=constant) {
            const Number c=original ? Number((*residual_design)(row,constant)) : score_coordinate(row,constant);
            const Number origin=score_coordinate(0,constant);
            if(c.hi==origin.hi && c.lo==origin.lo) value-=Number(origins[column]);
            else value-=shifts[column]*c;
        }
        return value;
    };
    Matrix inverse_scales(p);WideTermRange normalized;
    for(int j=0;j<p;++j) {
        scales[j]=0.0;double smallest=std::numeric_limits<double>::infinity();
        for(int row=0;row<n;++row) {
            const Number value=coordinate(row,j,false);const double magnitude=std::abs(value.value());
            if (!value.finite()) throw OlsInferenceRangeError("wide design centering overflow");
            if (inference_nonzero(value) && !inference_nonzero(magnitude))
                throw OlsInferenceRangeError("wide design normalization lost a nonzero coordinate");
            if (constant>=0 && j!=constant && !inference_nonzero(value) && X(row,j)!=origins[j])
                throw OlsInferenceRangeError("wide design centering lost a nonzero coordinate");
            scales[j]=std::max(scales[j],magnitude);
            if (inference_nonzero(magnitude)) smallest=std::min(smallest,magnitude);
        }
        if(!(scales[j]>0)) fail("selected design is rank deficient");
        inverse_scales[j]=Number(1)/Number(scales[j]);
        (void)normalized.product(Number(smallest),inverse_scales[j]);
    }
    const double y_origin=selected_origins ? selected_origins->response : (constant>=0 ? y[0] : 0.0);
    const Number response_shift=constant>=0 ? Number(y_origin)/score_coordinate(0,constant) : Number();
    auto response_coordinate=[&](int row,bool actual) {
        Number value(y[row]);
        if(actual && residual_design && constant>=0 &&
           ((*residual_design)(row,constant)!=X(0,constant) || (score_low && (*score_low)(0,constant)!=0.0)))
            value-=response_shift*Number((*residual_design)(row,constant));
        else value-=Number(y_origin);
        return value;
    };
    double y_scale=0,smallest_y=std::numeric_limits<double>::infinity();
    for(int row=0;row<n;++row) {
        const Number value=response_coordinate(row,false);const double magnitude=std::abs(value.value());
        if (!value.finite()) throw OlsInferenceRangeError("wide response centering overflow");
        if ((inference_nonzero(value) && !inference_nonzero(magnitude)) ||
            (constant>=0 && !inference_nonzero(value) && y[row]!=y_origin))
            throw OlsInferenceRangeError("wide response normalization lost a nonzero coordinate");
        y_scale=std::max(y_scale,magnitude);
        if (inference_nonzero(magnitude)) smallest_y=std::min(smallest_y,magnitude);
    }
    if(!(y_scale>0)) y_scale=1;
    const Number inverse_y=Number(1)/Number(y_scale);
    if (ieee_finite(smallest_y)) (void)normalized.product(Number(smallest_y),inverse_y);
    if (normalized.loss) throw OlsInferenceRangeError("wide normalization overflow");
    int threads=1;
#ifdef HDFE_USE_OPENMP
    threads=std::max(1,omp_get_max_threads());
#endif
    const int chunks=deterministic_ols_chunk_count(n);
    const std::size_t stride=square+p+(capture_intercept ? 1 : 0);
    Matrix partial(static_cast<std::size_t>(chunks)*stride);
    {
        ObservedOlsRegion observed(observer,chunks>0,threads);
#ifdef HDFE_USE_OPENMP
#pragma omp parallel for schedule(static) num_threads(threads)
#endif
        for(int chunk=0;chunk<chunks;++chunk) {
            observed.observe_work();Matrix row(p);
            auto* values=partial.data()+static_cast<std::size_t>(chunk)*stride;
            for(int i=deterministic_ols_chunk_begin(n,chunk,chunks);i<deterministic_ols_chunk_end(n,chunk,chunks);++i) {
                const Number w(weights ? (*weights)[i] : 1),response=response_coordinate(i,false)*inverse_y;
                if(capture_intercept) values[square+p]+=w;
                for(int j=0;j<p;++j) row[j]=coordinate(i,j,false)*inverse_scales[j];
                for(int j=0;j<p;++j) {
                    values[square+j]+=w*row[j]*response;
                    for(int k=0;k<=j;++k) values[static_cast<std::size_t>(j)*p+k]+=w*row[j]*row[k];
                }
            }
        }
    }
    Matrix gram(square),rhs(p);
    Number intercept_weight_sum;
    for(int chunk=0;chunk<chunks;++chunk) {
        const auto* values=partial.data()+static_cast<std::size_t>(chunk)*stride;
        if(capture_intercept) intercept_weight_sum+=values[square+p];
        for(int j=0;j<p;++j) {
            rhs[j]+=values[square+j];
            for(int k=0;k<=j;++k) gram[static_cast<std::size_t>(j)*p+k]+=values[static_cast<std::size_t>(j)*p+k];
        }
    }
    Matrix lower(square),diagonal(p);
    for(int k=0;k<p;++k) {
        Number pivot=gram[static_cast<std::size_t>(k)*p+k];
        for(int j=0;j<k;++j) pivot-=lower[static_cast<std::size_t>(k)*p+j]*lower[static_cast<std::size_t>(k)*p+j]*diagonal[j];
        if(!pivot.finite() || !(pivot.value()>0)) fail("cannot establish positive numerical rank");
        diagonal[k]=pivot;lower[static_cast<std::size_t>(k)*p+k]=Number(1);
        for(int i=k+1;i<p;++i) {
            Number value=gram[static_cast<std::size_t>(i)*p+k];
            for(int j=0;j<k;++j) value-=lower[static_cast<std::size_t>(i)*p+j]*diagonal[j]*lower[static_cast<std::size_t>(k)*p+j];
            lower[static_cast<std::size_t>(i)*p+k]=value/pivot;
        }
    }
    auto solve_in_place=[&](Matrix& value) {
        for(int i=0;i<p;++i) for(int j=0;j<i;++j) value[i]-=lower[static_cast<std::size_t>(i)*p+j]*value[j];
        for(int i=0;i<p;++i) value[i]=value[i]/diagonal[i];
        for(int i=p-1;i>=0;--i) for(int j=i+1;j<p;++j) value[i]-=lower[static_cast<std::size_t>(j)*p+i]*value[j];
        for(const auto& v:value) if(!v.finite()) fail("linear solve exceeded its numerical range");
    };
    auto solve=[&](Matrix value) {
        solve_in_place(value);
        return value;
    };
    const Matrix beta=solve(rhs);
    Matrix bread(square);
    for(int j=0;j<p;++j) {
        Matrix unit(p);unit[j]=Number(1);const auto column=solve(std::move(unit));
        for(int i=0;i<p;++i) bread[static_cast<std::size_t>(i)*p+j]=column[i];
    }
    Matrix transform(constant>=0 ? square : 0);
    OlsResult result;result.coefficients.resize(p);result.residuals.resize(n);
    if(constant>=0) {
        for(int j=0;j<p;++j) {
            transform[static_cast<std::size_t>(j)*p+j]=inverse_scales[j];
            if(j!=constant) transform[static_cast<std::size_t>(constant)*p+j]=checked_inference_product(-shifts[j],inverse_scales[j]);
        }
        for(int i=0;i<p;++i) {
            Number value;
            for(int j=0;j<p;++j) value=checked_inference_add(value,checked_inference_product(
                checked_inference_product(transform[static_cast<std::size_t>(i)*p+j],beta[j]),Number(y_scale)));
            if(i==constant) value=checked_inference_add(value,response_shift);
            result.coefficients[i]=value.value();
        }
    } else for(int i=0;i<p;++i)
        result.coefficients[i]=checked_inference_product(checked_inference_product(beta[i],Number(y_scale)),inverse_scales[i]).value();
    Matrix residual(n),rss_chunks(chunks),meat(square);
    Matrix meat_chunks(se_type==StandardErrorType::Robust ? static_cast<std::size_t>(chunks)*square : 0);
    Matrix intercept_cross(capture_intercept ? p : 0);
    Number intercept_total;
    Matrix intercept_chunks(capture_intercept && se_type==StandardErrorType::Robust ?
        static_cast<std::size_t>(chunks)*(p+1) : 0);
    std::atomic<bool> wide_scale_loss{false},wide_small_term{normalized.small};
    std::shared_ptr<N1NormalEvidence> n1_normal;
    if(n1_capture_active) n1_normal=std::make_shared<N1NormalEvidence>(chunks,p);
    {
        ObservedOlsRegion observed(observer,chunks>0,threads);
#ifdef HDFE_USE_OPENMP
#pragma omp parallel for schedule(static) num_threads(threads)
#endif
        for(int chunk=0;chunk<chunks;++chunk) {
            observed.observe_work();Matrix row(p);
            N1NormalChunk* n1_chunk=n1_normal ? &n1_normal->chunks[static_cast<std::size_t>(chunk)] : nullptr;
            for(int i=deterministic_ols_chunk_begin(n,chunk,chunks);i<deterministic_ols_chunk_end(n,chunk,chunks);++i) {
                Number u=response_coordinate(i,true)*inverse_y;
                for(int j=0;j<p;++j) {
                    row[j]=coordinate(i,j,false)*inverse_scales[j];
                    const Number actual=residual_design ? coordinate(i,j,true)*inverse_scales[j] : row[j];
                    u-=actual*beta[j];
                }
                WideTermRange range;
                residual[i]=u;
                result.residuals[i]=range.product(u,Number(y_scale)).value();
                const double w_value=weights ? (*weights)[i] : 1;
                const Number w(w_value);
                const Number weighted_u=range.product(w,u);
                const Number rss_term=range.product(weighted_u,u);
                rss_chunks[chunk]=range.sum(rss_chunks[chunk],rss_term);
                if(n1_chunk) n1_chunk->add(y[i],result.residuals[i],w_value,p,
                    [&](int j) {return X(i,j);},
                    [&](int j) {return residual_design ? (*residual_design)(i,j) : X(i,j);},
                    [&](int j) {return result.coefficients[j];});
                if(se_type==StandardErrorType::Robust) {
                    bool has_score=false;
                    if (inference_nonzero(u) && (!weights || (*weights)[i]>0))
                        for (const auto& x:row) has_score=has_score || inference_nonzero(x);
                    Number multiplier;
                    if (has_score) {
                        const Number weight_factor=frequency ? w : range.product(w,w);
                        multiplier=range.product(range.product(weight_factor,u),u);
                    }
                    if(capture_intercept) {
                        Number mean_multiplier=multiplier;
                        if(!has_score && inference_nonzero(u) && (!weights || (*weights)[i]>0)) {
                            const Number factor=frequency ? w : range.product(w,w);
                            mean_multiplier=range.product(range.product(factor,u),u);
                        }
                        auto* auxiliary=intercept_chunks.data()+static_cast<std::size_t>(chunk)*(p+1);
                        auxiliary[p]+=mean_multiplier;
                        for(int j=0;j<p;++j) auxiliary[j]+=mean_multiplier*row[j];
                    }
                    auto* destination=meat_chunks.data()+static_cast<std::size_t>(chunk)*square;
                    for(int j=0;j<p;++j) {
                        // Only diagonal products need the extra range check;
                        // the p-by-p accumulation keeps its original formula.
                        (void)range.product(range.product(multiplier,row[j]),row[j]);
                        for(int k=0;k<=j;++k)
                            destination[static_cast<std::size_t>(j)*p+k]+=multiplier*row[j]*row[k];
                    }
                }
                if (range.loss) wide_scale_loss.store(true,std::memory_order_relaxed);
                if (range.small) wide_small_term.store(true,std::memory_order_relaxed);
            }
        }
    }
    Number rss;
    for(int chunk=0;chunk<chunks;++chunk) {
        rss+=rss_chunks[chunk];
        if(capture_intercept && se_type==StandardErrorType::Robust) {
            const auto* auxiliary=intercept_chunks.data()+static_cast<std::size_t>(chunk)*(p+1);
            intercept_total+=auxiliary[p];
            for(int j=0;j<p;++j) intercept_cross[j]+=auxiliary[j];
        }
        if(se_type==StandardErrorType::Robust)
            for(std::size_t j=0;j<square;++j) meat[j]+=meat_chunks[static_cast<std::size_t>(chunk)*square+j];
    }
    // A term below the normal range is out by less than DBL_MIN times its other
    // factors, which the largest weight and residual bound. Totals that stand
    // 2^422 above that keep every digit; any other total refuses the fit.
    double term_floor=-1;
    auto total_resolved=[&](const Number& total) {
        if (term_floor<0) {
            double reach=weights ? std::max(1.0,weights->maxCoeff()) : 1.0,largest=1.0;
            for (const auto& value:residual) largest=std::max(largest,std::abs(value.value()));
            reach*=largest;term_floor=reach*reach*0x1p-600;
        }
        return total.value()>=term_floor;
    };
    const bool small_term=wide_small_term.load(std::memory_order_relaxed);
    if (wide_scale_loss.load(std::memory_order_relaxed) || (small_term && !total_resolved(rss)))
        throw OlsInferenceRangeError("wide residual/HC scale product lost range");
    if (normalized.small) for (int j=0;j<p;++j)
        if (!total_resolved(gram[static_cast<std::size_t>(j)*p+j]))
            throw OlsInferenceRangeError("wide design normalization lost range");
    result.rss=checked_inference_product(checked_inference_product(rss,Number(y_scale)),Number(y_scale)).value();
    if(!ieee_all_finite(result.residuals) || !ieee_finite(result.rss)) fail("residual output exceeded its numerical range");
    if (se_type==StandardErrorType::Robust) {
        for (int j=0;j<p;++j) {
            const auto& entry=meat[static_cast<std::size_t>(j)*p+j];
            const double diagonal=entry.value();
            if (!entry.finite() || diagonal<0 ||
                (inference_nonzero(entry) && diagonal<std::numeric_limits<double>::min()) ||
                (small_term && !total_resolved(entry)))
                throw OlsInferenceRangeError("wide HC meat outside resolved range");
            if (!inference_nonzero(entry)) for (int i=0;i<n;++i)
                if ((!weights || (*weights)[i]>0) && inference_nonzero(residual[i]) &&
                    inference_nonzero(coordinate(i,j,false)*inverse_scales[j]))
                    throw OlsInferenceRangeError("wide HC lost a positive meat diagonal");
        }
    }
    const double effective=n_effective>0 ? n_effective : n;
    const double df=std::max(0.0,effective-p);
    Matrix intercept_component_cross(capture_intercept ? p : 0);
    Number intercept_component_total;
    OlsWideCovariance::Matrix covariance_component;
    if (retain_cluster_covariance) covariance_component.resize(p+1,p+1);
    const bool retain_influences = retain_cluster_covariance || retain_dkraay;
    const int influence_columns = p + (capture_intercept ? 1 : 0);
    Matrix influence(retain_influences ? p : 0);
    Matrix original_influence(retain_influences ? influence_columns : 0);
    auto cluster_meat=[&](const Eigen::VectorXi& ids,bool auxiliary) {
        if(ids.size()!=n) fail("cluster labels do not align with observations");
        std::unordered_map<int,int> mapping;
        std::vector<Matrix> scores;Matrix packed_scores,totals;
        // `range` covers the meat, `auxiliary_range` the sums that enter only the
        // constant's variance, `influence_range` the influences in original units.
        WideTermRange range,auxiliary_range,influence_range;
        // The retained path may have millions of cluster intersections. One
        // contiguous score buffer avoids a separate allocation for each one.
        auto group_score=[&](std::size_t group) {
            return retain_cluster_covariance ? packed_scores.data()+group*p : scores[group].data();
        };
        for(int row=0;row<n;++row) {
            auto found=mapping.find(ids[row]);
            if(found==mapping.end()) {
                const int id=static_cast<int>(totals.size());found=mapping.emplace(ids[row],id).first;
                if (retain_cluster_covariance) packed_scores.resize((totals.size()+1)*p);
                else scores.emplace_back(p);
                totals.emplace_back();
            }
            const int group=found->second;
            const Number wu=range.product(Number(weights ? (*weights)[row] : 1),residual[row]);
            totals[group]=range.sum(totals[group],wu);
            auto* score=group_score(group);
            for(int j=0;j<p;++j) score[j]=range.sum(score[j],
                range.product(range.product(wu,coordinate(row,j,false)),inverse_scales[j]));
        }
        // The retained path still accumulates the augmented meat: the PSD policy
        // classifies its sign in wide arithmetic before the ill-conditioned bread.
        const bool need_cross=auxiliary || capture_intercept;
        Matrix value(square),cross(p);Number total_u2;
        if (retain_cluster_covariance) covariance_component.setZero();
        if (retain_dkraay) {
            dkraay_influences->time_ids.resize(totals.size());
            dkraay_influences->values.resize(totals.size(), influence_columns);
            for (const auto& entry : mapping)
                dkraay_influences->time_ids[entry.second] = entry.first;
        }
        for(std::size_t g=0;g<totals.size();++g) {
            const auto* score=group_score(g);
            for(int j=0;j<p;++j) {
                (void)range.product(score[j],score[j]);
                for(int k=0;k<=j;++k) value[static_cast<std::size_t>(j)*p+k]+=score[j]*score[k];
                if(need_cross) cross[j]=auxiliary_range.sum(cross[j],auxiliary_range.product(totals[g],score[j]));
            }
            if(need_cross) total_u2=auxiliary_range.sum(total_u2,auxiliary_range.product(totals[g],totals[g]));
            if (retain_influences) {
                // Evaluate the same sandwich as outer products of cluster
                // influences. Multiplying bread * meat * bread first can
                // lose the small eigenvalues even in wide arithmetic when
                // the projected regressors are nearly collinear.
                std::copy_n(score,p,influence.begin());
                solve_in_place(influence);
                std::fill(original_influence.begin(),original_influence.end(),Number());
                for (int i=0;i<p;++i) {
                    if (constant>=0) {
                        for (int j=0;j<p;++j)
                            original_influence[i]+=transform[static_cast<std::size_t>(i)*p+j]*influence[j];
                    } else original_influence[i]=inverse_scales[i]*influence[i];
                }
                if (capture_intercept) {
                    original_influence[p]=totals[g]/intercept_weight_sum;
                    for (int i=0;i<p;++i)
                        original_influence[p]-=Number((*normalization_means)[i])*original_influence[i];
                }
                for (auto& value:original_influence)
                    value=influence_range.product(value,Number(y_scale));
                if (retain_cluster_covariance)
                    for (int i=0;i<=p;++i) for (int j=0;j<=i;++j)
                        covariance_component(i,j)=influence_range.sum(covariance_component(i,j),
                            influence_range.product(original_influence[i],original_influence[j]));
                if (retain_dkraay)
                    for (int i=0;i<influence_columns;++i)
                        dkraay_influences->values(g,i)=original_influence[i].value();
            }
        }
        if (range.loss || auxiliary_range.loss || influence_range.loss)
            throw OlsInferenceRangeError("wide cluster score product overflow");
        if (retain_cluster_covariance && influence_range.small) for (int i=0;i<=p;++i)
            if (!(covariance_component(i,i).value()>=inference_meat_floor(n)))
                throw OlsInferenceRangeError("wide cluster influence square lost range");
        for (int j=0;j<p;++j) {
            const auto& entry=value[static_cast<std::size_t>(j)*p+j];
            const double diagonal=entry.value();
            if (!entry.finite() || diagonal<0 ||
                (inference_nonzero(entry) && diagonal<std::numeric_limits<double>::min()) ||
                ((small_term || range.small) && !total_resolved(entry)))
                throw OlsInferenceRangeError("wide cluster component meat outside resolved range");
            if (!inference_nonzero(entry)) for (std::size_t g=0;g<totals.size();++g)
                if (inference_nonzero(group_score(g)[j])) throw OlsInferenceRangeError("wide cluster lost a positive meat diagonal");
        }
        if(capture_intercept) {
            intercept_component_cross=cross;
            intercept_component_total=total_u2;
        }
        if(auxiliary) {
            result.cluster_ux.resize(p);
            for(int j=0;j<p;++j) result.cluster_ux[j]=auxiliary_range.product(auxiliary_range.product(
                auxiliary_range.sum(auxiliary_range.product(cross[j],Number(scales[j])),
                    auxiliary_range.product(total_u2,Number(origins[j]))),Number(y_scale)),Number(y_scale)).value();
            result.cluster_u2=auxiliary_range.product(auxiliary_range.product(total_u2,Number(y_scale)),Number(y_scale)).value();
            if(auxiliary_range.loss) throw OlsInferenceRangeError("wide cluster auxiliary overflow");
        }
        return std::make_pair(std::move(value),static_cast<int>(totals.size()));
    };
    Number adjustment(1);
    if(se_type==StandardErrorType::Cluster) {
        if(multiway) {
            const int dimensions=static_cast<int>(multiway->size());
            if(dimensions<1 || dimensions>20) fail("multiway clustering requires 1 to 20 dimensions");
            int minimum=std::numeric_limits<int>::max();
            for(std::uint64_t mask=1;mask<(1ULL<<dimensions);++mask) {
                std::vector<int> dims;
                for(int d=0;d<dimensions;++d) if(mask&(1ULL<<d)) dims.push_back(d);
                auto block=cluster_meat(combine_clusters(*multiway,dims),false);
                if(dims.size()==1) minimum=std::min(minimum,block.second);
                Number multiplier(dims.size()%2 ? 1 : -1);
                if(g_df==ClusterDofMethod::Conventional && g_adj && block.second>1)
                    multiplier=multiplier*Number(block.second)/Number(block.second-1);
                for(std::size_t j=0;j<square;++j)
                    meat[j]=checked_inference_add(meat[j],checked_inference_product(multiplier,block.first[j]));
                if(capture_intercept) {
                    intercept_total+=multiplier*intercept_component_total;
                    for(int j=0;j<p;++j) intercept_cross[j]+=multiplier*intercept_component_cross[j];
                }
                if (retain_cluster_covariance)
                    for (int i=0;i<=p;++i) for (int j=0;j<=i;++j)
                        covariance_wide->values(i,j)=checked_inference_add(covariance_wide->values(i,j),
                            checked_inference_product(multiplier,covariance_component(i,j)));
            }
            result.num_clusters=minimum;
            if(df>0) adjustment=Number(effective-1)/Number(df);
            if(g_df==ClusterDofMethod::Min && g_adj && minimum>1)
                adjustment=adjustment*Number(minimum)/Number(minimum-1);
        } else {
            if(!cluster) fail("cluster labels were not supplied");
            auto block=cluster_meat(*cluster,true);meat=std::move(block.first);result.num_clusters=block.second;
            if(capture_intercept) {
                intercept_cross=intercept_component_cross;
                intercept_total=intercept_component_total;
            }
            if(block.second>1 && df>0)
                adjustment=Number(block.second)/Number(block.second-1)*Number(effective-1)/Number(df);
            result.cov_scale=adjustment.value();
        }
    }
    if (capture_intercept && score_low && residual_design && multiway &&
        se_type==StandardErrorType::Cluster)
        result.augmented_meat_positive_definite =
            wide_augmented_meat_positive_definite(meat,intercept_cross,intercept_total,p);
    Matrix covariance(square);
    if(se_type==StandardErrorType::Homoskedastic) {
        const Number sigma=df>0 ? rss/Number(df) : Number();
        for(std::size_t j=0;j<square;++j) covariance[j]=checked_inference_product(sigma,bread[j]);
    } else if (!retain_cluster_covariance) {
        for(int i=0;i<p;++i) for(int j=i+1;j<p;++j) meat[static_cast<std::size_t>(i)*p+j]=meat[static_cast<std::size_t>(j)*p+i];
        Matrix intermediate(square);
        for(int i=0;i<p;++i) for(int j=0;j<p;++j) for(int k=0;k<p;++k)
            intermediate[static_cast<std::size_t>(i)*p+j]=checked_inference_add(intermediate[static_cast<std::size_t>(i)*p+j],
                checked_inference_product(bread[static_cast<std::size_t>(i)*p+k],meat[static_cast<std::size_t>(k)*p+j]));
        for(int i=0;i<p;++i) for(int j=0;j<p;++j) {
            for(int k=0;k<p;++k) covariance[static_cast<std::size_t>(i)*p+j]=checked_inference_add(
                covariance[static_cast<std::size_t>(i)*p+j],checked_inference_product(
                    intermediate[static_cast<std::size_t>(i)*p+k],bread[static_cast<std::size_t>(k)*p+j]));
            covariance[static_cast<std::size_t>(i)*p+j]=checked_inference_product(covariance[static_cast<std::size_t>(i)*p+j],adjustment);
        }
    }
    if(capture_intercept && !retain_cluster_covariance) {
        // Congruence of the augmented sandwich, before rounding bread/meat.
        // T maps normalized coefficients back to the original slope units.
        auto basis=[&](int row,int column) {
            return constant>=0 ? transform[static_cast<std::size_t>(row)*p+column] :
                (row==column ? inverse_scales[row] : Number());
        };
        Matrix means(p),cross(p),covariance_means(p);
        for(int j=0;j<p;++j) for(int i=0;i<p;++i)
            means[j]+=basis(i,j)*Number((*normalization_means)[i]);
        Number mean_variance;
        if(se_type==StandardErrorType::Homoskedastic) {
            mean_variance=df>0 ? (rss/Number(df))/intercept_weight_sum : Number();
        } else {
            mean_variance=(adjustment*intercept_total/intercept_weight_sum)/intercept_weight_sum;
            for(int i=0;i<p;++i) {
                for(int j=0;j<p;++j) cross[i]+=bread[static_cast<std::size_t>(i)*p+j]*intercept_cross[j];
                cross[i]=(adjustment*cross[i])/intercept_weight_sum;
            }
        }
        for(int i=0;i<p;++i) for(int j=0;j<p;++j)
            covariance_means[i]+=covariance[static_cast<std::size_t>(i)*p+j]*means[j];
        Number variance=mean_variance;
        for(int j=0;j<p;++j) variance+=means[j]*(covariance_means[j]-Number(2)*cross[j]);
        intercept_covariance->resize(p+1);
        for(int i=0;i<p;++i) {
            Number value;
            for(int j=0;j<p;++j) value+=basis(i,j)*(cross[j]-covariance_means[j]);
            const Number original_value=checked_inference_product(
                checked_inference_product(value,Number(y_scale)),Number(y_scale));
            (*intercept_covariance)[i]=original_value.value();
            if (retain_covariance && !retain_cluster_covariance) {
                covariance_wide->values(i,p)=original_value;
                covariance_wide->values(p,i)=original_value;
            }
        }
        const Number original_variance=checked_inference_product(
            checked_inference_product(variance,Number(y_scale)),Number(y_scale));
        (*intercept_covariance)[p]=original_variance.value();
        if (retain_covariance && !retain_cluster_covariance)
            covariance_wide->values(p,p)=original_variance;
        if(!ieee_all_finite(*intercept_covariance)) fail("intercept inference exceeded its numerical range");
    }
    result.xtx_inv.resize(p,p);result.covariance.resize(p,p);
    if(constant>=0) {
        auto change_basis=[&](const Matrix& input,bool response_scale) {
            Matrix left(square),output(square);
            for(int i=0;i<p;++i) for(int j=0;j<p;++j) for(int k=0;k<p;++k) {
                const Number factor=response_scale ? checked_inference_product(transform[static_cast<std::size_t>(i)*p+k],Number(y_scale)) : transform[static_cast<std::size_t>(i)*p+k];
                left[static_cast<std::size_t>(i)*p+j]=checked_inference_add(left[static_cast<std::size_t>(i)*p+j],
                    checked_inference_product(factor,input[static_cast<std::size_t>(k)*p+j]));
            }
            for(int i=0;i<p;++i) for(int j=0;j<p;++j) for(int k=0;k<p;++k) {
                const Number factor=response_scale ? checked_inference_product(transform[static_cast<std::size_t>(j)*p+k],Number(y_scale)) : transform[static_cast<std::size_t>(j)*p+k];
                output[static_cast<std::size_t>(i)*p+j]=checked_inference_add(output[static_cast<std::size_t>(i)*p+j],
                    checked_inference_product(left[static_cast<std::size_t>(i)*p+k],factor));
            }
            return output;
        };
        const Matrix original_bread=change_basis(bread,false);
        const Matrix original_covariance=retain_cluster_covariance ? Matrix() : change_basis(covariance,true);
        for(int i=0;i<p;++i) {
            for(int j=0;j<p;++j) {
                result.xtx_inv(i,j)=original_bread[static_cast<std::size_t>(i)*p+j].value();
                if (!retain_cluster_covariance)
                    result.covariance(i,j)=original_covariance[static_cast<std::size_t>(i)*p+j].value();
                if (retain_covariance && !retain_cluster_covariance)
                    covariance_wide->values(i,j)=original_covariance[static_cast<std::size_t>(i)*p+j];
            }
        }
    } else for(int i=0;i<p;++i) {
        for(int j=0;j<p;++j) {
            const auto at=static_cast<std::size_t>(i)*p+j;
            result.xtx_inv(i,j)=checked_inference_product(checked_inference_product(bread[at],inverse_scales[i]),inverse_scales[j]).value();
            if (retain_cluster_covariance) continue;
            const Number original_covariance=checked_inference_product(checked_inference_product(checked_inference_product(
                checked_inference_product(covariance[at],Number(y_scale)),inverse_scales[i]),Number(y_scale)),inverse_scales[j]);
            result.covariance(i,j)=original_covariance.value();
            if (retain_covariance && !retain_cluster_covariance)
                covariance_wide->values(i,j)=original_covariance;
        }
    }
    if (retain_cluster_covariance) {
        // This covariance is already in the original units. The discarded
        // bread/meat sandwich and intercept reconstruction are not needed.
        for (int i=0;i<=p;++i) for (int j=0;j<=i;++j) {
            const Number value=checked_inference_product(covariance_wide->values(i,j),adjustment);
            covariance_wide->values(i,j)=value;
            covariance_wide->values(j,i)=value;
        }
        result.covariance=covariance_wide->values.topLeftCorner(p,p).cast<double>();
        intercept_covariance->resize(p+1);
        for (int i=0;i<=p;++i)
            (*intercept_covariance)[i]=covariance_wide->values(i,p).value();
        if (!ieee_all_finite(*intercept_covariance))
            fail("intercept inference exceeded its numerical range");
    }
    if(!ieee_all_finite(result.coefficients) || !ieee_all_finite(result.xtx_inv) || !ieee_all_finite(result.covariance) ||
       !ieee_all_finite(result.cluster_ux) || !ieee_finite(result.cluster_u2)) fail("inference output exceeded its numerical range");
    result.std_errors=result.covariance.diagonal().array().cwiseMax(0.0).sqrt();
    result.tvalues.resize(p);result.pvalues.resize(p);result.conf_int.resize(p,2);
    constexpr double z=1.959963984540054;
    for(int j=0;j<p;++j) {
        result.tvalues[j]=result.std_errors[j]>0 ? result.coefficients[j]/result.std_errors[j] : 0;
        result.pvalues[j]=result.std_errors[j]>0 ? 2*(1-normal_cdf(std::abs(result.tvalues[j]))) : 1;
        result.conf_int(j,0)=result.coefficients[j]-z*result.std_errors[j];
        result.conf_int(j,1)=result.coefficients[j]+z*result.std_errors[j];
    }
    result.df_resid=df;result.sigma2=df>0 ? result.rss/df : 0;result.nobs=n;
    result.tss=tss;result.within_tss=within_tss;
    result.r2=tss>0 ? 1-result.rss/tss : std::numeric_limits<double>::quiet_NaN();
    result.r2_within=within_tss>0 ? 1-result.rss/within_tss : std::numeric_limits<double>::quiet_NaN();
    result.n1_normal=std::move(n1_normal);
    return result;
}

}  // namespace

OlsResult run_ols_dkraay_wide(const Eigen::VectorXd& y,
    const Eigen::Ref<const Eigen::MatrixXd>& X, const Eigen::VectorXd* weights,
    const Eigen::VectorXi& time, double tss, double within_tss, double n_effective,
    ParallelWorkObserver* observer, DkraayInfluences& influences) {
    // Retain time influences before the inverse is rounded in the original coordinates.
    return run_ols_wide(y, X, weights, &time, nullptr, StandardErrorType::Cluster,
        tss, within_tss, n_effective, false, nullptr, observer, ClusterDofMethod::Min,
        true, nullptr, nullptr, nullptr, nullptr, &influences);
}

OlsResult precise_classical_reference(const Eigen::VectorXd& y,
    const Eigen::Ref<const Eigen::MatrixXd>& X,const Eigen::VectorXd* weights,
    bool frequency,ParallelWorkObserver* observer) {
    const double effective=frequency && weights ? weights->sum() : y.size();
    return run_ols_wide(y,X,weights,nullptr,nullptr,StandardErrorType::Homoskedastic,
        0,0,effective,frequency,nullptr,observer);
}

bool exact_two_fe_span(const Eigen::Ref<const Eigen::VectorXd>& raw,
    const Eigen::VectorXi& first,const Eigen::VectorXi& second) {
    const int n=static_cast<int>(raw.size());
    std::unordered_map<int,std::size_t> a_ids,b_ids;
    std::vector<std::size_t> a(n),b(n);
    for(int row=0;row<n;++row) {
        a[row]=a_ids.emplace(first[row],a_ids.size()).first->second;
        b[row]=b_ids.emplace(second[row],b_ids.size()).first->second;
    }
    const std::size_t split=a_ids.size(),nodes=split+b_ids.size();
    std::vector<std::vector<int>> edges(nodes);
    for(int row=0;row<n;++row) {
        b[row]+=split;edges[a[row]].push_back(row);edges[b[row]].push_back(row);
    }
    std::vector<OlsWide> value(nodes);std::vector<unsigned char> seen(nodes,0);
    std::vector<std::size_t> queue;queue.reserve(nodes);
    for(std::size_t root=0;root<nodes;++root) if(!seen[root]) {
        queue.clear();queue.push_back(root);seen[root]=1;
        for(std::size_t next=0;next<queue.size();++next) {
            const auto node=queue[next];
            for(int row:edges[node]) {
                const auto other=a[row]==node ? b[row] : a[row];
                if(!seen[other]) {
                    value[other]=OlsWide(raw[row])-value[node];
                    if(!value[other].finite()) return false;
                    seen[other]=1;queue.push_back(other);
                }
            }
        }
    }
    // Exact binary verification makes this a proof, independent of the
    // precision of graph propagation, normalization or FE solver tolerances.
    for(int row=0;row<n;++row) {
        GroupExactDyadicSum residual;residual.add(raw[row]);
        residual.add(value[a[row]].hi,1,true);residual.add(value[a[row]].lo,1,true);
        residual.add(value[b[row]].hi,1,true);residual.add(value[b[row]].lo,1,true);
        if(!residual.exactly_zero()) return false;
    }
    return true;
}

bool exact_level_projection(const Eigen::VectorXd& y,
    const Eigen::Ref<const Eigen::MatrixXd>& X,const Eigen::VectorXi& fe,
    const Eigen::VectorXd* weights,const Eigen::VectorXd& within_y,
    const Eigen::Ref<const Eigen::MatrixXd>& within_X) {
    const int n=static_cast<int>(y.size()),rhs=static_cast<int>(X.cols())+1;
    std::unordered_map<int,std::vector<int>> groups;
    for(int row=0;row<n;++row) {
        if(weights) {
            const auto bits=ieee_bits_detail::bits((*weights)[row]);
            if((bits&0x7fffffffffffffffULL) && !(bits&0x7ff0000000000000ULL)) return false;
        }
        if(!weights || (*weights)[row]>0) groups[fe[row]].push_back(row);
    }
    auto input=[&](int row,int j) {return j ? X(row,j-1) : y[row];};
    auto residual=[&](int row,int j) {return j ? within_X(row,j-1) : within_y[row];};
    for(const auto& group:groups) {
        std::vector<OlsWide> alpha(rhs);
        std::vector<GroupExactDyadicSum> moments(rhs);
        for(int j=0;j<rhs;++j) alpha[j]=OlsWide(input(group.second[0],j))-OlsWide(residual(group.second[0],j));
        for(int row:group.second) for(int j=0;j<rhs;++j) {
            if(!alpha[j].finite()) return false;
            GroupExactDyadicSum affine;
            affine.add(input(row,j));affine.add(residual(row,j),1,true);
            affine.add(alpha[j].hi,1,true);affine.add(alpha[j].lo,1,true);
            if(!affine.exactly_zero()) return false;
            const double w=weights ? (*weights)[row] : 1.0,r=residual(row,j);
            const auto rbits=ieee_bits_detail::bits(r)&0x7fffffffffffffffULL;
            if(rbits && !(rbits&0x7ff0000000000000ULL)) return false;
            const double product=OlsWide::mul(w,r);
            const auto pbits=ieee_bits_detail::bits(product)&0x7fffffffffffffffULL;
            if(!ieee_finite(product) || (!pbits && w!=0 && rbits)) return false;
            // Keep the error-free product, including its low word, away from
            // subnormal flushing on release platforms. Otherwise decline proof.
            if(pbits && (pbits>>52)<123) return false;
            volatile double error=std::fma(w,r,-product);
            if(!ieee_finite(error)) return false;
            moments[j].add(product);moments[j].add(error);
        }
        for(auto& moment:moments) if(!moment.exactly_zero()) return false;
    }
    return !groups.empty();
}

std::vector<std::uint8_t> precise_ols_rank_mask(
    const Eigen::Ref<const Eigen::MatrixXd>& X,const std::vector<int>& columns,
    const Eigen::VectorXd* weights,bool center,double tolerance,
    const std::vector<int>& priority,int threads,ParallelWorkObserver* observer,
    Eigen::MatrixXd* directions,Eigen::MatrixXd* full_basis) {
    using Number=OlsWide;using Vector=std::vector<Number>;
    const int n=static_cast<int>(X.rows()),p=static_cast<int>(columns.size());
    std::vector<std::uint8_t> drop(p,0);
    if(directions) directions->resize(p,0);
    if(full_basis) full_basis->resize(p,0);
    if(!p) return drop;
    if(!ieee_all_finite(X) || (weights && !ieee_all_finite(*weights)))
        throw std::runtime_error("OLS rank check received non-finite values; no estimates returned");
    Vector origins(p),inverse_scale(p);
    for(int j=0;j<p;++j)
        origins[j]=Number(center ? X(0,columns[j]) : 0.0);
    const int chunks=deterministic_ols_chunk_count(n);
    std::vector<double> scale_chunks(static_cast<std::size_t>(chunks)*p,0.0);
    {
        ObservedOlsRegion observed(observer,chunks>0,threads);
#ifdef HDFE_USE_OPENMP
#pragma omp parallel for schedule(static) num_threads(threads)
#endif
        for(int chunk=0;chunk<chunks;++chunk) {
            observed.observe_work();
            auto* scales=scale_chunks.data()+static_cast<std::size_t>(chunk)*p;
            const int begin=deterministic_ols_chunk_begin(n,chunk,chunks);
            const int end=deterministic_ols_chunk_end(n,chunk,chunks);
            for(int j=0;j<p;++j) {
                double scale=0;
                for(int i=begin;i<end;++i)
                    scale=std::max(scale,std::abs((Number(X(i,columns[j]))-origins[j]).value()));
                scales[j]=scale;
            }
        }
    }
    for(int j=0;j<p;++j) {
        double scale=0;
        for(int chunk=0;chunk<chunks;++chunk)
            scale=std::max(scale,scale_chunks[static_cast<std::size_t>(chunk)*p+j]);
        inverse_scale[j]=scale>0 ? Number(1)/Number(scale) : Number(1);
    }
    const std::size_t square=static_cast<std::size_t>(p)*p,stride=square+p+1;
    Vector partial(static_cast<std::size_t>(chunks)*stride);
    {
        ObservedOlsRegion observed(observer,chunks>0,threads);
#ifdef HDFE_USE_OPENMP
#pragma omp parallel for schedule(static) num_threads(threads)
#endif
        for(int chunk=0;chunk<chunks;++chunk) {
            observed.observe_work();Vector row(p);
            auto* values=partial.data()+static_cast<std::size_t>(chunk)*stride;
            const int begin=deterministic_ols_chunk_begin(n,chunk,chunks);
            const int end=deterministic_ols_chunk_end(n,chunk,chunks);
            if(!weights) values[square+p]=Number(static_cast<double>(end-begin));
            for(int i=begin;i<end;++i) {
                const Number weight(weights ? (*weights)[i] : 1);
                if(weights) values[square+p]+=weight;
                for(int j=0;j<p;++j) row[j]=(Number(X(i,columns[j]))-origins[j])*inverse_scale[j];
                for(int j=0;j<p;++j) {
                    const Number weighted_row=weight*row[j];
                    if(center) values[square+j]+=weighted_row;
                    for(int k=0;k<=j;++k) values[static_cast<std::size_t>(j)*p+k]+=weighted_row*row[k];
                }
            }
        }
    }
    Vector sums(stride);
    for(int chunk=0;chunk<chunks;++chunk) for(std::size_t j=0;j<stride;++j)
        sums[j]+=partial[static_cast<std::size_t>(chunk)*stride+j];
    if(!sums[square+p].finite() || !(sums[square+p].value()>0))
        throw std::runtime_error("OLS rank check has invalid total weight; no estimates returned");
    for(int j=0;j<p;++j) for(int k=0;k<=j;++k) {
        const auto at=static_cast<std::size_t>(j)*p+k;
        if(center) sums[at]-=sums[square+j]*sums[square+k]/sums[square+p];
        sums[static_cast<std::size_t>(k)*p+j]=sums[at];
    }
    std::vector<int> order(p),kept;
    std::iota(order.begin(),order.end(),0);
    if(!priority.empty()) std::stable_sort(order.begin(),order.end(),[&](int a,int b) {
        const int pa=columns[a]<static_cast<int>(priority.size()) ? priority[columns[a]] : 0;
        const int pb=columns[b]<static_cast<int>(priority.size()) ? priority[columns[b]] : 0;
        return pa!=pb ? pa>pb : a<b;
    });
    Vector lower(square),diagonal(p);
    std::vector<Vector> combinations;
    std::vector<Eigen::VectorXd> contrasts,complete_basis;
    const Number limit=Number(tolerance)*Number(tolerance);
    for(int pos:order) {
        const Number base=sums[static_cast<std::size_t>(pos)*p+pos];
        if(!base.finite()) throw std::runtime_error("OLS rank calculation exceeded its numerical range; no estimates returned");
        if(!(base.value()>0)) {drop[pos]=1;continue;}
        Vector row(kept.size());Number residual=base;
        for(std::size_t j=0;j<kept.size();++j) {
            Number value=sums[static_cast<std::size_t>(pos)*p+kept[j]];
            for(std::size_t k=0;k<j;++k) value-=row[k]*diagonal[k]*lower[j*p+k];
            row[j]=value/diagonal[j];residual-=row[j]*row[j]*diagonal[j];
        }
        if(!residual.finite()) throw std::runtime_error("OLS rank precision is not attainable; no estimates returned");
        if((residual-limit*base).value()<=0) {drop[pos]=1;continue;}
        // Optional proof outputs; ordinary rank callers do not allocate them.
        if (directions || full_basis) {
            Vector combination(p);combination[pos]=Number(1);
            bool mixed=false;
            for (std::size_t k=0;k<row.size();++k) {
                mixed=mixed || row[k].value()!=0.0;
                for (int j=0;j<p;++j) combination[j]-=row[k]*combinations[k][j];
            }
            if (mixed || full_basis) {
                Eigen::VectorXd contrast(p);
                for (int j=0;j<p;++j) {
                    contrast[j]=(combination[j]*inverse_scale[j]).value();
                    if (!ieee_finite(contrast[j]))
                        throw std::runtime_error("OLS audit direction exceeded its numerical range");
                }
                if (directions && mixed) contrasts.push_back(contrast);
                if (full_basis) complete_basis.push_back(std::move(contrast));
            }
            combinations.push_back(std::move(combination));
        }
        const auto next=kept.size();diagonal[next]=residual;lower[next*p+next]=Number(1);
        for(std::size_t j=0;j<row.size();++j) lower[next*p+j]=row[j];
        kept.push_back(pos);
    }
    if (directions) {
        directions->resize(p,static_cast<int>(contrasts.size()));
        for (std::size_t j=0;j<contrasts.size();++j) directions->col(j)=contrasts[j];
    }
    if (full_basis) {
        full_basis->resize(p,static_cast<int>(complete_basis.size()));
        for (std::size_t j=0;j<complete_basis.size();++j) full_basis->col(j)=complete_basis[j];
    }
    return drop;
}

OlsResult run_ols_fast_from_xtx(const Eigen::VectorXd& y,
                                const Eigen::Ref<const Eigen::MatrixXd>& X,
                                const Eigen::VectorXd* weights,
                                StandardErrorType se_type,
                                double total_sum_squares,
                                double within_sum_squares,
                                const Eigen::MatrixXd& xtx,
                                const Eigen::VectorXd& xty,
                                double n_effective,
                                bool weights_are_frequencies,
                                bool num_threads_explicit,
                                ParallelWorkObserver* parallel_observer,
                                bool centre_response) {
    if (se_type == StandardErrorType::Cluster) {
        throw std::runtime_error("run_ols_fast_from_xtx does not support clustered inference");
    }
    const int n = static_cast<int>(y.size());
    if (X.rows() != n) {
        throw std::runtime_error("run_ols_fast_from_xtx called with inconsistent dimensions");
    }
    const int p = static_cast<int>(X.cols());
    if (p <= 0 || xtx.rows() != p || xtx.cols() != p || xty.size() != p) {
        throw std::runtime_error("run_ols_fast_from_xtx called with invalid dimensions");
    }
    const double n_eff = (n_effective > 0.0) ? n_effective : static_cast<double>(n);
    if (auto shift = find_ols_origin_shift(xtx, X)) {
        if (centre_response && !weights) {
            const int c = shift->constant;
            if (auto result = try_ols_response_origin_shift(*shift, y, X, xty(c) / xtx(c, c),
                    total_sum_squares, within_sum_squares, n_eff, se_type, nullptr, nullptr,
                    ClusterDofMethod::Min, true, parallel_observer)) {
                return std::move(*result);
            }
        }
        return run_ols_origin_shifted(*shift,y,X,weights,nullptr,nullptr,se_type,
            total_sum_squares,within_sum_squares,n_eff,weights_are_frequencies,
            nullptr,num_threads_explicit,parallel_observer);
    }
    if(normal_equations_need_wide(xtx))
        return run_ols_wide(y,X,weights,nullptr,nullptr,se_type,total_sum_squares,
            within_sum_squares,n_eff,weights_are_frequencies,nullptr,parallel_observer);
    switch (p) {
        case 1:
            return run_ols_fast_from_xtx_impl<1>(y, X, weights, se_type, total_sum_squares,
                                                 within_sum_squares, xtx, xty, n_eff,
                                                 weights_are_frequencies,
                                                 parallel_observer);
        case 2:
            return run_ols_fast_from_xtx_impl<2>(y, X, weights, se_type, total_sum_squares,
                                                 within_sum_squares, xtx, xty, n_eff,
                                                 weights_are_frequencies,
                                                 parallel_observer);
        case 3:
            return run_ols_fast_from_xtx_impl<3>(y, X, weights, se_type, total_sum_squares,
                                                 within_sum_squares, xtx, xty, n_eff,
                                                 weights_are_frequencies,
                                                 parallel_observer);
        case 4:
            return run_ols_fast_from_xtx_impl<4>(y, X, weights, se_type, total_sum_squares,
                                                 within_sum_squares, xtx, xty, n_eff,
                                                 weights_are_frequencies,
                                                 parallel_observer);
        case 5:
            return run_ols_fast_from_xtx_impl<5>(y, X, weights, se_type, total_sum_squares,
                                                 within_sum_squares, xtx, xty, n_eff,
                                                 weights_are_frequencies,
                                                 parallel_observer);
        case 6:
            return run_ols_fast_from_xtx_impl<6>(y, X, weights, se_type, total_sum_squares,
                                                 within_sum_squares, xtx, xty, n_eff,
                                                 weights_are_frequencies,
                                                 parallel_observer);
        case 7:
            return run_ols_fast_from_xtx_impl<7>(y, X, weights, se_type, total_sum_squares,
                                                 within_sum_squares, xtx, xty, n_eff,
                                                 weights_are_frequencies,
                                                 parallel_observer);
        case 8:
            return run_ols_fast_from_xtx_impl<8>(y, X, weights, se_type, total_sum_squares,
                                                 within_sum_squares, xtx, xty, n_eff,
                                                 weights_are_frequencies,
                                                 parallel_observer);
        default:
            break;
    }
    return run_ols(y, X, weights, nullptr, se_type, total_sum_squares, within_sum_squares, n_eff,
                   weights_are_frequencies, nullptr, num_threads_explicit,
                   parallel_observer);
}

OlsResult run_ols_fast_from_xtx(const Eigen::VectorXd& y,
                                const Eigen::Ref<const Eigen::MatrixXd>& X,
                                const Eigen::VectorXd* weights,
                                StandardErrorType se_type,
                                double total_sum_squares,
                                double within_sum_squares,
                                const Eigen::MatrixXd& xtx,
                                const Eigen::VectorXd& xty,
                                double n_effective,
                                bool weights_are_frequencies,
                                bool num_threads_explicit,
                                ParallelWorkObserver* parallel_observer) {
    return run_ols_fast_from_xtx(y,X,weights,se_type,total_sum_squares,within_sum_squares,
        xtx,xty,n_effective,weights_are_frequencies,num_threads_explicit,parallel_observer,false);
}

OlsResult run_ols(const Eigen::VectorXd& y,
                  const Eigen::Ref<const Eigen::MatrixXd>& X,
                  const Eigen::VectorXd* weights,
                  const Eigen::VectorXi* clusters,
                  StandardErrorType se_type,
                  double total_sum_squares,
                  double within_sum_squares,
                  double n_effective,
                  bool weights_are_frequencies,
                  const Eigen::MatrixXd* X_for_residuals,
                  bool num_threads_explicit,
                  ParallelWorkObserver* parallel_observer) {
    std::optional<Eigen::Ref<const Eigen::MatrixXd>> actual;
    if (X_for_residuals) actual.emplace(*X_for_residuals);
    return run_ols_with_score_low(y,X,weights,clusters,se_type,total_sum_squares,
        within_sum_squares,n_effective,weights_are_frequencies,actual ? &*actual : nullptr,
        num_threads_explicit,parallel_observer,nullptr);
}

// The producer and consumer must agree on the row partition, including the
// automatic boundary. The serial Eigen path has a different summation order.
bool ols_parallel_moments_enabled(int n, bool num_threads_explicit, const Eigen::VectorXd* weights) noexcept {
#ifdef HDFE_USE_OPENMP
    constexpr int kParallelOlsMinObs = 4194304;
    return num_threads_explicit || (weights == nullptr && n >= kParallelOlsMinObs);
#else
    (void)n;
    (void)num_threads_explicit;
    (void)weights;
    return false;
#endif
}

// Private to the collinearity producer and the OLS consumer.
struct ExtendedGramTeam;
bool extended_gram_worker_matches(const ExtendedGramTeam& team, int threads, int chunks) noexcept;

static OlsResult run_ols_with_score_low_impl(const Eigen::VectorXd& y,
                  const Eigen::Ref<const Eigen::MatrixXd>& X,
                  const Eigen::VectorXd* weights,
                  const Eigen::VectorXi* clusters,
                  StandardErrorType se_type,
                  double total_sum_squares,
                  double within_sum_squares,
                  double n_effective,
                  bool weights_are_frequencies,
                  const Eigen::Ref<const Eigen::MatrixXd>* X_for_residuals,
                  bool num_threads_explicit,
                  ParallelWorkObserver* parallel_observer,
                           const Eigen::MatrixXd* score_low,
    const Eigen::VectorXd* normalization_means,
    Eigen::VectorXd* intercept_covariance,
    DkraayInfluences* dkraay_influences, bool centre_response,
    const Eigen::MatrixXd* precomputed_xtx = nullptr,
    const Eigen::VectorXd* precomputed_xty = nullptr,
    const ExtendedGramTeam* extended_gram_reuse = nullptr
#if HDFE_LOCAL_CLUSTER_SCORES_ENABLED
    , bool cluster_scores_authorized = false, const SmallClusterPlan* small_cluster = nullptr
#endif
    ) {
    if (intercept_covariance) intercept_covariance->resize(0);
    if (dkraay_influences) {
        dkraay_influences->values.resize(0,0);
        dkraay_influences->time_ids.resize(0);
    }
    const int n = static_cast<int>(y.size());
    if (X.rows() != n) {
        throw std::runtime_error("OLS called with inconsistent dimensions");
    }
    const int p = static_cast<int>(X.cols());
    if (n == 0 || p == 0) {
        throw std::runtime_error("Need positive observations and regressors for estimation");
    }
    if (X_for_residuals &&
        (X_for_residuals->rows() != n || X_for_residuals->cols() != p)) {
        throw std::runtime_error("Residual design matrix must match X in run_ols");
    }
    const double n_eff = (n_effective > 0.0) ? n_effective : static_cast<double>(n);

    if (se_type != StandardErrorType::Cluster && clusters == nullptr &&
        X_for_residuals == nullptr) {
        switch (p) {
            case 1:
                return run_ols_fast_impl<1>(y, X, weights, se_type, total_sum_squares,
                                            within_sum_squares, n_eff, weights_are_frequencies,
                                            parallel_observer);
            case 2:
                return run_ols_fast_impl<2>(y, X, weights, se_type, total_sum_squares,
                                            within_sum_squares, n_eff, weights_are_frequencies,
                                            parallel_observer);
            case 3:
                return run_ols_fast_impl<3>(y, X, weights, se_type, total_sum_squares,
                                            within_sum_squares, n_eff, weights_are_frequencies,
                                            parallel_observer);
            case 4:
                return run_ols_fast_impl<4>(y, X, weights, se_type, total_sum_squares,
                                            within_sum_squares, n_eff, weights_are_frequencies,
                                            parallel_observer);
            case 5:
                return run_ols_fast_impl<5>(y, X, weights, se_type, total_sum_squares,
                                            within_sum_squares, n_eff, weights_are_frequencies,
                                            parallel_observer);
            case 6:
                return run_ols_fast_impl<6>(y, X, weights, se_type, total_sum_squares,
                                            within_sum_squares, n_eff, weights_are_frequencies,
                                            parallel_observer);
            case 7:
                return run_ols_fast_impl<7>(y, X, weights, se_type, total_sum_squares,
                                            within_sum_squares, n_eff, weights_are_frequencies,
                                            parallel_observer);
            case 8:
                return run_ols_fast_impl<8>(y, X, weights, se_type, total_sum_squares,
                                            within_sum_squares, n_eff, weights_are_frequencies,
                                            parallel_observer);
            default:
                break;
        }
    }

    // Large unweighted problems take a copy-free, thread-parallel path: WX/Wy
    // would be byte-for-byte copies of X/y that are only ever read, and the
    // Eigen GEMM/matvec passes below run single-threaded over multi-GB arrays.
    // The size threshold and the weighted serial path are auto-only
    // profitability choices. An explicit request selects the same
    // deterministic arithmetic graph whenever there are observations to
    // process; weighted score storage is still materialized for covariance.
    const bool parallel_moments = ols_parallel_moments_enabled(n, num_threads_explicit, weights);
    int ols_threads = 1;
#ifdef HDFE_USE_OPENMP
    ols_threads = std::max(1, omp_get_max_threads());
#endif

    std::optional<OlsPhaseTimer> ols_phase;
    ols_phase.emplace("ols_moments");
    Eigen::VectorXd Wy;
    Eigen::MatrixXd WX;
    Eigen::VectorXd sqrt_weights;
    Eigen::MatrixXd xtx;
    Eigen::VectorXd xty;
    if (!parallel_moments) {
        Wy = y;
        WX = X;
        if (weights) {
            if (weights->size() != n) {
                throw std::runtime_error("Weights must align with y in run_ols");
            }
            sqrt_weights = root_weights(*weights);
            Wy.array() *= sqrt_weights.array();
            for (int j = 0; j < p; ++j) {
                WX.col(j).array() *= sqrt_weights.array();
            }
        }
        xtx = WX.transpose() * WX;
        xty = WX.transpose() * Wy;
    }
#ifdef HDFE_USE_OPENMP
    else {
        const double* weight_ptr = nullptr;
        if (weights) {
            if (weights->size() != n) {
                throw std::runtime_error(
                    "Weights must align with y in run_ols");
            }
            scale_by_root_weights(*weights, X, ols_threads, parallel_observer, sqrt_weights, WX);
            weight_ptr = weights->data();
        }
        // The normal equations the fit's collinearity pass formed over the same rows (the same deterministic
        // partition, per-element expressions and chunk-order combination as the loop below) replace that loop;
        // see run_ols_with_moments.
        bool use_precomputed = precomputed_xtx != nullptr && precomputed_xty != nullptr &&
                               precomputed_xtx->rows() == p && precomputed_xtx->cols() == p &&
                               precomputed_xty->size() == p;
#if HDFE_LOCAL_CLUSTER_SCORES_ENABLED
        if (small_cluster) {
            // Rank uses static,1 while the usual OLS moments use static. All
            // their workers must have the same masked, nearest SSE controls.
            // Do not change any FP control or rely on thread identity here.
            bool compatible = use_precomputed && small_cluster->moments_ready && p == 2 && !weights &&
                small_cluster->rows == n && small_cluster->response == y.data() && small_cluster->design == X.data() &&
                small_cluster->threads == ols_threads && small_cluster->chunks == deterministic_ols_chunk_count(n) &&
                !omp_in_parallel() && small_cluster_fp().mxcsr == small_cluster->caller.mxcsr;
            if (compatible) {
#pragma omp parallel num_threads(ols_threads) reduction(&&:compatible)
                {
                    compatible = omp_get_num_threads() == ols_threads && small_cluster_fp().mxcsr == small_cluster->caller.mxcsr;
                }
            }
            use_precomputed = compatible;
            if (ols_profile_enabled())
                std::fprintf(stderr, "cpu_profile label=small_cluster_gram_ols used=%d columns=%d reason=%s\n",
                    use_precomputed, p, use_precomputed ? "none" : "fp_team_or_scope");
            if (!use_precomputed) small_cluster = nullptr;
        }
#endif
        if (use_precomputed && extended_gram_reuse) {
            // The producer and OLS need not assign a block to the same worker.
            // A changed team or FP control requires OLS's original static loop.
            const int chunks = deterministic_ols_chunk_count(n);
            bool compatible = !weights && !omp_in_parallel() &&
                extended_gram_worker_matches(*extended_gram_reuse, ols_threads, chunks);
            if (compatible) {
#pragma omp parallel num_threads(ols_threads) reduction(&&:compatible)
                {
                    compatible = extended_gram_worker_matches(*extended_gram_reuse, omp_get_num_threads(), chunks);
                }
            }
            use_precomputed = compatible;
        }
        if (use_precomputed) {
            xtx = *precomputed_xtx;
            xty = *precomputed_xty;
            if (extended_gram_reuse) {
                optimisation::setting_used("XHDFE_GRAM_REUSE_NARROW");
                if (ols_profile_enabled())
                    std::fprintf(stderr, "cpu_profile label=gram_reuse_narrow used=1 cluster=%d columns=%d rows=%d explicit=%d\n",
                                 clusters != nullptr, p, n, num_threads_explicit);
            }
        } else {
        // Fixed logical chunks make the arithmetic graph independent of the
        // number of OpenMP workers. Threads only execute chunks; the partials
        // are always combined in chunk-index order.
        const int chunks = deterministic_ols_chunk_count(n);
        std::vector<Eigen::MatrixXd> xtx_tls(static_cast<std::size_t>(chunks),
                                             Eigen::MatrixXd::Zero(p, p));
        std::vector<Eigen::VectorXd> xty_tls(static_cast<std::size_t>(chunks),
                                             Eigen::VectorXd::Zero(p));
        const double* y_ptr = y.data();
        const double* x_base = X.data();
        const Eigen::Index x_rows = X.rows();
#if HDFE_MOMENT_KERNELS
        const bool kernels = score_kernels(p);
        const ScoreColumns columns(X, p);
#endif
        {
            ObservedOlsRegion observed(
                parallel_observer, chunks > 0, ols_threads);
#pragma omp parallel for schedule(static) num_threads(ols_threads)
            for (int chunk = 0; chunk < chunks; ++chunk) {
                observed.observe_work();
                Eigen::MatrixXd& xtx_local =
                    xtx_tls[static_cast<std::size_t>(chunk)];
                Eigen::VectorXd& xty_local =
                    xty_tls[static_cast<std::size_t>(chunk)];
                const int begin =
                    deterministic_ols_chunk_begin(n, chunk, chunks);
                const int end =
                    deterministic_ols_chunk_end(n, chunk, chunks);
#if HDFE_MOMENT_KERNELS
                if (kernels) {
                    moments::Sums part;
                    moments::add_columns(columns.column, y_ptr, p, begin, end, part, weight_ptr);
                    for (int j = 0; j < p; ++j) {
                        xty_local(j) = part.xy[j];
                        for (int k = 0; k <= j; ++k) {
                            xtx_local(j, k) = part.xx[j][k];
                        }
                    }
                    continue;
                }
#endif
                for (int i = begin; i < end; ++i) {
                    const double yi = y_ptr[i];
                    const double w = weight_ptr ? weight_ptr[i] : 1.0;
                    for (int j = 0; j < p; ++j) {
                        const double xij =
                            x_base[static_cast<Eigen::Index>(j) * x_rows + i];
                        xty_local(j) += w * xij * yi;
                        for (int k = 0; k <= j; ++k) {
                            xtx_local(j, k) +=
                                w * xij *
                                x_base[
                                    static_cast<Eigen::Index>(k) * x_rows + i];
                        }
                    }
                }
            }
        }
        xtx = Eigen::MatrixXd::Zero(p, p);
        xty = Eigen::VectorXd::Zero(p);
        for (int chunk = 0; chunk < chunks; ++chunk) {
            xtx.noalias() += xtx_tls[static_cast<std::size_t>(chunk)];
            xty.noalias() += xty_tls[static_cast<std::size_t>(chunk)];
        }
        for (int j = 0; j < p; ++j) {
            for (int k = j + 1; k < p; ++k) {
                xtx(j, k) = xtx(k, j);
            }
        }
        }
    }
#endif

    ols_phase.emplace("ols_origin_shift");
    if (!score_low && !normalization_means) {
        if (auto shift = find_ols_origin_shift(xtx, X)) {
            if (centre_response) {
                const int c = shift->constant;
                if (auto result = try_ols_response_origin_shift(*shift, y, X, xty(c) / xtx(c, c),
                        total_sum_squares, within_sum_squares, n_eff, se_type, clusters, nullptr,
                        ClusterDofMethod::Min, true, parallel_observer)) {
                    return std::move(*result);
                }
            }
            return run_ols_origin_shifted(*shift,y,X,weights,clusters,nullptr,se_type,
                total_sum_squares,within_sum_squares,n_eff,weights_are_frequencies,
                X_for_residuals,num_threads_explicit,parallel_observer);
        }
    }
    if(normal_equations_need_wide(xtx))
        return run_ols_wide(y,X,weights,clusters,nullptr,se_type,total_sum_squares,
            within_sum_squares,n_eff,weights_are_frequencies,X_for_residuals,parallel_observer,ClusterDofMethod::Min,true,score_low,normalization_means,intercept_covariance,nullptr,dkraay_influences);
    Eigen::LDLT<Eigen::MatrixXd> solver;
    solver.compute(xtx);
    if (solver.info() != Eigen::Success) {
        throw std::runtime_error("Failed to factorize X'X; matrix may be singular");
    }
    Eigen::VectorXd beta = solver.solve(xty);
    Eigen::MatrixXd xtx_inv = solver.solve(Eigen::MatrixXd::Identity(p, p));

    ols_phase.emplace("ols_residuals");
    Eigen::VectorXd residuals(n);
    double rss = 0.0;
    std::shared_ptr<N1NormalEvidence> n1_normal;
    if (n1_capture_active) {
        const int evidence_chunks =
            parallel_moments ? deterministic_ols_chunk_count(n) : 1;
        n1_normal =
            std::make_shared<N1NormalEvidence>(evidence_chunks, p);
    }
#if HDFE_LOCAL_CLUSTER_SCORES_ENABLED
    LocalClusterScores local_scores;
    SmallRunScores small_scores;
    local_scores.audit = local_cluster_switch("XHDFE_LOCAL_CLUSTER_SCORES_AUDIT");
    local_scores.trace = local_scores.audit || ols_profile_enabled();
#endif
    if (!parallel_moments) {
        Eigen::VectorXd fitted =
            X_for_residuals ? Eigen::VectorXd((*X_for_residuals) * beta)
                            : Eigen::VectorXd(X * beta);
        residuals = y - fitted;
        rss = n1_normal
                  ? weighted_sum_of_squares_with_n1(
                        y, X, X_for_residuals, beta, residuals, weights,
                        n1_normal->chunks[0])
                  : weighted_sum_of_squares(residuals, weights);
    }
#ifdef HDFE_USE_OPENMP
    else {
#if HDFE_LOCAL_CLUSTER_SCORES_ENABLED
        bool fused_residuals = false;
        const bool local_scope = cluster_scores_authorized && precomputed_xtx && precomputed_xty &&
            p == kLocalClusterCols && clusters && se_type == StandardErrorType::Cluster && !weights &&
            !weights_are_frequencies && !X_for_residuals && !score_low && !normalization_means && !intercept_covariance &&
            !dkraay_influences && !n1_normal && num_threads_explicit && n_eff == static_cast<double>(n) && ols_fused_cluster_active();
        const bool small_scope = small_cluster && small_cluster->ready && precomputed_xtx && precomputed_xty && p == 2 && clusters &&
            se_type == StandardErrorType::Cluster && !weights && !weights_are_frequencies && !X_for_residuals &&
            !score_low && !normalization_means && !intercept_covariance && !dkraay_influences && !n1_normal &&
            !local_scores.audit && num_threads_explicit && n_eff == static_cast<double>(n) && ols_fused_cluster_active();
        if (small_scope) {
            try {
                fused_residuals = fuse_small_run_scores(small_scores, *small_cluster, y, X, *clusters, beta,
                    residuals, rss, ols_threads, parallel_observer);
            } catch (const std::bad_alloc&) {
                fused_residuals = false;
            }
            if (!fused_residuals && ols_profile_enabled())
                std::fprintf(stderr, "cpu_profile label=small_cluster_residual_scores used=0 reason=admission_or_recourse\n");
        } else if (local_scope) {
            const char* refused = prepare_local_cluster_scores(local_scores, *clusters, X, residuals, ols_threads, parallel_observer);
            if (!refused) {
                try {
                    fused_residuals = fuse_local_cluster_residuals(local_scores, y, X, beta, residuals, rss, parallel_observer);
                } catch (const std::bad_alloc&) {
                    if (local_scores.audit) throw;
                    local_scores.release();
                    cluster_score_refusal(local_scores, "residual_alloc");
                }
            } else {
                cluster_score_refusal(local_scores, refused);
            }
        } else if (local_scores.audit) {
            cluster_score_refusal(local_scores, "scope");
        }
        if (!fused_residuals) {
#endif
        // Each residual element is written by exactly one thread with the
        // same per-element column accumulation order; RSS chunks and their
        // combine order are fixed independently of the team size.
        const double* y_ptr = y.data();
        const double* x_base = X_for_residuals ? X_for_residuals->data() : X.data();
        const Eigen::Index x_rows = X_for_residuals ? X_for_residuals->outerStride() : X.outerStride();
        double* resid_ptr = residuals.data();
        const double* weight_ptr = weights ? weights->data() : nullptr;
        const int chunks = deterministic_ols_chunk_count(n);
        std::vector<long double> rss_tls(static_cast<std::size_t>(chunks), 0.0L);
        {
            ObservedOlsRegion observed(
                parallel_observer, chunks > 0, ols_threads);
#pragma omp parallel for schedule(static) num_threads(ols_threads)
            for (int chunk = 0; chunk < chunks; ++chunk) {
                observed.observe_work();
                N1NormalChunk* n1_chunk =
                    n1_normal
                        ? &n1_normal->chunks[static_cast<std::size_t>(chunk)]
                        : nullptr;
                KahanSum rss_local;
                const int begin =
                    deterministic_ols_chunk_begin(n, chunk, chunks);
                const int end =
                    deterministic_ols_chunk_end(n, chunk, chunks);
                for (int i = begin; i < end; ++i) {
                    double fitted_i = 0.0;
                    for (int j = 0; j < p; ++j) {
                        fitted_i +=
                            x_base[
                                static_cast<Eigen::Index>(j) * x_rows + i] *
                            beta(j);
                    }
                    const double u = y_ptr[i] - fitted_i;
                    resid_ptr[i] = u;
                    const long double w =
                        static_cast<long double>(
                            weight_ptr ? weight_ptr[i] : 1.0);
                    rss_local.add(
                        w * static_cast<long double>(u) *
                        static_cast<long double>(u));
                    if (n1_chunk) {
                        n1_chunk->add(
                            y_ptr[i], u,
                            weight_ptr ? weight_ptr[i] : 1.0, p,
                            [&](int j) {
                                return X(i, j);
                            },
                            [&](int j) {
                                return X_for_residuals
                                           ? (*X_for_residuals)(i, j)
                                           : X(i, j);
                            },
                            [&](int j) { return beta(j); });
                    }
                }
                rss_tls[static_cast<std::size_t>(chunk)] = rss_local.sum;
            }
        }
        long double rss_acc = 0.0L;
        for (long double v : rss_tls) {
            rss_acc += v;
        }
        rss = static_cast<double>(rss_acc);
#if HDFE_LOCAL_CLUSTER_SCORES_ENABLED
        }
#endif
    }
#endif
    const double df_resid = std::max(0.0, n_eff - static_cast<double>(p));
    const double sigma2 = (df_resid > 0.0) ? rss / df_resid
                                         : 0.0;

    const Eigen::VectorXd* sqrt_ptr = weights ? &sqrt_weights : nullptr;
    int num_clusters = 0;
    Eigen::VectorXd cluster_ux;
    double cluster_u2 = 0.0;
    // On the copy-free path WX was never materialized; the unweighted scores
    // read X directly (identical values to the historical WX copy).
    const Eigen::Ref<const Eigen::MatrixXd> WX_used =
        (parallel_moments && weights == nullptr)
            ? Eigen::Ref<const Eigen::MatrixXd>(X)
            : Eigen::Ref<const Eigen::MatrixXd>(WX);
    Eigen::MatrixXd covariance;
    ols_phase.emplace("ols_covariance");
    try {
        covariance = compute_covariance(xtx_inv,WX_used,X,residuals,weights,sqrt_ptr,clusters,
            se_type,sigma2,df_resid,n_eff,&num_clusters,
            (se_type==StandardErrorType::Cluster) ? &cluster_ux : nullptr,
            (se_type==StandardErrorType::Cluster) ? &cluster_u2 : nullptr,
            weights_are_frequencies,num_threads_explicit,parallel_observer
#if HDFE_LOCAL_CLUSTER_SCORES_ENABLED
            , &local_scores, &small_scores
#endif
            );
    } catch (const OlsInferenceRangeError&) {
#if HDFE_LOCAL_CLUSTER_SCORES_ENABLED
        local_scores.release();
#endif
        n1_normal.reset();
        return run_ols_wide(y,X,weights,clusters,nullptr,se_type,total_sum_squares,
            within_sum_squares,n_eff,weights_are_frequencies,X_for_residuals,parallel_observer,ClusterDofMethod::Min,true,score_low,normalization_means,intercept_covariance,nullptr,dkraay_influences);
    }
#if HDFE_LOCAL_CLUSTER_SCORES_ENABLED
    local_scores.release();
#endif
    ols_phase.reset();
    double cov_scale = 1.0;
    if (se_type == StandardErrorType::Cluster) {
        const int G = num_clusters;
        if (G > 1 && df_resid > 0.0) {
            cov_scale = (static_cast<double>(G) / (G - 1.0)) *
                        ((n_eff - 1.0) / df_resid);
        }
    }

    Eigen::VectorXd std_errors = covariance.diagonal().array().cwiseMax(0.0).sqrt();
    Eigen::VectorXd tvalues = Eigen::VectorXd::Zero(p);
    Eigen::VectorXd pvalues = Eigen::VectorXd::Zero(p);
    Eigen::MatrixXd conf_int(p, 2);
    constexpr double kZ = 1.959963984540054;
    for (int j = 0; j < p; ++j) {
        if (std_errors(j) > 0) {
            tvalues(j) = beta(j) / std_errors(j);
            const double tail = 1.0 - normal_cdf(std::abs(tvalues(j)));
            pvalues(j) = 2.0 * tail;
        } else {
            tvalues(j) = 0.0;
            pvalues(j) = 1.0;
        }
        conf_int(j, 0) = beta(j) - kZ * std_errors(j);
        conf_int(j, 1) = beta(j) + kZ * std_errors(j);
    }

    OlsResult result;
    result.coefficients = std::move(beta);
    result.std_errors = std::move(std_errors);
    result.tvalues = std::move(tvalues);
    result.pvalues = std::move(pvalues);
    result.conf_int = std::move(conf_int);
    result.residuals = std::move(residuals);
    result.covariance = std::move(covariance);
    result.xtx_inv = std::move(xtx_inv);
    result.cluster_ux = std::move(cluster_ux);
    result.cluster_u2 = cluster_u2;
    result.cov_scale = cov_scale;
    result.df_resid = df_resid;
    result.rss = rss;
    result.tss = total_sum_squares;
    result.within_tss = within_sum_squares;
    const double missing_r2 = std::numeric_limits<double>::quiet_NaN();
    result.r2 = (total_sum_squares > 0.0)
                    ? 1.0 - rss / total_sum_squares
                    : missing_r2;
    result.r2_within = (within_sum_squares > 0.0)
                           ? 1.0 - rss / within_sum_squares
                           : missing_r2;
    result.sigma2 = sigma2;
    result.nobs = n;
    result.num_clusters = num_clusters;
    result.n1_normal = std::move(n1_normal);
    return result;
}

OlsResult run_ols_with_score_low(const Eigen::VectorXd& y,
    const Eigen::Ref<const Eigen::MatrixXd>& X, const Eigen::VectorXd* weights,
    const Eigen::VectorXi* clusters, StandardErrorType se_type,
    double total_sum_squares, double within_sum_squares, double n_effective,
    bool weights_are_frequencies, const Eigen::Ref<const Eigen::MatrixXd>* X_for_residuals,
    bool num_threads_explicit, ParallelWorkObserver* parallel_observer,
    const Eigen::MatrixXd* score_low, const Eigen::VectorXd* normalization_means,
    Eigen::VectorXd* intercept_covariance, DkraayInfluences* dkraay_influences) {
    return run_ols_with_score_low_impl(y,X,weights,clusters,se_type,total_sum_squares,
        within_sum_squares,n_effective,weights_are_frequencies,X_for_residuals,num_threads_explicit,
        parallel_observer,score_low,normalization_means,intercept_covariance,dkraay_influences,false);
}

// run_ols with the normal equations X'X (symmetric) and X'y that the fit's collinearity pass formed over the
// same rows: the same deterministic row partition as the parallel moments of run_ols_with_score_low_impl, the same
// per-element expressions (w * x_j * x_k, w * x_j * y) and the same chunk-order combination. They replace that
// loop only on its parallel branch (explicit threads, or unweighted from kParallelOlsMinObs rows); everything else
// is run_ols. Declared in hdfe_regressor_v11.cpp, its only caller, and nowhere else.
OlsResult run_ols_with_moments(const Eigen::VectorXd& y,
                               const Eigen::Ref<const Eigen::MatrixXd>& X,
                               const Eigen::VectorXd* weights,
                               const Eigen::VectorXi* clusters,
                               StandardErrorType se_type,
                               double total_sum_squares,
                               double within_sum_squares,
                               double n_effective,
                               bool weights_are_frequencies,
                               bool num_threads_explicit,
                               ParallelWorkObserver* parallel_observer,
                               const Eigen::MatrixXd& xtx,
                               const Eigen::VectorXd& xty, const ExtendedGramTeam* extended_gram_reuse
#if HDFE_LOCAL_CLUSTER_SCORES_ENABLED
                               , bool cluster_scores_authorized, const SmallClusterPlan* small_cluster
#endif
                               ) {
    return run_ols_with_score_low_impl(y,X,weights,clusters,se_type,total_sum_squares,
        within_sum_squares,n_effective,weights_are_frequencies,nullptr,num_threads_explicit,
        parallel_observer,nullptr,nullptr,nullptr,nullptr,false,&xtx,&xty,extended_gram_reuse
#if HDFE_LOCAL_CLUSTER_SCORES_ENABLED
        , cluster_scores_authorized, small_cluster
#endif
        );
}

// run_ols_fast_from_xtx, whose run_ols above eight columns takes the normal equations it was given instead of
// forming them again (run_ols_with_moments). The checks before that call are run_ols_fast_from_xtx's; at most
// eight columns it is run_ols_fast_from_xtx. Declared in hdfe_regressor_v11.cpp, its only caller.
OlsResult run_ols_fast_from_xtx_moments(const Eigen::VectorXd& y,
                                        const Eigen::Ref<const Eigen::MatrixXd>& X,
                                        const Eigen::VectorXd* weights,
                                        StandardErrorType se_type,
                                        double total_sum_squares,
                                        double within_sum_squares,
                                        const Eigen::MatrixXd& xtx,
                                        const Eigen::VectorXd& xty,
                                        double n_effective,
                                        bool weights_are_frequencies,
                                        bool num_threads_explicit,
                                        ParallelWorkObserver* parallel_observer,
                                        bool centre_response, const ExtendedGramTeam* extended_gram_reuse) {
    const int p_cols = static_cast<int>(X.cols());
    if (p_cols <= 8) {
        return run_ols_fast_from_xtx(y,X,weights,se_type,total_sum_squares,within_sum_squares,xtx,xty,
            n_effective,weights_are_frequencies,num_threads_explicit,parallel_observer,centre_response);
    }
    if (se_type == StandardErrorType::Cluster) {
        throw std::runtime_error("run_ols_fast_from_xtx does not support clustered inference");
    }
    const int n = static_cast<int>(y.size());
    if (X.rows() != n) {
        throw std::runtime_error("run_ols_fast_from_xtx called with inconsistent dimensions");
    }
    const int p = static_cast<int>(X.cols());
    if (p <= 0 || xtx.rows() != p || xtx.cols() != p || xty.size() != p) {
        throw std::runtime_error("run_ols_fast_from_xtx called with invalid dimensions");
    }
    const double n_eff = (n_effective > 0.0) ? n_effective : static_cast<double>(n);
    if (auto shift = find_ols_origin_shift(xtx, X)) {
        if (centre_response && !weights) {
            const int c = shift->constant;
            if (auto result = try_ols_response_origin_shift(*shift, y, X, xty(c) / xtx(c, c),
                    total_sum_squares, within_sum_squares, n_eff, se_type, nullptr, nullptr,
                    ClusterDofMethod::Min, true, parallel_observer)) {
                return std::move(*result);
            }
        }
        return run_ols_origin_shifted(*shift,y,X,weights,nullptr,nullptr,se_type,
            total_sum_squares,within_sum_squares,n_eff,weights_are_frequencies,
            nullptr,num_threads_explicit,parallel_observer);
    }
    if(normal_equations_need_wide(xtx))
        return run_ols_wide(y,X,weights,nullptr,nullptr,se_type,total_sum_squares,
            within_sum_squares,n_eff,weights_are_frequencies,nullptr,parallel_observer);
    return run_ols_with_score_low_impl(y,X,weights,nullptr,se_type,total_sum_squares,within_sum_squares,n_eff,
        weights_are_frequencies,nullptr,num_threads_explicit,parallel_observer,nullptr,nullptr,nullptr,nullptr,
        false,&xtx,&xty,extended_gram_reuse);
}

// Keep the original entry point for callers without an extended reuse request.
OlsResult run_ols_fast_from_xtx_moments(const Eigen::VectorXd& y,
                                        const Eigen::Ref<const Eigen::MatrixXd>& X,
                                        const Eigen::VectorXd* weights,
                                        StandardErrorType se_type,
                                        double total_sum_squares,
                                        double within_sum_squares,
                                        const Eigen::MatrixXd& xtx,
                                        const Eigen::VectorXd& xty,
                                        double n_effective,
                                        bool weights_are_frequencies,
                                        bool num_threads_explicit,
                                        ParallelWorkObserver* parallel_observer,
                                        bool centre_response) {
    return run_ols_fast_from_xtx_moments(y, X, weights, se_type, total_sum_squares, within_sum_squares,
        xtx, xty, n_effective, weights_are_frequencies, num_threads_explicit, parallel_observer,
        centre_response, nullptr);
}

namespace {

// The covariance rebuild of multiway_cluster_sandwich. With append_constant (L3.1-C, C2)
// `scores` holds only the regressors and the scores are [scores | 1]: the meats read the
// regressors where they are and take the column of ones implicitly.
Eigen::MatrixXd multiway_cluster_sandwich_impl(
    const Eigen::MatrixXd& bread,
    const Eigen::Ref<const Eigen::MatrixXd>& scores,
    bool append_constant,
    const Eigen::VectorXd& residuals,
    const Eigen::VectorXd* weights,
    const std::vector<Eigen::VectorXi>& clusters,
    ClusterDofMethod g_df,
    bool g_adj,
    const ClusterPasses* passes) {
    const int n = static_cast<int>(scores.rows());
    const int p = static_cast<int>(scores.cols()) + (append_constant ? 1 : 0);
    if (n == 0 || p == 0 || residuals.size() != n) {
        throw std::runtime_error("Invalid inputs for multiway covariance rebuild");
    }
    if (bread.rows() != p || bread.cols() != p) {
        throw std::runtime_error("Bread dimension mismatch in multiway covariance rebuild");
    }
    if (append_constant && !weights && passes && passes->ready && passes->network &&
        passes->network->matches(scores, residuals, clusters, g_df, g_adj) &&
        !inference_sandwich_needs_wide(bread, passes->network->raw)) {
        Eigen::MatrixXd result = bread * passes->network->raw * bread;
        if (ieee_all_finite(result)) {
            passes->network->consumed = true;
            return result;
        }
    }
    // C1 (L3.1-C): the scaled copy only with weights (or XHDFE_MULTIWAY_INPUT_COPY=1);
    // without them the meats read the scores themselves. With append_constant the copy
    // is [scores | 1], the matrix the caller used to build, scaled as before.
    const bool copy_scores = weights != nullptr || multiway_input_copy_enabled();
    Eigen::MatrixXd WS_copy;
    if (copy_scores) {
        if (append_constant) {
            WS_copy.resize(n, p);
            WS_copy.leftCols(p - 1) = scores;
            WS_copy.col(p - 1).setOnes();
        } else {
            WS_copy = scores;
        }
    }
    // The implicit column: in WS only when it is not copied (no weights, so it is 1.0),
    // in the unweighted scores whenever append_constant.
    const bool ws_ones = append_constant && !copy_scores;
    Eigen::VectorXd sqrt_weights;
    if (weights) {
        if (weights->size() != n) {
            throw std::runtime_error("Weights must align with scores in multiway covariance rebuild");
        }
        sqrt_weights = root_weights(*weights);
        for (int j = 0; j < p; ++j) {
            WS_copy.col(j).array() *= sqrt_weights.array();
        }
    }
    const Eigen::Ref<const Eigen::MatrixXd> WS =
        copy_scores ? Eigen::Ref<const Eigen::MatrixXd>(WS_copy) : scores;
    const Eigen::VectorXd* sqrt_ptr = weights ? &sqrt_weights : nullptr;
    int min_clusters = 0;
    // Conventional factors belong to each inclusion-exclusion component.
    // The caller maps only the remaining common scale from its slope block.
    // Phase 5b: the reconstruction only reads the carrier (it never fills it).
    try {
        auto covariance = compute_covariance_multiway(bread,WS,scores,residuals,weights,sqrt_ptr,clusters,
                                           /*df_resid=*/0.0, static_cast<double>(n),
                                           &min_clusters, g_df,
                                           g_adj && g_df == ClusterDofMethod::Conventional,
                                           "recon", nullptr, passes, ws_ones, append_constant);
        record_multiway_input_copy(copy_scores, weights != nullptr, 1);
        return covariance;
    } catch (const OlsInferenceRangeError&) {
        // As in the wide OLS route, keep residual products in range before
        // forming the meat. Ordinary reconstructions retain their exact path.
        if (!ieee_all_finite(residuals)) throw;
        const double maximum = residuals.cwiseAbs().maxCoeff();
        if (!(maximum > 0.0)) throw;
        int exponent = 0;
        std::frexp(maximum, &exponent);
        exponent = std::clamp(exponent,
            std::numeric_limits<double>::min_exponent - 1,
            std::numeric_limits<double>::max_exponent - 1);
        Eigen::VectorXd normalized(n);
        bool rounded = false;
        for (int i = 0; i < n; ++i) {
            normalized[i] = std::ldexp(residuals[i], -exponent);
            if (!ieee_finite(normalized[i])) throw;
            rounded = rounded || std::ldexp(normalized[i], exponent) != residuals[i];
        }
        // The largest residual is now of order one. A term that is still below the
        // normal range (a row that a group fits exactly) is judged against its total.
        Eigen::MatrixXd covariance = compute_covariance_multiway(
            bread,WS,scores,normalized,weights,sqrt_ptr,clusters,
            /*df_resid=*/0.0, static_cast<double>(n), &min_clusters, g_df,
            g_adj && g_df == ClusterDofMethod::Conventional,
            "recon", nullptr, passes, ws_ones, append_constant,
            /*judge_terms=*/true, rounded);
        const OlsWide scale(std::ldexp(1.0, exponent));
        for (int j = 0; j < p; ++j) {
            for (int i = 0; i < p; ++i) {
                covariance(i,j) = checked_inference_product(
                    checked_inference_product(OlsWide(covariance(i,j)), scale), scale).value();
            }
        }
        record_multiway_input_copy(copy_scores, weights != nullptr, 1);
        return covariance;
    }
}

}  // namespace

Eigen::MatrixXd multiway_cluster_sandwich(
    const Eigen::MatrixXd& bread,
    const Eigen::Ref<const Eigen::MatrixXd>& scores,
    const Eigen::VectorXd& residuals,
    const Eigen::VectorXd* weights,
    const std::vector<Eigen::VectorXi>& clusters,
    ClusterDofMethod g_df,
    bool g_adj,
    const ClusterPasses* passes) {
    return multiway_cluster_sandwich_impl(bread, scores, false, residuals, weights, clusters,
                                          g_df, g_adj, passes);
}

Eigen::MatrixXd multiway_cluster_sandwich_with_constant(
    const Eigen::MatrixXd& bread,
    const Eigen::Ref<const Eigen::MatrixXd>& regressors,
    const Eigen::VectorXd& residuals,
    const Eigen::VectorXd* weights,
    const std::vector<Eigen::VectorXi>& clusters,
    ClusterDofMethod g_df,
    bool g_adj,
    const ClusterPasses* passes) {
    return multiway_cluster_sandwich_impl(bread, regressors, true, residuals, weights, clusters,
                                          g_df, g_adj, passes);
}

bool multiway_scores_copy_enabled() {
    namespace opt = optimisation;
    const auto request = runtime_cached([] {
        opt::Source source = opt::Builtin;
        const bool on = mlsmr_env_enabled("XHDFE_MULTIWAY_SCORES_COPY", false, &source);
        return opt::Switch{on, source};
    });
    opt::configure(opt::Feature::MultiwayScoreCopy, request);
    return request;
}

OlsResult run_ols_multiway(const Eigen::VectorXd& y,
                           const Eigen::Ref<const Eigen::MatrixXd>& X,
                           const Eigen::VectorXd* weights,
                           const std::vector<Eigen::VectorXi>* clusters,
                           StandardErrorType se_type,
                           double total_sum_squares,
                           double within_sum_squares,
                           ClusterDofMethod g_df,
                           bool g_adj,
                           double n_effective,
                           const Eigen::MatrixXd* X_for_residuals,
                           bool num_threads_explicit,
                           ParallelWorkObserver* parallel_observer,
                           ClusterPasses* passes) {
    std::optional<Eigen::Ref<const Eigen::MatrixXd>> actual;
    if (X_for_residuals) actual.emplace(*X_for_residuals);
    return run_ols_multiway_with_score_low(y,X,weights,clusters,se_type,total_sum_squares,
        within_sum_squares,g_df,g_adj,n_effective,actual ? &*actual : nullptr,num_threads_explicit,
        parallel_observer,nullptr,nullptr,nullptr,nullptr,passes);
}

static OlsResult run_ols_multiway_with_score_low_impl(const Eigen::VectorXd& y,
                           const Eigen::Ref<const Eigen::MatrixXd>& X,
                           const Eigen::VectorXd* weights,
                           const std::vector<Eigen::VectorXi>* clusters,
                           StandardErrorType se_type,
                           double total_sum_squares,
                           double within_sum_squares,
                           ClusterDofMethod g_df,
                           bool g_adj,
                           double n_effective,
                           const Eigen::Ref<const Eigen::MatrixXd>* X_for_residuals,
                           bool num_threads_explicit,
                           ParallelWorkObserver* parallel_observer,
                           const Eigen::MatrixXd* score_low,
    const Eigen::VectorXd* normalization_means,
    Eigen::VectorXd* intercept_covariance,
    OlsWideCovariance* covariance_wide,
    ClusterPasses* passes, bool centre_response) {
    if (intercept_covariance) intercept_covariance->resize(0);
    if (covariance_wide) covariance_wide->values.resize(0,0);
    if (se_type != StandardErrorType::Cluster) {
        throw std::runtime_error("run_ols_multiway is only valid for clustered inference");
    }
    if (!clusters || clusters->empty()) {
        throw std::runtime_error(
            "Cluster-robust errors requested but no cluster variables were provided");
    }
    if (clusters->size() == 1) {
        return run_ols_with_score_low_impl(y, X, weights, &(*clusters)[0], se_type,
            total_sum_squares, within_sum_squares, n_effective, false, X_for_residuals,
            num_threads_explicit, parallel_observer, score_low, normalization_means,
            intercept_covariance, nullptr, centre_response);
    }

    const int n = static_cast<int>(y.size());
    if (X.rows() != n) {
        throw std::runtime_error("OLS called with inconsistent dimensions");
    }
    const int p = static_cast<int>(X.cols());
    if (n == 0 || p == 0) {
        throw std::runtime_error("Need positive observations and regressors for estimation");
    }
    if (X_for_residuals &&
        (X_for_residuals->rows() != n || X_for_residuals->cols() != p)) {
        throw std::runtime_error("Residual design matrix must match X in run_ols_multiway");
    }
    const double n_eff = (n_effective > 0.0) ? n_effective : static_cast<double>(n);
    for (const auto& c : *clusters) {
        if (c.size() != n) {
            throw std::runtime_error("Cluster vector length must equal the number of observations");
        }
    }

    // C1 (L3.1-C): the scaled copies only with weights (or XHDFE_MULTIWAY_INPUT_COPY=1);
    // without them the bread and the meats read y and X themselves.
    const bool copy_inputs = weights != nullptr || multiway_input_copy_enabled();
    Eigen::VectorXd Wy_copy;
    Eigen::MatrixXd WX_copy;
    Eigen::VectorXd sqrt_weights;
    if (weights) {
        if (weights->size() != n) {
            throw std::runtime_error("Weights must align with y in run_ols_multiway");
        }
        int copy_threads = 1;
#ifdef HDFE_USE_OPENMP
        copy_threads = std::max(1, omp_get_max_threads());
#endif
        scale_by_root_weights(*weights, X, copy_threads, parallel_observer, sqrt_weights, WX_copy);
        Wy_copy = y.array() * sqrt_weights.array();
    } else if (copy_inputs) {
        Wy_copy = y;
        WX_copy = X;
    }
    const Eigen::VectorXd& Wy = copy_inputs ? Wy_copy : y;
    const Eigen::Ref<const Eigen::MatrixXd> WX =
        copy_inputs ? Eigen::Ref<const Eigen::MatrixXd>(WX_copy) : X;

    bool parallel_moments = false;
    int ols_threads = 1;
#ifdef HDFE_USE_OPENMP
    ols_threads = std::max(1, omp_get_max_threads());
    parallel_moments = num_threads_explicit;
#endif

    Eigen::MatrixXd xtx;
    Eigen::VectorXd xty;
    if (!parallel_moments) {
        xtx = WX.transpose() * WX;
        xty = WX.transpose() * Wy;
    }
#ifdef HDFE_USE_OPENMP
    else {
        // Explicit requests use fixed logical chunks. The arithmetic graph is
        // therefore identical for explicit 1, 8, 48, or any other runtime-
        // permitted team size.
        const int chunks = deterministic_ols_chunk_count(n);
        std::vector<Eigen::MatrixXd> xtx_tls(
            static_cast<std::size_t>(chunks),
            Eigen::MatrixXd::Zero(p, p));
        std::vector<Eigen::VectorXd> xty_tls(
            static_cast<std::size_t>(chunks),
            Eigen::VectorXd::Zero(p));
        const double* y_ptr = y.data();
        const double* x_base = X.data();
        const double* weight_ptr = weights ? weights->data() : nullptr;
        const Eigen::Index x_rows = X.rows();
#if HDFE_MOMENT_KERNELS
        const bool kernels = score_kernels(p);
        const ScoreColumns columns(X, p);
#endif
        {
            ObservedOlsRegion observed(
                parallel_observer, chunks > 0, ols_threads);
#pragma omp parallel for schedule(static) num_threads(ols_threads)
            for (int chunk = 0; chunk < chunks; ++chunk) {
                observed.observe_work();
                Eigen::MatrixXd& xtx_local =
                    xtx_tls[static_cast<std::size_t>(chunk)];
                Eigen::VectorXd& xty_local =
                    xty_tls[static_cast<std::size_t>(chunk)];
                const int begin =
                    deterministic_ols_chunk_begin(n, chunk, chunks);
                const int end =
                    deterministic_ols_chunk_end(n, chunk, chunks);
#if HDFE_MOMENT_KERNELS
                if (kernels) {
                    moments::Sums part;
                    moments::add_columns(columns.column, y_ptr, p, begin, end, part, weight_ptr);
                    for (int j = 0; j < p; ++j) {
                        xty_local(j) = part.xy[j];
                        for (int k = 0; k <= j; ++k) {
                            xtx_local(j, k) = part.xx[j][k];
                        }
                    }
                    continue;
                }
#endif
                for (int i = begin; i < end; ++i) {
                    const double yi = y_ptr[i];
                    const double w = weight_ptr ? weight_ptr[i] : 1.0;
                    for (int j = 0; j < p; ++j) {
                        const double xij =
                            x_base[
                                static_cast<Eigen::Index>(j) * x_rows + i];
                        xty_local(j) += w * xij * yi;
                        for (int k = 0; k <= j; ++k) {
                            xtx_local(j, k) +=
                                w * xij *
                                x_base[
                                    static_cast<Eigen::Index>(k) * x_rows + i];
                        }
                    }
                }
            }
        }
        xtx = Eigen::MatrixXd::Zero(p, p);
        xty = Eigen::VectorXd::Zero(p);
        for (int chunk = 0; chunk < chunks; ++chunk) {
            xtx.noalias() += xtx_tls[static_cast<std::size_t>(chunk)];
            xty.noalias() += xty_tls[static_cast<std::size_t>(chunk)];
        }
        for (int j = 0; j < p; ++j) {
            for (int k = j + 1; k < p; ++k) {
                xtx(j, k) = xtx(k, j);
            }
        }
    }
#endif

    if (!score_low && !normalization_means) {
        if (auto shift = find_ols_origin_shift(xtx, X)) {
            if (centre_response) {
                const int c = shift->constant;
                if (auto result = try_ols_response_origin_shift(*shift, y, X, xty(c) / xtx(c, c),
                        total_sum_squares, within_sum_squares, n_eff, se_type, nullptr, clusters,
                        g_df, g_adj, parallel_observer)) {
                    return std::move(*result);
                }
            }
            return run_ols_origin_shifted(*shift,y,X,weights,nullptr,clusters,se_type,
                total_sum_squares,within_sum_squares,n_eff,false,
                X_for_residuals,num_threads_explicit,parallel_observer,g_df,g_adj,passes);
        }
    }
    // The wide routes never produce the carrier (phase 5b).
    if(normal_equations_need_wide(xtx))
        return run_ols_wide(y,X,weights,nullptr,clusters,se_type,total_sum_squares,
            within_sum_squares,n_eff,false,X_for_residuals,parallel_observer,g_df,g_adj,score_low,normalization_means,intercept_covariance,covariance_wide);
    Eigen::LDLT<Eigen::MatrixXd> solver;
    solver.compute(xtx);
    if (solver.info() != Eigen::Success) {
        throw std::runtime_error("Failed to factorize X'X; matrix may be singular");
    }
    Eigen::VectorXd beta = solver.solve(xty);
    Eigen::MatrixXd xtx_inv = solver.solve(Eigen::MatrixXd::Identity(p, p));

    Eigen::VectorXd residuals(n);
    double rss = 0.0;
    std::shared_ptr<N1NormalEvidence> n1_normal;
    if (n1_capture_active) {
        const int evidence_chunks =
            parallel_moments ? deterministic_ols_chunk_count(n) : 1;
        n1_normal =
            std::make_shared<N1NormalEvidence>(evidence_chunks, p);
    }
    if (!parallel_moments) {
        Eigen::VectorXd fitted =
            X_for_residuals
                ? Eigen::VectorXd((*X_for_residuals) * beta)
                : Eigen::VectorXd(X * beta);
        residuals = y - fitted;
        rss = n1_normal
                  ? weighted_sum_of_squares_with_n1(
                        y, X, X_for_residuals, beta, residuals, weights,
                        n1_normal->chunks[0])
                  : weighted_sum_of_squares(residuals, weights);
    }
#ifdef HDFE_USE_OPENMP
    else {
        const double* y_ptr = y.data();
        const double* x_base =
            X_for_residuals ? X_for_residuals->data() : X.data();
        const Eigen::Index x_rows =
            X_for_residuals ? X_for_residuals->outerStride() : X.outerStride();
        const double* weight_ptr = weights ? weights->data() : nullptr;
        double* residual_ptr = residuals.data();
        const int chunks = deterministic_ols_chunk_count(n);
        std::vector<long double> rss_tls(
            static_cast<std::size_t>(chunks), 0.0L);
        {
            ObservedOlsRegion observed(
                parallel_observer, chunks > 0, ols_threads);
#pragma omp parallel for schedule(static) num_threads(ols_threads)
            for (int chunk = 0; chunk < chunks; ++chunk) {
                observed.observe_work();
                N1NormalChunk* n1_chunk =
                    n1_normal
                        ? &n1_normal->chunks[static_cast<std::size_t>(chunk)]
                        : nullptr;
                KahanSum rss_local;
                const int begin =
                    deterministic_ols_chunk_begin(n, chunk, chunks);
                const int end =
                    deterministic_ols_chunk_end(n, chunk, chunks);
                for (int i = begin; i < end; ++i) {
                    double fitted_i = 0.0;
                    for (int j = 0; j < p; ++j) {
                        fitted_i +=
                            x_base[
                                static_cast<Eigen::Index>(j) * x_rows + i] *
                            beta(j);
                    }
                    const double u = y_ptr[i] - fitted_i;
                    residual_ptr[i] = u;
                    const long double w =
                        static_cast<long double>(
                            weight_ptr ? weight_ptr[i] : 1.0);
                    rss_local.add(
                        w * static_cast<long double>(u) *
                        static_cast<long double>(u));
                    if (n1_chunk) {
                        n1_chunk->add(
                            y_ptr[i], u,
                            weight_ptr ? weight_ptr[i] : 1.0, p,
                            [&](int j) {
                                return X(i, j);
                            },
                            [&](int j) {
                                return X_for_residuals
                                           ? (*X_for_residuals)(i, j)
                                           : X(i, j);
                            },
                            [&](int j) { return beta(j); });
                    }
                }
                rss_tls[static_cast<std::size_t>(chunk)] = rss_local.sum;
            }
        }
        long double rss_acc = 0.0L;
        for (long double value : rss_tls) {
            rss_acc += value;
        }
        rss = static_cast<double>(rss_acc);
    }
#endif

    const double df_resid = std::max(0.0, n_eff - static_cast<double>(p));
    const double sigma2 =
        (df_resid > 0.0) ? rss / df_resid : 0.0;

    const Eigen::VectorXd* sqrt_ptr = weights ? &sqrt_weights : nullptr;
    int min_clusters = 0;
    // Inclusion-exclusion covariance remains deliberately serial. Only the
    // deterministic bread/xty and residual/RSS loops above report parallel
    // work; this serial phase must not manufacture observer evidence.
    Eigen::MatrixXd covariance;
    try {
        covariance = compute_covariance_multiway(xtx_inv,WX,X,residuals,weights,sqrt_ptr,
            *clusters,df_resid,n_eff,&min_clusters,g_df,g_adj,nullptr,passes);
    } catch (const OlsInferenceRangeError&) {
        n1_normal.reset();
        // Phase 5b: the attempt's pending counts and pair were locals of the stage,
        // freed by the unwinding; the carrier is left as it was (nothing published).
        if (passes && ols_profile_enabled()) {
            std::fprintf(stderr, "cpu_profile label=cluster_passes site=ols route=wide ready=%d pair_rows=%lld\n",
                         passes->ready ? 1 : 0, static_cast<long long>(passes->pair.size()));
        }
        return run_ols_wide(y,X,weights,nullptr,clusters,se_type,total_sum_squares,
            within_sum_squares,n_eff,false,X_for_residuals,parallel_observer,g_df,g_adj,score_low,normalization_means,intercept_covariance,covariance_wide);
    }

    Eigen::VectorXd std_errors = covariance.diagonal().array().cwiseMax(0.0).sqrt();
    Eigen::VectorXd tvalues = Eigen::VectorXd::Zero(p);
    Eigen::VectorXd pvalues = Eigen::VectorXd::Zero(p);
    Eigen::MatrixXd conf_int(p, 2);
    constexpr double kZ = 1.959963984540054;
    for (int j = 0; j < p; ++j) {
        if (std_errors(j) > 0) {
            tvalues(j) = beta(j) / std_errors(j);
            const double tail = 1.0 - normal_cdf(std::abs(tvalues(j)));
            pvalues(j) = 2.0 * tail;
        } else {
            tvalues(j) = 0.0;
            pvalues(j) = 1.0;
        }
        conf_int(j, 0) = beta(j) - kZ * std_errors(j);
        conf_int(j, 1) = beta(j) + kZ * std_errors(j);
    }

    OlsResult result;
    result.coefficients = std::move(beta);
    result.std_errors = std::move(std_errors);
    result.tvalues = std::move(tvalues);
    result.pvalues = std::move(pvalues);
    result.conf_int = std::move(conf_int);
    result.residuals = std::move(residuals);
    result.covariance = std::move(covariance);
    result.xtx_inv = std::move(xtx_inv);
    result.df_resid = df_resid;
    result.rss = rss;
    result.tss = total_sum_squares;
    result.within_tss = within_sum_squares;
    const double missing_r2 = std::numeric_limits<double>::quiet_NaN();
    result.r2 = (total_sum_squares > 0.0)
                    ? 1.0 - rss / total_sum_squares
                    : missing_r2;
    result.r2_within = (within_sum_squares > 0.0)
                           ? 1.0 - rss / within_sum_squares
                           : missing_r2;
    result.sigma2 = sigma2;
    result.nobs = n;
    result.num_clusters = min_clusters;
    result.n1_normal = std::move(n1_normal);
    record_multiway_input_copy(copy_inputs, weights != nullptr, 2);
    return result;
}

OlsResult run_ols_multiway_with_score_low(const Eigen::VectorXd& y,
    const Eigen::Ref<const Eigen::MatrixXd>& X, const Eigen::VectorXd* weights,
    const std::vector<Eigen::VectorXi>* clusters, StandardErrorType se_type,
    double total_sum_squares, double within_sum_squares, ClusterDofMethod g_df, bool g_adj,
    double n_effective, const Eigen::Ref<const Eigen::MatrixXd>* X_for_residuals,
    bool num_threads_explicit, ParallelWorkObserver* parallel_observer,
    const Eigen::MatrixXd* score_low, const Eigen::VectorXd* normalization_means,
    Eigen::VectorXd* intercept_covariance, OlsWideCovariance* covariance_wide, ClusterPasses* passes) {
    return run_ols_multiway_with_score_low_impl(y,X,weights,clusters,se_type,total_sum_squares,
        within_sum_squares,g_df,g_adj,n_effective,X_for_residuals,num_threads_explicit,
        parallel_observer,score_low,normalization_means,intercept_covariance,covariance_wide,passes,false);
}

OlsResult run_ols_cluster_with_response_origin(const Eigen::VectorXd& y,
    const Eigen::Ref<const Eigen::MatrixXd>& X, const std::vector<Eigen::VectorXi>& clusters,
    double total_sum_squares, double within_sum_squares, ClusterDofMethod g_df, bool g_adj,
    double n_effective, bool num_threads_explicit, ParallelWorkObserver* observer,
    ClusterPasses* passes) {
    return run_ols_multiway_with_score_low_impl(y,X,nullptr,&clusters,StandardErrorType::Cluster,
        total_sum_squares,within_sum_squares,g_df,g_adj,n_effective,nullptr,num_threads_explicit,
        observer,nullptr,nullptr,nullptr,nullptr,passes,true);
}

}  // namespace detail
}  // namespace hdfe
