// Included inside reduced_pcg::internal, after apply_operator.
#ifndef HDFE_LOCAL_VERIFICATION_PRODUCTS_HPP
#define HDFE_LOCAL_VERIFICATION_PRODUCTS_HPP

enum class JointProduct : int { Search, Replace, Energy };

inline bool periodic_verification_allowed(const Config& cfg, bool direct,
                                          const DirectBandReport& factor, int period, int segments) {
    // joint_direct sets direct only after build succeeded. For a ground request,
    // the build requires the ground basis and successful kernel preparation.
    return direct && cfg.direct_band && cfg.ground_band && factor.ground_attempted &&
           factor.groups > 0 && period > 0 && period < segments;
}

inline std::size_t verification_word_mismatches(const double* left, const double* right, std::size_t size) {
    std::size_t mismatches = 0;
    for (std::size_t i = 0; i < size; ++i)
        mismatches += std::memcmp(left + i, right + i, sizeof(double)) != 0 || !finite(left[i]) || !finite(right[i]);
    return mismatches;
}

template <int W>
bool apply_joint_product(const Geometry& g, const Team& team, const double* in, double* out, double* T,
                         Work& work, const Config& cfg, Report& rep, JointProduct kind, bool eligible) {
    const bool search = kind == JointProduct::Search;
    const bool verify = !search && eligible;
    if (!cfg.profile_products && !cfg.audit_products) {
        apply_operator<W>(g, team, in, out, T, work, search, verify);
        return true;
    }
    auto& count = rep.joint_products[static_cast<int>(kind)];
    const auto start = std::chrono::steady_clock::now();
    const auto before = work.periodic_products + work.periodic_verification_products;
#ifdef XHDFE_SOLVE_CERT
    const auto before_five = work.periodic_five_products;
#endif
    apply_operator<W>(g, team, in, out, T, work, search, verify);
    const bool used = work.periodic_products + work.periodic_verification_products != before;
    count.seconds += seconds_since(start);
    ++count.calls;
    count.periodic += used;
#ifdef XHDFE_SOLVE_CERT
    const bool five = work.periodic_five_products != before_five;
    if (five) {
        const int tail = (g.L_op % work.periodic_segments) * g.small_levels;
        ++count.five;
        count.degree = work.periodic_degree;
        count.min_tail = count.five == 1 ? tail : std::min(count.min_tail, tail);
        count.max_tail = std::max(count.max_tail, tail);
    }
    if (!cfg.audit_products || !used || (!verify && !five)) return true;
#else
    if (!cfg.audit_products || !verify || !used) return true;
#endif

    const auto words = static_cast<std::size_t>(g.m) * W;
    try {
        Buffer<double> reference;
        reference.allocate(words);
#ifdef XHDFE_SOLVE_CERT
        std::size_t old_mismatch = 0;
        if (five) {
            // Same operator, same input: compare with the previous periodic
            // implementation before the independent full-operator check.
            struct RestoreAudit {
                Work& work;
                bool enabled;
                long long search, verify, hinted, five;
                ~RestoreAudit() {
                    work.periodic_five_enabled = enabled;
                    work.periodic_products = search;
                    work.periodic_verification_products = verify;
                    work.hinted_applies = hinted;
                    work.periodic_five_products = five;
                }
            } restore{work, work.periodic_five_enabled, work.periodic_products,
                        work.periodic_verification_products, work.hinted_applies, work.periodic_five_products};
            work.periodic_five_enabled = false;
            apply_operator<W>(g, team, in, reference.data(), T, work, search, verify);
            old_mismatch = verification_word_mismatches(out, reference.data(), words);
            count.old_words += words;
            count.old_mismatches += old_mismatch;
        }
#endif
        const auto hinted = work.hinted_applies;
        apply_operator<W>(g, team, in, reference.data(), T, work);
        work.hinted_applies = hinted;  // the audit's extra application is not part of the estimator
        const auto mismatches = verification_word_mismatches(out, reference.data(), words);
        count.words += words;
        count.mismatches += mismatches;
#ifdef XHDFE_SOLVE_CERT
        return old_mismatch == 0 && mismatches == 0;
#else
        return mismatches == 0;
#endif
    } catch (const std::bad_alloc&) {
        ++count.audit_failures;
        return false;
    }
}

#endif
