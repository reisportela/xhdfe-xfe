#pragma once

#include <cstddef>
#include <utility>
#include <vector>

namespace hdfe::detail {

inline constexpr char kFeReadFacts[] = "XHDFE_FE_READ_FACTS";

// Only the complete, final FE columns of one Stata fit can supply facts.
struct FeReadFact {
    const int* raw = nullptr;
    int n = 0;
    int min_id = 0;
    int max_id = 0;
    bool ascending = false;

    bool matches(const int* data, int rows) const noexcept {
        return raw && raw == data && n == rows && min_id >= 0 && max_id >= min_id;
    }
};

struct FeReadFacts {
    const void* owner = nullptr;
    bool verify = false;
    std::vector<FeReadFact> columns;

    const FeReadFact* match(std::size_t d, const int* data, int rows) const noexcept {
        if (d >= columns.size() || !columns[d].matches(data, rows)) return nullptr;
        return &columns[d];
    }
};

inline thread_local const FeReadFacts* fe_read_facts_input = nullptr;

class ScopedFeReadFacts {
public:
    explicit ScopedFeReadFacts(const FeReadFacts* facts) noexcept
        : previous_(std::exchange(fe_read_facts_input, facts)) {}
    ~ScopedFeReadFacts() { fe_read_facts_input = previous_; }
    ScopedFeReadFacts(const ScopedFeReadFacts&) = delete;
    ScopedFeReadFacts& operator=(const ScopedFeReadFacts&) = delete;

private:
    const FeReadFacts* previous_;
};

}  // namespace hdfe::detail
