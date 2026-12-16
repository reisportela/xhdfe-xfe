// The arithmetic of the degrees-of-freedom caller (package E, E3, 23 November
// 2026; src/sparse_rank.hpp, effect_pair_count() and level_sum(), used by
// compute_fe_dof_reghdfe() in src/hdfe_regressor_v11.cpp): the number of pairs
// of effects at 46 341 and 46 342 effects, where dims * (dims - 1) overflows an
// int although the count still fits, and the sums of levels at INT_MAX and
// INT_MAX + 1. Round 11 (24 November 2026), the rest of E3: the nested degrees
// of freedom (flagged_sum(), the sums nested_dof_levels and nested_dof_coefs of
// fit(), partial_out() and the grouped fit: four nested effects of 2^29 levels
// give 2^31), the nodes of the union-find of a pair (pair_node_count(), in
// count_bipartite_components(): two effects of 2^30 levels give 2^31) and the
// count of pairs of the team pass (pair_count_fits_int(), in
// count_pairs_on_team(): above INT_MAX it declines instead of narrowing).
// Package G also checks the int index limit of the first-pair statistics and
// the optional mobility profile before either caller allocates the graph.
// Checked without allocating the matrix of the pairs. Build with the overflow
// sanitizer (one command line, from the repository root):
//   g++ -std=gnu++17 -O2 -fsanitize=signed-integer-overflow -fno-sanitize-recover=all
//       -fsanitize-undefined-trap-on-error -Iinclude -Isrc tests/dof_arithmetic_unit.cpp
//       -o dof_arithmetic_unit
// With -DDOF_ARITHMETIC_INT the same checks run on the int arithmetic of 2.34.2
// (the negative control): the sanitizer stops the run at the first int
// expression that overflows (an illegal instruction, exit 132), or, where the
// compiler folds an expression without the check, the wrapped value fails its
// check; either way the run is red. Output is unbuffered, so the lines before a
// trap are kept. Built instead with -DDOF_ARITHMETIC_INT -fwrapv and no
// sanitizer, every int expression wraps and each check of a count that does not
// fit an int fails on its own.
// Prints DOF_ARITHMETIC_PASS with the number of checks.

#include "sparse_rank.hpp"

#include <climits>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

int checks = 0;
int failures = 0;

void check(bool ok, const char* what) {
    ++checks;
    if (!ok) {
        ++failures;
        std::printf("FAIL %s\n", what);
    }
}

#if defined(DOF_ARITHMETIC_INT)
// The expressions of 2.34.2: an int product before the conversion, an int sum.
volatile int dims_volatile = 0;
std::size_t pair_count(int dims) {
    dims_volatile = dims;
    const int d = dims_volatile;
    return static_cast<std::size_t>(d * (d - 1) / 2);
}
std::int64_t sum_of(const std::vector<int>& values) {
    int total = 0;
    for (const int v : values) total += v;
    return total;
}
// 2.34.2's nested sums: int nested_dof_levels += term(d) for each nested effect.
std::int64_t nested_sum(const std::vector<std::uint8_t>& flags, const std::vector<int>& terms) {
    int total = 0;
    for (std::size_t d = 0; d < flags.size(); ++d) {
        if (flags[d] != 0) total += terms[d];
    }
    return total;
}
// 2.34.2's union-find size: const int total_nodes = base.num_groups + other.num_groups.
volatile int levels_volatile = 0;
std::int64_t nodes_of(int a, int b) {
    levels_volatile = a;
    const int x = levels_volatile;
    const int total = x + b;
    return total;
}
int component_nodes(std::int64_t nodes) { return static_cast<int>(nodes); }
// 2.34.2's team pass: const int npairs = static_cast<int>(pairs.size()); it declines below 2.
std::int64_t team_pairs(std::size_t pairs) {
    const int n = static_cast<int>(pairs);
    return n < 2 ? -1 : n;
}
#else
std::size_t pair_count(int dims) { return hdfe::detail::sparse_rank::effect_pair_count(dims); }
std::int64_t sum_of(const std::vector<int>& values) { return hdfe::detail::sparse_rank::level_sum(values); }
std::int64_t nested_sum(const std::vector<std::uint8_t>& flags, const std::vector<int>& terms) {
    return hdfe::detail::sparse_rank::flagged_sum(flags, [&](std::size_t d) { return terms[d]; });
}
std::int64_t nodes_of(int a, int b) { return hdfe::detail::sparse_rank::pair_node_count(a, b); }
int component_nodes(std::int64_t nodes) {
    return hdfe::detail::sparse_rank::checked_component_node_count(nodes);
}
// The team pass after round 11: it declines (-1) when the count does not fit an int, and below 2.
std::int64_t team_pairs(std::size_t pairs) {
    if (!hdfe::detail::sparse_rank::pair_count_fits_int(pairs)) return -1;
    const int n = static_cast<int>(pairs);
    return n < 2 ? -1 : n;
}
#endif

bool component_nodes_rejected(std::int64_t nodes) {
    try {
        (void)component_nodes(nodes);
    } catch (const std::length_error&) {
        return true;
    }
    return false;
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);  // the lines before a trap of the negative control are kept
    check(pair_count(0) == 0 && pair_count(1) == 0 && pair_count(2) == 1 && pair_count(3) == 3,
          "pairs of 0 to 3 effects");
    check(pair_count(46341) == 1073720970ULL, "pairs of 46 341 effects (the product still fits an int)");
    check(pair_count(46342) == 1073767311ULL, "pairs of 46 342 effects (the product does not fit an int)");
    check(pair_count(65536) == 2147450880ULL, "pairs of 65 536 effects");
    check(sum_of({INT_MAX}) == INT_MAX, "a sum of levels at INT_MAX");
    check(sum_of({INT_MAX - 5, 5}) == INT_MAX, "a sum of two levels at INT_MAX");
    check(sum_of({INT_MAX, 1}) == static_cast<std::int64_t>(INT_MAX) + 1, "a sum of levels at INT_MAX + 1");
    check(sum_of({INT_MAX, INT_MAX, INT_MAX}) == 3LL * INT_MAX, "a sum of three levels of INT_MAX");
    // round 11: the nested degrees of freedom
    const int p29 = 1 << 29;
    check(nested_sum({1, 1, 1}, {p29, p29, p29}) == 3LL * p29, "three nested effects of 2^29 levels (fits)");
    check(nested_sum({1, 1, 1, 1}, {p29, p29, p29, p29}) == 4LL * p29,
          "four nested effects of 2^29 levels (2^31, the fourth addition does not fit an int)");
    check(nested_sum({1, 0, 1, 1, 1}, {p29, 7, p29, p29, p29}) == 4LL * p29,
          "four nested effects of 2^29 levels and one not nested");
    check(nested_sum({0, 0}, {INT_MAX, INT_MAX}) == 0, "no nested effect");
    // round 11: the nodes of the union-find of a pair of effects
    check(nodes_of(INT_MAX - 1, 1) == INT_MAX, "the levels of a pair at INT_MAX nodes (fits)");
    check(nodes_of(1 << 30, 1 << 30) == (1LL << 31), "two effects of 2^30 levels (2^31 nodes)");
    check(nodes_of(INT_MAX, INT_MAX) == 2LL * INT_MAX, "two effects of INT_MAX levels");
    check(component_nodes(nodes_of(INT_MAX - 1, 1)) == INT_MAX,
          "first-pair statistics accept exactly INT_MAX nodes");
    check(component_nodes_rejected(nodes_of(1 << 30, 1 << 30)),
          "first-pair statistics reject INT_MAX + 1 nodes");
    check(component_nodes(sum_of({INT_MAX - 6, 1, 2, 3})) == INT_MAX,
          "the mobility profile accepts exactly INT_MAX nodes");
    check(component_nodes_rejected(sum_of({INT_MAX - 6, 1, 2, 4})),
          "the mobility profile rejects INT_MAX + 1 nodes");
    check(component_nodes_rejected(sum_of({INT_MAX, INT_MAX, INT_MAX})),
          "the mobility profile rejects three INT_MAX counts");
    // round 11: the count of pairs of the team pass, counted exactly or declined
    check(team_pairs(1000) == 1000 && team_pairs(1) == -1, "1 000 pairs counted, 1 pair declined");
    check(team_pairs(static_cast<std::size_t>(INT_MAX)) == INT_MAX, "INT_MAX pairs counted");
    check(team_pairs(static_cast<std::size_t>(INT_MAX) + 1U) == -1, "INT_MAX + 1 pairs declined");
    check(team_pairs((std::size_t{1} << 32) + 5U) == -1,
          "2^32 + 5 pairs declined (2.34.2 counted 5 of them)");
    if (failures == 0) {
        std::printf("DOF_ARITHMETIC_PASS %d checks\n", checks);
        return 0;
    }
    std::printf("DOF_ARITHMETIC_FAIL %d of %d checks\n", failures, checks);
    return 1;
}
