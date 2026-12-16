// The row blocks of the components' team pass (src/sparse_rank.hpp,
// row_block_count() and row_block_range(); package A, correction M1 of
// 23 November 2026): for every n the blocks of 16 384 rows cover [0, n) exactly
// once, in order, none of them empty, up to n = INT_MAX, where an int sum of n
// and the block size, or of a block's first row and the block size, would
// overflow. Checked without allocating the rows. Build with the overflow
// sanitizer trapping, so that an overflow fails the run instead of passing by
// luck (one command line, from the repository root):
//   g++ -std=gnu++17 -O2 -fsanitize=signed-integer-overflow -fno-sanitize-recover=all
//       -fsanitize-undefined-trap-on-error -Iinclude -Isrc tests/dof_team_blocks_unit.cpp
//       -o dof_team_blocks_unit
// Prints DOF_TEAM_BLOCKS_PASS with the number of checks.

#include "sparse_rank.hpp"

#include <climits>
#include <cstdio>

namespace {

int checks = 0;
int failures = 0;

void check(bool ok, const char* what, long long n) {
    ++checks;
    if (!ok) {
        ++failures;
        std::printf("FAIL n=%lld: %s\n", n, what);
    }
}

void blocks_of(int n, int block_rows) {
    namespace sr = hdfe::detail::sparse_rank;
    const int count = sr::row_block_count(n, block_rows);
    const long long expected = n > 0 ? (static_cast<long long>(n) + block_rows - 1) / block_rows : 0;
    check(count == expected, "the number of blocks", n);
    long long next = 0;  // the first row the next block must start at
    bool ordered = true, nonempty = true;
    for (int b = 0; b < count; ++b) {
        int begin = -1, end = -1;
        sr::row_block_range(b, n, block_rows, &begin, &end);
        ordered = ordered && begin == next;
        nonempty = nonempty && end > begin;
        next = end;
    }
    check(ordered, "a block does not start where the previous one ends", n);
    check(nonempty, "an empty block", n);
    check(next == n, "the blocks do not end at n", n);
}

}  // namespace

int main() {
    const int block_rows = 16384;
    for (const int n : {INT_MAX, INT_MAX - 1, INT_MAX - 16383, INT_MAX - 16384, 1 << 20, 16384, 16385, 1, 0})
        blocks_of(n, block_rows);
    std::printf("%s %d checks\n", failures ? "DOF_TEAM_BLOCKS_FAIL" : "DOF_TEAM_BLOCKS_PASS", checks);
    return failures ? 1 : 0;
}
