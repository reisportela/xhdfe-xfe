// Independent breadth-first search on the bipartite graph. Build with C++17
// and the repository's src/ and include/ on the header search path.
#include "sparse_rank.hpp"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <map>
#include <random>
#include <utility>
#include <vector>

namespace {

namespace sr = hdfe::detail::sparse_rank;
using Rows = std::vector<std::pair<int, int>>;
int checks = 0;

void check(bool condition, const char* test) {
    ++checks;
    if (!condition) {
        std::cerr << "DOF_CONNECTED_PREFIX_FAIL " << test << '\n';
        std::exit(1);
    }
}

int breadth_first_components(const Rows& rows, int short_min, int short_levels) {
    std::map<int, int> long_nodes;
    std::vector<std::vector<int>> adjacent(static_cast<std::size_t>(short_levels));
    for (const auto& row : rows) {
        const int short_node = row.second - short_min;
        const auto node = long_nodes.emplace(row.first, static_cast<int>(adjacent.size()));
        if (node.second) {
            adjacent.emplace_back();
        }
        const int long_node = node.first->second;
        adjacent[short_node].push_back(long_node);
        adjacent[long_node].push_back(short_node);
    }
    std::vector<bool> visited(adjacent.size());
    std::vector<int> queue;
    int components = 0;
    for (std::size_t start = 0; start < adjacent.size(); ++start) {
        if (visited[start]) {
            continue;
        }
        ++components;
        visited[start] = true;
        queue.assign(1, static_cast<int>(start));
        for (std::size_t front = 0; front < queue.size(); ++front) {
            for (const int next : adjacent[queue[front]]) {
                if (!visited[next]) {
                    visited[next] = true;
                    queue.push_back(next);
                }
            }
        }
    }
    return components;
}

int prefix_rows(const Rows& rows, int short_min, int short_levels) {
    std::vector<int> long_ids;
    std::vector<int> short_ids;
    long_ids.reserve(rows.size());
    short_ids.reserve(rows.size());
    for (const auto& row : rows) {
        long_ids.push_back(row.first);
        short_ids.push_back(row.second);
    }
    return sr::connected_dense_prefix_rows(long_ids.data(), short_ids.data(),
                                           static_cast<int>(rows.size()), short_min, short_levels);
}

void example(const Rows& rows, int short_min, int short_levels, int proof_rows,
             int components, const char* test) {
    const int proof = prefix_rows(rows, short_min, short_levels);
    const int reference = breadth_first_components(rows, short_min, short_levels);
    check(proof == proof_rows && reference == components && (proof == 0 || reference == 1), test);
}

void probe_examples() {
    example({}, 0, 2, 0, 2, "empty prefix");
    example({{7, 123}, {21, 124}, {7, 124}, {42, 123}}, 123, 2, 3, 1,
            "nonconsecutive witness and late leaf");
    example({{7, 123}, {21, 125}, {7, 124}}, 123, 3, 0, 2, "observed isolated level");
    example({{7, 123}, {7, 124}}, 123, 3, 0, 2, "absent short level");
    example({{0, 10}, {4096, 11}}, 10, 2, 0, 2, "collision between different IDs");
    example({{0, 10}, {4096, 10}, {0, 11}}, 10, 2, 0, 1, "collision evicts a witness");

    Rows across_block(16384, {0, 10});
    across_block.back() = {1, 10};
    across_block.emplace_back(1, 11);
    example(across_block, 10, 2, 16385, 1, "witness across a 16384-row boundary");

    Rows bridge(sr::kComponentPrefixRowLimit - 1, {0, 10});
    bridge.back() = {1, 11};
    bridge.emplace_back(0, 11);
    example(bridge, 10, 2, sr::kComponentPrefixRowLimit, 1, "bridge at the prefix limit");
    bridge.insert(bridge.begin(), {0, 10});
    example(bridge, 10, 2, 0, 1, "bridge beyond the prefix limit");
    bridge.pop_back();
    example(bridge, 10, 2, 0, 2, "no bridge in the full graph");

    const int short_min = std::numeric_limits<int>::max() - 63;
    Rows chain;
    for (int i = 0; i < 63; ++i) {
        chain.emplace_back(i, short_min + i);
        chain.emplace_back(i, short_min + (i + 1));
    }
    example(chain, short_min, 64, 126, 1, "64 levels and large offsets");
    std::reverse(chain.begin(), chain.end());
    example(chain, short_min, 64, 126, 1, "reversed chain");
    check(prefix_rows(chain, short_min, 65) == 0, "65 short levels are outside the gate");
    check(prefix_rows({{0, std::numeric_limits<int>::max()}},
                      std::numeric_limits<int>::min(), 2) == 0,
          "out-of-range short value with extreme offset");
}

void check_size_gate() {
    const int min_rows = sr::kComponentBitmapMinRows;
    const int long_at_bitmap_limit = static_cast<int>(sr::kComponentBitmapMaxCells / 64);
    const int long_above_limit = long_at_bitmap_limit + 1;
    check(!sr::component_prefix_size_eligible(long_at_bitmap_limit, 64, long_at_bitmap_limit),
          "existing bitmap owns the equality boundary");
    check(sr::component_prefix_size_eligible(long_above_limit, 64, long_above_limit),
          "above the bitmap threshold");
    check(sr::component_prefix_size_eligible(64, long_above_limit, long_above_limit),
          "reversed effect order");
    check(!sr::component_prefix_size_eligible(64, long_above_limit, min_rows - 1),
          "row-count lower bound");
    check(!sr::component_prefix_size_eligible(long_above_limit, 65, long_above_limit),
          "short dimension greater than 64");
    check(!sr::component_prefix_size_eligible(long_above_limit, 0, long_above_limit),
          "empty short dimension");
    check(sr::component_prefix_size_eligible(50000000, 64, 50000000),
          "pair-cell product greater than INT_MAX");
    check(!sr::component_prefix_size_eligible(50000000, 1, 50000000),
          "one short level handled by existing coarsening");
}

void compare_with_breadth_first_search() {
    std::mt19937 random(8123);
    int proved = 0;
    int inconclusive = 0;
    for (int trial = 0; trial < 1024; ++trial) {
        const int years = 2 + static_cast<int>(random() % 63);
        const int units = 1 + static_cast<int>(random() % 40);
        Rows rows;
        // Seed some graphs with a connected skeleton and vary multiplicities
        // and row order. Leave other graphs free to be disconnected.
        if (trial % 3 == 0) {
            for (int year = 0; year < years; ++year) {
                rows.emplace_back(0, year);
            }
        }
        const int extra = static_cast<int>(random() % 240);
        for (int row = 0; row < extra; ++row) {
            rows.emplace_back(static_cast<int>(random() % units),
                              static_cast<int>(random() % years));
        }
        std::shuffle(rows.begin(), rows.end(), random);
        const int reference = breadth_first_components(rows, 0, years);
        const int prefix = prefix_rows(rows, 0, years);
        if (prefix > 0) {
            ++proved;
            check(reference == 1 && prefix <= static_cast<int>(rows.size()), "BFS comparison");
            const Rows proof_rows(rows.begin(), rows.begin() + prefix);
            check(breadth_first_components(proof_rows, 0, years) == 1, "BFS on the witness prefix");
        } else {
            ++inconclusive;
        }
    }
    check(proved > 0 && inconclusive > 0, "both proof outcomes exercised");
}

}  // namespace

int main() {
    probe_examples();
    check_size_gate();
    compare_with_breadth_first_search();
    std::cout << "DOF_CONNECTED_PREFIX_PASS " << checks << " checks\n";
}
