// Sparse identifier ranking for the indexers of the core (phase 1 of the
// Stata-path plan; design note Verifications/perf_stata_path_20261114/fase1/
// DESENHO_FASE1.md).
//
// When the raw int32 identifiers of a fixed effect span more than twice the
// rows (or more than the 50 million levels some indexers allow), the indexers
// used to number them in series: a sort of (identifier, row) pairs for the
// ascending numbering, a hash map for the order of first appearance. Here the
// same numbers come from a bitmap over [min, max] with per-word prefix counts,
// on the caller's team: the rank of an identifier is the number of distinct
// identifiers below it, which is the ascending numbering of the sort, and the
// order of first appearance follows from the ranks and the first row of each
// level. Everything is integer and exact (idempotent ORs, exact minima, sums
// over fixed logical chunks), so the numbers do not depend on the team, the
// schedule or the chunking.
//
// The index takes 8 + 4 bytes per 64 identifiers of the range and is used only
// when that fits min(256 MiB, 8 n) bytes (fits()). Outside this budget the
// CPU tier can rank indices in the same allowance. Other callers stay serial.
// XHDFE_SPARSE_RANK=0, read once per process, restores today's serial
// branches at every call site. With XHDFE_PROFILE_CPU=1 the call sites print
// one "cpu_profile label=sparse_rank" line each (profile_line()).
// XHDFE_SPARSE_RANK_VERIFY=1 (tests only) makes every call site that took the
// index compare its result with today's serial branch (verify_*()).
#ifndef XHDFE_SPARSE_RANK_HPP
#define XHDFE_SPARSE_RANK_HPP

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <new>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "hdfe/deterministic_parallel.hpp"
#include "hdfe/parallel_work_observer.hpp"
#include "fit_optimisation_log.hpp"

// The runner uses OpenMP whenever the translation unit is compiled with it
// (the core defines HDFE_USE_OPENMP as well; a test built with -fopenmp alone
// must not run its teams serially).
#if defined(HDFE_USE_OPENMP) || defined(_OPENMP)
#define XHDFE_SPARSE_RANK_OPENMP 1
#include <omp.h>
#endif

namespace hdfe {
namespace detail {
namespace sparse_rank {

// The budget of bitmap plus prefixes (design note, section 2).
constexpr std::uint64_t kBudgetBytes = std::uint64_t{256} << 20;

// XHDFE_SPARSE_RANK: "0" restores today's serial branches; anything else, or
// nothing, keeps the ranking. Read once per process.
inline bool enabled() {
    namespace opt = optimisation;
    const auto on = runtime_cached([] { return opt::exact_switch("XHDFE_SPARSE_RANK", true); });
    opt::inherited(opt::Feature::SparseRank, on);
    if (!on) opt::off(opt::Feature::SparseRank);
    return on;
}

// The rule of cpu_profile_enabled() in the core.
inline bool profile_enabled() {
    return runtime_cached([] {
        const char* raw = runtime_value("XHDFE_PROFILE_CPU");
        return raw != nullptr && *raw != '\0' && *raw != '0';
    });
}

inline int popcount64(std::uint64_t x) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_popcountll(x);
#else
    x = x - ((x >> 1U) & UINT64_C(0x5555555555555555));
    x = (x & UINT64_C(0x3333333333333333)) + ((x >> 2U) & UINT64_C(0x3333333333333333));
    x = (x + (x >> 4U)) & UINT64_C(0x0F0F0F0F0F0F0F0F);
    return static_cast<int>((x * UINT64_C(0x0101010101010101)) >> 56U);
#endif
}

// Words of the bitmap over [min_id, max_id], the range formed in 64 bits.
inline std::uint64_t words_for(int min_id, int max_id) noexcept {
    const std::int64_t range =
        static_cast<std::int64_t>(max_id) - static_cast<std::int64_t>(min_id) + 1;
    return range > 0 ? (static_cast<std::uint64_t>(range) + 63U) / 64U : 0U;
}

// The algorithm, never the numbering: the index is used when its 12 bytes per
// word fit the budget and never exceed the 8 n bytes of (identifier, row)
// pairs that today's sorted branch allocates. At most 2^26 words for an int32
// range, so the products cannot overflow.
inline bool fits(int min_id, int max_id, int n,
                 std::uint64_t budget = kBudgetBytes) noexcept {
    if (n <= 0 || max_id < min_id) {
        return false;
    }
    const std::uint64_t words = words_for(min_id, max_id);
    const std::uint64_t bytes = words * 12U;
    return words > 0U && bytes <= budget &&
           bytes <= std::uint64_t{8} * static_cast<std::uint64_t>(n);
}

// Why a call site keeps today's serial branch, for the profile line.
inline const char* serial_reason() { return enabled() ? "budget" : "off"; }

// XHDFE_SPARSE_RANK_VERIFY=1 (a test hook, off by default, read once per
// process): every call site that took the index also computes today's serial
// result and compares it field by field. A match prints
// "cpu_profile label=sparse_rank_verify site=<site> ok=1" under
// XHDFE_PROFILE_CPU. A difference always prints the line with ok=0 and the
// field (the tier turns exceptions into declines, so the line is the evidence)
// and throws std::logic_error naming the site; inside an OpenMP region, where
// an exception cannot leave, it is recorded and verify_rethrow() throws it
// after the region.
inline bool verify_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("XHDFE_SPARSE_RANK_VERIFY");
        return e != nullptr && e[0] == '1' && e[1] == '\0';
    }();
    return on;
}

inline std::atomic<int>& verify_pending() {
    static std::atomic<int> pending{0};
    return pending;
}

inline void verify_ok(const char* site) {
    if (!profile_enabled()) {
        return;
    }
    std::ostringstream line;
    line << "cpu_profile label=sparse_rank_verify site=" << site << " ok=1\n";
    std::cerr << line.str();
}

inline void verify_fail(const char* site, const char* what) {
    std::ostringstream line;
    line << "cpu_profile label=sparse_rank_verify site=" << site << " ok=0 what=" << what
         << '\n';
    std::cerr << line.str();
#if defined(XHDFE_SPARSE_RANK_OPENMP)
    if (omp_in_parallel()) {
        verify_pending().store(1, std::memory_order_relaxed);
        return;
    }
#endif
    throw std::logic_error(std::string("sparse_rank verify: ") + site + ": " + what +
                           " differs from today's serial branch");
}

inline void verify_check(bool same, const char* site, const char* what) {
    if (!same) {
        verify_fail(site, what);
    }
}

// After an OpenMP region whose bodies verify: throw what they recorded.
inline void verify_rethrow() {
    if (verify_pending().exchange(0, std::memory_order_relaxed) != 0) {
        throw std::logic_error(
            "sparse_rank verify: a difference inside a parallel region (see the "
            "sparse_rank_verify line with ok=0)");
    }
}

// The bitmap and its prefix counts. rank(v) is the number of distinct indexed
// identifiers below v, for v among them.
struct Index {
    int min_id = 0;
    int levels = 0;
    std::uint64_t words = 0;
    std::unique_ptr<std::atomic<std::uint64_t>[]> bits;
    std::unique_ptr<std::uint32_t[]> prefix;

    int rank(int v) const noexcept {
        const std::uint64_t u = static_cast<std::uint64_t>(
            static_cast<std::int64_t>(v) - static_cast<std::int64_t>(min_id));
        const std::uint64_t w = u >> 6U;
        const std::uint64_t below = (std::uint64_t{1} << (u & 63U)) - 1U;
        return static_cast<int>(
            prefix[w] + static_cast<std::uint32_t>(popcount64(
                            bits[w].load(std::memory_order_relaxed) & below)));
    }

    void clear() noexcept {
        bits.reset();
        prefix.reset();
        words = 0;
        levels = 0;
    }
};

// Runs body(unit) for every unit in [0, units) on a team of the caller's size
// (never more), reporting to the caller's observer when there is one. Serial
// without OpenMP, with one thread or with one unit. The bodies do not throw.
struct OmpRun {
    int threads = 1;
    ParallelWorkObserver* observer = nullptr;

    template <class Body>
    void operator()(int units, Body&& body) const {
        if (units <= 0) {
            return;
        }
#if defined(XHDFE_SPARSE_RANK_OPENMP)
        const int team = std::max(1, threads);
        if (team > 1 && units > 1) {
            if (observer != nullptr) {
                observer->begin_region(team);
            }
#pragma omp parallel num_threads(team)
            {
                bool observed = false;
#pragma omp for schedule(static)
                for (int unit = 0; unit < units; ++unit) {
                    if (observer != nullptr && !observed) {
                        observer->observe_work();
                        observed = true;
                    }
                    body(unit);
                }
            }
            if (observer != nullptr) {
                observer->end_region();
            }
            return;
        }
#endif
        for (int unit = 0; unit < units; ++unit) {
            body(unit);
        }
    }
};

// Builds the index of raw[0..n), whose minimum and maximum are min_id and
// max_id. False, with nothing allocated, when it does not fit; then the
// caller keeps today's branch. Allocation failures propagate.
template <class Run>
bool build_index(const int* raw, int n, int min_id, int max_id, const Run& run,
                 Index& out, std::uint64_t budget = kBudgetBytes) {
    out.clear();
    if (!fits(min_id, max_id, n, budget)) {
        return false;
    }
    const std::uint64_t words = words_for(min_id, max_id);
    const int word_count = static_cast<int>(words);  // at most 2^26
    std::unique_ptr<std::atomic<std::uint64_t>[]> bits(
        new std::atomic<std::uint64_t>[static_cast<std::size_t>(words)]);
    std::unique_ptr<std::uint32_t[]> prefix(
        new std::uint32_t[static_cast<std::size_t>(words)]);
    const int word_chunks = deterministic_parallel_chunk_count(word_count);
    const int row_chunks = deterministic_parallel_chunk_count(n);
    std::atomic<std::uint64_t>* const bit_words = bits.get();
    std::uint32_t* const prefix_words = prefix.get();
    run(word_chunks, [&](int chunk) {
        const int first = deterministic_parallel_chunk_begin(word_count, chunk, word_chunks);
        const int last = deterministic_parallel_chunk_end(word_count, chunk, word_chunks);
        for (int w = first; w < last; ++w) {
            bit_words[w].store(0U, std::memory_order_relaxed);
        }
    });
    const std::int64_t low = min_id;
    run(row_chunks, [&](int chunk) {
        const int first = deterministic_parallel_chunk_begin(n, chunk, row_chunks);
        const int last = deterministic_parallel_chunk_end(n, chunk, row_chunks);
        for (int i = first; i < last; ++i) {
            const std::uint64_t u =
                static_cast<std::uint64_t>(static_cast<std::int64_t>(raw[i]) - low);
            const std::uint64_t mask = std::uint64_t{1} << (u & 63U);
            std::atomic<std::uint64_t>& word = bit_words[u >> 6U];
            if ((word.load(std::memory_order_relaxed) & mask) == 0U) {
                word.fetch_or(mask, std::memory_order_relaxed);
            }
        }
    });
    std::vector<std::uint64_t> chunk_begin(static_cast<std::size_t>(word_chunks) + 1U, 0U);
    run(word_chunks, [&](int chunk) {
        const int first = deterministic_parallel_chunk_begin(word_count, chunk, word_chunks);
        const int last = deterministic_parallel_chunk_end(word_count, chunk, word_chunks);
        std::uint64_t count = 0U;
        for (int w = first; w < last; ++w) {
            count += static_cast<std::uint64_t>(
                popcount64(bit_words[w].load(std::memory_order_relaxed)));
        }
        chunk_begin[static_cast<std::size_t>(chunk) + 1U] = count;
    });
    for (int chunk = 0; chunk < word_chunks; ++chunk) {
        chunk_begin[static_cast<std::size_t>(chunk) + 1U] +=
            chunk_begin[static_cast<std::size_t>(chunk)];
    }
    run(word_chunks, [&](int chunk) {
        const int first = deterministic_parallel_chunk_begin(word_count, chunk, word_chunks);
        const int last = deterministic_parallel_chunk_end(word_count, chunk, word_chunks);
        std::uint64_t below = chunk_begin[static_cast<std::size_t>(chunk)];
        for (int w = first; w < last; ++w) {
            prefix_words[w] = static_cast<std::uint32_t>(below);
            below += static_cast<std::uint64_t>(
                popcount64(bit_words[w].load(std::memory_order_relaxed)));
        }
    });
    out.min_id = min_id;
    out.levels = static_cast<int>(chunk_begin[static_cast<std::size_t>(word_chunks)]);
    out.words = words;
    out.bits = std::move(bits);
    out.prefix = std::move(prefix);
    return true;
}

// out[i] = the ascending dense rank of raw[i] (the numbering of the sorts).
template <class Run>
void map_ranks(const int* raw, int n, const Index& index, int* out, const Run& run) {
    const int chunks = deterministic_parallel_chunk_count(n);
    run(chunks, [&](int chunk) {
        const int first = deterministic_parallel_chunk_begin(n, chunk, chunks);
        const int last = deterministic_parallel_chunk_end(n, chunk, chunks);
        for (int i = first; i < last; ++i) {
            out[i] = index.rank(raw[i]);
        }
    });
}

// Ascending ranks for the CPU tier and the private singleton counters after
// the bitmap has declined its budget. The input never aliases either buffer.
// The caller supplies its original executor and an output of n integers.
struct SparseSort {
    const char* path = nullptr;
    int team = 1;
    int workers = 0;
    bool allocation_failed = false;
};

template<class Team>
SparseSort sort_sparse_codes(const int* src, int n, int* codes, int& levels, const Team& team,
                             std::vector<int>& low, std::vector<int>& high, bool count_workers = false) {
    static_assert(sizeof(int) == 4 && std::numeric_limits<int>::digits == 31);
    const int parts = static_cast<int>(low.size());
    if (8ULL * parts > sparse_rank::kBudgetBytes) return {};
    const auto run = [&](auto body) {
        team.run(parts, [&](int b) {
            const int first = static_cast<int>(deterministic_parallel_chunk_begin(n, b, parts));
            const int last = static_cast<int>(deterministic_parallel_chunk_begin(n, b + 1, parts));
            body(b, first, last);
        });
    };
    // Count the first position of a level, including across block boundaries.
    // The extrema are already in out. Reuse low for the ordered case.
    int observed = 1;
    const auto changes = [&](const int* rows, int* counts) {
        run([&](int b, int first, int last) {
#ifdef _OPENMP
            if (b == 0) observed = omp_get_num_threads();
#endif
            int count = 0;
            bool ordered = true;
            for (int i = first; i < last; ++i) {
                const int v = src[rows ? rows[i] : i];
                const int prev = i == 0 ? v : src[rows ? rows[i - 1] : i - 1];
                ordered &= v >= prev;
                count += i == 0 || v != prev;
            }
            counts[b] = ordered ? count : -1;
        });
    };
    changes(nullptr, low.data());
    if (observed <= 1) return {};
    std::unique_ptr<int[]> storage;
    const int* rows = nullptr;
    if (std::find(low.begin(), low.end(), -1) != low.end()) {
        // Release both range vectors before the one uninitialised allocation.
        // Passes 1 and 3 write into the required output, 2 and 4 into storage.
        const std::uint64_t words = static_cast<std::uint64_t>(n) + 256ULL * parts;
        if (words * sizeof(int) > std::min<std::uint64_t>(8ULL * n, sparse_rank::kBudgetBytes)) return {};
        std::vector<int>().swap(low);
        std::vector<int>().swap(high);
        storage.reset(new (std::nothrow) int[static_cast<std::size_t>(words)]);
        if (!storage) return {nullptr, 1, 0, true};
        int* const hist = storage.get() + n;
        for (int pass = 0; pass < 4; ++pass) {
            const int shift = 8 * pass;
            const auto digit = [shift](int v) {
                return ((static_cast<std::uint32_t>(v) ^ 0x80000000U) >> shift) & 255U;
            };
            int* const dest = pass % 2 ? storage.get() : codes;
            run([&](int b, int first, int last) {
                int* const h = hist + 256U * b;
                std::fill_n(h, 256, 0);
                for (int i = first; i < last; ++i) ++h[digit(src[rows ? rows[i] : i])];
            });
            // Disjoint intervals in digit then logical block order preserve
            // the input order within ties, whatever the schedule of either pass.
            int start = 0;
            for (int d = 0; d < 256; ++d) {
                for (int b = 0; b < parts; ++b) {
                    int& slot = hist[256U * b + d];
                    const int count = slot;
                    slot = start;
                    start += count;
                }
            }
            run([&](int b, int first, int last) {
                int* const cursor = hist + 256U * b;
                for (int i = first; i < last; ++i) {
                    const int row = rows ? rows[i] : i;
                    dest[cursor[digit(src[row])]++] = row;
                }
            });
            rows = dest;
        }
        changes(rows, hist);
    }
    int* const counts = rows ? storage.get() + n : low.data();
    for (int b = 0; b < parts; ++b) {
        const int count = counts[b];
        if (count < 0) throw std::logic_error("xhdfe: unordered tier indices after radix sort");
        counts[b] = levels;
        levels += count;
    }
    // Report the team and, in the trace, the distinct workers that actually
    // wrote codes. Each prefix belongs to one nonempty block and is now spare.
    run([&](int b, int first, int last) {
        int rank = counts[b] - 1;
        for (int i = first; i < last; ++i) {
            const int row = rows ? rows[i] : i;
            if (i == 0 || src[row] != src[rows ? rows[i - 1] : i - 1]) ++rank;
            codes[row] = rank;
        }
#ifdef _OPENMP
        if (b == 0) observed = omp_get_num_threads();
#endif
#ifdef _OPENMP
        counts[b] = omp_get_thread_num();
#else
        counts[b] = 0;
#endif
    });
    int workers = 0;
    if (count_workers || sparse_rank::profile_enabled()) {
        for (int b = 0; b < parts; ++b)
            workers += std::find(counts, counts + b, counts[b]) == counts + b;
    }
    return {rows ? "radix" : "ordered", observed, workers};
}

// Ascending dense codes 0..levels-1 become codes by order of first appearance,
// in place: the first row of every level is an exact minimum, and the code of
// a level is the number of levels whose first row comes before its own,
// counted per block and summed in block order. The scheme of
// build_indexer_lite_team(), with the level given by the rank.
template <class Run>
void first_appearance_in_place(int* codes, int n, int levels, const Run& run) {
    if (n <= 0 || levels <= 0) {
        return;
    }
    std::unique_ptr<std::atomic<int>[]> first_row(
        new std::atomic<int>[static_cast<std::size_t>(levels)]);
    std::vector<int> renumber(static_cast<std::size_t>(levels));
    std::atomic<int>* const first = first_row.get();
    const int level_chunks = deterministic_parallel_chunk_count(levels);
    const int chunks = deterministic_parallel_chunk_count(n);
    run(level_chunks, [&](int chunk) {
        const int lo = deterministic_parallel_chunk_begin(levels, chunk, level_chunks);
        const int hi = deterministic_parallel_chunk_end(levels, chunk, level_chunks);
        for (int level = lo; level < hi; ++level) {
            first[level].store(std::numeric_limits<int>::max(), std::memory_order_relaxed);
        }
    });
    run(chunks, [&](int chunk) {
        const int lo = deterministic_parallel_chunk_begin(n, chunk, chunks);
        const int hi = deterministic_parallel_chunk_end(n, chunk, chunks);
        for (int i = lo; i < hi; ++i) {
            std::atomic<int>& slot = first[codes[i]];
            int seen = slot.load(std::memory_order_relaxed);
            while (i < seen &&
                   !slot.compare_exchange_weak(seen, i, std::memory_order_relaxed)) {
            }
        }
    });
    std::vector<int> block_begin(static_cast<std::size_t>(chunks) + 1U, 0);
    run(chunks, [&](int chunk) {
        const int lo = deterministic_parallel_chunk_begin(n, chunk, chunks);
        const int hi = deterministic_parallel_chunk_end(n, chunk, chunks);
        int firsts = 0;
        for (int i = lo; i < hi; ++i) {
            firsts += first[codes[i]].load(std::memory_order_relaxed) == i ? 1 : 0;
        }
        block_begin[static_cast<std::size_t>(chunk) + 1U] = firsts;
    });
    for (int chunk = 0; chunk < chunks; ++chunk) {
        block_begin[static_cast<std::size_t>(chunk) + 1U] +=
            block_begin[static_cast<std::size_t>(chunk)];
    }
    run(chunks, [&](int chunk) {
        const int lo = deterministic_parallel_chunk_begin(n, chunk, chunks);
        const int hi = deterministic_parallel_chunk_end(n, chunk, chunks);
        int code = block_begin[static_cast<std::size_t>(chunk)];
        for (int i = lo; i < hi; ++i) {
            const int level = codes[i];
            if (first[level].load(std::memory_order_relaxed) == i) {
                renumber[static_cast<std::size_t>(level)] = code++;
            }
        }
    });
    run(chunks, [&](int chunk) {
        const int lo = deterministic_parallel_chunk_begin(n, chunk, chunks);
        const int hi = deterministic_parallel_chunk_end(n, chunk, chunks);
        for (int i = lo; i < hi; ++i) {
            codes[i] = renumber[static_cast<std::size_t>(codes[i])];
        }
    });
}

// True when values[0..n) never decrease.
template <class Run>
bool non_decreasing(const int* values, int n, const Run& run) {
    if (n <= 1) {
        return true;
    }
    const int chunks = deterministic_parallel_chunk_count(n);
    std::vector<unsigned char> rising(static_cast<std::size_t>(chunks), 1U);
    run(chunks, [&](int chunk) {
        const int lo = deterministic_parallel_chunk_begin(n, chunk, chunks);
        const int hi = deterministic_parallel_chunk_end(n, chunk, chunks);
        int previous = lo > 0 ? values[lo - 1] : values[lo];
        for (int i = lo; i < hi; ++i) {
            if (values[i] < previous) {
                rising[static_cast<std::size_t>(chunk)] = 0U;
                return;
            }
            previous = values[i];
        }
    });
    return std::all_of(rising.begin(), rising.end(),
                       [](unsigned char flag) { return flag != 0U; });
}

// The group_ptr of finalize_contiguous_groups() for non-decreasing ids in
// [0, groups), groups + 1 entries: the levels up to the first one begin at 0,
// every later level at the one row where the ids rise to it or past it, and
// the levels after the last one at n. Every entry is written exactly once.
template <class Run>
void fill_group_ptr(const int* ids, int n, int groups, int* group_ptr, const Run& run) {
    if (n <= 0 || groups <= 0) {
        return;
    }
    const int first_group = ids[0];
    const int last_group = ids[n - 1];
    for (int g = 0; g <= first_group; ++g) {
        group_ptr[g] = 0;
    }
    const int chunks = deterministic_parallel_chunk_count(n);
    run(chunks, [&](int chunk) {
        const int lo = std::max(1, deterministic_parallel_chunk_begin(n, chunk, chunks));
        const int hi = deterministic_parallel_chunk_end(n, chunk, chunks);
        for (int i = lo; i < hi; ++i) {
            const int g = ids[i];
            for (int fill = ids[i - 1] + 1; fill <= g; ++fill) {
                group_ptr[fill] = i;
            }
        }
    });
    for (int fill = last_group + 1; fill <= groups; ++fill) {
        group_ptr[fill] = n;
    }
}

// Phase 2 of the Stata-path plan (design note Verifications/perf_stata_path_20261114/
// fase2/DESENHO_FASE2.md, section 6): does build_indexer() (src/fe_absorption.cpp)
// number an effect of n rows, whose identifiers lie in [min_id, max_id] with
// `levels` distinct values, by their ascending compact ranks, that is with
// num_groups == num_levels_present? Outside its dense branch (a range above 50
// million or above 2n) always; inside it when fewer than 90 % of the range is
// present (it compacts) or all of it is (raw - min is then the rank). With at least
// 90 % present and holes it keeps raw - min, which is not the rank. The constants
// are build_indexer()'s; the tests compare this rule with the builder.
inline bool indexer_numbers_by_rank(int n, int min_id, int max_id, int levels) noexcept {
    const long long range =
        static_cast<long long>(max_id) - static_cast<long long>(min_id) + 1LL;
    const bool dense = range > 0 && range <= 50000000LL &&
                       range <= static_cast<long long>(n) * 2LL;
    if (!dense) {
        return true;
    }
    const long long present = levels;
    return present * 10LL < range * 9LL || present == range;
}

// groups_contiguous and group_ptr of build_indexer() for an effect numbered by its
// ascending compact ranks `codes` (0..levels-1): the rows are grouped exactly when
// the codes never fall, and group_ptr then has levels + 1 entries; the scheme of
// build_indexer_sparse_rank(). Returns groups_contiguous; group_ptr is left empty
// when it is false.
template <class Run>
bool contiguous_group_ptr(const int* codes, int n, int levels, std::vector<int>& group_ptr,
                          const Run& run) {
    group_ptr.clear();
    if (n <= 0 || levels <= 0 || !non_decreasing(codes, n, run)) {
        return false;
    }
    group_ptr.assign(static_cast<std::size_t>(levels) + 1U, n);
    fill_group_ptr(codes, n, levels, group_ptr.data(), run);
    return true;
}

// The question of fe_nested_within_cluster(): does every level of fe meet a
// single value of clusters? On the index of fe: the first row of every level
// by an exact minimum, then every row against that row, one flag per block.
// The answer does not depend on which row stands for a level. Not used by the
// core: the bench of 14 Nov found it slower than today's hash, which stops at
// the first conflict (Verifications/perf_stata_path_20261114/fase1/
// DECISAO_VISTAS_BENCH_20261114.md); kept for the unit test and the bench.
template <class Run>
bool nested_by_rank(const int* fe, const int* clusters, int n, const Index& index,
                    const Run& run) {
    const int levels = index.levels;
    if (n <= 0 || levels <= 0) {
        return true;
    }
    std::unique_ptr<std::atomic<int>[]> first_row(
        new std::atomic<int>[static_cast<std::size_t>(levels)]);
    std::atomic<int>* const first = first_row.get();
    const int level_chunks = deterministic_parallel_chunk_count(levels);
    const int chunks = deterministic_parallel_chunk_count(n);
    run(level_chunks, [&](int chunk) {
        const int lo = deterministic_parallel_chunk_begin(levels, chunk, level_chunks);
        const int hi = deterministic_parallel_chunk_end(levels, chunk, level_chunks);
        for (int level = lo; level < hi; ++level) {
            first[level].store(std::numeric_limits<int>::max(), std::memory_order_relaxed);
        }
    });
    run(chunks, [&](int chunk) {
        const int lo = deterministic_parallel_chunk_begin(n, chunk, chunks);
        const int hi = deterministic_parallel_chunk_end(n, chunk, chunks);
        for (int i = lo; i < hi; ++i) {
            std::atomic<int>& slot = first[index.rank(fe[i])];
            int seen = slot.load(std::memory_order_relaxed);
            while (i < seen &&
                   !slot.compare_exchange_weak(seen, i, std::memory_order_relaxed)) {
            }
        }
    });
    std::vector<unsigned char> same(static_cast<std::size_t>(chunks), 1U);
    run(chunks, [&](int chunk) {
        const int lo = deterministic_parallel_chunk_begin(n, chunk, chunks);
        const int hi = deterministic_parallel_chunk_end(n, chunk, chunks);
        for (int i = lo; i < hi; ++i) {
            const int row = first[index.rank(fe[i])].load(std::memory_order_relaxed);
            if (clusters[i] != clusters[row]) {
                same[static_cast<std::size_t>(chunk)] = 0U;
                return;
            }
        }
    });
    return std::all_of(same.begin(), same.end(),
                       [](unsigned char flag) { return flag != 0U; });
}

// One line per site under XHDFE_PROFILE_CPU. For ordered and radix ranks the
// team size and active worker count refer to the final write of the codes.
inline void profile_line(const char* site, const char* path, const char* reason, int n,
                         int min_id, int max_id, int levels, int team,
                         const std::chrono::steady_clock::time_point& start, int workers = 0) {
    // The rank sites already call this after the choice, even with no trace.
    if (optimisation::current && (std::strcmp(path, "bitmap") == 0 || std::strcmp(path, "ordered") == 0 ||
                                  std::strcmp(path, "radix") == 0)) {
        optimisation::start(optimisation::Feature::SparseRank);
        optimisation::accept(optimisation::Feature::SparseRank, team);
    } else if (optimisation::current && std::strcmp(path, "serial") == 0 &&
               std::strcmp(reason, "off") != 0) {
        if (std::strcmp(reason, "memory") == 0) {
            optimisation::start(optimisation::Feature::SparseRank);
            optimisation::reject(optimisation::Feature::SparseRank, "memory", optimisation::Serial);
        } else {
            optimisation::gate(optimisation::Feature::SparseRank, false, "budget");
        }
    }
    if (!profile_enabled()) {
        return;
    }
    const std::chrono::duration<double, std::milli> elapsed =
        std::chrono::steady_clock::now() - start;
    const long long range =
        n > 0 ? static_cast<long long>(max_id) - static_cast<long long>(min_id) + 1LL : 0LL;
    std::ostringstream line;
    line << "cpu_profile label=sparse_rank site=" << site << " path=" << path
         << " reason=" << reason << " n=" << n << " range=" << range << " levels=" << levels
         << " words=" << words_for(min_id, max_id) << " team=" << team;
    if (workers > 0) line << " workers=" << workers;
    line << " ms=" << elapsed.count() << '\n';
    std::cerr << line.str();
}

inline constexpr std::int64_t kComponentBitmapMaxCells = 1LL << 28;
inline constexpr int kComponentBitmapMinRows = 1 << 20;
inline constexpr int kComponentPrefixShortLimit = 64;
inline constexpr int kComponentPrefixRowLimit = 1 << 15;

inline bool component_prefix_size_eligible(int base_levels, int other_levels,
                                           std::int64_t rows) noexcept {
    const int short_levels = std::min(base_levels, other_levels);
    return short_levels >= 2 && short_levels <= kComponentPrefixShortLimit &&
           rows >= kComponentBitmapMinRows &&
           static_cast<std::int64_t>(base_levels) * other_levels >
               kComponentBitmapMaxCells;
}

// If the prefix joins all the short levels, every observed long level belongs
// to the same component: it has an edge to some short level in the full graph.
// The caller must establish that there are no empty levels on the long side.
// Return the number of rows needed for the proof, or zero if inconclusive.
template <typename ShortCode>
inline int connected_prefix_rows(const int* long_ids, int rows, int short_levels,
                                 ShortCode short_code) noexcept {
    if (short_levels < 2 || short_levels > kComponentPrefixShortLimit) {
        return 0;
    }
    // A collision can evict a witness. Only equal long identifiers supply an edge.
    struct Witness {
        int long_id = 0;
        int short_level = -1;
    };
    std::array<Witness, 1 << 12> witnesses;
    std::array<int, kComponentPrefixShortLimit> parent;
    for (int level = 0; level < short_levels; ++level) {
        parent[level] = level;
    }
    const auto root = [&parent](int level) {
        while (parent[level] != level) {
            level = parent[level];
        }
        return level;
    };

    int components = short_levels;
    const int limit = std::min(rows, kComponentPrefixRowLimit);
    for (int row = 0; row < limit; ++row) {
        const int id = long_ids[row];
        const int code = short_code(row);
        if (code < 0 || code >= short_levels) {
            return 0;
        }
        const auto bits = static_cast<std::uint32_t>(id);
        auto& witness = witnesses[(bits ^ (bits >> 16)) & (witnesses.size() - 1)];
        if (witness.short_level < 0 || witness.long_id != id) {
            witness = {id, code};
            continue;
        }
        if (witness.short_level == code) {
            continue;
        }
        const int a = root(witness.short_level);
        const int b = root(code);
        if (a != b) {
            parent[b] = a;
            if (--components == 1) {
                return row + 1;
            }
        }
    }
    return 0;
}

inline int connected_dense_prefix_rows(const int* long_ids, const int* short_ids,
                                       int rows, int short_min, int short_levels) noexcept {
    return connected_prefix_rows(long_ids, rows, short_levels, [&](int row) noexcept {
        const std::int64_t level = static_cast<std::int64_t>(short_ids[row]) - short_min;
        return level >= 0 && level < short_levels ? static_cast<int>(level) : -1;
    });
}

// The caller authenticates the number of distinct short IDs on these rows.
// A positive result needs enough witnessed unions to connect all of them.
// No ordering, dense ID span or observed degree is assumed.
inline int connected_observed_prefix_rows(const int* long_ids, const int* short_ids,
                                          int rows, int short_levels) noexcept {
    struct Label {
        int id = 0;
        int code = -1;
    };
    std::array<Label, 2 * kComponentPrefixShortLimit> labels;
    int seen = 0;
    return connected_prefix_rows(long_ids, rows, short_levels, [&](int row) noexcept {
        const int id = short_ids[row];
        const auto bits = static_cast<std::uint32_t>(id);
        std::size_t slot = (bits ^ (bits >> 16)) & (labels.size() - 1);
        while (labels[slot].code >= 0 && labels[slot].id != id) {
            slot = (slot + 1U) & (labels.size() - 1);
        }
        if (labels[slot].code < 0) {
            if (seen == short_levels) {
                return -1;
            }
            labels[slot] = {id, seen++};
        }
        return labels[slot].code;
    });
}

// The component counter's own line under XHDFE_PROFILE_CPU (the marking test
// of phase 1): which path proved the count or formed the unions and the modes
// of the two lookups. It may be written from inside a parallel region.
inline void components_line(const char* path, const char* base_mode, const char* other_mode,
                            long long rows, long long cells,
                            const std::chrono::steady_clock::time_point& start,
                            int proof_rows = 0) {
    if (!profile_enabled()) {
        return;
    }
    const std::chrono::duration<double, std::milli> elapsed =
        std::chrono::steady_clock::now() - start;
    std::ostringstream line;
    line << "cpu_profile label=sparse_rank site=components path=" << path
         << " base=" << base_mode << " other=" << other_mode << " n=" << rows
         << " cells=" << cells;
    if (proof_rows > 0) {
        line << " proof_rows=" << proof_rows;
    }
    line << " ms=" << elapsed.count() << '\n';
    std::cerr << line.str();
}

// The components' team pass (package A, item A3) counts all its pairs in one
// pass over the rows, so they share one time: under XHDFE_PROFILE_CPU, one line
// per pair without a time (the positive control, path=team) and one line for
// the pass with it, the time from the start of its region to its counts. When
// the components_pass line is there, the pass counted (its counts were
// published): it is written last, when nothing but the publication is left.
// The converse holds only for a stream that took the write: per-pair lines
// without it belong to a pass that fell back to today's loop, or to a pass that
// counted while the line could not be written (an error on stderr is not
// reported), so a missing or truncated line is not read as a fallback.
inline void components_team_line(const char* base_mode, const char* other_mode, long long rows,
                                 long long cells) {
    if (!profile_enabled()) {
        return;
    }
    std::ostringstream line;
    line << "cpu_profile label=sparse_rank site=components path=team base=" << base_mode
         << " other=" << other_mode << " n=" << rows << " cells=" << cells << '\n';
    std::cerr << line.str();
}

inline void components_pass_line(int pairs, long long rows,
                                 const std::chrono::steady_clock::time_point& start,
                                 const std::chrono::steady_clock::time_point& end) {
    if (!profile_enabled()) {
        return;
    }
    const std::chrono::duration<double, std::milli> elapsed = end - start;
    std::ostringstream line;
    line << "cpu_profile label=sparse_rank site=components_pass path=team pairs=" << pairs
         << " n=" << rows << " ms=" << elapsed.count() << '\n';
    std::cerr << line.str();
}

// The blocks of a pass over n rows in blocks of block_rows rows (the team pass
// of the components; package A, correction M1): how many, and the rows
// [*begin, *end) of block `block`. In 64 bits, so that every n up to INT_MAX
// gives blocks that cover [0, n) exactly once, in order, none of them empty.
inline int row_block_count(int n, int block_rows) noexcept {
    if (n <= 0 || block_rows <= 0) {
        return 0;
    }
    return static_cast<int>((static_cast<long long>(n) + block_rows - 1) / block_rows);
}

inline void row_block_range(int block, int n, int block_rows, int* begin, int* end) noexcept {
    const long long first = static_cast<long long>(block) * block_rows;
    *begin = static_cast<int>(first);
    *end = static_cast<int>(std::min<long long>(n, first + block_rows));
}

// The arithmetic of the degrees-of-freedom caller (package E, E3, 23nov2026),
// widened before the operation. The pairs of `dims` effects: dims (dims - 1) / 2,
// whose product overflows int from 46 342 effects on although the count still
// fits (1 073 767 311 pairs there).
inline std::size_t effect_pair_count(int dims) noexcept {
    if (dims < 2) {
        return 0;
    }
    return static_cast<std::size_t>(dims) * static_cast<std::size_t>(dims - 1) / 2U;
}

// The sum of the levels (or of the coefficients) of the absorbed effects, in 64
// bits: each term fits an int, their sum need not (INT_MAX + 1 with two terms).
inline std::int64_t level_sum(const std::vector<int>& values) noexcept {
    std::int64_t total = 0;
    for (const int v : values) {
        total += v;
    }
    return total;
}

// Round 11 (24nov2026), the rest of E3. The nodes of the union-find of a pair of
// effects, the levels of both: in 64 bits, so that a sum above INT_MAX is seen
// (count_bipartite_components then refuses the pair instead of sizing a
// union-find with an overflowed count).
inline std::int64_t pair_node_count(int base_levels, int other_levels) noexcept {
    return static_cast<std::int64_t>(base_levels) + static_cast<std::int64_t>(other_levels);
}

// The component graph stores node IDs and parents as int.
inline int checked_component_node_count(std::int64_t nodes) {
    if (nodes < 0 || nodes > std::numeric_limits<int>::max()) {
        throw std::length_error("xhdfe: absorbed effects exceed the int range of the mobility graph");
    }
    return static_cast<int>(nodes);
}

// Whether a count of pairs can be an int index (the team pass counts the pairs
// with int indices; above INT_MAX it declines instead of narrowing the count).
inline bool pair_count_fits_int(std::size_t pairs) noexcept {
    return pairs <= static_cast<std::size_t>(std::numeric_limits<int>::max());
}

// The nested degrees of freedom (levels or coefficients of the effects nested
// in the clusters): the sum of term(d) over the dimensions whose flag is set,
// in 64 bits; each term fits an int, the sum need not (four nested effects of
// 2^29 levels give 2^31).
template <class Term>
inline std::int64_t flagged_sum(const std::vector<std::uint8_t>& flags, Term term) {
    std::int64_t total = 0;
    for (std::size_t d = 0; d < flags.size(); ++d) {
        if (flags[d] != 0) {
            total += static_cast<std::int64_t>(term(d));
        }
    }
    return total;
}

}  // namespace sparse_rank
}  // namespace detail
}  // namespace hdfe

#endif  // XHDFE_SPARSE_RANK_HPP
