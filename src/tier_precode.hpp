#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <utility>
#include <vector>

namespace hdfe::detail {

constexpr int kPrecodeEffects = 3;
constexpr std::int64_t kPrecodeBudget = 256LL << 20;
constexpr std::int64_t kPrecodeScratchBudget = 64LL << 20;
constexpr int kPrecodeSmallSlots = 131072;

struct TierPrecode {
    std::array<std::vector<int>, kPrecodeEffects> codes, counts;
    std::array<const int*, kPrecodeEffects> raw{};
    std::array<int, kPrecodeEffects> min_id{}, max_id{}, levels{};
    const void* owner = nullptr;
    int rows = 0, team = 0, blocks = 0, split = 0, shifted = 0;
    std::int64_t scratch_bytes = 0, code_bytes = 0;
    bool ready = false, audit = false, singleton_used = false;

    template <class Effects>
    bool matches(const Effects& fes, int n) const noexcept {
        if (!ready || n != rows || fes.size() != kPrecodeEffects) return false;
        for (int d = 0; d < kPrecodeEffects; ++d)
            if (fes[d].data() != raw[d] || fes[d].size() != n || codes[d].size() != static_cast<std::size_t>(n)) return false;
        return true;
    }

    void release_counts() noexcept {
        for (auto& v : counts) std::vector<int>().swap(v);
    }
    void discard() noexcept {
        ready = false;
        release_counts();
        for (auto& v : codes) std::vector<int>().swap(v);
    }
};

// The raw FE buffers keep their original values. Only disjoint code slots
// and private histograms are written here; the sorted dimension shares one
// atomic addition per run because global monotonicity is not yet established.
class PrecodeCollector {
public:
    PrecodeCollector(TierPrecode& out, int n, int blocks, int block_rows, int team,
                     const std::array<const int*, kPrecodeEffects>& raw,
                     const std::array<int, kPrecodeEffects>& first, int last_worker)
        : out_(out), n_(n), blocks_(blocks), block_rows_(block_rows), team_(team), raw_(raw) {
        const std::int64_t worker_range = static_cast<std::int64_t>(last_worker) - first[0] + 1;
        const std::int64_t code_bytes = static_cast<std::int64_t>(kPrecodeEffects) * n * sizeof(int);
        if (n <= 1 || team <= 1 || block_rows <= 0 || blocks < team ||
            blocks != (static_cast<std::int64_t>(n) + block_rows - 1) / block_rows ||
            first[0] < 0 || first[1] < 0 || first[2] < 0 || worker_range <= 0 ||
            worker_range > std::min<std::int64_t>(2LL * n, 50000000LL)) return;
        const std::int64_t fixed = worker_range * sizeof(int) + static_cast<std::int64_t>(blocks) * sizeof(Boundary);
        const std::int64_t hist_budget = std::min(kPrecodeScratchBudget, kPrecodeBudget - code_bytes) - fixed;
        if (hist_budget <= 0) return;
        // Include one merged histogram for each smaller effect at finalisation.
        slots_ = static_cast<int>(std::min<std::int64_t>({n, kPrecodeSmallSlots,
            hist_budget / (2LL * (team + 1LL) * static_cast<std::int64_t>(sizeof(int)))}));
        if (slots_ <= 0) return;
        base_[0] = first[0];
        width_[0] = static_cast<int>(worker_range);
        for (int d = 1; d < kPrecodeEffects; ++d) {
            const int anchor = first[d];
            // Write relative to one for any verified interval beginning there;
            // a farther interval can use a bounded window around its first ID.
            base_[d] = anchor > 0 && anchor <= slots_ ? 1 : std::max(0, anchor - slots_ / 2);
            width_[d] = static_cast<int>(std::min<std::int64_t>(slots_, static_cast<std::int64_t>(std::numeric_limits<int>::max()) - base_[d] + 1));
        }
        std::array<char, 6> failed{};
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(std::min(team, 6))
#endif
        for (int task = 0; task < 6; ++task) {
            try {
                if (task < kPrecodeEffects) out_.codes[task].resize(n);
                else if (task == 3) out_.counts[0].assign(width_[0], 0);
                else hist_[task - 4].assign(static_cast<std::size_t>(team) * width_[task - 3], 0);
            } catch (...) {
                failed[task] = 1;
            }
        }
        if (std::find(failed.begin(), failed.end(), 1) != failed.end()) throw std::bad_alloc();
        boundaries_.resize(blocks);
        out_.code_bytes = code_bytes;
        out_.scratch_bytes = fixed + 2LL * (team + 1LL) * slots_ * sizeof(int);
        prepared_ = true;
    }

    bool prepared() const noexcept { return prepared_; }

    void add_block(int block, int lo, int hi, int thread, bool exact) noexcept {
        if (!prepared_ || failed_.load(std::memory_order_relaxed)) return;
        if (!exact || block < 0 || block >= blocks_ || thread < 0 || thread >= team_ ||
            lo != static_cast<std::int64_t>(block) * block_rows_ ||
            hi != std::min<std::int64_t>(n_, static_cast<std::int64_t>(lo) + block_rows_) || lo >= hi) {
            fail(); return;
        }
        int previous = raw_[0][lo], begin = lo;
        if (!in_range(0, previous)) { fail(); return; }
        for (int i = lo; i < hi; ++i) {
            const int id = raw_[0][i];
            if (id < previous || !in_range(0, id)) { fail(); return; }
            if (id != previous) {
                add_worker(previous - base_[0], i - begin);
                previous = id;
                begin = i;
            }
            out_.codes[0][i] = id - base_[0];
        }
        add_worker(previous - base_[0], hi - begin);
        for (int d = 1; d < kPrecodeEffects; ++d) {
            int* count = hist_[d - 1].data() + static_cast<std::size_t>(thread) * width_[d];
            for (int i = lo; i < hi; ++i) {
                const int id = raw_[d][i];
                if (!in_range(d, id)) { fail(); return; }
                const int code = id - base_[d];
                ++count[code];
                out_.codes[d][i] = code;
            }
        }
        boundaries_[block] = Boundary{raw_[0][lo], previous, true};
    }

    // Called after the read's barrier. Bounds and complete dense support
    // prove the code ordinal, and every count must be at least two before
    // the singleton wave scan may be skipped. Otherwise the entire plan dies.
    const char* finish(int observed_team, bool complete) {
        if (!prepared_) return "budget_or_bounds";
        if (!complete || failed_.load(std::memory_order_relaxed) || observed_team != team_) return "incomplete_or_bounds";
        for (int b = 0; b < blocks_; ++b) {
            if (!boundaries_[b].complete) return "incomplete_block";
            if (b && boundaries_[b].first < boundaries_[b - 1].last) return "worker_descent";
            out_.split += b && boundaries_[b].first == boundaries_[b - 1].last;
        }
        if (boundaries_.front().first != base_[0] ||
            boundaries_.back().last != base_[0] + (width_[0] - 1)) return "worker_bounds";
        std::array<int, kPrecodeEffects> shifts{};
        for (int d = 0; d < kPrecodeEffects; ++d) {
            auto& count = out_.counts[d];
            if (d) {
                count.assign(width_[d], 0);
                for (int t = 0; t < team_; ++t) {
                    const int* from = hist_[d - 1].data() + static_cast<std::size_t>(t) * width_[d];
                    for (int g = 0; g < width_[d]; ++g) count[g] += from[g];
                }
            }
            const auto first = std::find_if(count.begin(), count.end(), [](int k) { return k > 0; });
            const auto last = std::find_if(count.rbegin(), count.rend(), [](int k) { return k > 0; }).base();
            if (first == count.end()) return "empty";
            std::int64_t total = 0;
            for (auto i = first; i != last; ++i) {
                if (*i == 0) return "gap";
                if (*i == 1) return "singleton";
                total += *i;
            }
            if (total != n_) return "count_total";
            const int shift = static_cast<int>(first - count.begin());
            if (!d && (shift || last != count.end())) return "worker_bounds";
            const int levels = static_cast<int>(last - first);
            out_.min_id[d] = base_[d] + shift;
            out_.max_id[d] = out_.min_id[d] + (levels - 1);
            out_.levels[d] = levels;
            count.erase(last, count.end());
            count.erase(count.begin(), count.begin() + shift);
            shifts[d] = shift;
            out_.shifted += shift != 0;
        }
        if (out_.shifted) {
            // The common case needs no second code pass. For a different
            // verified origin shift the codes already written, not the FE IDs.
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(team_)
#endif
            for (int i = 0; i < n_; ++i)
                for (int d = 1; d < kPrecodeEffects; ++d)
                    if (shifts[d]) out_.codes[d][i] -= shifts[d];
        }
        out_.raw = raw_;
        out_.rows = n_;
        out_.team = team_;
        out_.blocks = blocks_;
        out_.ready = true;
        return "none";
    }

private:
    struct Boundary { int first = 0, last = 0; bool complete = false; };
    bool in_range(int d, int id) const noexcept {
        return id >= base_[d] && static_cast<std::int64_t>(id) - base_[d] < width_[d];
    }
    void fail() noexcept { failed_.store(true, std::memory_order_relaxed); }
    void add_worker(int code, int count) noexcept {
#ifdef _OPENMP
#pragma omp atomic update
#endif
        out_.counts[0][code] += count;
    }
    TierPrecode& out_;
    int n_, blocks_, block_rows_, team_, slots_ = 0;
    std::array<const int*, kPrecodeEffects> raw_;
    std::array<int, kPrecodeEffects> base_{}, width_{};
    std::array<std::vector<int>, 2> hist_;
    std::vector<Boundary> boundaries_;
    std::atomic<bool> failed_{false};
    bool prepared_ = false;
};

// The input is attached for exactly the plugin's call to fit(), then claimed
// once. A distinct scope makes it visible only to the initial tier attempt.
inline thread_local TierPrecode* precode_input = nullptr;
inline thread_local TierPrecode* precode_tier = nullptr;

class ScopedPrecode {
public:
    ScopedPrecode(TierPrecode*& slot, TierPrecode* value) noexcept
        : slot_(slot), previous_(std::exchange(slot, value)) {}
    ~ScopedPrecode() { slot_ = previous_; }
    ScopedPrecode(const ScopedPrecode&) = delete;
    ScopedPrecode& operator=(const ScopedPrecode&) = delete;
private:
    TierPrecode*& slot_;
    TierPrecode* previous_;
};

}  // namespace hdfe::detail
