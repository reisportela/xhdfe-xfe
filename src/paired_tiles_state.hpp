// Included inside reduced_pcg::internal, after Buffer and before Work.
#ifndef HDFE_LOCAL_PAIRED_TILES_STATE_HPP
#define HDFE_LOCAL_PAIRED_TILES_STATE_HPP

struct PairedTilesState {
    Buffer<double> vbar, corr, x;
    std::size_t extra_bytes = 0;
    unsigned controls = 0;
    int copy_workers = 0;
    bool ready = false;

    // Reserve all replacements before moving ownership. A refused reservation
    // leaves the original group and the work buffers wholly intact.
    const char* take(Buffer<double>& current_vbar, Buffer<double>& current_corr,
                     const double* current_x, std::size_t x_words, std::size_t room,
                     std::size_t gram_bytes, unsigned fp, const Team& team, bool observe) {
        const std::size_t count = current_vbar.size(), limit = std::numeric_limits<std::size_t>::max() / sizeof(double);
        if (ready || !count || !x_words || current_corr.size() != count || !current_x || x_words > limit ||
            count > (limit - x_words) / 2U) return "shape";
        const std::size_t bytes = (2U * count + x_words) * sizeof(double);
        if (gram_bytes > room || bytes > room - gram_bytes) return "memory";
        try {
            Buffer<double> next_vbar, next_corr, saved_x;
            next_vbar.allocate(count);
            next_corr.allocate(count);
            saved_x.allocate(x_words);
            const int parts = static_cast<int>(std::min<std::size_t>(48, x_words));
            int slots[48];
            team.run(parts, [&](int b) {
                const auto begin = static_cast<std::size_t>(part_begin(static_cast<long long>(x_words), b, parts));
                const auto end = static_cast<std::size_t>(part_begin(static_cast<long long>(x_words), b + 1, parts));
                std::memcpy(saved_x.data() + begin, current_x + begin, (end - begin) * sizeof(double));
                if (observe) slots[b] = thread_slot();
            });
            if (observe) {
                std::sort(slots, slots + parts);
                copy_workers = static_cast<int>(std::unique(slots, slots + parts) - slots);
            }
            vbar = std::move(current_vbar);
            corr = std::move(current_corr);
            x = std::move(saved_x);
            current_vbar = std::move(next_vbar);
            current_corr = std::move(next_corr);
        } catch (const std::bad_alloc&) {
            return "alloc";
        }
        extra_bytes = bytes;
        controls = fp;
        ready = true;
        return nullptr;
    }

    void clear() noexcept {
        vbar.release();
        corr.release();
        x.release();
        extra_bytes = 0;
        controls = 0;
        copy_workers = 0;
        ready = false;
    }
};

#endif
