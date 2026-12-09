#include "stplugin.h"

#include <atomic>
#include <cstdint>
#include <cstring>
#include <thread>

namespace {

constexpr int rows = 524309;
constexpr int columns = 4;
constexpr int fault_row = 16384 + 19;
constexpr std::uint64_t missing_bits = 0x7fe0000000000000ULL;
constexpr std::uint64_t extended_bits = 0x7fe01a0000000000ULL;
constexpr std::uint64_t nan_bits = 0x7ff8000000000001ULL;
constexpr std::uint64_t inf_bits = 0x7ff0000000000000ULL;
int stopped = 0;
int fault = 0;
int polls = 0;
std::thread::id owner;
std::atomic<bool> bad_thread{false};
std::atomic<int> fault_reads{0};
ST_plugin spi{};

void owner_only() {
    if (std::this_thread::get_id() != owner) bad_thread.store(true);
}

int read_value(int column, int row, double* value) {
    if (row == fault_row && column == 2) {
        if (fault == 1 && std::this_thread::get_id() != owner) return 609;
        if (fault == 2) return 609;
        if (fault == 3) return 1;
        // 5: a break code from a worker's read only.
        if (fault == 5 && std::this_thread::get_id() != owner) return 1;
        // 10 (Astra round 04): the SPI's own 459 from a worker's read only: a read code, not a difference.
        if (fault == 10 && std::this_thread::get_id() != owner) return 459;
        // 11: 459 from a worker's read and 609 from the owner's: the serial code, 609.
        if (fault == 11) return std::this_thread::get_id() != owner ? 459 : 609;
    }
    // 6: only the second read of an ordinary cell of the first block (rows 1, 2 and 5 at or above missing, so a
    // comparison that read that block again to classify them would read it twice) fails.
    if (fault == 6 && row == 10 && column == 2 && fault_reads.fetch_add(1) == 1) return 609;
    // 7: a break arrives while the third block is read (Stata sets the flag; here the read sets it).
    if (fault == 7 && row == 2 * 16384 + 5 && column == 1) stopped = 1;
    // 12 (Astra round 06): the owner's own read of an early cell returns 1 once, with the break flag clear.
    if (fault == 12 && row == 7 && column == 2 && std::this_thread::get_id() == owner && fault_reads.fetch_add(1) == 0)
        return 1;
    // 8 (Astra round 03): a break arrives while block 30 of 33 is read, the first block of the last wave of a
    // team of three: the serial comparison observes it at block 31, the team after its last wave.
    if (fault == 8 && row == 30 * 16384 + 5 && column == 1) stopped = 1;
    // 9: a break arrives while the last cell is read (the SPI's indices start at 1): the serial comparison has begun
    // its last block and finishes; the team observes it after its last wave.
    if (fault == 9 && row == rows && column == columns) stopped = 1;
    switch (row) {
        case 1: std::memcpy(value, &missing_bits, sizeof(double)); break;
        case 2: std::memcpy(value, &extended_bits, sizeof(double)); break;
        case 3: *value = -0.0; break;
        case 4: std::memcpy(value, &nan_bits, sizeof(double)); break;
        case 5: std::memcpy(value, &inf_bits, sizeof(double)); break;
        default: *value = 0.5 * (column * rows + row);
    }
    return 0;
}

ST_boolean is_missing(double value) {
    owner_only();
    std::uint64_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits == missing_bits || bits == extended_bits;
}

int poll() {
    owner_only();
    return ++polls == 2 && fault == 4;
}

}  // namespace

extern "C" void install_spi(ST_retcode (*init)(ST_plugin*)) {
    owner = std::this_thread::get_id();
    spi.nobs = [] { owner_only(); return rows; };
    spi.nobs1 = [] { owner_only(); return 1; };
    spi.nobs2 = [] { owner_only(); return rows; };
    spi.nvars = [] { owner_only(); return columns; };
    spi.isstr = [](ST_int) -> ST_boolean { owner_only(); return bFalse; };
    spi.safevdata = read_value;
    spi.ismissing = is_missing;
    spi.missval = 0x1p1023;
    spi.stopflag = &stopped;
    spi.pollstd = poll;
    init(&spi);
}

extern "C" void inject_fault(int fault_case) {
    fault = fault_case;
    polls = 0;
    stopped = 0;
    fault_reads.store(0);
    bad_thread.store(false);
}

extern "C" int called_from_worker() { return bad_thread.load(); }
