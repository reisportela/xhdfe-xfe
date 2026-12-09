#define Py_LIMITED_API 0x030b0000
#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include "stplugin.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <new>
#include <string>
#include <memory>
#include <thread>
#include <vector>
#include <sys/random.h>

#if defined(_OPENMP) && defined(__linux__) && defined(__x86_64__)
#include <omp.h>
#include <sched.h>
#define XHDFE_RGPU_PARALLEL_CAPTURE 1
#endif

extern "C" {
ST_plugin* _stata_ = nullptr;
}

STDLL __attribute__((visibility("default"))) pginit(ST_plugin* api) {
    _stata_ = api;
    return SD_PLUGINVER;
}

namespace {

constexpr int kAbi = 2;
constexpr uint64_t kMissing = UINT64_C(0x7ff8000000000000);
static_assert(sizeof(double) == sizeof(uint64_t) && std::numeric_limits<double>::is_iec559);

enum class Operation { compare, write, capture };
enum class Phase { idle, armed, running, completed };

// Only the synchronous call which owns this buffer lease can use it. The
// Stata entry point never sees a Python object or a user-supplied address.
struct Job {
    Operation operation;
    int rows = 0;
    std::vector<std::string> names;
    std::vector<const unsigned char*> columns;
    const unsigned char* mask = nullptr;
    unsigned char* destination = nullptr;
    std::array<int, 16> guard{};
    std::string token;
    std::thread::id owner = std::this_thread::get_id();
    Phase phase = Phase::idle;
    int result = 498;
    unsigned long long transferred = 0;
    int requested_readers = 1;
    int readers = 0;
    bool serial_retry = false;

    explicit Job(Operation operation_) : operation(operation_) {}
};

std::mutex job_lock;
Job* active_job = nullptr;

struct ActiveJob {
    Job& job;
    bool acquired = false;

    explicit ActiveJob(Job& job_) : job(job_) {
        const std::lock_guard<std::mutex> held(job_lock);
        if (active_job == nullptr) {
            active_job = &job;
            job.phase = Phase::armed;
            acquired = true;
        }
    }

    ~ActiveJob() {
        if (acquired) {
            const std::lock_guard<std::mutex> held(job_lock);
            active_job = nullptr;
        }
    }

    ActiveJob(const ActiveJob&) = delete;
    ActiveJob& operator=(const ActiveJob&) = delete;
};

struct Buffer {
    Py_buffer view{};

    ~Buffer() {
        if (view.obj != nullptr) PyBuffer_Release(&view);
    }
};

struct Object {
    PyObject* value;

    ~Object() { Py_XDECREF(value); }
};

PyObject* failure(PyObject* cls, const char* why) {
    PyErr_SetString(cls, why);
    return nullptr;
}

bool read_name(PyObject* object, std::string& name) {
    Py_ssize_t length = 0;
    const char* text = PyUnicode_AsUTF8AndSize(object, &length);
    if (text == nullptr) return false;
    if (length < 1 || length > 128) return false;
    for (Py_ssize_t i = 0; i < length; ++i) {
        const auto c = static_cast<unsigned char>(text[i]);
        if (c == '_' || c >= 128 || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
            (i > 0 && c >= '0' && c <= '9')) continue;
        return false;
    }
    name.assign(text, static_cast<std::size_t>(length));
    return true;
}

bool valid_grid(const Py_buffer& view, int dimensions, Py_ssize_t itemsize, const char* format) {
    if (view.ndim != dimensions || view.buf == nullptr || view.shape == nullptr ||
        view.format == nullptr || std::strcmp(format, view.format) != 0 || view.itemsize != itemsize) return false;
    Py_ssize_t size = itemsize;
    for (int d = 0; d < dimensions; ++d) {
        if (view.shape[d] < 1 || view.shape[d] >= std::numeric_limits<int>::max() ||
            size > PY_SSIZE_T_MAX / view.shape[d]) return false;
        size *= view.shape[d];
    }
    return size == view.len;
}

bool fill_challenge(std::string& token) {
    std::array<unsigned char, 16> entropy{};
    std::size_t filled = 0;
    while (filled < entropy.size()) {
        const auto count = getrandom(entropy.data() + filled, entropy.size() - filled, 0);
        if (count < 0 && errno == EINTR) continue;
        if (count <= 0) return false;
        filled += static_cast<std::size_t>(count);
    }
    constexpr char hex[] = "0123456789abcdef";
    token.reserve(entropy.size() * 2);
    for (const auto octet : entropy) {
        token.push_back(hex[octet >> 4]);
        token.push_back(hex[octet & 15]);
    }
    return true;
}

const char* operation_name(Operation operation) {
    switch (operation) {
        case Operation::compare: return "compare";
        case Operation::write: return "write";
        case Operation::capture: return "capture";
    }
    return "";
}

PyObject* dispatch(Job& job, PyObject* program, bool report_readers = false) {
    std::string program_name;
    if (!read_name(program, program_name)) {
        if (PyErr_Occurred()) return nullptr;
        return failure(PyExc_ValueError, "Invalid binding plugin handle.");
    }
    if (!fill_challenge(job.token)) return failure(PyExc_RuntimeError, "Could not issue a binding challenge.");
    const Object sfi{PyImport_ImportModule("sfi")};
    if (sfi.value == nullptr) return nullptr;
    const Object toolkit{PyObject_GetAttrString(sfi.value, "SFIToolkit")};
    if (toolkit.value == nullptr) return nullptr;
    const Object execute{PyObject_GetAttrString(toolkit.value, "stata")};
    if (execute.value == nullptr) return nullptr;

    std::string command = "capture quietly plugin call " + program_name;
    for (const auto& name : job.names) command += ' ' + name;
    command += ", ";
    command += operation_name(job.operation);
    command += ' ' + job.token;
    for (const auto& name : job.names) command += ' ' + name;
    const Object text{PyUnicode_FromStringAndSize(command.data(), static_cast<Py_ssize_t>(command.size()))};
    if (text.value == nullptr) return nullptr;

    const ActiveJob lease(job);
    if (!lease.acquired) return failure(PyExc_RuntimeError, "A resident sample binding is already active.");
    const Object status{PyObject_CallFunctionObjArgs(execute.value, text.value, nullptr)};
    if (status.value == nullptr) return nullptr;
    if (job.phase != Phase::completed) {
        return failure(PyExc_RuntimeError, "The Stata binding plugin did not complete the authenticated operation.");
    }
    if (report_readers) {
        return Py_BuildValue("(iKii)", job.result, job.transferred,
                             job.readers, static_cast<int>(job.serial_retry));
    }
    return Py_BuildValue("(iK)", job.result, job.transferred);
}

PyObject* compare_job(PyObject* array, PyObject* indices, PyObject* names, PyObject* program,
                      int requested_readers, bool report_readers) try {
    Buffer buffer;
    if (PyObject_GetBuffer(array, &buffer.view, PyBUF_FORMAT | PyBUF_C_CONTIGUOUS) != 0) return nullptr;
    if (!valid_grid(buffer.view, 2, sizeof(double), "d") || !PyTuple_Check(indices) || !PyTuple_Check(names)) {
        return failure(PyExc_ValueError, "Binding requires a C-contiguous FP64 array and ordered tuples.");
    }
    const auto count = PyTuple_Size(indices);
    if (count < 1 || count > buffer.view.shape[0] || count != PyTuple_Size(names)) {
        return failure(PyExc_ValueError, "The binding variable and buffer-column counts differ.");
    }
    Job job(Operation::compare);
    job.rows = static_cast<int>(buffer.view.shape[1]);
    job.requested_readers = requested_readers;
    job.names.resize(static_cast<std::size_t>(count));
    job.columns.reserve(static_cast<std::size_t>(count));
    const auto* bytes = static_cast<const unsigned char*>(buffer.view.buf);
    for (Py_ssize_t i = 0; i < count; ++i) {
        const auto index = PyLong_AsSsize_t(PyTuple_GetItem(indices, i));
        if (PyErr_Occurred()) return nullptr;
        if (index < 0 || index >= buffer.view.shape[0]) {
            return failure(PyExc_ValueError, "A binding column index is outside its owner buffer.");
        }
        if (!read_name(PyTuple_GetItem(names, i), job.names[static_cast<std::size_t>(i)])) {
            if (PyErr_Occurred()) return nullptr;
            return failure(PyExc_ValueError, "Invalid binding variable name.");
        }
        job.columns.push_back(bytes + index * job.rows * sizeof(double));
    }
    return dispatch(job, program, report_readers);
} catch (const std::bad_alloc&) {
    return PyErr_NoMemory();
} catch (...) {
    return failure(PyExc_RuntimeError, "Could not prepare the native comparison.");
}

PyObject* compare(PyObject*, PyObject* arguments) {
    PyObject *array, *indices, *names, *program;
    if (!PyArg_ParseTuple(arguments, "OOOO", &array, &indices, &names, &program)) return nullptr;
    return compare_job(array, indices, names, program, 1, false);
}

#if defined(XHDFE_RGPU_PARALLEL_CAPTURE)
PyObject* compare_parallel(PyObject*, PyObject* arguments) {
    PyObject *array, *indices, *names, *program;
    int readers;
    if (!PyArg_ParseTuple(arguments, "OOOOi", &array, &indices, &names, &program, &readers)) return nullptr;
    if (readers < 1) return failure(PyExc_ValueError, "Comparison needs a positive reader count.");
    return compare_job(array, indices, names, program, readers, true);
}
#endif

PyObject* write(PyObject*, PyObject* arguments) try {
    PyObject *array, *name, *program, *guards;
    if (!PyArg_ParseTuple(arguments, "OOOO", &array, &name, &program, &guards)) return nullptr;
    Buffer buffer;
    if (PyObject_GetBuffer(array, &buffer.view, PyBUF_FORMAT | PyBUF_C_CONTIGUOUS) != 0) return nullptr;
    if (!valid_grid(buffer.view, 1, 1, "?")) {
        return failure(PyExc_ValueError, "The sample marker must be a contiguous Boolean vector.");
    }
    Job job(Operation::write);
    job.rows = static_cast<int>(buffer.view.shape[0]);
    job.mask = static_cast<const unsigned char*>(buffer.view.buf);
    job.names.resize(1);
    if (!read_name(name, job.names[0])) {
        if (PyErr_Occurred()) return nullptr;
        return failure(PyExc_ValueError, "Invalid sample-marker name.");
    }
    const int guard_size = std::min(job.rows, static_cast<int>(job.guard.size()));
    if (job.names[0].compare(0, 2, "__") != 0 || !PyTuple_Check(guards) || PyTuple_Size(guards) != guard_size) {
        return failure(PyExc_ValueError, "The binding requires a guarded Stata temporary marker.");
    }
    for (int i = 0; i < guard_size; ++i) {
        const long code = PyLong_AsLong(PyTuple_GetItem(guards, i));
        if (PyErr_Occurred()) return nullptr;
        if (code < -127 || code > 0) return failure(PyExc_ValueError, "Invalid sample-marker guard.");
        job.guard[i] = static_cast<int>(code);
    }
    return dispatch(job, program);
} catch (const std::bad_alloc&) {
    return PyErr_NoMemory();
} catch (...) {
    return failure(PyExc_RuntimeError, "Could not prepare the native sample marker.");
}

PyObject* capture_job(PyObject* array, PyObject* names, PyObject* program,
                      int requested_readers, bool report_readers) try {
    Buffer buffer;
    if (PyObject_GetBuffer(array, &buffer.view, PyBUF_FORMAT | PyBUF_C_CONTIGUOUS | PyBUF_WRITABLE) != 0) {
        return nullptr;
    }
    if (!valid_grid(buffer.view, 2, sizeof(double), "d") || !PyTuple_Check(names)) {
        return failure(PyExc_ValueError, "Capture requires a writable C-contiguous FP64 array and ordered names.");
    }
    const auto count = PyTuple_Size(names);
    if (count != buffer.view.shape[0] || count > std::numeric_limits<int>::max() - 2) {
        return failure(PyExc_ValueError, "The capture variable and buffer-column counts differ.");
    }
    Job job(Operation::capture);
    job.rows = static_cast<int>(buffer.view.shape[1]);
    job.destination = static_cast<unsigned char*>(buffer.view.buf);
    job.requested_readers = requested_readers;
    job.names.resize(static_cast<std::size_t>(count));
    for (Py_ssize_t i = 0; i < count; ++i) {
        if (!read_name(PyTuple_GetItem(names, i), job.names[static_cast<std::size_t>(i)])) {
            if (PyErr_Occurred()) return nullptr;
            return failure(PyExc_ValueError, "Invalid capture variable name.");
        }
    }
    return dispatch(job, program, report_readers);
} catch (const std::bad_alloc&) {
    return PyErr_NoMemory();
} catch (...) {
    return failure(PyExc_RuntimeError, "Could not prepare the native frame capture.");
}

PyObject* capture(PyObject*, PyObject* arguments) {
    PyObject *array, *names, *program;
    if (!PyArg_ParseTuple(arguments, "OOO", &array, &names, &program)) return nullptr;
    return capture_job(array, names, program, 1, false);
}

#if defined(XHDFE_RGPU_PARALLEL_CAPTURE)
PyObject* capture_parallel(PyObject*, PyObject* arguments) {
    PyObject *array, *names, *program;
    int readers;
    if (!PyArg_ParseTuple(arguments, "OOOi", &array, &names, &program, &readers)) return nullptr;
    if (readers < 1) return failure(PyExc_ValueError, "Capture needs a positive reader count.");
    return capture_job(array, names, program, readers, true);
}
#endif

uint64_t captured_bits(ST_double value, ST_double missing) {
    if (value >= missing && SF_is_missing(value)) return kMissing;
    uint64_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

int compare_rows(Job& job) {
    job.readers = 1;
    const auto count = static_cast<int>(job.columns.size());
    const ST_double missing = SV_missval;
    for (int row = 0; row < job.rows; ++row) {
        if ((row & 0x3fff) == 0 && SW_stopflag) return 1;
        for (int column = 0; column < count; ++column) {
            ST_double value = 0;
            const auto rc = SF_vdata(column + 1, row + 1, &value);
            if (rc) return rc;
            uint64_t reference;
            std::memcpy(&reference, job.columns[column] + row * sizeof(double), sizeof(reference));
            if (captured_bits(value, missing) != reference) return 459;
        }
    }
    job.transferred = static_cast<unsigned long long>(job.rows) * job.columns.size() * sizeof(double);
    return 0;
}

int write_rows(Job& job) {
    const int guard_size = std::min(job.rows, static_cast<int>(job.guard.size()));
    for (int row = 0; row < guard_size; ++row) {
        ST_double value = 0;
        const auto rc = SF_vdata(1, row + 1, &value);
        if (rc) return rc;
        if (value != static_cast<ST_double>(job.guard[row])) return 498;
    }
    if (std::any_of(job.mask, job.mask + job.rows, [](unsigned char selected) { return selected > 1; })) return 498;
    for (int row = 0; row < job.rows; ++row) {
        if ((row & 0x3fff) == 0 && SW_stopflag) return 1;
        const auto rc = SF_vstore(1, row + 1, static_cast<ST_double>(job.mask[row]));
        if (rc) return rc;
    }
    job.transferred = static_cast<unsigned long long>(job.rows);
    return 0;
}

bool capture_interrupted() {
    return SW_stopflag || SF_poll();
}

int capture_rows(Job& job) {
    const auto count = static_cast<int>(job.names.size());
    const auto stride = static_cast<std::size_t>(job.rows) * sizeof(double);
    const ST_double missing = SV_missval;
    for (int row = 0; row < job.rows; ++row) {
        if ((row & 0x3fff) == 0 && capture_interrupted()) return 1;
        auto* entry = job.destination + row * sizeof(double);
        for (int column = 0; column < count; ++column) {
            ST_double value = 0;
            const auto rc = SF_vdata(column + 1, row + 1, &value);
            if (rc) return rc;
            const auto bits = captured_bits(value, missing);
            std::memcpy(entry + column * stride, &bits, sizeof(bits));
        }
    }
    if (capture_interrupted()) return 1;
    job.transferred = stride * count;
    job.readers = 1;
    return 0;
}

#if defined(XHDFE_RGPU_PARALLEL_CAPTURE)
constexpr int kCaptureBlockRows = 16384;
constexpr long long kParallelCaptureMinValues = 2000000;

int capture_team(int requested, int blocks) {
    const char* setting = std::getenv("XHDFE_PARALLEL_READ");
    if ((setting && std::strcmp(setting, "0") == 0) || omp_in_parallel()) return 1;
    cpu_set_t affinity;
    CPU_ZERO(&affinity);
    if (sched_getaffinity(0, sizeof(affinity), &affinity) != 0) return 1;
    return std::max(1, std::min({requested, blocks, CPU_COUNT(&affinity), omp_get_thread_limit()}));
}

int capture_block(const Job& job, int block, int columns, std::size_t stride,
                  ST_double missing, unsigned char& needs_normalising) {
    const int first = block * kCaptureBlockRows;
    const int last = first + std::min(kCaptureBlockRows, job.rows - first);
    bool seen_missing = false;
    for (int row = first; row < last; ++row) {
        auto* entry = job.destination + row * sizeof(double);
        for (int column = 0; column < columns; ++column) {
            ST_double value = 0;
            const auto rc = SF_vdata(column + 1, row + 1, &value);
            if (rc) return rc;
            std::memcpy(entry + column * stride, &value, sizeof(value));
            seen_missing |= value >= missing;
        }
    }
    needs_normalising = static_cast<unsigned char>(seen_missing);
    return 0;
}

int capture_parallel_rows(Job& job) {
    const int columns = static_cast<int>(job.names.size());
    const int blocks = (job.rows - 1) / kCaptureBlockRows + 1;
    const int requested = capture_team(job.requested_readers, blocks);
    if (requested <= 1 || static_cast<long long>(job.rows) * columns < kParallelCaptureMinValues) {
        return capture_rows(job);
    }

    std::vector<unsigned char> needs_normalising;
    try {
        needs_normalising.resize(static_cast<std::size_t>(blocks));
    } catch (const std::bad_alloc&) {
        return capture_rows(job);
    }
    const auto stride = static_cast<std::size_t>(job.rows) * sizeof(double);
    const ST_double missing = SV_missval;
    std::atomic<int> read_error{0};
    std::atomic<bool> owner_break{false};
    bool interrupted = false;
    bool stop_before_wave = false;
    int completed = 0;
    int active = 0;
    const int original_dynamic = omp_get_dynamic();
    omp_set_dynamic(0);
#pragma omp parallel num_threads(requested) reduction(+:completed, active)
    {
        const int wave_width = omp_get_num_threads();
        bool copied = false;
        for (int first = 0; first < blocks; first += wave_width) {
            // The owning thread polls while the team is between waves. Only its observation is
            // a break: a member's read that returns 1 is a read code, which the serial capture
            // below repeats on the owner (Astra rounds 04 and 05, 1dec2026, as the comparison).
#pragma omp master
            {
                if (capture_interrupted()) interrupted = true;
                stop_before_wave = interrupted || read_error.load(std::memory_order_relaxed) != 0;
            }
#pragma omp barrier
            if (stop_before_wave) break;
            const int last = std::min(blocks, first + wave_width);
#pragma omp for schedule(static)
            for (int block = first; block < last; ++block) {
                if (read_error.load(std::memory_order_relaxed) != 0) continue;
                const int rc = capture_block(job, block, columns, stride, missing,
                                             needs_normalising[static_cast<std::size_t>(block)]);
                if (rc != 0) {
                    // The owner's own read returning 1 is a break, as in series: its block is the
                    // first of the wave in row order (Astra round 06, 1dec2026).
                    if (rc == 1 && omp_get_thread_num() == 0) owner_break.store(true, std::memory_order_relaxed);
                    int expected = 0;
                    read_error.compare_exchange_strong(expected, rc, std::memory_order_relaxed);
                } else {
                    ++completed;
                    copied = true;
                }
            }
        }
        active += copied;
    }
    omp_set_dynamic(original_dynamic);

    const int rc = read_error.load(std::memory_order_relaxed);
    if (interrupted || owner_break.load(std::memory_order_relaxed) || capture_interrupted()) return 1;
    if (rc != 0 || completed != blocks) {
        // Overwrite the entire private buffer on the owning thread before
        // any upload can see a partial parallel result.
        job.serial_retry = true;
        return capture_rows(job);
    }

    // The owner makes the only calls to SF_is_missing, using the same
    // predicate as the serial capture. Walk marked columns contiguously.
    for (int block = 0; block < blocks; ++block) {
        if (!needs_normalising[static_cast<std::size_t>(block)]) continue;
        if (capture_interrupted()) return 1;
        const int first = block * kCaptureBlockRows;
        const int last = first + std::min(kCaptureBlockRows, job.rows - first);
        for (int column = 0; column < columns; ++column) {
            auto* dest = job.destination + column * stride;
            for (int row = first; row < last; ++row) {
                auto* entry = dest + row * sizeof(double);
                ST_double value;
                std::memcpy(&value, entry, sizeof(value));
                if (value >= missing) {
                    const auto bits = captured_bits(value, missing);
                    std::memcpy(entry, &bits, sizeof(bits));
                }
            }
        }
    }
    if (capture_interrupted()) return 1;
    job.transferred = stride * columns;
    job.readers = active;
    return 0;
}

// A value at or above missing read by a worker of the parallel comparison:
// its cell and the value itself, which only the owning thread may classify
// (SF_is_missing). The owner classifies the value read, never a second read.
struct Deferred {
    int row;
    int column;
    ST_double value;
};

// A difference compare_block proved by comparing a value with the snapshot: a
// code no SPI returns, so that an SPI's own 459 stays a read code that the
// owner repeats (Astra round 04, 1dec2026).
constexpr int kProvenDifference = -1;

// One block of the parallel comparison (1dec2026): every value below missing is
// compared bit for bit with the snapshot here; a value at or above missing is
// recorded in `deferred` (room for every cell of a block) for the owner.
// Returns 0, the SPI's code (1 and 459 included: only the owner's SW_stopflag
// is an interruption, and only a comparison proves a difference), or
// kProvenDifference.
int compare_block(const Job& job, int block, int columns, ST_double missing, Deferred* deferred, int& recorded) {
    const int first = block * kCaptureBlockRows;
    const int last = first + std::min(kCaptureBlockRows, job.rows - first);
    for (int row = first; row < last; ++row) {
        for (int column = 0; column < columns; ++column) {
            ST_double value = 0;
            const auto rc = SF_vdata(column + 1, row + 1, &value);
            if (rc) return rc;
            if (value >= missing) {
                deferred[recorded++] = Deferred{row, column, value};
                continue;
            }
            uint64_t bits;
            uint64_t reference;
            std::memcpy(&bits, &value, sizeof(bits));
            std::memcpy(&reference, job.columns[column] + row * sizeof(double), sizeof(reference));
            if (bits != reference) return kProvenDifference;
        }
    }
    return 0;
}

// The owner's classification of the recorded values, as captured_bits does in
// compare_rows: false at the first difference.
bool deferred_match(const Job& job, const Deferred* deferred, int recorded, ST_double missing) {
    for (int k = 0; k < recorded; ++k) {
        const Deferred& d = deferred[k];
        uint64_t reference;
        std::memcpy(&reference, job.columns[d.column] + d.row * sizeof(double), sizeof(reference));
        if (captured_bits(d.value, missing) != reference) return false;
    }
    return true;
}

// The bytes of the recorded values a comparison team may hold (one block of
// cells per member): a wider frame admits fewer members, down to the serial
// comparison (Astra round 02, 1dec2026: 36 MiB for 9 columns and 16 readers,
// 400 MiB for 100 columns).
constexpr std::size_t kCompareDeferredBytes = std::size_t{128} << 20;

// compare_rows on a team admitted as the capture's (capture_team), in waves of
// one block per member, 1dec2026: the serial comparison was 7.3-8.9 s of a
// resident fit with e(sample) on 173 M rows and 9 columns.
// - Member `me` of a wave compares block first + me (one block per member per
//   wave by construction); a team smaller than requested compares every block
//   in smaller waves.
// - Each member keeps the first event of its block: kProvenDifference for an
//   ordinary difference, or the SPI code of a read (1 and 459 included: only
//   the owner's SW_stopflag is a break, and an SPI code proves nothing about
//   the data). compare_block stops there, so the values at or above missing it
//   recorded are the block's prefix before that event.
// - At the start of each wave, and once more after the last, the owning
//   thread (the team's master, the thread that called the plugin), with the
//   rest of the team at the barrier, resolves the previous wave block by block
//   in row order, as compare_rows meets its events: first the block's recorded
//   values, then its event. A recorded value that differs, or an ordinary
//   difference, ends the comparison with 459: every block before it compared
//   without a code or a difference, which is the serial verdict. An SPI code
//   repeats compare_rows on the owning thread, so the code is the serial one,
//   read with the break flag as it then stands (a persistent SPI code in an
//   earlier block and a break in a later one of the same wave give that code
//   in series and 1 here when the break arrives before the repetition reads
//   the earlier block: Astra round 04).
// - Only then does the owner read SW_stopflag: a break it observes, at the
//   start of a wave or after the last, ends the comparison with 1 unless a
//   difference or an SPI code came first in row order (Astra round 03,
//   1dec2026: a difference recorded before the break keeps its 459 when a
//   later event of the same block also happened). In series a break is
//   observed at the start of the next block; the verdicts coincide when no
//   break arrives during the comparison, and a break that arrives while the
//   last blocks are compared ends either comparison with 1 or lets it finish,
//   depending on when the owner next looks.
// - Any block left uncompared without a break repeats compare_rows as well,
//   provided a qualified read gives the same value and status to any reader
//   (the premise of the parallel capture as well).
int compare_parallel_rows(Job& job) {
    const int columns = static_cast<int>(job.columns.size());
    const int blocks = (job.rows - 1) / kCaptureBlockRows + 1;
    const std::size_t room = static_cast<std::size_t>(kCaptureBlockRows) * static_cast<std::size_t>(columns);
    const int affordable = static_cast<int>(std::min<std::size_t>(
        static_cast<std::size_t>(std::numeric_limits<int>::max()),
        kCompareDeferredBytes / std::max<std::size_t>(1, room * sizeof(Deferred))));
    const int requested = std::min(capture_team(job.requested_readers, blocks), affordable);
    job.readers = 1;  // until a team has compared every block
    if (requested <= 1 || static_cast<long long>(job.rows) * columns < kParallelCaptureMinValues) {
        return compare_rows(job);
    }

    // The records are plain values, each written before it is read: the buffer
    // is not zeroed (up to 128 MiB in series on every comparison otherwise).
    std::unique_ptr<Deferred[]> deferred_store;
    std::vector<int> recorded;
    try {
        deferred_store.reset(new Deferred[room * static_cast<std::size_t>(requested)]);
        recorded.assign(static_cast<std::size_t>(requested), 0);
    } catch (const std::bad_alloc&) {
        return compare_rows(job);
    }
    Deferred* const deferred_data = deferred_store.get();
    std::vector<int> events;
    try {
        events.assign(static_cast<std::size_t>(requested), 0);
    } catch (const std::bad_alloc&) {
        return compare_rows(job);
    }
    const ST_double missing = SV_missval;
    bool stopped = false;
    bool differs = false;
    bool spi_code = false;
    bool owner_break = false;
    bool stop_before_wave = false;
    // The owner's resolution of a wave of `width` members, in row order. Member 0 is the owner,
    // and it reads the first block of every wave: its own read returning 1 is a break, as in
    // series; another member's 1 is a read code the owner repeats (Astra round 06, 1dec2026).
    const auto resolve = [&](int width) {
        for (int t = 0; t < width; ++t) {
            int& count = recorded[static_cast<std::size_t>(t)];
            int& event = events[static_cast<std::size_t>(t)];
            if (!differs && !spi_code && !owner_break) {
                if (count > 0 &&
                    !deferred_match(job, deferred_data + room * static_cast<std::size_t>(t), count, missing))
                    differs = true;
                else if (event == kProvenDifference)
                    differs = true;
                else if (event == 1 && t == 0)
                    owner_break = true;
                else if (event != 0)
                    spi_code = true;
            }
            count = 0;
            event = 0;
        }
        if (!differs && !spi_code && (owner_break || SW_stopflag)) stopped = true;
    };
    int completed = 0;
    int active = 0;
    int team = 1;
    const int original_dynamic = omp_get_dynamic();
    omp_set_dynamic(0);
#pragma omp parallel num_threads(requested) reduction(+:completed, active)
    {
        const int wave_width = omp_get_num_threads();
        const int me = omp_get_thread_num();
        bool compared = false;
        for (int first = 0; first < blocks; first += wave_width) {
            // The owning thread, with the team at the barrier: the previous wave
            // in row order, then the break flag.
#pragma omp master
            {
                team = wave_width;
                resolve(wave_width);
                stop_before_wave = differs || stopped || spi_code;
            }
#pragma omp barrier
            if (stop_before_wave) break;
            const int block = first + me;
            if (block < blocks) {
                const int rc = compare_block(job, block, columns, missing,
                                             deferred_data + room * static_cast<std::size_t>(me),
                                             recorded[static_cast<std::size_t>(me)]);
                events[static_cast<std::size_t>(me)] = rc;
                if (rc == 0) {
                    ++completed;
                    compared = true;
                }
            }
#pragma omp barrier
        }
        active += compared;
    }
    omp_set_dynamic(original_dynamic);

    // The last wave, on the owning thread, as at the start of every wave.
    if (!differs && !stopped && !spi_code) resolve(team);
    if (differs) return 459;
    if (stopped) return 1;
    if (spi_code || completed != blocks) {
        job.serial_retry = true;
        return compare_rows(job);
    }
    job.transferred = static_cast<unsigned long long>(job.rows) * job.columns.size() * sizeof(double);
    job.readers = active;
    return 0;
}
#endif

int run_job(Job& job) {
    if (_stata_ == nullptr || SF_nobs() != job.rows || SF_in1() != 1 || SF_in2() != job.rows ||
        SF_nvars() != static_cast<int>(job.names.size())) return 498;
    for (int column = 1; column <= SF_nvars(); ++column) {
        if (SF_var_is_string(column)) return 498;
    }
    switch (job.operation) {
        case Operation::compare:
#if defined(XHDFE_RGPU_PARALLEL_CAPTURE)
            if (job.requested_readers > 1) return compare_parallel_rows(job);
#endif
            return compare_rows(job);
        case Operation::write: return write_rows(job);
        case Operation::capture:
#if defined(XHDFE_RGPU_PARALLEL_CAPTURE)
            if (job.requested_readers > 1) return capture_parallel_rows(job);
#endif
            return capture_rows(job);
    }
    return 498;
}

PyMethodDef methods[] = {
    {"compare", compare, METH_VARARGS, "Verify Stata columns against a pinned FP64 snapshot."},
    {"write", write, METH_VARARGS, "Write a pinned Boolean estimate sample to its Stata temporary variable."},
    {"capture", capture, METH_VARARGS, "Capture Stata columns directly into a writable FP64 buffer."},
#if defined(XHDFE_RGPU_PARALLEL_CAPTURE)
    {"capture_parallel", capture_parallel, METH_VARARGS, "Capture columns with qualified readers and report actual workers."},
    {"compare_parallel", compare_parallel, METH_VARARGS, "Compare columns with qualified readers and report actual workers."},
#endif
    {nullptr, nullptr, 0, nullptr},
};

PyModuleDef module = {PyModuleDef_HEAD_INIT, "_xhdfe_rgpu_binding_native_v2", nullptr, -1, methods,
                      nullptr, nullptr, nullptr, nullptr};

}  // namespace

STDLL __attribute__((visibility("default"))) stata_call(int argc, char* argv[]) {
    Job* job;
    {
        const std::lock_guard<std::mutex> held(job_lock);
        job = active_job;
        if (job == nullptr || job->phase != Phase::armed || job->owner != std::this_thread::get_id() ||
            argc != static_cast<int>(job->names.size()) + 2 || job->token != argv[1] ||
            std::strcmp(operation_name(job->operation), argv[0]) != 0) return 198;
        for (std::size_t i = 0; i < job->names.size(); ++i) {
            if (job->names[i] != argv[i + 2]) return 198;
        }
        job->phase = Phase::running;
    }
    job->result = run_job(*job);
    {
        const std::lock_guard<std::mutex> held(job_lock);
        job->phase = Phase::completed;
    }
    return job->result;
}

PyMODINIT_FUNC PyInit__xhdfe_rgpu_binding_native_v2() {
    PyObject* extension = PyModule_Create(&module);
    if (extension == nullptr) return nullptr;
    if (PyModule_AddIntConstant(extension, "ABI", kAbi) != 0) {
        Py_DECREF(extension);
        return nullptr;
    }
#if defined(XHDFE_RGPU_PARALLEL_CAPTURE)
    if (PyModule_AddIntConstant(extension, "CAPTURE_PARALLEL_API", 1) != 0 ||
        PyModule_AddIntConstant(extension, "COMPARE_PARALLEL_API", 1) != 0) {
        Py_DECREF(extension);
        return nullptr;
    }
#endif
    return extension;
}
