#pragma once

#include <stdexcept>
#include <string>

namespace hdfe::detail {

class CudaSchurLibraryError final : public std::runtime_error {
public:
    explicit CudaSchurLibraryError(const std::string& detail)
        : std::runtime_error(format(detail, "the process")), detail_(detail) {}

    std::string message_for(const char* process) const { return format(detail_, process); }

private:
    static std::string format(const std::string& detail, const char* process) {
        return "CUDA Schur could not load its math libraries: " + detail +
            ". Make the matching cuBLAS and cuSPARSE libraries available to the system loader and restart " +
            process;
    }

    std::string detail_;
};

}  // namespace hdfe::detail

struct NetworkDeviceInput {
    int n, nnz, periods, rhs, firms, budget;
    const int *ptr, *col, *index;
    const double *values, *border, *inverse, *b;
};
using NetworkProbe = bool (*)(void *, int, const double *);
using NetworkAccept = bool (*)(void *, int, const double *);
// Positive on acceptance, zero on memory admission, negative for charged work.
int solve_network_device(const NetworkDeviceInput &, void *, NetworkProbe, NetworkAccept);
