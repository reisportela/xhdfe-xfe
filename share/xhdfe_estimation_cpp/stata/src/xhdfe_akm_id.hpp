#pragma once

#include "hdfe/ieee_bits.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace xhdfe_akm {

// The ado recodes arbitrary labels. Both direct plugin tasks require the
// nonnegative integer codes consumed by the core. Compare representations
// so even a subnormal fraction cannot compare equal to zero under DAZ.
inline int checked_id(double value, const char* label) {
    using hdfe::detail::ieee_bits_detail::bits;
    if (!hdfe::detail::ieee_finite(value) || value < 0.0 ||
        value > static_cast<double>(std::numeric_limits<int>::max()) ||
        bits(value) != bits(std::trunc(value))) {
        throw std::runtime_error(std::string("xhdfe plugin: ") + label +
                                 " must contain exact nonnegative int32 IDs");
    }
    return static_cast<int>(value);
}

}  // namespace xhdfe_akm
