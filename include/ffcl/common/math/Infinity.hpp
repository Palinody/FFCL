#pragma once

// The "no value yet" marker of the library: the initial distance of a search buffer, the weight of a missing edge,
// the loss before the first swap.

#include "ffcl/common/Constraints.hpp"

#include <limits>

namespace ffcl::common {

// The largest representable value of `T`, used as the "no value yet" marker.
//
// For floating point types this is `std::numeric_limits<T>::infinity()`. For integral types
// `numeric_limits<T>::infinity()` is 0, which silently turns every sentinel comparison into a comparison against
// zero, so the maximum is used instead.
template <feature_value T>
constexpr T infinity() {
    if constexpr (std::is_floating_point_v<T>) {
        return std::numeric_limits<T>::infinity();
    } else {
        return std::numeric_limits<T>::max();
    }
}

}  // namespace ffcl::common
