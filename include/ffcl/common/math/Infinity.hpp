#pragma once

// The library's "no value yet" marker: the initial distance of a search buffer, the weight of a missing
// edge, the loss before the first swap, the radius of an unbounded query ball.

#include "ffcl/common/Constraints.hpp"

#include <limits>
#include <type_traits>

namespace ffcl::common {

// The largest value of `T`: `std::numeric_limits<T>::infinity()` for floating point types, and
// `std::numeric_limits<T>::max()` for integral ones, whose `infinity()` is 0.
//
// The integral case used to return 0, which made every sentinel comparison against it wrong: an unset
// weight compared as the smallest possible weight instead of the largest. The clustering algorithms still
// require floating point features (see Constraints.hpp), so the integral branch only serves the index and
// capacity sentinels.
template <feature_value T>
constexpr T infinity() {
    if constexpr (std::is_integral_v<T>) {
        return std::numeric_limits<T>::max();
    } else {
        return std::numeric_limits<T>::infinity();
    }
}

}  // namespace ffcl::common
