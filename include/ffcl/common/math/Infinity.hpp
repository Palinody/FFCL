#pragma once

// The "no value yet" marker of the library: the initial distance of a search buffer, the weight of a
// missing edge, the loss before the first swap, the capacity of an unbounded buffer, the index of an
// absent candidate.

#include <limits>
#include <type_traits>

namespace ffcl::common {

// `std::numeric_limits<T>::infinity()` is only meaningful for floating point types: for an integral `T`
// it is 0, so every sentinel comparison against it was wrong. An unset weight compared as the smallest
// possible weight, an unbounded buffer's capacity sentinel was 0, and `index == infinity<size_t>()`
// matched sample 0. The integral branch therefore returns the type's largest value. The clustering
// algorithms still require floating point features, so it only serves the index and capacity sentinels.
template <typename T>
static constexpr T infinity() {
    if constexpr (std::is_integral_v<T>) {
        return std::numeric_limits<T>::max();

    } else {
        return std::numeric_limits<T>::infinity();
    }
}

}  // namespace ffcl::common
