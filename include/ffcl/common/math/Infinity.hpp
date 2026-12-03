#pragma once

// The "no value yet" marker of the library: the initial distance of a search buffer, the weight of a missing edge,
// the loss before the first swap.

#include "ffcl/common/Constraints.hpp"

#include <limits>

namespace ffcl::common {

// `std::numeric_limits<T>::infinity()`. Only meaningful for floating point types: it is 0 for integral ones, which
// is why the clustering algorithms require floating point features (see Constraints.hpp).
template <feature_value T>
constexpr T infinity() {
    return std::numeric_limits<T>::infinity();
}

}  // namespace ffcl::common
