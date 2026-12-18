#pragma once

// Scalar arithmetic that is safe for every feature type: an absolute value that keeps the argument's type, and a
// division that returns a default instead of dividing by zero.

#include "ffcl/common/math/Comparison.hpp"

#include <cmath>
#include <cstdio>
#include <type_traits>

namespace ffcl::common {

// |x| in the type of `x`. `std::abs` promotes small integral types to int, which would change the value type of
// the KD-tree's bounds.
template <typename T>
requires std::is_arithmetic_v<T> constexpr T abs(const T& x) {
    if constexpr (std::is_integral_v<T>) {
        // `-x` on an unsigned T is a wrap, and MSVC warns C4146 about it even when the branch is
        // unreachable; the subtraction is the same value without the warning.
        return x < static_cast<T>(0) ? static_cast<T>(0) - x : x;
    } else {
        return std::fabs(x);
    }
}

// `numerator / denominator`, or `default_return_value` when the denominator is zero.
template <typename T, typename U>
constexpr auto division(const T& numerator, const U& denominator, const U& default_return_value = 0)
    -> std::common_type_t<T, U> {
    if (equality(denominator, static_cast<U>(0))) {
#if defined(VERBOSE) && VERBOSE == true
        std::printf("[WARN] attempted division by zero: returning default_return_value.\n");
#endif
        return default_return_value;
    }
    return numerator / denominator;
}

}  // namespace ffcl::common
