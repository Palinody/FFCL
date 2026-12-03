#pragma once

// Scalar arithmetic the algorithms share: an absolute value that keeps the argument's type, a division
// that returns a default instead of dividing by zero, the left-rounding midpoint of an interval, and an
// element-wise conversion between value types.

#include "ffcl/common/Constraints.hpp"
#include "ffcl/common/math/Comparison.hpp"

#include <cmath>
#include <concepts>
#include <cstdio>
#include <iterator>
#include <type_traits>
#include <vector>

namespace ffcl::common {

// |x| in the type of `x`. `std::abs` promotes small integral types to int, which would change the value
// type of the KD-tree's bounds.
template <feature_value T>
constexpr T abs(const T& x) {
    if constexpr (std::is_integral_v<T>) {
        return x < static_cast<T>(0) ? static_cast<T>(-x) : x;
    } else {
        return std::fabs(x);
    }
}

// `numerator / denominator`, or `default_return_value` when the denominator is zero.
template <typename T, typename U>
    requires std::is_arithmetic_v<T> && std::is_arithmetic_v<U>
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

// The midpoint of [lower, upper], rounded towards the lower bound for integral types so that a range of
// two values splits without an empty side.
template <typename T, typename U>
    requires std::is_arithmetic_v<T> && std::is_arithmetic_v<U>
constexpr auto compute_center_with_left_rounding(const T& lower, const U& upper) -> std::common_type_t<T, U> {
    const auto lower_plus_upper = lower + upper;

    if constexpr (std::is_integral_v<std::common_type_t<T, U>>) {
        return lower_plus_upper < 0 ? lower_plus_upper / 2 - 1 : lower_plus_upper / 2;

    } else {
        return lower_plus_upper / 2;
    }
}

// The number of values from the midpoint of [lower, upper] up to and including `upper`.
template <typename T, typename U>
    requires std::is_arithmetic_v<T> && std::is_arithmetic_v<U>
constexpr auto compute_size_from_center_with_left_rounding(const T& lower, const U& upper)
    -> std::common_type_t<T, U> {
    if constexpr (std::is_integral_v<std::common_type_t<T, U>>) {
        const auto middle = compute_center_with_left_rounding(lower, upper);
        return 1 + upper - middle;

    } else {
        return (upper - lower) / 2;
    }
}

// A copy of `[first, last)` converted to `TargetType`.
template <typename TargetType, std::forward_iterator Iterator>
    requires std::convertible_to<std::iter_value_t<Iterator>, TargetType>
std::vector<TargetType> to_type(const Iterator& first, const Iterator& last) {
    return std::vector<TargetType>(first, last);
}

}  // namespace ffcl::common
