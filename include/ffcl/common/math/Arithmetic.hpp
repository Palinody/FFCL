#pragma once

// Scalar arithmetic that is safe for every feature type: an absolute value that keeps the argument's
// type, a division that returns a default instead of dividing by zero, the interval midpoint helpers and
// the element-wise conversion of a range to another value type.

#include "ffcl/common/math/Comparison.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iterator>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace ffcl::common {

// |x| in the type of `x`. `std::abs` promotes small integral types to int, which would change the value
// type of the KD-tree's bounds.
template <typename T>
constexpr T abs(const T& x) {
    if constexpr (std::is_integral_v<T>) {
        // `-x` on an unsigned T is a wrap, and MSVC warns C4146 about it even when the branch is
        // unreachable; the subtraction is the same value without the warning.
        return x < static_cast<T>(0) ? static_cast<T>(0) - x : x;

    } else if constexpr (std::is_floating_point_v<T>) {
        return std::fabs(x);

    } else {
        throw std::invalid_argument("Data type not handled by any heuristic.");
    }
}

// `numerator / denominator`, or `default_return_value` when the denominator is zero.
template <typename T, typename U>
constexpr auto division(const T& numerator, const U& denominator, const U& default_return_value = 0)
    -> std::common_type_t<T, U> {
    if (equality(denominator, static_cast<U>(0))) {
#if defined(VERBOSE) && VERBOSE == true
        printf("[WARN] attempted division by zero: returning default_return_value.\n");
#endif
        return default_return_value;
    }
    return numerator / denominator;
}

// Midpoint of [lower, upper], rounded towards the lower bound so that the two halves of an integral
// interval always cover it exactly.
template <typename T, typename U>
constexpr auto compute_center_with_left_rounding(const T& lower, const U& upper) -> std::common_type_t<T, U> {
    static_assert(std::is_trivial_v<T>, "T must be trivial.");
    static_assert(std::is_trivial_v<U>, "U must be trivial.");

    const auto lower_plus_upper = lower + upper;

    if constexpr (std::is_integral_v<std::common_type_t<T, U>>) {
        return lower_plus_upper < 0 ? lower_plus_upper / 2 - 1 : lower_plus_upper / 2;

    } else {
        // For floating point, regular calculation suffices
        return lower_plus_upper / 2;
    }
}

// Size of the upper half of [lower, upper] when it is split at `compute_center_with_left_rounding`.
template <typename T, typename U>
constexpr auto compute_size_from_center_with_left_rounding(const T& lower, const U& upper) -> std::common_type_t<T, U> {
    static_assert(std::is_trivial_v<T>, "T must be trivial.");
    static_assert(std::is_trivial_v<U>, "U must be trivial.");

    // Adjust size for integer ranges
    if constexpr (std::is_integral_v<std::common_type_t<T, U>>) {
        const auto middle = compute_center_with_left_rounding(lower, upper);
        return 1 + upper - middle;

    } else {
        // For floating point, regular calculation suffices
        return (upper - lower) / 2;
    }
}

/*
// Example usage
int main() {
    using Type = int;
    const Type min = -2;
    const Type max = 0;
    std::cout << "Middle: " << compute_center_with_left_rounding(min, max) << "\n";
    std::cout << "Size: " << compute_size_from_center_with_left_rounding(min, max) << "\n";
    return 0;
}
*/

// A copy of the input range converted to `TargetType`.
template <typename TargetType, typename DataIterator>
std::vector<TargetType> to_type(const DataIterator& data_range_first, const DataIterator& data_range_last) {
    using InputType = typename std::iterator_traits<DataIterator>::value_type;

    if constexpr (std::is_same_v<InputType, TargetType>) {
        // If InputType is already TargetType, return a copy of the input range
        return std::vector<TargetType>(data_range_first, data_range_last);
    }
    // Input is not of type TargetType, convert to TargetType and return the result
    auto result = std::vector<TargetType>(std::distance(data_range_first, data_range_last));

    std::transform(data_range_first, data_range_last, result.begin(), [](const auto& data) {
        return static_cast<TargetType>(data);
    });

    return result;
}

}  // namespace ffcl::common
