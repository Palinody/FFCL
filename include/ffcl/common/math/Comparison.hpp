#pragma once

// Comparisons that tolerate floating point rounding: exact for integral values, within a tolerance as soon as a
// floating point value is involved.

#include <cmath>
#include <limits>
#include <ranges>
#include <type_traits>

namespace ffcl::common {

// Equality with an epsilon tolerance as soon as one side is floating point.
template <typename T, typename U>
constexpr bool equality(const T& a, const U& b) noexcept {
    if constexpr (std::is_integral_v<T> && std::is_integral_v<U>) {
        return a == b;

    } else if constexpr (std::is_floating_point_v<T> || std::is_floating_point_v<U>) {
        return std::fabs(b - a) <= std::numeric_limits<std::common_type_t<T, U>>::epsilon();

    } else {
        static_assert(std::is_same_v<T, U>, "(in)equality comparison only supported for comparable types");
        return a == b;
    }
}

template <typename T, typename U>
constexpr bool inequality(const T& a, const U& b) noexcept {
    return !equality(a, b);
}

// Element-wise equality of two ranges of the same size: exact for integral values, within `tolerance` for floating
// point ones.
template <std::ranges::forward_range Left, std::ranges::forward_range Right>
bool are_containers_equal(const Left&                             left,
                          const Right&                            right,
                          const std::ranges::range_value_t<Left>& tolerance =
                              std::numeric_limits<std::ranges::range_value_t<Left>>::epsilon()) {
    using ValueType = std::ranges::range_value_t<Left>;

    if (std::ranges::distance(left) != std::ranges::distance(right)) {
        return false;
    }
    auto right_it = std::ranges::begin(right);
    for (const auto& value : left) {
        if constexpr (std::is_floating_point_v<ValueType>) {
            if (std::abs(value - *right_it) > tolerance) {
                return false;
            }
        } else {
            if (value != *right_it) {
                return false;
            }
        }
        ++right_it;
    }
    return true;
}

}  // namespace ffcl::common
