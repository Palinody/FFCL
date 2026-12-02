#pragma once

// Comparisons that tolerate floating point rounding: exact for integral values, within the type's epsilon
// as soon as a floating point value is involved. The search predicates, the box distances and the test
// helpers all go through here, so "equal" means the same thing everywhere.

#include "ffcl/common/Constraints.hpp"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <ranges>
#include <type_traits>

namespace ffcl::common {

// Equality with an epsilon tolerance as soon as one side is floating point.
template <typename T, typename U>
    requires std::is_arithmetic_v<T> && std::is_arithmetic_v<U>
constexpr bool equality(const T& a, const U& b) noexcept {
    if constexpr (std::is_integral_v<T> && std::is_integral_v<U>) {
        return a == b;

    } else if constexpr (std::is_floating_point_v<T> || std::is_floating_point_v<U>) {
        return std::fabs(b - a) <= std::numeric_limits<std::common_type_t<T, U>>::epsilon();

    } else {
        return a == b;
    }
}

template <typename T, typename U>
    requires std::is_arithmetic_v<T> && std::is_arithmetic_v<U>
constexpr bool inequality(const T& a, const U& b) noexcept {
    return !equality(a, b);
}

// Element-wise equality of two ranges of the same length: exact for integral values, within `tolerance`
// for floating point ones.
template <std::ranges::forward_range Left, std::ranges::forward_range Right>
    requires std::same_as<std::ranges::range_value_t<Left>, std::ranges::range_value_t<Right>>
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
            if (std::fabs(value - *right_it) > tolerance) {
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

// The same over an iterator pair on the left and a starting iterator on the right, which is how the
// algorithm tests compare a result against an expected prefix.
template <std::forward_iterator LeftIt, std::forward_iterator RightIt>
    requires std::same_as<std::iter_value_t<LeftIt>, std::iter_value_t<RightIt>>
bool are_containers_equal(const LeftIt&            left_first,
                          const LeftIt&            left_last,
                          const RightIt&           right_first,
                          const std::iter_value_t<LeftIt>& tolerance =
                              std::numeric_limits<std::iter_value_t<LeftIt>>::epsilon()) {
    using ValueType = std::iter_value_t<LeftIt>;

    auto right_it = right_first;
    for (auto left_it = left_first; left_it != left_last; ++left_it, ++right_it) {
        if constexpr (std::is_floating_point_v<ValueType>) {
            if (std::fabs(*left_it - *right_it) > tolerance) {
                return false;
            }
        } else {
            if (*left_it != *right_it) {
                return false;
            }
        }
    }
    return true;
}

// Number of positions at which the two ranges hold the same value. The right range has to be at least as
// long as the left one.
template <std::forward_iterator LeftIt, std::forward_iterator RightIt>
    requires std::equality_comparable_with<std::iter_value_t<LeftIt>, std::iter_value_t<RightIt>>
std::size_t count_matches(const LeftIt& left_first, const LeftIt& left_last, const RightIt& right_first) {
    auto right_it = right_first;
    auto count    = std::size_t{0};

    for (auto left_it = left_first; left_it != left_last; ++left_it, ++right_it) {
        if (*left_it == *right_it) {
            ++count;
        }
    }
    return count;
}

// The same, counting only the positions where both ranges hold `value`.
template <std::forward_iterator LeftIt, std::forward_iterator RightIt, typename T>
    requires std::equality_comparable_with<std::iter_value_t<LeftIt>, T> &&
             std::equality_comparable_with<std::iter_value_t<RightIt>, T>
std::size_t count_matches_for_value(const LeftIt&  left_first,
                                    const LeftIt&  left_last,
                                    const RightIt& right_first,
                                    const T&       value) {
    auto right_it = right_first;
    auto count    = std::size_t{0};

    for (auto left_it = left_first; left_it != left_last; ++left_it, ++right_it) {
        if (*right_it == value && *left_it == *right_it) {
            ++count;
        }
    }
    return count;
}

template <std::forward_iterator Iterator, typename T>
    requires std::equality_comparable_with<std::iter_value_t<Iterator>, T>
bool is_element_in(const Iterator& first, const Iterator& last, const T& element) {
    return std::find(first, last, element) != last;
}

template <std::forward_iterator Iterator, typename T>
    requires std::equality_comparable_with<std::iter_value_t<Iterator>, T>
bool is_element_not_in(const Iterator& first, const Iterator& last, const T& element) {
    return std::find(first, last, element) == last;
}

// The same over a range of pairs, comparing the first member with a tolerance.
template <std::forward_iterator PairIterator, typename T>
    requires std::same_as<std::iter_value_t<PairIterator>,
                          std::pair<std::remove_cvref_t<T>, typename std::iter_value_t<PairIterator>::second_type>>
bool is_element_in_first(const PairIterator& first, const PairIterator& last, const T& element) {
    return std::find_if(first, last, [&element](const auto& pair) { return equality(element, pair.first); }) != last;
}

template <std::forward_iterator PairIterator, typename T>
    requires std::same_as<std::iter_value_t<PairIterator>,
                          std::pair<std::remove_cvref_t<T>, typename std::iter_value_t<PairIterator>::second_type>>
bool is_element_not_in_first(const PairIterator& first, const PairIterator& last, const T& element) {
    return std::find_if(first, last, [&element](const auto& pair) { return equality(element, pair.first); }) == last;
}

}  // namespace ffcl::common
