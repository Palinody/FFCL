#pragma once

// Comparisons that tolerate floating point rounding: exact for integral values, within a tolerance as soon
// as a floating point value is involved. Also the small range predicates the algorithms use to look an
// index or a pair up by its first member.

#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>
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

// Element-wise equality of two ranges: exact for integral values, within `tolerance` for floating point
// ones. The iterator form stops at `left_data_range_last` and reads as many elements from the right range.
template <typename DataIterator>
bool are_containers_equal(DataIterator                                            left_data_range_first,
                          DataIterator                                            left_data_range_last,
                          DataIterator                                            right_data_range_first,
                          typename std::iterator_traits<DataIterator>::value_type tolerance =
                              std::numeric_limits<typename std::iterator_traits<DataIterator>::value_type>::epsilon()) {
    using InputType = typename std::iterator_traits<DataIterator>::value_type;

    while (left_data_range_first != left_data_range_last) {
        if constexpr (std::is_integral_v<InputType>) {
            if (*left_data_range_first != *right_data_range_first) {
                return false;
            }
        } else if constexpr (std::is_floating_point_v<InputType>) {
            if (std::abs(*left_data_range_first - *right_data_range_first) > tolerance) {
                return false;
            }
        } else {
            static_assert(std::is_integral_v<InputType> || std::is_floating_point_v<InputType>, "Unsupported type");
        }
        ++left_data_range_first;
        ++right_data_range_first;
    }
    (void)tolerance;
    return true;
}

// The same comparison for two whole containers, which also has to agree on their size.
template <typename Container>
bool are_containers_equal(
    const Container&                      left_container,
    const Container&                      right_container,
    const typename Container::value_type& tolerance = std::numeric_limits<typename Container::value_type>::epsilon()) {
    if (left_container.size() != right_container.size()) {
        (void)tolerance;
        return false;
    }
    return are_containers_equal(left_container.begin(), left_container.end(), right_container.begin(), tolerance);
}

// Number of positions at which the two ranges hold the same value.
template <typename LeftDataIterator, typename RightDataIterator>
std::size_t count_matches(LeftDataIterator  left_data_range_first,
                          LeftDataIterator  left_data_range_last,
                          RightDataIterator right_data_range_first) {
    std::size_t count = 0;

    while (left_data_range_first != left_data_range_last) {
        if (*(left_data_range_first++) == *(right_data_range_first++)) {
            ++count;
        }
    }
    return count;
}

// Number of positions at which both ranges hold `value`.
template <typename LeftDataIterator, typename RightDataIterator, typename T>
std::size_t count_matches_for_value(LeftDataIterator  left_data_range_first,
                                    LeftDataIterator  left_data_range_last,
                                    RightDataIterator right_data_range_first,
                                    const T&          value) {
    std::size_t count = 0;

    while (left_data_range_first != left_data_range_last) {
        if (*right_data_range_first == value && *left_data_range_first == *right_data_range_first) {
            ++count;
        }
        ++left_data_range_first;
        ++right_data_range_first;
    }
    return count;
}

template <typename DataIterator>
bool is_element_in(const DataIterator&                                            data_range_first,
                   const DataIterator&                                            data_range_last,
                   const typename std::iterator_traits<DataIterator>::value_type& element) {
    // if std::find reaches the end of the container then nothing is found and it returns true
    // so we want is_element_in to return the opposite boolean value
    return !(std::find(data_range_first, data_range_last, element) == data_range_last);
}

template <typename DataIterator>
bool is_element_not_in(const DataIterator&                                            data_range_first,
                       const DataIterator&                                            data_range_last,
                       const typename std::iterator_traits<DataIterator>::value_type& element) {
    // if std::find reaches the end of the container then nothing is found and it returns true
    // so we want is_element_in to return the same boolean value
    return std::find(data_range_first, data_range_last, element) == data_range_last;
}

/**
 * @brief
 *
 * @tparam PairIterator
 * @param pairs_range_first: beginning of iterator of std::container<std::pair<T, U>>
 * @param pairs_range_last: end of iterator of std::container<std::pair<T, U>>
 * @param element: some element of type T
 * @return true
 * @return false
 */
template <typename PairIterator>
bool is_element_in_first(const PairIterator&                                  pairs_range_first,
                         const PairIterator&                                  pairs_range_last,
                         const typename PairIterator::value_type::first_type& element) {
    // if std::find reaches the end of the container then nothing is found and it returns true
    // so we want is_element_in to return the opposite boolean value
    return !(std::find_if(pairs_range_first, pairs_range_last, [&element](const auto& pair) {
                 return equality(element, pair.first);
             }) == pairs_range_last);
}

/**
 * @brief
 *
 * @tparam PairIterator
 * @param pairs_range_first: beginning of iterator of std::container<std::pair<T, U>>
 * @param pairs_range_last: end of iterator of std::container<std::pair<T, U>>
 * @param element: some element of type T
 * @return true
 * @return false
 */
template <typename PairIterator>
bool is_element_not_in_first(const PairIterator&                                  pairs_range_first,
                             const PairIterator&                                  pairs_range_last,
                             const typename PairIterator::value_type::first_type& element) {
    // if std::find reaches the end of the container then nothing is found and it returns true
    // so we want is_element_in to return the same boolean value
    return std::find_if(pairs_range_first, pairs_range_last, [&element](const auto& pair) {
               return equality(element, pair.first);
           }) == pairs_range_last;
}

}  // namespace ffcl::common
