#pragma once

// The shared utilities that do not belong to a narrower concern: the type traits the containers and the
// tree are selected with, the range helpers the algorithms permute and measure their input with, and the
// aggregator for the math headers below.
//
// `ffcl/common/math/Arithmetic.hpp` holds `abs`, `division`, the interval midpoint helpers and `to_type`,
// `ffcl/common/math/Comparison.hpp` the tolerant comparisons and the range predicates, and
// `ffcl/common/math/Infinity.hpp` the "no value yet" marker. They are included here so that every existing
// `#include "ffcl/common/Utils.hpp"` keeps seeing all of them.

#include "ffcl/common/math/Arithmetic.hpp"
#include "ffcl/common/math/Comparison.hpp"
#include "ffcl/common/math/Finite.hpp"
#include "ffcl/common/math/Infinity.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>  // std::size_t
#include <iterator>
#include <limits>
#include <list>
#include <map>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <unordered_set>
#include <vector>

#include <iostream>

namespace ffcl::common {

// A type trait to check for CRTP inheritance
template <typename Derived, template <typename> class Base>
class is_crtp_of {
  private:
    // We create two types: one that always exists (yes), and one that only exists on success (no).
    // The check(...) will always be chosen if it's valid, thanks to the ellipsis which has the lowest precedence.
    using yes = char;
    // 'no' type will be larger than 'yes'
    struct no {
        yes m[2];
    };
    // This check will be valid only if you can static_cast from Derived* to Base<Derived>*.
    // This is only possible if Derived inherits from Base<Derived>.
    static yes test(Base<Derived>*);
    static no  test(...);

  public:
    // The size of test<U>(nullptr) will be sizeof(yes) if Derived inherits from Base<Derived>
    // and sizeof(no) otherwise. We compare it with sizeof(yes) to find out if the inheritance is true.
    static constexpr bool value = sizeof(test(static_cast<Derived*>(nullptr))) == sizeof(yes);
};

// BEGIN: is_raw_or_smart_ptr
// Helper template to check if a type is a smart pointer (std::unique_ptr, std::shared_ptr, std::weak_ptr)
template <typename T>
struct is_smart_ptr : std::false_type {};

template <typename T>
struct is_smart_ptr<std::unique_ptr<T>> : std::true_type {};

template <typename T>
struct is_smart_ptr<std::shared_ptr<T>> : std::true_type {};

template <typename T>
struct is_smart_ptr<std::weak_ptr<T>> : std::true_type {};

template <typename T>
inline constexpr bool is_raw_or_smart_ptr = std::is_pointer<T>::value || is_smart_ptr<T>::value;

// EXAMPLE USAGE
/*
static_assert(is_raw_or_smart_ptr<int*>, "int* should be considered a raw or smart pointer");
static_assert(is_raw_or_smart_ptr<std::unique_ptr<int>>,
              "std::unique_ptr<int> should be considered a raw or smart pointer");
static_assert(is_raw_or_smart_ptr<std::shared_ptr<int>>,
              "std::shared_ptr<int> should be considered a raw or smart pointer");
static_assert(!is_raw_or_smart_ptr<int>, "int should not be considered a raw or smart pointer");
*/
// END: is_raw_or_smart_ptr

// BEGIN: is_iterator_v
// Helper to check for the presence of nested types typical for iterators
template <typename T, typename = void>
struct is_iterator {
    static constexpr bool value = false;
};

template <typename T>
struct is_iterator<
    T,
    typename std::enable_if<!std::is_same<typename std::iterator_traits<T>::value_type, void>::value>::type> {
    static constexpr bool value = true;
};

template <typename T>
inline constexpr bool is_iterator_v = is_iterator<T>::value;

// A random access iterator supports `it + n`, which the flat sample array is read with.
template <typename T, typename = void>
struct is_random_access_iterator {
    static constexpr bool value = false;
};

template <typename T>
struct is_random_access_iterator<T, std::enable_if_t<is_iterator_v<T>>> {
    static constexpr bool value =
        std::is_base_of_v<std::random_access_iterator_tag,
                          typename std::iterator_traits<T>::iterator_category>;
};

template <typename T>
inline constexpr bool is_random_access_iterator_v = is_random_access_iterator<T>::value;

// Example usage
/*
static_assert(is_iterator_v<std::vector<int>::iterator>, "std::vector<int>::iterator should be an iterator");
static_assert(is_iterator_v<std::list<int>::iterator>, "std::list<int>::iterator should be an iterator");
static_assert(is_iterator_v<std::map<int, int>::iterator>, "std::map<int, int>::iterator should be an iterator");
static_assert(!is_iterator_v<int>, "int should not be an iterator");
static_assert(!is_iterator_v<std::vector<int>>, "std::vector<int> should not be an iterator");
*/
// END: is_iterator_v

template <typename T, typename = void>
struct is_iterable : std::false_type {
    using value_type = void;
};

template <typename T>
struct is_iterable<T, std::void_t<decltype(std::begin(std::declval<T>())), decltype(std::end(std::declval<T>()))>>
  : std::true_type {
    using value_type = typename std::decay_t<T>::value_type;
};

template <typename T>
inline constexpr bool is_iterable_v = is_iterable<T>::value;

/*
static_assert(!is_iterable_v<int>, "int should not be iterable");
static_assert(is_iterable_v<std::vector<int>>, "std::vector<int> should be iterable");
static_assert(is_iterable_v<std::map<int, std::vector<int>>>,
              "is_iterable_v<std::map<int, std::vector<int>>> should be iterable");
static_assert(is_iterable_v<std::vector<int*>>, "std::vector<int*> should be iterable");
*/

// New trait to check if the iterable's value_type inherits TargetCRTP
template <typename Iterable, template <typename> class TargetCRTP, typename = void>
struct is_iterable_of_static_base : std::false_type {};

template <typename Iterable, template <typename> class TargetCRTP>
struct is_iterable_of_static_base<
    Iterable,
    TargetCRTP,
    std::void_t<
        std::enable_if_t<is_iterable_v<Iterable> && is_crtp_of<typename Iterable::value_type, TargetCRTP>::value>>>
  : std::true_type {};

template <typename... Args>
constexpr void ignore_parameters(Args&&...) noexcept {}

template <typename IndicesContainer, typename InputContainer>
InputContainer permutation_from_indices(const IndicesContainer& indices, const InputContainer& input) {
    if (input.size() != indices.size()) {
        throw std::invalid_argument("The number of elements in the input and indices datastruct must match.");
    }
    // Create a temporary container to store the elements
    auto swapped = InputContainer(input.size());
    for (std::size_t i = 0; i < indices.size(); ++i) {
        swapped[i] = input[indices[i]];
    }
    return swapped;
}

template <typename IndicesContainer, typename InputContainer>
InputContainer remap_ranges_from_indices(const IndicesContainer& indices,
                                         const InputContainer&   flattened_matrix,
                                         std::size_t             n_features) {
    using IndicesType = typename IndicesContainer::value_type;

    static_assert(std::is_integral_v<IndicesType>);

    if (flattened_matrix.size() / n_features != indices.size()) {
        throw std::invalid_argument("The number of elements in the flattened_matrix and indices datastruct must match. "
                                    "The flattened_matrix size or the "
                                    "n_features you provided is wrong.");
    }
    // Create a copy container to store the elements (overlapping indices wont be copied)
    auto swapped = flattened_matrix;
    for (IndicesType i = 0; i < static_cast<IndicesType>(indices.size()); ++i) {
        // indices must be non overlapping
        if (indices[i] != i) {
            std::copy(flattened_matrix.begin() + indices[i] * n_features,
                      flattened_matrix.begin() + indices[i] * n_features + n_features,
                      swapped.begin() + i * n_features);
        }
    }
    return swapped;
}

template <typename DataIterator>
std::size_t get_n_samples(const DataIterator& data_range_first,
                          const DataIterator& data_range_last,
                          std::size_t         n_features) {
    // get the total number of elements
    const std::size_t n_elements = std::distance(data_range_first, data_range_last);
    // divide by the number of features provided to get the number of samples (rows)
    assert(n_elements % n_features == 0 && "Input data missing values or wrong number of features specified.\n");

    return n_elements / n_features;
}

}  // namespace ffcl::common
