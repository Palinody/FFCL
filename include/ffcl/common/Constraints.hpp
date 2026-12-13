#pragma once

// What every FFCL interface accepts, checked at compile time.
//
// C++23 states these as concepts. C++17 has no concepts, so each requirement here is a `void_t` detection
// trait or a `_v` variable template, and a class states it with a `static_assert` whose message names the
// requirement. The names and the detected expressions are the same on both branches; only the spelling of the
// constraint differs.
//
//  - Sample indices are unsigned integral types. `bool` is excluded: it is integral and unsigned, but it is not
//    a count.
//  - Cluster labels are integral types. `bool` is excluded for the same reason.

#include <cstddef>
#include <type_traits>
#include <vector>

namespace ffcl {

// A sample index.
template <typename T>
inline constexpr bool is_sample_index_v =
    std::is_integral_v<std::remove_cv_t<T>> && std::is_unsigned_v<std::remove_cv_t<T>> &&
    !std::is_same_v<std::remove_cv_t<T>, bool>;

// A cluster label.
template <typename T>
inline constexpr bool is_cluster_label_v =
    std::is_integral_v<std::remove_cv_t<T>> && !std::is_same_v<std::remove_cv_t<T>, bool>;

// `std::type_identity`, which is C++20. It keeps a template parameter out of the deduction of its own
// function: `type_identity_t<Index> n_columns` takes the default instead of deducing `int` from a literal.
template <typename T>
struct type_identity {
    using type = T;
};

template <typename T>
using type_identity_t = typename type_identity<T>::type;

// C++20's `std::contiguous_iterator`. C++17 has no trait for contiguity, so this accepts a pointer and the
// iterators of the contiguous standard container the library is used with. A random-access iterator over a
// non-contiguous container (a deque's, whose blocks are separate arrays) is rejected rather than silently
// indexed past its first block.
template <typename IteratorType, typename ValueType>
inline constexpr bool is_contiguous_iterator_v =
    (std::is_pointer_v<IteratorType> &&
     std::is_same_v<std::remove_cv_t<std::remove_pointer_t<IteratorType>>, ValueType>) ||
    std::is_same_v<IteratorType, typename std::vector<ValueType>::iterator> ||
    std::is_same_v<IteratorType, typename std::vector<ValueType>::const_iterator>;

}  // namespace ffcl
