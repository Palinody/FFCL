#pragma once

// The common helpers, and the aggregator for the math ones: including this header still gives every
// caller `abs`, `division`, `equality`, `inequality`, `are_containers_equal` and `infinity`.
//
// The definitions live by concern in `math/Arithmetic.hpp`, `math/Comparison.hpp` and
// `math/Infinity.hpp`. What stays here is the small type machinery the containers and the tree policies
// share, plus the flat-buffer helpers that do not belong to any of the three.

#include "ffcl/common/Constraints.hpp"
#include "ffcl/common/math/Arithmetic.hpp"
#include "ffcl/common/math/Comparison.hpp"
#include "ffcl/common/math/Infinity.hpp"

#include <algorithm>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <iterator>
#include <memory>
#include <ranges>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace ffcl::common {

// ---------------------------------------------------------------------------------------------------------------
// Type traits
// ---------------------------------------------------------------------------------------------------------------

// Whether `Derived` inherits from `Base<Derived>`, the shape every static-interface base class in the
// library uses. Spelled as a concept-compatible trait because the base classes are templates on their
// derived type.
template <typename Derived, template <typename> class Base>
class is_crtp_of {
  private:
    using yes = char;
    struct no {
        yes m[2];
    };
    // Valid only when `Derived*` converts to `Base<Derived>*`, which is what inheriting means here.
    static yes test(Base<Derived>*);
    static no  test(...);

  public:
    static constexpr bool value = sizeof(test(static_cast<Derived*>(nullptr))) == sizeof(yes);
};

template <typename T>
struct is_smart_ptr : std::false_type {};

template <typename T>
struct is_smart_ptr<std::unique_ptr<T>> : std::true_type {};

template <typename T>
struct is_smart_ptr<std::shared_ptr<T>> : std::true_type {};

template <typename T>
struct is_smart_ptr<std::weak_ptr<T>> : std::true_type {};

template <typename T>
inline constexpr bool is_raw_or_smart_ptr = std::is_pointer_v<T> || is_smart_ptr<T>::value;

// The iterator traits the remaining `static_assert`s in the tree spell out. They are the standard
// concepts, kept under their old names until the files that still assert them are constrained.
template <typename T>
inline constexpr bool is_iterator_v = std::input_iterator<T>;

template <typename T>
using is_iterator = std::bool_constant<is_iterator_v<T>>;

template <typename T>
inline constexpr bool is_random_access_iterator_v = std::random_access_iterator<T>;

template <typename T>
inline constexpr bool is_iterable_v = std::ranges::range<T>;

// Whether every element of an iterable inherits from the same static-interface base class.
template <typename Iterable, template <typename> class TargetCRTP, typename = void>
struct is_iterable_of_static_base : std::false_type {};

template <typename Iterable, template <typename> class TargetCRTP>
struct is_iterable_of_static_base<Iterable,
                                  TargetCRTP,
                                  std::enable_if_t<std::ranges::range<Iterable> &&
                                                   is_crtp_of<std::ranges::range_value_t<Iterable>, TargetCRTP>::value>>
  : std::true_type {};

// ---------------------------------------------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------------------------------------------

// Marks the parameters a function does not read, so that `-Wunused-parameter` stays quiet without naming
// them `[[maybe_unused]]` at every call site.
template <typename... Args>
constexpr void ignore_parameters(Args&&...) noexcept {}

// The number of samples in a flat, row-major buffer of `n_features` values per sample.
template <std::random_access_iterator Iterator>
std::size_t get_n_samples(const Iterator& first, const Iterator& last, std::size_t n_features) {
    const auto n_elements = static_cast<std::size_t>(std::distance(first, last));

    assert(n_features != 0 && "The number of features must be at least one.");
    assert(n_elements % n_features == 0 &&
           "Input data missing values or wrong number of features specified.\n");

    return n_elements / n_features;
}

// `input` reordered so that position `i` holds `input[indices[i]]`. The two containers must be the same
// length.
template <sample_index_range IndicesContainer, std::ranges::random_access_range InputContainer>
InputContainer permutation_from_indices(const IndicesContainer& indices, const InputContainer& input) {
    if (std::ranges::size(input) != std::ranges::size(indices)) {
        throw std::invalid_argument("The number of elements in the input and indices datastruct must match.");
    }
    auto permuted = InputContainer(std::ranges::size(input));

    auto output_it = permuted.begin();
    for (const auto index : indices) {
        *output_it++ = input[static_cast<std::size_t>(index)];
    }
    return permuted;
}

// `flattened_matrix` with its rows reordered by `indices`, one row of `n_features` values at a time.
template <sample_index_range IndicesContainer, std::ranges::random_access_range InputContainer>
InputContainer remap_ranges_from_indices(const IndicesContainer& indices,
                                         const InputContainer&   flattened_matrix,
                                         std::size_t             n_features) {
    if (std::ranges::size(flattened_matrix) / n_features != std::ranges::size(indices)) {
        throw std::invalid_argument("The number of elements in the flattened_matrix and indices datastruct must match. "
                                    "The flattened_matrix size or the "
                                    "n_features you provided is wrong.");
    }
    // The source is read from the original buffer and written to the copy, so overlapping indices are
    // harmless.
    auto remapped = flattened_matrix;

    for (std::size_t position = 0; position < std::ranges::size(indices); ++position) {
        const auto source_row = static_cast<std::size_t>(indices[position]);
        if (source_row == position) {
            continue;
        }
        const auto source_first = flattened_matrix.begin() + static_cast<std::ptrdiff_t>(source_row * n_features);
        std::copy_n(source_first,
                    n_features,
                    remapped.begin() + static_cast<std::ptrdiff_t>(position * n_features));
    }
    return remapped;
}

}  // namespace ffcl::common
