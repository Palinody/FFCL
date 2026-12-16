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
#include <string>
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
        std::is_base_of_v<std::random_access_iterator_tag, typename std::iterator_traits<T>::iterator_category>;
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

// The index capabilities the algorithms are written against. They are detected structurally, so any
// type with the right members models one without inheriting from anything: a user indexer only has to
// provide the operations its algorithm calls. C++17 has no concepts, so each capability is a `void_t`
// trait plus a `static_assert` at the entry point; the C++23 branch spells the same signatures as
// concepts.

// A tree index: what the traversers traverse. It names its index, data and iterator types and offers the
// sample count, the feature count, the root and the feature ranges.
template <typename Indexer, typename = void>
struct is_tree_index : std::false_type {};

template <typename Indexer>
struct is_tree_index<Indexer,
                     std::void_t<typename Indexer::IndexType,
                                 typename Indexer::DataType,
                                 typename Indexer::IndicesIteratorType,
                                 typename Indexer::SamplesIteratorType,
                                 typename Indexer::NodePtr,
                                 decltype(std::declval<const Indexer&>().n_samples()),
                                 decltype(std::declval<const Indexer&>().n_features()),
                                 decltype(std::declval<const Indexer&>().root()),
                                 decltype(std::declval<const Indexer&>().features_range_first(std::size_t{})),
                                 decltype(std::declval<const Indexer&>().features_range_last(std::size_t{}))>>
  : std::true_type {};

template <typename Indexer>
inline constexpr bool is_tree_index_v = is_tree_index<Indexer>::value;

// The visitor a radius query is probed with: it is called with a sample index and returns whether the
// query stops.
template <typename IndexType>
struct RadiusProbe {
    bool operator()(const IndexType&) const {
        return false;
    }
};

// The visitor a k-nearest query is probed with: it is called with a sample index and its squared
// distance, and returns whether the query stops.
template <typename IndexType>
struct KnnProbe {
    bool operator()(const IndexType&, double) const {
        return false;
    }
};

// A radius index: a sample range plus `range_search(query_first, query_last, radius, output)`, which
// calls `output(sample_index)` for every sample strictly within `radius` of the query and stops as soon
// as `output` returns true. This is all DBSCAN needs.
template <typename Indexer, typename = void>
struct is_radius_index : std::false_type {};

template <typename Indexer>
struct is_radius_index<Indexer,
                       std::void_t<typename Indexer::IndexType,
                                   typename Indexer::DataType,
                                   typename Indexer::SamplesIteratorType,
                                   decltype(std::declval<const Indexer&>().n_samples()),
                                   decltype(std::declval<const Indexer&>().n_features()),
                                   decltype(std::declval<const Indexer&>().features_range_first(std::size_t{})),
                                   decltype(std::declval<const Indexer&>().features_range_last(std::size_t{})),
                                   decltype(std::declval<const Indexer&>().range_search(
                                       std::declval<typename Indexer::SamplesIteratorType>(),
                                       std::declval<typename Indexer::SamplesIteratorType>(),
                                       std::declval<typename Indexer::DataType>(),
                                       std::declval<RadiusProbe<typename Indexer::IndexType>&>()))>> : std::true_type {
};

template <typename Indexer>
inline constexpr bool is_radius_index_v = is_radius_index<Indexer>::value;

// A k-nearest index: a structure that answers `k_nearest_neighbors(query_first, query_last, k, output)`,
// calling `output(sample_index, squared_distance)` closest first and stopping as soon as `output`
// returns true. This is what HDBSCAN needs for its core distances, so a structure without it is rejected
// at compile time instead of falling back to a slower path. It does not imply `is_tree_index`: the
// traversal that needs the tree structure is a separate requirement.
template <typename Indexer, typename = void>
struct has_knn_search : std::false_type {};

template <typename Indexer>
struct has_knn_search<Indexer,
                      std::void_t<decltype(std::declval<const Indexer&>().k_nearest_neighbors(
                          std::declval<typename Indexer::SamplesIteratorType>(),
                          std::declval<typename Indexer::SamplesIteratorType>(),
                          std::size_t{},
                          std::declval<KnnProbe<typename Indexer::IndexType>&>()))>> : std::true_type {};

template <typename Indexer>
struct is_knn_index : has_knn_search<Indexer> {};

template <typename Indexer>
inline constexpr bool is_knn_index_v = is_knn_index<Indexer>::value;

// A grid index: a radius index that owns a sparse grid and its cell adjacency. DBSCAN dispatches to the
// specialised grid strategy for it and to the indexer-generic one for everything else.
template <typename Indexer, typename = void>
struct is_grid_index : std::false_type {};

template <typename Indexer>
struct is_grid_index<Indexer,
                     std::void_t<typename Indexer::GridType,
                                 typename Indexer::AdjacencyType,
                                 typename Indexer::StencilType,
                                 decltype(std::declval<const Indexer&>().grid()),
                                 decltype(std::declval<const Indexer&>().adjacency())>> : std::true_type {};

template <typename Indexer>
inline constexpr bool is_grid_index_v = is_grid_index<Indexer>::value;

// A tree index that can also report the order its leaves visit the samples in. The range holds exactly
// the samples the index covers, so it is empty for an index over no sample, and shorter than `n_samples()`
// for an index over a subset. The DBSCAN phases use it to keep consecutive queries spatially close and to
// cluster only the indexed samples; an index without it covers the whole dataset and is walked in index
// order instead.
template <typename Indexer, typename = void>
struct has_samples_in_tree_order : std::false_type {};

template <typename Indexer>
struct has_samples_in_tree_order<Indexer, std::void_t<decltype(std::declval<const Indexer&>().samples_in_tree_order())>>
  : std::true_type {};

template <typename Indexer>
inline constexpr bool has_samples_in_tree_order_v = has_samples_in_tree_order<Indexer>::value;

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

// The number of samples of a flat range of `n_features` values per sample, after checking the shape:
// throws std::invalid_argument when `n_features` is zero or does not divide the number of values. Every
// public entry point that takes `(first, last, n_features)` calls it before anything divides by
// `n_features`. It is a shape check, so it does not depend on FFCL_VALIDATE_INPUT.
template <typename DataIterator>
std::size_t validate_sample_shape(const DataIterator& data_range_first,
                                  const DataIterator& data_range_last,
                                  std::size_t         n_features) {
    const auto n_values = static_cast<std::size_t>(std::distance(data_range_first, data_range_last));

    if (n_features == 0 || n_values % n_features != 0) {
        throw std::invalid_argument("FFCL: n_features must be positive and divide the number of values (" +
                                    std::to_string(n_values) + " values, " + std::to_string(n_features) +
                                    " features).");
    }
    return n_values / n_features;
}

}  // namespace ffcl::common
