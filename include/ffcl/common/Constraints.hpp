#pragma once

// What every FFCL interface accepts, stated as a concept so that it is checked where the user instantiates
// the interface instead of being asserted after the fact.
//
// The rules come from reading what the implementations actually do:
//
//  - Feature values are arithmetic types other than `bool`. The distances are Euclidean for floating point
//    features, Manhattan for signed integral ones and the unsigned Manhattan distance for unsigned ones.
//  - The KD-tree and its nearest-neighbour searches accept floating point or signed integral features.
//    Query routing compares `|query - cut value|`, which wraps around for unsigned types.
//  - The clustering algorithms (DBSCAN, HDBSCAN, Boruvka's MSTs, k-means, k-medoids, the silhouette, the
//    single linkage and condensed cluster trees) need floating point: they take averages and square roots,
//    and they mark "no distance yet" with the type's infinity.
//  - Sample indices are unsigned integral types. The search buffers, the union-find buffer, DBSCAN and the
//    MST store them as `std::size_t`, so those interfaces require exactly `std::size_t`.
//  - Cluster labels are integral types other than `bool`.
//
// The container forms of these concepts (a samples view, an index span, a row) live in Views.hpp.

#include <concepts>
#include <cstddef>
#include <iterator>
#include <type_traits>

namespace ffcl {

// ---------------------------------------------------------------------------------------------------------------
// Element types
// ---------------------------------------------------------------------------------------------------------------

// Any arithmetic type but `bool`.
template <typename T>
concept feature_value = std::is_arithmetic_v<std::remove_cv_t<T>> && !std::same_as<std::remove_cv_t<T>, bool>;

// Features a KD-tree can index: floating point or signed integral.
template <typename T>
concept tree_feature_value = feature_value<T> && (std::floating_point<std::remove_cv_t<T>> ||
                                                  std::signed_integral<std::remove_cv_t<T>>);

// Features the clustering algorithms accept.
template <typename T>
concept floating_feature_value = std::floating_point<std::remove_cv_t<T>>;

// A sample index.
template <typename T>
concept sample_index = std::unsigned_integral<std::remove_cv_t<T>> && !std::same_as<std::remove_cv_t<T>, bool>;

// The index type the search buffers, the union-find buffer, DBSCAN and the MST are written for.
template <typename T>
concept size_index = std::same_as<std::remove_cv_t<T>, std::size_t>;

// A cluster label.
template <typename T>
concept cluster_label = std::integral<std::remove_cv_t<T>> && !std::same_as<std::remove_cv_t<T>, bool>;

// A value a squared distance or a sum of them can be formed in: arithmetic, not `bool`.
template <typename T>
concept distance_value = feature_value<T>;

// ---------------------------------------------------------------------------------------------------------------
// Iterators over the caller's buffers
// ---------------------------------------------------------------------------------------------------------------

// The value type an iterator or a range yields, without the reference and the cv qualifiers.
template <typename T>
using value_type_t = std::remove_cv_t<std::remove_reference_t<std::iter_reference_t<T>>>;

// Samples are a flat row-major buffer reached through a random access iterator. Every distance kernel
// indexes `first[sample * n_features + feature]`, so random access is the requirement, not just iteration.
template <typename It>
concept samples_iterator = std::random_access_iterator<It> && feature_value<std::iter_value_t<It>>;

template <typename It>
concept tree_samples_iterator = samples_iterator<It> && tree_feature_value<std::iter_value_t<It>>;

template <typename It>
concept floating_samples_iterator = samples_iterator<It> && floating_feature_value<std::iter_value_t<It>>;

// One sample's features, read through an iterator pair.
template <typename It>
concept features_iterator = std::random_access_iterator<It> && feature_value<std::iter_value_t<It>>;

template <typename It>
concept floating_features_iterator = features_iterator<It> && floating_feature_value<std::iter_value_t<It>>;

// The Manhattan distance subtracts the two features, so it needs a signed type: floating point or signed
// integral. The unsigned form compares before it subtracts instead.
template <typename It>
concept signed_features_iterator = features_iterator<It> && std::is_signed_v<std::iter_value_t<It>>;

template <typename It>
concept unsigned_features_iterator = features_iterator<It> && std::unsigned_integral<std::iter_value_t<It>>;

template <typename It>
concept integral_features_iterator = features_iterator<It> && std::integral<std::iter_value_t<It>>;

// Index arrays are random access ranges of sample indices. A tree build reorders them, so a tree needs
// them writable.
template <typename It>
concept indices_iterator = std::random_access_iterator<It> && sample_index<std::iter_value_t<It>>;

template <typename It>
concept mutable_indices_iterator = indices_iterator<It> && std::indirectly_writable<It, std::iter_value_t<It>>;

template <typename It>
concept size_indices_iterator = indices_iterator<It> && size_index<std::iter_value_t<It>>;

// Cluster labels, read through an iterator pair.
template <typename It>
concept cluster_labels_iterator = std::random_access_iterator<It> && cluster_label<std::iter_value_t<It>>;

// The same pairs, as ranges. A range that is only forward-iterable is enough wherever the code walks it
// once; the distance kernels need random access, which the iterator concepts above state.
template <typename R>
concept feature_range = std::ranges::forward_range<R> && feature_value<std::ranges::range_value_t<R>>;

template <typename R>
concept floating_feature_range = feature_range<R> && floating_feature_value<std::ranges::range_value_t<R>>;

template <typename R>
concept sample_index_range = std::ranges::forward_range<R> && sample_index<std::ranges::range_value_t<R>>;

template <typename R>
concept cluster_label_range = std::ranges::forward_range<R> && cluster_label<std::ranges::range_value_t<R>>;

// A range whose size is known in constant time, which the loops that preallocate depend on.
template <typename R>
concept sized_feature_range = std::ranges::sized_range<R> && feature_range<R>;

}  // namespace ffcl
