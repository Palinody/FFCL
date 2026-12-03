#pragma once

// What every FFCL interface accepts, checked at compile time.
//
// Each public class and entry point names the concept its data must satisfy, so an unsupported element
// type fails where the user instantiates it, with the concept's name in the error, instead of compiling and
// misbehaving at run time. The rules follow what the implementations actually do:
//
//  - Feature values are arithmetic types other than `bool`. The distances are Euclidean for floating point
//    features and Manhattan for integral ones.
//  - The KD-tree and its nearest-neighbour searches accept signed integral or floating point features. The
//    query routing compares `|query - cut value|`, which wraps around for unsigned types, so unsigned features
//    are rejected.
//  - The clustering algorithms (DBSCAN, HDBSCAN, Boruvka's MST, k-means, k-medoids, the silhouette, the
//    single linkage and condensed cluster trees) need floating point: they take averages and square roots,
//    and they mark "no distance yet" with `std::numeric_limits<T>::infinity()`, which is 0 for integral types.
//  - Sample indices are unsigned integral types. The search buffers, the union-find buffer, DBSCAN and the
//    MST store them as `std::size_t`, so those interfaces require exactly `std::size_t`.
//  - Cluster labels are integral types other than `bool`.

#include <concepts>
#include <cstddef>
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

// The containers these element types travel in (a samples view, an index span, a row) are checked by the concepts
// of Views.hpp: samples_view, tree_samples_view, floating_samples_view, indices_span, mutable_indices_span,
// size_indices_span and features_span.

}  // namespace ffcl
