#pragma once

// What an indexer is, as capabilities rather than as a type.
//
// An algorithm is written against the operation it needs, not against a structure: DBSCAN needs a radius
// search, HDBSCAN needs a k-nearest search. A structure models a capability by having the members below, so a
// user's own structure works without deriving from anything, and a structure that cannot answer an algorithm's
// query fails at the call site with the concept's name in the error instead of falling back to something slow.
//
//     KDTree      models `indexer`, `radius_index` and `knn_index`
//     SparseGrid  models `indexer` and `radius_index` (a grid has no k-nearest search)
//
// The three concepts are structural: no base class, no virtual call, no coupling to this library.

#include "ffcl/common/Constraints.hpp"
#include "ffcl/common/Views.hpp"

#include <concepts>
#include <cstddef>
#include <type_traits>
#include <utility>

namespace ffcl {

// What every indexer provides: the types it indexes with, the samples it indexes, and one sample's features.
// The sample range is the structure's own — a tree reorders an index array, a grid buckets the samples — so it
// is reached through `samples()` and `features()` rather than through a range the caller passes.
template <typename T>
concept indexer = requires(const T& index, std::size_t sample_index) {
    typename T::IndexType;
    typename T::DataType;
    typename T::SamplesViewType;

    requires size_index<typename T::IndexType>;
    requires floating_feature_value<typename T::DataType>;
    requires samples_view<typename T::SamplesViewType>;

    {index.n_samples()}->std::convertible_to<std::size_t>;
    {index.n_features()}->std::convertible_to<std::size_t>;
    {index.samples()}->std::same_as<const typename T::SamplesViewType&>;
    {index.features(sample_index)}->features_span;
};

// The radius search: calls `visitor(neighbour_index)` for every sample strictly within `squared_radius` of
// `sample_index`, the query sample included, and stops as soon as the visitor returns true. Returns whether it
// stopped.
//
// `squared_radius` is a `double` so that a structure whose features are `float` and one whose features are
// `double` classify a sample exactly on the radius the same way: the squared distance is rounded in the feature
// type and widened, and the radius is squared in `double`.
template <typename T>
concept radius_index = indexer<T> && requires(const T& index, std::size_t sample_index, double squared_radius) {
    {index.radius_search(sample_index, squared_radius, [](std::size_t) { return false; })}->std::same_as<bool>;
};

// The k-nearest search: calls `visitor(neighbour_index, squared_distance)` for the `k` samples nearest to
// `sample_index`, the query sample included, closest first.
template <typename T>
concept knn_index = indexer<T> && requires(const T& index, std::size_t sample_index, std::size_t k) {
    {index.k_nearest_neighbors(sample_index, k, [](std::size_t, double) {})}->std::same_as<void>;
};

}  // namespace ffcl
