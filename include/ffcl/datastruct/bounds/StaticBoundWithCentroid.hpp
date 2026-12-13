#pragma once

#include <cstddef>
#include <iterator>
#include <optional>
#include <type_traits>
#include <vector>

#include "ffcl/common/math/heuristics/Distances.hpp"

namespace ffcl::datastruct::bounds {

template <class DerivedClass>
struct StaticBoundWithCentroid {
    template <typename DerivedType = DerivedClass>
    constexpr auto diameter() const;

    template <typename DerivedType = DerivedClass>
    auto n_features() const;

    template <typename FeaturesIterator, typename DerivedType = DerivedClass>
    constexpr bool is_in_bounds(const FeaturesIterator& features_range_first,
                                const FeaturesIterator& features_range_last) const;

    template <typename FeaturesIterator, typename DerivedType = DerivedClass>
    constexpr auto distance_to_centroid(const FeaturesIterator& features_range_first,
                                        const FeaturesIterator& features_range_last) const;

    template <typename FeaturesIterator, typename DerivedType = DerivedClass>
    constexpr auto compute_distance_to_centroid_if_within_bounds(const FeaturesIterator& features_range_first,
                                                                 const FeaturesIterator& features_range_last) const;

    // Squared distance to the centroid. The search buffers rank candidates by it, so that a candidate
    // outside the bound is rejected before any square root is taken.
    template <typename FeaturesIterator, typename DerivedType = DerivedClass>
    constexpr auto squared_distance_to_centroid(const FeaturesIterator& features_range_first,
                                                const FeaturesIterator& features_range_last) const;

    // The same distance with the number of features fixed at compile time, for the leaf scans that know
    // it once per leaf: the run-time dispatch then leaves the per-candidate loop. Zero means "decided at
    // run time", the convention the feature vectors use.
    template <std::size_t NFeatures, typename FeaturesIterator, typename DerivedType = DerivedClass>
    constexpr auto squared_distance_to_centroid_n(const FeaturesIterator& features_range_first) const;

    // The same, with the centroid iterator already in hand. The leaf scans hoist it out of their inner
    // loop: the buffer writes members of the same object the bound lives in, so the compiler cannot tell
    // the centroid pointer apart from them and reloads it for every candidate otherwise.
    template <std::size_t NFeatures,
              typename FeaturesIterator,
              typename CentroidIterator,
              typename DerivedType = DerivedClass>
    constexpr auto squared_distance_to_centroid_n(const FeaturesIterator& features_range_first,
                                                  const CentroidIterator& centroid_first) const;

    // Whether a squared distance falls inside the bound. A bound that only carries a centroid (the
    // unbounded balls of the k-nearest-neighbours queries) accepts everything.
    template <typename SquaredType, typename DerivedType = DerivedClass>
    constexpr bool is_within_squared_bounds(const SquaredType& squared_distance) const;

    template <typename DerivedType = DerivedClass>
    constexpr auto centroid_to_furthest_bound_distance() const;

    template <typename DerivedType = DerivedClass>
    constexpr auto centroid_to_bound_distance(std::size_t feature_index) const;

    template <typename DerivedType = DerivedClass>
    auto centroid() const;

    template <typename DerivedType = DerivedClass>
    constexpr auto centroid_begin() const;

    template <typename DerivedType = DerivedClass>
    constexpr auto centroid_end() const;
};

template <class DerivedClass>
template <typename DerivedType>
constexpr auto StaticBoundWithCentroid<DerivedClass>::diameter() const {
    return static_cast<const DerivedType*>(this)->diameter_impl();
}

template <class DerivedClass>
template <typename DerivedType>
auto StaticBoundWithCentroid<DerivedClass>::n_features() const {
    return static_cast<const DerivedType*>(this)->n_features_impl();
}

template <class DerivedClass>
template <typename FeaturesIterator, typename DerivedType>
constexpr bool StaticBoundWithCentroid<DerivedClass>::is_in_bounds(const FeaturesIterator& features_range_first,
                                                                   const FeaturesIterator& features_range_last) const {
    return static_cast<const DerivedType*>(this)->is_in_bounds_impl(features_range_first, features_range_last);
}

template <class DerivedClass>
template <typename FeaturesIterator, typename DerivedType>
constexpr auto StaticBoundWithCentroid<DerivedClass>::distance_to_centroid(
    const FeaturesIterator& features_range_first,
    const FeaturesIterator& features_range_last) const {
    return static_cast<const DerivedType*>(this)->distance_to_centroid_impl(features_range_first, features_range_last);
}

template <class DerivedClass>
template <typename FeaturesIterator, typename DerivedType>
constexpr auto StaticBoundWithCentroid<DerivedClass>::squared_distance_to_centroid(
    const FeaturesIterator& features_range_first,
    const FeaturesIterator& features_range_last) const {
    return static_cast<const DerivedType*>(this)->squared_distance_to_centroid_impl(features_range_first,
                                                                                    features_range_last);
}

template <class DerivedClass>
template <std::size_t NFeatures, typename FeaturesIterator, typename DerivedType>
constexpr auto StaticBoundWithCentroid<DerivedClass>::squared_distance_to_centroid_n(
    const FeaturesIterator& features_range_first) const {
    using ValueType = typename std::iterator_traits<FeaturesIterator>::value_type;

    if constexpr (NFeatures == 0) {
        const auto n_features = static_cast<std::ptrdiff_t>(static_cast<const DerivedType*>(this)->n_features());
        return static_cast<const DerivedType*>(this)->squared_distance_to_centroid_impl(
            features_range_first,
            features_range_first + n_features);

    } else {
        return common::math::heuristics::squared_auto_distance_n<NFeatures, ValueType>(features_range_first,
                                                                                       centroid_begin());
    }
}

template <class DerivedClass>
template <std::size_t NFeatures, typename FeaturesIterator, typename CentroidIterator, typename DerivedType>
constexpr auto StaticBoundWithCentroid<DerivedClass>::squared_distance_to_centroid_n(
    const FeaturesIterator& features_range_first,
    const CentroidIterator& centroid_first) const {
    using ValueType = typename std::iterator_traits<FeaturesIterator>::value_type;

    if constexpr (NFeatures == 0) {
        common::ignore_parameters(centroid_first);
        return squared_distance_to_centroid_n<NFeatures>(features_range_first);

    } else {
        return common::math::heuristics::squared_auto_distance_n<NFeatures, ValueType>(features_range_first,
                                                                                       centroid_first);
    }
}

template <class DerivedClass>
template <typename SquaredType, typename DerivedType>
constexpr bool StaticBoundWithCentroid<DerivedClass>::is_within_squared_bounds(
    const SquaredType& squared_distance) const {
    return static_cast<const DerivedType*>(this)->is_within_squared_bounds_impl(squared_distance);
}

template <class DerivedClass>
template <typename FeaturesIterator, typename DerivedType>
constexpr auto StaticBoundWithCentroid<DerivedClass>::compute_distance_to_centroid_if_within_bounds(
    const FeaturesIterator& features_range_first,
    const FeaturesIterator& features_range_last) const {
    return static_cast<const DerivedType*>(this)->compute_distance_to_centroid_if_within_bounds_impl(
        features_range_first,
        features_range_last);
}

template <class DerivedClass>
template <typename DerivedType>
constexpr auto StaticBoundWithCentroid<DerivedClass>::centroid_to_furthest_bound_distance() const {
    return static_cast<const DerivedType*>(this)->centroid_to_furthest_bound_distance_impl();
}

template <class DerivedClass>
template <typename DerivedType>
constexpr auto StaticBoundWithCentroid<DerivedClass>::centroid_to_bound_distance(std::size_t feature_index) const {
    return static_cast<const DerivedType*>(this)->centroid_to_bound_distance_impl(feature_index);
}

template <class DerivedClass>
template <typename DerivedType>
auto StaticBoundWithCentroid<DerivedClass>::centroid() const {
    return static_cast<const DerivedType*>(this)->centroid_impl();
}

template <class DerivedClass>
template <typename DerivedType>
constexpr auto StaticBoundWithCentroid<DerivedClass>::centroid_begin() const {
    return static_cast<const DerivedType*>(this)->centroid_begin_impl();
}

template <class DerivedClass>
template <typename DerivedType>
constexpr auto StaticBoundWithCentroid<DerivedClass>::centroid_end() const {
    return static_cast<const DerivedType*>(this)->centroid_end_impl();
}

// Whether a bound restricts which samples belong to a query - a ball of radius r - as opposed to a
// bound that only carries a centroid and leaves the stopping decision to the buffer's capacity, as
// the unbounded balls used by the k-nearest-neighbours queries do. The tree picks its pruning rule
// from this: a distance-bounded query prunes by its bound, a capacity-bounded one by its k-th
// distance.
template <typename Bound>
struct is_distance_bounded : std::false_type {};

}  // namespace ffcl::datastruct::bounds