#pragma once

#include "ffcl/common/math/heuristics/Distances.hpp"

#include "ffcl/datastruct/bounds/BoxDistances.hpp"

#include "ffcl/datastruct/bounds/AABB.hpp"
#include "ffcl/datastruct/bounds/AABBSegmentsView.hpp"
#include "ffcl/datastruct/bounds/AABBWithCentroid.hpp"
#include "ffcl/datastruct/bounds/Ball.hpp"
#include "ffcl/datastruct/bounds/UnboundedBall.hpp"
#include "ffcl/datastruct/bounds/segment/LowerBoundAndUpperBound.hpp"

#include "ffcl/datastruct/bounds/segment/distances/MinDistance.hpp"

#include <cmath>
#include <cstddef>
#include <iterator>
#include <type_traits>

namespace ffcl::datastruct::bounds {

// Squared variants. The dual-tree Boruvka pass only ever compares distances, so it works in squared space
// and takes the square root once per final edge instead of once per candidate.

// Two node boxes of the tree, both windows into the same flat segment array.
template <typename FirstSegment, typename SecondSegment>
constexpr auto squared_min_distance(const AABBSegmentsView<FirstSegment>&  first_view,
                                    const AABBSegmentsView<SecondSegment>& second_view) {
    return first_view.squared_min_distance(second_view);
}

// A single query point against a node box.
template <typename FeaturesIterator, typename Segment>
constexpr auto squared_min_distance(const FeaturesIterator&          features_range_first,
                                    const FeaturesIterator&          features_range_last,
                                    const AABBSegmentsView<Segment>& view) {
    return box_squared_min_distance(features_range_first, features_range_last, view);
}

template <typename FirstSegment, typename SecondSegment, std::size_t NFeatures = 0>
constexpr auto squared_min_distance(const AABBWithCentroid<FirstSegment, NFeatures>&  first_aabb_with_centroids,
                                    const AABBWithCentroid<SecondSegment, NFeatures>& second_aabb_with_centroids) {
    return box_squared_min_distance(first_aabb_with_centroids, second_aabb_with_centroids);
}

template <typename FeaturesIterator, typename Segment, std::size_t NFeatures = 0>
constexpr auto squared_min_distance(const FeaturesIterator&                     features_range_first,
                                    const FeaturesIterator&                     features_range_last,
                                    const AABBWithCentroid<Segment, NFeatures>& aabb_with_centroid) {
    return box_squared_min_distance(features_range_first, features_range_last, aabb_with_centroid);
}

template <typename FirstSegment, typename SecondSegment, std::size_t NFeatures = 0>
constexpr auto min_distance(const AABBWithCentroid<FirstSegment, NFeatures>&  first_aabb_with_centroids,
                            const AABBWithCentroid<SecondSegment, NFeatures>& second_aabb_with_centroids) {
    return std::sqrt(box_squared_min_distance(first_aabb_with_centroids, second_aabb_with_centroids));
}

template <typename FirstSegment, typename SecondSegment, std::size_t NFeatures = 0>
constexpr auto min_distance(const AABB<FirstSegment, NFeatures>&  first_aabb,
                            const AABB<SecondSegment, NFeatures>& second_aabb) {
    return std::sqrt(box_squared_min_distance(first_aabb, second_aabb));
}

template <typename FirstValue, typename SecondValue, std::size_t NFeatures = 0>
constexpr auto min_distance(const Ball<FirstValue, NFeatures>&  first_ball,
                            const Ball<SecondValue, NFeatures>& second_ball) {
    using ValueType = std::common_type_t<FirstValue, SecondValue>;

    return ball_min_distance(first_ball.centroid_begin(),
                             first_ball.centroid_end(),
                             static_cast<ValueType>(first_ball.centroid_to_furthest_bound_distance()),
                             second_ball.centroid_begin(),
                             second_ball.centroid_end(),
                             static_cast<ValueType>(second_ball.centroid_to_furthest_bound_distance()));
}

template <typename FirstFeaturesIterator, typename SecondFeaturesIterator>
constexpr auto min_distance(const BallView<FirstFeaturesIterator>&  first_ball_view,
                            const BallView<SecondFeaturesIterator>& second_ball_view) {
    using ValueType = std::common_type_t<typename std::iterator_traits<FirstFeaturesIterator>::value_type,
                                         typename std::iterator_traits<SecondFeaturesIterator>::value_type>;

    return ball_min_distance(first_ball_view.centroid_begin(),
                             first_ball_view.centroid_end(),
                             static_cast<ValueType>(first_ball_view.centroid_to_furthest_bound_distance()),
                             second_ball_view.centroid_begin(),
                             second_ball_view.centroid_end(),
                             static_cast<ValueType>(second_ball_view.centroid_to_furthest_bound_distance()));
}

template <typename FirstValue, typename SecondValue, std::size_t NFeatures = 0>
constexpr auto min_distance(const UnboundedBall<FirstValue, NFeatures>&, const UnboundedBall<SecondValue, NFeatures>&) {
    using ValueType = std::common_type_t<FirstValue, SecondValue>;

    return ValueType{};
}

// Minimum distance between a single query point and an axis-aligned bounding box.
template <typename FeaturesIterator, typename Segment, std::size_t NFeatures = 0>
constexpr auto min_distance(const FeaturesIterator&         features_range_first,
                            const FeaturesIterator&         features_range_last,
                            const AABB<Segment, NFeatures>& aabb) {
    return std::sqrt(box_squared_min_distance(features_range_first, features_range_last, aabb));
}

template <typename FeaturesIterator, typename Segment, std::size_t NFeatures = 0>
constexpr auto min_distance(const FeaturesIterator&                     features_range_first,
                            const FeaturesIterator&                     features_range_last,
                            const AABBWithCentroid<Segment, NFeatures>& aabb_with_centroid) {
    return std::sqrt(box_squared_min_distance(features_range_first, features_range_last, aabb_with_centroid));
}

template <typename FirstFeaturesIterator, typename SecondFeaturesIterator>
constexpr auto min_distance(const UnboundedBallView<FirstFeaturesIterator>&,
                            const UnboundedBallView<SecondFeaturesIterator>&) {
    using ValueType = std::common_type_t<typename std::iterator_traits<FirstFeaturesIterator>::value_type,
                                         typename std::iterator_traits<SecondFeaturesIterator>::value_type>;

    return ValueType{};
}

}  // namespace ffcl::datastruct::bounds