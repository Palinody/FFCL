#pragma once

// The distances between boxes, written once for every box type.
//
// A box here is anything that gives its number of features and its segment per feature: `AABB`,
// `AABBWithCentroid` and `AABBSegmentsView` all do. The gap on one feature comes from the segments'
// `min_distance`, so the arithmetic is the same whether the box owns its segments or points into the
// tree's flat array.

#include "ffcl/common/Utils.hpp"

#include "ffcl/common/math/heuristics/Distances.hpp"

#include "ffcl/datastruct/bounds/segment/distances/MinDistance.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <type_traits>

namespace ffcl::datastruct::bounds {

// Squared gap between two boxes: zero where they overlap on a feature, the squared gap otherwise.
template <typename FirstBox, typename SecondBox>
constexpr auto box_squared_min_distance(const FirstBox& first_box, const SecondBox& second_box) {
    using ValueType = std::common_type_t<typename FirstBox::ValueType, typename SecondBox::ValueType>;

    auto squared_distance = ValueType{};

    for (std::size_t feature_index = 0; feature_index < first_box.n_features(); ++feature_index) {
        const auto gap = min_distance(first_box.segment_at(feature_index), second_box.segment_at(feature_index));

        squared_distance += static_cast<ValueType>(gap) * static_cast<ValueType>(gap);
    }
    return squared_distance;
}

// Squared gap between a point and a box: zero inside the box, the squared gap to the closest bound
// outside it.
template <typename FeaturesIterator, typename Box>
constexpr auto box_squared_min_distance(const FeaturesIterator& features_range_first,
                                        const FeaturesIterator& features_range_last,
                                        const Box&              box) {
    using ValueType =
        std::common_type_t<typename std::iterator_traits<FeaturesIterator>::value_type, typename Box::ValueType>;

    auto        squared_distance = ValueType{};
    std::size_t feature_index    = 0;

    for (auto features_it = features_range_first; features_it != features_range_last; ++features_it, ++feature_index) {
        const auto&     segment       = box.segment_at(feature_index);
        const ValueType feature_value = static_cast<ValueType>(*features_it);
        const ValueType lower_bound   = static_cast<ValueType>(segment.lower_bound());
        const ValueType upper_bound   = static_cast<ValueType>(segment.upper_bound());

        if (feature_value < lower_bound) {
            const auto gap = lower_bound - feature_value;
            squared_distance += gap * gap;

        } else if (upper_bound < feature_value) {
            const auto gap = feature_value - upper_bound;
            squared_distance += gap * gap;
        }
    }
    return squared_distance;
}

// Length of the box diagonal.
template <typename Box>
constexpr auto box_diameter(const Box& box) {
    using ValueType = typename Box::ValueType;

    auto squared_extent = ValueType{};

    for (std::size_t feature_index = 0; feature_index < box.n_features(); ++feature_index) {
        const auto& segment = box.segment_at(feature_index);
        const auto  extent =
            static_cast<ValueType>(segment.upper_bound()) - static_cast<ValueType>(segment.lower_bound());

        squared_extent += extent * extent;
    }
    return std::sqrt(squared_extent);
}

// The largest distance from the box's centroid to any of its bounds. The accumulator is the box's own
// value type: summing in an integer truncates every candidate to zero for a box smaller than one unit.
template <typename Box>
constexpr auto box_centroid_to_furthest_bound_distance(const Box& box) {
    using ValueType = typename Box::ValueType;

    auto furthest_distance = ValueType{};

    for (std::size_t feature_index = 0; feature_index < box.n_features(); ++feature_index) {
        const auto candidate = static_cast<ValueType>(box.segment_at(feature_index).centroid_to_bound_distance());

        if (candidate > furthest_distance) {
            furthest_distance = candidate;
        }
    }
    return furthest_distance;
}

// The smallest distance between two balls: the distance between their centroids minus both radii, and
// never negative. The two centroids are passed as separate ranges, which is what the callers have.
template <typename FirstFeaturesIterator, typename SecondFeaturesIterator, typename ValueType>
constexpr auto ball_min_distance(const FirstFeaturesIterator&  first_centroid_first,
                                 const FirstFeaturesIterator&  first_centroid_last,
                                 const ValueType&              first_radius,
                                 const SecondFeaturesIterator& second_centroid_first,
                                 const SecondFeaturesIterator& second_centroid_last,
                                 const ValueType&              second_radius) -> ValueType {
    const auto centroids_distance = common::math::heuristics::auto_distance(first_centroid_first,
                                                                            first_centroid_last,
                                                                            second_centroid_first,
                                                                            second_centroid_last);

    return std::max(ValueType{}, static_cast<ValueType>(centroids_distance) - (first_radius + second_radius));
}

// The largest d with d * d <= max(Value), for an integral Value: the largest Manhattan distance whose square the
// integral metric (the squared Manhattan distance, computed in the feature type) can hold.
template <typename Value>
constexpr auto max_integral_manhattan_diameter() -> std::uint64_t {
    static_assert(std::is_integral_v<Value>, "max_integral_manhattan_diameter: Value must be integral");

    const auto    max_value = static_cast<std::uint64_t>(std::numeric_limits<Value>::max());
    std::uint64_t root      = 0;
    for (std::uint64_t step = std::uint64_t{1} << 31; step != 0; step >>= 1) {
        if ((root + step) * (root + step) <= max_value) {
            root += step;
        }
    }
    return root;
}

// Whether every squared Manhattan distance between two points of an integral box, grown to hold the query point
// when one is given (`query_first != query_last`), fits in the feature type: every distance between the query
// and a sample of the box, and every gap between the query and a sub-box, is at most that box's Manhattan
// diameter. The extents are measured in unsigned arithmetic, which cannot overflow, and the sum stops as soon as
// it is too large. A box without a sample (a lower bound above its upper bound) fits. O(n_features).
template <typename Box, typename FeaturesIterator>
auto integral_manhattan_diameter_fits(const Box&              box,
                                      const FeaturesIterator& query_first,
                                      const FeaturesIterator& query_last) -> bool {
    using BoxValueType   = typename Box::ValueType;
    using QueryValueType = typename std::iterator_traits<FeaturesIterator>::value_type;
    using ValueType      = std::common_type_t<BoxValueType, QueryValueType>;
    using UnsignedType   = std::make_unsigned_t<ValueType>;

    static_assert(std::is_integral_v<BoxValueType> && std::is_integral_v<QueryValueType>,
                  "integral_manhattan_diameter_fits: the box and the query must be integral");

    constexpr auto kMaxDiameter =
        std::min(max_integral_manhattan_diameter<BoxValueType>(), max_integral_manhattan_diameter<QueryValueType>());

    const bool    has_query = query_first != query_last;
    auto          query_it  = query_first;
    std::uint64_t diameter  = 0;

    for (std::size_t feature_index = 0; feature_index < box.n_features(); ++feature_index) {
        const auto& segment = box.segment_at(feature_index);

        if (segment.upper_bound() < segment.lower_bound()) {
            return true;
        }
        auto lower_bound = static_cast<ValueType>(segment.lower_bound());
        auto upper_bound = static_cast<ValueType>(segment.upper_bound());

        if (has_query) {
            const auto query_value = static_cast<ValueType>(*query_it);
            ++query_it;
            lower_bound = std::min(lower_bound, query_value);
            upper_bound = std::max(upper_bound, query_value);
        }
        const auto extent =
            static_cast<std::uint64_t>(static_cast<UnsignedType>(upper_bound) - static_cast<UnsignedType>(lower_bound));
        if (extent > kMaxDiameter - diameter) {
            return false;
        }
        diameter += extent;
    }
    return true;
}

// The same test for the box alone.
template <typename Box>
auto integral_manhattan_diameter_fits(const Box& box) -> bool {
    const typename Box::ValueType* no_query = nullptr;

    return integral_manhattan_diameter_fits(box, no_query, no_query);
}

}  // namespace ffcl::datastruct::bounds
