#pragma once

#include "ffcl/common/Utils.hpp"

#include "ffcl/datastruct/bounds/BoxDistances.hpp"
#include "ffcl/datastruct/bounds/segment/StaticSegment.hpp"

#include <cmath>
#include <cstddef>  // std::size_t

namespace ffcl::datastruct::bounds {

// A read-only window onto one node's box inside the tree's flat segment array.
//
// The tree keeps every node's [lower, upper] pair per feature in one contiguous array, so a node only
// has to hold where its own `n_features` segments start. That is a pointer and a length: 16 bytes,
// against the two separately allocated vectors an AABBWithCentroid would cost per node.
template <typename Segment>
class AABBSegmentsView {
  public:
    static_assert(common::is_crtp_of<Segment, segment::StaticSegment>::value,
                  "Provided a Segment that does not inherit from segment::StaticSegment<Derived>");

    using SegmentType = Segment;
    using ValueType   = typename SegmentType::ValueType;

    AABBSegmentsView() = default;

    AABBSegmentsView(const SegmentType* segments, std::size_t n_features)
      : segments_{segments}
      , n_features_{n_features} {}

    auto n_features() const -> std::size_t {
        return n_features_;
    }

    auto segment_at(std::size_t feature_index) const -> const SegmentType& {
        return segments_[feature_index];
    }

    auto segments_begin() const -> const SegmentType* {
        return segments_;
    }

    auto segments_end() const -> const SegmentType* {
        return segments_ + n_features_;
    }

    auto lower_bound(std::size_t feature_index) const -> ValueType {
        return segments_[feature_index].lower_bound();
    }

    auto upper_bound(std::size_t feature_index) const -> ValueType {
        return segments_[feature_index].upper_bound();
    }

    // Length of the box diagonal. `box_diameter` takes the square root, so the value is truncated to the
    // feature type here; an integral box reports whole units.
    auto diameter() const -> ValueType {
        return static_cast<ValueType>(box_diameter(*this));
    }

    // Squared distance between the two boxes: zero where they overlap on a feature, the squared gap
    // otherwise. Squared because every caller only compares distances.
    template <typename OtherSegment>
    auto squared_min_distance(const AABBSegmentsView<OtherSegment>& other) const -> ValueType {
        return box_squared_min_distance(*this, other);
    }

    // Squared distance from a point to the box.
    template <typename FeaturesIterator>
    auto squared_min_distance(const FeaturesIterator& features_range_first,
                              const FeaturesIterator& features_range_last) const -> ValueType {
        return box_squared_min_distance(features_range_first, features_range_last, *this);
    }

    const SegmentType* segments_   = nullptr;
    std::size_t        n_features_ = 0;
};

}  // namespace ffcl::datastruct::bounds
