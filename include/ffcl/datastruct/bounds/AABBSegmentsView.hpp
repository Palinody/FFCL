#pragma once

#include "ffcl/common/Utils.hpp"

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

    // Length of the box diagonal, recomputed from the segments.
    auto diameter() const -> ValueType {
        auto squared_extent = ValueType{};

        for (std::size_t feature_index = 0; feature_index < n_features_; ++feature_index) {
            const auto extent = upper_bound(feature_index) - lower_bound(feature_index);

            squared_extent += extent * extent;
        }
        return std::sqrt(squared_extent);
    }

    // Squared distance between the two boxes: zero where they overlap on a feature, the squared gap
    // otherwise. Squared because every caller only compares distances.
    template <typename OtherSegment>
    auto squared_min_distance(const AABBSegmentsView<OtherSegment>& other) const -> ValueType {
        auto squared_distance = ValueType{};

        for (std::size_t feature_index = 0; feature_index < n_features_; ++feature_index) {
            const auto gap = segment_gap(segments_[feature_index], other.segment_at(feature_index));

            squared_distance += gap * gap;
        }
        return squared_distance;
    }

    // Squared distance from a point to the box: zero inside it, the squared gap to the closest bound
    // outside it.
    template <typename FeaturesIterator>
    auto squared_min_distance(const FeaturesIterator& features_range_first,
                              const FeaturesIterator& features_range_last) const -> ValueType {
        auto squared_distance = ValueType{};

        std::size_t feature_index = 0;
        for (auto features_it = features_range_first; features_it != features_range_last;
             ++features_it, ++feature_index) {
            const auto feature_value = static_cast<ValueType>(*features_it);
            const auto segment_lower = this->lower_bound(feature_index);
            const auto segment_upper = this->upper_bound(feature_index);

            if (feature_value < segment_lower) {
                const auto gap = segment_lower - feature_value;
                squared_distance += gap * gap;

            } else if (segment_upper < feature_value) {
                const auto gap = feature_value - segment_upper;
                squared_distance += gap * gap;
            }
        }
        return squared_distance;
    }

  private:
    template <typename FirstSegment, typename SecondSegment>
    static auto segment_gap(const FirstSegment& first_segment, const SecondSegment& second_segment) -> ValueType {
        const auto first_lower  = static_cast<ValueType>(first_segment.lower_bound());
        const auto first_upper  = static_cast<ValueType>(first_segment.upper_bound());
        const auto second_lower = static_cast<ValueType>(second_segment.lower_bound());
        const auto second_upper = static_cast<ValueType>(second_segment.upper_bound());

        if (first_upper < second_lower) {
            return second_lower - first_upper;
        }
        if (second_upper < first_lower) {
            return first_lower - second_upper;
        }
        return ValueType{};
    }

    const SegmentType* segments_   = nullptr;
    std::size_t        n_features_ = 0;
};

}  // namespace ffcl::datastruct::bounds
