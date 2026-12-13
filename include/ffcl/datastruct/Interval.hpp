#pragma once

#include "ffcl/common/Utils.hpp"

#include "ffcl/common/math/statistics/Statistics.hpp"

#include "ffcl/datastruct/bounds/AABBWithCentroid.hpp"
#include "ffcl/datastruct/bounds/segment/LowerBoundAndUpperBound.hpp"

#include <cmath>
#include <cstddef>  // std::size_t
#include <limits>
#include <vector>

namespace ffcl::datastruct {

// The tight segment of one feature over a selection of samples.
//
// `sample_of(position)` maps a position in the selection to a sample index, so the same scan serves the
// whole array and a range of indices (see `statistics::PositionIsIndex` and
// `statistics::PositionThroughIndices`). It widens `segment` in place: the midpoint split calls this for
// every node, and returning a fresh vector here made the tree build 18% slower.
template <typename SamplesIterator,
          typename PositionToSample,
          typename Segment =
              bounds::segment::LowerBoundAndUpperBound<typename std::iterator_traits<SamplesIterator>::value_type>>
void widen_tight_segment(Segment&                segment,
                         const SamplesIterator&  samples_range_first,
                         std::size_t             n_positions,
                         std::size_t             n_features,
                         std::size_t             feature_index,
                         const PositionToSample& sample_of) {
    for (std::size_t position = 0; position < n_positions; ++position) {
        const auto candidate = samples_range_first[sample_of(position) * n_features + feature_index];

        if (candidate < segment.lower_bound()) {
            segment.update_lower_bound(candidate);
        }
        if (candidate > segment.upper_bound()) {
            segment.update_upper_bound(candidate);
        }
    }
}

template <typename SamplesIterator,
          typename Segment =
              bounds::segment::LowerBoundAndUpperBound<typename std::iterator_traits<SamplesIterator>::value_type>>
auto make_tight_segment(const SamplesIterator& samples_range_first,
                        const SamplesIterator& samples_range_last,
                        std::size_t            n_features    = 1,
                        std::size_t            feature_index = 0) {
    using DataType = typename std::iterator_traits<SamplesIterator>::value_type;

    const std::size_t n_samples = common::get_n_samples(samples_range_first, samples_range_last, n_features);

    auto segment = Segment{std::numeric_limits<DataType>::max(), std::numeric_limits<DataType>::lowest()};

    widen_tight_segment(segment,
                        samples_range_first,
                        n_samples,
                        n_features,
                        feature_index,
                        common::math::statistics::PositionIsIndex{});

    return segment;
}

template <typename IndicesIterator,
          typename SamplesIterator,
          typename Segment =
              bounds::segment::LowerBoundAndUpperBound<typename std::iterator_traits<SamplesIterator>::value_type>>
auto make_tight_segment(const IndicesIterator& indices_range_first,
                        const IndicesIterator& indices_range_last,
                        const SamplesIterator& samples_range_first,
                        const SamplesIterator& samples_range_last,
                        std::size_t            n_features    = 1,
                        std::size_t            feature_index = 0) {
    using DataType = typename std::iterator_traits<SamplesIterator>::value_type;

    common::ignore_parameters(samples_range_last);

    const std::size_t n_samples = std::distance(indices_range_first, indices_range_last);

    auto segment = Segment{std::numeric_limits<DataType>::max(), std::numeric_limits<DataType>::lowest()};

    widen_tight_segment(segment,
                        samples_range_first,
                        n_samples,
                        n_features,
                        feature_index,
                        common::math::statistics::PositionThroughIndices<IndicesIterator>{indices_range_first});

    return segment;
}

template <typename SamplesIterator,
          typename Bound = bounds::AABBWithCentroid<
              bounds::segment::LowerBoundAndUpperBound<typename std::iterator_traits<SamplesIterator>::value_type>>,
          typename PositionToSample>
auto make_tight_bound_from(const SamplesIterator&  samples_range_first,
                           std::size_t             n_positions,
                           std::size_t             n_features,
                           const PositionToSample& sample_of) -> Bound {
    using DataType    = typename std::iterator_traits<SamplesIterator>::value_type;
    using SegmentType = typename Bound::SegmentType;

    // min max elements per feature vector
    auto segments = std::vector<SegmentType>(
        n_features,
        SegmentType{std::numeric_limits<DataType>::max(), std::numeric_limits<DataType>::lowest()});

    for (std::size_t feature_index = 0; feature_index < n_features; ++feature_index) {
        widen_tight_segment(segments[feature_index],
                            samples_range_first,
                            n_positions,
                            n_features,
                            feature_index,
                            sample_of);
    }
    return Bound{std::move(segments)};
}

template <typename SamplesIterator,
          typename Bound = bounds::AABBWithCentroid<
              bounds::segment::LowerBoundAndUpperBound<typename std::iterator_traits<SamplesIterator>::value_type>>>
auto make_tight_bound(const SamplesIterator& samples_range_first,
                      const SamplesIterator& samples_range_last,
                      std::size_t            n_features) {
    const std::size_t n_samples = common::get_n_samples(samples_range_first, samples_range_last, n_features);

    return make_tight_bound_from<SamplesIterator, Bound>(samples_range_first,
                                                         n_samples,
                                                         n_features,
                                                         common::math::statistics::PositionIsIndex{});
}

template <typename IndicesIterator,
          typename SamplesIterator,
          typename Bound = bounds::AABBWithCentroid<
              bounds::segment::LowerBoundAndUpperBound<typename std::iterator_traits<SamplesIterator>::value_type>>>
auto make_tight_bound(const IndicesIterator& indices_range_first,
                      const IndicesIterator& indices_range_last,
                      const SamplesIterator& samples_range_first,
                      const SamplesIterator& samples_range_last,
                      std::size_t            n_features) {
    common::ignore_parameters(samples_range_last);

    const std::size_t n_samples = std::distance(indices_range_first, indices_range_last);

    return make_tight_bound_from<SamplesIterator, Bound>(
        samples_range_first,
        n_samples,
        n_features,
        common::math::statistics::PositionThroughIndices<IndicesIterator>{indices_range_first});
}

}  // namespace ffcl::datastruct