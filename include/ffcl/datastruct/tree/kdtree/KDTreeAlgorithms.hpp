#pragma once

#include "ffcl/common/Views.hpp"
#include "ffcl/common/algorithms/Sorting.hpp"
#include "ffcl/common/math/Arithmetic.hpp"
#include "ffcl/common/math/Comparison.hpp"
#include "ffcl/common/math/random/Distributions.hpp"
#include "ffcl/common/math/random/Sampling.hpp"
#include "ffcl/common/math/statistics/Statistics.hpp"
#include "ffcl/datastruct/bounds/Box.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <vector>

namespace ffcl::datastruct::kdtree::algorithms {

// How a node's indices are split. Every span is a window into the node's own index span:
//  - `left` holds the samples routed left, the pivot included as its last element (so the leaves cover every
//    sample exactly once);
//  - `pivot` is the one-element window of the pivot;
//  - `right` holds the samples routed right, every key strictly greater than the pivot's.
// `pivot_position` is the pivot's position in the node's index span.
template <typename IndexType>
struct Split {
    std::size_t          pivot_position;
    std::span<IndexType> left;
    std::span<IndexType> pivot;
    std::span<IndexType> right;
};

// The feature with the largest extent of the box. An empty `feature_mask` makes every feature a candidate.
template <bounds::box_range Box>
std::size_t select_longest_axis(const Box& box, std::span<const std::size_t> feature_mask = {}) {
    const auto range_of = [&](std::size_t feature_index) {
        return common::abs(box[feature_index].upper_bound() - box[feature_index].lower_bound());
    };
    const auto n_candidates = feature_mask.empty() ? std::ranges::size(box) : feature_mask.size();
    const auto candidate_of = [&](std::size_t position) {
        return feature_mask.empty() ? position : feature_mask[position];
    };
    // Start from the first candidate rather than from zero, so a box with no extent at all still returns a
    // feature the mask allows instead of feature 0.
    std::size_t argmax_feature_index = candidate_of(0);
    auto        max_range            = range_of(argmax_feature_index);

    for (std::size_t position = 1; position < n_candidates; ++position) {
        const auto feature_index = candidate_of(position);
        const auto range         = range_of(feature_index);
        // strict, so ties keep the first candidate, the same choice `std::max_element` made
        if (range > max_range) {
            max_range            = range;
            argmax_feature_index = feature_index;
        }
    }
    return argmax_feature_index;
}

// Longest axis of the tight box around exactly the two samples `indices` lists, without building the box. An
// empty `feature_mask` makes every feature a candidate.
template <indices_span Indices, samples_view Samples>
std::size_t select_longest_axis_of_two_samples(const Indices&               indices,
                                               const Samples&               samples,
                                               std::span<const std::size_t> feature_mask) {
    const auto first_sample  = row(samples, static_cast<std::size_t>(indices[0]));
    const auto second_sample = row(samples, static_cast<std::size_t>(indices[1]));

    // the same comparison `select_longest_axis` makes on a box built from these two samples
    const auto range_of = [&](std::size_t feature_index) {
        const auto lower_bound = std::min(first_sample[feature_index], second_sample[feature_index]);
        const auto upper_bound = std::max(first_sample[feature_index], second_sample[feature_index]);

        return common::abs(lower_bound - upper_bound);
    };
    const auto n_candidates = feature_mask.empty() ? n_features(samples) : feature_mask.size();
    const auto candidate_of = [&](std::size_t position) {
        return feature_mask.empty() ? position : feature_mask[position];
    };
    std::size_t argmax_feature_index = candidate_of(0);
    auto        max_range            = range_of(argmax_feature_index);

    for (std::size_t position = 1; position < n_candidates; ++position) {
        const auto feature_index = candidate_of(position);
        const auto range         = range_of(feature_index);

        if (range > max_range) {
            max_range            = range;
            argmax_feature_index = feature_index;
        }
    }
    return argmax_feature_index;
}

// The feature of largest variance over a random sample (a fraction `n_samples_rate` of the node). An empty
// `feature_mask` makes every feature a candidate.
template <indices_span Indices, samples_view Samples>
std::size_t select_largest_variance_axis(const Indices&               indices,
                                         const Samples&               samples,
                                         double                       n_samples_rate,
                                         std::span<const std::size_t> feature_mask = {}) {
    assert(n_samples_rate >= 0 && n_samples_rate <= 1);

    constexpr auto kNFeatures = static_n_features_v<Samples>;

    const std::size_t n_node_samples   = indices.size();
    const std::size_t n_features_value = n_features(samples);

    // the number of samples drawn, as a fraction of the node
    const std::size_t n_choices = static_cast<std::size_t>(n_samples_rate * static_cast<double>(n_node_samples));

    // the variance is estimated from the draws only when there are more than two of them
    if (n_choices > 2 && feature_mask.empty()) {
        // Sample in place: draw positions uniformly from the node and accumulate the per-feature sums directly.
        // With a static feature count the sums live in a `std::array`.
        auto sum_per_feature         = make_features_array<double, kNFeatures>(n_features_value);
        auto squared_sum_per_feature = make_features_array<double, kNFeatures>(n_features_value);

        for (std::size_t choice_index = 0; choice_index < n_choices; ++choice_index) {
            const auto sample_index = static_cast<std::size_t>(
                indices[common::math::random::uniform_distribution<std::size_t>(0, n_node_samples - 1)()]);

            const auto sample = row(samples, sample_index);

            for (std::size_t feature_index = 0; feature_index < n_features_value; ++feature_index) {
                const auto value = static_cast<double>(sample[feature_index]);
                sum_per_feature[feature_index] += value;
                squared_sum_per_feature[feature_index] += value * value;
            }
        }
        // the variance of a sample of size m is E[x^2] - E[x]^2; the m / (m - 1) correction is a common
        // positive factor for every feature, so it cannot change the argmax
        std::size_t argmax_feature_index = 0;
        auto        max_variance         = std::numeric_limits<double>::lowest();

        const auto n_choices_as_double = static_cast<double>(n_choices);

        for (std::size_t feature_index = 0; feature_index < n_features_value; ++feature_index) {
            const auto mean     = sum_per_feature[feature_index] / n_choices_as_double;
            const auto variance = squared_sum_per_feature[feature_index] / n_choices_as_double - mean * mean;

            if (variance > max_variance) {
                max_variance         = variance;
                argmax_feature_index = feature_index;
            }
        }
        return argmax_feature_index;
    }
    // otherwise the variance is computed on at least three samples when the node has them
    if (n_choices > 2 || n_node_samples > 2) {
        const auto n_selected     = n_choices > 2 ? n_choices : std::size_t{3};
        const auto random_indices = common::math::random::select_n_elements(indices, n_selected);
        const auto random_span    = std::span<const typename decltype(random_indices)::value_type>(random_indices);

        if (feature_mask.empty()) {
            return common::math::statistics::argmax_variance_per_feature(random_span, samples);
        }
        return common::math::statistics::argmax_variance_per_feature(random_span, samples, feature_mask);
    }
    // two samples: the axis of largest spread between them
    if (n_node_samples == 2) {
        return select_longest_axis_of_two_samples(indices, samples, feature_mask);
    }
    // one sample: a random axis among the candidates
    if (feature_mask.empty()) {
        return common::math::random::uniform_distribution<std::size_t>(0, n_features_value - 1)();
    }
    return feature_mask[common::math::random::uniform_distribution<std::size_t>(0, feature_mask.size() - 1)()];
}

// Which selector `quickselect_median` uses. Both produce the same pivot convention (the pivot is the leftmost
// key equal to the median, it is the last element of the left range, and every key on the right is greater
// or equal), so the tree they build is the same; only the time to build it differs.
//
// Measured on this machine with g++ 16, pinned to one core:
//
//  - one median selection over 10 000 indices with 2 features, 2 000 repetitions, shuffled input between
//    repetitions: fat-pivot 115 to 119 us, `std::nth_element` 82 to 85 us, so introselect is 1.37 to 1.41
//    times faster;
//  - the full tree build with the median split rule, 10 000 samples, leaf sqrt(n)/3, depth 4*log2(n),
//    median of 15 builds, best of 5 rounds, geometric mean over the seven 2-D datasets: fat-pivot 1.5%
//    slower (fat/nth 1.015), and 1.0% slower over the seven 3-D datasets (fat/nth 1.010).
//
// Under g++ 11.4 the selection benchmark gives 94 to 95 us against 81 to 82 us, and the full 2-D build is a
// wash (fat/nth 1.002). `std::nth_element` therefore wins on both toolchains and is the default; flipping
// this constant is the whole change if a later one reverses it.
enum class MedianSelector { fat_pivot, nth_element };

inline constexpr MedianSelector kMedianSelector = MedianSelector::nth_element;

// The median split through `std::nth_element` (introselect), followed by one partition pass that gathers the
// keys equal to the median beside it. The gather is what keeps the convention above: without it the pivot
// would be the k-th element itself and the equal keys would be spread over both children.
template <mutable_indices_span Indices, samples_view Samples>
auto nth_element_median(const Indices& indices, const Samples& samples, std::size_t feature_index)
    -> Split<typename Indices::element_type> {
    assert(feature_index < n_features(samples));
    assert(!indices.empty());

    // the median index uses left rounding for ranges of sizes that are even
    const std::size_t median_index = (indices.size() - 1) / 2;

    const auto value_at = [&](const auto index) {
        return element(samples, static_cast<std::size_t>(index), feature_index);
    };

    std::nth_element(indices.begin(),
                     indices.begin() + median_index,
                     indices.end(),
                     [&](const auto lhs, const auto rhs) { return value_at(lhs) < value_at(rhs); });
    // move the keys equal to the median to the end of the left part, so that the pivot is the leftmost of them
    // and the right range starts after the ones that were already there
    const auto median_value = value_at(indices[median_index]);

    const auto equal_range_first =
        std::partition(indices.begin(), indices.begin() + median_index, [&](const auto index) {
            return common::inequality(value_at(index), median_value);
        });
    const auto pivot_position = static_cast<std::size_t>(equal_range_first - indices.begin());

    return {pivot_position,
            indices.first(pivot_position + 1),
            indices.subspan(pivot_position, 1),
            indices.subspan(pivot_position + 1)};
}

// The median split through the fat-pivot quickselect, with the pivot moved to the leftmost key equal to it.
template <mutable_indices_span Indices, samples_view Samples>
auto fat_pivot_median(const Indices& indices, const Samples& samples, std::size_t feature_index)
    -> Split<typename Indices::element_type> {
    assert(feature_index < n_features(samples));
    assert(!indices.empty());

    // the median index uses left rounding for ranges of sizes that are even
    std::size_t median_index = (indices.size() - 1) / 2;

    common::algorithms::quickselect_fat_pivot(indices, samples, median_index, feature_index);

    // shift the pivot to the leftmost key equal to it
    const auto cut_value = element(samples, static_cast<std::size_t>(indices[median_index]), feature_index);

    while (median_index > 0 &&
           common::equality(element(samples, static_cast<std::size_t>(indices[median_index - 1]), feature_index),
                            cut_value)) {
        --median_index;
    }
    // The pivot sample stays the last element of the left range so that the leaves of the tree cover every
    // sample exactly once (the node keeps its index to route the queries). Without that the pivots would only
    // live in internal nodes, and a dual-tree traversal would have to visit every node combination twice.
    return {median_index,
            indices.first(median_index + 1),
            indices.subspan(median_index, 1),
            indices.subspan(median_index + 1)};
}

template <mutable_indices_span Indices, samples_view Samples>
auto quickselect_median(const Indices& indices, const Samples& samples, std::size_t feature_index)
    -> Split<typename Indices::element_type> {
    if constexpr (kMedianSelector == MedianSelector::nth_element) {
        return nth_element_median(indices, samples, feature_index);
    } else {
        return fat_pivot_median(indices, samples, feature_index);
    }
}

// Split at the middle of the node's own extent along the axis: one pass to find the extent, one partition pass,
// no selection at all. This is why it builds faster than the median rule.
//
// The contract matches `quickselect_median`: the pivot is the last element of the left range, so it stays owned
// by the left child and the leaves still cover every sample exactly once. The pivot is the largest value on the
// left side, which keeps the query routing (`query < pivot ? left : right`) and the cell bounds valid, because
// every value on the right side is strictly greater than the pivot.
//
// Falls back to the median when the axis has no extent (all values equal) or when the partition would leave one
// side empty, so neither child can ever be empty.
template <mutable_indices_span Indices, samples_view Samples>
auto midpoint_range(const Indices& indices, const Samples& samples, std::size_t feature_index)
    -> Split<typename Indices::element_type> {
    using DataType = feature_type_t<Samples>;

    if (indices.size() < 3) {
        return quickselect_median(indices, samples, feature_index);
    }
    const auto value_at = [&](const auto index) {
        return element(samples, static_cast<std::size_t>(index), feature_index);
    };

    auto lower_bound = std::numeric_limits<DataType>::max();
    auto upper_bound = std::numeric_limits<DataType>::lowest();

    for (const auto index : indices) {
        const auto value = value_at(index);

        lower_bound = std::min(lower_bound, value);
        upper_bound = std::max(upper_bound, value);
    }
    if (!(lower_bound < upper_bound)) {
        return quickselect_median(indices, samples, feature_index);
    }
    const auto cut_value = lower_bound + (upper_bound - lower_bound) / 2;

    const auto median_it =
        std::partition(indices.begin(), indices.end(), [&](const auto& index) { return value_at(index) < cut_value; });

    if (median_it == indices.begin() || median_it == indices.end()) {
        return quickselect_median(indices, samples, feature_index);
    }
    // `std::partition` does not sort, so the last element of the left range is not necessarily its largest. The
    // routing test compares against the pivot, so the pivot has to be the maximum of the left side: move that
    // maximum to the end of the left range and use it.
    const auto max_it   = std::max_element(indices.begin(), median_it, [&](const auto& lhs, const auto& rhs) {
        return value_at(lhs) < value_at(rhs);
    });
    const auto pivot_it = std::prev(median_it);

    std::iter_swap(max_it, pivot_it);

    const auto pivot_position = static_cast<std::size_t>(pivot_it - indices.begin());

    return {pivot_position,
            indices.first(pivot_position + 1),
            indices.subspan(pivot_position, 1),
            indices.subspan(pivot_position + 1)};
}

}  // namespace ffcl::datastruct::kdtree::algorithms
