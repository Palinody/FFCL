#pragma once

#include "ffcl/common/Views.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ffcl::common::math::statistics {

// ---------------------------------------------------------------------------------------------------------------
// One-dimensional sequences
// ---------------------------------------------------------------------------------------------------------------

template <feature_value DataType = double, std::ranges::forward_range Range>
std::vector<DataType> normalize_min_max(const Range& values) {
    // an empty range has no minimum to read: minmax_element returns its end for both
    if (std::ranges::empty(values)) {
        return {};
    }
    const auto [min_it, max_it] = std::ranges::minmax_element(values);

    const auto min_value  = *min_it;
    const auto max_value  = *max_it;
    const auto n_elements = static_cast<std::size_t>(std::ranges::distance(values));

    // all the values are the same: distribute the weights equally (not written with ==, which -Wfloat-equal
    // rejects for floating point values)
    if (!(min_value < max_value)) {
        return std::vector<DataType>(n_elements, 1.0 / n_elements);
    }
    auto result = std::vector<DataType>(n_elements);
    // the closest objects get the higher score: distance zero -> 1
    std::ranges::transform(values, result.begin(), [min_value, max_value](const auto& distance) {
        return static_cast<DataType>(1) - (distance - min_value) / (max_value - min_value);
    });
    return result;
}

template <feature_value DataType = double, std::ranges::forward_range Range>
std::vector<DataType> normalize(const Range& values) {
    const DataType sum =
        std::accumulate(std::ranges::begin(values), std::ranges::end(values), static_cast<DataType>(0));

    auto result = std::vector<DataType>(static_cast<std::size_t>(std::ranges::distance(values)));
    std::ranges::transform(values, result.begin(), [sum](const DataType& value) { return value / sum; });
    return result;
}

// Element-wise minimum, in place in `left`.
template <std::ranges::forward_range Range>
void min_container_inplace_left(Range& left, const Range& right) {
    std::ranges::transform(left, right, std::ranges::begin(left), [](const auto& x, const auto& y) {
        return std::min(x, y);
    });
}

// Position of the smallest element. It used to return the position as the element type, so a sequence of
// floats returned a float.
template <std::ranges::forward_range Range>
auto argmin(const Range& values) -> std::size_t {
    return static_cast<std::size_t>(
        std::ranges::distance(std::ranges::begin(values), std::ranges::min_element(values)));
}

template <std::ranges::forward_range Range>
auto argmax(const Range& values) -> std::size_t {
    return static_cast<std::size_t>(
        std::ranges::distance(std::ranges::begin(values), std::ranges::max_element(values)));
}

template <std::ranges::forward_range Range>
auto get_min_index_value_pair(const Range& values) -> std::pair<std::size_t, std::ranges::range_value_t<Range>> {
    const auto min_it = std::ranges::min_element(values);
    return {static_cast<std::size_t>(std::ranges::distance(std::ranges::begin(values), min_it)), *min_it};
}

template <std::ranges::forward_range Range>
auto get_max_index_value_pair(const Range& values) -> std::pair<std::size_t, std::ranges::range_value_t<Range>> {
    const auto max_it = std::ranges::max_element(values);
    return {static_cast<std::size_t>(std::ranges::distance(std::ranges::begin(values), max_it)), *max_it};
}

// The second largest element and its position (the largest one when there is a single element).
template <std::ranges::forward_range Range>
auto get_second_max_index_value_pair(const Range& values) -> std::pair<std::size_t, std::ranges::range_value_t<Range>> {
    const auto first = std::ranges::begin(values);
    const auto last  = std::ranges::end(values);

    const auto max_it = std::ranges::max_element(values);
    if (std::ranges::distance(values) < 2) {
        return {static_cast<std::size_t>(std::ranges::distance(first, max_it)), *max_it};
    }
    // the largest element of everything but the maximum, the first one in case of ties
    auto second_max_it = last;
    for (auto it = first; it != last; ++it) {
        if (it != max_it && (second_max_it == last || *second_max_it < *it)) {
            second_max_it = it;
        }
    }
    return {static_cast<std::size_t>(std::ranges::distance(first, second_max_it)), *second_max_it};
}

// The n-th smallest element (1-based) and the position of its first occurrence.
template <std::ranges::forward_range Range>
auto find_nth_smallest_index_and_element(const Range& values, std::size_t n)
    -> std::pair<std::size_t, std::ranges::range_value_t<Range>> {
    assert(n > 0 && n <= static_cast<std::size_t>(std::ranges::distance(values)) &&
           "The n-th smallest element must exist.");

    auto sorted = std::vector<std::ranges::range_value_t<Range>>(std::ranges::begin(values), std::ranges::end(values));
    std::ranges::sort(sorted);

    const auto nth_smallest = sorted[n - 1];
    const auto it           = std::ranges::find(values, nth_smallest);

    return {static_cast<std::size_t>(std::ranges::distance(std::ranges::begin(values), it)), nth_smallest};
}

// Histogram of integral labels. `n_bins` of zero means "one bin past the largest label", which is what the
// silhouette method needs; a positive `n_bins` keeps every bin up to that count, including the empty ones at
// the end, which is what the k-means cluster sizes need. Throws `std::invalid_argument` for a negative label and
// for a label at or past a positive `n_bins`: a label is a bin position.
template <std::ranges::forward_range Labels>
requires cluster_label<std::ranges::range_value_t<Labels>> auto label_histogram(const Labels& labels,
                                                                                std::size_t   n_bins = 0)
    -> std::vector<std::size_t> {
    if (n_bins == 0) {
        if (std::ranges::empty(labels)) {
            return {};
        }
        n_bins = static_cast<std::size_t>(*std::ranges::max_element(labels)) + 1;
    }
    auto histogram = std::vector<std::size_t>(n_bins);
    for (const auto& label : labels) {
        // a negative label (the noise label of a density clustering, say) would count into a bin far past the end
        if (std::cmp_less(label, 0) || std::cmp_greater_equal(label, n_bins)) {
            throw std::invalid_argument("FFCL: the label " + std::to_string(label) + " is not a bin of a " +
                                        std::to_string(n_bins) + "-bin histogram.");
        }
        ++histogram[static_cast<std::size_t>(label)];
    }
    return histogram;
}

// The sample variance of a sequence.
template <std::ranges::forward_range Range>
requires floating_feature_value<std::ranges::range_value_t<Range>> auto compute_variance(const Range& values)
    -> std::ranges::range_value_t<Range> {
    using DataType = std::ranges::range_value_t<Range>;

    const auto first      = std::ranges::begin(values);
    const auto last       = std::ranges::end(values);
    const auto n_elements = static_cast<DataType>(std::ranges::distance(values));

    const auto sum            = std::accumulate(first, last, static_cast<DataType>(0));
    const auto sum_of_squares = std::inner_product(first, last, first, static_cast<DataType>(0));

    return (sum_of_squares - sum * sum / n_elements) / (n_elements - 1);
}

// ---------------------------------------------------------------------------------------------------------------
// Per-feature reductions over a samples view
// ---------------------------------------------------------------------------------------------------------------
//
// Each reduction runs over a selection of samples (every sample, or the samples an index span lists) and a
// selection of features (every feature, or the features a mask lists). The arithmetic is written once over
// those two selections. The summation order is position order and then feature order, so the results are
// bit-identical to the iterator version.

namespace detail {

// Every sample of the view, in order.
struct AllSamples {
    std::size_t n_samples;

    auto size() const -> std::size_t {
        return n_samples;
    }
    auto operator()(std::size_t position) const -> std::size_t {
        return position;
    }
};

// The samples an index span lists, in span order.
template <typename IndexType>
struct SelectedSamples {
    std::span<const IndexType> indices;

    auto size() const -> std::size_t {
        return indices.size();
    }
    auto operator()(std::size_t position) const -> std::size_t {
        return static_cast<std::size_t>(indices[position]);
    }
};

// Every feature.
struct AllFeatures {
    std::size_t n_features;

    auto size() const -> std::size_t {
        return n_features;
    }
    auto operator()(std::size_t position) const -> std::size_t {
        return position;
    }
};

// The features the mask lists, in mask order.
struct MaskedFeatures {
    std::span<const std::size_t> feature_mask;

    auto size() const -> std::size_t {
        return feature_mask.size();
    }
    auto operator()(std::size_t position) const -> std::size_t {
        return feature_mask[position];
    }
};

template <samples_view Samples, typename SampleSelection, typename FeatureSelection>
auto sum_per_feature(const Samples& samples, const SampleSelection& sample_of, const FeatureSelection& features) {
    auto sums = std::vector<feature_type_t<Samples>>(features.size());

    for (std::size_t position = 0; position < sample_of.size(); ++position) {
        const auto sample_index = sample_of(position);

        for (std::size_t index = 0; index < features.size(); ++index) {
            sums[index] += element(samples, sample_index, features(index));
        }
    }
    return sums;
}

template <samples_view Samples, typename SampleSelection, typename FeatureSelection>
auto mean_per_feature(const Samples& samples, const SampleSelection& sample_of, const FeatureSelection& features) {
    using DataType = feature_type_t<Samples>;

    auto       means       = sum_per_feature(samples, sample_of, features);
    const auto n_positions = static_cast<DataType>(sample_of.size());

    std::ranges::transform(means, means.begin(), [n_positions](const auto& sum) { return sum / n_positions; });
    return means;
}

// The per-feature sum of squared deviations from the mean. It is not divided by `n - 1`: the largest-variance
// choice compares these sums unscaled, which is the same comparison and saves the division.
template <samples_view Samples, typename SampleSelection, typename FeatureSelection>
auto squared_deviation_sums_per_feature(const Samples&          samples,
                                        const SampleSelection&  sample_of,
                                        const FeatureSelection& features) {
    const auto means = mean_per_feature(samples, sample_of, features);

    auto sums = std::vector<feature_type_t<Samples>>(features.size());

    for (std::size_t position = 0; position < sample_of.size(); ++position) {
        const auto sample_index = sample_of(position);

        for (std::size_t index = 0; index < features.size(); ++index) {
            const auto deviation = element(samples, sample_index, features(index)) - means[index];
            sums[index] += deviation * deviation;
        }
    }
    return sums;
}

template <samples_view Samples, typename SampleSelection, typename FeatureSelection>
auto variance_per_feature(const Samples& samples, const SampleSelection& sample_of, const FeatureSelection& features) {
    using DataType = feature_type_t<Samples>;

    auto       variances   = squared_deviation_sums_per_feature(samples, sample_of, features);
    const auto denominator = static_cast<DataType>(sample_of.size() - 1);

    std::ranges::transform(variances, variances.begin(), [denominator](const auto& sum) { return sum / denominator; });
    return variances;
}

// Under a mask, the feature index the mask selects is returned, not the position in the mask.
template <samples_view Samples, typename SampleSelection, typename FeatureSelection>
auto argmax_variance_per_feature(const Samples&          samples,
                                 const SampleSelection&  sample_of,
                                 const FeatureSelection& features) -> std::size_t {
    return features(argmax(squared_deviation_sums_per_feature(samples, sample_of, features)));
}

}  // namespace detail

// The per-feature mean of every sample.
template <samples_view Samples>
auto compute_mean_per_feature(const Samples& samples) {
    return detail::mean_per_feature(samples,
                                    detail::AllSamples{n_samples(samples)},
                                    detail::AllFeatures{n_features(samples)});
}

// The per-feature mean of the samples `indices` lists.
template <indices_span Indices, samples_view Samples>
auto compute_mean_per_feature(const Indices& indices, const Samples& samples) {
    using IndexType = std::remove_cv_t<typename Indices::element_type>;

    return detail::mean_per_feature(samples,
                                    detail::SelectedSamples<IndexType>{indices},
                                    detail::AllFeatures{n_features(samples)});
}

// The mean of the masked features of the samples `indices` lists.
template <indices_span Indices, samples_view Samples>
auto compute_mean_per_feature(const Indices&               indices,
                              const Samples&               samples,
                              std::span<const std::size_t> feature_mask) {
    using IndexType = std::remove_cv_t<typename Indices::element_type>;

    return detail::mean_per_feature(samples,
                                    detail::SelectedSamples<IndexType>{indices},
                                    detail::MaskedFeatures{feature_mask});
}

template <samples_view Samples>
auto compute_variance_per_feature(const Samples& samples) {
    return detail::variance_per_feature(samples,
                                        detail::AllSamples{n_samples(samples)},
                                        detail::AllFeatures{n_features(samples)});
}

template <indices_span Indices, samples_view Samples>
auto compute_variance_per_feature(const Indices& indices, const Samples& samples) {
    using IndexType = std::remove_cv_t<typename Indices::element_type>;

    return detail::variance_per_feature(samples,
                                        detail::SelectedSamples<IndexType>{indices},
                                        detail::AllFeatures{n_features(samples)});
}

template <indices_span Indices, samples_view Samples>
auto compute_variance_per_feature(const Indices&               indices,
                                  const Samples&               samples,
                                  std::span<const std::size_t> feature_mask) {
    using IndexType = std::remove_cv_t<typename Indices::element_type>;

    return detail::variance_per_feature(samples,
                                        detail::SelectedSamples<IndexType>{indices},
                                        detail::MaskedFeatures{feature_mask});
}

// The feature of largest variance.
template <samples_view Samples>
auto argmax_variance_per_feature(const Samples& samples) -> std::size_t {
    return detail::argmax_variance_per_feature(samples,
                                               detail::AllSamples{n_samples(samples)},
                                               detail::AllFeatures{n_features(samples)});
}

template <indices_span Indices, samples_view Samples>
auto argmax_variance_per_feature(const Indices& indices, const Samples& samples) -> std::size_t {
    using IndexType = std::remove_cv_t<typename Indices::element_type>;

    return detail::argmax_variance_per_feature(samples,
                                               detail::SelectedSamples<IndexType>{indices},
                                               detail::AllFeatures{n_features(samples)});
}

template <indices_span Indices, samples_view Samples>
auto argmax_variance_per_feature(const Indices&               indices,
                                 const Samples&               samples,
                                 std::span<const std::size_t> feature_mask) -> std::size_t {
    using IndexType = std::remove_cv_t<typename Indices::element_type>;

    return detail::argmax_variance_per_feature(samples,
                                               detail::SelectedSamples<IndexType>{indices},
                                               detail::MaskedFeatures{feature_mask});
}

}  // namespace ffcl::common::math::statistics
