#pragma once

#include "ffcl/common/Utils.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace ffcl::common::math::statistics {

template <typename DataType = double, typename Iterator>
std::vector<DataType> normalize_min_max(const Iterator& first, const Iterator& last) {
    // an empty range has no minimum to read: minmax_element returns `last` for both
    if (first == last) {
        return {};
    }
    const auto min_max = std::minmax_element(first, last);
    // copy the two values out of the pair: capturing a structured binding in a lambda is only standard
    // from C++20
    const auto min_value = *min_max.first;
    const auto max_value = *min_max.second;

    // all values equal (written without ==, which -Wfloat-equal rejects for floating point values)
    if (!(min_value < max_value)) {
        const std::size_t n_elements = std::distance(first, last);
        // if all the values are the same distribute the weights equaly
        return std::vector<DataType>(n_elements, 1.0 / n_elements);
    }
    auto res = std::vector<DataType>(last - first);
    // closest objects get a higher score. Distance zero -> 1
    std::transform(first, last, res.begin(), [min_value, max_value](const auto& dist) {
        return static_cast<DataType>(1) - (dist - min_value) / (max_value - min_value);
    });
    return res;
}

template <typename DataType = double, typename Iterator>
std::vector<DataType> normalize(const Iterator& first, const Iterator& last) {
    auto normalized_vector = std::vector<DataType>(std::distance(first, last));

    // Calculate the sum of all elements in the vector
    const DataType sum = std::accumulate(first, last, static_cast<DataType>(0));
    // Divide each element by the sum to normalize the vector
    std::transform(first, last, normalized_vector.begin(), [sum](const DataType& val) { return val / sum; });

    return normalized_vector;
}

template <typename Container>
void min_container_inplace_left(Container& left_container, const Container& right_container) {
    // compute element-wise minimum and place the result in the left container
    std::transform(left_container.begin(),
                   left_container.end(),
                   right_container.begin(),
                   left_container.begin(),
                   [](const auto& x, const auto& y) { return std::min(x, y); });
}

// Position of the smallest element. It used to return the position as the element type, so a sequence of
// floats returned a float.
template <typename Iterator>
auto argmin(const Iterator& first, const Iterator& last) -> std::size_t {
    auto min_it = std::min_element(first, last);
    return static_cast<std::size_t>(std::distance(first, min_it));
}

template <typename Iterator>
auto argmax(const Iterator& first, const Iterator& last) -> std::size_t {
    auto max_it = std::max_element(first, last);
    return static_cast<std::size_t>(std::distance(first, max_it));
}

template <typename Iterator>
auto get_min_index_value_pair(const Iterator& first, const Iterator& last)
    -> std::pair<std::size_t, typename std::iterator_traits<Iterator>::value_type> {
    using DataType = typename std::iterator_traits<Iterator>::value_type;

    const auto        min_element = std::min_element(first, last);
    const std::size_t min_index   = std::distance(first, min_element);
    const DataType    min_value   = *min_element;

    return {min_index, min_value};
}

template <typename Iterator>
auto get_max_index_value_pair(const Iterator& first, const Iterator& last)
    -> std::pair<std::size_t, typename std::iterator_traits<Iterator>::value_type> {
    using DataType = typename std::iterator_traits<Iterator>::value_type;

    const auto        max_element = std::max_element(first, last);
    const std::size_t max_index   = std::distance(first, max_element);
    const DataType    max_value   = *max_element;

    return {max_index, max_value};
}

template <typename Iterator>
auto get_second_max_index_value_pair(const Iterator& first, const Iterator& last)
    -> std::pair<std::size_t, typename std::iterator_traits<Iterator>::value_type> {
    using DataType = typename std::iterator_traits<Iterator>::value_type;

    // Get the index of the maximum element
    auto           max_it    = std::max_element(first, last);
    std::size_t    max_index = std::distance(first, max_it);
    const DataType max_value = *max_it;

    if (std::distance(first, last) < 2) {
        return {max_index, max_value};
    }
    // Replace the maximum element with the lowest possible value
    *max_it = std::numeric_limits<DataType>::lowest();

    // Get the index of the second maximum element
    const auto     second_max_it    = std::max_element(first, last);
    std::size_t    second_max_index = std::distance(first, second_max_it);
    const DataType second_max_value = *second_max_it;

    // Restore the original maximum value
    *max_it = max_value;

    return {second_max_index, second_max_value};
}

template <typename Iterator>
auto find_nth_smallest_index_and_element(const Iterator& first, const Iterator& last, std::size_t n)
    -> std::pair<std::size_t, typename std::iterator_traits<Iterator>::value_type> {
    using DataType = typename std::iterator_traits<Iterator>::value_type;

    assert(n <= static_cast<std::size_t>(std::distance(first, last)) &&
           "N-th smallest requested element shouldn't be greater than the container's size.");

    std::vector<DataType> data_sorted(last - first);
    std::copy(first, last, data_sorted.begin());
    std::sort(data_sorted.begin(), data_sorted.end());

    // get the n-th smallest element
    auto nth_smallest = data_sorted.at(n - 1);

    // find the index of the n-th smallest element in the original container
    auto it    = std::find(first, last, nth_smallest);
    auto index = std::distance(first, it);

    return {index, nth_smallest};
}

// Histogram of integral labels. `n_bins` of zero means "one bin past the largest label", which is what the
// silhouette method needs; a positive `n_bins` keeps every bin up to that count, including the empty ones
// at the end, which is what the KMeans cluster sizes need.
template <typename LabelsIterator>
auto label_histogram(const LabelsIterator& labels_range_first,
                     const LabelsIterator& labels_range_last,
                     std::size_t           n_bins = 0) -> std::vector<std::size_t> {
    using LabelType = typename std::iterator_traits<LabelsIterator>::value_type;

    static_assert(std::is_integral_v<LabelType>, "Cluster labels must be integral.");

    // a negative label (a "noise" label of another library, say) would count into a bin far past the end
    if constexpr (std::is_signed_v<LabelType>) {
        if (std::any_of(labels_range_first, labels_range_last, [](const auto& label) { return label < 0; })) {
            throw std::invalid_argument("FFCL: cluster labels must not be negative.");
        }
    }
    if (n_bins == 0) {
        if (labels_range_first == labels_range_last) {
            return {};
        }
        const auto largest_label = static_cast<std::size_t>(*std::max_element(labels_range_first, labels_range_last));
        // one bin past SIZE_MAX wraps to no bin at all, and every label was counted out of the empty histogram
        if (largest_label == std::numeric_limits<std::size_t>::max()) {
            throw std::invalid_argument("FFCL: a label of SIZE_MAX has no histogram bin.");
        }
        n_bins = largest_label + 1;
    }
    auto histogram = std::vector<std::size_t>(n_bins);

    for (auto label_it = labels_range_first; label_it != labels_range_last; ++label_it) {
        ++histogram[static_cast<std::size_t>(*label_it)];
    }
    return histogram;
}

// --- per-feature sums over a selection of samples and features -------------------------------------
//
// The mean, the variance and the "feature of largest variance" were each written three times: over every
// sample, over a range of indices, and over a range of indices with a feature mask. They differ only in
// how a position maps to a sample and which features are summed, so both are passed in as small
// adapters and the arithmetic is written once.
//
// The summation order is position order and then feature order, which is the order the three copies
// used, so the results are bit-identical.

// The position in the selection is the sample index itself.
struct PositionIsIndex {
    auto operator()(std::size_t position) const -> std::size_t {
        return position;
    }
};

// The position in the selection indexes an array of sample indices.
template <typename IndicesIterator>
struct PositionThroughIndices {
    IndicesIterator indices_range_first;

    auto operator()(std::size_t position) const -> std::size_t {
        return static_cast<std::size_t>(indices_range_first[static_cast<std::ptrdiff_t>(position)]);
    }
};

// Every feature is summed.
struct AllFeatures {
    std::size_t n_features;

    auto size() const -> std::size_t {
        return n_features;
    }

    auto operator()(std::size_t position) const -> std::size_t {
        return position;
    }
};

// Only the features the mask lists are summed, in mask order.
struct MaskedFeatures {
    const std::vector<std::size_t>* feature_mask;

    auto size() const -> std::size_t {
        return feature_mask->size();
    }

    auto operator()(std::size_t position) const -> std::size_t {
        return (*feature_mask)[position];
    }
};

// The per-feature sum over `n_positions` samples.
template <typename SamplesIterator, typename PositionToSample, typename FeatureSelection>
auto sum_per_feature(const SamplesIterator&  samples_range_first,
                     std::size_t             n_positions,
                     std::size_t             n_features,
                     const PositionToSample& sample_of,
                     const FeatureSelection& features) {
    using DataType = typename std::iterator_traits<SamplesIterator>::value_type;

    auto sums = std::vector<DataType>(features.size());

    for (std::size_t position = 0; position < n_positions; ++position) {
        const auto sample_first = samples_range_first + static_cast<std::ptrdiff_t>(sample_of(position) * n_features);

        for (std::size_t index = 0; index < features.size(); ++index) {
            sums[index] += sample_first[features(index)];
        }
    }
    return sums;
}

// The per-feature mean over `n_positions` samples.
template <typename SamplesIterator, typename PositionToSample, typename FeatureSelection>
auto mean_per_feature(const SamplesIterator&  samples_range_first,
                      std::size_t             n_positions,
                      std::size_t             n_features,
                      const PositionToSample& sample_of,
                      const FeatureSelection& features) {
    using DataType = typename std::iterator_traits<SamplesIterator>::value_type;

    auto means = sum_per_feature(samples_range_first, n_positions, n_features, sample_of, features);

    const auto n_positions_as_data = static_cast<DataType>(n_positions);
    std::transform(means.begin(), means.end(), means.begin(), [n_positions_as_data](const auto& sum) {
        return sum / n_positions_as_data;
    });
    return means;
}

// The per-feature sum of squared deviations from the mean, in position order. It is not divided by
// `n_positions - 1`: the largest-variance choice compares these sums unscaled, which is the same
// comparison and saves the division.
template <typename SamplesIterator, typename PositionToSample, typename FeatureSelection>
auto squared_deviation_sums_per_feature(const SamplesIterator&  samples_range_first,
                                        std::size_t             n_positions,
                                        std::size_t             n_features,
                                        const PositionToSample& sample_of,
                                        const FeatureSelection& features) {
    using DataType = typename std::iterator_traits<SamplesIterator>::value_type;

    const auto means = mean_per_feature(samples_range_first, n_positions, n_features, sample_of, features);

    auto sums = std::vector<DataType>(features.size());

    for (std::size_t position = 0; position < n_positions; ++position) {
        const auto sample_first = samples_range_first + static_cast<std::ptrdiff_t>(sample_of(position) * n_features);

        for (std::size_t index = 0; index < features.size(); ++index) {
            const auto deviation = sample_first[features(index)] - means[index];
            sums[index] += deviation * deviation;
        }
    }
    return sums;
}

// The per-feature variance over `n_positions` samples.
template <typename SamplesIterator, typename PositionToSample, typename FeatureSelection>
auto variance_per_feature(const SamplesIterator&  samples_range_first,
                          std::size_t             n_positions,
                          std::size_t             n_features,
                          const PositionToSample& sample_of,
                          const FeatureSelection& features) {
    using DataType = typename std::iterator_traits<SamplesIterator>::value_type;

    auto variances =
        squared_deviation_sums_per_feature(samples_range_first, n_positions, n_features, sample_of, features);

    const auto denominator = static_cast<DataType>(n_positions - 1);
    std::transform(variances.begin(), variances.end(), variances.begin(), [denominator](const auto& sum) {
        return sum / denominator;
    });
    return variances;
}

// The feature of largest variance. The squared deviation sums are compared unscaled, and under a mask the
// feature index the mask selects is returned, not the position in the mask.
template <typename SamplesIterator, typename PositionToSample, typename FeatureSelection>
auto argmax_variance_per_feature(const SamplesIterator&  samples_range_first,
                                 std::size_t             n_positions,
                                 std::size_t             n_features,
                                 const PositionToSample& sample_of,
                                 const FeatureSelection& features) -> std::size_t {
    const auto sums =
        squared_deviation_sums_per_feature(samples_range_first, n_positions, n_features, sample_of, features);

    return features(math::statistics::argmax(sums.begin(), sums.end()));
}

// --- the public entry points, kept as thin wrappers ------------------------------------------------

template <typename SamplesIterator>
auto compute_mean_per_feature(const SamplesIterator& samples_range_first,
                              const SamplesIterator& samples_range_last,
                              std::size_t            n_features) {
    const auto n_samples = get_n_samples(samples_range_first, samples_range_last, n_features);

    return mean_per_feature(samples_range_first, n_samples, n_features, PositionIsIndex{}, AllFeatures{n_features});
}

template <typename IndicesIterator, typename SamplesIterator>
auto compute_mean_per_feature(const IndicesIterator& indices_range_first,
                              const IndicesIterator& indices_range_last,
                              const SamplesIterator& samples_range_first,
                              const SamplesIterator& samples_range_last,
                              std::size_t            n_features) {
    ignore_parameters(samples_range_last);

    const auto n_samples = static_cast<std::size_t>(std::distance(indices_range_first, indices_range_last));

    return mean_per_feature(samples_range_first,
                            n_samples,
                            n_features,
                            PositionThroughIndices<IndicesIterator>{indices_range_first},
                            AllFeatures{n_features});
}

template <typename IndicesIterator, typename SamplesIterator>
auto compute_mean_per_feature(const IndicesIterator&          indices_range_first,
                              const IndicesIterator&          indices_range_last,
                              const SamplesIterator&          samples_range_first,
                              const SamplesIterator&          samples_range_last,
                              std::size_t                     n_features,
                              const std::vector<std::size_t>& feature_mask) {
    ignore_parameters(samples_range_last);

    const auto n_samples = static_cast<std::size_t>(std::distance(indices_range_first, indices_range_last));

    return mean_per_feature(samples_range_first,
                            n_samples,
                            n_features,
                            PositionThroughIndices<IndicesIterator>{indices_range_first},
                            MaskedFeatures{&feature_mask});
}

template <typename SamplesIterator>
auto compute_variance_per_feature(const SamplesIterator& samples_range_first,
                                  const SamplesIterator& samples_range_last,
                                  std::size_t            n_features) {
    const auto n_samples = get_n_samples(samples_range_first, samples_range_last, n_features);

    return variance_per_feature(samples_range_first, n_samples, n_features, PositionIsIndex{}, AllFeatures{n_features});
}

template <typename IndicesIterator, typename SamplesIterator>
auto compute_variance_per_feature(const IndicesIterator& indices_range_first,
                                  const IndicesIterator& indices_range_last,
                                  const SamplesIterator& samples_range_first,
                                  const SamplesIterator& samples_range_last,
                                  std::size_t            n_features) {
    ignore_parameters(samples_range_last);

    const auto n_samples = static_cast<std::size_t>(std::distance(indices_range_first, indices_range_last));

    return variance_per_feature(samples_range_first,
                                n_samples,
                                n_features,
                                PositionThroughIndices<IndicesIterator>{indices_range_first},
                                AllFeatures{n_features});
}

template <typename IndicesIterator, typename SamplesIterator>
auto compute_variance_per_feature(const IndicesIterator&          indices_range_first,
                                  const IndicesIterator&          indices_range_last,
                                  const SamplesIterator&          samples_range_first,
                                  const SamplesIterator&          samples_range_last,
                                  std::size_t                     n_features,
                                  const std::vector<std::size_t>& feature_mask) {
    ignore_parameters(samples_range_last);

    const auto n_samples = static_cast<std::size_t>(std::distance(indices_range_first, indices_range_last));

    return variance_per_feature(samples_range_first,
                                n_samples,
                                n_features,
                                PositionThroughIndices<IndicesIterator>{indices_range_first},
                                MaskedFeatures{&feature_mask});
}

template <typename SamplesIterator>
std::size_t argmax_variance_per_feature(const SamplesIterator& samples_range_first,
                                        const SamplesIterator& samples_range_last,
                                        std::size_t            n_features) {
    const auto n_samples = get_n_samples(samples_range_first, samples_range_last, n_features);

    return argmax_variance_per_feature(samples_range_first,
                                       n_samples,
                                       n_features,
                                       PositionIsIndex{},
                                       AllFeatures{n_features});
}

template <typename IndicesIterator, typename SamplesIterator>
std::size_t argmax_variance_per_feature(const IndicesIterator& indices_range_first,
                                        const IndicesIterator& indices_range_last,
                                        const SamplesIterator& samples_range_first,
                                        const SamplesIterator& samples_range_last,
                                        std::size_t            n_features) {
    ignore_parameters(samples_range_last);

    const auto n_samples = static_cast<std::size_t>(std::distance(indices_range_first, indices_range_last));

    return argmax_variance_per_feature(samples_range_first,
                                       n_samples,
                                       n_features,
                                       PositionThroughIndices<IndicesIterator>{indices_range_first},
                                       AllFeatures{n_features});
}

template <typename IndicesIterator, typename SamplesIterator>
std::size_t argmax_variance_per_feature(const IndicesIterator&          indices_range_first,
                                        const IndicesIterator&          indices_range_last,
                                        const SamplesIterator&          samples_range_first,
                                        const SamplesIterator&          samples_range_last,
                                        std::size_t                     n_features,
                                        const std::vector<std::size_t>& feature_mask) {
    ignore_parameters(samples_range_last);

    const auto n_samples = static_cast<std::size_t>(std::distance(indices_range_first, indices_range_last));

    return argmax_variance_per_feature(samples_range_first,
                                       n_samples,
                                       n_features,
                                       PositionThroughIndices<IndicesIterator>{indices_range_first},
                                       MaskedFeatures{&feature_mask});
}

template <typename SamplesIterator>
auto compute_variance(SamplesIterator samples_range_first, SamplesIterator samples_range_last) ->
    typename std::iterator_traits<SamplesIterator>::value_type {
    using DataType = typename std::iterator_traits<SamplesIterator>::value_type;

    const auto n_elements = std::distance(samples_range_first, samples_range_last);

    const auto sum = std::accumulate(samples_range_first, samples_range_last, static_cast<DataType>(0));

    const auto sum_of_squares =
        std::inner_product(samples_range_first, samples_range_last, samples_range_first, static_cast<DataType>(0));

    return (sum_of_squares - sum * sum / n_elements) / (n_elements - 1);
}

}  // namespace ffcl::common::math::statistics