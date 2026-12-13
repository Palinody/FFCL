#pragma once

#include "ffcl/common/Views.hpp"
#include "ffcl/common/math/random/Distributions.hpp"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <limits>
#include <numeric>
#include <ranges>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ffcl::common::math::random {

// `n_elements` distinct elements of `values`, drawn uniformly (a partial Fisher-Yates shuffle of a copy).
template <std::ranges::forward_range Range>
auto select_n_elements(const Range& values, std::size_t n_elements) {
    auto selected_elements =
        std::vector<std::ranges::range_value_t<Range>>(std::ranges::begin(values), std::ranges::end(values));

    for (std::size_t element_index = 0; element_index < n_elements; ++element_index) {
        std::swap(selected_elements[element_index],
                  selected_elements[uniform_distribution{element_index, selected_elements.size() - 1}()]);
    }
    selected_elements.resize(n_elements);
    return selected_elements;
}

// `n_choices` distinct values of [interval.first, interval.second).
template <typename Data>
std::vector<Data> make_n_elements_from_interval(std::size_t n_choices, const std::pair<Data, Data>& interval) {
    assert(interval.first <= interval.second && "The interval must not be reversed.");

    const std::size_t interval_length = interval.second - interval.first;

    assert(interval_length >= n_choices && "The interval must hold at least the requested number of choices.");

    auto elements = std::vector<Data>(interval_length);
    std::iota(elements.begin(), elements.end(), static_cast<Data>(interval.first));

    return select_n_elements(elements, n_choices);
}

// The features of one sample drawn uniformly.
template <samples_view Samples>
auto select_random_sample(const Samples& samples) -> std::vector<feature_type_t<Samples>> {
    const auto sample = row(samples, uniform_distribution<std::size_t>(0, n_samples(samples) - 1)());

    return std::vector<feature_type_t<Samples>>(sample.begin(), sample.end());
}

// The features of `n_choices` distinct samples drawn uniformly, one after the other.
template <samples_view Samples>
auto select_n_random_samples(const Samples& samples, std::size_t n_choices) -> std::vector<feature_type_t<Samples>> {
    n_choices = std::min(n_choices, n_samples(samples));

    const auto indices = make_n_elements_from_interval<std::size_t>(n_choices, {0, n_samples(samples)});

    auto random_samples = std::vector<feature_type_t<Samples>>();
    random_samples.reserve(n_choices * n_features(samples));

    for (const auto index : indices) {
        const auto sample = row(samples, index);
        random_samples.insert(random_samples.end(), sample.begin(), sample.end());
    }
    return random_samples;
}

// The features of `n_choices` distinct samples among the ones `indices` lists. The iterator version called
// `select_n_elements` with a missing argument and did not compile.
template <indices_span Indices, samples_view Samples>
auto select_n_random_samples_from_indices(const Indices& indices, const Samples& samples, std::size_t n_choices)
    -> std::vector<feature_type_t<Samples>> {
    n_choices = std::min(n_choices, indices.size());

    const auto selected = select_n_elements(indices, n_choices);

    auto random_samples = std::vector<feature_type_t<Samples>>();
    random_samples.reserve(n_choices * n_features(samples));

    for (const auto index : selected) {
        const auto sample = row(samples, static_cast<std::size_t>(index));
        random_samples.insert(random_samples.end(), sample.begin(), sample.end());
    }
    return random_samples;
}

// `n_centroids` points drawn uniformly in the bounding box of the samples. The upper bounds started at
// `numeric_limits::min()`, the smallest positive value for floating point types, so a feature whose values
// are all negative got a box ending above zero; they start at `lowest()` now.
template <samples_view Samples>
auto init_spatial_uniform(const Samples& samples, std::size_t n_centroids) -> std::vector<feature_type_t<Samples>> {
    using DataType = feature_type_t<Samples>;

    const auto n_features_value = n_features(samples);

    auto min_buffer = std::vector<DataType>(n_features_value, std::numeric_limits<DataType>::max());
    auto max_buffer = std::vector<DataType>(n_features_value, std::numeric_limits<DataType>::lowest());

    for (std::size_t sample_index = 0; sample_index < n_samples(samples); ++sample_index) {
        for (std::size_t feature_index = 0; feature_index < n_features_value; ++feature_index) {
            const auto value          = element(samples, sample_index, feature_index);
            min_buffer[feature_index] = std::min(value, min_buffer[feature_index]);
            max_buffer[feature_index] = std::max(value, max_buffer[feature_index]);
        }
    }
    auto distributions = std::vector<uniform_distribution<DataType>>();
    distributions.reserve(n_features_value);

    for (std::size_t feature_index = 0; feature_index < n_features_value; ++feature_index) {
        distributions.emplace_back(min_buffer[feature_index], max_buffer[feature_index]);
    }
    auto centroids = std::vector<DataType>(n_centroids * n_features_value);

    for (std::size_t centroid_index = 0; centroid_index < n_centroids; ++centroid_index) {
        for (std::size_t feature_index = 0; feature_index < n_features_value; ++feature_index) {
            centroids[centroid_index * n_features_value + feature_index] = distributions[feature_index]();
        }
    }
    return centroids;
}

// `n_centroids` distinct samples drawn uniformly, as centroids one after the other.
template <samples_view Samples>
auto init_uniform(const Samples& samples, std::size_t n_centroids) -> std::vector<feature_type_t<Samples>> {
    return select_n_random_samples(samples, n_centroids);
}

}  // namespace ffcl::common::math::random
