#pragma once

#include "ffcl/common/Utils.hpp"
#include "ffcl/common/math/random/Distributions.hpp"

#include <algorithm>
#include <cstddef>
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ffcl::common::math::random {

// Every function of this file draws from `engine`, the calling thread's engine by default (see `Engine.hpp`).

// https://en.wikipedia.org/wiki/Fisher%E2%80%93Yates_shuffle
template <typename Iterator>
auto select_n_elements(const Iterator& first,
                       const Iterator& last,
                       std::size_t     n_elements,
                       EngineType&     engine = thread_local_engine()) {
    auto selected_elements = std::vector(first, last);

    // n distinct elements of a shorter range do not exist; the draws below would index past its end
    if (n_elements > selected_elements.size()) {
        throw std::invalid_argument("FFCL: cannot select " + std::to_string(n_elements) +
                                    " distinct elements from a range of " + std::to_string(selected_elements.size()) +
                                    ".");
    }

    // Partial Fisher-Yates: swap each position with a uniformly drawn position from the part of the
    // range not yet fixed. Drawing only from [element_index, n_elements) drew from the first n_elements
    // elements, so the "random" selection was always a permutation of those.
    for (std::size_t element_index = 0; element_index < n_elements; ++element_index) {
        std::swap(selected_elements[element_index],
                  selected_elements[uniform_distribution{element_index, selected_elements.size() - 1}(engine)]);
    }
    // Resize the vector to keep only the first n_elements elements
    selected_elements.resize(n_elements);

    return selected_elements;
}

template <typename Data>
std::vector<Data> make_n_elements_from_interval(std::size_t                  n_choices,
                                                const std::pair<Data, Data>& interval,
                                                EngineType&                  engine = thread_local_engine()) {
    // These were asserts, compiled out of a release build: init_uniform asked for more centroids than
    // samples and the selection read and wrote past the end of the candidates. They are argument checks
    // like the others and throw.
    if (interval.second < interval.first) {
        throw std::invalid_argument("FFCL: the interval to draw from must not end before it starts.");
    }
    const auto interval_length = static_cast<std::size_t>(interval.second - interval.first);

    if (n_choices > interval_length) {
        throw std::invalid_argument("FFCL: cannot draw " + std::to_string(n_choices) +
                                    " distinct elements from an interval of " + std::to_string(interval_length) +
                                    " values.");
    }

    std::vector<Data> elements(interval_length);
    // Initialize elements with sequential values
    std::iota(elements.begin(), elements.end(), static_cast<Data>(interval.first));

    return select_n_elements(elements.begin(), elements.end(), n_choices, engine);
}

template <typename SamplesIterator>
auto select_random_sample(const SamplesIterator& samples_range_first,
                          const SamplesIterator& samples_range_last,
                          std::size_t            n_features,
                          EngineType&            engine = thread_local_engine())
    -> std::vector<typename std::iterator_traits<SamplesIterator>::value_type> {
    using DataType = typename std::iterator_traits<SamplesIterator>::value_type;

    const auto n_samples = get_n_samples(samples_range_first, samples_range_last, n_features);
    // selects an index w.r.t. an uniform random distribution [0, n_samples)
    auto index_select = uniform_distribution<std::size_t>(0, n_samples - 1);
    // pick the initial index that represents the first cluster
    const std::size_t random_index = index_select(engine);

    return std::vector<DataType>(samples_range_first + random_index * n_features,
                                 samples_range_first + random_index * n_features + n_features);
}

template <typename SamplesIterator>
auto select_n_random_samples(const SamplesIterator& samples_range_first,
                             const SamplesIterator& samples_range_last,
                             std::size_t            n_features,
                             std::size_t            n_choices,
                             EngineType&            engine = thread_local_engine())
    -> std::vector<typename std::iterator_traits<SamplesIterator>::value_type> {
    using DataType = typename std::iterator_traits<SamplesIterator>::value_type;

    const auto n_samples = get_n_samples(samples_range_first, samples_range_last, n_features);
    // clip n_choices to prevent overflows
    n_choices = std::min(n_choices, n_samples);
    // return n_choices distinctive indices from the pool of indices defined by the desired indices range
    const auto random_distinct_indices = make_n_elements_from_interval<std::size_t>(n_choices, {0, n_samples}, engine);

    auto random_samples = std::vector<DataType>(n_choices * n_features);

    for (std::size_t sample_index = 0; sample_index < n_choices; ++sample_index) {
        std::copy(samples_range_first + random_distinct_indices[sample_index] * n_features,
                  samples_range_first + random_distinct_indices[sample_index] * n_features + n_features,
                  random_samples.begin() + sample_index * n_features);
    }
    return random_samples;
}

template <typename IndicesIterator, typename SamplesIterator>
auto select_n_random_samples_from_indices(const IndicesIterator& index_first,
                                          const IndicesIterator& index_last,
                                          const SamplesIterator& samples_range_first,
                                          const SamplesIterator& samples_range_last,
                                          std::size_t            n_features,
                                          std::size_t            n_choices,
                                          EngineType&            engine = thread_local_engine())
    -> std::vector<typename std::iterator_traits<SamplesIterator>::value_type> {
    using DataType = typename std::iterator_traits<SamplesIterator>::value_type;

    ignore_parameters(samples_range_last);

    const auto n_samples = static_cast<std::size_t>(std::distance(index_first, index_last));
    // clip n_choices to prevent overflows
    n_choices = std::min(n_choices, n_samples);
    // return n_choices distinctive indices from the pool of indices defined by the desired indices range
    // (the count was missing, so the function did not compile once instantiated)
    const auto random_distinct_indices = select_n_elements(index_first, index_last, n_choices, engine);

    auto random_samples = std::vector<DataType>(n_choices * n_features);

    for (std::size_t sample_index = 0; sample_index < n_choices; ++sample_index) {
        std::copy(samples_range_first + random_distinct_indices[sample_index] * n_features,
                  samples_range_first + random_distinct_indices[sample_index] * n_features + n_features,
                  random_samples.begin() + sample_index * n_features);
    }
    return random_samples;
}

template <typename SamplesIterator>
auto init_spatial_uniform(const SamplesIterator& samples_range_first,
                          const SamplesIterator& samples_range_last,
                          std::size_t            n_features,
                          std::size_t            n_centroids,
                          EngineType&            engine = thread_local_engine())
    -> std::vector<typename std::iterator_traits<SamplesIterator>::value_type> {
    using DataType = typename std::iterator_traits<SamplesIterator>::value_type;

    const std::size_t n_samples = get_n_samples(samples_range_first, samples_range_last, n_features);

    auto centroids = std::vector<DataType>(n_centroids * n_features);

    // row vector buffers to keep track of min-max values
    auto min_buffer = std::vector<DataType>(n_features, std::numeric_limits<DataType>::max());
    // lowest(), not min(): for floating point types min() is the smallest positive value, so the maximum
    // of a feature whose values are all negative was taken as that positive value
    auto max_buffer = std::vector<DataType>(n_features, std::numeric_limits<DataType>::lowest());

    for (std::size_t sample_index = 0; sample_index < n_samples; ++sample_index) {
        for (std::size_t feature_index = 0; feature_index < n_features; ++feature_index) {
            const auto curr_elem      = samples_range_first[feature_index + sample_index * n_features];
            min_buffer[feature_index] = std::min(curr_elem, min_buffer[feature_index]);
            max_buffer[feature_index] = std::max(curr_elem, max_buffer[feature_index]);
        }
    }
    using UniformDistributionPtr = typename std::unique_ptr<uniform_distribution<DataType>>;
    // initialize a uniform random generatore w.r.t. each feature
    auto random_buffer = std::vector<UniformDistributionPtr>(n_features);
    for (std::size_t feature_index = 0; feature_index < n_features; ++feature_index) {
        random_buffer[feature_index] =
            std::make_unique<uniform_distribution<DataType>>(min_buffer[feature_index], max_buffer[feature_index]);
    }
    for (std::size_t centroid_index = 0; centroid_index < n_centroids; ++centroid_index) {
        for (std::size_t feature_index = 0; feature_index < n_features; ++feature_index) {
            // generate a centroid position that lies in the [min, max] range
            centroids[feature_index + centroid_index * n_features] = (*random_buffer[feature_index])(engine);
        }
    }
    return centroids;
}

template <typename SamplesIterator>
auto init_uniform(const SamplesIterator& samples_range_first,
                  const SamplesIterator& samples_range_last,
                  std::size_t            n_features,
                  std::size_t            n_centroids,
                  EngineType&            engine = thread_local_engine())
    -> std::vector<typename std::iterator_traits<SamplesIterator>::value_type> {
    using DataType = typename std::iterator_traits<SamplesIterator>::value_type;

    const std::size_t n_samples = get_n_samples(samples_range_first, samples_range_last, n_features);

    auto centroids = std::vector<DataType>(n_centroids * n_features);

    const auto indices = make_n_elements_from_interval<std::size_t>(n_centroids, {0, n_samples}, engine);

    for (std::size_t centroid_index = 0; centroid_index < n_centroids; ++centroid_index) {
        const auto index = indices[centroid_index];
        for (std::size_t feature_index = 0; feature_index < n_features; ++feature_index) {
            centroids[centroid_index * n_features + feature_index] =
                samples_range_first[index * n_features + feature_index];
        }
    }
    return centroids;
}

}  // namespace ffcl::common::math::random