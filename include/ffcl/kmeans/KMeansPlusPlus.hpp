#pragma once

#include "ffcl/common/Utils.hpp"
#include "ffcl/common/math/heuristics/Distances.hpp"
#include "ffcl/common/math/random/Distributions.hpp"
#include "ffcl/common/math/random/Engine.hpp"
#include "ffcl/common/math/random/Sampling.hpp"
#include "ffcl/kmeans/KMeansUtils.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
#include <string>
#include <type_traits>
#include <vector>

namespace ffcl::kmeansplusplus {

// Draw one index with probability proportional to `weights`.
//
// One uniform number is walked against the running sum of the weights: a single pass and no allocation.
// The alias table this replaces rebuilt three arrays over all samples for every centroid, and the table
// was built on one thread while the rest of the fit ran on several.
//
// Every function of this file draws from `engine`, the calling thread's engine by default.
template <typename DataType>
auto draw_weighted_index(const std::vector<DataType>&      weights,
                         common::math::random::EngineType& engine = common::math::random::thread_local_engine())
    -> std::size_t {
    static_assert(std::is_floating_point_v<DataType>, "Weights must be floating point.");

    const auto total = std::accumulate(weights.begin(), weights.end(), DataType{});

    // every weight is zero: nothing to be proportional to, so draw uniformly
    if (!(total > DataType{})) {
        return common::math::random::uniform_distribution<std::size_t>(0, weights.size() - 1)(engine);
    }
    const auto target = common::math::random::uniform_distribution<DataType>(DataType{}, total)(engine);

    auto running_sum = DataType{};

    for (std::size_t index = 0; index < weights.size(); ++index) {
        // a zero weight never moves the running sum, so it is never drawn
        running_sum += weights[index];

        if (running_sum > target) {
            return index;
        }
    }
    // only reachable through rounding at the very top of the range
    return weights.size() - 1;
}

// The type of the draw weights: the distance type when it is floating point, double otherwise. The
// weights are drawn against with a uniform real number, and the squared distance of an integral type can
// overflow it; k-means++ on integral samples used to stop at the static_assert above.
template <typename DataType>
using WeightType = std::conditional_t<std::is_floating_point_v<DataType>, DataType, double>;

// The distances as draw weights, squared when `squared` is set.
template <typename DataType>
auto as_weights(const std::vector<DataType>& distances, bool squared) -> std::vector<WeightType<DataType>> {
    auto weights = std::vector<WeightType<DataType>>(distances.size());
    std::transform(distances.begin(), distances.end(), weights.begin(), [squared](const DataType& distance) {
        const auto weight = static_cast<WeightType<DataType>>(distance);
        return squared ? weight * weight : weight;
    });
    return weights;
}

/**
 * @brief Initializes the first centroid randomly and then weights subsequent centroids based on the distance to all
 * previous centroids, has the advantage of being more likely to find a better overall solution. By ensuring that each
 * subsequent centroid is well-separated from all previous centroids, this version of kmeans++ can help to avoid local
 * minima and improve the quality of the final clustering result.
 *
 * However, the disadvantage of this approach is that it can be computationally expensive, especially for larger
 * datasets or higher-dimensional data. Since each new centroid must be evaluated with respect to all previous
 * centroids, the algorithm may slow down significantly as the number of clusters increases or the dataset size grows.
 *
 * @tparam SamplesIterator
 * @param samples_range_first
 * @param samples_range_last
 * @param n_features
 * @param n_centroids
 * @param engine the engine the centroids are drawn from, the calling thread's by default
 * @return std::vector<typename std::iterator_traits<SamplesIterator>::value_type>
 */
template <typename SamplesIterator>
auto make_centroids(const SamplesIterator&            samples_range_first,
                    const SamplesIterator&            samples_range_last,
                    std::size_t                       n_features,
                    std::size_t                       n_centroids,
                    common::math::random::EngineType& engine = common::math::random::thread_local_engine())
    -> std::vector<typename std::iterator_traits<SamplesIterator>::value_type> {
    static_assert(std::is_trivial_v<typename std::iterator_traits<SamplesIterator>::value_type>,
                  "Data must be trivial.");

    auto centroids =
        common::math::random::select_random_sample(samples_range_first, samples_range_last, n_features, engine);

    for (std::size_t centroid_index = 1; centroid_index < n_centroids; ++centroid_index) {
        // recompute the distances from each sample to its closest centroid
        const auto nearest_centroid_distances =
            kmeans::utils::samples_to_nearest_centroid_distances(samples_range_first,
                                                                 samples_range_last,
                                                                 n_features,
                                                                 centroids);
        // k-means++ draws the next centroid with probability proportional to the *squared* distance to the
        // nearest centroid already chosen (Arthur and Vassilvitskii). With plain distances the draw is
        // biased towards the near samples, and the second centroid landed in the same square 5.1% of the
        // time on the two-square fixture instead of 0.36%. A sample at distance zero has weight zero and is
        // never drawn, so a centroid is never chosen twice.
        // draw the next centroid with probability proportional to the squared distance
        const auto random_index = draw_weighted_index(as_weights(nearest_centroid_distances, true), engine);

        centroids.insert(centroids.end(),
                         samples_range_first + random_index * n_features,
                         samples_range_first + random_index * n_features + n_features);
    }
    return centroids;
}

/**
 * @brief The second version of kmeans++, which weights subsequent centroids based only on the distance to the previous
 * centroid, can be faster since it only requires evaluating the distance to a single previous centroid for each new
 * centroid.
 *
 * However, this approach may be more prone to getting stuck in local minima, since it does not take into
 * account the overall distribution of centroids.
 *
 * @tparam SamplesIterator
 * @param samples_range_first
 * @param samples_range_last
 * @param n_features
 * @param n_centroids
 * @param engine the engine the centroids are drawn from, the calling thread's by default
 * @return std::vector<typename std::iterator_traits<SamplesIterator>::value_type>
 */
template <typename SamplesIterator>
auto make_centroids_from_previous_centroid(
    const SamplesIterator&            samples_range_first,
    const SamplesIterator&            samples_range_last,
    std::size_t                       n_features,
    std::size_t                       n_centroids,
    common::math::random::EngineType& engine = common::math::random::thread_local_engine())
    -> std::vector<typename std::iterator_traits<SamplesIterator>::value_type> {
    static_assert(std::is_trivial_v<typename std::iterator_traits<SamplesIterator>::value_type>,
                  "Data must be trivial.");

    auto previous_centroid =
        common::math::random::select_random_sample(samples_range_first, samples_range_last, n_features, engine);

    auto centroids = previous_centroid;

    for (std::size_t centroid_index = 1; centroid_index < n_centroids; ++centroid_index) {
        // recompute the distances from each sample to the previous centroid
        const auto previous_centroid_distances =
            kmeans::utils::samples_to_nearest_centroid_distances(samples_range_first,
                                                                 samples_range_last,
                                                                 n_features,
                                                                 previous_centroid);
        // draw the next centroid with probability proportional to the distance
        const auto random_index = draw_weighted_index(as_weights(previous_centroid_distances, false), engine);

        std::copy(samples_range_first + random_index * n_features,
                  samples_range_first + random_index * n_features + n_features,
                  previous_centroid.begin());

        centroids.insert(centroids.end(), previous_centroid.begin(), previous_centroid.end());
    }
    return centroids;
}

}  // namespace ffcl::kmeansplusplus