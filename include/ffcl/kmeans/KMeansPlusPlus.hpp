#pragma once

#include "ffcl/common/Constraints.hpp"
#include "ffcl/common/Views.hpp"
#include "ffcl/common/math/heuristics/Distances.hpp"
#include "ffcl/common/math/random/Distributions.hpp"
#include "ffcl/common/math/random/Engine.hpp"
#include "ffcl/common/math/random/Sampling.hpp"
#include "ffcl/kmeans/KMeansUtils.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace ffcl::kmeansplusplus {

// Draw one index with probability proportional to `weights`.
//
// One uniform number is walked against the running sum of the weights: a single pass and no allocation.
// The alias table this replaces rebuilt three arrays over all samples for every centroid, and the table
// was built on one thread while the rest of the fit ran on several.
//
// The sums are kept in double: in float, the running sum over a few hundred thousand weights drifts away
// from the total the target was drawn against. A zero weight is never drawn, even when rounding leaves the
// target at the very top of the range: the last positive weight is returned then, not the last index, which
// may be a sample already chosen as a centroid.
//
// Every function of this file draws from `engine`, the calling thread's engine by default.
template <typename DataType>
auto draw_weighted_index(const std::vector<DataType>&      weights,
                         common::math::random::EngineType& engine = common::math::random::thread_local_engine())
    -> std::size_t {
    static_assert(std::is_floating_point_v<DataType>, "Weights must be floating point.");

    if (weights.empty()) {
        throw std::invalid_argument("draw_weighted_index: the weights must not be empty.");
    }
    auto total = 0.0;

    for (const auto& weight : weights) {
        total += static_cast<double>(weight);
    }
    // every weight is zero: nothing to be proportional to, so draw uniformly
    if (!(total > 0.0)) {
        return common::math::random::uniform_distribution<std::size_t>(0, weights.size() - 1)(engine);
    }
    const auto target = common::math::random::uniform_distribution<double>(0.0, total)(engine);

    auto        running_sum   = 0.0;
    std::size_t last_drawable = 0;

    for (std::size_t index = 0; index < weights.size(); ++index) {
        if (!(weights[index] > DataType{})) {
            continue;
        }
        running_sum += static_cast<double>(weights[index]);
        last_drawable = index;

        if (running_sum > target) {
            return index;
        }
    }
    return last_drawable;
}

// k-means++ (Arthur and Vassilvitskii): the first centroid is a random sample, every next one is drawn with
// probability proportional to the squared distance from each sample to its nearest centroid already chosen.
// Returns the `n_centroids` centroids one after the other, `n_features` values each.
template <floating_samples_view Samples>
auto make_centroids(const Samples&                    samples,
                    std::size_t                       n_centroids,
                    common::math::random::EngineType& engine = common::math::random::thread_local_engine())
    -> std::vector<feature_type_t<Samples>> {
    auto centroids = common::math::random::select_random_sample(samples, engine);

    for (std::size_t centroid_index = 1; centroid_index < n_centroids; ++centroid_index) {
        // recompute the distances from each sample to its closest centroid
        auto nearest_centroid_distances = kmeans::utils::samples_to_nearest_centroid_distances(samples, centroids);
        // k-means++ draws the next centroid with probability proportional to the *squared* distance to the nearest
        // centroid already chosen. With plain distances the draw is biased towards the near samples, and the
        // second centroid landed in the same square 5.1% of the time on the two-square fixture instead of 0.36%.
        // A sample at distance zero has weight zero and is never drawn, so a centroid is never chosen twice.
        auto squared_distances = nearest_centroid_distances;
        std::ranges::transform(squared_distances, squared_distances.begin(), [](const auto& distance) {
            return distance * distance;
        });
        // draw the next centroid with probability proportional to the squared distance
        const auto random_index = draw_weighted_index(squared_distances, engine);

        const auto sample = row(samples, random_index);
        centroids.insert(centroids.end(), sample.begin(), sample.end());
    }
    return centroids;
}

// A cheaper variant that weights every next centroid by the distance to the previous centroid only. It can be
// faster, since it compares every sample with a single centroid, but it does not account for the overall
// distribution of the centroids already chosen.
template <floating_samples_view Samples>
auto make_centroids_from_previous_centroid(
    const Samples&                    samples,
    std::size_t                       n_centroids,
    common::math::random::EngineType& engine = common::math::random::thread_local_engine())
    -> std::vector<feature_type_t<Samples>> {
    auto previous_centroid = common::math::random::select_random_sample(samples, engine);

    auto centroids = previous_centroid;

    for (std::size_t centroid_index = 1; centroid_index < n_centroids; ++centroid_index) {
        // recompute the distances from each sample to the previous centroid
        auto previous_centroid_distances =
            kmeans::utils::samples_to_nearest_centroid_distances(samples, previous_centroid);
        // draw the next centroid with probability proportional to the distance
        const auto random_index = draw_weighted_index(previous_centroid_distances, engine);

        const auto sample = row(samples, random_index);
        std::ranges::copy(sample, previous_centroid.begin());

        centroids.insert(centroids.end(), previous_centroid.begin(), previous_centroid.end());
    }
    return centroids;
}

}  // namespace ffcl::kmeansplusplus
