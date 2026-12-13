#pragma once

#include "ffcl/common/Constraints.hpp"
#include "ffcl/common/Views.hpp"
#include "ffcl/common/math/Finite.hpp"
#include "ffcl/common/math/heuristics/Distances.hpp"
#include "ffcl/common/math/statistics/Statistics.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <ranges>
#include <vector>

namespace ffcl::common::math::heuristics {

// Cluster labels as the silhouette functions accept them: a random access range of an integral type (a
// `std::vector`, a `std::span`, ...), one label per sample.
template <typename R>
concept cluster_labels_range =
    std::ranges::random_access_range<R> && std::ranges::sized_range<R> && cluster_label<std::ranges::range_value_t<R>>;

/**
 * @brief The number of samples of every cluster: one bin per label up to the largest one, so a label that never
 * appears in the middle gets a zero, and the labels past the largest one are not counted at all.
 * E.g. IN: {2, 2, 1, 0, 0, 1, 0, 2, 0, 5} -> OUT: {4, 2, 3, 0, 0, 1}
 */
template <cluster_labels_range Labels>
auto get_cluster_sizes(const Labels& cluster_labels) {
    using ClusterLabelType = std::ranges::range_value_t<Labels>;

    const auto histogram = ffcl::common::math::statistics::label_histogram(cluster_labels);

    return std::vector<ClusterLabelType>(histogram.begin(), histogram.end());
}

/**
 * @brief The cohesion: how well each sample fits its own cluster.
 * FORMULA:
 *    a[i] = 1 / (|C_{I}| - 1) * sum_{j in C_{I}, i != j}{d(i, j)}
 * NOTATION:
 *    i: data sample index
 *    C_{I}: cluster of the data sample with |C_{I}| the number of points belonging to cluster C_{I}
 *    d(i, j): distance between data points i and j. We subtract 1 to the division because d(i, i) is excluded
 */
template <floating_samples_view Samples, cluster_labels_range Labels>
auto cohesion(const Samples& samples, const Labels& cluster_labels) {
    using ElementType = feature_type_t<Samples>;

    const auto n_samples_value = n_samples(samples);
    const auto cluster_sizes   = get_cluster_sizes(cluster_labels);

    auto samples_cohesion_scores = std::vector<ElementType>(n_samples_value);

    for (std::size_t sample_index = 0; sample_index < n_samples_value; ++sample_index) {
        const auto centroid_index = static_cast<std::size_t>(cluster_labels[sample_index]);

        // every other sample of the same cluster
        for (std::size_t other_sample_index = 0; other_sample_index < n_samples_value; ++other_sample_index) {
            const auto other_centroid_index = static_cast<std::size_t>(cluster_labels[other_sample_index]);

            if ((centroid_index == other_centroid_index) && (sample_index != other_sample_index)) {
                samples_cohesion_scores[sample_index] +=
                    auto_distance(row(samples, sample_index), row(samples, other_sample_index));
            }
        }
        // the mean over the other samples of the cluster; a cluster of 0 or 1 sample is left as the sum
        const auto cluster_size = cluster_sizes[centroid_index];

        if (cluster_size > 1) {
            samples_cohesion_scores[sample_index] /= static_cast<ElementType>(cluster_size - 1);
        }
    }
    return samples_cohesion_scores;
}

/**
 * @brief The separation: the mean distance from each sample to the samples of the nearest other cluster.
 * FORMULA:
 *    b[i] = min_{I!=J} 1/|C_{J}| * sum_{J in C_{J}}{d(i, j)}
 * NOTATION:
 *    i: data sample index
 *    C_{j}: cluster of the data sample with |C_{j}| the number of points belonging to cluster C_{j}
 *    d(i, j): distance between data points i and j
 */
template <floating_samples_view Samples, cluster_labels_range Labels>
auto separation(const Samples& samples, const Labels& cluster_labels) {
    using ElementType = feature_type_t<Samples>;

    const auto n_samples_value = n_samples(samples);
    const auto cluster_sizes   = get_cluster_sizes(cluster_labels);

    auto samples_separation_scores = std::vector<ElementType>(n_samples_value);

    for (std::size_t sample_index = 0; sample_index < n_samples_value; ++sample_index) {
        const auto centroid_index = static_cast<std::size_t>(cluster_labels[sample_index]);

        // the sum of the distances to the samples of every other cluster
        auto sample_to_other_cluster_samples_distance_mean = std::vector<ElementType>(cluster_sizes.size());

        for (std::size_t other_sample_index = 0; other_sample_index < n_samples_value; ++other_sample_index) {
            const auto other_centroid_index = static_cast<std::size_t>(cluster_labels[other_sample_index]);

            if (centroid_index != other_centroid_index) {
                sample_to_other_cluster_samples_distance_mean[other_centroid_index] +=
                    auto_distance(row(samples, sample_index), row(samples, other_sample_index));
            }
        }
        // the mean per cluster; an empty cluster gets infinity so that it is never picked
        std::ranges::transform(sample_to_other_cluster_samples_distance_mean,
                               cluster_sizes,
                               sample_to_other_cluster_samples_distance_mean.begin(),
                               [](const auto& distance, const auto& cluster_size) {
                                   return cluster_size ? distance / static_cast<ElementType>(cluster_size)
                                                       : std::numeric_limits<ElementType>::infinity();
                               });
        // the sample's own cluster is not a candidate
        sample_to_other_cluster_samples_distance_mean[centroid_index] = std::numeric_limits<ElementType>::infinity();

        samples_separation_scores[sample_index] = std::ranges::min(sample_to_other_cluster_samples_distance_mean);
    }
    return samples_separation_scores;
}

/**
 * @brief The silhouette of every sample.
 * FORMULA:
 *      s[i] = (b[i] - a[i]) / (max(a[i], b[i])) and s[i] = 0 if |C{I}| = 1
 *      s[i]:
 *            1 - a[i]/b[i], if a[i] < b[i]
 *            0            , if a[i] = b[i]
 *            b[i]/a[i]-1  , if a[i] > b[i]
 *      Thus: s[i] in [-1, 1]
 */
template <floating_samples_view Samples, cluster_labels_range Labels>
auto silhouette(const Samples& samples, const Labels& cluster_labels) {
    using ElementType = feature_type_t<Samples>;

    // A NaN or infinite coordinate poisons every cohesion and separation it takes part in, so the scores
    // would be meaningless rather than merely wrong.
    validate_finite_samples(samples);

    const auto n_samples_value   = n_samples(samples);
    const auto cohesion_values   = cohesion(samples, cluster_labels);
    const auto separation_values = separation(samples, cluster_labels);

    auto samples_silhouette_scores = std::vector<ElementType>(n_samples_value);

    const auto cluster_sizes = get_cluster_sizes(cluster_labels);
    // A single cluster has no separation to measure: every score is zero, not one.
    const auto n_non_empty_clusters =
        std::ranges::count_if(cluster_sizes, [](const auto& cluster_size) { return cluster_size != 0; });

    if (n_non_empty_clusters <= 1) {
        return samples_silhouette_scores;
    }

    for (std::size_t sample_index = 0; sample_index < n_samples_value; ++sample_index) {
        const auto cluster_index = static_cast<std::size_t>(cluster_labels[sample_index]);

        // A singleton has no cohesion to compare against; its silhouette is defined as zero (Rousseeuw).
        if (cluster_sizes[cluster_index] <= 1) {
            samples_silhouette_scores[sample_index] = 0;
            continue;
        }
        const auto coh = cohesion_values[sample_index];
        const auto sep = separation_values[sample_index];

        if (coh < sep) {
            samples_silhouette_scores[sample_index] = static_cast<ElementType>(1) - coh / sep;

        } else if (coh > sep) {
            samples_silhouette_scores[sample_index] = sep / coh - static_cast<ElementType>(1);

        } else {
            samples_silhouette_scores[sample_index] = 0;
        }
    }
    return samples_silhouette_scores;
}

// The mean of the silhouette scores.
template <std::ranges::forward_range Scores>
requires floating_feature_value<std::ranges::range_value_t<Scores>> auto get_average_silhouette(
    const Scores& silhouette_scores) -> std::ranges::range_value_t<Scores> {
    using ElementType = std::ranges::range_value_t<Scores>;

    const auto n_elements = std::ranges::distance(silhouette_scores);

    if (n_elements == 0) {
        return ElementType{};
    }
    return std::accumulate(std::ranges::begin(silhouette_scores), std::ranges::end(silhouette_scores), ElementType{}) /
           static_cast<ElementType>(n_elements);
}

}  // namespace ffcl::common::math::heuristics
