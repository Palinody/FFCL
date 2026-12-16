#pragma once

#include "ffcl/common/Utils.hpp"
#include "ffcl/common/math/Finite.hpp"
#include "ffcl/common/math/heuristics/Distances.hpp"
#include "ffcl/common/math/statistics/Statistics.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace ffcl::common::math::heuristics {

// The type of the cohesion, separation and silhouette scores: the feature type when it is floating point,
// double otherwise. The scores are means and ratios; in an integral type every silhouette score
// truncated to -1, 0 or 1.
template <typename ElementType>
using SilhouetteScoreType = std::conditional_t<std::is_floating_point_v<ElementType>, ElementType, double>;

// One cluster label per sample, each in [0, n_samples]: the scores read the label of every sample, and a
// shorter label range was read past its end; the cluster sizes are counted in one bin per label value, and a
// label of SIZE_MAX wrapped the bin count to 0 and was counted out of the empty histogram. The bound keeps
// that histogram O(n_samples) and admits clusters numbered from 0 (KMeans, KMedoids) as well as from 1 with
// 0 for noise (DBSCAN). Shape and range checks, so they do not depend on FFCL_VALIDATE_INPUT.
template <typename ClusterLabelsIterator>
void validate_cluster_labels(const ClusterLabelsIterator& cluster_labels_range_first,
                             const ClusterLabelsIterator& cluster_labels_range_last,
                             std::size_t                  n_samples) {
    using ClusterLabelType = typename std::iterator_traits<ClusterLabelsIterator>::value_type;

    const auto n_labels =
        static_cast<std::size_t>(std::distance(cluster_labels_range_first, cluster_labels_range_last));
    if (n_labels != n_samples) {
        throw std::invalid_argument("FFCL: the silhouette needs one cluster label per sample (" +
                                    std::to_string(n_labels) + " labels, " + std::to_string(n_samples) + " samples).");
    }
    const auto is_out_of_range = [n_samples](const ClusterLabelType& label) {
        if constexpr (std::is_signed_v<ClusterLabelType>) {
            if (label < 0) {
                return true;
            }
        }
        return static_cast<std::uintmax_t>(label) > n_samples;
    };
    if (std::any_of(cluster_labels_range_first, cluster_labels_range_last, is_out_of_range)) {
        throw std::invalid_argument("FFCL: the silhouette needs cluster labels in [0, n_samples] (" +
                                    std::to_string(n_samples) + " samples).");
    }
}

/**
 * @brief counts the number of samples associated to a centroid
 * The size of the resulting container is max_element(in_container) + 1
 * E.g.:
 * Each element is the centroid index associated with a sample:
 *      IN: {2, 2, 1, 0, 0, 1, 0, 2, 0, 5}
 * Each element is the count of centroid indices found for each centroid. The number of elements in the array is equal
 * to the max centroid index found + 1:
 *      OUT: {4, 2, 3, 0, 0, 1}
 * WARN: this method will discard the last centroid(s) ind(ex/ices) is they don't have been associated with any sample
 * since the function won't be able to find them by index. However, if the last centroid index has been associated with
 * at least one sample, then the smaller centroid indices will be automatically set to 0 as in the example shown above.
 *
 * @tparam ClusterLabelsIterator
 * @param cluster_labels_range_first
 * @param cluster_labels_range_last
 * @return std::vector<std::size_t>
 */
template <typename ClusterLabelsIterator>
auto get_cluster_sizes(const ClusterLabelsIterator& cluster_labels_range_first,
                       const ClusterLabelsIterator& cluster_labels_range_last) {
    using ClusterLabelType = typename std::iterator_traits<ClusterLabelsIterator>::value_type;

    static_assert(std::is_integral<ClusterLabelType>::value, "Cluster labels must be integer.");

    // one bin past the largest label. The sizes are counts, not labels: held in the label type, a cluster
    // of 256 samples with std::uint8_t labels had size 0.
    return ffcl::common::math::statistics::label_histogram(cluster_labels_range_first, cluster_labels_range_last);
}
/**
 * @brief The cohesion can be interpreted as a measure of how well each data samples are assigned to a cluster.
 * FORMULA:
 *    a[i] = 1 / (|C_{I}| - 1) * sum_{j in C_{I}, i != j}{d(i, j)}
 * NOTATION:
 *    i: data sample index
 *    C_{I}: cluster of the data sample with |C_{I}| the number of points belonging to cluster C_{I}
 *    d(i, j): distance between data points i and j. We subtract 1 to the division because d(i, i) is excluded
 *
 * @tparam SamplesIterator
 * @tparam ClusterLabelsIterator
 * @param samples_range_first
 * @param samples_range_last
 * @param n_features
 * @param cluster_labels_range_first
 * @param cluster_labels_range_last
 * @return std::vector<SilhouetteScoreType<the feature type>>
 */
template <typename SamplesIterator, typename ClusterLabelsIterator>
auto cohesion(const SamplesIterator&       samples_range_first,
              const SamplesIterator&       samples_range_last,
              std::size_t                  n_features,
              const ClusterLabelsIterator& cluster_labels_range_first,
              const ClusterLabelsIterator& cluster_labels_range_last) {
    using ElementType = typename std::iterator_traits<SamplesIterator>::value_type;

    using ClusterLabelType = typename std::iterator_traits<ClusterLabelsIterator>::value_type;

    static_assert(std::is_trivial_v<ElementType>, "ElementType must be trivial.");

    using ScoreType = SilhouetteScoreType<ElementType>;

    static_assert(std::is_integral<ClusterLabelType>::value, "Cluster labels must be integer.");

    const auto n_samples = validate_sample_shape(samples_range_first, samples_range_last, n_features);

    validate_cluster_labels(cluster_labels_range_first, cluster_labels_range_last, n_samples);

    const auto cluster_sizes = get_cluster_sizes(cluster_labels_range_first, cluster_labels_range_last);

    auto samples_cohesion_scores = std::vector<ScoreType>(n_samples);

    for (std::size_t sample_index = 0; sample_index < n_samples; ++sample_index) {
        // get the centroid associated to the current sample
        const std::size_t centroid_index = cluster_labels_range_first[sample_index];
        // iterate over all the other data samples by skipping when i == j or C_I != C_J
        for (std::size_t other_sample_index = 0; other_sample_index < n_samples; ++other_sample_index) {
            // get the centroid associated to the other sample
            const std::size_t other_centroid_index = cluster_labels_range_first[other_sample_index];
            // compute distance only when sample is not itself and belongs to the same cluster
            if ((centroid_index == other_centroid_index) && (sample_index != other_sample_index)) {
                // accumulate the squared distances
                samples_cohesion_scores[sample_index] += static_cast<ScoreType>(
                    auto_distance(samples_range_first + sample_index * n_features,
                                  samples_range_first + sample_index * n_features + n_features,
                                  samples_range_first + other_sample_index * n_features,
                                  samples_range_first + other_sample_index * n_features + n_features));
            }
        }
        // number of samples in the current centroid
        const auto cluster_size = cluster_sizes[centroid_index];
        // normalise the sum of the distances from the current sample to all the other samples in the same centroid
        // divide by one if the cluster contains 0 or 1 sample
        if (cluster_size > 1) {
            samples_cohesion_scores[sample_index] /= static_cast<ScoreType>(cluster_size - 1);
        }
    }
    return samples_cohesion_scores;
}
/**
 * @brief The separation measures the dissimilarity of a sample i from a cluster I to a cluster J, with I != J.
 * The cluster with the smallest mean dissimilarity is said to be the "neighboring cluster" of i because it is the next
 * best fit cluster for point i.
 * FORMULA:
 *    b[i] = min_{I!=J} 1/|C_{J}| * sum_{J in C_{J}}{d(i, j)}
 * NOTATION:
 *    i: data sample index
 *    C_{j}: cluster of the data sample with |C_{j}| the number of points belonging to cluster C_{j}
 *    d(i, j): distance between data points i and j
 *
 * @tparam SamplesIterator
 * @tparam ClusterLabelsIterator
 * @param samples_range_first
 * @param samples_range_last
 * @param n_features
 * @param cluster_labels_range_first
 * @param cluster_labels_range_last
 * @return std::vector<SilhouetteScoreType<the feature type>>
 */
template <typename SamplesIterator, typename ClusterLabelsIterator>
auto separation(const SamplesIterator&       samples_range_first,
                const SamplesIterator&       samples_range_last,
                std::size_t                  n_features,
                const ClusterLabelsIterator& cluster_labels_range_first,
                const ClusterLabelsIterator& cluster_labels_range_last) {
    using ElementType = typename std::iterator_traits<SamplesIterator>::value_type;

    using ClusterLabelType = typename std::iterator_traits<ClusterLabelsIterator>::value_type;

    static_assert(std::is_trivial_v<ElementType>, "ElementType must be trivial.");

    using ScoreType = SilhouetteScoreType<ElementType>;

    static_assert(std::is_integral<ClusterLabelType>::value, "Cluster labels must be integer.");

    const auto n_samples = validate_sample_shape(samples_range_first, samples_range_last, n_features);

    validate_cluster_labels(cluster_labels_range_first, cluster_labels_range_last, n_samples);

    const auto cluster_sizes = get_cluster_sizes(cluster_labels_range_first, cluster_labels_range_last);

    auto samples_separation_scores = std::vector<ScoreType>(n_samples);

    for (std::size_t sample_index = 0; sample_index < n_samples; ++sample_index) {
        // get the centroid associated to the current sample
        const std::size_t centroid_index = cluster_labels_range_first[sample_index];
        // the sum of distances from the current sample to other samples from different centroids
        auto sample_to_other_cluster_samples_distance_mean = std::vector<ScoreType>(cluster_sizes.size());
        // iterate over all the other data samples (j) that dont belong to the same cluster
        for (std::size_t other_sample_index = 0; other_sample_index < n_samples; ++other_sample_index) {
            // get the centroid associated to the other sample
            const std::size_t other_centroid_index = cluster_labels_range_first[other_sample_index];
            // compute distance only when sample belongs to a different cluster
            if (centroid_index != other_centroid_index) {
                // accumulate the squared distances for the correct centroid index
                sample_to_other_cluster_samples_distance_mean[other_centroid_index] += static_cast<ScoreType>(
                    auto_distance(samples_range_first + sample_index * n_features,
                                  samples_range_first + sample_index * n_features + n_features,
                                  samples_range_first + other_sample_index * n_features,
                                  samples_range_first + other_sample_index * n_features + n_features));
            }
        }
        // normalize each cluster mean distance sum by each cluster's number of samples
        // destination_i = source_i / n if n != 0 else infinity
        std::transform(
            sample_to_other_cluster_samples_distance_mean.begin(),
            sample_to_other_cluster_samples_distance_mean.end(),
            cluster_sizes.begin(),
            sample_to_other_cluster_samples_distance_mean.begin(),
            [](const auto& distance, const auto& cluster_size) {
                // if cluster size is zero, set distance mean to infinity so that it doesnt
                // get picked otherwise normalize by dividing normally
                return (cluster_size ? distance / static_cast<ScoreType>(cluster_size) : common::infinity<ScoreType>());
            });
        // set the current cluster index distance value to infinity so that it doesnt get chosen
        sample_to_other_cluster_samples_distance_mean[centroid_index] = common::infinity<ScoreType>();
        // normalise the sum of the distances from the current sample to all the other samples in the same cluster
        samples_separation_scores[sample_index] =
            *std::min_element(sample_to_other_cluster_samples_distance_mean.begin(),
                              sample_to_other_cluster_samples_distance_mean.end());
    }
    return samples_separation_scores;
}
/**
 * @brief The silhouette score of every sample (Rousseeuw 1987, as in scikit-learn).
 * FORMULA:
 *      s[i] = (b[i] - a[i]) / (max(a[i], b[i])) and s[i] = 0 if |C{I}| = 1
 *      s[i]:
 *            1 - a[i]/b[i], if a[i] < b[i]
 *            0            , if a[i] = b[i]
 *            b[i]/a[i]-1  , if a[i] > b[i]
 *      Thus: s[i] in [-1, 1]
 * A sample alone in its cluster scores 0, and so does every sample when there is only one non-empty
 * cluster (there is no other cluster to be separated from).
 *
 * @tparam SamplesIterator
 * @tparam ClusterLabelsIterator
 * @param samples_range_first
 * @param samples_range_last
 * @param n_features
 * @param cluster_labels_range_first
 * @param cluster_labels_range_last
 */
template <typename SamplesIterator, typename ClusterLabelsIterator>
auto silhouette(const SamplesIterator&       samples_range_first,
                const SamplesIterator&       samples_range_last,
                std::size_t                  n_features,
                const ClusterLabelsIterator& cluster_labels_range_first,
                const ClusterLabelsIterator& cluster_labels_range_last) {
    using ElementType = typename std::iterator_traits<SamplesIterator>::value_type;

    using ClusterLabelType = typename std::iterator_traits<ClusterLabelsIterator>::value_type;

    static_assert(std::is_trivial_v<ElementType>, "ElementType must be trivial.");

    using ScoreType = SilhouetteScoreType<ElementType>;

    static_assert(std::is_integral<ClusterLabelType>::value, "Cluster labels must be integer.");

    const auto n_samples = validate_sample_shape(samples_range_first, samples_range_last, n_features);

    validate_cluster_labels(cluster_labels_range_first, cluster_labels_range_last, n_samples);

#if FFCL_VALIDATE_INPUT == 1
    validate_finite_samples(samples_range_first, samples_range_last);
#endif

    const auto cluster_sizes = get_cluster_sizes(cluster_labels_range_first, cluster_labels_range_last);

    // with a single non-empty cluster no sample has a neighbouring cluster, so every score is 0
    if (std::count_if(cluster_sizes.begin(), cluster_sizes.end(), [](const auto& size) { return size != 0; }) < 2) {
        return std::vector<ScoreType>(n_samples, static_cast<ScoreType>(0));
    }

    const auto cohesion_values = cohesion(samples_range_first,
                                          samples_range_last,
                                          n_features,
                                          cluster_labels_range_first,
                                          cluster_labels_range_last);

    const auto separation_values = separation(samples_range_first,
                                              samples_range_last,
                                              n_features,
                                              cluster_labels_range_first,
                                              cluster_labels_range_last);

    auto samples_silhouette_scores = std::vector<ScoreType>(n_samples);

    for (std::size_t sample_index = 0; sample_index < n_samples; ++sample_index) {
        const auto coh = cohesion_values[sample_index];
        const auto sep = separation_values[sample_index];

        // a sample alone in its cluster has no cohesion to compare with: its score is 0, not 1
        if (cluster_sizes[static_cast<std::size_t>(cluster_labels_range_first[sample_index])] == 1) {
            samples_silhouette_scores[sample_index] = 0;

        } else if (coh < sep) {
            samples_silhouette_scores[sample_index] = static_cast<ScoreType>(1) - coh / sep;

        } else if (coh > sep) {
            samples_silhouette_scores[sample_index] = sep / coh - static_cast<ScoreType>(1);

        } else {
            samples_silhouette_scores[sample_index] = 0;
        }
    }
    return samples_silhouette_scores;
}

// The mean of the silhouette scores. The mean of an empty range is defined as 0.
template <typename SamplesIterator>
auto get_average_silhouette(const SamplesIterator& silhouette_range_first, const SamplesIterator& silhouette_range_last)
    -> typename std::iterator_traits<SamplesIterator>::value_type {
    using ElementType = typename std::iterator_traits<SamplesIterator>::value_type;

    const auto n_elements = std::distance(silhouette_range_first, silhouette_range_last);

    if (n_elements == 0) {
        return static_cast<ElementType>(0);
    }

    return std::accumulate(silhouette_range_first, silhouette_range_last, static_cast<ElementType>(0)) / n_elements;
}

}  // namespace ffcl::common::math::heuristics
