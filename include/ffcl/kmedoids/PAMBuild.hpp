#pragma once

#include "ffcl/common/Utils.hpp"
#include "ffcl/common/math/heuristics/Distances.hpp"
#include "ffcl/datastruct/matrix/PairwiseDistanceMatrix.hpp"
#include "ffcl/kmedoids/PAMUtils.hpp"

#include <algorithm>
#include <cstddef>
#include <iterator>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace ffcl::pam {

namespace detail {

// PAM's BUILD step: the first medoid minimises the total deviation, every next one is the candidate whose
// addition reduces it the most (ties go to the lowest sample index). `distance_of(left, right)` measures one
// pair and `nearest_distances(medoids)` returns every sample's distance to its nearest medoid. The total
// deviation returned is the sum of the nearest distances returned, so both describe the medoids returned.
template <typename DataType, typename DistanceOf, typename NearestDistances>
auto build(std::size_t             n_samples,
           std::size_t             n_medoids,
           std::size_t             first_medoid,
           const DistanceOf&       distance_of,
           const NearestDistances& nearest_distances)
    -> std::tuple<DataType, std::vector<std::size_t>, std::vector<DataType>> {
    auto medoids_indices = std::vector<std::size_t>(1, first_medoid);

    // the distance from every sample to the first medoid
    auto sample_to_nearest_medoid_distances = nearest_distances(medoids_indices);

    const auto is_medoid = [&medoids_indices](std::size_t sample_index) {
        return std::find(medoids_indices.begin(), medoids_indices.end(), sample_index) != medoids_indices.end();
    };
    // select the remaining medoids
    for (std::size_t medoid_index = 1; medoid_index < n_medoids; ++medoid_index) {
        // The candidate that reduces the total deviation the most is the one whose total deviation after the
        // addition is the lowest. That total is accumulated in sample order and in double, so two candidates
        // that tie exactly (common in 1-D, where the total deviation is flat between two samples) are not
        // split by rounding, and the strict comparison keeps the lowest index.
        auto        selected_total_deviation = std::numeric_limits<double>::infinity();
        std::size_t selected_medoid_index    = 0;
        // foreach x_c !∈ {m_1 , ..., m_i}
        for (std::size_t medoid_candidate_index = 0; medoid_candidate_index < n_samples; ++medoid_candidate_index) {
            if (is_medoid(medoid_candidate_index)) {
                continue;
            }
            // every sample keeps its nearest medoid or moves to the candidate, the candidate itself (at
            // distance 0) included
            auto total_deviation = 0.0;

            for (std::size_t other_sample_index = 0; other_sample_index < n_samples; ++other_sample_index) {
                total_deviation +=
                    static_cast<double>(std::min(sample_to_nearest_medoid_distances[other_sample_index],
                                                 distance_of(medoid_candidate_index, other_sample_index)));
            }
            if (total_deviation < selected_total_deviation) {
                selected_total_deviation = total_deviation;
                selected_medoid_index    = medoid_candidate_index;
            }
        }
        medoids_indices.emplace_back(selected_medoid_index);
        // the distances from every sample to its nearest medoid, the new one included
        sample_to_nearest_medoid_distances = nearest_distances(medoids_indices);
    }
    const auto total_deviation = std::accumulate(sample_to_nearest_medoid_distances.begin(),
                                                 sample_to_nearest_medoid_distances.end(),
                                                 DataType{0});

    return std::make_tuple(total_deviation, std::move(medoids_indices), std::move(sample_to_nearest_medoid_distances));
}

inline void validate_n_medoids(std::size_t n_samples, std::size_t n_medoids) {
    if (n_medoids == 0 || n_medoids > n_samples) {
        throw std::invalid_argument("FFCL: ffcl::pam::build needs 0 < n_medoids <= n_samples.");
    }
}

}  // namespace detail

/**
 * @brief PAM's greedy BUILD initialisation (Kaufman and Rousseeuw).
 *
 * The first medoid is the sample of least total deviation; every next one is the sample whose addition lowers
 * the total deviation the most, ties to the lowest index.
 *
 * @return (total deviation, medoid indices in the order they were chosen, distance of every sample to its
 * nearest medoid). The total deviation is the sum of those distances.
 * @throws std::invalid_argument unless 0 < n_medoids <= n_samples
 */
template <typename SamplesIterator>
auto build(const SamplesIterator& samples_range_first,
           const SamplesIterator& samples_range_last,
           std::size_t            n_features,
           std::size_t            n_medoids)
    -> std::tuple<typename std::iterator_traits<SamplesIterator>::value_type,
                  std::vector<std::size_t>,
                  std::vector<typename std::iterator_traits<SamplesIterator>::value_type>> {
    using DataType = typename std::iterator_traits<SamplesIterator>::value_type;

    const std::size_t n_samples =
        ffcl::common::validate_sample_shape(samples_range_first, samples_range_last, n_features);

    detail::validate_n_medoids(n_samples, n_medoids);

    const auto first_medoid =
        utils::first_medoid_td_index_pair(samples_range_first, samples_range_last, n_features).second;

    return detail::build<DataType>(
        n_samples,
        n_medoids,
        first_medoid,
        [&](std::size_t left_index, std::size_t right_index) -> DataType {
            return utils::sample_distance(samples_range_first, n_features, left_index, right_index);
        },
        [&](const std::vector<std::size_t>& medoids) {
            return utils::samples_to_nearest_medoid_distances(samples_range_first,
                                                              samples_range_last,
                                                              n_features,
                                                              medoids);
        });
}

/**
 * @brief The same BUILD over a precomputed pairwise distance matrix.
 */
template <typename SamplesIterator>
auto build(const ffcl::datastruct::PairwiseDistanceMatrix<SamplesIterator>& pairwise_distance_matrix,
           std::size_t                                                      n_medoids)
    -> std::tuple<typename std::iterator_traits<SamplesIterator>::value_type,
                  std::vector<std::size_t>,
                  std::vector<typename std::iterator_traits<SamplesIterator>::value_type>> {
    using DataType = typename std::iterator_traits<SamplesIterator>::value_type;

    const std::size_t n_samples = pairwise_distance_matrix.n_rows();

    detail::validate_n_medoids(n_samples, n_medoids);

    const auto first_medoid = utils::first_medoid_td_index_pair(pairwise_distance_matrix).second;

    return detail::build<DataType>(
        n_samples,
        n_medoids,
        first_medoid,
        [&](std::size_t left_index, std::size_t right_index) -> DataType {
            return pairwise_distance_matrix(left_index, right_index);
        },
        [&](const std::vector<std::size_t>& medoids) {
            return utils::samples_to_nearest_medoid_distances(pairwise_distance_matrix, medoids);
        });
}

}  // namespace ffcl::pam
