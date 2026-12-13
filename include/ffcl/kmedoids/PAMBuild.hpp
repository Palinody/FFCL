#pragma once

#include "ffcl/common/Constraints.hpp"
#include "ffcl/common/Views.hpp"
#include "ffcl/common/math/heuristics/Distances.hpp"
#include "ffcl/datastruct/matrix/PairwiseDistanceMatrix.hpp"
#include "ffcl/kmedoids/PAMUtils.hpp"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace ffcl::pam {

namespace detail {

// PAM's BUILD step: the first medoid minimises the total deviation, every next one is the candidate whose
// addition reduces it the most. `distance_of(left, right)` measures one pair and `nearest_distances(medoids)`
// returns every sample's distance to its nearest medoid; the total deviation of the first medoid is given.
template <typename DataType, typename DistanceOf, typename NearestDistances>
auto build(std::size_t             n_samples,
           std::size_t             n_medoids,
           DataType                total_deviation,
           std::size_t             first_medoid,
           const DistanceOf&       distance_of,
           const NearestDistances& nearest_distances)
    -> std::tuple<DataType, std::vector<std::size_t>, std::vector<DataType>> {
    if (n_medoids == 0 || n_medoids > n_samples) {
        throw std::invalid_argument("FFCL: PAM BUILD needs 1 <= n_medoids <= n_samples.");
    }
    auto medoids_indices = std::vector<std::size_t>(1, first_medoid);

    // the distance from every sample to the first medoid
    auto sample_to_nearest_medoid_distances = nearest_distances(medoids_indices);

    const auto is_medoid = [&](std::size_t sample_index) {
        return std::ranges::find(medoids_indices, sample_index) != medoids_indices.end();
    };
    // select the remaining medoids
    for (std::size_t medoid_index = 1; medoid_index < n_medoids; ++medoid_index) {
        // (∆TD*, x∗) ← (∞, null);
        auto selected_total_deviation = std::numeric_limits<double>::infinity();
        // the index of the next chosen medoid
        std::size_t selected_medoid_index = 0;
        // foreach x_c !∈ {m_1 , ..., m_i}
        for (std::size_t medoid_candidate_index = 0; medoid_candidate_index < n_samples; ++medoid_candidate_index) {
            if (is_medoid(medoid_candidate_index)) {
                continue;
            }
            // The total deviation after adding this candidate: every non-medoid sample keeps the nearer of its
            // current medoid and the candidate. The candidate's own distance is zero, so it is included too.
            auto candidate_total_deviation = 0.0;

            for (std::size_t other_sample_index = 0; other_sample_index < n_samples; ++other_sample_index) {
                if (is_medoid(other_sample_index)) {
                    continue;
                }
                const auto candidate_to_other_distance =
                    static_cast<double>(distance_of(medoid_candidate_index, other_sample_index));
                candidate_total_deviation +=
                    std::min(static_cast<double>(sample_to_nearest_medoid_distances[other_sample_index]),
                             candidate_to_other_distance);
            }
            // Ties keep the lowest index, which is the order the loop visits them in.
            if (candidate_total_deviation < selected_total_deviation) {
                selected_total_deviation = candidate_total_deviation;
                selected_medoid_index    = medoid_candidate_index;
            }
        }
        medoids_indices.emplace_back(selected_medoid_index);
        total_deviation = static_cast<DataType>(selected_total_deviation);
        // the distances from every sample to its nearest medoid, the new one included
        sample_to_nearest_medoid_distances = nearest_distances(medoids_indices);
    }
    return {total_deviation, medoids_indices, sample_to_nearest_medoid_distances};
}

}  // namespace detail

// From the samples.
template <floating_samples_view Samples>
auto build(const Samples& samples, std::size_t n_medoids) {
    using DataType = feature_type_t<Samples>;

    const auto [total_deviation, first_medoid] = utils::first_medoid_td_index_pair(samples);

    return detail::build<DataType>(
        ffcl::n_samples(samples),
        n_medoids,
        total_deviation,
        first_medoid,
        [&](std::size_t left_index, std::size_t right_index) -> DataType {
            return utils::sample_distance(samples, left_index, right_index);
        },
        [&](const std::vector<std::size_t>& medoids) {
            return utils::samples_to_nth_nearest_medoid_distances(samples, medoids, /*nth_closest=*/1);
        });
}

// From the precomputed distance matrix. The iterator version called `std::get` on the matrix and did not
// compile.
template <samples_view Samples>
auto build(const datastruct::PairwiseDistanceMatrix<Samples>& pairwise_distance_matrix, std::size_t n_medoids) {
    using DataType = feature_type_t<Samples>;

    const auto [total_deviation, first_medoid] = utils::first_medoid_td_index_pair(pairwise_distance_matrix);

    return detail::build<DataType>(
        pairwise_distance_matrix.n_rows(),
        n_medoids,
        total_deviation,
        first_medoid,
        [&](std::size_t left_index, std::size_t right_index) -> DataType {
            return pairwise_distance_matrix(left_index, right_index);
        },
        [&](const std::vector<std::size_t>& medoids) {
            return utils::samples_to_nth_nearest_medoid_distances(pairwise_distance_matrix, medoids, /*nth_closest=*/1);
        });
}

}  // namespace ffcl::pam
