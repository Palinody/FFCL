#pragma once

#include "ffcl/common/Constraints.hpp"
#include "ffcl/common/Views.hpp"
#include "ffcl/common/algorithms/NthNearest.hpp"
#include "ffcl/common/math/Infinity.hpp"
#include "ffcl/common/math/heuristics/Distances.hpp"
#include "ffcl/common/math/random/Distributions.hpp"
#include "ffcl/datastruct/matrix/PairwiseDistanceMatrix.hpp"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <tuple>
#include <vector>

namespace ffcl::pam::utils {

// The distance between two samples of a samples view. The rows carry the view's static feature extent, so a
// compile-time feature count picks the unrolled kernel.
template <floating_samples_view Samples>
auto sample_distance(const Samples& samples, std::size_t left_index, std::size_t right_index) {
    return ffcl::common::math::heuristics::auto_distance(row(samples, left_index), row(samples, right_index));
}

namespace detail {

inline void require_medoids(const std::vector<std::size_t>& medoids, std::size_t n_required) {
    if (medoids.empty()) {
        throw std::invalid_argument("Medoids indices vector shouldn't be empty.");
    }
    if (medoids.size() < n_required) {
        throw std::invalid_argument("Not enough medoids for the requested rank.");
    }
}

// The N nearest medoids of every sample, given a way to measure the distance from a sample to a medoid
// position.
template <std::size_t N, typename DistanceOf>
auto rank_medoids(std::size_t n_samples, std::size_t n_medoids, const DistanceOf& distance_of)
    -> std::vector<ffcl::common::algorithms::NearestReference<std::decay_t<decltype(distance_of(0, 0))>>> {
    using Distance = std::decay_t<decltype(distance_of(0, 0))>;

    auto ranking = std::vector<ffcl::common::algorithms::NearestReference<Distance>>(n_samples);

    for (std::size_t sample_index = 0; sample_index < n_samples; ++sample_index) {
        ranking[sample_index] = ffcl::common::algorithms::nth_nearest_reference<N>(
            n_medoids,
            [&](std::size_t medoid_position) { return distance_of(sample_index, medoid_position); });
    }
    return ranking;
}

template <typename Reference>
auto reference_indices(const std::vector<Reference>& references) -> std::vector<std::size_t> {
    auto indices = std::vector<std::size_t>(references.size());
    std::transform(references.begin(), references.end(), indices.begin(), [](const auto& reference) {
        return reference.index;
    });
    return indices;
}

template <typename Reference>
auto reference_distances(const std::vector<Reference>& references) -> std::vector<decltype(Reference{}.distance)> {
    auto distances = std::vector<decltype(Reference{}.distance)>(references.size());
    std::transform(references.begin(), references.end(), distances.begin(), [](const auto& reference) {
        return reference.distance;
    });
    return distances;
}

inline void require_rank(std::size_t nth_closest, std::size_t n_medoids) {
    if (nth_closest == 0 || nth_closest > n_medoids) {
        throw std::invalid_argument("nth_closest value should be inside range ]0, n_medoids].");
    }
}

}  // namespace detail

// --- the N nearest medoids of every sample ---------------------------------------------------------

// From the samples.
template <std::size_t N, floating_samples_view Samples>
auto samples_to_nth_nearest_medoids(const Samples& samples, const std::vector<std::size_t>& medoids) {
    detail::require_medoids(medoids, N);

    const std::size_t n_samples = ffcl::n_samples(samples);

    return detail::rank_medoids<N>(n_samples, medoids.size(), [&](std::size_t sample_index, std::size_t position) {
        return sample_distance(samples, medoids[position], sample_index);
    });
}

// From the precomputed distance matrix.
template <std::size_t N, samples_view Samples>
auto samples_to_nth_nearest_medoids(const ffcl::datastruct::PairwiseDistanceMatrix<Samples>& pairwise_distance_matrix,
                                    const std::vector<std::size_t>&                          medoids) {
    detail::require_medoids(medoids, N);

    const std::size_t n_samples = pairwise_distance_matrix.n_rows();

    return detail::rank_medoids<N>(n_samples, medoids.size(), [&](std::size_t sample_index, std::size_t position) {
        return pairwise_distance_matrix(medoids[position], sample_index);
    });
}

// --- indices --------------------------------------------------------------------------------------

template <floating_samples_view Samples>
std::vector<std::size_t> samples_to_nearest_medoid_indices(const Samples&                  samples,
                                                           const std::vector<std::size_t>& medoids) {
    return detail::reference_indices(samples_to_nth_nearest_medoids<1>(samples, medoids));
}

template <samples_view Samples>
std::vector<std::size_t> samples_to_nearest_medoid_indices(
    const ffcl::datastruct::PairwiseDistanceMatrix<Samples>& pairwise_distance_matrix,
    const std::vector<std::size_t>&                          medoids) {
    return detail::reference_indices(samples_to_nth_nearest_medoids<1>(pairwise_distance_matrix, medoids));
}

template <floating_samples_view Samples>
std::vector<std::size_t> samples_to_second_nearest_medoid_indices(const Samples&                  samples,
                                                                  const std::vector<std::size_t>& medoids) {
    return detail::reference_indices(samples_to_nth_nearest_medoids<2>(samples, medoids));
}

template <samples_view Samples>
std::vector<std::size_t> samples_to_second_nearest_medoid_indices(
    const ffcl::datastruct::PairwiseDistanceMatrix<Samples>& pairwise_distance_matrix,
    const std::vector<std::size_t>&                          medoids) {
    return detail::reference_indices(samples_to_nth_nearest_medoids<2>(pairwise_distance_matrix, medoids));
}

template <floating_samples_view Samples>
std::vector<std::size_t> samples_to_third_nearest_medoid_indices(const Samples&                  samples,
                                                                 const std::vector<std::size_t>& medoids) {
    return detail::reference_indices(samples_to_nth_nearest_medoids<3>(samples, medoids));
}

template <samples_view Samples>
std::vector<std::size_t> samples_to_third_nearest_medoid_indices(
    const ffcl::datastruct::PairwiseDistanceMatrix<Samples>& pairwise_distance_matrix,
    const std::vector<std::size_t>&                          medoids) {
    return detail::reference_indices(samples_to_nth_nearest_medoids<3>(pairwise_distance_matrix, medoids));
}

template <floating_samples_view Samples>
std::vector<std::size_t> samples_to_nth_nearest_medoid_indices(const Samples&                  samples,
                                                               const std::vector<std::size_t>& medoids,
                                                               std::size_t                     nth_closest = 1) {
    detail::require_medoids(medoids, 1);
    detail::require_rank(nth_closest, medoids.size());

    switch (nth_closest) {
    case 1:
        return samples_to_nearest_medoid_indices(samples, medoids);
    case 2:
        return samples_to_second_nearest_medoid_indices(samples, medoids);
    case 3:
        return samples_to_third_nearest_medoid_indices(samples, medoids);
    default:
        break;
    }
    // above three the rank is decided at run time, so the ranking is built once per sample and the
    // requested rank is read out of it
    const std::size_t n_samples = ffcl::n_samples(samples);

    auto indices = std::vector<std::size_t>(n_samples);
    for (std::size_t sample_index = 0; sample_index < n_samples; ++sample_index) {
        indices[sample_index] =
            ffcl::common::algorithms::nth_nearest_reference(nth_closest, medoids.size(), [&](std::size_t position) {
                return sample_distance(samples, medoids[position], sample_index);
            }).index;
    }
    return indices;
}

template <samples_view Samples>
std::vector<std::size_t> samples_to_nth_nearest_medoid_indices(
    const ffcl::datastruct::PairwiseDistanceMatrix<Samples>& pairwise_distance_matrix,
    const std::vector<std::size_t>&                          medoids,
    std::size_t                                              nth_closest = 1) {
    detail::require_medoids(medoids, 1);
    detail::require_rank(nth_closest, medoids.size());

    switch (nth_closest) {
    case 1:
        return samples_to_nearest_medoid_indices(pairwise_distance_matrix, medoids);
    case 2:
        return samples_to_second_nearest_medoid_indices(pairwise_distance_matrix, medoids);
    case 3:
        return samples_to_third_nearest_medoid_indices(pairwise_distance_matrix, medoids);
    default:
        break;
    }
    const std::size_t n_samples = pairwise_distance_matrix.n_rows();

    auto indices = std::vector<std::size_t>(n_samples);
    for (std::size_t sample_index = 0; sample_index < n_samples; ++sample_index) {
        indices[sample_index] =
            ffcl::common::algorithms::nth_nearest_reference(nth_closest, medoids.size(), [&](std::size_t position) {
                return pairwise_distance_matrix(medoids[position], sample_index);
            }).index;
    }
    return indices;
}

// --- distances ------------------------------------------------------------------------------------

template <floating_samples_view Samples>
std::vector<feature_type_t<Samples>> samples_to_nearest_medoid_distances(const Samples&                  samples,
                                                                         const std::vector<std::size_t>& medoids) {
    return detail::reference_distances(samples_to_nth_nearest_medoids<1>(samples, medoids));
}

template <samples_view Samples>
std::vector<feature_type_t<Samples>> samples_to_nearest_medoid_distances(
    const ffcl::datastruct::PairwiseDistanceMatrix<Samples>& pairwise_distance_matrix,
    const std::vector<std::size_t>&                          medoids) {
    return detail::reference_distances(samples_to_nth_nearest_medoids<1>(pairwise_distance_matrix, medoids));
}

template <floating_samples_view Samples>
std::vector<feature_type_t<Samples>> samples_to_second_nearest_medoid_distances(
    const Samples&                  samples,
    const std::vector<std::size_t>& medoids) {
    return detail::reference_distances(samples_to_nth_nearest_medoids<2>(samples, medoids));
}

template <samples_view Samples>
std::vector<feature_type_t<Samples>> samples_to_second_nearest_medoid_distances(
    const ffcl::datastruct::PairwiseDistanceMatrix<Samples>& pairwise_distance_matrix,
    const std::vector<std::size_t>&                          medoids) {
    return detail::reference_distances(samples_to_nth_nearest_medoids<2>(pairwise_distance_matrix, medoids));
}

template <floating_samples_view Samples>
std::vector<feature_type_t<Samples>> samples_to_third_nearest_medoid_distances(
    const Samples&                  samples,
    const std::vector<std::size_t>& medoids) {
    return detail::reference_distances(samples_to_nth_nearest_medoids<3>(samples, medoids));
}

template <samples_view Samples>
std::vector<feature_type_t<Samples>> samples_to_third_nearest_medoid_distances(
    const ffcl::datastruct::PairwiseDistanceMatrix<Samples>& pairwise_distance_matrix,
    const std::vector<std::size_t>&                          medoids) {
    return detail::reference_distances(samples_to_nth_nearest_medoids<3>(pairwise_distance_matrix, medoids));
}

template <floating_samples_view Samples>
std::vector<feature_type_t<Samples>> samples_to_nth_nearest_medoid_distances(const Samples&                  samples,
                                                                             const std::vector<std::size_t>& medoids,
                                                                             std::size_t nth_closest = 1) {
    detail::require_medoids(medoids, 1);
    detail::require_rank(nth_closest, medoids.size());

    switch (nth_closest) {
    case 1:
        return samples_to_nearest_medoid_distances(samples, medoids);
    case 2:
        return samples_to_second_nearest_medoid_distances(samples, medoids);
    case 3:
        return samples_to_third_nearest_medoid_distances(samples, medoids);
    default:
        break;
    }
    using DataType = feature_type_t<Samples>;

    const std::size_t n_samples = ffcl::n_samples(samples);

    auto distances = std::vector<DataType>(n_samples);
    for (std::size_t sample_index = 0; sample_index < n_samples; ++sample_index) {
        distances[sample_index] =
            ffcl::common::algorithms::nth_nearest_reference(nth_closest, medoids.size(), [&](std::size_t position) {
                return sample_distance(samples, medoids[position], sample_index);
            }).distance;
    }
    return distances;
}

template <samples_view Samples>
std::vector<feature_type_t<Samples>> samples_to_nth_nearest_medoid_distances(
    const ffcl::datastruct::PairwiseDistanceMatrix<Samples>& pairwise_distance_matrix,
    const std::vector<std::size_t>&                          medoids,
    std::size_t                                              nth_closest = 1) {
    detail::require_medoids(medoids, 1);
    detail::require_rank(nth_closest, medoids.size());

    switch (nth_closest) {
    case 1:
        return samples_to_nearest_medoid_distances(pairwise_distance_matrix, medoids);
    case 2:
        return samples_to_second_nearest_medoid_distances(pairwise_distance_matrix, medoids);
    case 3:
        return samples_to_third_nearest_medoid_distances(pairwise_distance_matrix, medoids);
    default:
        break;
    }
    using DataType = feature_type_t<Samples>;

    const std::size_t n_samples = pairwise_distance_matrix.n_rows();

    auto distances = std::vector<DataType>(n_samples);
    for (std::size_t sample_index = 0; sample_index < n_samples; ++sample_index) {
        distances[sample_index] =
            ffcl::common::algorithms::nth_nearest_reference(nth_closest, medoids.size(), [&](std::size_t position) {
                return pairwise_distance_matrix(medoids[position], sample_index);
            }).distance;
    }
    return distances;
}

// One flag per sample, set for the samples in `medoids`. The swap loops skip the current medoids with it: the
// buffers cannot tell, since a duplicate of a medoid is at distance zero from it too and the nearest-medoid tie
// between them can go either way.
inline auto make_medoid_flags(std::size_t n_samples, const std::vector<std::size_t>& medoids) -> std::vector<bool> {
    auto medoid_flags = std::vector<bool>(n_samples);
    for (const auto medoid_index : medoids) {
        medoid_flags[medoid_index] = true;
    }
    return medoid_flags;
}

// --- rescans --------------------------------------------------------------------------------------

// The nearest medoid of a sample among the medoid positions that are not excluded. The scan starts from
// `fallback`, so a tie keeps the fallback position. This is the rescan the swap code needs after a medoid
// has been replaced: the buffers of the other samples still hold the old medoid.
template <typename DataType, typename DistanceOf>
auto rescan_nearest_medoid(std::size_t                        n_medoids,
                           const DistanceOf&                  distance_of,
                           std::initializer_list<std::size_t> excluded,
                           std::size_t                        fallback_index,
                           const DataType&                    fallback_distance) -> std::pair<std::size_t, DataType> {
    auto best_index    = fallback_index;
    auto best_distance = fallback_distance;

    for (std::size_t medoid_index = 0; medoid_index < n_medoids; ++medoid_index) {
        auto is_excluded = false;
        for (const auto excluded_index : excluded) {
            is_excluded = is_excluded || medoid_index == excluded_index;
        }
        if (is_excluded) {
            continue;
        }
        const auto candidate = distance_of(medoid_index);

        if (candidate < best_distance) {
            best_index    = medoid_index;
            best_distance = candidate;
        }
    }
    return {best_index, best_distance};
}

// --- losses ---------------------------------------------------------------------------------------

// `numerator / denominator` computed in `LossType`, or zero when the denominator is zero: a medoid silhouette ratio,
// wider than the distances. A distance is never negative, so only an exact zero is special. A tolerance on the
// denominator would read every distance below it as zero, and the medoids would depend on the scale of the samples.
template <std::floating_point LossType, floating_feature_value DataType>
auto silhouette_ratio(const LossType& numerator, const DataType& denominator) -> LossType {
    return denominator > DataType{0} ? numerator / static_cast<LossType>(denominator) : LossType{0};
}

// The losses are accumulated in `LossType`, which may be wider than the distances.
template <typename DataType, typename LossType = DataType>
std::vector<LossType> compute_losses_with_closest_medoid_removal(
    const std::vector<std::size_t>& nearest_medoid_indices,
    const std::vector<DataType>&    nearest_medoid_distances,
    const std::vector<DataType>&    second_nearest_medoid_distances,
    std::size_t                     n_medoids) {
    const std::size_t n_samples = nearest_medoid_indices.size();

    // The positive loss of removing medoid m_i and assigning all of its members to the next best alternative
    auto delta_td_mi = std::vector<LossType>(n_medoids);

    for (std::size_t sample_index = 0; sample_index < n_samples; ++sample_index) {
        // get the index of the nearest medoid w.r.t. the current sample
        const auto nearest_medoid_index = nearest_medoid_indices[sample_index];
        // accumulate the variation in total deviation for the correct medoid index
        delta_td_mi[nearest_medoid_index] += static_cast<LossType>(second_nearest_medoid_distances[sample_index]) -
                                             static_cast<LossType>(nearest_medoid_distances[sample_index]);
    }
    return delta_td_mi;
}

// The losses, and the ratios they sum, are computed in `LossType`, which may be wider than the distances. A ratio
// is still zero when its denominator is zero in `DataType`.
template <typename DataType, typename LossType = DataType>
std::vector<LossType> compute_losses_with_silhouette_medoid_removal(
    const std::vector<std::size_t>& nearest_medoid_indices,
    const std::vector<std::size_t>& second_nearest_medoid_indices,
    const std::vector<DataType>&    nearest_medoid_distances,
    const std::vector<DataType>&    second_nearest_medoid_distances,
    const std::vector<DataType>&    third_nearest_medoid_distances,
    std::size_t                     n_medoids) {
    const std::size_t n_samples = nearest_medoid_indices.size();

    // The positive loss of removing medoid m_i and assigning all of its members to the next best alternative
    auto delta_td_mi = std::vector<LossType>(n_medoids);

    for (std::size_t sample_index = 0; sample_index < n_samples; ++sample_index) {
        // get the index of the nearest medoid w.r.t. the current sample
        const auto index_1 = nearest_medoid_indices[sample_index];
        // get the index of the second nearest medoid w.r.t. the current sample
        const auto index_2 = second_nearest_medoid_indices[sample_index];
        // distance from the current sample to its nearest medoid
        const auto distance_1 = nearest_medoid_distances[sample_index];
        // distance from the current sample to its second nearest medoid
        const auto distance_2 = second_nearest_medoid_distances[sample_index];
        // distance from the current sample to its third nearest medoid
        const auto distance_3 = third_nearest_medoid_distances[sample_index];
        // accumulate the variation in total deviation for the correct medoid index
        delta_td_mi[index_1] +=
            silhouette_ratio<LossType>(distance_1, distance_2) - silhouette_ratio<LossType>(distance_2, distance_3);
        delta_td_mi[index_2] +=
            silhouette_ratio<LossType>(distance_1, distance_2) - silhouette_ratio<LossType>(distance_1, distance_3);
    }
    return delta_td_mi;
}

// --- the first medoid -----------------------------------------------------------------------------

template <floating_samples_view Samples>
std::pair<feature_type_t<Samples>, std::size_t> first_medoid_td_index_pair(const Samples& samples) {
    using DataType = feature_type_t<Samples>;

    const std::size_t n_samples = ffcl::n_samples(samples);

    std::size_t selected_medoid = 0;
    auto        total_deviation = ffcl::common::infinity<DataType>();
    // choose the first medoid
    for (std::size_t medoid_candidate_index = 0; medoid_candidate_index < n_samples; ++medoid_candidate_index) {
        // total deviation accumulator w.r.t. current candidate medoid and all the other points
        DataType loss_acc = 0;
        for (std::size_t other_sample_index = 0; other_sample_index < n_samples; ++other_sample_index) {
            // the following should be done if other_sample_index != medoid_candidate_index
            // but the distance would be 0 anyway with dist(other_sample, medoid_candidate)
            loss_acc += sample_distance(samples, medoid_candidate_index, other_sample_index);
        }
        // if the candidate total deviation is lower than the current total deviation
        if (loss_acc < total_deviation) {
            // update the current total deviation
            total_deviation = loss_acc;
            // save the chosen medoid index
            selected_medoid = medoid_candidate_index;
        }
    }
    return {total_deviation, selected_medoid};
}

template <samples_view Samples>
std::pair<feature_type_t<Samples>, std::size_t> first_medoid_td_index_pair(
    const ffcl::datastruct::PairwiseDistanceMatrix<Samples>& pairwise_distance_matrix) {
    using DataType = feature_type_t<Samples>;

    const std::size_t n_samples = pairwise_distance_matrix.n_rows();

    std::size_t selected_medoid = 0;
    auto        total_deviation = ffcl::common::infinity<DataType>();
    // choose the first medoid
    for (std::size_t medoid_candidate_index = 0; medoid_candidate_index < n_samples; ++medoid_candidate_index) {
        // total deviation accumulator w.r.t. current candidate medoid and all the other points
        DataType loss_acc = 0;
        for (std::size_t other_sample_index = 0; other_sample_index < n_samples; ++other_sample_index) {
            // the following should be done if other_sample_index != medoid_candidate_index
            // but the distance would be 0 anyway with dist(other_sample, medoid_candidate)
            loss_acc += pairwise_distance_matrix(medoid_candidate_index, other_sample_index);
        }
        // if the candidate total deviation is lower than the current total deviation
        if (loss_acc < total_deviation) {
            // update the current total deviation
            total_deviation = loss_acc;
            // save the chosen medoid index
            selected_medoid = medoid_candidate_index;
        }
    }
    return {total_deviation, selected_medoid};
}

// The features of every medoid, one after the other.
template <floating_samples_view Samples>
std::vector<feature_type_t<Samples>> medoids_to_centroids(const Samples&                  samples,
                                                          const std::vector<std::size_t>& medoids) {
    auto centroids = std::vector<feature_type_t<Samples>>();
    centroids.reserve(medoids.size() * ffcl::n_features(samples));

    for (const auto medoid : medoids) {
        const auto features = row(samples, medoid);
        centroids.insert(centroids.end(), features.begin(), features.end());
    }
    return centroids;
}

}  // namespace ffcl::pam::utils
