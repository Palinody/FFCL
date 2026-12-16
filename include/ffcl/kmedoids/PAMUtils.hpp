#pragma once

#include "ffcl/common/Utils.hpp"
#include "ffcl/common/algorithms/NthNearest.hpp"
#include "ffcl/common/math/heuristics/Distances.hpp"
#include "ffcl/common/math/random/Distributions.hpp"
#include "ffcl/datastruct/matrix/PairwiseDistanceMatrix.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
#include <tuple>
#include <vector>

namespace ffcl::pam::utils {

// The medoid silhouette ratio `numerator / denominator`, 0 when the denominator is 0. Distances are never
// negative, so only an exact 0 is special. common::division tests the denominator against an absolute
// epsilon: every distance below it counted as 0, and FasterMSC gave other medoids for the same samples
// scaled by 1e-8.
template <typename T, typename U>
constexpr auto silhouette_ratio(const T& numerator, const U& denominator) -> std::common_type_t<T, U> {
    using ResultType = std::common_type_t<T, U>;
    return denominator > U{0} ? static_cast<ResultType>(numerator) / static_cast<ResultType>(denominator)
                              : ResultType{0};
}

// The distance between two samples of the flat sample array.
template <typename SamplesIterator>
auto sample_distance(const SamplesIterator& samples_range_first,
                     std::size_t            n_features,
                     std::size_t            left_index,
                     std::size_t            right_index) {
    return ffcl::common::math::heuristics::auto_distance(
        samples_range_first + static_cast<std::ptrdiff_t>(left_index * n_features),
        samples_range_first + static_cast<std::ptrdiff_t>((left_index + 1) * n_features),
        samples_range_first + static_cast<std::ptrdiff_t>(right_index * n_features),
        samples_range_first + static_cast<std::ptrdiff_t>((right_index + 1) * n_features));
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
template <std::size_t N, typename SamplesIterator>
auto samples_to_nth_nearest_medoids(const SamplesIterator&          samples_range_first,
                                    const SamplesIterator&          samples_range_last,
                                    std::size_t                     n_features,
                                    const std::vector<std::size_t>& medoids) {
    detail::require_medoids(medoids, N);

    const std::size_t n_samples = ffcl::common::get_n_samples(samples_range_first, samples_range_last, n_features);

    return detail::rank_medoids<N>(n_samples, medoids.size(), [&](std::size_t sample_index, std::size_t position) {
        return sample_distance(samples_range_first, n_features, medoids[position], sample_index);
    });
}

// From the precomputed distance matrix.
template <std::size_t N, typename SamplesIterator>
auto samples_to_nth_nearest_medoids(
    const ffcl::datastruct::PairwiseDistanceMatrix<SamplesIterator>& pairwise_distance_matrix,
    const std::vector<std::size_t>&                                  medoids) {
    detail::require_medoids(medoids, N);

    const std::size_t n_samples = pairwise_distance_matrix.n_rows();

    return detail::rank_medoids<N>(n_samples, medoids.size(), [&](std::size_t sample_index, std::size_t position) {
        return pairwise_distance_matrix(medoids[position], sample_index);
    });
}

// --- indices --------------------------------------------------------------------------------------

template <typename SamplesIterator>
std::vector<std::size_t> samples_to_nearest_medoid_indices(const SamplesIterator&          samples_range_first,
                                                           const SamplesIterator&          samples_range_last,
                                                           std::size_t                     n_features,
                                                           const std::vector<std::size_t>& medoids) {
    return detail::reference_indices(
        samples_to_nth_nearest_medoids<1>(samples_range_first, samples_range_last, n_features, medoids));
}

template <typename SamplesIterator>
std::vector<std::size_t> samples_to_nearest_medoid_indices(
    const ffcl::datastruct::PairwiseDistanceMatrix<SamplesIterator>& pairwise_distance_matrix,
    const std::vector<std::size_t>&                                  medoids) {
    return detail::reference_indices(samples_to_nth_nearest_medoids<1>(pairwise_distance_matrix, medoids));
}

template <typename SamplesIterator>
std::vector<std::size_t> samples_to_second_nearest_medoid_indices(const SamplesIterator&          samples_range_first,
                                                                  const SamplesIterator&          samples_range_last,
                                                                  std::size_t                     n_features,
                                                                  const std::vector<std::size_t>& medoids) {
    return detail::reference_indices(
        samples_to_nth_nearest_medoids<2>(samples_range_first, samples_range_last, n_features, medoids));
}

template <typename SamplesIterator>
std::vector<std::size_t> samples_to_second_nearest_medoid_indices(
    const ffcl::datastruct::PairwiseDistanceMatrix<SamplesIterator>& pairwise_distance_matrix,
    const std::vector<std::size_t>&                                  medoids) {
    return detail::reference_indices(samples_to_nth_nearest_medoids<2>(pairwise_distance_matrix, medoids));
}

template <typename SamplesIterator>
std::vector<std::size_t> samples_to_third_nearest_medoid_indices(const SamplesIterator&          samples_range_first,
                                                                 const SamplesIterator&          samples_range_last,
                                                                 std::size_t                     n_features,
                                                                 const std::vector<std::size_t>& medoids) {
    return detail::reference_indices(
        samples_to_nth_nearest_medoids<3>(samples_range_first, samples_range_last, n_features, medoids));
}

template <typename SamplesIterator>
std::vector<std::size_t> samples_to_third_nearest_medoid_indices(
    const ffcl::datastruct::PairwiseDistanceMatrix<SamplesIterator>& pairwise_distance_matrix,
    const std::vector<std::size_t>&                                  medoids) {
    return detail::reference_indices(samples_to_nth_nearest_medoids<3>(pairwise_distance_matrix, medoids));
}

template <typename SamplesIterator>
std::vector<std::size_t> samples_to_nth_nearest_medoid_indices(const SamplesIterator&          samples_range_first,
                                                               const SamplesIterator&          samples_range_last,
                                                               std::size_t                     n_features,
                                                               const std::vector<std::size_t>& medoids,
                                                               std::size_t                     nth_closest = 1) {
    detail::require_medoids(medoids, 1);
    detail::require_rank(nth_closest, medoids.size());

    switch (nth_closest) {
    case 1:
        return samples_to_nearest_medoid_indices(samples_range_first, samples_range_last, n_features, medoids);
    case 2:
        return samples_to_second_nearest_medoid_indices(samples_range_first, samples_range_last, n_features, medoids);
    case 3:
        return samples_to_third_nearest_medoid_indices(samples_range_first, samples_range_last, n_features, medoids);
    default:
        break;
    }
    // above three the rank is decided at run time, so the ranking is built once per sample and the
    // requested rank is read out of it
    const std::size_t n_samples = ffcl::common::get_n_samples(samples_range_first, samples_range_last, n_features);

    auto indices = std::vector<std::size_t>(n_samples);
    for (std::size_t sample_index = 0; sample_index < n_samples; ++sample_index) {
        indices[sample_index] =
            ffcl::common::algorithms::nth_nearest_reference(nth_closest, medoids.size(), [&](std::size_t position) {
                return sample_distance(samples_range_first, n_features, medoids[position], sample_index);
            }).index;
    }
    return indices;
}

template <typename SamplesIterator>
std::vector<std::size_t> samples_to_nth_nearest_medoid_indices(
    const ffcl::datastruct::PairwiseDistanceMatrix<SamplesIterator>& pairwise_distance_matrix,
    const std::vector<std::size_t>&                                  medoids,
    std::size_t                                                      nth_closest = 1) {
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

template <typename SamplesIterator>
std::vector<typename std::iterator_traits<SamplesIterator>::value_type> samples_to_nearest_medoid_distances(
    const SamplesIterator&          samples_range_first,
    const SamplesIterator&          samples_range_last,
    std::size_t                     n_features,
    const std::vector<std::size_t>& medoids) {
    return detail::reference_distances(
        samples_to_nth_nearest_medoids<1>(samples_range_first, samples_range_last, n_features, medoids));
}

template <typename SamplesIterator>
std::vector<typename std::iterator_traits<SamplesIterator>::value_type> samples_to_nearest_medoid_distances(
    const ffcl::datastruct::PairwiseDistanceMatrix<SamplesIterator>& pairwise_distance_matrix,
    const std::vector<std::size_t>&                                  medoids) {
    return detail::reference_distances(samples_to_nth_nearest_medoids<1>(pairwise_distance_matrix, medoids));
}

template <typename SamplesIterator>
std::vector<typename std::iterator_traits<SamplesIterator>::value_type> samples_to_second_nearest_medoid_distances(
    const SamplesIterator&          samples_range_first,
    const SamplesIterator&          samples_range_last,
    std::size_t                     n_features,
    const std::vector<std::size_t>& medoids) {
    return detail::reference_distances(
        samples_to_nth_nearest_medoids<2>(samples_range_first, samples_range_last, n_features, medoids));
}

template <typename SamplesIterator>
std::vector<typename std::iterator_traits<SamplesIterator>::value_type> samples_to_second_nearest_medoid_distances(
    const ffcl::datastruct::PairwiseDistanceMatrix<SamplesIterator>& pairwise_distance_matrix,
    const std::vector<std::size_t>&                                  medoids) {
    return detail::reference_distances(samples_to_nth_nearest_medoids<2>(pairwise_distance_matrix, medoids));
}

template <typename SamplesIterator>
std::vector<typename std::iterator_traits<SamplesIterator>::value_type> samples_to_third_nearest_medoid_distances(
    const SamplesIterator&          samples_range_first,
    const SamplesIterator&          samples_range_last,
    std::size_t                     n_features,
    const std::vector<std::size_t>& medoids) {
    return detail::reference_distances(
        samples_to_nth_nearest_medoids<3>(samples_range_first, samples_range_last, n_features, medoids));
}

template <typename SamplesIterator>
std::vector<typename std::iterator_traits<SamplesIterator>::value_type> samples_to_third_nearest_medoid_distances(
    const ffcl::datastruct::PairwiseDistanceMatrix<SamplesIterator>& pairwise_distance_matrix,
    const std::vector<std::size_t>&                                  medoids) {
    return detail::reference_distances(samples_to_nth_nearest_medoids<3>(pairwise_distance_matrix, medoids));
}

template <typename SamplesIterator>
std::vector<typename std::iterator_traits<SamplesIterator>::value_type> samples_to_nth_nearest_medoid_distances(
    const SamplesIterator&          samples_range_first,
    const SamplesIterator&          samples_range_last,
    std::size_t                     n_features,
    const std::vector<std::size_t>& medoids,
    std::size_t                     nth_closest = 1) {
    detail::require_medoids(medoids, 1);
    detail::require_rank(nth_closest, medoids.size());

    switch (nth_closest) {
    case 1:
        return samples_to_nearest_medoid_distances(samples_range_first, samples_range_last, n_features, medoids);
    case 2:
        return samples_to_second_nearest_medoid_distances(samples_range_first, samples_range_last, n_features, medoids);
    case 3:
        return samples_to_third_nearest_medoid_distances(samples_range_first, samples_range_last, n_features, medoids);
    default:
        break;
    }
    using DataType = typename std::iterator_traits<SamplesIterator>::value_type;

    const std::size_t n_samples = ffcl::common::get_n_samples(samples_range_first, samples_range_last, n_features);

    auto distances = std::vector<DataType>(n_samples);
    for (std::size_t sample_index = 0; sample_index < n_samples; ++sample_index) {
        distances[sample_index] =
            ffcl::common::algorithms::nth_nearest_reference(nth_closest, medoids.size(), [&](std::size_t position) {
                return sample_distance(samples_range_first, n_features, medoids[position], sample_index);
            }).distance;
    }
    return distances;
}

template <typename SamplesIterator>
std::vector<typename std::iterator_traits<SamplesIterator>::value_type> samples_to_nth_nearest_medoid_distances(
    const ffcl::datastruct::PairwiseDistanceMatrix<SamplesIterator>& pairwise_distance_matrix,
    const std::vector<std::size_t>&                                  medoids,
    std::size_t                                                      nth_closest = 1) {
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
    using DataType = typename std::iterator_traits<SamplesIterator>::value_type;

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

// `DeltaType` holds the losses: the distance type for floating point distances, a signed type for
// integral ones (see FasterPAM::DeltaType).
template <typename DeltaType, typename DataType>
std::vector<DeltaType> compute_losses_with_closest_medoid_removal(
    const std::vector<std::size_t>& nearest_medoid_indices,
    const std::vector<DataType>&    nearest_medoid_distances,
    const std::vector<DataType>&    second_nearest_medoid_distances,
    std::size_t                     n_medoids) {
    const std::size_t n_samples = nearest_medoid_indices.size();

    // The positive loss of removing medoid m_i and assigning all of its members to the next best alternative
    auto delta_td_mi = std::vector<DeltaType>(n_medoids);

    for (std::size_t sample_index = 0; sample_index < n_samples; ++sample_index) {
        // get the index of the nearest medoid w.r.t. the current sample
        const auto nearest_medoid_index = nearest_medoid_indices[sample_index];
        // accumulate the variation in total deviation for the correct medoid index
        delta_td_mi[nearest_medoid_index] += static_cast<DeltaType>(second_nearest_medoid_distances[sample_index]) -
                                             static_cast<DeltaType>(nearest_medoid_distances[sample_index]);
    }
    return delta_td_mi;
}

// `LossType` holds the losses and the ratios they sum; FasterMSC passes a type at least as wide as double. A
// ratio is still 0 when its denominator is 0 in the distance type.
template <typename LossType, typename DataType>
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
        delta_td_mi[index_1] += silhouette_ratio(static_cast<LossType>(distance_1), distance_2) -
                                silhouette_ratio(static_cast<LossType>(distance_2), distance_3);
        delta_td_mi[index_2] += silhouette_ratio(static_cast<LossType>(distance_1), distance_2) -
                                silhouette_ratio(static_cast<LossType>(distance_1), distance_3);
    }
    return delta_td_mi;
}

// --- the first medoid -----------------------------------------------------------------------------

template <typename SamplesIterator>
std::pair<typename std::iterator_traits<SamplesIterator>::value_type, std::size_t> first_medoid_td_index_pair(
    const SamplesIterator& samples_range_first,
    const SamplesIterator& samples_range_last,
    std::size_t            n_features) {
    using DataType = typename std::iterator_traits<SamplesIterator>::value_type;

    const std::size_t n_samples = ffcl::common::get_n_samples(samples_range_first, samples_range_last, n_features);

    std::size_t selected_medoid = 0;
    auto        total_deviation = ffcl::common::infinity<DataType>();
    // choose the first medoid
    for (std::size_t medoid_candidate_index = 0; medoid_candidate_index < n_samples; ++medoid_candidate_index) {
        // total deviation accumulator w.r.t. current candidate medoid and all the other points
        DataType loss_acc = 0;
        for (std::size_t other_sample_index = 0; other_sample_index < n_samples; ++other_sample_index) {
            // the following should be done if other_sample_index != medoid_candidate_index
            // but the distance would be 0 anyway with dist(other_sample, medoid_candidate)
            loss_acc += sample_distance(samples_range_first, n_features, medoid_candidate_index, other_sample_index);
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

template <typename SamplesIterator>
std::pair<typename std::iterator_traits<SamplesIterator>::value_type, std::size_t> first_medoid_td_index_pair(
    const ffcl::datastruct::PairwiseDistanceMatrix<SamplesIterator>& pairwise_distance_matrix) {
    using DataType = typename std::iterator_traits<SamplesIterator>::value_type;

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

template <typename SamplesIterator>
std::vector<typename std::iterator_traits<SamplesIterator>::value_type> medoids_to_centroids(
    const SamplesIterator&          samples_range_first,
    const SamplesIterator&          samples_range_last,
    std::size_t                     n_features,
    const std::vector<std::size_t>& medoids) {
    ffcl::common::ignore_parameters(samples_range_last);

    const auto n_medoids = medoids.size();
    auto clusters = std::vector<typename std::iterator_traits<SamplesIterator>::value_type>(n_medoids * n_features);

    for (std::size_t k = 0; k < n_medoids; ++k) {
        const std::size_t data_index = medoids[k];

        std::copy(samples_range_first + data_index * n_features,
                  samples_range_first + data_index * n_features + n_features,
                  clusters.begin() + k * n_features);
    }
    return clusters;
}

}  // namespace ffcl::pam::utils
