#pragma once

#include "ffcl/common/Utils.hpp"
#include "ffcl/common/algorithms/NthNearest.hpp"
#include "ffcl/common/math/heuristics/Distances.hpp"
#include "ffcl/common/math/random/Distributions.hpp"
#include "ffcl/common/math/statistics/Statistics.hpp"
#include "ffcl/datastruct/matrix/PairwiseDistanceMatrix.hpp"
#include "ffcl/datastruct/matrix/PairwiseDistanceMatrixDynamic.hpp"
#include "ffcl/kmedoids/EagerSwapLoop.hpp"
#include "ffcl/kmedoids/PAMUtils.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <initializer_list>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace ffcl {

template <typename SamplesIterator>
class FasterMSC {
    // couldnt make FasterMSC stable with integers so it stays disabled for now
    static_assert(std::is_floating_point_v<typename std::iterator_traits<SamplesIterator>::value_type>,
                  "FasterMSC only allows floating point types.");

  public:
    static_assert(common::is_iterator<SamplesIterator>::value, "SamplesIterator is not an iterator");

    using DataType = typename std::iterator_traits<SamplesIterator>::value_type;

    static_assert(std::is_trivial_v<DataType>, "DataType must be trivial.");

    // The silhouette loss and the swap gains are sums of ratios over every sample. They are computed and
    // accumulated in at least double precision, so that their rounding bound (`swap_tolerance`) stays far
    // below any gain the distances can resolve.
    using LossType = std::common_type_t<DataType, double>;

    // pointers/iterators to the first and last elements of the dataset and the feature size
    using DatasetDescriptorType = std::tuple<SamplesIterator, SamplesIterator, std::size_t>;

    using FirstVariantType  = datastruct::PairwiseDistanceMatrixDynamic<SamplesIterator>;
    using SecondVariantType = datastruct::PairwiseDistanceMatrix<SamplesIterator>;
    // The precomputed matrix is the caller's, not a copy: at 10 000 samples it is 400 MB and copying it
    // per restart dominated the run.
    using SecondVariantReferenceType = std::reference_wrapper<const SecondVariantType>;
    using StorageVariantType         = std::variant<FirstVariantType, SecondVariantReferenceType>;

    FasterMSC(const DatasetDescriptorType& dataset_descriptor, const std::vector<std::size_t>& medoids);

    FasterMSC(const DatasetDescriptorType&    dataset_descriptor,
              const std::vector<std::size_t>& medoids,
              const DataType&                 loss);

    FasterMSC(const SecondVariantType& pairwise_distance_matrix, const std::vector<std::size_t>& medoids);

    FasterMSC(const SecondVariantType&        pairwise_distance_matrix,
              const std::vector<std::size_t>& medoids,
              const DataType&                 loss);

    // A temporary matrix would be gone before the first swap pass, so it is refused at compile time.
    FasterMSC(SecondVariantType&& pairwise_distance_matrix, const std::vector<std::size_t>& medoids) = delete;

    FasterMSC(SecondVariantType&&             pairwise_distance_matrix,
              const std::vector<std::size_t>& medoids,
              const DataType&                 loss) = delete;

    FasterMSC(const FasterMSC&) = delete;

    auto total_deviation() const;

    auto step();

  private:
    // The distance between two samples, from the precomputed matrix when there is one and from the
    // samples otherwise. Every use site goes through here.
    auto distance(std::size_t left_index, std::size_t right_index) const -> DataType;

    // One row of the precomputed matrix, or null when the distances are computed on the fly.
    auto matrix_row(std::size_t row_index) const -> const DataType*;

    // Whether `sample_index` is one of the current medoids. Its nearest medoid is not enough to tell: when
    // a medoid has the same coordinates as another sample, either can be the nearest medoid of the other,
    // and that sample used to pass as a non-medoid and was swapped in a second time.
    auto is_medoid(std::size_t sample_index) const -> bool;

    // The rounding bound of a swap's loss change, and of the difference of two losses: either is a sum of at
    // most 9 n ratios (with the removal loss and its corrections), each in [0, 2]. A swap is taken only when it
    // gains more than this bound. A tie between two medoid sets computed as a tiny gain was taken, a later
    // candidate swapped back, the pass ended on the medoids it started from and the restart driver read that
    // as convergence, short of a local optimum.
    auto swap_tolerance() const -> LossType;

    // The medoid silhouette ratio `numerator / denominator` in `LossType`, 0 when the denominator is 0.
    static auto ratio(LossType numerator, DataType denominator) -> LossType;

    struct Buffers {
        // `distance_of(sample, medoid_sample)` measures one pair.
        template <typename DistanceOf>
        Buffers(std::size_t n_samples, const std::vector<std::size_t>& medoids, const DistanceOf& distance_of);

        Buffers(const Buffers&) = delete;

        // The loss the buffers describe: the silhouette loss, the sum of the nearest-over-second-nearest
        // ratios, which is what every swap afterwards reports too. With two medoids the buffers hold the
        // distances by medoid position. With one medoid there is no second nearest medoid: the loss is 0.
        auto initial_loss() const -> LossType;

        void update_losses_with_closest_medoid_removal(std::size_t n_medoids);

        // With two medoids the distances are stored by medoid position - distance to medoid 0 in
        // `nearest` and to medoid 1 in `second` - because that is the layout the two-medoid swap code
        // reads. Above two they are stored as nearest, second and third nearest.
        bool                     is_two_medoids_ = false;
        std::vector<std::size_t> samples_to_nearest_medoid_indices_;
        std::vector<std::size_t> samples_to_second_nearest_medoid_indices_;
        std::vector<std::size_t> samples_to_third_nearest_medoid_indices_;
        std::vector<DataType>    samples_to_nearest_medoid_distances_;
        std::vector<DataType>    samples_to_second_nearest_medoid_distances_;
        std::vector<DataType>    samples_to_third_nearest_medoid_distances_;
        std::vector<LossType>    losses_with_closest_medoid_removal_;
    };

    std::pair<LossType, std::size_t> find_best_swap(std::size_t medoid_candidate_index) const;

    std::pair<LossType, std::size_t> find_best_swap_k2(std::size_t medoid_candidate_index) const;

    LossType swap_buffers(std::size_t medoid_candidate_index, std::size_t best_swap_index);

    LossType swap_buffers_k2(std::size_t medoid_candidate_index, std::size_t best_swap_index);

    StorageVariantType       storage_variant_;
    std::size_t              n_samples_;
    std::vector<std::size_t> medoids_;
    // Position of the last swap the previous pass applied. The next pass stops there.
    std::size_t              last_swap_position_ = std::numeric_limits<std::size_t>::max();
    std::unique_ptr<Buffers> buffers_ptr_;
    LossType                 loss_;
};

template <typename SamplesIterator>
auto FasterMSC<SamplesIterator>::distance(const std::size_t left_index, const std::size_t right_index) const
    -> DataType {
    if (std::holds_alternative<FirstVariantType>(storage_variant_)) {
        return std::get<FirstVariantType>(storage_variant_)(left_index, right_index);
    }
    return std::get<SecondVariantReferenceType>(storage_variant_).get()(left_index, right_index);
}

template <typename SamplesIterator>
auto FasterMSC<SamplesIterator>::matrix_row(const std::size_t row_index) const -> const DataType* {
    if (std::holds_alternative<FirstVariantType>(storage_variant_)) {
        return nullptr;
    }
    return std::get<SecondVariantReferenceType>(storage_variant_).get().row(row_index);
}

template <typename SamplesIterator>
auto FasterMSC<SamplesIterator>::is_medoid(const std::size_t sample_index) const -> bool {
    // O(n_medoids), below the O(n_samples) evaluation of every candidate that is not skipped
    return std::find(medoids_.begin(), medoids_.end(), sample_index) != medoids_.end();
}

template <typename SamplesIterator>
FasterMSC<SamplesIterator>::FasterMSC(const DatasetDescriptorType&    dataset_descriptor,
                                      const std::vector<std::size_t>& medoids)
  : FasterMSC<SamplesIterator>::FasterMSC(dataset_descriptor, medoids, common::infinity<DataType>()) {
    // compute initial loss
    loss_ = buffers_ptr_->initial_loss();
}

template <typename SamplesIterator>
FasterMSC<SamplesIterator>::FasterMSC(const DatasetDescriptorType&    dataset_descriptor,
                                      const std::vector<std::size_t>& medoids,
                                      const DataType&                 loss)
  : storage_variant_{FirstVariantType(dataset_descriptor)}
  , n_samples_{std::get<FirstVariantType>(storage_variant_).n_rows()}
  , medoids_{medoids}
  , buffers_ptr_{std::make_unique<Buffers>(n_samples_,
                                           medoids_,
                                           [this](std::size_t sample_index, std::size_t medoid_sample_index) {
                                               return distance(medoid_sample_index, sample_index);
                                           })}
  , loss_{loss} {}

template <typename SamplesIterator>
FasterMSC<SamplesIterator>::FasterMSC(const SecondVariantType&        pairwise_distance_matrix,
                                      const std::vector<std::size_t>& medoids)
  : FasterMSC<SamplesIterator>::FasterMSC(pairwise_distance_matrix, medoids, common::infinity<DataType>()) {
    // compute initial loss
    loss_ = buffers_ptr_->initial_loss();
}

template <typename SamplesIterator>
FasterMSC<SamplesIterator>::FasterMSC(const SecondVariantType&        pairwise_distance_matrix,
                                      const std::vector<std::size_t>& medoids,
                                      const DataType&                 loss)
  : storage_variant_{std::cref(pairwise_distance_matrix)}
  , n_samples_{pairwise_distance_matrix.n_rows()}
  , medoids_{medoids}
  , buffers_ptr_{std::make_unique<Buffers>(n_samples_,
                                           medoids_,
                                           [this](std::size_t sample_index, std::size_t medoid_sample_index) {
                                               return distance(medoid_sample_index, sample_index);
                                           })}
  , loss_{loss} {}

template <typename SamplesIterator>
auto FasterMSC<SamplesIterator>::total_deviation() const {
    return static_cast<DataType>(loss_);
}

template <typename SamplesIterator>
auto FasterMSC<SamplesIterator>::swap_tolerance() const -> LossType {
    const auto n_ratios = static_cast<LossType>(9 * n_samples_);
    return n_ratios * (2 * n_ratios) * std::numeric_limits<LossType>::epsilon();
}

template <typename SamplesIterator>
auto FasterMSC<SamplesIterator>::ratio(const LossType numerator, const DataType denominator) -> LossType {
    return pam::utils::silhouette_ratio(numerator, denominator);
}

template <typename SamplesIterator>
auto FasterMSC<SamplesIterator>::step() {
    // The medoid silhouette of one medoid is undefined: without a second nearest medoid every sample
    // scores 1 - d1 / d2 = 1, whichever sample the medoid is. No swap can improve it, so the start is the
    // result.
    if (medoids_.size() == 1) {
        return medoids_;
    }
    const auto skip       = [this](std::size_t medoid_candidate_index) { return is_medoid(medoid_candidate_index); };
    const auto batch_size = kmedoids::eager_swap_batch_size(n_samples_);

    // handle the case when the number of medoids is 2
    if (medoids_.size() == 2) {
        using SwapResultType = std::pair<LossType, std::size_t>;

        last_swap_position_ = kmedoids::eager_swap_loop<SwapResultType>(
            n_samples_,
            batch_size,
            skip,
            // the loss after the swap and the medoid position it replaces
            [this](std::size_t medoid_candidate_index) { return find_best_swap_k2(medoid_candidate_index); },
            [this](const SwapResultType& swap_result) { return std::get<0>(swap_result) < loss_ - swap_tolerance(); },
            [this](std::size_t medoid_candidate_index, const SwapResultType& swap_result) {
                loss_ = swap_buffers_k2(medoid_candidate_index, std::get<1>(swap_result));
            },
            std::min(last_swap_position_, n_samples_));
        return medoids_;
    }
    using SwapResultType = std::pair<LossType, std::size_t>;

    last_swap_position_ = kmedoids::eager_swap_loop<SwapResultType>(
        n_samples_,
        batch_size,
        skip,
        // the total deviation change for the best swap candidate and its index in the dataset
        [this](std::size_t medoid_candidate_index) { return find_best_swap(medoid_candidate_index); },
        [this](const SwapResultType& swap_result) { return std::get<0>(swap_result) > swap_tolerance(); },
        [this](std::size_t medoid_candidate_index, const SwapResultType& swap_result) {
            const auto& best_swap_index = std::get<1>(swap_result);
            // swap roles of medoid m* and non-medoid x_o
            medoids_[best_swap_index] = medoid_candidate_index;
            // update FasterMSC buffers
            loss_ = swap_buffers(medoid_candidate_index, best_swap_index);
            buffers_ptr_->update_losses_with_closest_medoid_removal(medoids_.size());
        },
        std::min(last_swap_position_, n_samples_));
    return medoids_;
}

template <typename SamplesIterator>
std::pair<typename FasterMSC<SamplesIterator>::LossType, std::size_t> FasterMSC<SamplesIterator>::find_best_swap(
    std::size_t medoid_candidate_index) const {
    // TD set to the positive loss of removing medoid mi and assigning all of its members to the next best
    // alternative
    auto delta_td_mi = buffers_ptr_->losses_with_closest_medoid_removal_;
    // The negative loss of adding the replacement medoid candidate x_c
    // and reassigning all objects closest to this new medoid
    LossType delta_td_xc = 0;

    const auto& samples_to_nearest_medoid_indices          = buffers_ptr_->samples_to_nearest_medoid_indices_;
    const auto& samples_to_second_nearest_medoid_indices   = buffers_ptr_->samples_to_second_nearest_medoid_indices_;
    const auto& samples_to_nearest_medoid_distances        = buffers_ptr_->samples_to_nearest_medoid_distances_;
    const auto& samples_to_second_nearest_medoid_distances = buffers_ptr_->samples_to_second_nearest_medoid_distances_;
    const auto& samples_to_third_nearest_medoid_distances  = buffers_ptr_->samples_to_third_nearest_medoid_distances_;

    // The candidate's row of the precomputed matrix, read as one contiguous line. Without a matrix the
    // distance is computed per pair.
    const auto* candidate_row = matrix_row(medoid_candidate_index);

    for (std::size_t other_sample_index = 0; other_sample_index < n_samples_; ++other_sample_index) {
        // candidate_to_other_distance
        const auto distance_oc =
            candidate_row ? candidate_row[other_sample_index] : distance(medoid_candidate_index, other_sample_index);

        // other_sample_to_nearest_medoid_index
        const auto& index_1 = samples_to_nearest_medoid_indices[other_sample_index];
        // other_sample_to_second_nearest_medoid_index
        const auto& index_2 = samples_to_second_nearest_medoid_indices[other_sample_index];
        // other_sample_to_nearest_medoid_distance
        const auto& distance_1 = samples_to_nearest_medoid_distances[other_sample_index];
        // other_sample_to_second_nearest_medoid_distance
        const auto& distance_2 = samples_to_second_nearest_medoid_distances[other_sample_index];
        // other_sample_to_third_nearest_medoid_distance
        const auto& distance_3 = samples_to_third_nearest_medoid_distances[other_sample_index];

        if (distance_oc < distance_1) /* new closest */ {
            delta_td_xc += ratio(distance_1, distance_2) - ratio(distance_oc, distance_1);

            delta_td_mi[index_1] += ratio(distance_oc, distance_1) + ratio(distance_2, distance_3) -
                                    ratio(static_cast<LossType>(distance_1) + distance_oc, distance_2);

            delta_td_mi[index_2] += ratio(distance_1, distance_3) - ratio(distance_1, distance_2);

        } else if (distance_oc < distance_2) /* new first/second closest */ {
            delta_td_xc += ratio(distance_1, distance_2) - ratio(distance_1, distance_oc);

            delta_td_mi[index_1] += ratio(distance_1, distance_oc) + ratio(distance_2, distance_3) -
                                    ratio(static_cast<LossType>(distance_1) + distance_oc, distance_2);

            delta_td_mi[index_2] += ratio(distance_1, distance_3) - ratio(distance_1, distance_2);

        } else if (distance_oc < distance_3) /* new second/third closest */ {
            delta_td_mi[index_1] += ratio(distance_2, distance_3) - ratio(distance_2, distance_oc);

            delta_td_mi[index_2] += ratio(distance_1, distance_3) - ratio(distance_1, distance_oc);
        }
    }
    // i ← argmin(∆TD_i), with i: index of medoids elements
    const auto [best_swap_index, best_swap_distance] =
        common::math::statistics::get_max_index_value_pair(delta_td_mi.begin(), delta_td_mi.end());

    return {delta_td_xc + best_swap_distance, best_swap_index};
}

template <typename SamplesIterator>
std::pair<typename FasterMSC<SamplesIterator>::LossType, std::size_t> FasterMSC<SamplesIterator>::find_best_swap_k2(
    std::size_t medoid_candidate_index) const {
    // TD set to the positive loss of removing medoid mi and assigning all of its members to the next best
    // alternative
    auto delta_td_mi = std::vector<LossType>(2);
    // The negative loss of adding the replacement medoid candidate x_c
    // and reassigning all objects closest to this new medoid
    LossType delta_td_xc = 0;

    const auto& samples_to_nearest_medoid_distances        = buffers_ptr_->samples_to_nearest_medoid_distances_;
    const auto& samples_to_second_nearest_medoid_distances = buffers_ptr_->samples_to_second_nearest_medoid_distances_;

    for (std::size_t other_sample_index = 0; other_sample_index < n_samples_; ++other_sample_index) {
        // candidate_to_other_distance
        const auto distance_oc = distance(medoid_candidate_index, other_sample_index);

        // other_sample_to_medoid_0_distance
        const auto& distance_1 = samples_to_nearest_medoid_distances[other_sample_index];
        // other_sample_to_medoid_1_distance
        const auto& distance_2 = samples_to_second_nearest_medoid_distances[other_sample_index];

        // We do not use the assignment here, because the distances are stored by medoid position, not by
        // closeness
        delta_td_mi[0] += (distance_oc < distance_2) ? ratio(distance_oc, distance_2) : ratio(distance_2, distance_oc);

        delta_td_mi[1] += (distance_oc < distance_1) ? ratio(distance_oc, distance_1) : ratio(distance_1, distance_oc);
    }
    // i ← argmin(∆TD_i), with i: index of medoids elements
    const auto [best_swap_index, best_swap_distance] =
        common::math::statistics::get_min_index_value_pair(delta_td_mi.begin(), delta_td_mi.end());

    return {delta_td_xc + best_swap_distance, best_swap_index};
}

template <typename SamplesIterator>
typename FasterMSC<SamplesIterator>::LossType FasterMSC<SamplesIterator>::swap_buffers(
    std::size_t medoid_candidate_index,
    std::size_t best_swap_index) {
    LossType loss = 0;

    auto& samples_to_nearest_medoid_indices          = buffers_ptr_->samples_to_nearest_medoid_indices_;
    auto& samples_to_second_nearest_medoid_indices   = buffers_ptr_->samples_to_second_nearest_medoid_indices_;
    auto& samples_to_third_nearest_medoid_indices    = buffers_ptr_->samples_to_third_nearest_medoid_indices_;
    auto& samples_to_nearest_medoid_distances        = buffers_ptr_->samples_to_nearest_medoid_distances_;
    auto& samples_to_second_nearest_medoid_distances = buffers_ptr_->samples_to_second_nearest_medoid_distances_;
    auto& samples_to_third_nearest_medoid_distances  = buffers_ptr_->samples_to_third_nearest_medoid_distances_;

    const auto* candidate_row = matrix_row(medoid_candidate_index);

    // The medoid at `best_swap_index` has just been replaced by `medoid_candidate_index`. Every sample
    // whose nearest, second or third nearest medoid was the replaced one has to be rescanned.
    const auto rescan = [&](std::size_t other_sample_index, const std::vector<std::size_t>& excluded_positions) {
        return pam::utils::rescan_nearest_medoid<DataType>(
            medoids_.size(),
            [&](std::size_t medoid_index) { return distance(medoids_[medoid_index], other_sample_index); },
            {excluded_positions[0], excluded_positions[1], excluded_positions[2]},
            best_swap_index,
            distance(medoid_candidate_index, other_sample_index));
    };

    for (std::size_t other_sample_index = 0; other_sample_index < n_samples_; ++other_sample_index) {
        // other_sample_to_nearest_medoid_index
        auto& index_1 = samples_to_nearest_medoid_indices[other_sample_index];
        // other_sample_to_seacond_nearest_medoid_index
        auto& index_2 = samples_to_second_nearest_medoid_indices[other_sample_index];
        // other_sample_to_third_medoid_index
        auto& index_3 = samples_to_third_nearest_medoid_indices[other_sample_index];
        // other_sample_to_nearest_medoid_distance
        auto& distance_1 = samples_to_nearest_medoid_distances[other_sample_index];
        // other_sample_to_second_nearest_medoid_distance
        auto& distance_2 = samples_to_second_nearest_medoid_distances[other_sample_index];
        // other_sample_to_third_nearest_medoid_distance
        auto& distance_3 = samples_to_third_nearest_medoid_distances[other_sample_index];

        if (other_sample_index == medoid_candidate_index) {
            if (index_1 != best_swap_index) {
                if (index_2 != best_swap_index) {
                    index_3    = index_2;  // if we keep a record of third nearest indices
                    distance_3 = distance_2;
                }
                index_2    = index_1;
                distance_2 = distance_1;
            }
            index_1    = best_swap_index;
            distance_1 = 0;
            continue;
        }
        // candidate_to_other_distance
        const auto distance_oc =
            candidate_row ? candidate_row[other_sample_index] : distance(medoid_candidate_index, other_sample_index);

        // nearest medoid is gone
        if (index_1 == best_swap_index) {
            if (distance_oc < distance_2) {
                index_1    = best_swap_index;
                distance_1 = distance_oc;

            } else if (distance_oc < distance_3 || index_3 == common::infinity<std::size_t>()) {
                index_1    = index_2;
                distance_1 = distance_2;
                index_2    = best_swap_index;
                distance_2 = distance_oc;

            } else {
                index_1    = index_2;
                distance_1 = distance_2;
                index_2    = index_3;
                distance_2 = distance_3;

                const auto [new_index, new_distance] = rescan(other_sample_index, {index_1, index_2, best_swap_index});
                index_3                              = new_index;
                distance_3                           = new_distance;
            }
        } else if (index_2 == best_swap_index) {
            // second nearest was replaced
            if (distance_oc < distance_1) {
                index_2    = index_1;
                distance_2 = distance_1;
                index_1    = best_swap_index;
                distance_1 = distance_oc;

            } else if (distance_oc < distance_3 || index_3 == common::infinity<std::size_t>()) {
                index_2    = best_swap_index;
                distance_2 = distance_oc;

            } else {
                index_2    = index_3;
                distance_2 = distance_3;

                const auto [new_index, new_distance] = rescan(other_sample_index, {index_1, index_2, best_swap_index});
                index_3                              = new_index;
                distance_3                           = new_distance;
            }
        } else {
            // nearest not removed
            if (distance_oc < distance_1) {
                index_3    = index_2;
                distance_3 = distance_2;
                index_2    = index_1;
                distance_2 = distance_1;
                index_1    = best_swap_index;
                distance_1 = distance_oc;

            } else if (distance_oc < distance_2) {
                index_3    = index_2;
                distance_3 = distance_2;
                index_2    = best_swap_index;
                distance_2 = distance_oc;

            } else if (distance_oc < distance_3 || index_3 == common::infinity<std::size_t>()) {
                index_3    = best_swap_index;
                distance_3 = distance_oc;

            } else if (index_3 == best_swap_index) {
                const auto [new_index, new_distance] = rescan(other_sample_index, {index_1, index_2, best_swap_index});
                index_3                              = new_index;
                distance_3                           = new_distance;
            }
        }
        loss += ratio(distance_1, distance_2);
    }
    return loss;
}

template <typename SamplesIterator>
typename FasterMSC<SamplesIterator>::LossType FasterMSC<SamplesIterator>::swap_buffers_k2(
    std::size_t medoid_candidate_index,
    std::size_t best_swap_index) {
    medoids_[best_swap_index] = medoid_candidate_index;

    LossType loss = 0;

    auto& samples_to_nearest_medoid_indices          = buffers_ptr_->samples_to_nearest_medoid_indices_;
    auto& samples_to_nearest_medoid_distances        = buffers_ptr_->samples_to_nearest_medoid_distances_;
    auto& samples_to_second_nearest_medoid_distances = buffers_ptr_->samples_to_second_nearest_medoid_distances_;

    for (std::size_t other_sample_index = 0; other_sample_index < n_samples_; ++other_sample_index) {
        // other_sample_to_nearest_medoid_index
        auto& index_1 = samples_to_nearest_medoid_indices[other_sample_index];
        // distance to the medoid at position 0
        auto& distance_1 = samples_to_nearest_medoid_distances[other_sample_index];
        // distance to the medoid at position 1
        auto& distance_2 = samples_to_second_nearest_medoid_distances[other_sample_index];

        if (other_sample_index == medoid_candidate_index) {
            // the new medoid is at distance zero from itself, but only at the position it took
            if (best_swap_index == 0) {
                distance_1 = 0;
            } else {
                distance_2 = 0;
            }
            index_1 = best_swap_index;
            continue;
        }
        // candidate_to_other_distance
        const auto distance_oc = distance(medoid_candidate_index, other_sample_index);

        // only the replaced position changes
        if (best_swap_index == 0) {
            distance_1 = distance_oc;
            index_1    = distance_1 <= distance_2 ? 0 : 1;
        } else {
            distance_2 = distance_oc;
            index_1    = distance_1 <= distance_2 ? 0 : 1;
        }
        loss += ratio(std::min(distance_1, distance_2), std::max(distance_1, distance_2));
    }
    return loss;
}

template <typename SamplesIterator>
template <typename DistanceOf>
FasterMSC<SamplesIterator>::Buffers::Buffers(const std::size_t               n_samples,
                                             const std::vector<std::size_t>& medoids,
                                             const DistanceOf&               distance_of)
  : is_two_medoids_{medoids.size() == 2} {
    samples_to_nearest_medoid_indices_.resize(n_samples);
    samples_to_nearest_medoid_distances_.resize(n_samples);
    samples_to_second_nearest_medoid_distances_.resize(n_samples);

    if (is_two_medoids_) {
        // By medoid position, which is the layout the two-medoid swap code reads.
        for (std::size_t sample_index = 0; sample_index < n_samples; ++sample_index) {
            const auto distance_to_first  = distance_of(sample_index, medoids[0]);
            const auto distance_to_second = distance_of(sample_index, medoids[1]);

            samples_to_nearest_medoid_distances_[sample_index]        = distance_to_first;
            samples_to_second_nearest_medoid_distances_[sample_index] = distance_to_second;
            samples_to_nearest_medoid_indices_[sample_index]          = distance_to_first <= distance_to_second ? 0 : 1;
        }
        return;
    }
    samples_to_second_nearest_medoid_indices_.resize(n_samples);
    samples_to_third_nearest_medoid_indices_.resize(n_samples);
    samples_to_third_nearest_medoid_distances_.resize(n_samples);

    // One pass over the samples fills all three ranks: the ranking is built once and read three times.
    for (std::size_t sample_index = 0; sample_index < n_samples; ++sample_index) {
        auto ranking = common::algorithms::NthNearest<3, DataType>{};

        for (std::size_t medoid_index = 0; medoid_index < medoids.size(); ++medoid_index) {
            ranking.offer(medoid_index, distance_of(sample_index, medoids[medoid_index]));
        }
        samples_to_nearest_medoid_indices_[sample_index]          = ranking.index(0);
        samples_to_nearest_medoid_distances_[sample_index]        = ranking.distance(0);
        samples_to_second_nearest_medoid_indices_[sample_index]   = ranking.index(1);
        samples_to_second_nearest_medoid_distances_[sample_index] = ranking.distance(1);
        samples_to_third_nearest_medoid_indices_[sample_index]    = ranking.index(2);
        samples_to_third_nearest_medoid_distances_[sample_index]  = ranking.distance(2);
    }
    update_losses_with_closest_medoid_removal(medoids.size());
}

template <typename SamplesIterator>
auto FasterMSC<SamplesIterator>::Buffers::initial_loss() const -> LossType {
    if (is_two_medoids_) {
        // the silhouette loss: the sum of the nearest-over-second-nearest ratios
        auto loss = LossType{};

        for (std::size_t sample_index = 0; sample_index < samples_to_nearest_medoid_distances_.size(); ++sample_index) {
            const auto first  = samples_to_nearest_medoid_distances_[sample_index];
            const auto second = samples_to_second_nearest_medoid_distances_[sample_index];

            loss += ratio(std::min(first, second), std::max(first, second));
        }
        return loss;
    }
    if (losses_with_closest_medoid_removal_.size() == 1) {
        // one medoid: no second nearest medoid, no ratio
        return LossType{0};
    }
    // the same sum `swap_buffers` reports after a swap, so the restarts compare like with like
    auto loss = LossType{};

    for (std::size_t sample_index = 0; sample_index < samples_to_nearest_medoid_distances_.size(); ++sample_index) {
        loss += ratio(samples_to_nearest_medoid_distances_[sample_index],
                      samples_to_second_nearest_medoid_distances_[sample_index]);
    }
    return loss;
}

template <typename SamplesIterator>
void FasterMSC<SamplesIterator>::Buffers::update_losses_with_closest_medoid_removal(std::size_t n_medoids) {
    if (is_two_medoids_) {
        // the two-medoid branch does not use the removal losses
        return;
    }
    losses_with_closest_medoid_removal_ =
        pam::utils::compute_losses_with_silhouette_medoid_removal<LossType>(samples_to_nearest_medoid_indices_,
                                                                            samples_to_second_nearest_medoid_indices_,
                                                                            samples_to_nearest_medoid_distances_,
                                                                            samples_to_second_nearest_medoid_distances_,
                                                                            samples_to_third_nearest_medoid_distances_,
                                                                            n_medoids);
}

}  // namespace ffcl
