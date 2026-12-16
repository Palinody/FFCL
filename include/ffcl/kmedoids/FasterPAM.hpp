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
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
#include <tuple>
#include <type_traits>
#include <variant>
#include <vector>

namespace ffcl {

template <typename SamplesIterator>
class FasterPAM {
  public:
    static_assert(common::is_iterator<SamplesIterator>::value, "SamplesIterator is not an iterator");

    using DataType = typename std::iterator_traits<SamplesIterator>::value_type;

    static_assert(std::is_trivial_v<DataType>, "DataType must be trivial.");

    // A change of the total deviation can be negative, so it is not held in an unsigned distance type:
    // integral distances use a 64-bit signed change, which stays exact.
    using DeltaType = std::conditional_t<std::is_floating_point_v<DataType>, DataType, std::int64_t>;

    // pointers/iterators to the first and last elements of the dataset and the feature size
    using DatasetDescriptorType = std::tuple<SamplesIterator, SamplesIterator, std::size_t>;

    using FirstVariantType  = datastruct::PairwiseDistanceMatrixDynamic<SamplesIterator>;
    using SecondVariantType = datastruct::PairwiseDistanceMatrix<SamplesIterator>;
    // The precomputed matrix is the caller's, not a copy: at 10 000 samples it is 400 MB and copying it
    // per restart dominated the run.
    using SecondVariantReferenceType = std::reference_wrapper<const SecondVariantType>;
    using StorageVariantType         = std::variant<FirstVariantType, SecondVariantReferenceType>;

    FasterPAM(const DatasetDescriptorType& dataset_descriptor, const std::vector<std::size_t>& medoids);

    FasterPAM(const DatasetDescriptorType&    dataset_descriptor,
              const std::vector<std::size_t>& medoids,
              const DataType&                 loss);

    FasterPAM(const SecondVariantType& pairwise_distance_matrix, const std::vector<std::size_t>& medoids);

    FasterPAM(const SecondVariantType&        pairwise_distance_matrix,
              const std::vector<std::size_t>& medoids,
              const DataType&                 loss);

    // A temporary matrix would be gone before the first swap pass, so it is refused at compile time.
    FasterPAM(SecondVariantType&& pairwise_distance_matrix, const std::vector<std::size_t>& medoids) = delete;

    FasterPAM(SecondVariantType&&             pairwise_distance_matrix,
              const std::vector<std::size_t>& medoids,
              const DataType&                 loss) = delete;

    FasterPAM(const FasterPAM&) = delete;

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

    struct Buffers {
        // `distance_of(sample, medoid_sample)` measures one pair.
        template <typename DistanceOf>
        Buffers(std::size_t n_samples, const std::vector<std::size_t>& medoids, const DistanceOf& distance_of);

        Buffers(const Buffers&) = delete;

        // The total deviation the buffers describe.
        auto initial_loss() const -> DataType;

        void update_losses_with_closest_medoid_removal(std::size_t n_medoids);

        std::vector<std::size_t> samples_to_nearest_medoid_indices_;
        std::vector<std::size_t> samples_to_second_nearest_medoid_indices_;
        std::vector<DataType>    samples_to_nearest_medoid_distances_;
        std::vector<DataType>    samples_to_second_nearest_medoid_distances_;
        std::vector<DeltaType>   losses_with_closest_medoid_removal_;
    };

    // The smallest decrease of the total deviation a swap must bring: the rounding error of the loss for
    // floating point distances (a swap between two medoid sets of equal loss can show a change of a few
    // ulps of either sign), 0 for integral distances, which are exact.
    auto swap_tolerance() const -> DeltaType;

    auto find_best_swap(std::size_t medoid_candidate_index) const;

    auto swap_buffers(std::size_t medoid_candidate_index, std::size_t best_swap_index);

    StorageVariantType       storage_variant_;
    std::size_t              n_samples_;
    std::vector<std::size_t> medoids_;
    // Position of the last swap the previous pass applied. The next pass stops there.
    std::size_t              last_swap_position_ = std::numeric_limits<std::size_t>::max();
    std::unique_ptr<Buffers> buffers_ptr_;
    DataType                 loss_;
};

template <typename SamplesIterator>
auto FasterPAM<SamplesIterator>::distance(const std::size_t left_index, const std::size_t right_index) const
    -> DataType {
    if (std::holds_alternative<FirstVariantType>(storage_variant_)) {
        return std::get<FirstVariantType>(storage_variant_)(left_index, right_index);
    }
    return std::get<SecondVariantReferenceType>(storage_variant_).get()(left_index, right_index);
}

template <typename SamplesIterator>
auto FasterPAM<SamplesIterator>::matrix_row(const std::size_t row_index) const -> const DataType* {
    if (std::holds_alternative<FirstVariantType>(storage_variant_)) {
        return nullptr;
    }
    return std::get<SecondVariantReferenceType>(storage_variant_).get().row(row_index);
}

template <typename SamplesIterator>
auto FasterPAM<SamplesIterator>::is_medoid(const std::size_t sample_index) const -> bool {
    // O(n_medoids), below the O(n_samples) evaluation of every candidate that is not skipped
    return std::find(medoids_.begin(), medoids_.end(), sample_index) != medoids_.end();
}

template <typename SamplesIterator>
FasterPAM<SamplesIterator>::FasterPAM(const DatasetDescriptorType&    dataset_descriptor,
                                      const std::vector<std::size_t>& medoids)
  : FasterPAM<SamplesIterator>::FasterPAM(dataset_descriptor, medoids, common::infinity<DataType>()) {
    // compute initial loss
    loss_ = buffers_ptr_->initial_loss();
}

template <typename SamplesIterator>
FasterPAM<SamplesIterator>::FasterPAM(const DatasetDescriptorType&    dataset_descriptor,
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
FasterPAM<SamplesIterator>::FasterPAM(const SecondVariantType&        pairwise_distance_matrix,
                                      const std::vector<std::size_t>& medoids)
  : FasterPAM<SamplesIterator>::FasterPAM(pairwise_distance_matrix, medoids, common::infinity<DataType>()) {
    // compute initial loss
    loss_ = buffers_ptr_->initial_loss();
}

template <typename SamplesIterator>
FasterPAM<SamplesIterator>::FasterPAM(const SecondVariantType&        pairwise_distance_matrix,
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
auto FasterPAM<SamplesIterator>::total_deviation() const {
    return loss_;
}

template <typename SamplesIterator>
auto FasterPAM<SamplesIterator>::step() {
    using SwapResultType = std::pair<DeltaType, std::size_t>;

    last_swap_position_ = kmedoids::eager_swap_loop<SwapResultType>(
        n_samples_,
        kmedoids::eager_swap_batch_size(n_samples_),
        // execute only if the current candidate is not already selected as a medoid
        [this](std::size_t medoid_candidate_index) { return is_medoid(medoid_candidate_index); },
        // the total deviation change for the best swap candidate and its index in the dataset
        [this](std::size_t medoid_candidate_index) { return find_best_swap(medoid_candidate_index); },
        // accepting any negative change let two medoid sets of equal loss swap back and forth on rounding
        // noise until max_iter, and stop on whichever came last
        [this](const SwapResultType& swap_result) { return std::get<0>(swap_result) < -swap_tolerance(); },
        [this](std::size_t medoid_candidate_index, const SwapResultType& swap_result) {
            const auto& best_swap_index = std::get<1>(swap_result);
            // swap roles of medoid m* and non-medoid x_o
            medoids_[best_swap_index] = medoid_candidate_index;
            // update FasterPAM buffers
            loss_ = swap_buffers(medoid_candidate_index, best_swap_index);
            buffers_ptr_->update_losses_with_closest_medoid_removal(medoids_.size());
        },
        std::min(last_swap_position_, n_samples_));
    return medoids_;
}

template <typename SamplesIterator>
auto FasterPAM<SamplesIterator>::swap_tolerance() const -> DeltaType {
    if constexpr (std::is_floating_point_v<DataType>) {
        // a loss given by the caller may be infinite: no tolerance then, rather than an infinite one
        return std::isfinite(loss_) ? std::numeric_limits<DataType>::epsilon() * loss_ : DataType{0};
    } else {
        return 0;
    }
}

template <typename SamplesIterator>
auto FasterPAM<SamplesIterator>::find_best_swap(std::size_t medoid_candidate_index) const {
    // With one medoid there is no second nearest one (its distance is the largest finite value), so the
    // removal loss below is a sum of huge values that overflows to infinity, and no swap was ever accepted.
    // Swapping the only medoid for the candidate changes the total deviation by the sum of
    // d(o, candidate) - d(o, medoid), which is computed directly.
    if (medoids_.size() == 1) {
        const auto& samples_to_nearest_medoid_distances = buffers_ptr_->samples_to_nearest_medoid_distances_;
        const auto* candidate_row                       = matrix_row(medoid_candidate_index);

        DeltaType delta_td = 0;
        for (std::size_t other_sample_index = 0; other_sample_index < n_samples_; ++other_sample_index) {
            const auto distance_oc = candidate_row ? candidate_row[other_sample_index]
                                                   : distance(medoid_candidate_index, other_sample_index);

            delta_td += static_cast<DeltaType>(distance_oc) -
                        static_cast<DeltaType>(samples_to_nearest_medoid_distances[other_sample_index]);
        }
        return std::make_pair(delta_td, std::size_t{0});
    }
    // TD set to the positive loss of removing medoid mi and assigning all of its members to the next best
    // alternative
    auto delta_td_mi = buffers_ptr_->losses_with_closest_medoid_removal_;
    // The negative loss of adding the replacement medoid candidate x_c
    // and reassigning all objects closest to this new medoid
    DeltaType delta_td_xc = 0;

    const auto& samples_to_nearest_medoid_indices          = buffers_ptr_->samples_to_nearest_medoid_indices_;
    const auto& samples_to_nearest_medoid_distances        = buffers_ptr_->samples_to_nearest_medoid_distances_;
    const auto& samples_to_second_nearest_medoid_distances = buffers_ptr_->samples_to_second_nearest_medoid_distances_;

    // The candidate's row of the precomputed matrix, read as one contiguous line. Without a matrix the
    // distance is computed per pair.
    const auto* candidate_row = matrix_row(medoid_candidate_index);

    for (std::size_t other_sample_index = 0; other_sample_index < n_samples_; ++other_sample_index) {
        // candidate_to_other_distance
        const auto distance_oc =
            candidate_row ? candidate_row[other_sample_index] : distance(medoid_candidate_index, other_sample_index);

        // other_sample_to_nearest_medoid_index
        const auto& index_1 = samples_to_nearest_medoid_indices[other_sample_index];
        // other_sample_to_nearest_medoid_distance
        const auto& distance_1 = samples_to_nearest_medoid_distances[other_sample_index];
        // other_sample_to_second_nearest_medoid_distance
        const auto& distance_2 = samples_to_second_nearest_medoid_distances[other_sample_index];

        if (distance_oc < distance_1) {
            delta_td_xc += static_cast<DeltaType>(distance_oc) - static_cast<DeltaType>(distance_1);
            // ∆TD{+nearest(o)} ← ∆TD{+nearest(o)} + d{nearest(o)} − d{second(o)};
            delta_td_mi[index_1] += static_cast<DeltaType>(distance_1) - static_cast<DeltaType>(distance_2);

        } else if (distance_oc < distance_2) {
            // ∆TD{+nearest(o)} ← ∆TD{+nearest(o)} + d_oj − d{second(o)};
            delta_td_mi[index_1] += static_cast<DeltaType>(distance_oc) - static_cast<DeltaType>(distance_2);
        }
    }
    // i ← argmin(∆TD_i), with i: index of medoids elements
    const auto [best_swap_index, best_swap_distance] =
        common::math::statistics::get_min_index_value_pair(delta_td_mi.begin(), delta_td_mi.end());

    return std::make_pair(delta_td_xc + best_swap_distance, best_swap_index);
}

template <typename SamplesIterator>
auto FasterPAM<SamplesIterator>::swap_buffers(std::size_t medoid_candidate_index, std::size_t best_swap_index) {
    DataType loss = 0;

    auto& samples_to_nearest_medoid_indices          = buffers_ptr_->samples_to_nearest_medoid_indices_;
    auto& samples_to_second_nearest_medoid_indices   = buffers_ptr_->samples_to_second_nearest_medoid_indices_;
    auto& samples_to_nearest_medoid_distances        = buffers_ptr_->samples_to_nearest_medoid_distances_;
    auto& samples_to_second_nearest_medoid_distances = buffers_ptr_->samples_to_second_nearest_medoid_distances_;

    const auto* candidate_row = matrix_row(medoid_candidate_index);

    // The medoid at `best_swap_index` has just been replaced by `medoid_candidate_index`. Every sample
    // whose nearest or second nearest medoid was the replaced one has to be rescanned.
    const auto rescan = [&](std::size_t     other_sample_index,
                            std::size_t     excluded_index,
                            std::size_t     fallback_index,
                            const DataType& fallback_distance) {
        return pam::utils::rescan_nearest_medoid<DataType>(
            medoids_.size(),
            [&](std::size_t medoid_index) { return distance(medoids_[medoid_index], other_sample_index); },
            {excluded_index, best_swap_index},
            fallback_index,
            fallback_distance);
    };

    for (std::size_t other_sample_index = 0; other_sample_index < n_samples_; ++other_sample_index) {
        // other_sample_to_nearest_medoid_index
        auto& index_1 = samples_to_nearest_medoid_indices[other_sample_index];
        // other_sample_to_seacond_nearest_medoid_index
        auto& index_2 = samples_to_second_nearest_medoid_indices[other_sample_index];
        // other_sample_to_nearest_medoid_distance
        auto& distance_1 = samples_to_nearest_medoid_distances[other_sample_index];
        // other_sample_to_second_nearest_medoid_distance
        auto& distance_2 = samples_to_second_nearest_medoid_distances[other_sample_index];

        if (other_sample_index == medoid_candidate_index) {
            if (index_1 != best_swap_index) {
                index_2    = index_1;  // if we keep a record of second nearest indices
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

            } else {
                index_1    = index_2;
                distance_1 = distance_2;

                const auto [new_index, new_distance] =
                    rescan(other_sample_index, index_1, best_swap_index, distance_oc);
                index_2    = new_index;
                distance_2 = new_distance;
            }
        } else {
            // nearest not removed
            if (distance_oc < distance_1) {
                index_2    = index_1;
                distance_2 = distance_1;
                index_1    = best_swap_index;
                distance_1 = distance_oc;

            } else if (distance_oc < distance_2) {
                index_2    = best_swap_index;
                distance_2 = distance_oc;

            } else if (index_2 == best_swap_index) {
                // second nearest was replaced
                const auto [new_index, new_distance] =
                    rescan(other_sample_index, index_1, best_swap_index, distance_oc);
                index_2    = new_index;
                distance_2 = new_distance;
            }
        }
        loss += distance_1;
    }
    return loss;
}

template <typename SamplesIterator>
template <typename DistanceOf>
FasterPAM<SamplesIterator>::Buffers::Buffers(const std::size_t               n_samples,
                                             const std::vector<std::size_t>& medoids,
                                             const DistanceOf&               distance_of)
  : samples_to_nearest_medoid_indices_(n_samples)
  , samples_to_second_nearest_medoid_indices_(n_samples)
  , samples_to_nearest_medoid_distances_(n_samples)
  , samples_to_second_nearest_medoid_distances_(n_samples)
  , losses_with_closest_medoid_removal_(medoids.size()) {
    // One pass over the samples fills both ranks: the ranking is built once and read twice.
    for (std::size_t sample_index = 0; sample_index < n_samples; ++sample_index) {
        auto ranking = common::algorithms::NthNearest<2, DataType>{};

        for (std::size_t medoid_index = 0; medoid_index < medoids.size(); ++medoid_index) {
            ranking.offer(medoid_index, distance_of(sample_index, medoids[medoid_index]));
        }
        samples_to_nearest_medoid_indices_[sample_index]          = ranking.index(0);
        samples_to_nearest_medoid_distances_[sample_index]        = ranking.distance(0);
        samples_to_second_nearest_medoid_indices_[sample_index]   = ranking.index(1);
        samples_to_second_nearest_medoid_distances_[sample_index] = ranking.distance(1);
    }
    update_losses_with_closest_medoid_removal(medoids.size());
}

template <typename SamplesIterator>
auto FasterPAM<SamplesIterator>::Buffers::initial_loss() const -> DataType {
    return std::accumulate(samples_to_nearest_medoid_distances_.begin(),
                           samples_to_nearest_medoid_distances_.end(),
                           DataType{});
}

template <typename SamplesIterator>
void FasterPAM<SamplesIterator>::Buffers::update_losses_with_closest_medoid_removal(std::size_t n_medoids) {
    // With one medoid there is no second nearest medoid: its distance is the largest finite value, and
    // summing it over the samples overflowed (undefined for signed integral distances). find_best_swap
    // does not read these losses for one medoid.
    if (n_medoids < 2) {
        losses_with_closest_medoid_removal_.assign(n_medoids, DeltaType{0});
        return;
    }
    losses_with_closest_medoid_removal_ =
        pam::utils::compute_losses_with_closest_medoid_removal<DeltaType>(samples_to_nearest_medoid_indices_,
                                                                          samples_to_nearest_medoid_distances_,
                                                                          samples_to_second_nearest_medoid_distances_,
                                                                          n_medoids);
}

}  // namespace ffcl
