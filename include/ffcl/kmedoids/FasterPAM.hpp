#pragma once

#include "ffcl/common/Constraints.hpp"
#include "ffcl/common/Views.hpp"
#include "ffcl/common/algorithms/NthNearest.hpp"
#include "ffcl/common/math/Infinity.hpp"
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
#include <limits>
#include <memory>
#include <numeric>
#include <tuple>
#include <type_traits>
#include <variant>
#include <vector>

namespace ffcl {

// `Samples` is the samples view type the medoids are chosen from (floating point features).
template <typename Samples>
class FasterPAM {
  public:
    static_assert(
        floating_samples_view<Samples>,
        "FasterPAM: the samples must be a samples view (rank-2 row-major ffcl::mdspan) of a floating point type.");

    using SamplesViewType = Samples;
    using DataType        = feature_type_t<Samples>;
    // The swap gains are sums over every sample, accumulated in at least double precision so that their rounding
    // bound (`swap_tolerance`) stays far below any gain the distances can resolve.
    using LossType = std::common_type_t<DataType, double>;

    using FirstVariantType  = datastruct::PairwiseDistanceMatrixDynamic<Samples>;
    using SecondVariantType = datastruct::PairwiseDistanceMatrix<Samples>;
    // The precomputed matrix is the caller's, not a copy: at 10 000 samples it is 400 MB and copying it
    // per restart dominated the run.
    using SecondVariantReferenceType = std::reference_wrapper<const SecondVariantType>;
    using StorageVariantType         = std::variant<FirstVariantType, SecondVariantReferenceType>;

    FasterPAM(const Samples& samples, const std::vector<std::size_t>& medoids);

    FasterPAM(const Samples& samples, const std::vector<std::size_t>& medoids, const DataType& loss);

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

    auto medoids() const -> const std::vector<std::size_t>&;

    auto step();

  private:
    // The distance between two samples, from the precomputed matrix when there is one and from the
    // samples otherwise. Every use site goes through here.
    auto distance(std::size_t left_index, std::size_t right_index) const -> DataType;

    // One row of the precomputed matrix, or null when the distances are computed on the fly. The swap
    // loops read it directly: through `distance` they reloaded the matrix pointer for every sample.
    auto candidate_distances(std::size_t candidate_index) const -> const DataType*;

    // Whether `sample_index` is one of the current medoids, from `medoid_flags_`. The nearest medoid of a medoid
    // is not necessarily itself: two samples at the same coordinates tie at distance zero.
    auto is_medoid(std::size_t sample_index) const -> bool;

    // Puts `sample_index` at medoid position `medoid_position`, keeping `medoid_flags_` in step.
    void replace_medoid(std::size_t medoid_position, std::size_t sample_index);

    // The rounding bound of a swap's total deviation change. A change is a sum of at most 4 n terms (the removal
    // loss, its corrections and the candidate's gain) whose magnitudes add up to at most twice the sum of the
    // second nearest distances. A swap is applied only when its change is below minus this bound: a tie computed
    // as a tiny negative change would otherwise be applied, and the passes could cycle between tied medoids
    // instead of reaching a local optimum.
    auto swap_tolerance() const -> LossType;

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
        std::vector<LossType>    losses_with_closest_medoid_removal_;
        // the sum of the distances to the second nearest medoid, which bounds the swap gains
        LossType second_nearest_distances_sum_ = 0;
    };

    auto find_best_swap(std::size_t medoid_candidate_index) const;

    auto swap_buffers(std::size_t medoid_candidate_index, std::size_t best_swap_index);

    StorageVariantType       storage_variant_;
    std::size_t              n_samples_;
    std::vector<std::size_t> medoids_;
    // whether each sample is one of `medoids_`
    std::vector<bool> medoid_flags_;
    // Position of the last swap the previous pass applied. The next pass stops there.
    std::size_t              last_swap_position_ = std::numeric_limits<std::size_t>::max();
    std::unique_ptr<Buffers> buffers_ptr_;
    DataType                 loss_;
};

template <typename Samples>
auto FasterPAM<Samples>::candidate_distances(const std::size_t candidate_index) const -> const DataType* {
    if (std::holds_alternative<FirstVariantType>(storage_variant_)) {
        return nullptr;
    }
    return std::get<SecondVariantReferenceType>(storage_variant_).get().row_data(candidate_index);
}

template <typename Samples>
auto FasterPAM<Samples>::distance(const std::size_t left_index, const std::size_t right_index) const -> DataType {
    if (std::holds_alternative<FirstVariantType>(storage_variant_)) {
        return std::get<FirstVariantType>(storage_variant_)(left_index, right_index);
    }
    return std::get<SecondVariantReferenceType>(storage_variant_).get()(left_index, right_index);
}

template <typename Samples>
auto FasterPAM<Samples>::is_medoid(const std::size_t sample_index) const -> bool {
    return medoid_flags_[sample_index];
}

template <typename Samples>
void FasterPAM<Samples>::replace_medoid(const std::size_t medoid_position, const std::size_t sample_index) {
    medoid_flags_[medoids_[medoid_position]] = false;
    medoid_flags_[sample_index]              = true;
    medoids_[medoid_position]                = sample_index;
}

template <typename Samples>
auto FasterPAM<Samples>::swap_tolerance() const -> LossType {
    return static_cast<LossType>(8 * n_samples_) * std::numeric_limits<LossType>::epsilon() *
           buffers_ptr_->second_nearest_distances_sum_;
}

template <typename Samples>
FasterPAM<Samples>::FasterPAM(const Samples& samples, const std::vector<std::size_t>& medoids)
  : FasterPAM<Samples>::FasterPAM(samples, medoids, common::infinity<DataType>()) {
    // compute initial loss
    loss_ = buffers_ptr_->initial_loss();
}

template <typename Samples>
FasterPAM<Samples>::FasterPAM(const Samples& samples, const std::vector<std::size_t>& medoids, const DataType& loss)
  : storage_variant_{FirstVariantType(samples)}
  , n_samples_{std::get<FirstVariantType>(storage_variant_).n_rows()}
  , medoids_{medoids}
  , medoid_flags_{pam::utils::make_medoid_flags(n_samples_, medoids_)}
  , buffers_ptr_{std::make_unique<Buffers>(n_samples_,
                                           medoids_,
                                           [this](std::size_t sample_index, std::size_t medoid_sample_index) {
                                               return distance(medoid_sample_index, sample_index);
                                           })}
  , loss_{loss} {}

template <typename Samples>
FasterPAM<Samples>::FasterPAM(const SecondVariantType&        pairwise_distance_matrix,
                              const std::vector<std::size_t>& medoids)
  : FasterPAM<Samples>::FasterPAM(pairwise_distance_matrix, medoids, common::infinity<DataType>()) {
    // compute initial loss
    loss_ = buffers_ptr_->initial_loss();
}

template <typename Samples>
FasterPAM<Samples>::FasterPAM(const SecondVariantType&        pairwise_distance_matrix,
                              const std::vector<std::size_t>& medoids,
                              const DataType&                 loss)
  : storage_variant_{std::cref(pairwise_distance_matrix)}
  , n_samples_{pairwise_distance_matrix.n_rows()}
  , medoids_{medoids}
  , medoid_flags_{pam::utils::make_medoid_flags(n_samples_, medoids_)}
  , buffers_ptr_{std::make_unique<Buffers>(n_samples_,
                                           medoids_,
                                           [this](std::size_t sample_index, std::size_t medoid_sample_index) {
                                               return distance(medoid_sample_index, sample_index);
                                           })}
  , loss_{loss} {}

template <typename Samples>
auto FasterPAM<Samples>::medoids() const -> const std::vector<std::size_t>& {
    return medoids_;
}

template <typename Samples>
auto FasterPAM<Samples>::total_deviation() const {
    return loss_;
}

template <typename Samples>
auto FasterPAM<Samples>::step() {
    // With one medoid the second-nearest distance is the largest finite value, so the removal loss of the
    // general swap formula overflows and no swap is ever accepted. The objective is then simply the sum of the
    // distances to that one medoid, and the best sample is the one with the least total distance.
    if (medoids_.size() == 1) {
        auto best_medoid     = medoids_[0];
        auto best_total_loss = std::numeric_limits<double>::infinity();

        for (std::size_t candidate = 0; candidate < n_samples_; ++candidate) {
            auto total_loss = 0.0;
            for (std::size_t other_sample = 0; other_sample < n_samples_; ++other_sample) {
                total_loss += static_cast<double>(distance(candidate, other_sample));
            }
            if (total_loss < best_total_loss) {
                best_total_loss = total_loss;
                best_medoid     = candidate;
            }
        }
        if (best_medoid != medoids_[0]) {
            replace_medoid(0, best_medoid);
            buffers_ptr_ = std::make_unique<Buffers>(n_samples_,
                                                     medoids_,
                                                     [this](std::size_t sample_index, std::size_t medoid_sample_index) {
                                                         return distance(medoid_sample_index, sample_index);
                                                     });
        }
        loss_ = static_cast<DataType>(best_total_loss);
        return medoids_;
    }
    using SwapResultType = std::pair<LossType, std::size_t>;

    last_swap_position_ = kmedoids::eager_swap_loop<SwapResultType>(
        n_samples_,
        kmedoids::eager_swap_batch_size(n_samples_),
        // execute only if the current candidate is not already selected as a medoid
        [this](std::size_t medoid_candidate_index) { return is_medoid(medoid_candidate_index); },
        // the total deviation change for the best swap candidate and its index in the dataset
        [this](std::size_t medoid_candidate_index) { return find_best_swap(medoid_candidate_index); },
        [this](const SwapResultType& swap_result) { return std::get<0>(swap_result) < -swap_tolerance(); },
        [this](std::size_t medoid_candidate_index, const SwapResultType& swap_result) {
            const auto& best_swap_index = std::get<1>(swap_result);
            // swap roles of medoid m* and non-medoid x_o
            replace_medoid(best_swap_index, medoid_candidate_index);
            // update FasterPAM buffers
            loss_ = swap_buffers(medoid_candidate_index, best_swap_index);
            buffers_ptr_->update_losses_with_closest_medoid_removal(medoids_.size());
        },
        std::min(last_swap_position_, n_samples_));
    return medoids_;
}

template <typename Samples>
auto FasterPAM<Samples>::find_best_swap(std::size_t medoid_candidate_index) const {
    // TD set to the positive loss of removing medoid mi and assigning all of its members to the next best
    // alternative
    auto delta_td_mi = buffers_ptr_->losses_with_closest_medoid_removal_;
    // The negative loss of adding the replacement medoid candidate x_c
    // and reassigning all objects closest to this new medoid
    LossType delta_td_xc = 0;

    const auto& samples_to_nearest_medoid_indices          = buffers_ptr_->samples_to_nearest_medoid_indices_;
    const auto& samples_to_nearest_medoid_distances        = buffers_ptr_->samples_to_nearest_medoid_distances_;
    const auto& samples_to_second_nearest_medoid_distances = buffers_ptr_->samples_to_second_nearest_medoid_distances_;

    // The candidate's row of the precomputed matrix, read as one contiguous line. Without a matrix the
    // distance is computed per pair.
    const auto* candidate_row = candidate_distances(medoid_candidate_index);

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
            delta_td_xc += static_cast<LossType>(distance_oc) - static_cast<LossType>(distance_1);
            // ∆TD{+nearest(o)} ← ∆TD{+nearest(o)} + d{nearest(o)} − d{second(o)};
            delta_td_mi[index_1] += static_cast<LossType>(distance_1) - static_cast<LossType>(distance_2);

        } else if (distance_oc < distance_2) {
            // ∆TD{+nearest(o)} ← ∆TD{+nearest(o)} + d_oj − d{second(o)};
            delta_td_mi[index_1] += static_cast<LossType>(distance_oc) - static_cast<LossType>(distance_2);
        }
    }
    // i ← argmin(∆TD_i), with i: index of medoids elements
    const auto [best_swap_index, best_swap_distance] = common::math::statistics::get_min_index_value_pair(delta_td_mi);

    return std::make_pair(delta_td_xc + best_swap_distance, best_swap_index);
}

template <typename Samples>
auto FasterPAM<Samples>::swap_buffers(std::size_t medoid_candidate_index, std::size_t best_swap_index) {
    DataType loss = 0;

    auto& samples_to_nearest_medoid_indices          = buffers_ptr_->samples_to_nearest_medoid_indices_;
    auto& samples_to_second_nearest_medoid_indices   = buffers_ptr_->samples_to_second_nearest_medoid_indices_;
    auto& samples_to_nearest_medoid_distances        = buffers_ptr_->samples_to_nearest_medoid_distances_;
    auto& samples_to_second_nearest_medoid_distances = buffers_ptr_->samples_to_second_nearest_medoid_distances_;

    const auto* candidate_row = candidate_distances(medoid_candidate_index);

    // The medoid at `best_swap_index` has just been replaced by `medoid_candidate_index`. Every sample
    // whose nearest or second nearest medoid was the replaced one has to be rescanned.
    const auto rescan = [&](std::size_t     other_sample_index,
                            std::size_t     excluded_index,
                            std::size_t     fallback_index,
                            const DataType& fallback_distance) {
        return ffcl::pam::utils::rescan_nearest_medoid<DataType>(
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

template <typename Samples>
template <typename DistanceOf>
FasterPAM<Samples>::Buffers::Buffers(const std::size_t               n_samples,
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

template <typename Samples>
auto FasterPAM<Samples>::Buffers::initial_loss() const -> DataType {
    return std::accumulate(samples_to_nearest_medoid_distances_.begin(),
                           samples_to_nearest_medoid_distances_.end(),
                           DataType{});
}

template <typename Samples>
void FasterPAM<Samples>::Buffers::update_losses_with_closest_medoid_removal(std::size_t n_medoids) {
    losses_with_closest_medoid_removal_ =
        ffcl::pam::utils::compute_losses_with_closest_medoid_removal<DataType, LossType>(
            samples_to_nearest_medoid_indices_,
            samples_to_nearest_medoid_distances_,
            samples_to_second_nearest_medoid_distances_,
            n_medoids);
    second_nearest_distances_sum_ = std::accumulate(samples_to_second_nearest_medoid_distances_.begin(),
                                                    samples_to_second_nearest_medoid_distances_.end(),
                                                    LossType{});
}

}  // namespace ffcl
