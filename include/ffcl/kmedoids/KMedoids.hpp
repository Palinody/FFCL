#pragma once

#include "ffcl/common/Utils.hpp"
#include "ffcl/common/algorithms/RestartDriver.hpp"
#include "ffcl/common/math/heuristics/Distances.hpp"
#include "ffcl/common/math/random/Distributions.hpp"
#include "ffcl/common/math/random/Sampling.hpp"
#include "ffcl/common/math/statistics/Statistics.hpp"
#include "ffcl/datastruct/matrix/PairwiseDistanceMatrix.hpp"

#include "ffcl/kmedoids/FasterMSC.hpp"
#include "ffcl/kmedoids/FasterPAM.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace ffcl {

template <typename Data, bool PrecomputePairwiseDistanceMatrix = true>
class KMedoids {
  public:
    static_assert(std::is_trivial_v<Data>, "Data must be trivial.");

    struct Options {
        Options& max_iter(std::size_t max_iter) {
            max_iter_ = max_iter;
            return *this;
        }

        Options& early_stopping(bool early_stopping) {
            early_stopping_ = early_stopping;
            return *this;
        }

        Options& patience(std::size_t patience) {
            patience_ = patience;
            return *this;
        }

        Options& n_init(std::size_t n_init) {
            n_init_ = n_init;
            return *this;
        }

        std::size_t max_iter_       = 100;
        bool        early_stopping_ = true;
        std::size_t patience_       = 0;
        std::size_t n_init_         = 1;
    };

    KMedoids(std::size_t n_medoids);

    KMedoids(std::size_t n_medoids, const Options& options);

    KMedoids(std::size_t n_medoids, const std::vector<std::size_t>& medoids_indices);

    KMedoids(std::size_t n_medoids, const std::vector<std::size_t>& medoids_indices, const Options& options);

    KMedoids(const KMedoids&) = delete;

    KMedoids<Data, PrecomputePairwiseDistanceMatrix>& set_options(const Options& options);

    template <template <typename> class KMedoidsAlgorithm, typename SamplesIterator>
    std::vector<std::size_t> fit(const SamplesIterator& samples_range_first,
                                 const SamplesIterator& samples_range_last,
                                 std::size_t            n_features);

    template <typename SamplesIterator>
    std::vector<std::size_t> fit(const SamplesIterator& samples_range_first,
                                 const SamplesIterator& samples_range_last,
                                 std::size_t            n_features);

    template <template <typename> class KMedoidsAlgorithm, typename SamplesIterator>
    std::vector<std::size_t> fit(const datastruct::PairwiseDistanceMatrix<SamplesIterator>& pairwise_distance_matrix);

    template <typename SamplesIterator>
    std::vector<std::size_t> fit(const datastruct::PairwiseDistanceMatrix<SamplesIterator>& pairwise_distance_matrix);

    template <typename SamplesIterator>
    std::vector<Data> forward(const SamplesIterator& samples_range_first,
                              const SamplesIterator& samples_range_last,
                              std::size_t            n_features) const;

    template <typename SamplesIterator>
    std::vector<Data> forward(
        const datastruct::PairwiseDistanceMatrix<SamplesIterator>& pairwise_distance_matrix) const;

    template <typename SamplesIterator>
    std::vector<std::size_t> predict(const SamplesIterator& samples_range_first,
                                     const SamplesIterator& samples_range_last,
                                     std::size_t            n_features) const;

    template <typename SamplesIterator>
    std::vector<std::size_t> predict(
        const datastruct::PairwiseDistanceMatrix<SamplesIterator>& pairwise_distance_matrix) const;

  private:
    // Throws std::invalid_argument when n_medoids or n_init is zero: a fit with no medoid or no restart
    // has nothing to return, whatever the input.
    void validate_options() const;

    // Throws std::invalid_argument when the fit cannot place n_medoids distinct medoids among `n_samples`
    // samples: too few samples, or initial medoids that are not n_medoids distinct sample indices.
    void validate_medoids(std::size_t n_samples) const;

    // number of medoids that a KMedoids instance should handle (could vary)
    std::size_t n_medoids_;
    // n_medoids_ x n_features_ vectorized matrix (n_medoids_ could vary)
    std::vector<std::size_t> medoids_;

    Options options_;
};

template <typename Data, bool PrecomputePairwiseDistanceMatrix>
KMedoids<Data, PrecomputePairwiseDistanceMatrix>::KMedoids(std::size_t n_medoids)
  : n_medoids_{n_medoids} {}

template <typename Data, bool PrecomputePairwiseDistanceMatrix>
KMedoids<Data, PrecomputePairwiseDistanceMatrix>::KMedoids(std::size_t n_medoids, const Options& options)
  : n_medoids_{n_medoids}
  , options_{options} {}

template <typename Data, bool PrecomputePairwiseDistanceMatrix>
KMedoids<Data, PrecomputePairwiseDistanceMatrix>::KMedoids(std::size_t                     n_medoids,
                                                           const std::vector<std::size_t>& medoids_indices)
  : n_medoids_{n_medoids}
  , medoids_{medoids_indices} {}

template <typename Data, bool PrecomputePairwiseDistanceMatrix>
KMedoids<Data, PrecomputePairwiseDistanceMatrix>::KMedoids(std::size_t                     n_medoids,
                                                           const std::vector<std::size_t>& medoids_indices,
                                                           const Options&                  options)
  : n_medoids_{n_medoids}
  , medoids_{medoids_indices}
  , options_{options} {}

template <typename Data, bool PrecomputePairwiseDistanceMatrix>
KMedoids<Data, PrecomputePairwiseDistanceMatrix>& KMedoids<Data, PrecomputePairwiseDistanceMatrix>::set_options(
    const Options& options) {
    options_ = options;
    return *this;
}

template <typename Data, bool PrecomputePairwiseDistanceMatrix>
void KMedoids<Data, PrecomputePairwiseDistanceMatrix>::validate_options() const {
    if (n_medoids_ == 0) {
        throw std::invalid_argument("FFCL: KMedoids needs n_medoids >= 1.");
    }
    if (options_.n_init_ == 0) {
        throw std::invalid_argument("FFCL: KMedoids needs n_init >= 1.");
    }
}

template <typename Data, bool PrecomputePairwiseDistanceMatrix>
void KMedoids<Data, PrecomputePairwiseDistanceMatrix>::validate_medoids(std::size_t n_samples) const {
    // The medoids are distinct sample indices, so there have to be at least `n_medoids_` samples.
    if (n_medoids_ > n_samples) {
        throw std::invalid_argument("FFCL: KMedoids needs n_medoids <= n_samples (" + std::to_string(n_medoids_) +
                                    " medoids requested for " + std::to_string(n_samples) + " samples).");
    }
    // Medoids passed to the constructor (or left by a previous fit) are the start of the single restart.
    if (medoids_.empty()) {
        return;
    }
    if (medoids_.size() != n_medoids_) {
        throw std::invalid_argument("FFCL: KMedoids needs exactly n_medoids initial medoids (" +
                                    std::to_string(medoids_.size()) + " given, " + std::to_string(n_medoids_) +
                                    " expected).");
    }
    auto sorted_medoids = medoids_;
    std::sort(sorted_medoids.begin(), sorted_medoids.end());

    if (sorted_medoids.back() >= n_samples) {
        throw std::invalid_argument("FFCL: an initial KMedoids medoid index is out of range (" +
                                    std::to_string(sorted_medoids.back()) + " for " + std::to_string(n_samples) +
                                    " samples).");
    }
    if (std::adjacent_find(sorted_medoids.begin(), sorted_medoids.end()) != sorted_medoids.end()) {
        throw std::invalid_argument("FFCL: the initial KMedoids medoids have to be distinct sample indices.");
    }
}

template <typename Data, bool PrecomputePairwiseDistanceMatrix>
template <template <typename> class KMedoidsAlgorithm, typename SamplesIterator>
std::vector<std::size_t> KMedoids<Data, PrecomputePairwiseDistanceMatrix>::fit(
    const SamplesIterator& samples_range_first,
    const SamplesIterator& samples_range_last,
    std::size_t            n_features) {
    validate_options();

    const std::size_t n_samples = common::get_n_samples(samples_range_first, samples_range_last, n_features);

    // An empty input has no medoid to pick. Returning an empty result keeps `fit` total.
    if (n_samples == 0) {
        medoids_.clear();
        return medoids_;
    }
    validate_medoids(n_samples);
#if FFCL_VALIDATE_INPUT == 1
    common::validate_finite_samples(samples_range_first, samples_range_last);
#endif

    using DatasetDescriptorType              = std::tuple<SamplesIterator, SamplesIterator, std::size_t>;
    DatasetDescriptorType dataset_descriptor = std::make_tuple(samples_range_first, samples_range_last, n_features);

    // contains the medoids indices for each tries which number is defined by options_.n_init_ if medoids_
    // werent already assigned
    auto medoids_candidates = std::vector<std::vector<std::size_t>>();

    // default initialization of the medoids if not initialized
    if (medoids_.empty()) {
        for (std::size_t medoid_index = 0; medoid_index < options_.n_init_; ++medoid_index) {
            const auto random_medoids = common::math::random::make_n_elements_from_interval<std::size_t>(
                n_medoids_,
                {0, common::get_n_samples(samples_range_first, samples_range_last, n_features)});

            // default initialization of the medoids indices if not initialized
            medoids_candidates.emplace_back(random_medoids);
        }
    } else {
        // if the medoids indices were already assigned, copy them once
        medoids_candidates.emplace_back(medoids_);
    }

    // instanciate a pairwise_distance_matrix only if PrecomputePairwiseDistanceMatrix is set to true
    std::unique_ptr<datastruct::PairwiseDistanceMatrix<SamplesIterator>> pairwise_distance_matrix_ptr;

    if constexpr (PrecomputePairwiseDistanceMatrix) {
        pairwise_distance_matrix_ptr =
            std::make_unique<datastruct::PairwiseDistanceMatrix<SamplesIterator>>(dataset_descriptor);
    }

    using AlgorithmType = KMedoidsAlgorithm<SamplesIterator>;

    const auto restart_options =
        common::algorithms::RestartOptions{options_.max_iter_, options_.early_stopping_, options_.patience_};

    const auto [best_index, states] = common::algorithms::run_restarts<AlgorithmType>(
        medoids_candidates,
        restart_options,
        [&](const std::size_t index) {
            if constexpr (PrecomputePairwiseDistanceMatrix) {
                return std::make_unique<AlgorithmType>(*pairwise_distance_matrix_ptr, medoids_candidates[index]);
            } else {
                return std::make_unique<AlgorithmType>(dataset_descriptor, medoids_candidates[index]);
            }
        },
        [](AlgorithmType& algorithm) { return algorithm.step(); },
        [](AlgorithmType& algorithm) { return algorithm.total_deviation(); },
        [](const std::vector<std::size_t>& left, const std::vector<std::size_t>& right) {
            return common::are_containers_equal(left, right);
        });

    medoids_ = states[best_index];

    return medoids_;
}

template <typename Data, bool PrecomputePairwiseDistanceMatrix>
template <typename SamplesIterator>
std::vector<std::size_t> KMedoids<Data, PrecomputePairwiseDistanceMatrix>::fit(
    const SamplesIterator& samples_range_first,
    const SamplesIterator& samples_range_last,
    std::size_t            n_features) {
    // execute fit function with a default PAM algorithm
    return fit<FasterPAM>(samples_range_first, samples_range_last, n_features);
}

template <typename Data, bool PrecomputePairwiseDistanceMatrix>
template <template <typename> class KMedoidsAlgorithm, typename SamplesIterator>
std::vector<std::size_t> KMedoids<Data, PrecomputePairwiseDistanceMatrix>::fit(
    const datastruct::PairwiseDistanceMatrix<SamplesIterator>& pairwise_distance_matrix) {
    validate_options();

    const std::size_t n_samples = pairwise_distance_matrix.n_rows();

    if (n_samples == 0) {
        medoids_.clear();
        return medoids_;
    }
    validate_medoids(n_samples);
    // contains the medoids indices for each tries which number is defined by options_.n_init_ if medoids_
    // werent already assigned
    auto medoids_candidates = std::vector<std::vector<std::size_t>>();

    // default initialization of the medoids if not initialized
    if (medoids_.empty()) {
        for (std::size_t medoid_index = 0; medoid_index < options_.n_init_; ++medoid_index) {
            const auto random_medoids = common::math::random::make_n_elements_from_interval<std::size_t>(
                n_medoids_,
                {0, pairwise_distance_matrix.n_rows()});

            // default initialization of the medoids indices if not initialized
            medoids_candidates.emplace_back(random_medoids);
        }
    } else {
        // if the medoids indices were already assigned, copy them once
        medoids_candidates.emplace_back(medoids_);
    }

    using AlgorithmType = KMedoidsAlgorithm<SamplesIterator>;

    const auto restart_options =
        common::algorithms::RestartOptions{options_.max_iter_, options_.early_stopping_, options_.patience_};

    const auto [best_index, states] = common::algorithms::run_restarts<AlgorithmType>(
        medoids_candidates,
        restart_options,
        [&](const std::size_t index) {
            return std::make_unique<AlgorithmType>(pairwise_distance_matrix, medoids_candidates[index]);
        },
        [](AlgorithmType& algorithm) { return algorithm.step(); },
        [](AlgorithmType& algorithm) { return algorithm.total_deviation(); },
        [](const std::vector<std::size_t>& left, const std::vector<std::size_t>& right) {
            return common::are_containers_equal(left, right);
        });

    medoids_ = states[best_index];

    return medoids_;
}

template <typename Data, bool PrecomputePairwiseDistanceMatrix>
template <typename SamplesIterator>
std::vector<std::size_t> KMedoids<Data, PrecomputePairwiseDistanceMatrix>::fit(
    const datastruct::PairwiseDistanceMatrix<SamplesIterator>& pairwise_distance_matrix) {
    // execute fit function with a default PAM algorithm
    return fit<FasterPAM>(pairwise_distance_matrix);
}

template <typename Data, bool PrecomputePairwiseDistanceMatrix>
template <typename SamplesIterator>
std::vector<Data> KMedoids<Data, PrecomputePairwiseDistanceMatrix>::forward(const SamplesIterator& samples_range_first,
                                                                            const SamplesIterator& samples_range_last,
                                                                            std::size_t            n_features) const {
    if (medoids_.empty() || samples_range_first == samples_range_last) {
        return {};
    }
#if FFCL_VALIDATE_INPUT == 1
    common::validate_finite_samples(samples_range_first, samples_range_last);
#endif

    return pam::utils::samples_to_nearest_medoid_distances(samples_range_first,
                                                           samples_range_last,
                                                           n_features,
                                                           medoids_);
}

template <typename Data, bool PrecomputePairwiseDistanceMatrix>
template <typename SamplesIterator>
std::vector<Data> KMedoids<Data, PrecomputePairwiseDistanceMatrix>::forward(
    const datastruct::PairwiseDistanceMatrix<SamplesIterator>& pairwise_distance_matrix) const {
    if (medoids_.empty() || pairwise_distance_matrix.n_rows() == 0) {
        return {};
    }
    return pam::utils::samples_to_nearest_medoid_distances(pairwise_distance_matrix, medoids_);
}

template <typename Data, bool PrecomputePairwiseDistanceMatrix>
template <typename SamplesIterator>
std::vector<std::size_t> KMedoids<Data, PrecomputePairwiseDistanceMatrix>::predict(
    const SamplesIterator& samples_range_first,
    const SamplesIterator& samples_range_last,
    std::size_t            n_features) const {
    if (medoids_.empty() || samples_range_first == samples_range_last) {
        return {};
    }
#if FFCL_VALIDATE_INPUT == 1
    common::validate_finite_samples(samples_range_first, samples_range_last);
#endif

    return pam::utils::samples_to_nth_nearest_medoid_indices(samples_range_first,
                                                             samples_range_last,
                                                             n_features,
                                                             medoids_);
}

template <typename Data, bool PrecomputePairwiseDistanceMatrix>
template <typename SamplesIterator>
std::vector<std::size_t> KMedoids<Data, PrecomputePairwiseDistanceMatrix>::predict(
    const datastruct::PairwiseDistanceMatrix<SamplesIterator>& pairwise_distance_matrix) const {
    if (medoids_.empty() || pairwise_distance_matrix.n_rows() == 0) {
        return {};
    }
    return pam::utils::samples_to_nearest_medoid_indices(pairwise_distance_matrix, medoids_);
}

}  // namespace ffcl
