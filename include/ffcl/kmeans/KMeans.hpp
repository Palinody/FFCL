#pragma once

#include "ffcl/common/Utils.hpp"
#include "ffcl/common/algorithms/RestartDriver.hpp"
#include "ffcl/common/math/heuristics/Distances.hpp"
#include "ffcl/common/math/random/Distributions.hpp"
#include "ffcl/common/math/random/Sampling.hpp"
#include "ffcl/common/math/statistics/Statistics.hpp"
#include "ffcl/kmeans/Hamerly.hpp"
#include "ffcl/kmeans/KMeansPlusPlus.hpp"
#include "ffcl/kmeans/Lloyd.hpp"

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
#include <vector>

namespace ffcl {

template <typename Data>
class KMeans {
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

        Options& tolerance(const Data& tolerance) {
            tolerance_ = tolerance;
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
        Data        tolerance_      = 0;
        std::size_t n_init_         = 1;
    };

  public:
    KMeans(std::size_t n_centroids);

    KMeans(std::size_t n_centroids, const Options& options);

    KMeans(std::size_t n_centroids, const std::vector<Data>& centroids);

    KMeans(std::size_t n_centroids, const std::vector<Data>& centroids, const Options& options);

    KMeans(const KMeans&) = delete;

    KMeans<Data>& set_options(const Options& options);

    template <template <typename> class KMeansAlgorithm, typename SamplesIterator, typename Function>
    std::vector<Data> fit(const SamplesIterator& samples_range_first,
                          const SamplesIterator& samples_range_last,
                          std::size_t            n_features,
                          const Function&        centroids_initializer);

    template <template <typename> class KMeansAlgorithm, typename SamplesIterator>
    std::vector<Data> fit(const SamplesIterator& samples_range_first,
                          const SamplesIterator& samples_range_last,
                          std::size_t            n_features);

    template <typename SamplesIterator, typename Function>
    std::vector<Data> fit(const SamplesIterator& samples_range_first,
                          const SamplesIterator& samples_range_last,
                          std::size_t            n_features,
                          const Function&        centroids_initializer);

    template <typename SamplesIterator>
    std::vector<Data> fit(const SamplesIterator& samples_range_first,
                          const SamplesIterator& samples_range_last,
                          std::size_t            n_features);

    template <typename SamplesIterator>
    std::vector<Data> forward(const SamplesIterator& samples_range_first,
                              const SamplesIterator& samples_range_last,
                              std::size_t            n_features) const;

    template <typename SamplesIterator>
    std::vector<std::size_t> predict(const SamplesIterator& samples_range_first,
                                     const SamplesIterator& samples_range_last,
                                     std::size_t            n_features) const;

  private:
    void prune_unassigned_centroids();  // NOT IMPLEMENTED

    // number of centroids that a KMeans instance should handle (could vary)
    std::size_t n_centroids_;
    // n_centroids_ x n_features_ vectorized matrix (n_centroids_ could vary)
    std::vector<Data> centroids_;

    Options options_;
};

template <typename Data>
KMeans<Data>::KMeans(std::size_t n_centroids)
  : n_centroids_{n_centroids} {}

template <typename Data>
KMeans<Data>::KMeans(std::size_t n_centroids, const Options& options)
  : n_centroids_{n_centroids}
  , options_{options} {}

template <typename Data>
KMeans<Data>::KMeans(std::size_t n_centroids, const std::vector<Data>& centroids)
  : n_centroids_{n_centroids}
  , centroids_{centroids} {}

template <typename Data>
KMeans<Data>::KMeans(std::size_t n_centroids, const std::vector<Data>& centroids, const Options& options)
  : n_centroids_{n_centroids}
  , centroids_{centroids}
  , options_{options} {}

template <typename Data>
KMeans<Data>& KMeans<Data>::set_options(const Options& options) {
    options_ = options;
    return *this;
}

template <typename Data>
template <template <typename> class KMeansAlgorithm, typename SamplesIterator, typename Function>
std::vector<Data> KMeans<Data>::fit(const SamplesIterator& samples_range_first,
                                    const SamplesIterator& samples_range_last,
                                    std::size_t            n_features,
                                    const Function&        centroids_initializer) {
    // A fit with no centroid or no restart has nothing to return: both are contract violations, whatever
    // the input.
    if (n_centroids_ == 0) {
        throw std::invalid_argument("FFCL: KMeans needs n_centroids >= 1.");
    }
    if (options_.n_init_ == 0) {
        throw std::invalid_argument("FFCL: KMeans needs n_init >= 1.");
    }
    const std::size_t n_samples = common::get_n_samples(samples_range_first, samples_range_last, n_features);

    // An empty input has no centroids to place. Returning an empty result keeps `fit` total; a caller
    // that then calls `predict` gets an empty label vector rather than a read past the end.
    if (n_samples == 0) {
        centroids_.clear();
        return centroids_;
    }
#if FFCL_VALIDATE_INPUT == 1
    common::validate_finite_samples(samples_range_first, samples_range_last);
#endif

    // Centroids passed to the constructor (or left by a previous fit) are the start of the single
    // restart: they have to be n_centroids rows of n_features values.
    if (!centroids_.empty()) {
        if (centroids_.size() != n_centroids_ * n_features) {
            throw std::invalid_argument("FFCL: KMeans needs the initial centroids to hold n_centroids * n_features "
                                        "values (" +
                                        std::to_string(centroids_.size()) + " given, " +
                                        std::to_string(n_centroids_ * n_features) + " expected).");
        }
#if FFCL_VALIDATE_INPUT == 1
        if (!std::all_of(centroids_.begin(), centroids_.end(), [](const Data& value) {
                return common::is_finite_value(value);
            })) {
            throw std::invalid_argument("FFCL: an initial KMeans centroid coordinate is NaN or infinite.");
        }
#endif
    }

    // contains the centroids for each tries which number is defined by options_.n_init_ if centroids_ werent already
    // assigned
    auto centroids_candidates = std::vector<std::vector<Data>>();

    if (centroids_.empty()) {
        for (std::size_t centroid_index = 0; centroid_index < options_.n_init_; ++centroid_index) {
            // default initialization of the centroids if not initialized
            centroids_candidates.emplace_back(
                centroids_initializer(samples_range_first, samples_range_last, n_features, n_centroids_));
        }
    } else {
        // if the centroids were already assigned, copy them once
        centroids_candidates.emplace_back(centroids_);
    }

    using AlgorithmType = KMeansAlgorithm<SamplesIterator>;

    const auto restart_options =
        common::algorithms::RestartOptions{options_.max_iter_, options_.early_stopping_, options_.patience_};

    const auto [best_index, states] = common::algorithms::run_restarts<AlgorithmType>(
        centroids_candidates,
        restart_options,
        [&](const std::size_t index) {
            return std::make_unique<AlgorithmType>(std::make_tuple(samples_range_first, samples_range_last, n_features),
                                                   centroids_candidates[index]);
        },
        [](AlgorithmType& algorithm) { return algorithm.step(); },
        [](AlgorithmType& algorithm) { return algorithm.total_deviation(); },
        [&](const std::vector<Data>& left, const std::vector<Data>& right) {
            return common::are_containers_equal(left, right, options_.tolerance_);
        });

    centroids_ = states[best_index];

    return centroids_;
}

template <typename Data>
template <template <typename> class KMeansAlgorithm, typename SamplesIterator>
std::vector<Data> KMeans<Data>::fit(const SamplesIterator& samples_range_first,
                                    const SamplesIterator& samples_range_last,
                                    std::size_t            n_features) {
    // execute fit function with a default initialization algorithm
    // kmeansplusplus::make_centroids || common::math::random::init_uniform
    return fit<KMeansAlgorithm>(samples_range_first,
                                samples_range_last,
                                n_features,
                                kmeansplusplus::make_centroids<SamplesIterator>);
}

template <typename Data>
template <typename SamplesIterator, typename Function>
std::vector<Data> KMeans<Data>::fit(const SamplesIterator& samples_range_first,
                                    const SamplesIterator& samples_range_last,
                                    std::size_t            n_features,
                                    const Function&        centroids_initializer) {
    // execute fit function with a default initialization algorithm
    // kmeansplusplus::make_centroids || common::math::random::init_uniform
    return fit<Hamerly>(samples_range_first, samples_range_last, n_features, centroids_initializer);
}

template <typename Data>
template <typename SamplesIterator>
std::vector<Data> KMeans<Data>::fit(const SamplesIterator& samples_range_first,
                                    const SamplesIterator& samples_range_last,
                                    std::size_t            n_features) {
    // execute fit function with a default initialization algorithm
    // kmeansplusplus::make_centroids || common::math::random::init_uniform
    return fit<Hamerly>(samples_range_first,
                        samples_range_last,
                        n_features,
                        kmeansplusplus::make_centroids<SamplesIterator>);
}

template <typename Data>
template <typename SamplesIterator>
std::vector<Data> KMeans<Data>::forward(const SamplesIterator& samples_range_first,
                                        const SamplesIterator& samples_range_last,
                                        std::size_t            n_features) const {
    if (centroids_.empty() || samples_range_first == samples_range_last) {
        return {};
    }
#if FFCL_VALIDATE_INPUT == 1
    common::validate_finite_samples(samples_range_first, samples_range_last);
#endif

    return kmeans::utils::samples_to_nearest_centroid_distances(samples_range_first,
                                                                samples_range_last,
                                                                n_features,
                                                                centroids_);
}

template <typename Data>
template <typename SamplesIterator>
std::vector<std::size_t> KMeans<Data>::predict(const SamplesIterator& samples_range_first,
                                               const SamplesIterator& samples_range_last,
                                               std::size_t            n_features) const {
    // nothing was fitted (an empty input) or there is nothing to label
    if (centroids_.empty() || samples_range_first == samples_range_last) {
        return {};
    }
#if FFCL_VALIDATE_INPUT == 1
    common::validate_finite_samples(samples_range_first, samples_range_last);
#endif

    return kmeans::utils::samples_to_nearest_centroid_indices(samples_range_first,
                                                              samples_range_last,
                                                              n_features,
                                                              centroids_);
}

}  // namespace ffcl
