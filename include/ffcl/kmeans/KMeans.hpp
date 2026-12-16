#pragma once

#include "ffcl/common/Utils.hpp"
#include "ffcl/common/algorithms/RestartDriver.hpp"
#include "ffcl/common/math/heuristics/Distances.hpp"
#include "ffcl/common/math/random/Distributions.hpp"
#include "ffcl/common/math/random/Engine.hpp"
#include "ffcl/common/math/random/Sampling.hpp"
#include "ffcl/common/math/statistics/Statistics.hpp"
#include "ffcl/kmeans/Hamerly.hpp"
#include "ffcl/kmeans/KMeansPlusPlus.hpp"
#include "ffcl/kmeans/Lloyd.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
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

        // Seeds the engine the random starts are drawn from: a fit with a seed draws the same starts as every other
        // fit with that seed (with the same standard library, see `common/math/random/Engine.hpp`). Without one,
        // every fit draws from a fresh `std::random_device` seed.
        Options& seed(std::uint64_t seed) {
            seed_ = seed;
            return *this;
        }

        std::size_t                  max_iter_       = 100;
        bool                         early_stopping_ = true;
        std::size_t                  patience_       = 0;
        Data                         tolerance_      = 0;
        std::size_t                  n_init_         = 1;
        std::optional<std::uint64_t> seed_           = std::nullopt;
    };

  public:
    KMeans(std::size_t n_centroids);

    KMeans(std::size_t n_centroids, const Options& options);

    KMeans(std::size_t n_centroids, const std::vector<Data>& centroids);

    KMeans(std::size_t n_centroids, const std::vector<Data>& centroids, const Options& options);

    KMeans(const KMeans&) = delete;

    KMeans<Data>& set_options(const Options& options);

    // `centroids_initializer` draws the initial centroids of every restart when none were given to the constructor
    // (`kmeansplusplus::make_centroids` by default). It is called as `centroids_initializer(samples_range_first,
    // samples_range_last, n_features, n_centroids, engine)` with the fit's engine, the one `Options::seed` seeds,
    // when it takes one, and without the engine otherwise; the seed then does not reach its draws.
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

    // Throws std::invalid_argument when the centroids are not `n_centroids` rows of `n_features` values: a
    // range with another feature count than the fit would be read against the wrong centroid layout.
    void validate_n_features(std::size_t n_features) const;

    // Throws std::invalid_argument when a start (the constructor's centroids or one returned by the
    // initializer, named by `origin`) is not `n_centroids` rows of `n_features` values, and, with
    // FFCL_VALIDATE_INPUT, when one of its coordinates is NaN or infinite.
    void validate_initial_centroids(const std::vector<Data>& centroids,
                                    std::size_t              n_features,
                                    const char*              origin) const;

    // number of centroids that a KMeans instance should handle (could vary)
    std::size_t n_centroids_;
    // the centroids given to the constructor, the start of every fit; empty when the initializer draws
    // the starts. A fit used to start from the previous fit's centroids instead, which broke a refit with
    // another feature count and ignored n_init after the first fit.
    std::vector<Data> initial_centroids_;
    // n_centroids_ x n_features_ vectorized matrix, the fitted centroids (the constructor's before a fit)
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
  , initial_centroids_{centroids}
  , centroids_{centroids} {}

template <typename Data>
KMeans<Data>::KMeans(std::size_t n_centroids, const std::vector<Data>& centroids, const Options& options)
  : n_centroids_{n_centroids}
  , initial_centroids_{centroids}
  , centroids_{centroids}
  , options_{options} {}

template <typename Data>
KMeans<Data>& KMeans<Data>::set_options(const Options& options) {
    options_ = options;
    return *this;
}

template <typename Data>
void KMeans<Data>::validate_initial_centroids(const std::vector<Data>& centroids,
                                              std::size_t              n_features,
                                              const char*              origin) const {
    if (centroids.size() != n_centroids_ * n_features) {
        throw std::invalid_argument(std::string("FFCL: KMeans needs ") + origin +
                                    " to hold n_centroids * n_features values (" + std::to_string(centroids.size()) +
                                    " given, " + std::to_string(n_centroids_ * n_features) + " expected).");
    }
#if FFCL_VALIDATE_INPUT == 1
    if (!std::all_of(centroids.begin(), centroids.end(), [](const Data& value) {
            return common::is_finite_value(value);
        })) {
        throw std::invalid_argument(std::string("FFCL: a coordinate of ") + origin + " is NaN or infinite.");
    }
#else
    common::ignore_parameters(origin);
#endif
}

template <typename Data>
void KMeans<Data>::validate_n_features(std::size_t n_features) const {
    if (centroids_.size() != n_centroids_ * n_features) {
        throw std::invalid_argument("FFCL: KMeans holds " + std::to_string(centroids_.size()) +
                                    " centroid values for " + std::to_string(n_centroids_) +
                                    " centroids, which is not a range of " + std::to_string(n_features) + " features.");
    }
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
    const std::size_t n_samples = common::validate_sample_shape(samples_range_first, samples_range_last, n_features);

    // An empty input has no centroids to place. Returning an empty result keeps `fit` total; a caller
    // that then calls `predict` gets an empty label vector rather than a read past the end.
    if (n_samples == 0) {
        centroids_.clear();
        return centroids_;
    }
#if FFCL_VALIDATE_INPUT == 1
    common::validate_finite_samples(samples_range_first, samples_range_last);
#endif

    // Centroids passed to the constructor are the start of the single restart of every fit: they have to
    // be n_centroids rows of n_features values.
    if (!initial_centroids_.empty()) {
        validate_initial_centroids(initial_centroids_, n_features, "the initial centroids");
    }

    // contains the centroids for each tries which number is defined by options_.n_init_ if no initial
    // centroids were given
    auto centroids_candidates = std::vector<std::vector<Data>>();

    if (initial_centroids_.empty()) {
        // one engine for every start of the fit, so the starts of a seeded fit are the same in every fit
        auto engine = common::math::random::make_engine(options_.seed_);

        const auto draw_centroids = [&] {
            if constexpr (std::is_invocable_v<const Function&,
                                              const SamplesIterator&,
                                              const SamplesIterator&,
                                              std::size_t,
                                              std::size_t,
                                              common::math::random::EngineType&>) {
                return centroids_initializer(samples_range_first, samples_range_last, n_features, n_centroids_, engine);
            } else {
                return centroids_initializer(samples_range_first, samples_range_last, n_features, n_centroids_);
            }
        };
        for (std::size_t centroid_index = 0; centroid_index < options_.n_init_; ++centroid_index) {
            // default initialization of the centroids if not initialized
            centroids_candidates.emplace_back(draw_centroids());
            // a start of another size used to be fitted as it was, giving another number of centroids
            // than n_centroids, and a NaN coordinate went into the restart unchecked
            validate_initial_centroids(centroids_candidates.back(), n_features, "the initializer's centroids");
        }
    } else {
        // if the centroids were given to the constructor, copy them once
        centroids_candidates.emplace_back(initial_centroids_);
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
        // the loss the restarts are ranked on is the inertia, the sum of squared distances, as in the usual
        // convention; `total_deviation` stays the sum of unsquared distances for the callers that want it
        [](AlgorithmType& algorithm) { return algorithm.inertia(); },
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
    common::validate_sample_shape(samples_range_first, samples_range_last, n_features);

    if (centroids_.empty() || samples_range_first == samples_range_last) {
        return {};
    }
    validate_n_features(n_features);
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
    common::validate_sample_shape(samples_range_first, samples_range_last, n_features);

    // nothing was fitted (an empty input) or there is nothing to label
    if (centroids_.empty() || samples_range_first == samples_range_last) {
        return {};
    }
    validate_n_features(n_features);
#if FFCL_VALIDATE_INPUT == 1
    common::validate_finite_samples(samples_range_first, samples_range_last);
#endif

    return kmeans::utils::samples_to_nearest_centroid_indices(samples_range_first,
                                                              samples_range_last,
                                                              n_features,
                                                              centroids_);
}

}  // namespace ffcl
