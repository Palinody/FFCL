#pragma once

#include "ffcl/common/Constraints.hpp"
#include "ffcl/common/Views.hpp"
#include "ffcl/common/algorithms/RestartDriver.hpp"
#include "ffcl/common/math/Comparison.hpp"
#include "ffcl/common/math/Finite.hpp"
#include "ffcl/common/math/heuristics/Distances.hpp"
#include "ffcl/common/math/random/Distributions.hpp"
#include "ffcl/common/math/random/Sampling.hpp"
#include "ffcl/common/math/statistics/Statistics.hpp"
#include "ffcl/kmeans/Hamerly.hpp"
#include "ffcl/kmeans/KMeansPlusPlus.hpp"
#include "ffcl/kmeans/Lloyd.hpp"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <ranges>
#include <stdexcept>
#include <string>
#include <vector>

namespace ffcl {

template <typename Data>
class KMeans {
  public:
    static_assert(floating_feature_value<Data>,
                  "KMeans: the samples must be floating point (centroids are averages, distances are Euclidean).");

    struct Options {
        Options() = default;

        // declared because the copy assignment below is: an implicit copy next to a user-declared assignment is
        // deprecated, and clang's -Wdeprecated-copy-with-user-provided-copy reports it at every use
        Options(const Options&) = default;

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

        Options& operator=(const Options& options) {
            max_iter_       = options.max_iter_;
            early_stopping_ = options.early_stopping_;
            patience_       = options.patience_;
            tolerance_      = options.tolerance_;
            n_init_         = options.n_init_;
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

    // Fits the centroids on `samples` (a `floating_samples_view` whose feature type is `Data`) with
    // `KMeansAlgorithm` (`Lloyd` or `Hamerly`). `centroids_initializer(samples, n_centroids)` draws the initial
    // centroids of every restart when none were given (`kmeansplusplus::make_centroids` by default,
    // `common::math::random::init_uniform` or `init_spatial_uniform` otherwise).
    template <template <typename> class KMeansAlgorithm, typename Samples, typename Function>
    requires floating_samples_view<Samples>&& std::same_as<feature_type_t<Samples>, Data> std::vector<Data> fit(
        const Samples&  samples,
        const Function& centroids_initializer);

    template <template <typename> class KMeansAlgorithm, typename Samples>
    requires floating_samples_view<Samples>&& std::same_as<feature_type_t<Samples>, Data> std::vector<Data> fit(
        const Samples& samples);

    // The same with `Hamerly`.
    template <typename Samples, typename Function>
    requires floating_samples_view<Samples>&& std::same_as<feature_type_t<Samples>, Data> std::vector<Data> fit(
        const Samples&  samples,
        const Function& centroids_initializer);

    template <typename Samples>
    requires floating_samples_view<Samples>&& std::same_as<feature_type_t<Samples>, Data> std::vector<Data> fit(
        const Samples& samples);

    // The distance from every sample to its nearest centroid.
    template <floating_samples_view Samples>
    std::vector<Data> forward(const Samples& samples) const;

    // The index of every sample's nearest centroid.
    template <floating_samples_view Samples>
    std::vector<std::size_t> predict(const Samples& samples) const;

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
template <template <typename> class KMeansAlgorithm, typename Samples, typename Function>
requires floating_samples_view<Samples>&& std::same_as<feature_type_t<Samples>, Data> std::vector<Data>
KMeans<Data>::fit(const Samples& samples, const Function& centroids_initializer) {
    const std::size_t n_samples  = ffcl::n_samples(samples);
    const std::size_t n_features = ffcl::n_features(samples);

    if (n_centroids_ == 0) {
        throw std::invalid_argument("FFCL: KMeans needs at least one centroid.");
    }
    if (options_.n_init_ == 0) {
        throw std::invalid_argument("FFCL: KMeans needs at least one restart (n_init > 0).");
    }
    if (!centroids_.empty() && centroids_.size() != n_centroids_ * n_features) {
        throw std::invalid_argument("FFCL: the initial centroids must hold n_centroids * n_features values (" +
                                    std::to_string(centroids_.size()) + " given for " + std::to_string(n_centroids_) +
                                    " centroids of " + std::to_string(n_features) + " features).");
    }
#if FFCL_VALIDATE_INPUT == 1
    // A non-finite starting centroid makes every distance to it NaN, so the assignment is arbitrary.
    if (!centroids_.empty() &&
        !std::ranges::all_of(centroids_, [](const Data& value) { return common::is_finite_value(value); })) {
        throw std::invalid_argument("FFCL: an initial KMeans centroid coordinate is NaN or infinite.");
    }
#endif

    // An empty input has no centroids to place. Returning an empty result keeps `fit` total; a caller that then
    // calls `predict` gets an empty label vector rather than a read past the end.
    if (n_samples == 0) {
        centroids_.clear();
        return centroids_;
    }
#if FFCL_VALIDATE_INPUT == 1
    common::validate_finite_samples(samples);
#endif

    // the initial centroids of every restart (`options_.n_init_` of them), or the given ones once
    auto centroids_candidates = std::vector<std::vector<Data>>();

    if (centroids_.empty()) {
        for (std::size_t init_index = 0; init_index < options_.n_init_; ++init_index) {
            centroids_candidates.emplace_back(centroids_initializer(samples, n_centroids_));
        }
    } else {
        centroids_candidates.emplace_back(centroids_);
    }

    using AlgorithmType = KMeansAlgorithm<Samples>;

    const auto restart_options =
        common::algorithms::RestartOptions{options_.max_iter_, options_.early_stopping_, options_.patience_};

    const auto [best_index, states] = common::algorithms::run_restarts<AlgorithmType, std::vector<Data>>(
        centroids_candidates.size(),
        restart_options,
        [&](const std::size_t index) { return std::make_unique<AlgorithmType>(samples, centroids_candidates[index]); },
        [](const AlgorithmType& algorithm) { return algorithm.centroids(); },
        [](AlgorithmType& algorithm) { return algorithm.step(); },
        [](AlgorithmType& algorithm) { return algorithm.total_deviation(); },
        [&](const std::vector<Data>& left, const std::vector<Data>& right) {
            return common::are_containers_equal(left, right, options_.tolerance_);
        });

    centroids_ = states[best_index];

    return centroids_;
}

template <typename Data>
template <template <typename> class KMeansAlgorithm, typename Samples>
requires floating_samples_view<Samples>&& std::same_as<feature_type_t<Samples>, Data> std::vector<Data>
KMeans<Data>::fit(const Samples& samples) {
    return fit<KMeansAlgorithm>(samples, [](const Samples& view, std::size_t n_centroids) {
        return kmeansplusplus::make_centroids(view, n_centroids);
    });
}

template <typename Data>
template <typename Samples, typename Function>
requires floating_samples_view<Samples>&& std::same_as<feature_type_t<Samples>, Data> std::vector<Data>
KMeans<Data>::fit(const Samples& samples, const Function& centroids_initializer) {
    return fit<Hamerly>(samples, centroids_initializer);
}

template <typename Data>
template <typename Samples>
requires floating_samples_view<Samples>&& std::same_as<feature_type_t<Samples>, Data> std::vector<Data>
KMeans<Data>::fit(const Samples& samples) {
    return fit<Hamerly>(samples);
}

template <typename Data>
template <floating_samples_view Samples>
std::vector<Data> KMeans<Data>::forward(const Samples& samples) const {
    if (centroids_.empty() || ffcl::n_samples(samples) == 0) {
        return {};
    }
#if FFCL_VALIDATE_INPUT == 1
    common::validate_finite_samples(samples);
#endif

    return kmeans::utils::samples_to_nearest_centroid_distances(samples, centroids_);
}

template <typename Data>
template <floating_samples_view Samples>
std::vector<std::size_t> KMeans<Data>::predict(const Samples& samples) const {
    // nothing was fitted (an empty input) or there is nothing to label
    if (centroids_.empty() || ffcl::n_samples(samples) == 0) {
        return {};
    }
#if FFCL_VALIDATE_INPUT == 1
    common::validate_finite_samples(samples);
#endif

    return kmeans::utils::samples_to_nearest_centroid_indices(samples, centroids_);
}

}  // namespace ffcl
