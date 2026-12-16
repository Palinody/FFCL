#pragma once

#include "ffcl/common/Constraints.hpp"
#include "ffcl/common/Views.hpp"
#include "ffcl/common/algorithms/RestartDriver.hpp"
#include "ffcl/common/math/Comparison.hpp"
#include "ffcl/common/math/Finite.hpp"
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
#include <concepts>
#include <cstdint>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <ranges>
#include <stdexcept>
#include <string>
#include <utility>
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

        // Seeds the engine the random starts are drawn from: a fit with a seed draws the same starts as every other
        // fit with that seed (with the same standard library, see `common/math/random/Engine.hpp`). Without one,
        // every fit draws from a fresh `std::random_device` seed.
        Options& seed(std::uint64_t seed) {
            seed_ = seed;
            return *this;
        }

        Options& operator=(const Options& options) {
            max_iter_       = options.max_iter_;
            early_stopping_ = options.early_stopping_;
            patience_       = options.patience_;
            tolerance_      = options.tolerance_;
            n_init_         = options.n_init_;
            seed_           = options.seed_;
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

    // Fits the centroids on `samples` (a `floating_samples_view` whose feature type is `Data`) with
    // `KMeansAlgorithm` (`Lloyd` or `Hamerly`). `centroids_initializer(samples, n_centroids)` draws the initial
    // centroids of every restart when none were given (`kmeansplusplus::make_centroids` by default,
    // `common::math::random::init_uniform` or `init_spatial_uniform` otherwise).
    //
    // With `n_init > 1` the restarts are ranked by inertia, the sum of the squared distances from every sample to
    // its centroid. That is the objective the iteration minimises and the one the rest of the field reports.
    //
    // `KMeansAlgorithm` (`Lloyd` or `Hamerly`). `centroids_initializer` draws the initial centroids of every restart
    // when none were given to the constructor (`kmeansplusplus::make_centroids` by default,
    // `common::math::random::init_uniform` or `init_spatial_uniform` otherwise). It is called as
    // `centroids_initializer(samples, n_centroids, engine)` with the fit's engine, the one `Options::seed` seeds,
    // when it takes one, and as `centroids_initializer(samples, n_centroids)` otherwise; the seed then does not
    // reach its draws. Every fit starts afresh, never from the previous fit's centroids. Throws
    // `std::invalid_argument` when the initializer does not return `n_centroids * n_features` values or, with
    // `FFCL_VALIDATE_INPUT`, returns a NaN or infinite one.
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

    // The distance from every sample to its nearest centroid. Throws `std::invalid_argument` when the centroids are
    // not `n_centroids` rows of the samples' feature count.
    template <floating_samples_view Samples>
    std::vector<Data> forward(const Samples& samples) const;

    // The index of every sample's nearest centroid. Throws like `forward`.
    template <floating_samples_view Samples>
    std::vector<std::size_t> predict(const Samples& samples) const;

  private:
    // Rejects samples whose feature count is not the one of the centroids.
    template <floating_samples_view Samples>
    void validate_n_features(const Samples& samples) const;

    // Rejects a start (the constructor's centroids, or an initializer's, as `origin` names it) with a NaN or infinite
    // coordinate: every distance to such a centroid is NaN, so the assignment would be arbitrary.
    static void validate_finite_centroids(const std::vector<Data>& centroids, const std::string& origin);

    void prune_unassigned_centroids();  // NOT IMPLEMENTED

    // number of centroids that a KMeans instance should handle (could vary)
    std::size_t n_centroids_;
    // The centroids given to the constructor, the start of every fit; empty when the initializer draws the starts.
    std::vector<Data> initial_centroids_;
    // n_centroids_ x n_features_ vectorized matrix: the fitted centroids, or the constructor's before a first fit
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
    // A centroid is a point in feature space; without a feature there is no space and no row to divide the
    // centroids buffer into.
    if (n_features == 0) {
        throw std::invalid_argument("FFCL: KMeans needs at least one feature.");
    }
    if (!initial_centroids_.empty() && initial_centroids_.size() != n_centroids_ * n_features) {
        throw std::invalid_argument("FFCL: the initial centroids must hold n_centroids * n_features values (" +
                                    std::to_string(initial_centroids_.size()) + " given for " +
                                    std::to_string(n_centroids_) + " centroids of " + std::to_string(n_features) +
                                    " features).");
    }
#if FFCL_VALIDATE_INPUT == 1
    validate_finite_centroids(initial_centroids_, "the initial centroids");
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

    // the initial centroids of every restart (`options_.n_init_` of them), or the constructor's once; never the
    // previous fit's centroids, which would make a refit a single restart from a start shaped for other data
    auto centroids_candidates = std::vector<std::vector<Data>>();

    if (initial_centroids_.empty()) {
        // one engine for every start of the fit, so the starts of a seeded fit are the same in every fit
        auto engine = common::math::random::make_engine(options_.seed_);

        const auto draw_centroids = [&] {
            if constexpr (std::invocable<const Function&,
                                         const Samples&,
                                         std::size_t,
                                         common::math::random::EngineType&>) {
                return centroids_initializer(samples, n_centroids_, engine);
            } else {
                return centroids_initializer(samples, n_centroids_);
            }
        };
        for (std::size_t init_index = 0; init_index < options_.n_init_; ++init_index) {
            auto centroids = std::vector<Data>(draw_centroids());
            // An initializer that cannot draw n_centroids centroids (e.g. distinct samples, fewer than n_centroids)
            // would leave a centroids buffer that is not n_centroids rows of the samples' features.
            if (centroids.size() != n_centroids_ * n_features) {
                throw std::invalid_argument(
                    "FFCL: the centroids initializer must return n_centroids * n_features values (" +
                    std::to_string(centroids.size()) + " returned for " + std::to_string(n_centroids_) +
                    " centroids of " + std::to_string(n_features) + " features).");
            }
#if FFCL_VALIDATE_INPUT == 1
            // the same contract as the constructor's start: a NaN coordinate would go into the restart unchecked
            validate_finite_centroids(centroids, "the centroids initializer's output");
#endif
            centroids_candidates.emplace_back(std::move(centroids));
        }
    } else {
        centroids_candidates.emplace_back(initial_centroids_);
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
        [](AlgorithmType& algorithm) { return algorithm.inertia(); },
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
    return fit<KMeansAlgorithm>(
        samples,
        [](const Samples& view, std::size_t n_centroids, common::math::random::EngineType& engine) {
            return kmeansplusplus::make_centroids(view, n_centroids, engine);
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
void KMeans<Data>::validate_n_features(const Samples& samples) const {
    const std::size_t n_features = ffcl::n_features(samples);

    // The centroids are read as rows of the samples' feature count, so another count reads them out of shape and
    // past their end.
    if (centroids_.size() != n_centroids_ * n_features) {
        throw std::invalid_argument("FFCL: the KMeans centroids are not rows of the samples' " +
                                    std::to_string(n_features) + " features (" + std::to_string(centroids_.size()) +
                                    " values for " + std::to_string(n_centroids_) + " centroids).");
    }
}

template <typename Data>
void KMeans<Data>::validate_finite_centroids(const std::vector<Data>& centroids, const std::string& origin) {
    if (!std::ranges::all_of(centroids, [](const Data& value) { return common::is_finite_value(value); })) {
        throw std::invalid_argument("FFCL: a KMeans centroid coordinate of " + origin + " is NaN or infinite.");
    }
}

template <typename Data>
template <floating_samples_view Samples>
std::vector<Data> KMeans<Data>::forward(const Samples& samples) const {
    if (centroids_.empty() || ffcl::n_samples(samples) == 0) {
        return {};
    }
    validate_n_features(samples);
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
    validate_n_features(samples);
#if FFCL_VALIDATE_INPUT == 1
    common::validate_finite_samples(samples);
#endif

    return kmeans::utils::samples_to_nearest_centroid_indices(samples, centroids_);
}

}  // namespace ffcl
