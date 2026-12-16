#pragma once

#include "ffcl/common/Constraints.hpp"
#include "ffcl/common/Views.hpp"
#include "ffcl/common/algorithms/NthNearest.hpp"
#include "ffcl/common/algorithms/RestartDriver.hpp"
#include "ffcl/common/math/Finite.hpp"
#include "ffcl/common/math/heuristics/Distances.hpp"
#include "ffcl/common/math/random/Distributions.hpp"
#include "ffcl/common/math/random/Engine.hpp"
#include "ffcl/common/math/random/Sampling.hpp"
#include "ffcl/common/math/statistics/Statistics.hpp"
#include "ffcl/datastruct/matrix/PairwiseDistanceMatrix.hpp"

#include "ffcl/kmedoids/FasterMSC.hpp"
#include "ffcl/kmedoids/FasterPAM.hpp"
#include "ffcl/kmedoids/PAMUtils.hpp"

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
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace ffcl {

template <typename Data, bool PrecomputePairwiseDistanceMatrix = true>
class KMedoids {
  public:
    static_assert(floating_feature_value<Data>,
                  "KMedoids: the samples must be floating point (a swap is accepted on a negative loss change and the "
                  "losses start at infinity).");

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

        Options& patience(std::size_t patience) {
            patience_ = patience;
            return *this;
        }

        Options& n_init(std::size_t n_init) {
            n_init_ = n_init;
            return *this;
        }

        // Seeds the engine the random medoids are drawn from: a fit with a seed draws the same medoids as every other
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
            n_init_         = options.n_init_;
            seed_           = options.seed_;
            return *this;
        }

        std::size_t                  max_iter_       = 100;
        bool                         early_stopping_ = true;
        std::size_t                  patience_       = 0;
        std::size_t                  n_init_         = 1;
        std::optional<std::uint64_t> seed_           = std::nullopt;
    };

    KMedoids(std::size_t n_medoids);

    KMedoids(std::size_t n_medoids, const Options& options);

    KMedoids(std::size_t n_medoids, const std::vector<std::size_t>& medoids_indices);

    KMedoids(std::size_t n_medoids, const std::vector<std::size_t>& medoids_indices, const Options& options);

    KMedoids(const KMedoids&) = delete;

    KMedoids<Data, PrecomputePairwiseDistanceMatrix>& set_options(const Options& options);

    // Fits the medoids on `samples` (a `floating_samples_view` whose feature type is `Data`) with
    // `KMedoidsAlgorithm` (`FasterPAM` or `FasterMSC`). The pairwise distance matrix is precomputed when
    // `PrecomputePairwiseDistanceMatrix` is set. Every fit starts from the constructor's medoids, or from `n_init`
    // random draws when none were given, never from the previous fit's medoids.
    template <template <typename> class KMedoidsAlgorithm, typename Samples>
    requires floating_samples_view<Samples>&& std::same_as<feature_type_t<Samples>, Data> std::vector<std::size_t> fit(
        const Samples& samples);

    // The same with `FasterPAM`.
    template <typename Samples>
    requires floating_samples_view<Samples>&& std::same_as<feature_type_t<Samples>, Data> std::vector<std::size_t> fit(
        const Samples& samples);

    // Fits the medoids on a precomputed pairwise distance matrix, which must outlive the call.
    template <template <typename> class KMedoidsAlgorithm, typename Samples>
    requires std::same_as<feature_type_t<Samples>, Data> std::vector<std::size_t> fit(
        const datastruct::PairwiseDistanceMatrix<Samples>& pairwise_distance_matrix);

    template <typename Samples>
    requires std::same_as<feature_type_t<Samples>, Data> std::vector<std::size_t> fit(
        const datastruct::PairwiseDistanceMatrix<Samples>& pairwise_distance_matrix);

    // The distance from every sample to its nearest medoid.
    //
    // After a fit on samples the medoids are the coordinates of the fitted medoid samples, which `fit` keeps, so
    // `samples` may be any data with the fitted feature count. Without them (no fit yet, or a fit on a distance
    // matrix) the medoids are positions in `samples`, which must then hold every one of them. Throws
    // `std::invalid_argument` when the feature count or the sample count does not match.
    //
    // A distance matrix holds the distances between its own samples only, so the matrix forms read the medoids as
    // its rows, and throw `std::invalid_argument` when it does not hold every one of them.
    template <floating_samples_view Samples>
    std::vector<Data> forward(const Samples& samples) const;

    template <typename Samples>
    std::vector<Data> forward(const datastruct::PairwiseDistanceMatrix<Samples>& pairwise_distance_matrix) const;

    // The position of every sample's nearest medoid in the medoids vector, with the medoids taken as `forward`
    // takes them.
    template <floating_samples_view Samples>
    std::vector<std::size_t> predict(const Samples& samples) const;

    template <typename Samples>
    std::vector<std::size_t> predict(const datastruct::PairwiseDistanceMatrix<Samples>& pairwise_distance_matrix) const;

  private:
    // Rejects a zero medoid count, zero restarts, more medoids than samples and an invalid initial start.
    void validate_start(std::size_t n_samples) const;

    // the initial medoids of every restart, drawn from an engine seeded with `Options::seed`
    auto make_medoids_candidates(std::size_t n_samples) const -> std::vector<std::vector<std::size_t>>;

    // runs the restarts and keeps the medoids of the lowest loss
    template <typename AlgorithmType, typename MakeAlgorithm>
    auto run(const std::vector<std::vector<std::size_t>>& medoids_candidates, const MakeAlgorithm& make_algorithm)
        -> std::vector<std::size_t>;

    // Rejects a distance matrix that does not hold every medoid as one of its rows.
    void validate_medoid_rows(std::size_t n_rows) const;

    // Copies the features of the fitted medoids out of the fitted samples.
    template <floating_samples_view Samples>
    void keep_medoid_features(const Samples& samples);

    // The nearest medoid of every sample of `samples`, against the kept medoid features when there are some,
    // otherwise against the samples at the medoid positions.
    template <floating_samples_view Samples>
    auto nearest_medoids(const Samples& samples) const -> std::vector<common::algorithms::NearestReference<Data>>;

    // number of medoids that a KMedoids instance should handle (could vary)
    std::size_t n_medoids_;
    // The medoids given to the constructor, the start of every fit; empty for random starts.
    std::vector<std::size_t> initial_medoids_;
    // the sample index of every medoid: the fitted medoids, or the constructor's before a first fit
    std::vector<std::size_t> medoids_;
    // The features of every medoid, row after row, kept by a fit on samples so that `predict` and `forward` do not
    // depend on the fitted samples staying alive or on new data holding them. Empty after a fit on a matrix.
    std::vector<Data> medoid_features_;
    std::size_t       n_medoid_features_ = 0;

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
  , initial_medoids_{medoids_indices}
  , medoids_{medoids_indices} {}

template <typename Data, bool PrecomputePairwiseDistanceMatrix>
KMedoids<Data, PrecomputePairwiseDistanceMatrix>::KMedoids(std::size_t                     n_medoids,
                                                           const std::vector<std::size_t>& medoids_indices,
                                                           const Options&                  options)
  : n_medoids_{n_medoids}
  , initial_medoids_{medoids_indices}
  , medoids_{medoids_indices}
  , options_{options} {}

template <typename Data, bool PrecomputePairwiseDistanceMatrix>
KMedoids<Data, PrecomputePairwiseDistanceMatrix>& KMedoids<Data, PrecomputePairwiseDistanceMatrix>::set_options(
    const Options& options) {
    options_ = options;
    return *this;
}

template <typename Data, bool PrecomputePairwiseDistanceMatrix>
void KMedoids<Data, PrecomputePairwiseDistanceMatrix>::validate_start(const std::size_t n_samples) const {
    if (n_medoids_ == 0) {
        throw std::invalid_argument("FFCL: KMedoids needs at least one medoid.");
    }
    if (options_.n_init_ == 0) {
        throw std::invalid_argument("FFCL: KMedoids needs at least one restart (n_init > 0).");
    }
    // An empty input is handled before this check: `fit` returns an empty result rather than throwing, the same
    // way KMeans and the tree algorithms do.
    if (n_samples != 0 && n_medoids_ > n_samples) {
        throw std::invalid_argument("FFCL: KMedoids needs n_medoids <= n_samples (" + std::to_string(n_medoids_) +
                                    " medoids requested for " + std::to_string(n_samples) + " samples).");
    }
    if (initial_medoids_.empty()) {
        return;
    }
    if (initial_medoids_.size() != n_medoids_) {
        throw std::invalid_argument("FFCL: the initial medoids must hold exactly n_medoids indices (" +
                                    std::to_string(initial_medoids_.size()) + " given for " +
                                    std::to_string(n_medoids_) + " medoids).");
    }
    auto sorted_medoids = initial_medoids_;
    std::ranges::sort(sorted_medoids);
    for (std::size_t position = 0; position < sorted_medoids.size(); ++position) {
        if (sorted_medoids[position] >= n_samples) {
            throw std::invalid_argument("FFCL: an initial medoid index is out of range (" +
                                        std::to_string(sorted_medoids[position]) + " >= " + std::to_string(n_samples) +
                                        ").");
        }
        if (position != 0 && sorted_medoids[position] == sorted_medoids[position - 1]) {
            throw std::invalid_argument("FFCL: the initial medoid indices must be distinct.");
        }
    }
}

template <typename Data, bool PrecomputePairwiseDistanceMatrix>
auto KMedoids<Data, PrecomputePairwiseDistanceMatrix>::make_medoids_candidates(std::size_t n_samples) const
    -> std::vector<std::vector<std::size_t>> {
    // the constructor's medoids once, or one random draw per restart; never the previous fit's medoids, which
    // would make a refit a single restart from indices of other data
    if (!initial_medoids_.empty()) {
        return {initial_medoids_};
    }
    auto medoids_candidates = std::vector<std::vector<std::size_t>>();

    if (n_samples == 0) {
        return medoids_candidates;
    }
    // one engine for every start of the fit, so the starts of a seeded fit are the same in every fit
    auto engine = common::math::random::make_engine(options_.seed_);

    for (std::size_t init_index = 0; init_index < options_.n_init_; ++init_index) {
        medoids_candidates.emplace_back(
            common::math::random::make_n_elements_from_interval<std::size_t>(n_medoids_, {0, n_samples}, engine));
    }
    return medoids_candidates;
}

template <typename Data, bool PrecomputePairwiseDistanceMatrix>
template <typename AlgorithmType, typename MakeAlgorithm>
auto KMedoids<Data, PrecomputePairwiseDistanceMatrix>::run(
    const std::vector<std::vector<std::size_t>>& medoids_candidates,
    const MakeAlgorithm&                         make_algorithm) -> std::vector<std::size_t> {
    const auto restart_options =
        common::algorithms::RestartOptions{options_.max_iter_, options_.early_stopping_, options_.patience_};

    const auto [best_index, states] = common::algorithms::run_restarts<AlgorithmType, std::vector<std::size_t>>(
        medoids_candidates.size(),
        restart_options,
        [&](const std::size_t index) { return make_algorithm(medoids_candidates[index]); },
        [](const AlgorithmType& algorithm) { return algorithm.medoids(); },
        [](AlgorithmType& algorithm) { return algorithm.step(); },
        [](AlgorithmType& algorithm) { return algorithm.total_deviation(); },
        [](const std::vector<std::size_t>& left, const std::vector<std::size_t>& right) { return left == right; });

    medoids_ = states[best_index];

    return medoids_;
}

template <typename Data, bool PrecomputePairwiseDistanceMatrix>
template <template <typename> class KMedoidsAlgorithm, typename Samples>
requires floating_samples_view<Samples>&& std::same_as<feature_type_t<Samples>, Data> std::vector<std::size_t>
KMedoids<Data, PrecomputePairwiseDistanceMatrix>::fit(const Samples& samples) {
    using AlgorithmType = KMedoidsAlgorithm<Samples>;

    // An empty input has no medoid to pick. Returning an empty result keeps `fit` total, which is what every
    // other entry point does.
    if (ffcl::n_samples(samples) == 0) {
        medoids_.clear();
        medoid_features_.clear();
        return medoids_;
    }
    // Without a feature every distance is zero, so every choice of medoids is optimal and none means anything.
    if (ffcl::n_features(samples) == 0) {
        throw std::invalid_argument("FFCL: KMedoids needs at least one feature.");
    }
    validate_start(ffcl::n_samples(samples));
#if FFCL_VALIDATE_INPUT == 1
    common::validate_finite_samples(samples);
#endif

    const auto medoids_candidates = make_medoids_candidates(ffcl::n_samples(samples));

    if constexpr (PrecomputePairwiseDistanceMatrix) {
        const auto pairwise_distance_matrix = datastruct::PairwiseDistanceMatrix<Samples>(samples);

        run<AlgorithmType>(medoids_candidates, [&](const std::vector<std::size_t>& medoids) {
            return std::make_unique<AlgorithmType>(pairwise_distance_matrix, medoids);
        });
    } else {
        run<AlgorithmType>(medoids_candidates, [&](const std::vector<std::size_t>& medoids) {
            return std::make_unique<AlgorithmType>(samples, medoids);
        });
    }
    keep_medoid_features(samples);

    return medoids_;
}

template <typename Data, bool PrecomputePairwiseDistanceMatrix>
template <typename Samples>
requires floating_samples_view<Samples>&& std::same_as<feature_type_t<Samples>, Data> std::vector<std::size_t>
KMedoids<Data, PrecomputePairwiseDistanceMatrix>::fit(const Samples& samples) {
    return fit<FasterPAM>(samples);
}

template <typename Data, bool PrecomputePairwiseDistanceMatrix>
template <template <typename> class KMedoidsAlgorithm, typename Samples>
requires std::same_as<feature_type_t<Samples>, Data> std::vector<std::size_t>
KMedoids<Data, PrecomputePairwiseDistanceMatrix>::fit(
    const datastruct::PairwiseDistanceMatrix<Samples>& pairwise_distance_matrix) {
    using AlgorithmType = KMedoidsAlgorithm<Samples>;

    if (pairwise_distance_matrix.n_rows() == 0) {
        medoids_.clear();
        medoid_features_.clear();
        return medoids_;
    }
    validate_start(pairwise_distance_matrix.n_rows());
    run<AlgorithmType>(make_medoids_candidates(pairwise_distance_matrix.n_rows()),
                       [&](const std::vector<std::size_t>& medoids) {
                           return std::make_unique<AlgorithmType>(pairwise_distance_matrix, medoids);
                       });
    // a matrix holds no features, so the medoids stay positions in the fitted samples
    medoid_features_.clear();

    return medoids_;
}

template <typename Data, bool PrecomputePairwiseDistanceMatrix>
template <typename Samples>
requires std::same_as<feature_type_t<Samples>, Data> std::vector<std::size_t>
KMedoids<Data, PrecomputePairwiseDistanceMatrix>::fit(
    const datastruct::PairwiseDistanceMatrix<Samples>& pairwise_distance_matrix) {
    return fit<FasterPAM>(pairwise_distance_matrix);
}

template <typename Data, bool PrecomputePairwiseDistanceMatrix>
template <floating_samples_view Samples>
void KMedoids<Data, PrecomputePairwiseDistanceMatrix>::keep_medoid_features(const Samples& samples) {
    n_medoid_features_ = ffcl::n_features(samples);

    medoid_features_.clear();
    medoid_features_.reserve(medoids_.size() * n_medoid_features_);
    for (const auto medoid_index : medoids_) {
        const auto medoid_features = row(samples, medoid_index);
        medoid_features_.insert(medoid_features_.end(), medoid_features.begin(), medoid_features.end());
    }
}

template <typename Data, bool PrecomputePairwiseDistanceMatrix>
void KMedoids<Data, PrecomputePairwiseDistanceMatrix>::validate_medoid_rows(const std::size_t n_rows) const {
    for (const auto medoid_index : medoids_) {
        if (medoid_index >= n_rows) {
            throw std::invalid_argument("FFCL: KMedoids medoid index " + std::to_string(medoid_index) +
                                        " is out of range for a distance matrix of " + std::to_string(n_rows) +
                                        " rows. A matrix only holds the distances between its own samples.");
        }
    }
}

template <typename Data, bool PrecomputePairwiseDistanceMatrix>
template <floating_samples_view Samples>
auto KMedoids<Data, PrecomputePairwiseDistanceMatrix>::nearest_medoids(const Samples& samples) const
    -> std::vector<common::algorithms::NearestReference<Data>> {
    const std::size_t n_samples  = ffcl::n_samples(samples);
    const std::size_t n_features = ffcl::n_features(samples);

    if (medoid_features_.empty()) {
        // No kept features: the medoids are positions in `samples`, as they are in the samples the matrix was built
        // from.
        for (const auto medoid_index : medoids_) {
            if (medoid_index >= n_samples) {
                throw std::invalid_argument("FFCL: KMedoids medoid index " + std::to_string(medoid_index) +
                                            " is out of range for " + std::to_string(n_samples) +
                                            " samples. Without a fit on samples the medoids are positions in the "
                                            "samples passed to predict and forward.");
            }
        }
        return pam::utils::samples_to_nth_nearest_medoids<1>(samples, medoids_);
    }
    if (n_features != n_medoid_features_) {
        throw std::invalid_argument("FFCL: KMedoids was fitted on " + std::to_string(n_medoid_features_) +
                                    " features, the samples have " + std::to_string(n_features) + ".");
    }
    // The medoid rows carry the samples' static feature extent, so the distance is the same kernel, and the same
    // value, as the one the fit measured between the fitted samples.
    const auto medoid_row = [&](std::size_t medoid_position) {
        return row_span_t<Samples>(medoid_features_.data() + medoid_position * n_features, n_features);
    };
    return pam::utils::detail::rank_medoids<1>(
        n_samples,
        medoids_.size(),
        [&](std::size_t sample_index, std::size_t position) {
            return common::math::heuristics::auto_distance(medoid_row(position), row(samples, sample_index));
        });
}

template <typename Data, bool PrecomputePairwiseDistanceMatrix>
template <floating_samples_view Samples>
std::vector<Data> KMedoids<Data, PrecomputePairwiseDistanceMatrix>::forward(const Samples& samples) const {
    if (medoids_.empty() || ffcl::n_samples(samples) == 0) {
        return {};
    }
#if FFCL_VALIDATE_INPUT == 1
    common::validate_finite_samples(samples);
#endif
    const auto nearest = nearest_medoids(samples);

    auto distances = std::vector<Data>(nearest.size());
    std::ranges::transform(nearest, distances.begin(), [](const auto& reference) { return reference.distance; });
    return distances;
}

template <typename Data, bool PrecomputePairwiseDistanceMatrix>
template <typename Samples>
std::vector<Data> KMedoids<Data, PrecomputePairwiseDistanceMatrix>::forward(
    const datastruct::PairwiseDistanceMatrix<Samples>& pairwise_distance_matrix) const {
    if (medoids_.empty() || pairwise_distance_matrix.n_rows() == 0) {
        return {};
    }
    validate_medoid_rows(pairwise_distance_matrix.n_rows());

    return pam::utils::samples_to_nearest_medoid_distances(pairwise_distance_matrix, medoids_);
}

template <typename Data, bool PrecomputePairwiseDistanceMatrix>
template <floating_samples_view Samples>
std::vector<std::size_t> KMedoids<Data, PrecomputePairwiseDistanceMatrix>::predict(const Samples& samples) const {
    if (medoids_.empty() || ffcl::n_samples(samples) == 0) {
        return {};
    }
#if FFCL_VALIDATE_INPUT == 1
    common::validate_finite_samples(samples);
#endif
    const auto nearest = nearest_medoids(samples);

    auto indices = std::vector<std::size_t>(nearest.size());
    std::ranges::transform(nearest, indices.begin(), [](const auto& reference) { return reference.index; });
    return indices;
}

template <typename Data, bool PrecomputePairwiseDistanceMatrix>
template <typename Samples>
std::vector<std::size_t> KMedoids<Data, PrecomputePairwiseDistanceMatrix>::predict(
    const datastruct::PairwiseDistanceMatrix<Samples>& pairwise_distance_matrix) const {
    if (medoids_.empty() || pairwise_distance_matrix.n_rows() == 0) {
        return {};
    }
    validate_medoid_rows(pairwise_distance_matrix.n_rows());

    return pam::utils::samples_to_nearest_medoid_indices(pairwise_distance_matrix, medoids_);
}

}  // namespace ffcl
