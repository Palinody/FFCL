#pragma once

#include "ffcl/common/Constraints.hpp"
#include "ffcl/common/Parallel.hpp"
#include "ffcl/common/Views.hpp"
#include "ffcl/common/math/heuristics/Distances.hpp"
#include "ffcl/common/math/statistics/Statistics.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <ranges>
#include <utility>
#include <vector>

#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
#include <omp.h>
#endif

namespace ffcl::kmeans::utils {

// Below this many samples the thread team costs more than the loop it splits.
inline constexpr std::size_t kMinParallelSamples = 1024;

// The centroids are owned as one flat `std::vector`, `n_features` values per centroid, and read through a
// samples view with the same static feature extent as the samples they are compared with. A row of either view
// is then a `std::span<const T, NFeatures>`, so a compile-time feature count picks the unrolled distance kernel.
template <std::size_t NFeatures, typename DataType>
auto centroids_view(const std::vector<DataType>& centroids, std::size_t n_features) {
    if constexpr (NFeatures == dynamic_extent) {
        return make_samples_view(centroids, n_features);
    } else {
        return make_samples_view<NFeatures>(centroids);
    }
}

// The centroids view that matches the samples view `Samples`.
template <floating_samples_view Samples>
auto centroids_view_for(const Samples& samples, const std::vector<feature_type_t<Samples>>& centroids) {
    return centroids_view<static_n_features_v<Samples>>(centroids, n_features(samples));
}

// The nearest-centroid search compares squared distances so that no square root is taken per candidate.
template <typename Sample, typename Centroid>
auto comparison_distance(const Sample& sample, const Centroid& centroid) {
    return ffcl::common::math::heuristics::squared_euclidean_distance(sample, centroid);
}

// The value a sample contributes to the loss, from the value its nearest-centroid search compared.
template <typename ValueType>
auto loss_from_comparison(const ValueType& comparison_value) -> ValueType {
    return std::sqrt(comparison_value);
}

// Index of the nearest centroid of one sample and the distance to it, which is also the sample's contribution
// to the loss. `second_nearest_distance`, when given, receives the distance to the second nearest centroid (the
// largest value when there is no second centroid).
template <typename Sample, floating_samples_view Centroids>
auto nearest_centroid(const Sample&              sample,
                      const Centroids&           centroids,
                      feature_type_t<Centroids>* second_nearest_distance = nullptr)
    -> std::pair<std::size_t, feature_type_t<Centroids>> {
    using ValueType = feature_type_t<Centroids>;

    auto        min_comparison        = std::numeric_limits<ValueType>::max();
    auto        second_min_comparison = std::numeric_limits<ValueType>::max();
    std::size_t min_index             = 0;

    for (std::size_t centroid_index = 0; centroid_index < n_samples(centroids); ++centroid_index) {
        const auto candidate = comparison_distance(sample, row(centroids, centroid_index));

        if (candidate < min_comparison) {
            second_min_comparison = min_comparison;
            min_comparison        = candidate;
            min_index             = centroid_index;

        } else if (candidate < second_min_comparison) {
            second_min_comparison = candidate;
        }
    }
    if (second_nearest_distance) {
        *second_nearest_distance = second_min_comparison < std::numeric_limits<ValueType>::max()
                                       ? loss_from_comparison(second_min_comparison)
                                       : std::numeric_limits<ValueType>::max();
    }
    return {min_index, loss_from_comparison(min_comparison)};
}

// The k-means objective of one assignment: the sum of the Euclidean distances from every sample to the centroid
// it is assigned to (the total deviation). The assignment buffers hold this value already, but it is accumulated
// from bounds in the Hamerly variant, so both objectives are recomputed here from the stored assignment: one
// distance per sample, once per restart.
template <floating_samples_view Samples>
auto total_deviation(const Samples&                              samples,
                     const std::vector<feature_type_t<Samples>>& centroids,
                     const std::vector<std::size_t>&             assignments) -> feature_type_t<Samples> {
    const auto centroids_rows = centroids_view_for(samples, centroids);

    auto deviation = feature_type_t<Samples>{};
    for (std::size_t sample_index = 0; sample_index < assignments.size(); ++sample_index) {
        deviation += ffcl::common::math::heuristics::auto_distance(row(samples, sample_index),
                                                                   row(centroids_rows, assignments[sample_index]));
    }
    return deviation;
}

// The same for the sum of the squared distances, which is the k-means objective the rest of the field (and
// scikit-learn's `inertia_`) ranks restarts by. It is not the square of `total_deviation`: the squared distances
// are summed, not the distances. The value the assignment pass compared is already squared, so this recomputes
// it rather than squaring an unsquared distance back.
template <floating_samples_view Samples>
auto inertia(const Samples&                              samples,
             const std::vector<feature_type_t<Samples>>& centroids,
             const std::vector<std::size_t>&             assignments) -> feature_type_t<Samples> {
    const auto centroids_rows = centroids_view_for(samples, centroids);

    auto squared_sum = feature_type_t<Samples>{};
    for (std::size_t sample_index = 0; sample_index < assignments.size(); ++sample_index) {
        squared_sum += comparison_distance(row(samples, sample_index), row(centroids_rows, assignments[sample_index]));
    }
    return squared_sum;
}

// Move every centroid to the mean of the samples assigned to it. An empty cluster keeps its centroid
// where it was: its position sum is the empty sum, and moving it to the origin would be a jump the
// assignment never asked for.
template <typename DataType>
void update_centroids_from_sums(const std::vector<std::size_t>& cluster_sizes,
                                const std::vector<DataType>&    cluster_position_sums,
                                std::size_t                     n_features,
                                std::vector<DataType>&          centroids) {
    const std::size_t n_centroids = cluster_sizes.size();

    for (std::size_t centroid_index = 0; centroid_index < n_centroids; ++centroid_index) {
        if (cluster_sizes[centroid_index] == 0) {
            continue;
        }
        const auto feature_index_start = centroid_index * n_features;
        const auto feature_index_end   = feature_index_start + n_features;

        std::transform(cluster_position_sums.begin() + static_cast<std::ptrdiff_t>(feature_index_start),
                       cluster_position_sums.begin() + static_cast<std::ptrdiff_t>(feature_index_end),
                       centroids.begin() + static_cast<std::ptrdiff_t>(feature_index_start),
                       [cluster_size = cluster_sizes[centroid_index]](const auto& sum) {
                           return sum / static_cast<DataType>(cluster_size);
                       });
    }
}

// Per-cluster accumulators cut into a fixed number of sample chunks.
//
// The chunk count depends on the problem size only, never on the number of threads, and the chunks are
// merged in index order. The sums are therefore added in the same order whatever the thread count is,
// so the centroids and the loss are bit-identical for one thread and for many. That matters beyond
// reproducibility: with a completion-order reduction the floating point sums change between iterations
// and a run that waits for exact convergence never converges.
//
// Sizes are signed so the same container serves the assignment pass (additions) and Hamerly's bound
// update (a sample moving from one cluster to another is a removal plus an addition).
template <typename DataType>
class ChunkedClusterSums {
  public:
    ChunkedClusterSums(std::size_t n_samples, std::size_t n_centroids, std::size_t n_features)
      : n_samples_{n_samples}
      , n_centroids_{n_centroids}
      , n_features_{n_features}
      , n_chunks_{choose_n_chunks(n_samples, n_centroids, n_features)}
      , sizes_(n_chunks_ * n_centroids_, 0)
      , position_sums_(n_chunks_ * n_centroids_ * n_features_, DataType{})
      , losses_(n_chunks_, DataType{})
      , merged_sizes_(n_centroids_, 0)
      , merged_position_sums_(n_centroids_ * n_features_, DataType{})
      , merged_loss_{} {}

    // Enough chunks to keep every thread busy and few enough that the per-chunk arrays stay small.
    static constexpr std::size_t kMaxChunks             = 64;
    static constexpr std::size_t kMaxAccumulatorEntries = 1 << 16;

    auto n_chunks() const -> std::size_t {
        return n_chunks_;
    }

    auto chunk_begin(std::size_t chunk) const -> std::size_t {
        return chunk * n_samples_ / n_chunks_;
    }

    auto chunk_end(std::size_t chunk) const -> std::size_t {
        return (chunk + 1) * n_samples_ / n_chunks_;
    }

    void reset() {
        std::fill(sizes_.begin(), sizes_.end(), std::ptrdiff_t{0});
        std::fill(position_sums_.begin(), position_sums_.end(), DataType{});
        std::fill(losses_.begin(), losses_.end(), DataType{});
    }

    // `sample` is one sample's features (a row of the samples view).
    template <typename Sample>
    void add_sample(std::size_t chunk, std::size_t centroid, const Sample& sample) {
        ++sizes_[chunk * n_centroids_ + centroid];

        auto* position_sum = position_sums_.data() + (chunk * n_centroids_ + centroid) * n_features_;

        for (std::size_t feature_index = 0; feature_index < n_features_; ++feature_index) {
            position_sum[feature_index] += static_cast<DataType>(sample[feature_index]);
        }
    }

    template <typename Sample>
    void remove_sample(std::size_t chunk, std::size_t centroid, const Sample& sample) {
        --sizes_[chunk * n_centroids_ + centroid];

        auto* position_sum = position_sums_.data() + (chunk * n_centroids_ + centroid) * n_features_;

        for (std::size_t feature_index = 0; feature_index < n_features_; ++feature_index) {
            position_sum[feature_index] -= static_cast<DataType>(sample[feature_index]);
        }
    }

    void add_loss(std::size_t chunk, const DataType& delta) {
        losses_[chunk] += delta;
    }

    // Add the chunks together, in chunk order.
    void merge() {
        std::fill(merged_sizes_.begin(), merged_sizes_.end(), std::ptrdiff_t{0});
        std::fill(merged_position_sums_.begin(), merged_position_sums_.end(), DataType{});
        merged_loss_ = DataType{};

        for (std::size_t chunk = 0; chunk < n_chunks_; ++chunk) {
            merged_loss_ += losses_[chunk];

            for (std::size_t centroid_index = 0; centroid_index < n_centroids_; ++centroid_index) {
                merged_sizes_[centroid_index] += sizes_[chunk * n_centroids_ + centroid_index];

                const auto* chunk_sum  = position_sums_.data() + (chunk * n_centroids_ + centroid_index) * n_features_;
                auto*       merged_sum = merged_position_sums_.data() + centroid_index * n_features_;

                for (std::size_t feature_index = 0; feature_index < n_features_; ++feature_index) {
                    merged_sum[feature_index] += chunk_sum[feature_index];
                }
            }
        }
    }

    auto sizes() const -> const std::vector<std::ptrdiff_t>& {
        return merged_sizes_;
    }

    auto position_sums() const -> const std::vector<DataType>& {
        return merged_position_sums_;
    }

    auto loss() const -> const DataType& {
        return merged_loss_;
    }

  private:
    static auto choose_n_chunks(std::size_t n_samples, std::size_t n_centroids, std::size_t n_features) -> std::size_t {
        const auto entries_per_chunk = std::max<std::size_t>(1, n_centroids * std::max<std::size_t>(1, n_features));
        const auto chunks_for_memory = std::max<std::size_t>(1, kMaxAccumulatorEntries / entries_per_chunk);

        return std::min({kMaxChunks, std::max<std::size_t>(1, n_samples), chunks_for_memory});
    }

    std::size_t                 n_samples_;
    std::size_t                 n_centroids_;
    std::size_t                 n_features_;
    std::size_t                 n_chunks_;
    std::vector<std::ptrdiff_t> sizes_;
    std::vector<DataType>       position_sums_;
    std::vector<DataType>       losses_;

    std::vector<std::ptrdiff_t> merged_sizes_;
    std::vector<DataType>       merged_position_sums_;
    DataType                    merged_loss_;
};

// One pass over the samples that assigns each of them to its nearest centroid and accumulates, per chunk, the
// cluster sizes, the cluster position sums and the loss. It replaces the three passes the assignment used to take
// (indices, then distances, then the cluster sums).
//
// Hamerly's first assignment also needs every sample's second nearest centroid distance. The pass already
// compares the sample with every centroid, so `second_nearest_centroid_distances`, when given, receives the second
// smallest value found on the way instead of a second pass over all the pairs.
template <floating_samples_view Samples>
void assign_samples(const Samples&                               samples,
                    const std::vector<feature_type_t<Samples>>&  centroids,
                    std::vector<std::size_t>&                    nearest_centroid_indices,
                    std::vector<feature_type_t<Samples>>&        nearest_centroid_distances,
                    ChunkedClusterSums<feature_type_t<Samples>>& cluster_sums,
                    std::vector<feature_type_t<Samples>>*        second_nearest_centroid_distances = nullptr) {
    const std::size_t n_samples_value = n_samples(samples);
    const auto        centroids_rows  = centroids_view_for(samples, centroids);

    nearest_centroid_indices.resize(n_samples_value);
    nearest_centroid_distances.resize(n_samples_value);

    if (second_nearest_centroid_distances) {
        second_nearest_centroid_distances->resize(n_samples_value);
    }
    cluster_sums.reset();

#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
#pragma omp parallel for schedule(static) if (n_samples_value >= kMinParallelSamples)
#endif
    for (std::size_t chunk = 0; chunk < cluster_sums.n_chunks(); ++chunk) {
        // hoisted: the chunk bounds are a division by the chunk count, and the inner loop would pay it per sample
        const auto chunk_begin = cluster_sums.chunk_begin(chunk);
        const auto chunk_end   = cluster_sums.chunk_end(chunk);

        for (std::size_t sample_index = chunk_begin; sample_index < chunk_end; ++sample_index) {
            const auto sample = row(samples, sample_index);

            const auto [centroid_index, distance] =
                second_nearest_centroid_distances
                    ? nearest_centroid(sample, centroids_rows, &(*second_nearest_centroid_distances)[sample_index])
                    : nearest_centroid(sample, centroids_rows);

            nearest_centroid_indices[sample_index]   = centroid_index;
            nearest_centroid_distances[sample_index] = distance;

            cluster_sums.add_sample(chunk, centroid_index, sample);
            cluster_sums.add_loss(chunk, distance);
        }
    }
    cluster_sums.merge();
}

template <floating_samples_view Samples>
std::vector<std::size_t> samples_to_nearest_centroid_indices(const Samples&                              samples,
                                                             const std::vector<feature_type_t<Samples>>& centroids) {
    const std::size_t n_samples_value = n_samples(samples);
    const auto        centroids_rows  = centroids_view_for(samples, centroids);

    auto nearest_centroid_indices = std::vector<std::size_t>(n_samples_value);

#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
#pragma omp parallel for schedule(static) if (n_samples_value >= kMinParallelSamples)
#endif
    for (std::size_t sample_index = 0; sample_index < n_samples_value; ++sample_index) {
        nearest_centroid_indices[sample_index] = nearest_centroid(row(samples, sample_index), centroids_rows).first;
    }
    return nearest_centroid_indices;
}

template <floating_samples_view Samples>
std::vector<feature_type_t<Samples>> samples_to_nearest_centroid_distances(
    const Samples&                              samples,
    const std::vector<feature_type_t<Samples>>& centroids) {
    const std::size_t n_samples_value = n_samples(samples);
    const auto        centroids_rows  = centroids_view_for(samples, centroids);

    auto nearest_centroid_distances = std::vector<feature_type_t<Samples>>(n_samples_value);

#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
#pragma omp parallel for schedule(static) if (n_samples_value >= kMinParallelSamples)
#endif
    for (std::size_t sample_index = 0; sample_index < n_samples_value; ++sample_index) {
        nearest_centroid_distances[sample_index] = nearest_centroid(row(samples, sample_index), centroids_rows).second;
    }
    return nearest_centroid_distances;
}

template <floating_samples_view Samples>
std::vector<feature_type_t<Samples>> samples_to_second_nearest_centroid_distances(
    const Samples&                              samples,
    const std::vector<feature_type_t<Samples>>& centroids) {
    using DataType = feature_type_t<Samples>;

    const std::size_t n_samples_value = n_samples(samples);
    const auto        centroids_rows  = centroids_view_for(samples, centroids);

    auto second_nearest_centroid_distances = std::vector<DataType>(n_samples_value);

    ffcl::common::parallel_for_indices(n_samples_value, kMinParallelSamples, [&](const std::size_t sample_index) {
        const auto sample = row(samples, sample_index);

        // The two smallest squared distances, then one square root. The root is monotone, so the root of the
        // second smallest squared distance is the second smallest distance, ties included; taking it per centroid
        // cost a root for every pair.
        auto smallest        = std::numeric_limits<DataType>::max();
        auto second_smallest = std::numeric_limits<DataType>::max();

        for (std::size_t centroid_index = 0; centroid_index < n_samples(centroids_rows); ++centroid_index) {
            const auto comparison = comparison_distance(sample, row(centroids_rows, centroid_index));

            if (comparison < smallest) {
                second_smallest = smallest;
                smallest        = comparison;

            } else if (comparison < second_smallest) {
                second_smallest = comparison;
            }
        }
        // with a single centroid there is no second one, and the largest value stands for it
        second_nearest_centroid_distances[sample_index] = second_smallest < std::numeric_limits<DataType>::max()
                                                              ? loss_from_comparison(second_smallest)
                                                              : std::numeric_limits<DataType>::max();
    });
    return second_nearest_centroid_distances;
}

// The number of samples assigned to every centroid.
template <std::ranges::forward_range Indices>
requires std::integral<std::ranges::range_value_t<Indices>> std::vector<std::size_t> compute_cluster_sizes(
    const Indices& samples_to_nearest_centroid_indices,
    std::size_t    n_centroids) {
    return ffcl::common::math::statistics::label_histogram(samples_to_nearest_centroid_indices, n_centroids);
}

// The sum of the features of the samples assigned to every centroid, `n_features` values per centroid.
template <floating_samples_view Samples, std::ranges::random_access_range Indices>
requires std::integral<std::ranges::range_value_t<Indices>> std::vector<feature_type_t<Samples>>
compute_cluster_positions_sum(const Samples& samples,
                              const Indices& samples_to_nearest_centroid_indices,
                              std::size_t    n_centroids) {
    const auto n_features_value = n_features(samples);

    auto cluster_positions_sum = std::vector<feature_type_t<Samples>>(n_centroids * n_features_value);

    for (std::size_t sample_index = 0; sample_index < n_samples(samples); ++sample_index) {
        const auto assigned_centroid_index =
            static_cast<std::size_t>(samples_to_nearest_centroid_indices[sample_index]);
        const auto  sample       = row(samples, sample_index);
        auto* const position_sum = cluster_positions_sum.data() + assigned_centroid_index * n_features_value;

        for (std::size_t feature_index = 0; feature_index < n_features_value; ++feature_index) {
            position_sum[feature_index] += sample[feature_index];
        }
    }
    return cluster_positions_sum;
}

// The distance from every sample to its nearest other sample (infinity for a single sample).
template <floating_samples_view Samples>
std::vector<feature_type_t<Samples>> nearest_neighbor_distances(const Samples& samples) {
    using DataType = feature_type_t<Samples>;

    const std::size_t n_rows = n_samples(samples);

    auto neighbor_distances = std::vector<DataType>(n_rows);

    for (std::size_t row_index = 0; row_index < n_rows; ++row_index) {
        auto min_distance = std::numeric_limits<DataType>::infinity();

        for (std::size_t other_row_index = 0; other_row_index < n_rows; ++other_row_index) {
            if (row_index != other_row_index) {
                const auto nearest_candidate =
                    ffcl::common::math::heuristics::auto_distance(row(samples, row_index),
                                                                  row(samples, other_row_index));

                if (nearest_candidate < min_distance) {
                    min_distance = nearest_candidate;
                }
            }
        }
        neighbor_distances[row_index] = min_distance;
    }
    return neighbor_distances;
}

}  // namespace ffcl::kmeans::utils
