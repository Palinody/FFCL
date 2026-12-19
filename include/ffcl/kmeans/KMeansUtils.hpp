#pragma once

#include "ffcl/common/Parallel.hpp"
#include "ffcl/common/Utils.hpp"
#include "ffcl/common/algorithms/NthNearest.hpp"
#include "ffcl/common/math/heuristics/Distances.hpp"
#include "ffcl/common/math/statistics/Statistics.hpp"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <tuple>
#include <utility>
#include <vector>

#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
#include <omp.h>
#endif

namespace ffcl::kmeans::utils {

// Below this many samples the thread team costs more than the loop it splits.
inline constexpr std::size_t kMinParallelSamples = 1024;

// The nearest-centroid search compares squared distances so that no square root is taken per candidate.
// The metric follows the feature type, the same way `common::math::heuristics::auto_distance` does:
// Euclidean for floating point features, Manhattan for integral ones. A Manhattan distance is already
// its own comparison value, so it is compared and accumulated as it is.
template <typename SamplesIterator, typename CentroidsIterator>
auto comparison_distance(const SamplesIterator&   sample_first,
                         const SamplesIterator&   sample_last,
                         const CentroidsIterator& centroid_first,
                         const CentroidsIterator& centroid_last) ->
    typename std::iterator_traits<SamplesIterator>::value_type {
    using ValueType = typename std::iterator_traits<SamplesIterator>::value_type;

    if constexpr (std::is_floating_point_v<ValueType>) {
        return ffcl::common::math::heuristics::squared_euclidean_distance(sample_first,
                                                                          sample_last,
                                                                          centroid_first,
                                                                          centroid_last);
    } else {
        return ffcl::common::math::heuristics::auto_distance(sample_first, sample_last, centroid_first, centroid_last);
    }
}

// The value a sample contributes to the loss, from the value its nearest-centroid search compared.
template <typename ValueType>
auto loss_from_comparison(const ValueType& comparison_value) -> ValueType {
    if constexpr (std::is_floating_point_v<ValueType>) {
        return std::sqrt(comparison_value);
    } else {
        return comparison_value;
    }
}

// The two nearest centroids of one sample: the index of the nearest, the distance to it (which is also
// the sample's contribution to the loss) and the distance to the second nearest.
//
// Both distances come out of the same pass over the centroids, and only the two square roots at the end
// are taken. The square root keeps the order, so the second value is the one a separate second-nearest
// search would have found, ties included.
template <typename SamplesIterator, typename CentroidsIterator>
auto nearest_two_centroids(const SamplesIterator&   sample_first,
                           const SamplesIterator&   sample_last,
                           const CentroidsIterator& centroids_first,
                           std::size_t              n_centroids,
                           std::size_t              n_features)
    -> std::tuple<std::size_t,
                  typename std::iterator_traits<SamplesIterator>::value_type,
                  typename std::iterator_traits<SamplesIterator>::value_type> {
    using ValueType = typename std::iterator_traits<SamplesIterator>::value_type;

    auto        min_comparison    = std::numeric_limits<ValueType>::max();
    auto        second_comparison = std::numeric_limits<ValueType>::max();
    std::size_t min_index         = 0;

    for (std::size_t centroid_index = 0; centroid_index < n_centroids; ++centroid_index) {
        const auto centroid_range_first = centroids_first + static_cast<std::ptrdiff_t>(centroid_index * n_features);

        const auto candidate = comparison_distance(sample_first,
                                                   sample_last,
                                                   centroid_range_first,
                                                   centroid_range_first + static_cast<std::ptrdiff_t>(n_features));

        if (candidate < min_comparison) {
            second_comparison = min_comparison;
            min_comparison    = candidate;
            min_index         = centroid_index;

        } else if (candidate < second_comparison) {
            second_comparison = candidate;
        }
    }
    return {min_index, loss_from_comparison(min_comparison), loss_from_comparison(second_comparison)};
}

// Index of the nearest centroid of one sample and the distance to it, which is also the sample's
// contribution to the loss.
template <typename SamplesIterator, typename CentroidsIterator>
auto nearest_centroid(const SamplesIterator&   sample_first,
                      const SamplesIterator&   sample_last,
                      const CentroidsIterator& centroids_first,
                      std::size_t              n_centroids,
                      std::size_t              n_features)
    -> std::pair<std::size_t, typename std::iterator_traits<SamplesIterator>::value_type> {
    const auto [min_index, min_distance, second_distance] =
        nearest_two_centroids(sample_first, sample_last, centroids_first, n_centroids, n_features);

    ffcl::common::ignore_parameters(second_distance);

    return {min_index, min_distance};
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

    template <typename SamplesIterator>
    void add_sample(std::size_t chunk, std::size_t centroid, const SamplesIterator& sample_first) {
        static_assert(ffcl::common::is_iterator<SamplesIterator>::value, "SamplesIterator is not an iterator");

        ++sizes_[chunk * n_centroids_ + centroid];

        auto* position_sum = position_sums_.data() + (chunk * n_centroids_ + centroid) * n_features_;

        for (std::size_t feature_index = 0; feature_index < n_features_; ++feature_index) {
            position_sum[feature_index] += static_cast<DataType>(sample_first[feature_index]);
        }
    }

    template <typename SamplesIterator>
    void remove_sample(std::size_t chunk, std::size_t centroid, const SamplesIterator& sample_first) {
        static_assert(ffcl::common::is_iterator<SamplesIterator>::value, "SamplesIterator is not an iterator");

        --sizes_[chunk * n_centroids_ + centroid];

        auto* position_sum = position_sums_.data() + (chunk * n_centroids_ + centroid) * n_features_;

        for (std::size_t feature_index = 0; feature_index < n_features_; ++feature_index) {
            position_sum[feature_index] -= static_cast<DataType>(sample_first[feature_index]);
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

// One pass over the samples that assigns each of them to its nearest centroid and accumulates, per
// chunk, the cluster sizes, the cluster position sums and the loss. It replaces the three passes the
// assignment used to take (indices, then distances, then the cluster sums).
//
// `second_nearest_centroid_distances` is optional: Hamerly's bounds need the distance to the second
// nearest centroid, and taking it from this same pass saves a whole extra pass over the samples.
template <typename SamplesIterator>
void assign_samples(const SamplesIterator&                                                         samples_range_first,
                    const SamplesIterator&                                                         samples_range_last,
                    std::size_t                                                                    n_features,
                    const std::vector<typename std::iterator_traits<SamplesIterator>::value_type>& centroids,
                    std::vector<std::size_t>&                                                nearest_centroid_indices,
                    std::vector<typename std::iterator_traits<SamplesIterator>::value_type>& nearest_centroid_distances,
                    ChunkedClusterSums<typename std::iterator_traits<SamplesIterator>::value_type>& cluster_sums,
                    std::vector<typename std::iterator_traits<SamplesIterator>::value_type>*
                        second_nearest_centroid_distances = nullptr) {
    const std::size_t n_samples   = ffcl::common::get_n_samples(samples_range_first, samples_range_last, n_features);
    const std::size_t n_centroids = centroids.size() / n_features;

    nearest_centroid_indices.resize(n_samples);
    nearest_centroid_distances.resize(n_samples);

    if (second_nearest_centroid_distances) {
        second_nearest_centroid_distances->resize(n_samples);
    }
    cluster_sums.reset();

#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
#pragma omp parallel for schedule(static) if (n_samples >= kMinParallelSamples)
#endif
    for (std::ptrdiff_t chunk = 0; chunk < static_cast<std::ptrdiff_t>(cluster_sums.n_chunks()); ++chunk) {
        // hoisted: the chunk bounds are a division by the chunk count, and the inner loop would pay it per
        // sample
        const auto chunk_begin = cluster_sums.chunk_begin(chunk);
        const auto chunk_end   = cluster_sums.chunk_end(chunk);

        for (std::size_t sample_index = chunk_begin; sample_index < chunk_end; ++sample_index) {
            const auto sample_first = samples_range_first + static_cast<std::ptrdiff_t>(sample_index * n_features);

            const auto [centroid_index, distance, second_distance] =
                nearest_two_centroids(sample_first,
                                      sample_first + static_cast<std::ptrdiff_t>(n_features),
                                      centroids.begin(),
                                      n_centroids,
                                      n_features);

            nearest_centroid_indices[sample_index]   = centroid_index;
            nearest_centroid_distances[sample_index] = distance;

            if (second_nearest_centroid_distances) {
                (*second_nearest_centroid_distances)[sample_index] = second_distance;
            }

            cluster_sums.add_sample(chunk, centroid_index, sample_first);
            cluster_sums.add_loss(chunk, distance);
        }
    }
    cluster_sums.merge();
}

template <typename SamplesIterator>
std::vector<std::size_t> samples_to_nearest_centroid_indices(
    const SamplesIterator&                                                         samples_range_first,
    const SamplesIterator&                                                         samples_range_last,
    std::size_t                                                                    n_features,
    const std::vector<typename std::iterator_traits<SamplesIterator>::value_type>& centroids) {
    const std::size_t n_samples   = ffcl::common::get_n_samples(samples_range_first, samples_range_last, n_features);
    const std::size_t n_centroids = centroids.size() / n_features;

    // contains the indices from each sample to the nearest centroid
    auto nearest_centroid_indices = std::vector<std::size_t>(n_samples);

#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
#pragma omp parallel for schedule(static) if (n_samples >= kMinParallelSamples)
#endif
    for (std::ptrdiff_t sample_index = 0; sample_index < static_cast<std::ptrdiff_t>(n_samples); ++sample_index) {
        const auto sample_first = samples_range_first + static_cast<std::ptrdiff_t>(sample_index * n_features);

        nearest_centroid_indices[sample_index] =
            nearest_centroid(sample_first,
                             sample_first + static_cast<std::ptrdiff_t>(n_features),
                             centroids.begin(),
                             n_centroids,
                             n_features)
                .first;
    }
    return nearest_centroid_indices;
}

template <typename SamplesIterator>
std::vector<typename std::iterator_traits<SamplesIterator>::value_type> samples_to_nearest_centroid_distances(
    const SamplesIterator&                                                         samples_range_first,
    const SamplesIterator&                                                         samples_range_last,
    std::size_t                                                                    n_features,
    const std::vector<typename std::iterator_traits<SamplesIterator>::value_type>& centroids) {
    using DataType = typename std::iterator_traits<SamplesIterator>::value_type;

    const std::size_t n_samples   = ffcl::common::get_n_samples(samples_range_first, samples_range_last, n_features);
    const std::size_t n_centroids = centroids.size() / n_features;

    // contains the distances from each sample to the nearest centroid
    auto nearest_centroid_distances = std::vector<DataType>(n_samples);

#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
#pragma omp parallel for schedule(static) if (n_samples >= kMinParallelSamples)
#endif
    for (std::ptrdiff_t sample_index = 0; sample_index < static_cast<std::ptrdiff_t>(n_samples); ++sample_index) {
        const auto sample_first = samples_range_first + static_cast<std::ptrdiff_t>(sample_index * n_features);

        nearest_centroid_distances[sample_index] =
            nearest_centroid(sample_first,
                             sample_first + static_cast<std::ptrdiff_t>(n_features),
                             centroids.begin(),
                             n_centroids,
                             n_features)
                .second;
    }
    return nearest_centroid_distances;
}

template <typename SamplesIterator>
std::vector<typename std::iterator_traits<SamplesIterator>::value_type> samples_to_second_nearest_centroid_distances(
    const SamplesIterator&                                                         samples_range_first,
    const SamplesIterator&                                                         samples_range_last,
    std::size_t                                                                    n_features,
    const std::vector<typename std::iterator_traits<SamplesIterator>::value_type>& centroids) {
    using DataType = typename std::iterator_traits<SamplesIterator>::value_type;

    const std::size_t n_samples   = ffcl::common::get_n_samples(samples_range_first, samples_range_last, n_features);
    const std::size_t n_centroids = centroids.size() / n_features;

    auto second_nearest_centroid_distances = std::vector<DataType>(n_samples);

    ffcl::common::parallel_for_indices(n_samples, kMinParallelSamples, [&](const std::size_t sample_index) {
        const auto sample_first = samples_range_first + static_cast<std::ptrdiff_t>(sample_index * n_features);

        second_nearest_centroid_distances[sample_index] =
            ffcl::common::algorithms::nth_nearest_reference<2>(n_centroids, [&](std::size_t centroid_index) {
                const auto centroid_first =
                    centroids.begin() + static_cast<std::ptrdiff_t>(centroid_index * n_features);
                return ffcl::common::math::heuristics::auto_distance(
                    sample_first,
                    sample_first + static_cast<std::ptrdiff_t>(n_features),
                    centroid_first,
                    centroid_first + static_cast<std::ptrdiff_t>(n_features));
            }).distance;
    });
    return second_nearest_centroid_distances;
}

template <typename IndicesIterator>
std::vector<std::size_t> compute_cluster_sizes(const IndicesIterator& samples_to_nearest_centroid_indices_first,
                                               const IndicesIterator& samples_to_nearest_centroid_indices_last,
                                               std::size_t            n_centroids) {
    static_assert(std::is_integral_v<typename std::iterator_traits<IndicesIterator>::value_type>,
                  "Input elements type should be integral.");

    return ffcl::common::math::statistics::label_histogram(samples_to_nearest_centroid_indices_first,
                                                           samples_to_nearest_centroid_indices_last,
                                                           n_centroids);
}

template <typename SamplesIterator, typename IndicesIterator>
std::vector<typename std::iterator_traits<SamplesIterator>::value_type> compute_cluster_positions_sum(
    const SamplesIterator& samples_range_first,
    const SamplesIterator& samples_range_last,
    std::size_t            n_features,
    const IndicesIterator& samples_to_nearest_centroid_indices_first,
    std::size_t            n_centroids) {
    static_assert(std::is_integral_v<typename std::iterator_traits<IndicesIterator>::value_type>,
                  "Input elements type should be integral.");

    const std::size_t n_samples = ffcl::common::get_n_samples(samples_range_first, samples_range_last, n_features);

    // accumulate the positions of each sample in each cluster
    auto cluster_positions_sum =
        std::vector<typename std::iterator_traits<SamplesIterator>::value_type>(n_centroids * n_features);

    for (std::size_t sample_index = 0; sample_index < n_samples; ++sample_index) {
        const auto assigned_centroid_index = samples_to_nearest_centroid_indices_first[sample_index];

        std::transform(cluster_positions_sum.begin() + assigned_centroid_index * n_features,
                       cluster_positions_sum.begin() + assigned_centroid_index * n_features + n_features,
                       samples_range_first + sample_index * n_features,
                       cluster_positions_sum.begin() + assigned_centroid_index * n_features,
                       std::plus<>());
    }
    return cluster_positions_sum;
}

template <typename SamplesIterator>
std::vector<typename std::iterator_traits<SamplesIterator>::value_type> nearest_neighbor_distances(
    const SamplesIterator& data_first,
    const SamplesIterator& data_last,
    std::size_t            n_features) {
    using DataType = typename std::iterator_traits<SamplesIterator>::value_type;

    const std::size_t n_rows = ffcl::common::get_n_samples(data_first, data_last, n_features);

    // contains the distances from each data d_i to its nearest data d_j with i != j
    auto neighbor_distances = std::vector<DataType>(n_rows);

    for (std::size_t row_index = 0; row_index < n_rows; ++row_index) {
        auto min_distance = ffcl::common::infinity<DataType>();

        for (std::size_t other_row_index = 0; other_row_index < n_rows; ++other_row_index) {
            if (row_index != other_row_index) {
                const auto nearest_candidate = ffcl::common::math::heuristics::auto_distance(
                    data_first + row_index * n_features,
                    data_first + row_index * n_features + n_features,
                    data_first + other_row_index * n_features,
                    data_first + other_row_index * n_features + n_features);

                if (nearest_candidate < min_distance) {
                    min_distance = nearest_candidate;
                }
            }
        }
        neighbor_distances[row_index] = min_distance;
    }
    return neighbor_distances;
}

// The sum over the samples of the distance from the sample to the centroid it is assigned to, or of that
// distance squared when `Squared`. The distance is the one the assignment compares with, so the squared
// sum is the sum of squared Euclidean distances for floating point features (what scikit-learn calls the
// inertia) and the sum of squared Manhattan distances for integral ones.
template <bool Squared, typename SamplesIterator>
auto assignment_distance_sum(const SamplesIterator& samples_range_first,
                             std::size_t            n_samples,
                             std::size_t            n_features,
                             const std::vector<typename std::iterator_traits<SamplesIterator>::value_type>& centroids,
                             const std::vector<std::size_t>& assignments) ->
    typename std::iterator_traits<SamplesIterator>::value_type {
    using ValueType = typename std::iterator_traits<SamplesIterator>::value_type;

    auto sum = ValueType{};
    for (std::size_t sample_index = 0; sample_index < n_samples; ++sample_index) {
        const auto sample_first = samples_range_first + static_cast<std::ptrdiff_t>(sample_index * n_features);
        const auto centroid_first =
            centroids.begin() + static_cast<std::ptrdiff_t>(assignments[sample_index] * n_features);

        const auto distance =
            ffcl::common::math::heuristics::auto_distance(sample_first,
                                                          sample_first + static_cast<std::ptrdiff_t>(n_features),
                                                          centroid_first,
                                                          centroid_first + static_cast<std::ptrdiff_t>(n_features));

        if constexpr (Squared) {
            sum += distance * distance;
        } else {
            sum += distance;
        }
    }
    return sum;
}

}  // namespace ffcl::kmeans::utils