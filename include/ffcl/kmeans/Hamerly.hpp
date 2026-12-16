#pragma once

#include "ffcl/common/Constraints.hpp"
#include "ffcl/common/Views.hpp"
#include "ffcl/common/math/heuristics/Distances.hpp"
#include "ffcl/common/math/statistics/Statistics.hpp"
#include "ffcl/kmeans/KMeansUtils.hpp"

#include <algorithm>
#include <limits>
#include <memory>
#include <numeric>
#include <vector>

namespace ffcl {

// Hamerly's accelerated k-means iteration over a samples view. `Samples` is the view type (floating point
// features); the centroids are a flat `std::vector`, `n_features` values per centroid, read through a view with
// the samples' static feature extent.
template <typename Samples>
class Hamerly {
  public:
    static_assert(
        floating_samples_view<Samples>,
        "Hamerly: the samples must be a samples view (rank-2 row-major ffcl::mdspan) of a floating point type.");

    using SamplesViewType = Samples;
    using DataType        = feature_type_t<Samples>;

    Hamerly(const Samples& samples, const std::vector<DataType>& centroids);

    Hamerly(const Hamerly&) = delete;

    // The sum of the Euclidean distances from every sample to its centroid.
    auto total_deviation() const;

    // The sum of the squared distances from every sample to its centroid: the k-means objective (inertia).
    auto inertia() const;

    auto centroids() const -> const std::vector<DataType>&;

    auto step();

  private:
    // The per-cluster state a sample can change when it moves to another centroid. Each chunk of samples
    // accumulates its own deltas so the merge order, and therefore the floating point result, does not
    // depend on the number of threads.
    using ClusterDeltas = kmeans::utils::ChunkedClusterSums<DataType>;

    struct Buffers {
        Buffers(const Samples& samples, const std::vector<DataType>& centroids);

        Buffers(const Buffers&) = delete;

        std::vector<std::size_t> samples_to_nearest_centroid_indices_;
        std::vector<DataType>    samples_to_nearest_centroid_distances_;
        std::vector<DataType>    samples_to_second_nearest_centroid_distances_;

        std::vector<DataType> centroid_to_nearest_centroid_distances_;
        // The same distances halved, the first term of every sample's bound test. Derived once per centroid
        // update instead of once per sample per iteration.
        std::vector<DataType> centroid_to_half_nearest_centroid_distances_;

        std::vector<std::size_t> cluster_sizes_;
        std::vector<DataType>    cluster_position_sums_;
        std::vector<DataType>    centroid_velocities_;

        ClusterDeltas cluster_deltas_;
    };

    void swap_bounds();

    void update_centroids();

    void update_centroids_velocities(const std::vector<DataType>& previous_centroids);

    void update_bounds();

    void apply_cluster_deltas();

    Samples                  samples_;
    std::vector<DataType>    centroids_;
    std::unique_ptr<Buffers> buffers_ptr_;
    DataType                 loss_;
};

template <typename Samples>
Hamerly<Samples>::Hamerly(const Samples& samples, const std::vector<DataType>& centroids)
  : samples_{samples}
  , centroids_{centroids}
  , buffers_ptr_{std::make_unique<Buffers>(samples, centroids_)}
  , loss_{} {}

template <typename Samples>
auto Hamerly<Samples>::centroids() const -> const std::vector<DataType>& {
    return centroids_;
}

template <typename Samples>
auto Hamerly<Samples>::total_deviation() const {
    // The per-sample values are bounds, not distances, and the assignments are the ones made before the last
    // centroid update, so neither gives the loss of the current centroids: the restart driver would rank a
    // restart stopped by max_iter on a stale quantity, and on another one than Lloyd's. Sum the distance from every
    // sample to its nearest current centroid instead, which is the loss Lloyd reports. The driver asks once per
    // restart, so this is one nearest-centroid search per sample per fit.
    const auto distances = kmeans::utils::samples_to_nearest_centroid_distances(samples_, centroids_);

    return std::accumulate(distances.begin(), distances.end(), DataType{});
}

template <typename Samples>
auto Hamerly<Samples>::inertia() const {
    return kmeans::utils::inertia(samples_, centroids_, buffers_ptr_->samples_to_nearest_centroid_indices_);
}

template <typename Samples>
auto Hamerly<Samples>::step() {
    // iterate over all the samples and swap the lower and upper bounds only if necessary
    swap_bounds();

    // keep a copy of the current non updated centroids
    const auto previous_centroids = centroids_;

    // update all the centroids with the new intra-cluster positions sum and cluster sizes
    update_centroids();

    // upate the centroids velocities based on the previous centroids and the updated centroids
    update_centroids_velocities(previous_centroids);

    // tighten the bounds against the updated centroids
    update_bounds();

    return centroids_;
}

template <typename Samples>
void Hamerly<Samples>::swap_bounds() {
    auto& samples_to_nearest_centroid_indices          = buffers_ptr_->samples_to_nearest_centroid_indices_;
    auto& samples_to_nearest_centroid_distances        = buffers_ptr_->samples_to_nearest_centroid_distances_;
    auto& samples_to_second_nearest_centroid_distances = buffers_ptr_->samples_to_second_nearest_centroid_distances_;

    const auto& centroid_to_half_nearest_centroid_distances =
        buffers_ptr_->centroid_to_half_nearest_centroid_distances_;

    auto& cluster_deltas = buffers_ptr_->cluster_deltas_;

    const auto centroids   = kmeans::utils::centroids_view_for(samples_, centroids_);
    const auto n_centroids = ffcl::n_samples(centroids);
    // only the OpenMP build reads it, in the loop's `if` clause
    [[maybe_unused]] const auto n_samples_value = ffcl::n_samples(samples_);

    cluster_deltas.reset();

    // Every sample only reads the shared centroids and writes its own entries of the bound arrays, so
    // the loop is parallel over the fixed sample chunks. The shared cluster sizes, position sums and the
    // loss are not touched here: each chunk records its own deltas and they are applied afterwards in
    // chunk order.
#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
#pragma omp parallel for schedule(static) if (n_samples_value >= kmeans::utils::kMinParallelSamples)
#endif
    for (std::size_t chunk = 0; chunk < cluster_deltas.n_chunks(); ++chunk) {
        // hoisted: the chunk bounds are a division by the chunk count, and the inner loop would pay it per
        // sample
        const auto chunk_begin = cluster_deltas.chunk_begin(chunk);
        const auto chunk_end   = cluster_deltas.chunk_end(chunk);

        for (std::size_t sample_index = chunk_begin; sample_index < chunk_end; ++sample_index) {
            auto assigned_centroid_index = samples_to_nearest_centroid_indices[sample_index];
            // triangular inequality
            const auto upper_bound_comparison =
                std::max(centroid_to_half_nearest_centroid_distances[assigned_centroid_index],
                         samples_to_second_nearest_centroid_distances[sample_index]);
            // first bound test. Equality rescans too: another centroid at the same distance but with a lower
            // index is the assignment Lloyd would choose.
            if (!(samples_to_nearest_centroid_distances[sample_index] < upper_bound_comparison)) {
                const auto sample = row(samples_, sample_index);

                // tighten upper bound
                auto upper_bound =
                    common::math::heuristics::auto_distance(sample, row(centroids, assigned_centroid_index));

                const auto previous_assigned_centroid_distance = samples_to_nearest_centroid_distances[sample_index];

                samples_to_nearest_centroid_distances[sample_index] = upper_bound;

                // second bound test
                if (!(upper_bound < upper_bound_comparison)) {
                    // Compare squared distances, like Lloyd, and break a tie by the lower centroid index.
                    auto best_comparison =
                        kmeans::utils::comparison_distance(sample, row(centroids, assigned_centroid_index));
                    auto lower_bound_comparison = std::numeric_limits<DataType>::max();
                    auto best_centroid_index    = assigned_centroid_index;

                    for (std::size_t other_centroid_index = 0; other_centroid_index < n_centroids;
                         ++other_centroid_index) {
                        if (other_centroid_index == assigned_centroid_index) {
                            continue;
                        }
                        const auto other_comparison =
                            kmeans::utils::comparison_distance(sample, row(centroids, other_centroid_index));

                        if (other_comparison < best_comparison ||
                            (!(best_comparison < other_comparison) && other_centroid_index < best_centroid_index)) {
                            lower_bound_comparison = best_comparison;
                            best_comparison        = other_comparison;
                            best_centroid_index    = other_centroid_index;

                        } else if (other_comparison < lower_bound_comparison) {
                            lower_bound_comparison = other_comparison;
                        }
                    }
                    samples_to_second_nearest_centroid_distances[sample_index] =
                        lower_bound_comparison < std::numeric_limits<DataType>::max()
                            ? kmeans::utils::loss_from_comparison(lower_bound_comparison)
                            : std::numeric_limits<DataType>::max();

                    upper_bound = kmeans::utils::loss_from_comparison(best_comparison);
                    samples_to_nearest_centroid_distances[sample_index] = upper_bound;

                    // if the assignment for sample_index has changed
                    if (samples_to_nearest_centroid_indices[sample_index] != best_centroid_index) {
                        const auto previous_assigned_centroid_index = samples_to_nearest_centroid_indices[sample_index];

                        samples_to_nearest_centroid_indices[sample_index] = best_centroid_index;

                        cluster_deltas.remove_sample(chunk, previous_assigned_centroid_index, sample);
                        cluster_deltas.add_sample(chunk, best_centroid_index, sample);

                        // update the loss by removing its previous contribution and adding the new one
                        cluster_deltas.add_loss(chunk, upper_bound - previous_assigned_centroid_distance);
                    }
                }
            }
        }
    }
    cluster_deltas.merge();
    apply_cluster_deltas();
}

template <typename Samples>
void Hamerly<Samples>::apply_cluster_deltas() {
    const auto n_features  = ffcl::n_features(samples_);
    const auto n_centroids = centroids_.size() / n_features;

    const auto& deltas = buffers_ptr_->cluster_deltas_;

    auto& cluster_sizes         = buffers_ptr_->cluster_sizes_;
    auto& cluster_position_sums = buffers_ptr_->cluster_position_sums_;

    for (std::size_t centroid_index = 0; centroid_index < n_centroids; ++centroid_index) {
        cluster_sizes[centroid_index] = static_cast<std::size_t>(
            static_cast<std::ptrdiff_t>(cluster_sizes[centroid_index]) + deltas.sizes()[centroid_index]);

        for (std::size_t feature_index = 0; feature_index < n_features; ++feature_index) {
            cluster_position_sums[centroid_index * n_features + feature_index] +=
                deltas.position_sums()[centroid_index * n_features + feature_index];
        }
    }
    // the loss is computed exactly by `total_deviation`, so the incremental value is only a running
    // estimate now
    loss_ += deltas.loss();
}

template <typename Samples>
void Hamerly<Samples>::update_centroids() {
    kmeans::utils::update_centroids_from_sums(buffers_ptr_->cluster_sizes_,
                                              buffers_ptr_->cluster_position_sums_,
                                              ffcl::n_features(samples_),
                                              centroids_);
}

template <typename Samples>
void Hamerly<Samples>::update_centroids_velocities(const std::vector<DataType>& previous_centroids) {
    const auto previous = kmeans::utils::centroids_view_for(samples_, previous_centroids);
    const auto current  = kmeans::utils::centroids_view_for(samples_, centroids_);

    auto& centroid_velocities = buffers_ptr_->centroid_velocities_;

    // compute the distances between the non updated and updated centroids
    for (std::size_t centroid_index = 0; centroid_index < ffcl::n_samples(current); ++centroid_index) {
        centroid_velocities[centroid_index] =
            common::math::heuristics::auto_distance(row(previous, centroid_index), row(current, centroid_index));
    }
}

template <typename Samples>
void Hamerly<Samples>::update_bounds() {
    // Plain variables rather than structured bindings: the parallel loop below captures them, and clang's
    // OpenMP cannot capture a structured binding.
    const auto furthest_moving_centroid =
        common::math::statistics::get_max_index_value_pair(buffers_ptr_->centroid_velocities_);
    const auto furthest_moving_centroid_index    = furthest_moving_centroid.first;
    const auto furthest_moving_centroid_distance = furthest_moving_centroid.second;

    // only the distance of the second furthest moving centroid is used
    const auto second_furthest_moving_centroid_distance =
        common::math::statistics::get_second_max_index_value_pair(buffers_ptr_->centroid_velocities_).second;

    const auto& samples_to_nearest_centroid_indices    = buffers_ptr_->samples_to_nearest_centroid_indices_;
    auto&       samples_to_nearest_centroid_distances  = buffers_ptr_->samples_to_nearest_centroid_distances_;
    auto& samples_to_second_nearest_centroid_distances = buffers_ptr_->samples_to_second_nearest_centroid_distances_;
    const auto& centroid_velocities                    = buffers_ptr_->centroid_velocities_;

    const auto n_samples_value = ffcl::n_samples(samples_);

    // every sample updates only its own two bounds, so the loop needs no accumulation and is parallel
    // over the sample range
#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
#pragma omp parallel for schedule(static) if (n_samples_value >= kmeans::utils::kMinParallelSamples)
#endif
    for (std::size_t sample_index = 0; sample_index < n_samples_value; ++sample_index) {
        const auto assigned_centroid_index = samples_to_nearest_centroid_indices[sample_index];
        // move the upper bound by the same distance its assigned centroid has moved
        samples_to_nearest_centroid_distances[sample_index] += centroid_velocities[assigned_centroid_index];

        samples_to_second_nearest_centroid_distances[sample_index] -=
            (assigned_centroid_index == furthest_moving_centroid_index) ? second_furthest_moving_centroid_distance
                                                                        : furthest_moving_centroid_distance;
    }
    buffers_ptr_->centroid_to_nearest_centroid_distances_ =
        kmeans::utils::nearest_neighbor_distances(kmeans::utils::centroids_view_for(samples_, centroids_));
    auto& half_nearest_distances = buffers_ptr_->centroid_to_half_nearest_centroid_distances_;
    for (std::size_t centroid_index = 0; centroid_index < half_nearest_distances.size(); ++centroid_index) {
        half_nearest_distances[centroid_index] =
            buffers_ptr_->centroid_to_nearest_centroid_distances_[centroid_index] / static_cast<DataType>(2);
    }
}

template <typename Samples>
Hamerly<Samples>::Buffers::Buffers(const Samples& samples, const std::vector<DataType>& centroids)
  : samples_to_nearest_centroid_indices_()
  , samples_to_nearest_centroid_distances_()
  , samples_to_second_nearest_centroid_distances_()
  , centroid_to_nearest_centroid_distances_()
  , centroid_to_half_nearest_centroid_distances_()
  , cluster_sizes_()
  , cluster_position_sums_()
  , centroid_velocities_()
  , cluster_deltas_(ffcl::n_samples(samples), centroids.size() / ffcl::n_features(samples), ffcl::n_features(samples)) {
    const auto n_centroids = centroids.size() / ffcl::n_features(samples);

    // The second-nearest distances come out of the same pass: a separate search for them was a whole
    // extra pass over every sample and centroid pair, with a square root per pair.
    kmeans::utils::assign_samples(samples,
                                  centroids,
                                  samples_to_nearest_centroid_indices_,
                                  samples_to_nearest_centroid_distances_,
                                  cluster_deltas_,
                                  &samples_to_second_nearest_centroid_distances_);

    cluster_sizes_.resize(n_centroids);
    for (std::size_t centroid_index = 0; centroid_index < n_centroids; ++centroid_index) {
        cluster_sizes_[centroid_index] = static_cast<std::size_t>(cluster_deltas_.sizes()[centroid_index]);
    }
    cluster_position_sums_ = cluster_deltas_.position_sums();
    centroid_velocities_   = std::vector<DataType>(n_centroids);
    centroid_to_nearest_centroid_distances_ =
        kmeans::utils::nearest_neighbor_distances(kmeans::utils::centroids_view_for(samples, centroids));
    centroid_to_half_nearest_centroid_distances_.resize(n_centroids);
    for (std::size_t centroid_index = 0; centroid_index < n_centroids; ++centroid_index) {
        centroid_to_half_nearest_centroid_distances_[centroid_index] =
            centroid_to_nearest_centroid_distances_[centroid_index] / static_cast<DataType>(2);
    }
}

}  // namespace ffcl
