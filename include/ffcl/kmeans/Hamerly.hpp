#pragma once

#include "ffcl/common/Utils.hpp"
#include "ffcl/common/math/heuristics/Distances.hpp"
#include "ffcl/common/math/statistics/Statistics.hpp"
#include "ffcl/kmeans/KMeansUtils.hpp"

#include <algorithm>
#include <limits>
#include <memory>
#include <numeric>
#include <tuple>
#include <vector>

namespace ffcl {

template <typename SamplesIterator>
class Hamerly {
  public:
    static_assert(common::is_iterator<SamplesIterator>::value, "SamplesIterator is not an iterator");

    using DataType = typename std::iterator_traits<SamplesIterator>::value_type;

    static_assert(std::is_trivial_v<DataType>, "DataType must be trivial.");

    // pointers/iterators to the first and last elements of the dataset and the feature size
    using DatasetDescriptorType = std::tuple<SamplesIterator, SamplesIterator, std::size_t>;

    Hamerly(const DatasetDescriptorType& dataset_descriptor, const std::vector<DataType>& centroids);

    Hamerly(const DatasetDescriptorType& dataset_descriptor,
            const std::vector<DataType>& centroids,
            const DataType&              loss);

    Hamerly(const Hamerly&) = delete;

    // The sum of the distances from every sample to the centroid it is assigned to.
    auto total_deviation() const;

    // The sum of the squared distances from every sample to the centroid it is assigned to: the
    // quantity the restart driver ranks candidates on.
    auto inertia() const;

    auto step();

  private:
    // The per-cluster state a sample can change when it moves to another centroid. Each chunk of samples
    // accumulates its own deltas so the merge order, and therefore the floating point result, does not
    // depend on the number of threads.
    using ClusterDeltas = kmeans::utils::ChunkedClusterSums<DataType>;

    struct Buffers {
        Buffers(const SamplesIterator&       samples_range_first,
                const SamplesIterator&       samples_range_last,
                std::size_t                  n_features,
                const std::vector<DataType>& centroids);

        Buffers(const DatasetDescriptorType& dataset_descriptor, const std::vector<DataType>& centroids);

        Buffers(const Buffers&) = delete;

        std::vector<std::size_t> samples_to_nearest_centroid_indices_;
        std::vector<DataType>    samples_to_nearest_centroid_distances_;
        std::vector<DataType>    samples_to_second_nearest_centroid_distances_;

        std::vector<DataType> centroid_to_nearest_centroid_distances_;
        // The same distances halved, which is the first term of every sample's bound test. Derived once per
        // centroid update instead of once per sample per iteration.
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

    DatasetDescriptorType    dataset_descriptor_;
    std::vector<DataType>    centroids_;
    std::unique_ptr<Buffers> buffers_ptr_;
    DataType                 loss_;
};

template <typename SamplesIterator>
Hamerly<SamplesIterator>::Hamerly(const DatasetDescriptorType& dataset_descriptor,
                                  const std::vector<DataType>& centroids)
  : dataset_descriptor_{dataset_descriptor}
  , centroids_{centroids}
  , buffers_ptr_{std::make_unique<Buffers>(dataset_descriptor, centroids_)}
  , loss_{} {}

template <typename SamplesIterator>
Hamerly<SamplesIterator>::Hamerly(const DatasetDescriptorType& dataset_descriptor,
                                  const std::vector<DataType>& centroids,
                                  const DataType&              loss)
  : Hamerly<SamplesIterator>::Hamerly(dataset_descriptor, centroids) {
    // kept for the callers that pass a loss along; `total_deviation` computes the exact one
    common::ignore_parameters(loss);
}

template <typename SamplesIterator>
auto Hamerly<SamplesIterator>::total_deviation() const {
    // The per-sample values are bounds, not distances, and the assignments are the ones made before the last
    // centroid update, so neither gives the loss of the current centroids: the restart driver would rank a restart
    // stopped by max_iter on a stale quantity, and on another one than Lloyd's. Sum the distance from every sample
    // to its nearest current centroid instead, which is the loss Lloyd reports. The driver asks once per restart,
    // so this is one nearest-centroid search per sample per fit.
    const auto [samples_range_first, samples_range_last, n_features] = dataset_descriptor_;

    const auto distances = kmeans::utils::samples_to_nearest_centroid_distances(samples_range_first,
                                                                                samples_range_last,
                                                                                n_features,
                                                                                centroids_);

    // Sum the squared distances to the nearest current centroid for the inertia, the unsquared ones for the
    // total deviation. Both are recomputed from the centroids rather than from the stored assignments, which
    // are the ones made before the last centroid update.
    return std::accumulate(distances.begin(), distances.end(), DataType{});
}

template <typename SamplesIterator>
auto Hamerly<SamplesIterator>::inertia() const {
    const auto [samples_range_first, samples_range_last, n_features] = dataset_descriptor_;

    const auto distances = kmeans::utils::samples_to_nearest_centroid_distances(samples_range_first,
                                                                                samples_range_last,
                                                                                n_features,
                                                                                centroids_);

    return std::accumulate(distances.begin(),
                           distances.end(),
                           DataType{},
                           [](const DataType& sum, const DataType& distance) { return sum + distance * distance; });
}

template <typename SamplesIterator>
auto Hamerly<SamplesIterator>::step() {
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

template <typename SamplesIterator>
void Hamerly<SamplesIterator>::swap_bounds() {
    auto& samples_to_nearest_centroid_indices          = buffers_ptr_->samples_to_nearest_centroid_indices_;
    auto& samples_to_nearest_centroid_distances        = buffers_ptr_->samples_to_nearest_centroid_distances_;
    auto& samples_to_second_nearest_centroid_distances = buffers_ptr_->samples_to_second_nearest_centroid_distances_;

    const auto& centroid_to_half_nearest_centroid_distances =
        buffers_ptr_->centroid_to_half_nearest_centroid_distances_;

    auto& cluster_deltas = buffers_ptr_->cluster_deltas_;

    // Plain locals, not a structured binding: the OpenMP region below reads them, and clang cannot
    // capture a structured binding in an OpenMP region ("not yet supported").
    const auto samples_range_first = std::get<0>(dataset_descriptor_);
    const auto samples_range_last  = std::get<1>(dataset_descriptor_);
    const auto n_features          = std::get<2>(dataset_descriptor_);

    const auto n_centroids = common::get_n_samples(centroids_.begin(), centroids_.end(), n_features);
    // only the OpenMP build reads it, in the loop's `if` clause
    [[maybe_unused]] const auto n_samples = common::get_n_samples(samples_range_first, samples_range_last, n_features);

    cluster_deltas.reset();

    // Every sample only reads the shared centroids and writes its own entries of the bound arrays, so
    // the loop is parallel over the fixed sample chunks. The shared cluster sizes, position sums and the
    // loss are not touched here: each chunk records its own deltas and they are applied afterwards in
    // chunk order.
#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
#pragma omp parallel for schedule(static) if (n_samples >= kmeans::utils::kMinParallelSamples)
#endif
    for (std::ptrdiff_t chunk = 0; chunk < static_cast<std::ptrdiff_t>(cluster_deltas.n_chunks()); ++chunk) {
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
            // first bound test. The tests use `>=`, not `>`: when the bound equals the comparison value,
            // another centroid can be exactly as near as the assigned one, and the tie has to go to the
            // lowest centroid index, as in Lloyd's assignment.
            if (samples_to_nearest_centroid_distances[sample_index] >= upper_bound_comparison) {
                const auto sample_first = samples_range_first + static_cast<std::ptrdiff_t>(sample_index * n_features);
                const auto sample_last  = sample_first + static_cast<std::ptrdiff_t>(n_features);

                // Tighten the upper bound. The candidates are compared on the value Lloyd's assignment
                // compares (`comparison_distance`: squared Euclidean or Manhattan), so the two variants pick
                // the same centroid, ties included; the bounds keep the distance itself.
                auto upper_bound_comparison_value = kmeans::utils::comparison_distance(
                    sample_first,
                    sample_last,
                    centroids_.begin() + static_cast<std::ptrdiff_t>(assigned_centroid_index * n_features),
                    centroids_.begin() +
                        static_cast<std::ptrdiff_t>(assigned_centroid_index * n_features + n_features));

                auto upper_bound = kmeans::utils::loss_from_comparison(upper_bound_comparison_value);

                const auto previous_assigned_centroid_distance = samples_to_nearest_centroid_distances[sample_index];

                samples_to_nearest_centroid_distances[sample_index] = upper_bound;

                // second bound test
                if (upper_bound >= upper_bound_comparison) {
                    auto lower_bound_comparison_value = std::numeric_limits<DataType>::max();

                    for (std::size_t other_centroid_index = 0; other_centroid_index < n_centroids;
                         ++other_centroid_index) {
                        if (other_centroid_index != assigned_centroid_index) {
                            const auto other_nearest_candidate = kmeans::utils::comparison_distance(
                                sample_first,
                                sample_last,
                                centroids_.begin() + static_cast<std::ptrdiff_t>(other_centroid_index * n_features),
                                centroids_.begin() +
                                    static_cast<std::ptrdiff_t>(other_centroid_index * n_features + n_features));

                            // if another center is closer than the current assignment, or as close and with a
                            // lower index
                            if (other_nearest_candidate < upper_bound_comparison_value ||
                                (!(upper_bound_comparison_value < other_nearest_candidate) &&
                                 other_centroid_index < assigned_centroid_index)) {
                                // change the lower bound to be the current upper bound
                                lower_bound_comparison_value = upper_bound_comparison_value;
                                // adjust the upper bound
                                upper_bound_comparison_value = other_nearest_candidate;
                                // adjust the current assignment
                                assigned_centroid_index = other_centroid_index;

                            } else if (other_nearest_candidate < lower_bound_comparison_value) {
                                // reduce the lower bound to the second nearest centroid
                                lower_bound_comparison_value = other_nearest_candidate;
                            }
                        }
                    }
                    upper_bound            = kmeans::utils::loss_from_comparison(upper_bound_comparison_value);
                    const auto lower_bound = kmeans::utils::loss_from_comparison(lower_bound_comparison_value);

                    samples_to_second_nearest_centroid_distances[sample_index] = lower_bound;

                    // if the assignment for sample_index has changed
                    if (samples_to_nearest_centroid_indices[sample_index] != assigned_centroid_index) {
                        samples_to_nearest_centroid_distances[sample_index] = upper_bound;

                        const auto previous_assigned_centroid_index = samples_to_nearest_centroid_indices[sample_index];

                        samples_to_nearest_centroid_indices[sample_index] = assigned_centroid_index;

                        cluster_deltas.remove_sample(chunk, previous_assigned_centroid_index, sample_first);
                        cluster_deltas.add_sample(chunk, assigned_centroid_index, sample_first);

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

template <typename SamplesIterator>
void Hamerly<SamplesIterator>::apply_cluster_deltas() {
    const auto n_features  = std::get<2>(dataset_descriptor_);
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

template <typename SamplesIterator>
void Hamerly<SamplesIterator>::update_centroids() {
    kmeans::utils::update_centroids_from_sums(buffers_ptr_->cluster_sizes_,
                                              buffers_ptr_->cluster_position_sums_,
                                              std::get<2>(dataset_descriptor_),
                                              centroids_);
}

template <typename SamplesIterator>
void Hamerly<SamplesIterator>::update_centroids_velocities(const std::vector<DataType>& previous_centroids) {
    const std::size_t n_features  = std::get<2>(dataset_descriptor_);
    const std::size_t n_centroids = common::get_n_samples(centroids_.begin(), centroids_.end(), n_features);

    auto& centroid_velocities = buffers_ptr_->centroid_velocities_;

    // compute the distances between the non updated and updated centroids
    for (std::size_t centroid_index = 0; centroid_index < n_centroids; ++centroid_index) {
        centroid_velocities[centroid_index] = common::math::heuristics::auto_distance(
            previous_centroids.begin() + centroid_index * n_features,
            previous_centroids.begin() + centroid_index * n_features + n_features,
            centroids_.begin() + centroid_index * n_features,
            centroids_.begin() + centroid_index * n_features + n_features);
    }
}

template <typename SamplesIterator>
void Hamerly<SamplesIterator>::update_bounds() {
    // Plain locals, not structured bindings: the OpenMP region below reads them, and clang cannot capture
    // a structured binding in an OpenMP region ("not yet supported").
    const auto furthest_moving_centroid =
        common::math::statistics::get_max_index_value_pair(buffers_ptr_->centroid_velocities_.begin(),
                                                           buffers_ptr_->centroid_velocities_.end());
    const auto furthest_moving_centroid_index    = furthest_moving_centroid.first;
    const auto furthest_moving_centroid_distance = furthest_moving_centroid.second;

    const auto second_furthest_moving_centroid_distance =
        common::math::statistics::get_second_max_index_value_pair(buffers_ptr_->centroid_velocities_.begin(),
                                                                  buffers_ptr_->centroid_velocities_.end())
            .second;

    const auto& samples_to_nearest_centroid_indices    = buffers_ptr_->samples_to_nearest_centroid_indices_;
    auto&       samples_to_nearest_centroid_distances  = buffers_ptr_->samples_to_nearest_centroid_distances_;
    auto& samples_to_second_nearest_centroid_distances = buffers_ptr_->samples_to_second_nearest_centroid_distances_;
    const auto& centroid_velocities                    = buffers_ptr_->centroid_velocities_;

    const auto n_samples = common::get_n_samples(std::get<0>(dataset_descriptor_),
                                                 std::get<1>(dataset_descriptor_),
                                                 std::get<2>(dataset_descriptor_));

    // every sample updates only its own two bounds, so the loop needs no accumulation and is parallel
    // over the sample range
#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
#pragma omp parallel for schedule(static) if (n_samples >= kmeans::utils::kMinParallelSamples)
#endif
    for (std::ptrdiff_t sample_index = 0; sample_index < static_cast<std::ptrdiff_t>(n_samples); ++sample_index) {
        const auto assigned_centroid_index = samples_to_nearest_centroid_indices[sample_index];
        // move the upper bound by the same distance its assigned centroid has moved
        samples_to_nearest_centroid_distances[sample_index] += centroid_velocities[assigned_centroid_index];

        // move the lower bound down by the distance the furthest other centroid has moved. A distance is
        // never below 0, and for unsigned distances the plain subtraction wrapped to a huge lower bound
        // that let the sample keep its centroid while another one was nearer.
        const auto lower_bound_shift = (assigned_centroid_index == furthest_moving_centroid_index)
                                           ? second_furthest_moving_centroid_distance
                                           : furthest_moving_centroid_distance;
        auto&      lower_bound       = samples_to_second_nearest_centroid_distances[sample_index];
        lower_bound =
            lower_bound > lower_bound_shift ? static_cast<DataType>(lower_bound - lower_bound_shift) : DataType{0};
    }
    buffers_ptr_->centroid_to_nearest_centroid_distances_ =
        kmeans::utils::nearest_neighbor_distances(centroids_.begin(),
                                                  centroids_.end(),
                                                  std::get<2>(dataset_descriptor_));
    auto& half_nearest_distances = buffers_ptr_->centroid_to_half_nearest_centroid_distances_;
    for (std::size_t centroid_index = 0; centroid_index < half_nearest_distances.size(); ++centroid_index) {
        half_nearest_distances[centroid_index] =
            buffers_ptr_->centroid_to_nearest_centroid_distances_[centroid_index] / static_cast<DataType>(2);
    }
}

template <typename SamplesIterator>
Hamerly<SamplesIterator>::Buffers::Buffers(const SamplesIterator&       samples_range_first,
                                           const SamplesIterator&       samples_range_last,
                                           std::size_t                  n_features,
                                           const std::vector<DataType>& centroids)
  : samples_to_nearest_centroid_indices_()
  , samples_to_nearest_centroid_distances_()
  , samples_to_second_nearest_centroid_distances_()
  , centroid_to_nearest_centroid_distances_()
  , centroid_to_half_nearest_centroid_distances_()
  , cluster_sizes_()
  , cluster_position_sums_()
  , centroid_velocities_()
  , cluster_deltas_(ffcl::common::get_n_samples(samples_range_first, samples_range_last, n_features),
                    centroids.size() / n_features,
                    n_features) {
    const auto n_centroids = centroids.size() / n_features;

    // The second-nearest distances come out of the same pass: a separate search for them was a whole
    // extra pass over every sample and centroid pair, with a square root per pair.
    kmeans::utils::assign_samples(samples_range_first,
                                  samples_range_last,
                                  n_features,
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
        kmeans::utils::nearest_neighbor_distances(centroids.begin(), centroids.end(), n_features);
    centroid_to_half_nearest_centroid_distances_.resize(n_centroids);
    for (std::size_t centroid_index = 0; centroid_index < n_centroids; ++centroid_index) {
        centroid_to_half_nearest_centroid_distances_[centroid_index] =
            centroid_to_nearest_centroid_distances_[centroid_index] / static_cast<DataType>(2);
    }
}

template <typename SamplesIterator>
Hamerly<SamplesIterator>::Buffers::Buffers(const DatasetDescriptorType& dataset_descriptor,
                                           const std::vector<DataType>& centroids)
  : Hamerly<SamplesIterator>::Buffers::Buffers(std::get<0>(dataset_descriptor),
                                               std::get<1>(dataset_descriptor),
                                               std::get<2>(dataset_descriptor),
                                               centroids) {}

}  // namespace ffcl
