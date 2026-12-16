#pragma once

#include "ffcl/common/Constraints.hpp"
#include "ffcl/common/Views.hpp"
#include "ffcl/common/math/heuristics/Distances.hpp"
#include "ffcl/kmeans/KMeansUtils.hpp"

#include <algorithm>
#include <memory>
#include <vector>

namespace ffcl {

// Lloyd's k-means iteration over a samples view. `Samples` is the view type (floating point features); the
// centroids are a flat `std::vector`, `n_features` values per centroid.
template <typename Samples>
class Lloyd {
  public:
    static_assert(
        floating_samples_view<Samples>,
        "Lloyd: the samples must be a samples view (rank-2 row-major ffcl::mdspan) of a floating point type.");

    using SamplesViewType = Samples;
    using DataType        = feature_type_t<Samples>;

    Lloyd(const Samples& samples, const std::vector<DataType>& centroids);

    Lloyd(const Samples& samples, const std::vector<DataType>& centroids, const DataType& loss);

    Lloyd(const Lloyd&) = delete;

    // The sum of the Euclidean distances from every sample to its centroid.
    auto total_deviation() const;

    // The sum of the squared distances from every sample to its centroid: the k-means objective (inertia).
    auto inertia() const;

    auto centroids() const -> const std::vector<DataType>&;

    auto step();

  private:
    struct Buffers {
        Buffers(std::size_t n_samples, std::size_t n_centroids, std::size_t n_features);

        Buffers(const Buffers&) = delete;

        std::vector<std::size_t> samples_to_nearest_centroid_indices_;
        std::vector<DataType>    samples_to_nearest_centroid_distances_;

        std::vector<std::size_t> cluster_sizes_;
        std::vector<DataType>    cluster_position_sums_;

        kmeans::utils::ChunkedClusterSums<DataType> cluster_sums_;
    };

    // Assign every sample to its nearest centroid and accumulate the cluster sizes, the cluster position
    // sums and the loss in the same pass.
    void assign();

    void update_centroids();

    Samples                  samples_;
    std::vector<DataType>    centroids_;
    std::unique_ptr<Buffers> buffers_ptr_;
    DataType                 loss_;
};

template <typename Samples>
Lloyd<Samples>::Lloyd(const Samples& samples, const std::vector<DataType>& centroids)
  : samples_{samples}
  , centroids_{centroids}
  , buffers_ptr_{std::make_unique<Buffers>(n_samples(samples),
                                           centroids.size() / n_features(samples),
                                           n_features(samples))}
  , loss_{} {
    // the assignment of the initial centroids, and the loss that comes with it
    assign();
}

template <typename Samples>
Lloyd<Samples>::Lloyd(const Samples& samples, const std::vector<DataType>& centroids, const DataType& loss)
  : Lloyd<Samples>::Lloyd(samples, centroids) {
    loss_ = loss;
}

template <typename Samples>
auto Lloyd<Samples>::centroids() const -> const std::vector<DataType>& {
    return centroids_;
}

template <typename Samples>
auto Lloyd<Samples>::total_deviation() const {
    return loss_;
}

template <typename Samples>
auto Lloyd<Samples>::inertia() const {
    return kmeans::utils::inertia(samples_, centroids_, buffers_ptr_->samples_to_nearest_centroid_indices_);
}

template <typename Samples>
auto Lloyd<Samples>::step() {
    // move every centroid to the mean of the samples assigned to it
    update_centroids();
    // reassign against the moved centroids: one pass produces the indices, the distances, the loss and
    // the cluster sums the next iteration starts from
    assign();
    return centroids_;
}

template <typename Samples>
void Lloyd<Samples>::assign() {
    auto& cluster_sums = buffers_ptr_->cluster_sums_;

    kmeans::utils::assign_samples(samples_,
                                  centroids_,
                                  buffers_ptr_->samples_to_nearest_centroid_indices_,
                                  buffers_ptr_->samples_to_nearest_centroid_distances_,
                                  cluster_sums);

    auto& cluster_sizes = buffers_ptr_->cluster_sizes_;
    auto& position_sums = buffers_ptr_->cluster_position_sums_;

    const auto& merged_sizes = cluster_sums.sizes();

    cluster_sizes.resize(merged_sizes.size());
    for (std::size_t centroid_index = 0; centroid_index < merged_sizes.size(); ++centroid_index) {
        cluster_sizes[centroid_index] = static_cast<std::size_t>(merged_sizes[centroid_index]);
    }
    position_sums = cluster_sums.position_sums();
    loss_         = cluster_sums.loss();
}

template <typename Samples>
void Lloyd<Samples>::update_centroids() {
    kmeans::utils::update_centroids_from_sums(buffers_ptr_->cluster_sizes_,
                                              buffers_ptr_->cluster_position_sums_,
                                              n_features(samples_),
                                              centroids_);
}

template <typename Samples>
Lloyd<Samples>::Buffers::Buffers(std::size_t n_samples, std::size_t n_centroids, std::size_t n_features)
  : samples_to_nearest_centroid_indices_(n_samples)
  , samples_to_nearest_centroid_distances_(n_samples)
  , cluster_sizes_(n_centroids)
  , cluster_position_sums_(n_centroids * n_features)
  , cluster_sums_(n_samples, n_centroids, n_features) {}

}  // namespace ffcl
