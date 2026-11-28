#pragma once

#include "ffcl/common/Utils.hpp"
#include "ffcl/common/math/heuristics/Distances.hpp"
#include "ffcl/kmeans/KMeansUtils.hpp"

#include <algorithm>
#include <memory>
#include <tuple>
#include <vector>

namespace ffcl {

template <typename SamplesIterator>
class Lloyd {
  public:
    static_assert(common::is_iterator<SamplesIterator>::value, "SamplesIterator is not an iterator");

    using DataType = typename std::iterator_traits<SamplesIterator>::value_type;

    static_assert(std::is_trivial_v<DataType>, "DataType must be trivial.");

    // pointers/iterators to the first and last elements of the dataset and the feature size
    using DatasetDescriptorType = std::tuple<SamplesIterator, SamplesIterator, std::size_t>;

    Lloyd(const DatasetDescriptorType& dataset_descriptor, const std::vector<DataType>& centroids);

    Lloyd(const DatasetDescriptorType& dataset_descriptor,
          const std::vector<DataType>& centroids,
          const DataType&              loss);

    Lloyd(const Lloyd&) = delete;

    auto total_deviation() const;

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

    DatasetDescriptorType    dataset_descriptor_;
    std::vector<DataType>    centroids_;
    std::unique_ptr<Buffers> buffers_ptr_;
    DataType                 loss_;
};

template <typename SamplesIterator>
Lloyd<SamplesIterator>::Lloyd(const DatasetDescriptorType& dataset_descriptor, const std::vector<DataType>& centroids)
  : dataset_descriptor_{dataset_descriptor}
  , centroids_{centroids}
  , buffers_ptr_{std::make_unique<Buffers>(
        common::get_n_samples(std::get<0>(dataset_descriptor), std::get<1>(dataset_descriptor), std::get<2>(dataset_descriptor)),
        centroids.size() / std::get<2>(dataset_descriptor),
        std::get<2>(dataset_descriptor))}
  , loss_{} {
    // the assignment of the initial centroids, and the loss that comes with it
    assign();
}

template <typename SamplesIterator>
Lloyd<SamplesIterator>::Lloyd(const DatasetDescriptorType& dataset_descriptor,
                              const std::vector<DataType>& centroids,
                              const DataType&              loss)
  : Lloyd<SamplesIterator>::Lloyd(dataset_descriptor, centroids) {
    loss_ = loss;
}

template <typename SamplesIterator>
auto Lloyd<SamplesIterator>::total_deviation() const {
    return loss_;
}

template <typename SamplesIterator>
auto Lloyd<SamplesIterator>::step() {
    // move every centroid to the mean of the samples assigned to it
    update_centroids();
    // reassign against the moved centroids: one pass produces the indices, the distances, the loss and
    // the cluster sums the next iteration starts from
    assign();
    return centroids_;
}

template <typename SamplesIterator>
void Lloyd<SamplesIterator>::assign() {
    auto& cluster_sums = buffers_ptr_->cluster_sums_;

    kmeans::utils::assign_samples(std::get<0>(dataset_descriptor_),
                                  std::get<1>(dataset_descriptor_),
                                  std::get<2>(dataset_descriptor_),
                                  centroids_,
                                  buffers_ptr_->samples_to_nearest_centroid_indices_,
                                  buffers_ptr_->samples_to_nearest_centroid_distances_,
                                  cluster_sums);

    auto& cluster_sizes   = buffers_ptr_->cluster_sizes_;
    auto& position_sums   = buffers_ptr_->cluster_position_sums_;

    const auto& merged_sizes = cluster_sums.sizes();

    cluster_sizes.resize(merged_sizes.size());
    for (std::size_t centroid_index = 0; centroid_index < merged_sizes.size(); ++centroid_index) {
        cluster_sizes[centroid_index] = static_cast<std::size_t>(merged_sizes[centroid_index]);
    }
    position_sums = cluster_sums.position_sums();
    loss_         = cluster_sums.loss();
}

template <typename SamplesIterator>
void Lloyd<SamplesIterator>::update_centroids() {
    const auto        n_features  = std::get<2>(dataset_descriptor_);
    const std::size_t n_centroids = centroids_.size() / n_features;

    auto& cluster_sizes         = buffers_ptr_->cluster_sizes_;
    auto& cluster_position_sums = buffers_ptr_->cluster_position_sums_;

    // Update the centroids using the assigned samples
    for (std::size_t centroid_index = 0; centroid_index < n_centroids; ++centroid_index) {
        const auto feature_index_start = centroid_index * n_features;
        const auto feature_index_end   = feature_index_start + n_features;

        if (cluster_sizes[centroid_index] == 0) {
            // For centroids with only 1 associated sample, the new position is the same as the previous one
            std::copy(cluster_position_sums.begin() + feature_index_start,
                      cluster_position_sums.begin() + feature_index_end,
                      centroids_.begin() + feature_index_start);
        } else {
            // Compute the new centroid position for the centroid that has more than 1 associated sample
            std::transform(cluster_position_sums.begin() + feature_index_start,
                           cluster_position_sums.begin() + feature_index_end,
                           centroids_.begin() + feature_index_start,
                           [cluster_size = cluster_sizes[centroid_index]](const auto& sum) {
                               return sum / static_cast<DataType>(cluster_size);
                           });
        }
    }
}

template <typename SamplesIterator>
Lloyd<SamplesIterator>::Buffers::Buffers(std::size_t n_samples, std::size_t n_centroids, std::size_t n_features)
  : samples_to_nearest_centroid_indices_(n_samples)
  , samples_to_nearest_centroid_distances_(n_samples)
  , cluster_sizes_(n_centroids)
  , cluster_position_sums_(n_centroids * n_features)
  , cluster_sums_(n_samples, n_centroids, n_features) {}

}  // namespace ffcl
