#pragma once

#include "ffcl/common/Constraints.hpp"
#include "ffcl/common/Views.hpp"
#include "ffcl/datastruct/graph/spanning_tree/BoruvkasAlgorithm.hpp"
#include "ffcl/datastruct/tree/condensed_cluster_tree/CondensedClusterTree.hpp"
#include "ffcl/datastruct/tree/single_linkage_cluster_tree/SingleLinkageClusterTree.hpp"

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <functional>
#include <memory>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace ffcl {

template <typename Indexer>
class HDBSCAN {
  public:
    using IndexType = typename Indexer::IndexType;
    using ValueType = typename Indexer::DataType;

    static_assert(size_index<IndexType>, "HDBSCAN: the indexer's index type must be std::size_t.");
    static_assert(floating_feature_value<ValueType>,
                  "HDBSCAN: the samples must be floating point (mutual reachability distances, an infinity marker).");
    static_assert(floating_samples_view<typename Indexer::SamplesViewType>,
                  "HDBSCAN: the indexer's samples must be a samples view (rank-2 row-major std::mdspan) of a floating "
                  "point type.");

    struct Options {
        Options() = default;

        Options(const Options&) = default;

        Options& k_nearest_neighbors(std::size_t k_nearest_neighbors) {
            k_nearest_neighbors_ = k_nearest_neighbors;
            return *this;
        }

        Options& min_cluster_size(std::size_t min_cluster_size) {
            min_cluster_size_ = min_cluster_size;
            return *this;
        }

        Options& return_leaf_nodes(bool return_leaf_nodes) {
            return_leaf_nodes_ = return_leaf_nodes;
            return *this;
        }

        Options& allow_single_cluster(bool allow_single_cluster) {
            allow_single_cluster_ = allow_single_cluster;
            return *this;
        }

        Options& operator=(const Options& options) {
            k_nearest_neighbors_  = options.k_nearest_neighbors_;
            min_cluster_size_     = options.min_cluster_size_;
            return_leaf_nodes_    = options.return_leaf_nodes_;
            allow_single_cluster_ = options.allow_single_cluster_;
            return *this;
        }

        std::size_t k_nearest_neighbors_  = 1;
        std::size_t min_cluster_size_     = 5;
        bool        return_leaf_nodes_    = false;
        bool        allow_single_cluster_ = true;
    };

  public:
    HDBSCAN() = default;

    HDBSCAN(const Options& options);

    HDBSCAN(const HDBSCAN&) = delete;

    HDBSCAN<Indexer>& set_options(const Options& options);

    template <typename ForwardedIndexer>
    auto predict(ForwardedIndexer&& indexer) const;

  private:
    template <typename ForwardedIndexer>
    auto predict_impl(ForwardedIndexer&& indexer) const;

#if defined(VERBOSE) && VERBOSE == true
    // Same pipeline as `predict_impl` with a timer around every stage. Selected at compile time by
    // `predict`, so the timing code costs nothing when VERBOSE is disabled.
    template <typename ForwardedIndexer>
    auto predict_verbose(ForwardedIndexer&& indexer) const;
#endif

    Options options_;
};

template <typename Indexer>
HDBSCAN<Indexer>::HDBSCAN(const Options& options)
  : options_{options} {}

template <typename Indexer>
HDBSCAN<Indexer>& HDBSCAN<Indexer>::set_options(const Options& options) {
    options_ = options;
    return *this;
}

template <typename Indexer>
template <typename ForwardedIndexer>
auto HDBSCAN<Indexer>::predict(ForwardedIndexer&& indexer) const {
#if defined(VERBOSE) && VERBOSE == true
    return predict_verbose(std::forward<ForwardedIndexer>(indexer));
#else
    return predict_impl(std::forward<ForwardedIndexer>(indexer));
#endif
}

template <typename Indexer>
template <typename ForwardedIndexer>
auto HDBSCAN<Indexer>::predict_impl(ForwardedIndexer&& indexer) const {
    using BoruvkasAlgorithmOptionsType    = typename BoruvkasAlgorithm<Indexer>::Options;
    using CondensedClusterTreeType        = datastruct::CondensedClusterTree<IndexType, ValueType>;
    using CondensedClusterTreeOptionsType = typename CondensedClusterTreeType::Options;

    // An empty input has no hierarchy to build. Without this the Boruvka builder reserves for a tree over zero
    // samples and throws from `std::vector::reserve`.
    if (indexer.n_samples() == 0) {
        return std::vector<IndexType>{};
    }

    const auto boruvkas_algorithm =
        BoruvkasAlgorithm<Indexer>(BoruvkasAlgorithmOptionsType().k_nearest_neighbors(options_.k_nearest_neighbors_));

    const auto minimum_spanning_tree = boruvkas_algorithm.make_tree_2(std::forward<ForwardedIndexer>(indexer));

    const auto single_linkage_cluster_tree = datastruct::SingleLinkageClusterTree(std::move(minimum_spanning_tree));

    const auto condensed_cluster_tree =
        CondensedClusterTreeType(single_linkage_cluster_tree.root(),
                                 CondensedClusterTreeOptionsType()
                                     .min_cluster_size(options_.min_cluster_size_)
                                     .return_leaf_nodes(options_.return_leaf_nodes_)
                                     .allow_single_cluster(options_.allow_single_cluster_));

    return condensed_cluster_tree.predict();
}

#if defined(VERBOSE) && VERBOSE == true

template <typename Indexer>
template <typename ForwardedIndexer>
auto HDBSCAN<Indexer>::predict_verbose(ForwardedIndexer&& indexer) const {
    using BoruvkasAlgorithmOptionsType    = typename BoruvkasAlgorithm<Indexer>::Options;
    using CondensedClusterTreeType        = datastruct::CondensedClusterTree<IndexType, ValueType>;
    using CondensedClusterTreeOptionsType = typename CondensedClusterTreeType::Options;

    const auto boruvkas_algorithm =
        BoruvkasAlgorithm<Indexer>(BoruvkasAlgorithmOptionsType().k_nearest_neighbors(options_.k_nearest_neighbors_));

    ffcl::common::Timer<ffcl::common::Nanoseconds> timer;

    // --- minimum spanning tree -------------------------------------------------
    timer.reset();

    const auto minimum_spanning_tree = boruvkas_algorithm.make_tree_2(std::forward<ForwardedIndexer>(indexer));

    const auto mst_seconds = static_cast<double>(timer.elapsed()) / 1e9;

    // --- single linkage tree ---------------------------------------------------
    timer.reset();

    const auto single_linkage_cluster_tree = datastruct::SingleLinkageClusterTree(std::move(minimum_spanning_tree));

    const auto single_linkage_cluster_tree_root = single_linkage_cluster_tree.root();

    const auto single_linkage_seconds = static_cast<double>(timer.elapsed()) / 1e9;

    // --- condensed cluster tree -------------------------------------------------
    timer.reset();

    const auto condensed_cluster_tree =
        CondensedClusterTreeType(single_linkage_cluster_tree_root,
                                 CondensedClusterTreeOptionsType()
                                     .min_cluster_size(options_.min_cluster_size_)
                                     .return_leaf_nodes(options_.return_leaf_nodes_)
                                     .allow_single_cluster(options_.allow_single_cluster_));

    const auto condensed_tree_seconds = static_cast<double>(timer.elapsed()) / 1e9;

    // --- cluster extraction -----------------------------------------------------
    timer.reset();

    auto predictions = condensed_cluster_tree.predict();

    const auto extraction_seconds = static_cast<double>(timer.elapsed()) / 1e9;

    // Same stages and the same "seconds with 6 decimals" format as the benchmark scripts.
    std::printf("  MST (boruvka_kdtree): %12.6f s\n", mst_seconds);
    std::printf("  single linkage tree : %12.6f s\n", single_linkage_seconds);
    std::printf("  condensed tree      : %12.6f s\n", condensed_tree_seconds);
    std::printf("  cluster extraction  : %12.6f s\n", extraction_seconds);
    std::printf("  full HDBSCAN        : %12.6f s\n",
                mst_seconds + single_linkage_seconds + condensed_tree_seconds + extraction_seconds);

    return predictions;
}

#endif  // defined(VERBOSE) && VERBOSE == true

}  // namespace ffcl
