#pragma once

#include "ffcl/common/Constraints.hpp"
#include "ffcl/common/Views.hpp"
#include "ffcl/datastruct/graph/spanning_tree/BoruvkasAlgorithm.hpp"
#include "ffcl/datastruct/tree/condensed_cluster_tree/CondensedClusterTree.hpp"
#include "ffcl/datastruct/tree/single_linkage_cluster_tree/SingleLinkageClusterTree.hpp"

#include "ffcl/search/Indexer.hpp"
#include "ffcl/search/Traverser.hpp"

#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdio>
#include <functional>
#include <memory>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace ffcl {

// `Indexer` is the structure the samples are indexed by (a `KDTree`). HDBSCAN needs the k-nearest search, so
// it models `knn_index`: a grid, which has no k-nearest search, fails here at compile time instead of falling
// back to something slow.
//
// `Traverser` is the traversal strategy over that indexer. It defaults to the dual-tree one, so the common
// case stays short — `HDBSCAN<TreeIndex>` — and the single-tree path is one template argument away:
// `HDBSCAN<TreeIndex, SingleTreeTraverser<TreeIndex>>`. The traverser is what needs tree structure, which is
// why it, and not `Indexer`, carries the `tree_indexer` requirement.
template <knn_index Indexer, search::traverser_of<Indexer> Traverser = search::DualTreeTraverser<Indexer>>
class HDBSCAN {
  public:
    using IndexerType   = Indexer;
    using TraverserType = Traverser;
    using IndexType     = typename Indexer::IndexType;
    using ValueType     = typename Indexer::DataType;

    static_assert(size_index<IndexType>, "HDBSCAN: the indexer's index type must be std::size_t.");
    static_assert(floating_feature_value<ValueType>,
                  "HDBSCAN: the samples must be floating point (mutual reachability distances, an infinity marker).");
    static_assert(floating_samples_view<typename Indexer::SamplesViewType>,
                  "HDBSCAN: the indexer's samples must be a samples view (rank-2 row-major ffcl::mdspan) of a floating "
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

        std::size_t k_nearest_neighbors_ = 1;
        std::size_t min_cluster_size_    = 5;
        // With allow_single_cluster, a hierarchy without a split that reaches min_cluster_size is one cluster in
        // both selection modes; the reference HDBSCAN returns all noise for it in the leaf mode.
        bool return_leaf_nodes_    = false;
        bool allow_single_cluster_ = true;
    };

  public:
    HDBSCAN() = default;

    HDBSCAN(const Options& options);

    HDBSCAN(const HDBSCAN&) = delete;

    HDBSCAN<Indexer, Traverser>& set_options(const Options& options);

    template <typename ForwardedIndexer>
    auto predict(ForwardedIndexer&& indexer) const requires knn_index<std::remove_cvref_t<ForwardedIndexer>>;

  private:
    template <typename ForwardedIndexer>
    auto predict_impl(ForwardedIndexer&& indexer) const requires knn_index<std::remove_cvref_t<ForwardedIndexer>>;

#if defined(VERBOSE) && VERBOSE == true
    // Same pipeline as `predict_impl` with a timer around every stage. Selected at compile time by
    // `predict`, so the timing code costs nothing when VERBOSE is disabled.
    template <typename ForwardedIndexer>
    auto predict_verbose(ForwardedIndexer&& indexer) const requires knn_index<std::remove_cvref_t<ForwardedIndexer>>;
#endif

    Options options_;
};

template <knn_index Indexer, search::traverser_of<Indexer> Traverser>
HDBSCAN<Indexer, Traverser>::HDBSCAN(const Options& options)
  : options_{options} {}

template <knn_index Indexer, search::traverser_of<Indexer> Traverser>
HDBSCAN<Indexer, Traverser>& HDBSCAN<Indexer, Traverser>::set_options(const Options& options) {
    options_ = options;
    return *this;
}

template <knn_index Indexer, search::traverser_of<Indexer> Traverser>
template <typename ForwardedIndexer>
auto HDBSCAN<Indexer, Traverser>::predict(
    ForwardedIndexer&& indexer) const requires knn_index<std::remove_cvref_t<ForwardedIndexer>> {
#if defined(VERBOSE) && VERBOSE == true
    return predict_verbose(std::forward<ForwardedIndexer>(indexer));
#else
    return predict_impl(std::forward<ForwardedIndexer>(indexer));
#endif
}

template <knn_index Indexer, search::traverser_of<Indexer> Traverser>
template <typename ForwardedIndexer>
auto HDBSCAN<Indexer, Traverser>::predict_impl(
    ForwardedIndexer&& indexer) const requires knn_index<std::remove_cvref_t<ForwardedIndexer>> {
    using BoruvkasAlgorithmType           = BoruvkasAlgorithm<Traverser>;
    using BoruvkasAlgorithmOptionsType    = typename BoruvkasAlgorithmType::Options;
    using CondensedClusterTreeType        = datastruct::CondensedClusterTree<IndexType, ValueType>;
    using CondensedClusterTreeOptionsType = typename CondensedClusterTreeType::Options;

    // An empty input has no hierarchy to build. Without this the Boruvka builder reserves for a tree over zero
    // samples and throws from `std::vector::reserve`.
    if (indexer.n_samples() == 0) {
        return std::vector<IndexType>{};
    }

    const auto boruvkas_algorithm =
        BoruvkasAlgorithmType(BoruvkasAlgorithmOptionsType().k_nearest_neighbors(options_.k_nearest_neighbors_));

    // the dual-tree traverser takes the dual-tree path, the single-tree one the sequential path
    const auto minimum_spanning_tree = [&] {
        if constexpr (search::dual_traverser<Traverser>) {
            return boruvkas_algorithm.make_tree_2(std::forward<ForwardedIndexer>(indexer));
        } else {
            return boruvkas_algorithm.make_tree(std::forward<ForwardedIndexer>(indexer));
        }
    }();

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

template <knn_index Indexer, search::traverser_of<Indexer> Traverser>
template <typename ForwardedIndexer>
auto HDBSCAN<Indexer, Traverser>::predict_verbose(
    ForwardedIndexer&& indexer) const requires knn_index<std::remove_cvref_t<ForwardedIndexer>> {
    using BoruvkasAlgorithmType           = BoruvkasAlgorithm<Traverser>;
    using BoruvkasAlgorithmOptionsType    = typename BoruvkasAlgorithmType::Options;
    using CondensedClusterTreeType        = datastruct::CondensedClusterTree<IndexType, ValueType>;
    using CondensedClusterTreeOptionsType = typename CondensedClusterTreeType::Options;

    if (indexer.n_samples() == 0) {
        return std::vector<IndexType>{};
    }

    const auto boruvkas_algorithm =
        BoruvkasAlgorithmType(BoruvkasAlgorithmOptionsType().k_nearest_neighbors(options_.k_nearest_neighbors_));

    ffcl::common::Timer<ffcl::common::Nanoseconds> timer;

    // --- minimum spanning tree -------------------------------------------------
    timer.reset();

    // the dual-tree traverser takes the dual-tree path, the single-tree one the sequential path
    const auto minimum_spanning_tree = [&] {
        if constexpr (search::dual_traverser<Traverser>) {
            return boruvkas_algorithm.make_tree_2(std::forward<ForwardedIndexer>(indexer));
        } else {
            return boruvkas_algorithm.make_tree(std::forward<ForwardedIndexer>(indexer));
        }
    }();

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
