#include "ffcl/benchmark/Cell.hpp"
#include "ffcl/benchmark/Dataset.hpp"
#include "ffcl/benchmark/Harness.hpp"
#include "ffcl/benchmark/Indexer.hpp"
#include "ffcl/benchmark/Params.hpp"

#include "ffcl/datastruct/graph/spanning_tree/BoruvkasAlgorithm.hpp"
#include "ffcl/datastruct/tree/condensed_cluster_tree/CondensedClusterTree.hpp"
#include "ffcl/datastruct/tree/single_linkage_cluster_tree/SingleLinkageClusterTree.hpp"
#include "ffcl/hdbscan/HDBSCAN.hpp"

#include <cstddef>
#include <ostream>
#include <utility>

namespace ffcl::benchmark {

namespace {

// The stages are cumulative: every row is timed from the raw samples to its own result, so the
// dendrogram row includes the index build, the core distances and Boruvka, and the condensed row
// includes the single-linkage tree as well. That is the same rule the reference adapters follow,
// which is what makes the rows comparable.
//
// `UpTo` is how far the pipeline runs: 1 = single-linkage tree, 2 = condensed tree.
template <int UpTo, typename Samples>
void run_tree_stage(const Cell& cell, const Dataset& dataset, std::ostream& results) {
    using IndexerType = IndexerFor<Samples>;

    using IndexType = typename IndexerType::IndexType;
    using ValueType = typename IndexerType::DataType;

    using SingleLinkageClusterTreeType = datastruct::SingleLinkageClusterTree<IndexType, ValueType>;
    using CondensedClusterTreeType     = datastruct::CondensedClusterTree<IndexType, ValueType>;
    using CondensedClusterTreeOptions  = typename CondensedClusterTreeType::Options;

    const auto stage       = UpTo == 1 ? "dendrogram" : "condensed";
    auto       measurement = measurement_for(cell,
                                             dataset,
                                             stage,
                                             "k_nearest_neighbors=" + std::to_string(cell.k) +
                                                 " min_cluster_size=" + std::to_string(k_min_cluster_size) +
                                                 " includes=build+core_distances+boruvka+single_linkage" +
                                                 (UpTo == 2 ? std::string{"+condensed"} : std::string{}));

    measure_and_emit(results, measurement, [&] {
        auto indices = make_indices(dataset.n_samples);
        auto samples = dataset.data;
        auto indexer = make_indexer<Samples>(indices, samples, dataset.n_features, cell.leaf);

        auto boruvkas_algorithm = BoruvkasAlgorithm<search::DualTreeTraverser<IndexerType>>();
        boruvkas_algorithm.set_options(
            typename BoruvkasAlgorithm<search::DualTreeTraverser<IndexerType>>::Options().k_nearest_neighbors(cell.k));

        const auto mst = boruvkas_algorithm.make_tree_2(std::move(indexer));

        const auto single_linkage_cluster_tree = SingleLinkageClusterTreeType(mst);

        if constexpr (UpTo == 1) {
            (void)single_linkage_cluster_tree;
        } else {
            const auto condensed_cluster_tree = CondensedClusterTreeType(
                single_linkage_cluster_tree.root(),
                CondensedClusterTreeOptions().min_cluster_size(k_min_cluster_size).allow_single_cluster(true));
            (void)condensed_cluster_tree;
        }
    });
}

}  // namespace

// Single-linkage dendrogram, from the raw samples.
void run_dendrogram_cell(const Cell& cell, std::ostream& results) {
    for_each_cell_dataset(cell, [&](const Dataset& dataset) {
        with_configured_view_type(dataset.n_samples, dataset.n_features, [&]<typename Samples>() {
            run_tree_stage<1, Samples>(cell, dataset, results);
        });
    });
}

// Condensed cluster tree, from the raw samples.
void run_condensed_cell(const Cell& cell, std::ostream& results) {
    for_each_cell_dataset(cell, [&](const Dataset& dataset) {
        with_configured_view_type(dataset.n_samples, dataset.n_features, [&]<typename Samples>() {
            run_tree_stage<2, Samples>(cell, dataset, results);
        });
    });
}

// Full HDBSCAN: build + core distances + Boruvka + single linkage + condensed tree + flat cluster
// extraction, through the public predict() path.
void run_hdbscan_cell(const Cell& cell, std::ostream& results) {
    for_each_cell_dataset(cell, [&](const Dataset& dataset) {
        with_configured_view_type(dataset.n_samples, dataset.n_features, [&]<typename Samples>() {
            using IndexerType = IndexerFor<Samples>;

            auto measurement =
                measurement_for(cell,
                                dataset,
                                "full",
                                "k_nearest_neighbors=" + std::to_string(cell.k) +
                                    " min_cluster_size=" + std::to_string(k_min_cluster_size) +
                                    " includes=build+core_distances+boruvka+single_linkage+condensed+extraction");

            measure_and_emit(results, measurement, [&] {
                auto indices = make_indices(dataset.n_samples);
                auto samples = dataset.data;
                auto indexer = make_indexer<Samples>(indices, samples, dataset.n_features, cell.leaf);

                auto hdbscan = HDBSCAN<IndexerType>();
                hdbscan.set_options(typename HDBSCAN<IndexerType>::Options()
                                        .k_nearest_neighbors(cell.k)
                                        .min_cluster_size(k_min_cluster_size)
                                        .allow_single_cluster(true));

                const auto predictions = hdbscan.predict(std::move(indexer));
                (void)predictions;
            });
        });
    });
}

}  // namespace ffcl::benchmark
