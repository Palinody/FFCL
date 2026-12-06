#include "ffcl/benchmark/Dataset.hpp"
#include "ffcl/benchmark/Harness.hpp"
#include "ffcl/benchmark/Indexer.hpp"

#include "ffcl/datastruct/graph/spanning_tree/BoruvkasAlgorithm.hpp"
#include "ffcl/datastruct/tree/condensed_cluster_tree/CondensedClusterTree.hpp"
#include "ffcl/datastruct/tree/single_linkage_cluster_tree/SingleLinkageClusterTree.hpp"
#include "ffcl/hdbscan/HDBSCAN.hpp"

#include <cstddef>
#include <ostream>

namespace ffcl::benchmark {

// The HDBSCAN stages are reported separately because the MST dominates FFCL's own time and a single
// number would hide where it goes: "tree_build" is the KDTree, "mst" is Boruvka, "full" is the whole
// predict() path.
void benchmark_hdbscan(std::ostream& results, std::size_t k_nearest_neighbors, std::size_t min_cluster_size) {
    for (const auto& name : all_dataset_names()) {
        const auto dataset    = load_dataset(name);
        const auto leaf_size  = ffcl_leaf_size_for(dataset.n_samples);
        const auto n_features = dataset.n_features;

        // the dataset viewed with the configured extents; a dataset that does not fit them writes no row
        with_configured_view_type(dataset.n_samples, n_features, [&]<typename Samples>() {
        using IndexerType = IndexerFor<Samples>;


        auto base = Measurement{};
        base.library   = "ffcl";
        base.algorithm = "hdbscan";
        base.dataset   = name;
        base.n         = dataset.n_samples;
        base.leaf      = leaf_size;
        base.threads   = 1;
        base.note      = "k_nearest_neighbors=" + std::to_string(k_nearest_neighbors) +
                    " min_cluster_size=" + std::to_string(min_cluster_size);

        // --- index build ----------------------------------------------------
        {
            auto measurement  = base;
            measurement.stage = "tree_build";

            measure_and_emit(results, measurement, [&] {
                auto indices = make_indices(dataset.n_samples);
                auto samples = dataset.data;
                auto indexer = make_indexer<Samples>(indices, samples, n_features, leaf_size);
                (void)indexer;
            });
        }
        // --- minimum spanning tree ------------------------------------------
        {
            auto measurement  = base;
            measurement.stage = "mst";

            measure_and_emit(results, measurement, [&] {
                auto indices = make_indices(dataset.n_samples);
                auto samples = dataset.data;
                auto indexer = make_indexer<Samples>(indices, samples, n_features, leaf_size);

                auto boruvkas_algorithm = BoruvkasAlgorithm<IndexerType>();
                boruvkas_algorithm.set_options(
                    typename BoruvkasAlgorithm<IndexerType>::Options().k_nearest_neighbors(k_nearest_neighbors));

                const auto mst = boruvkas_algorithm.make_tree_2(std::move(indexer));
                (void)mst;
            });
        }
        // --- full pipeline ---------------------------------------------------
        {
            auto measurement  = base;
            measurement.stage = "full";

            measure_and_emit(results, measurement, [&] {
                auto indices = make_indices(dataset.n_samples);
                auto samples = dataset.data;
                auto indexer = make_indexer<Samples>(indices, samples, n_features, leaf_size);

                auto hdbscan = HDBSCAN<IndexerType>();
                hdbscan.set_options(typename HDBSCAN<IndexerType>::Options()
                                        .k_nearest_neighbors(k_nearest_neighbors)
                                        .min_cluster_size(min_cluster_size)
                                        .allow_single_cluster(true));

                const auto predictions = hdbscan.predict(std::move(indexer));
                (void)predictions;
            });
        }
        });
    }
}

// The two stages between the MST and the flat labels, measured on a precomputed MST so that they are
// the like-for-like comparison with ArborX's and pargeo's `dendrogram` rows:
//
//   dendrogram  the SingleLinkageClusterTree built from the MST (the sort and the merge tree)
//   condensed   the CondensedClusterTree built from that single linkage tree
//
// The MST is built once, outside every timed region, exactly as the reference adapters do. `full`
// above still times the whole pipeline.
void benchmark_hdbscan_stages(std::ostream& results, std::size_t k_nearest_neighbors, std::size_t min_cluster_size) {
    for (const auto& name : all_dataset_names()) {
        const auto dataset    = load_dataset(name);
        const auto leaf_size  = ffcl_leaf_size_for(dataset.n_samples);
        const auto n_features = dataset.n_features;

        with_configured_view_type(dataset.n_samples, n_features, [&]<typename Samples>() {
        using IndexerType = IndexerFor<Samples>;

        using IndexType = typename IndexerType::IndexType;
        using ValueType = typename IndexerType::DataType;

        using SingleLinkageClusterTreeType = datastruct::SingleLinkageClusterTree<IndexType, ValueType>;
        using CondensedClusterTreeType      = datastruct::CondensedClusterTree<IndexType, ValueType>;
        using CondensedClusterTreeOptions   = typename CondensedClusterTreeType::Options;

        auto base = Measurement{};
        base.library   = "ffcl";
        base.algorithm = "hdbscan";
        base.dataset   = name;
        base.n         = dataset.n_samples;
        base.leaf      = leaf_size;
        base.threads   = 1;
        base.note      = "k_nearest_neighbors=" + std::to_string(k_nearest_neighbors) +
                    " min_cluster_size=" + std::to_string(min_cluster_size);

        auto indices = make_indices(dataset.n_samples);
        auto samples = dataset.data;
        auto indexer = make_indexer<Samples>(indices, samples, n_features, leaf_size);

        auto boruvkas_algorithm = BoruvkasAlgorithm<IndexerType>();
        boruvkas_algorithm.set_options(
            typename BoruvkasAlgorithm<IndexerType>::Options().k_nearest_neighbors(k_nearest_neighbors));

        // precomputed, untimed: the rows below measure only the tree construction
        const auto mst = boruvkas_algorithm.make_tree_2(std::move(indexer));

        // --- single linkage dendrogram --------------------------------------
        {
            auto measurement  = base;
            measurement.stage = "dendrogram";
            measurement.note += " from_precomputed_mst=1";

            measure_and_emit(results, measurement, [&] {
                const auto single_linkage_cluster_tree = SingleLinkageClusterTreeType(mst);
                (void)single_linkage_cluster_tree;
            });
        }
        // --- condensed cluster tree -----------------------------------------
        {
            // built once, untimed: the condensed stage starts from the single linkage tree
            const auto single_linkage_cluster_tree = SingleLinkageClusterTreeType(mst);
            const auto single_linkage_root         = single_linkage_cluster_tree.root();

            auto measurement  = base;
            measurement.stage = "condensed";
            measurement.note += " from_precomputed_single_linkage=1";

            measure_and_emit(results, measurement, [&] {
                const auto condensed_cluster_tree = CondensedClusterTreeType(
                    single_linkage_root,
                    CondensedClusterTreeOptions()
                        .min_cluster_size(min_cluster_size)
                        .allow_single_cluster(true));
                (void)condensed_cluster_tree;
            });
        }
        });
    }
}

}  // namespace ffcl::benchmark
