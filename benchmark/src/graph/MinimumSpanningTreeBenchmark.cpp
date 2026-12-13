#include "ffcl/benchmark/Cell.hpp"
#include "ffcl/benchmark/Dataset.hpp"
#include "ffcl/benchmark/Harness.hpp"
#include "ffcl/benchmark/Indexer.hpp"

#include "ffcl/datastruct/graph/spanning_tree/BoruvkasAlgorithm.hpp"

#include <cstddef>
#include <ostream>
#include <type_traits>
#include <utility>

namespace ffcl::benchmark {

namespace {

// Boruvka from the raw samples: index build + core distances + the traversal. `use_dual_tree`
// selects the dual-tree step (`make_tree_2`, what HDBSCAN uses) or the single-tree one
// (`make_tree`).
template <bool UseDualTree>
void run_boruvka_cell(const Cell& cell, std::ostream& results) {
    for_each_cell_dataset(cell, [&](const Dataset& dataset) {
        with_configured_view_type(dataset.n_samples, dataset.n_features, [&]<typename Samples>() {
            using IndexerType = IndexerFor<Samples>;

            auto measurement = measurement_for(
                cell,
                dataset,
                UseDualTree ? "dual_tree" : "single_tree",
                "k_nearest_neighbors=" + std::to_string(cell.k) + " includes=build+core_distances+boruvka");

            measure_and_emit(results, measurement, [&] {
                auto indices = make_indices(dataset.n_samples);
                auto samples = dataset.data;
                auto indexer = make_indexer<Samples>(indices, samples, dataset.n_features, cell.leaf);

                // the strategy is one template argument
                using TraverserType = std::conditional_t<UseDualTree,
                                                         search::DualTreeTraverser<IndexerType>,
                                                         search::SingleTreeTraverser<IndexerType>>;

                auto boruvkas_algorithm = BoruvkasAlgorithm<TraverserType>();
                boruvkas_algorithm.set_options(
                    typename BoruvkasAlgorithm<TraverserType>::Options().k_nearest_neighbors(cell.k));

                const auto mst = [&] {
                    if constexpr (UseDualTree) {
                        return boruvkas_algorithm.make_tree_2(std::move(indexer));
                    } else {
                        return boruvkas_algorithm.make_tree(std::move(indexer));
                    }
                }();
                (void)mst;
            });
        });
    });
}

}  // namespace

void run_mst_cell(const Cell& cell, std::ostream& results) {
    run_boruvka_cell<true>(cell, results);
}

void run_mst_single_cell(const Cell& cell, std::ostream& results) {
    run_boruvka_cell<false>(cell, results);
}

}  // namespace ffcl::benchmark
