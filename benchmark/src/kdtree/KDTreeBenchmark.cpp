#include "ffcl/benchmark/Cell.hpp"
#include "ffcl/benchmark/Dataset.hpp"
#include "ffcl/benchmark/Harness.hpp"
#include "ffcl/benchmark/Indexer.hpp"
#include "ffcl/benchmark/Params.hpp"

#include "ffcl/search/SingleTreeTraverser.hpp"
#include "ffcl/search/buffer/Unsorted.hpp"

#include <algorithm>
#include <cstddef>
#include <ostream>
#include <vector>

namespace ffcl::benchmark {

// KD-tree construction: the index over the full dataset, from the raw samples.
void run_build_cell(const Cell& cell, std::ostream& results) {
    for_each_cell_dataset(cell, [&](const Dataset& dataset) {
        with_configured_view_type(dataset.n_samples, dataset.n_features, [&]<typename Samples>() {
            auto measurement = measurement_for(cell, dataset, "tree_build", "tree=midpoint maximum-spread");

            measure_and_emit(results, measurement, [&] {
                auto indices = make_indices(dataset.n_samples);
                auto samples = dataset.data;
                auto indexer = make_indexer<Samples>(indices, samples, dataset.n_features, cell.leaf);
                (void)indexer;
            });
        });
    });
}

// k-nearest-neighbour queries: 1 000 query points against an already-built tree. The build is the
// stated exception to the cumulative rule, because a query row measures the query, not the index.
void run_knn_cell(const Cell& cell, std::ostream& results) {
    for_each_cell_dataset(cell, [&](const Dataset& dataset) {
        with_configured_view_type(dataset.n_samples, dataset.n_features, [&]<typename Samples>() {
            using IndexerType = IndexerFor<Samples>;

            const auto n_queries = std::min<std::size_t>(k_n_queries, dataset.n_samples);

            auto indices = make_indices(dataset.n_samples);
            auto samples = dataset.data;
            auto indexer = make_indexer<Samples>(indices, samples, dataset.n_features, cell.leaf);

            auto measurement = measurement_for(
                cell,
                dataset,
                "knn",
                "queries=" + std::to_string(n_queries) + " k=" + std::to_string(k_knn) + " from_built_tree=1");

            measure_and_emit(results, measurement, [&] {
                auto searcher = search::SingleTreeTraverser<IndexerType>(indexer);

                // One slot per query, so the queries can be spread over the threads without a lock.
                auto furthest_distances = std::vector<float>(n_queries);

#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
#pragma omp parallel for schedule(dynamic, 16)
#endif
                for (std::size_t query_index = 0; query_index < n_queries; ++query_index) {
                    auto buffer = searcher(search::buffer::Unsorted(searcher.features(query_index), k_knn));
                    furthest_distances[query_index] = buffer.furthest_distance();
                }
                (void)furthest_distances;
            });
        });
    });
}

}  // namespace ffcl::benchmark
