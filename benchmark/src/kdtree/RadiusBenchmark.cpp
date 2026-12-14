#include "ffcl/benchmark/Cell.hpp"
#include "ffcl/benchmark/Dataset.hpp"
#include "ffcl/benchmark/Harness.hpp"
#include "ffcl/benchmark/Indexer.hpp"
#include "ffcl/benchmark/Params.hpp"

#include "ffcl/datastruct/bounds/Ball.hpp"
#include "ffcl/search/SingleTreeTraverser.hpp"
#include "ffcl/search/buffer/Unsorted.hpp"

#include <algorithm>
#include <cstddef>
#include <numeric>
#include <ostream>
#include <vector>

namespace ffcl::benchmark {

// Radius search: 1 000 query points against an already-built tree, the primitive DBSCAN's tree path
// uses. Like kNN this is a query-only row, so the build is outside the timed region.
void run_radius_cell(const Cell& cell, std::ostream& results) {
    for_each_cell_dataset(cell, [&](const Dataset& dataset) {
        with_configured_view_type(dataset.n_samples, dataset.n_features, [&]<typename Samples>() {
            using IndexerType = IndexerFor<Samples>;

            const auto n_queries = std::min<std::size_t>(k_n_queries, dataset.n_samples);

            auto indices = make_indices(dataset.n_samples);
            auto samples = dataset.data;
            auto indexer = make_indexer<Samples>(indices, samples, dataset.n_features, cell.leaf);

            const auto searcher = search::SingleTreeTraverser<IndexerType>(indexer);

            // An untimed pass for the hit counts that make the row interpretable.
            auto hits = std::vector<std::size_t>(n_queries);

#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
#pragma omp parallel for schedule(dynamic, 16)
#endif
            for (std::size_t query_index = 0; query_index < n_queries; ++query_index) {
                auto buffer       = searcher(search::buffer::Unsorted(
                    datastruct::bounds::Ball(searcher.features(query_index), k_dbscan_radius)));
                hits[query_index] = buffer.size();
            }
            const auto total_hits = std::accumulate(hits.begin(), hits.end(), std::size_t{0});
            const auto mean_hits  = static_cast<double>(total_hits) / static_cast<double>(n_queries);

            auto measurement =
                measurement_for(cell,
                                dataset,
                                "radius",
                                "queries=" + std::to_string(n_queries) + " radius=" + std::to_string(k_dbscan_radius) +
                                    " mean_hits=" + std::to_string(mean_hits) + " from_built_tree=1");

            measure_and_emit(results, measurement, [&] {
                auto hit_counts = std::vector<std::size_t>(n_queries);

#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
#pragma omp parallel for schedule(dynamic, 16)
#endif
                for (std::size_t query_index = 0; query_index < n_queries; ++query_index) {
                    auto buffer             = searcher(search::buffer::Unsorted(
                        datastruct::bounds::Ball(searcher.features(query_index), k_dbscan_radius)));
                    hit_counts[query_index] = buffer.size();
                }
                (void)hit_counts;
            });
        });
    });
}

}  // namespace ffcl::benchmark
