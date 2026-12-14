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

#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
#include <omp.h>
#endif

namespace ffcl::benchmark {

// Radius search: 1 000 query points against an already-built tree, the primitive DBSCAN's tree path
// uses. Like kNN this is a query-only row, so the build is outside the timed region.
void run_radius_cell(const Cell& cell, std::ostream& results) {
    for_each_cell_dataset(cell, [&](const Dataset& dataset) {
        const auto n_queries = std::min<std::size_t>(k_n_queries, dataset.n_samples);

        auto indices = make_indices(dataset.n_samples);
        auto samples = dataset.data;
        auto indexer = make_indexer(indices, samples, dataset.n_features, cell.leaf);

        auto searcher = search::SingleTreeTraverser<IndexerType>(indexer);

        // An untimed pass for the hit counts that make the row interpretable. The buffer includes the
        // query sample itself (distance zero is inside the ball), which is also what the references
        // return.
        auto hits = std::vector<std::size_t>(n_queries);

#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
#pragma omp parallel for schedule(dynamic, 16)
#endif
        for (std::size_t query_index = 0; query_index < n_queries; ++query_index) {
            auto ball_view    = datastruct::bounds::BallView(searcher.features_range_first(query_index),
                                                             searcher.features_range_last(query_index),
                                                             k_dbscan_radius);
            auto buffer       = searcher(search::buffer::Unsorted(std::move(ball_view)));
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
                auto ball_view          = datastruct::bounds::BallView(searcher.features_range_first(query_index),
                                                                       searcher.features_range_last(query_index),
                                                                       k_dbscan_radius);
                auto buffer             = searcher(search::buffer::Unsorted(std::move(ball_view)));
                hit_counts[query_index] = buffer.size();
            }
            (void)hit_counts;
        });
    });
}

}  // namespace ffcl::benchmark
