#include "ffcl/benchmark/Dataset.hpp"
#include "ffcl/benchmark/Harness.hpp"
#include "ffcl/benchmark/Indexer.hpp"

#include "ffcl/datastruct/bounds/Ball.hpp"
#include "ffcl/search/Search.hpp"
#include "ffcl/search/buffer/Unsorted.hpp"

#include <algorithm>
#include <cstddef>
#include <numeric>
#include <ostream>
#include <vector>

#if defined(_OPENMP) && THREADS_ENABLED == true
#include <omp.h>
#endif

namespace ffcl::benchmark {

// Radius search: the first `k_n_queries` samples are the queries, searched against the whole dataset
// with a fixed `radius`. This is the primitive DBSCAN's tree path uses, so it goes through the same
// `Searcher` + `Ball` + `Unsorted` buffer. The index build is outside the timed region, like the kNN
// row and the reference radius rows.
//
// A radius query costs what its neighbourhood costs, so the note carries the mean number of hits per
// query. The reference libraries use the same radius, so the counts should agree.
void benchmark_radius(std::ostream& results, std::size_t k_n_queries, float radius) {
    for (const auto& name : all_dataset_names()) {
        const auto dataset    = load_dataset(name);
        const auto leaf_size  = ffcl_leaf_size_for(dataset.n_samples);
        const auto n_features = dataset.n_features;

        // the dataset viewed with the configured extents; a dataset that does not fit them writes no row
        with_configured_view_type(dataset.n_samples, n_features, [&]<typename Samples>() {
            using IndexerType = IndexerFor<Samples>;

            const auto n_queries = std::min(k_n_queries, dataset.n_samples);

            auto indices = make_indices(dataset.n_samples);
            auto samples = dataset.data;
            auto indexer = make_indexer<Samples>(indices, samples, n_features, leaf_size);

            const auto searcher = search::Searcher<IndexerType>(indexer);

            // An untimed pass for the hit counts that make the row interpretable. The buffer includes the
            // query sample itself (distance zero is inside the ball), which is also what the references
            // return.
            auto hits = std::vector<std::size_t>(n_queries);

#if defined(_OPENMP) && THREADS_ENABLED == true
#pragma omp parallel for schedule(dynamic, 16)
#endif
            for (std::size_t query_index = 0; query_index < n_queries; ++query_index) {
                auto buffer = searcher(
                    search::buffer::Unsorted(datastruct::bounds::Ball(searcher.features(query_index), radius)));
                hits[query_index] = buffer.size();
            }
            const auto total_hits = std::accumulate(hits.begin(), hits.end(), std::size_t{0});
            const auto mean_hits  = static_cast<double>(total_hits) / static_cast<double>(n_queries);

            auto measurement      = Measurement{};
            measurement.library   = "ffcl";
            measurement.algorithm = "kdtree";
            measurement.stage     = "radius";
            measurement.dataset   = name;
            measurement.n         = dataset.n_samples;
            measurement.leaf      = leaf_size;
#if defined(_OPENMP) && THREADS_ENABLED == true
            // the queries below really run on every thread, so the row records the thread count it used
            measurement.threads = static_cast<std::size_t>(omp_get_max_threads());
#else
        measurement.threads = 1;
#endif
            measurement.note = "queries=" + std::to_string(n_queries) + " radius=" + std::to_string(radius) +
                               " mean_hits=" + std::to_string(mean_hits);

            measure_and_emit(results, measurement, [&] {
                auto hit_counts = std::vector<std::size_t>(n_queries);

#if defined(_OPENMP) && THREADS_ENABLED == true
                // the searcher only reads the tree, so every thread can traverse it at the same time
#pragma omp parallel for schedule(dynamic, 16)
#endif
                for (std::size_t query_index = 0; query_index < n_queries; ++query_index) {
                    auto buffer = searcher(
                        search::buffer::Unsorted(datastruct::bounds::Ball(searcher.features(query_index), radius)));
                    hit_counts[query_index] = buffer.size();
                }
                (void)hit_counts;
            });
        });
    }
}

}  // namespace ffcl::benchmark
