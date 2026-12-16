#include "ffcl/benchmark/Cell.hpp"
#include "ffcl/benchmark/Dataset.hpp"
#include "ffcl/benchmark/Harness.hpp"
#include "ffcl/benchmark/Indexer.hpp"
#include "ffcl/benchmark/Params.hpp"

#include "ffcl/kmeans/KMeans.hpp"

#include <cstddef>
#include <ostream>

namespace ffcl::benchmark {

// KMeans from the raw samples: no tree, so the leaf in the key is 0.
//
// kmeans++ draws its starting centroids from the hardware generator, so two identical runs move the
// row by 15 to 30% and a base-against-head ratio would be noise. FFCL_FIXED_INIT=1 starts every
// restart from the same samples instead; the CI benchmark sets it for exactly that reason.
void run_kmeans_cell(const Cell& cell, std::ostream& results) {
    for_each_cell_dataset(cell, [&](const Dataset& dataset) {
        auto measurement = measurement_for(cell,
                                           dataset,
                                           "full",
                                           "n_centroids=" + std::to_string(k_n_centroids) +
                                               (fixed_init_from_environment() ? " init=fixed" : " init=kmeans++"));

        measure_and_emit(results, measurement, [&] {
            auto kmeans = KMeans<float>(k_n_centroids);

            const auto centroids =
                fixed_init_from_environment()
                    ? kmeans.fit(dataset.data.begin(),
                                 dataset.data.end(),
                                 dataset.n_features,
                                 [](const auto& first, const auto& last, std::size_t n_features, std::size_t count) {
                                     return fixed_init_rows(first, last, n_features, count);
                                 })
                    : kmeans.fit(dataset.data.begin(), dataset.data.end(), dataset.n_features);
            (void)centroids;
        });
    });
}

}  // namespace ffcl::benchmark
