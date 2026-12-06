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
void run_kmeans_cell(const Cell& cell, std::ostream& results) {
    for_each_cell_dataset(cell, [&](const Dataset& dataset) {
        auto measurement = measurement_for(cell, dataset, "full",
                                          "n_centroids=" + std::to_string(k_n_centroids) + " init=kmeans++");

        measure_and_emit(results, measurement, [&] {
            auto kmeans = KMeans<float>(k_n_centroids);

            const auto centroids = kmeans.fit(dataset.data.begin(), dataset.data.end(), dataset.n_features);
            (void)centroids;
        });
    });
}

}  // namespace ffcl::benchmark
