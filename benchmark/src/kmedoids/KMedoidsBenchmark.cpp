#include "ffcl/benchmark/Cell.hpp"
#include "ffcl/benchmark/Dataset.hpp"
#include "ffcl/benchmark/Harness.hpp"
#include "ffcl/benchmark/Indexer.hpp"
#include "ffcl/benchmark/Params.hpp"

#include "ffcl/kmedoids/KMedoids.hpp"

#include <cstddef>
#include <ostream>

namespace ffcl::benchmark {

// KMedoids from the raw samples: no tree, so the leaf in the key is 0.
void run_kmedoids_cell(const Cell& cell, std::ostream& results) {
    for_each_cell_dataset(cell, [&](const Dataset& dataset) {
        with_configured_view_type(dataset.n_samples, dataset.n_features, [&]<typename Samples>() {
            auto measurement = measurement_for(cell,
                                               dataset,
                                               "full",
                                               "n_medoids=" + std::to_string(k_n_medoids) + " algorithm=FasterPAM");

            measure_and_emit(results, measurement, [&] {
                auto kmedoids = KMedoids<float>(k_n_medoids);

                const auto medoids = kmedoids.fit(make_const_view<Samples>(dataset.data, dataset.n_features));
                (void)medoids;
            });
        });
    });
}

}  // namespace ffcl::benchmark
