#include "ffcl/benchmark/Cell.hpp"
#include "ffcl/benchmark/Dataset.hpp"
#include "ffcl/benchmark/Harness.hpp"
#include "ffcl/benchmark/Indexer.hpp"
#include "ffcl/benchmark/Params.hpp"

#include "ffcl/kmedoids/KMedoids.hpp"

#include <cstddef>
#include <optional>
#include <ostream>

namespace ffcl::benchmark {

// KMedoids from the raw samples: no tree, so the leaf in the key is 0.
//
// The starting medoids are drawn from the hardware generator, so two identical runs move the row by
// 15 to 30% and a base-against-head ratio would be noise. FFCL_FIXED_INIT=1 starts from the same
// samples instead; the CI benchmark sets it for exactly that reason.
void run_kmedoids_cell(const Cell& cell, std::ostream& results) {
    for_each_cell_dataset(cell, [&](const Dataset& dataset) {
        auto measurement = measurement_for(cell,
                                           dataset,
                                           "full",
                                           "n_medoids=" + std::to_string(k_n_medoids) + " algorithm=FasterPAM" +
                                               (fixed_init_from_environment() ? " init=fixed" : " init=random"));

        measure_and_emit(results, measurement, [&] {
            // KMedoids is neither copyable nor movable, so the two starts are built in place.
            auto kmedoids = fixed_init_from_environment()
                                ? std::optional<KMedoids<float>>(std::in_place,
                                                                 k_n_medoids,
                                                                 fixed_init_indices(k_n_medoids, dataset.n_samples))
                                : std::optional<KMedoids<float>>(std::in_place, k_n_medoids);

            const auto medoids = kmedoids->fit(dataset.data.begin(), dataset.data.end(), dataset.n_features);
            (void)medoids;
        });
    });
}

}  // namespace ffcl::benchmark
