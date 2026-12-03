#include "ffcl/benchmark/Dataset.hpp"
#include "ffcl/benchmark/Harness.hpp"
#include "ffcl/benchmark/Indexer.hpp"

#include "ffcl/kmedoids/KMedoids.hpp"

#include <cstddef>
#include <ostream>

namespace ffcl::benchmark {

void benchmark_kmedoids(std::ostream& results, std::size_t n_medoids) {
    for (const auto& name : all_dataset_names()) {
        const auto dataset = load_dataset(name);

        // the dataset viewed with the configured extents; a dataset that does not fit them writes no row
        with_configured_view_type(dataset.n_samples, dataset.n_features, [&]<typename Samples>() {

        auto measurement  = Measurement{};
        measurement.library   = "ffcl";
        measurement.algorithm = "kmedoids";
        measurement.stage     = "full";
        measurement.dataset   = name;
        measurement.n         = dataset.n_samples;
        measurement.leaf      = 0;
        measurement.threads   = 1;
        measurement.note      = "n_medoids=" + std::to_string(n_medoids) + " algorithm=FasterPAM";

        measure_and_emit(results, measurement, [&] {
            auto kmedoids = KMedoids<float>(n_medoids);

            const auto medoids = kmedoids.fit(make_const_view<Samples>(dataset.data, dataset.n_features));
            (void)medoids;
        });
        });
    }
}

}  // namespace ffcl::benchmark
