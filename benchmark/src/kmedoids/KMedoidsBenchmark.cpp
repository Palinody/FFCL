#include "ffcl/benchmark/Dataset.hpp"
#include "ffcl/benchmark/Harness.hpp"

#include "ffcl/kmedoids/KMedoids.hpp"

#include <cstddef>
#include <cstdlib>
#include <ostream>
#include <string>
#include <vector>

namespace ffcl::benchmark {

namespace {

// FFCL_KMEDOIDS_MAX_ITER caps the swap passes. The default of the library is 100, which a 10 000-sample
// dataset does not always reach, so the cap is only recorded when it is set.
auto max_iter_from_environment() -> std::size_t {
    if (const auto* value = std::getenv("FFCL_KMEDOIDS_MAX_ITER")) {
        return std::stoul(value);
    }
    return 100;
}

}  // namespace

// FasterPAM on the precomputed square distance matrix. The matrix is 400 MB at 10 000 samples and the
// swap passes cost seconds each, so this is the one workload of the matrix that needs a budget: the rows
// are measured with FFCL_FIXED_INIT=1 (a fixed starting set of medoids, so two builds are comparable) and
// with FFCL_TRIES=1 unless the caller says otherwise.
void benchmark_kmedoids(std::ostream& results, std::size_t n_medoids) {
    const bool        fixed_init = fixed_init_from_environment();
    const std::size_t max_iter   = max_iter_from_environment();

    for (const auto& name : all_dataset_names()) {
        const auto dataset = load_dataset(name);

        auto measurement  = Measurement{};
        measurement.library   = "ffcl";
        measurement.algorithm = "kmedoids";
        measurement.stage     = "full";
        measurement.dataset   = name;
        measurement.n         = dataset.n_samples;
        measurement.leaf      = 0;
        measurement.threads   = current_threads();
        measurement.note      = "n_medoids=" + std::to_string(n_medoids) + " algorithm=FasterPAM max_iter=" +
                           std::to_string(max_iter) + (fixed_init ? " init=fixed" : " init=random");

        measure_and_emit(results, measurement, [&] {
            auto kmedoids = fixed_init
                                ? KMedoids<float>(n_medoids, fixed_init_indices(n_medoids, dataset.n_samples))
                                : KMedoids<float>(n_medoids);
            kmedoids.set_options(typename KMedoids<float>::Options().max_iter(max_iter));

            const auto medoids = kmedoids.fit(dataset.data.begin(), dataset.data.end(), dataset.n_features);
            (void)medoids;
        });
    }
}

}  // namespace ffcl::benchmark
