#include "ffcl/benchmark/Dataset.hpp"
#include "ffcl/benchmark/Harness.hpp"

#include "ffcl/kmeans/KMeans.hpp"
#include "ffcl/kmeans/KMeansPlusPlus.hpp"
#include "ffcl/kmeans/KMeansUtils.hpp"

#include <cstddef>
#include <ostream>
#include <string>
#include <vector>

namespace ffcl::benchmark {

namespace {

auto base_measurement(const std::string& name, const Dataset& dataset, std::size_t n_centroids, bool fixed_init)
    -> Measurement {
    auto measurement      = Measurement{};
    measurement.library   = "ffcl";
    measurement.algorithm = "kmeans";
    measurement.dataset   = name;
    measurement.n         = dataset.n_samples;
    measurement.leaf      = 0;  // KMeans does not use a KDTree
    measurement.threads   = current_threads();
    measurement.note      = "n_centroids=" + std::to_string(n_centroids) +
                       (fixed_init ? " init=fixed" : " init=kmeans++");

    return measurement;
}

auto fixed_centroids(std::size_t n_centroids, const Dataset& dataset) -> std::vector<float> {
    auto centroids = std::vector<float>{};

    for (const auto index : fixed_init_indices(n_centroids, dataset.n_samples)) {
        for (std::size_t feature = 0; feature < dataset.n_features; ++feature) {
            centroids.push_back(dataset.data[index * dataset.n_features + feature]);
        }
    }
    return centroids;
}

}  // namespace

// KMeans seeds k-means++ from the hardware generator, so two identical runs pick different starting
// centroids and the row moves by 15 to 30%. FFCL_FIXED_INIT=1 replaces the seeding with a fixed set of
// sample positions, which is what makes a before/after comparison of the fit meaningful.
void benchmark_kmeans(std::ostream& results, std::size_t n_centroids) {
    const bool fixed_init = fixed_init_from_environment();

    for (const auto& name : all_dataset_names()) {
        const auto dataset = load_dataset(name);

        auto base      = base_measurement(name, dataset, n_centroids, fixed_init);
        base.algorithm = "kmeans";

        // --- k-means++ seeding on its own -------------------------------------
        // The full fit below starts from fixed centroids when FFCL_FIXED_INIT is set, so the seeding is
        // measured separately: it is the part that runs on one thread while the rest of the fit runs on
        // all of them.
        {
            auto measurement  = base;
            measurement.stage = "seed";

            measure_and_emit(results, measurement, [&] {
                const auto centroids =
                    kmeansplusplus::make_centroids(dataset.data.begin(), dataset.data.end(), dataset.n_features,
                                                   n_centroids);
                (void)centroids;
            });
        }
        // --- whole fit ---------------------------------------------------------
        {
            auto measurement  = base;
            measurement.stage = "full";

            measure_and_emit(results, measurement, [&] {
                auto kmeans = fixed_init ? KMeans<float>(n_centroids, fixed_centroids(n_centroids, dataset))
                                         : KMeans<float>(n_centroids);

                const auto centroids = kmeans.fit(dataset.data.begin(), dataset.data.end(), dataset.n_features);
                (void)centroids;
            });
        }
    }
}

}  // namespace ffcl::benchmark
