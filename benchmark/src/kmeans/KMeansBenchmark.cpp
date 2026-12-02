#include "ffcl/benchmark/Dataset.hpp"
#include "ffcl/benchmark/Harness.hpp"

#include "ffcl/kmeans/KMeans.hpp"
#include "ffcl/kmeans/KMeansUtils.hpp"

#include <cstddef>
#include <ostream>

namespace ffcl::benchmark {

// KMeans seeds k-means++ from the hardware generator, so two identical runs pick different starting
// centroids and the row moves by 15 to 30%. FFCL_FIXED_INIT=1 replaces the seeding with a fixed set of
// sample positions, which is what makes a before/after comparison of this row meaningful.
void benchmark_kmeans(std::ostream& results, std::size_t n_centroids) {
    const bool fixed_init = fixed_init_from_environment();

    for (const auto& name : all_dataset_names()) {
        const auto dataset = load_dataset(name);

        auto measurement  = Measurement{};
        measurement.library   = "ffcl";
        measurement.algorithm = "kmeans";
        measurement.stage     = "full";
        measurement.dataset   = name;
        measurement.n         = dataset.n_samples;
        measurement.leaf      = 0;  // KMeans does not use a KDTree
        measurement.threads   = current_threads();
        measurement.note      = "n_centroids=" + std::to_string(n_centroids) +
                           (fixed_init ? " init=fixed" : " init=kmeans++");

        measure_and_emit(results, measurement, [&] {
            auto kmeans = fixed_init ? KMeans<float>(n_centroids,
                                                     [&] {
                                                         auto centroids = std::vector<float>{};
                                                         for (const auto index :
                                                              fixed_init_indices(n_centroids, dataset.n_samples)) {
                                                             for (std::size_t feature = 0;
                                                                  feature < dataset.n_features;
                                                                  ++feature) {
                                                                 centroids.push_back(
                                                                     dataset.data[index * dataset.n_features + feature]);
                                                             }
                                                         }
                                                         return centroids;
                                                     }())
                                      : KMeans<float>(n_centroids);

            const auto centroids = kmeans.fit(dataset.data.begin(), dataset.data.end(), dataset.n_features);
            (void)centroids;
        });
    }
}

}  // namespace ffcl::benchmark
