#include "ffcl/benchmark/Dataset.hpp"
#include "ffcl/benchmark/Harness.hpp"
#include "ffcl/benchmark/Indexer.hpp"

#include "ffcl/dbscan/DBSCAN.hpp"

#include <cstddef>
#include <ostream>

namespace ffcl::benchmark {

void benchmark_dbscan(std::ostream& results, float radius, std::size_t min_samples) {
    for (const auto& name : all_dataset_names()) {
        const auto dataset    = load_dataset(name);
        const auto leaf_size  = ffcl_leaf_size_for(dataset.n_samples);
        const auto n_features = dataset.n_features;

        // the dataset viewed with the configured extents; a dataset that does not fit them writes no row
        with_configured_view_type(dataset.n_samples, n_features, [&]<typename Samples>() {
        using IndexerType = IndexerFor<Samples>;


        auto measurement  = Measurement{};
        measurement.library   = "ffcl";
        measurement.algorithm = "dbscan";
        measurement.stage     = "full";
        measurement.dataset   = name;
        measurement.n         = dataset.n_samples;
        measurement.leaf      = leaf_size;
        measurement.threads   = 1;
        measurement.note = "radius=" + std::to_string(radius) + " min_samples=" + std::to_string(min_samples);

        measure_and_emit(results, measurement, [&] {
            auto samples = dataset.data;

            auto dbscan = DBSCAN<IndexerType>();
            dbscan.set_options(typename DBSCAN<IndexerType>::Options().radius(radius).min_samples(min_samples));

            // The samples-first entry point builds the tree itself only when the grid cannot be used,
            // so the 2-D and 3-D rows no longer pay for a tree the grid never reads.
            const auto predictions = dbscan.predict(make_view<Samples>(samples, n_features),
                                                    make_indexer_options<Samples>(dataset.n_samples, leaf_size));
            (void)predictions;
        });
        });
    }
}

}  // namespace ffcl::benchmark
