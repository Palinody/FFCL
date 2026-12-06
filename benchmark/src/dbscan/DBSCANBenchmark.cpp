#include "ffcl/benchmark/Cell.hpp"
#include "ffcl/benchmark/Dataset.hpp"
#include "ffcl/benchmark/Harness.hpp"
#include "ffcl/benchmark/Indexer.hpp"
#include "ffcl/benchmark/Params.hpp"

#include "ffcl/dbscan/DBSCAN.hpp"

#include <cstddef>
#include <cstdlib>
#include <ostream>

namespace ffcl::benchmark {

namespace {

// FFCL_DBSCAN_MIN_SAMPLES overrides the matched default, which is what the reference suite uses to
// line FFCL's strictly-greater core test up with the references' min_pts.
auto dbscan_min_samples() -> std::size_t {
    if (const auto* value = std::getenv("FFCL_DBSCAN_MIN_SAMPLES")) {
        return std::stoul(value);
    }
    return k_dbscan_min_samples;
}

}  // namespace

// DBSCAN end to end: the samples-first entry point builds the index itself when the grid cannot be
// used, so every dimension is timed from the raw samples to the labels.
void run_dbscan_cell(const Cell& cell, std::ostream& results) {
    const auto min_samples = dbscan_min_samples();

    for_each_cell_dataset(cell, [&](const Dataset& dataset) {
        with_configured_view_type(dataset.n_samples, dataset.n_features, [&]<typename Samples>() {
            using IndexerType = IndexerFor<Samples>;

            auto measurement = measurement_for(cell, dataset, "full",
                                              "radius=" + std::to_string(k_dbscan_radius) +
                                                  " min_samples=" + std::to_string(min_samples));

            measure_and_emit(results, measurement, [&] {
                auto samples = dataset.data;

                auto dbscan = DBSCAN<IndexerType>();
                dbscan.set_options(typename DBSCAN<IndexerType>::Options()
                                       .radius(k_dbscan_radius)
                                       .min_samples(min_samples));

                const auto predictions = dbscan.predict(
                    make_view<Samples>(samples, dataset.n_features),
                    make_indexer_options<Samples>(dataset.n_samples, cell.leaf));
                (void)predictions;
            });
        });
    });
}

}  // namespace ffcl::benchmark
