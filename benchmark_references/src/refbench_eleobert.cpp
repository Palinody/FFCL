// Eleobert/dbscan adapter: a small, self-contained sequential DBSCAN over a nanoflann KD-tree.
// It supports 2-D and 3-D point clouds only and works in float, matching FFCL's benchmark precision.
//
// `dbscan()` builds its own tree and returns one index vector per cluster; noise points are the ones
// left out. The tree is inside the timed call, so the row is cumulative from the raw samples.
// min_pts counts the point itself (nanoflann's radius search returns the query point at distance 0),
// so 5 is the references' min_pts = 5. The library hardcodes its leaf size (10); the suite's leaf 40
// is therefore not applied.
#include "refbench_common.hpp"

#include "dbscan.hpp"

#include <cstring>
#include <span>
#include <type_traits>

using namespace refbench;

namespace {

template <typename Point>
auto to_points(const Dataset& dataset) -> std::vector<Point> {
    auto points = std::vector<Point>(dataset.n_samples);
    for (std::size_t i = 0; i < dataset.n_samples; ++i) {
        const auto* row = dataset.data.data() + i * dataset.n_features;
        if constexpr (std::is_same_v<Point, point3>) {
            points[i] = point3{static_cast<float>(row[0]), static_cast<float>(row[1]), static_cast<float>(row[2])};
        } else {
            points[i] = point2{static_cast<float>(row[0]), static_cast<float>(row[1])};
        }
    }
    return points;
}

template <typename Point>
void run_eleobert(const Dataset& dataset, std::size_t threads) {
    const auto points = to_points<Point>(dataset);

    measure(
        "eleobert",
        "dbscan",
        "full",
        dataset,
        0,
        threads,
        [&] {
            const auto clusters = dbscan(std::span<const Point>(points.data(), points.size()),
                                         static_cast<float>(kRadius),
                                         static_cast<int>(kMinSamples));
            // Every point is either in one cluster or noise; a cluster list longer than the dataset would
            // mean the adapter fed the library the wrong shape.
            if (clusters.size() > dataset.n_samples)
                std::abort();
        },
        "radius=0.5 min_pts=5 (self included) leaf=10 (library default)");
}

}  // namespace

int main(int argc, char** argv) {
    const auto options = parse_options(argc, argv);
    if (options.datasets_dir.empty() || options.library.empty()) {
        std::fprintf(stderr,
                     "usage: refbench_eleobert --cell KEY | --datasets DIR --library eleobert "
                     "[--workload dbscan] [--threads N]\n");
        return 2;
    }

    if (!open_cell_output(options))
        return 1;
    announce(options);
    const auto status = for_each_dataset(options, [&](const Dataset& dataset) {
        if (std::strcmp(options.workload.c_str(), "dbscan") != 0) {
            std::fprintf(stderr, "refbench_eleobert: unsupported workload %s\n", options.workload.c_str());
            std::exit(1);
        }
        switch (dataset.n_features) {
        case 2:
            run_eleobert<point2>(dataset, options.threads);
            break;
        case 3:
            run_eleobert<point3>(dataset, options.threads);
            break;
        default:
            std::fprintf(stderr, "eleobert: unsupported dimension %zu (2-D and 3-D only)\n", dataset.n_features);
            std::exit(1);
        }
    });
    close_cell_output(options);
    return status;
}
