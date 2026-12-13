// wangyiqiu hdbscan adapter. This is pargeo's `hdbscan`, the parallel HDBSCAN of Wang, Yu, Gu and
// Shun, "Fast Parallel Algorithms for Euclidean Minimum Spanning Tree and Hierarchical Spatial
// Clustering", cloned from github.com/wangyiqiu/hdbscan — hence the library id and column name.
// Separate executable: its parlay scheduler clashes with pdbscan's copy.
//
// pargeo::hdbscan() returns the mutual-reachability MST edges; pargeo::dendrogram() turns those into
// the cluster hierarchy. It does not extract flat labels, so there is no "full HDBSCAN" row here —
// only MST and dendrogram.
//
// The library instantiates hdbscan<dim>() for dim 2..20 only (see the explicit instantiations at the
// end of src/hdbscan.cpp), so 1-D datasets have no row.
#include "refbench_common.hpp"

#include "hdbscan/hdbscan.h"
#include "hdbscan/point.h"
#include "parlay/sequence.h"

#include <cstring>
#include <iostream>
#include <sstream>
#include <string>

using namespace refbench;

namespace {

// The library prints its own stage timings to stdout; keep them out of the JSON stream.
class CoutSilencer {
  public:
    CoutSilencer()
      : previous_(std::cout.rdbuf(sink_.rdbuf())) {}
    ~CoutSilencer() {
        std::cout.rdbuf(previous_);
    }

  private:
    std::stringstream sink_;
    std::streambuf*   previous_;
};

template <int Dim>
auto make_sequence(const Dataset& dataset) -> parlay::sequence<pargeo::point<Dim>> {
    auto points = parlay::sequence<pargeo::point<Dim>>(dataset.n_samples);
    for (std::size_t i = 0; i < dataset.n_samples; ++i) {
        auto point = pargeo::point<Dim>{};
        for (int j = 0; j < Dim; ++j)
            point[j] = dataset.data[i * dataset.n_features + j];
        points[i] = point;
    }
    return points;
}

template <int Dim>
void run_wangyiqiu_dim(const Dataset& dataset, const char* workload, std::size_t threads, std::size_t k) {
    auto points = make_sequence<Dim>(dataset);

    if (std::strcmp(workload, "mst") == 0) {
        auto guard = CoutSilencer{};
        measure(
            "wangyiqiu",
            "mst",
            "full",
            dataset,
            0,
            threads,
            [&] {
                // pargeo's minPts is the same convention as FFCL's k_nearest_neighbors: the core
                // distance is the distance to the minPts-th nearest point including the sample itself.
                auto edges = pargeo::hdbscan<Dim>(points, k);
                if (edges.size() == 0)
                    std::abort();
            },
            "mutual-reachability MST min_pts=" + std::to_string(k));
        return;
    }

    if (std::strcmp(workload, "dendrogram") == 0) {
        // Cumulative like the FFCL row: the mutual-reachability MST is inside the timed region, so
        // the row is "raw samples to single-linkage hierarchy", not "MST to hierarchy".
        auto guard = CoutSilencer{};
        measure(
            "wangyiqiu",
            "dendrogram",
            "full",
            dataset,
            0,
            threads,
            [&] {
                auto edges = pargeo::hdbscan<Dim>(points, k);
                auto nodes = pargeo::dendrogram(edges, dataset.n_samples);
                if (nodes.size() == 0)
                    std::abort();
            },
            "mutual-reachability MST + dendrogram, min_pts=" + std::to_string(k));
        return;
    }

    if (std::strcmp(workload, "hdbscan") == 0) {
        // The library's HDBSCAN entry point is hdbscan() + dendrogram(): the mutual-reachability MST and the
        // single-linkage hierarchy. There is no condensed tree and no flat-label extraction, so this row
        // stops at the dendrogram and is marked as partial in the report.
        auto guard = CoutSilencer{};
        measure(
            "wangyiqiu",
            "hdbscan",
            "dendrogram",
            dataset,
            0,
            threads,
            [&] {
                auto edges = pargeo::hdbscan<Dim>(points, k);
                auto nodes = pargeo::dendrogram(edges, dataset.n_samples);
                if (nodes.size() == 0)
                    std::abort();
            },
            "mutual-reachability MST + dendrogram, no flat labels; min_pts=" + std::to_string(k));
        return;
    }

    std::fprintf(stderr, "refbench_wangyiqiu: unsupported workload %s\n", workload);
    std::exit(1);
}

void run_wangyiqiu(const Dataset& dataset, const char* workload, std::size_t threads, std::size_t k) {
    switch (dataset.n_features) {
    case 2:
        run_wangyiqiu_dim<2>(dataset, workload, threads, k);
        break;
    case 3:
        run_wangyiqiu_dim<3>(dataset, workload, threads, k);
        break;
    case 4:
        run_wangyiqiu_dim<4>(dataset, workload, threads, k);
        break;
    case 5:
        run_wangyiqiu_dim<5>(dataset, workload, threads, k);
        break;
    case 6:
        run_wangyiqiu_dim<6>(dataset, workload, threads, k);
        break;
    case 7:
        run_wangyiqiu_dim<7>(dataset, workload, threads, k);
        break;
    case 8:
        run_wangyiqiu_dim<8>(dataset, workload, threads, k);
        break;
    case 9:
        run_wangyiqiu_dim<9>(dataset, workload, threads, k);
        break;
    case 10:
        run_wangyiqiu_dim<10>(dataset, workload, threads, k);
        break;
    default:
        std::fprintf(stderr,
                     "wangyiqiu: unsupported dimension %zu (the library instantiates 2..20)\n",
                     dataset.n_features);
        std::exit(1);
    }
}

}  // namespace

int main(int argc, char** argv) {
    const auto options = parse_options(argc, argv);
    if (options.datasets_dir.empty() || options.library.empty()) {
        std::fprintf(stderr,
                     "usage: refbench_wangyiqiu --cell KEY | --datasets DIR --library wangyiqiu "
                     "[--workload mst|dendrogram|hdbscan] [--threads N] [--k N]\n");
        return 2;
    }

    if (!open_cell_output(options))
        return 1;
    announce(options);
    const auto status = for_each_dataset(options, [&](const Dataset& dataset) {
        run_wangyiqiu(dataset, options.workload.c_str(), options.threads, options.k);
    });
    close_cell_output(options);
    return status;
}
