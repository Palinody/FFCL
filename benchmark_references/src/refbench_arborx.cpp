// ArborX adapter: BVH build, kNN, radius, DBSCAN, mutual-reachability MST, dendrogram and the
// HDBSCAN dendrogram. Own executable so the other libraries' code cannot perturb its code layout.
#include "refbench_common.hpp"

#include <ArborX.hpp>
#include <ArborX_DBSCAN.hpp>
#include <ArborX_Dendrogram.hpp>
#include <ArborX_HDBSCAN.hpp>
#include <ArborX_MinimumSpanningTree.hpp>
#include <Kokkos_Core.hpp>

using namespace refbench;

namespace {

using ArbExecutionSpace = Kokkos::DefaultExecutionSpace;
using ArbMemorySpace    = ArbExecutionSpace::memory_space;

template <int Dim>
auto make_points(const Dataset& dataset) -> Kokkos::View<ArborX::Point<Dim>*, ArbMemorySpace> {
    auto points = Kokkos::View<ArborX::Point<Dim>*, ArbMemorySpace>("refbench::points", dataset.n_samples);
    auto host   = Kokkos::create_mirror_view(points);
    for (std::size_t i = 0; i < dataset.n_samples; ++i)
        for (int j = 0; j < Dim; ++j)
            host(i)[j] = static_cast<float>(dataset.data[i * dataset.n_features + j]);
    Kokkos::deep_copy(points, host);
    return points;
}

template <int Dim>
void run_dim(const Dataset& dataset, const char* workload, std::size_t threads, std::size_t k, std::size_t leaf) {
    auto exec   = ArbExecutionSpace{};
    auto points = make_points<Dim>(dataset);

    if (std::strcmp(workload, "build") == 0 || std::strcmp(workload, "knn") == 0 ||
        std::strcmp(workload, "radius") == 0) {
        // attach_indices makes the query results carry the original point indices.
        auto indexed = ArborX::Experimental::attach_indices(points);
        measure(
            "arborx",
            "kdtree",
            "tree_build",
            dataset,
            leaf,
            threads,
            [&] {
                auto bvh = ArborX::BoundingVolumeHierarchy(exec, indexed);
                if (bvh.size() == 0)
                    std::abort();
            },
            "bvh (ArborX has no leaf-size parameter)");

        if (std::strcmp(workload, "build") == 0)
            return;

        auto bvh = ArborX::BoundingVolumeHierarchy(exec, indexed);

        auto queries      = Kokkos::View<ArborX::Point<Dim>*, ArbMemorySpace>("refbench::queries", kNQueries);
        auto queries_host = Kokkos::create_mirror_view(queries);
        for (std::size_t i = 0; i < kNQueries; ++i)
            for (int j = 0; j < Dim; ++j)
                queries_host(i)[j] = static_cast<float>(dataset.data[i * dataset.n_features + j]);
        Kokkos::deep_copy(queries, queries_host);

        if (std::strcmp(workload, "knn") == 0) {
            measure(
                "arborx",
                "kdtree",
                "knn",
                dataset,
                leaf,
                threads,
                [&] {
                    auto values  = Kokkos::View<int*, ArbMemorySpace>("refbench::knn_values", 0);
                    auto offsets = Kokkos::View<int*, ArbMemorySpace>("refbench::knn_offsets", 0);
                    bvh.query(exec,
                              ArborX::Experimental::make_nearest(queries, static_cast<int>(kKnn)),
                              ArborX::Experimental::ExtractPairIndexCallback{},
                              values,
                              offsets);
                    if (offsets.size() == 0)
                        std::abort();
                },
                "k=2");
        } else {
            measure(
                "arborx",
                "kdtree",
                "radius",
                dataset,
                leaf,
                threads,
                [&] {
                    auto values  = Kokkos::View<int*, ArbMemorySpace>("refbench::radius_values", 0);
                    auto offsets = Kokkos::View<int*, ArbMemorySpace>("refbench::radius_offsets", 0);
                    bvh.query(exec,
                              ArborX::Experimental::make_intersects(queries, kRadius),
                              ArborX::Experimental::ExtractPairIndexCallback{},
                              values,
                              offsets);
                    if (offsets.size() == 0)
                        std::abort();
                },
                "radius=0.5");
        }
        return;
    }

    if (std::strcmp(workload, "dbscan") == 0) {
        measure(
            "arborx",
            "dbscan",
            "full",
            dataset,
            leaf,
            threads,
            [&] {
                auto labels = Kokkos::View<int*, ArbMemorySpace>("refbench::labels", 0);
                // core_min_size counts the point itself, so 5 matches sklearn's min_samples=5.
                ArborX::dbscan(exec, points, kRadius, static_cast<int>(kMinSamples), labels);
                if (labels.size() == 0)
                    std::abort();
            },
            "radius=0.5 core_min_size=5");
        return;
    }

    if (std::strcmp(workload, "mst") == 0) {
        measure(
            "arborx",
            "mst",
            "full",
            dataset,
            leaf,
            threads,
            [&] {
                auto mst = ArborX::Experimental::MinimumSpanningTree<ArbMemorySpace>(exec, points, static_cast<int>(k));
                if (mst.edges.size() == 0)
                    std::abort();
            },
            "mutual-reachability core_min_size=" + std::to_string(k));
        return;
    }

    if (std::strcmp(workload, "dendrogram") == 0) {
        // Cumulative like the FFCL row: the mutual-reachability MST is inside the timed region, so
        // the row is "raw samples to single-linkage hierarchy", not "MST to hierarchy".
        measure(
            "arborx",
            "dendrogram",
            "full",
            dataset,
            leaf,
            threads,
            [&] {
                auto mst = ArborX::Experimental::MinimumSpanningTree<ArbMemorySpace>(exec, points, static_cast<int>(k));
                auto dendrogram = ArborX::Experimental::Dendrogram<ArbMemorySpace>(exec, mst.edges);
                if (dendrogram._parents.size() == 0)
                    std::abort();
            },
            "mutual-reachability MST + dendrogram, core_min_size=" + std::to_string(k));
        return;
    }

    if (std::strcmp(workload, "hdbscan") == 0) {
        measure(
            "arborx",
            "hdbscan",
            "dendrogram",
            dataset,
            leaf,
            threads,
            [&] {
                // ArborX stops at the dendrogram: it does not extract flat clusters, so this is not a
                // full HDBSCAN row. Reported as hdbscan/dendrogram.
                auto dendrogram = ArborX::Experimental::hdbscan(exec, points, static_cast<int>(k));
                if (dendrogram._parents.size() == 0)
                    std::abort();
            },
            "returns dendrogram, no flat labels; core_min_size=" + std::to_string(k));
        return;
    }

    std::fprintf(stderr, "arborx: unsupported workload %s\n", workload);
    std::exit(1);
}

void run(const Dataset& dataset, const char* workload, std::size_t threads, std::size_t k, std::size_t leaf) {
    switch (dataset.n_features) {
    case 1:
        run_dim<1>(dataset, workload, threads, k, leaf);
        break;
    case 2:
        run_dim<2>(dataset, workload, threads, k, leaf);
        break;
    case 3:
        run_dim<3>(dataset, workload, threads, k, leaf);
        break;
    case 4:
        run_dim<4>(dataset, workload, threads, k, leaf);
        break;
    case 5:
        run_dim<5>(dataset, workload, threads, k, leaf);
        break;
    case 6:
        run_dim<6>(dataset, workload, threads, k, leaf);
        break;
    case 7:
        run_dim<7>(dataset, workload, threads, k, leaf);
        break;
    case 8:
        run_dim<8>(dataset, workload, threads, k, leaf);
        break;
    case 9:
        run_dim<9>(dataset, workload, threads, k, leaf);
        break;
    case 10:
        run_dim<10>(dataset, workload, threads, k, leaf);
        break;
    default:
        std::fprintf(stderr, "arborx: unsupported dimension %zu\n", dataset.n_features);
        std::exit(1);
    }
}

}  // namespace

int main(int argc, char** argv) {
    const auto options = parse_options(argc, argv);
    if (options.datasets_dir.empty()) {
        std::fprintf(stderr,
                     "usage: refbench_arborx --cell KEY | --datasets DIR [--workload W] [--threads N] [--k N]\n");
        return 2;
    }

    Kokkos::initialize(argc, argv);
    if (!open_cell_output(options)) {
        Kokkos::finalize();
        return 1;
    }
    announce(options);
    const auto status = for_each_dataset(options, [&](const Dataset& dataset) {
        run(dataset, options.workload.c_str(), options.threads, options.k, options.leaf);
    });
    close_cell_output(options);
    Kokkos::finalize();
    return status;
}
