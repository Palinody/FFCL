// Lallapallooza/clustering adapter: DBSCAN, mutual-reachability MST, single-linkage dendrogram,
// condensed tree, full HDBSCAN* and k-means. Header-only C++20 library with AVX2 kernels and a
// thread pool (citor); own executable like every other reference.
//
// The library computes in float throughout (HDBSCAN and KMeans are float-only; DBSCAN is templated
// but its AVX2 range kernels are float), so the double datasets are converted once, outside the
// timed region. FFCL's own benchmark runs on float too, so the two sides agree in precision.
//
// Cumulative rows by default, like FFCL on this branch: `mst` is tree build + core distances +
// Boruvka; `dendrogram` adds the single-linkage tree; `condensed` adds the condensed tree. `hdbscan`
// is the public run(), which also runs the EOM extraction and the GLOSH outlier scores.
//
// Set REFBENCH_FROM_MST=1 to precompute the MST outside the timed region for the `dendrogram` and
// `condensed` rows. The cxx17 branch measures those stages that way (its FFCL, ArborX and wangyiqiu rows
// all start from a precomputed MST), so the runner sets it there; the adapter source stays the same.
//
// k is FFCL's mutual-reachability k, which counts the sample itself. The library's MST backend takes
// the non-self neighbour count, so it is passed k - 1; the HDBSCAN class takes the sklearn
// convention (self included) and is passed k.
#include "refbench_common.hpp"

#include "clustering/dbscan.h"
#include "clustering/hdbscan.h"
#include "clustering/hdbscan/detail/condensed_tree.h"
#include "clustering/hdbscan/detail/single_linkage.h"
#include "clustering/hdbscan/mst_output.h"
#include "clustering/hdbscan/policy/auto_mst_backend.h"
#include "clustering/index/kdtree.h"
#include "clustering/kmeans.h"
#include "clustering/math/thread.h"
#include "clustering/ndarray.h"

#include <cstdlib>
#include <cstring>
#include <string>

using namespace refbench;

namespace {

// The DBSCAN row honours the suite's leaf 40 through the range-index template parameter; the
// HDBSCAN MST backends hardcode their own leaf (64 for Boruvka, 16 for Prim), so those rows use the
// library default.
using Leaf40Tree   = clustering::KDTree<float, clustering::KDTreeDistanceType::kEucledian, 40>;
using Leaf40DBSCAN = clustering::DBSCAN<float, Leaf40Tree>;

auto to_ndarray(const Dataset& dataset) -> clustering::NDArray<float, 2> {
    auto points = clustering::NDArray<float, 2>({dataset.n_samples, dataset.n_features});
    for (std::size_t i = 0; i < dataset.n_samples; ++i) {
        for (std::size_t j = 0; j < dataset.n_features; ++j) {
            points(i, j) = static_cast<float>(dataset.data[i * dataset.n_features + j]);
        }
    }
    return points;
}

auto make_pool(std::size_t threads) -> clustering::math::Pool {
    return clustering::math::Pool{threads > 1 ? &clustering::math::sharedPool(threads) : nullptr};
}

void run_clustering(const Dataset& dataset,
                    const char*    workload,
                    std::size_t    threads,
                    std::size_t    k,
                    std::size_t    leaf) {
    const auto points = to_ndarray(dataset);

    if (std::strcmp(workload, "dbscan") == 0) {
        measure(
            "clustering",
            "dbscan",
            "full",
            dataset,
            leaf,
            threads,
            [&] {
                // minPts counts the point itself, so 5 is the references' min_pts = 5 (FFCL's
                // min_samples = 4 with its strictly-greater core test).
                auto dbscan = Leaf40DBSCAN{kRadius, kMinSamples, threads};
                dbscan.run(points);
                if (dbscan.labels().dim(0) != dataset.n_samples)
                    std::abort();
            },
            "radius=0.5 min_pts=5 (self included) leaf=" + std::to_string(leaf));
        return;
    }

    if (std::strcmp(workload, "kmeans") == 0) {
        measure(
            "clustering",
            "kmeans",
            "full",
            dataset,
            0,
            threads,
            [&] {
                // Greedy k-means++ pinned so the seeder matches FFCL and sklearn; the library's
                // AutoSeeder would switch to AFK-MC2 above its shape thresholds.
                auto kmeans = clustering::KMeans<float,
                                                 clustering::kmeans::LloydFusedGemm<float>,
                                                 clustering::kmeans::GreedyKmppSeeder<float>>(8, threads);
                kmeans.run(points, /*maxIter=*/100, /*tol=*/1e-4f, /*seedFirst=*/42, /*nInit=*/1);
                if (kmeans.labels().dim(0) != dataset.n_samples)
                    std::abort();
            },
            "n_centroids=8 init=greedy-kmeans++ max_iter=100 tol=1e-4 seed=42 n_init=1");
        return;
    }

    if (std::strcmp(workload, "hdbscan") == 0) {
        measure(
            "clustering",
            "hdbscan",
            "full",
            dataset,
            0,
            threads,
            [&] {
                // minSamples follows the sklearn convention (self included), so k matches FFCL's
                // k_nearest_neighbors. The library has no allow_single_cluster switch: its EOM pass never
                // selects the root, so on uniform data it splits where FFCL collapses to one cluster.
                auto hdbscan = clustering::HDBSCAN<float>(kMinClusterSize,
                                                          k,
                                                          clustering::hdbscan::ClusterSelectionMethod::kEom,
                                                          threads);
                hdbscan.run(points);
                if (hdbscan.labels().dim(0) != dataset.n_samples)
                    std::abort();
            },
            "mutual-reachability MST + single linkage + condensed + EOM + GLOSH; min_samples=" + std::to_string(k) +
                " min_cluster_size=" + std::to_string(kMinClusterSize) + " no allow_single_cluster");
        return;
    }

    if (std::strcmp(workload, "mst") == 0 || std::strcmp(workload, "dendrogram") == 0 ||
        std::strcmp(workload, "condensed") == 0) {
        const auto stage    = std::string{workload};
        const auto from_mst = std::getenv("REFBENCH_FROM_MST") != nullptr;

        auto backend        = clustering::hdbscan::AutoMstBackend<float>{};
        auto output         = clustering::hdbscan::MstOutput<float>{};
        auto single_linkage = clustering::hdbscan::detail::SingleLinkageTree<float>{};

        // REFBENCH_FROM_MST starts the dendrogram and condensed rows from a precomputed MST, the
        // convention of the earlier stage-relative tables. Without it the rows are cumulative from
        // the raw samples, which is what the per-cell runner measures.
        if (from_mst && stage == "condensed") {
            backend.run(points, k - 1, make_pool(threads), output);
            if (output.edges.size() != dataset.n_samples - 1)
                std::abort();
            clustering::hdbscan::detail::buildSingleLinkageTree(output, dataset.n_samples, single_linkage);
        }

        if (stage == "mst") {
            measure(
                "clustering",
                "mst",
                "full",
                dataset,
                0,
                threads,
                [&] {
                    auto backend_local = clustering::hdbscan::AutoMstBackend<float>{};
                    auto output_local  = clustering::hdbscan::MstOutput<float>{};
                    backend_local.run(points, k - 1, make_pool(threads), output_local);
                    if (output_local.edges.size() != dataset.n_samples - 1)
                        std::abort();
                },
                "mutual-reachability MST (min_samples=" + std::to_string(k - 1) + " non-self)");
            return;
        }

        if (stage == "dendrogram") {
            // Cumulative unless REFBENCH_FROM_MST is set: the MST is inside the timed region, so the
            // row is "raw samples to single-linkage hierarchy", the same shape as the FFCL and
            // ArborX rows.
            measure(
                "clustering",
                "dendrogram",
                "full",
                dataset,
                0,
                threads,
                [&] {
                    auto tree = clustering::hdbscan::detail::SingleLinkageTree<float>{};
                    if (from_mst) {
                        clustering::hdbscan::detail::buildSingleLinkageTree(output, dataset.n_samples, tree);
                    } else {
                        auto backend_local = clustering::hdbscan::AutoMstBackend<float>{};
                        auto output_local  = clustering::hdbscan::MstOutput<float>{};
                        backend_local.run(points, k - 1, make_pool(threads), output_local);
                        if (output_local.edges.size() != dataset.n_samples - 1)
                            std::abort();
                        clustering::hdbscan::detail::buildSingleLinkageTree(output_local, dataset.n_samples, tree);
                    }
                    if (tree.left.size() != dataset.n_samples - 1)
                        std::abort();
                },
                std::string{"mutual-reachability MST "} + (from_mst ? "precomputed, " : "") +
                    "+ single linkage (min_samples=" + std::to_string(k - 1) + " non-self)");
            return;
        }

        // condensed
        if (from_mst) {
            // The single-linkage tree is the input of the condensed stage; build it outside the
            // timed region so the row is the condensation alone.
            if (single_linkage.left.empty()) {
                backend.run(points, k - 1, make_pool(threads), output);
                if (output.edges.size() != dataset.n_samples - 1)
                    std::abort();
                clustering::hdbscan::detail::buildSingleLinkageTree(output, dataset.n_samples, single_linkage);
            }
            measure(
                "clustering",
                "condensed",
                "full",
                dataset,
                0,
                threads,
                [&] {
                    auto condensed = clustering::hdbscan::detail::CondensedTree<float>{};
                    clustering::hdbscan::detail::condenseTree(single_linkage,
                                                              dataset.n_samples,
                                                              kMinClusterSize,
                                                              condensed);
                    if (condensed.parent.empty())
                        std::abort();
                },
                "condensed tree from a precomputed single-linkage tree, min_cluster_size=" +
                    std::to_string(kMinClusterSize));
            return;
        }

        measure(
            "clustering",
            "condensed",
            "full",
            dataset,
            0,
            threads,
            [&] {
                auto backend_local = clustering::hdbscan::AutoMstBackend<float>{};
                auto output_local  = clustering::hdbscan::MstOutput<float>{};
                backend_local.run(points, k - 1, make_pool(threads), output_local);
                if (output_local.edges.size() != dataset.n_samples - 1)
                    std::abort();
                auto tree = clustering::hdbscan::detail::SingleLinkageTree<float>{};
                clustering::hdbscan::detail::buildSingleLinkageTree(output_local, dataset.n_samples, tree);
                auto condensed = clustering::hdbscan::detail::CondensedTree<float>{};
                clustering::hdbscan::detail::condenseTree(tree, dataset.n_samples, kMinClusterSize, condensed);
                if (condensed.parent.empty())
                    std::abort();
            },
            "mutual-reachability MST + single linkage + condensed tree, min_cluster_size=" +
                std::to_string(kMinClusterSize));
        return;
    }

    std::fprintf(stderr, "refbench_clustering: unsupported workload %s\n", workload);
    std::exit(1);
}

}  // namespace

int main(int argc, char** argv) {
    const auto options = parse_options(argc, argv);
    if (options.datasets_dir.empty() || options.library.empty()) {
        std::fprintf(stderr,
                     "usage: refbench_clustering --cell KEY | --datasets DIR --library clustering "
                     "[--workload dbscan|mst|dendrogram|condensed|hdbscan|kmeans] [--threads N] [--k N] [--leaf N]\n");
        return 2;
    }

    if (!open_cell_output(options))
        return 1;
    announce(options);
    const auto status = for_each_dataset(options, [&](const Dataset& dataset) {
        run_clustering(dataset, options.workload.c_str(), options.threads, options.k, options.leaf);
    });
    close_cell_output(options);
    return status;
}
