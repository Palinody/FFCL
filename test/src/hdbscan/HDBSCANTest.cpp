#include <gtest/gtest.h>

#include "ffcl/hdbscan/HDBSCAN.hpp"
#include "ffcl/search/Traverser.hpp"

#include "base_fixtures/ClusteringFixtures.hpp"
#include "base_fixtures/OracleFixtures.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED
#include <omp.h>
#include <random>
#endif

namespace {

using dType = float;

namespace Fixture = ffcl::fixtures;

// HDBSCAN with min_cluster_size 4 and k = 2 must recover the two squares as two clusters.
//
// k_nearest_neighbors counts the sample itself, so k = 2 is the distance to the nearest *other*
// sample; k = 1 would give all-zero core distances and reduce the tree to plain single linkage.
TEST(HDBSCANTest, RecoversTwoWellSeparatedSquares) {
    auto&      data       = Fixture::two_blobs();
    const auto n_features = std::size_t{2};

    auto indices = Fixture::make_indices(data.size() / n_features);
    auto indexer = Fixture::make_kdtree(data, indices, n_features);

    auto hdbscan = ffcl::HDBSCAN<decltype(indexer)>();
    hdbscan.set_options(
        ffcl::HDBSCAN<decltype(indexer)>::Options().k_nearest_neighbors(2).min_cluster_size(4).allow_single_cluster(
            true));

    const auto predictions = hdbscan.predict(std::move(indexer));

    ASSERT_EQ(predictions.size(), 8u);

    EXPECT_EQ(Fixture::count_clusters(predictions, std::size_t{0}), 2u);

    // both squares are internally consistent and distinct from each other
    EXPECT_EQ(predictions[0], predictions[1]);
    EXPECT_EQ(predictions[0], predictions[3]);
    EXPECT_EQ(predictions[4], predictions[5]);
    EXPECT_NE(predictions[0], predictions[4]);
}

// A min_cluster_size larger than the whole dataset cannot produce two clusters: the condensed tree
// has no split that big, so everything collapses to a single cluster when allowed.
TEST(HDBSCANTest, LargeMinClusterSizeCollapsesToSingleCluster) {
    auto&      data       = Fixture::two_blobs();
    const auto n_features = std::size_t{2};

    auto indices = Fixture::make_indices(data.size() / n_features);
    auto indexer = Fixture::make_kdtree(data, indices, n_features);

    auto hdbscan = ffcl::HDBSCAN<decltype(indexer)>();
    hdbscan.set_options(ffcl::HDBSCAN<decltype(indexer)>::Options()
                            .k_nearest_neighbors(2)
                            .min_cluster_size(data.size() / n_features + 1)
                            .allow_single_cluster(true));

    const auto predictions = hdbscan.predict(std::move(indexer));

    EXPECT_LE(Fixture::count_clusters(predictions, std::size_t{0}), 1u);
}

// The result must be a label per sample and must not depend on the index order beyond the label
// values themselves.
TEST(HDBSCANTest, ProducesOneLabelPerSampleDeterministically) {
    const auto n_features = std::size_t{2};

    auto first_run = [&] {
        auto& data    = Fixture::two_blobs();
        auto  indices = Fixture::make_indices(data.size() / n_features);
        auto  indexer = Fixture::make_kdtree(data, indices, n_features);

        auto hdbscan = ffcl::HDBSCAN<decltype(indexer)>();
        hdbscan.set_options(
            ffcl::HDBSCAN<decltype(indexer)>::Options().k_nearest_neighbors(2).min_cluster_size(4).allow_single_cluster(
                true));

        return hdbscan.predict(std::move(indexer));
    };

    const auto labels_a = first_run();
    const auto labels_b = first_run();

    EXPECT_EQ(labels_a.size(), 8u);
    EXPECT_EQ(labels_a, labels_b);
}

// ------------------------------------------------------------------------------------------------
//  Well separated blobs and the options
// ------------------------------------------------------------------------------------------------

namespace Oracle = ffcl::oracle;

template <typename T>
struct HDBSCANSettings {
    std::size_t k                    = 2;
    std::size_t min_cluster_size     = 5;
    bool        allow_single_cluster = true;
    bool        return_leaf_nodes    = false;
};

template <typename T, typename TraverserType = ffcl::search::DualTreeTraverser<Oracle::TreeType<T>>>
auto run_hdbscan(std::vector<T>& data, std::size_t n_features, const HDBSCANSettings<T>& settings)
    -> std::vector<std::size_t> {
    using TreeType = Oracle::TreeType<T>;

    auto indices = Fixture::make_indices(data.size() / n_features);
    auto tree    = Oracle::make_tree(
        data,
        indices,
        n_features,
        Oracle::tree_options<T>(Oracle::AxisPolicy::highest_variance, Oracle::SplitPolicy::quickselect_median, 8));

    auto hdbscan = ffcl::HDBSCAN<TreeType, TraverserType>();
    hdbscan.set_options(typename ffcl::HDBSCAN<TreeType, TraverserType>::Options()
                            .k_nearest_neighbors(settings.k)
                            .min_cluster_size(settings.min_cluster_size)
                            .allow_single_cluster(settings.allow_single_cluster)
                            .return_leaf_nodes(settings.return_leaf_nodes));
    return hdbscan.predict(std::move(tree));
}

template <typename T>
void expect_blobs_are_recovered() {
    for (const std::size_t n_features : {1u, 2u, 3u, 5u, 8u}) {
        auto blobs = Oracle::make_blobs<T>({40, 40, 40}, n_features, static_cast<std::uint32_t>(7 + n_features));

        for (const std::size_t k : {2u, 5u}) {
            for (const std::size_t min_cluster_size : {5u, 20u}) {
                const auto labels = run_hdbscan(blobs.data, n_features, HDBSCANSettings<T>{k, min_cluster_size});

                const auto context = std::string{"features "} + std::to_string(n_features) + ", k " +
                                     std::to_string(k) + ", min_cluster_size " + std::to_string(min_cluster_size);

                EXPECT_TRUE(Oracle::same_partition(labels, blobs.blob_of)) << context;
                EXPECT_EQ(std::count(labels.begin(), labels.end(), std::size_t{0}), 0) << context;
            }
        }
    }
}

// Three blobs 100 apart with a spread of 1: every feature count, both feature types, two k and two
// minimum cluster sizes must give exactly the three blobs and no noise.
TEST(HDBSCANTest, RecoversWellSeparatedBlobsForFloatFeatures) {
    expect_blobs_are_recovered<float>();
}

TEST(HDBSCANTest, RecoversWellSeparatedBlobsForDoubleFeatures) {
    expect_blobs_are_recovered<double>();
}

// A blob of 10 samples is a cluster of its own when min_cluster_size allows it, and is absorbed by a
// larger cluster (or left as noise) when it does not.
TEST(HDBSCANTest, MinClusterSizeDecidesWhetherASmallBlobIsACluster) {
    auto blobs = Oracle::make_blobs<float>({40, 40, 10}, 2, 3);

    const auto small = run_hdbscan(blobs.data, 2, HDBSCANSettings<float>{3, 8});
    EXPECT_TRUE(Oracle::same_partition(small, blobs.blob_of));

    const auto large = run_hdbscan(blobs.data, 2, HDBSCANSettings<float>{3, 15});
    EXPECT_EQ(Fixture::count_clusters(large, std::size_t{0}), 2u);

    // no label is carried by the small blob alone
    for (std::size_t index = 0; index < large.size(); ++index) {
        if (blobs.blob_of[index] != 2 || large[index] == 0) {
            continue;
        }
        auto shared = false;
        for (std::size_t other = 0; other < large.size(); ++other) {
            shared = shared || (blobs.blob_of[other] != 2 && large[other] == large[index]);
        }
        EXPECT_TRUE(shared) << "sample " << index << " of the 10-sample blob forms a cluster below min_cluster_size";
    }
}

// The traversal strategy is one template argument and the default is the dual-tree one. The single-tree
// traverser reaches the same hierarchy through a different search, so the partition must not change.
TEST(HDBSCANTest, SingleTreeTraverserGivesTheSamePartition) {
    using TreeType = Oracle::TreeType<float>;

    static_assert(
        std::is_same_v<typename ffcl::HDBSCAN<TreeType>::TraverserType, ffcl::search::DualTreeTraverser<TreeType>>,
        "the default traverser is the dual-tree one");

    auto blobs = Oracle::make_blobs<float>({60, 60, 60}, 2, 17);

    for (const std::size_t k : {2u, 5u}) {
        const auto settings = HDBSCANSettings<float>{k, 20};

        const auto dual_tree = run_hdbscan<float>(blobs.data, 2, settings);
        const auto single_tree =
            run_hdbscan<float, ffcl::search::SingleTreeTraverser<TreeType>>(blobs.data, 2, settings);

        EXPECT_EQ(dual_tree, single_tree) << "k " << k;
        EXPECT_TRUE(Oracle::same_partition(single_tree, blobs.blob_of)) << "k " << k;
    }
}

// k sets the core distance. With k at the sample count every core distance reaches across the blobs, so
// every mutual reachability weight is the same and nothing can split.
TEST(HDBSCANTest, KNearestNeighborsChangesTheHierarchy) {
    auto blobs = Oracle::make_blobs<float>({40, 40, 40}, 2, 11);

    EXPECT_TRUE(Oracle::same_partition(run_hdbscan(blobs.data, 2, HDBSCANSettings<float>{2, 5}), blobs.blob_of));

    const auto flattened = run_hdbscan(blobs.data, 2, HDBSCANSettings<float>{120, 5});
    EXPECT_LE(Fixture::count_clusters(flattened, std::size_t{0}), 1u);
}

// Two blobs 1.2 apart with a spread of 1 merge into a root that is more stable than its two children.
// allow_single_cluster(true) may then select the root; allow_single_cluster(false) has to fall back to
// the children.
TEST(HDBSCANTest, AllowSingleClusterChoosesBetweenTheRootAndItsChildren) {
    auto blobs = Oracle::make_blobs<float>({40, 40}, 2, 5, /*spacing=*/1.2);

    const auto single = run_hdbscan(blobs.data, 2, HDBSCANSettings<float>{3, 10, true});
    EXPECT_EQ(Fixture::count_clusters(single, std::size_t{0}), 1u);

    const auto split = run_hdbscan(blobs.data, 2, HDBSCANSettings<float>{3, 10, false});
    EXPECT_EQ(Fixture::count_clusters(split, std::size_t{0}), 2u);
}

// With allow_single_cluster(false) the root of the condensed tree is never a cluster (this is what the
// option means in the reference HDBSCAN: with no split of at least min_cluster_size samples, every
// sample is noise). When no split reaches min_cluster_size the condensed tree is the root alone, and
// that root used to be returned as one cluster holding every sample, with and without
// return_leaf_nodes.
TEST(HDBSCANTest, AllowSingleClusterFalseNeverReturnsTheRootAsTheOnlyCluster) {
    auto blobs = Oracle::make_blobs<float>({40, 40, 10}, 2, 3);

    for (const bool return_leaf_nodes : {false, true}) {
        for (const std::size_t min_cluster_size : {41u, 100u}) {
            const auto labels =
                run_hdbscan(blobs.data, 2, HDBSCANSettings<float>{3, min_cluster_size, false, return_leaf_nodes});

            EXPECT_TRUE(std::all_of(labels.begin(), labels.end(), [](std::size_t label) { return label == 0; }))
                << "min_cluster_size " << min_cluster_size << ", return_leaf_nodes " << return_leaf_nodes
                << ": allow_single_cluster(false) did not label every sample as noise";
        }
    }
}

// Below the root, allow_single_cluster(false) keeps the selection: three separated blobs are still
// several clusters, in both selection modes.
TEST(HDBSCANTest, AllowSingleClusterFalseKeepsTheClustersBelowTheRoot) {
    auto blobs = Oracle::make_blobs<float>({40, 40, 40}, 2, 5, /*spacing=*/3.0);

    for (const bool return_leaf_nodes : {false, true}) {
        const auto labels = run_hdbscan(blobs.data, 2, HDBSCANSettings<float>{3, 10, false, return_leaf_nodes});

        EXPECT_GE(Fixture::count_clusters(labels, std::size_t{0}), 3u) << "return_leaf_nodes " << return_leaf_nodes;
    }
}

// return_leaf_nodes(true) selects the leaves of the condensed tree instead of the most stable clusters.
// The leaves are below the selected clusters, so the leaf labelling refines the default one: two samples
// in the same leaf cluster are in the same default cluster, and a sample that is noise by default is
// noise among the leaves too.
TEST(HDBSCANTest, ReturnLeafNodesRefinesTheDefaultSelection) {
    auto blobs = Oracle::make_blobs<float>({40, 40, 40}, 2, 5, /*spacing=*/3.0);

    const auto selected = run_hdbscan(blobs.data, 2, HDBSCANSettings<float>{3, 10, true, false});
    const auto leaves   = run_hdbscan(blobs.data, 2, HDBSCANSettings<float>{3, 10, true, true});

    ASSERT_EQ(selected.size(), leaves.size());
    EXPECT_GT(Fixture::count_clusters(leaves, std::size_t{0}), Fixture::count_clusters(selected, std::size_t{0}));

    for (std::size_t i = 0; i < leaves.size(); ++i) {
        if (selected[i] == 0) {
            EXPECT_EQ(leaves[i], 0u) << "sample " << i;
        }
        for (std::size_t j = i + 1; j < leaves.size(); ++j) {
            if (leaves[i] != 0 && leaves[i] == leaves[j]) {
                EXPECT_EQ(selected[i], selected[j]) << "samples " << i << " and " << j;
            }
        }
    }
}

// The documented defaults are k = 1, min_cluster_size = 5, return_leaf_nodes = false and
// allow_single_cluster = true; the constructor and set_options take the same options.
TEST(HDBSCANTest, ConstructorOptionsAndDefaultsAreApplied) {
    using TreeType = Oracle::TreeType<float>;

    auto blobs = Oracle::make_blobs<float>({40, 40, 10}, 2, 3);

    const auto predict_with = [&](ffcl::HDBSCAN<TreeType>& hdbscan) {
        auto indices = Fixture::make_indices(blobs.data.size() / 2);
        auto tree    = Oracle::make_tree(blobs.data,
                                         indices,
                                         2,
                                         Oracle::tree_options<float>(Oracle::AxisPolicy::highest_variance,
                                                                     Oracle::SplitPolicy::quickselect_median,
                                                                     8));
        return hdbscan.predict(std::move(tree));
    };
    auto defaulted = ffcl::HDBSCAN<TreeType>();
    EXPECT_EQ(predict_with(defaulted), run_hdbscan(blobs.data, 2, HDBSCANSettings<float>{1, 5, true, false}));

    auto constructed = ffcl::HDBSCAN<TreeType>(
        typename ffcl::HDBSCAN<TreeType>::Options().k_nearest_neighbors(3).min_cluster_size(15));
    EXPECT_EQ(predict_with(constructed), run_hdbscan(blobs.data, 2, HDBSCANSettings<float>{3, 15, true, false}));
}

// Above a few hundred samples the MST runs its parallel paths: the labels must not depend on the
// thread count.
TEST(HDBSCANTest, LabelsDoNotDependOnTheThreadCount) {
    auto blobs = Oracle::make_blobs<float>({700, 500, 300}, 3, 13, /*spacing=*/4.0, /*spread=*/2.0);

    const auto run_with_threads = [&](int n_threads) {
#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED
        const auto previous_threads = omp_get_max_threads();
        omp_set_num_threads(n_threads);
#else
        (void)n_threads;
#endif
        const auto labels = run_hdbscan(blobs.data, 3, HDBSCANSettings<float>{5, 20});
#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED
        omp_set_num_threads(previous_threads);
#endif
        return labels;
    };
    EXPECT_EQ(run_with_threads(1), run_with_threads(4));
}

// The root is the only cluster here, and it holds only the samples still in it when it splits: the isolated
// points that left the root before that stay noise instead of being absorbed by the single cluster.
TEST(HDBSCANTest, SingleClusterKeepsTheOutlierThatLeftTheRootFirst) {
    auto&      data       = Fixture::two_blobs_with_outliers();
    const auto n_features = std::size_t{2};

    auto indices = Fixture::make_indices(data.size() / n_features);
    auto indexer = Fixture::make_kdtree(data, indices, n_features);

    auto hdbscan = ffcl::HDBSCAN<decltype(indexer)>();
    hdbscan.set_options(
        ffcl::HDBSCAN<decltype(indexer)>::Options().k_nearest_neighbors(2).min_cluster_size(9).allow_single_cluster(
            true));

    const auto predictions = hdbscan.predict(std::move(indexer));

    ASSERT_EQ(predictions.size(), 10u);
    EXPECT_EQ(Fixture::count_clusters(predictions, std::size_t{0}), 1u);
    EXPECT_EQ(predictions[8], std::size_t{0}) << "the outlier on the left left the root before it split";
    for (std::size_t sample = 0; sample < 8; ++sample) {
        EXPECT_EQ(predictions[sample], predictions[0]) << "sample " << sample;
    }
}

// The tree build is randomised, so the order in which the clusters are selected changes from run to run.
// The labels must not: clusters are numbered by their smallest sample index, every run.
TEST(HDBSCANTest, ClustersAreNumberedByTheirSmallestSampleIndex) {
    auto blobs = Oracle::make_blobs<float>({700, 500, 300}, 3, 13, /*spacing=*/4.0, /*spread=*/2.0);

    const auto first = run_hdbscan(blobs.data, 3, HDBSCANSettings<float>{5, 20});

    std::size_t next_label = 1;
    auto        seen       = std::vector<bool>(first.size() + 1, false);
    for (const auto label : first) {
        if (label != 0 && !seen[label]) {
            EXPECT_EQ(label, next_label);
            seen[label] = true;
            ++next_label;
        }
    }
    EXPECT_GE(next_label, std::size_t{3}) << "expected at least two clusters";
    for (int run = 0; run < 30; ++run) {
        EXPECT_EQ(run_hdbscan(blobs.data, 3, HDBSCANSettings<float>{5, 20}), first) << "run " << run;
    }
}

// Five samples 1 apart on a line: every merge is at distance 1, so the root's every event is at the same lambda
// value and no split reaches min_cluster_size 3. The root is the only cluster, and every sample is still in it at
// its last lambda value, the ones that leave at that lambda value included: all five are in the cluster (the
// reference HDBSCAN with min_samples 1, min_cluster_size 3 and allow_single_cluster labels all five). Which of
// the tied merges the tree takes first must not matter: not the sample order, not the traverser.
TEST(HDBSCANTest, SingleClusterKeepsTheSamplesThatLeaveAtItsLastLambda) {
    using TreeType     = Oracle::TreeType<double>;
    const auto every   = std::vector<std::size_t>(5, 1);
    const auto setting = HDBSCANSettings<double>{1, 3, true};

    auto line = std::vector<double>{0, 1, 2, 3, 4};
    EXPECT_EQ(run_hdbscan(line, 1, setting), every);
    EXPECT_EQ((run_hdbscan<double, ffcl::search::SingleTreeTraverser<TreeType>>(line, 1, setting)), every);

    auto reversed = std::vector<double>{4, 3, 2, 1, 0};
    EXPECT_EQ(run_hdbscan(reversed, 1, setting), every);
    EXPECT_EQ((run_hdbscan<double, ffcl::search::SingleTreeTraverser<TreeType>>(reversed, 1, setting)), every);
}

// A 3 x 3 grid with spacing 1: every merge is at distance 1 again. The tree build is randomised, so the order of
// the tied merges changes from one build to the next; the labels must not.
TEST(HDBSCANTest, TiedMergesGiveTheSameSingleClusterOnEveryBuild) {
    auto grid = std::vector<double>{};
    for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 3; ++column) {
            grid.insert(grid.end(), {static_cast<double>(row), static_cast<double>(column)});
        }
    }
    for (int run = 0; run < 20; ++run) {
        EXPECT_EQ(run_hdbscan(grid, 2, HDBSCANSettings<double>{1, 4, true}), std::vector<std::size_t>(9, 1))
            << "run " << run;
    }
}

// Duplicate samples merge at distance zero, an infinite lambda value: they never separate, so a group of
// duplicates is infinitely stable. Two groups of five duplicates are two clusters, and so are groups at 0, 1 and
// 100 three clusters, with and without allow_single_cluster (the reference HDBSCAN with min_samples 1 and
// min_cluster_size 3 gives the same labels).
TEST(HDBSCANTest, DuplicateSamplesAreInfinitelyStable) {
    auto two_groups = std::vector<float>{};
    for (int sample = 0; sample < 10; ++sample) {
        const auto value = sample < 5 ? 0.0F : 10.0F;
        two_groups.insert(two_groups.end(), {value, value});
    }
    const auto two_clusters = std::vector<std::size_t>{1, 1, 1, 1, 1, 2, 2, 2, 2, 2};
    for (const bool allow_single_cluster : {false, true}) {
        EXPECT_EQ(run_hdbscan(two_groups, 2, HDBSCANSettings<float>{1, 3, allow_single_cluster}), two_clusters)
            << "allow_single_cluster " << allow_single_cluster;
    }
    auto three_groups = std::vector<float>{0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 100, 100, 100, 100, 100};
    EXPECT_EQ(run_hdbscan(three_groups, 1, HDBSCANSettings<float>{1, 3, false}),
              (std::vector<std::size_t>{1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3}));
}

// The hierarchy does not depend on the scale of the data: every lambda value is multiplied by the same factor,
// and so is every stability. Two groups of four, scaled down to distances of 1e-8, are still two clusters.
TEST(HDBSCANTest, ScalingTheSamplesDoesNotChangeTheClusters) {
    for (const float scale : {1.0F, 1e-6F, 1e-8F}) {
        auto samples = std::vector<float>{0, 1, 2, 3, 100, 101, 102, 103};
        for (auto& value : samples) {
            value *= scale;
        }
        EXPECT_EQ(run_hdbscan(samples, 1, HDBSCANSettings<float>{1, 3, true}),
                  (std::vector<std::size_t>{1, 1, 1, 1, 2, 2, 2, 2}))
            << "scale " << scale;
    }
}

// The hierarchy spans every sample of the dataset the tree was built on. A tree over four of six samples is
// rejected rather than clustered with made-up edges for the two it does not index; a tree over none of them gives
// no label, like an empty dataset.
TEST(HDBSCANTest, ATreeOverSomeOfTheSamplesIsRejected) {
    using TreeType        = ffcl::datastruct::KDTree<std::vector<std::size_t>::iterator, std::vector<dType>::iterator>;
    using DualTreeHDBSCAN = ffcl::HDBSCAN<TreeType>;
    using SingleTreeHDBSCAN = ffcl::HDBSCAN<TreeType, ffcl::search::SingleTreeTraverser<TreeType>>;

    auto data    = std::vector<dType>{0, 1, 2, 10, 11, 12};
    auto some    = std::vector<std::size_t>{0, 1, 2, 3};
    auto none    = std::vector<std::size_t>{};
    auto options = TreeType::Options().bucket_size(1);

    const auto make_tree = [&](std::vector<std::size_t>& indices) {
        return TreeType(indices.begin(), indices.end(), data.begin(), data.end(), 1, options);
    };
    const auto dual   = DualTreeHDBSCAN(DualTreeHDBSCAN::Options().min_cluster_size(2));
    const auto single = SingleTreeHDBSCAN(SingleTreeHDBSCAN::Options().min_cluster_size(2));

    EXPECT_THROW(dual.predict(make_tree(some)), std::invalid_argument);
    EXPECT_THROW(single.predict(make_tree(some)), std::invalid_argument);

    EXPECT_TRUE(dual.predict(make_tree(none)).empty());
    EXPECT_TRUE(single.predict(make_tree(none)).empty());
}

// Pairs of samples on a line, each pair further from the next than the previous one: the single linkage tree is a
// chain as deep as there are pairs, and so is the condensed tree, each split peeling one pair off. A walk that
// recursed once per level overflowed the call stack (from 2^15 pairs under ASan).
TEST(HDBSCANTest, AHierarchyAsDeepAsItHasSamplesDoesNotOverflowTheStack) {
    constexpr std::size_t kPairs = std::size_t{1} << 16;

    auto data     = std::vector<double>{};
    auto position = 0.0;
    data.reserve(2 * kPairs);
    for (std::size_t pair = 0; pair < kPairs; ++pair) {
        data.push_back(position);
        data.push_back(position + 0.5);
        position += 1.5 + static_cast<double>(pair) / static_cast<double>(kPairs);
    }
    auto indices = Fixture::make_indices(data.size());

    for (const bool allow_single_cluster : {false, true}) {
        auto indexer = Fixture::make_kdtree(data, indices, 1);
        using Tree   = decltype(indexer);
        auto hdbscan = ffcl::HDBSCAN<Tree>(
            typename ffcl::HDBSCAN<Tree>::Options().k_nearest_neighbors(1).min_cluster_size(2).allow_single_cluster(
                allow_single_cluster));

        const auto labels = hdbscan.predict(std::move(indexer));

        ASSERT_EQ(labels.size(), data.size());
        // the two samples of a pair are closer to each other than to anything else, so they always share a label
        for (std::size_t pair = 0; pair < kPairs; ++pair) {
            ASSERT_EQ(labels[2 * pair], labels[2 * pair + 1]) << "pair " << pair;
        }
        EXPECT_GT(Fixture::count_clusters(labels, std::size_t{0}), 0u);
    }
}

// Runs the default (dual-tree) and the single-tree HDBSCAN and checks they agree.
template <typename T>
auto hdbscan_labels(std::vector<T>& data,
                    std::size_t     n_features,
                    std::size_t     k_nearest_neighbors,
                    std::size_t     min_cluster_size,
                    bool            allow_single_cluster,
                    bool            return_leaf_nodes = false) -> std::vector<std::size_t> {
    auto       indices = Fixture::make_indices(data.size() / n_features);
    const auto dual    = [&] {
        auto indexer = Fixture::make_kdtree(data, indices, n_features);
        using Tree   = decltype(indexer);
        return ffcl::HDBSCAN<Tree>(typename ffcl::HDBSCAN<Tree>::Options()
                                       .k_nearest_neighbors(k_nearest_neighbors)
                                       .min_cluster_size(min_cluster_size)
                                       .allow_single_cluster(allow_single_cluster)
                                       .return_leaf_nodes(return_leaf_nodes))
            .predict(std::move(indexer));
    }();
    const auto single = [&] {
        auto indexer = Fixture::make_kdtree(data, indices, n_features);
        using Tree   = decltype(indexer);
        using Single = ffcl::HDBSCAN<Tree, ffcl::search::SingleTreeTraverser<Tree>>;
        return Single(typename Single::Options()
                          .k_nearest_neighbors(k_nearest_neighbors)
                          .min_cluster_size(min_cluster_size)
                          .allow_single_cluster(allow_single_cluster)
                          .return_leaf_nodes(return_leaf_nodes))
            .predict(std::move(indexer));
    }();
    EXPECT_EQ(dual, single);
    return dual;
}

// Finite samples whose squared distances overflow the feature type leave Boruvka without a finite edge between
// the two ends. The "no edge found" sentinel, whose endpoints are SIZE_MAX, must never be stored as a component's
// edge and merged: the dual-tree and the single-tree paths report the input instead. A chain whose neighbours
// stay within range still gets its hierarchy: only the far pairs overflow there.
TEST(HDBSCANTest, SquaredDistancesThatOverflowAreReportedNotRead) {
    const auto maximum = std::numeric_limits<dType>::max();
    auto       data    = std::vector<dType>{-maximum, maximum, -maximum, maximum, 0.5f * maximum, -0.5f * maximum};
    auto       chain   = std::vector<dType>{0.0f, 1.0e19f, 2.0e19f, 3.0e19f, 3.1e19f, 3.2e19f};
    auto       indices = Fixture::make_indices(data.size());

    for (const std::size_t k_nearest_neighbors : {1u, 2u}) {
        {
            auto indexer = Fixture::make_kdtree(data, indices, 1, /*bucket_size=*/1);
            using Tree   = decltype(indexer);
            auto hdbscan = ffcl::HDBSCAN<Tree>(
                typename ffcl::HDBSCAN<Tree>::Options().min_cluster_size(2).k_nearest_neighbors(k_nearest_neighbors));
            EXPECT_THROW(hdbscan.predict(std::move(indexer)), std::runtime_error)
                << "dual tree, k " << k_nearest_neighbors;

            auto chain_tree = Fixture::make_kdtree(chain, indices, 1, /*bucket_size=*/1);
            EXPECT_EQ(hdbscan.predict(std::move(chain_tree)).size(), chain.size())
                << "dual tree, k " << k_nearest_neighbors;
        }
        {
            auto indexer        = Fixture::make_kdtree(data, indices, 1, /*bucket_size=*/1);
            using Tree          = decltype(indexer);
            using SingleHDBSCAN = ffcl::HDBSCAN<Tree, ffcl::search::SingleTreeTraverser<Tree>>;
            auto hdbscan        = SingleHDBSCAN(
                typename SingleHDBSCAN::Options().min_cluster_size(2).k_nearest_neighbors(k_nearest_neighbors));
            EXPECT_THROW(hdbscan.predict(std::move(indexer)), std::runtime_error)
                << "single tree, k " << k_nearest_neighbors;

            auto chain_tree = Fixture::make_kdtree(chain, indices, 1, /*bucket_size=*/1);
            EXPECT_EQ(hdbscan.predict(std::move(chain_tree)).size(), chain.size())
                << "single tree, k " << k_nearest_neighbors;
        }
    }
}

// Duplicate samples merge at distance zero, which the reference implementation scores as lambda = infinity: a
// cluster of duplicates is infinitely stable, so {B, C} below must come out as two clusters, not one.
TEST(HDBSCANTest, DuplicateSamplesAreTheMostStableClusters) {
    // A = three copies of 0, B = five copies of 10, C = two copies of 13, interleaved in the sample order
    auto data = std::vector<dType>{10.0f, 0.0f, 13.0f, 10.0f, 0.0f, 10.0f, 13.0f, 10.0f, 0.0f, 10.0f};

    const auto labels = hdbscan_labels(data, 1, /*k_nearest_neighbors=*/1, /*min_cluster_size=*/2, false);

    EXPECT_EQ(labels, (std::vector<std::size_t>{1, 2, 3, 1, 2, 1, 3, 1, 2, 1}));
}

// The hierarchy only depends on the ratios of the distances, so scaling the samples must not change the
// clusters, even when the levels fall below the float epsilon.
TEST(HDBSCANTest, ScalingTheSamplesKeepsTheClusters) {
    for (const bool allow_single_cluster : {false, true}) {
        auto       data = Fixture::two_blobs_with_outliers();
        const auto expected =
            hdbscan_labels(data, 2, /*k_nearest_neighbors=*/2, /*min_cluster_size=*/3, allow_single_cluster);
        ASSERT_EQ(Fixture::count_clusters(expected, std::size_t{0}), 2u);

        for (const auto scale : {1.0e-9f, 1.0e-15f, 1.0e9f}) {
            auto scaled = data;
            for (auto& value : scaled) {
                value *= scale;
            }
            EXPECT_EQ(hdbscan_labels(scaled, 2, 2, 3, allow_single_cluster), expected)
                << "scale " << scale << ", allow_single_cluster " << allow_single_cluster;
        }
    }
}

// With `allow_single_cluster` the root's samples are those that leave it at its last lambda value or later. The
// runts r1 and r2 are as far from A and B as A is from B, so they stay; r0 left earlier and is noise. The three
// merges at that distance tie: CondensedClusterTreeTest pins the rule over every order, this checks the end
// result through the whole pipeline.
TEST(HDBSCANTest, SingleClusterKeepsTheRuntsThatLeaveAtItsLastLambdaValue) {
    // r0 = -10, r1 = -2, A = {0, 1, 2}, B = {4, 5, 6}, r2 = 8, in a shuffled sample order
    auto data = std::vector<dType>{4.0f, -2.0f, 0.0f, 8.0f, 5.0f, -10.0f, 1.0f, 6.0f, 2.0f};

    const auto labels = hdbscan_labels(data, 1, /*k_nearest_neighbors=*/1, /*min_cluster_size=*/3, true);

    EXPECT_EQ(labels, (std::vector<std::size_t>{1, 1, 1, 1, 1, 0, 1, 1, 1}));
}

// HDBSCAN against the reference definition (Oracle::hdbscan, written after the reference implementation's
// condensed tree, selection and labelling) on data without tied distances: uniform reals, 1 to 4 features,
// min_cluster_size from 2 to 8, allow_single_cluster on and off, excess-of-mass and leaf selection. k is 1: a
// larger k ties mutual reachability distances to the core distances, and with tied merges the single linkage
// tree, in the reference implementation as here, depends on the order they are taken in.
TEST(HDBSCANTest, MatchesTheReferenceDefinitionOnDataWithoutTies) {
    auto engine = std::mt19937{4321};

    for (std::uint32_t trial = 0; trial < 120; ++trial) {
        const auto n_features       = static_cast<std::size_t>(1 + engine() % 4);
        const auto n_samples        = static_cast<std::size_t>(2 + engine() % 70);
        const auto min_cluster_size = static_cast<std::size_t>(2 + engine() % 7);
        auto       data             = Oracle::uniform_reals<double>(n_samples, n_features, 100 + trial);

        for (const bool allow_single_cluster : {false, true}) {
            for (const bool leaf_selection : {false, true}) {
                const auto expected =
                    Oracle::hdbscan(data, n_features, 1, min_cluster_size, allow_single_cluster, leaf_selection);
                EXPECT_EQ(hdbscan_labels(data, n_features, 1, min_cluster_size, allow_single_cluster, leaf_selection),
                          expected)
                    << "trial " << trial << ": " << n_samples << " samples, " << n_features
                    << " features, min_cluster_size " << min_cluster_size << ", allow_single_cluster "
                    << allow_single_cluster << ", leaf " << leaf_selection;
            }
        }
    }
}

}  // namespace
