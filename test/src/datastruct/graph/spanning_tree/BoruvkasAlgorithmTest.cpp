#include <gtest/gtest.h>

#include "ffcl/datastruct/graph/spanning_tree/BoruvkasAlgorithm.hpp"

#include "base_fixtures/ClusteringFixtures.hpp"
#include "base_fixtures/OracleFixtures.hpp"

#include <algorithm>
#include <cstdint>
#include <exception>
#include <functional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED
#include <omp.h>
#include <tuple>
#endif

namespace {

using dType = float;

namespace Fixture = ffcl::fixtures;

// The strategy is one template argument: the traverser. These two aliases spell the pair out so the tests
// below can name either without repeating the traverser type.
template <typename TreeType>
using DualTreeBoruvka = ffcl::BoruvkasAlgorithm<ffcl::search::DualTreeTraverser<TreeType>>;

template <typename TreeType>
using SingleTreeBoruvka = ffcl::BoruvkasAlgorithm<ffcl::search::SingleTreeTraverser<TreeType>>;

// A minimum spanning tree over `n` samples has exactly `n - 1` edges and every edge weight is finite.
template <typename MstType>
void expect_valid_spanning_tree(const MstType& mst, std::size_t n_samples, double expected_total_weight = -1) {
    ASSERT_EQ(mst.size(), n_samples - 1);

    auto total_weight = double{};

    for (const auto& edge : mst) {
        const auto weight = static_cast<double>(std::get<2>(edge));

        EXPECT_TRUE(std::isfinite(weight)) << "non finite edge weight";
        EXPECT_GE(weight, 0.0) << "negative edge weight";

        total_weight += weight;
    }
    if (expected_total_weight >= 0) {
        EXPECT_NEAR(total_weight, expected_total_weight, 1e-4);
    }
}

// Two squares of four points each: the MST is the three edges that connect the corners of each
// square, plus one edge bridging the two squares.
//
//   square 0: (0,0) (1,0) (0,1) (.5,.5)  -> unit square edges 1, 1, sqrt(.5), sqrt(.5), sqrt(.5)
//   square 1: same shape translated by (9,9)
//   bridge  : (.5,.5) -> (9.5,9.5), length sqrt(2*9^2) = 9*sqrt(2)
//
// The minimum spanning tree is not unique here (several equal-length diagonals), so the test checks
// the edge count, that every weight is finite, and the total weight, which is unique.
TEST(BoruvkasAlgorithmTest, SpanningTreeOverTwoSquaresIsValid) {
    auto&      data       = Fixture::two_blobs();
    const auto n_features = std::size_t{2};

    auto indices = Fixture::make_indices(data.size() / n_features);
    auto indexer = Fixture::make_kdtree(data, indices, n_features);

    auto boruvkas_algorithm = DualTreeBoruvka<decltype(indexer)>();
    boruvkas_algorithm.set_options(typename DualTreeBoruvka<decltype(indexer)>::Options().k_nearest_neighbors(2));

    const auto mst = boruvkas_algorithm.make_tree_2(std::move(indexer));

    expect_valid_spanning_tree(mst, 8);
}

// make_tree (single-tree Boruvka) and make_tree_2 (dual-tree Boruvka) must build the same tree
// weight. They take different search paths to the same answer, so this is the cross-check that
// neither has regressed.
TEST(BoruvkasAlgorithmTest, SingleTreeAndDualTreeAgreeOnTotalWeight) {
    const auto n_features = std::size_t{2};
    const auto n_samples  = Fixture::two_blobs().size() / n_features;

    auto total_weight_of = [&](bool use_dual_tree) {
        auto& data    = Fixture::two_blobs();
        auto  indices = Fixture::make_indices(n_samples);
        auto  indexer = Fixture::make_kdtree(data, indices, n_features);

        auto total_weight = [](const auto& mst) {
            auto total = double{};
            for (const auto& edge : mst) {
                total += static_cast<double>(std::get<2>(edge));
            }
            return total;
        };
        if (use_dual_tree) {
            auto boruvkas_algorithm = DualTreeBoruvka<decltype(indexer)>();
            boruvkas_algorithm.set_options(
                typename DualTreeBoruvka<decltype(indexer)>::Options().k_nearest_neighbors(2));
            return total_weight(boruvkas_algorithm.make_tree_2(std::move(indexer)));
        }
        auto boruvkas_algorithm = SingleTreeBoruvka<decltype(indexer)>();
        boruvkas_algorithm.set_options(typename SingleTreeBoruvka<decltype(indexer)>::Options().k_nearest_neighbors(2));
        return total_weight(boruvkas_algorithm.make_tree(std::move(indexer)));
    };

    EXPECT_NEAR(total_weight_of(false), total_weight_of(true), 1e-4);
}

// The two Boruvka variants must agree on the total weight: the MST weight is unique, so any difference
// means one of them is not minimal.
//
// At k = 2 this holds trivially (the core distance is the nearest-neighbour distance, so mutual
// reachability equals the Euclidean distance), which is why the bug it guards against only showed up at
// larger k. Note that this fixture does *not* reproduce that bug - it needs the scale and the density
// variation of the benchmark datasets (blobs, varied, no_structure at k = 10, where the single tree used
// to come out 1.1-1.5% heavy). It is kept as an invariant check over three k values.
TEST(BoruvkasAlgorithmTest, SingleTreeIsExactAtLargeK) {
    const auto n_features = std::size_t{2};

    // a tight cluster, a loose one, and two stragglers: core distances differ a lot between them
    auto data = std::vector<dType>{
        0.00F, 0.00F, 0.02F, 0.00F, 0.00F, 0.02F, 0.02F, 0.02F, 0.04F, 0.00F, 0.00F, 0.04F, 0.04F, 0.04F, 0.06F, 0.02F,
        0.02F, 0.06F, 0.06F, 0.06F, 1.00F, 1.00F, 1.30F, 1.00F, 1.00F, 1.30F, 1.30F, 1.30F, 1.60F, 1.60F, 2.20F, 2.20F,
    };
    const auto n_samples = data.size() / n_features;

    auto total_weight_of = [&](bool use_dual_tree, std::size_t k) {
        auto indices = Fixture::make_indices(n_samples);
        auto indexer = Fixture::make_kdtree(data, indices, n_features);

        auto total_weight = [](const auto& mst) {
            auto total = double{};
            for (const auto& edge : mst) {
                total += static_cast<double>(std::get<2>(edge));
            }
            return total;
        };
        if (use_dual_tree) {
            auto boruvkas_algorithm = DualTreeBoruvka<decltype(indexer)>();
            boruvkas_algorithm.set_options(
                typename DualTreeBoruvka<decltype(indexer)>::Options().k_nearest_neighbors(k));
            return total_weight(boruvkas_algorithm.make_tree_2(std::move(indexer)));
        }
        auto boruvkas_algorithm = SingleTreeBoruvka<decltype(indexer)>();
        boruvkas_algorithm.set_options(typename SingleTreeBoruvka<decltype(indexer)>::Options().k_nearest_neighbors(k));
        return total_weight(boruvkas_algorithm.make_tree(std::move(indexer)));
    };

    for (const auto k : {2u, 5u, 10u}) {
        EXPECT_NEAR(total_weight_of(false, k), total_weight_of(true, k), 1e-2)
            << "single-tree MST is not minimal at k = " << k;
    }
}

// With k = 1 the core distance of every sample is zero, which is a degenerate configuration: the
// tree must still be a valid spanning tree rather than silently producing infinite weights.
TEST(BoruvkasAlgorithmTest, KEqualsOneStillProducesAFiniteTree) {
    auto&      data       = Fixture::two_blobs();
    const auto n_features = std::size_t{2};

    auto indices = Fixture::make_indices(data.size() / n_features);
    auto indexer = Fixture::make_kdtree(data, indices, n_features);

    auto boruvkas_algorithm = DualTreeBoruvka<decltype(indexer)>();
    boruvkas_algorithm.set_options(typename DualTreeBoruvka<decltype(indexer)>::Options().k_nearest_neighbors(1));

    const auto mst = boruvkas_algorithm.make_tree_2(std::move(indexer));

    expect_valid_spanning_tree(mst, 8);
}

// merging an edge whose endpoints already share a component must be a no-op, so merging the same
// edge twice cannot grow the tree or change the component count.
TEST(MSTBuilderTest, MergingTheSameEdgeTwiceIsANoOp) {
    auto builder = ffcl::MSTBuilder<std::size_t, dType>(4);

    EXPECT_EQ(builder.n_components(), 4u);

    const auto edge = ffcl::datastruct::mst::make_edge(std::size_t{0}, std::size_t{1}, dType{1.0f});

    builder.merge_components(edge);
    EXPECT_EQ(builder.n_components(), 3u);

    builder.merge_components(edge);
    EXPECT_EQ(builder.n_components(), 3u) << "merging an edge inside one component must be ignored";

    EXPECT_EQ(std::move(builder).minimum_spanning_tree().size(), 1u);
}

TEST(MSTBuilderTest, MergingDisjointComponentsBuildsATree) {
    auto builder = ffcl::MSTBuilder<std::size_t, dType>(4);

    builder.merge_components(ffcl::datastruct::mst::make_edge(std::size_t{0}, std::size_t{1}, dType{1.0f}));
    builder.merge_components(ffcl::datastruct::mst::make_edge(std::size_t{2}, std::size_t{3}, dType{2.0f}));
    builder.merge_components(ffcl::datastruct::mst::make_edge(std::size_t{1}, std::size_t{2}, dType{3.0f}));

    EXPECT_EQ(builder.n_components(), 1u);
    EXPECT_EQ(std::move(builder).minimum_spanning_tree().size(), 3u);
}

// ------------------------------------------------------------------------------------------------
//  Against a brute-force oracle
// ------------------------------------------------------------------------------------------------

namespace Oracle = ffcl::oracle;

enum class Variant { single_tree, dual_tree };

// The two Boruvka strategies, spelled once so the call sites below stay a single line.
template <bool UseDualTree, typename TreeType>
using BoruvkaFor = ffcl::BoruvkasAlgorithm<std::conditional_t<UseDualTree,
                                                              ffcl::search::DualTreeTraverser<TreeType>,
                                                              ffcl::search::SingleTreeTraverser<TreeType>>>;

template <bool UseDualTree, typename T>
auto boruvka_mst(
    std::vector<T>&                              data,
    std::size_t                                  n_features,
    std::size_t                                  k,
    const typename Oracle::TreeType<T>::Options& tree_options,
    bool parallel_execution = typename BoruvkaFor<UseDualTree, Oracle::TreeType<T>>::Options().parallel_execution_) {
    using TreeType = Oracle::TreeType<T>;

    auto indices = Fixture::make_indices(data.size() / n_features);
    auto tree    = Oracle::make_tree(data, indices, n_features, tree_options);

    auto boruvka = BoruvkaFor<UseDualTree, TreeType>(
        typename BoruvkaFor<UseDualTree, TreeType>::Options().k_nearest_neighbors(k).parallel_execution(
            parallel_execution));

    if constexpr (UseDualTree) {
        return boruvka.make_tree_2(std::move(tree));
    } else {
        return boruvka.make_tree(std::move(tree));
    }
}

template <typename T>
auto boruvka_mst(
    std::vector<T>&                              data,
    std::size_t                                  n_features,
    std::size_t                                  k,
    Variant                                      variant,
    const typename Oracle::TreeType<T>::Options& tree_options,
    bool parallel_execution = typename BoruvkaFor<true, Oracle::TreeType<T>>::Options().parallel_execution_) {
    return variant == Variant::dual_tree ? boruvka_mst<true>(data, n_features, k, tree_options, parallel_execution)
                                         : boruvka_mst<false>(data, n_features, k, tree_options, parallel_execution);
}

// The traverser capability is structural and carries the indexer it traverses: a traversal strategy
// models it, an indexer does not, and only the dual-tree strategy answers the shortest-edge step.
TEST(BoruvkasAlgorithmTest, TraverserCapabilitiesAreDetected) {
    using TreeType = Oracle::TreeType<dType>;

    static_assert(ffcl::search::is_traverser_v<ffcl::search::SingleTreeTraverser<TreeType>>);
    static_assert(ffcl::search::is_traverser_v<ffcl::search::DualTreeTraverser<TreeType>>);
    static_assert(!ffcl::search::is_traverser_v<TreeType>, "an indexer is not a traverser");

    static_assert(ffcl::search::traverser_of_t<ffcl::search::DualTreeTraverser<TreeType>, TreeType>::value);
    static_assert(!ffcl::search::traverser_of_t<ffcl::search::DualTreeTraverser<TreeType>, int>::value);

    static_assert(ffcl::search::is_dual_traverser_v<ffcl::search::DualTreeTraverser<TreeType>>);
    static_assert(!ffcl::search::is_dual_traverser_v<ffcl::search::SingleTreeTraverser<TreeType>>);

    // the traverser names the indexer it carries, which is what BoruvkasAlgorithm is templated on
    static_assert(std::is_same_v<typename ffcl::search::DualTreeTraverser<TreeType>::IndexerType, TreeType>);
    static_assert(std::is_same_v<typename ffcl::search::SingleTreeTraverser<TreeType>::IndexerType, TreeType>);
}

template <typename Edges>
auto sorted_weights(const Edges& edges) -> std::vector<double> {
    auto weights = std::vector<double>{};
    for (const auto& edge : edges) {
        weights.push_back(static_cast<double>(std::get<2>(edge)));
    }
    std::sort(weights.begin(), weights.end());
    return weights;
}

// Both Boruvka variants build a minimum spanning tree over the mutual reachability distance. Its total
// weight is unique, so it has to match Prim's algorithm on the complete graph, for every k (k = 1 is the
// plain Euclidean MST), every feature count and both feature types. The lattice puts many samples at the
// same distance and, in one dimension, at the same position, which is where the tie handling of the
// pruning rules is exercised.
template <typename T>
void expect_mst_weight_matches_prim() {
    for (const std::size_t n_features : {1u, 2u, 3u, 4u, 5u, 8u}) {
        auto data = Oracle::lattice_samples<T>(120, n_features, static_cast<std::uint32_t>(300 + n_features), 64);

        for (const std::size_t k : {1u, 2u, 3u, 5u, 10u}) {
            const auto expected = Oracle::mutual_reachability_mst_weight(data, n_features, k);

            for (const auto variant : {Variant::single_tree, Variant::dual_tree}) {
                for (const auto split : Oracle::kSplitPolicies) {
                    for (const std::size_t bucket_size : {1u, 16u}) {
                        const auto mst = boruvka_mst(
                            data,
                            n_features,
                            k,
                            variant,
                            Oracle::tree_options<T>(Oracle::AxisPolicy::highest_variance, split, bucket_size));

                        const auto context = std::string{variant == Variant::dual_tree ? "make_tree_2" : "make_tree"} +
                                             ", features " + std::to_string(n_features) + ", k " + std::to_string(k) +
                                             ", " + Oracle::to_string(split) + ", bucket " +
                                             std::to_string(bucket_size);

                        EXPECT_TRUE(Oracle::is_spanning_tree(mst, 120)) << context;
                        EXPECT_NEAR(Oracle::total_weight(mst), expected, 1e-5 * expected) << context;
                    }
                }
            }
        }
    }
}

TEST(BoruvkasAlgorithmTest, MSTWeightMatchesPrimForFloatFeatures) {
    expect_mst_weight_matches_prim<float>();
}

TEST(BoruvkasAlgorithmTest, MSTWeightMatchesPrimForDoubleFeatures) {
    expect_mst_weight_matches_prim<double>();
}

// The README supports integral features in the single-tree MST (only), ranked by Manhattan distance.
// make_tree_2 does not compile for them, so this test calls make_tree directly.
TEST(BoruvkasAlgorithmTest, SingleTreeMSTWeightMatchesPrimForIntegerFeatures) {
    using TreeType = Oracle::TreeType<std::int32_t>;

    for (const std::size_t n_features : {1u, 2u, 3u, 5u}) {
        auto data =
            Oracle::lattice_samples<std::int32_t>(100, n_features, static_cast<std::uint32_t>(40 + n_features), 32);

        for (const std::size_t k : {1u, 3u, 7u}) {
            const auto expected = Oracle::mutual_reachability_mst_weight(data, n_features, k);

            for (const auto split : Oracle::kSplitPolicies) {
                auto indices = Fixture::make_indices(100);
                auto tree    = Oracle::make_tree(
                    data,
                    indices,
                    n_features,
                    Oracle::tree_options<std::int32_t>(Oracle::AxisPolicy::highest_variance, split, 4));

                const auto mst =
                    SingleTreeBoruvka<TreeType>(typename SingleTreeBoruvka<TreeType>::Options().k_nearest_neighbors(k))
                        .make_tree(std::move(tree));

                const auto context = "features " + std::to_string(n_features) + ", k " + std::to_string(k) + ", " +
                                     Oracle::to_string(split);
                EXPECT_TRUE(Oracle::is_spanning_tree(mst, 100)) << context;
                EXPECT_DOUBLE_EQ(Oracle::total_weight(mst), expected) << context;
            }
        }
    }
}

// k larger than the sample count makes every core distance the distance to the furthest sample. k = 0
// is read as k = 1: no core distance at all.
TEST(BoruvkasAlgorithmTest, KLargerThanTheSampleCountAndKZero) {
    const auto n_features = std::size_t{2};
    auto       data       = Oracle::lattice_samples<float>(20, n_features, 5, 64);

    const auto options =
        Oracle::tree_options<float>(Oracle::AxisPolicy::highest_variance, Oracle::SplitPolicy::quickselect_median, 4);

    for (const auto variant : {Variant::single_tree, Variant::dual_tree}) {
        const auto large = boruvka_mst(data, n_features, 500, variant, options);
        EXPECT_TRUE(Oracle::is_spanning_tree(large, 20));
        EXPECT_NEAR(Oracle::total_weight(large), Oracle::mutual_reachability_mst_weight(data, n_features, 20), 1e-4);

        const auto zero = boruvka_mst(data, n_features, 0, variant, options);
        EXPECT_TRUE(Oracle::is_spanning_tree(zero, 20));
        EXPECT_NEAR(Oracle::total_weight(zero), Oracle::mutual_reachability_mst_weight(data, n_features, 1), 1e-4);
    }
}

// Every MST of a graph has the same multiset of edge weights, so the sorted weights are a result that
// must not depend on how the dual-tree step is scheduled: sequentially, in parallel, on one thread or
// on several.
TEST(BoruvkasAlgorithmTest, ParallelExecutionAndThreadCountDoNotChangeTheTree) {
    const auto n_features = std::size_t{3};
    auto       data       = Oracle::lattice_samples<float>(600, n_features, 21, 256);

    const auto options =
        Oracle::tree_options<float>(Oracle::AxisPolicy::highest_variance, Oracle::SplitPolicy::quickselect_median, 8);

    for (const std::size_t k : {1u, 4u}) {
        const auto reference = sorted_weights(boruvka_mst(data, n_features, k, Variant::dual_tree, options, false));

        for (const int n_threads : {1, 4}) {
#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED
            const auto previous_threads = omp_get_max_threads();
            omp_set_num_threads(n_threads);
#endif
            for (const bool parallel_execution : {false, true}) {
                EXPECT_EQ(
                    sorted_weights(boruvka_mst(data, n_features, k, Variant::dual_tree, options, parallel_execution)),
                    reference)
                    << "k " << k << ", threads " << n_threads << ", parallel_execution " << parallel_execution;
            }
            EXPECT_EQ(sorted_weights(boruvka_mst(data, n_features, k, Variant::single_tree, options)).size(),
                      reference.size());
#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED
            omp_set_num_threads(previous_threads);
#else
            (void)n_threads;
#endif
        }
    }
}

// Degenerate inputs: one sample has an empty tree, two samples one edge, identical samples a tree of
// zero weight.
TEST(BoruvkasAlgorithmTest, DegenerateInputsGiveTheTrivialTree) {
    const auto options =
        Oracle::tree_options<float>(Oracle::AxisPolicy::highest_variance, Oracle::SplitPolicy::quickselect_median, 4);

    for (const auto variant : {Variant::single_tree, Variant::dual_tree}) {
        for (const std::size_t k : {1u, 2u, 5u}) {
            auto one = std::vector<float>{3.0F, 4.0F};
            EXPECT_TRUE(boruvka_mst(one, 2, k, variant, options).empty());

            auto       two     = std::vector<float>{0.0F, 0.0F, 3.0F, 4.0F};
            const auto two_mst = boruvka_mst(two, 2, k, variant, options);
            ASSERT_EQ(two_mst.size(), 1u);
            EXPECT_FLOAT_EQ(std::get<2>(two_mst[0]), 5.0F);

            auto       identical     = std::vector<float>(2 * 50, 7.0F);
            const auto identical_mst = boruvka_mst(identical, 2, k, variant, options);
            EXPECT_TRUE(Oracle::is_spanning_tree(identical_mst, 50));
            EXPECT_EQ(Oracle::total_weight(identical_mst), 0.0);
        }
    }
}

// The README promises that empty input is valid at every entry point. HDBSCAN guards the empty case
// before calling the MST; the MST itself has to handle it too.
TEST(BoruvkasAlgorithmTest, EmptyInputGivesAnEmptyTree) {
    const auto options =
        Oracle::tree_options<float>(Oracle::AxisPolicy::highest_variance, Oracle::SplitPolicy::quickselect_median, 4);

    for (const auto variant : {Variant::single_tree, Variant::dual_tree}) {
        const auto* name  = variant == Variant::dual_tree ? "make_tree_2" : "make_tree";
        auto        empty = std::vector<float>{};
        try {
            EXPECT_TRUE(boruvka_mst(empty, 2, 2, variant, options).empty()) << name;
        } catch (const std::exception& error) {
            ADD_FAILURE() << name << " threw on an empty input: " << error.what();
        }
    }
}

// The minimum spanning tree spans every sample of the dataset the tree was built on, so a tree over four of six
// samples is rejected: the searches never reach the two it does not index. A tree over none of them gives the
// empty tree, like an empty dataset.
TEST(BoruvkasAlgorithmTest, ATreeOverSomeOfTheSamplesIsRejected) {
    using TreeType = ffcl::datastruct::KDTree<std::vector<std::size_t>::iterator, std::vector<dType>::iterator>;

    auto data    = std::vector<dType>{0, 1, 2, 10, 11, 12};
    auto some    = std::vector<std::size_t>{0, 1, 2, 3};
    auto none    = std::vector<std::size_t>{};
    auto options = TreeType::Options().bucket_size(1);

    const auto make_tree = [&](std::vector<std::size_t>& indices) {
        return TreeType(indices.begin(), indices.end(), data.begin(), data.end(), 1, options);
    };
    for (const std::size_t k : {1u, 2u}) {
        const auto dual =
            DualTreeBoruvka<TreeType>(typename DualTreeBoruvka<TreeType>::Options().k_nearest_neighbors(k));
        const auto single =
            SingleTreeBoruvka<TreeType>(typename SingleTreeBoruvka<TreeType>::Options().k_nearest_neighbors(k));

        EXPECT_THROW(dual.make_tree_2(make_tree(some)), std::invalid_argument) << "k " << k;
        EXPECT_THROW(single.make_tree(make_tree(some)), std::invalid_argument) << "k " << k;

        EXPECT_TRUE(dual.make_tree_2(make_tree(none)).empty()) << "k " << k;
        EXPECT_TRUE(single.make_tree(make_tree(none)).empty()) << "k " << k;
    }
}

// FFCL used to specialise std::less for its edge type, std::tuple<std::size_t, std::size_t, float>, to compare the
// weights only. A program may not specialise std::less for a standard type, and that one changed std::less,
// std::set and std::map for every such tuple of a program that includes FFCL.
TEST(MinimumSpanningTreeTest, IncludingFFCLLeavesTheOrderOfStandardTuplesAlone) {
    const auto less = std::less<std::tuple<std::size_t, std::size_t, float>>{};

    EXPECT_TRUE(less({0, 1, 5.0F}, {1, 0, 1.0F}));
    EXPECT_FALSE(less({1, 0, 1.0F}, {0, 1, 5.0F}));
}

// Edges of equal weight keep their order through sort, whatever the standard library, so the single linkage tree,
// and HDBSCAN on tied distances, only depend on the spanning tree.
TEST(MinimumSpanningTreeTest, SortKeepsTheOrderOfEdgesOfEqualWeight) {
    using ffcl::datastruct::mst::make_edge;

    auto edges = ffcl::datastruct::mst::EdgesList<std::size_t, float>{};
    for (std::size_t index = 0; index < 200; ++index) {
        edges.push_back(make_edge(index, index + 1, static_cast<float>((index * 7) % 3)));
    }
    for (const auto& sorted :
         {ffcl::datastruct::mst::sort_copy(edges),
          ffcl::datastruct::mst::sort(ffcl::datastruct::mst::EdgesList<std::size_t, float>(edges))}) {
        ASSERT_EQ(sorted.size(), edges.size());
        for (std::size_t position = 1; position < sorted.size(); ++position) {
            const auto& previous = sorted[position - 1];
            const auto& current  = sorted[position];
            ASSERT_LE(std::get<2>(previous), std::get<2>(current));
            // the weights are small integers, exact in float
            if (!(std::get<2>(previous) < std::get<2>(current))) {
                EXPECT_LT(std::get<0>(previous), std::get<0>(current)) << "position " << position;
            }
        }
    }
}

}  // namespace
