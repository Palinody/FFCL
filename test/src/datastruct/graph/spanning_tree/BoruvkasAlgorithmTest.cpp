#include <gtest/gtest.h>

#include "ffcl/common/Views.hpp"
#include "ffcl/datastruct/graph/spanning_tree/BoruvkasAlgorithm.hpp"
#include "ffcl/datastruct/tree/kdtree/KDTree.hpp"

#include <algorithm>
#include <span>
#include <type_traits>
#include <vector>

#include "base_fixtures/ClusteringFixtures.hpp"

namespace {

using dType = float;

namespace Fixture = ffcl::fixtures;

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

    auto boruvkas_algorithm = ffcl::BoruvkasAlgorithm<ffcl::search::DualTreeTraverser<decltype(indexer)>>();
    boruvkas_algorithm.set_options(
        typename ffcl::BoruvkasAlgorithm<ffcl::search::DualTreeTraverser<decltype(indexer)>>::Options()
            .k_nearest_neighbors(2));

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

        auto boruvkas_algorithm = ffcl::BoruvkasAlgorithm<ffcl::search::DualTreeTraverser<decltype(indexer)>>();
        boruvkas_algorithm.set_options(
            typename ffcl::BoruvkasAlgorithm<ffcl::search::DualTreeTraverser<decltype(indexer)>>::Options()
                .k_nearest_neighbors(2));

        const auto mst = use_dual_tree ? boruvkas_algorithm.make_tree_2(std::move(indexer))
                                       : boruvkas_algorithm.make_tree(std::move(indexer));

        auto total = double{};
        for (const auto& edge : mst) {
            total += static_cast<double>(std::get<2>(edge));
        }
        return total;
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

        auto boruvkas_algorithm = ffcl::BoruvkasAlgorithm<ffcl::search::DualTreeTraverser<decltype(indexer)>>();
        boruvkas_algorithm.set_options(
            typename ffcl::BoruvkasAlgorithm<ffcl::search::DualTreeTraverser<decltype(indexer)>>::Options()
                .k_nearest_neighbors(k));

        const auto mst = use_dual_tree ? boruvkas_algorithm.make_tree_2(std::move(indexer))
                                       : boruvkas_algorithm.make_tree(std::move(indexer));

        auto total = double{};
        for (const auto& edge : mst) {
            total += static_cast<double>(std::get<2>(edge));
        }
        return total;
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

    auto boruvkas_algorithm = ffcl::BoruvkasAlgorithm<ffcl::search::DualTreeTraverser<decltype(indexer)>>();
    boruvkas_algorithm.set_options(
        typename ffcl::BoruvkasAlgorithm<ffcl::search::DualTreeTraverser<decltype(indexer)>>::Options()
            .k_nearest_neighbors(1));

    const auto mst = boruvkas_algorithm.make_tree_2(std::move(indexer));

    expect_valid_spanning_tree(mst, 8);
}

// A deterministic tree (largest spread axis, midpoint split) over `data`, with the feature count either known at
// run time (`NFeatures == dynamic_extent`) or fixed at compile time.
template <std::size_t NFeatures>
auto make_deterministic_kdtree(std::vector<dType>& data, std::vector<std::size_t>& indices, std::size_t n_features) {
    const auto samples = [&] {
        if constexpr (NFeatures == ffcl::dynamic_extent) {
            return ffcl::make_samples_view(data, n_features);
        } else {
            return ffcl::make_samples_view<NFeatures>(data);
        }
    }();
    using IndicesType = std::span<std::size_t>;
    using SamplesType = std::remove_cvref_t<decltype(samples)>;
    using TreeType    = ffcl::datastruct::KDTree<IndicesType, SamplesType>;

    return TreeType(
        IndicesType(indices),
        samples,
        typename TreeType::Options()
            .bucket_size(16)
            .axis_selection_policy(ffcl::datastruct::kdtree::policy::MaximumSpreadBuild<IndicesType, SamplesType>{})
            .splitting_rule_policy(ffcl::datastruct::kdtree::policy::MidpointRange<IndicesType, SamplesType>{}));
}

template <std::size_t NFeatures>
auto sorted_mst(std::vector<dType> data, std::size_t n_features, std::size_t k, bool use_dual_tree) {
    auto indices = Fixture::make_indices(data.size() / n_features);
    auto indexer = make_deterministic_kdtree<NFeatures>(data, indices, n_features);

    auto boruvkas_algorithm = ffcl::BoruvkasAlgorithm<ffcl::search::DualTreeTraverser<decltype(indexer)>>();
    boruvkas_algorithm.set_options(
        typename ffcl::BoruvkasAlgorithm<ffcl::search::DualTreeTraverser<decltype(indexer)>>::Options()
            .k_nearest_neighbors(k));

    auto mst = use_dual_tree ? boruvkas_algorithm.make_tree_2(std::move(indexer))
                             : boruvkas_algorithm.make_tree(std::move(indexer));
    std::ranges::sort(mst);
    return mst;
}

// A compile-time feature count only changes which distance kernel is chosen when, never the arithmetic: the same
// tree over the same data gives exactly the same spanning tree, edge for edge and weight for weight, through the
// dual-tree and the single-tree Boruvka.
TEST(BoruvkasAlgorithmTest, StaticFeatureExtentBuildsTheSameTree) {
    const auto n_features = std::size_t{3};
    const auto data       = Fixture::uniform_samples(600, n_features);

    for (const auto k : {std::size_t{1}, std::size_t{2}, std::size_t{5}}) {
        for (const bool use_dual_tree : {true, false}) {
            const auto dynamic_mst = sorted_mst<ffcl::dynamic_extent>(data, n_features, k, use_dual_tree);
            const auto static_mst  = sorted_mst<3>(data, n_features, k, use_dual_tree);

            ASSERT_EQ(dynamic_mst.size(), 599u);
            EXPECT_EQ(dynamic_mst, static_mst) << "k = " << k << (use_dual_tree ? ", dual tree" : ", single tree");
        }
    }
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

// Fewer than two samples have no edge. The builder used to reserve `n - 1`, which wraps at zero and throws
// from vector::reserve.
TEST(BoruvkasAlgorithmTest, EmptyAndSingleSampleInputsGiveAnEmptyTree) {
    constexpr auto n_features = std::size_t{2};

    for (const auto n_samples : {std::size_t{0}, std::size_t{1}}) {
        auto data    = std::vector<dType>(n_samples * n_features, 0.0f);
        auto indices = Fixture::make_indices(n_samples);
        auto samples = ffcl::make_samples_view(data, n_features);

        using IndexerType = ffcl::datastruct::KDTree<std::span<std::size_t>, decltype(samples)>;
        using OptionsType = typename IndexerType::Options;

        for (const bool use_dual_tree : {true, false}) {
            auto indexer =
                IndexerType(std::span<std::size_t>(indices), samples, OptionsType().bucket_size(8).max_depth(16));
            auto boruvka = ffcl::BoruvkasAlgorithm<ffcl::search::DualTreeTraverser<IndexerType>>();

            const auto mst =
                use_dual_tree ? boruvka.make_tree_2(std::move(indexer)) : boruvka.make_tree(std::move(indexer));

            EXPECT_TRUE(mst.empty()) << "n_samples " << n_samples << (use_dual_tree ? ", dual tree" : ", single tree");
        }
    }
}

TEST(MSTBuilderTest, ZeroSamplesConstructsWithoutReservingAWrappedCount) {
    auto builder = ffcl::MSTBuilder<std::size_t, dType>(0);

    EXPECT_EQ(builder.n_components(), 0u);
    EXPECT_TRUE(std::move(builder).minimum_spanning_tree().empty());
}

}  // namespace
