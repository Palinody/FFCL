// The minimum spanning trees of `BoruvkasAlgorithm` against a brute-force Prim over the complete mutual
// reachability graph.
//
// The MST of a graph with ties is not unique, but its total weight is. So every tree is checked for being a
// spanning tree (n - 1 edges that connect every sample), for every edge weighing exactly the mutual reachability
// of its two endpoints, and for the total weight being Prim's. That holds for the single-tree (`make_tree`) and
// the dual-tree (`make_tree_2`) Boruvka, for k = 1 (plain Euclidean MST) to k larger than the sample count, for
// float and double, 1 to 7 features, and with the parallel execution on and off.

#include <gtest/gtest.h>

#include "ffcl/common/Views.hpp"
#include "ffcl/datastruct/UnionFind.hpp"
#include "ffcl/datastruct/graph/spanning_tree/BoruvkasAlgorithm.hpp"
#include "ffcl/datastruct/graph/spanning_tree/MinimumSpanningTree.hpp"
#include "ffcl/datastruct/tree/kdtree/KDTree.hpp"

#include "base_fixtures/Oracles.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <numeric>
#include <span>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

namespace {

namespace oracles = ffcl::oracles;

template <typename Samples>
using TreeOf = ffcl::datastruct::KDTree<std::span<std::size_t>, Samples>;

template <typename Samples>
using BoruvkaOf = ffcl::BoruvkasAlgorithm<ffcl::search::DualTreeTraverser<TreeOf<Samples>>>;

enum class Variant { single_tree, dual_tree };

template <typename Samples>
auto make_mst(const Samples& samples,
              std::size_t    k,
              Variant        variant,
              bool           parallel_execution,
              std::size_t    bucket_size) {
    auto indices = std::vector<std::size_t>(ffcl::n_samples(samples));
    std::iota(indices.begin(), indices.end(), std::size_t{0});
    auto tree = TreeOf<Samples>(std::span<std::size_t>(indices),
                                samples,
                                typename TreeOf<Samples>::Options().bucket_size(bucket_size));

    auto boruvka = BoruvkaOf<Samples>();
    boruvka.set_options(
        typename BoruvkaOf<Samples>::Options().k_nearest_neighbors(k).parallel_execution(parallel_execution));

    return variant == Variant::single_tree ? boruvka.make_tree(std::move(tree)) : boruvka.make_tree_2(std::move(tree));
}

// The brute-force answer for one dataset and one k, computed once and shared by every tree built for them.
struct PrimOracle {
    std::vector<double> cores;
    double              total;
};

template <typename T>
auto make_prim_oracle(const std::vector<T>& data, std::size_t n_features, std::size_t k) -> PrimOracle {
    return {oracles::core_distances(data, n_features, k), oracles::prim_total_weight(data, n_features, k)};
}

template <typename T, typename Samples>
void expect_minimum_spanning_tree(const std::vector<T>& data,
                                  const Samples&        samples,
                                  const PrimOracle&     oracle,
                                  std::size_t           k,
                                  Variant               variant,
                                  bool                  parallel_execution,
                                  std::size_t           bucket_size,
                                  const std::string&    label) {
    const auto  n_features = ffcl::n_features(samples);
    const auto  n_samples  = ffcl::n_samples(samples);
    const auto  mst        = make_mst(samples, k, variant, parallel_execution, bucket_size);
    const auto& cores      = oracle.cores;

    ASSERT_EQ(mst.size(), n_samples - 1) << label;

    // the edges connect every sample: a tree, not a forest with a duplicated edge
    auto union_find = ffcl::datastruct::UnionFind<std::size_t>(n_samples);
    auto total      = 0.0;
    for (const auto& [left, right, weight] : mst) {
        ASSERT_LT(left, n_samples) << label;
        ASSERT_LT(right, n_samples) << label;
        EXPECT_TRUE(union_find.try_merge(left, right))
            << label << ": edge " << left << "-" << right << " closes a cycle";

        const auto expected_weight = oracles::mutual_reachability(data, n_features, cores, left, right);
        EXPECT_NEAR(static_cast<double>(weight), expected_weight, 1e-5 * (1.0 + expected_weight))
            << label << ": edge " << left << "-" << right << " is not weighted by its mutual reachability";
        total += static_cast<double>(weight);
    }
    const auto expected_total = oracle.total;
    EXPECT_NEAR(total, expected_total, 1e-5 * (1.0 + expected_total)) << label << ": not a minimum spanning tree";
}

template <typename T>
void expect_every_k_matches_prim(std::size_t n_features, std::uint64_t seed) {
    constexpr std::size_t kSamples = 180;

    // generic real values for the most part, and a coarse lattice for duplicates and ties
    for (const bool coarse : {false, true}) {
        const auto data    = coarse ? oracles::lattice_samples<T>(kSamples, n_features, seed, 6)
                                    : oracles::uniform_reals<T>(kSamples, n_features, seed);
        const auto samples = ffcl::make_samples_view(data, n_features);

        for (const std::size_t k : {std::size_t{1}, std::size_t{2}, std::size_t{3}, std::size_t{7}, kSamples + 5}) {
            const auto oracle = make_prim_oracle(data, n_features, k);
            for (const auto variant : {Variant::single_tree, Variant::dual_tree}) {
                for (const bool parallel_execution : {false, true}) {
                    for (const std::size_t bucket_size : {std::size_t{1}, std::size_t{12}}) {
                        const auto label = std::to_string(n_features) + " features, k " + std::to_string(k) +
                                           (variant == Variant::single_tree ? ", make_tree" : ", make_tree_2") +
                                           (parallel_execution ? ", parallel" : ", sequential") + ", bucket " +
                                           std::to_string(bucket_size) + (coarse ? ", coarse lattice" : "");
                        expect_minimum_spanning_tree(data,
                                                     samples,
                                                     oracle,
                                                     k,
                                                     variant,
                                                     parallel_execution,
                                                     bucket_size,
                                                     label);
                    }
                }
            }
        }
    }
}

TEST(MinimumSpanningTreeTest, FloatTreesMatchPrimOverMutualReachability) {
    for (const std::size_t n_features : {1, 2, 3, 5}) {
        expect_every_k_matches_prim<float>(n_features, 100 + n_features);
    }
}

TEST(MinimumSpanningTreeTest, DoubleTreesMatchPrimOverMutualReachability) {
    for (const std::size_t n_features : {2, 4, 7}) {
        expect_every_k_matches_prim<double>(n_features, 200 + n_features);
    }
}

TEST(MinimumSpanningTreeTest, StaticExtentsMatchPrim) {
    constexpr std::size_t kSamples = 150;

    const auto data = oracles::uniform_reals<float>(kSamples, 3, 7);

    const auto static_features = ffcl::make_samples_view<3>(data);
    const auto fully_static    = ffcl::make_samples_view<kSamples, 3>(data);

    for (const std::size_t k : {std::size_t{1}, std::size_t{4}}) {
        const auto oracle = make_prim_oracle(data, 3, k);
        for (const auto variant : {Variant::single_tree, Variant::dual_tree}) {
            expect_minimum_spanning_tree(data, static_features, oracle, k, variant, true, 8, "static features");
            expect_minimum_spanning_tree(data, fully_static, oracle, k, variant, true, 8, "fully static");
        }
    }
}

// Every sample the same: every edge weighs zero.
TEST(MinimumSpanningTreeTest, AllDuplicateSamplesGiveAZeroWeightTree) {
    const auto data    = std::vector<double>(40 * 3, 2.5);
    const auto samples = ffcl::make_samples_view(data, 3);

    for (const std::size_t k : {std::size_t{1}, std::size_t{5}}) {
        for (const auto variant : {Variant::single_tree, Variant::dual_tree}) {
            const auto mst = make_mst(samples, k, variant, true, 4);
            ASSERT_EQ(mst.size(), 39u);
            for (const auto& edge : mst) {
                EXPECT_EQ(std::get<2>(edge), 0.0);
            }
        }
    }
}

// The trivial inputs of the two public entry points: no sample gives no edge, one sample gives no edge, two
// samples give the one edge between them.
TEST(MinimumSpanningTreeTest, EmptyOneAndTwoSampleInputs) {
    for (const auto variant : {Variant::single_tree, Variant::dual_tree}) {
        const auto name = std::string(variant == Variant::single_tree ? "make_tree" : "make_tree_2");

        const auto empty_data = std::vector<float>{};
        const auto empty      = ffcl::make_samples_view(empty_data, 2);
        try {
            EXPECT_TRUE(make_mst(empty, 3, variant, false, 4).empty()) << name;
        } catch (const std::exception& error) {
            ADD_FAILURE() << name << " on an empty input threw instead of returning an empty tree: " << error.what();
        }

        const auto one_data = std::vector<float>{1.0f, 2.0f};
        EXPECT_TRUE(make_mst(ffcl::make_samples_view(one_data, 2), 3, variant, false, 4).empty()) << name;

        const auto two_data = std::vector<float>{0.0f, 0.0f, 3.0f, 4.0f};
        const auto two      = make_mst(ffcl::make_samples_view(two_data, 2), 3, variant, false, 4);
        ASSERT_EQ(two.size(), 1u) << name;
        EXPECT_FLOAT_EQ(std::get<2>(two[0]), 5.0f) << name;
    }
}

// The edge helpers: sort orders by weight, sort_copy leaves its input alone.
TEST(MinimumSpanningTreeTest, SortOrdersTheEdgesByWeight) {
    using ffcl::datastruct::mst::make_edge;

    auto edges = ffcl::datastruct::mst::EdgesList<std::size_t, float>{make_edge(std::size_t{0}, std::size_t{1}, 3.0f),
                                                                      make_edge(std::size_t{1}, std::size_t{2}, 1.0f),
                                                                      make_edge(std::size_t{2}, std::size_t{3}, 2.0f)};

    const auto copy = ffcl::datastruct::mst::sort_copy(edges);
    EXPECT_FLOAT_EQ(std::get<2>(edges[0]), 3.0f);
    ASSERT_EQ(copy.size(), 3u);
    EXPECT_FLOAT_EQ(std::get<2>(copy[0]), 1.0f);
    EXPECT_FLOAT_EQ(std::get<2>(copy[1]), 2.0f);
    EXPECT_FLOAT_EQ(std::get<2>(copy[2]), 3.0f);

    const auto sorted = ffcl::datastruct::mst::sort(std::move(edges));
    EXPECT_EQ(sorted, copy);

    const auto infinity_edge = ffcl::datastruct::mst::make_infinity_edge<std::size_t, float>();
    // compared on the bits: under -ffast-math std::isinf folds to false
    EXPECT_EQ(std::bit_cast<std::uint32_t>(std::get<2>(infinity_edge)),
              std::bit_cast<std::uint32_t>(std::numeric_limits<float>::infinity()));
}

// FFCL used to specialise std::less for its edge type, std::tuple<std::size_t, std::size_t, float>, to compare the
// weights only. A program may not specialise std::less for a standard type, and that one changed std::less,
// std::set and std::map for every such tuple of a program that includes FFCL.
TEST(MinimumSpanningTreeTest, IncludingFFCLLeavesTheOrderOfStandardTuplesAlone) {
    const auto less = std::less<std::tuple<std::size_t, std::size_t, float>>{};

    EXPECT_TRUE(less({0, 1, 5.0f}, {1, 0, 1.0f}));
    EXPECT_FALSE(less({1, 0, 1.0f}, {0, 1, 5.0f}));
}

// Edges of equal weight keep their order through sort, whatever the standard library, so the single linkage tree,
// and HDBSCAN on tied distances, only depend on the spanning tree.
TEST(MinimumSpanningTreeTest, SortKeepsTheOrderOfEdgesOfEqualWeight) {
    using ffcl::datastruct::mst::make_edge;

    auto edges = ffcl::datastruct::mst::EdgesList<std::size_t, float>{};
    for (std::size_t index = 0; index < 200; ++index) {
        edges.push_back(make_edge(index, index + 1, static_cast<float>((index * 7) % 3)));
    }
    const auto sorted = ffcl::datastruct::mst::sort_copy(edges);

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

}  // namespace
