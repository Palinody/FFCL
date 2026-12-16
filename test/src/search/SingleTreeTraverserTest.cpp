// The single-tree searches (k nearest neighbours and radius) against a brute force over every pair.
//
// A KD-tree search prunes whole subtrees on a bound. A wrong bound, a wrong cut value or a wrong routing does
// not crash: it silently loses neighbours. So every search here is compared with the exhaustive answer, over
// every axis selection policy, both splitting rules, leaf sizes from 1 to "everything in the root", depth
// limits, float and double, 1 to 17 features (the run-time kernel dispatch stops at 16), and the three kinds of
// extents (dynamic, static feature count, fully static).
//
// The datasets are on a 1/64 lattice, where every squared distance is exact in float and in double, and the
// radii are half-way between two lattice distances, so the expected answers are exact. Duplicate samples are
// frequent on purpose (ties at every rank).

#include <gtest/gtest.h>

#include "ffcl/common/Views.hpp"
#include "ffcl/datastruct/bounds/Ball.hpp"
#include "ffcl/datastruct/tree/kdtree/KDTree.hpp"
#include "ffcl/datastruct/tree/kdtree/policy/AxisSelectionPolicy.hpp"
#include "ffcl/datastruct/tree/kdtree/policy/SplittingRulePolicy.hpp"
#include "ffcl/search/SingleTreeTraverser.hpp"
#include "ffcl/search/buffer/Unsorted.hpp"
#include "ffcl/search/buffer/WithMemory.hpp"

#include "base_fixtures/Oracles.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <span>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

namespace oracles = ffcl::oracles;
namespace policy  = ffcl::datastruct::kdtree::policy;

template <typename Samples>
using TreeOf = ffcl::datastruct::KDTree<std::span<std::size_t>, Samples>;

enum class Axis { cycle, variance, spread };
enum class Split { median, midpoint };

struct TreeShape {
    Axis        axis;
    Split       split;
    std::size_t bucket_size;
    std::size_t max_depth;
};

auto describe(const TreeShape& shape) -> std::string {
    const char* axis  = shape.axis == Axis::cycle ? "cycle" : shape.axis == Axis::variance ? "variance" : "spread";
    const char* split = shape.split == Split::median ? "median" : "midpoint";
    return std::string(axis) + "/" + split + " bucket " + std::to_string(shape.bucket_size) + " depth " +
           (shape.max_depth == std::numeric_limits<std::size_t>::max() ? std::string("inf")
                                                                       : std::to_string(shape.max_depth));
}

template <typename Samples>
auto make_options(const TreeShape& shape) {
    using Tree    = TreeOf<Samples>;
    using Indices = typename Tree::IndicesSpanType;

    auto options = typename Tree::Options().bucket_size(shape.bucket_size).max_depth(shape.max_depth);
    switch (shape.axis) {
    case Axis::cycle:
        options.axis_selection_policy(policy::CycleThroughAxesBuild<Indices, Samples>{});
        break;
    case Axis::variance:
        // every sample of a node takes part in the variance estimate, so the axis is deterministic
        options.axis_selection_policy(policy::HighestVarianceBuild<Indices, Samples>{}.sampling_rate(1.0));
        break;
    case Axis::spread:
        options.axis_selection_policy(policy::MaximumSpreadBuild<Indices, Samples>{});
        break;
    }
    if (shape.split == Split::median) {
        options.splitting_rule_policy(policy::QuickselectMedianRange<Indices, Samples>{});
    } else {
        options.splitting_rule_policy(policy::MidpointRange<Indices, Samples>{});
    }
    return options;
}

// Every shape the tree can take: three axis policies, two splitting rules, and leaf sizes / depth limits from a
// single sample per leaf to a single leaf.
auto every_shape(std::size_t n_samples) -> std::vector<TreeShape> {
    constexpr auto kNoLimit = std::numeric_limits<std::size_t>::max();

    auto shapes = std::vector<TreeShape>{};
    for (const auto axis : {Axis::cycle, Axis::variance, Axis::spread}) {
        for (const auto split : {Split::median, Split::midpoint}) {
            shapes.push_back({axis, split, 1, kNoLimit});
            shapes.push_back({axis, split, 7, kNoLimit});
            shapes.push_back({axis, split, 3, 2});
        }
    }
    shapes.push_back({Axis::variance, Split::median, n_samples, kNoLimit});       // the root is the only leaf
    shapes.push_back({Axis::variance, Split::median, 10 * n_samples, kNoLimit});  // bucket larger than the input
    shapes.push_back({Axis::spread, Split::midpoint, 1, 0});                      // depth 0: a single leaf
    return shapes;
}

// The exhaustive answers for one dataset, computed once and shared by every tree shape.
struct BruteForce {
    template <typename T>
    BruteForce(const std::vector<T>& data, std::size_t n_features)
      : n_samples{data.size() / n_features}
      , squared_distances(n_samples, std::vector<double>(n_samples)) {
        for (std::size_t query = 0; query < n_samples; ++query) {
            for (std::size_t index = 0; index < n_samples; ++index) {
                squared_distances[query][index] = oracles::squared_distance(data, n_features, query, index);
            }
        }
        sorted = squared_distances;
        for (auto& row : sorted) {
            std::ranges::sort(row);
        }
    }

    auto knn(std::size_t query, std::size_t k) const -> std::vector<double> {
        return {sorted[query].begin(), sorted[query].begin() + static_cast<std::ptrdiff_t>(std::min(k, n_samples))};
    }

    auto within(std::size_t query, double radius) const -> std::vector<std::size_t> {
        auto indices = std::vector<std::size_t>{};
        for (std::size_t index = 0; index < n_samples; ++index) {
            if (squared_distances[query][index] < radius * radius) {
                indices.push_back(index);
            }
        }
        return indices;
    }

    std::size_t                      n_samples;
    std::vector<std::vector<double>> squared_distances;
    std::vector<std::vector<double>> sorted;
};

constexpr std::size_t kQueryStride = 7;

// The searches of one tree against the brute force.
template <typename T, typename Samples>
void expect_searches_match(const Samples&                           samples,
                           const BruteForce&                        brute_force,
                           const typename TreeOf<Samples>::Options& options,
                           const std::string&                       label) {
    const auto n_samples = ffcl::n_samples(samples);

    auto indices = std::vector<std::size_t>(n_samples);
    std::iota(indices.begin(), indices.end(), std::size_t{0});
    const auto searcher =
        ffcl::search::SingleTreeTraverser(TreeOf<Samples>(std::span<std::size_t>(indices), samples, options));

    for (std::size_t query = 0; query < n_samples; query += kQueryStride) {
        for (const std::size_t k : {std::size_t{1}, std::size_t{2}, std::size_t{5}, std::size_t{17}, n_samples + 3}) {
            const auto buffer = searcher(ffcl::search::buffer::Unsorted(searcher.features(query), k));

            ASSERT_EQ(buffer.size(), std::min(k, n_samples)) << label << " query " << query << " k " << k;

            const auto found_indices = buffer.indices();
            auto       found         = std::vector<double>{};
            for (const auto index : found_indices) {
                ASSERT_LT(index, n_samples) << label;
                found.push_back(brute_force.squared_distances[query][index]);
            }
            std::ranges::sort(found);
            ASSERT_EQ(found, brute_force.knn(query, k)) << label << " query " << query << " k " << k;

            auto unique_indices = found_indices;
            std::ranges::sort(unique_indices);
            ASSERT_EQ(std::ranges::adjacent_find(unique_indices), unique_indices.end())
                << label << ": a sample is returned twice";

            // the reported distances are the metric's own, one per index, in the buffer's order
            const auto distances = buffer.distances();
            ASSERT_EQ(distances.size(), found_indices.size());
            for (std::size_t position = 0; position < distances.size(); ++position) {
                EXPECT_NEAR(static_cast<double>(distances[position]),
                            std::sqrt(brute_force.squared_distances[query][found_indices[position]]),
                            1e-6)
                    << label;
            }
            EXPECT_EQ(static_cast<double>(buffer.closest_distance()), 0.0) << label << ": the query is a sample";
            EXPECT_NEAR(static_cast<double>(buffer.furthest_distance()),
                        std::sqrt(brute_force.knn(query, k).back()),
                        1e-6)
                << label;
        }
        for (const std::size_t m :
             {std::size_t{0}, std::size_t{3}, std::size_t{40}, std::size_t{400}, std::size_t{100000}}) {
            const auto radius = static_cast<T>(oracles::off_lattice_radius(m));
            const auto ball   = searcher(
                ffcl::search::buffer::Unsorted(ffcl::datastruct::bounds::Ball(searcher.features(query), radius)));

            auto found = ball.indices();
            std::ranges::sort(found);
            ASSERT_EQ(found, brute_force.within(query, static_cast<double>(radius)))
                << label << " query " << query << " radius " << radius;

            // a radius search with a capacity keeps the closest ones that are within the radius
            const auto capped = searcher(
                ffcl::search::buffer::Unsorted(ffcl::datastruct::bounds::Ball(searcher.features(query), radius),
                                               std::size_t{3}));
            ASSERT_EQ(capped.size(), std::min<std::size_t>(3, found.size())) << label;
            for (const auto index : capped.indices()) {
                EXPECT_LT(brute_force.squared_distances[query][index],
                          static_cast<double>(radius) * static_cast<double>(radius))
                    << label;
            }
        }
    }
}

template <typename T>
void expect_every_shape_matches(std::size_t n_features, std::uint64_t seed) {
    constexpr std::size_t kSamples = 140;

    // 8 levels per axis: many exact duplicates and ties
    const auto data        = oracles::lattice_samples<T>(kSamples, n_features, seed, n_features <= 2 ? 8 : 64);
    const auto brute_force = BruteForce(data, n_features);
    const auto samples     = ffcl::make_samples_view(data, n_features);

    for (const auto& shape : every_shape(kSamples)) {
        expect_searches_match<T>(samples,
                                 brute_force,
                                 make_options<std::remove_cvref_t<decltype(samples)>>(shape),
                                 std::to_string(n_features) + " features, " + describe(shape));
    }
}

TEST(TreeTraverserTest, FloatSearchesMatchTheBruteForceForEveryTreeShape) {
    for (const std::size_t n_features : {1, 2, 3, 4, 5, 7, 17}) {
        expect_every_shape_matches<float>(n_features, 1000 + n_features);
    }
}

TEST(TreeTraverserTest, DoubleSearchesMatchTheBruteForceForEveryTreeShape) {
    for (const std::size_t n_features : {1, 2, 3, 4, 5, 7, 17}) {
        expect_every_shape_matches<double>(n_features, 2000 + n_features);
    }
}

// A compile-time feature count, and a compile-time sample count, take other kernels and other node boxes.
template <typename T, std::size_t NFeatures>
void expect_static_extents_match() {
    constexpr std::size_t kSamples = 120;

    const auto data        = oracles::lattice_samples<T>(kSamples, NFeatures, 3000 + NFeatures, 16);
    const auto brute_force = BruteForce(data, NFeatures);

    const auto static_features = ffcl::make_samples_view<NFeatures>(data);
    const auto fully_static    = ffcl::make_samples_view<kSamples, NFeatures>(data);

    static_assert(ffcl::static_n_samples_v<decltype(fully_static)> == kSamples);

    for (const auto& shape : {TreeShape{Axis::variance, Split::median, 1, std::numeric_limits<std::size_t>::max()},
                              TreeShape{Axis::spread, Split::midpoint, 6, std::numeric_limits<std::size_t>::max()},
                              TreeShape{Axis::cycle, Split::median, 4, 3}}) {
        const auto label = std::to_string(NFeatures) + " static features, " + describe(shape);

        expect_searches_match<T>(static_features,
                                 brute_force,
                                 make_options<std::remove_cvref_t<decltype(static_features)>>(shape),
                                 label);
        expect_searches_match<T>(fully_static,
                                 brute_force,
                                 make_options<std::remove_cvref_t<decltype(fully_static)>>(shape),
                                 "fully static, " + label);
    }
}

TEST(TreeTraverserTest, StaticExtentsMatchTheBruteForce) {
    expect_static_extents_match<float, 1>();
    expect_static_extents_match<float, 2>();
    expect_static_extents_match<float, 3>();
    expect_static_extents_match<float, 4>();
    expect_static_extents_match<float, 7>();
    expect_static_extents_match<double, 3>();
    expect_static_extents_match<double, 17>();
}

// A query that is not a sample of the tree, through a span of the caller's own.
TEST(TreeTraverserTest, QueriesOutsideTheDatasetMatchTheBruteForce) {
    constexpr std::size_t kFeatures = 3;
    constexpr std::size_t kSamples  = 200;

    const auto data    = oracles::lattice_samples<float>(kSamples, kFeatures, 4242, 32);
    const auto samples = ffcl::make_samples_view(data, kFeatures);

    auto indices = std::vector<std::size_t>(kSamples);
    std::iota(indices.begin(), indices.end(), std::size_t{0});
    const auto searcher = ffcl::search::SingleTreeTraverser(
        TreeOf<decltype(samples)>(std::span<std::size_t>(indices),
                                  samples,
                                  TreeOf<decltype(samples)>::Options().bucket_size(5)));

    auto generator = oracles::SplitMix64(77);
    for (std::size_t trial = 0; trial < 50; ++trial) {
        // half a lattice step off the lattice (and sometimes outside the data's box), still exact in float
        auto query = std::vector<float>(kFeatures);
        for (auto& coordinate : query) {
            coordinate = static_cast<float>((static_cast<double>(generator.below(48)) - 8.0 + 0.5) / 64.0);
        }
        auto expected = std::vector<double>(kSamples);
        for (std::size_t index = 0; index < kSamples; ++index) {
            expected[index] = oracles::squared_distance_to(data, kFeatures, query.data(), index);
        }
        auto sorted = expected;
        std::ranges::sort(sorted);

        const auto buffer = searcher(ffcl::search::buffer::Unsorted(std::span<const float>(query), std::size_t{9}));
        auto       found  = std::vector<double>{};
        for (const auto index : buffer.indices()) {
            found.push_back(expected[index]);
        }
        std::ranges::sort(found);
        EXPECT_EQ(found, std::vector<double>(sorted.begin(), sorted.begin() + 9)) << "trial " << trial;

        const auto radius = 0.2f;
        const auto ball   = searcher(
            ffcl::search::buffer::Unsorted(ffcl::datastruct::bounds::Ball(std::span<const float>(query), radius)));
        auto inside = ball.indices();
        std::ranges::sort(inside);
        auto expected_inside = std::vector<std::size_t>{};
        for (std::size_t index = 0; index < kSamples; ++index) {
            if (expected[index] < static_cast<double>(radius) * static_cast<double>(radius)) {
                expected_inside.push_back(index);
            }
        }
        EXPECT_EQ(inside, expected_inside) << "trial " << trial;
    }
}

// WithMemory: the k nearest among the samples that are not in the visited set.
TEST(TreeTraverserTest, WithMemoryReturnsTheNearestUnvisitedSamples) {
    constexpr std::size_t kFeatures = 2;
    constexpr std::size_t kSamples  = 150;

    const auto data        = oracles::lattice_samples<float>(kSamples, kFeatures, 99, 64);
    const auto brute_force = BruteForce(data, kFeatures);
    const auto samples     = ffcl::make_samples_view(data, kFeatures);

    auto indices = std::vector<std::size_t>(kSamples);
    std::iota(indices.begin(), indices.end(), std::size_t{0});
    const auto searcher = ffcl::search::SingleTreeTraverser(
        TreeOf<decltype(samples)>(std::span<std::size_t>(indices),
                                  samples,
                                  TreeOf<decltype(samples)>::Options().bucket_size(4)));

    auto visited = std::unordered_set<std::size_t>{};
    for (std::size_t index = 0; index < kSamples; index += 3) {
        visited.insert(index);
    }
    for (std::size_t query = 0; query < kSamples; query += 5) {
        const auto buffer =
            searcher(ffcl::search::buffer::WithMemory(ffcl::datastruct::bounds::UnboundedBall(searcher.features(query)),
                                                      visited,
                                                      std::size_t{6}));

        auto expected = std::vector<double>{};
        for (std::size_t index = 0; index < kSamples; ++index) {
            if (!visited.contains(index)) {
                expected.push_back(brute_force.squared_distances[query][index]);
            }
        }
        std::ranges::sort(expected);
        expected.resize(6);

        auto found = std::vector<double>{};
        for (const auto index : buffer.indices()) {
            EXPECT_FALSE(visited.contains(index)) << "query " << query << " returned visited sample " << index;
            found.push_back(brute_force.squared_distances[query][index]);
        }
        std::ranges::sort(found);
        EXPECT_EQ(found, expected) << "query " << query;
    }
}

// A batch of buffers is the same as searching them one by one.
TEST(TreeTraverserTest, BatchSearchEqualsSearchingEachBuffer) {
    constexpr std::size_t kFeatures = 3;
    constexpr std::size_t kSamples  = 100;

    const auto data    = oracles::lattice_samples<double>(kSamples, kFeatures, 5, 64);
    const auto samples = ffcl::make_samples_view(data, kFeatures);

    auto indices = std::vector<std::size_t>(kSamples);
    std::iota(indices.begin(), indices.end(), std::size_t{0});
    const auto searcher =
        ffcl::search::SingleTreeTraverser(TreeOf<decltype(samples)>(std::span<std::size_t>(indices), samples));

    using BufferType = decltype(ffcl::search::buffer::Unsorted(searcher.features(0), std::size_t{4}));

    auto batch = std::vector<BufferType>{};
    for (std::size_t query = 0; query < kSamples; query += 9) {
        batch.emplace_back(searcher.features(query), std::size_t{4});
    }
    const auto searched = searcher(std::move(batch));

    std::size_t position = 0;
    for (std::size_t query = 0; query < kSamples; query += 9, ++position) {
        const auto single = searcher(ffcl::search::buffer::Unsorted(searcher.features(query), std::size_t{4}));
        auto       left   = single.distances();
        auto       right  = searched[position].distances();
        std::ranges::sort(left);
        std::ranges::sort(right);
        EXPECT_EQ(left, right) << "query " << query;
    }
}

// The integral-feature tree ranks by the Manhattan distance (squared), and a ball keeps the samples whose
// Manhattan distance is strictly below the radius.
TEST(TreeTraverserTest, IntegralFeaturesMatchTheManhattanBruteForce) {
    using IntegerType = std::int32_t;

    constexpr std::size_t kFeatures = 3;
    constexpr std::size_t kSamples  = 160;

    auto generator = oracles::SplitMix64(31337);
    auto data      = std::vector<IntegerType>(kSamples * kFeatures);
    for (auto& value : data) {
        value = static_cast<IntegerType>(generator.below(41)) - 20;
    }
    const auto manhattan = [&](std::size_t left, std::size_t right) {
        IntegerType sum = 0;
        for (std::size_t feature = 0; feature < kFeatures; ++feature) {
            sum += std::abs(data[left * kFeatures + feature] - data[right * kFeatures + feature]);
        }
        return sum;
    };
    const auto samples = ffcl::make_samples_view(data, kFeatures);
    using Samples      = std::remove_cvref_t<decltype(samples)>;

    for (const auto& shape : every_shape(kSamples)) {
        auto indices = std::vector<std::size_t>(kSamples);
        std::iota(indices.begin(), indices.end(), std::size_t{0});
        const auto searcher = ffcl::search::SingleTreeTraverser(
            TreeOf<Samples>(std::span<std::size_t>(indices), samples, make_options<Samples>(shape)));

        for (std::size_t query = 0; query < kSamples; query += kQueryStride) {
            auto expected = std::vector<IntegerType>(kSamples);
            for (std::size_t index = 0; index < kSamples; ++index) {
                expected[index] = manhattan(query, index);
            }
            auto sorted = expected;
            std::ranges::sort(sorted);

            const auto buffer = searcher(ffcl::search::buffer::Unsorted(searcher.features(query), std::size_t{8}));
            auto       found  = buffer.distances();
            std::ranges::sort(found);
            EXPECT_EQ(found, std::vector<IntegerType>(sorted.begin(), sorted.begin() + 8))
                << describe(shape) << " query " << query;
            for (std::size_t position = 0; position < buffer.size(); ++position) {
                EXPECT_EQ(buffer.distances()[position], expected[buffer.indices()[position]]) << describe(shape);
            }

            const auto ball   = searcher(ffcl::search::buffer::Unsorted(
                ffcl::datastruct::bounds::Ball(searcher.features(query), IntegerType{9})));
            auto       inside = ball.indices();
            std::ranges::sort(inside);
            auto expected_inside = std::vector<std::size_t>{};
            for (std::size_t index = 0; index < kSamples; ++index) {
                if (expected[index] < 9) {
                    expected_inside.push_back(index);
                }
            }
            EXPECT_EQ(inside, expected_inside) << describe(shape) << " query " << query;
        }
    }
}

// A ball wider than the square root of the feature type's maximum still holds every sample. The node test of the
// radius walk squared the radius in the feature type: 65536 squared is 0 in 32 bits, so the walk pruned every
// node but the query's own (and the square is undefined behaviour in a signed type).
TEST(TreeTraverserTest, AnIntegralBallWiderThanTheSquareRootOfTheMaximumHoldsEverySample) {
    using IntegerType = std::int32_t;

    constexpr std::size_t kFeatures = 2;
    constexpr std::size_t kSamples  = 200;

    auto data = std::vector<IntegerType>(kSamples * kFeatures);
    for (std::size_t index = 0; index < kSamples; ++index) {
        data[index * kFeatures]     = static_cast<IntegerType>(index % 50);
        data[index * kFeatures + 1] = static_cast<IntegerType>(index / 50);
    }
    const auto samples = ffcl::make_samples_view(data, kFeatures);
    using Samples      = std::remove_cvref_t<decltype(samples)>;

    auto every_index = std::vector<std::size_t>(kSamples);
    std::iota(every_index.begin(), every_index.end(), std::size_t{0});

    for (const auto& shape : every_shape(kSamples)) {
        auto       indices  = every_index;
        const auto searcher = ffcl::search::SingleTreeTraverser(
            TreeOf<Samples>(std::span<std::size_t>(indices), samples, make_options<Samples>(shape)));

        for (const auto radius : {IntegerType{65536}, IntegerType{100000}, std::numeric_limits<IntegerType>::max()}) {
            for (const std::size_t query : {std::size_t{0}, kSamples - 1}) {
                const auto ball = searcher(
                    ffcl::search::buffer::Unsorted(ffcl::datastruct::bounds::Ball(searcher.features(query), radius)));
                auto inside = ball.indices();
                std::ranges::sort(inside);
                EXPECT_EQ(inside, every_index) << describe(shape) << " radius " << radius << " query " << query;
            }
        }
    }
}

}  // namespace
