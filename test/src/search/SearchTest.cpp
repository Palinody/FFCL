#include <gtest/gtest.h>
#include <algorithm>

#include "ffcl/datastruct/bounds/Ball.hpp"

#include "ffcl/datastruct/UnionFind.hpp"
#include "ffcl/search/ClosestPairOfSamples.hpp"
#include "ffcl/search/DualTreeTraverser.hpp"
#include "ffcl/search/SingleTreeTraverser.hpp"
#include "ffcl/search/buffer/Unsorted.hpp"
#include "ffcl/search/buffer/WithMemory.hpp"
#include "ffcl/search/buffer/WithUnionFind.hpp"

#include "base_fixtures/ClusteringFixtures.hpp"
#include "base_fixtures/OracleFixtures.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_set>

namespace {

using dType = float;

namespace Fixture = ffcl::fixtures;

using TestSamplesIterator = std::vector<dType>::iterator;

// The fixture is two squares: (0,0) (1,0) (0,1) (.5,.5) and the same shape at (9,9).
//
// The nearest neighbour of (0,0) is (1,0) or (0,1), both at distance 1; both are acceptable, so the
// assertions below check the distance rather than the index.
TEST(SearchTest, UniTreeKnnFindsTheNearestNeighbour) {
    auto&      data       = Fixture::two_blobs();
    const auto n_features = std::size_t{2};

    auto indices = Fixture::make_indices(data.size() / n_features);
    auto tree    = Fixture::make_kdtree(data, indices, n_features);

    auto searcher = ffcl::search::SingleTreeTraverser<decltype(tree)>(std::move(tree));

    constexpr std::size_t kQueryIndex = 0;

    auto buffer =
        searcher(ffcl::search::buffer::Unsorted<TestSamplesIterator>(searcher.features_range_first(kQueryIndex),
                                                                     searcher.features_range_last(kQueryIndex),
                                                                     std::size_t{2}));

    // the buffer holds the query itself (distance 0) and the nearest neighbour, which is the centre
    // of the square at distance sqrt(0.5) rather than a corner at distance 1
    ASSERT_EQ(buffer.size(), 2u);
    EXPECT_NEAR(buffer.closest_distance(), 0.0f, 1e-5f);
    EXPECT_NEAR(buffer.furthest_distance(), std::sqrt(dType{0.5f}), 1e-5f);
    EXPECT_NE(buffer.furthest_index(), kQueryIndex);
}

// A ball bound of radius 1.5 around (0,0) only reaches the other points of the first square.
TEST(SearchTest, RadiusSearchOnlyReturnsSamplesInsideTheBall) {
    auto&      data       = Fixture::two_blobs();
    const auto n_features = std::size_t{2};

    auto indices = Fixture::make_indices(data.size() / n_features);
    auto tree    = Fixture::make_kdtree(data, indices, n_features);

    auto searcher = ffcl::search::SingleTreeTraverser<decltype(tree)>(std::move(tree));

    constexpr std::size_t kQueryIndex = 0;
    constexpr auto        kRadius     = dType{1.5f};

    auto ball_view = ffcl::datastruct::bounds::BallView(searcher.features_range_first(kQueryIndex),
                                                        searcher.features_range_last(kQueryIndex),
                                                        kRadius);

    using BallViewType = ffcl::datastruct::bounds::BallView<TestSamplesIterator>;

    auto buffer = searcher(ffcl::search::buffer::Unsorted<TestSamplesIterator, BallViewType>(std::move(ball_view)));

    // (0,0) itself, (1,0), (0,1) and (.5,.5): everything of the first square, nothing of the second
    EXPECT_EQ(buffer.size(), 4u);

    for (const auto& index : buffer.indices()) {
        EXPECT_LT(index, 4u) << "sample " << index << " belongs to the second square";
    }
    for (const auto& distance : buffer.distances()) {
        EXPECT_LE(distance, kRadius);
    }
}

// WithMemory must skip the samples whose index is in the visited set.
TEST(SearchTest, WithMemoryBufferSkipsVisitedSamples) {
    auto&      data       = Fixture::two_blobs();
    const auto n_features = std::size_t{2};

    auto indices = Fixture::make_indices(data.size() / n_features);
    auto tree    = Fixture::make_kdtree(data, indices, n_features);

    auto searcher = ffcl::search::SingleTreeTraverser<decltype(tree)>(std::move(tree));

    constexpr std::size_t kQueryIndex = 0;

    // visit the query itself and its two nearest neighbours
    const auto visited = std::unordered_set<std::size_t>{0, 1, 2};

    auto buffer =
        searcher(ffcl::search::buffer::WithMemory<TestSamplesIterator>(searcher.features_range_first(kQueryIndex),
                                                                       searcher.features_range_last(kQueryIndex),
                                                                       visited,
                                                                       std::size_t{1}));

    ASSERT_EQ(buffer.size(), 1u);
    EXPECT_EQ(visited.count(buffer.closest_index()), 0u) << "a visited sample was returned";
    EXPECT_NEAR(buffer.closest_distance(), std::sqrt(dType{0.5f}), 1e-4f);  // (0,0) -> (.5,.5)
}

// WithUnionFind must skip the samples that belong to the query's component.
TEST(SearchTest, WithUnionFindBufferSkipsSameComponentSamples) {
    auto&      data       = Fixture::two_blobs();
    const auto n_features = std::size_t{2};

    const auto n_samples = data.size() / n_features;

    auto indices = Fixture::make_indices(n_samples);
    auto tree    = Fixture::make_kdtree(data, indices, n_features);

    auto searcher = ffcl::search::SingleTreeTraverser<decltype(tree)>(std::move(tree));

    // put the whole first square in one component
    auto union_find = ffcl::datastruct::UnionFind<std::size_t>(n_samples);

    union_find.merge(std::size_t{0}, std::size_t{1});
    union_find.merge(std::size_t{0}, std::size_t{2});
    union_find.merge(std::size_t{0}, std::size_t{3});

    constexpr std::size_t kQueryIndex = 0;

    auto buffer =
        searcher(ffcl::search::buffer::WithUnionFind<TestSamplesIterator>(searcher.features_range_first(kQueryIndex),
                                                                          searcher.features_range_last(kQueryIndex),
                                                                          union_find,
                                                                          union_find.find(kQueryIndex),
                                                                          std::size_t{1}));

    ASSERT_EQ(buffer.size(), 1u);
    EXPECT_GE(buffer.closest_index(), 4u) << "a sample of the query's own component was returned";
    EXPECT_NEAR(buffer.closest_distance(), std::sqrt(dType{2 * 9 * 9}), 1e-3f);  // (0,0) -> (9,9)
}

// A query is one sample of the index: the walk and the leaf scans read `n_features()` coordinates from it, so a
// shorter one is read past its end and a longer one is silently truncated. Both are rejected, in a single query,
// in a batch and for a dual-tree query tree.
TEST(SearchTest, AQueryWithAnotherFeatureCountIsRejected) {
    auto&      data       = Fixture::two_blobs();
    const auto n_features = std::size_t{2};

    auto indices = Fixture::make_indices(data.size() / n_features);
    auto tree    = Fixture::make_kdtree(data, indices, n_features);

    const auto searcher = ffcl::search::SingleTreeTraverser<decltype(tree)>(tree);

    auto one_feature    = std::vector<dType>{0};
    auto three_features = std::vector<dType>{0, 0, 0};

    using Buffer = ffcl::search::buffer::Unsorted<TestSamplesIterator>;

    EXPECT_THROW(searcher(Buffer(one_feature.begin(), one_feature.end(), std::size_t{1})), std::invalid_argument);
    EXPECT_THROW(searcher(Buffer(three_features.begin(), three_features.end(), std::size_t{1})), std::invalid_argument);

    auto batch = std::vector<Buffer>{Buffer(searcher.features_range_first(0), searcher.features_range_last(0)),
                                     Buffer(one_feature.begin(), one_feature.end())};
    EXPECT_THROW(searcher(std::move(batch)), std::invalid_argument);

    // a one-feature query tree against the two-feature reference tree
    auto query_data    = std::vector<dType>{0, 1, 2, 3};
    auto query_indices = Fixture::make_indices(query_data.size());
    auto query_tree    = Fixture::make_kdtree(query_data, query_indices, std::size_t{1});

    const auto dual_traverser         = ffcl::search::DualTreeTraverser<decltype(tree)>(std::move(tree));
    const auto union_find             = ffcl::datastruct::UnionFind<std::size_t>(data.size() / n_features);
    const auto squared_core_distances = std::vector<dType>(data.size() / n_features, dType{0});

    EXPECT_THROW(dual_traverser.dtt_shortest_edge(query_tree, union_find, squared_core_distances.data()),
                 std::invalid_argument);
}

// The dual-tree traversal is the accelerated path of the Boruvka step: on a fixture this small it
// must agree with the brute-force answer. The two squares are two components, and the shortest edge out of each
// is the bridge between them, whatever the leaf size.
TEST(SearchTest, DualTreeShortestEdgeMatchesTheBruteForce) {
    auto&      data       = Fixture::two_blobs();
    const auto n_features = std::size_t{2};
    const auto n_samples  = data.size() / n_features;

    // disjoint sets: over a single set the brute force would pair a sample with itself
    auto query_indices     = Fixture::make_indices(4);
    auto reference_indices = std::vector<std::size_t>{4, 5, 6, 7};

    const auto brute_force = ffcl::search::algorithms::simple_dual_set_shortest_edge(query_indices.begin(),
                                                                                     query_indices.end(),
                                                                                     data.begin(),
                                                                                     data.end(),
                                                                                     n_features,
                                                                                     reference_indices.begin(),
                                                                                     reference_indices.end(),
                                                                                     data.begin(),
                                                                                     data.end(),
                                                                                     n_features);

    // the closest cross-square pair is (.5,.5) -> (9,9) at sqrt(144.5)
    ASSERT_NEAR(std::get<2>(brute_force), 12.020815280171307, 1e-4);

    auto union_find = ffcl::datastruct::UnionFind<std::size_t>(n_samples);
    for (std::size_t sample_index = 1; sample_index < 4; ++sample_index) {
        union_find.merge(std::size_t{0}, sample_index);
        union_find.merge(std::size_t{4}, sample_index + 4);
    }
    // zero core distances: the mutual reachability distance is the distance itself
    const auto squared_core_distances = std::vector<dType>(n_samples, dType{0});

    for (const std::size_t bucket_size : {1u, 2u, 8u}) {
        auto indices = Fixture::make_indices(n_samples);
        auto tree    = Fixture::make_kdtree(data, indices, n_features, bucket_size);

        const auto traverser = ffcl::search::DualTreeTraverser<decltype(tree)>(std::move(tree));

        // the edge weights are squared distances
        const auto edges = traverser.dtt_shortest_edge(traverser.indexer(), union_find, squared_core_distances.data());

        ASSERT_EQ(edges.size(), 2u) << "bucket size " << bucket_size;
        for (const auto& edge : edges) {
            EXPECT_NE(std::get<0>(edge) < 4, std::get<1>(edge) < 4) << "bucket size " << bucket_size;
            EXPECT_NEAR(std::sqrt(std::get<2>(edge)), std::get<2>(brute_force), 1e-4) << "bucket size " << bucket_size;
        }
    }
}

// Integer features are ranked by the squared Manhattan distance, so the leaf scan's compile-time
// dimension has to follow the feature type and not assume a Euclidean one.
TEST(SearchTest, IntegerFeaturesAreRankedByTheSquaredManhattanDistance) {
    using IntegerType     = std::int32_t;
    using IntegerIterator = std::vector<IntegerType>::iterator;

    // one feature, so the Manhattan and the Euclidean distance coincide and the expected index is
    // unambiguous
    auto data    = std::vector<IntegerType>{0, 3, 10, 25, 4};
    auto indices = Fixture::make_indices(data.size());

    auto tree = Fixture::make_kdtree(data, indices, std::size_t{1});

    auto searcher = ffcl::search::SingleTreeTraverser<decltype(tree)>(std::move(tree));

    auto buffer = searcher(ffcl::search::buffer::Unsorted<IntegerIterator>(searcher.features_range_first(0),
                                                                           searcher.features_range_last(0),
                                                                           std::size_t{3}));

    // the query is sample 0 (value 0): itself, then 3 and 4
    ASSERT_EQ(buffer.size(), 3u);
    EXPECT_EQ(buffer.closest_index(), 0u);
    EXPECT_EQ(buffer.closest_distance(), 0);

    const auto distances = buffer.distances();
    ASSERT_EQ(distances.size(), 3u);
    EXPECT_EQ(distances[0], 0);
    EXPECT_EQ(distances[1], 3);
    EXPECT_EQ(distances[2], 4);
}

// An unbounded (radius) buffer takes its capacity sentinel from `common::infinity<TestIndexType>()`. For
// the integral index type that used to be 0, so the buffer accepted exactly one sample and every
// radius query returned the query itself.
TEST(SearchTest, IntegerFeaturesRadiusSearchKeepsEverySampleInsideTheBall) {
    using IntegerType     = std::int32_t;
    using IntegerIterator = std::vector<IntegerType>::iterator;

    // a 4x4 unit grid, two features
    auto data = std::vector<IntegerType>{};
    for (IntegerType y = 0; y < 4; ++y) {
        for (IntegerType x = 0; x < 4; ++x) {
            data.push_back(x);
            data.push_back(y);
        }
    }
    const auto n_features = std::size_t{2};
    auto       indices    = Fixture::make_indices(data.size() / n_features);

    auto tree = Fixture::make_kdtree(data, indices, n_features);

    auto searcher = ffcl::search::SingleTreeTraverser<decltype(tree)>(std::move(tree));

    // the radius is an integer like the features, so it is the Manhattan radius: (0,0), (1,0) and (0,1)
    constexpr auto kRadius = IntegerType{2};

    auto ball_view =
        ffcl::datastruct::bounds::BallView(searcher.features_range_first(0), searcher.features_range_last(0), kRadius);

    using BallViewType = ffcl::datastruct::bounds::BallView<IntegerIterator>;

    auto buffer = searcher(ffcl::search::buffer::Unsorted<IntegerIterator, BallViewType>(std::move(ball_view)));

    EXPECT_EQ(buffer.size(), 3u);
    EXPECT_EQ(buffer.closest_index(), 0u);
    EXPECT_EQ(buffer.closest_distance(), 0);
}

// ------------------------------------------------------------------------------------------------
//  Against a brute-force oracle
// ------------------------------------------------------------------------------------------------
//
// The lattice datasets make every squared distance exact in the feature type, so the reported
// neighbours can be compared with the oracle's without a tolerance. Every combination of feature type,
// feature count (the unrolled 1-4, the generic 5+, and 17, above the largest unrolled count), axis
// policy, splitting rule and leaf size has to agree with the oracle: a pruning error does not crash, it
// silently drops a neighbour.

namespace Oracle = ffcl::oracle;

constexpr std::size_t kOracleFeatureCounts[] = {1, 2, 3, 4, 5, 7, 17};
constexpr std::size_t kOracleBucketSizes[]   = {1, 7, 1000};

// The library's reported distance for a squared ranking: Euclidean for floating point features, the
// (integer) square root of the squared Manhattan distance for integral ones, which is the Manhattan
// distance itself.
template <typename T>
auto reported_distance(double squared) -> double {
    if constexpr (std::is_floating_point_v<T>) {
        return std::sqrt(squared);
    } else {
        return std::round(std::sqrt(squared));
    }
}

template <typename T>
struct SearchCase {
    std::vector<T>           data;
    std::vector<std::size_t> indices;
    std::size_t              n_features;
    std::size_t              n_indexed;
};

// `n_indexed` samples are indexed; the extra sample after them is a query point that is not in the tree.
template <typename T>
auto make_search_case(std::size_t n_features, std::uint32_t seed) -> SearchCase<T> {
    constexpr std::size_t kIndexed = 150;

    auto search_case       = SearchCase<T>{};
    search_case.data       = Oracle::lattice_samples<T>(kIndexed + 1, n_features, seed, /*n_cells=*/64);
    search_case.indices    = Fixture::make_indices(kIndexed);
    search_case.n_features = n_features;
    search_case.n_indexed  = kIndexed;
    return search_case;
}

template <typename T, typename Traverser, typename Buffer>
void expect_knn_matches_oracle(const SearchCase<T>& search_case,
                               const Traverser&     searcher,
                               std::size_t          query_index,
                               std::size_t          k,
                               const Buffer&        buffer,
                               const std::string&   context) {
    const auto  n_features = search_case.n_features;
    const auto* query      = search_case.data.data() + query_index * n_features;

    const auto expected =
        Oracle::knn_squared_distances_to(query, search_case.data, n_features, search_case.n_indexed, k);

    ASSERT_EQ(buffer.size(), expected.size()) << context;

    const auto indices   = buffer.indices();
    const auto distances = buffer.distances();

    auto actual = std::vector<double>{};
    auto seen   = std::unordered_set<std::size_t>{};

    for (std::size_t position = 0; position < indices.size(); ++position) {
        const auto index = indices[position];

        ASSERT_LT(index, search_case.n_indexed) << context << ": a sample outside the index range was returned";
        EXPECT_TRUE(seen.insert(index).second) << context << ": sample " << index << " returned twice";

        const auto squared = Oracle::squared_distance_to(query, search_case.data, n_features, index);
        actual.push_back(squared);

        EXPECT_NEAR(static_cast<double>(distances[position]), reported_distance<T>(squared), 1e-4)
            << context << ": the distance reported for sample " << index << " is not its distance";
    }
    std::sort(actual.begin(), actual.end());

    // the k nearest are unique up to ties, and a tie has the same distance: compare the distances
    EXPECT_EQ(actual, expected) << context;

    if (!expected.empty()) {
        EXPECT_NEAR(static_cast<double>(buffer.furthest_distance()), reported_distance<T>(expected.back()), 1e-4)
            << context;
        EXPECT_NEAR(static_cast<double>(buffer.closest_distance()), reported_distance<T>(expected.front()), 1e-4)
            << context;
    }
    (void)searcher;
}

template <typename T>
void expect_knn_matches_brute_force() {
    using TSamplesIterator = typename std::vector<T>::iterator;

    for (const auto n_features : kOracleFeatureCounts) {
        auto search_case = make_search_case<T>(n_features, static_cast<std::uint32_t>(1000 + n_features));

        for (const auto axis : Oracle::kAxisPolicies) {
            for (const auto split : Oracle::kSplitPolicies) {
                for (const auto bucket_size : kOracleBucketSizes) {
                    auto indices  = search_case.indices;
                    auto tree     = Oracle::make_tree(search_case.data,
                                                      indices,
                                                      n_features,
                                                      Oracle::tree_options<T>(axis, split, bucket_size));
                    auto searcher = ffcl::search::SingleTreeTraverser<decltype(tree)>(std::move(tree));

                    // four indexed samples and the query point that is not in the tree
                    for (const auto query_index :
                         {std::size_t{0}, std::size_t{41}, std::size_t{99}, std::size_t{149}, search_case.n_indexed}) {
                        // 16 is the inline capacity of the buffer, 17 the first k that spills to the heap
                        for (const auto k : {std::size_t{1},
                                             std::size_t{3},
                                             std::size_t{16},
                                             std::size_t{17},
                                             std::size_t{60},
                                             search_case.n_indexed + 10}) {
                            const auto query_first =
                                search_case.data.begin() + static_cast<std::ptrdiff_t>(query_index * n_features);

                            auto buffer = searcher(ffcl::search::buffer::Unsorted<TSamplesIterator>(
                                query_first,
                                query_first + static_cast<std::ptrdiff_t>(n_features),
                                k));

                            const auto context = std::string{"features "} + std::to_string(n_features) + ", " +
                                                 Oracle::to_string(axis) + ", " + Oracle::to_string(split) +
                                                 ", bucket " + std::to_string(bucket_size) + ", query " +
                                                 std::to_string(query_index) + ", k " + std::to_string(k);

                            expect_knn_matches_oracle(search_case, searcher, query_index, k, buffer, context);
                        }
                    }
                }
            }
        }
    }
}

TEST(SearchTest, KnnMatchesBruteForceForFloatFeatures) {
    expect_knn_matches_brute_force<float>();
}

TEST(SearchTest, KnnMatchesBruteForceForDoubleFeatures) {
    expect_knn_matches_brute_force<double>();
}

TEST(SearchTest, KnnMatchesBruteForceForIntegerFeatures) {
    expect_knn_matches_brute_force<std::int32_t>();
}

// The radius of a lattice dataset is chosen so that no lattice distance is within 1/512 of it: a sample
// is either clearly inside or clearly outside, whatever the rounding.
template <typename T>
auto radii_for() -> std::vector<T> {
    if constexpr (std::is_floating_point_v<T>) {
        return {static_cast<T>(std::sqrt(0.25 + 1.0 / 512)),
                static_cast<T>(std::sqrt(1.0 + 1.0 / 512)),
                static_cast<T>(std::sqrt(4.0 + 1.0 / 512)),
                static_cast<T>(100)};
    } else {
        return {T{1}, T{3}, T{20}, T{10000}};
    }
}

template <typename T>
void expect_radius_search_matches_brute_force() {
    using TSamplesIterator = typename std::vector<T>::iterator;
    using BallViewType     = ffcl::datastruct::bounds::BallView<TSamplesIterator>;

    for (const auto n_features : kOracleFeatureCounts) {
        auto search_case = make_search_case<T>(n_features, static_cast<std::uint32_t>(2000 + n_features));

        for (const auto axis : Oracle::kAxisPolicies) {
            for (const auto split : Oracle::kSplitPolicies) {
                for (const auto bucket_size : kOracleBucketSizes) {
                    auto indices  = search_case.indices;
                    auto tree     = Oracle::make_tree(search_case.data,
                                                      indices,
                                                      n_features,
                                                      Oracle::tree_options<T>(axis, split, bucket_size));
                    auto searcher = ffcl::search::SingleTreeTraverser<decltype(tree)>(std::move(tree));

                    for (const auto query_index : {std::size_t{0}, std::size_t{77}, search_case.n_indexed}) {
                        for (const auto radius : radii_for<T>()) {
                            const auto query_first =
                                search_case.data.begin() + static_cast<std::ptrdiff_t>(query_index * n_features);

                            auto buffer = searcher(ffcl::search::buffer::Unsorted<TSamplesIterator, BallViewType>(
                                BallViewType(query_first,
                                             query_first + static_cast<std::ptrdiff_t>(n_features),
                                             radius)));

                            const auto expected =
                                Oracle::radius_neighbours_of(search_case.data.data() + query_index * n_features,
                                                             search_case.data,
                                                             n_features,
                                                             search_case.n_indexed,
                                                             static_cast<double>(radius));

                            const auto indices_found = buffer.indices();

                            auto actual = std::vector<std::size_t>(indices_found.begin(), indices_found.end());
                            std::sort(actual.begin(), actual.end());

                            EXPECT_EQ(actual, expected)
                                << "features " << n_features << ", " << Oracle::to_string(axis) << ", "
                                << Oracle::to_string(split) << ", bucket " << bucket_size << ", query " << query_index
                                << ", radius " << radius;
                        }
                    }
                }
            }
        }
    }
}

TEST(SearchTest, RadiusSearchMatchesBruteForceForFloatFeatures) {
    expect_radius_search_matches_brute_force<float>();
}

TEST(SearchTest, RadiusSearchMatchesBruteForceForDoubleFeatures) {
    expect_radius_search_matches_brute_force<double>();
}

TEST(SearchTest, RadiusSearchMatchesBruteForceForIntegerFeatures) {
    expect_radius_search_matches_brute_force<std::int32_t>();
}

// A kNN query with k = 0 asks for nothing. The capacity is the buffer's only bound, so a zero capacity
// must not be read as "unbounded".
TEST(SearchTest, KnnWithKZeroReturnsNothing) {
    auto&      data       = Fixture::two_blobs();
    const auto n_features = std::size_t{2};

    auto indices  = Fixture::make_indices(data.size() / n_features);
    auto tree     = Fixture::make_kdtree(data, indices, n_features);
    auto searcher = ffcl::search::SingleTreeTraverser<decltype(tree)>(std::move(tree));

    auto buffer = searcher(ffcl::search::buffer::Unsorted<TestSamplesIterator>(searcher.features_range_first(0),
                                                                               searcher.features_range_last(0),
                                                                               std::size_t{0}));

    EXPECT_EQ(buffer.size(), 0u) << "k = 0 returned " << buffer.size() << " samples";
}

// All samples at the same position: every neighbour is at distance zero, for every leaf size.
TEST(SearchTest, KnnOverDuplicatesReturnsKSamplesAtDistanceZero) {
    const auto n_features = std::size_t{3};
    auto       data       = std::vector<dType>(40 * n_features, 2.5F);

    for (const auto split : Oracle::kSplitPolicies) {
        for (const auto bucket_size : {std::size_t{1}, std::size_t{40}}) {
            auto indices = Fixture::make_indices(40);
            auto tree    = Oracle::make_tree(
                data,
                indices,
                n_features,
                Oracle::tree_options<dType>(Oracle::AxisPolicy::highest_variance, split, bucket_size));
            auto searcher = ffcl::search::SingleTreeTraverser<decltype(tree)>(std::move(tree));

            auto buffer = searcher(ffcl::search::buffer::Unsorted<TestSamplesIterator>(searcher.features_range_first(5),
                                                                                       searcher.features_range_last(5),
                                                                                       std::size_t{20}));

            ASSERT_EQ(buffer.size(), 20u);
            for (const auto distance : buffer.distances()) {
                EXPECT_EQ(distance, 0.0F);
            }
            auto ball = ffcl::datastruct::bounds::BallView<TestSamplesIterator>(searcher.features_range_first(5),
                                                                                searcher.features_range_last(5),
                                                                                0.5F);
            auto radius_buffer =
                searcher(ffcl::search::buffer::Unsorted<TestSamplesIterator, decltype(ball)>(std::move(ball)));

            EXPECT_EQ(radius_buffer.size(), 40u);
        }
    }
}

// WithMemory is a kNN over the samples that are not in the visited set; WithUnionFind a kNN over the
// samples of the other components. Both against the brute-force answer over the allowed samples.
TEST(SearchTest, WithMemoryAndWithUnionFindMatchBruteForce) {
    using T = dType;

    for (const auto n_features : {std::size_t{2}, std::size_t{5}}) {
        auto       data      = Oracle::lattice_samples<T>(120, n_features, 77, 64);
        const auto n_samples = data.size() / n_features;

        // visited: every third sample. Components: the samples grouped by index modulo 4.
        auto visited = std::unordered_set<std::size_t>{};
        for (std::size_t index = 0; index < n_samples; index += 3) {
            visited.insert(index);
        }
        auto union_find = ffcl::datastruct::UnionFind<std::size_t>(n_samples);
        for (std::size_t index = 4; index < n_samples; ++index) {
            union_find.merge(index, index % 4);
        }
        for (const auto bucket_size : {std::size_t{1}, std::size_t{10}}) {
            auto indices  = Fixture::make_indices(n_samples);
            auto tree     = Oracle::make_tree(data,
                                              indices,
                                              n_features,
                                              Oracle::tree_options<T>(Oracle::AxisPolicy::maximum_spread,
                                                                      Oracle::SplitPolicy::quickselect_median,
                                                                      bucket_size));
            auto searcher = ffcl::search::SingleTreeTraverser<decltype(tree)>(std::move(tree));

            for (const auto query_index : {std::size_t{1}, std::size_t{50}, std::size_t{119}}) {
                for (const auto k : {std::size_t{1}, std::size_t{5}, std::size_t{30}}) {
                    const auto* query = data.data() + query_index * n_features;

                    const auto expected_for = [&](const auto& allowed) {
                        auto distances = std::vector<double>{};
                        for (std::size_t index = 0; index < n_samples; ++index) {
                            if (allowed(index)) {
                                distances.push_back(Oracle::squared_distance_to(query, data, n_features, index));
                            }
                        }
                        std::sort(distances.begin(), distances.end());
                        distances.resize(std::min(k, distances.size()));
                        return distances;
                    };
                    const auto actual_of = [&](const auto& buffer) {
                        auto distances = std::vector<double>{};
                        for (const auto index : buffer.indices()) {
                            distances.push_back(Oracle::squared_distance_to(query, data, n_features, index));
                        }
                        std::sort(distances.begin(), distances.end());
                        return distances;
                    };
                    {
                        auto buffer = searcher(ffcl::search::buffer::WithMemory<TestSamplesIterator>(
                            searcher.features_range_first(query_index),
                            searcher.features_range_last(query_index),
                            visited,
                            k));

                        for (const auto index : buffer.indices()) {
                            EXPECT_EQ(visited.count(index), 0u) << "visited sample " << index << " returned";
                        }
                        EXPECT_EQ(actual_of(buffer),
                                  expected_for([&](std::size_t index) { return visited.count(index) == 0; }))
                            << "WithMemory, features " << n_features << ", query " << query_index << ", k " << k;
                    }
                    {
                        const auto representative = union_find.find(query_index);

                        auto buffer = searcher(ffcl::search::buffer::WithUnionFind<TestSamplesIterator>(
                            searcher.features_range_first(query_index),
                            searcher.features_range_last(query_index),
                            union_find,
                            representative,
                            k));

                        EXPECT_EQ(actual_of(buffer), expected_for([&](std::size_t index) {
                                      return union_find.find(index) != representative;
                                  }))
                            << "WithUnionFind, features " << n_features << ", query " << query_index << ", k " << k;
                    }
                }
            }
        }
    }
}

// A ball wider than the square root of the feature type's maximum still holds every sample. The node test of the
// radius walk squared the radius in the feature type: 65536 squared is 0 in 32 bits (and undefined behaviour in a
// signed type), so the walk pruned every node but the query's own.
TEST(SearchTest, AnIntegralBallWiderThanTheSquareRootOfTheMaximumHoldsEverySample) {
    using IntegerType     = std::int32_t;
    using IntegerIterator = std::vector<IntegerType>::iterator;
    using BallViewType    = ffcl::datastruct::bounds::BallView<IntegerIterator>;

    constexpr std::size_t kFeatures = 2;
    constexpr std::size_t kSamples  = 200;

    auto data = std::vector<IntegerType>(kSamples * kFeatures);
    for (std::size_t index = 0; index < kSamples; ++index) {
        data[index * kFeatures]     = static_cast<IntegerType>(index % 50);
        data[index * kFeatures + 1] = static_cast<IntegerType>(index / 50);
    }
    auto every_index = std::vector<std::size_t>(kSamples);
    std::iota(every_index.begin(), every_index.end(), std::size_t{0});

    for (const std::size_t bucket_size : {1u, 4u, 40u}) {
        auto indices  = Fixture::make_indices(kSamples);
        auto tree     = Fixture::make_kdtree(data, indices, kFeatures, bucket_size);
        auto searcher = ffcl::search::SingleTreeTraverser<decltype(tree)>(std::move(tree));

        for (const auto radius : {IntegerType{65536}, IntegerType{100000}, std::numeric_limits<IntegerType>::max()}) {
            for (const std::size_t query : {std::size_t{0}, kSamples - 1}) {
                auto ball =
                    BallViewType(searcher.features_range_first(query), searcher.features_range_last(query), radius);
                auto buffer = searcher(ffcl::search::buffer::Unsorted<IntegerIterator, BallViewType>(std::move(ball)));
                auto inside = buffer.indices();
                std::sort(inside.begin(), inside.end());
                EXPECT_EQ(inside, every_index)
                    << "bucket " << bucket_size << ", radius " << radius << ", query " << query;
            }
        }
    }
}

}  // namespace
