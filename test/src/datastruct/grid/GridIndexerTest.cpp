#include <gtest/gtest.h>

#include "ffcl/datastruct/grid/GridIndexer.hpp"

#include "base_fixtures/GridFixtures.hpp"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace {

namespace Fixture = ffcl::fixtures::grid;

using IndexerType = ffcl::datastruct::grid::GridIndexer<std::vector<float>::iterator>;

auto brute_force_radius(const std::vector<float>& data,
                        std::size_t               n_samples,
                        std::size_t               n_features,
                        std::size_t               query_index,
                        float                     radius) -> std::vector<std::size_t> {
    auto       neighbours     = std::vector<std::size_t>{};
    const auto squared_radius = static_cast<double>(radius) * static_cast<double>(radius);

    for (std::size_t sample_index = 0; sample_index < n_samples; ++sample_index) {
        const auto squared_distance =
            Fixture::reference_squared_euclidean_distance(data.data() + query_index * n_features,
                                                          data.data() + sample_index * n_features,
                                                          n_features);

        if (static_cast<double>(squared_distance) < squared_radius) {
            neighbours.push_back(sample_index);
        }
    }
    return neighbours;
}

// The grid index names the sample range a tree index names, and its feature ranges point into the flat
// sample array.
TEST(GridIndexerTest, ExposesTheSampleRange) {
    const auto n_features = std::size_t{2};
    auto       data       = Fixture::uniform_samples(/*n_samples=*/300, n_features, 0.0F, /*extent=*/20.0F);

    const auto indexer = IndexerType(data.begin(), data.end(), n_features, IndexerType::Options().radius(0.8F));

    EXPECT_EQ(indexer.n_samples(), 300u);
    EXPECT_EQ(indexer.n_features(), n_features);
    EXPECT_EQ(indexer.radius(), 0.8F);
    EXPECT_EQ(indexer.squared_radius(), static_cast<double>(0.8F) * static_cast<double>(0.8F));

    for (const std::size_t sample_index : {std::size_t{0}, std::size_t{17}, std::size_t{299}}) {
        EXPECT_EQ(indexer.features_range_first(sample_index), data.begin() + sample_index * n_features);
        EXPECT_EQ(indexer.features_range_last(sample_index), data.begin() + (sample_index + 1) * n_features);
    }
}

// The radius query returns exactly the samples strictly within the radius, the query itself included.
TEST(GridIndexerTest, RangeSearchMatchesTheBruteForceNeighbourhood) {
    for (const auto n_features : {std::size_t{1}, std::size_t{2}, std::size_t{3}}) {
        auto       data      = Fixture::uniform_samples(/*n_samples=*/400, n_features, 0.0F, /*extent=*/20.0F);
        const auto n_samples = data.size() / n_features;
        const auto radius    = 0.8F;

        const auto indexer = IndexerType(data.begin(), data.end(), n_features, IndexerType::Options().radius(radius));

        for (std::size_t query_index = 0; query_index < n_samples; ++query_index) {
            auto actual = std::vector<std::size_t>{};
            indexer.range_search(indexer.features_range_first(query_index),
                                 indexer.features_range_last(query_index),
                                 radius,
                                 [&actual](const std::size_t& neighbour_index) {
                                     actual.push_back(neighbour_index);
                                     return false;
                                 });
            std::sort(actual.begin(), actual.end());

            EXPECT_EQ(actual, brute_force_radius(data, n_samples, n_features, query_index, radius))
                << "n_features " << n_features << " query " << query_index;
        }
    }
}

// The visitor's return value stops the query early, which is what the core-sample phase relies on.
TEST(GridIndexerTest, RangeSearchStopsWhenTheVisitorAsks) {
    const auto n_features = std::size_t{2};
    auto       data       = std::vector<float>{};
    for (std::size_t sample_index = 0; sample_index < 40; ++sample_index) {
        data.insert(data.end(), {static_cast<float>(sample_index) * 0.1F, 0.0F});
    }
    const auto radius = 1.0F;

    const auto indexer = IndexerType(data.begin(), data.end(), n_features, IndexerType::Options().radius(radius));

    std::size_t n_visited = 0;
    const bool  stopped   = indexer.range_search(indexer.features_range_first(20),
                                                 indexer.features_range_last(20),
                                                 radius,
                                                 [&n_visited](const std::size_t&) {
                                                  ++n_visited;
                                                  return n_visited == 3;
                                                 });

    EXPECT_TRUE(stopped);
    EXPECT_EQ(n_visited, 3u);
}

// A feature count above the cap, a zero radius and an empty sample set are refused: the constructor
// throws so that a caller who asked for a grid learns it cannot have one.
// The cells are sized from the grid's radius, so another query radius cannot be answered: a smaller one
// used to return every sample of the query's own cell (beyond that radius), a larger one missed the
// samples outside the cell neighbourhood. It is refused instead.
TEST(GridIndexerTest, RangeSearchRefusesARadiusOrAQueryShapeOtherThanTheGridOne) {
    auto data = std::vector<float>{0.0F, 0.0F, 0.3F, 0.0F, 0.6F, 0.0F, 3.0F, 0.0F};

    const auto indexer = IndexerType(data.begin(), data.end(), 2, IndexerType::Options().radius(1.0F));

    auto found   = std::vector<std::size_t>{};
    auto collect = [&found](std::size_t sample_index) {
        found.push_back(sample_index);
        return false;
    };
    for (const auto radius : {0.1F, 4.0F, std::numeric_limits<float>::quiet_NaN()}) {
        EXPECT_THROW(
            indexer.range_search(indexer.features_range_first(0), indexer.features_range_last(0), radius, collect),
            std::invalid_argument)
            << "radius " << radius;
    }
    // and a query of another feature count (shape checks are always on)
    EXPECT_THROW(
        indexer.range_search(indexer.features_range_first(0), indexer.features_range_first(0) + 1, 1.0F, collect),
        std::invalid_argument);

    found.clear();
    indexer.range_search(indexer.features_range_first(0), indexer.features_range_last(0), 1.0F, collect);
    std::sort(found.begin(), found.end());
    EXPECT_EQ(found, (std::vector<std::size_t>{0, 1, 2}));
}

// Integral features are ranked by the Manhattan distance, which the Euclidean cells do not bound: with
// radius 5, (0,0) and (3,3) share a cell, so the grid reported them as neighbours although their Manhattan
// distance is 6. The grid refuses integral features; DBSCAN runs them on the tree.
TEST(GridIndexerTest, RefusesIntegralFeatures) {
    using IntIndexerType = ffcl::datastruct::grid::GridIndexer<std::vector<int>::iterator>;

    auto data = std::vector<int>{0, 0, 3, 3, 0, 1};

    EXPECT_FALSE(IntIndexerType::can_build(2, 5));
    EXPECT_THROW(IntIndexerType(data.begin(), data.end(), 2, IntIndexerType::Options().radius(5)),
                 std::invalid_argument);
}

TEST(GridIndexerTest, RefusesTheGridsItCannotBuild) {
    auto data = Fixture::uniform_samples(/*n_samples=*/10, /*n_features=*/4, 0.0F, /*extent=*/1.0F);

    EXPECT_FALSE(IndexerType::can_build(4, 0.5F));
    EXPECT_FALSE(IndexerType::can_build(0, 0.5F));
    EXPECT_FALSE(IndexerType::can_build(2, 0.0F));
    // An infinite radius passes `radius > 0` but has no cell width; the grid must not be built for it.
    EXPECT_FALSE(IndexerType::can_build(2, std::numeric_limits<float>::infinity()));
    EXPECT_FALSE(IndexerType::can_build(2, std::numeric_limits<float>::quiet_NaN()));
    EXPECT_TRUE(IndexerType::can_build(2, 0.5F));

    EXPECT_THROW(IndexerType(data.begin(), data.end(), 4, IndexerType::Options().radius(0.5F)), std::invalid_argument);
    EXPECT_THROW(IndexerType(data.begin(), data.end(), 2, IndexerType::Options().radius(0.0F)), std::invalid_argument);
    EXPECT_THROW(IndexerType(data.begin(), data.begin(), 2, IndexerType::Options().radius(0.5F)),
                 std::invalid_argument);
}

// The trait split is what lets DBSCAN accept a grid and HDBSCAN reject it at compile time.
TEST(GridIndexerTest, ModelsTheRadiusCapabilityOnly) {
    static_assert(ffcl::common::is_radius_index_v<IndexerType>, "a grid is a radius index");
    static_assert(!ffcl::common::is_tree_index_v<IndexerType>, "a grid is not a tree index");
    static_assert(!ffcl::common::is_knn_index_v<IndexerType>, "a grid does not answer k-nearest queries");
}

}  // namespace
