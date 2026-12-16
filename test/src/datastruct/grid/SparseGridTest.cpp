#include <gtest/gtest.h>

#include "ffcl/datastruct/grid/SparseGrid.hpp"
#include "ffcl/dbscan/GridDBSCAN.hpp"

#include "base_fixtures/GridFixtures.hpp"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace {

namespace Fixture = ffcl::fixtures::grid;

using GridType = Fixture::GridType;

// Every sample lands in the cell its own coordinates say it should, the occupied cells come out sorted
// by key, and the samples of a cell stay contiguous and in index order.
TEST(SparseGridTest, BucketsEverySampleIntoTheCellItsCoordinatesGive) {
    for (const auto n_features : {std::size_t{1}, std::size_t{2}, std::size_t{3}}) {
        auto       data      = Fixture::uniform_samples(/*n_samples=*/500, n_features, 0.0F, /*extent=*/20.0F);
        const auto n_samples = data.size() / n_features;

        auto grid = GridType{};
        ASSERT_TRUE(
            grid.build(ffcl::SamplesView<float>(data.data(), n_samples, n_features), GridType::Options().radius(0.8F)))
            << "n_features " << n_features;

        ASSERT_EQ(grid.sample_cell().size(), n_samples);
        ASSERT_EQ(grid.cell_start().size(), grid.size() + 1);
        ASSERT_EQ(grid.cell_items().size(), n_samples);

        // the occupied keys are strictly increasing
        for (std::size_t cell = 1; cell < grid.size(); ++cell) {
            EXPECT_LT(grid.cell_key()[cell - 1], grid.cell_key()[cell]);
        }

        // every sample appears exactly once, in the cell the grid recorded for it
        auto seen = std::vector<int>(n_samples, 0);
        for (std::size_t cell = 0; cell < grid.size(); ++cell) {
            EXPECT_GT(grid.cell_size(cell), 0u);
            for (auto item = grid.cell_start()[cell]; item < grid.cell_start()[cell + 1]; ++item) {
                const auto sample = grid.cell_items()[item];
                ++seen[sample];
                EXPECT_EQ(grid.sample_cell()[sample], cell);
                EXPECT_EQ(grid.key_of(sample), grid.cell_key()[cell]);
            }
            // samples of one cell keep their index order
            EXPECT_TRUE(
                std::is_sorted(grid.cell_items().begin() + static_cast<std::ptrdiff_t>(grid.cell_start()[cell]),
                               grid.cell_items().begin() + static_cast<std::ptrdiff_t>(grid.cell_start()[cell + 1])));
        }
        EXPECT_EQ(std::count(seen.begin(), seen.end(), 1), static_cast<std::ptrdiff_t>(n_samples));
    }
}

// The radix-sorted bucketing path has to agree with a plain stable sort by key: the same occupied
// cells, the same samples per cell, still in index order.
TEST(SparseGridTest, SortBucketingMatchesAStableSortByKey) {
    const auto n_features = std::size_t{2};
    // a wide box with a small radius, so the padded grid is far too large for the counting pass
    auto       data      = Fixture::uniform_samples(/*n_samples=*/2000, n_features, 0.0F, /*extent=*/400.0F);
    const auto n_samples = data.size() / n_features;

    auto grid = GridType{};
    ASSERT_TRUE(
        grid.build(ffcl::SamplesView<float>(data.data(), n_samples, n_features), GridType::Options().radius(0.5F)));
    ASSERT_GT(grid.table_cells(), GridType::kMaxTableCellCount);

    // reference: stable-sort the samples by key
    auto keys  = std::vector<std::uint64_t>(n_samples);
    auto order = std::vector<std::size_t>(n_samples);
    for (std::size_t sample = 0; sample < n_samples; ++sample) {
        keys[sample]  = grid.key_of(sample);
        order[sample] = sample;
    }
    std::stable_sort(order.begin(), order.end(), [&](std::size_t left, std::size_t right) {
        return keys[left] < keys[right];
    });

    auto expected_keys  = std::vector<std::uint64_t>{};
    auto expected_items = std::vector<std::size_t>{};
    for (const auto sample : order) {
        if (expected_keys.empty() || expected_keys.back() != keys[sample]) {
            expected_keys.push_back(keys[sample]);
        }
        expected_items.push_back(sample);
    }

    EXPECT_EQ(grid.cell_key(), expected_keys);
    EXPECT_EQ(grid.cell_items(), expected_items);
}

// A grid of one row per sample in one dimension, so the row and cursor strategies are exercised with
// the smallest possible row space.
TEST(SparseGridTest, OneDimensionalGridHasOneCellPerOccupiedSlot) {
    auto       data      = Fixture::uniform_samples(/*n_samples=*/300, /*n_features=*/1, 0.0F, /*extent=*/20.0F);
    const auto n_samples = data.size();

    auto grid = GridType{};
    ASSERT_TRUE(grid.build(ffcl::SamplesView<float>(data.data(), n_samples, 1), GridType::Options().radius(0.5F)));

    EXPECT_EQ(grid.n_features(), 1u);
    EXPECT_EQ(grid.n_rows(), 1u);
    EXPECT_EQ(grid.last_cells(), grid.table_cells());

    // one dimension: the key is the coordinate, so the occupied keys are the coordinates themselves
    for (std::size_t cell = 0; cell < grid.size(); ++cell) {
        EXPECT_EQ(grid.cell_key()[cell], static_cast<std::uint64_t>(grid.cell_last()[cell]));
        EXPECT_EQ(grid.cell_row()[cell], 0u);
    }
}

// A radius of zero, no features and more than three features are all refused, which is what makes the
// caller fall back to the tree.
TEST(SparseGridTest, RefusesTheGridsItCannotBuild) {
    auto data = Fixture::uniform_samples(/*n_samples=*/10, /*n_features=*/4, 0.0F, /*extent=*/1.0F);

    auto grid = GridType{};
    EXPECT_FALSE(
        grid.build(ffcl::SamplesView<float>(data.data(), 10, /*n_features=*/4), GridType::Options().radius(0.5F)));
    EXPECT_FALSE(
        grid.build(ffcl::SamplesView<float>(data.data(), 10, /*n_features=*/0), GridType::Options().radius(0.5F)));
}

// No samples is an empty grid, not a refusal: no cells, no neighbours, and a DBSCAN over it labels nothing.
// The bounds of an empty grid used to stay at their sentinels, and the cell count of each axis was cast from
// their negative (float) or infinite (double) difference, which is undefined.
TEST(SparseGridTest, NoSamplesBuildAnEmptyGrid) {
    auto data = std::vector<float>{};
    for (const auto n_features : {std::size_t{1}, std::size_t{2}, std::size_t{3}}) {
        auto grid = GridType{};
        ASSERT_TRUE(grid.build(ffcl::SamplesView<float>(data.data(), 0, n_features), GridType::Options().radius(0.5F)))
            << "n_features " << n_features;
        EXPECT_EQ(grid.n_samples(), 0u);
        EXPECT_EQ(grid.size(), 0u);
        EXPECT_TRUE(grid.cell_items().empty());
        EXPECT_TRUE(ffcl::dbscan::GridDBSCAN<GridType>().predict(grid).empty());
    }

    auto double_data = std::vector<double>{};
    auto double_grid = ffcl::datastruct::grid::SparseGrid<ffcl::SamplesView<double>>{};
    EXPECT_TRUE(double_grid.build(ffcl::SamplesView<double>(double_data.data(), 0, 2),
                                  decltype(double_grid)::Options().radius(0.5)));
    EXPECT_EQ(double_grid.size(), 0u);
}

// The samples of one cell are all within the radius of each other, which is the property the phases
// rely on to skip distance computations inside a cell.
TEST(SparseGridTest, SamplesOfOneCellAreAlwaysNeighbours) {
    const auto n_features = std::size_t{3};
    const auto radius     = 1.0F;
    auto       data       = Fixture::uniform_samples(/*n_samples=*/2000, n_features, 0.0F, /*extent=*/30.0F);
    const auto n_samples  = data.size() / n_features;

    auto grid = GridType{};
    ASSERT_TRUE(
        grid.build(ffcl::SamplesView<float>(data.data(), n_samples, n_features), GridType::Options().radius(radius)));

    for (std::size_t cell = 0; cell < grid.size(); ++cell) {
        for (auto first = grid.cell_start()[cell]; first < grid.cell_start()[cell + 1]; ++first) {
            for (auto second = first + 1; second < grid.cell_start()[cell + 1]; ++second) {
                const auto squared_distance =
                    Fixture::reference_squared_euclidean_distance(data.data() + grid.cell_items()[first] * n_features,
                                                                  data.data() + grid.cell_items()[second] * n_features,
                                                                  n_features);

                EXPECT_LT(squared_distance, radius * radius);
            }
        }
    }
}

// The radius search of the grid indexer visits exactly the samples the definition names, the query sample
// included, and stops when the visitor asks it to.
TEST(SparseGridTest, RadiusSearchMatchesTheBruteForce) {
    const auto n_features = std::size_t{2};
    const auto radius     = 1.0F;
    auto       data       = Fixture::uniform_samples(/*n_samples=*/600, n_features, 0.0F, /*extent=*/20.0F);
    const auto n_samples  = data.size() / n_features;

    auto grid = GridType{};
    ASSERT_TRUE(
        grid.build(ffcl::SamplesView<float>(data.data(), n_samples, n_features), GridType::Options().radius(radius)));

    const auto squared_radius = static_cast<double>(radius) * static_cast<double>(radius);

    for (std::size_t query_index = 0; query_index < n_samples; query_index += 41) {
        auto expected = std::vector<std::size_t>{};
        for (std::size_t sample_index = 0; sample_index < n_samples; ++sample_index) {
            const auto squared_distance =
                Fixture::reference_squared_euclidean_distance(data.data() + query_index * n_features,
                                                              data.data() + sample_index * n_features,
                                                              n_features);
            if (static_cast<double>(squared_distance) < squared_radius) {
                expected.push_back(sample_index);
            }
        }

        auto actual = std::vector<std::size_t>{};
        grid.radius_search(query_index, squared_radius, [&actual](std::size_t neighbour_index) {
            actual.push_back(neighbour_index);
            return false;
        });

        std::sort(actual.begin(), actual.end());
        EXPECT_EQ(actual, expected) << "query " << query_index;

        auto       n_visited = std::size_t{0};
        const bool stopped   = grid.radius_search(query_index, squared_radius, [&n_visited](std::size_t) {
            ++n_visited;
            return n_visited == 2;
        });
        EXPECT_EQ(stopped, expected.size() >= 2) << "query " << query_index;
        EXPECT_EQ(n_visited, std::min<std::size_t>(2, expected.size())) << "query " << query_index;
    }
}

// The options derive the squared radius once, so a caller that only sets the radius never has to square it.
// The stencil and the cell adjacency reach the grid's own radius and no further, so a search with a wider
// radius cannot be answered: it is refused rather than missing the samples beyond the grid's reach. A narrower
// radius is answered exactly, every candidate's distance being tested.
TEST(SparseGridTest, RadiusSearchRefusesARadiusWiderThanTheGrids) {
    auto data = std::vector<float>{0.0F, 0.0F, 0.3F, 0.0F, 0.6F, 0.0F, 3.0F, 0.0F};
    auto grid = GridType{};
    ASSERT_TRUE(grid.build(ffcl::SamplesView<float>(data.data(), 4, 2), GridType::Options().radius(1.0F)));

    const auto search = [&grid](double squared_radius) {
        auto neighbours = std::vector<std::size_t>{};
        grid.radius_search(0, squared_radius, [&neighbours](std::size_t neighbour_index) {
            neighbours.push_back(neighbour_index);
            return false;
        });
        std::ranges::sort(neighbours);
        return neighbours;
    };
    EXPECT_EQ(search(1.0), (std::vector<std::size_t>{0, 1, 2}));
    EXPECT_EQ(search(0.01), (std::vector<std::size_t>{0}));
    EXPECT_THROW(search(16.0), std::invalid_argument);
    EXPECT_THROW(search(std::numeric_limits<double>::quiet_NaN()), std::invalid_argument);
}

// The grid does not validate its samples (the dispatchers do, unless FFCL_VALIDATE_INPUT is off). A NaN
// coordinate must still never reach a float-to-integer conversion: it takes cell 0 on its axis, and an axis
// whose every coordinate is NaN has no extent, so the grid is refused and the tree takes over.
TEST(SparseGridTest, NaNCoordinatesAreNeverConvertedToACell) {
    const auto nan = std::numeric_limits<float>::quiet_NaN();

    auto one_nan = std::vector<float>{0.0F, 0.0F, 3.0F, nan, 1.0F, 4.0F};
    auto grid    = GridType{};
    EXPECT_TRUE(grid.build(ffcl::SamplesView<float>(one_nan.data(), 3, 2), GridType::Options().radius(1.0F)));

    auto nan_axis = std::vector<float>{0.0F, nan, 3.0F, nan, 1.0F, nan};
    EXPECT_FALSE(grid.build(ffcl::SamplesView<float>(nan_axis.data(), 3, 2), GridType::Options().radius(1.0F)));
}

TEST(SparseGridTest, OptionsDeriveTheSquaredRadius) {
    const auto options = GridType::Options().radius(0.5F);

    EXPECT_FLOAT_EQ(options.radius_, 0.5F);
    EXPECT_DOUBLE_EQ(options.squared_radius_, 0.25);

    auto grid = GridType{};
    grid.set_options(options);

    EXPECT_FLOAT_EQ(grid.radius(), 0.5F);
    EXPECT_DOUBLE_EQ(grid.squared_radius(), 0.25);
}

// Rebuilding a grid gives the same grid: the bucketing state is reset, not appended to.
TEST(SparseGridTest, RebuildingReplacesThePreviousGrid) {
    const auto n_features = std::size_t{2};
    auto       data       = Fixture::uniform_samples(/*n_samples=*/400, n_features, 0.0F, /*extent=*/20.0F);
    const auto n_samples  = data.size() / n_features;
    const auto samples    = ffcl::SamplesView<float>(data.data(), n_samples, n_features);

    auto once = GridType{};
    ASSERT_TRUE(once.build(samples, GridType::Options().radius(0.8F)));

    auto twice = GridType{};
    ASSERT_TRUE(twice.build(samples, GridType::Options().radius(0.8F)));
    ASSERT_TRUE(twice.build(samples, GridType::Options().radius(0.8F)));

    EXPECT_EQ(twice.size(), once.size());
    EXPECT_EQ(twice.cell_key(), once.cell_key());
    EXPECT_EQ(twice.cell_start(), once.cell_start());
    EXPECT_EQ(twice.cell_items(), once.cell_items());
    EXPECT_EQ(twice.sample_cell(), once.sample_cell());
    // the stencil and the adjacency are rebuilt too, not appended to
    EXPECT_EQ(twice.adjacency().neighbour_start(), once.adjacency().neighbour_start());
    EXPECT_EQ(twice.adjacency().neighbour_cells(), once.adjacency().neighbour_cells());
}

}  // namespace
