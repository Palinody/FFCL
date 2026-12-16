#include <gtest/gtest.h>

#include "ffcl/datastruct/grid/SparseGrid.hpp"

#include "base_fixtures/GridFixtures.hpp"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <numeric>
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
        ASSERT_TRUE(grid.build(data.begin(), data.end(), n_features, GridType::Options().radius(0.8F)))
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
    ASSERT_TRUE(grid.build(data.begin(), data.end(), n_features, GridType::Options().radius(0.5F)));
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
    auto data = Fixture::uniform_samples(/*n_samples=*/300, /*n_features=*/1, 0.0F, /*extent=*/20.0F);

    auto grid = GridType{};
    ASSERT_TRUE(grid.build(data.begin(), data.end(), 1, GridType::Options().radius(0.5F)));

    EXPECT_EQ(grid.dim(), 1u);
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
    EXPECT_FALSE(grid.build(data.begin(), data.end(), 4, GridType::Options().radius(0.5F)));
    EXPECT_FALSE(grid.build(data.begin(), data.end(), 0, GridType::Options().radius(0.5F)));
}

// The row and the last-axis coordinate of a cell are stored in 32 bits, so a grid with more than 2^32 - 1
// cells along its last axis is refused instead of wrapping them.
TEST(SparseGridTest, RefusesALastAxisOfMoreThan2Pow32Cells) {
    // a cell width of 0.9 along an extent of 1e10: about 1.1e10 cells
    auto data = std::vector<float>{0.0F, 1e10F};

    auto grid = GridType{};
    EXPECT_FALSE(grid.build(data.begin(), data.end(), 1, GridType::Options().radius(1.0F)));

    // the same extent on the first of two axes is a long column of rows, refused for the same reason
    auto two_features = std::vector<float>{0.0F, 0.0F, 1e10F, 0.0F};
    EXPECT_FALSE(grid.build(two_features.begin(), two_features.end(), 2, GridType::Options().radius(1.0F)));

    // and an extent that fits is still built
    auto narrow = std::vector<float>{0.0F, 1e9F};
    EXPECT_TRUE(grid.build(narrow.begin(), narrow.end(), 1, GridType::Options().radius(1.0F)));
}

// The grid does not validate its samples (GridIndexer does, unless FFCL_VALIDATE_INPUT is off), so a NaN
// coordinate must not reach a float-to-integer conversion, which is undefined behaviour (UBSan
// float-cast-overflow): a NaN sample takes cell 0 on that axis and an all-NaN axis is refused.
TEST(SparseGridTest, NaNCoordinatesAreNeverConvertedToACell) {
    const auto nan = std::numeric_limits<float>::quiet_NaN();

    auto data = std::vector<float>{0.0F, 0.0F, 3.0F, nan, 1.0F, 4.0F};
    auto grid = GridType{};
    ASSERT_TRUE(grid.build(data.begin(), data.end(), 2, GridType::Options().radius(1.0F)));
    EXPECT_EQ(grid.n_samples(), std::size_t{3});
    EXPECT_EQ(grid.cell_items().size(), std::size_t{3});

    auto nan_axis = std::vector<float>{0.0F, nan, 3.0F, nan, 1.0F, nan};
    EXPECT_FALSE(grid.build(nan_axis.begin(), nan_axis.end(), 2, GridType::Options().radius(1.0F)));
}

// The samples of one cell are all within the radius of each other, which is the property the phases
// rely on to skip distance computations inside a cell.
TEST(SparseGridTest, SamplesOfOneCellAreAlwaysNeighbours) {
    const auto n_features = std::size_t{3};
    const auto radius     = 1.0F;
    auto       data       = Fixture::uniform_samples(/*n_samples=*/2000, n_features, 0.0F, /*extent=*/30.0F);

    auto grid = GridType{};
    ASSERT_TRUE(grid.build(data.begin(), data.end(), n_features, GridType::Options().radius(radius)));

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

}  // namespace
