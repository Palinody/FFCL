#include <gtest/gtest.h>

#include "ffcl/datastruct/grid/CellStencil.hpp"
#include "ffcl/datastruct/grid/SparseGrid.hpp"

#include "base_fixtures/GridFixtures.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace {

namespace Fixture = ffcl::fixtures::grid;

using GridType    = Fixture::GridType;
using StencilType = Fixture::StencilType;

auto make_stencil(const GridType& grid) -> StencilType {
    return StencilType(StencilType::Options()
                           .n_features(grid.n_features())
                           .reach(grid.reach())
                           .gap_limit(grid.gap_limit())
                           .stride(grid.strides())
                           .row_stride(grid.row_strides()));
}

// Decode a key delta back into the per-axis offset it stands for. The delta is applied to the centre of
// the padded grid first, so the key it is decoded from is never negative.
auto offsets_of(const GridType& grid, const std::vector<std::ptrdiff_t>& keys, const std::vector<std::size_t>& strides)
    -> std::vector<std::vector<int>> {
    auto offsets = std::vector<std::vector<int>>{};

    std::ptrdiff_t centre = 0;
    for (std::size_t axis = 0; axis < strides.size(); ++axis) {
        centre += static_cast<std::ptrdiff_t>(grid.reach()) * static_cast<std::ptrdiff_t>(strides[axis]);
    }

    for (const auto key : keys) {
        const auto absolute = static_cast<std::uint64_t>(centre + key);

        auto decoded = std::vector<int>(strides.size());
        for (std::size_t axis = 0; axis < strides.size(); ++axis) {
            const auto axis_cells = static_cast<std::uint64_t>(grid.cells(axis) + 2 * grid.reach());
            decoded[axis] = static_cast<int>((absolute / strides[axis]) % axis_cells) - static_cast<int>(grid.reach());
        }
        offsets.push_back(std::move(decoded));
    }
    return offsets;
}

auto cell_offsets_of(const GridType& grid, const std::vector<std::ptrdiff_t>& keys) -> std::vector<std::vector<int>> {
    return offsets_of(grid, keys, grid.strides());
}

// A row offset is a delta of the row space, whose strides are the cell strides without the last axis.
auto row_offsets_of(const GridType& grid, const std::vector<std::ptrdiff_t>& keys) -> std::vector<std::vector<int>> {
    if (grid.n_features() == 1) {
        return std::vector<std::vector<int>>(keys.size(), std::vector<int>(1, 0));
    }
    return offsets_of(grid, keys, grid.row_strides());
}

// The stencil holds exactly the offsets a radius can reach, without the cell itself, and they are
// ordered closest first.
TEST(CellStencilTest, HoldsEveryReachableOffsetClosestFirst) {
    for (const auto n_features : {std::size_t{1}, std::size_t{2}, std::size_t{3}}) {
        auto       data      = Fixture::uniform_samples(/*n_samples=*/200, n_features, 0.0F, /*extent=*/20.0F);
        const auto n_samples = data.size() / n_features;

        auto grid = GridType{};
        ASSERT_TRUE(
            grid.build(ffcl::SamplesView<float>(data.data(), n_samples, n_features), GridType::Options().radius(0.8F)));

        const auto stencil = make_stencil(grid);

        ASSERT_EQ(stencil.reach(), grid.reach());

        // every offset is inside the reach box on every axis, none is the zero offset, and all are
        // reachable
        auto seen = std::vector<std::vector<int>>{};
        for (const auto& offset : cell_offsets_of(grid, stencil.offset_keys())) {
            auto is_zero = true;
            for (const auto value : offset) {
                EXPECT_LE(std::abs(value), static_cast<int>(grid.reach()));
                is_zero = is_zero && value == 0;
            }
            EXPECT_FALSE(is_zero);
            seen.push_back(offset);
        }
        // no duplicates
        auto sorted = seen;
        std::sort(sorted.begin(), sorted.end());
        EXPECT_EQ(std::unique(sorted.begin(), sorted.end()), sorted.end());

        // the count is the reachable part of the (2 * reach + 1)^dim box minus the cell itself
        auto       expected     = std::size_t{0};
        const auto span         = 2 * grid.reach() + 1;
        auto       combinations = std::size_t{1};
        for (std::size_t axis = 0; axis < grid.n_features(); ++axis) {
            combinations *= span;
        }
        for (std::size_t combination = 0; combination < combinations; ++combination) {
            auto remainder = combination;
            auto gap       = 0;
            auto is_zero   = true;
            for (std::size_t axis = 0; axis < grid.n_features(); ++axis) {
                const auto value = static_cast<int>(remainder % span) - static_cast<int>(grid.reach());
                remainder /= span;
                if (value != 0) {
                    is_zero = false;
                }
                const auto outside = value > 1 ? value - 1 : (value < -1 ? -value - 1 : 0);
                gap += outside * outside;
            }
            if (!is_zero && static_cast<double>(gap) < grid.gap_limit()) {
                ++expected;
            }
        }
        EXPECT_EQ(stencil.offset_keys().size(), expected) << "n_features " << n_features;

        // closest first
        auto previous_gap = 0;
        for (const auto& offset : seen) {
            auto gap = 0;
            for (const auto value : offset) {
                const auto outside = value > 1 ? value - 1 : (value < -1 ? -value - 1 : 0);
                gap += outside * outside;
            }
            EXPECT_GE(gap, previous_gap);
            previous_gap = gap;
        }
    }
}

// The row stencil is the same enumeration over the first dim - 1 axes, and it keeps the all-zero
// offset because there it means "this row against itself".
TEST(CellStencilTest, RowOffsetsKeepTheRowItself) {
    for (const auto n_features : {std::size_t{1}, std::size_t{2}, std::size_t{3}}) {
        auto       data      = Fixture::uniform_samples(/*n_samples=*/200, n_features, 0.0F, /*extent=*/20.0F);
        const auto n_samples = data.size() / n_features;

        auto grid = GridType{};
        ASSERT_TRUE(
            grid.build(ffcl::SamplesView<float>(data.data(), n_samples, n_features), GridType::Options().radius(0.8F)));

        const auto stencil = make_stencil(grid);

        const auto& row_keys = stencil.row_offset_keys();
        const auto& row_gaps = stencil.row_offset_gaps();

        ASSERT_EQ(row_keys.size(), row_gaps.size());
        ASSERT_FALSE(row_keys.empty());

        auto zero_offsets = std::size_t{0};
        for (std::size_t index = 0; index < row_keys.size(); ++index) {
            if (row_keys[index] == 0) {
                ++zero_offsets;
                EXPECT_EQ(row_gaps[index], 0);
            }
        }
        // exactly one row offset is the row itself
        EXPECT_EQ(zero_offsets, 1u);

        // a one-dimensional grid has a single row, so its only row offset is the row itself
        if (grid.n_features() == 1) {
            EXPECT_EQ(row_keys.size(), 1u);
        }
        // the row offsets are ordered closest first as well
        EXPECT_TRUE(std::is_sorted(row_gaps.begin(), row_gaps.end()));
    }
}

// A row offset and the full offset it stands for agree on the first dim - 1 axes.
TEST(CellStencilTest, RowOffsetsAreTheCellOffsetsWithoutTheLastAxis) {
    const auto n_features = std::size_t{3};
    auto       data       = Fixture::uniform_samples(/*n_samples=*/200, n_features, 0.0F, /*extent=*/20.0F);
    const auto n_samples  = data.size() / n_features;

    auto grid = GridType{};
    ASSERT_TRUE(
        grid.build(ffcl::SamplesView<float>(data.data(), n_samples, n_features), GridType::Options().radius(0.8F)));

    const auto stencil = make_stencil(grid);

    auto full_offsets = cell_offsets_of(grid, stencil.offset_keys());
    auto row_offsets  = row_offsets_of(grid, stencil.row_offset_keys());

    for (const auto& row_offset : row_offsets) {
        // the row offset has to appear as a full offset whose last axis is inside the reach
        auto found = false;
        for (const auto& full_offset : full_offsets) {
            auto matches = full_offset.size() == row_offset.size() + 1;
            for (std::size_t axis = 0; axis < row_offset.size(); ++axis) {
                matches = matches && full_offset[axis] == row_offset[axis];
            }
            if (matches && std::abs(full_offset[grid.n_features() - 1]) <= static_cast<int>(grid.reach())) {
                found = true;
                break;
            }
        }
        EXPECT_TRUE(found) << "a row offset is not covered by any cell offset";
    }
}

// `reachable` is the comparison the neighbour search uses, so it has to agree with the arithmetic the
// cell side is chosen from.
TEST(CellStencilTest, ReachableMatchesTheGapLimit) {
    auto       data      = Fixture::uniform_samples(/*n_samples=*/200, /*n_features=*/3, 0.0F, /*extent=*/20.0F);
    const auto n_samples = data.size() / 3;

    auto grid = GridType{};
    ASSERT_TRUE(grid.build(ffcl::SamplesView<float>(data.data(), n_samples, 3), GridType::Options().radius(0.8F)));

    const auto stencil = make_stencil(grid);

    for (auto gap = 0; gap < 64; ++gap) {
        EXPECT_EQ(stencil.reachable(gap), static_cast<double>(gap) < grid.gap_limit()) << "gap " << gap;
    }
}

}  // namespace
